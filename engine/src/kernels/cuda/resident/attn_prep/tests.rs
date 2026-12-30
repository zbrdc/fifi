//! Seam-1 device tests (3090) of the attention preparation wrapper. They compare the Rust wrapper,
//! the C entry, and the patched vendored kernel against a float64 host reference.
//!
//! The contract, not the kernel, defines the reference (RMSNorm times weight, then NEOX rope over
//! the first `n_rot` dimensions at position `*pos + t`). The reference uses f64 arithmetic on the
//! exact f32 inputs. The tolerance is the class RP1. Every RP1 statement carries its limit label:
//! f32 RoPE angle, checked against an f64 reference only up to about position 1,150.
//!
//! The device suite runs with `--test-threads=1`. Each refusal is checked by its error text. Thus a
//! test fails on a refusal from a different check than the one under test.
//!
//! Argued, not tested: (1) a freed buffer: a `DeviceRange` borrows its buffer, so the compiler
//! forbids freeing it early. (2) T11 (a latched context) belongs to the fault child of
//! `fault.rs`. (3) The size and offsets of the raw argument struct are pinned by a `const` assert
//! in the native child (the struct is private there). (4) The chain "q NaN -> decode ->
//! non-finite logits" is first tested by the decode step.

use super::{
    AttnPrepCall, AttnPrepRowsCall, AttnPrepShape, HEAD_DIM, MAX_DECODE_ROWS, MAX_N_HEAD,
    MAX_N_KV_HEAD, MAX_ROWS, MAX_TOKENS, RopeParams, SlotMode, cache_bytes, check_rope,
    check_shape, proj_bytes, q_bytes, row_width, row_width_for, rows_bytes,
};
use crate::EngError;
use crate::kernels::cuda::resident::step_params::{
    OFFSET_POS, OFFSET_STATUS, POS_MAX, STATUS_NON_FINITE_LOGITS, STEP_PARAMS_BYTES, StepParams,
    StepStatus,
};
use crate::kernels::cuda::testkit::{self, Rng, f16_bits, f16_to_f32};
use crate::kernels::cuda::{CapturePlan, CudaContext, DeviceBuffer, DeviceStream};

/// RP1, provisional until the first GPU step. The limit is an f32 RoPE angle, checked against an
/// f64 reference only up to about position 1,150.
const RP1_ANGLE: f64 = 1.0 / 4_194_304.0;
/// Rows of canary on each side of the cache range inside its buffer.
const CANARY_ROWS: usize = 64;
/// The byte that fills every cache cell no launch may write.
const SENT: u8 = 0x5a;
/// The byte that fills `q` before a launch: not a NaN, so a NaN write is visible.
const Q_FILL: u8 = 0x55;
const EPS: f32 = 1e-6;
const BASE: f32 = 1e7;
const D: usize = HEAD_DIM;

#[derive(Clone, Copy, PartialEq)]
enum Group {
    Model,
    Large,
}

fn qwen(m: usize, rows: usize) -> AttnPrepShape {
    shape(D, 16, 2, 64, m, rows)
}

#[rustfmt::skip]
fn shape(head_dim: usize, n_head: usize, n_kv_head: usize, n_rot: usize, m: usize, rows: usize) -> AttnPrepShape {
    AttnPrepShape { m, n_head, n_kv_head, head_dim, n_rot, has_gate: true, slot: SlotMode::Position, rows, ld: row_width(n_head, n_kv_head, head_dim) }
}

// ---- host models -------------------------------------------------------------------------

fn ref_head(x: &[f32], w: &[f32], p: usize, n_rot: usize, head_dim: usize) -> Vec<f64> {
    let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let rstd = 1.0 / (ss / head_dim as f64 + f64::from(EPS)).sqrt();
    let y: Vec<f64> = x
        .iter()
        .zip(w)
        .map(|(&v, &w)| f64::from(v) * rstd * f64::from(w))
        .collect();
    let mut out = y.clone();
    let half = n_rot / 2;
    for i in 0..half {
        let theta = p as f64 * f64::from(BASE).powf(-2.0 * i as f64 / n_rot as f64);
        let (s, c) = theta.sin_cos();
        out[i] = y[i] * c - y[i + half] * s;
        out[i + half] = y[i] * s + y[i + half] * c;
    }
    out
}

/// The rope alone, for the preparation that runs without the per-head norms.
fn ref_head_plain(x: &[f32], p: usize, n_rot: usize) -> Vec<f64> {
    let y: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let mut out = y.clone();
    let half = n_rot / 2;
    for i in 0..half {
        let theta = p as f64 * f64::from(BASE).powf(-2.0 * i as f64 / n_rot as f64);
        let (s, c) = theta.sin_cos();
        out[i] = y[i] * c - y[i + half] * s;
        out[i + half] = y[i] * s + y[i + half] * c;
    }
    out
}

fn rp1(reference: &[f64], d: usize, p: usize, n_rot: usize) -> f64 {
    let mut bound = 2f64.powi(-20) * reference[d].abs().max(1.0);
    if d < n_rot {
        let half = n_rot / 2;
        let i = d % half;
        bound += RP1_ANGLE * (p as f64 + 1.0) * reference[i].hypot(reference[i + half]);
    }
    bound
}

/// Binary16 bits of an f64 value, round to nearest even without an f32 step (no double rounding).
/// Overflow gives the signed infinity, subnormals are kept.
fn f64_to_f16_bits(v: f64) -> u16 {
    if v.is_nan() {
        return 0x7e00;
    }
    let sign: u16 = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = v.abs();
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 2f64.powi(-14) {
        return sign | (a * 2f64.powi(24)).round_ties_even() as u16;
    }
    let mut e = i32::try_from((a.to_bits() >> 52) & 0x7ff).expect("exponent") - 1023;
    let mut frac = ((a / 2f64.powi(e) - 1.0) * 1024.0).round_ties_even();
    if frac >= 1024.0 {
        frac = 0.0;
        e += 1;
    }
    if e + 15 >= 31 {
        return sign | 0x7c00;
    }
    sign | (((e + 15) as u16) << 10) | frac as u16
}

fn f16_value(bits: u16) -> f64 {
    f64::from(f16_to_f32(bits))
}

fn ulp16(x: f64) -> f64 {
    let x = x.abs();
    if x < 2f64.powi(-14) {
        2f64.powi(-24)
    } else {
        2f64.powi(i32::try_from((x.to_bits() >> 52) & 0x7ff).expect("exponent") - 1023 - 10)
    }
}

#[derive(Clone, Copy, Default)]
struct Worst {
    ratio: f64,
    at: (usize, usize, usize, usize),
}

const BANDS: [&str; 5] = ["0-3", "4-1023", "1024-8191", "8192-32767", "32768-131071"];

fn band_of(p: usize) -> usize {
    match p {
        0..=3 => 0,
        4..=1023 => 1,
        1024..=8191 => 2,
        8192..=32767 => 3,
        _ => 4,
    }
}

#[derive(Default)]
struct Report {
    all: [[Worst; 5]; 2],
    q: [[Worst; 5]; 2],
    ktail_fail: usize,
    ktail_ulp: f64,
}

impl Report {
    #[rustfmt::skip]
    fn note(&mut self, group: Group, is_q: bool, ratio: f64, p: usize, at: (usize, usize, usize)) {
        let (g, b) = (usize::from(group == Group::Large), band_of(p));
        let entry = Worst { ratio, at: (p, at.0, at.1, at.2) };
        if is_q && ratio > self.q[g][b].ratio { self.q[g][b] = entry; }
        if ratio > self.all[g][b].ratio { self.all[g][b] = entry; }
    }

    #[rustfmt::skip]
    fn print(&self, test: &str) {
        println!("device: RTX 3090 (see the hold log), nvcc of the build image, -fmad default [{test}]");
        for (name, table) in [("BAND", &self.all), ("QBAND", &self.q)] {
            for (g, group) in ["model", "large"].iter().enumerate() {
                for (b, band) in BANDS.iter().enumerate() {
                    let w = table[g][b];
                    println!("{name} {group} {band} worst ratio {:.4} at pos {} token {} head {} dim {}", w.ratio, w.at.0, w.at.1, w.at.2, w.at.3);
                }
            }
        }
        println!("KTAIL interval failures {} (must be 0); max |v - RN16(ref)| {:.4} fp16 ulp", self.ktail_fail, self.ktail_ulp);
    }

    fn worst(&self) -> f64 {
        self.all.iter().flatten().fold(0.0, |m, w| m.max(w.ratio))
    }
}

struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
}

impl Rig {
    fn new() -> Self {
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        Self { ctx, stream }
    }
}

struct Data {
    proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

#[rustfmt::skip]
fn data(s: &AttnPrepShape, seed: u64, scale: f64) -> Data {
    let mut rng = Rng::new(seed);
    let proj = (0..s.m * s.ld).map(|_| (rng.normal() * scale) as f32).collect();
    let mut weight = || -> Vec<f32> { (0..s.head_dim).map(|_| (1.0 + 0.3 * rng.normal()) as f32).collect() };
    let (q_norm, k_norm) = (weight(), weight());
    Data { proj, q_norm, k_norm }
}

/// One range of a call: buffer index, byte offset, bytes.
type Slot = (usize, usize, usize);
const NAMES: [&str; 9] = [
    "proj", "q_norm", "k_norm", "q", "k_cache", "v_cache", "pos", "status", "inv_freq",
];
const PROJ: usize = 0;
const QN: usize = 1;
const KN: usize = 2;
const Q: usize = 3;
const KC: usize = 4;
const VC: usize = 5;
const POS: usize = 6;
const STATUS: usize = 7;
/// The optional rope table: buffer 8, absent while its bytes are 0.
const INV: usize = 8;
const Q_BUF: usize = 3;
const KC_BUF: usize = 4;
const PARAMS_BUF: usize = 6;

struct Cfg {
    shape: AttnPrepShape,
    scale: f64,
    seed: u64,
    word: i32,
    status: i32,
    q_tail: usize,
    slack: usize,
}

impl Cfg {
    #[rustfmt::skip]
    fn new(shape: AttnPrepShape, word: i32) -> Self {
        let seed = 0xa77e_0000 ^ (word as u64) ^ ((shape.m as u64) << 32);
        Self { shape, scale: 1.7, seed, word, status: 0, q_tail: 0, slack: 0 }
    }
}

struct Fx {
    rig: Rig,
    bufs: Vec<DeviceBuffer>,
    slots: [Slot; 9],
    base: [Slot; 9],
    shape: AttnPrepShape,
    rope: RopeParams,
    admit: usize,
    data: Data,
}

fn le(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn padded(mut bytes: Vec<u8>, slack: usize, fill: u8) -> Vec<u8> {
    bytes.resize(bytes.len() + slack, fill);
    bytes
}

#[rustfmt::skip]
fn params_block(word: i32, status: i32) -> [u8; STEP_PARAMS_BYTES] {
    StepParams { token_id: 0, pos: word, kv_len: word.wrapping_add(1), kv_slot: word, status, pad: [0; 3] }.to_bytes()
}

impl Fx {
    #[rustfmt::skip]
    fn new(cfg: &Cfg) -> Self {
        let rig = Rig::new();
        let s = cfg.shape;
        let data = data(&s, cfg.seed, cfg.scale);
        let ctx = &rig.ctx;
        let row_bytes = s.n_kv_head * s.head_dim * 2;
        let cache = cache_bytes(s.rows, s.n_kv_head, s.head_dim);
        let cache_buf = vec![SENT; cache + 2 * CANARY_ROWS * row_bytes + cfg.slack];
        let q_len = q_bytes(s.m, s.n_head, s.head_dim);
        let words = vec![0u8; 64 + cfg.slack];
        let params = padded(params_block(cfg.word, cfg.status).to_vec(), 32 + cfg.slack, 0);
        let bufs = vec![
            testkit::upload_bytes(ctx, &padded(le(&data.proj), cfg.slack, 0)),
            testkit::upload_bytes(ctx, &padded(le(&data.q_norm), cfg.slack, 0)),
            testkit::upload_bytes(ctx, &padded(le(&data.k_norm), cfg.slack, 0)),
            testkit::upload_filled(ctx, Q_FILL, q_len + cfg.q_tail * 4 + cfg.slack),
            testkit::upload_bytes(ctx, &cache_buf),
            testkit::upload_bytes(ctx, &cache_buf),
            testkit::upload_bytes(ctx, &params),
            testkit::upload_bytes(ctx, &words),
            testkit::upload_bytes(ctx, &words),
        ];
        let off = CANARY_ROWS * row_bytes;
        let proj = proj_bytes(
            s.m,
            s.ld,
            row_width_for(s.n_head, s.n_kv_head, s.head_dim, s.has_gate),
        );
        let slots = [(0, 0, proj), (1, 0, s.head_dim * 4), (2, 0, s.head_dim * 4), (3, 0, q_len), (4, off, cache), (5, off, cache), (PARAMS_BUF, OFFSET_POS, 4), (PARAMS_BUF, OFFSET_STATUS, 4), (8, 0, 0)];
        let rope = RopeParams { eps: EPS, rope_base: BASE };
        Self { rig, bufs, slots, base: slots, shape: s, rope, admit: usize::try_from(cfg.word).unwrap_or(0), data }
    }

    fn attempt(
        &self,
        stream: &DeviceStream,
        foreign: Option<(usize, &DeviceBuffer)>,
    ) -> Result<(), EngError> {
        let r = |i: usize| {
            let (index, offset, bytes) = self.slots[i];
            match foreign {
                Some((slot, other)) if slot == i => other.range(offset, bytes),
                _ => self.bufs[index].range(offset, bytes),
            }
        };
        let call = AttnPrepCall {
            shape: self.shape,
            rope: self.rope,
            admit_pos: self.admit,
            proj: r(PROJ)?,
            norms: Some((r(QN)?, r(KN)?)),
            k_cache: r(KC)?,
            v_cache: r(VC)?,
            q: r(Q)?,
            pos: r(POS)?,
            status: r(STATUS)?,
            inv_freq: (self.slots[INV].2 != 0).then(|| r(INV)).transpose()?,
        };
        self.rig.ctx.attn_prep(stream, call)
    }

    /// The same call without the per-head norms: the buffers still hold them, the launch does not read them.
    fn run_plain(&self) -> Result<(), EngError> {
        let r = |i: usize| {
            let (index, offset, bytes) = self.slots[i];
            self.bufs[index].range(offset, bytes)
        };
        let call = AttnPrepCall {
            shape: self.shape,
            rope: self.rope,
            admit_pos: self.admit,
            proj: r(PROJ)?,
            norms: None,
            k_cache: r(KC)?,
            v_cache: r(VC)?,
            q: r(Q)?,
            pos: r(POS)?,
            status: r(STATUS)?,
            inv_freq: (self.slots[INV].2 != 0).then(|| r(INV)).transpose()?,
        };
        self.rig.ctx.attn_prep(&self.rig.stream, call)?;
        self.rig.stream.synchronize().expect("drain");
        Ok(())
    }

    fn run(&self) -> Result<(), EngError> {
        self.attempt(&self.rig.stream, None)?;
        self.rig.stream.synchronize().expect("drain");
        Ok(())
    }

    fn bytes(&self, buffer: usize) -> Vec<u8> {
        let b = &self.bufs[buffer];
        testkit::read_bytes(&self.rig.ctx, b, b.bytes())
    }

    #[rustfmt::skip]
    fn status_word(&self) -> i32 {
        let block = self.bytes(PARAMS_BUF);
        i32::from_le_bytes(block[OFFSET_STATUS..OFFSET_STATUS + 4].try_into().expect("word"))
    }

    fn cache_range(&self) -> std::ops::Range<usize> {
        let s = &self.shape;
        let start = CANARY_ROWS * s.n_kv_head * s.head_dim * 2;
        start..start + cache_bytes(s.rows, s.n_kv_head, s.head_dim)
    }

    fn caches_untouched(&self, written: Option<(usize, usize)>) -> bool {
        let row = self.shape.n_kv_head * self.shape.head_dim * 2;
        let skip = written.map(|(first, m)| {
            let start = (CANARY_ROWS + first) * row;
            start..start + m * row
        });
        [KC, VC].iter().all(|&c| {
            let bytes = self.bytes(self.slots[c].0);
            let keep = |range: std::ops::Range<usize>| bytes[range].iter().all(|&b| b == SENT);
            match &skip {
                None => keep(0..bytes.len()),
                Some(w) => keep(0..w.start) && keep(w.end..bytes.len()),
            }
        })
    }

    fn q_values(&self) -> Vec<f32> {
        let bytes = self.bytes(Q);
        let n = q_bytes(self.shape.m, self.shape.n_head, self.shape.head_dim);
        testkit::floats(&bytes[..n])
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Bound {
    Rp1,
    /// `2^-19 * max(|ref|, 1)` for every element: isolates the library `sincosf` (n_rot = 2 rows).
    Tight,
}

#[rustfmt::skip]
fn bound_of(kind: Bound, reference: &[f64], d: usize, p: usize, n_rot: usize) -> f64 {
    match kind {
        Bound::Rp1 => rp1(reference, d, p, n_rot),
        Bound::Tight => 2f64.powi(-19) * reference[d].abs().max(1.0),
    }
}

#[derive(Clone, Copy)]
struct Mode {
    group: Group,
    kind: Bound,
    status: i32,
    plain: bool,
}

#[rustfmt::skip]
fn verify(fx: &Fx, pos0: usize, mode: Mode, rep: &mut Report) {
    let Mode { group, kind, status, plain } = mode;
    let s = fx.shape;
    let (q, kc, vc) = (fx.q_values(), fx.bytes(KC), fx.bytes(VC));
    let base = fx.cache_range().start;
    let kv_base = s.n_head * 2 * s.head_dim;
    let half = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    for t in 0..s.m {
        let p = pos0 + t;
        let row = &fx.data.proj[t * s.ld..];
        for h in 0..s.n_head {
            let q_row = &row[h * 2 * s.head_dim..][..s.head_dim];
            let reference = if plain { ref_head_plain(q_row, p, s.n_rot) } else { ref_head(q_row, &fx.data.q_norm, p, s.n_rot, s.head_dim) };
            for d in 0..s.head_dim {
                let b = bound_of(kind, &reference, d, p, s.n_rot);
                let ratio = (f64::from(q[(t * s.n_head + h) * s.head_dim + d]) - reference[d]).abs() / b;
                assert!(ratio <= 1.0, "q pos {p} token {t} head {h} dim {d}: ratio {ratio}");
                rep.note(group, true, ratio, p, (t, h, d));
            }
        }
        for j in 0..s.n_kv_head {
            let k_row = &row[kv_base + j * s.head_dim..][..s.head_dim];
            let reference = if plain { ref_head_plain(k_row, p, s.n_rot) } else { ref_head(k_row, &fx.data.k_norm, p, s.n_rot, s.head_dim) };
            let at = base + (p * s.n_kv_head + j) * s.head_dim * 2;
            for d in 0..s.head_dim {
                let b = bound_of(kind, &reference, d, p, s.n_rot);
                let (lo, hi) = (f16_value(f64_to_f16_bits(reference[d] - b)), f16_value(f64_to_f16_bits(reference[d] + b)));
                let v = f16_value(half(&kc, at + 2 * d));
                let inside = v >= lo && v <= hi;
                assert!(inside || d >= s.n_rot, "K pos {p} token {t} head {j} dim {d}: {v} not in [{lo}, {hi}]");
                if d >= s.n_rot {
                    let rr = f16_value(f64_to_f16_bits(reference[d]));
                    rep.ktail_ulp = rep.ktail_ulp.max((v - rr).abs() / ulp16(rr));
                    rep.ktail_fail += usize::from(!inside);
                }
                rep.note(group, false, (v - reference[d]).abs() / (b + 2f64.powi(-11) * reference[d].abs()), p, (t, j, d));
                let want = f16_bits(row[kv_base + (s.n_kv_head + j) * s.head_dim + d]);
                assert_eq!(half(&vc, at + 2 * d), want, "V pos {p} token {t} head {j} dim {d}");
            }
        }
    }
    assert_eq!(rep.ktail_fail, 0, "K tail interval failures");
    assert_eq!(fx.status_word(), status, "a valid launch leaves the status alone");
    assert!(fx.caches_untouched(Some((pos0, s.m))), "rows outside the append changed");
    assert!(fx.bytes(Q)[q_bytes(s.m, s.n_head, s.head_dim)..].iter().all(|&b| b == Q_FILL), "the bytes after q changed");
}

#[rustfmt::skip]
fn case(cfg: &Cfg, group: Group, kind: Bound, rep: &mut Report) -> Fx {
    let fx = Fx::new(cfg);
    fx.run().expect("the launch is accepted");
    let pos0 = usize::try_from(cfg.word).expect("a valid word");
    verify(&fx, pos0, Mode { group, kind, status: cfg.status, plain: false }, rep);
    fx
}

/// The preparation without the per-head norms: the rope turns the projection as it is.
fn case_plain(cfg: &Cfg, rep: &mut Report) -> Fx {
    let fx = Fx::new(cfg);
    fx.run_plain().expect("the launch is accepted");
    let pos0 = usize::try_from(cfg.word).expect("a valid word");
    verify(
        &fx,
        pos0,
        Mode {
            group: Group::Model,
            kind: Bound::Rp1,
            status: cfg.status,
            plain: true,
        },
        rep,
    );
    fx
}

// ---- T1, T2 ------------------------------------------------------------------------------

#[test]
fn attn_prep_matches_the_float64_reference_on_the_qwen_shape() {
    if !testkit::device_present("attn_prep_matches_the_float64_reference_on_the_qwen_shape") {
        return;
    }
    let mut rep = Report::default();
    let cases = [
        (0, 1, 4),
        (1, 1, 4),
        (63, 1, 64),
        (1023, 1, 1100),
        (3, 16, 19),
        (100, 17, 2000),
        (2047, 257, 2400),
        (8191, 4, 8195),
        (65535, 1, 65536),
        (65536, 2, 65538),
        (131_071, 1, 131_072),
        (131_056, 16, 131_072),
    ];
    for (pos, m, rows) in cases {
        let mut cfg = Cfg::new(qwen(m, rows), pos);
        cfg.q_tail = 1024;
        case(&cfg, Group::Model, Bound::Rp1, &mut rep);
    }
    for pos in [1023, 8191, 32767, 65535, 131_071] {
        let mut cfg = Cfg::new(qwen(1, usize::try_from(pos).expect("pos") + 1), pos);
        cfg.scale = 20.0;
        case(&cfg, Group::Large, Bound::Rp1, &mut rep);
    }
    rep.print("T1");
    assert!(rep.worst() <= 1.0);
}

#[test]
fn attn_prep_handles_other_shapes() {
    if !testkit::device_present("attn_prep_handles_other_shapes") {
        return;
    }
    let mut rep = Report::default();
    for n_rot in [2, 4, 32, 64, 128, 256] {
        let cfg = Cfg::new(shape(D, 4, 1, n_rot, 3, 70_004), 70_001);
        case(&cfg, Group::Model, Bound::Rp1, &mut rep);
    }
    let mut mha = Cfg::new(shape(D, 3, 3, 64, 5, 40), 12);
    mha.scale = 3.0;
    case(&mha, Group::Model, Bound::Rp1, &mut rep);
    let mut small = Cfg::new(shape(D, 32, 4, 64, 2, 9), 5);
    small.scale = 0.3;
    case(&small, Group::Model, Bound::Rp1, &mut rep);
    case(
        &Cfg::new(shape(D, 1, 1, 64, 1, 1), 0),
        Group::Model,
        Bound::Rp1,
        &mut rep,
    );
    let mut wide = qwen(3, 110);
    wide.ld += 64;
    case(&Cfg::new(wide, 100), Group::Model, Bound::Rp1, &mut rep);
    for (pos, m, rows) in [
        (70_001, 1, 70_002),
        (131_071, 1, 131_072),
        (100_000, 2, 100_002),
    ] {
        let cfg = Cfg::new(shape(D, 4, 1, 2, m, rows), pos);
        case(&cfg, Group::Model, Bound::Tight, &mut rep);
    }
    rep.print("T2");
}

/// Head size 128 runs through the templated kernel, separate from the D256 regression so each runs
/// alone. The MiniCPM5 geometry (32 q heads over 2 kv heads) is not on the device yet. Thus this
/// test uses 16 over 2 with every rotated width and one long position.
#[test]
fn attn_prep_runs_at_head_size_128() {
    if !testkit::device_present("attn_prep_runs_at_head_size_128") {
        return;
    }
    let mut rep = Report::default();
    for (n_rot, m, rows, pos) in [(128, 3, 40, 12), (64, 3, 40, 12), (2, 1, 70_004, 70_001)] {
        let mut narrow = Cfg::new(shape(128, 16, 2, n_rot, m, rows), pos);
        narrow.scale = 2.5;
        case(&narrow, Group::Model, Bound::Rp1, &mut rep);
    }
    rep.print("D128");
}

/// The layer kind without the per-head query and key norms: the rope turns the projection as it
/// is. The float64 reference is the same rotation of the same projection, so a launch that still
/// normalized would miss every element.
#[test]
fn attn_prep_without_norms_rotates_the_projection_as_it_is() {
    if !testkit::device_present("attn_prep_without_norms_rotates_the_projection_as_it_is") {
        return;
    }
    let mut rep = Report::default();
    for (head_dim, n_head, n_kv_head, n_rot, m, rows, pos) in [
        (D, 16, 2, 64, 3, 40, 12),
        (128, 16, 2, 128, 2, 40, 12),
        (D, 1, 1, 256, 1, 9, 5),
    ] {
        case_plain(
            &Cfg::new(shape(head_dim, n_head, n_kv_head, n_rot, m, rows), pos),
            &mut rep,
        );
    }
    rep.print("NONORM");
    assert!(rep.worst() <= 1.0);
}

// ---- T3 to T6 ----------------------------------------------------------------------------

#[rustfmt::skip]
fn nan_launch(fx: &Fx) {
    assert!(fx.q_values().iter().all(|v| v.is_nan()), "q is NaN on a refused launch");
    assert!(fx.caches_untouched(None), "a refused launch writes no cache byte");
}

#[test]
#[rustfmt::skip]
fn the_position_word_drives_the_rope_angle_and_the_row() {
    if !testkit::device_present("the_position_word_drives_the_rope_angle_and_the_row") {
        return;
    }
    let mut rep = Report::default();
    let mut outputs = Vec::new();
    for word in [5, 100, 7] {
        let mut cfg = Cfg::new(qwen(2, 128), word);
        cfg.seed = 99;
        outputs.push(case(&cfg, Group::Model, Bound::Rp1, &mut rep).q_values());
    }
    assert!(outputs[0] != outputs[1] && outputs[1] != outputs[2] && outputs[0] != outputs[2]);
    let mut fx = Fx::new(&Cfg::new(qwen(2, 200), 100));
    fx.admit = 5;
    fx.run().expect("the word is authoritative");
    verify(&fx, 100, Mode { group: Group::Model, kind: Bound::Rp1, status: 0, plain: false }, &mut rep);
    let mut cfg = Cfg::new(qwen(1, 100), 4096);
    cfg.status = 2;
    let mut fx = Fx::new(&cfg);
    fx.admit = 5;
    fx.run().expect("a disagreeing word is refused on the device");
    nan_launch(&fx);
    assert!(StepStatus(fx.status_word()).invalid_step_state());
}

#[test]
#[rustfmt::skip]
fn a_poisoned_position_word_writes_nothing_and_reports_mask_4() {
    if !testkit::device_present("a_poisoned_position_word_writes_nothing_and_reports_mask_4") {
        return;
    }
    let (m, rows) = (16_usize, 256_i32);
    for word in [-1, i32::MIN, rows, rows + 1, rows - 15, i32::MAX, i32::MAX - 7, 1 << 30, -2, 4096] {
        let mut cfg = Cfg::new(qwen(m, rows as usize), word);
        cfg.status = STATUS_NON_FINITE_LOGITS;
        let mut fx = Fx::new(&cfg);
        fx.admit = if word == 4096 { 5 } else { 0 };
        let before = fx.bytes(PARAMS_BUF);
        fx.run().expect("a poisoned word is not an error of the call");
        nan_launch(&fx);
        let status = fx.status_word();
        assert!(StepStatus(status).invalid_step_state(), "word {word}: mask 4");
        assert_eq!(status & !4, STATUS_NON_FINITE_LOGITS, "word {word}: earlier bits survive");
        assert_eq!(before[..OFFSET_STATUS], fx.bytes(PARAMS_BUF)[..OFFSET_STATUS], "word {word}: other words");
    }
    let mut rep = Report::default();
    for (word, m, rows) in [(255, 1, 256), (240, 16, 256), (0, 16, 256)] {
        let mut cfg = Cfg::new(qwen(m, rows), word);
        cfg.status = STATUS_NON_FINITE_LOGITS;
        case(&cfg, Group::Model, Bound::Rp1, &mut rep);
    }
}

#[test]
#[rustfmt::skip]
fn a_saturated_step_advance_feeds_attn_prep_a_poisoned_word() {
    if !testkit::device_present("a_saturated_step_advance_feeds_attn_prep_a_poisoned_word") {
        return;
    }
    let mut fx = Fx::new(&Cfg::new(qwen(1, 100), 0));
    let block = StepParams::new(0, POS_MAX).expect("the largest position");
    fx.bufs[PARAMS_BUF].write_at(&fx.rig.stream, 0, &block.to_bytes()).expect("write the saturated block");
    let params = fx.bufs[PARAMS_BUF].range(0, STEP_PARAMS_BYTES).expect("params");
    fx.rig.ctx.step_advance(&fx.rig.stream, params, 1).expect("advance");
    fx.rig.stream.synchronize().expect("drain");
    let read = StepParams::from_bytes(fx.bytes(PARAMS_BUF)[..STEP_PARAMS_BYTES].try_into().expect("block"));
    assert_eq!(read.pos, -1, "the saturated advance poisons the word");
    fx.admit = 0;
    fx.run().expect("the wrapper admits 0 + 1 <= 100");
    nan_launch(&fx);
    assert!(StepStatus(fx.status_word()).invalid_step_state());
}

#[test]
fn attn_prep_is_deterministic() {
    if !testkit::device_present("attn_prep_is_deterministic") {
        return;
    }
    let fx = Fx::new(&Cfg::new(qwen(4, 64), 20));
    fx.run().expect("first");
    let first = (fx.bytes(Q), fx.bytes(KC), fx.bytes(VC));
    fx.run().expect("second");
    assert!(first == (fx.bytes(Q), fx.bytes(KC), fx.bytes(VC)));
}

// ---- T7: refusals ------------------------------------------------------------------------

type ShapeEdit = fn(&mut AttnPrepShape);
type Edit = Box<dyn Fn(&mut Fx)>;
type Row = (String, String, Edit);

fn row(label: &str, text: &str, edit: impl Fn(&mut Fx) + 'static) -> Row {
    (label.to_owned(), text.to_owned(), Box::new(edit))
}

#[rustfmt::skip]
fn shape_rows() -> Vec<Row> {
    let mut rows = Vec::new();
    let mut add = |label: &str, tag: &str, f: fn(&mut Fx, usize), v: usize| {
        rows.push(row(&format!("{label} {v}"), &format!("attn_prep: {tag}:"), move |fx| f(fx, v)));
    };
    for v in [0, 64, 512] { add("head_dim", "head_dim", |fx, v| fx.shape.head_dim = v, v); }
    for v in [0, 257, usize::MAX] { add("n_head", "n_head", |fx, v| fx.shape.n_head = v, v); }
    for v in [0, 65] { add("n_kv_head", "n_kv_head", |fx, v| fx.shape.n_kv_head = v, v); }
    for v in [0, 65_536, usize::MAX] { add("m", "m", |fx, v| fx.shape.m = v, v); }
    for v in [1, 63, 96, 126, 258, 512, 1 << 20, usize::MAX] { add("n_rot", "n_rot", |fx, v| fx.shape.n_rot = v, v); }
    for v in [1, 1 << 30, 0, usize::MAX] { add("rows", "rows", |fx, v| fx.shape.rows = v, v); }
    for v in [4607, 0, usize::MAX] { add("ld", "ld", |fx, v| fx.shape.ld = v, v); }
    for v in [0.0, f32::NAN, f32::INFINITY, -1.0] {
        rows.push(row(&format!("eps {v}"), "attn_prep: eps:", move |fx| fx.rope.eps = v));
    }
    for v in [1.0, 0.0, f32::NAN, f32::INFINITY] {
        rows.push(row(&format!("rope_base {v}"), "attn_prep: rope_base:", move |fx| fx.rope.rope_base = v));
    }
    for r in [0, 17, u32::MAX] {
        rows.push(row(&format!("Ring({r})"), "attn_prep: slot_ring:", move |fx| fx.shape.slot = SlotMode::Ring(r)));
    }
    rows.push(row("admit_pos + m > rows", "the step needs positions", |fx| fx.admit = fx.shape.rows - fx.shape.m + 1));
    rows.push(row("admit_pos far above rows", "the step needs positions", |fx| fx.admit = POS_MAX as usize + 1));
    rows
}

#[rustfmt::skip]
fn fit_rows() -> Vec<Row> {
    let mut rows = Vec::new();
    for (slot, less) in [(PROJ, 4), (Q, 4), (KC, 2), (VC, 2), (QN, 4), (KN, 4), (POS, 2), (STATUS, 2)] {
        let text = format!("CUDA {} range holds", NAMES[slot]);
        rows.push(row(&format!("{} short", NAMES[slot]), &text, move |fx| fx.slots[slot].2 -= less));
    }
    for (slot, by) in [(PROJ, 2), (QN, 2), (KN, 2), (POS, 2), (STATUS, 2), (Q, 4), (Q, 8), (KC, 4), (KC, 8), (VC, 4), (VC, 8)] {
        let text = format!("CUDA {} range starts at offset", NAMES[slot]);
        rows.push(row(&format!("{} at +{by}", NAMES[slot]), &text, move |fx| fx.slots[slot].1 += by));
    }
    rows
}

fn overlap_rows() -> Vec<Row> {
    let written = [Q, KC, VC, STATUS];
    let read = [PROJ, QN, KN, POS, INV];
    let mut rows = Vec::new();
    for (i, &w) in written.iter().enumerate() {
        for &o in written[i + 1..].iter().chain(&read) {
            let text = format!("{} and {} ranges overlap", NAMES[w], NAMES[o]);
            rows.push(row(
                &format!("{} on {}", NAMES[o], NAMES[w]),
                &text,
                move |fx| {
                    fx.slots[POS] = (7, 0, 4);
                    fx.slots[STATUS] = (8, 0, 4);
                    let target = fx.slots[w];
                    let aligned = if matches!(o, Q | KC | VC) {
                        target.1 & !15
                    } else {
                        target.1
                    };
                    let need = if o == INV {
                        fx.shape.n_rot / 2 * 4
                    } else {
                        fx.base[o].2
                    };
                    fx.slots[o] = (target.0, aligned, need);
                },
            ));
        }
    }
    rows
}

#[test]
fn attn_prep_rejects_bad_arguments_before_any_launch() {
    if !testkit::device_present("attn_prep_rejects_bad_arguments_before_any_launch") {
        return;
    }
    let mut cfg = Cfg::new(shape(D, 8, 1, 64, 2, 16), 0);
    cfg.slack = 1 << 20;
    let mut fx = Fx::new(&cfg);
    let other = Rig::new();
    let foreign = testkit::upload_filled(&other.ctx, 0, 1 << 20);
    fx.run().expect("the base call is valid");
    let before = (fx.bytes(PARAMS_BUF), fx.bytes(KC_BUF));
    let mut rows = shape_rows();
    rows.extend(fit_rows());
    rows.extend(overlap_rows());
    assert_eq!(rows.len(), 84);
    let saved = (fx.slots, fx.shape, fx.rope, fx.admit);
    for (label, text, edit) in &rows {
        edit(&mut fx);
        let result = fx.run();
        assert!(
            matches!(&result, Err(EngError::BadRequest(m)) if m.contains(text.as_str())),
            "{label}: {result:?}"
        );
        (fx.slots, fx.shape, fx.rope, fx.admit) = saved;
    }
    for slot in 0..8 {
        let result = fx.attempt(&fx.rig.stream, Some((slot, &foreign)));
        assert!(
            matches!(&result, Err(EngError::BadRequest(m)) if m.contains("buffer belongs")),
            "{slot}: {result:?}"
        );
    }
    let result = fx.attempt(&other.stream, None);
    assert!(
        matches!(&result, Err(EngError::BadRequest(m)) if m.contains("stream belongs")),
        "{result:?}"
    );
    let sizes: Vec<usize> = fx.bufs.iter().map(DeviceBuffer::bytes).collect();
    for (buffer, bytes) in sizes.iter().enumerate() {
        assert!(fx.bufs[buffer].range(0, 0).is_err() && fx.bufs[buffer].range(1, *bytes).is_err());
    }
    assert!(before == (fx.bytes(PARAMS_BUF), fx.bytes(KC_BUF)));
    fx.run().expect("a good call after the refusals");
    // A table apart from every written range is admitted (its zero words give the angle 0).
    fx.slots[INV] = (8, 16, fx.shape.n_rot / 2 * 4);
    fx.run()
        .expect("a rope table apart from the written ranges");
    fx.slots[INV] = fx.base[INV];
    controls(&mut fx);
}

/// Calls that look wrong but are valid: the touched extents are disjoint, the whole ranges are not.
fn controls(fx: &mut Fx) {
    let saved = (fx.slots, fx.shape, fx.rope, fx.admit);
    fx.slots[QN] = fx.slots[KN];
    fx.run().expect("the norm weights may alias");
    fx.slots = saved.0;
    let need = fx.slots[Q].2;
    fx.slots[Q].2 += 64;
    fx.slots[POS] = (Q_BUF, need, 4);
    fx.slots[STATUS] = (Q_BUF, need + 16, 4);
    fx.run().expect("pos and status in the tail of q");
    fx.slots = saved.0;
    fx.slots[KC].2 += 64;
    fx.slots[POS] = (KC_BUF, fx.slots[KC].1 + fx.slots[VC].2, 4);
    fx.run().expect("pos in the tail of a larger k_cache");
    fx.slots = saved.0;
    for n_rot in [2, 256] {
        fx.shape.n_rot = n_rot;
        fx.run().expect("n_rot at its edges");
    }
    fx.shape = saved.1;
}

#[test]
fn attn_prep_refuses_invalid_configurations_and_runs_ungated_nope_ring_128() {
    if !testkit::device_present(
        "attn_prep_refuses_invalid_configurations_and_runs_ungated_nope_ring_128",
    ) {
        return;
    }
    let fx_for = |edit: ShapeEdit| {
        let mut fx = Fx::new(&Cfg::new(qwen(1, 8), 0));
        edit(&mut fx.shape);
        fx
    };
    let edits: [(ShapeEdit, &str); 3] = [
        (|s| s.head_dim = 64, "attn_prep: head_dim:"),
        (|s| s.slot = SlotMode::Ring(0), "attn_prep: slot_ring:"),
        (|s| s.slot = SlotMode::Ring(9), "attn_prep: slot_ring:"),
    ];
    for (edit, tag) in edits {
        let fx = fx_for(edit);
        let result = fx.run();
        assert!(
            matches!(&result, Err(EngError::BadRequest(m)) if m.contains(tag)),
            "{tag}: {result:?}"
        );
        assert!(fx.caches_untouched(None));
    }
    fx_for(|_| {}).run().expect("a Qwen call succeeds");

    // Verify ungated head_dim=128 + Ring(4) + n_rot=0 (NoPE) against CPU reference.
    let mut ring_shape = AttnPrepShape {
        m: 2,
        n_head: 4,
        n_kv_head: 2,
        head_dim: 128,
        n_rot: 0,
        has_gate: false,
        slot: SlotMode::Ring(4),
        rows: 4,
        ld: row_width_for(4, 2, 128, false),
    };
    let fx = Fx::new(&Cfg::new(ring_shape, 5));
    fx.run().expect("ungated nope ring 128 runs");
    let got_q: Vec<f32> = fx
        .bytes(Q)
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    let k_cache = fx.bytes(KC);
    for t in 0..ring_shape.m {
        let pos = 5 + t;
        let row = &fx.data.proj[t * ring_shape.ld..];
        let kv_base = ring_shape.n_head * ring_shape.head_dim;
        for h in 0..ring_shape.n_head {
            let reference = ref_head(
                &row[h * ring_shape.head_dim..][..128],
                &fx.data.q_norm,
                pos,
                0,
                128,
            );
            for d in 0..128 {
                let g = got_q[(t * ring_shape.n_head + h) * 128 + d];
                assert!(
                    (f64::from(g) - reference[d]).abs() <= 1e-4,
                    "ring q t={t} h={h} d={d}"
                );
            }
        }
        let cell = pos % 4;
        for j in 0..ring_shape.n_kv_head {
            let reference = ref_head(
                &row[kv_base + j * 128..][..128],
                &fx.data.k_norm,
                pos,
                0,
                128,
            );
            let off = (CANARY_ROWS + cell) * ring_shape.n_kv_head * 128 * 2 + j * 128 * 2;
            for d in 0..128 {
                let bits = u16::from_le_bytes([k_cache[off + d * 2], k_cache[off + d * 2 + 1]]);
                let got = f16_value(bits);
                assert!(
                    (got - reference[d]).abs() <= 1e-2,
                    "ring k t={t} j={j} d={d}"
                );
            }
        }
    }
    ring_shape.n_rot = 128;
    Fx::new(&Cfg::new(ring_shape, 6))
        .run()
        .expect("ungated rotary ring 128 runs");
}

// ---- T9: pure ----------------------------------------------------------------------------

#[test]
fn attn_prep_bounds_are_pinned() {
    let ok = |f: fn(&mut AttnPrepShape)| {
        let mut s = qwen(1, 1);
        f(&mut s);
        s.ld = s.ld.max(row_width(s.n_head, s.n_kv_head, s.head_dim));
        check_shape(&s).is_ok()
    };
    assert!(ok(|_| {}) && ok(|s| s.n_rot = 2) && ok(|s| s.n_rot = 256));
    assert!(!ok(|s| s.n_rot = 96) && !ok(|s| s.n_rot = 126) && !ok(|s| s.n_rot = 258));
    assert!(!ok(|s| s.n_rot = 512) && !ok(|s| s.n_rot = 1 << 20));
    assert!(ok(|s| s.n_head = MAX_N_HEAD) && !ok(|s| s.n_head = MAX_N_HEAD + 1));
    assert!(ok(|s| s.n_kv_head = MAX_N_KV_HEAD) && !ok(|s| s.n_kv_head = MAX_N_KV_HEAD + 1));
    assert!(ok(|s| s.rows = MAX_ROWS) && !ok(|s| s.rows = MAX_ROWS + 1) && !ok(|s| s.rows = 0));
    let mut short = qwen(1, 1);
    short.ld -= 1;
    assert!(check_shape(&short).is_err());
    let mut big = qwen(MAX_TOKENS, MAX_TOKENS);
    assert!(check_shape(&big).is_ok());
    big.m += 1;
    big.rows += 1;
    assert!(check_shape(&big).is_err());
    let rope = |eps, rope_base| check_rope(&RopeParams { eps, rope_base }).is_ok();
    assert!(rope(1e-6, 1e7) && !rope(0.0, 1e7) && !rope(f32::NAN, 1e7) && !rope(1e-6, 1.0));
    assert_eq!(row_width(16, 2, D), 9216);
    assert_eq!(proj_bytes(3, 10_000, 9216), 4 * (2 * 10_000 + 9216));
    assert_eq!(cache_bytes(131_072, 2, D), 134_217_728);
    assert_eq!(q_bytes(3, 16, D), 3 * 16 * 256 * 4);
    let mut narrow = qwen(1, 8);
    narrow.head_dim = 128;
    assert!(check_shape(&narrow).is_ok(), "head 128 runs");
    assert!(
        super::check_rows_shape(&narrow).is_ok(),
        "the rows entry also runs head 128"
    );
    for head_dim in [64, 0, 512] {
        narrow.head_dim = head_dim;
        assert!(check_shape(&narrow).is_err(), "head {head_dim} is refused");
        assert!(
            super::check_rows_shape(&narrow).is_err(),
            "rows head {head_dim} is refused"
        );
    }
    golden_rope();
    pinned_rounding();
}

/// Compares the f64 formula against recorded Python values: ten recorded (pos, i, cos, sin) rows
/// and (0, i). Only T1 pins the pairing and the signs.
#[rustfmt::skip]
fn golden_rope() {
    let golden = [
        (1, 0, 0.540_302_305_868_139_8, 0.841_470_984_807_896_5), (1, 31, 0.999_999_999_999_986_3, 1.654_817_099_943_173_7e-7),
        (1022, 0, -0.555_038_079_315_548_3, -0.831_824_939_821_899_8), (1022, 1, -0.264_759_383_480_313, 0.964_314_507_232_933_9),
        (65_535, 0, 0.192_344_018_605_863_98, 0.981_327_559_231_140_2), (65_535, 1, 0.938_320_122_200_641, -0.345_767_766_388_618_3),
        (65_535, 31, 0.999_941_195_257_119_6, 0.010_844_631_287_559_251), (131_071, 0, -0.817_983_499_387_949_1, -0.575_241_683_754_789_3),
        (131_071, 1, 0.994_821_084_544_182_3, -0.101_641_574_891_070_06), (131_071, 31, 0.999_764_784_355_494_9, 0.021_688_152_586_395_913),
        (0, 0, 1.0, 0.0), (0, 1, 1.0, 0.0), (0, 7, 1.0, 0.0), (0, 15, 1.0, 0.0), (0, 31, 1.0, 0.0),
    ];
    for (p, i, c, s) in golden {
        let theta = f64::from(p) * 1e7_f64.powf(-2.0 * f64::from(i) / 64.0);
        assert!((theta.cos() - c).abs() < 1e-10 && (theta.sin() - s).abs() < 1e-10, "{p} {i}");
    }
}

fn pinned_rounding() {
    let reference: Vec<f64> = (0..D)
        .map(|d| if d == 1 || d == 3 { 3.0 } else { 0.5 })
        .collect();
    let rotated = 2f64.powi(-20) * 3.0 + RP1_ANGLE * 11.0 * 3f64.hypot(3.0);
    assert!((rp1(&reference, 1, 10, 4) - rotated).abs() < 1e-18);
    assert_eq!(rp1(&reference, 100, 10, 4), 2f64.powi(-20));
    let tie = 1.0 + 2f32.powi(-11);
    assert_eq!(
        (f16_bits(tie), f16_bits(1.0 + 3.0 * 2f32.powi(-11))),
        (0x3c00, 0x3c02)
    );
    assert_eq!(
        (
            f16_bits(2f32.powi(-24)),
            f16_bits(2f32.powi(-25)),
            f16_bits(3.0 * 2f32.powi(-26))
        ),
        (1, 0, 1)
    );
    assert_eq!(
        f64_to_f16_bits(1.0 + 2f64.powi(-11) + 2f64.powi(-40)),
        0x3c01
    );
    assert_eq!(
        (f64_to_f16_bits(65_520.0), f64_to_f16_bits(-65_520.0)),
        (0x7c00, 0xfc00)
    );
    assert_eq!(
        (f64_to_f16_bits(2f64.powi(-25)), f64_to_f16_bits(-0.0)),
        (0, 0x8000)
    );
    assert!(f16_value(f64_to_f16_bits(f64::NAN)).is_nan());
}

// ---------------------------------------------------------------- T10: graph capture

/// The capture plan of the capture test: the fixture owns every buffer, so no pin and no hold.
fn no_pins() -> CapturePlan<'static> {
    CapturePlan {
        pins: &[],
        holds: Vec::new(),
    }
}

/// Restores every mutable buffer of the fixture to its pristine image with the position word
/// set to `word` (the host writes are outside any capture window).
fn reset_to(fx: &Fx, word: i32) {
    let s = fx.shape;
    let row = s.n_kv_head * s.head_dim * 2;
    let cache = vec![SENT; cache_bytes(s.rows, s.n_kv_head, s.head_dim) + 2 * CANARY_ROWS * row];
    let q = vec![Q_FILL; q_bytes(s.m, s.n_head, s.head_dim)];
    let block = params_block(word, 0).to_vec();
    let stream = &fx.rig.stream;
    fx.bufs[KC]
        .write_at(stream, 0, &cache)
        .expect("reset the k cache");
    fx.bufs[VC]
        .write_at(stream, 0, &cache)
        .expect("reset the v cache");
    fx.bufs[Q].write_at(stream, 0, &q).expect("reset q");
    fx.bufs[PARAMS_BUF]
        .write_at(stream, 0, &block)
        .expect("reset the step block");
}

/// The full bytes of one eager launch at `word` (fresh fixture, same data: the seed stays the
/// base configuration's).
fn eager_prep_bytes(cfg: &Cfg, word: i32) -> [Vec<u8>; 4] {
    let fx = Fx::new(&Cfg { word, ..*cfg });
    fx.run().expect("the eager launch");
    [
        fx.bytes(Q),
        fx.bytes(KC),
        fx.bytes(VC),
        fx.bytes(PARAMS_BUF),
    ]
}

/// T10: captures one `attn_prep` and replays it with the position word rewritten between
/// replays. The replay matches the eager launch at that position byte for byte (q, both caches,
/// the step block).
#[test]
fn attn_prep_inside_a_capture_equals_eager() {
    if !testkit::device_present("attn_prep_inside_a_capture_equals_eager") {
        return;
    }
    let base = Cfg::new(qwen(1, 4200), 5);
    let words = [5, 77, 4090];
    let eager: Vec<[Vec<u8>; 4]> = words.iter().map(|&w| eager_prep_bytes(&base, w)).collect();
    let fx = Fx::new(&Cfg {
        word: words[0],
        ..base
    });
    fx.run().expect("the warm launch");
    reset_to(&fx, words[0]);
    let (graph, ()) = fx
        .rig
        .ctx
        .capture(&fx.rig.stream, no_pins(), || {
            fx.attempt(&fx.rig.stream, None)
        })
        .expect("capture of attn_prep");
    assert_eq!(graph.nodes(), 1, "the attn_prep graph holds one kernel");
    for (case, &word) in words.iter().enumerate() {
        reset_to(&fx, word);
        graph.launch(&fx.rig.stream).expect("replay");
        for (at, slot, name) in [(0, Q, "q"), (1, KC, "the k cache"), (2, VC, "the v cache")] {
            assert_eq!(
                fx.bytes(fx.slots[slot].0),
                eager[case][at],
                "word {word}: {name} differs from the eager launch"
            );
        }
        assert_eq!(
            fx.bytes(PARAMS_BUF),
            eager[case][3],
            "word {word}: the step block differs"
        );
    }
}

// ---- The f32 rows entry (the Int8G32 KV handoff) -----------------------------------
//
// The rows entry runs the same kernel math as the fp16 path and must agree with it: test A runs
// both entries on one fixture and checks that rounding the f32 rows to fp16 gives the fp16 path's
// cache bytes bit for bit, that the rows carry the full f32 values (the f64 reference and the RP1
// bound for k, a bit-exact pass-through for v), and that q is shared. Test B is the poison rule
// with cells in place of rows; test C is the wrapper's refusals, each reaching its own guard with
// every earlier check satisfied. The null and shape refusals of the C entry itself are the host
// test `the_native_launch_entries_refuse_bad_arguments_before_any_device_call`.
//
// Every test below runs in an isolation split (the pattern of
// `family/qwen/qwen36/cuda/native_mixer_device_tests.rs`): a device phase consumes the fixture, works
// only through `?` - no assert, expect or unwrap while a CUDA owner is alive - hands back plain
// host bytes, and drops every owner at its return; only then do the assertions run.

const KR: usize = 4;
const VR: usize = 5;
const KC_FP16: usize = 9;
const VC_FP16: usize = 10;

struct RowsFx {
    rig: Rig,
    bufs: Vec<DeviceBuffer>,
    slots: [Slot; 9],
    base: [Slot; 9],
    shape: AttnPrepShape,
    rope: RopeParams,
    admit: usize,
    data: Data,
}

/// A rows fixture of the Qwen shape. It holds `m` tokens, `cells` plane cells (also the fp16 cache
/// rows of test A), and the position word `word`. It uses real-scale data (the model group's 1.7)
/// and adds a canary tail of 32 words after each rows buffer.
impl RowsFx {
    #[rustfmt::skip]
    fn new(m: usize, cells: usize, word: i32, status: i32, slack: usize) -> Self {
        let rig = Rig::new();
        let shape = qwen(m, cells);
        let data = data(&shape, 0xa77e_0000 ^ (word as u64) ^ ((m as u64) << 32), 1.7);
        let ctx = &rig.ctx;
        let rows_len = rows_bytes(m, shape.n_kv_head, shape.head_dim);
        let rows_buf = vec![SENT; rows_len + 32 * 4 + slack];
        let q_len = q_bytes(m, shape.n_head, shape.head_dim);
        let row_bytes = shape.n_kv_head * D * 2;
        let cache = cache_bytes(cells, shape.n_kv_head, shape.head_dim) + 2 * CANARY_ROWS * row_bytes;
        let cache_buf = vec![SENT; cache + slack];
        let words = vec![0u8; 64 + slack];
        let params = padded(params_block(word, status).to_vec(), 32 + slack, 0);
        let bufs = vec![
            testkit::upload_bytes(ctx, &padded(le(&data.proj), slack, 0)),
            testkit::upload_bytes(ctx, &padded(le(&data.q_norm), slack, 0)),
            testkit::upload_bytes(ctx, &padded(le(&data.k_norm), slack, 0)),
            testkit::upload_filled(ctx, Q_FILL, q_len + 1024 * 4 + slack),
            testkit::upload_bytes(ctx, &rows_buf),
            testkit::upload_bytes(ctx, &rows_buf),
            testkit::upload_bytes(ctx, &params),
            testkit::upload_bytes(ctx, &words),
            testkit::upload_bytes(ctx, &words),
            testkit::upload_bytes(ctx, &cache_buf),
            testkit::upload_bytes(ctx, &cache_buf),
        ];
        let proj = proj_bytes(m, shape.ld, row_width(shape.n_head, shape.n_kv_head, shape.head_dim));
        let slots = [(0, 0, proj), (1, 0, D * 4), (2, 0, D * 4), (3, 0, q_len), (4, 0, rows_len), (5, 0, rows_len), (PARAMS_BUF, OFFSET_POS, 4), (PARAMS_BUF, OFFSET_STATUS, 4), (8, 0, 0)];
        Self { rig, bufs, slots, base: slots, shape, rope: RopeParams { eps: EPS, rope_base: BASE }, admit: usize::try_from(word).unwrap_or(0), data }
    }

    fn range(&self, slot: usize) -> Result<crate::kernels::cuda::DeviceRange<'_>, EngError> {
        let (index, offset, bytes) = self.slots[slot];
        self.bufs[index].range(offset, bytes)
    }

    fn attempt(&self, foreign: Option<(usize, &DeviceBuffer)>) -> Result<(), EngError> {
        let r = |i: usize| match foreign {
            Some((slot, other)) if slot == i => other.range(self.slots[i].1, self.slots[i].2),
            _ => self.range(i),
        };
        self.rig.ctx.attn_prep_rows(
            &self.rig.stream,
            AttnPrepRowsCall {
                shape: self.shape,
                rope: self.rope,
                admit_pos: self.admit,
                proj: r(PROJ)?,
                norms: Some((r(QN)?, r(KN)?)),
                k_rows: r(KR)?,
                v_rows: r(VR)?,
                q: r(Q)?,
                pos: r(POS)?,
                status: r(STATUS)?,
                inv_freq: (self.slots[INV].2 != 0).then(|| r(INV)).transpose()?,
            },
        )
    }

    fn run_rows(&self) -> Result<(), EngError> {
        self.attempt(None)?;
        self.rig.stream.synchronize()?;
        Ok(())
    }

    /// Queues the fp16 call on the same fixture (the caches of buffers 9 and 10).
    fn run_fp16(&self) -> Result<(), EngError> {
        let cache = cache_bytes(self.shape.rows, self.shape.n_kv_head, self.shape.head_dim);
        let off = CANARY_ROWS * self.shape.n_kv_head * D * 2;
        self.rig.ctx.attn_prep(
            &self.rig.stream,
            AttnPrepCall {
                shape: self.shape,
                rope: self.rope,
                admit_pos: self.admit,
                proj: self.range(PROJ)?,
                norms: Some((self.range(QN)?, self.range(KN)?)),
                k_cache: self.bufs[KC_FP16].range(off, cache)?,
                v_cache: self.bufs[VC_FP16].range(off, cache)?,
                q: self.range(Q)?,
                pos: self.range(POS)?,
                status: self.range(STATUS)?,
                inv_freq: None,
            },
        )?;
        self.rig.stream.synchronize()?;
        Ok(())
    }

    /// Returns all bytes of buffer `index`, read on the fixture's stream. This is the Result-only
    /// read for the device phases below, with no panic path while an owner is alive.
    fn pull(&self, index: usize) -> Result<Vec<u8>, EngError> {
        let buffer = &self.bufs[index];
        let mut bytes = vec![0u8; buffer.bytes()];
        buffer.read_at(&self.rig.stream, 0, &mut bytes)?;
        Ok(bytes)
    }
}

fn rows_status_word(params: &[u8]) -> i32 {
    i32::from_le_bytes(
        params[OFFSET_STATUS..OFFSET_STATUS + 4]
            .try_into()
            .expect("word"),
    )
}

/// Test A covers m in {1, 4, 16} and pos in {0, 1000, cells - m}. The f32 rows of the rows entry
/// round to the exact fp16 cache bytes and share q with that path. Those rows carry full f32
/// values: the f64 reference within RP1 for k, and a bit-exact pass-through for v.
#[test]
#[rustfmt::skip]
fn attn_prep_rows_round_to_the_fp16_cache_bits_and_carry_the_f32_values() {
    if !testkit::device_present("attn_prep_rows_round_to_the_fp16_cache_bits_and_carry_the_f32_values") { return; }
    let mut rep = Report::default();
    let cells = 1024usize;
    let cases = [
        (1usize, 0usize), (4, 0), (16, 0), (1, 1000), (4, 1000), (16, 1000),
        (1, cells - 1), (4, cells - 4), (16, cells - 16),
    ];
    for (m, pos) in cases {
        let fx = RowsFx::new(m, cells, pos as i32, 0, 0);
        let out = rows_a_phase(fx).expect("test A: the device phase");
        let rows_len = rows_bytes(m, out.shape.n_kv_head, out.shape.head_dim);
        let (kr, vr) = (testkit::floats(&out.k_rows[..rows_len]), testkit::floats(&out.v_rows[..rows_len]));
        let q_len = q_bytes(m, out.shape.n_head, out.shape.head_dim);
        assert!(out.q[..q_len] == out.fp16_q[..q_len], "m {m} pos {pos}: q differs between the two entries");
        assert!(out.q[q_len..].iter().all(|&b| b == Q_FILL), "m {m} pos {pos}: the q tail canary changed");
        let half = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        let nkv = out.shape.n_kv_head;
        let kv_base = out.shape.n_head * 2 * D;
        for t in 0..m {
            let p = pos + t;
            let row = &out.data.proj[t * out.shape.ld..];
            for j in 0..nkv {
                let at = CANARY_ROWS * nkv * D * 2 + (p * nkv + j) * D * 2;
                let reference = ref_head(&row[kv_base + j * D..][..D], &out.data.k_norm, p, out.shape.n_rot, out.shape.head_dim);
                for d in 0..D {
                    let (k, v) = (kr[(t * nkv + j) * D + d], vr[(t * nkv + j) * D + d]);
                    assert_eq!(f16_bits(k), half(&out.kc, at + 2 * d), "K m {m} pos {pos} token {t} head {j} dim {d}");
                    assert_eq!(f16_bits(v), half(&out.vc, at + 2 * d), "V m {m} pos {pos} token {t} head {j} dim {d}");
                    assert_eq!(v.to_bits(), row[kv_base + (nkv + j) * D + d].to_bits(), "V f32 m {m} pos {pos} token {t} head {j} dim {d}");
                    let b = rp1(&reference, d, p, out.shape.n_rot);
                    let ratio = (f64::from(k) - reference[d]).abs() / b;
                    assert!(ratio <= 1.0, "K row m {m} pos {pos} token {t} head {j} dim {d}: ratio {ratio}");
                    rep.note(Group::Model, false, ratio, p, (t, j, d));
                }
            }
        }
        assert!(out.k_rows[rows_len..].iter().all(|&b| b == SENT) && out.v_rows[rows_len..].iter().all(|&b| b == SENT), "m {m} pos {pos}: the rows canary changed");
        assert_eq!(rows_status_word(&out.params), 0, "m {m} pos {pos}: a valid launch leaves the status alone");
    }
    rep.print("rows test A");
    assert!(rep.worst() <= 1.0);
}

struct RowsAOut {
    fp16_q: Vec<u8>,
    kc: Vec<u8>,
    vc: Vec<u8>,
    q: Vec<u8>,
    k_rows: Vec<u8>,
    v_rows: Vec<u8>,
    params: Vec<u8>,
    data: Data,
    shape: AttnPrepShape,
}

/// Test A's device phase uses the isolation split: only `?` inside, and every owner drops on
/// return. It runs the fp16 launch, refills the q canary, runs the rows launch, and reads every
/// buffer for the assertions. The refill erases the fp16 output from q between the two launches,
/// so the q equality cannot pass vacuously. It also leaves the q tail canary (1024 words after q)
/// at its fill byte. The rows launch must not touch that tail.
fn rows_a_phase(fx: RowsFx) -> Result<RowsAOut, EngError> {
    fx.run_fp16()?;
    let (fp16_q, kc, vc) = (fx.pull(Q)?, fx.pull(KC_FP16)?, fx.pull(VC_FP16)?);
    let q_len = q_bytes(fx.shape.m, fx.shape.n_head, fx.shape.head_dim);
    fx.bufs[Q].write_at(&fx.rig.stream, 0, &vec![Q_FILL; q_len])?;
    fx.run_rows()?;
    Ok(RowsAOut {
        fp16_q,
        kc,
        vc,
        q: fx.pull(Q)?,
        k_rows: fx.pull(KR)?,
        v_rows: fx.pull(VR)?,
        params: fx.pull(PARAMS_BUF)?,
        data: fx.data,
        shape: fx.shape,
    })
}

/// Test B tests bad pos words (-1 and cells - m + 1). The kernel writes no row, sets q to NaN,
/// and ORs mask 4 into the status word. Earlier status bits and the other words survive.
#[test]
#[rustfmt::skip]
fn a_poisoned_word_writes_no_rows_and_reports_mask_4() {
    if !testkit::device_present("a_poisoned_word_writes_no_rows_and_reports_mask_4") { return; }
    let (m, cells) = (16usize, 256usize);
    for word in [-1, (cells - m + 1) as i32] {
        let mut fx = RowsFx::new(m, cells, word, STATUS_NON_FINITE_LOGITS, 0);
        fx.admit = 5;
        let out = rows_b_phase(fx).expect("test B: the device phase");
        let q_len = q_bytes(m, out.shape.n_head, out.shape.head_dim);
        assert!(testkit::floats(&out.q[..q_len]).iter().all(|v| v.is_nan()), "word {word}: q is NaN");
        assert!(out.k_rows.iter().all(|&b| b == SENT) && out.v_rows.iter().all(|&b| b == SENT), "word {word}: no row is written");
        let status = rows_status_word(&out.params);
        assert!(StepStatus(status).invalid_step_state(), "word {word}: mask 4");
        assert_eq!(status & !4, STATUS_NON_FINITE_LOGITS, "word {word}: earlier bits survive");
        assert_eq!(out.before[..OFFSET_STATUS], out.params[..OFFSET_STATUS], "word {word}: other words");
    }
}

struct RowsBOut {
    before: Vec<u8>,
    q: Vec<u8>,
    k_rows: Vec<u8>,
    v_rows: Vec<u8>,
    params: Vec<u8>,
    shape: AttnPrepShape,
}

fn rows_b_phase(fx: RowsFx) -> Result<RowsBOut, EngError> {
    let before = fx.pull(PARAMS_BUF)?;
    fx.run_rows()?;
    Ok(RowsBOut {
        before,
        q: fx.pull(Q)?,
        k_rows: fx.pull(KR)?,
        v_rows: fx.pull(VR)?,
        params: fx.pull(PARAMS_BUF)?,
        shape: fx.shape,
    })
}

/// Test C: the wrapper's refusals. Each row edits one thing of a valid base call, so
/// the refusal is the edited rule's own text and every earlier check was satisfied.
#[test]
fn attn_prep_rows_rejects_bad_arguments_before_any_launch() {
    if !testkit::device_present("attn_prep_rows_rejects_bad_arguments_before_any_launch") {
        return;
    }
    let fx = RowsFx::new(2, 16, 3, 0, 1 << 20);
    let rows_len = rows_bytes(2, fx.shape.n_kv_head, fx.shape.head_dim);
    let out = rows_c_phase(fx).expect("test C: the device phase");
    for (label, text, result) in &out.refused {
        assert!(
            matches!(result, Err(EngError::BadRequest(m)) if m.contains(*text)),
            "{label}: {result:?}"
        );
    }
    assert!(
        out.before.0 == out.after.0 && out.before.1[..rows_len] == out.after.1[..rows_len],
        "the refusals changed the words or a row"
    );
}

/// One row of the refusal table: the label, the text its guard must name, and the edit.
type RowsRow = (&'static str, &'static str, fn(&mut RowsFx));

struct RowsCOut {
    before: (Vec<u8>, Vec<u8>),
    after: (Vec<u8>, Vec<u8>),
    refused: Vec<(&'static str, &'static str, Result<(), EngError>)>,
}

fn rows_c_phase(mut fx: RowsFx) -> Result<RowsCOut, EngError> {
    fx.run_rows()?;
    let before = (fx.pull(PARAMS_BUF)?, fx.pull(KR)?);
    let mut rows: Vec<RowsRow> = Vec::new();
    for (label, text, edit) in [
        (
            "m 0",
            "attn_prep_rows: m:",
            (|fx: &mut RowsFx| fx.shape.m = 0) as fn(&mut RowsFx),
        ),
        ("m 17", "attn_prep_rows: m:", |fx| {
            fx.shape.m = MAX_DECODE_ROWS + 1
        }),
        ("m above the grid bound", "attn_prep_rows: m:", |fx| {
            fx.shape.m = MAX_TOKENS
        }),
        ("cells below m", "attn_prep_rows: rows:", |fx| {
            fx.shape.rows = 1
        }),
        ("n_rot not a power of two", "attn_prep_rows: n_rot:", |fx| {
            fx.shape.n_rot = 96
        }),
        ("ld below the row width", "attn_prep_rows: ld:", |fx| {
            fx.shape.ld -= 1
        }),
        ("admit_pos + m > cells", "the step needs positions", |fx| {
            fx.admit = fx.shape.rows
        }),
        ("eps 0", "eps:", |fx| fx.rope.eps = 0.0),
        ("k_rows short", "CUDA k_rows range holds", |fx| {
            fx.slots[KR].2 -= 4
        }),
        ("v_rows short", "CUDA v_rows range holds", |fx| {
            fx.slots[VR].2 -= 4
        }),
        ("k_rows at +4", "CUDA k_rows range starts at offset", |fx| {
            fx.slots[KR].1 += 4
        }),
        ("v_rows at +4", "CUDA v_rows range starts at offset", |fx| {
            fx.slots[VR].1 += 4
        }),
        ("q short", "CUDA q range holds", |fx| fx.slots[Q].2 -= 4),
        ("pos short", "CUDA pos range holds", |fx| {
            fx.slots[POS].2 -= 2
        }),
        ("k_rows inside q", "q and k_rows ranges overlap", |fx| {
            fx.slots[POS] = (7, 0, 4);
            fx.slots[STATUS] = (8, 0, 4);
            fx.slots[KR] = (fx.base[Q].0, fx.base[Q].1, fx.base[KR].2);
        }),
        (
            "k_rows inside proj",
            "k_rows and proj ranges overlap",
            |fx| {
                fx.slots[POS] = (7, 0, 4);
                fx.slots[STATUS] = (8, 0, 4);
                fx.slots[KR] = (fx.base[PROJ].0, 0, fx.base[KR].2);
            },
        ),
        (
            "k_rows over status",
            "k_rows and status ranges overlap",
            |fx| {
                fx.slots[POS] = (7, 0, 4);
                fx.slots[STATUS] = (8, 0, 4);
                fx.slots[KR] = (8, 0, fx.base[KR].2);
            },
        ),
        ("v_rows inside q", "q and v_rows ranges overlap", |fx| {
            fx.slots[POS] = (7, 0, 4);
            fx.slots[STATUS] = (8, 0, 4);
            fx.slots[VR] = (fx.base[Q].0, fx.base[Q].1, fx.base[VR].2);
        }),
        (
            "k_rows on v_rows",
            "k_rows and v_rows ranges overlap",
            |fx| {
                fx.slots[KR] = (fx.base[VR].0, fx.base[VR].1, fx.base[KR].2);
            },
        ),
        (
            "v_rows inside proj",
            "v_rows and proj ranges overlap",
            |fx| {
                fx.slots[POS] = (7, 0, 4);
                fx.slots[STATUS] = (8, 0, 4);
                fx.slots[VR] = (fx.base[PROJ].0, 0, fx.base[VR].2);
            },
        ),
        (
            "v_rows over status",
            "v_rows and status ranges overlap",
            |fx| {
                fx.slots[POS] = (7, 0, 4);
                fx.slots[STATUS] = (8, 0, 4);
                fx.slots[VR] = (8, 0, fx.base[VR].2);
            },
        ),
        ("inv_freq inside q", "q and inv_freq ranges overlap", |fx| {
            fx.slots[INV] = (fx.base[Q].0, fx.base[Q].1, fx.shape.n_rot / 2 * 4);
        }),
        (
            "inv_freq over status",
            "status and inv_freq ranges overlap",
            |fx| {
                fx.slots[INV] = (fx.base[STATUS].0, fx.base[STATUS].1, fx.shape.n_rot / 2 * 4);
            },
        ),
    ] {
        rows.push((label, text, edit));
    }
    let saved = (fx.base, fx.shape, fx.rope, fx.admit);
    let mut refused = Vec::new();
    for (label, text, edit) in rows {
        edit(&mut fx);
        refused.push((label, text, fx.run_rows()));
        (fx.slots, fx.shape, fx.rope, fx.admit) = saved;
    }
    let after = (fx.pull(PARAMS_BUF)?, fx.pull(KR)?);
    fx.run_rows()?;
    fx.slots[INV] = (8, 16, fx.shape.n_rot / 2 * 4);
    fx.run_rows()?;
    fx.slots[INV] = fx.base[INV];
    Ok(RowsCOut {
        before,
        after,
        refused,
    })
}

// ------------------------------------------------------------- T10 of the rows entry

/// Restores every mutable buffer of the rows fixture to its initial image with the position word
/// set to `word`. The host writes happen outside any capture window.
fn reset_rows_to(fx: &RowsFx, word: i32) -> Result<(), EngError> {
    let s = fx.shape;
    let rows = vec![SENT; fx.bufs[KR].bytes()];
    let q = vec![Q_FILL; q_bytes(s.m, s.n_head, s.head_dim)];
    let block = params_block(word, 0).to_vec();
    let stream = &fx.rig.stream;
    fx.bufs[KR].write_at(stream, 0, &rows)?;
    fx.bufs[VR].write_at(stream, 0, &rows)?;
    fx.bufs[Q].write_at(stream, 0, &q)?;
    fx.bufs[PARAMS_BUF].write_at(stream, 0, &block)?;
    Ok(())
}

struct RowsCaptureOut {
    nodes: usize,
    eager: Vec<[Vec<u8>; 4]>,
    replayed: Vec<[Vec<u8>; 4]>,
}

/// T10 tests the decode shape m = 1 with the rows entry captured in a graph. Replays with a
/// rewritten position word match the eager rows launch at that position byte for byte (q, both
/// rows buffers, the step block).
#[test]
fn attn_prep_rows_inside_a_capture_equals_eager() {
    if !testkit::device_present("attn_prep_rows_inside_a_capture_equals_eager") {
        return;
    }
    let words = [5, 77, 4090];
    let out = rows_capture_phase(&words).expect("the rows capture phase");
    assert_eq!(out.nodes, 1, "the rows graph holds one kernel");
    for (case, &word) in words.iter().enumerate() {
        for (at, name) in [
            (0, "q"),
            (1, "the k rows"),
            (2, "the v rows"),
            (3, "the step block"),
        ] {
            assert_eq!(
                out.replayed[case][at], out.eager[case][at],
                "word {word}: {name} differs from the eager rows launch"
            );
        }
    }
}

/// Capture phase of rows T10 (the isolation split). It runs eager rows launches for each word on
/// fresh fixtures, then replays one captured graph at each word after a reset. The eager fixtures
/// share the captured fixture's data. RowsFx seeds data by the word, so these fixtures keep the
/// base word's seed and rewrite only the position word. This matches fp16 T10's eager_prep_bytes.
/// The warm launch loads the rows instance's module, which capture forbids.
fn rows_capture_phase(words: &[i32; 3]) -> Result<RowsCaptureOut, EngError> {
    let (m, cells) = (1usize, 4200usize);
    let mut eager = Vec::new();
    for &word in words {
        let mut fx = RowsFx::new(m, cells, words[0], 0, 0);
        fx.admit = usize::try_from(word).unwrap_or(0);
        let block = params_block(word, 0).to_vec();
        fx.bufs[PARAMS_BUF].write_at(&fx.rig.stream, 0, &block)?;
        fx.run_rows()?;
        eager.push([
            fx.pull(Q)?,
            fx.pull(KR)?,
            fx.pull(VR)?,
            fx.pull(PARAMS_BUF)?,
        ]);
    }
    let fx = RowsFx::new(m, cells, words[0], 0, 0);
    fx.run_rows()?;
    reset_rows_to(&fx, words[0])?;
    let (graph, ()) = fx
        .rig
        .ctx
        .capture(&fx.rig.stream, no_pins(), || fx.attempt(None))?;
    let nodes = graph.nodes();
    let mut replayed = Vec::new();
    for &word in words {
        reset_rows_to(&fx, word)?;
        graph.launch(&fx.rig.stream)?;
        replayed.push([
            fx.pull(Q)?,
            fx.pull(KR)?,
            fx.pull(VR)?,
            fx.pull(PARAMS_BUF)?,
        ]);
    }
    Ok(RowsCaptureOut {
        nodes,
        eager,
        replayed,
    })
}

/// Checks generalized `attn_prep_rows` for `head_dim = 128`, `has_gate = false`, and both
/// `n_rot = 0` (Flint global NoPE) and `n_rot = 128` (RoPE). Includes the device-side bounds poison
/// guard (`StepParams.status` mask 4).
#[test]
fn attn_prep_rows_supports_d128_ungated_and_nope() {
    if !testkit::device_present("attn_prep_rows_supports_d128_ungated_and_nope") {
        return;
    }
    let ctx = crate::kernels::cuda::CudaContext::new().expect("open CUDA 0");
    let stream = ctx.stream().expect("create stream");

    let (m, n_head, n_kv_head, head_dim, cells) = (2usize, 8usize, 2usize, 128usize, 64usize);
    let has_gate = false;
    let ld = row_width_for(n_head, n_kv_head, head_dim, has_gate);
    let eps = 1e-6f32;
    let rope_base = 10_000.0f32;

    let synth = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
            })
            .collect()
    };
    let to_bytes = |xs: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &v in xs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let from_bytes = |bs: &[u8]| -> Vec<f32> {
        bs.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };

    let proj_h = synth(m * ld, 0xA11CE);
    let qn_h = synth(head_dim, 0xB0B0);
    let kn_h = synth(head_dim, 0xCAFE);
    let d_proj = ctx.upload(&to_bytes(&proj_h)).unwrap();
    let d_qn = ctx.upload(&to_bytes(&qn_h)).unwrap();
    let d_kn = ctx.upload(&to_bytes(&kn_h)).unwrap();
    let d_q = ctx.allocate(q_bytes(m, n_head, head_dim)).unwrap();
    let d_kr = ctx.allocate(rows_bytes(m, n_kv_head, head_dim)).unwrap();
    let d_vr = ctx.allocate(rows_bytes(m, n_kv_head, head_dim)).unwrap();
    let d_params = ctx.upload(&params_block(7, 0)).unwrap();

    for &n_rot in &[0usize, 128usize] {
        ctx.attn_prep_rows(
            &stream,
            AttnPrepRowsCall {
                shape: AttnPrepShape {
                    m,
                    n_head,
                    n_kv_head,
                    head_dim,
                    n_rot,
                    has_gate,
                    slot: SlotMode::Position,
                    rows: cells,
                    ld,
                },
                rope: RopeParams { eps, rope_base },
                admit_pos: 7,
                proj: d_proj.range(0, d_proj.bytes()).unwrap(),
                norms: Some((
                    d_qn.range(0, d_qn.bytes()).unwrap(),
                    d_kn.range(0, d_kn.bytes()).unwrap(),
                )),
                k_rows: d_kr.range(0, d_kr.bytes()).unwrap(),
                v_rows: d_vr.range(0, d_vr.bytes()).unwrap(),
                q: d_q.range(0, d_q.bytes()).unwrap(),
                pos: d_params.range(OFFSET_POS, 4).unwrap(),
                status: d_params.range(OFFSET_STATUS, 4).unwrap(),
                inv_freq: None,
            },
        )
        .unwrap();
        stream.synchronize().unwrap();

        let mut qb = vec![0u8; d_q.bytes()];
        let mut kb = vec![0u8; d_kr.bytes()];
        let mut vb = vec![0u8; d_vr.bytes()];
        let mut pb = vec![0u8; d_params.bytes()];
        ctx.download(&d_q, &mut qb).unwrap();
        ctx.download(&d_kr, &mut kb).unwrap();
        ctx.download(&d_vr, &mut vb).unwrap();
        ctx.download(&d_params, &mut pb).unwrap();
        assert_eq!(
            i32::from_le_bytes(pb[OFFSET_STATUS..OFFSET_STATUS + 4].try_into().unwrap()),
            0
        );

        let q_got = from_bytes(&qb);
        let k_got = from_bytes(&kb);
        let v_got = from_bytes(&vb);

        // Verify exact CPU reference for RMSNorm + optional NEOX RoPE (skipped for n_rot == 0).
        let kv_base = n_head * head_dim;
        for t in 0..m {
            let pos = 7 + t;
            let row = &proj_h[t * ld..t * ld + ld];
            for h in 0..n_head {
                let src = &row[h * head_dim..(h + 1) * head_dim];
                let ss: f64 = src.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                let rstd = 1.0f64 / (ss / (head_dim as f64) + f64::from(eps)).sqrt();
                let normed: Vec<f64> = (0..head_dim)
                    .map(|d| f64::from(src[d]) * rstd * f64::from(qn_h[d]))
                    .collect();
                for d in 0..head_dim {
                    let expected = if n_rot > 0 && d < n_rot {
                        let half = n_rot / 2;
                        let i = d % half;
                        let freq = f64::from(rope_base).powf(-2.0 * (i as f64) / (n_rot as f64));
                        let theta = (pos as f64) * freq;
                        let (sn, cs) = theta.sin_cos();
                        if d < half {
                            normed[d] * cs - normed[d + half] * sn
                        } else {
                            normed[d - half] * sn + normed[d] * cs
                        }
                    } else {
                        normed[d]
                    };
                    let got = f64::from(q_got[(t * n_head + h) * head_dim + d]);
                    assert!(
                        (got - expected).abs() <= 1e-5,
                        "n_rot={n_rot} q[{t},{h},{d}]: got={got} expected={expected}"
                    );
                }
            }
            for kh in 0..n_kv_head {
                let src = &row[kv_base + kh * head_dim..kv_base + (kh + 1) * head_dim];
                let ss: f64 = src.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                let rstd = 1.0f64 / (ss / (head_dim as f64) + f64::from(eps)).sqrt();
                let normed: Vec<f64> = (0..head_dim)
                    .map(|d| f64::from(src[d]) * rstd * f64::from(kn_h[d]))
                    .collect();
                for d in 0..head_dim {
                    let expected = if n_rot > 0 && d < n_rot {
                        let half = n_rot / 2;
                        let i = d % half;
                        let freq = f64::from(rope_base).powf(-2.0 * (i as f64) / (n_rot as f64));
                        let theta = (pos as f64) * freq;
                        let (sn, cs) = theta.sin_cos();
                        if d < half {
                            normed[d] * cs - normed[d + half] * sn
                        } else {
                            normed[d - half] * sn + normed[d] * cs
                        }
                    } else {
                        normed[d]
                    };
                    let got = f64::from(k_got[(t * n_kv_head + kh) * head_dim + d]);
                    assert!(
                        (got - expected).abs() <= 1e-5,
                        "n_rot={n_rot} k[{t},{kh},{d}]: got={got} expected={expected}"
                    );
                }
                let v_src = &row[kv_base + (n_kv_head + kh) * head_dim
                    ..kv_base + (n_kv_head + kh + 1) * head_dim];
                let v_dst =
                    &v_got[(t * n_kv_head + kh) * head_dim..(t * n_kv_head + kh + 1) * head_dim];
                assert_eq!(v_dst, v_src, "n_rot={n_rot} v must copy verbatim");
            }
        }
    }

    // Negative control: out-of-range device pos triggers status mask 4 and NaN q.
    d_params
        .write_at(&stream, 0, &params_block(cells as i32, 0))
        .unwrap();
    ctx.attn_prep_rows(
        &stream,
        AttnPrepRowsCall {
            shape: AttnPrepShape {
                m,
                n_head,
                n_kv_head,
                head_dim,
                n_rot: 0,
                has_gate,
                slot: SlotMode::Position,
                rows: cells,
                ld,
            },
            rope: RopeParams { eps, rope_base },
            admit_pos: 0,
            proj: d_proj.range(0, d_proj.bytes()).unwrap(),
            norms: None,
            k_rows: d_kr.range(0, d_kr.bytes()).unwrap(),
            v_rows: d_vr.range(0, d_vr.bytes()).unwrap(),
            q: d_q.range(0, d_q.bytes()).unwrap(),
            pos: d_params.range(OFFSET_POS, 4).unwrap(),
            status: d_params.range(OFFSET_STATUS, 4).unwrap(),
            inv_freq: None,
        },
    )
    .unwrap();
    stream.synchronize().unwrap();
    let mut pb = vec![0u8; d_params.bytes()];
    let mut qb = vec![0u8; d_q.bytes()];
    ctx.download(&d_params, &mut pb).unwrap();
    ctx.download(&d_q, &mut qb).unwrap();
    assert_eq!(
        i32::from_le_bytes(pb[OFFSET_STATUS..OFFSET_STATUS + 4].try_into().unwrap()) & 4,
        4
    );
    assert!(from_bytes(&qb).iter().all(|v| v.is_nan()));
    testkit::record_gpu_passed("attn_prep_rows_supports_d128_ungated_and_nope");
}

/// Checks that `attn_prep_f32_cache` writes bit-identical f32 rows to `attn_prep_rows` at
/// `*pos + t` across `has_gate` / `norms` / `n_rot` combinations and leaves untouched rows
/// intact. It also replays inside CUDA Graph capture across positions and poisons `q` plus status
/// mask 4 on bad `*pos`. It refuses short, overlapping, or unaligned cache ranges without
/// latching `TERMINAL`.
#[test]
fn attn_prep_f32_cache_writes_at_device_pos_captures_and_refuses_short_cache() {
    if !testkit::device_present(
        "attn_prep_f32_cache_writes_at_device_pos_captures_and_refuses_short_cache",
    ) {
        return;
    }
    let ctx = crate::kernels::cuda::CudaContext::new().expect("open CUDA 0");
    let stream = ctx.stream().expect("create stream");
    let (n_head, n_kv_head, head_dim, cells) = (8usize, 2usize, 128usize, 16usize);
    let row_b = rows_bytes(1, n_kv_head, head_dim);
    let cache_b = rows_bytes(cells, n_kv_head, head_dim);
    let to_bytes = |xs: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &v in xs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let from_bytes = |bs: &[u8]| -> Vec<f32> {
        bs.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    let synth = |len: usize, seed: u64| -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
            })
            .collect()
    };

    for &(m, has_gate, use_norms, n_rot, pos) in &[
        (2usize, false, true, 128usize, 5i32),
        (1usize, true, true, 128usize, 7i32),
        (2usize, false, false, 0usize, 11i32),
    ] {
        let ld = row_width_for(n_head, n_kv_head, head_dim, has_gate);
        let shape = AttnPrepShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            n_rot,
            has_gate,
            slot: SlotMode::Position,
            rows: cells,
            ld,
        };
        let rope = RopeParams {
            eps: 1e-6,
            rope_base: 10_000.0,
        };
        let d_proj = ctx.upload(&to_bytes(&synth(m * ld, 0x1234))).unwrap();
        let d_qn = ctx.upload(&to_bytes(&synth(head_dim, 0x5678))).unwrap();
        let d_kn = ctx.upload(&to_bytes(&synth(head_dim, 0x9ABC))).unwrap();
        let d_q_ref = ctx.allocate(q_bytes(m, n_head, head_dim)).unwrap();
        let d_q_got = ctx.allocate(q_bytes(m, n_head, head_dim)).unwrap();
        let d_kr = ctx.allocate(rows_bytes(m, n_kv_head, head_dim)).unwrap();
        let d_vr = ctx.allocate(rows_bytes(m, n_kv_head, head_dim)).unwrap();
        let d_kc = ctx.upload(&vec![0xAAu8; cache_b]).unwrap();
        let d_vc = ctx.upload(&vec![0xAAu8; cache_b]).unwrap();
        let d_params = ctx.upload(&params_block(pos, 0)).unwrap();
        let norms = || -> Result<Option<(_, _)>, EngError> {
            Ok(use_norms.then_some((d_qn.range(0, head_dim * 4)?, d_kn.range(0, head_dim * 4)?)))
        };

        ctx.attn_prep_rows(
            &stream,
            AttnPrepRowsCall {
                shape,
                rope,
                admit_pos: pos as usize,
                proj: d_proj.range(0, d_proj.bytes()).unwrap(),
                norms: norms().unwrap(),
                k_rows: d_kr.range(0, d_kr.bytes()).unwrap(),
                v_rows: d_vr.range(0, d_vr.bytes()).unwrap(),
                q: d_q_ref.range(0, d_q_ref.bytes()).unwrap(),
                pos: d_params.range(OFFSET_POS, 4).unwrap(),
                status: d_params.range(OFFSET_STATUS, 4).unwrap(),
                inv_freq: None,
            },
        )
        .unwrap();
        ctx.attn_prep_f32_cache(
            &stream,
            AttnPrepRowsCall {
                shape,
                rope,
                admit_pos: pos as usize,
                proj: d_proj.range(0, d_proj.bytes()).unwrap(),
                norms: norms().unwrap(),
                k_rows: d_kc.range(0, cache_b).unwrap(),
                v_rows: d_vc.range(0, cache_b).unwrap(),
                q: d_q_got.range(0, d_q_got.bytes()).unwrap(),
                pos: d_params.range(OFFSET_POS, 4).unwrap(),
                status: d_params.range(OFFSET_STATUS, 4).unwrap(),
                inv_freq: None,
            },
        )
        .unwrap();
        stream.synchronize().unwrap();
        let mut q_ref = vec![0u8; d_q_ref.bytes()];
        let mut q_got = vec![0u8; d_q_got.bytes()];
        let mut kr = vec![0u8; d_kr.bytes()];
        let mut vr = vec![0u8; d_vr.bytes()];
        let mut kc = vec![0u8; cache_b];
        let mut vc = vec![0u8; cache_b];
        ctx.download(&d_q_ref, &mut q_ref).unwrap();
        ctx.download(&d_q_got, &mut q_got).unwrap();
        ctx.download(&d_kr, &mut kr).unwrap();
        ctx.download(&d_vr, &mut vr).unwrap();
        ctx.download(&d_kc, &mut kc).unwrap();
        ctx.download(&d_vc, &mut vc).unwrap();
        assert_eq!(q_got, q_ref);
        let start = pos as usize * row_b;
        assert_eq!(&kc[start..start + kr.len()], &kr[..]);
        assert_eq!(&vc[start..start + vr.len()], &vr[..]);
        assert!(kc[..start].iter().all(|&b| b == 0xAA));
        assert!(kc[start + kr.len()..].iter().all(|&b| b == 0xAA));
        assert!(vc[..start].iter().all(|&b| b == 0xAA));
        assert!(vc[start + vr.len()..].iter().all(|&b| b == 0xAA));
    }

    // Graph capture replay at [0, 5, 11], poison guards at [-1, cells], and host refusals.
    let m = 1usize;
    let ld = row_width_for(n_head, n_kv_head, head_dim, true);
    let shape = AttnPrepShape {
        m,
        n_head,
        n_kv_head,
        head_dim,
        n_rot: 128,
        has_gate: true,
        slot: SlotMode::Position,
        rows: cells,
        ld,
    };
    let rope = RopeParams {
        eps: 1e-6,
        rope_base: 10_000.0,
    };
    let d_proj = ctx.upload(&to_bytes(&synth(ld, 0x777))).unwrap();
    let d_qn = ctx.upload(&to_bytes(&synth(head_dim, 0x888))).unwrap();
    let d_kn = ctx.upload(&to_bytes(&synth(head_dim, 0x999))).unwrap();
    let d_q = ctx.allocate(q_bytes(m, n_head, head_dim)).unwrap();
    let d_kc = ctx.upload(&vec![0xAAu8; cache_b]).unwrap();
    let d_vc = ctx.upload(&vec![0xAAu8; cache_b]).unwrap();
    let d_params = ctx.upload(&params_block(0, 0)).unwrap();
    let call_at =
        |admit_pos: usize, kc: &DeviceBuffer, vc: &DeviceBuffer, status_buf: &DeviceBuffer| {
            ctx.attn_prep_f32_cache(
                &stream,
                AttnPrepRowsCall {
                    shape,
                    rope,
                    admit_pos,
                    proj: d_proj.range(0, d_proj.bytes()).unwrap(),
                    norms: Some((
                        d_qn.range(0, head_dim * 4).unwrap(),
                        d_kn.range(0, head_dim * 4).unwrap(),
                    )),
                    k_rows: kc.range(0, kc.bytes()).unwrap(),
                    v_rows: vc.range(0, vc.bytes()).unwrap(),
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    pos: d_params.range(OFFSET_POS, 4).unwrap(),
                    status: status_buf.range(OFFSET_STATUS, 4).unwrap(),
                    inv_freq: None,
                },
            )
        };
    call_at(0, &d_kc, &d_vc, &d_params).unwrap();
    stream.synchronize().unwrap();
    let (graph, ()) = ctx
        .capture(&stream, no_pins(), || call_at(0, &d_kc, &d_vc, &d_params))
        .unwrap();
    assert_eq!(graph.nodes(), 1);
    d_kc.write_at(&stream, 0, &vec![0xAAu8; cache_b]).unwrap();
    d_vc.write_at(&stream, 0, &vec![0xAAu8; cache_b]).unwrap();
    for &p in &[0i32, 5, 11] {
        d_kc.write_at(&stream, 0, &vec![0xAAu8; cache_b]).unwrap();
        d_vc.write_at(&stream, 0, &vec![0xAAu8; cache_b]).unwrap();
        d_params.write_at(&stream, 0, &params_block(p, 0)).unwrap();
        graph.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let mut kc = vec![0u8; cache_b];
        let mut vc = vec![0u8; cache_b];
        ctx.download(&d_kc, &mut kc).unwrap();
        ctx.download(&d_vc, &mut vc).unwrap();
        let start = p as usize * row_b;
        let end = start + row_b;
        assert!(kc[start..end].iter().any(|&b| b != 0xAA));
        assert!(vc[start..end].iter().any(|&b| b != 0xAA));
        assert!(kc[..start].iter().all(|&b| b == 0xAA));
        assert!(kc[end..].iter().all(|&b| b == 0xAA));
        assert!(vc[..start].iter().all(|&b| b == 0xAA));
        assert!(vc[end..].iter().all(|&b| b == 0xAA));
    }
    for &bad_pos in &[-1i32, cells as i32] {
        d_kc.write_at(&stream, 0, &vec![0xAAu8; cache_b]).unwrap();
        d_vc.write_at(&stream, 0, &vec![0xAAu8; cache_b]).unwrap();
        d_params
            .write_at(&stream, 0, &params_block(bad_pos, 0))
            .unwrap();
        call_at(0, &d_kc, &d_vc, &d_params).unwrap();
        stream.synchronize().unwrap();
        let mut pb = vec![0u8; d_params.bytes()];
        let mut qb = vec![0u8; d_q.bytes()];
        let mut kc = vec![0u8; cache_b];
        let mut vc = vec![0u8; cache_b];
        ctx.download(&d_params, &mut pb).unwrap();
        ctx.download(&d_q, &mut qb).unwrap();
        ctx.download(&d_kc, &mut kc).unwrap();
        ctx.download(&d_vc, &mut vc).unwrap();
        assert_eq!(rows_status_word(&pb) & 4, 4);
        assert!(from_bytes(&qb).iter().all(|v| v.is_nan()));
        assert!(kc.iter().all(|&b| b == 0xAA));
        assert!(vc.iter().all(|&b| b == 0xAA));
    }

    let d_short = ctx.allocate(row_b).unwrap();
    assert!(matches!(
        call_at(0, &d_short, &d_vc, &d_params),
        Err(EngError::BadRequest(_))
    ));
    let d_status_in_cache = d_kc.range(cache_b - 4, 4).unwrap();
    let overlap = ctx.attn_prep_f32_cache(
        &stream,
        AttnPrepRowsCall {
            shape,
            rope,
            admit_pos: 0,
            proj: d_proj.range(0, d_proj.bytes()).unwrap(),
            norms: Some((
                d_qn.range(0, head_dim * 4).unwrap(),
                d_kn.range(0, head_dim * 4).unwrap(),
            )),
            k_rows: d_kc.range(0, cache_b).unwrap(),
            v_rows: d_vc.range(0, cache_b).unwrap(),
            q: d_q.range(0, d_q.bytes()).unwrap(),
            pos: d_params.range(OFFSET_POS, 4).unwrap(),
            status: d_status_in_cache,
            inv_freq: None,
        },
    );
    assert!(matches!(overlap, Err(EngError::BadRequest(_))));
    ctx.ensure_usable().unwrap();
    testkit::record_gpu_passed(
        "attn_prep_f32_cache_writes_at_device_pos_captures_and_refuses_short_cache",
    );
}
