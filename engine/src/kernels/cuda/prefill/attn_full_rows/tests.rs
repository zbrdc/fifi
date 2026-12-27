use super::{
    AttnFullRowsCall, AttnFullRowsNeeds, AttnFullRowsShape, GROUPS, HEAD_DIMS,
    attn_full_rows_needs, check_shape,
};
use crate::EngError;
use crate::kernels::cuda::testkit::Rng;
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

/// Bytes before every range and after every extent, filled so that a stray byte shows.
const PAD: usize = 256;
const SLACK: usize = 4_096;
const FILL: u8 = 0xff;
/// The graded bound: `|kernel - reference| <= FULL0 * sum_j p_j |v_j|` for every output.
const FULL0: f64 = 1.0 / 8_192.0;

/// Buffer indexes of the rig.
const Q: usize = 0;
const GATE: usize = 1;
const K: usize = 2;
const V: usize = 3;
const OUT: usize = 4;

/// The SenseNova-Decision-4B attention shape at `m` rows: 16 query heads over 4 kv heads of
/// 256 lanes. The q rows are 4,096 wide (the `attn_prep_chunk` output). The k and v rows are
/// 1,024 wide. The gate of head `h` sits at column `(2h + 1) * 256` of the 10,240-wide
/// projection row. The out rows are 4,096 wide.
fn decision(m: usize) -> AttnFullRowsShape {
    AttnFullRowsShape {
        m,
        n_head: 16,
        n_kv_head: 4,
        head_dim: 256,
        q_off: 0,
        gate_off: 256,
        gate_step: 512,
        k_off: 0,
        v_off: 0,
        out_off: 0,
        ld_q: 4_096,
        ld_gate: 10_240,
        ld_k: 1_024,
        ld_v: 1_024,
        ld_out: 4_096,
    }
}

/// A shape of `m` rows with `head_dim`-lane heads and every row exactly wide enough: the
/// gates head behind head.
fn plain(m: usize, n_head: usize, n_kv_head: usize, head_dim: usize) -> AttnFullRowsShape {
    AttnFullRowsShape {
        m,
        n_head,
        n_kv_head,
        head_dim,
        q_off: 0,
        gate_off: 0,
        gate_step: head_dim,
        k_off: 0,
        v_off: 0,
        out_off: 0,
        ld_q: n_head * head_dim,
        ld_gate: n_head * head_dim,
        ld_k: n_kv_head * head_dim,
        ld_v: n_kv_head * head_dim,
        ld_out: n_head * head_dim,
    }
}

/// `shape` with the fields `set` replaces.
fn with(shape: &AttnFullRowsShape, set: impl FnOnce(&mut AttnFullRowsShape)) -> AttnFullRowsShape {
    let mut next = *shape;
    set(&mut next);
    next
}

fn needs(shape: &AttnFullRowsShape) -> Result<AttnFullRowsNeeds, EngError> {
    attn_full_rows_needs(shape)
        .ok_or_else(|| EngError::BadRequest("the test shape overflows".to_owned()))
}

/// The shapes graded, each with its gate flag and its scale. They cover both head dimensions,
/// all five groups and one row. They also cover out columns that the kernel must leave alone,
/// and a large scale for a peaked softmax.
fn cases() -> Vec<(AttnFullRowsShape, bool, f32)> {
    vec![
        (decision(37), true, 0.0625),
        (decision(1), true, 0.0625),
        (
            with(&decision(9), |s| {
                s.out_off = 4;
                s.ld_out = 4_104;
            }),
            true,
            0.0625,
        ),
        (plain(5, 8, 2, 128), false, 0.088),
        // Gates 256 apart in 2,048-wide rows: a lane of each gate row stays unread.
        (
            with(&plain(5, 8, 2, 128), |s| {
                s.gate_step = 256;
                s.ld_gate = 2_048;
            }),
            true,
            0.088,
        ),
        (plain(9, 16, 1, 256), true, 4.0),
        (plain(3, 2, 1, 128), false, 0.088),
        (plain(64, 16, 2, 128), true, 0.5),
    ]
}

/// A value uniform in `[-limit, limit)`.
fn uniform(rng: &mut Rng, limit: f64) -> f32 {
    ((rng.unit() * 2.0 - 1.0) * limit) as f32
}

fn le(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `count` values uniform in `[-limit, limit)`.
fn uniform_values(rng: &mut Rng, count: usize, limit: f64) -> Vec<f32> {
    (0..count).map(|_| uniform(rng, limit)).collect()
}

/// The bytes of one input buffer: PAD and SLACK bytes of NaN around `values`.
fn input_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = le(&vec![f32::NAN; PAD / 4]);
    bytes.extend(le(values));
    bytes.extend(le(&vec![f32::NAN; SLACK / 4]));
    bytes
}

/// One context and stream, the q, gate, k, v and out buffers, the host copies of the inputs,
/// and the shape. Every buffer holds PAD bytes, then the extent, then SLACK bytes.
struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
    bufs: Vec<DeviceBuffer>,
    shape: AttnFullRowsShape,
    scale: f32,
    /// `true`: the call passes the gate buffer. `false`: the call passes `None`.
    gated: bool,
    q: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Rig {
    fn new(
        shape: AttnFullRowsShape,
        scale: f32,
        gated: bool,
        rng: &mut Rng,
    ) -> Result<Self, EngError> {
        let need = needs(&shape)?;
        let rows = shape.m;
        let q = uniform_values(rng, rows * shape.ld_q, 1.0);
        let gate = uniform_values(rng, rows * shape.ld_gate, 4.0);
        let k = uniform_values(rng, rows * shape.ld_k, 1.0);
        let v = uniform_values(rng, rows * shape.ld_v, 1.0);
        let ctx = CudaContext::new()?;
        let stream = ctx.stream()?;
        let bufs = vec![
            ctx.upload(&input_bytes(&q))?,
            ctx.upload(&input_bytes(&gate))?,
            ctx.upload(&input_bytes(&k))?,
            ctx.upload(&input_bytes(&v))?,
            ctx.upload(&vec![FILL; PAD + need.out + SLACK])?,
        ];
        Ok(Self {
            ctx,
            stream,
            bufs,
            shape,
            scale,
            gated,
            q,
            gate,
            k,
            v,
        })
    }

    /// The five ranges at offset PAD, each as long as its extent: q, gate, k, v, out.
    fn ranges(&self) -> Result<[DeviceRange<'_>; 5], EngError> {
        let need = needs(&self.shape)?;
        let range = |buffer: usize, bytes: usize| self.bufs[buffer].range(PAD, bytes);
        Ok([
            range(Q, need.q)?,
            range(GATE, need.gate)?,
            range(K, need.k)?,
            range(V, need.v)?,
            range(OUT, need.out)?,
        ])
    }

    /// The call of this rig.
    fn call(&self) -> Result<AttnFullRowsCall<'_>, EngError> {
        let [q, gate, k, v, out] = self.ranges()?;
        Ok(AttnFullRowsCall {
            shape: self.shape,
            scale: self.scale,
            q,
            gate: self.gated.then_some(gate),
            k,
            v,
            out,
        })
    }

    fn run(&self) -> Result<(), EngError> {
        self.ctx.attn_full_rows(&self.stream, self.call()?)?;
        self.stream.synchronize()
    }

    fn out_bytes(&self) -> Result<Vec<u8>, EngError> {
        let mut out = vec![0u8; self.bufs[OUT].bytes()];
        self.ctx.download(&self.bufs[OUT], &mut out)?;
        Ok(out)
    }

    /// Resets the out buffer to FILL, runs the call again, and returns the out bytes.
    fn rerun(&self) -> Result<Vec<u8>, EngError> {
        let fill = vec![FILL; self.bufs[OUT].bytes()];
        self.bufs[OUT].write_at(&self.stream, 0, &fill)?;
        self.run()?;
        self.out_bytes()
    }

    /// The f64 two-pass reference of row `t` and query head `h`: the `head_dim` outputs and,
    /// beside each, the magnitude `sum_j p_j |v_j|` that the bound grades against.
    fn reference(&self, t: usize, h: usize) -> (Vec<f64>, Vec<f64>) {
        let s = &self.shape;
        let kh = h / (s.n_head / s.n_kv_head);
        let q = |d: usize| f64::from(self.q[t * s.ld_q + s.q_off + h * s.head_dim + d]);
        let key =
            |j: usize, d: usize| f64::from(self.k[j * s.ld_k + s.k_off + kh * s.head_dim + d]);
        let value =
            |j: usize, d: usize| f64::from(self.v[j * s.ld_v + s.v_off + kh * s.head_dim + d]);
        let scores = (0..s.m)
            .map(|j| {
                let dot: f64 = (0..s.head_dim).map(|d| q(d) * key(j, d)).sum();
                f64::from(self.scale) * dot
            })
            .collect::<Vec<f64>>();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let p = scores.iter().map(|x| (x - max).exp()).collect::<Vec<f64>>();
        let den: f64 = p.iter().sum();
        let mut out = vec![0.0; s.head_dim];
        let mut mag = vec![0.0; s.head_dim];
        for (j, &pj) in p.iter().enumerate() {
            for d in 0..s.head_dim {
                out[d] += pj * value(j, d);
                mag[d] += pj * value(j, d).abs();
            }
        }
        for d in 0..s.head_dim {
            let gate = if self.gated {
                let g = f64::from(self.gate[t * s.ld_gate + s.gate_off + h * s.gate_step + d]);
                1.0 / (1.0 + (-g).exp())
            } else {
                1.0
            };
            out[d] = out[d] / den * gate;
            mag[d] = mag[d] / den * gate;
        }
        (out, mag)
    }
}

/// The largest FULL0 ratio of a run, with its position and the number of outputs graded.
#[derive(Debug, Default, Clone, Copy)]
struct Worst {
    ratio: f64,
    at: (usize, usize, usize),
    graded: usize,
}

/// Grades every output of `out_bytes` against the reference. Fails on a non-finite output and
/// on a byte changed outside the written columns.
fn grade(rig: &Rig, need: &AttnFullRowsNeeds, out_bytes: &[u8]) -> Worst {
    let s = &rig.shape;
    let width = s.n_head * s.head_dim;
    for (i, byte) in out_bytes.iter().enumerate() {
        let column = i.saturating_sub(PAD) / 4;
        let written = i >= PAD && i < PAD + need.out && {
            let c = column % s.ld_out;
            c >= s.out_off && c < s.out_off + width
        };
        assert!(
            written || *byte == FILL,
            "byte {i} outside the written columns changed to {byte:#x}"
        );
    }
    let mut worst = Worst::default();
    for t in 0..s.m {
        for h in 0..s.n_head {
            let (out, mag) = rig.reference(t, h);
            for d in 0..s.head_dim {
                let at = PAD + (t * s.ld_out + s.out_off + h * s.head_dim + d) * 4;
                let got = f32::from_le_bytes(out_bytes[at..at + 4].try_into().unwrap());
                assert!(got.is_finite(), "output {t}/{h}/{d} is {got}");
                let ratio = (f64::from(got) - out[d]).abs() / mag[d];
                if ratio > worst.ratio {
                    worst = Worst {
                        ratio,
                        at: (t, h, d),
                        graded: worst.graded,
                    };
                }
                worst.graded += 1;
            }
        }
    }
    worst
}

fn report(what: &str, worst: &Worst) {
    eprintln!(
        "attn_full_rows {what}: worst ratio {:.4e} (2^{:.1}) at {:?} over {} outputs",
        worst.ratio,
        worst.ratio.max(f64::MIN_POSITIVE).log2(),
        worst.at,
        worst.graded
    );
}

#[test]
#[ignore = "needs a CUDA device; run by name with the device suites"]
fn attn_full_rows_matches_the_f64_reference_within_full0() {
    let mut rng = Rng::new(0x4154544e);
    for (shape, gated, scale) in cases() {
        let need = needs(&shape).unwrap();
        let rig = Rig::new(shape, scale, gated, &mut rng).unwrap();
        rig.run().unwrap();
        let out = rig.out_bytes().unwrap();
        let worst = grade(&rig, &need, &out);
        report(
            &format!(
                "m {} heads {} dim {} gated {gated}",
                shape.m, shape.n_head, shape.head_dim
            ),
            &worst,
        );
        assert!(
            worst.ratio <= FULL0,
            "m {} heads {} gated {gated}: ratio {:.4e} at {:?} above {FULL0:.4e}",
            shape.m,
            shape.n_head,
            worst.ratio,
            worst.at
        );
    }
}

#[test]
#[ignore = "needs a CUDA device; run by name with the device suites"]
fn attn_full_rows_is_deterministic() {
    let mut rng = Rng::new(0x4454524d);
    let rig = Rig::new(decision(37), 0.0625, true, &mut rng).unwrap();
    rig.run().unwrap();
    let first = rig.out_bytes().unwrap();
    let second = rig.rerun().unwrap();
    assert_eq!(first, second, "two launches of one input differ");
}

#[test]
fn attn_full_rows_needs_are_exact() {
    // (m - 1) * ld + off + width floats, times four bytes; the gate width runs to the end of
    // the last gate, 512 past the one before it.
    let shape = with(&plain(7, 16, 4, 256), |s| {
        s.q_off = 8;
        s.gate_off = 256;
        s.gate_step = 512;
        s.k_off = 4;
        s.v_off = 12;
        s.out_off = 16;
        s.ld_q = 4_100;
        s.ld_gate = 10_240;
        s.ld_k = 1_028;
        s.ld_v = 1_032;
        s.ld_out = 4_112;
    });
    let need = attn_full_rows_needs(&shape).unwrap();
    assert_eq!(
        need,
        AttnFullRowsNeeds {
            q: (6 * 4_100 + 8 + 4_096) * 4,
            gate: (6 * 10_240 + 256 + 15 * 512 + 256) * 4,
            k: (6 * 1_028 + 4 + 1_024) * 4,
            v: (6 * 1_032 + 12 + 1_024) * 4,
            out: (6 * 4_112 + 16 + 4_096) * 4,
        }
    );
    assert_eq!(attn_full_rows_needs(&plain(0, 1, 1, 128)), None);
}

#[test]
fn attn_full_rows_refuses_shapes_the_kernel_refuses() {
    let good = decision(8);
    let ints = check_shape(&good).unwrap();
    assert_eq!(
        (ints.m, ints.n_head, ints.n_kv_head, ints.head_dim),
        (8, 16, 4, 256)
    );

    let refused = |tag: &str, shape: &AttnFullRowsShape| {
        let err = check_shape(shape).expect_err(tag);
        assert!(
            matches!(err, EngError::BadRequest(ref text) if text.starts_with(&format!("attn_full_rows: {tag}: "))),
            "{tag}: {err:?}"
        );
    };
    refused("m", &plain(0, 1, 1, 128));
    refused("m", &plain(32_769, 1, 1, 128));
    refused("n_head", &plain(8, 0, 1, 128));
    refused("n_head", &plain(8, 65, 1, 128));
    refused("n_kv_head", &plain(8, 16, 0, 128));
    refused("n_kv_head", &plain(8, 16, 17, 128));
    refused("n_kv_head", &plain(8, 16, 3, 128)); // 16 / 3 leaves a remainder
    refused("n_kv_head", &plain(8, 32, 1, 128)); // group 32 has no instantiation
    refused("head_dim", &plain(8, 16, 4, 192));
    refused("head_dim", &plain(8, 16, 4, 64));
    for tag in [
        "q_off",
        "gate_off",
        "gate_step",
        "k_off",
        "v_off",
        "out_off",
    ] {
        let shape = with(&good, |s| {
            *match tag {
                "q_off" => &mut s.q_off,
                "gate_off" => &mut s.gate_off,
                "gate_step" => &mut s.gate_step,
                "k_off" => &mut s.k_off,
                "v_off" => &mut s.v_off,
                _ => &mut s.out_off,
            } += 2;
            s.ld_q += 4;
            s.ld_gate += 4;
            s.ld_k += 4;
            s.ld_v += 4;
            s.ld_out += 4;
        });
        refused(tag, &shape);
    }
    for tag in ["ld_q", "ld_gate", "ld_k", "ld_v", "ld_out"] {
        // Four below the width the row must cover, then two above a multiple of 4.
        let end = match tag {
            "ld_q" => good.q_off + good.n_head * good.head_dim,
            "ld_gate" => good.gate_off + (good.n_head - 1) * good.gate_step + good.head_dim,
            "ld_k" => good.k_off + good.n_kv_head * good.head_dim,
            "ld_v" => good.v_off + good.n_kv_head * good.head_dim,
            _ => good.out_off + good.n_head * good.head_dim,
        };
        for ld in [end - 4, end + 2] {
            let shape = with(&good, |s| {
                *match tag {
                    "ld_q" => &mut s.ld_q,
                    "ld_gate" => &mut s.ld_gate,
                    "ld_k" => &mut s.ld_k,
                    "ld_v" => &mut s.ld_v,
                    _ => &mut s.ld_out,
                } = ld;
            });
            refused(tag, &shape);
        }
    }
    // A stride that puts the last gate past the end of its row.
    refused("ld_gate", &with(&good, |s| s.gate_step = 1_024));
    // Every admitted group and head dimension passes.
    for &head_dim in &HEAD_DIMS {
        for &group in &GROUPS {
            assert!(
                check_shape(&plain(4, group, 1, head_dim)).is_ok(),
                "{group} x {head_dim}"
            );
        }
    }
}

#[test]
#[ignore = "needs a CUDA device; run by name with the device suites"]
fn attn_full_rows_refuses_short_misaligned_and_overlapping_ranges() {
    let mut rng = Rng::new(0x52465553);
    // Gate rows as wide as the out rows, so the out buffer can host an overlapping gate range.
    let shape = with(&decision(37), |s| {
        s.gate_off = 0;
        s.gate_step = 256;
        s.ld_gate = 4_096;
    });
    let rig = Rig::new(shape, 0.0625, true, &mut rng).unwrap();
    let need = needs(&shape).unwrap();
    let [q, gate, k, v, out] = rig.ranges().unwrap();
    let good = || AttnFullRowsCall {
        shape,
        scale: 0.0625,
        q,
        gate: Some(gate),
        k,
        v,
        out,
    };
    let refused = |what: &str, call: AttnFullRowsCall<'_>| {
        let err = rig.ctx.attn_full_rows(&rig.stream, call).expect_err(what);
        assert!(matches!(err, EngError::BadRequest(_)), "{what}: {err:?}");
    };

    let mut call = good();
    call.out = rig.bufs[OUT].range(PAD, need.out - 4).unwrap();
    refused("short out", call);

    let mut call = good();
    call.q = rig.bufs[Q].range(PAD, need.q - 4).unwrap();
    refused("short q", call);

    let mut call = good();
    call.out = rig.bufs[OUT].range(PAD + 2, need.out).unwrap();
    refused("misaligned out", call);

    let mut call = good();
    call.out = rig.bufs[Q].range(PAD + 16, need.out).unwrap();
    refused("out over q", call);

    let mut call = good();
    call.gate = Some(rig.bufs[OUT].range(PAD, need.gate).unwrap());
    refused("gate inside the out extent", call);

    let mut call = good();
    call.scale = f32::NAN;
    refused("not a finite scale", call);

    // Every refusal came before any native call: the backend still runs a good call.
    rig.run().unwrap();
    let out = rig.out_bytes().unwrap();
    let worst = grade(&rig, &need, &out);
    assert!(
        worst.ratio <= FULL0,
        "ratio {:.4e} at {:?}",
        worst.ratio,
        worst.at
    );
}

#[test]
#[ignore = "needs a CUDA device; run by name with the device suites"]
fn attn_full_rows_tiled_boundaries_and_scale_extremes() {
    let mut rng = Rng::new(0xB00D_A532);
    let boundary_cases = [
        // Exact Bc=32 tile boundaries and tails for both head dims (128 and 256).
        (plain(31, 4, 2, 128), false, 0.088),
        (plain(32, 4, 2, 128), true, 0.088),
        (plain(33, 4, 4, 128), true, 0.088),
        (plain(63, 8, 1, 128), false, 0.088),
        (plain(64, 4, 1, 256), true, 0.0625),
        (plain(65, 16, 4, 256), true, 0.0625),
        (decision(31), true, 0.0625),
        (decision(32), true, 0.0625),
        (decision(33), true, 0.0625),
        (decision(131), true, 0.0625),
        // Covers m=1 on D=128, mixed valid_q inside a warp (total_q % kQPerWarp != 0),
        // group=16 multi-tile on both D=128 and D=256, and non-zero offsets/wider strides.
        (plain(1, 1, 1, 128), false, 0.088),
        (plain(33, 1, 1, 256), true, 0.0625),
        (plain(33, 16, 1, 128), true, 0.088),
        (plain(33, 16, 1, 256), true, 0.0625),
        (
            with(&plain(35, 1, 1, 128), |s| {
                s.q_off = 4;
                s.k_off = 8;
                s.v_off = 12;
                s.out_off = 4;
                s.gate_off = 8;
                s.ld_q = 140;
                s.ld_k = 144;
                s.ld_v = 148;
                s.ld_out = 140;
                s.ld_gate = 144;
            }),
            true,
            0.088,
        ),
        (plain(33, 16, 2, 128), true, 0.0), // uniform weights (scale == 0.0)
        (plain(33, 16, 4, 256), true, 0.0), // uniform weights (D=256)
        (plain(33, 8, 2, 256), false, 4.0), // peaked softmax (D=256)
    ];

    for (shape, gated, scale) in boundary_cases {
        let need = needs(&shape).unwrap();
        let rig = Rig::new(shape, scale, gated, &mut rng).unwrap();
        rig.run().unwrap();
        let out = rig.out_bytes().unwrap();
        let worst = grade(&rig, &need, &out);
        report(
            &format!(
                "boundary m {} h {}/{} d {} gated {gated} scale {scale}",
                shape.m, shape.n_head, shape.n_kv_head, shape.head_dim
            ),
            &worst,
        );
        assert!(
            worst.ratio <= FULL0,
            "boundary m {} h {}/{} d {} gated {gated} scale {scale}: ratio {:.4e} at {:?} above {FULL0:.4e}",
            shape.m,
            shape.n_head,
            shape.n_kv_head,
            shape.head_dim,
            worst.ratio,
            worst.at
        );
    }

    // Determinism at multi-tile length (m = 131).
    let rig = Rig::new(decision(131), 0.0625, true, &mut rng).unwrap();
    rig.run().unwrap();
    let first = rig.out_bytes().unwrap();
    let second = rig.rerun().unwrap();
    assert_eq!(first, second, "two multi-tile launches differ");
}

#[test]
#[ignore = "needs a CUDA device; run by name with the device suites"]
fn attn_full_rows_long_context_smoke_and_timing() {
    let mut rng = Rng::new(0x4C4F_4E47);
    for m in [242usize, 735, 2048, 4096] {
        let shape = decision(m);
        let need = needs(&shape).unwrap();
        let rig = Rig::new(shape, 0.0625, true, &mut rng).unwrap();
        // Warmup launch.
        rig.run().unwrap();
        let t0 = std::time::Instant::now();
        let iters = if m <= 735 { 5 } else { 3 };
        for _ in 0..iters {
            rig.ctx
                .attn_full_rows(&rig.stream, rig.call().unwrap())
                .unwrap();
        }
        rig.stream.synchronize().unwrap();
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let out_bytes = rig.out_bytes().unwrap();
        let width = shape.n_head * shape.head_dim;
        for (i, byte) in out_bytes.iter().enumerate() {
            let column = i.saturating_sub(PAD) / 4;
            let written = i >= PAD && i < PAD + need.out && {
                let c = column % shape.ld_out;
                c >= shape.out_off && c < shape.out_off + width
            };
            assert!(
                written || *byte == FILL,
                "m={m}: byte {i} outside written columns changed to {byte:#x}"
            );
        }
        for t in [0, m / 2, m - 1] {
            for h in 0..shape.n_head {
                let base = PAD + (t * shape.ld_out + shape.out_off + h * shape.head_dim) * 4;
                for d in 0..shape.head_dim {
                    let at = base + d * 4;
                    let v = f32::from_le_bytes(out_bytes[at..at + 4].try_into().unwrap());
                    assert!(v.is_finite(), "m={m} non-finite at ({t},{h},{d}): {v}");
                }
            }
            for h in [0, shape.n_head - 1] {
                let (want, mag) = rig.reference(t, h);
                let base = PAD + (t * shape.ld_out + shape.out_off + h * shape.head_dim) * 4;
                for d in 0..shape.head_dim {
                    let at = base + d * 4;
                    let got = f32::from_le_bytes(out_bytes[at..at + 4].try_into().unwrap());
                    let ratio = (f64::from(got) - want[d]).abs() / mag[d];
                    assert!(
                        ratio <= FULL0,
                        "m={m} ({t},{h},{d}) ratio {ratio:.4e} > {FULL0:.4e}"
                    );
                }
            }
        }
        eprintln!("attn_full_rows timing (wall+sync): m={m} avg_ms={avg_ms:.3} iters={iters}");
    }
}
