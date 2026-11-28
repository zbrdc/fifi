//! Tests (3090) of `quantize_q8_1` (seam 1: the Rust wrapper against the C entry against the
//! engine's kernel). Device tests assume `--test-threads=1`.
//!
//! The kernel is built with the compiler's default arithmetic, so it is the host model of the
//! active Q8_1 block rule, operation for operation: `reference_block` restates both the default
//! scale-consistent rounded-sum rule (`FIFI_CUDA_Q8_1_ROUNDED=1`: fp16-rounded `d`, ties-to-even
//! codes, `s = d * sum(q)`) and the legacy unrounded rule (`FIFI_CUDA_Q8_1_ROUNDED=0`: IEEE `d`,
//! half-away-from-zero `round`, butterfly warp sum in xor offsets 16, 8, 4, 2, 1). The device test
//! asserts the BYTES of every block against it:
//! - the padded tail of every row is exactly zero (the kernel writes it: a value past the live
//!   width is read as 0, which gives d = 0, q = 0, s = 0), all-zero blocks are exactly zero, and
//!   nothing beyond `q8_1_bytes` is written (canaries);
//! - a column of denormals is asserted too: its half scale and half sum both round to zero, its
//!   codes are 0 under default rounded mode (127 under `FIFI_CUDA_Q8_1_ROUNDED=0`) as the model
//!   gives them, and with a zero scale they dequantize to zero.
//!
//! Not covered: a scale that overflows the half (a value above 8.3e6), NaN and Inf inputs, a
//! block whose denormal amax mixes exponents, an all-negative-zero block, and k a multiple of 512.
//!
//! Until 2026-11-28 the entry launched the vendored kernel, built with `-use_fast_math`: its f32
//! scale was up to 3 ulp from the IEEE value and its codes could differ at rounding boundaries,
//! and this test asserted invariants with a slack of 0.07 of the scale (the 0049 quantizer
//! sub-check had measured 67 percent bit equal, at most 3 ulp).

use super::{MAX_ROWS, QuantizeCall, q8_1_bytes, quantize_needs};
use crate::EngError;
use crate::kernels::cuda::resident::matvec_q::tests::{Owner, assert_bad_request};
use crate::kernels::cuda::testkit;
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream};

/// Values per row of the device test; 2080 pads to 2560, so the tail blocks probe the padding
/// rule with k % 512 != 0 and k % 32 == 0.
const K: usize = 2080;

/// The kernel's f32 warp reduction order for the stored s (xor offsets 16, 8, 4, 2, 1).
fn butterfly_sum(values: &[f32]) -> f32 {
    let mut lanes: Vec<f32> = values.to_vec();
    let mut offset = 16;
    while offset > 0 {
        let before = lanes.clone();
        for lane in 0..32 {
            lanes[lane] += before[lane ^ offset];
        }
        offset /= 2;
    }
    lanes[0]
}

/// The IEEE host reference of one 32-value block: (d half bits, s half bits, qs bytes).
fn reference_block(values: &[f32]) -> (u16, u16, [i8; 32]) {
    let amax = values
        .iter()
        .fold(0.0f32, |acc, value| acc.max(value.abs()));
    let d_raw = amax / 127.0f32;
    let d_bits = testkit::f64_to_f16_bits(d_raw as f64);
    let mut qs = [0i8; 32];
    if crate::kernels::cuda::native::resident::rounded_q8_1() {
        let d = testkit::f16_to_f32(d_bits);
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        let mut qsum = 0i32;
        for (i, value) in values.iter().enumerate() {
            let r = (value * id).round_ties_even();
            qs[i] = if r.is_nan() {
                0
            } else {
                r.clamp(-127.0, 127.0) as i8
            };
            qsum += i32::from(qs[i]);
        }
        (
            d_bits,
            testkit::f64_to_f16_bits(f64::from(d * qsum as f32)),
            qs,
        )
    } else {
        for (i, value) in values.iter().enumerate() {
            qs[i] = if amax == 0.0 {
                0
            } else {
                (value / d_raw).round() as i8
            };
        }
        (
            d_bits,
            testkit::f64_to_f16_bits(butterfly_sum(values) as f64),
            qs,
        )
    }
}

/// Parses one 36-byte `block_q8_1`: (d, s, qs).
fn parse_block(bytes: &[u8]) -> (f32, f32, [i8; 32]) {
    let d = testkit::f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
    let s = testkit::f16_to_f32(u16::from_le_bytes([bytes[2], bytes[3]]));
    let mut qs = [0i8; 32];
    for (i, q) in qs.iter_mut().enumerate() {
        *q = bytes[4 + i] as i8;
    }
    (d, s, qs)
}

#[test]
fn chunked_rows_match_single_row_and_reject_cross_chunk_overlap() {
    if !testkit::device_present("chunked_rows_match_single_row_and_reject_cross_chunk_overlap") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let k = 288;
    let qrow = q8_1_bytes(k, 1).unwrap();
    for n in [1, 8, 9, 10, 17, MAX_ROWS, MAX_ROWS + 1, MAX_ROWS * 2 + 1] {
        let x: Vec<f32> = (0..k * n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
            .collect();
        let input = testkit::upload_f32(&ctx, &x);
        let got = testkit::upload_filled(&ctx, 0xA5, n * qrow + 32);
        let want = testkit::upload_filled(&ctx, 0xA5, n * qrow + 32);
        ctx.quantize_q8_1_rows(
            &stream,
            QuantizeCall {
                x: input.range(0, k * n * 4).unwrap(),
                y: got.range(0, n * qrow).unwrap(),
                k,
                ncols: n,
            },
        )
        .unwrap();
        for i in 0..n {
            ctx.quantize_q8_1(
                &stream,
                QuantizeCall {
                    x: input.range(i * k * 4, k * 4).unwrap(),
                    y: want.range(i * qrow, qrow).unwrap(),
                    k,
                    ncols: 1,
                },
            )
            .unwrap();
        }
        assert_eq!(
            testkit::read_bytes(&ctx, &got, n * qrow + 32),
            testkit::read_bytes(&ctx, &want, n * qrow + 32),
            "{n} rows"
        );
    }
    let n = MAX_ROWS + 1;
    let x_bytes = k * n * 4;
    let shared = testkit::upload_filled(&ctx, 0xA5, x_bytes + n * qrow);
    let result = ctx.quantize_q8_1_rows(
        &stream,
        QuantizeCall {
            x: shared.range(0, x_bytes).unwrap(),
            y: shared.range(k * MAX_ROWS * 4, n * qrow).unwrap(),
            k,
            ncols: n,
        },
    );
    assert_bad_request(result, "cross-chunk overlap", "overlap");
    assert!(
        testkit::read_bytes(&ctx, &shared, x_bytes + n * qrow)
            .iter()
            .all(|b| *b == 0xA5)
    );
    let x = testkit::upload_filled(&ctx, 0, x_bytes);
    let y = testkit::upload_filled(&ctx, 0xA5, n * qrow);
    let result = ctx.quantize_q8_1_rows(
        &stream,
        QuantizeCall {
            x: x.range(0, x_bytes).unwrap(),
            y: y.range(0, n * qrow - 4).unwrap(),
            k,
            ncols: n,
        },
    );
    assert_bad_request(result, "short output", "range holds");
    assert!(
        testkit::read_bytes(&ctx, &y, n * qrow)
            .iter()
            .all(|b| *b == 0xA5)
    );
    ctx.ensure_usable().unwrap();
}

#[test]
fn q8_1_bytes_is_pure_and_exact() {
    assert_eq!(q8_1_bytes(512, 1), Some(16 * 36));
    assert_eq!(q8_1_bytes(2048, 1), Some(64 * 36));
    // k 32 pads to 512: 16 blocks, not 1.
    assert_eq!(q8_1_bytes(32, 1), Some(16 * 36));
    assert_eq!(q8_1_bytes(513, 1), Some((1024 / 32) * 36));
    assert_eq!(q8_1_bytes(512, 8), Some(16 * 36 * 8));
    assert_eq!(q8_1_bytes(0, 1), Some(0));
    assert_eq!(q8_1_bytes(usize::MAX, 8), None);
}

#[test]
fn quantize_needs_are_pure_and_exact() {
    assert_eq!(quantize_needs(2048, 2), Some((2048 * 2 * 4, 64 * 36 * 2)));
    // k 2304 pads to 2560: 80 blocks per row, not 72, on the y side only.
    assert_eq!(quantize_needs(2304, 3), Some((2304 * 3 * 4, 80 * 36 * 3)));
    assert_eq!(quantize_needs(usize::MAX / 2, 8), None);
    assert_eq!(quantize_needs(usize::MAX, 1), None);
}

#[test]
fn quantize_q8_1_matches_the_host_reference() {
    if !testkit::device_present("quantize_q8_1_matches_the_host_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream: DeviceStream = ctx.stream().expect("stream");
    let mut rng = testkit::Rng::new(0x5eed_8137);
    let ncols = 8;
    let mut columns: Vec<Vec<f32>> = Vec::with_capacity(ncols);
    for _ in 0..5 {
        columns.push((0..K).map(|_| (rng.normal() as f32) * 0.05).collect());
    }
    columns.push(vec![0.0; K]);
    let outlier = 3.7e5f32;
    columns.push(
        (0..K)
            .map(|i| if i == 1000 { outlier } else { 0.0 })
            .collect(),
    );
    let denormal = 4.2e-40f32;
    columns.push((0..K).map(|_| denormal).collect());
    let flat: Vec<f32> = columns.iter().flat_map(|c| c.iter().copied()).collect();
    let x = testkit::upload_f32(&ctx, &flat);
    let y_bytes = q8_1_bytes(K, ncols).expect("size");
    let y = testkit::upload_filled(&ctx, 0xAA, y_bytes + 64);
    ctx.quantize_q8_1(
        &stream,
        QuantizeCall {
            x: x.range(0, flat.len() * 4).expect("x range"),
            y: y.range(0, y_bytes).expect("y range"),
            k: K,
            ncols,
        },
    )
    .expect("queue the quantize");
    stream.synchronize().expect("drain");
    let bytes = testkit::read_bytes(&ctx, &y, y_bytes + 64);
    for (i, byte) in bytes[y_bytes..].iter().enumerate() {
        assert_eq!(*byte, 0xAA, "canary {i} beyond the output was written");
    }
    let blocks_per_row = q8_1_bytes(K, 1).expect("size") / 36;
    for (col, column) in columns.iter().enumerate() {
        for b in 0..blocks_per_row {
            let live = K.min((b + 1) * 32).saturating_sub(b * 32);
            let block_values: Vec<f32> = (0..32)
                .map(|i| if i < live { column[b * 32 + i] } else { 0.0 })
                .collect();
            let (d, s, qs) = parse_block(&bytes[(col * blocks_per_row + b) * 36..]);
            assert_eq!(
                (
                    testkit::f64_to_f16_bits(d as f64),
                    testkit::f64_to_f16_bits(s as f64),
                    qs
                ),
                reference_block(&block_values),
                "column {col}, block {b}"
            );
        }
    }
}

#[derive(Clone, Copy)]
enum YIn {
    Own,
    X,
}

#[derive(Clone, Copy)]
struct Spec {
    k: usize,
    ncols: usize,
    x: (usize, usize),
    y: (usize, usize),
    y_in: YIn,
    x_of: Owner,
    y_of: Owner,
    stream_of: Owner,
}

/// k 2080 pads to 2560: two columns read 2 * 2080 floats and write 2 * 80 blocks of 36 bytes.
const X_NEED: usize = 2 * 2080 * 4;
const Y_NEED: usize = 2 * 80 * 36;
const VALID: Spec = Spec {
    k: 2080,
    ncols: 2,
    x: (0, X_NEED),
    y: (0, Y_NEED),
    y_in: YIn::Own,
    x_of: Owner::Own,
    y_of: Owner::Own,
    stream_of: Owner::Own,
};

/// The rig buffers are larger than the call needs, so a case can offset, shorten or overlap a range.
const RIG_BYTES: usize = 32_768;

struct RefusalRig {
    stream: DeviceStream,
    x: DeviceBuffer,
    y: DeviceBuffer,
    ctx: CudaContext,
}

struct OtherContext {
    stream: DeviceStream,
    x: DeviceBuffer,
    y: DeviceBuffer,
    _ctx: CudaContext,
}

fn attempt(rig: &RefusalRig, other: &OtherContext, spec: Spec) -> Result<(), EngError> {
    let x_buffer = match spec.x_of {
        Owner::Own => &rig.x,
        Owner::Other => &other.x,
    };
    let y_buffer = match (spec.y_of, spec.y_in) {
        (Owner::Other, _) => &other.y,
        (Owner::Own, YIn::Own) => &rig.y,
        (Owner::Own, YIn::X) => &rig.x,
    };
    let stream = match spec.stream_of {
        Owner::Own => &rig.stream,
        Owner::Other => &other.stream,
    };
    rig.ctx.quantize_q8_1(
        stream,
        QuantizeCall {
            x: x_buffer.range(spec.x.0, spec.x.1)?,
            y: y_buffer.range(spec.y.0, spec.y.1)?,
            k: spec.k,
            ncols: spec.ncols,
        },
    )
}

#[test]
fn quantize_rejects_unsound_calls_before_launching() {
    if !testkit::device_present("quantize_rejects_unsound_calls_before_launching") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let rig = RefusalRig {
        stream: ctx.stream().expect("stream"),
        x: testkit::upload_filled(&ctx, 0, RIG_BYTES),
        y: testkit::upload_filled(&ctx, 0xAB, 16_384),
        ctx,
    };
    let other_ctx = CudaContext::new().expect("second context");
    let other = OtherContext {
        stream: other_ctx.stream().expect("stream of the other context"),
        x: testkit::upload_filled(&other_ctx, 0, RIG_BYTES),
        y: testkit::upload_filled(&other_ctx, 0xAB, 16_384),
        _ctx: other_ctx,
    };
    let cases: [(&str, &str, Spec); 15] = [
        ("k 0", "needs k as a multiple of 32", Spec { k: 0, ..VALID }),
        (
            "k 2090, off the 32 grid",
            "needs k as a multiple of 32",
            Spec { k: 2090, ..VALID },
        ),
        (
            "no columns",
            "takes 1 to 64 rows",
            Spec { ncols: 0, ..VALID },
        ),
        (
            "sixty-five columns",
            "takes 1 to 64 rows",
            Spec { ncols: 65, ..VALID },
        ),
        (
            "k that overflows the byte count",
            "size overflows",
            Spec {
                k: usize::MAX - 31,
                ..VALID
            },
        ),
        (
            "x one float short",
            "x range holds",
            Spec {
                x: (0, X_NEED - 4),
                ..VALID
            },
        ),
        (
            "x misaligned by 2",
            "x range starts at offset",
            Spec {
                x: (2, X_NEED),
                ..VALID
            },
        ),
        (
            "y one block short",
            "y range holds",
            Spec {
                y: (0, Y_NEED - 36),
                ..VALID
            },
        ),
        (
            "y unpadded: 65 blocks per column",
            "y range holds",
            Spec {
                y: (0, 2 * 65 * 36),
                ..VALID
            },
        ),
        (
            "y misaligned by 2",
            "y range starts at offset",
            Spec {
                y: (2, Y_NEED),
                ..VALID
            },
        ),
        (
            "y over x",
            "y and x ranges overlap",
            Spec {
                y: (8192, Y_NEED),
                y_in: YIn::X,
                ..VALID
            },
        ),
        (
            "y over the end of x",
            "y and x ranges overlap",
            Spec {
                y: (X_NEED - 4, Y_NEED),
                y_in: YIn::X,
                ..VALID
            },
        ),
        (
            "x of another context",
            "buffer belongs",
            Spec {
                x_of: Owner::Other,
                ..VALID
            },
        ),
        (
            "y of another context",
            "buffer belongs",
            Spec {
                y_of: Owner::Other,
                ..VALID
            },
        ),
        (
            "a stream of another context",
            "stream belongs",
            Spec {
                stream_of: Owner::Other,
                ..VALID
            },
        ),
    ];
    for (case, needle, spec) in cases {
        assert_bad_request(attempt(&rig, &other, spec), case, needle);
    }
    rig.stream.synchronize().expect("drain");
    let untouched = testkit::read_bytes(&rig.ctx, &rig.y, 16_384);
    assert!(untouched.iter().all(|&byte| byte == 0xAB), "y untouched");
    rig.ctx
        .ensure_usable()
        .expect("the refusals leave the backend usable");
    attempt(&rig, &other, VALID).expect("the valid call launches");
    rig.stream.synchronize().expect("drain");
    let written = testkit::read_bytes(&rig.ctx, &rig.y, Y_NEED);
    assert!(
        written.iter().all(|&byte| byte != 0xAB),
        "the valid call wrote y"
    );
}
