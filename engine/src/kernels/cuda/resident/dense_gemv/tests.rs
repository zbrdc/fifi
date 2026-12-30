//! Device tests (3090) of the dense half-precision matvec: the Rust wrapper against the C entry
//! against the kernel of `native/resident/dense_gemv.cu`, compared with an f64 host reference.
//!
//! The test draws weights as f32 and rounds them to binary16 or bfloat16 with the `half` crate. The
//! reference widens the same bits, so a comparison measures the kernel and not the dtype. Each
//! device value must lie within twice a first-order rounding bound of the f32 dot product. The
//! bound is computed per value from term magnitudes (a lane adds `cols / 32` terms, then five
//! butterfly levels). Every buffer carries 1 KiB of sentinel bytes around the used bytes, and every
//! `y` is pre-filled with a NaN pattern. Elements the call must not write (the stride padding) must
//! keep that pattern, and the inputs must stay unchanged. The exact SIMT path covers few rows,
//! non-Ampere, odd `cols`, or `FIFI_CUDA_GEMM_FP_TC=0`. On that path, token `t` of a call of `m`
//! rows has the bits of the same row run alone. Ampere TF32 prefill (`m >= 16`) matches within TF32
//! accuracy. Each refusal is checked by its error text and must leave the output untouched. The
//! suite runs with `--test-threads=1`.

use super::{DenseDtype, DenseGemvCall, DenseGemvShape, dense_gemv_bytes};
use crate::EngError;
use crate::kernels::cuda::testkit::{self, Rng};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

#[path = "decode_attention_tests.rs"]
mod decode_attention_tests;
#[path = "decode_control_tests.rs"]
mod decode_control_tests;

/// Unit roundoff of f32.
const U: f64 = 1.0 / 16_777_216.0;
const SLACK: f64 = 2.0;
const PAD: usize = 1024;
const SENT: [u8; 4] = 0x7fc0_dead_u32.to_le_bytes();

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

fn sentinel(bytes: usize) -> Vec<u8> {
    SENT.iter().copied().cycle().take(bytes).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Device bytes between two sentinels. `extra` shifts the first data byte past the allocation start
/// to test alignments.
struct Padded {
    buf: DeviceBuffer,
    lead: usize,
    len: usize,
}

impl Padded {
    fn new(ctx: &CudaContext, data: &[u8], extra: usize) -> Self {
        let lead = PAD + extra;
        let mut bytes = sentinel(lead);
        bytes.extend_from_slice(data);
        bytes.extend(sentinel(PAD));
        Self {
            buf: testkit::upload_bytes(ctx, &bytes),
            lead,
            len: data.len(),
        }
    }

    fn range(&self, skip: usize, bytes: usize) -> DeviceRange<'_> {
        self.buf.range(self.lead + skip, bytes).expect("range")
    }

    fn all(&self) -> DeviceRange<'_> {
        self.range(0, self.len)
    }

    /// The data bytes. The sentinels around them must be intact.
    fn read(&self, ctx: &CudaContext, what: &str) -> Vec<u8> {
        let all = testkit::read_bytes(ctx, &self.buf, self.lead + self.len + PAD);
        let (lead, rest) = all.split_at(self.lead);
        let (data, trail) = rest.split_at(self.len);
        assert!(
            lead == sentinel(self.lead),
            "{what}: sentinel before changed"
        );
        assert!(trail == sentinel(PAD), "{what}: sentinel after changed");
        data.to_vec()
    }
}

/// The weight codes as little-endian 16-bit words: one per value for the half types, the two
/// halves of each value for f32.
fn narrow(dtype: DenseDtype, values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .flat_map(|&v| match dtype {
            DenseDtype::F16 => vec![half::f16::from_f32(v).to_bits()],
            DenseDtype::Bf16 => vec![half::bf16::from_f32(v).to_bits()],
            DenseDtype::F32 => {
                let b = v.to_bits();
                vec![b as u16, (b >> 16) as u16]
            }
            _ => unreachable!("a float fixture"),
        })
        .collect()
}

fn widen(dtype: DenseDtype, codes: &[u16]) -> Vec<f64> {
    match dtype {
        DenseDtype::F16 => codes
            .iter()
            .map(|&c| half::f16::from_bits(c).to_f64())
            .collect(),
        DenseDtype::Bf16 => codes
            .iter()
            .map(|&c| half::bf16::from_bits(c).to_f64())
            .collect(),
        DenseDtype::F32 => codes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[lo, hi]| f64::from(f32::from_bits(u32::from(lo) | (u32::from(hi) << 16))))
            .collect(),
        _ => unreachable!("a float fixture"),
    }
}

fn code_bytes(codes: &[u16]) -> Vec<u8> {
    codes.iter().flat_map(|c| c.to_le_bytes()).collect()
}

fn draw(rng: &mut Rng, n: usize, sd: f64) -> Vec<f32> {
    (0..n).map(|_| (rng.normal() * sd) as f32).collect()
}

struct Case {
    shape: DenseGemvShape,
    dtype: DenseDtype,
    codes: Vec<u16>,
    x: Vec<f32>,
}

impl Case {
    fn new(rng: &mut Rng, shape: DenseGemvShape, dtype: DenseDtype) -> Self {
        let DenseGemvShape {
            m,
            rows,
            cols,
            ld_x,
            ..
        } = shape;
        let weights = draw(rng, rows * cols, 1.0 / (cols as f64).sqrt());
        // Rows of x sit at stride ld_x; the padding between rows holds values the call must ignore.
        let mut x = vec![f32::from_bits(0x7fc0_beef); (m - 1) * ld_x + cols];
        for t in 0..m {
            for (c, v) in draw(rng, cols, 1.0).into_iter().enumerate() {
                x[t * ld_x + c] = v;
            }
        }
        Self {
            shape,
            dtype,
            codes: narrow(dtype, &weights),
            x,
        }
    }
}

/// `(sum, sum of |terms|)` of one result in f64.
fn reference(c: &Case, t: usize, r: usize) -> (f64, f64) {
    let cols = c.shape.cols;
    let words = if c.dtype == DenseDtype::F32 { 2 } else { 1 };
    let w = widen(c.dtype, &c.codes[r * cols * words..(r + 1) * cols * words]);
    w.iter()
        .zip(&c.x[t * c.shape.ld_x..t * c.shape.ld_x + cols])
        .fold((0.0, 0.0), |(s, a), (w, v)| {
            let term = w * f64::from(*v);
            (s + term, a + term.abs())
        })
}

fn run(rig: &Rig, c: &Case, (w_extra, x_extra, y_extra): (usize, usize, usize)) -> Vec<f32> {
    let w = Padded::new(&rig.ctx, &code_bytes(&c.codes), w_extra);
    let x = Padded::new(&rig.ctx, &f32_bytes(&c.x), x_extra);
    let need = dense_gemv_bytes(c.shape, c.dtype).expect("bytes");
    let y = Padded::new(&rig.ctx, &sentinel(need.y), y_extra);
    let call = DenseGemvCall {
        shape: c.shape,
        dtype: c.dtype,
        w: w.all(),
        x: x.all(),
        y: y.all(),
    };
    rig.ctx.dense_gemv(&rig.stream, call).expect("a valid call");
    rig.stream.synchronize().expect("drain");
    assert!(w.read(&rig.ctx, "w") == code_bytes(&c.codes), "w changed");
    assert!(x.read(&rig.ctx, "x") == f32_bytes(&c.x), "x changed");
    testkit::floats(&y.read(&rig.ctx, "y"))
}

/// Checks every written element against the f64 reference and every padding element for the
/// sentinel. Returns the largest `|d - ref| / bound`.
fn check(c: &Case, y: &[f32]) -> f64 {
    let s = c.shape;
    let depth = (s.cols.div_ceil(32) + 6) as f64;
    let mut worst = 0.0f64;
    for t in 0..s.m {
        for r in 0..s.rows {
            let (value, abs) = reference(c, t, r);
            let d = y[t * s.ld_y + r];
            let bound = (depth + 1.0) * U * abs;
            let ratio = (f64::from(d) - value).abs() / bound.max(f64::MIN_POSITIVE);
            assert!(
                d.is_finite() && ratio <= SLACK,
                "[{t}][{r}] of {s:?}: device {d} reference {value} bound {bound} ratio {ratio}"
            );
            worst = worst.max(ratio);
        }
        if t + 1 < s.m {
            for p in s.rows..s.ld_y {
                assert_eq!(
                    y[t * s.ld_y + p].to_bits(),
                    SENT_BITS,
                    "padding [{t}][{p}] of {s:?} was written"
                );
            }
        }
    }
    worst
}

const SENT_BITS: u32 = 0x7fc0_dead;

#[test]
fn the_matvec_matches_the_f64_reference_at_the_ple_projections() {
    if !testkit::device_present("the_matvec_matches_the_f64_reference_at_the_ple_projections") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xD3_5E_6E_01);
    // The one user: the PLE key projection `[10240, 2560]` and value projection `[2560, 2560]` of
    // the layer with the PLE block, F16, one token a call (a few for a prefill piece).
    for shape in [
        DenseGemvShape::packed(1, 10_240, 2560),
        DenseGemvShape::packed(1, 2560, 2560),
        DenseGemvShape::packed(4, 10_240, 2560),
        DenseGemvShape::packed(4, 2560, 2560),
    ] {
        let case = Case::new(&mut rng, shape, DenseDtype::F16);
        let worst = check(&case, &run(&rig, &case, (0, 0, 0)));
        println!("F16 {shape:?}: worst error {worst:.3} of the bound");
    }
}

#[test]
fn the_edge_shapes_of_the_kernel_agree_with_the_f64_reference() {
    if !testkit::device_present("the_edge_shapes_of_the_kernel_agree_with_the_f64_reference") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xD3_5E_6E_05);
    // Strides wider than the rows (the padding between activation rows holds NaN the call must not
    // read, and the result rows keep NaN padding), a column count off the 8-column vector path, the
    // most columns the kernel stages, a single element, and bfloat16 weights.
    let cases = [
        (
            DenseGemvShape {
                m: 3,
                rows: 48,
                cols: 2560,
                ld_x: 2688,
                ld_y: 21_728,
            },
            DenseDtype::F16,
        ),
        (DenseGemvShape::packed(2, 7, 100), DenseDtype::F16),
        (DenseGemvShape::packed(1, 9, 12_288), DenseDtype::F16),
        (DenseGemvShape::packed(1, 1, 1), DenseDtype::F16),
        (DenseGemvShape::packed(2, 48, 2560), DenseDtype::Bf16),
    ];
    for (shape, dtype) in cases {
        let case = Case::new(&mut rng, shape, dtype);
        let worst = check(&case, &run(&rig, &case, (0, 0, 0)));
        println!("{dtype:?} {shape:?}: worst error {worst:.3} of the bound");
    }
}

#[test]
fn a_weight_off_the_16_byte_grid_takes_the_scalar_path_and_agrees() {
    if !testkit::device_present("a_weight_off_the_16_byte_grid_takes_the_scalar_path_and_agrees") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xD3_5E_6E_02);
    let case = Case::new(
        &mut rng,
        DenseGemvShape::packed(2, 48, 2560),
        DenseDtype::F16,
    );
    // Weight at offset 2 (2-byte aligned only), x and y at 4.
    check(&case, &run(&rig, &case, (2, 4, 4)));
    check(&case, &run(&rig, &case, (0, 0, 0)));
}

#[test]
fn a_result_does_not_depend_on_the_number_of_rows_of_the_call() {
    if !testkit::device_present("a_result_does_not_depend_on_the_number_of_rows_of_the_call") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xD3_5E_6E_03);
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    let ampere = rig.ctx.is_ampere().unwrap_or(false);
    let fp_tc = super::fp_tc_enabled();
    // 17 rows span two whole tiles of the row kernel and one partial one; 2563 columns take its
    // scalar load path. Exact SIMT paths keep the bits of a one-row call; on Ampere with TF32
    // prefill GEMM enabled (m >= 16, cols % 16 == 0), rows match within TF32 accuracy.
    for dtype in [DenseDtype::F16, DenseDtype::Bf16, DenseDtype::F32] {
        for (tokens, cols) in [(5, 2560), (17, 2560), (17, 2563)] {
            let many = Case::new(&mut rng, DenseGemvShape::packed(tokens, 48, cols), dtype);
            let together = run(&rig, &many, (0, 0, 0));
            let uses_fp_tc = ampere && fp_tc && tokens >= 16 && cols.is_multiple_of(16);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for t in 0..tokens {
                let alone = Case {
                    shape: DenseGemvShape::packed(1, 48, cols),
                    dtype: many.dtype,
                    codes: many.codes.clone(),
                    x: many.x[t * cols..(t + 1) * cols].to_vec(),
                };
                let single = run(&rig, &alone, (0, 0, 0));
                let slice = &together[t * 48..(t + 1) * 48];
                if uses_fp_tc {
                    for (&g, &w) in slice.iter().zip(&single) {
                        assert!(g.is_finite(), "{dtype:?}, {tokens} rows of {cols}: row {t}");
                        let d = f64::from(g) - f64::from(w);
                        num += d * d;
                        den += f64::from(w) * f64::from(w);
                    }
                } else {
                    assert_eq!(
                        bits(&single),
                        bits(slice),
                        "{dtype:?}, {tokens} rows of {cols}: row {t}"
                    );
                }
            }
            if uses_fp_tc {
                let nmse = num / den;
                assert!(
                    nmse < 5e-5,
                    "{dtype:?}, {tokens} rows of {cols}: fp_tc NMSE {nmse:.3e} >= 5e-5"
                );
            }
        }
    }
}

fn refused(rig: &Rig, call: DenseGemvCall<'_>, y: &Padded, expect: &str) {
    let error = rig
        .ctx
        .dense_gemv(&rig.stream, call)
        .expect_err("a refused call");
    let text = match error {
        EngError::BadRequest(text) => text,
        other => panic!("expected BadRequest, got {other:?}"),
    };
    assert!(text.contains(expect), "{text:?} lacks {expect:?}");
    rig.stream.synchronize().expect("drain");
    assert!(
        y.read(&rig.ctx, "y") == sentinel(y.len),
        "a refused call wrote y"
    );
}

#[test]
fn f32_weights_cover_both_load_paths_and_require_full_extent_and_alignment() {
    if !testkit::device_present(
        "f32_weights_cover_both_load_paths_and_require_full_extent_and_alignment",
    ) {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xD3_5E_6E_06);
    let shape = DenseGemvShape::packed(1, 64, 4608);
    let weights = draw(&mut rng, shape.rows * shape.cols, 0.02);
    let x = draw(&mut rng, shape.cols, 1.0);
    let w = f32_bytes(&weights);
    let x_gpu = Padded::new(&rig.ctx, &f32_bytes(&x), 0);
    let y_gpu = Padded::new(&rig.ctx, &sentinel(4 * shape.rows), 0);
    let call = |w| DenseGemvCall {
        shape,
        dtype: DenseDtype::F32,
        w,
        x: x_gpu.all(),
        y: y_gpu.all(),
    };

    let misaligned = Padded::new(&rig.ctx, &w, 2);
    refused(&rig, call(misaligned.all()), &y_gpu, "not a multiple of 4");
    let aligned = Padded::new(&rig.ctx, &w, 0);
    refused(
        &rig,
        call(aligned.range(0, w.len() - 4)),
        &y_gpu,
        "the call needs",
    );
    let scalar = Padded::new(&rig.ctx, &w, 4);
    for matrix in [&aligned, &scalar] {
        rig.ctx.dense_gemv(&rig.stream, call(matrix.all())).unwrap();
        rig.stream.synchronize().unwrap();
        let result = testkit::floats(&y_gpu.read(&rig.ctx, "y"));
        for (row, actual) in weights.chunks_exact(shape.cols).zip(result) {
            let want: f64 = row
                .iter()
                .zip(&x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            assert!(
                (f64::from(actual) - want).abs() <= 0.00001,
                "{actual} vs {want}"
            );
        }
    }
}

#[test]
fn a_projection_group_validates_before_writing_and_orders_dependencies() {
    if !testkit::device_present(
        "a_projection_group_validates_before_writing_and_orders_dependencies",
    ) {
        return;
    }
    let rig = Rig::new();
    let w = Padded::new(&rig.ctx, &f32_bytes(&[2.0, 3.0, 4.0, 5.0]), 0);
    let x = Padded::new(&rig.ctx, &f32_bytes(&[1.0, 2.0]), 0);
    let y = Padded::new(&rig.ctx, &sentinel(16), 0);
    let call = |x, y| DenseGemvCall {
        shape: DenseGemvShape::packed(1, 2, 2),
        dtype: DenseDtype::F32,
        w: w.all(),
        x,
        y,
    };
    let intermediate = y.range(0, 8);
    let error = rig
        .ctx
        .dense_gemv_group(
            &rig.stream,
            &[
                call(x.all(), intermediate),
                call(intermediate, y.range(8, 4)),
            ],
        )
        .unwrap_err();
    assert!(matches!(error, EngError::BadRequest(_)));
    rig.stream.synchronize().unwrap();
    assert_eq!(y.read(&rig.ctx, "y"), sentinel(16));
    rig.ctx
        .dense_gemv_group(
            &rig.stream,
            &[
                call(x.all(), intermediate),
                call(intermediate, y.range(8, 8)),
            ],
        )
        .unwrap();
    rig.stream.synchronize().unwrap();
    assert_eq!(
        testkit::floats(&y.read(&rig.ctx, "y")),
        [8.0, 14.0, 58.0, 102.0]
    );
}

#[test]
fn q6_attention_row_pairs_preserve_reference_bits_and_padding() {
    if !testkit::device_present("Q6_K attention row pairs") {
        return;
    }
    let rig = Rig::new();
    let pairs = rig.ctx.device_attributes().unwrap().compute_capability >= (7, 5);
    let dtype = DenseDtype::PackedGguf(crate::weights::GgufType::Q6K);
    let w = (0..3072 * 9)
        .flat_map(|block| {
            let mut raw = std::array::from_fn::<_, 210, _>(|i| ((block * 13 + i * 37) % 251) as u8);
            raw[208..].copy_from_slice(&half::f16::from_f32(0.00025).to_bits().to_le_bytes());
            raw
        })
        .collect::<Vec<_>>();
    let weights = Padded::new(&rig.ctx, &w, 0);
    for m in [1, 8, 63, 64] {
        let shape = DenseGemvShape {
            ld_x: 2311,
            ld_y: 3077,
            ..DenseGemvShape::packed(m, 3072, 2304)
        };
        let input = (0..m * shape.ld_x)
            .map(|i| ((i * 109 % 1009) as f32 - 504.0) / 513.0)
            .collect::<Vec<_>>();
        let x = Padded::new(&rig.ctx, &f32_bytes(&input), 0);
        let y = Padded::new(&rig.ctx, &sentinel(m * shape.ld_y * 4), 0);
        let ordinary = Padded::new(&rig.ctx, &sentinel(m * shape.ld_y * 4), 0);
        let call = |y| DenseGemvCall {
            shape,
            dtype,
            w: weights.all(),
            x: x.all(),
            y,
        };
        rig.ctx
            .dense_gemv(&rig.stream, call(ordinary.all()))
            .unwrap();
        let reuse = super::AttentionRowReuse {
            q8: false,
            q6: true,
        };
        let counts = rig
            .ctx
            .dense_gemv_group_with_attention_reuse(&rig.stream, &[call(y.all())], reuse)
            .unwrap();
        assert_eq!(counts.q6_row_pairs, usize::from(pairs && m > 1));
        rig.stream.synchronize().unwrap();
        assert!(
            y.read(&rig.ctx, "paired y") == ordinary.read(&rig.ctx, "ordinary y"),
            "m={m}"
        );
    }
}

/// The Q8_0 prefill tiles of the weight visit give the ordinary GEMV's bits at the attention
/// shapes. The staged tiles apply for sm_80 or newer code and rows that are whole 16-byte copies.
/// The shipped tiles apply otherwise (an odd activation stride, a weight off the 16-byte grid).
#[test]
fn q8_prefill_tiles_match_the_ordinary_gemv_bit_for_bit() {
    if !testkit::device_present("Q8_0 prefill tiles") {
        return;
    }
    let rig = Rig::new();
    let dtype = DenseDtype::PackedGguf(crate::weights::GgufType::Q80);
    let shapes = [
        (384, 2304, 0),
        (1024, 2304, 0),
        (3072, 2304, 0),
        (2304, 3072, 0),
        (3072, 2304, 2),
    ];
    for (rows, cols, offset) in shapes {
        let w = (0..rows * cols / 32)
            .flat_map(|block| {
                let mut raw =
                    std::array::from_fn::<_, 34, _>(|i| ((block * 13 + i * 37) % 251) as u8);
                let scale = half::f16::from_f32((1 + block % 13) as f32 / 1024.0);
                raw[..2].copy_from_slice(&scale.to_bits().to_le_bytes());
                raw
            })
            .collect::<Vec<_>>();
        let weights = Padded::new(&rig.ctx, &w, offset);
        for (m, gap) in [(63, 4), (64, 0), (128, 4), (255, 0), (256, 4), (64, 3)] {
            let shape = DenseGemvShape {
                ld_x: cols + gap,
                ld_y: rows + 5,
                ..DenseGemvShape::packed(m, rows, cols)
            };
            let input = (0..m * shape.ld_x)
                .map(|i| ((i * 109 % 1009) as f32 - 504.0) / 513.0)
                .collect::<Vec<_>>();
            let x = Padded::new(&rig.ctx, &f32_bytes(&input), 0);
            let run = |weight_visit| {
                rig.ctx.set_dense_group_policy(super::DenseGroupPolicy {
                    weight_visit,
                    ..super::DenseGroupPolicy::default()
                });
                let y = Padded::new(&rig.ctx, &sentinel(m * shape.ld_y * 4), 0);
                let call = DenseGemvCall {
                    shape,
                    dtype,
                    w: weights.all(),
                    x: x.all(),
                    y: y.all(),
                };
                rig.ctx.dense_gemv(&rig.stream, call).unwrap();
                rig.stream.synchronize().unwrap();
                y.read(&rig.ctx, "y")
            };
            let ordinary = run(false);
            let tiled = run(true);
            rig.ctx
                .set_dense_group_policy(super::DenseGroupPolicy::default());
            assert!(
                tiled == ordinary,
                "{rows}x{cols} m={m} gap={gap} offset={offset}"
            );
        }
    }
}

#[test]
fn bad_arguments_are_refused_before_any_launch() {
    if !testkit::device_present("bad_arguments_are_refused_before_any_launch") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xD3_5E_6E_04);
    let shape = DenseGemvShape::packed(2, 16, 128);
    let case = Case::new(&mut rng, shape, DenseDtype::F16);
    let w = Padded::new(&rig.ctx, &code_bytes(&case.codes), 0);
    let x = Padded::new(&rig.ctx, &f32_bytes(&case.x), 0);
    let need = dense_gemv_bytes(shape, DenseDtype::F16).unwrap();
    let y = Padded::new(&rig.ctx, &sentinel(need.y), 0);
    let ok = |shape: DenseGemvShape| DenseGemvCall {
        shape,
        dtype: DenseDtype::F16,
        w: w.all(),
        x: x.all(),
        y: y.all(),
    };
    // Short output, short input, short weight.
    refused(
        &rig,
        DenseGemvCall {
            y: y.range(0, need.y - 4),
            ..ok(shape)
        },
        &y,
        "the call needs",
    );
    refused(
        &rig,
        DenseGemvCall {
            x: x.range(0, need.x - 4),
            ..ok(shape)
        },
        &y,
        "the call needs",
    );
    refused(
        &rig,
        DenseGemvCall {
            w: w.range(0, need.w - 2),
            ..ok(shape)
        },
        &y,
        "the call needs",
    );
    // Misaligned x and y (offset 2 is not a multiple of 4).
    refused(
        &rig,
        DenseGemvCall {
            x: x.range(2, need.x),
            ..ok(shape)
        },
        &y,
        "multiple of 4",
    );
    refused(
        &rig,
        DenseGemvCall {
            y: y.range(2, need.y),
            ..ok(shape)
        },
        &y,
        "multiple of 4",
    );
    // Dimensions outside the limits and strides below the row width.
    for bad in [
        DenseGemvShape::packed(0, 16, 128),
        DenseGemvShape::packed(2, 0, 128),
        DenseGemvShape::packed(2, 16, 12_289),
        DenseGemvShape { ld_y: 15, ..shape },
        DenseGemvShape { ld_x: 127, ..shape },
    ] {
        refused(&rig, ok(bad), &y, "the CUDA dense matvec takes");
    }
    // y inside x.
    refused(
        &rig,
        DenseGemvCall {
            y: x.range(0, need.y),
            ..ok(shape)
        },
        &y,
        "overlap",
    );
    // The same call, valid, still runs after the refusals.
    rig.ctx
        .dense_gemv(&rig.stream, ok(shape))
        .expect("valid call");
    rig.stream.synchronize().expect("drain");
}

#[test]
fn gguf_nvfp4_projects_original_blocks_and_checks_their_extents() {
    if !testkit::device_present("gguf_nvfp4_projects_original_blocks_and_checks_their_extents") {
        return;
    }
    let rig = Rig::new();
    let shape = DenseGemvShape::packed(2, 256, 128);
    let mut blocks = Vec::new();
    for scale in 0..=255u8 {
        for block in 0..2 {
            blocks.extend([scale; 4]);
            blocks.extend((0..32u8).map(|i| i.wrapping_mul(37).wrapping_add(block)));
        }
    }
    let mut weights = vec![0.0; shape.rows * shape.cols];
    crate::weights::dequantize_into(crate::weights::GgufType::Nvfp4, &blocks, &mut weights)
        .unwrap();
    let inputs: Vec<_> = (0..shape.m * shape.cols)
        .map(|i| ((i % 11) as i32 - 5) as f32)
        .collect();
    let w = Padded::new(&rig.ctx, &blocks, 0);
    let x = Padded::new(&rig.ctx, &f32_bytes(&inputs), 0);
    let y = Padded::new(&rig.ctx, &sentinel(shape.rows * shape.m * 4), 0);
    let call = || DenseGemvCall {
        shape,
        dtype: DenseDtype::GgufNvfp4,
        w: w.all(),
        x: x.all(),
        y: y.all(),
    };
    refused(
        &rig,
        DenseGemvCall {
            w: w.range(0, blocks.len() - 1),
            ..call()
        },
        &y,
        "the call needs",
    );
    refused(
        &rig,
        DenseGemvCall {
            shape: DenseGemvShape::packed(2, 256, 127),
            ..call()
        },
        &y,
        "the CUDA dense matvec takes",
    );
    rig.ctx.dense_gemv(&rig.stream, call()).unwrap();
    rig.stream.synchronize().unwrap();
    let out = y.read(&rig.ctx, "GGUF output");
    let got: Vec<_> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect();
    // Integer activations and one binary scale per row keep these small sums exact.
    let expected: Vec<f32> = inputs
        .chunks_exact(shape.cols)
        .flat_map(|x| {
            weights
                .chunks_exact(shape.cols)
                .map(move |w| x.iter().zip(w).map(|(x, w)| x * w).sum::<f32>())
        })
        .collect();
    assert_eq!(got, expected);
}

fn test_packed_blocks(kind: crate::weights::GgufType, count: usize) -> Vec<u8> {
    use crate::weights::GgufType::*;
    let mut rng = Rng::new(0xAB_54_30_17);
    let mut bytes = vec![0; count * kind.block_bytes() as usize];
    for (i, block) in bytes
        .chunks_exact_mut(kind.block_bytes() as usize)
        .enumerate()
    {
        for byte in block.iter_mut() {
            *byte = (256.0 * rng.unit()) as u8;
        }
        let d = half::f16::from_f32((i % 7 + 1) as f32 / 256.0).to_bits();
        let offset = match kind {
            Q2K => 80,
            Q3K => 108,
            Q6K => 208,
            Mxfp4 => {
                block[0] = 121 + (i % 7) as u8;
                continue;
            }
            Iq1M => {
                for (j, byte) in block[49..56].iter_mut().step_by(2).enumerate() {
                    *byte = (*byte & 15) | (((d >> (4 * j)) & 15) as u8) << 4;
                }
                continue;
            }
            _ => 0,
        };
        block[offset..offset + 2].copy_from_slice(&d.to_le_bytes());
        if matches!(kind, Q2K | Q4K | Q5K) {
            block[offset + 2..offset + 4].copy_from_slice(&(d + 13).to_le_bytes());
        }
    }
    bytes
}

#[test]
fn original_packed_gguf_gemv_matches_cpu_for_every_supported_format() {
    use crate::weights::{GgufType, dequantize_into};

    if !testkit::device_present("original_packed_gguf_gemv_matches_cpu_for_every_supported_format")
    {
        return;
    }
    let rig = Rig::new();
    let shape = DenseGemvShape {
        m: 3,
        rows: 13,
        cols: 512,
        ld_x: 517,
        ld_y: 16,
    };
    let mut rng = Rng::new(0xAB_54_30_19);
    let input = draw(&mut rng, (shape.m - 1) * shape.ld_x + shape.cols, 1.0);
    let x = Padded::new(&rig.ctx, &f32_bytes(&input), 0);
    let y_bytes = ((shape.m - 1) * shape.ld_y + shape.rows) * 4;

    let mut covered = 0;
    for id in 0..=42 {
        let Ok(kind) = GgufType::from_id(id) else {
            continue;
        };
        let Some(dtype @ DenseDtype::PackedGguf(_)) = DenseDtype::from_gguf(kind) else {
            continue;
        };
        covered += 1;
        let values = shape.rows * shape.cols;
        let blocks = test_packed_blocks(kind, values / kind.block_elems() as usize);
        let mut decoded = vec![0.0; values];
        dequantize_into(kind, &blocks, &mut decoded).unwrap();
        let w = Padded::new(&rig.ctx, &blocks, 2);
        let y = Padded::new(&rig.ctx, &sentinel(y_bytes), 0);
        rig.ctx
            .dense_gemv(
                &rig.stream,
                DenseGemvCall {
                    shape,
                    dtype,
                    w: w.all(),
                    x: x.all(),
                    y: y.all(),
                },
            )
            .unwrap();
        rig.stream.synchronize().unwrap();
        assert_eq!(w.read(&rig.ctx, "packed weight"), blocks);
        let bytes = y.read(&rig.ctx, "GGUF packed output");
        let result = testkit::floats(&bytes);
        for t in 0..shape.m {
            let x = &input[t * shape.ld_x..][..shape.cols];
            for (row, weights) in decoded.chunks_exact(shape.cols).enumerate() {
                let (want, magnitude) =
                    x.iter().zip(weights).fold((0.0, 0.0), |(s, a), (&x, &w)| {
                        let term = f64::from(x) * f64::from(w);
                        (s + term, a + term.abs())
                    });
                let got = f64::from(result[t * shape.ld_y + row]);
                let depth = (shape.cols / 32 + 6) as f64;
                let tolerance = SLACK * U * depth * magnitude;
                assert!(
                    (got - want).abs() <= tolerance,
                    "{} token {t} row {row}: got {got}, expected {want} ± {tolerance}",
                    kind.name()
                );
            }
            if t + 1 < shape.m {
                for padding in shape.rows..shape.ld_y {
                    assert_eq!(result[t * shape.ld_y + padding].to_bits(), SENT_BITS);
                }
            }
        }
        println!("packed GGUF {} against CPU", kind.name());
    }
    assert_eq!(covered, 19);
}

/// The packed GEMV's lane order, run on the host. Lane `l` adds the products of columns
/// `l, l + 32, ...` of each block, block by block, with one fused multiply-add each. Then the warp
/// sums the lanes with the XOR butterfly. `weights` holds the decoded row.
fn packed_lane_order(weights: &[f32], x: &[f32], block: usize) -> f32 {
    let mut lanes = [0.0_f32; 32];
    for (w, x) in weights.chunks_exact(block).zip(x.chunks_exact(block)) {
        for (lane, sum) in lanes.iter_mut().enumerate() {
            for col in (lane..block).step_by(32) {
                *sum = w[col].mul_add(x[col], *sum);
            }
        }
    }
    for offset in [16, 8, 4, 2, 1] {
        let before = lanes;
        for (lane, sum) in lanes.iter_mut().enumerate() {
            *sum = before[lane] + before[lane ^ offset];
        }
    }
    lanes[0]
}

/// Each packed GEMV row has its lane order's bits for any format whose weights the host decodes to
/// the device's values. This covers rows spanning several staged chunks of a warp and weights
/// that start off a 16-byte boundary. It also covers rows of `x` at an odd stride.
#[test]
fn packed_gguf_gemv_keeps_its_lane_order_bits() {
    use crate::weights::{GgufType, dequantize_into};

    if !testkit::device_present("packed_gguf_gemv_keeps_its_lane_order_bits") {
        return;
    }
    let rig = Rig::new();
    let shape = DenseGemvShape {
        m: 2,
        rows: 13,
        cols: 5120,
        ld_x: 5123,
        ld_y: 16,
    };
    let mut rng = Rng::new(0xAB_54_30_23);
    let input = draw(&mut rng, (shape.m - 1) * shape.ld_x + shape.cols, 1.0);
    let x = Padded::new(&rig.ctx, &f32_bytes(&input), 4);
    let y_bytes = ((shape.m - 1) * shape.ld_y + shape.rows) * 4;
    let mut exact = Vec::new();
    for id in 0..=42 {
        let Ok(kind) = GgufType::from_id(id) else {
            continue;
        };
        let Some(dtype @ DenseDtype::PackedGguf(_)) = DenseDtype::from_gguf(kind) else {
            continue;
        };
        let values = shape.rows * shape.cols;
        let blocks = test_packed_blocks(kind, values / kind.block_elems() as usize);
        let mut decoded = vec![0.0; values];
        dequantize_into(kind, &blocks, &mut decoded).unwrap();
        for skew in [0, 2, 10] {
            let w = Padded::new(&rig.ctx, &blocks, skew);
            let y = Padded::new(&rig.ctx, &sentinel(y_bytes), 0);
            rig.ctx
                .dense_gemv(
                    &rig.stream,
                    DenseGemvCall {
                        shape,
                        dtype,
                        w: w.all(),
                        x: x.all(),
                        y: y.all(),
                    },
                )
                .unwrap();
            rig.stream.synchronize().unwrap();
            assert_eq!(w.read(&rig.ctx, "packed weight"), blocks);
            let result = testkit::floats(&y.read(&rig.ctx, "GGUF packed output"));
            let mut same = true;
            for t in 0..shape.m {
                let x = &input[t * shape.ld_x..][..shape.cols];
                for (row, weights) in decoded.chunks_exact(shape.cols).enumerate() {
                    let want = packed_lane_order(weights, x, kind.block_elems() as usize);
                    same &= result[t * shape.ld_y + row].to_bits() == want.to_bits();
                }
            }
            if skew == 0 && same {
                exact.push(kind);
            }
            println!(
                "packed GGUF {} skew {skew}: lane-order bits {same}",
                kind.name()
            );
        }
    }
    // The formats whose host decoding is one product of the block scale and the code.
    for kind in [GgufType::Q80, GgufType::Q40, GgufType::Iq4Nl, GgufType::Q20] {
        assert!(
            exact.contains(&kind),
            "{} lost its lane-order bits",
            kind.name()
        );
    }
}

#[test]
fn indexed_gguf_experts_match_ordered_cpu_projection() {
    use super::{GgufMoeCall, GgufMoePick, GgufMoePicks, GgufMoeShape, GgufMoeWeights};
    use crate::weights::{GgufType, dequantize_into};

    if !testkit::device_present("indexed_gguf_experts_match_ordered_cpu_projection") {
        return;
    }
    let rig = Rig::new();
    let shape = GgufMoeShape {
        hidden: 64,
        middle: 64,
        experts: 4,
    };
    let [hidden, middle, experts] = [shape.hidden, shape.middle, shape.experts];
    let kinds = [GgufType::Q20, GgufType::Nvfp4];
    let dtypes = kinds.map(|kind| DenseDtype::from_gguf(kind).unwrap());
    let gate = test_packed_blocks(kinds[0], experts * 2 * middle);
    let down = (0..experts * hidden)
        .flat_map(|row| {
            let scale = 0x16 + (row % 4) as u8;
            [scale; 4]
                .into_iter()
                .chain((0..32).map(move |j| (13 * row + 23 * j) as u8))
        })
        .collect::<Vec<_>>();
    let picks = [
        GgufMoePick {
            expert: 3,
            gate_scale: 0.75,
            down_scale: 0.5,
            weight: 0.25,
        },
        GgufMoePick {
            expert: 0,
            gate_scale: 1.0,
            down_scale: 2.0,
            weight: 0.5,
        },
        GgufMoePick {
            expert: 2,
            gate_scale: 0.25,
            down_scale: 1.0,
            weight: 0.125,
        },
    ];
    let caps = [0.75, 1.25];
    let input = (0..hidden)
        .map(|i| (i % 7) as f32 / 8.0 - 0.375)
        .collect::<Vec<_>>();

    let w = [
        Padded::new(&rig.ctx, &gate, 0),
        Padded::new(&rig.ctx, &down, 0),
    ];
    let x = Padded::new(&rig.ctx, &f32_bytes(&input), 0);
    let scratch = Padded::new(
        &rig.ctx,
        &sentinel(shape.scratch_bytes(picks.len()).unwrap()),
        0,
    );
    let y = Padded::new(&rig.ctx, &sentinel(hidden * 4), 0);
    let args = || GgufMoeCall {
        shape,
        caps,
        picks: GgufMoePicks::Host(&picks),
        dtypes,
        weights: GgufMoeWeights::Stacks([w[0].all(), w[1].all()]),
        x: x.all(),
        scratch: scratch.all(),
        y: y.all(),
    };
    let err = rig
        .ctx
        .gguf_moe(
            &rig.stream,
            GgufMoeCall {
                scratch: scratch.range(0, scratch.len - 1),
                ..args()
            },
        )
        .unwrap_err();
    assert!(matches!(err, EngError::BadRequest(_)));
    let bad_id = [GgufMoePick {
        expert: experts as u32,
        ..picks[1]
    }];
    let err = rig
        .ctx
        .gguf_moe(
            &rig.stream,
            GgufMoeCall {
                picks: GgufMoePicks::Host(&bad_id),
                ..args()
            },
        )
        .unwrap_err();
    assert!(matches!(err, EngError::BadRequest(_)));
    assert_eq!(y.read(&rig.ctx, "refused y"), sentinel(hidden * 4));
    rig.ctx.gguf_moe(&rig.stream, args()).unwrap();
    rig.stream.synchronize().unwrap();

    let mut gu = vec![0.0; 2 * experts * middle * hidden];
    let mut down_weights = vec![0.0; experts * hidden * middle];
    dequantize_into(kinds[0], &gate, &mut gu).unwrap();
    dequantize_into(kinds[1], &down, &mut down_weights).unwrap();
    let got = testkit::floats(&y.read(&rig.ctx, "mixed GGUF expert result"));
    let sizes = [gate.len() / experts, down.len() / experts];
    let staged_pick = picks[1].expert as usize;
    let staged = [
        Padded::new(&rig.ctx, &gate[staged_pick * sizes[0]..][..sizes[0]], 0),
        Padded::new(&rig.ctx, &down[staged_pick * sizes[1]..][..sizes[1]], 0),
    ];
    let mut matrices = picks.map(|pick| {
        let expert = pick.expert as usize;
        [
            w[0].range(expert * sizes[0], sizes[0]),
            w[1].range(expert * sizes[1], sizes[1]),
        ]
    });
    matrices[1] = [staged[0].all(), staged[1].all()];
    let mut short = matrices;
    short[1][1] = staged[1].range(0, sizes[1] - 1);
    let error = rig
        .ctx
        .gguf_moe(
            &rig.stream,
            GgufMoeCall {
                weights: GgufMoeWeights::Separate(&short),
                ..args()
            },
        )
        .unwrap_err();
    assert!(matches!(error, EngError::BadRequest(_)));
    rig.ctx
        .gguf_moe(
            &rig.stream,
            GgufMoeCall {
                weights: GgufMoeWeights::Separate(&matrices),
                ..args()
            },
        )
        .unwrap();
    rig.stream.synchronize().unwrap();
    assert_eq!(
        got,
        testkit::floats(&y.read(&rig.ctx, "separate GGUF expert result"))
    );
    let mut expected = vec![0.0; hidden];
    let dot = |x: &[f32], w: &[f32]| x.iter().zip(w).map(|(x, w)| x * w).sum::<f32>();
    let clip = |x: f32, cap: f32| cap * (x / cap).tanh();
    for pick in picks {
        let start = pick.expert as usize * 2 * middle * hidden;
        let matrix = &gu[start..][..2 * middle * hidden];
        let (gate, up) = matrix.split_at(middle * hidden);
        let mid = gate
            .chunks_exact(hidden)
            .zip(up.chunks_exact(hidden))
            .map(|(g, u)| {
                let gate = pick.gate_scale * dot(&input, g);
                let up = pick.gate_scale * dot(&input, u);
                clip(gate, caps[0]) * (1.0 + (-gate).exp()).recip() * clip(up, caps[1])
            })
            .collect::<Vec<_>>();
        let start = pick.expert as usize * hidden * middle;
        let d = &down_weights[start..][..hidden * middle];
        for (out, row) in expected.iter_mut().zip(d.chunks_exact(middle)) {
            *out += pick.weight * (pick.down_scale * dot(&mid, row));
        }
    }
    for (i, (&got, want)) in got.iter().zip(expected).enumerate() {
        let error = (got - want).abs();
        assert!(
            error <= (want.abs() + 1.0) * 1e-5,
            "column {i}, value {got}, CPU {want}"
        );
    }
}

#[test]
fn dense_gemv_fp_tc_matches_fp64_reference_and_sentinels() {
    if !testkit::device_present("dense_gemv_fp_tc_matches_fp64_reference_and_sentinels") {
        return;
    }
    let rig = Rig::new();
    if !rig.ctx.is_ampere().unwrap_or(false) {
        return;
    }

    // Covers all 3 tile configs (16x32, 32x64, 64x64), Inkling F32 controller and BF16 attn_rel
    // shapes, odd m/rows tails, cols % 32 == 16, and non-trivial ld_x/ld_y strides.
    let shapes = [
        DenseGemvShape {
            m: 37,
            rows: 19,
            cols: 48,
            ld_x: 52,
            ld_y: 27,
        },
        DenseGemvShape {
            m: 131,
            rows: 137,
            cols: 80,
            ld_x: 84,
            ld_y: 149,
        },
        DenseGemvShape {
            m: 19,
            rows: 643,
            cols: 112,
            ld_x: 116,
            ld_y: 651,
        },
        DenseGemvShape {
            m: 512,
            rows: 64,
            cols: 4608,
            ld_x: 4608,
            ld_y: 64,
        },
        DenseGemvShape {
            m: 512,
            rows: 2304,
            cols: 64,
            ld_x: 64,
            ld_y: 4608,
        },
        DenseGemvShape {
            m: 512,
            rows: 384,
            cols: 2304,
            ld_x: 2304,
            ld_y: 384,
        },
    ];

    for (si, &shape) in shapes.iter().enumerate() {
        let mut rng = Rng::new(0x7F32_0001 + si as u64 * 97);
        let x_len = (shape.m - 1) * shape.ld_x + shape.cols;
        let x_host = draw(&mut rng, x_len, 0.5);
        let x_pad = Padded::new(&rig.ctx, &f32_bytes(&x_host), 0);

        for dtype in [DenseDtype::F32, DenseDtype::Bf16, DenseDtype::F16] {
            // Skip oversized combinations beyond the targeted shapes to keep test runtime fast.
            if si >= 3
                && !matches!(
                    (si, dtype),
                    (3 | 4, DenseDtype::F32) | (5, DenseDtype::Bf16) | (5, DenseDtype::F16)
                )
            {
                continue;
            }
            let w_f32 = draw(&mut rng, shape.rows * shape.cols, 0.25);
            let codes = narrow(dtype, &w_f32);
            let w_ref = widen(dtype, &codes);
            let w_pad = Padded::new(&rig.ctx, &code_bytes(&codes), 0);
            let y_len = (shape.m - 1) * shape.ld_y + shape.rows;
            let y_pad = Padded::new(&rig.ctx, &sentinel(y_len * 4), 0);

            rig.ctx
                .dense_gemv_fp_tc(
                    &rig.stream,
                    DenseGemvCall {
                        shape,
                        dtype,
                        w: w_pad.all(),
                        x: x_pad.all(),
                        y: y_pad.all(),
                    },
                )
                .unwrap_or_else(|e| panic!("fp_tc {dtype:?} {shape:?} launch failed: {e:?}"));
            rig.stream.synchronize().expect("sync");

            let _ = w_pad.read(&rig.ctx, "fp_tc weight");
            let _ = x_pad.read(&rig.ctx, "fp_tc input");
            let y_bytes = y_pad.read(&rig.ctx, "fp_tc output");
            let y_got = testkit::floats(&y_bytes);

            let (mut num, mut den) = (0.0f64, 0.0f64);
            for t in 0..shape.m {
                let x_row = &x_host[t * shape.ld_x..t * shape.ld_x + shape.cols];
                for r in 0..shape.rows {
                    let g = f64::from(y_got[t * shape.ld_y + r]);
                    assert!(
                        g.is_finite(),
                        "fp_tc {dtype:?} {shape:?}: non-finite at ({t},{r})"
                    );
                    let w_row = &w_ref[r * shape.cols..(r + 1) * shape.cols];
                    let want: f64 = w_row
                        .iter()
                        .zip(x_row)
                        .map(|(&wv, &xv)| wv * f64::from(xv))
                        .sum();
                    let d = g - want;
                    num += d * d;
                    den += want * want;
                }
                if t + 1 < shape.m {
                    for r in shape.rows..shape.ld_y {
                        assert_eq!(
                            y_got[t * shape.ld_y + r].to_bits(),
                            u32::from_le_bytes(SENT),
                            "fp_tc {dtype:?} {shape:?}: corrupted ld_y padding at ({t},{r})"
                        );
                    }
                }
            }
            let nmse = num / den;
            assert!(
                nmse < 5e-5,
                "fp_tc {dtype:?} {shape:?}: NMSE {nmse:.3e} >= 5e-5"
            );
        }
    }
}

#[test]
fn dense_gemv_fp_wmma_matches_fp64_reference_and_sentinels() {
    if !testkit::device_present("dense_gemv_fp_wmma_matches_fp64_reference_and_sentinels") {
        return;
    }
    let rig = Rig::new();
    let cc = rig
        .ctx
        .device_attributes_cached()
        .expect("device attributes")
        .compute_capability;
    if cc.0 < 7 {
        return;
    }

    // Covers BN=32 narrow boundaries (m=16, cols=16; m=19, 32), first BN=64 tile (m=33),
    // odd m/rows tails, cols % 64 != 0, non-trivial ld_x/ld_y strides, and a multi-tile shape.
    let shapes = [
        DenseGemvShape {
            m: 16,
            rows: 17,
            cols: 16,
            ld_x: 16,
            ld_y: 23,
        },
        DenseGemvShape {
            m: 19,
            rows: 19,
            cols: 48,
            ld_x: 52,
            ld_y: 27,
        },
        DenseGemvShape {
            m: 32,
            rows: 137,
            cols: 80,
            ld_x: 84,
            ld_y: 149,
        },
        DenseGemvShape {
            m: 33,
            rows: 65,
            cols: 64,
            ld_x: 68,
            ld_y: 71,
        },
        DenseGemvShape {
            m: 67,
            rows: 131,
            cols: 112,
            ld_x: 116,
            ld_y: 149,
        },
        DenseGemvShape {
            m: 131,
            rows: 643,
            cols: 256,
            ld_x: 256,
            ld_y: 651,
        },
        DenseGemvShape {
            m: 131,
            rows: 259,
            cols: 112,
            ld_x: 116,
            ld_y: 267,
        },
    ];

    for (si, &shape) in shapes.iter().enumerate() {
        let mut rng = Rng::new(0x7F16_0001 + si as u64 * 131);
        let x_len = (shape.m - 1) * shape.ld_x + shape.cols;
        let x_host = draw(&mut rng, x_len, 0.5);
        let x_pad = Padded::new(&rig.ctx, &f32_bytes(&x_host), 0);

        for dtype in [DenseDtype::Bf16, DenseDtype::F16] {
            let w_f32 = draw(&mut rng, shape.rows * shape.cols, 0.25);
            let codes = narrow(dtype, &w_f32);
            let w_ref = widen(dtype, &codes);
            let w_pad = Padded::new(&rig.ctx, &code_bytes(&codes), 0);
            let y_len = (shape.m - 1) * shape.ld_y + shape.rows;
            let y_pad = Padded::new(&rig.ctx, &sentinel(y_len * 4), 0);

            rig.ctx
                .dense_gemv_fp_wmma(
                    &rig.stream,
                    DenseGemvCall {
                        shape,
                        dtype,
                        w: w_pad.all(),
                        x: x_pad.all(),
                        y: y_pad.all(),
                    },
                )
                .unwrap_or_else(|e| panic!("fp_wmma {dtype:?} {shape:?} launch failed: {e:?}"));
            rig.stream.synchronize().expect("sync");

            let _ = w_pad.read(&rig.ctx, "fp_wmma weight");
            let _ = x_pad.read(&rig.ctx, "fp_wmma input");
            let y_bytes = y_pad.read(&rig.ctx, "fp_wmma output");
            let y_got = testkit::floats(&y_bytes);

            let (mut num, mut den) = (0.0f64, 0.0f64);
            for t in 0..shape.m {
                let x_row = &x_host[t * shape.ld_x..t * shape.ld_x + shape.cols];
                for r in 0..shape.rows {
                    let g = f64::from(y_got[t * shape.ld_y + r]);
                    assert!(
                        g.is_finite(),
                        "fp_wmma {dtype:?} {shape:?}: non-finite at ({t},{r})"
                    );
                    let w_row = &w_ref[r * shape.cols..(r + 1) * shape.cols];
                    let want: f64 = w_row
                        .iter()
                        .zip(x_row)
                        .map(|(&wv, &xv)| wv * f64::from(xv))
                        .sum();
                    let d = g - want;
                    num += d * d;
                    den += want * want;
                }
                if t + 1 < shape.m {
                    for r in shape.rows..shape.ld_y {
                        assert_eq!(
                            y_got[t * shape.ld_y + r].to_bits(),
                            u32::from_le_bytes(SENT),
                            "fp_wmma {dtype:?} {shape:?}: corrupted ld_y padding at ({t},{r})"
                        );
                    }
                }
            }
            let nmse = num / den;
            assert!(
                nmse < 5e-5,
                "fp_wmma {dtype:?} {shape:?}: NMSE {nmse:.3e} >= 5e-5"
            );
        }
    }

    // Saturation safety: out-of-range finite and +-Inf activations clamp to +-65504.0 (not 0).
    // Covers both WMMA BN=32 (m=16) and Volta m8n8k4 (m=65, rows=64).
    for sat_shape in [
        DenseGemvShape::packed(16, 32, 32),
        DenseGemvShape::packed(65, 64, 32),
    ] {
        let mut rng = Rng::new(0x7F16_5A70 + sat_shape.m as u64);
        let mut x_sat = draw(&mut rng, sat_shape.m * sat_shape.cols, 0.5);
        x_sat[0] = 100_000.0;
        x_sat[1] = -100_000.0;
        x_sat[sat_shape.cols + 7] = f32::INFINITY;
        x_sat[2 * sat_shape.cols + 3] = f32::NEG_INFINITY;
        let x_sat_clamped: Vec<f64> = x_sat
            .iter()
            .map(|&v| f64::from(v.clamp(-65_504.0, 65_504.0)))
            .collect();
        let x_sat_pad = Padded::new(&rig.ctx, &f32_bytes(&x_sat), 0);
        for dtype in [DenseDtype::Bf16, DenseDtype::F16] {
            let w_f32 = draw(&mut rng, sat_shape.rows * sat_shape.cols, 0.25);
            let codes = narrow(dtype, &w_f32);
            let w_ref = widen(dtype, &codes);
            let w_pad = Padded::new(&rig.ctx, &code_bytes(&codes), 0);
            let y_pad = Padded::new(&rig.ctx, &sentinel(sat_shape.m * sat_shape.rows * 4), 0);
            rig.ctx
                .dense_gemv_fp_wmma(
                    &rig.stream,
                    DenseGemvCall {
                        shape: sat_shape,
                        dtype,
                        w: w_pad.all(),
                        x: x_sat_pad.all(),
                        y: y_pad.all(),
                    },
                )
                .unwrap();
            rig.stream.synchronize().expect("sync sat");
            let y_got = testkit::floats(&y_pad.read(&rig.ctx, "fp_wmma sat output"));
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for t in 0..sat_shape.m {
                let x_row = &x_sat_clamped[t * sat_shape.cols..(t + 1) * sat_shape.cols];
                for r in 0..sat_shape.rows {
                    let g = f64::from(y_got[t * sat_shape.rows + r]);
                    assert!(
                        g.is_finite(),
                        "fp_wmma {dtype:?} {sat_shape:?} saturation test produced non-finite value at ({t},{r})"
                    );
                    let w_row = &w_ref[r * sat_shape.cols..(r + 1) * sat_shape.cols];
                    let want: f64 = w_row.iter().zip(x_row).map(|(&wv, &xv)| wv * xv).sum();
                    let d = g - want;
                    num += d * d;
                    den += want * want;
                }
            }
            let sat_nmse = num / den;
            assert!(
                sat_nmse < 5e-5,
                "fp_wmma {dtype:?} {sat_shape:?} saturation NMSE {sat_nmse:.3e} >= 5e-5"
            );
        }
    }

    // Negative eligibility fallback: ineligible calls stay on SIMT FP32 with no error or latch.
    let mut rng = Rng::new(0x7F16_5A70);
    let fallbacks = [
        (DenseGemvShape::packed(15, 32, 32), DenseDtype::Bf16, 0, 0),
        (DenseGemvShape::packed(16, 32, 24), DenseDtype::Bf16, 0, 0),
        (
            DenseGemvShape {
                m: 16,
                rows: 32,
                cols: 32,
                ld_x: 34,
                ld_y: 32,
            },
            DenseDtype::F16,
            0,
            0,
        ),
        (DenseGemvShape::packed(16, 32, 32), DenseDtype::Bf16, 2, 0),
        (DenseGemvShape::packed(16, 32, 32), DenseDtype::F16, 0, 4),
        (DenseGemvShape::packed(16, 32, 32), DenseDtype::F32, 0, 0),
    ];
    for (shape, dtype, w_off, x_off) in fallbacks {
        let x_host = draw(&mut rng, (shape.m - 1) * shape.ld_x + shape.cols, 0.5);
        let w_f32 = draw(&mut rng, shape.rows * shape.cols, 0.25);
        let codes = narrow(dtype, &w_f32);
        let w_ref = widen(dtype, &codes);
        let w_pad = Padded::new(&rig.ctx, &code_bytes(&codes), w_off);
        let x_pad = Padded::new(&rig.ctx, &f32_bytes(&x_host), x_off);
        let y_pad = Padded::new(
            &rig.ctx,
            &sentinel(((shape.m - 1) * shape.ld_y + shape.rows) * 4),
            0,
        );
        rig.ctx
            .dense_gemv_fp_wmma(
                &rig.stream,
                DenseGemvCall {
                    shape,
                    dtype,
                    w: w_pad.all(),
                    x: x_pad.all(),
                    y: y_pad.all(),
                },
            )
            .unwrap_or_else(|e| panic!("fallback {dtype:?} {shape:?} failed: {e:?}"));
        rig.stream.synchronize().expect("sync fallback");
        rig.ctx.ensure_usable().expect("context stayed usable");
        let y_got = testkit::floats(&y_pad.read(&rig.ctx, "fp_wmma fallback output"));
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for t in 0..shape.m {
            let x_row = &x_host[t * shape.ld_x..t * shape.ld_x + shape.cols];
            for r in 0..shape.rows {
                let w_row = &w_ref[r * shape.cols..(r + 1) * shape.cols];
                let want: f64 = w_row
                    .iter()
                    .zip(x_row)
                    .map(|(&wv, &xv)| wv * f64::from(xv))
                    .sum();
                let d = f64::from(y_got[t * shape.ld_y + r]) - want;
                num += d * d;
                den += want * want;
            }
        }
        let fb_nmse = num / den;
        assert!(
            fb_nmse < 1e-10,
            "fp_wmma fallback {dtype:?} {shape:?} (w_off={w_off}, x_off={x_off}) NMSE {fb_nmse:.3e}"
        );
    }

    // Exact route isolation: dense_gemv_exact stays on SIMT FP32 even on FP16-WMMA-eligible shapes.
    let exact_shape = DenseGemvShape::packed(32, 64, 64);
    let x_exact = draw(&mut rng, exact_shape.m * exact_shape.cols, 0.5);
    let w_exact_f32 = draw(&mut rng, exact_shape.rows * exact_shape.cols, 0.25);
    let codes = narrow(DenseDtype::Bf16, &w_exact_f32);
    let w_ref = widen(DenseDtype::Bf16, &codes);
    let x_pad = Padded::new(&rig.ctx, &f32_bytes(&x_exact), 0);
    let w_pad = Padded::new(&rig.ctx, &code_bytes(&codes), 0);
    let y_pad = Padded::new(&rig.ctx, &sentinel(exact_shape.m * exact_shape.rows * 4), 0);
    rig.ctx
        .dense_gemv_exact(
            &rig.stream,
            DenseGemvCall {
                shape: exact_shape,
                dtype: DenseDtype::Bf16,
                w: w_pad.all(),
                x: x_pad.all(),
                y: y_pad.all(),
            },
        )
        .unwrap();
    rig.stream.synchronize().expect("sync exact");
    let y_got = testkit::floats(&y_pad.read(&rig.ctx, "exact output"));
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for t in 0..exact_shape.m {
        let x_row = &x_exact[t * exact_shape.cols..(t + 1) * exact_shape.cols];
        for r in 0..exact_shape.rows {
            let w_row = &w_ref[r * exact_shape.cols..(r + 1) * exact_shape.cols];
            let want: f64 = w_row
                .iter()
                .zip(x_row)
                .map(|(&wv, &xv)| wv * f64::from(xv))
                .sum();
            let d = f64::from(y_got[t * exact_shape.rows + r]) - want;
            num += d * d;
            den += want * want;
        }
    }
    let exact_nmse = num / den;
    assert!(
        exact_nmse < 1e-10,
        "dense_gemv_exact NMSE {exact_nmse:.3e} >= 1e-10"
    );
}

/// One NVFP4 expert call at the guarded geometry (eight rows, a 2304 x 1152 expert, eight device
/// picks) with `nvfp4_down_coop` set as asked. Returns the result bytes.
fn nvfp4_down_coop_call(rig: &Rig, down_coop: bool) -> Vec<u8> {
    use super::{GgufMoeCall, GgufMoePicks, GgufMoeShape, GgufMoeWeights};
    use crate::weights::GgufType;

    let shape = GgufMoeShape {
        hidden: 2304,
        middle: 1152,
        experts: 8,
    };
    let [hidden, middle, experts] = [shape.hidden, shape.middle, shape.experts];
    let kinds = [GgufType::Nvfp4, GgufType::Nvfp4];
    let dtypes = kinds.map(|kind| DenseDtype::from_gguf(kind).unwrap());
    // One NVFP4 row of `width` weights: 36 bytes per 64 weights, four scale bytes then weights.
    let rows = |count: usize, width: usize| -> Vec<u8> {
        (0..count)
            .flat_map(|row| {
                (0..width / 64).flat_map(move |block| {
                    let scale = 0x16 + ((row + block) % 4) as u8;
                    [scale; 4]
                        .into_iter()
                        .chain((0..32).map(move |j| (13 * row + 23 * block + 29 * j) as u8))
                })
            })
            .collect()
    };
    let gate = rows(experts * 2 * middle, hidden);
    let down = rows(experts * hidden, middle);
    let picks = [3u32, 0, 2, 7, 1, 5, 6, 4];
    let pick_weights = [0.25f32, 0.5, 0.125, 0.375, 0.0625, 0.75, 0.5, 0.25];
    let gate_scales = (0..experts)
        .map(|e| 0.5 + 0.125 * e as f32)
        .collect::<Vec<_>>();
    let down_scales = (0..experts)
        .map(|e| 1.5 - 0.125 * e as f32)
        .collect::<Vec<_>>();
    let caps = [0.75, 1.25];
    let input = (0..hidden)
        .map(|i| (i % 7) as f32 / 8.0 - 0.375)
        .collect::<Vec<_>>();
    let w = [
        Padded::new(&rig.ctx, &gate, 0),
        Padded::new(&rig.ctx, &down, 0),
    ];
    let x = Padded::new(&rig.ctx, &f32_bytes(&input), 0);
    let ids = Padded::new(
        &rig.ctx,
        &picks
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>(),
        0,
    );
    let weights = Padded::new(&rig.ctx, &f32_bytes(&pick_weights), 0);
    let scales = [
        Padded::new(&rig.ctx, &f32_bytes(&gate_scales), 0),
        Padded::new(&rig.ctx, &f32_bytes(&down_scales), 0),
    ];
    let scratch = Padded::new(
        &rig.ctx,
        &sentinel(shape.scratch_bytes(picks.len()).unwrap()),
        0,
    );
    rig.ctx.set_dense_group_policy(super::DenseGroupPolicy {
        decode_split: true,
        nvfp4_down_coop: down_coop,
        ..super::DenseGroupPolicy::default()
    });
    let y = Padded::new(&rig.ctx, &sentinel(hidden * 4), 0);
    rig.ctx
        .gguf_moe(
            &rig.stream,
            GgufMoeCall {
                shape,
                caps,
                dtypes,
                picks: GgufMoePicks::Device {
                    count: picks.len(),
                    ids: ids.all(),
                    weights: weights.all(),
                    scales: [scales[0].all(), scales[1].all()],
                },
                weights: GgufMoeWeights::Stacks([w[0].all(), w[1].all()]),
                x: x.all(),
                scratch: scratch.all(),
                y: y.all(),
            },
        )
        .unwrap();
    rig.stream.synchronize().unwrap();
    y.read(&rig.ctx, "NVFP4 expert result")
}

/// The split decode path's cooperative NVFP4 down projection is bit-identical to the per-warp
/// kernel on the served Inkling shape. That shape has eight rows, a 2304 x 1152 expert, and eight
/// device picks.
#[test]
fn nvfp4_down_coop_matches_the_per_warp_kernel_bit_for_bit() {
    if !testkit::device_present("nvfp4_down_coop_matches_the_per_warp_kernel_bit_for_bit") {
        return;
    }
    let rig = Rig::new();
    let per_warp = nvfp4_down_coop_call(&rig, false);
    let coop = nvfp4_down_coop_call(&rig, true);
    assert_ne!(
        per_warp,
        sentinel(2304 * 4),
        "the down projection wrote nothing"
    );
    assert_eq!(
        per_warp, coop,
        "the cooperative arm changed the result bits"
    );
    assert!(
        testkit::floats(&per_warp).iter().any(|v| v.abs() > 0.0),
        "the result is all zero"
    );
}

/// Child of `the_down_coop_switch_selects_the_kernel_the_environment_asks_for`: one environment
/// value of `FIFI_INKLING_CUDA_NVFP4_DOWN_COOP`, read through the policy function the production
/// context takes. It prints the flag and a digest of the result.
#[test]
fn down_coop_environment_child() {
    if std::env::var_os("FIFI_DOWN_COOP_ENV_CHILD").is_none() {
        return;
    }
    let rig = Rig::new();
    let coop = crate::family::inkling::inkling2::production_dense_group_policy().nvfp4_down_coop;
    let result = nvfp4_down_coop_call(&rig, coop);
    let digest = result.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    println!("down coop environment child: flag={coop} digest={digest:016x}");
}

/// The environment decides which down-projection kernel the production path runs. An unset name
/// keeps the cooperative kernel, and `1`, `true` and `on` keep it. `0`, `false`, `off` and `no`
/// roll back to the per-warp kernel. Every other value (`auto`, `yes`, a malformed value, an empty
/// value and a non-UTF-8 value) rolls back too. The result bits are the same in every case. Each
/// value runs in its own process, because the environment is read once per process. This test reads
/// the kernel from the preload witness, so it needs `LD_PRELOAD=libfifi_launch_witness.so`
/// and `FIFI_WITNESS_LOG`. It fails without them.
#[test]
fn the_down_coop_switch_selects_the_kernel_the_environment_asks_for() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::process::Command;

    const NAME: &str = "kernels::cuda::resident::dense_gemv::tests::the_down_coop_switch_selects_the_kernel_the_environment_asks_for";
    if !testkit::device_present(NAME) {
        return;
    }
    let log = std::env::var_os("FIFI_WITNESS_LOG")
        .expect("the launch witness must be preloaded (FIFI_WITNESS_LOG)");
    let exe = std::env::current_exe().expect("the test binary path");
    let dir = std::path::PathBuf::from(&log)
        .parent()
        .expect("the witness log directory")
        .to_path_buf();
    let cases: [(Option<&OsStr>, bool); 14] = [
        (None, true),
        (Some(OsStr::new("auto")), false),
        (Some(OsStr::new("1")), true),
        (Some(OsStr::new("true")), true),
        (Some(OsStr::new("on")), true),
        (Some(OsStr::new(" On ")), true),
        (Some(OsStr::new("0")), false),
        (Some(OsStr::new("false")), false),
        (Some(OsStr::new("off")), false),
        (Some(OsStr::new("no")), false),
        (Some(OsStr::new("yes")), false),
        (Some(OsStr::new("maybe")), false),
        (Some(OsStr::new("")), false),
        (Some(OsStr::from_bytes(&[0xff, 0xfe])), false),
    ];
    let mut digests = Vec::new();
    for (index, (value, expected)) in cases.iter().enumerate() {
        let child_log = dir.join(format!("witness-env-{index}.log"));
        let _ = std::fs::remove_file(&child_log);
        let mut command = Command::new(&exe);
        command
            .args([
                "--exact",
                "kernels::cuda::resident::dense_gemv::tests::down_coop_environment_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("FIFI_DOWN_COOP_ENV_CHILD", "1")
            .env("FIFI_WITNESS_LOG", &child_log)
            .env("FIFI_WITNESS_PREFIX", "decode_nv_down");
        match value {
            Some(raw) => command.env("FIFI_INKLING_CUDA_NVFP4_DOWN_COOP", raw),
            None => command.env_remove("FIFI_INKLING_CUDA_NVFP4_DOWN_COOP"),
        };
        let output = command.output().expect("the child test process");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "value {value:?}: the child failed\n{stdout}"
        );
        // The harness prints `test <name> ... ` ahead of the child's first line.
        let line = stdout
            .lines()
            .find_map(|line| line.split_once("down coop environment child:"))
            .map(|(_, rest)| rest)
            .unwrap_or_else(|| panic!("value {value:?}: the child printed no result\n{stdout}"));
        let flag = line.contains("flag=true");
        let digest = line
            .rsplit_once("digest=")
            .map(|(_, digest)| digest.trim().to_owned())
            .unwrap_or_else(|| panic!("value {value:?}: no digest in {line:?}"));
        assert_eq!(
            flag, *expected,
            "value {value:?}: the switch row gave {flag}"
        );
        let witness = std::fs::read_to_string(&child_log)
            .unwrap_or_else(|error| panic!("value {value:?}: no witness log: {error}"));
        // The library writes `witness-loaded` first, then one line per launch, `<symbol> <args>`.
        let launches: Vec<&str> = witness
            .lines()
            .filter(|line| !line.starts_with("witness-loaded"))
            .collect();
        let coop = launches
            .iter()
            .filter(|line| line.contains("decode_nv_down_coop"))
            .count();
        let (wanted, other) = if *expected { (1, 0) } else { (0, 1) };
        assert_eq!(
            (coop, launches.len() - coop),
            (wanted, other),
            "value {value:?}: witnessed launches {launches:?}"
        );
        digests.push(digest);
    }
    assert!(
        digests.windows(2).all(|pair| pair[0] == pair[1]),
        "the result bits depend on the switch value: {digests:?}"
    );
}
