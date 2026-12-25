//! Device tests (Mac) of the dense product of several rows against the one-row product. The bytes
//! of the whole result buffer of a call equal the bytes of [`MetalContext::dense_gemv`] on the same
//! inputs, bits and padding alike. The equality holds for both dtypes, the vector and the scalar
//! path, and strides wider than the rows. The equality also holds for rows and columns that are not
//! multiples of a tile, and for every tiling. The inputs must be unchanged. Each refusal is a
//! `BadRequest` before any launch and leaves the output untouched. A weight that is not finite is
//! refused and leaves its row unwritten for every row of the call. The suite runs with
//! `--test-threads=1`, because two tests of it hold adapter leases.

use half::{bf16, f16};

use super::{GEMM_MAX_M, MmaTiling, Tiling};
use crate::kernels::metal::MetalContext;
use crate::kernels::metal::resident::dense_gemv::{
    DenseDtype, DenseGemvCall, DenseGemvShape, dense_gemv_bytes,
};
use crate::kernels::metal::testkit::{Padded, Rig, Rng, SENT_BITS, f32_bytes, floats, sentinel};

fn narrow(dtype: DenseDtype, values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|&v| match dtype {
            DenseDtype::F16 => f16::from_f32(v).to_bits(),
            DenseDtype::Bf16 => bf16::from_f32(v).to_bits(),
        })
        .collect()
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
    /// The activation rows at stride `ld_x`. The padding between rows holds a NaN the call
    /// must ignore.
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
        let codes = narrow(dtype, &draw(rng, rows * cols, 1.0 / (cols as f64).sqrt()));
        let mut x = vec![f32::NAN; m * ld_x];
        for (t, row) in draw(rng, m * cols, 1.0).chunks_exact(cols).enumerate() {
            x[t * ld_x..t * ld_x + cols].copy_from_slice(row);
        }
        Self {
            shape,
            dtype,
            codes,
            x,
        }
    }

    fn buffers(&self, rig: &Rig, extra: (usize, usize, usize)) -> (Padded, Padded, Padded) {
        let need = dense_gemv_bytes(self.shape, self.dtype).expect("the bytes of the call");
        let w = Padded::new(&rig.ctx, &code_bytes(&self.codes), extra.0);
        let x = Padded::new(&rig.ctx, &f32_bytes(&self.x), extra.1);
        let y = Padded::new(&rig.ctx, &sentinel(need.y), extra.2);
        (w, x, y)
    }

    fn call<'b>(&self, w: &'b Padded, x: &'b Padded, y: &'b Padded) -> DenseGemvCall<'b> {
        DenseGemvCall {
            shape: self.shape,
            dtype: self.dtype,
            w: w.all(),
            x: x.all(),
            y: y.all(),
        }
    }
}

/// The result of the one-row product on the same inputs.
fn reference_bytes(rig: &Rig, c: &Case, extra: (usize, usize, usize)) -> Vec<u8> {
    let (w, x, y) = c.buffers(rig, extra);
    rig.ctx
        .dense_gemv(c.call(&w, &x, &y))
        .expect("the one-row product");
    y.read("y")
}

fn assert_inputs_unchanged(c: &Case, w: &Padded, x: &Padded) {
    assert_eq!(
        w.read("w"),
        code_bytes(&c.codes),
        "the call changed the weights"
    );
    assert_eq!(
        x.read("x"),
        f32_bytes(&c.x),
        "the call changed the activations"
    );
}

#[test]
fn default_tiling_is_one_weight_row_a_group() {
    for m in [2usize, 4, 8, 9, 16] {
        for rows in [64usize, 1024, 2304, 3072, 200_058] {
            assert_eq!(
                Tiling::for_rows(m, rows),
                Tiling::Rows1,
                "m={m} rows={rows}: expected Rows1"
            );
        }
    }
}

#[test]
fn every_row_has_the_bits_of_the_one_row_product() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x6E_E8_03_01);
    // Inkling 2 Mini, a layer: the fused query and u projection and the attention gate
    // `[3072, 2304]`, k and v `[1024, 2304]`, the down `[2304, 3072]`, the visit's down
    // `[64, 4608]`; a weight with a column tail `[100, 520]`, one off the vector path
    // `[37, 100]`, and the wide-stride pair.
    let shapes = [
        DenseGemvShape::packed(2, 3072, 2304),
        DenseGemvShape::packed(5, 3072, 2304),
        DenseGemvShape::packed(16, 3072, 2304),
        DenseGemvShape::packed(16, 1024, 2304),
        DenseGemvShape::packed(16, 384, 2304),
        DenseGemvShape::packed(16, 2304, 3072),
        DenseGemvShape::packed(16, 64, 4608),
        DenseGemvShape::packed(9, 100, 520),
        DenseGemvShape::packed(16, 37, 100),
        DenseGemvShape {
            m: 16,
            rows: 100,
            cols: 2304,
            ld_x: 2308,
            ld_y: 104,
        },
    ];
    // On the 16-byte grid: the vector path. Eight bytes in for the weights and the
    // activations: the scalar path.
    let extras = [(0, 0, 0), (8, 8, 4)];
    for dtype in [DenseDtype::F16, DenseDtype::Bf16] {
        for &shape in &shapes {
            let case = Case::new(&mut rng, shape, dtype);
            for extra in extras {
                let want = reference_bytes(&rig, &case, extra);
                for tiling in Tiling::ALL {
                    let (w, x, y) = case.buffers(&rig, extra);
                    rig.ctx
                        .dense_gemm_tiled(case.call(&w, &x, &y), tiling, 1)
                        .expect("a valid call");
                    assert_inputs_unchanged(&case, &w, &x);
                    assert_eq!(
                        y.read("y"),
                        want,
                        "{dtype:?} {shape:?} {extra:?} {tiling:?}: the bytes differ from the one-row product's"
                    );
                }
            }
        }
    }
}

#[test]
fn bad_arguments_are_refused_before_any_launch() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x0B4D_A602);
    // Buffers for a call of the widest shape of the refusals.
    let wide = DenseGemvShape::packed(GEMM_MAX_M, 16, 256);
    let case = Case::new(&mut rng, wide, DenseDtype::Bf16);
    let (w, x, y) = case.buffers(&rig, (0, 0, 0));
    let sentinel_y = y.read("y");
    let refused = |shape: DenseGemvShape, text: &str| {
        let call = DenseGemvCall {
            shape,
            dtype: case.dtype,
            w: w.all(),
            x: x.all(),
            y: y.all(),
        };
        let error = rig.ctx.dense_gemm(call).expect_err("a refused call");
        let crate::EngError::BadRequest(message) = error else {
            panic!("{error:?}")
        };
        assert!(message.contains(text), "{message:?} lacks {text:?}");
        assert_eq!(y.read("y"), sentinel_y, "a refused call wrote the result");
    };
    refused(DenseGemvShape::packed(1, 16, 256), "2 to 16 rows");
    refused(
        DenseGemvShape::packed(GEMM_MAX_M + 1, 16, 256),
        "2 to 16 rows",
    );
    refused(DenseGemvShape::packed(0, 16, 256), "2 to 16 rows");
    refused(
        DenseGemvShape::packed(4, 0, 256),
        "within the dense matvec's bounds",
    );
    refused(
        DenseGemvShape::packed(4, 16, 0),
        "within the dense matvec's bounds",
    );
    refused(
        DenseGemvShape {
            m: 4,
            rows: 16,
            cols: 256,
            ld_x: 255,
            ld_y: 16,
        },
        "within the dense matvec's bounds",
    );
    // The result over the activations, and over the weights.
    let overlap = DenseGemvCall {
        shape: DenseGemvShape::packed(4, 16, 256),
        dtype: DenseDtype::Bf16,
        w: w.all(),
        x: x.all(),
        y: x.all(),
    };
    let error = rig
        .ctx
        .dense_gemm(overlap)
        .expect_err("the result over the activations");
    let crate::EngError::BadRequest(message) = error else {
        panic!("{error:?}")
    };
    assert!(message.contains("overlaps"), "{message:?}");
    assert_eq!(
        x.read("x"),
        f32_bytes(&case.x),
        "a refused call wrote the activations"
    );
    assert_eq!(y.read("y"), sentinel_y, "a refused call wrote the result");
}

#[test]
fn a_weight_that_is_not_finite_is_refused_and_leaves_its_row_unwritten_for_every_row() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x1E_F1_1E_06);
    let (m, rows, cols) = (16, 16, 256);
    let shape = DenseGemvShape::packed(m, rows, cols);
    let cases = [
        (DenseDtype::F16, f16::INFINITY.to_bits()),
        (DenseDtype::Bf16, bf16::INFINITY.to_bits()),
    ];
    for (dtype, code) in cases {
        let mut case = Case::new(&mut rng, shape, dtype);
        case.codes[5 * cols + 100] = code;
        let (w, x, y) = case.buffers(&rig, (0, 0, 0));
        let error = rig
            .ctx
            .dense_gemm(case.call(&w, &x, &y))
            .expect_err("a weight that is not finite must be refused");
        let crate::EngError::BadRequest(text) = error else {
            panic!("{error:?}")
        };
        assert!(text.contains("not finite"), "{text:?}");
        let got = floats(&y.read("y"));
        for t in 0..m {
            assert!(
                got[t * rows + 5].to_bits() == SENT_BITS,
                "row {t}: the row of the weight that is not finite was written"
            );
        }
        // The other rows are the one-row product's on the same weights, which it refuses too.
        let (rw, rx, ry) = case.buffers(&rig, (0, 0, 0));
        assert!(
            rig.ctx.dense_gemv(case.call(&rw, &rx, &ry)).is_err(),
            "the one-row product did not refuse the weight"
        );
        assert_eq!(y.read("y"), ry.read("y"), "the written rows differ");
    }
}

#[test]
#[ignore = "prints the dense product's time on this device"]
fn dense_gemm_is_timed() {
    let rig = Rig::new();
    let mut rng = Rng::new(0xD3_5E_6E_0A);
    println!(
        "device: {} live bytes before the timing",
        rig.ctx.live_bytes()
    );
    // Inkling 2 Mini's BF16 dense weights, the prefill blocks of four and sixteen rows.
    let shapes = [
        (3072usize, 2304usize),
        (2304, 3072),
        (1024, 2304),
        (200058, 2304),
    ];
    for (rows, cols) in shapes {
        for m in [4usize, 16] {
            for tiling in Tiling::ALL {
                time_shape(
                    &rig,
                    &mut rng,
                    DenseGemvShape::packed(m, rows, cols),
                    tiling,
                );
            }
        }
    }
}

/// Checks one BF16 shape against the one-row product's bytes, then prints its time with the one-row
/// product on the same rows for comparison. The time is the median of 21 single launches and the
/// mean of 16 launches back to back.
fn time_shape(rig: &Rig, rng: &mut Rng, shape: DenseGemvShape, tiling: Tiling) {
    let DenseGemvShape { m, rows, cols, .. } = shape;
    let case = Case::new(rng, shape, DenseDtype::Bf16);
    let (w, x, y) = case.buffers(rig, (0, 0, 0));
    let (rw, rx, ry) = case.buffers(rig, (0, 0, 0));
    rig.ctx
        .dense_gemm_tiled(case.call(&w, &x, &y), tiling, 1)
        .expect("a valid call");
    rig.ctx
        .dense_gemv(case.call(&rw, &rx, &ry))
        .expect("the one-row product");
    assert_eq!(
        y.read("y"),
        ry.read("y"),
        "the bytes differ from the one-row product's"
    );
    let need = dense_gemv_bytes(shape, case.dtype).expect("the bytes of the call");
    let one = || {
        rig.ctx
            .dense_gemm_tiled(case.call(&w, &x, &y), tiling, 1)
            .expect("one timed launch")
    };
    for _ in 0..5 {
        one();
    }
    let mut singles: Vec<u64> = (0..21).map(|_| one()).collect();
    singles.sort_unstable();
    let single = singles[singles.len() / 2];
    let chain = rig
        .ctx
        .dense_gemm_tiled(case.call(&w, &x, &y), tiling, 16)
        .expect("sixteen timed launches")
        / 16;
    let mut matvec: Vec<u64> = (0..21)
        .map(|_| {
            rig.ctx
                .dense_gemv_timed(case.call(&rw, &rx, &ry), 1)
                .expect("one timed matvec launch")
        })
        .collect();
    matvec.sort_unstable();
    let rate = |ns: u64| 2.0 * (m * rows * cols) as f64 / (ns as f64 / 1e9) / 1e12;
    println!(
        "BF16 m {m} r{} [{rows}, {cols}] {:.1} MB: one launch {} us at {:.2} TFLOP/s, sixteen back to back {} us at {:.2} TFLOP/s; the one-row product on the rows {} us",
        tiling.rows(),
        need.w as f64 / 1e6,
        single as f64 / 1e3,
        rate(single),
        chain as f64 / 1e3,
        rate(chain),
        matvec[matvec.len() / 2] as f64 / 1e3,
    );
}

#[test]
fn mma_dispatch_boundary_and_precedence_table() {
    // Scalar vs MMA empirical M4 Max crossover boundaries (`MmaTiling::should_use_mma`).
    for rows in [
        24usize, 63, 64, 255, 256, 1023, 1024, 2048, 2559, 2560, 3072, 4096, 200_058,
    ] {
        assert!(!MmaTiling::should_use_mma(2, rows), "m=2 rows={rows}");
        assert!(!MmaTiling::should_use_mma(8, rows), "m=8 rows={rows}");
        assert_eq!(
            MmaTiling::should_use_mma(9, rows),
            rows >= 2560,
            "m=9 rows={rows}"
        );
        assert_eq!(
            MmaTiling::should_use_mma(16, rows),
            rows >= 2560,
            "m=16 rows={rows}"
        );
        assert_eq!(
            MmaTiling::should_use_mma(17, rows),
            rows >= 1024,
            "m=17 rows={rows}"
        );
        assert_eq!(
            MmaTiling::should_use_mma(32, rows),
            rows >= 1024,
            "m=32 rows={rows}"
        );
        assert_eq!(
            MmaTiling::should_use_mma(33, rows),
            rows >= 256,
            "m=33 rows={rows}"
        );
        assert_eq!(
            MmaTiling::should_use_mma(47, rows),
            rows >= 256,
            "m=47 rows={rows}"
        );
        assert_eq!(
            MmaTiling::should_use_mma(48, rows),
            rows >= 64,
            "m=48 rows={rows}"
        );
        assert_eq!(
            MmaTiling::should_use_mma(64, rows),
            rows >= 64,
            "m=64 rows={rows}"
        );
        assert_eq!(
            MmaTiling::should_use_mma(96, rows),
            rows >= 64,
            "m=96 rows={rows}"
        );
    }

    // Tile selection and overlapping predicate precedence (`MmaTiling::for_shape`):
    // `Mma64x64` takes precedence over `Mma64x32` when `rows >= 4096 && m >= 43` (e.g. m=43..47).
    assert_eq!(MmaTiling::for_shape(42, 4096), MmaTiling::Mma32x32);
    assert_eq!(MmaTiling::for_shape(43, 4096), MmaTiling::Mma64x64);
    assert_eq!(MmaTiling::for_shape(47, 4096), MmaTiling::Mma64x64);
    assert_eq!(MmaTiling::for_shape(43, 200_058), MmaTiling::Mma64x64);
    assert_eq!(MmaTiling::for_shape(64, 200_058), MmaTiling::Mma64x64);

    // `Mma64x64` takes precedence at `rows >= 3072 && m >= 96`, while `m=64` stays `Mma32x32`.
    assert_eq!(MmaTiling::for_shape(64, 3072), MmaTiling::Mma32x32);
    assert_eq!(MmaTiling::for_shape(95, 3072), MmaTiling::Mma32x32);
    assert_eq!(MmaTiling::for_shape(96, 3072), MmaTiling::Mma64x64);
    assert_eq!(MmaTiling::for_shape(96, 3071), MmaTiling::Mma32x32);

    // `Mma64x32` window: `m in 33..=47` and `rows in 2048..4096`.
    assert_eq!(MmaTiling::for_shape(32, 2304), MmaTiling::Mma32x32);
    assert_eq!(MmaTiling::for_shape(33, 2047), MmaTiling::Mma32x32);
    assert_eq!(MmaTiling::for_shape(33, 2048), MmaTiling::Mma64x32);
    assert_eq!(MmaTiling::for_shape(43, 2304), MmaTiling::Mma64x32);
    assert_eq!(MmaTiling::for_shape(47, 3072), MmaTiling::Mma64x32);
    assert_eq!(MmaTiling::for_shape(47, 4095), MmaTiling::Mma64x32);
    assert_eq!(MmaTiling::for_shape(48, 2304), MmaTiling::Mma32x32);

    // Unsupported `m < 2` is refused before any Metal launch.
    let rig = Rig::new();
    let mut rng = Rng::new(0x51CE_0001);
    let shape = DenseGemvShape::packed(1, 64, 64);
    let case = Case::new(&mut rng, shape, DenseDtype::Bf16);
    let (w, x, y) = case.buffers(&rig, (0, 0, 0));
    assert!(
        rig.ctx.dense_gemm_mma(case.call(&w, &x, &y)).is_err(),
        "m=1 must be refused by dense_gemm_mma"
    );
}

#[test]
fn dense_gemm_mma_matches_one_row_product_across_shapes_and_dtypes() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x51_CE_00_03);
    // Cover Inkling BF16 shapes, non-multiple-of-32 columns/rows, wide strides, and M across
    // all dispatch tiers (m <= 4 fallback, 5..=32 32x32, 33..=47 64x32, >= 48 64x64).
    let shapes = [
        DenseGemvShape::packed(2, 64, 128),
        DenseGemvShape::packed(5, 384, 2304),
        DenseGemvShape::packed(16, 1024, 2304),
        DenseGemvShape::packed(32, 3072, 2304),
        DenseGemvShape::packed(43, 2304, 3072),
        DenseGemvShape::packed(64, 64, 4608),
        DenseGemvShape::packed(71, 37, 100),
        // Odd `cols >= 9` exercises the 2-byte-aligned scalar fallback in `mma_widen8`.
        DenseGemvShape::packed(19, 37, 13),
        DenseGemvShape {
            m: 51,
            rows: 100,
            cols: 520,
            ld_x: 524,
            ld_y: 104,
        },
    ];
    for dtype in [DenseDtype::F16, DenseDtype::Bf16] {
        for &shape in &shapes {
            let case = Case::new(&mut rng, shape, dtype);
            let want_bytes = reference_bytes(&rig, &case, (0, 0, 0));
            let want = floats(&want_bytes);

            // Auto-selected `dense_gemm_mma` (exercises m<=4 fallback and MmaTiling::for_shape).
            {
                let (w, x, y) = case.buffers(&rig, (0, 0, 0));
                rig.ctx
                    .dense_gemm_mma(case.call(&w, &x, &y))
                    .expect("dense_gemm_mma valid call");
                assert_inputs_unchanged(&case, &w, &x);
                let got = floats(&y.read("y"));
                assert_eq!(got.len(), want.len());
                for t in 0..shape.m {
                    for r in 0..shape.rows {
                        let idx = t * shape.ld_y + r;
                        let d = (got[idx] - want[idx]).abs();
                        assert!(
                            d <= 5e-4 + 1e-4 * want[idx].abs(),
                            "auto MMA {dtype:?} {shape:?} ({t},{r}): got={} want={} diff={d}",
                            got[idx],
                            want[idx]
                        );
                    }
                    // Padding past `rows` up to `ld_y` (between rows) must remain untouched at sentinel.
                    if t + 1 < shape.m {
                        for r in shape.rows..shape.ld_y {
                            let idx = t * shape.ld_y + r;
                            assert_eq!(
                                got[idx].to_bits(),
                                SENT_BITS,
                                "auto MMA overwrote padding at ({t},{r})"
                            );
                        }
                    }
                }
            }

            // Explicitly test all 3 MMA tiles on representative non-trivial shapes.
            if shape.m >= 16 && shape.rows <= 1024 {
                for tiling in MmaTiling::ALL {
                    let (w, x, y) = case.buffers(&rig, (0, 0, 0));
                    rig.ctx
                        .dense_gemm_mma_tiled(case.call(&w, &x, &y), tiling, 1)
                        .expect("dense_gemm_mma_tiled valid call");
                    let got = floats(&y.read("y"));
                    for t in 0..shape.m {
                        for r in 0..shape.rows {
                            let idx = t * shape.ld_y + r;
                            let d = (got[idx] - want[idx]).abs();
                            assert!(
                                d <= 5e-4 + 1e-4 * want[idx].abs(),
                                "{tiling:?} {dtype:?} {shape:?} ({t},{r}): got={} want={} diff={d}",
                                got[idx],
                                want[idx]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn dense_gemm_mma_marks_nonfinite_weight_and_leaves_only_bad_row_unwritten() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x51CE_0BAD);
    let shape = DenseGemvShape::packed(35, 96, 132);
    for dtype in [DenseDtype::F16, DenseDtype::Bf16] {
        let mut case = Case::new(&mut rng, shape, dtype);
        let bad_row = 37usize;
        let bad_col = 73usize;
        let nan_bits = match dtype {
            DenseDtype::F16 => f16::NAN.to_bits(),
            DenseDtype::Bf16 => bf16::NAN.to_bits(),
        };
        case.codes[bad_row * shape.cols + bad_col] = nan_bits;
        for tiling in MmaTiling::ALL {
            let (w, x, y) = case.buffers(&rig, (0, 0, 0));
            let err = rig
                .ctx
                .dense_gemm_mma_tiled(case.call(&w, &x, &y), tiling, 1)
                .expect_err("nonfinite weight must be refused");
            let msg = format!("{err:?}").to_ascii_lowercase();
            assert!(
                msg.contains("finite") || msg.contains("non"),
                "unexpected error text for {tiling:?}: {err:?}"
            );
            let got = floats(&y.read("y"));
            for t in 0..shape.m {
                assert_eq!(
                    got[t * shape.ld_y + bad_row].to_bits(),
                    SENT_BITS,
                    "{tiling:?} {dtype:?}: bad row {bad_row} was written for token {t}"
                );
            }
        }
    }
}

#[test]
#[ignore = "benchmarks dense BF16/F16 MMA tilings against scalar m16_r1 on Apple Silicon"]
fn dense_gemm_mma_is_timed() {
    let rig = Rig::new();
    let mut rng = Rng::new(0x51_CE_30_00);
    let shapes = [
        (3072usize, 2304usize),
        (2304, 3072),
        (1024, 2304),
        (384, 2304),
        (64, 4608),
        (200_058, 2304),
    ];
    let ms = [4usize, 8, 16, 32, 43, 64, 128];
    for (rows, cols) in shapes {
        for m in ms {
            if rows > 10_000 && m > 64 {
                continue;
            }
            let shape = DenseGemvShape::packed(m, rows, cols);
            let case = Case::new(&mut rng, shape, DenseDtype::Bf16);
            let (w, x, y) = case.buffers(&rig, (0, 0, 0));
            let reps = if rows > 10_000 { 4usize } else { 16usize };

            // Baseline: tiled `dense_gemm` (16-row chunks) + `dense_gemv` tail.
            let run_base = || -> u64 {
                let mut frame = rig.ctx.frame_of(reps * m.div_ceil(GEMM_MAX_M));
                for _ in 0..reps {
                    let mut done = 0usize;
                    while done < m {
                        let take = (m - done).min(GEMM_MAX_M);
                        let sub = DenseGemvCall {
                            shape: DenseGemvShape::packed(take, rows, cols),
                            dtype: DenseDtype::Bf16,
                            w: w.all(),
                            x: x.range(done * cols * 4, take * cols * 4),
                            y: y.range(done * rows * 4, take * rows * 4),
                        };
                        if take >= 2 {
                            frame.dense_gemm(sub).unwrap();
                        } else {
                            frame.dense_gemv(sub).unwrap();
                        }
                        done += take;
                    }
                }
                frame.drain().unwrap() / reps as u64
            };
            let _ = run_base();
            let base_ns = run_base();

            let mut mma_ns = [0u64; 3];
            for (idx, tiling) in MmaTiling::ALL.into_iter().enumerate() {
                let _ = rig
                    .ctx
                    .dense_gemm_mma_tiled(case.call(&w, &x, &y), tiling, 2)
                    .unwrap();
                mma_ns[idx] = rig
                    .ctx
                    .dense_gemm_mma_tiled(case.call(&w, &x, &y), tiling, reps)
                    .unwrap()
                    / reps as u64;
            }
            let best_ns = mma_ns.into_iter().min().unwrap();
            let flops = 2.0 * (m * rows * cols) as f64;
            let bytes = (rows * cols * 2 + m * cols * 4 + m * rows * 4) as f64;
            let tflops = flops / (best_ns as f64 * 1e-9) / 1e12;
            let gbps = bytes / (best_ns as f64 * 1e-9) / 1e9;
            println!(
                "BF16 [{rows:6}x{cols:4}] m={m:3} | base={:7.1}us | mma32x32={:7.1}us mma64x32={:7.1}us mma64x64={:7.1}us | best={:5.2}x | {:5.2} TFLOPS {:5.1} GB/s",
                base_ns as f64 / 1e3,
                mma_ns[0] as f64 / 1e3,
                mma_ns[1] as f64 / 1e3,
                mma_ns[2] as f64 / 1e3,
                base_ns as f64 / best_ns as f64,
                tflops,
                gbps,
            );
        }
    }
}

#[test]
fn dense_gemm_mma_env_switch_follows_fail_safe_default_on_policy() {
    const CHILD: &str = "kernels::metal::resident::dense_gemm::tests::dense_gemm_mma_env_switch_follows_fail_safe_default_on_policy";
    if std::env::var_os("DENSE_GEMM_MMA_SWITCH_CHILD").is_some() {
        println!("dense_gemm_mma={}", super::dense_gemm_mma_enabled());
        return;
    }
    let exe = std::env::current_exe().expect("test binary");
    let cases: &[(Option<&str>, bool)] = &[
        (None, true),
        (Some("1"), true),
        (Some("true"), true),
        (Some(" ON "), true),
        (Some("yes"), false),
        (Some("0"), false),
        (Some("false"), false),
        (Some("off"), false),
        (Some(""), false),
        (Some("maybe"), false),
        (Some("0\r"), false),
        (Some("flase"), false),
    ];
    for &(val, want) in cases {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
            .env("DENSE_GEMM_MMA_SWITCH_CHILD", "1")
            .env_remove("FIFI_METAL_DENSE_GEMM_MMA");
        if let Some(v) = val {
            cmd.env("FIFI_METAL_DENSE_GEMM_MMA", v);
        }
        let out = cmd.output().expect("spawn dense_gemm_mma switch child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let needle = format!("dense_gemm_mma={want}");
        assert!(
            out.status.success() && stdout.contains(&needle),
            "case ({val:?}) expected {needle:?}, got status={} stdout:\n{stdout}",
            out.status
        );
    }
    // Non-UTF-8 rollback value must fail safe to disabled.
    {
        use std::os::unix::ffi::OsStrExt;
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
            .env("DENSE_GEMM_MMA_SWITCH_CHILD", "1")
            .env(
                "FIFI_METAL_DENSE_GEMM_MMA",
                std::ffi::OsStr::from_bytes(b"\xff"),
            );
        let out = cmd
            .output()
            .expect("spawn non-utf8 dense_gemm_mma switch child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("dense_gemm_mma=false"),
            "non-UTF-8 rollback failed:\n{stdout}"
        );
    }
}
