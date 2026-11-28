//! Device tests (Mac) of the dense product of several rows against the one-row product: the
//! bytes of the whole result buffer of a call equal the bytes of [`MetalContext::dense_gemv`]
//! on the same inputs, bits and padding alike, for both dtypes, the vector and the scalar
//! path, strides wider than the rows, rows and columns that are not multiples of a tile, and
//! every tiling. The inputs must be unchanged. Each refusal is a `BadRequest` before any
//! launch and leaves the output untouched; a weight that is not finite is refused and leaves
//! its row unwritten for every row of the call. The suite runs with `--test-threads=1`, because
//! two tests of it hold adapter leases.

use half::{bf16, f16};

use super::{GEMM_MAX_M, Tiling};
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
    /// The activation rows at stride `ld_x`; the padding between rows holds a NaN the call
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

/// Checks one BF16 shape against the one-row product's bytes, then prints its time: the
/// median of 21 single launches and the mean of 16 launches back to back, with the one-row
/// product on the same rows for comparison.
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
