//! Device tests of `matvec_q` (the Rust wrapper against the in-house native matvec kernels).
//! Device tests assume `--test-threads=1`.
//!
//! The host reference decodes the native GGUF blocks and the stored `block_q8_1` values exactly
//! as the kernels read them, and accumulates in f64. Each kernel accumulates f32 in a fixed warp
//! order, so the tolerance is `64 * 2^-24 * sum(|term|)` per output. The test reports the max error
//! and the max error ratio.
//!
//! Q5_0 note: both dense and expert Q5_0 kernels fold `-16` directly into signed int8 weights
//! (`q - 16 in [-16, 15]`) and match the unified `d * (q - 16) * (xd * xq)` reference without
//! reading `q8_1.ds.y`.

use super::{MatvecCall, QuantType, matvec_needs};
use crate::EngError;
use crate::kernels::cuda::native::device_info;
use crate::kernels::cuda::resident::matvec_expert::{ExpertKernel, ExpertMatvecCall};
use crate::kernels::cuda::resident::quantize_q8_1::{MATRIX_ROW_PADDING, QuantizeCall, q8_1_bytes};
use crate::kernels::cuda::testkit;
use crate::kernels::cuda::{CapturePlan, CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

/// The shapes of tests 2 and 4: (k, rows).
pub(in crate::kernels::cuda) const SHAPES: [(usize, usize); 5] = [
    (2048, 512),
    (512, 2048),
    (4096, 2048),
    (2048, 32),
    (2048, 8192),
];

/// k 2304 (nine K-blocks, on every type's grid) pads to 2560: the activation columns of an
/// `ncols` launch are 80 q8_1 blocks apart, not 72. Every shape of `SHAPES` has k % 512 == 0,
/// where the padded and the unpadded stride coincide, so this one pins the column stride.
pub(in crate::kernels::cuda) const PADDED_SHAPE: (usize, usize) = (2304, 64);

const TYPES: [QuantType; 4] = [
    QuantType::Q4K,
    QuantType::Q50,
    QuantType::Q6K,
    QuantType::Q80,
];

/// Host-side block layout and reference of the four matvec types, shared with the expert tests.
pub(in crate::kernels::cuda) mod reference {
    use super::*;

    fn half_at(bytes: &[u8], at: usize) -> f32 {
        testkit::f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
    }

    /// Unsigned quant of Q6_K element i (ggml's dequantize_row_q6_K layout).
    fn q6_of(block: &[u8], i: usize) -> i32 {
        let (half, quarter, l) = (i / 128, (i % 128) / 32, i % 32);
        let ql = block[64 * half + l + 32 * (quarter & 1)];
        let qh = block[128 + 32 * half + l];
        let lo4 = if quarter < 2 { ql & 0xF } else { ql >> 4 };
        (lo4 as i32) | ((((qh >> (2 * quarter)) & 3) as i32) << 4)
    }

    /// One of the 16 packed 6-bit sub-scales of the ggml aux shuffle. It mirrors
    /// `Q3kDecoder::scale_of` (prefill/gemm_dq_decoders.cuh) and the CPU oracle. Scale `is` is byte
    /// is&3 of row is>>2. That scale is the low nibble of ks[(row&1)*4 + byte] at shift 4*(row>>1),
    /// plus the 2-bit high field of ks[8+byte] at shift 2*row.
    fn q3k_scale_of(ks: &[u8], is: usize) -> i32 {
        let (row, byte) = (is >> 2, is & 3);
        let lo = ((ks[(row & 1) * 4 + byte] >> (4 * (row >> 1))) & 0x0f) as i32;
        let hi = (((ks[8 + byte] >> (2 * row)) & 0x03) as i32) << 4;
        lo | hi
    }

    pub(in crate::kernels::cuda) fn weight_value(ty: QuantType, block: &[u8], i: usize) -> f64 {
        match ty {
            QuantType::Q80 => half_at(block, 0) as f64 * (block[2 + i] as i8) as f64,
            // Q4_0 reads the CPU oracle (weights/gguf_dequant.rs), written from the
            // ggml reference layout, not a formula beside the kernel.
            QuantType::Q40 => f64::from(
                crate::weights::dequantize(crate::weights::GgufType::Q40, block)
                    .expect("q4_0 dequant")[i],
            ),
            QuantType::Q50 => {
                let d = half_at(block, 0) as f64;
                let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
                let nib = if i < 16 {
                    (block[6 + i] & 0xF) as i32
                } else {
                    (block[6 + i - 16] >> 4) as i32
                };
                let q = nib | (((qh >> i) & 1) as i32) << 4;
                d * (q - 16) as f64
            }
            QuantType::Q4K => {
                let (d, dmin) = (half_at(block, 0) as f64, half_at(block, 2) as f64);
                // ggml's Q4_K layout: within each 64-value unit, the low nibbles of the
                // 32 qs bytes carry values [0, 32) and the high nibbles carry [32, 64);
                // 16 * half + l == i % 32, spelled out to name the quarter.
                let (j, half, nib, l) = (i / 64, (i % 32) / 16, (i % 64) / 32, i % 16);
                let (sc, m) = crate::weights::gguf_dequant::scale_min_k4(i / 32, &block[4..16]);
                let q = (block[16 + 32 * j + 16 * half + l] >> (4 * nib)) & 0xF;
                d * sc as f64 * q as f64 - dmin * m as f64
            }
            QuantType::Q5K => {
                let (d, dmin) = (half_at(block, 0) as f64, half_at(block, 2) as f64);
                // 4 chunks of 64 values: [64c, 64c+32) low nibbles with qh bit 2c, [64c+32,
                // 64c+64) high nibbles with qh bit 2c+1; the scales of the two halves are the
                // packed 6-bit pairs of chunk c. Mirrors gguf_dequant.rs::q5_k.
                let (chunk, half, l) = (i / 64, (i % 64) / 32, i % 32);
                let (sc, m) =
                    crate::weights::gguf_dequant::scale_min_k4(2 * chunk + half, &block[4..16]);
                let hi = if block[16 + l] & (1u8 << (2 * chunk + half)) != 0 {
                    16
                } else {
                    0
                };
                let q = ((block[48 + 32 * chunk + l] >> (4 * half)) & 0xF) as i32 + hi;
                d * sc as f64 * q as f64 - dmin * m as f64
            }
            QuantType::Q3K => {
                let d = half_at(block, 108) as f64;
                // Mirrors Q3kDecoder and the CPU oracle: value i lives in chunk c = i/64,
                // reads qs bit pair 2*j and hmask bit 4*(c>>1) + j with j = 2*(c&1) +
                // (i%64)/32, at group g2 = (i%32)/16 and low nibble l = i%16; a CLEAR
                // hmask bit subtracts 4, and the sub-scale is biased by 32.
                let (c, jp, g2, l) = (i / 64, (i % 64) / 32, (i % 32) / 16, i % 16);
                let j = 2 * (c & 1) + jp;
                let qv = ((block[32 + 32 * (c >> 1) + 16 * g2 + l] >> (2 * j)) & 3) as i32
                    - if block[16 * g2 + l] & (1 << (4 * (c >> 1) + j)) == 0 {
                        4
                    } else {
                        0
                    };
                let sc = q3k_scale_of(&block[96..108], (c >> 1) * 8 + 2 * j + g2) - 32;
                d * sc as f64 * qv as f64
            }
            QuantType::Q6K => {
                let d = half_at(block, 208) as f64;
                let sc = block[192 + i / 16] as i8;
                d * sc as f64 * (q6_of(block, i) - 32) as f64
            }
            // IQ4_XS reads the CPU oracle (weights/gguf_dequant.rs) directly, like Q4_0:
            // the value table and the packed 6-bit scales belong to the oracle, not to a
            // formula beside the kernel.
            QuantType::Iq4Xs => f64::from(
                crate::weights::dequantize(crate::weights::GgufType::Iq4Xs, block)
                    .expect("iq4_xs dequant")[i],
            ),
            // The codebook types are tested in resident/matvec_gguf.rs against the oracle.
            QuantType::Iq4Nl
            | QuantType::Iq2S
            | QuantType::Iq3Xxs
            | QuantType::Iq2Xxs
            | QuantType::Q20
            | QuantType::Iq2Xs
            | QuantType::Iq3S
            | QuantType::Q2K
            | QuantType::Iq1S
            | QuantType::Iq1M
            | QuantType::Mxfp4 => unreachable!("the codebook types have their own tests"),
        }
    }

    /// The Q8_0 fused form of the in-house kernel, mirrored on the host. It computes an exact
    /// integer dp4a per 32-value block and folds both f16 scales into one f32 multiply. It adds one
    /// fused multiply-add per block into the b&32 split accumulators, then runs the lane xor-tree
    /// reduce. `f32::mul_add` is the single-rounding fused form that the kernel pins with
    /// `__fmaf_rn`. This function is the arithmetic contract that the device test compares against
    /// bit-for-bit. The host golden test below pins this contract without a card.
    pub(super) fn q80_fused_row_dot(w_row: &[u8], x_q8_col: &[u8], k: usize) -> f32 {
        let w_blocks = k / 32;
        let mut lane_part = [0.0f32; 32];
        for (lane, part) in lane_part.iter_mut().enumerate() {
            let (mut acc0, mut acc1) = (0.0f32, 0.0f32);
            let mut b = lane;
            while b < w_blocks {
                let wb = &w_row[b * 34..];
                let d_w = half_at(wb, 0);
                let xb = &x_q8_col[b * 36..];
                let d_x = half_at(xb, 0);
                let mut d = 0i32;
                for i in 0..8 {
                    let q = &wb[2 + i * 4..];
                    let a = &xb[4 + i * 4..];
                    for j in 0..4 {
                        d += q[j] as i8 as i32 * a[j] as i8 as i32;
                    }
                }
                let s = d_w * d_x;
                if b & 32 != 0 {
                    acc1 = f32::mul_add(s, d as f32, acc1);
                } else {
                    acc0 = f32::mul_add(s, d as f32, acc0);
                }
                b += 32;
            }
            *part = acc0 + acc1;
        }
        for o in [16usize, 8, 4, 2, 1] {
            let prev = lane_part;
            for l in 0..32 {
                lane_part[l] = prev[l] + prev[l ^ o];
            }
        }
        lane_part[0]
    }

    /// One stored `q8_1` block: `(d, qs)` of `values_per_block` 32 (`ds.y` is zeroed/unused).
    pub(super) fn q8_1_block(bytes: &[u8], at: usize) -> (f32, Vec<i8>) {
        let d = half_at(bytes, at);
        let qs = (0..32).map(|i| bytes[at + 4 + i] as i8).collect();
        (d, qs)
    }

    /// The reference dot of one output row against one activation row of q8_1 blocks, with the
    /// sum of the absolute terms for the tolerance.
    pub(in crate::kernels::cuda) fn reference_dot(
        ty: QuantType,
        w: &[u8],
        x_q8: &[u8],
        k: usize,
    ) -> (f64, f64) {
        let (qk, bb) = (ty.block_size(), ty.block_bytes());
        let blocks = k / qk;
        // One q8_1 block per 32 values: a 256-value K-quant block reads eight of them.
        let x_all: Vec<(f32, Vec<i8>)> = (0..k / 32).map(|b| q8_1_block(x_q8, b * 36)).collect();
        let mut sum = 0.0f64;
        let mut abs = 0.0f64;
        for b in 0..blocks {
            let block = &w[b * bb..(b + 1) * bb];
            for i in 0..qk {
                let (xd, xq) = &x_all[b * (qk / 32) + i / 32];
                let term = weight_value(ty, block, i) * (*xd as f64 * xq[i % 32] as f64);
                sum += term;
                abs += term.abs();
            }
        }
        (sum, abs)
    }

    pub(in crate::kernels::cuda) fn build_weight(
        ty: QuantType,
        rows: usize,
        k: usize,
        rng: &mut testkit::Rng,
    ) -> Vec<u8> {
        let (qk, bb) = (ty.block_size(), ty.block_bytes());
        let mut bytes = vec![0u8; rows * (k / qk) * bb];
        for block in bytes.chunks_mut(bb) {
            let d = 0.05 + rng.below(190) as f64 / 100.0;
            let dmin = 0.01 + rng.below(190) as f64 / 1000.0;
            let d_bits = testkit::f64_to_f16_bits(d);
            let dmin_bits = testkit::f64_to_f16_bits(dmin);
            block[0..2].copy_from_slice(&d_bits.to_le_bytes());
            block[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
            for byte in &mut block[4..] {
                *byte = (rng.next_u64() & 0xFF) as u8;
            }
            if ty == QuantType::Q6K {
                // Q6_K keeps its d half at 208; a fully random one could be NaN or inf, so the
                // builder writes a sane scale there over the random fill.
                let d6 = testkit::f64_to_f16_bits(0.05 + rng.below(190) as f64 / 100.0);
                block[208..210].copy_from_slice(&d6.to_le_bytes());
            }
            if ty == QuantType::Q3K {
                // Same for Q3_K's d half at 108, over the hmask/qs/scales fill.
                let d3 = testkit::f64_to_f16_bits(0.05 + rng.below(190) as f64 / 100.0);
                block[108..110].copy_from_slice(&d3.to_le_bytes());
            }
            if ty == QuantType::Iq4Xs {
                // IQ4_XS keeps a u16 of 2-bit high scale fields at 2; the Q5_K-shaped
                // dmin write above must not stand in for it, or parity never covers
                // random high scale bits.
                block[2] = (rng.next_u64() & 0xFF) as u8;
                block[3] = (rng.next_u64() & 0xFF) as u8;
            }
        }
        bytes
    }
}

/// Uploads a weight and quantizes `ncols` random rows, returning (w, x_q8, x_q8 bytes per row).
fn rig(
    ctx: &CudaContext,
    stream: &DeviceStream,
    ty: QuantType,
    k: usize,
    rows: usize,
    ncols: usize,
    seed: u64,
) -> (DeviceBuffer, DeviceBuffer, usize) {
    let mut rng = testkit::Rng::new(seed);
    let w_bytes = reference::build_weight(ty, rows, k, &mut rng);
    let w = testkit::upload_bytes(ctx, &w_bytes);
    let x: Vec<f32> = (0..ncols * k)
        .map(|_| (rng.normal() as f32) * 0.05)
        .collect();
    let x_f32 = testkit::upload_f32(ctx, &x);
    let x_bytes = q8_1_bytes(k, ncols).expect("size");
    let x_q8 = testkit::upload_filled(ctx, 0xAA, x_bytes);
    ctx.quantize_q8_1(
        stream,
        QuantizeCall {
            x: x_f32.range(0, x.len() * 4).expect("x range"),
            y: x_q8.range(0, x_bytes).expect("y range"),
            k,
            ncols,
        },
    )
    .expect("quantize");
    stream.synchronize().expect("drain");
    let row_bytes = q8_1_bytes(k, 1).expect("size");
    (w, x_q8, row_bytes)
}

fn read_f32(ctx: &CudaContext, buffer: &DeviceBuffer, len: usize) -> Vec<f32> {
    testkit::floats(&testkit::read_bytes(ctx, buffer, len))
}

/// The column-invariant contract of `matvec_q_invariant`, pinned for every quant arm. A wide launch
/// at the column bound matches that many one-column launches over the same weight bytes
/// and activation rows bit-for-bit. That bound is 16 columns for Q8_0, Q4_K, Q5_0 and Q6_K, and 8
/// columns for the remaining formats. The vendored MMVQ launcher alone does not promise this past
/// four columns, because its launch geometry changes with the column count. The plain entry
/// diverged at 5.3e-4 relative, which broke the dense prefill arm. Thus the invariant entry routes
/// Q8_0, Q4_K, Q5_0 and Q6_K to in-house warp-per-row kernels that batch at every width.
#[test]
fn matvec_invariant_columns_match_single_column_launches() {
    if !testkit::device_present("matvec_invariant_columns_match_single_column_launches") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows) = (2560usize, 2048usize);
    for (ti, ty) in [
        QuantType::Q80,
        QuantType::Q4K,
        QuantType::Q50,
        QuantType::Q6K,
        QuantType::Q5K,
        QuantType::Q40,
        QuantType::Q3K,
    ]
    .into_iter()
    .enumerate()
    {
        let ncols = if matches!(
            ty,
            QuantType::Q80 | QuantType::Q4K | QuantType::Q50 | QuantType::Q6K
        ) {
            16
        } else {
            8
        };
        let mut rng = testkit::Rng::new(0xB077_0000 + ti as u64);
        let w_bytes = reference::build_weight(ty, rows, k, &mut rng);
        let w = testkit::upload_bytes(&ctx, &w_bytes);
        let x: Vec<f32> = (0..ncols * k)
            .map(|_| (rng.normal() as f32) * 0.05)
            .collect();

        // Batch: one quantize + one invariant matvec over all ncols columns.
        let x_f32 = testkit::upload_f32(&ctx, &x);
        let x_bytes = q8_1_bytes(k, ncols).expect("size");
        let x_q8 = testkit::upload_filled(&ctx, 0xAA, x_bytes);
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: x_f32.range(0, x.len() * 4).expect("x range"),
                y: x_q8.range(0, x_bytes).expect("y range"),
                k,
                ncols,
            },
        )
        .expect("quantize batch");
        let y_batch = testkit::upload_filled(&ctx, 0, rows * ncols * 4);
        ctx.matvec_q_invariant(
            &stream,
            MatvecCall {
                ty,
                w: w.range(0, w_bytes.len()).expect("w range"),
                x_q8: x_q8.range(0, x_bytes).expect("x range"),
                y: y_batch.range(0, rows * ncols * 4).expect("y range"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec batch");
        let y_batch = read_f32(&ctx, &y_batch, rows * ncols * 4);

        // Single: each column alone through the same entry.
        let one_bytes = q8_1_bytes(k, 1).expect("size");
        for j in 0..ncols {
            let col: Vec<f32> = x[j * k..(j + 1) * k].to_vec();
            let col_f32 = testkit::upload_f32(&ctx, &col);
            let col_q8 = testkit::upload_filled(&ctx, 0xAA, one_bytes);
            ctx.quantize_q8_1(
                &stream,
                QuantizeCall {
                    x: col_f32.range(0, col.len() * 4).expect("x range"),
                    y: col_q8.range(0, one_bytes).expect("y range"),
                    k,
                    ncols: 1,
                },
            )
            .expect("quantize single");
            let y_one = testkit::upload_filled(&ctx, 0, rows * 4);
            ctx.matvec_q_invariant(
                &stream,
                MatvecCall {
                    ty,
                    w: w.range(0, w_bytes.len()).expect("w range"),
                    x_q8: col_q8.range(0, one_bytes).expect("x range"),
                    y: y_one.range(0, rows * 4).expect("y range"),
                    k,
                    rows,
                    ncols: 1,
                },
            )
            .expect("matvec single");
            let y_one = read_f32(&ctx, &y_one, rows * 4);
            let mut worst = 0f64;
            for r in 0..rows {
                let (got, want) = (y_batch[j * rows + r], y_one[r]);
                if got.to_bits() != want.to_bits() {
                    let rel = ((got - want) as f64 / want.abs() as f64).abs();
                    worst = worst.max(rel);
                }
            }
            assert!(
                worst == 0.0,
                "{ty:?} column {j}: batch and single invariant launches differ, worst relative {worst:e}"
            );
        }
    }
}

/// Small-shape twin of `matvec_invariant_columns_match_single_column_launches`: k 256 (one
/// super-block) onto a handful of rows, which is what a synthetic step fixture projects. Both the
/// plain and the invariant entry are checked against single-column launches, and every
/// (entry, type, rows, ncols, column) whose bits differ is printed.
#[test]
fn matvec_small_shapes_columns_match_single_column_launches() {
    if !testkit::device_present("matvec_small_shapes_columns_match_single_column_launches") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let k = 256usize;
    let mut differing = Vec::new();
    let mut checked = 0usize;
    for (ti, ty) in [
        QuantType::Q80,
        QuantType::Q4K,
        QuantType::Q50,
        QuantType::Q6K,
        QuantType::Q5K,
        QuantType::Q40,
        QuantType::Q3K,
    ]
    .into_iter()
    .enumerate()
    {
        let max_ncols = if matches!(
            ty,
            QuantType::Q80 | QuantType::Q4K | QuantType::Q50 | QuantType::Q6K
        ) {
            16
        } else {
            8
        };
        for rows in [1usize, 2, 3, 4, 5, 8, 16, 37, 64, 256] {
            let (w, x_q8, row_bytes) = rig(
                &ctx,
                &stream,
                ty,
                k,
                rows,
                max_ncols,
                0xB08_0000 + ti as u64,
            );
            for (name, invariant) in [("plain", false), ("invariant", true)] {
                let run = |x: DeviceRange<'_>, y: &DeviceBuffer, ncols: usize| {
                    let call = MatvecCall {
                        ty,
                        w: w.range(0, w.bytes()).expect("w range"),
                        x_q8: x,
                        y: y.range(0, rows * ncols * 4).expect("y range"),
                        k,
                        rows,
                        ncols,
                    };
                    if invariant {
                        ctx.matvec_q_invariant(&stream, call)
                    } else {
                        ctx.matvec_q(&stream, call)
                    }
                };
                let mut single = Vec::with_capacity(max_ncols);
                for c in 0..max_ncols {
                    let y = testkit::upload_filled(&ctx, 0, rows * 4);
                    run(
                        x_q8.range(c * row_bytes, row_bytes).expect("x range"),
                        &y,
                        1,
                    )
                    .expect("single");
                    stream.synchronize().expect("drain");
                    single.push(read_f32(&ctx, &y, rows * 4));
                }
                for ncols in 1..=max_ncols {
                    let y = testkit::upload_filled(&ctx, 0, rows * ncols * 4);
                    run(
                        x_q8.range(0, ncols * row_bytes).expect("x range"),
                        &y,
                        ncols,
                    )
                    .expect("batch");
                    stream.synchronize().expect("drain");
                    let got = read_f32(&ctx, &y, rows * ncols * 4);
                    for (c, want) in single.iter().enumerate().take(ncols) {
                        checked += 1;
                        let bad = (0..rows)
                            .filter(|&r| got[c * rows + r].to_bits() != want[r].to_bits())
                            .count();
                        if bad != 0 {
                            differing.push((name, format!("{ty:?}"), rows, ncols, c, bad));
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "matvec small shapes (k {k}): {checked} columns checked; differing (entry, type, rows, ncols, column, rows_hit) = {differing:?}"
    );
    assert!(
        differing.is_empty(),
        "{} of the small-shape columns differ from their single-column launch",
        differing.len()
    );
}

#[test]
fn quant_sizes_are_pure_and_exact() {
    assert_eq!(QuantType::Q4K.block_size(), 256);
    assert_eq!(QuantType::Q4K.block_bytes(), 144);
    assert_eq!(QuantType::Q50.block_size(), 32);
    assert_eq!(QuantType::Q50.block_bytes(), 22);
    assert_eq!(QuantType::Q6K.block_size(), 256);
    assert_eq!(QuantType::Q6K.block_bytes(), 210);
    assert_eq!(QuantType::Q80.block_size(), 32);
    assert_eq!(QuantType::Q80.block_bytes(), 34);
    assert_eq!(QuantType::Q5K.block_size(), 256);
    assert_eq!(QuantType::Q5K.block_bytes(), 176);
    assert_eq!(QuantType::Q5K.weight_bytes(64, 2048), Some(64 * 8 * 176));
    // The ggml_type of every format is its GGUF tensor type id.
    assert_eq!(QuantType::Q5K.ggml(), 13);
    assert_eq!(QuantType::Iq4Nl.ggml(), 20);
    assert_eq!(QuantType::Iq1M.ggml(), 29);
    assert_eq!(QuantType::Q20.ggml(), 42);
    assert_eq!(QuantType::Q3K.block_size(), 256);
    assert_eq!(QuantType::Q3K.block_bytes(), 110);
    assert_eq!(QuantType::Q3K.weight_bytes(64, 2048), Some(64 * 8 * 110));
    assert_eq!(QuantType::Iq4Xs.block_size(), 256);
    assert_eq!(QuantType::Iq4Xs.block_bytes(), 136);
    assert_eq!(QuantType::Iq4Xs.weight_bytes(64, 2048), Some(64 * 8 * 136));
    assert_eq!(QuantType::Q4K.weight_bytes(512, 2048), Some(512 * 8 * 144));
    assert_eq!(
        QuantType::Q80.weight_bytes(8192, 2048),
        Some(8192 * 64 * 34)
    );
    assert_eq!(QuantType::Q4K.weight_bytes(8, 100), None);
    assert_eq!(QuantType::Q4K.weight_bytes(usize::MAX, 256), None);
    assert_eq!(q8_1_bytes(2048, 1), Some(64 * 36));
    assert_eq!(MATRIX_ROW_PADDING, 512);
}

/// Tests the in-house Q5_K kernel against the same host reference machinery as the vendored four.
/// It covers a row count that the vendored matvec would refuse (13: no row groups). It also covers
/// the padded activation shape (2304 pads to 2560 on the x side only).
#[test]
fn matvec_q5k_matches_the_integer_reference() {
    if !testkit::device_present("matvec_q5k_matches_the_integer_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let ncols = 2;
    let mut max_ratio = 0.0f64;
    let shapes = SHAPES
        .into_iter()
        .chain([PADDED_SHAPE, (2048, 13)])
        .map(|(k, rows)| {
            // Q5_K reads 256-value blocks: k must be a multiple of 256 (2304 is not, so the
            // padded row rounds up on the weight side too).
            let k = k.div_ceil(256) * 256;
            (k, rows)
        });
    for (k, rows) in shapes {
        let seed = 0x5eed_0000u64 + k as u64 + rows as u64;
        let (w, x_q8, row_bytes) = rig(&ctx, &stream, QuantType::Q5K, k, rows, ncols, seed);
        let y_bytes = rows * ncols * 4;
        let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q5K,
                w: w.range(0, QuantType::Q5K.weight_bytes(rows, k).expect("size"))
                    .expect("w"),
                x_q8: x_q8
                    .range(0, q8_1_bytes(k, ncols).expect("size"))
                    .expect("x"),
                y: y.range(0, y_bytes).expect("y"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec q5k");
        stream.synchronize().expect("drain");
        let got = read_f32(&ctx, &y, y_bytes);
        let w_bytes = testkit::read_bytes(
            &ctx,
            &w,
            QuantType::Q5K.weight_bytes(rows, k).expect("size"),
        );
        let x_bytes = testkit::read_bytes(&ctx, &x_q8, row_bytes * ncols);
        for col in 0..ncols {
            for row in 0..rows {
                let (reference, abs) = reference::reference_dot(
                    QuantType::Q5K,
                    &w_bytes[row * (k / 256) * 176..],
                    &x_bytes[col * row_bytes..],
                    k,
                );
                let tolerance = 64.0 * 2f64.powi(-24) * abs;
                let error = (got[col * rows + row] as f64 - reference).abs();
                let ratio = if tolerance > 0.0 {
                    error / tolerance
                } else {
                    error
                };
                max_ratio = max_ratio.max(ratio);
                assert!(
                    error <= tolerance,
                    "Q5K k {k} rows {rows} col {col} row {row}: error {error} over tol {tolerance}"
                );
            }
        }
    }
    println!("matvec q5k: max tolerance ratio {max_ratio:.3}");
}

/// The shared pre-native refusals with Q5_K: k not a multiple of 256, and the column bound.
/// The whole-row rule differs from the vendored four, so rows 13 is legal above, not refused.
#[test]
fn matvec_q5k_refuses_bad_shapes_before_the_adapter() {
    if !testkit::device_present("matvec_q5k_refuses_bad_shapes_before_the_adapter") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (w, x_q8, _row_bytes) = rig(&ctx, &stream, QuantType::Q5K, 2048, 64, 1, 0x5eed_0001);
    let y = testkit::upload_filled(&ctx, 0xAA, 64 * 4);
    for (k, ncols, case) in [
        (100usize, 1usize, "k not a multiple of 256"),
        (2048, 9, "column bound"),
    ] {
        let result = ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q5K,
                w: w.range(0, w.bytes()).expect("w"),
                x_q8: x_q8.range(0, x_q8.bytes()).expect("x"),
                y: y.range(0, y.bytes()).expect("y"),
                k,
                rows: 64,
                ncols,
            },
        );
        let needle = if k != 2048 {
            "multiple of 256"
        } else {
            "1 to 8 columns"
        };
        assert_bad_request(result, case, needle);
    }
}

/// Tests the in-house Q3_K kernel against the same host reference machinery at the plan line's
/// shapes. Those shapes use k 256/512/1024, rows 13 as a non-multiple (the whole-row exemption),
/// and both column bounds 1 and 8. k 2304 pins the padded column stride: x pads to 2560 (80 q8_1
/// blocks per column, 72 weight blocks).
#[test]
fn matvec_q3k_matches_the_integer_reference() {
    if !testkit::device_present("matvec_q3k_matches_the_integer_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut max_ratio = 0.0f64;
    for (k, rows) in [(256usize, 512usize), (512, 2048), (1024, 13), (2304, 64)] {
        for &ncols in &[1usize, 8usize] {
            let seed = 0x5eed_2000u64 + k as u64 + rows as u64 + ncols as u64;
            let (w, x_q8, row_bytes) = rig(&ctx, &stream, QuantType::Q3K, k, rows, ncols, seed);
            let y_bytes = rows * ncols * 4;
            let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
            ctx.matvec_q(
                &stream,
                MatvecCall {
                    ty: QuantType::Q3K,
                    w: w.range(0, QuantType::Q3K.weight_bytes(rows, k).expect("size"))
                        .expect("w"),
                    x_q8: x_q8
                        .range(0, q8_1_bytes(k, ncols).expect("size"))
                        .expect("x"),
                    y: y.range(0, y_bytes).expect("y"),
                    k,
                    rows,
                    ncols,
                },
            )
            .expect("matvec q3k");
            stream.synchronize().expect("drain");
            let got = read_f32(&ctx, &y, y_bytes);
            let w_bytes = testkit::read_bytes(
                &ctx,
                &w,
                QuantType::Q3K.weight_bytes(rows, k).expect("size"),
            );
            let x_bytes = testkit::read_bytes(&ctx, &x_q8, row_bytes * ncols);
            for col in 0..ncols {
                for row in 0..rows {
                    let (reference, abs) = reference::reference_dot(
                        QuantType::Q3K,
                        &w_bytes[row * (k / 256) * 110..],
                        &x_bytes[col * row_bytes..],
                        k,
                    );
                    let tolerance = 64.0 * 2f64.powi(-24) * abs;
                    let error = (got[col * rows + row] as f64 - reference).abs();
                    let ratio = if tolerance > 0.0 {
                        error / tolerance
                    } else {
                        error
                    };
                    max_ratio = max_ratio.max(ratio);
                    assert!(
                        error <= tolerance,
                        "Q3K k {k} rows {rows} ncols {ncols} col {col} row {row}: \
                         error {error} over tol {tolerance}"
                    );
                }
            }
        }
    }
    println!("matvec q3k: max tolerance ratio {max_ratio:.3}");
}

/// One flipped bit per field — an hmask bit, a qs pair, a scale nibble — must each move an output.
/// This pins that every field of the 110-byte block feeds the dot.
#[test]
fn matvec_q3k_catches_one_flipped_field() {
    if !testkit::device_present("matvec_q3k_catches_one_flipped_field") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows, ncols, seed) = (512usize, 64usize, 2usize, 0x5eed_2004u64);
    let (w, x_q8, x_row_bytes) = rig(&ctx, &stream, QuantType::Q3K, k, rows, ncols, seed);
    let w_bytes_len = QuantType::Q3K.weight_bytes(rows, k).expect("size");
    let y_bytes = rows * ncols * 4;
    let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
    let run = |w: &DeviceBuffer, y: &DeviceBuffer| {
        ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q3K,
                w: w.range(0, w_bytes_len).expect("w"),
                x_q8: x_q8.range(0, x_row_bytes * ncols).expect("x"),
                y: y.range(0, y_bytes).expect("y"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec");
        stream.synchronize().expect("drain");
        testkit::read_bytes(&ctx, y, y_bytes)
    };
    let clean = run(&w, &y);
    let host_w = testkit::read_bytes(&ctx, &w, w_bytes_len);
    // Row 3, block 1: three single-byte flips, one per field — hmask byte 0's bit 0
    // (value 0's high bit), qs byte 32's pair 2*j, and the high scale bits of ks[8].
    let base = 3 * (k / 256) * 110 + 110;
    for (at, mask, field) in [
        (base, 0x01u8, "hmask"),
        (base + 32, 0x03, "qs"),
        (base + 96 + 8, 0x10, "scale"),
    ] {
        let mut flipped = host_w.clone();
        flipped[at] ^= mask;
        let w2 = testkit::upload_bytes(&ctx, &flipped);
        let dirty = run(&w2, &y);
        let mut worst = 0.0f64;
        for col in 0..ncols {
            // y is [col][row]: row 3's outputs sit at col * rows + 3.
            let at = 4 * (col * rows + 3);
            let want = f32::from_le_bytes(clean[at..at + 4].try_into().unwrap());
            let got = f32::from_le_bytes(dirty[at..at + 4].try_into().unwrap());
            worst = worst.max(((want - got) as f64).abs());
        }
        assert!(
            worst > 0.0,
            "one flipped {field} byte must move row 3's output (worst delta {worst})"
        );
    }
}

/// The pre-native refusals with Q3_K: k off the 256 grid, the column bound, zero rows,
/// and y overlapping w. rows 13 is legal above, not refused (the kernel owns whole rows).
#[test]
fn matvec_q3k_refuses_bad_shapes_before_the_adapter() {
    if !testkit::device_present("matvec_q3k_refuses_bad_shapes_before_the_adapter") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (w, x_q8, _row_bytes) = rig(&ctx, &stream, QuantType::Q3K, 2048, 64, 1, 0x5eed_2001);
    let y = testkit::upload_filled(&ctx, 0xAA, 64 * 4);
    for (k, rows, ncols, case, needle) in [
        (
            100usize,
            64usize,
            1usize,
            "k not a multiple of 256",
            "multiple of 256",
        ),
        (2048, 64, 9, "column bound", "1 to 8 columns"),
        (2048, 0, 1, "zero rows", "rows above zero"),
    ] {
        let result = ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q3K,
                w: w.range(0, w.bytes()).expect("w"),
                x_q8: x_q8.range(0, x_q8.bytes()).expect("x"),
                y: y.range(0, y.bytes()).expect("y"),
                k,
                rows,
                ncols,
            },
        );
        assert_bad_request(result, case, needle);
    }
    // The activation storage must cover the blocks: one q8_1 block where the call needs
    // the padded 64 (the Rust twin of the adapter's new x_row_bytes floor).
    let result = ctx.matvec_q(
        &stream,
        MatvecCall {
            ty: QuantType::Q3K,
            w: w.range(0, w.bytes()).expect("w"),
            x_q8: x_q8.range(0, 36).expect("x"),
            y: y.range(0, y.bytes()).expect("y"),
            k: 2048,
            rows: 64,
            ncols: 1,
        },
    );
    assert_bad_request(result, "undersized x_q8", "but the call needs");
    // y inside w: the written range may share no byte with the weights.
    let need = QuantType::Q3K.weight_bytes(64, 2048).expect("size");
    let result = ctx.matvec_q(
        &stream,
        MatvecCall {
            ty: QuantType::Q3K,
            w: w.range(0, need).expect("w"),
            x_q8: x_q8.range(0, x_q8.bytes()).expect("x"),
            y: w.range(0, 64 * 4).expect("y inside w"),
            k: 2048,
            rows: 64,
            ncols: 1,
        },
    );
    assert_bad_request(result, "y overlaps w", "y and w ranges overlap");
}

/// The planning gate itself: main's Q3_K resident matvec must pass `plan_matvec`
/// untouched. Guards against a rebase silently re-adding a Q3_K refusal at the
/// plan step while the launch arm survives below it.
#[test]
fn matvec_q3k_plans_the_resident_matvec() {
    if !testkit::device_present("matvec_q3k_plans_the_resident_matvec") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (w, x_q8, _row_bytes) = rig(&ctx, &stream, QuantType::Q3K, 2048, 64, 1, 0x1eaf_c0de);
    let y = testkit::upload_filled(&ctx, 0xAA, 64 * 4);
    let result = ctx.matvec_q(
        &stream,
        MatvecCall {
            ty: QuantType::Q3K,
            w: w.range(0, w.bytes()).expect("w"),
            x_q8: x_q8.range(0, x_q8.bytes()).expect("x"),
            y: y.range(0, y.bytes()).expect("y"),
            k: 2048,
            rows: 64,
            ncols: 1,
        },
    );
    assert!(
        result.is_ok(),
        "Q3_K must plan through the resident matvec: {result:?}"
    );
}

/// The native value table (native/iq4_nl_values.cuh) matches the CPU constant KVALUES_IQ4NL
/// (weights/gguf_tables.rs) numerically. The test parses and compares the header's 16 floats,
/// so the CUDA table cannot drift from the oracle's. No device needed. The table rides kernel
/// arguments (make_iq4nl_table). It is deliberately NOT a __constant__ array.
#[test]
fn iq4xs_value_table_pins_to_the_cpu_constant() {
    let header = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/kernels/cuda/native/iq4_nl_values.cuh"
    ))
    .expect("the native value header exists");
    let body = header
        .split_once("const float values[16] = {")
        .and_then(|(_, rest)| rest.split_once('}'))
        .expect("the kvalues table");
    let numbers: Vec<f32> = body
        .0
        .split(',')
        .filter_map(|token| token.trim().trim_end_matches('f').parse::<f32>().ok())
        .collect();
    let want: Vec<f32> = crate::weights::KVALUES_IQ4NL
        .iter()
        .map(|&v| f32::from(v))
        .collect();
    assert_eq!(
        numbers, want,
        "the native value table must equal KVALUES_IQ4NL"
    );
}

/// The native IQ tables (native/resident/iq_tables.cuh) match the CPU constants of
/// weights/gguf_tables.rs numerically. The test parses and compares each table's integers from the
/// header's text, so the device tables cannot drift from the oracle's. `iq1s_grid_gpu` is the
/// packing of `IQ1S_GRID` for the device lanes. No device needed.
#[test]
fn iq_tables_pin_to_the_cpu_constants() {
    use crate::weights::{
        IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
        KVALUES_FP4,
    };

    /// The integers of one `name[N] = { ... };` table of the header. A negative decimal stays
    /// negative in the two's complement of the wider type.
    fn header_table(header: &str, name: &str) -> Vec<u128> {
        let rest = header.split_once(&format!("{name}[")).expect("the table").1;
        let rest = rest.split_once('{').expect("the body of the table").1;
        let body = rest.split_once('}').expect("the end of the table").0;
        body.split(',')
            .map(str::trim)
            .filter(|token| !token.is_empty())
            .map(|token| match token.strip_prefix("0x") {
                Some(hex) => u128::from_str_radix(hex, 16).expect("a hex literal"),
                None => token.parse::<i128>().expect("a decimal literal") as u128,
            })
            .collect()
    }

    /// The device word of one CPU grid point: weight `l` is byte `l` of the point, and lane
    /// `l` of the kernel reads nibble `2*(l % 4) + l/4` of the word. A byte 0xff (-1) is nibble
    /// 0, 0x00 (0) is 1 and 0x01 (+1) is 2.
    fn packed_grid_word(point: u64) -> u128 {
        (0..8).fold(0, |word, lane| {
            let nibble: u128 = match (point >> (8 * lane)) & 0xff {
                0xff => 0,
                0x00 => 1,
                0x01 => 2,
                other => panic!("IQ1_S grid byte {other:#x}"),
            };
            word | (nibble << (4 * (2 * (lane % 4) + lane / 4)))
        })
    }

    let header = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/kernels/cuda/native/resident/iq_tables.cuh"
    ))
    .expect("the native IQ table header exists");
    let tables: [(&str, Vec<u128>); 8] = [
        (
            "ksigns_iq2xs",
            KSIGNS_IQ2XS.iter().map(|&v| u128::from(v)).collect(),
        ),
        (
            "iq2xxs_grid",
            IQ2XXS_GRID.iter().map(|&v| u128::from(v)).collect(),
        ),
        (
            "iq2xs_grid",
            IQ2XS_GRID.iter().map(|&v| u128::from(v)).collect(),
        ),
        (
            "iq2s_grid",
            IQ2S_GRID.iter().map(|&v| u128::from(v)).collect(),
        ),
        (
            "iq3xxs_grid",
            IQ3XXS_GRID.iter().map(|&v| u128::from(v)).collect(),
        ),
        (
            "iq3s_grid",
            IQ3S_GRID.iter().map(|&v| u128::from(v)).collect(),
        ),
        (
            "kvalues_fp4",
            KVALUES_FP4.iter().map(|&v| v as i128 as u128).collect(),
        ),
        (
            "iq1s_grid_gpu",
            IQ1S_GRID
                .iter()
                .map(|&point| packed_grid_word(point))
                .collect(),
        ),
    ];
    for (name, want) in tables {
        let have = header_table(&header, name);
        assert_eq!(have.len(), want.len(), "{name}: the header's count");
        assert_eq!(
            have, want,
            "the native table {name} must equal the CPU constant"
        );
    }
}

/// Tests the in-house IQ4_XS kernel against the CPU oracle through the same host reference
/// machinery. It covers k on and off the padded grid, a row count no vendored matvec takes (13),
/// and ncols 1 and 8.
#[test]
fn matvec_iq4xs_matches_the_integer_reference() {
    if !testkit::device_present("matvec_iq4xs_matches_the_integer_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut max_ratio = 0.0f64;
    for (k, rows) in [(256usize, 512usize), (512, 2048), (1024, 13), (2304, 64)] {
        for &ncols in &[1usize, 8usize] {
            let seed = 0x5eed_3000u64 + k as u64 + rows as u64 + ncols as u64;
            let (w, x_q8, row_bytes) = rig(&ctx, &stream, QuantType::Iq4Xs, k, rows, ncols, seed);
            let y_bytes = rows * ncols * 4;
            let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
            ctx.matvec_q(
                &stream,
                MatvecCall {
                    ty: QuantType::Iq4Xs,
                    w: w.range(0, QuantType::Iq4Xs.weight_bytes(rows, k).expect("size"))
                        .expect("w"),
                    x_q8: x_q8
                        .range(0, q8_1_bytes(k, ncols).expect("size"))
                        .expect("x"),
                    y: y.range(0, y_bytes).expect("y"),
                    k,
                    rows,
                    ncols,
                },
            )
            .expect("matvec iq4xs");
            stream.synchronize().expect("drain");
            let got = read_f32(&ctx, &y, y_bytes);
            let w_bytes = testkit::read_bytes(
                &ctx,
                &w,
                QuantType::Iq4Xs.weight_bytes(rows, k).expect("size"),
            );
            let x_bytes = testkit::read_bytes(&ctx, &x_q8, row_bytes * ncols);
            for col in 0..ncols {
                for row in 0..rows {
                    let (reference, abs) = reference::reference_dot(
                        QuantType::Iq4Xs,
                        &w_bytes[row * (k / 256) * 136..],
                        &x_bytes[col * row_bytes..],
                        k,
                    );
                    let tolerance = 64.0 * 2f64.powi(-24) * abs;
                    let error = (got[col * rows + row] as f64 - reference).abs();
                    let ratio = if tolerance > 0.0 {
                        error / tolerance
                    } else {
                        error
                    };
                    max_ratio = max_ratio.max(ratio);
                    assert!(
                        error <= tolerance,
                        "IQ4_XS k {k} rows {rows} ncols {ncols} col {col} row {row}: \
                         error {error} over tol {tolerance}"
                    );
                }
            }
        }
    }
    println!("matvec iq4xs: max tolerance ratio {max_ratio:.3}");
}

/// One flipped bit per field must move an output: the super scale d, both scale fields, and one qs
/// nibble (a table index). This pins that every field of the 136-byte super-block feeds the dot.
#[test]
fn matvec_iq4xs_catches_one_flipped_field() {
    if !testkit::device_present("matvec_iq4xs_catches_one_flipped_field") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows, ncols, seed) = (512usize, 64usize, 2usize, 0x5eed_3004u64);
    let (w, x_q8, x_row_bytes) = rig(&ctx, &stream, QuantType::Iq4Xs, k, rows, ncols, seed);
    let w_bytes_len = QuantType::Iq4Xs.weight_bytes(rows, k).expect("size");
    let y_bytes = rows * ncols * 4;
    let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
    let run = |w: &DeviceBuffer, y: &DeviceBuffer| {
        ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Iq4Xs,
                w: w.range(0, w_bytes_len).expect("w"),
                x_q8: x_q8.range(0, x_row_bytes * ncols).expect("x"),
                y: y.range(0, y_bytes).expect("y"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec");
        stream.synchronize().expect("drain");
        testkit::read_bytes(&ctx, y, y_bytes)
    };
    let clean = run(&w, &y);
    let host_w = testkit::read_bytes(&ctx, &w, w_bytes_len);
    // Row 3, block 1: four single-bit flips, one per field — d bit 0, scales_h bit 0
    // (sub-block 0's high field), scales_l byte 0 bit 0, and qs byte 0 bit 0 (the table
    // index of value 0).
    let base = 3 * (k / 256) * 136 + 136;
    for (at, mask, field) in [
        (base, 0x01u8, "d"),
        (base + 2, 0x01, "scales_h"),
        (base + 4, 0x01, "scales_l"),
        (base + 8, 0x01, "table index"),
    ] {
        let mut flipped = host_w.clone();
        flipped[at] ^= mask;
        let w2 = testkit::upload_bytes(&ctx, &flipped);
        let dirty = run(&w2, &y);
        let mut worst = 0.0f64;
        for col in 0..ncols {
            // y is [col][row]: row 3's outputs sit at col * rows + 3.
            let at = 4 * (col * rows + 3);
            let want = f32::from_le_bytes(clean[at..at + 4].try_into().unwrap());
            let got = f32::from_le_bytes(dirty[at..at + 4].try_into().unwrap());
            worst = worst.max(((want - got) as f64).abs());
        }
        assert!(
            worst > 0.0,
            "one flipped {field} byte must move row 3's output (worst delta {worst})"
        );
    }
}

/// The pre-native refusals with IQ4_XS: k off the 256 grid, the column bound, zero rows,
/// the undersized activation floor, and y overlapping w. rows 13 is legal above, not
/// refused (the kernel owns whole rows).
#[test]
fn matvec_iq4xs_refuses_bad_shapes_before_the_adapter() {
    if !testkit::device_present("matvec_iq4xs_refuses_bad_shapes_before_the_adapter") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (w, x_q8, _row_bytes) = rig(&ctx, &stream, QuantType::Iq4Xs, 2048, 64, 1, 0x5eed_3001);
    let y = testkit::upload_filled(&ctx, 0xAA, 64 * 4);
    for (k, rows, ncols, case, needle) in [
        (
            100usize,
            64usize,
            1usize,
            "k not a multiple of 256",
            "multiple of 256",
        ),
        (2048, 64, 9, "column bound", "1 to 8 columns"),
        (2048, 0, 1, "zero rows", "rows above zero"),
    ] {
        let result = ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Iq4Xs,
                w: w.range(0, w.bytes()).expect("w"),
                x_q8: x_q8.range(0, x_q8.bytes()).expect("x"),
                y: y.range(0, y.bytes()).expect("y"),
                k,
                rows,
                ncols,
            },
        );
        assert_bad_request(result, case, needle);
    }
    // The activation storage must cover the blocks: one q8_1 block where the call needs
    // the padded 64 (the Rust twin of the adapter's x_row_bytes floor).
    let result = ctx.matvec_q(
        &stream,
        MatvecCall {
            ty: QuantType::Iq4Xs,
            w: w.range(0, w.bytes()).expect("w"),
            x_q8: x_q8.range(0, 36).expect("x"),
            y: y.range(0, y.bytes()).expect("y"),
            k: 2048,
            rows: 64,
            ncols: 1,
        },
    );
    assert_bad_request(result, "undersized x_q8", "but the call needs");
    // y inside w: the written range may share no byte with the weights.
    let need = QuantType::Iq4Xs.weight_bytes(64, 2048).expect("size");
    let result = ctx.matvec_q(
        &stream,
        MatvecCall {
            ty: QuantType::Iq4Xs,
            w: w.range(0, need).expect("w"),
            x_q8: x_q8.range(0, x_q8.bytes()).expect("x"),
            y: w.range(0, 64 * 4).expect("y inside w"),
            k: 2048,
            rows: 64,
            ncols: 1,
        },
    );
    assert_bad_request(result, "y overlaps w", "y and w ranges overlap");
}

#[test]
fn matvec_needs_are_pure_and_exact() {
    let need = matvec_needs(QuantType::Q4K, 2048, 512, 2).expect("sizes");
    assert_eq!(
        (need.w, need.x_q8, need.y),
        (512 * 8 * 144, 64 * 36 * 2, 512 * 2 * 4)
    );
    // k 2304 pads to 2560 on the activation side only: 80 q8_1 blocks per column, 72 weight blocks.
    let need = matvec_needs(QuantType::Q80, 2304, 64, 2).expect("sizes");
    assert_eq!(
        (need.w, need.x_q8, need.y),
        (64 * 72 * 34, 80 * 36 * 2, 64 * 2 * 4)
    );
    assert!(matvec_needs(QuantType::Q4K, 100, 64, 1).is_none());
    assert!(matvec_needs(QuantType::Q4K, 2048, usize::MAX, 1).is_none());
    assert!(matvec_needs(QuantType::Q80, 2048, usize::MAX / 8 + 1, 8).is_none());
}

#[test]
fn matvec_q_matches_the_integer_reference() {
    if !testkit::device_present("matvec_q_matches_the_integer_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let ncols = 2;
    let mut max_ratio = 0.0f64;
    for (k, rows) in SHAPES.into_iter().chain([PADDED_SHAPE]) {
        for (ti, ty) in TYPES.iter().enumerate() {
            let seed = 0x1000_0000 + ti as u64 * 100 + k as u64 + rows as u64;
            let (w, x_q8, row_bytes) = rig(&ctx, &stream, *ty, k, rows, ncols, seed);
            let y_bytes = rows * ncols * 4;
            let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
            ctx.matvec_q(
                &stream,
                MatvecCall {
                    ty: *ty,
                    w: w.range(0, ty.weight_bytes(rows, k).expect("size"))
                        .expect("w"),
                    x_q8: x_q8
                        .range(0, q8_1_bytes(k, ncols).expect("size"))
                        .expect("x"),
                    y: y.range(0, y_bytes).expect("y"),
                    k,
                    rows,
                    ncols,
                },
            )
            .expect("matvec");
            stream.synchronize().expect("drain");
            let got = read_f32(&ctx, &y, y_bytes);
            let w_bytes = testkit::read_bytes(&ctx, &w, ty.weight_bytes(rows, k).expect("size"));
            let x_bytes = testkit::read_bytes(&ctx, &x_q8, row_bytes * ncols);
            for col in 0..ncols {
                for row in 0..rows {
                    let (reference, abs) = reference::reference_dot(
                        *ty,
                        &w_bytes[row * (k / ty.block_size()) * ty.block_bytes()..],
                        &x_bytes[col * row_bytes..],
                        k,
                    );
                    let tolerance = 64.0 * 2f64.powi(-24) * abs;
                    let error = (got[col * rows + row] as f64 - reference).abs();
                    let ratio = if tolerance > 0.0 {
                        error / tolerance
                    } else {
                        error
                    };
                    max_ratio = max_ratio.max(ratio);
                    assert!(
                        error <= tolerance,
                        "{ty:?} k {k} rows {rows} col {col} row {row}: error {error} over tol \
                         {tolerance} (reference {reference})"
                    );
                }
            }
        }
    }
    println!("matvec_q reference: max error ratio {max_ratio:.3} of the tolerance");
}

#[test]
fn matvec_q_is_deterministic() {
    if !testkit::device_present("matvec_q_is_deterministic") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows) = (2048, 512);
    for (ti, ty) in TYPES.iter().enumerate() {
        let (w, x_q8, _) = rig(&ctx, &stream, *ty, k, rows, 1, 0x2000_0000 + ti as u64);
        let y_bytes = rows * 4;
        let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        let run = |bytes: &[u8]| {
            y.write_at(&stream, 0, bytes).expect("reset y");
            ctx.matvec_q(
                &stream,
                MatvecCall {
                    ty: *ty,
                    w: w.range(0, ty.weight_bytes(rows, k).expect("size"))
                        .expect("w"),
                    x_q8: x_q8.range(0, q8_1_bytes(k, 1).expect("size")).expect("x"),
                    y: y.range(0, y_bytes).expect("y"),
                    k,
                    rows,
                    ncols: 1,
                },
            )
            .expect("matvec");
            stream.synchronize().expect("drain");
            testkit::read_bytes(&ctx, &y, y_bytes)
        };
        let first = run(&vec![0xAA; y_bytes]);
        for _ in 1..10 {
            let again = run(&vec![0xAA; y_bytes]);
            assert_eq!(first, again, "{ty:?}: repeated launch differs");
        }
    }
}

#[test]
fn matvec_q_columns_do_not_depend_on_ncols() {
    if !testkit::device_present("matvec_q_columns_do_not_depend_on_ncols") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let ncols_max = 8;
    println!("row-invariance table (type, k, rows, n, first differing column)");
    let mut stop_worthy = Vec::new();
    for (k, rows) in SHAPES {
        for (ti, ty) in TYPES.iter().enumerate() {
            let seed = 0x3000_0000 + ti as u64 * 100 + k as u64 + rows as u64;
            let (w, x_q8, row_bytes) = rig(&ctx, &stream, *ty, k, rows, ncols_max, seed);
            let w_range_bytes = ty.weight_bytes(rows, k).expect("size");
            let mut singles = Vec::with_capacity(ncols_max);
            for col in 0..ncols_max {
                let y_bytes = rows * 4;
                let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
                ctx.matvec_q(
                    &stream,
                    MatvecCall {
                        ty: *ty,
                        w: w.range(0, w_range_bytes).expect("w"),
                        x_q8: x_q8.range(col * row_bytes, row_bytes).expect("x col"),
                        y: y.range(0, y_bytes).expect("y"),
                        k,
                        rows,
                        ncols: 1,
                    },
                )
                .expect("single-column matvec");
                stream.synchronize().expect("drain");
                singles.push(testkit::read_bytes(&ctx, &y, y_bytes));
            }
            for n in 2..=ncols_max {
                let y_bytes = rows * n * 4;
                let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
                ctx.matvec_q(
                    &stream,
                    MatvecCall {
                        ty: *ty,
                        w: w.range(0, w_range_bytes).expect("w"),
                        x_q8: x_q8.range(0, row_bytes * n).expect("x"),
                        y: y.range(0, y_bytes).expect("y"),
                        k,
                        rows,
                        ncols: n,
                    },
                )
                .expect("n-column matvec");
                stream.synchronize().expect("drain");
                let multi = testkit::read_bytes(&ctx, &y, y_bytes);
                let mut first_diff: Option<usize> = None;
                for col in 0..n {
                    let column = &multi[col * rows * 4..(col + 1) * rows * 4];
                    if column != singles[col].as_slice() && first_diff.is_none() {
                        first_diff = Some(col);
                    }
                }
                println!(
                    "{ty:?} {k} {rows} {n} {}",
                    first_diff.map_or(-1, |c| c as i64)
                );
                if let Some(col) = first_diff {
                    stop_worthy.push((format!("{ty:?}"), k, rows, n, col));
                }
            }
        }
    }
    // Every column width 2..=8 must be bit-identical to the 1-column launch.
    assert!(
        stop_worthy.is_empty(),
        "row-invariance failures at n = 2..={ncols_max}: {stop_worthy:?}"
    );
}

#[test]
fn quantize_and_matvec_inside_a_capture_equal_eager() {
    if !testkit::device_present("quantize_and_matvec_inside_a_capture_equal_eager") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows) = (2048, 64);
    let ty = QuantType::Q4K;
    let mut rng = testkit::Rng::new(0x4000_0001);
    let w_bytes = reference::build_weight(ty, rows, k, &mut rng);
    let w = testkit::upload_bytes(&ctx, &w_bytes);
    let x: Vec<f32> = (0..k).map(|_| (rng.normal() as f32) * 0.05).collect();
    let x_dev = testkit::upload_f32(&ctx, &x);
    let x_bytes = q8_1_bytes(k, 1).expect("size");
    let y_bytes = rows * 4;
    let buffers = |ctx: &CudaContext| {
        (
            testkit::upload_filled(ctx, 0xAA, x_bytes),
            testkit::upload_filled(ctx, 0xAA, y_bytes),
        )
    };
    let call = |ctx: &CudaContext,
                stream: &DeviceStream,
                x_q8: &DeviceBuffer,
                y: &DeviceBuffer,
                x_dev: &DeviceBuffer,
                w: &DeviceBuffer|
     -> Result<(), crate::EngError> {
        ctx.quantize_q8_1(
            stream,
            QuantizeCall {
                x: x_dev.range(0, k * 4)?,
                y: x_q8.range(0, x_bytes)?,
                k,
                ncols: 1,
            },
        )?;
        ctx.matvec_q(
            stream,
            MatvecCall {
                ty,
                w: w.range(0, ty.weight_bytes(rows, k).expect("size"))?,
                x_q8: x_q8.range(0, x_bytes)?,
                y: y.range(0, y_bytes)?,
                k,
                rows,
                ncols: 1,
            },
        )
    };
    let (eager_q8, eager_y) = buffers(&ctx);
    call(&ctx, &stream, &eager_q8, &eager_y, &x_dev, &w).expect("eager");
    stream.synchronize().expect("drain eager");
    let eager = testkit::read_bytes(&ctx, &eager_y, y_bytes);
    let (cap_q8, cap_y) = buffers(&ctx);
    let plan = CapturePlan {
        pins: &[],
        holds: Vec::new(),
    };
    let (graph, ()) = ctx
        .capture(&stream, plan, || {
            call(&ctx, &stream, &cap_q8, &cap_y, &x_dev, &w)
        })
        .expect("capture");
    assert_eq!(graph.nodes(), 2, "quantize 1 node + matvec 1 node");
    for replay in 0..3 {
        cap_y
            .write_at(&stream, 0, &vec![0xAA; y_bytes])
            .expect("reset y");
        graph.launch(&stream).expect("replay");
        stream.synchronize().expect("drain the replay");
        assert_eq!(
            testkit::read_bytes(&ctx, &cap_y, y_bytes),
            eager,
            "replay {replay} differs from eager"
        );
    }
}

#[test]
fn matvec_writes_only_its_rows() {
    if !testkit::device_present("matvec_writes_only_its_rows") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows) = (2048, 100);
    let ty = QuantType::Q80;
    let (w, x_q8, _) = rig(&ctx, &stream, ty, k, rows, 1, 0x5000_0001);
    let guard = 64;
    let y_bytes = rows * 4;
    let y = testkit::upload_filled(&ctx, 0xAA, y_bytes + guard);
    ctx.matvec_q(
        &stream,
        MatvecCall {
            ty,
            w: w.range(0, ty.weight_bytes(rows, k).expect("size"))
                .expect("w"),
            x_q8: x_q8.range(0, q8_1_bytes(k, 1).expect("size")).expect("x"),
            y: y.range(0, y_bytes).expect("y"),
            k,
            rows,
            ncols: 1,
        },
    )
    .expect("matvec");
    stream.synchronize().expect("drain");
    let bytes = testkit::read_bytes(&ctx, &y, y_bytes + guard);
    for (i, byte) in bytes[y_bytes..].iter().enumerate() {
        assert_eq!(*byte, 0xAA, "canary {i} beyond y was written");
    }
}

/// The padded tail of a live column is written by the quantizer and never read by the matvec.
///
/// k 2304 is on every type's grid (9 x 256) and pads to 2560, so each live column ends in 8 padded
/// q8_1 blocks. The buffer holds only the live columns and initially contains 0xFF. It has no
/// unused capacity columns, because those columns are never read whatever they hold. After the
/// quantize, the tail of every live column must be zero because the quantizer writes it. The result
/// of the matvec must be bit-identical after poison overwrites that tail. A matvec that read the
/// padded width would change.
#[test]
fn matvec_q_is_not_affected_by_stale_activation_padding() {
    if !testkit::device_present("matvec_q_is_not_affected_by_stale_activation_padding") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows) = (2304, 64);
    let ncols = 2;
    let column_bytes = q8_1_bytes(k, 1).expect("size");
    let live_bytes = (k / 32) * 36;
    assert!(live_bytes < column_bytes, "k 2304 has a padded tail");
    let x_bytes = column_bytes * ncols;
    let y_bytes = rows * ncols * 4;
    for ty in TYPES {
        let mut rng = testkit::Rng::new(0x6000_0000 + ty.ggml() as u64);
        let w_bytes = reference::build_weight(ty, rows, k, &mut rng);
        let w = testkit::upload_bytes(&ctx, &w_bytes);
        let x: Vec<f32> = (0..ncols * k)
            .map(|_| (rng.normal() as f32) * 0.05)
            .collect();
        let x_dev = testkit::upload_f32(&ctx, &x);
        let x_q8 = testkit::upload_filled(&ctx, 0xFF, x_bytes);
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: x_dev.range(0, x.len() * 4).expect("x"),
                y: x_q8.range(0, x_bytes).expect("x_q8"),
                k,
                ncols,
            },
        )
        .expect("quantize");
        stream.synchronize().expect("drain");
        let quantized = testkit::read_bytes(&ctx, &x_q8, x_bytes);
        for col in 0..ncols {
            let tail = &quantized[col * column_bytes + live_bytes..(col + 1) * column_bytes];
            assert!(
                tail.iter().all(|&byte| byte == 0),
                "{ty:?}: the quantizer left stale bytes in the padded tail of column {col}"
            );
        }
        let matvec = || {
            let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
            ctx.matvec_q(
                &stream,
                MatvecCall {
                    ty,
                    w: w.range(0, ty.weight_bytes(rows, k).expect("size"))
                        .expect("w"),
                    x_q8: x_q8.range(0, x_bytes).expect("x"),
                    y: y.range(0, y_bytes).expect("y"),
                    k,
                    rows,
                    ncols,
                },
            )
            .expect("matvec");
            stream.synchronize().expect("drain");
            testkit::read_bytes(&ctx, &y, y_bytes)
        };
        let clean = matvec();
        // Poison the padded tail of every live column: 0x7f bytes are a NaN d and s with codes of 127.
        let poison = vec![0x7f_u8; column_bytes - live_bytes];
        for col in 0..ncols {
            x_q8.write_at(&stream, col * column_bytes + live_bytes, &poison)
                .expect("poison the padded tail");
        }
        let after = testkit::read_bytes(&ctx, &x_q8, x_bytes);
        for col in 0..ncols {
            let tail = &after[col * column_bytes + live_bytes..(col + 1) * column_bytes];
            assert!(
                tail.iter().all(|&byte| byte == 0x7f),
                "{ty:?}: the poison landed"
            );
        }
        assert_eq!(
            matvec(),
            clean,
            "{ty:?}: a poisoned padded tail changed the result"
        );
    }
}

/// The flush buffer of the cold column: FLUSH_ROWS rows of FLUSH_K Q8_0 values, 272 MB.
const FLUSH_K: usize = 1024;
const FLUSH_ROWS: usize = 250_000;

/// A device buffer of `bytes` bytes (a multiple of 4) filled with the quiet NaN 0x7fc00000,
/// the poison of the bench outputs. Unlike 0xAA (the finite -3.0e-13), this value fails a
/// non-NaN assert.
pub(in crate::kernels::cuda) fn nan_filled(ctx: &CudaContext, bytes: usize) -> DeviceBuffer {
    let pattern = 0x7fc0_0000_u32.to_le_bytes();
    let fill: Vec<u8> = pattern.iter().copied().cycle().take(bytes).collect();
    testkit::upload_bytes(ctx, &fill)
}

/// Times `launch` `iters` times between two events and returns the microseconds per launch. The
/// warmup before the window is `iters.min(10)` launches.
pub(in crate::kernels::cuda) fn bench(
    ctx: &CudaContext,
    stream: &DeviceStream,
    iters: usize,
    launch: &dyn Fn(),
) -> f32 {
    for _ in 0..iters.min(10) {
        launch();
    }
    stream.synchronize().expect("warmup drain");
    let start = ctx.bench_mark(stream).expect("start event");
    for _ in 0..iters {
        launch();
    }
    let end = ctx.bench_mark(stream).expect("end event");
    stream.synchronize().expect("bench drain");
    let warm = ctx.bench_elapsed_ms(start, end).expect("elapsed");
    ctx.bench_destroy(start).expect("destroy");
    ctx.bench_destroy(end).expect("destroy");
    warm * 1000.0 / iters as f32
}

/// The L2 flush of the cold column is a dense Q8_0 matvec over `FLUSH_ROWS` rows of the flush
/// buffer. Thus the launch before a cold one is timed reads every byte of the buffer.
fn flush_rig<'a>(ctx: &'a CudaContext, stream: &'a DeviceStream) -> impl Fn() + 'a {
    let w_bytes = QuantType::Q80
        .weight_bytes(FLUSH_ROWS, FLUSH_K)
        .expect("size");
    let x_bytes = q8_1_bytes(FLUSH_K, 1).expect("size");
    let (w, x_q8, y) = (
        testkit::upload_filled(ctx, 0x5A, w_bytes),
        testkit::upload_filled(ctx, 0x5A, x_bytes),
        testkit::upload_filled(ctx, 0x5A, FLUSH_ROWS * 4),
    );
    move || {
        ctx.matvec_q(
            stream,
            MatvecCall {
                ty: QuantType::Q80,
                w: w.range(0, w_bytes).expect("flush w"),
                x_q8: x_q8.range(0, x_bytes).expect("flush x"),
                y: y.range(0, FLUSH_ROWS * 4).expect("flush y"),
                k: FLUSH_K,
                rows: FLUSH_ROWS,
                ncols: 1,
            },
        )
        .expect("flush matvec");
    }
}

/// The largest absolute gap between two outputs, and the same gap over the largest output.
fn largest_gap(a: &[f32], b: &[f32]) -> (f32, f32) {
    let peak = a.iter().chain(b).fold(0.0f32, |m, v| m.max(v.abs()));
    let gap = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, |m, g| m.max(g));
    (gap, gap / peak)
}

/// The rig of the window-against-inhouse benches: the device, the flush before a cold
/// launch, and the iteration counts of the warm and the cold column.
struct AbRig<'a> {
    ctx: &'a CudaContext,
    stream: &'a DeviceStream,
    flush: &'a dyn Fn(),
    warm: usize,
    cold: usize,
}

impl AbRig<'_> {
    /// The warm time of one launch and the median of its cold launches, each timed alone
    /// right after the flush.
    fn times(&self, launch: &dyn Fn()) -> (f32, f32) {
        let warm_us = bench(self.ctx, self.stream, self.warm, launch);
        let mut cold = Vec::new();
        for _ in 0..self.cold {
            (self.flush)();
            let start = self.ctx.bench_mark(self.stream).expect("start");
            launch();
            let end = self.ctx.bench_mark(self.stream).expect("end");
            self.stream.synchronize().expect("drain");
            cold.push(self.ctx.bench_elapsed_ms(start, end).expect("elapsed") * 1000.0);
            self.ctx.bench_destroy(start).expect("destroy");
            self.ctx.bench_destroy(end).expect("destroy");
        }
        cold.sort_by(|a, b| a.total_cmp(b));
        (warm_us, cold[cold.len() / 2])
    }

    /// One row of the table lists both routes timed on the same shape. It also lists the rate of
    /// the weight bytes each route reads and the largest gap between their outputs. Both routes now
    /// use the exact quantized integer dot for every format (including Q5_0 via `q - 16`).
    fn report(
        &self,
        label: &str,
        bytes: usize,
        outputs: (&DeviceBuffer, &DeviceBuffer, usize),
        routes: (&dyn Fn(), &dyn Fn()),
    ) {
        let (v_warm, v_cold) = self.times(routes.0);
        let (w_warm, w_cold) = self.times(routes.1);
        let (y_v, y_w, len) = outputs;
        let a = read_f32(self.ctx, y_v, len);
        let b = read_f32(self.ctx, y_w, len);
        assert!(
            a.iter().chain(&b).all(|v| !v.is_nan()),
            "{label}: NaN output"
        );
        let (gap, rel) = largest_gap(&a, &b);
        assert!(
            rel < 0.05,
            "{label}: the window sums are off the in-house ones by {gap} ({rel})"
        );
        let gbs = |us: f32| bytes as f64 / (us as f64 * 1e-6) / 1e9;
        println!(
            "{label:28} {:5} MB | {v_warm:9.2} {v_cold:9.2} | {w_warm:9.2} {w_cold:9.2} | {:5.2} | {:5.0} {:5.0} | {gap:9.3} {rel:8.1e}",
            bytes / 1_000_000,
            w_cold / v_cold,
            gbs(v_cold),
            gbs(w_cold)
        );
    }
}

/// Benchmarks the invariant entry on a batch of eight columns, the width the Gemma 4 resident
/// matvec launches in. It compares the cold time of the eight-column launch beside a one-column
/// launch on the same shape. It covers the four types that its in-house arms serve. This ignored
/// bench needs an exclusive timing slot on the device.
#[test]
#[ignore = "bench: exclusive timing slot"]
fn matvec_q_invariant_wide_batch_bench() {
    if !testkit::device_present("matvec_q_invariant_wide_batch_bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let flush = flush_rig(&ctx, &stream);
    let (warm, cold) = if cfg!(debug_assertions) {
        (5, 3)
    } else {
        (200, 20)
    };
    let ab = AbRig {
        ctx: &ctx,
        stream: &stream,
        flush: &flush,
        warm,
        cold,
    };
    let ncols = 8;
    println!(
        "invariant entry, one column against {ncols} columns | warm_us cold_us | warm_us cold_us | cold wide over one"
    );
    for (ti, ty) in [
        QuantType::Q4K,
        QuantType::Q50,
        QuantType::Q6K,
        QuantType::Q80,
    ]
    .into_iter()
    .enumerate()
    {
        for (name, k, rows) in [("qkv / attn_q", 2048, 8192), ("alpha / beta", 2048, 32)] {
            let seed = 0x7300_0000 + ti as u64 + rows as u64;
            let (w, x_q8, row_bytes) = rig(&ctx, &stream, ty, k, rows, ncols, seed);
            let w_bytes = ty.weight_bytes(rows, k).expect("size");
            let (w_r, x_one, x_wide) = (
                w.range(0, w_bytes).expect("w"),
                x_q8.range(0, row_bytes).expect("x one"),
                x_q8.range(0, row_bytes * ncols).expect("x wide"),
            );
            let (y_one, y_wide) = (
                nan_filled(&ctx, rows * 4),
                nan_filled(&ctx, rows * ncols * 4),
            );
            let (y_one_r, y_wide_r) = (
                y_one.range(0, rows * 4).expect("y one"),
                y_wide.range(0, rows * ncols * 4).expect("y wide"),
            );
            let one = || {
                ctx.matvec_q_invariant(
                    &stream,
                    MatvecCall {
                        ty,
                        w: w_r,
                        x_q8: x_one,
                        y: y_one_r,
                        k,
                        rows,
                        ncols: 1,
                    },
                )
                .expect("one-column matvec");
            };
            let wide = || {
                ctx.matvec_q_invariant(
                    &stream,
                    MatvecCall {
                        ty,
                        w: w_r,
                        x_q8: x_wide,
                        y: y_wide_r,
                        k,
                        rows,
                        ncols,
                    },
                )
                .expect("eight-column matvec");
            };
            let (one_warm, one_cold) = ab.times(&one);
            let (wide_warm, wide_cold) = ab.times(&wide);
            println!(
                "{ty:?} {name:22} {:5} MB | {one_warm:9.2} {one_cold:9.2} | {wide_warm:9.2} {wide_cold:9.2} | {:5.2}",
                w_bytes / 1_000_000,
                wide_cold / one_cold
            );
        }
    }
}

/// Compares the in-house window kernel against the default in-house warp-per-row matvec on the
/// dense shapes of the design table. It runs one route after the other on the same buffers. This
/// ignored bench needs an exclusive timing slot on the device.
#[test]
#[ignore = "bench: exclusive timing slot"]
fn matvec_window_vs_inhouse_dense_ab_bench() {
    if !testkit::device_present("matvec_window_vs_inhouse_dense_ab_bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let flush = flush_rig(&ctx, &stream);
    let (warm, cold) = if cfg!(debug_assertions) {
        (5, 3)
    } else {
        (200, 20)
    };
    let ab = AbRig {
        ctx: &ctx,
        stream: &stream,
        flush: &flush,
        warm,
        cold,
    };
    println!(
        "dense | inhouse warm_us cold_us | window warm_us cold_us | cold window/inhouse | GB/s cold inhouse window | gap abs rel"
    );
    for ty in [
        QuantType::Q4K,
        QuantType::Q50,
        QuantType::Q6K,
        QuantType::Q80,
    ] {
        let mut shapes: Vec<(&str, usize, usize)> = vec![
            ("qkv / attn_q", 2048, 8192),
            ("attn_gate", 2048, 4096),
            ("ssm_out / attn_output", 4096, 2048),
            ("shared gate/up, attn k/v", 2048, 512),
            ("shared down", 512, 2048),
            ("alpha / beta", 2048, 32),
        ];
        if ty == QuantType::Q6K {
            shapes.push(("lm_head", 2048, 248_320));
        }
        for (name, k, rows) in shapes {
            let (w, x_q8, _) = rig(&ctx, &stream, ty, k, rows, 1, 0x7100_0000 + rows as u64);
            let w_bytes = ty.weight_bytes(rows, k).expect("size");
            let x_bytes = q8_1_bytes(k, 1).expect("size");
            let y_bytes = rows * 4;
            let (w_r, x_r) = (
                w.range(0, w_bytes).expect("w"),
                x_q8.range(0, x_bytes).expect("x"),
            );
            let (y_v, y_w) = (nan_filled(&ctx, y_bytes), nan_filled(&ctx, y_bytes));
            let in_house = || {
                ctx.matvec_q(
                    &stream,
                    MatvecCall {
                        ty,
                        w: w_r,
                        x_q8: x_r,
                        y: y_v.range(0, y_bytes).expect("y"),
                        k,
                        rows,
                        ncols: 1,
                    },
                )
                .expect("in-house matvec")
            };
            let window = || {
                ctx.matvec_q_window(
                    &stream,
                    MatvecCall {
                        ty,
                        w: w_r,
                        x_q8: x_r,
                        y: y_w.range(0, y_bytes).expect("y"),
                        k,
                        rows,
                        ncols: 1,
                    },
                )
                .expect("window matvec")
            };
            let label = format!("{ty:?} {name}");
            ab.report(&label, w_bytes, (&y_v, &y_w, y_bytes), (&in_house, &window));
        }
    }
}

/// The same A/B on the two expert shapes, eight used experts of 256 a launch, through the
/// entry that names the kernel. An ignored bench: it needs an exclusive timing slot.
#[test]
#[ignore = "bench: exclusive timing slot"]
fn matvec_window_vs_inhouse_expert_ab_bench() {
    if !testkit::device_present("matvec_window_vs_inhouse_expert_ab_bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let flush = flush_rig(&ctx, &stream);
    let (warm, cold) = if cfg!(debug_assertions) {
        (5, 3)
    } else {
        (200, 20)
    };
    let ab = AbRig {
        ctx: &ctx,
        stream: &stream,
        flush: &flush,
        warm,
        cold,
    };
    let mut rng = testkit::Rng::new(0x7100_0002);
    let (n_expert, n_used) = (256, 8);
    println!(
        "expert | inhouse warm_us cold_us | window warm_us cold_us | cold window/inhouse | GB/s cold inhouse window | gap abs rel"
    );
    for ty in [QuantType::Q4K, QuantType::Q6K] {
        for (name, k, rows) in [("experts gate/up", 2048, 512), ("experts down", 512, 2048)] {
            let mut stack = Vec::new();
            for _ in 0..n_expert {
                stack.extend_from_slice(&reference::build_weight(ty, rows, k, &mut rng));
            }
            let stack_bytes = stack.len();
            let stack = testkit::upload_bytes(&ctx, &stack);
            let x_q8_bytes = q8_1_bytes(k, 1).expect("size");
            let x: Vec<f32> = (0..k).map(|_| (rng.normal() as f32) * 0.05).collect();
            let x_f32 = testkit::upload_f32(&ctx, &x);
            let x_q8 = testkit::upload_filled(&ctx, 0xAA, x_q8_bytes);
            ctx.quantize_q8_1(
                &stream,
                QuantizeCall {
                    x: x_f32.range(0, k * 4).expect("x"),
                    y: x_q8.range(0, x_q8_bytes).expect("y"),
                    k,
                    ncols: 1,
                },
            )
            .expect("quantize");
            let y_bytes = rows * n_used * 4;
            let (y_v, y_w) = (nan_filled(&ctx, y_bytes), nan_filled(&ctx, y_bytes));
            let ids: Vec<i32> = (0..n_used)
                .map(|_| rng.below(n_expert as u64) as i32)
                .collect();
            let ids_buf = ids_buffer(&ctx, &ids);
            let ids = ids_buf.range(0, n_used * 4).expect("ids");
            let in_house = || {
                ctx.matvec_expert_on(
                    &stream,
                    ExpertMatvecCall {
                        ty,
                        w_stack: stack.range(0, stack_bytes).expect("stack"),
                        ids,
                        x_q8: x_q8.range(0, x_q8_bytes).expect("x"),
                        x_per_slot: false,
                        y: y_v.range(0, y_bytes).expect("y"),
                        y_slot_stride: rows,
                        k,
                        rows,
                        n_expert,
                        n_used,
                        glu_gate: None,
                    },
                    ExpertKernel::InHouse,
                )
                .expect("in-house expert matvec")
            };
            let window = || {
                ctx.matvec_expert_on(
                    &stream,
                    ExpertMatvecCall {
                        ty,
                        w_stack: stack.range(0, stack_bytes).expect("stack"),
                        ids,
                        x_q8: x_q8.range(0, x_q8_bytes).expect("x"),
                        x_per_slot: false,
                        y: y_w.range(0, y_bytes).expect("y"),
                        y_slot_stride: rows,
                        k,
                        rows,
                        n_expert,
                        n_used,
                        glu_gate: None,
                    },
                    ExpertKernel::Window,
                )
                .expect("window expert matvec")
            };
            let label = format!("{ty:?} {name}");
            // A launch reads the rows of its used experts, not the whole stack.
            let read_bytes = ty.weight_bytes(rows * n_used, k).expect("size");
            ab.report(
                &label,
                read_bytes,
                (&y_v, &y_w, y_bytes),
                (&in_house, &window),
            );
        }
    }
}

#[test]
fn matvec_report_gbps() {
    if !testkit::device_present("matvec_report_gbps") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    // The debug cargo profile runs unoptimised device code (about 100x slower: qkv 3350 us,
    // lm_head 191 ms), so its timings are meaningless. The loops shrink to a smoke pass; every
    // correctness check stays.
    let (warm_iters, cold_iters) = if cfg!(debug_assertions) {
        (5, 3)
    } else {
        (200, 20)
    };
    if cfg!(debug_assertions) {
        println!("debug build: timing shrunk to {warm_iters} warm / {cold_iters} cold passes");
    }
    // The six dense shapes of the design table (the three expert rows are measured in
    // matvec_expert's tests, which own the expert wrapper).
    let mut shapes: Vec<(&str, QuantType, usize, usize)> = vec![
        ("qkv / attn_q", QuantType::Q80, 2048, 8192),
        ("attn_gate", QuantType::Q80, 2048, 4096),
        ("ssm_out / attn_output", QuantType::Q80, 4096, 2048),
        ("shared gate/up, attn k/v", QuantType::Q80, 2048, 512),
        ("shared down", QuantType::Q80, 512, 2048),
        ("alpha / beta", QuantType::Q80, 2048, 32),
    ];
    // The lm_head row: 417 MB of Q6_K. Skipped when less than 2 GiB stay free; the free-memory
    // query rides the test-support entry of device_info.
    let free = device_info::free_bytes_raw().unwrap_or(0);
    if free >= 2 * 1024 * 1024 * 1024 {
        shapes.push(("lm_head (Q6_K)", QuantType::Q6K, 2048, 248_320));
    } else {
        println!("lm_head row skipped: only {free} bytes free");
    }
    // The L2 flush of the cold numbers: a dense Q8_0 matvec over ALL FLUSH_ROWS rows of a 272 MB
    // weight buffer, so the launch reads every byte of it and evicts the 3090's 6 MB L2. (The
    // first version passed this buffer with rows: 1 and read 1 KB of it.) The flush owns its
    // activation and output, so it never borrows a shape's buffers.
    let flush_w_bytes = QuantType::Q80
        .weight_bytes(FLUSH_ROWS, FLUSH_K)
        .expect("size");
    let (l2_flush, flush_x, flush_y) = (
        testkit::upload_filled(&ctx, 0x5A, flush_w_bytes),
        testkit::upload_filled(&ctx, 0x5A, q8_1_bytes(FLUSH_K, 1).expect("size")),
        testkit::upload_filled(&ctx, 0x5A, FLUSH_ROWS * 4),
    );
    let flush = || {
        ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q80,
                w: l2_flush.range(0, flush_w_bytes).expect("flush w"),
                x_q8: flush_x
                    .range(0, q8_1_bytes(FLUSH_K, 1).expect("size"))
                    .expect("flush x"),
                y: flush_y.range(0, FLUSH_ROWS * 4).expect("flush y"),
                k: FLUSH_K,
                rows: FLUSH_ROWS,
                ncols: 1,
            },
        )
        .expect("flush matvec");
    };
    println!(
        "warm = {warm_iters} launches between two events; cold = one launch timed alone right \
         after a read of the {} MB flush buffer (L2 evicted); a shape under 6 MB is resident in \
         L2 when warm",
        flush_w_bytes / 1_000_000
    );
    println!("shape                     warm_us  cold_us   GB/s_warm GB/s_cold  %936");
    for (name, ty, k, rows) in shapes {
        let (w, x_q8, _) = rig(&ctx, &stream, ty, k, rows, 1, 0x7000_0000 + rows as u64);
        let y_bytes = rows * 4;
        let y = nan_filled(&ctx, y_bytes);
        let launch = || {
            ctx.matvec_q(
                &stream,
                MatvecCall {
                    ty,
                    w: w.range(0, ty.weight_bytes(rows, k).expect("size"))
                        .expect("w"),
                    x_q8: x_q8.range(0, q8_1_bytes(k, 1).expect("size")).expect("x"),
                    y: y.range(0, y_bytes).expect("y"),
                    k,
                    rows,
                    ncols: 1,
                },
            )
            .expect("matvec");
        };
        let warm_us = bench(&ctx, &stream, warm_iters, &launch);
        let mut cold = Vec::new();
        for _ in 0..cold_iters {
            flush();
            let start = ctx.bench_mark(&stream).expect("start");
            launch();
            let end = ctx.bench_mark(&stream).expect("end");
            stream.synchronize().expect("drain");
            cold.push(ctx.bench_elapsed_ms(start, end).expect("elapsed") * 1000.0);
            ctx.bench_destroy(start).expect("destroy");
            ctx.bench_destroy(end).expect("destroy");
        }
        cold.sort_by(|a, b| a.total_cmp(b));
        let cold_us = cold[cold.len() / 2];
        // y started as NaN: a row the launch did not write, or wrote as NaN, fails here.
        let out = read_f32(&ctx, &y, y_bytes);
        assert!(out.iter().all(|v| !v.is_nan()), "{name}: NaN output");
        let bytes = ty.weight_bytes(rows, k).expect("size") as f64
            + q8_1_bytes(k, 1).expect("size") as f64
            + y_bytes as f64;
        let gbs = |us: f32| bytes / (us as f64 * 1e-6) / 1e9;
        println!(
            "{name:24} {warm_us:8.2} {cold_us:8.2} {:9.0} {:9.0} {:6.1}",
            gbs(warm_us),
            gbs(cold_us),
            gbs(cold_us) / 936.0 * 100.0
        );
    }
    // The three expert rows of the design table: a 256-expert stack when the device has room
    // (else 64 experts, said in the output), n_used 8, the ids rotated over all experts for the
    // cold numbers and fixed for the warm ones, both reported.
    let n_expert = if free >= 600 * 1024 * 1024 { 256 } else { 64 };
    println!("expert rows: {n_expert} experts (of the 256 of the model when memory allows)");
    for (name, shape) in [
        ("expert gate/up", (2048, 512usize)),
        ("expert down", (512, 2048)),
    ] {
        let (k, rows) = shape;
        let ty = QuantType::Q4K;
        let mut rng = testkit::Rng::new(0x7100_0000 + rows as u64);
        let stack_bytes = reference::build_weight(ty, rows * n_expert, k, &mut rng);
        let stack = testkit::upload_bytes(&ctx, &stack_bytes);
        let x: Vec<f32> = (0..k).map(|_| (rng.normal() as f32) * 0.05).collect();
        let x_dev = testkit::upload_f32(&ctx, &x);
        let x_q8_bytes = q8_1_bytes(k, 1).expect("size");
        let x_q8 = testkit::upload_filled(&ctx, 0xAA, x_q8_bytes);
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: x_dev.range(0, k * 4).expect("x"),
                y: x_q8.range(0, x_q8_bytes).expect("y"),
                k,
                ncols: 1,
            },
        )
        .expect("quantize");
        let y_bytes = rows * 8 * 4;
        let y = nan_filled(&ctx, y_bytes);
        let id_sets: Vec<DeviceBuffer> = (0..32)
            .map(|_set| {
                let ids: Vec<i32> = (0..8)
                    .map(|_slot| rng.below(n_expert as u64) as i32)
                    .collect();
                ids_buffer(&ctx, &ids)
            })
            .collect();
        let fixed = id_sets[0].range(0, 32).expect("ids");
        let launch = |ids: &DeviceRange| {
            ctx.matvec_expert(
                &stream,
                ExpertMatvecCall {
                    ty,
                    w_stack: stack.range(0, stack_bytes.len()).expect("stack"),
                    ids: *ids,
                    x_q8: x_q8.range(0, x_q8_bytes).expect("x"),
                    x_per_slot: false,
                    y: y.range(0, y_bytes).expect("y"),
                    y_slot_stride: rows,
                    k,
                    rows,
                    n_expert,
                    n_used: 8,
                    glu_gate: None,
                },
            )
            .expect("expert matvec");
        };
        let warm_us = bench(&ctx, &stream, warm_iters, &|| launch(&fixed));
        let mut cold = Vec::new();
        for set in 0..cold_iters {
            flush();
            let ids = id_sets[set % id_sets.len()].range(0, 32).expect("ids");
            let start = ctx.bench_mark(&stream).expect("start");
            launch(&ids);
            let end = ctx.bench_mark(&stream).expect("end");
            stream.synchronize().expect("drain");
            cold.push(ctx.bench_elapsed_ms(start, end).expect("elapsed") * 1000.0);
            ctx.bench_destroy(start).expect("destroy");
            ctx.bench_destroy(end).expect("destroy");
        }
        cold.sort_by(|a, b| a.total_cmp(b));
        let cold_us = cold[cold.len() / 2];
        let out = read_f32(&ctx, &y, y_bytes);
        assert!(out.iter().all(|v| !v.is_nan()), "{name}: NaN output");
        let bytes = ty.weight_bytes(rows, k).expect("size") as f64 * 8.0
            + x_q8_bytes as f64
            + y_bytes as f64;
        let gbs = |us: f32| bytes / (us as f64 * 1e-6) / 1e9;
        println!(
            "{name:24} {warm_us:8.2} {cold_us:8.2} {:9.0} {:9.0} {:6.1}",
            gbs(warm_us),
            gbs(cold_us),
            gbs(cold_us) / 936.0 * 100.0
        );
    }
}

fn ids_buffer(ctx: &CudaContext, ids: &[i32]) -> DeviceBuffer {
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    testkit::upload_bytes(ctx, &bytes)
}

/// Fails for any refusal from a check other than the one under test.
pub(in crate::kernels::cuda) fn assert_bad_request(
    result: Result<(), EngError>,
    case: &str,
    needle: &str,
) {
    let Err(error) = result else {
        panic!("{case}: expected a BadRequest, got Ok");
    };
    assert!(
        matches!(&error, EngError::BadRequest(message) if message.contains(needle)),
        "{case}: expected BadRequest containing {needle:?}, got {error:?}"
    );
}

/// Whose buffer or stream a refusal case hands the wrapper: the rig's own context, or the second
/// adapter (two contexts is the process limit).
#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) enum Owner {
    Own,
    Other,
}

#[derive(Clone, Copy)]
enum YIn {
    Own,
    W,
    X,
}

#[derive(Clone, Copy)]
struct Spec {
    k: usize,
    rows: usize,
    ncols: usize,
    w: (usize, usize),
    x: (usize, usize),
    y: (usize, usize),
    y_in: YIn,
    w_of: Owner,
    stream_of: Owner,
}

/// Q4_K, k 768 (three blocks, padded to 1024 on the activation side), 64 rows, two columns.
const W_NEED: usize = 64 * 3 * 144;
const X_NEED: usize = 2 * 32 * 36;
const Y_NEED: usize = 64 * 2 * 4;
const VALID: Spec = Spec {
    k: 768,
    rows: 64,
    ncols: 2,
    w: (0, W_NEED),
    x: (0, X_NEED),
    y: (0, Y_NEED),
    y_in: YIn::Own,
    w_of: Owner::Own,
    stream_of: Owner::Own,
};

/// The rig buffers are larger than the call needs, so a case can offset, shorten or overlap a range.
const RIG_BYTES: usize = 32_768;

struct RefusalRig {
    stream: DeviceStream,
    w: DeviceBuffer,
    x: DeviceBuffer,
    y: DeviceBuffer,
    ctx: CudaContext,
}

struct OtherContext {
    stream: DeviceStream,
    w: DeviceBuffer,
    _ctx: CudaContext,
}

fn attempt(rig: &RefusalRig, other: &OtherContext, spec: Spec) -> Result<(), EngError> {
    let w_buffer = match spec.w_of {
        Owner::Own => &rig.w,
        Owner::Other => &other.w,
    };
    let y_buffer = match spec.y_in {
        YIn::Own => &rig.y,
        YIn::W => &rig.w,
        YIn::X => &rig.x,
    };
    let stream = match spec.stream_of {
        Owner::Own => &rig.stream,
        Owner::Other => &other.stream,
    };
    rig.ctx.matvec_q(
        stream,
        MatvecCall {
            ty: QuantType::Q4K,
            w: w_buffer.range(spec.w.0, spec.w.1)?,
            x_q8: rig.x.range(spec.x.0, spec.x.1)?,
            y: y_buffer.range(spec.y.0, spec.y.1)?,
            k: spec.k,
            rows: spec.rows,
            ncols: spec.ncols,
        },
    )
}

#[test]
fn matvec_q_rejects_unsound_calls_before_launching() {
    if !testkit::device_present("matvec_q_rejects_unsound_calls_before_launching") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let rig = RefusalRig {
        stream: ctx.stream().expect("stream"),
        w: testkit::upload_filled(&ctx, 0, RIG_BYTES),
        x: testkit::upload_filled(&ctx, 0, 4096),
        y: testkit::upload_filled(&ctx, 0xAB, 4096),
        ctx,
    };
    let other_ctx = CudaContext::new().expect("second context");
    let other = OtherContext {
        stream: other_ctx.stream().expect("stream of the other context"),
        w: testkit::upload_filled(&other_ctx, 0, RIG_BYTES),
        _ctx: other_ctx,
    };
    let cases: [(&str, &str, Spec); 19] = [
        ("k 0", "needs k as a multiple of", Spec { k: 0, ..VALID }),
        (
            "k off the Q4_K grid",
            "needs k as a multiple of",
            Spec { k: 700, ..VALID },
        ),
        ("no rows", "rows above zero", Spec { rows: 0, ..VALID }),
        (
            "no columns",
            "takes 1 to 16 columns",
            Spec { ncols: 0, ..VALID },
        ),
        (
            "seventeen columns",
            "takes 1 to 16 columns",
            Spec { ncols: 17, ..VALID },
        ),
        (
            "rows that overflow the byte count",
            "size overflows",
            Spec {
                rows: usize::MAX - 3,
                ..VALID
            },
        ),
        (
            "w one block short",
            "w range holds",
            Spec {
                w: (0, W_NEED - 144),
                ..VALID
            },
        ),
        (
            "w misaligned by 2",
            "w range starts at offset",
            Spec {
                w: (2, W_NEED),
                ..VALID
            },
        ),
        (
            "x one byte short",
            "x_q8 range holds",
            Spec {
                x: (0, X_NEED - 1),
                ..VALID
            },
        ),
        (
            "x unpadded: 24 blocks per column",
            "x_q8 range holds",
            Spec {
                x: (0, 2 * 24 * 36),
                ..VALID
            },
        ),
        (
            "x misaligned by 1",
            "x_q8 range starts at offset",
            Spec {
                x: (1, X_NEED),
                ..VALID
            },
        ),
        (
            "y one float short",
            "y range holds",
            Spec {
                y: (0, Y_NEED - 4),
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
            "y over w",
            "y and w ranges overlap",
            Spec {
                y: (1024, Y_NEED),
                y_in: YIn::W,
                ..VALID
            },
        ),
        (
            "y over the end of w",
            "y and w ranges overlap",
            Spec {
                y: (W_NEED - 4, Y_NEED),
                y_in: YIn::W,
                ..VALID
            },
        ),
        (
            "y over x",
            "y and x_q8 ranges overlap",
            Spec {
                y: (1024, Y_NEED),
                y_in: YIn::X,
                ..VALID
            },
        ),
        (
            "y over the end of x",
            "y and x_q8 ranges overlap",
            Spec {
                y: (X_NEED - 4, Y_NEED),
                y_in: YIn::X,
                ..VALID
            },
        ),
        (
            "w of another context",
            "buffer belongs",
            Spec {
                w_of: Owner::Other,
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
    let untouched = testkit::read_bytes(&rig.ctx, &rig.y, 4096);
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

/// The GDN input-projection fusion A/B test. Production launches the four Q8_0 siblings that read
/// one q8_1 row as four `matvec_q` calls. The shapes are attn_qkv 8192 rows, attn_gate 4096,
/// ssm_beta 32, ssm_alpha 32, and k 2048. The fused arm concatenates the weights row-wise into one
/// 12352-row matrix (a load-time repack, no kernel change) and launches once. The gate requires
/// bitwise equality per segment before any timing (`rows` batching cannot change a row's dot).
/// Exclusive timing follows with 30 interleaved reps per arm.
#[test]
#[ignore = "bench: exclusive timing slot"]
fn matvec_q_gdn_sibling_fusion_ab_bench() {
    if !testkit::device_present("matvec_q_gdn_sibling_fusion_ab_bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let ty = QuantType::Q80;
    let k = 2048;
    let segments: [usize; 4] = [8192, 4096, 32, 32];
    let fused_rows: usize = segments.iter().sum();

    let mut rng = testkit::Rng::new(0x5D6E_0001);
    let mut fused_host = Vec::new();
    let mut seg_off = Vec::new();
    for &rows in &segments {
        seg_off.push(fused_host.len());
        fused_host.extend_from_slice(&reference::build_weight(ty, rows, k, &mut rng));
    }
    let w = testkit::upload_bytes(&ctx, &fused_host);
    let bytes_per_row = ty.weight_bytes(1, k).expect("row size");
    assert!(seg_off.iter().all(|&off| off % bytes_per_row == 0));

    let x_bytes = q8_1_bytes(k, 1).expect("size");
    let x: Vec<f32> = (0..k).map(|_| (rng.normal() as f32) * 0.05).collect();
    let x_f32 = testkit::upload_f32(&ctx, &x);
    let x_q8 = testkit::upload_filled(&ctx, 0xAA, x_bytes);
    ctx.quantize_q8_1(
        &stream,
        QuantizeCall {
            x: x_f32.range(0, x.len() * 4).expect("x"),
            y: x_q8.range(0, x_bytes).expect("y"),
            k,
            ncols: 1,
        },
    )
    .expect("quantize");
    stream.synchronize().expect("drain");

    let four_launches = |ys: &[DeviceBuffer]| {
        for (i, &rows) in segments.iter().enumerate() {
            ctx.matvec_q(
                &stream,
                MatvecCall {
                    ty,
                    w: w.range(seg_off[i], ty.weight_bytes(rows, k).expect("size"))
                        .expect("w seg"),
                    x_q8: x_q8.range(0, x_bytes).expect("x row"),
                    y: ys[i].range(0, rows * 4).expect("y seg"),
                    k,
                    rows,
                    ncols: 1,
                },
            )
            .expect("segment matvec");
        }
    };
    let fused_launch = |y: &DeviceBuffer| {
        ctx.matvec_q(
            &stream,
            MatvecCall {
                ty,
                w: w.range(0, ty.weight_bytes(fused_rows, k).expect("size"))
                    .expect("w fused"),
                x_q8: x_q8.range(0, x_bytes).expect("x row"),
                y: y.range(0, fused_rows * 4).expect("y fused"),
                k,
                rows: fused_rows,
                ncols: 1,
            },
        )
        .expect("fused matvec");
    };

    let mut seg_ys = Vec::new();
    for &rows in &segments {
        seg_ys.push(testkit::upload_filled(&ctx, 0xAA, rows * 4));
    }
    four_launches(&seg_ys);
    let y_fused = testkit::upload_filled(&ctx, 0xAA, fused_rows * 4);
    fused_launch(&y_fused);
    stream.synchronize().expect("drain");
    let fused_out = testkit::read_bytes(&ctx, &y_fused, fused_rows * 4);
    for (i, &rows) in segments.iter().enumerate() {
        let single = testkit::read_bytes(&ctx, &seg_ys[i], rows * 4);
        let start = (seg_off[i] / bytes_per_row) * 4;
        let seg = &fused_out[start..start + rows * 4];
        assert_eq!(
            seg,
            single.as_slice(),
            "segment {i} (rows {rows}): fused rows differ from the single launch"
        );
        println!("segment {i} rows {rows}: bitwise OK");
    }

    // The mma bench's host-timer pattern: Instant around the launch train, sync inside the sample.
    let mut a_ms = Vec::new();
    let mut b_ms = Vec::new();
    for rep in 0..60 {
        let arm_a = rep % 2 == 0;
        let t = std::time::Instant::now();
        if arm_a {
            four_launches(&seg_ys);
        } else {
            fused_launch(&y_fused);
        }
        stream.synchronize().expect("drain");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        (if arm_a { &mut a_ms } else { &mut b_ms }).push(ms);
    }
    a_ms.sort_by(|p, q| p.total_cmp(q));
    b_ms.sort_by(|p, q| p.total_cmp(q));
    let (a_med, b_med) = (a_ms[15], b_ms[15]);
    println!(
        "gdn sibling fusion A/B: 4-launch median {a_med:.4} ms, fused median {b_med:.4} ms, ratio {:.3}; x30 layers: {:.3} -> {:.3} ms/token; spread a {:.4}-{:.4} b {:.4}-{:.4}",
        b_med / a_med,
        a_med * 30.0,
        b_med * 30.0,
        a_ms[0],
        a_ms[a_ms.len() - 1],
        b_ms[0],
        b_ms[b_ms.len() - 1]
    );
}

#[test]
fn matvec_q40_matches_the_integer_reference() {
    if !testkit::device_present("matvec_q40_matches_the_integer_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let ncols = 2;
    let mut max_ratio = 0.0f64;
    let shapes = SHAPES
        .into_iter()
        .chain([PADDED_SHAPE, (2048, 13)])
        .map(|(k, rows)| {
            // Q4_0 reads 32-value blocks: k rounds up to the 32 grid (2304 already is on
            // it, so the padded row keeps its weight side exact).
            let k = k.div_ceil(32) * 32;
            (k, rows)
        });
    for (k, rows) in shapes {
        let seed = 0x5eed_1000u64 + k as u64 + rows as u64;
        let (w, x_q8, row_bytes) = rig(&ctx, &stream, QuantType::Q40, k, rows, ncols, seed);
        let y_bytes = rows * ncols * 4;
        let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q40,
                w: w.range(0, QuantType::Q40.weight_bytes(rows, k).expect("size"))
                    .expect("w"),
                x_q8: x_q8
                    .range(0, q8_1_bytes(k, ncols).expect("size"))
                    .expect("x"),
                y: y.range(0, y_bytes).expect("y"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec q40");
        stream.synchronize().expect("drain");
        let got = read_f32(&ctx, &y, y_bytes);
        let w_bytes = testkit::read_bytes(
            &ctx,
            &w,
            QuantType::Q40.weight_bytes(rows, k).expect("size"),
        );
        let x_bytes = testkit::read_bytes(&ctx, &x_q8, row_bytes * ncols);
        for col in 0..ncols {
            for row in 0..rows {
                let (reference, abs) = reference::reference_dot(
                    QuantType::Q40,
                    &w_bytes[row * (k / 32) * 18..],
                    &x_bytes[col * row_bytes..],
                    k,
                );
                let tolerance = 64.0 * 2f64.powi(-24) * abs;
                let error = (got[col * rows + row] as f64 - reference).abs();
                let ratio = if tolerance > 0.0 {
                    error / tolerance
                } else {
                    error
                };
                max_ratio = max_ratio.max(ratio);
                assert!(
                    error <= tolerance,
                    "Q40 k {k} rows {rows} col {col} row {row}: error {error} over tol {tolerance}"
                );
            }
        }
    }
    println!("matvec q40: max tolerance ratio {max_ratio:.3}");
}

/// Tests the in-house Q8_0 arm against the same host reference machinery as the other in-house
/// arms. It includes a row count the vendored matvec would refuse (13: no row groups) and the
/// padded activation shape.
#[test]
fn matvec_q80_matches_the_integer_reference() {
    if !testkit::device_present("matvec_q80_matches_the_integer_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let ncols = 2;
    let mut max_ratio = 0.0f64;
    let shapes = SHAPES
        .into_iter()
        .chain([PADDED_SHAPE, (2048, 13)])
        .map(|(k, rows)| {
            // Q8_0 reads 32-value blocks: k rounds up to the 32 grid.
            let k = k.div_ceil(32) * 32;
            (k, rows)
        });
    for (k, rows) in shapes {
        let seed = 0x5eed_2000u64 + k as u64 + rows as u64;
        let (w, x_q8, row_bytes) = rig(&ctx, &stream, QuantType::Q80, k, rows, ncols, seed);
        let y_bytes = rows * ncols * 4;
        let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        ctx.matvec_q_invariant(
            &stream,
            MatvecCall {
                ty: QuantType::Q80,
                w: w.range(0, QuantType::Q80.weight_bytes(rows, k).expect("size"))
                    .expect("w"),
                x_q8: x_q8
                    .range(0, q8_1_bytes(k, ncols).expect("size"))
                    .expect("x"),
                y: y.range(0, y_bytes).expect("y"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec q80");
        stream.synchronize().expect("drain");
        let got = read_f32(&ctx, &y, y_bytes);
        let w_bytes = testkit::read_bytes(
            &ctx,
            &w,
            QuantType::Q80.weight_bytes(rows, k).expect("size"),
        );
        let x_bytes = testkit::read_bytes(&ctx, &x_q8, row_bytes * ncols);
        for col in 0..ncols {
            for row in 0..rows {
                let (reference, abs) = reference::reference_dot(
                    QuantType::Q80,
                    &w_bytes[row * (k / 32) * 34..],
                    &x_bytes[col * row_bytes..],
                    k,
                );
                let tolerance = 64.0 * 2f64.powi(-24) * abs;
                let error = (got[col * rows + row] as f64 - reference).abs();
                let ratio = if tolerance > 0.0 {
                    error / tolerance
                } else {
                    error
                };
                max_ratio = max_ratio.max(ratio);
                assert!(
                    error <= tolerance,
                    "Q80 k {k} rows {rows} col {col} row {row}: error {error} over tol {tolerance}"
                );
            }
        }
        // The fused mirror is the arithmetic contract: at the serve shape the
        // kernel must agree with it bit for bit (both use the exact dp4a
        // integers, one fmaf per block and the xor tree, so any drift here is a
        // real accumulation change, not quantization noise).
        if k == 2560 {
            for col in 0..ncols {
                for row in 0..rows {
                    let fused = reference::q80_fused_row_dot(
                        &w_bytes[row * (k / 32) * 34..],
                        &x_bytes[col * row_bytes..],
                        k,
                    );
                    assert_eq!(
                        got[col * rows + row].to_bits(),
                        fused.to_bits(),
                        "fused mirror drift: k {k} rows {rows} col {col} row {row}"
                    );
                }
            }
        }
    }
    println!("matvec q80: max tolerance ratio {max_ratio:.3}");
}

/// Tests the in-house Q4_K arm against the same host reference machinery as the other in-house
/// arms. It includes a row count the vendored matvec would refuse (13: no row groups) and the
/// padded activation shape.
#[test]
fn matvec_q4k_matches_the_integer_reference() {
    if !testkit::device_present("matvec_q4k_matches_the_integer_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let ncols = 2;
    let mut max_ratio = 0.0f64;
    let shapes = SHAPES
        .into_iter()
        .chain([PADDED_SHAPE, (2048, 13)])
        .map(|(k, rows)| {
            // Q4_K reads 256-value super-blocks: k rounds up to the 256 grid.
            (k.div_ceil(256) * 256, rows)
        });
    for (k, rows) in shapes {
        let seed = 0x5eed_4000u64 + k as u64 + rows as u64;
        let (w, x_q8, row_bytes) = rig(&ctx, &stream, QuantType::Q4K, k, rows, ncols, seed);
        let y_bytes = rows * ncols * 4;
        let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        ctx.matvec_q_invariant(
            &stream,
            MatvecCall {
                ty: QuantType::Q4K,
                w: w.range(0, QuantType::Q4K.weight_bytes(rows, k).expect("size"))
                    .expect("w"),
                x_q8: x_q8
                    .range(0, q8_1_bytes(k, ncols).expect("size"))
                    .expect("x"),
                y: y.range(0, y_bytes).expect("y"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec q4k");
        stream.synchronize().expect("drain");
        let got = read_f32(&ctx, &y, y_bytes);
        let w_bytes = testkit::read_bytes(
            &ctx,
            &w,
            QuantType::Q4K.weight_bytes(rows, k).expect("size"),
        );
        let x_bytes = testkit::read_bytes(&ctx, &x_q8, row_bytes * ncols);
        for col in 0..ncols {
            for row in 0..rows {
                let (reference, abs) = reference::reference_dot(
                    QuantType::Q4K,
                    &w_bytes[row * (k / 256) * 144..],
                    &x_bytes[col * row_bytes..],
                    k,
                );
                let tolerance = 64.0 * 2f64.powi(-24) * abs;
                let error = (got[col * rows + row] as f64 - reference).abs();
                let ratio = if tolerance > 0.0 {
                    error / tolerance
                } else {
                    error
                };
                max_ratio = max_ratio.max(ratio);
                assert!(
                    error <= tolerance,
                    "Q4K k {k} rows {rows} col {col} row {row}: error {error} over tol {tolerance}"
                );
            }
        }
    }
    println!("matvec q4k: max tolerance ratio {max_ratio:.3}");
}

/// Tests the in-house Q5_0 arm against the same host reference machinery as the other in-house
/// arms. It includes a row count the vendored matvec would refuse (13: no row groups) and the
/// padded activation shape. Every shape of the list is already on the 32-value grid.
#[test]
fn matvec_q50_matches_the_integer_reference() {
    if !testkit::device_present("matvec_q50_matches_the_integer_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let ncols = 2;
    let mut max_ratio = 0.0f64;
    let shapes = SHAPES.into_iter().chain([PADDED_SHAPE, (2048, 13)]);
    for (k, rows) in shapes {
        let seed = 0x5eed_5000u64 + k as u64 + rows as u64;
        let (w, x_q8, row_bytes) = rig(&ctx, &stream, QuantType::Q50, k, rows, ncols, seed);
        let w_bytes_of = QuantType::Q50.weight_bytes(rows, k).expect("size");
        let y_bytes = rows * ncols * 4;
        let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        ctx.matvec_q_invariant(
            &stream,
            MatvecCall {
                ty: QuantType::Q50,
                w: w.range(0, w_bytes_of).expect("w"),
                x_q8: x_q8
                    .range(0, q8_1_bytes(k, ncols).expect("size"))
                    .expect("x"),
                y: y.range(0, y_bytes).expect("y"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec q50");
        stream.synchronize().expect("drain");
        let got = read_f32(&ctx, &y, y_bytes);
        let w_bytes = testkit::read_bytes(&ctx, &w, w_bytes_of);
        let x_bytes = testkit::read_bytes(&ctx, &x_q8, row_bytes * ncols);
        for col in 0..ncols {
            for row in 0..rows {
                let (reference, abs) = reference::reference_dot(
                    QuantType::Q50,
                    &w_bytes[row * (k / 32) * 22..],
                    &x_bytes[col * row_bytes..],
                    k,
                );
                let tolerance = 64.0 * 2f64.powi(-24) * abs;
                let error = (got[col * rows + row] as f64 - reference).abs();
                let ratio = if tolerance > 0.0 {
                    error / tolerance
                } else {
                    error
                };
                max_ratio = max_ratio.max(ratio);
                assert!(
                    error <= tolerance,
                    "Q50 k {k} rows {rows} col {col} row {row}: error {error} over tol {tolerance}"
                );
            }
        }
    }
    println!("matvec q50: max tolerance ratio {max_ratio:.3}");
}

/// Tests the in-house Q6_K arm against the same host reference machinery as the other in-house
/// arms. It includes a row count the vendored matvec would refuse (13: no row groups) and the
/// padded activation shape. The reference's Q6_K path is the exact quantized form.
#[test]
fn matvec_q6k_matches_the_integer_reference() {
    if !testkit::device_present("matvec_q6k_matches_the_integer_reference") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut max_ratio = 0.0f64;
    let shapes: Vec<(usize, usize, usize)> = SHAPES
        .into_iter()
        .chain([PADDED_SHAPE, (2048, 13)])
        .map(|(k, rows)| {
            // Q6_K reads 256-value super-blocks: k rounds up to the 256 grid.
            (k.div_ceil(256) * 256, rows, 2usize)
        })
        // Small rows with k = 768 / 1024 exercise WarpsPerRow == 2 in both RowsPerWarp = 1 and 2.
        .chain([(768, 64, 2), (768, 64, 4), (1024, 13, 2), (1024, 13, 4)])
        .collect();
    for (k, rows, ncols) in shapes {
        let seed = 0x5eed_6000u64 + k as u64 + rows as u64 + ncols as u64;
        let (w, x_q8, row_bytes) = rig(&ctx, &stream, QuantType::Q6K, k, rows, ncols, seed);
        let w_bytes_of = QuantType::Q6K.weight_bytes(rows, k).expect("size");
        let y_bytes = rows * ncols * 4;
        let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
        ctx.matvec_q_invariant(
            &stream,
            MatvecCall {
                ty: QuantType::Q6K,
                w: w.range(0, w_bytes_of).expect("w"),
                x_q8: x_q8
                    .range(0, q8_1_bytes(k, ncols).expect("size"))
                    .expect("x"),
                y: y.range(0, y_bytes).expect("y"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec q6k");
        stream.synchronize().expect("drain");
        let got = read_f32(&ctx, &y, y_bytes);
        let w_bytes = testkit::read_bytes(&ctx, &w, w_bytes_of);
        let x_bytes = testkit::read_bytes(&ctx, &x_q8, row_bytes * ncols);
        for col in 0..ncols {
            for row in 0..rows {
                let (reference, abs) = reference::reference_dot(
                    QuantType::Q6K,
                    &w_bytes[row * (k / 256) * 210..],
                    &x_bytes[col * row_bytes..],
                    k,
                );
                let tolerance = 64.0 * 2f64.powi(-24) * abs;
                let error = (got[col * rows + row] as f64 - reference).abs();
                let ratio = if tolerance > 0.0 {
                    error / tolerance
                } else {
                    error
                };
                max_ratio = max_ratio.max(ratio);
                assert!(
                    error <= tolerance,
                    "Q6K k {k} rows {rows} col {col} row {row}: error {error} over tol {tolerance}"
                );
            }
        }
    }
    println!("matvec q6k: max tolerance ratio {max_ratio:.3}");
}

/// `matvec_q` and `matvec_q_invariant` route identically to the in-house kernels across all four
/// primary quant formats and widths, producing bit-identical output on the same buffers.
#[test]
fn matvec_q_matches_invariant_entry_bit_for_bit() {
    if !testkit::device_present("matvec_q_matches_invariant_entry_bit_for_bit") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    for ty in TYPES {
        for (k, rows) in SHAPES.into_iter().chain([PADDED_SHAPE, (2048, 13)]) {
            let k = k.div_ceil(ty.block_size()) * ty.block_size();
            for ncols in [1usize, 8] {
                let seed = 0x5eed_0a0au64 + k as u64 + rows as u64 + ncols as u64;
                let (w, x_q8, _row_bytes) = rig(&ctx, &stream, ty, k, rows, ncols, seed);
                let w_bytes = ty.weight_bytes(rows, k).expect("size");
                let x_bytes = q8_1_bytes(k, ncols).expect("size");
                let y_bytes = rows * ncols * 4;
                let (w_r, x_r) = (
                    w.range(0, w_bytes).expect("w"),
                    x_q8.range(0, x_bytes).expect("x"),
                );
                let (y_def, y_inv) = (nan_filled(&ctx, y_bytes), nan_filled(&ctx, y_bytes));
                ctx.matvec_q(
                    &stream,
                    MatvecCall {
                        ty,
                        w: w_r,
                        x_q8: x_r,
                        y: y_def.range(0, y_bytes).expect("y"),
                        k,
                        rows,
                        ncols,
                    },
                )
                .expect("default matvec");
                ctx.matvec_q_invariant(
                    &stream,
                    MatvecCall {
                        ty,
                        w: w_r,
                        x_q8: x_r,
                        y: y_inv.range(0, y_bytes).expect("y"),
                        k,
                        rows,
                        ncols,
                    },
                )
                .expect("invariant matvec");
                stream.synchronize().expect("drain");
                assert_eq!(
                    testkit::read_bytes(&ctx, &y_def, y_bytes),
                    testkit::read_bytes(&ctx, &y_inv, y_bytes),
                    "{ty:?} k {k} rows {rows} ncols {ncols}: default and invariant differ"
                );
            }
        }
    }
}

/// The fused arithmetic contract, pinned without a card. The host mirror of the kernel uses exact
/// dp4a integers, one fmaf per block, the b&32 split, and the lane xor tree. That mirror must
/// produce these exact f32 bits on the fixed rig below. Any change to the accumulation form -
/// unfused mul+add, a different split, a different reduce order - moves a bit. That change fails
/// here before it reaches a card. With a card present, the device test above asserts the kernel
/// matches this same mirror bit-for-bit. Thus the two legs pin both directions.
#[test]
fn matvec_q80_fused_host_golden_pins_the_accumulation_form() {
    let (k, rows) = (2560usize, 4usize);
    let mut rng = testkit::Rng::new(0x5eed_0800u64);
    let w = reference::build_weight(QuantType::Q80, rows, k, &mut rng);
    // Activation blocks from the same stream: quants are raw bytes, the scale
    // alternates over exact f16 powers of two (2^-4, 2^-5, 2^-6) so the f16
    // decode is exact and the bytes are reproducible without a quantizer.
    let scales = [0x2c00u16, 0x2800, 0x2400];
    let x: Vec<u8> = (0..k / 32)
        .flat_map(|b| {
            let d = scales[b % 3].to_le_bytes();
            let mut block = vec![0u8; 36];
            block[0] = d[0];
            block[1] = d[1];
            for byte in &mut block[4..] {
                *byte = rng.next_u64() as u8;
            }
            block
        })
        .collect();
    let got: Vec<u32> = (0..rows)
        .map(|r| reference::q80_fused_row_dot(&w[r * (k / 32) * 34..], &x, k).to_bits())
        .collect();
    assert_eq!(
        got,
        vec![1171428372u32, 3315115459, 1141979824, 3323945475],
        "the fused accumulation form drifted; re-derive against the kernel, not around it"
    );
}

/// One flipped weight nibble must move an output past the stated tolerance. This pins that the
/// bound of the match test is tight enough to catch a single decoded value, not just gross
/// layout errors.
#[test]
fn matvec_q40_catches_one_flipped_code() {
    if !testkit::device_present("matvec_q40_catches_one_flipped_code") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows, ncols, seed) = (512usize, 64usize, 2usize, 0x5eed_1004u64);
    let (w, x_q8, x_row_bytes) = rig(&ctx, &stream, QuantType::Q40, k, rows, ncols, seed);
    let w_bytes_len = QuantType::Q40.weight_bytes(rows, k).expect("size");
    let y_bytes = rows * ncols * 4;
    let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
    let run = |w: &DeviceBuffer, y: &DeviceBuffer| {
        ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q40,
                w: w.range(0, w_bytes_len).expect("w"),
                x_q8: x_q8.range(0, x_row_bytes * ncols).expect("x"),
                y: y.range(0, y_bytes).expect("y"),
                k,
                rows,
                ncols,
            },
        )
        .expect("matvec");
        stream.synchronize().expect("drain");
        testkit::read_bytes(&ctx, y, y_bytes)
    };
    let clean = run(&w, &y);
    // Row 3, block 1, the low nibble of its first code byte: ^0x05 flips the
    // code of the block's value 0 by up to 15, a swing of 15 * d * x per
    // output that the bound cannot hide.
    let host_w = testkit::read_bytes(&ctx, &w, w_bytes_len);
    let at = 3 * (k / 32) * 18 + 18 + 2;
    let mut flipped = host_w.clone();
    flipped[at] ^= 0x05;
    let w2 = testkit::upload_bytes(&ctx, &flipped);
    let dirty = run(&w2, &y);
    let mut worst = 0.0f64;
    for col in 0..ncols {
        // y is [col][row]: row 3's outputs sit at col * rows + 3.
        let at = 4 * (col * rows + 3);
        let want = f32::from_le_bytes(clean[at..at + 4].try_into().unwrap());
        let got = f32::from_le_bytes(dirty[at..at + 4].try_into().unwrap());
        worst = worst.max(((want - got) as f64).abs());
    }
    assert!(
        worst > 0.0,
        "one flipped nibble must move row 3's output (worst delta {worst})"
    );
}

/// The shared pre-native refusals with Q4_0: k not a multiple of 32, and the column bound.
/// The whole-row rule differs from the vendored four, so rows 13 is legal above, not refused.
#[test]
fn matvec_q40_refuses_bad_shapes_before_the_adapter() {
    if !testkit::device_present("matvec_q40_refuses_bad_shapes_before_the_adapter") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (w, x_q8, _row_bytes) = rig(&ctx, &stream, QuantType::Q40, 2048, 64, 1, 0x5eed_1001);
    let y = testkit::upload_filled(&ctx, 0xAA, 64 * 4);
    for (k, ncols, case) in [
        (100usize, 1usize, "k not a multiple of 32"),
        (2048, 9, "column bound"),
    ] {
        let result = ctx.matvec_q(
            &stream,
            MatvecCall {
                ty: QuantType::Q40,
                w: w.range(0, w.bytes()).expect("w"),
                x_q8: x_q8.range(0, x_q8.bytes()).expect("x"),
                y: y.range(0, y.bytes()).expect("y"),
                k,
                rows: 64,
                ncols,
            },
        );
        let needle = if k != 2048 {
            "multiple of 32"
        } else {
            "1 to 8 columns"
        };
        assert_bad_request(result, case, needle);
    }
}

/// The column-invariant Q8_0 entry over native blocks reproduces a host replay of its documented
/// arithmetic bit for bit. It holds at every launched shape and width through 16. Four lanes
/// cooperate on each 32-value block (`blk_in_warp = lane >> 2`, `sub = lane & 3`, eight values per
/// lane). Each lane computes an exact integer dot, scales it by the product of the two f16 scales,
/// and fuses it into its lane accumulator. The xor tree of a warp then folds those accumulators.
/// For `rows <= 2048`, up to four warps share a row. That count is capped by `k / 256`:
/// 1 warp for `<= 2`, 2 for `<= 4`, and 4 otherwise. The row's first warp adds the warp sums in
/// share order.
#[test]
fn the_q8_0_invariant_entry_replays_its_arithmetic_on_every_launched_shape() {
    if !testkit::device_present("the_q8_0_invariant_entry_replays_its_arithmetic") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let half = |bytes: &[u8]| -> f32 {
        f32::from(half::f16::from_bits(u16::from_le_bytes([
            bytes[0], bytes[1],
        ])))
    };
    let shapes: [(usize, usize); 11] = [
        (2048, 2560),
        (4096, 2560),
        (512, 2560),
        (1024, 2560),
        (2560, 2048),
        (2560, 4096),
        (256, 2560),
        (2560, 256),
        (256, 1024),
        (13, 768),
        (256, 512),
    ];
    for &(rows, k) in &shapes {
        let mut rng = testkit::Rng::new(0x5eed_0000u64 ^ ((rows as u64) << 16) ^ k as u64);
        let w_bytes = reference::build_weight(QuantType::Q80, rows, k, &mut rng);
        let w = testkit::upload_bytes(&ctx, &w_bytes);
        let blocks = k / 32;
        for ncols in [1usize, 3, 4, 8, 16] {
            let x: Vec<f32> = (0..ncols * k)
                .map(|_| (rng.normal() as f32) * 0.05)
                .collect();
            let x_f32 = testkit::upload_f32(&ctx, &x);
            let x_bytes = q8_1_bytes(k, ncols).expect("size");
            let x_q8 = testkit::upload_filled(&ctx, 0xAA, x_bytes);
            ctx.quantize_q8_1(
                &stream,
                QuantizeCall {
                    x: x_f32.range(0, x.len() * 4).expect("x range"),
                    y: x_q8.range(0, x_bytes).expect("y range"),
                    k,
                    ncols,
                },
            )
            .expect("quantize");
            let y = testkit::upload_filled(&ctx, 0, rows * ncols * 4);
            ctx.matvec_q_invariant(
                &stream,
                MatvecCall {
                    ty: QuantType::Q80,
                    w: w.range(0, w_bytes.len()).expect("w range"),
                    x_q8: x_q8.range(0, x_bytes).expect("x range"),
                    y: y.range(0, rows * ncols * 4).expect("y range"),
                    k,
                    rows,
                    ncols,
                },
            )
            .expect("invariant matvec");
            stream.synchronize().expect("drain");
            let got = read_f32(&ctx, &y, rows * ncols * 4);
            let act = testkit::read_bytes(&ctx, &x_q8, x_bytes);
            let col_stride = x_bytes / ncols;
            // The kernel's launch rule (warps_per_row_for in native/resident/matvec_q80.cu):
            // depends only on (rows, k), never on ncols or RowsPerWarp.
            let warps = if rows > 2048 || k / 256 <= 2 {
                1
            } else if k / 256 <= 4 {
                2
            } else {
                4
            };
            for col in 0..ncols {
                for row in 0..rows {
                    let mut warp_sum = [0f32; 4];
                    for (share, warp) in warp_sum.iter_mut().enumerate().take(warps) {
                        let mut lane_sum = [0f32; 32];
                        for (lane, sum) in lane_sum.iter_mut().enumerate() {
                            let blk_in_warp = lane >> 2;
                            let sub = lane & 3;
                            let mut acc = 0f32;
                            for block in (blk_in_warp + 8 * share..blocks).step_by(8 * warps) {
                                let wb = &w_bytes[(row * blocks + block) * 34..][..34];
                                let ab = &act[col * col_stride + block * 36..][..36];
                                let dot: i32 = (0..8)
                                    .map(|i| {
                                        i32::from(wb[2 + 8 * sub + i] as i8)
                                            * i32::from(ab[4 + 8 * sub + i] as i8)
                                    })
                                    .sum();
                                let scale = half(wb) * half(ab);
                                acc = scale.mul_add(dot as f32, acc);
                            }
                            *sum = acc;
                        }
                        let mut width = 16;
                        while width > 0 {
                            let prev = lane_sum;
                            for lane in 0..32 {
                                lane_sum[lane] = prev[lane] + prev[lane ^ width];
                            }
                            width >>= 1;
                        }
                        *warp = lane_sum[0];
                    }
                    let row_sum = if warps == 1 {
                        warp_sum[0]
                    } else {
                        warp_sum[..warps].iter().fold(0f32, |sum, warp| sum + warp)
                    };
                    assert_eq!(
                        got[col * rows + row].to_bits(),
                        row_sum.to_bits(),
                        "shape {rows}x{k} ncols {ncols} column {col} row {row}"
                    );
                }
            }
        }
    }
}

/// For 16-byte-aligned `w` and 8-byte-aligned `x_q8` with an 8-byte-aligned row stride, the Q4_K
/// kernel enables `FastAligned` (`uint4` headers, `uint2` codes, `int2` `act1` loads). The test
/// checks four cases that force the `FastAligned = false` 2-byte-read fallback. It offsets `w`
/// by 4 bytes (4-byte aligned) or 8 bytes (8-byte aligned) to clear 16-byte alignment. It offsets
/// `x_q8` by 4 bytes (4-byte aligned) to clear 8-byte alignment. It also pads `x_row_bytes` by 4
/// bytes (4-byte aligned) to clear the 8-byte stride. Every fallback case must match the aligned
/// launch bit-for-bit. It covers `WarpsPerRow` values (1, 2, 4), `RowsPerWarp` modes (1 and 2,
/// including odd row counts), and widths up to `ncols = 16`.
#[test]
fn matvec_q4k_unaligned_weights_match_aligned_bit_for_bit() {
    use crate::kernels::cuda::native::resident::matvec_q4k;

    if !testkit::device_present("matvec_q4k_unaligned_weights_match_aligned_bit_for_bit") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    for (k, rows, cols) in [
        (512usize, 13usize, &[1usize, 4, 16][..]),
        (2048, 65, &[1, 4]),
        (4096, 17, &[1, 4]),
        (4096, 12288, &[8]),
        (12288, 4096, &[8]),
    ] {
        for &ncols in cols {
            let seed = 0x5eed_4a00u64 + k as u64 + rows as u64 + ncols as u64;
            let (w_aligned, x_q8, row_bytes) =
                rig(&ctx, &stream, QuantType::Q4K, k, rows, ncols, seed);
            let w_bytes_len = QuantType::Q4K.weight_bytes(rows, k).expect("size");
            let w_host = testkit::read_bytes(&ctx, &w_aligned, w_bytes_len);
            let x_bytes = row_bytes * ncols;
            let x_host = testkit::read_bytes(&ctx, &x_q8, x_bytes);
            let mut padded_w4 = vec![0x5Au8; w_bytes_len + 4];
            padded_w4[4..].copy_from_slice(&w_host);
            let w_off4 = testkit::upload_bytes(&ctx, &padded_w4);
            let mut padded_w8 = vec![0x5Au8; w_bytes_len + 8];
            padded_w8[8..].copy_from_slice(&w_host);
            let w_off8 = testkit::upload_bytes(&ctx, &padded_w8);
            let mut padded_x4 = vec![0x5Au8; x_bytes + 4];
            padded_x4[4..].copy_from_slice(&x_host);
            let x_off4 = testkit::upload_bytes(&ctx, &padded_x4);
            let y_bytes = rows * ncols * 4;
            let y_aligned = testkit::upload_filled(&ctx, 0xAA, y_bytes);
            ctx.matvec_q_invariant(
                &stream,
                MatvecCall {
                    ty: QuantType::Q4K,
                    w: w_aligned.range(0, w_bytes_len).expect("w aligned"),
                    x_q8: x_q8.range(0, x_bytes).expect("x aligned"),
                    y: y_aligned.range(0, y_bytes).expect("y aligned"),
                    k,
                    rows,
                    ncols,
                },
            )
            .expect("aligned q4k");
            stream.synchronize().expect("drain aligned");
            let got_aligned = testkit::read_bytes(&ctx, &y_aligned, y_bytes);
            for (label, w_buf, w_off, x_buf, x_off) in [
                ("w+4", &w_off4, 4usize, &x_q8, 0usize),
                ("w+8", &w_off8, 8usize, &x_q8, 0usize),
                ("x+4", &w_aligned, 0usize, &x_off4, 4usize),
            ] {
                let y_unaligned = testkit::upload_filled(&ctx, 0xAA, y_bytes);
                ctx.matvec_q_invariant(
                    &stream,
                    MatvecCall {
                        ty: QuantType::Q4K,
                        w: w_buf.range(w_off, w_bytes_len).expect("w fallback"),
                        x_q8: x_buf.range(x_off, x_bytes).expect("x fallback"),
                        y: y_unaligned.range(0, y_bytes).expect("y fallback"),
                        k,
                        rows,
                        ncols,
                    },
                )
                .expect("fallback q4k");
                stream.synchronize().expect("drain fallback");
                let got_unaligned = testkit::read_bytes(&ctx, &y_unaligned, y_bytes);
                assert_eq!(
                    got_unaligned, got_aligned,
                    "Q4K FastAligned=false ({label}) diverged from FastAligned=true at k {k} rows {rows} ncols {ncols}"
                );
            }
            if ncols == 4 || ncols == 16 {
                let odd_stride = row_bytes + 4;
                let mut x_strided = vec![0x5Au8; odd_stride * ncols];
                for c in 0..ncols {
                    x_strided[c * odd_stride..c * odd_stride + row_bytes]
                        .copy_from_slice(&x_host[c * row_bytes..(c + 1) * row_bytes]);
                }
                let x_stride_buf = testkit::upload_bytes(&ctx, &x_strided);
                let y_stride = testkit::upload_filled(&ctx, 0xAA, y_bytes);
                let w_range = w_aligned.range(0, w_bytes_len).expect("w stride");
                let x_range = x_stride_buf.range(0, x_strided.len()).expect("x stride");
                let y_range = y_stride.range(0, y_bytes).expect("y stride");
                let w_raw = ctx.raw_range(&w_range).expect("w raw");
                let x_raw = ctx.raw_range(&x_range).expect("x raw");
                let y_raw = ctx.raw_range(&y_range).expect("y raw");
                ctx.launch_on(&stream, |stream_raw| {
                    matvec_q4k::matvec_q4k_launch(
                        stream_raw,
                        &matvec_q4k::MatvecQ4kRaw {
                            w: w_raw,
                            x_q8: x_raw,
                            y: y_raw,
                            k,
                            rows,
                            ncols,
                        },
                        odd_stride,
                    )
                })
                .expect("stride+4 q4k");
                stream.synchronize().expect("drain stride+4");
                let got_stride = testkit::read_bytes(&ctx, &y_stride, y_bytes);
                assert_eq!(
                    got_stride, got_aligned,
                    "Q4K FastAligned=false (stride+4) diverged from FastAligned=true at k {k} rows {rows} ncols {ncols}"
                );
            }
        }
    }
}

/// Take any 1..=16-column invariant launch over Q4_K, Q5_0, Q6_K, or Q8_0. Its column j must be
/// bit-identical to a 1-column launch over the same weight and activation bytes. This must hold
/// across `WarpsPerRow` values 1, 2, and 4, padded activation strides, and odd row counts (testing
/// `RowsPerWarp = 2` with a trailing lone row). The test also checks that the invariant entry
/// refuses `ncols = 17` while the vendored entry keeps refusing `ncols = 9`.
#[test]
fn matvec_invariant_all_widths_1_to_16_match_single_column() {
    if !testkit::device_present("matvec_invariant_all_widths_1_to_16_match_single_column") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let max_ncols = 16usize;
    for (ti, ty) in TYPES.into_iter().enumerate() {
        for (k, rows) in [(512usize, 13usize), (1024, 13), (2304, 33), (2560, 17)] {
            let seed = 0xB078_0000u64 + (ti as u64) * 10_000 + k as u64 + rows as u64;
            let (w, x_q8, row_bytes) = rig(&ctx, &stream, ty, k, rows, max_ncols, seed);
            let w_bytes = ty.weight_bytes(rows, k).expect("size");
            let mut singles = Vec::with_capacity(max_ncols);
            for col in 0..max_ncols {
                let y = testkit::upload_filled(&ctx, 0xAA, rows * 4);
                ctx.matvec_q_invariant(
                    &stream,
                    MatvecCall {
                        ty,
                        w: w.range(0, w_bytes).expect("w"),
                        x_q8: x_q8.range(col * row_bytes, row_bytes).expect("x col"),
                        y: y.range(0, rows * 4).expect("y"),
                        k,
                        rows,
                        ncols: 1,
                    },
                )
                .expect("single-column invariant matvec");
                stream.synchronize().expect("drain");
                singles.push(testkit::read_bytes(&ctx, &y, rows * 4));
            }
            for ncols in 1..=max_ncols {
                let y_bytes = rows * ncols * 4;
                let y = testkit::upload_filled(&ctx, 0xAA, y_bytes);
                ctx.matvec_q_invariant(
                    &stream,
                    MatvecCall {
                        ty,
                        w: w.range(0, w_bytes).expect("w"),
                        x_q8: x_q8.range(0, row_bytes * ncols).expect("x"),
                        y: y.range(0, y_bytes).expect("y"),
                        k,
                        rows,
                        ncols,
                    },
                )
                .expect("multi-column invariant matvec");
                stream.synchronize().expect("drain");
                let multi = testkit::read_bytes(&ctx, &y, y_bytes);
                for col in 0..ncols {
                    let got = &multi[col * rows * 4..(col + 1) * rows * 4];
                    assert_eq!(
                        got,
                        singles[col].as_slice(),
                        "{ty:?} k {k} rows {rows} ncols {ncols} col {col}: differs from 1-column"
                    );
                }
            }
        }
        // Both matvec_q_invariant and matvec_q accept up to 16 columns and refuse 17.
        let (k, rows) = (512usize, 16usize);
        let (w, x_q8, _row_bytes) = rig(&ctx, &stream, ty, k, rows, 1, 0xB078_9900 + ti as u64);
        let y = testkit::upload_filled(&ctx, 0xAA, rows * 4);
        let w_bytes = ty.weight_bytes(rows, k).expect("size");
        let over_inv = ctx.matvec_q_invariant(
            &stream,
            MatvecCall {
                ty,
                w: w.range(0, w_bytes).expect("w"),
                x_q8: x_q8.range(0, x_q8.bytes()).expect("x"),
                y: y.range(0, y.bytes()).expect("y"),
                k,
                rows,
                ncols: 17,
            },
        );
        assert_bad_request(over_inv, "invariant 17 columns", "takes 1 to 16 columns");
        let over_default = ctx.matvec_q(
            &stream,
            MatvecCall {
                ty,
                w: w.range(0, w_bytes).expect("w"),
                x_q8: x_q8.range(0, x_q8.bytes()).expect("x"),
                y: y.range(0, y.bytes()).expect("y"),
                k,
                rows,
                ncols: 17,
            },
        );
        assert_bad_request(over_default, "default 17 columns", "takes 1 to 16 columns");
    }
}

/// All four in-house C launch entries reject an `x_row_bytes` below `(k / 32) * 36` with
/// `INFERENCE_CUDA_INVALID_ARGUMENT` before queuing any kernel, and accept the exact minimum.
#[test]
fn matvec_in_house_c_entries_refuse_short_x_row_bytes() {
    use crate::kernels::cuda::native::{
        DeviceFailure, STAGE_NONE, STATUS_INVALID_ARGUMENT,
        resident::{matvec_q4k, matvec_q6k, matvec_q50, matvec_q80},
    };

    if !testkit::device_present("matvec_in_house_c_entries_refuse_short_x_row_bytes") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (k, rows, ncols) = (512usize, 16usize, 2usize);
    let min_x_row_bytes = (k / 32) * 36;
    let short_x_row_bytes = min_x_row_bytes - 4;
    let want_err = Err(DeviceFailure {
        status: STATUS_INVALID_ARGUMENT,
        stage: STAGE_NONE,
    });
    for (ti, ty) in TYPES.into_iter().enumerate() {
        let (w, x_q8, _row_bytes) = rig(&ctx, &stream, ty, k, rows, ncols, 0xC000_0000 + ti as u64);
        let w_bytes = ty.weight_bytes(rows, k).expect("size");
        let x_bytes = q8_1_bytes(k, ncols).expect("size");
        let y_bytes = rows * ncols * 4;
        let y = testkit::upload_filled(&ctx, 0xAB, y_bytes);
        let w_range = w.range(0, w_bytes).expect("w");
        let x_range = x_q8.range(0, x_bytes).expect("x");
        let y_range = y.range(0, y_bytes).expect("y");
        let invoke = |x_row_bytes: usize| -> Result<(), DeviceFailure> {
            let w_raw = ctx.raw_range(&w_range).expect("w raw");
            let x_raw = ctx.raw_range(&x_range).expect("x raw");
            let y_raw = ctx.raw_range(&y_range).expect("y raw");
            ctx.launch_on(&stream, |stream_raw| {
                Ok(match ty {
                    QuantType::Q4K => matvec_q4k::matvec_q4k_launch(
                        stream_raw,
                        &matvec_q4k::MatvecQ4kRaw {
                            w: w_raw,
                            x_q8: x_raw,
                            y: y_raw,
                            k,
                            rows,
                            ncols,
                        },
                        x_row_bytes,
                    ),
                    QuantType::Q50 => matvec_q50::matvec_q50_launch(
                        stream_raw,
                        &matvec_q50::MatvecQ50Raw {
                            w: w_raw,
                            x_q8: x_raw,
                            y: y_raw,
                            k,
                            rows,
                            ncols,
                        },
                        x_row_bytes,
                    ),
                    QuantType::Q6K => matvec_q6k::matvec_q6k_launch(
                        stream_raw,
                        &matvec_q6k::MatvecQ6kRaw {
                            w: w_raw,
                            x_q8: x_raw,
                            y: y_raw,
                            k,
                            rows,
                            ncols,
                        },
                        x_row_bytes,
                    ),
                    QuantType::Q80 => matvec_q80::matvec_q80_launch(
                        stream_raw,
                        &matvec_q80::MatvecQ80Raw {
                            w: w_raw,
                            x_q8: x_raw,
                            y: y_raw,
                            k,
                            rows,
                            ncols,
                        },
                        x_row_bytes,
                    ),
                    _ => unreachable!(),
                })
            })
            .expect("launch_on")
        };
        assert_eq!(
            invoke(short_x_row_bytes),
            want_err,
            "{ty:?}: C entry must refuse x_row_bytes below (k / 32) * 36"
        );
        stream.synchronize().expect("drain");
        let untouched = testkit::read_bytes(&ctx, &y, y_bytes);
        assert!(
            untouched.iter().all(|&byte| byte == 0xAB),
            "{ty:?}: refused launch modified y"
        );
        assert_eq!(
            invoke(min_x_row_bytes),
            Ok(()),
            "{ty:?}: C entry must accept exact minimum x_row_bytes"
        );
        stream.synchronize().expect("drain");
    }
}
