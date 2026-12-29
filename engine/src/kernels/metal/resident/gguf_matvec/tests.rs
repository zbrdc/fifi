use half::f16;

use super::super::super::{DeviceBuffer, MetalContext, SwigluRowsCall, SwigluRowsShape};
use super::{
    DenseGemvShape, GROUPED_MMA_TILE_M, GgufExpertMatvecCall, GgufExpertSwigluCall,
    GgufGroupedExpertCall, GgufMatvecCall, GgufMoeGroupCall, MatvecDecodeMode, MetalQuantType,
    moe_bounds_u32_len, moe_max_work_tiles,
};
use crate::EngError;
use crate::weights::{GgufType, dequantize};

const ALL_FORMATS: [MetalQuantType; 7] = [
    MetalQuantType::Q80,
    MetalQuantType::Q40,
    MetalQuantType::Q50,
    MetalQuantType::Q4K,
    MetalQuantType::Q5K,
    MetalQuantType::Q6K,
    MetalQuantType::Mxfp4,
];

fn make_blocks(quant: MetalQuantType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let row_bytes = quant.row_bytes(cols).expect("valid cols");
    let mut state = seed;
    let mut next_byte = || -> u8 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 24) as u8
    };
    let mut out = vec![0u8; rows * row_bytes];
    let n_blocks = cols / quant.block_size();
    let blk_bytes = quant.block_bytes();
    for r in 0..rows {
        for b in 0..n_blocks {
            let off = r * row_bytes + b * blk_bytes;
            let blk = &mut out[off..off + blk_bytes];
            for byte in blk.iter_mut() {
                *byte = next_byte();
            }
            // Write finite, moderate f16 scales at each format's exact scale positions.
            let d = f16::from_f32((((r * 13 + b * 7) % 19) as f32 - 9.0) * 0.03125);
            let dmin = f16::from_f32((((r * 11 + b * 5) % 13) as f32 + 1.0) * 0.015625);
            match quant {
                MetalQuantType::Q80 | MetalQuantType::Q40 | MetalQuantType::Q50 => {
                    blk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                }
                MetalQuantType::Q4K | MetalQuantType::Q5K => {
                    blk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    blk[2..4].copy_from_slice(&dmin.to_bits().to_le_bytes());
                }
                MetalQuantType::Q6K => {
                    blk[208..210].copy_from_slice(&d.to_bits().to_le_bytes());
                }
                MetalQuantType::Mxfp4 => {
                    // Moderate UE8M0 exponents (120..=130 -> halved scales 2^-8..2^2).
                    blk[0] = (120 + ((r * 13 + b * 7) % 11)) as u8;
                }
            }
        }
    }
    out
}

fn upload_f32s(ctx: &MetalContext, values: &[f32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.upload(&bytes).expect("upload f32s")
}

fn upload_i32s(ctx: &MetalContext, values: &[i32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.upload(&bytes).expect("upload i32s")
}

fn read_f32s(buf: &DeviceBuffer, count: usize) -> Vec<f32> {
    let raw = buf.read(0, count * 4).expect("read f32s");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn dequant_matrix(quant: MetalQuantType, bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let out = dequantize(quant.gguf(), bytes).expect("dequantize");
    assert_eq!(out.len(), rows * cols);
    out
}

#[test]
fn gguf_matvec_dense_matches_dequant_oracle_for_all_seven_formats() {
    let ctx = MetalContext::new().expect("Metal context");
    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let cols = if quant.block_size() == 32 { 288 } else { 512 };
        let rows = 13usize;
        let m = 3usize;
        let ld_x = cols + 4;
        let ld_y = rows + 5;

        let w_bytes = make_blocks(quant, rows, cols, 1001 + idx as u64 * 97);
        let w_ref = dequant_matrix(quant, &w_bytes, rows, cols);
        let x: Vec<f32> = (0..m * ld_x)
            .map(|i| (((i * 29 + 7) % 31) as f32 - 15.0) * 0.0625)
            .collect();

        let w_buf = ctx.upload(&w_bytes).unwrap();
        let x_buf = upload_f32s(&ctx, &x);
        let y_buf = upload_f32s(&ctx, &vec![-77.0f32; m * ld_y]);
        let y_span = ((m - 1) * ld_y + rows) * 4;

        ctx.gguf_matvec(GgufMatvecCall {
            shape: DenseGemvShape {
                m,
                rows,
                cols,
                ld_x,
                ld_y,
            },
            quant,
            w: w_buf.range(0, w_buf.bytes()).unwrap(),
            x: x_buf.range(0, ((m - 1) * ld_x + cols) * 4).unwrap(),
            y: y_buf.range(0, y_span).unwrap(),
        })
        .expect("gguf_matvec");

        let got = read_f32s(&y_buf, m * ld_y);
        for t in 0..m {
            let xrow = &x[t * ld_x..t * ld_x + cols];
            for r in 0..rows {
                let want: f32 = w_ref[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(xrow)
                    .map(|(a, b)| a * b)
                    .sum();
                let actual = got[t * ld_y + r];
                let diff = (actual - want).abs();
                assert!(
                    diff <= 1e-4 * want.abs().max(1.0),
                    "{quant:?} t={t} r={r}: got={actual} want={want} diff={diff}"
                );
            }
            for pad in rows..ld_y {
                assert_eq!(got[t * ld_y + pad], -77.0);
            }
        }
    }
}

#[test]
fn gguf_matvec_expert_matches_oracle_and_guards_ids_and_nonfinite_scales() {
    let ctx = MetalContext::new().expect("Metal context");
    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let k = if quant.block_size() == 32 { 160 } else { 256 };
        let rows = 9usize;
        let n_expert = 4usize;
        let y_slot_stride = 14usize;
        let w_bytes = make_blocks(quant, n_expert * rows, k, 2003 + idx as u64 * 131);
        let w_ref = dequant_matrix(quant, &w_bytes, n_expert * rows, k);

        for x_per_slot in [false, true] {
            let ids = [3i32, -1, 1];
            let n_used = ids.len();
            let x_rows = if x_per_slot { n_used } else { 1 };
            let x: Vec<f32> = (0..x_rows * k)
                .map(|i| (((i * 23 + 11) % 27) as f32 - 13.0) * 0.0625)
                .collect();

            let w_buf = ctx.upload(&w_bytes).unwrap();
            let ids_buf = upload_i32s(&ctx, &ids);
            let x_buf = upload_f32s(&ctx, &x);
            let y_buf = upload_f32s(&ctx, &vec![-55.0f32; n_used * y_slot_stride]);
            let y_span = ((n_used - 1) * y_slot_stride + rows) * 4;

            ctx.gguf_matvec_expert(GgufExpertMatvecCall {
                quant,
                w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                ids: ids_buf.range(0, ids_buf.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                x_per_slot,
                y: y_buf.range(0, y_span).unwrap(),
                y_slot_stride,
                k,
                rows,
                n_expert,
                n_used,
            })
            .expect("gguf_matvec_expert");

            let got = read_f32s(&y_buf, n_used * y_slot_stride);
            for (slot, &id) in ids.iter().enumerate() {
                if id < 0 || (id as usize) >= n_expert {
                    for r in 0..rows {
                        assert_eq!(got[slot * y_slot_stride + r].to_bits(), 0x7fc0_0000);
                    }
                } else {
                    let e = id as usize;
                    let xrow = if x_per_slot {
                        &x[slot * k..(slot + 1) * k]
                    } else {
                        &x[..k]
                    };
                    for r in 0..rows {
                        let wrow = &w_ref[(e * rows + r) * k..(e * rows + r + 1) * k];
                        let want: f32 = wrow.iter().zip(xrow).map(|(a, b)| a * b).sum();
                        let actual = got[slot * y_slot_stride + r];
                        let diff = (actual - want).abs();
                        assert!(
                            diff <= 1e-4 * want.abs().max(1.0),
                            "{quant:?} x_per_slot={x_per_slot} slot={slot} r={r}: got={actual} want={want} diff={diff}"
                        );
                    }
                }
                for pad in rows..y_slot_stride {
                    assert_eq!(got[slot * y_slot_stride + pad], -55.0);
                }
            }
        }
    }

    // Non-finite scale in Q4_K block must refuse on drain.
    let mut poisoned = make_blocks(MetalQuantType::Q4K, 4, 256, 999);
    poisoned[0..2].copy_from_slice(&0x7e00u16.to_le_bytes()); // f16 NaN
    let w_buf = ctx.upload(&poisoned).unwrap();
    let x_buf = upload_f32s(&ctx, &[1.0f32; 256]);
    let y_buf = upload_f32s(&ctx, &[0.0f32; 4]);
    let err = ctx
        .gguf_matvec(GgufMatvecCall {
            shape: DenseGemvShape::packed(1, 4, 256),
            quant: MetalQuantType::Q4K,
            w: w_buf.range(0, w_buf.bytes()).unwrap(),
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            y: y_buf.range(0, y_buf.bytes()).unwrap(),
        })
        .expect_err("nonfinite Q4_K scale must fail drain");
    assert!(matches!(err, EngError::BadRequest(_)), "got {err:?}");
}

#[test]
fn gguf_gemm_tiled_matches_single_row_matvec_bit_for_bit_for_all_seven_formats() {
    let ctx = MetalContext::new().expect("Metal context");
    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let cols = if quant.block_size() == 32 { 288 } else { 512 };
        let rows = 13usize;
        let w_bytes = make_blocks(quant, rows, cols, 7777 + idx as u64 * 131);
        let w_buf = ctx.upload(&w_bytes).unwrap();

        for m in [2usize, 3, 4, 7, 19] {
            let ld_x = cols + 4;
            let ld_y = rows + 3;
            let x: Vec<f32> = (0..m * ld_x)
                .map(|i| (((i * 37 + 13) % 41) as f32 - 20.0) * 0.05)
                .collect();
            let x_buf = upload_f32s(&ctx, &x);
            let y_tiled = upload_f32s(&ctx, &vec![-99.0f32; m * ld_y]);
            let y_span = ((m - 1) * ld_y + rows) * 4;

            let mut tiled_frame = ctx.frame();
            tiled_frame
                .gguf_matvec_mode_with_mma(
                    GgufMatvecCall {
                        shape: DenseGemvShape {
                            m,
                            rows,
                            cols,
                            ld_x,
                            ld_y,
                        },
                        quant,
                        w: w_buf.range(0, w_buf.bytes()).unwrap(),
                        x: x_buf.range(0, ((m - 1) * ld_x + cols) * 4).unwrap(),
                        y: y_tiled.range(0, y_span).unwrap(),
                    },
                    MatvecDecodeMode::Vec1,
                    false,
                )
                .expect("tiled gguf_matvec");
            tiled_frame.drain().expect("drain tiled gguf_matvec");

            let got_tiled = read_f32s(&y_tiled, m * ld_y);
            let y_single = upload_f32s(&ctx, &vec![0.0f32; rows]);
            for t in 0..m {
                let ref_mode = if m <= 4 || quant.block_size() == 32 {
                    MatvecDecodeMode::Vec1
                } else {
                    MatvecDecodeMode::Scalar
                };
                let mut ref_frame = ctx.frame();
                ref_frame
                    .gguf_matvec_mode(
                        GgufMatvecCall {
                            shape: DenseGemvShape::packed(1, rows, cols),
                            quant,
                            w: w_buf.range(0, w_buf.bytes()).unwrap(),
                            x: x_buf.range(t * ld_x * 4, cols * 4).unwrap(),
                            y: y_single.range(0, rows * 4).unwrap(),
                        },
                        ref_mode,
                    )
                    .expect("single-row gguf_matvec");
                ref_frame.drain().expect("drain single-row gguf_matvec");
                let want = read_f32s(&y_single, rows);
                for r in 0..rows {
                    let g = got_tiled[t * ld_y + r];
                    let w = want[r];
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "{quant:?} m={m} t={t} r={r}: tiled={g} ({:#x}) vs single={w} ({:#x})",
                        g.to_bits(),
                        w.to_bits()
                    );
                }
                for pad in rows..ld_y {
                    assert_eq!(got_tiled[t * ld_y + pad], -99.0);
                }
            }
        }
    }

    // Non-finite scale in tiled m=16 path must also fail drain cleanly.
    let mut poisoned = make_blocks(MetalQuantType::Q4K, 9, 256, 4242);
    poisoned[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
    let w_buf = ctx.upload(&poisoned).unwrap();
    let x_buf = upload_f32s(&ctx, &vec![1.0f32; 16 * 256]);
    let y_buf = upload_f32s(&ctx, &vec![0.0f32; 16 * 9]);
    let err = ctx
        .gguf_matvec(GgufMatvecCall {
            shape: DenseGemvShape::packed(16, 9, 256),
            quant: MetalQuantType::Q4K,
            w: w_buf.range(0, w_buf.bytes()).unwrap(),
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            y: y_buf.range(0, y_buf.bytes()).unwrap(),
        })
        .expect_err("nonfinite Q4_K scale in tiled gemm16 must fail drain");
    assert!(matches!(err, EngError::BadRequest(_)), "got {err:?}");
}

#[test]
fn gguf_matvec_small_m_nonfinite_tail_rows_and_scalar_rollback() {
    let ctx = MetalContext::new().expect("Metal context");
    // (a) Non-finite scale refusal for m in {2, 3, 4} under Vec1 leaves the poisoned row unwritten.
    for (byte_off, label) in [(0usize, "d"), (2usize, "dmin")] {
        let mut poisoned = make_blocks(MetalQuantType::Q4K, 9, 256, 5151 + byte_off as u64);
        poisoned[byte_off..byte_off + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
        let w_bad = ctx.upload(&poisoned).unwrap();
        for m in [2usize, 3, 4] {
            let x_buf = upload_f32s(&ctx, &vec![1.0f32; m * 256]);
            let y_buf = upload_f32s(&ctx, &vec![-123.5f32; m * 9]);
            let mut frame = ctx.frame();
            frame
                .gguf_matvec_mode(
                    GgufMatvecCall {
                        shape: DenseGemvShape::packed(m, 9, 256),
                        quant: MetalQuantType::Q4K,
                        w: w_bad.range(0, w_bad.bytes()).unwrap(),
                        x: x_buf.range(0, x_buf.bytes()).unwrap(),
                        y: y_buf.range(0, y_buf.bytes()).unwrap(),
                    },
                    MatvecDecodeMode::Vec1,
                )
                .expect("encode poisoned small-m");
            let err = frame
                .drain()
                .expect_err("nonfinite Q4_K scale in small-m must fail drain");
            assert!(
                matches!(err, EngError::BadRequest(_)),
                "{label} m={m} got {err:?}"
            );
            let got = read_f32s(&y_buf, m * 9);
            for t in 0..m {
                assert_eq!(
                    got[t * 9],
                    -123.5f32,
                    "{label} m={m} t={t} bad row was modified"
                );
            }
        }
    }

    // (b) Tail rows (1, 7, 9) with padded ld_x/ld_y preserve padding sentinels and match Vec1.
    let cols = 512usize;
    for rows in [1usize, 7, 9] {
        let w_bytes = make_blocks(MetalQuantType::Q4K, rows, cols, 6161 + rows as u64);
        let w_buf = ctx.upload(&w_bytes).unwrap();
        let ld_x = cols + 8;
        let ld_y = rows + 5;
        for m in [2usize, 3, 4] {
            let x: Vec<f32> = (0..m * ld_x)
                .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.0625)
                .collect();
            let x_buf = upload_f32s(&ctx, &x);
            let y_buf = upload_f32s(&ctx, &vec![-88.0f32; m * ld_y]);
            let y_span = ((m - 1) * ld_y + rows) * 4;
            let mut frame = ctx.frame();
            frame
                .gguf_matvec_mode(
                    GgufMatvecCall {
                        shape: DenseGemvShape {
                            m,
                            rows,
                            cols,
                            ld_x,
                            ld_y,
                        },
                        quant: MetalQuantType::Q4K,
                        w: w_buf.range(0, w_buf.bytes()).unwrap(),
                        x: x_buf.range(0, ((m - 1) * ld_x + cols) * 4).unwrap(),
                        y: y_buf.range(0, y_span).unwrap(),
                    },
                    MatvecDecodeMode::Vec1,
                )
                .expect("small-m tail rows");
            frame.drain().expect("drain small-m tail rows");
            let got = read_f32s(&y_buf, m * ld_y);
            let y_ref = upload_f32s(&ctx, &vec![0.0f32; rows]);
            for t in 0..m {
                let mut ref_frame = ctx.frame();
                ref_frame
                    .gguf_matvec_mode(
                        GgufMatvecCall {
                            shape: DenseGemvShape::packed(1, rows, cols),
                            quant: MetalQuantType::Q4K,
                            w: w_buf.range(0, w_buf.bytes()).unwrap(),
                            x: x_buf.range(t * ld_x * 4, cols * 4).unwrap(),
                            y: y_ref.range(0, rows * 4).unwrap(),
                        },
                        MatvecDecodeMode::Vec1,
                    )
                    .expect("ref Vec1");
                ref_frame.drain().expect("drain ref Vec1");
                let want = read_f32s(&y_ref, rows);
                for r in 0..rows {
                    assert_eq!(
                        got[t * ld_y + r].to_bits(),
                        want[r].to_bits(),
                        "tail Q4K rows={rows} m={m} t={t} r={r}"
                    );
                }
                for pad in rows..ld_y {
                    assert_eq!(got[t * ld_y + pad], -88.0f32);
                }
            }
        }
    }

    // (b2) Multi-iteration b += 2u loop (cols=1024, n_blocks=4) for Q4K and Q6K at m in {2, 3, 4}.
    for (idx, quant) in [MetalQuantType::Q4K, MetalQuantType::Q6K]
        .into_iter()
        .enumerate()
    {
        let cols = 1024usize;
        let rows = 9usize;
        let w_bytes = make_blocks(quant, rows, cols, 6501 + idx as u64 * 23);
        let w_buf = ctx.upload(&w_bytes).unwrap();
        for m in [2usize, 3, 4] {
            let x: Vec<f32> = (0..m * cols)
                .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let x_buf = upload_f32s(&ctx, &x);
            let y_buf = upload_f32s(&ctx, &vec![-44.0f32; m * rows]);
            let mut frame = ctx.frame();
            frame
                .gguf_matvec_mode(
                    GgufMatvecCall {
                        shape: DenseGemvShape::packed(m, rows, cols),
                        quant,
                        w: w_buf.range(0, w_buf.bytes()).unwrap(),
                        x: x_buf.range(0, x_buf.bytes()).unwrap(),
                        y: y_buf.range(0, y_buf.bytes()).unwrap(),
                    },
                    MatvecDecodeMode::Vec1,
                )
                .expect("small-m multi-iter");
            frame.drain().expect("drain small-m multi-iter");
            let got = read_f32s(&y_buf, m * rows);
            let y_ref = upload_f32s(&ctx, &vec![0.0f32; rows]);
            for t in 0..m {
                let mut ref_frame = ctx.frame();
                ref_frame
                    .gguf_matvec_mode(
                        GgufMatvecCall {
                            shape: DenseGemvShape::packed(1, rows, cols),
                            quant,
                            w: w_buf.range(0, w_buf.bytes()).unwrap(),
                            x: x_buf.range(t * cols * 4, cols * 4).unwrap(),
                            y: y_ref.range(0, rows * 4).unwrap(),
                        },
                        MatvecDecodeMode::Vec1,
                    )
                    .expect("ref multi-iter Vec1");
                ref_frame.drain().expect("drain ref multi-iter Vec1");
                let want = read_f32s(&y_ref, rows);
                for r in 0..rows {
                    assert_eq!(
                        got[t * rows + r].to_bits(),
                        want[r].to_bits(),
                        "multi-iter {quant:?} m={m} t={t} r={r}"
                    );
                }
            }
        }
    }

    // (c) Scalar rollback for m in {2, 3, 4}: Q4K matches Scalar m=1 bit-for-bit, and Q80
    // (DotQ80::accum_tile) matches Vec1 m=1 bit-for-bit.
    for (idx, quant) in [MetalQuantType::Q4K, MetalQuantType::Q80]
        .into_iter()
        .enumerate()
    {
        let cols = if quant.block_size() == 32 { 288 } else { 512 };
        let rows = 11usize;
        let ref_mode = if quant.block_size() == 32 {
            MatvecDecodeMode::Vec1
        } else {
            MatvecDecodeMode::Scalar
        };
        let w_bytes = make_blocks(quant, rows, cols, 7171 + idx as u64 * 41);
        let w_buf = ctx.upload(&w_bytes).unwrap();
        for m in [2usize, 3, 4] {
            let x: Vec<f32> = (0..m * cols)
                .map(|i| (((i * 23 + 9) % 31) as f32 - 15.0) * 0.05)
                .collect();
            let x_buf = upload_f32s(&ctx, &x);
            let y_buf = upload_f32s(&ctx, &vec![-66.0f32; m * rows]);
            let mut frame = ctx.frame();
            frame
                .gguf_matvec_mode(
                    GgufMatvecCall {
                        shape: DenseGemvShape::packed(m, rows, cols),
                        quant,
                        w: w_buf.range(0, w_buf.bytes()).unwrap(),
                        x: x_buf.range(0, x_buf.bytes()).unwrap(),
                        y: y_buf.range(0, y_buf.bytes()).unwrap(),
                    },
                    MatvecDecodeMode::Scalar,
                )
                .expect("scalar rollback small-m");
            frame.drain().expect("drain scalar rollback small-m");
            let got = read_f32s(&y_buf, m * rows);
            let y_ref = upload_f32s(&ctx, &vec![0.0f32; rows]);
            for t in 0..m {
                let mut ref_frame = ctx.frame();
                ref_frame
                    .gguf_matvec_mode(
                        GgufMatvecCall {
                            shape: DenseGemvShape::packed(1, rows, cols),
                            quant,
                            w: w_buf.range(0, w_buf.bytes()).unwrap(),
                            x: x_buf.range(t * cols * 4, cols * 4).unwrap(),
                            y: y_ref.range(0, rows * 4).unwrap(),
                        },
                        ref_mode,
                    )
                    .expect("ref rollback m=1");
                ref_frame.drain().expect("drain ref rollback m=1");
                let want = read_f32s(&y_ref, rows);
                for r in 0..rows {
                    assert_eq!(
                        got[t * rows + r].to_bits(),
                        want[r].to_bits(),
                        "scalar rollback {quant:?} m={m} t={t} r={r}"
                    );
                }
            }
        }
    }
}

#[test]
fn gguf_grouped_expert_gemm_matches_per_token_matvec_bit_for_bit_for_all_seven_formats() {
    let ctx = MetalContext::new().expect("Metal context");
    let n_tokens = 12usize;
    let top_k = 3usize;
    let n_expert = 7usize;
    let slots = n_tokens * top_k;
    // Skewed routing: expert 0 gets >8 slots (exercises multi-tile BM=8 loop), expert 6 gets 0 slots.
    let mut ids = Vec::with_capacity(slots);
    for t in 0..n_tokens {
        ids.push(0i32);
        ids.push(((t % 4) + 1) as i32);
        ids.push(((t * 3 + 2) % 6) as i32);
    }
    let ids_buf = upload_i32s(&ctx, &ids);
    let bounds_bytes = moe_bounds_u32_len(n_expert, slots).unwrap() * 4;
    let bounds_buf = ctx.allocate(bounds_bytes).unwrap();
    let src_buf = ctx.allocate(slots * 4).unwrap();
    let dst_buf = ctx.allocate(slots * 4).unwrap();

    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let k = if quant.block_size() == 32 { 288 } else { 512 };
        let rows = 11usize;
        let w_bytes = make_blocks(quant, n_expert * rows, k, 9001 + idx as u64 * 53);
        let w_buf = ctx.upload(&w_bytes).unwrap();

        for (x_per_slot, y_slot_stride, y_col_off) in [(false, 2 * rows, rows), (true, rows + 3, 0)]
        {
            let x_rows = if x_per_slot { slots } else { n_tokens };
            let x: Vec<f32> = (0..x_rows * k)
                .map(|i| (((i * 23 + 5) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let x_buf = upload_f32s(&ctx, &x);
            let y_grouped = upload_f32s(&ctx, &vec![-44.0f32; slots * y_slot_stride]);
            let y_ref = upload_f32s(&ctx, &vec![-44.0f32; slots * y_slot_stride]);

            let mut frame = ctx.frame();
            frame
                .gguf_moe_group_ids(GgufMoeGroupCall {
                    ids: ids_buf.range(0, slots * 4).unwrap(),
                    expert_bounds: bounds_buf.range(0, bounds_bytes).unwrap(),
                    ids_src: src_buf.range(0, slots * 4).unwrap(),
                    ids_dst: dst_buf.range(0, slots * 4).unwrap(),
                    n_tokens,
                    top_k,
                    n_expert,
                })
                .expect("group ids");
            frame
                .gguf_matvec_expert_grouped_with_mma(
                    GgufGroupedExpertCall {
                        quant,
                        w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                        expert_bounds: bounds_buf.range(0, bounds_bytes).unwrap(),
                        ids_src: src_buf.range(0, slots * 4).unwrap(),
                        ids_dst: dst_buf.range(0, slots * 4).unwrap(),
                        x: x_buf.range(0, x_buf.bytes()).unwrap(),
                        x_per_slot,
                        y: y_grouped.range(0, y_grouped.bytes()).unwrap(),
                        y_slot_stride,
                        y_col_off,
                        k,
                        rows,
                        n_expert,
                        n_tokens,
                        top_k,
                    },
                    false,
                )
                .expect("grouped expert gemm");
            frame.drain().expect("drain grouped expert");

            // Reference: per-token gguf_matvec_expert.
            for t in 0..n_tokens {
                let x_off = if x_per_slot {
                    t * top_k * k * 4
                } else {
                    t * k * 4
                };
                let x_bytes = if x_per_slot { top_k * k * 4 } else { k * 4 };
                let y_off = (t * top_k * y_slot_stride + y_col_off) * 4;
                let y_bytes = ((top_k - 1) * y_slot_stride + rows) * 4;
                let ref_mode = if quant.block_size() == 32 {
                    MatvecDecodeMode::Vec1
                } else {
                    MatvecDecodeMode::Scalar
                };
                let mut ref_frame = ctx.frame();
                ref_frame
                    .gguf_matvec_expert_mode(
                        GgufExpertMatvecCall {
                            quant,
                            w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                            ids: ids_buf.range(t * top_k * 4, top_k * 4).unwrap(),
                            x: x_buf.range(x_off, x_bytes).unwrap(),
                            x_per_slot,
                            y: y_ref.range(y_off, y_bytes).unwrap(),
                            y_slot_stride,
                            k,
                            rows,
                            n_expert,
                            n_used: top_k,
                        },
                        ref_mode,
                    )
                    .expect("ref per-token expert");
                ref_frame.drain().expect("drain ref per-token expert");
            }

            let got = read_f32s(&y_grouped, slots * y_slot_stride);
            let want = read_f32s(&y_ref, slots * y_slot_stride);
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{quant:?} x_per_slot={x_per_slot} idx={i}: grouped={g} ({:#x}) vs ref={w} ({:#x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }
        }
    }
}

#[test]
fn all_seven_formats_vectorized_vec1_vec2_vec4_match_scalar_dense_and_expert() {
    let ctx = MetalContext::new().expect("Metal context");
    let modes = [
        MatvecDecodeMode::Vec1,
        MatvecDecodeMode::Vec2,
        MatvecDecodeMode::Vec4,
    ];

    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let bit_exact_vs_scalar = matches!(quant, MetalQuantType::Q5K);
        // Exercise tail rows (not multiples of 4 or 8) and non-multiple-of-4 block counts.
        let cols_cases: &[usize] = if quant.block_size() == 32 {
            &[32, 96, 288]
        } else {
            &[256, 768]
        };
        for &cols in cols_cases {
            for &rows in &[1usize, 3, 5, 13, 37] {
                let w_bytes =
                    make_blocks(quant, rows, cols, 7001 + (idx as u64) * 31 + rows as u64);
                let x: Vec<f32> = (0..cols)
                    .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.04)
                    .collect();
                let w_buf = ctx.upload(&w_bytes).unwrap();
                let x_buf = upload_f32s(&ctx, &x);
                let y_ref = upload_f32s(&ctx, &vec![-77.0f32; rows]);
                let mut f_ref = ctx.frame();
                f_ref
                    .gguf_matvec_mode(
                        GgufMatvecCall {
                            shape: DenseGemvShape::packed(1, rows, cols),
                            quant,
                            w: w_buf.range(0, w_buf.bytes()).unwrap(),
                            x: x_buf.range(0, x_buf.bytes()).unwrap(),
                            y: y_ref.range(0, y_ref.bytes()).unwrap(),
                        },
                        MatvecDecodeMode::Scalar,
                    )
                    .expect("scalar dense");
                f_ref.drain().expect("drain scalar dense");
                let want = read_f32s(&y_ref, rows);

                let mut prev_vec: Option<Vec<f32>> = None;
                for &mode in &modes {
                    let y_buf = upload_f32s(&ctx, &vec![-77.0f32; rows]);
                    let mut frame = ctx.frame();
                    frame
                        .gguf_matvec_mode(
                            GgufMatvecCall {
                                shape: DenseGemvShape::packed(1, rows, cols),
                                quant,
                                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                                y: y_buf.range(0, y_buf.bytes()).unwrap(),
                            },
                            mode,
                        )
                        .expect("vec dense");
                    frame.drain().expect("drain vec dense");
                    let got = read_f32s(&y_buf, rows);
                    for (r, (&g, &w)) in got.iter().zip(&want).enumerate() {
                        if bit_exact_vs_scalar {
                            assert_eq!(
                                g.to_bits(),
                                w.to_bits(),
                                "dense {quant:?} {mode:?} rows={rows} cols={cols} r={r}: got={g} vs scalar={w}"
                            );
                        } else {
                            let tol = 1e-4_f32.max(w.abs() * 5e-5);
                            assert!(
                                (g - w).abs() <= tol,
                                "dense {quant:?} {mode:?} rows={rows} cols={cols} r={r}: got={g} vs scalar={w} (diff={})",
                                (g - w).abs()
                            );
                        }
                    }
                    if let Some(ref p) = prev_vec {
                        for (r, (&g, &pv)) in got.iter().zip(p).enumerate() {
                            assert_eq!(
                                g.to_bits(),
                                pv.to_bits(),
                                "dense {quant:?} {mode:?} rows={rows} cols={cols} r={r} diverged from vec1"
                            );
                        }
                    } else {
                        prev_vec = Some(got);
                    }
                }
            }
        }

        // Routed expert parity (including an out-of-range expert id slot -> quiet NaN).
        let n_expert = 5usize;
        let n_used = 4usize;
        let rows = 13usize;
        let k = if quant.block_size() == 32 { 160 } else { 512 };
        let y_stride = rows + 2;
        let w_bytes = make_blocks(quant, n_expert * rows, k, 8111 + (idx as u64) * 17);
        let w_buf = ctx.upload(&w_bytes).unwrap();
        let ids_buf = upload_i32s(&ctx, &[3, 0, 99, 4]);
        let x: Vec<f32> = (0..n_used * k)
            .map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let x_buf = upload_f32s(&ctx, &x);
        let y_ref = upload_f32s(&ctx, &vec![-55.0f32; n_used * y_stride]);
        let mut f_ref = ctx.frame();
        f_ref
            .gguf_matvec_expert_mode(
                GgufExpertMatvecCall {
                    quant,
                    w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                    ids: ids_buf.range(0, n_used * 4).unwrap(),
                    x: x_buf.range(0, x_buf.bytes()).unwrap(),
                    x_per_slot: true,
                    y: y_ref.range(0, y_ref.bytes()).unwrap(),
                    y_slot_stride: y_stride,
                    k,
                    rows,
                    n_expert,
                    n_used,
                },
                MatvecDecodeMode::Scalar,
            )
            .expect("scalar expert");
        f_ref.drain().expect("drain scalar expert");
        let want = read_f32s(&y_ref, n_used * y_stride);

        for &mode in &modes {
            let y_buf = upload_f32s(&ctx, &vec![-55.0f32; n_used * y_stride]);
            let mut frame = ctx.frame();
            frame
                .gguf_matvec_expert_mode(
                    GgufExpertMatvecCall {
                        quant,
                        w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                        ids: ids_buf.range(0, n_used * 4).unwrap(),
                        x: x_buf.range(0, x_buf.bytes()).unwrap(),
                        x_per_slot: true,
                        y: y_buf.range(0, y_buf.bytes()).unwrap(),
                        y_slot_stride: y_stride,
                        k,
                        rows,
                        n_expert,
                        n_used,
                    },
                    mode,
                )
                .expect("vec expert");
            frame.drain().expect("drain vec expert");
            let got = read_f32s(&y_buf, n_used * y_stride);
            for slot in 0..n_used {
                for r in 0..rows {
                    let g = got[slot * y_stride + r];
                    let w = want[slot * y_stride + r];
                    if slot == 2 {
                        assert_eq!(
                            g.to_bits(),
                            0x7fc0_0000,
                            "{quant:?} {mode:?} bad id must write qNaN"
                        );
                    } else if bit_exact_vs_scalar {
                        assert_eq!(
                            g.to_bits(),
                            w.to_bits(),
                            "expert {quant:?} {mode:?} slot={slot} r={r}: got={g} vs scalar={w}"
                        );
                    } else {
                        let tol = 1e-4_f32.max(w.abs() * 5e-5);
                        assert!(
                            (g - w).abs() <= tol,
                            "expert {quant:?} {mode:?} slot={slot} r={r}: got={g} vs scalar={w}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "prints M4 Max GPU bandwidth A/B across scalar / vec1 / vec2 / vec4 decode modes"]
fn gguf_matvec_decode_ab_bandwidth() {
    let ctx = MetalContext::new().expect("Metal context");
    let modes = [
        ("scalar", MatvecDecodeMode::Scalar),
        ("vec1", MatvecDecodeMode::Vec1),
        ("vec2", MatvecDecodeMode::Vec2),
        ("vec4", MatvecDecodeMode::Vec4),
    ];
    let cases = [
        (
            "q36_dense_2048x2048_q4k",
            MetalQuantType::Q4K,
            2048usize,
            2048usize,
        ),
        (
            "q36_lmhead_248320x2048_q6k",
            MetalQuantType::Q6K,
            248320usize,
            2048usize,
        ),
        (
            "mellum_dense_2304x2304_q80",
            MetalQuantType::Q80,
            2304usize,
            2304usize,
        ),
        (
            "mellum_lmhead_98304x2304_q80",
            MetalQuantType::Q80,
            98304usize,
            2304usize,
        ),
    ];
    let iters = 32usize;
    // Spin the GPU briefly so M4 Max DVFS ramps out of idle P-state before case 0.
    {
        let spin_w = ctx
            .upload(&make_blocks(MetalQuantType::Q80, 16384, 2048, 777))
            .unwrap();
        let spin_x = upload_f32s(&ctx, &vec![0.05f32; 2048]);
        let spin_y = upload_f32s(&ctx, &vec![0.0f32; 16384]);
        let mut spin = ctx.frame();
        for _ in 0..32 {
            spin.gguf_matvec_mode(
                GgufMatvecCall {
                    shape: DenseGemvShape::packed(1, 16384, 2048),
                    quant: MetalQuantType::Q80,
                    w: spin_w.range(0, spin_w.bytes()).unwrap(),
                    x: spin_x.range(0, spin_x.bytes()).unwrap(),
                    y: spin_y.range(0, spin_y.bytes()).unwrap(),
                },
                MatvecDecodeMode::Vec1,
            )
            .unwrap();
        }
        spin.drain().unwrap();
    }
    for (label, quant, rows, cols) in cases {
        let w_bytes = make_blocks(quant, rows, cols, 12345);
        let bytes_moved = w_bytes.len() as f64;
        let w_buf = ctx.upload(&w_bytes).unwrap();
        let x_buf = upload_f32s(&ctx, &vec![0.05f32; cols]);
        let y_buf = upload_f32s(&ctx, &vec![0.0f32; rows]);
        for (mname, mode) in modes {
            // Warmup
            let mut warm = ctx.frame();
            warm.gguf_matvec_mode(
                GgufMatvecCall {
                    shape: DenseGemvShape::packed(1, rows, cols),
                    quant,
                    w: w_buf.range(0, w_buf.bytes()).unwrap(),
                    x: x_buf.range(0, x_buf.bytes()).unwrap(),
                    y: y_buf.range(0, y_buf.bytes()).unwrap(),
                },
                mode,
            )
            .unwrap();
            warm.drain().unwrap();

            let mut frame = ctx.frame();
            for _ in 0..iters {
                frame
                    .gguf_matvec_mode(
                        GgufMatvecCall {
                            shape: DenseGemvShape::packed(1, rows, cols),
                            quant,
                            w: w_buf.range(0, w_buf.bytes()).unwrap(),
                            x: x_buf.range(0, x_buf.bytes()).unwrap(),
                            y: y_buf.range(0, y_buf.bytes()).unwrap(),
                        },
                        mode,
                    )
                    .unwrap();
            }
            let gpu_ns = frame.drain().unwrap();
            let us = (gpu_ns as f64 / iters as f64) / 1e3;
            let gbps = (bytes_moved / (us * 1e-6)) / 1e9;
            println!("MATVEC_AB case={label} mode={mname:6} gpu_us={us:8.1} eff_gbps={gbps:6.1}");
        }
    }
}

#[test]
#[ignore = "prints M4 Max GPU bandwidth A/B for m=1..=4 dot_vec_m vs gguf_gemm4"]
fn gguf_matvec_small_m_ab_bandwidth() {
    let ctx = MetalContext::new().expect("Metal context");
    let cases = [
        (
            "muse_ffn_up_19968x6656_q4k",
            MetalQuantType::Q4K,
            19968usize,
            6656usize,
        ),
        (
            "muse_ffn_down_6656x19968_q4k",
            MetalQuantType::Q4K,
            6656usize,
            19968usize,
        ),
        (
            "muse_lmhead_202048x6656_q4k",
            MetalQuantType::Q4K,
            202048usize,
            6656usize,
        ),
        (
            "q36_dense_8192x2048_q80",
            MetalQuantType::Q80,
            8192usize,
            2048usize,
        ),
        (
            "q36_lmhead_248320x2048_q6k",
            MetalQuantType::Q6K,
            248320usize,
            2048usize,
        ),
        (
            "mellum_lmhead_98304x2304_q80",
            MetalQuantType::Q80,
            98304usize,
            2304usize,
        ),
    ];
    let iters = 16usize;
    {
        let spin_w = ctx
            .upload(&make_blocks(MetalQuantType::Q80, 16384, 2048, 777))
            .unwrap();
        let spin_x = upload_f32s(&ctx, &vec![0.05f32; 2048]);
        let spin_y = upload_f32s(&ctx, &vec![0.0f32; 16384]);
        let mut spin = ctx.frame();
        for _ in 0..32 {
            spin.gguf_matvec_mode(
                GgufMatvecCall {
                    shape: DenseGemvShape::packed(1, 16384, 2048),
                    quant: MetalQuantType::Q80,
                    w: spin_w.range(0, spin_w.bytes()).unwrap(),
                    x: spin_x.range(0, spin_x.bytes()).unwrap(),
                    y: spin_y.range(0, spin_y.bytes()).unwrap(),
                },
                MatvecDecodeMode::Vec1,
            )
            .unwrap();
        }
        spin.drain().unwrap();
    }
    for (label, quant, rows, cols) in cases {
        let w_bytes = make_blocks(quant, rows, cols, 54321);
        let bytes_moved = w_bytes.len() as f64;
        let w_buf = ctx.upload(&w_bytes).unwrap();
        let x_buf = upload_f32s(&ctx, &vec![0.05f32; 4 * cols]);
        let y_buf = upload_f32s(&ctx, &vec![0.0f32; 4 * rows]);
        let configs: &[(usize, &str, MatvecDecodeMode)] = &[
            (1, "vec1", MatvecDecodeMode::Vec1),
            (2, "vec1", MatvecDecodeMode::Vec1),
            (3, "vec1", MatvecDecodeMode::Vec1),
            (4, "vec1", MatvecDecodeMode::Vec1),
            (2, "scalar", MatvecDecodeMode::Scalar),
            (3, "scalar", MatvecDecodeMode::Scalar),
            (4, "scalar", MatvecDecodeMode::Scalar),
        ];
        for &(m, mname, mode) in configs {
            let mut warm = ctx.frame();
            warm.gguf_matvec_mode(
                GgufMatvecCall {
                    shape: DenseGemvShape::packed(m, rows, cols),
                    quant,
                    w: w_buf.range(0, w_buf.bytes()).unwrap(),
                    x: x_buf.range(0, m * cols * 4).unwrap(),
                    y: y_buf.range(0, m * rows * 4).unwrap(),
                },
                mode,
            )
            .unwrap();
            warm.drain().unwrap();

            let mut frame = ctx.frame();
            for _ in 0..iters {
                frame
                    .gguf_matvec_mode(
                        GgufMatvecCall {
                            shape: DenseGemvShape::packed(m, rows, cols),
                            quant,
                            w: w_buf.range(0, w_buf.bytes()).unwrap(),
                            x: x_buf.range(0, m * cols * 4).unwrap(),
                            y: y_buf.range(0, m * rows * 4).unwrap(),
                        },
                        mode,
                    )
                    .unwrap();
            }
            let gpu_ns = frame.drain().unwrap();
            let us = (gpu_ns as f64 / iters as f64) / 1e3;
            let gbps = (bytes_moved / (us * 1e-6)) / 1e9;
            println!(
                "SMALL_M_AB case={label} m={m} mode={mname:6} gpu_us={us:8.1} eff_gbps={gbps:6.1}"
            );
        }
    }
}

#[test]
fn all_seven_formats_fused_expert_swiglu_matches_separate_gate_up_swiglu() {
    let ctx = MetalContext::new().expect("Metal context");
    let n_expert = 5usize;
    let n_used = 4usize;
    // 12 is a multiple of 4 (required by swiglu_rows) and not a multiple of 8 (exercises tail).
    let rows = 12usize;
    let ids_buf = upload_i32s(&ctx, &[2, 0, 99, 4]);

    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let k = if quant.block_size() == 32 { 160 } else { 512 };
        let w_gate = ctx
            .upload(&make_blocks(
                quant,
                n_expert * rows,
                k,
                3101 + idx as u64 * 29,
            ))
            .unwrap();
        let w_up = ctx
            .upload(&make_blocks(
                quant,
                n_expert * rows,
                k,
                6203 + idx as u64 * 37,
            ))
            .unwrap();
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 17 + 11) % 31) as f32 - 15.0) * 0.04)
            .collect();
        let x_buf = upload_f32s(&ctx, &x);

        // Reference: separate gate + up (Vec2, matching NR=2 dot_vec) + swiglu_rows.
        let gu_stride = 2 * rows;
        let gu_buf = upload_f32s(&ctx, &vec![0.0f32; n_used * gu_stride]);
        let act_ref = upload_f32s(&ctx, &vec![-33.0f32; n_used * rows]);
        let mut f_ref = ctx.frame();
        let gu_span = ((n_used - 1) * gu_stride + rows) * 4;
        f_ref
            .gguf_matvec_expert_mode(
                GgufExpertMatvecCall {
                    quant,
                    w_stack: w_gate.range(0, w_gate.bytes()).unwrap(),
                    ids: ids_buf.range(0, n_used * 4).unwrap(),
                    x: x_buf.range(0, x_buf.bytes()).unwrap(),
                    x_per_slot: false,
                    y: gu_buf.range(0, gu_span).unwrap(),
                    y_slot_stride: gu_stride,
                    k,
                    rows,
                    n_expert,
                    n_used,
                },
                MatvecDecodeMode::Vec1,
            )
            .expect("ref gate");
        f_ref
            .gguf_matvec_expert_mode(
                GgufExpertMatvecCall {
                    quant,
                    w_stack: w_up.range(0, w_up.bytes()).unwrap(),
                    ids: ids_buf.range(0, n_used * 4).unwrap(),
                    x: x_buf.range(0, x_buf.bytes()).unwrap(),
                    x_per_slot: false,
                    y: gu_buf.range(rows * 4, gu_span).unwrap(),
                    y_slot_stride: gu_stride,
                    k,
                    rows,
                    n_expert,
                    n_used,
                },
                MatvecDecodeMode::Vec1,
            )
            .expect("ref up");
        f_ref
            .swiglu_rows(SwigluRowsCall {
                shape: SwigluRowsShape {
                    rows: n_used,
                    n_ff: rows,
                    up_off: rows,
                    ld_in: gu_stride,
                    ld_out: rows,
                },
                gu: gu_buf.range(0, gu_buf.bytes()).unwrap(),
                act: act_ref.range(0, act_ref.bytes()).unwrap(),
            })
            .expect("ref swiglu");
        f_ref.drain().expect("drain ref");
        let want = read_f32s(&act_ref, n_used * rows);

        // Fused single-dispatch gate + up + SwiGLU.
        let act_fused = upload_f32s(&ctx, &vec![-33.0f32; n_used * rows]);
        let mut f_fused = ctx.frame();
        f_fused
            .gguf_matvec_expert_swiglu(GgufExpertSwigluCall {
                quant,
                w_gate: w_gate.range(0, w_gate.bytes()).unwrap(),
                w_up: w_up.range(0, w_up.bytes()).unwrap(),
                ids: ids_buf.range(0, n_used * 4).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                x_per_slot: false,
                act: act_fused.range(0, act_fused.bytes()).unwrap(),
                act_slot_stride: rows,
                k,
                rows,
                n_expert,
                n_used,
            })
            .expect("fused expert swiglu");
        f_fused.drain().expect("drain fused");
        let got = read_f32s(&act_fused, n_used * rows);

        for slot in 0..n_used {
            for r in 0..rows {
                let g = got[slot * rows + r];
                let w = want[slot * rows + r];
                if slot == 2 {
                    assert_eq!(g.to_bits(), 0x7fc0_0000, "{quant:?} bad id must write qNaN");
                } else {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "fused expert swiglu {quant:?} slot={slot} r={r}: got={g} ({:#x}) vs ref={w} ({:#x})",
                        g.to_bits(),
                        w.to_bits()
                    );
                }
            }
        }
    }
}

#[test]
fn gguf_gemm_mma_and_grouped_mma_match_single_row_for_all_seven_formats() {
    let ctx = MetalContext::new().expect("Metal context");

    // 1. Dense simdgroup_matrix MMA across all 7 formats, non-aligned rows/M and padded strides.
    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let cols = if quant.block_size() == 32 { 288 } else { 512 };
        let rows = 37usize;
        let w_bytes = make_blocks(quant, rows, cols, 15001 + idx as u64 * 173);
        let w_ref = dequant_matrix(quant, &w_bytes, rows, cols);
        let w_buf = ctx.upload(&w_bytes).unwrap();

        for m in [16usize, 19, 33, 64] {
            let ld_x = cols + 4;
            let ld_y = rows + 5;
            let x: Vec<f32> = (0..m * ld_x)
                .map(|i| (((i * 31 + 11) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let x_buf = upload_f32s(&ctx, &x);
            let y_mma = upload_f32s(&ctx, &vec![-88.0f32; m * ld_y]);
            let y_ref = upload_f32s(&ctx, &vec![-88.0f32; m * ld_y]);
            let y_span = ((m - 1) * ld_y + rows) * 4;

            let mut f_mma = ctx.frame();
            f_mma
                .gguf_matvec_mode_with_mma(
                    GgufMatvecCall {
                        shape: DenseGemvShape {
                            m,
                            rows,
                            cols,
                            ld_x,
                            ld_y,
                        },
                        quant,
                        w: w_buf.range(0, w_buf.bytes()).unwrap(),
                        x: x_buf.range(0, ((m - 1) * ld_x + cols) * 4).unwrap(),
                        y: y_mma.range(0, y_span).unwrap(),
                    },
                    MatvecDecodeMode::Vec1,
                    true,
                )
                .expect("dense MMA");
            f_mma.drain().expect("drain dense MMA");

            let mut f_ref = ctx.frame();
            f_ref
                .gguf_matvec_mode_with_mma(
                    GgufMatvecCall {
                        shape: DenseGemvShape {
                            m,
                            rows,
                            cols,
                            ld_x,
                            ld_y,
                        },
                        quant,
                        w: w_buf.range(0, w_buf.bytes()).unwrap(),
                        x: x_buf.range(0, ((m - 1) * ld_x + cols) * 4).unwrap(),
                        y: y_ref.range(0, y_span).unwrap(),
                    },
                    MatvecDecodeMode::Vec1,
                    false,
                )
                .expect("dense ref");
            f_ref.drain().expect("drain dense ref");

            let got = read_f32s(&y_mma, m * ld_y);
            let want = read_f32s(&y_ref, m * ld_y);
            for t in 0..m {
                let xrow = &x[t * ld_x..t * ld_x + cols];
                for r in 0..rows {
                    let g = got[t * ld_y + r];
                    let w = want[t * ld_y + r];
                    let (exact, l1) = w_ref[r * cols..(r + 1) * cols].iter().zip(xrow).fold(
                        (0.0f64, 0.0f64),
                        |(s, a), (&wv, &xv)| {
                            let prod = f64::from(wv) * f64::from(xv);
                            (s + prod, a + prod.abs())
                        },
                    );
                    let tol = (5e-6 * l1).max(1e-5);
                    assert!(
                        (f64::from(g) - exact).abs() <= tol
                            && (f64::from(g) - f64::from(w)).abs() <= 2.0 * tol,
                        "dense MMA {quant:?} m={m} t={t} r={r}: got={g} ref={w} exact={exact} l1={l1}"
                    );
                }
                for pad in rows..ld_y {
                    assert_eq!(got[t * ld_y + pad], -88.0);
                }
            }
        }
    }

    // Dense MMA non-finite scale refusal.
    {
        let mut poisoned = make_blocks(MetalQuantType::Q4K, 37, 256, 5151);
        poisoned[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        let w_buf = ctx.upload(&poisoned).unwrap();
        let x_buf = upload_f32s(&ctx, &vec![1.0f32; 32 * 256]);
        let y_buf = upload_f32s(&ctx, &vec![0.0f32; 32 * 37]);
        let mut f = ctx.frame();
        f.gguf_matvec_mode_with_mma(
            GgufMatvecCall {
                shape: DenseGemvShape::packed(32, 37, 256),
                quant: MetalQuantType::Q4K,
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                y: y_buf.range(0, y_buf.bytes()).unwrap(),
            },
            MatvecDecodeMode::Vec1,
            true,
        )
        .expect("encode poisoned dense MMA");
        let err = f
            .drain()
            .expect_err("nonfinite scale in dense MMA must fail drain");
        assert!(matches!(err, EngError::BadRequest(_)), "got {err:?}");
    }

    // 2. Hybrid grouped MoE MMA exercising count = 0, 1, 2, 4 (register path) and 6, 7, 20 (MMA +
    //    multi-tile base += 16 path) across all 7 formats.
    let n_tokens = 20usize;
    let top_k = 2usize;
    let n_expert = 7usize;
    let slots = n_tokens * top_k;
    let mut ids = Vec::with_capacity(slots);
    for t in 0..n_tokens {
        ids.push(0i32);
        let second = match t {
            0..=6 => 1,
            7..=10 => 2,
            11..=12 => 3,
            13 => 4,
            _ => 5,
        };
        ids.push(second);
    }
    let ids_buf = upload_i32s(&ctx, &ids);
    let bounds_bytes = moe_bounds_u32_len(n_expert, slots).unwrap() * 4;
    let bounds_buf = ctx.allocate(bounds_bytes).unwrap();
    let src_buf = ctx.allocate(slots * 4).unwrap();
    let dst_buf = ctx.allocate(slots * 4).unwrap();

    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let k = if quant.block_size() == 32 { 288 } else { 512 };
        let rows = 37usize;
        let w_bytes = make_blocks(quant, n_expert * rows, k, 19001 + idx as u64 * 71);
        let w_ref = dequant_matrix(quant, &w_bytes, n_expert * rows, k);
        let w_buf = ctx.upload(&w_bytes).unwrap();

        for (x_per_slot, y_slot_stride, y_col_off) in [(false, 2 * rows, rows), (true, rows + 3, 0)]
        {
            let x_rows = if x_per_slot { slots } else { n_tokens };
            let x: Vec<f32> = (0..x_rows * k)
                .map(|i| (((i * 29 + 3) % 37) as f32 - 18.0) * 0.05)
                .collect();
            let x_buf = upload_f32s(&ctx, &x);
            let y_mma = upload_f32s(&ctx, &vec![-44.0f32; slots * y_slot_stride]);
            let y_ref = upload_f32s(&ctx, &vec![-44.0f32; slots * y_slot_stride]);

            let mut f = ctx.frame();
            f.gguf_moe_group_ids(GgufMoeGroupCall {
                ids: ids_buf.range(0, slots * 4).unwrap(),
                expert_bounds: bounds_buf.range(0, bounds_bytes).unwrap(),
                ids_src: src_buf.range(0, slots * 4).unwrap(),
                ids_dst: dst_buf.range(0, slots * 4).unwrap(),
                n_tokens,
                top_k,
                n_expert,
            })
            .expect("group ids");
            f.gguf_matvec_expert_grouped_with_mma(
                GgufGroupedExpertCall {
                    quant,
                    w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                    expert_bounds: bounds_buf.range(0, bounds_bytes).unwrap(),
                    ids_src: src_buf.range(0, slots * 4).unwrap(),
                    ids_dst: dst_buf.range(0, slots * 4).unwrap(),
                    x: x_buf.range(0, x_buf.bytes()).unwrap(),
                    x_per_slot,
                    y: y_mma.range(0, y_mma.bytes()).unwrap(),
                    y_slot_stride,
                    y_col_off,
                    k,
                    rows,
                    n_expert,
                    n_tokens,
                    top_k,
                },
                true,
            )
            .expect("grouped MMA");
            f.gguf_matvec_expert_grouped_with_mma(
                GgufGroupedExpertCall {
                    quant,
                    w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                    expert_bounds: bounds_buf.range(0, bounds_bytes).unwrap(),
                    ids_src: src_buf.range(0, slots * 4).unwrap(),
                    ids_dst: dst_buf.range(0, slots * 4).unwrap(),
                    x: x_buf.range(0, x_buf.bytes()).unwrap(),
                    x_per_slot,
                    y: y_ref.range(0, y_ref.bytes()).unwrap(),
                    y_slot_stride,
                    y_col_off,
                    k,
                    rows,
                    n_expert,
                    n_tokens,
                    top_k,
                },
                false,
            )
            .expect("grouped ref");
            f.drain().expect("drain grouped MMA + ref");

            let got = read_f32s(&y_mma, slots * y_slot_stride);
            let want = read_f32s(&y_ref, slots * y_slot_stride);
            for (slot, &id) in ids.iter().enumerate() {
                let e = id as usize;
                let x_idx = if x_per_slot { slot } else { slot / top_k };
                let xrow = &x[x_idx * k..(x_idx + 1) * k];
                for c in 0..y_slot_stride {
                    let i = slot * y_slot_stride + c;
                    let g = got[i];
                    let w = want[i];
                    if c >= y_col_off && c < y_col_off + rows {
                        let r = c - y_col_off;
                        let wrow = &w_ref[(e * rows + r) * k..(e * rows + r + 1) * k];
                        let (exact, l1) =
                            wrow.iter()
                                .zip(xrow)
                                .fold((0.0f64, 0.0f64), |(s, a), (&wv, &xv)| {
                                    let prod = f64::from(wv) * f64::from(xv);
                                    (s + prod, a + prod.abs())
                                });
                        let tol = (5e-6 * l1).max(1e-5);
                        assert!(
                            (f64::from(g) - exact).abs() <= tol
                                && (f64::from(g) - f64::from(w)).abs() <= 2.0 * tol,
                            "grouped MMA {quant:?} x_per_slot={x_per_slot} slot={slot} r={r}: got={g} ref={w} exact={exact} l1={l1}"
                        );
                    } else {
                        assert_eq!(
                            g, -44.0,
                            "grouped MMA overwrote sentinel at slot={slot} c={c}"
                        );
                    }
                }
            }
        }
    }

    // 3. Parallel gguf_moe_group_ids: exercise 2nd pass (n_expert=300) and serial fallback (520),
    //    LPT work-tile emission (including hot expert >64 tokens = 3 tiles), plus bad-id refusal.
    for &n_exp in &[300usize, 520usize] {
        let nt = 80usize;
        let tk = 4usize;
        let ns = nt * tk;
        let mut raw_ids: Vec<i32> = (0..ns).map(|s| ((s * 73 + 19) % n_exp) as i32).collect();
        // Force a hot expert (id = n_exp - 1, exercising 2nd pass / serial tail) with 75 tokens
        // (3 tiles: 32, 32, 11) and another with 19 tokens (1 big tile).
        for slot in raw_ids.iter_mut().take(75) {
            *slot = (n_exp - 1) as i32;
        }
        for slot in raw_ids.iter_mut().skip(75).take(19) {
            *slot = 3;
        }
        let ib = upload_i32s(&ctx, &raw_ids);
        let b_u32 = moe_bounds_u32_len(n_exp, ns).unwrap();
        let b_bytes = b_u32 * 4;
        let bb = ctx.allocate(b_bytes).unwrap();
        let sb = ctx.allocate(ns * 4).unwrap();
        let db = ctx.allocate(ns * 4).unwrap();
        let mut f = ctx.frame();
        f.gguf_moe_group_ids(GgufMoeGroupCall {
            ids: ib.range(0, ns * 4).unwrap(),
            expert_bounds: bb.range(0, b_bytes).unwrap(),
            ids_src: sb.range(0, ns * 4).unwrap(),
            ids_dst: db.range(0, ns * 4).unwrap(),
            n_tokens: nt,
            top_k: tk,
            n_expert: n_exp,
        })
        .expect("group ids");
        f.drain().expect("drain group ids");

        let bounds: Vec<u32> = bb
            .read(0, b_bytes)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let srcs: Vec<u32> = sb
            .read(0, ns * 4)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let dsts: Vec<u32> = db
            .read(0, ns * 4)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(bounds[0], 0);
        assert_eq!(bounds[n_exp] as usize, ns);
        let mut seen = vec![false; ns];
        let mut expected_tiles = 0usize;
        for e in 0..n_exp {
            let s0 = bounds[e] as usize;
            let s1 = bounds[e + 1] as usize;
            assert!(s0 <= s1);
            expected_tiles += (s1 - s0).div_ceil(GROUPED_MMA_TILE_M);
            for pos in s0..s1 {
                let slot = dsts[pos] as usize;
                assert!(!seen[slot], "duplicate slot {slot} for n_exp={n_exp}");
                seen[slot] = true;
                assert_eq!(raw_ids[slot] as usize, e);
                assert_eq!(srcs[pos] as usize, slot / tk);
            }
        }
        assert!(seen.iter().all(|&v| v));

        // Verify flat LPT work-tile metadata covers every slot exactly once in LPT bucket order.
        let total_tiles = bounds[n_exp + 1] as usize;
        assert_eq!(total_tiles, expected_tiles, "tile count for n_exp={n_exp}");
        assert!(total_tiles <= moe_max_work_tiles(n_exp, ns));
        let mut prev_bucket = 0u8;
        let mut tile_seen = vec![false; ns];
        for t in 0..total_tiles {
            let w0 = bounds[n_exp + 2 + 2 * t];
            let base = bounds[n_exp + 2 + 2 * t + 1] as usize;
            let e = (w0 >> 6) as usize;
            let cnt = (w0 & 63) as usize;
            assert!(e < n_exp && (1..=32).contains(&cnt));
            let bucket = if cnt > 16 {
                0
            } else if cnt >= 5 {
                1
            } else {
                2
            };
            assert!(
                bucket >= prev_bucket,
                "LPT order violated at tile {t} (cnt={cnt}, bucket={bucket}, prev={prev_bucket})"
            );
            prev_bucket = bucket;
            assert!(base >= bounds[e] as usize && base + cnt <= bounds[e + 1] as usize);
            for (pos, seen_slot) in tile_seen.iter_mut().enumerate().skip(base).take(cnt) {
                assert!(!*seen_slot, "duplicate tile coverage at pos {pos}");
                *seen_slot = true;
            }
        }
        assert!(tile_seen.iter().all(|&v| v));
    }

    // Bad expert id in parallel group_ids must fail drain.
    {
        let ib = upload_i32s(&ctx, &[0, 5, 256, 1]);
        let b_bytes = moe_bounds_u32_len(256, 4).unwrap() * 4;
        let bb = ctx.allocate(b_bytes).unwrap();
        let sb = ctx.allocate(16).unwrap();
        let db = ctx.allocate(16).unwrap();
        let mut f = ctx.frame();
        f.gguf_moe_group_ids(GgufMoeGroupCall {
            ids: ib.range(0, 16).unwrap(),
            expert_bounds: bb.range(0, b_bytes).unwrap(),
            ids_src: sb.range(0, 16).unwrap(),
            ids_dst: db.range(0, 16).unwrap(),
            n_tokens: 2,
            top_k: 2,
            n_expert: 256,
        })
        .expect("encode bad group ids");
        let err = f.drain().expect_err("bad expert id must fail drain");
        assert!(matches!(err, EngError::BadRequest(_)), "got {err:?}");
    }
}

#[test]
fn gguf_gemm_mma64_and_grouped_mma_wide_buckets_match_cpu_for_all_seven_formats() {
    let ctx = MetalContext::new().expect("Metal context");

    // 1. Wide-M dense MMA64 (rows=640, m=71 -> 20*2 = 40 >= 40 TGs) and small-row fallback
    //    (rows=32, m=64 -> gguf_gemm16) across all 7 formats, plus non-finite scale refusal.
    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let cols = if quant.block_size() == 32 { 288 } else { 512 };
        for &(rows, m) in &[(640usize, 71usize), (32usize, 64usize)] {
            let w_bytes = make_blocks(quant, rows, cols, 29001 + idx as u64 * 131 + rows as u64);
            let w_ref = dequant_matrix(quant, &w_bytes, rows, cols);
            let w_buf = ctx.upload(&w_bytes).unwrap();
            let ld_x = cols + 4;
            let ld_y = rows + 5;
            let x: Vec<f32> = (0..m * ld_x)
                .map(|i| (((i * 23 + 7) % 37) as f32 - 18.0) * 0.04)
                .collect();
            let x_buf = upload_f32s(&ctx, &x);
            let y_mma = upload_f32s(&ctx, &vec![-77.0f32; m * ld_y]);
            let y_span = ((m - 1) * ld_y + rows) * 4;

            let mut f = ctx.frame();
            f.gguf_matvec_mode_with_mma(
                GgufMatvecCall {
                    shape: DenseGemvShape {
                        m,
                        rows,
                        cols,
                        ld_x,
                        ld_y,
                    },
                    quant,
                    w: w_buf.range(0, w_buf.bytes()).unwrap(),
                    x: x_buf.range(0, ((m - 1) * ld_x + cols) * 4).unwrap(),
                    y: y_mma.range(0, y_span).unwrap(),
                },
                MatvecDecodeMode::Vec1,
                true,
            )
            .expect("dense MMA64/small-row");
            f.drain().expect("drain dense MMA64/small-row");

            let got = read_f32s(&y_mma, m * ld_y);
            for t in 0..m {
                let xrow = &x[t * ld_x..t * ld_x + cols];
                for r in 0..rows {
                    let g = got[t * ld_y + r];
                    let (exact, l1) = w_ref[r * cols..(r + 1) * cols].iter().zip(xrow).fold(
                        (0.0f64, 0.0f64),
                        |(s, a), (&wv, &xv)| {
                            let prod = f64::from(wv) * f64::from(xv);
                            (s + prod, a + prod.abs())
                        },
                    );
                    let tol = (5e-6 * l1).max(1e-5);
                    assert!(
                        (f64::from(g) - exact).abs() <= tol,
                        "dense MMA64 {quant:?} rows={rows} m={m} t={t} r={r}: got={g} exact={exact} l1={l1}"
                    );
                }
                for pad in rows..ld_y {
                    assert_eq!(got[t * ld_y + pad], -77.0);
                }
            }
        }
    }

    // Dense MMA64 non-finite scale refusal.
    {
        let mut poisoned = make_blocks(MetalQuantType::Q80, 640, 256, 6161);
        poisoned[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        let w_buf = ctx.upload(&poisoned).unwrap();
        let x_buf = upload_f32s(&ctx, &vec![1.0f32; 71 * 256]);
        let y_buf = upload_f32s(&ctx, &vec![0.0f32; 71 * 640]);
        let mut f = ctx.frame();
        f.gguf_matvec_mode_with_mma(
            GgufMatvecCall {
                shape: DenseGemvShape::packed(71, 640, 256),
                quant: MetalQuantType::Q80,
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                y: y_buf.range(0, y_buf.bytes()).unwrap(),
            },
            MatvecDecodeMode::Vec1,
            true,
        )
        .expect("encode poisoned dense MMA64");
        let err = f
            .drain()
            .expect_err("nonfinite scale in dense MMA64 must fail drain");
        assert!(matches!(err, EngError::BadRequest(_)), "got {err:?}");
    }

    // 2. Grouped MoE MMA with wide buckets: expert 0 gets 35 tokens (32-token 2x2 MMA tile + 3-token
    //    BK=256 tail), expert 1 gets 19 tokens (partial 2x2 MMA tile), expert 2 gets 7 tokens (5..16
    //    MMA), expert 3 gets 4 tokens (BK=256 small path), expert 4 gets 3 tokens, expert 5 gets 2,
    //    expert 6 gets 0.
    let n_tokens = 35usize;
    let top_k = 2usize;
    let n_expert = 7usize;
    let slots = n_tokens * top_k;
    let mut ids = Vec::with_capacity(slots);
    for t in 0..n_tokens {
        ids.push(0i32); // expert 0: 35 tokens
        let second = match t {
            0..=18 => 1,  // expert 1: 19 tokens
            19..=25 => 2, // expert 2: 7 tokens
            26..=29 => 3, // expert 3: 4 tokens
            30..=32 => 4, // expert 4: 3 tokens
            _ => 5,       // expert 5: 2 tokens
        };
        ids.push(second);
    }
    let ids_buf = upload_i32s(&ctx, &ids);
    let bounds_bytes = moe_bounds_u32_len(n_expert, slots).unwrap() * 4;
    let bounds_buf = ctx.allocate(bounds_bytes).unwrap();
    let src_buf = ctx.allocate(slots * 4).unwrap();
    let dst_buf = ctx.allocate(slots * 4).unwrap();

    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let k = if quant.block_size() == 32 { 288 } else { 512 };
        let rows = 37usize;
        let w_bytes = make_blocks(quant, n_expert * rows, k, 31001 + idx as u64 * 89);
        let w_ref = dequant_matrix(quant, &w_bytes, n_expert * rows, k);
        let w_buf = ctx.upload(&w_bytes).unwrap();
        let x: Vec<f32> = (0..n_tokens * k)
            .map(|i| (((i * 19 + 5) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let x_buf = upload_f32s(&ctx, &x);
        let y_slot_stride = rows + 3;
        let y_mma = upload_f32s(&ctx, &vec![-55.0f32; slots * y_slot_stride]);

        let mut f = ctx.frame();
        f.gguf_moe_group_ids(GgufMoeGroupCall {
            ids: ids_buf.range(0, slots * 4).unwrap(),
            expert_bounds: bounds_buf.range(0, bounds_bytes).unwrap(),
            ids_src: src_buf.range(0, slots * 4).unwrap(),
            ids_dst: dst_buf.range(0, slots * 4).unwrap(),
            n_tokens,
            top_k,
            n_expert,
        })
        .expect("group ids");
        f.gguf_matvec_expert_grouped_with_mma(
            GgufGroupedExpertCall {
                quant,
                w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                expert_bounds: bounds_buf.range(0, bounds_bytes).unwrap(),
                ids_src: src_buf.range(0, slots * 4).unwrap(),
                ids_dst: dst_buf.range(0, slots * 4).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                x_per_slot: false,
                y: y_mma.range(0, y_mma.bytes()).unwrap(),
                y_slot_stride,
                y_col_off: 0,
                k,
                rows,
                n_expert,
                n_tokens,
                top_k,
            },
            true,
        )
        .expect("wide grouped MMA");
        f.drain().expect("drain wide grouped MMA");

        let got = read_f32s(&y_mma, slots * y_slot_stride);
        for (slot, &id) in ids.iter().enumerate() {
            let e = id as usize;
            let xrow = &x[(slot / top_k) * k..(slot / top_k + 1) * k];
            for c in 0..y_slot_stride {
                let g = got[slot * y_slot_stride + c];
                if c < rows {
                    let wrow = &w_ref[(e * rows + c) * k..(e * rows + c + 1) * k];
                    let (exact, l1) =
                        wrow.iter()
                            .zip(xrow)
                            .fold((0.0f64, 0.0f64), |(s, a), (&wv, &xv)| {
                                let prod = f64::from(wv) * f64::from(xv);
                                (s + prod, a + prod.abs())
                            });
                    let tol = (5e-6 * l1).max(1e-5);
                    assert!(
                        (f64::from(g) - exact).abs() <= tol,
                        "wide grouped MMA {quant:?} slot={slot} e={e} r={c}: got={g} exact={exact} l1={l1}"
                    );
                } else {
                    assert_eq!(g, -55.0);
                }
            }
        }
    }
}

#[test]
fn gguf_gemm_mma64x64_256t_matches_cpu_for_all_seven_formats() {
    let ctx = MetalContext::new().expect("Metal context");

    // Wide-MN 256-thread dense MMA64x64 (rows=1285, m=71 -> 21*2 = 42 >= 40 TGs, non-multiple
    // of 64 tail in both M and N) across all 7 formats.
    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let cols = if quant.block_size() == 32 { 288 } else { 512 };
        let rows = 1285usize;
        let m = 71usize;
        let w_bytes = make_blocks(quant, rows, cols, 51001 + idx as u64 * 149);
        let w_ref = dequant_matrix(quant, &w_bytes, rows, cols);
        let w_buf = ctx.upload(&w_bytes).unwrap();
        let ld_x = cols + 4;
        let ld_y = rows + 7;
        let x: Vec<f32> = (0..m * ld_x)
            .map(|i| (((i * 29 + 13) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let x_buf = upload_f32s(&ctx, &x);
        let y_mma = upload_f32s(&ctx, &vec![-91.0f32; m * ld_y]);
        let y_span = ((m - 1) * ld_y + rows) * 4;

        let mut f = ctx.frame();
        f.gguf_matvec_mode_with_mma(
            GgufMatvecCall {
                shape: DenseGemvShape {
                    m,
                    rows,
                    cols,
                    ld_x,
                    ld_y,
                },
                quant,
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                x: x_buf.range(0, ((m - 1) * ld_x + cols) * 4).unwrap(),
                y: y_mma.range(0, y_span).unwrap(),
            },
            MatvecDecodeMode::Vec1,
            true,
        )
        .expect("dense MMA64x64");
        f.drain().expect("drain dense MMA64x64");

        let got = read_f32s(&y_mma, m * ld_y);
        for t in 0..m {
            let xrow = &x[t * ld_x..t * ld_x + cols];
            for r in 0..rows {
                let g = got[t * ld_y + r];
                let (exact, l1) = w_ref[r * cols..(r + 1) * cols].iter().zip(xrow).fold(
                    (0.0f64, 0.0f64),
                    |(s, a), (&wv, &xv)| {
                        let prod = f64::from(wv) * f64::from(xv);
                        (s + prod, a + prod.abs())
                    },
                );
                let tol = (5e-6 * l1).max(1e-5);
                assert!(
                    (f64::from(g) - exact).abs() <= tol,
                    "dense MMA64x64 {quant:?} t={t} r={r}: got={g} exact={exact} l1={l1}"
                );
            }
            for pad in rows..ld_y {
                assert_eq!(got[t * ld_y + pad], -91.0);
            }
        }
    }

    // Dense MMA64x64 non-finite scale refusal.
    {
        let mut poisoned = make_blocks(MetalQuantType::Q80, 1285, 256, 8181);
        poisoned[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        let w_buf = ctx.upload(&poisoned).unwrap();
        let x_buf = upload_f32s(&ctx, &vec![1.0f32; 71 * 256]);
        let y_buf = upload_f32s(&ctx, &vec![0.0f32; 71 * 1285]);
        let mut f = ctx.frame();
        f.gguf_matvec_mode_with_mma(
            GgufMatvecCall {
                shape: DenseGemvShape::packed(71, 1285, 256),
                quant: MetalQuantType::Q80,
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                y: y_buf.range(0, y_buf.bytes()).unwrap(),
            },
            MatvecDecodeMode::Vec1,
            true,
        )
        .expect("encode poisoned dense MMA64x64");
        let err = f
            .drain()
            .expect_err("nonfinite scale in dense MMA64x64 must fail drain");
        assert!(matches!(err, EngError::BadRequest(_)), "got {err:?}");
    }
}

#[test]
fn gguf_matvec_mxfp4_e2m1_lut_subnormal_scales_and_refusals() {
    let q = MetalQuantType::Mxfp4;
    assert_eq!(MetalQuantType::from_gguf(GgufType::Mxfp4), Some(q));
    assert_eq!(q.gguf(), GgufType::Mxfp4);
    assert_eq!(q.block_size(), 32);
    assert_eq!(q.block_bytes(), 17);
    assert_eq!(q.row_bytes(0), None);
    assert_eq!(q.row_bytes(32), Some(17));
    assert_eq!(q.row_bytes(16), None);
    assert_eq!(q.row_bytes(48), None);

    // Cover subnormal (0, 1), minimum normal (2), fractional (127), unit (128), and large (134)
    // UE8M0 exponents while packing all 16 E2M1 codes in both low and high halves of each block.
    let exps = [0u8, 1, 2, 127, 128, 134];
    let rows = exps.len();
    let cols = 32usize;
    let mut w_bytes = vec![0u8; rows * 17];
    for (r, &e) in exps.iter().enumerate() {
        let blk = &mut w_bytes[r * 17..(r + 1) * 17];
        blk[0] = e;
        for j in 0..16 {
            blk[1 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
    }
    let w_ref = dequant_matrix(q, &w_bytes, rows, cols);
    let m = 3usize;
    let x: Vec<f32> = (0..m * cols)
        .map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.125)
        .collect();

    let ctx = MetalContext::new().expect("Metal context");
    let w_buf = ctx.upload(&w_bytes).unwrap();
    let x_buf = upload_f32s(&ctx, &x);
    let y_buf = upload_f32s(&ctx, &vec![-33.0f32; m * rows]);

    for &mode in &[
        MatvecDecodeMode::Scalar,
        MatvecDecodeMode::Vec1,
        MatvecDecodeMode::Vec2,
        MatvecDecodeMode::Vec4,
    ] {
        let y_mode = upload_f32s(&ctx, &vec![-33.0f32; rows]);
        let mut f = ctx.frame();
        f.gguf_matvec_mode(
            GgufMatvecCall {
                shape: DenseGemvShape::packed(1, rows, cols),
                quant: q,
                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                x: x_buf.range(0, cols * 4).unwrap(),
                y: y_mode.range(0, rows * 4).unwrap(),
            },
            mode,
        )
        .expect("mxfp4 decode");
        f.drain().expect("drain mxfp4 decode");
        let got = read_f32s(&y_mode, rows);
        for (r, &actual) in got.iter().enumerate() {
            let want: f32 = w_ref[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x[..cols])
                .map(|(a, b)| a * b)
                .sum();
            let tol = 1e-5 * want.abs().max(f32::MIN_POSITIVE);
            assert!(
                (actual - want).abs() <= tol,
                "mxfp4 {mode:?} exp={} r={r}: got={actual:e} want={want:e} diff={:e}",
                exps[r],
                (actual - want).abs()
            );
        }
    }

    // Multi-row tiled gemm4 path against CPU oracle (freshly poisoned output buffer).
    let y_gemm = upload_f32s(&ctx, &vec![-44.0f32; m * rows]);
    let mut f = ctx.frame();
    f.gguf_matvec_mode_with_mma(
        GgufMatvecCall {
            shape: DenseGemvShape::packed(m, rows, cols),
            quant: q,
            w: w_buf.range(0, w_buf.bytes()).unwrap(),
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            y: y_gemm.range(0, y_gemm.bytes()).unwrap(),
        },
        MatvecDecodeMode::Vec1,
        false,
    )
    .expect("mxfp4 gemm4");
    f.drain().expect("drain mxfp4 gemm4");
    let got = read_f32s(&y_gemm, m * rows);
    for t in 0..m {
        for r in 0..rows {
            let want: f32 = w_ref[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x[t * cols..(t + 1) * cols])
                .map(|(a, b)| a * b)
                .sum();
            let actual = got[t * rows + r];
            let tol = 1e-5 * want.abs().max(f32::MIN_POSITIVE);
            assert!(
                (actual - want).abs() <= tol,
                "mxfp4 gemm4 t={t} r={r} exp={}: got={actual:e} want={want:e}",
                exps[r]
            );
        }
    }

    // Upper UE8M0 boundary (254, 255 -> finite halved scales 2^126 and 2^127, not NaN).
    // Use E2M1 codes 1 (+1) and 9 (-1) so CPU dequantize (val * scale) stays finite.
    let mut max_w = vec![0u8; 2 * 17];
    for (r, &e) in [254u8, 255u8].iter().enumerate() {
        let blk = &mut max_w[r * 17..(r + 1) * 17];
        blk[0] = e;
        for j in 0..16 {
            blk[1 + j] = if j % 2 == 0 { 0x91 } else { 0x19 };
        }
    }
    let max_ref = dequant_matrix(q, &max_w, 2, cols);
    let tiny_x: Vec<f32> = (0..cols)
        .map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * f32::from_bits(0x3a80_0000)) // 2^-10
        .collect();
    let max_w_buf = ctx.upload(&max_w).unwrap();
    let tiny_x_buf = upload_f32s(&ctx, &tiny_x);
    let max_y_buf = upload_f32s(&ctx, &[-55.0f32; 2]);
    let mut f = ctx.frame();
    f.gguf_matvec_mode(
        GgufMatvecCall {
            shape: DenseGemvShape::packed(1, 2, cols),
            quant: q,
            w: max_w_buf.range(0, max_w_buf.bytes()).unwrap(),
            x: tiny_x_buf.range(0, tiny_x_buf.bytes()).unwrap(),
            y: max_y_buf.range(0, max_y_buf.bytes()).unwrap(),
        },
        MatvecDecodeMode::Vec1,
    )
    .expect("mxfp4 upper ue8m0");
    f.drain().expect("drain mxfp4 upper ue8m0");
    let got_max = read_f32s(&max_y_buf, 2);
    for (r, &actual) in got_max.iter().enumerate() {
        let want: f32 = max_ref[r * cols..(r + 1) * cols]
            .iter()
            .zip(&tiny_x)
            .map(|(a, b)| a * b)
            .sum();
        assert!(actual.is_finite(), "exp={} must stay finite", 254 + r);
        let tol = 1e-5 * want.abs().max(1.0);
        assert!(
            (actual - want).abs() <= tol,
            "mxfp4 exp={}: got={actual:e} want={want:e}",
            254 + r
        );
    }

    // Refusals: non-multiple cols, short weight range, and overlapping output.
    let bad_cols = ctx.gguf_matvec(GgufMatvecCall {
        shape: DenseGemvShape::packed(1, rows, 48),
        quant: q,
        w: w_buf.range(0, w_buf.bytes()).unwrap(),
        x: x_buf.range(0, 48 * 4).unwrap(),
        y: y_buf.range(0, rows * 4).unwrap(),
    });
    assert!(matches!(bad_cols, Err(EngError::BadRequest(_))));

    let short_w = ctx.gguf_matvec(GgufMatvecCall {
        shape: DenseGemvShape::packed(1, rows, cols),
        quant: q,
        w: w_buf.range(0, w_buf.bytes() - 1).unwrap(),
        x: x_buf.range(0, cols * 4).unwrap(),
        y: y_buf.range(0, rows * 4).unwrap(),
    });
    assert!(matches!(short_w, Err(EngError::BadRequest(_))));

    let overlap = ctx.gguf_matvec(GgufMatvecCall {
        shape: DenseGemvShape::packed(1, rows, cols),
        quant: q,
        w: w_buf.range(0, w_buf.bytes()).unwrap(),
        x: x_buf.range(0, cols * 4).unwrap(),
        y: w_buf.range(0, rows * 4).unwrap(),
    });
    assert!(matches!(overlap, Err(EngError::BadRequest(_))));
}

#[test]
fn gguf_moe_group_ids_scatter_is_deterministic_slot_ascending() {
    let ctx = MetalContext::new().expect("Metal context");
    let nt = 128usize;
    let tk = 6usize;
    let ns = nt * tk;

    for &n_exp in &[128usize, 256, 300, 512, 520] {
        let mut raw_ids: Vec<i32> = (0..ns)
            .map(|s| ((s * 73 + 19) % (n_exp - 1)) as i32)
            .collect();
        // Force a hot expert with exactly 35 slots (BM=32 2x2 MMA tile plus 3-slot scalar tail).
        let hot = (n_exp - 1) as i32;
        for s in (0..ns).step_by(22) {
            raw_ids[s] = hot;
        }
        let hot_count = raw_ids.iter().filter(|&&id| id == hot).count();
        assert_eq!(
            hot_count, 35,
            "expected hot expert ==35 slots, got {hot_count} for n_exp={n_exp}"
        );

        let mut ref_bounds = vec![0u32; n_exp + 1];
        for &id in &raw_ids {
            ref_bounds[id as usize + 1] += 1;
        }
        for e in 1..=n_exp {
            ref_bounds[e] += ref_bounds[e - 1];
        }
        let mut cursor = ref_bounds[..n_exp].to_vec();
        let mut ref_src = vec![0u32; ns];
        let mut ref_dst = vec![0u32; ns];
        for (s, &id) in raw_ids.iter().enumerate() {
            let e = id as usize;
            let pos = cursor[e] as usize;
            cursor[e] += 1;
            ref_src[pos] = (s / tk) as u32;
            ref_dst[pos] = s as u32;
        }

        let ib = upload_i32s(&ctx, &raw_ids);
        let b_u32 = moe_bounds_u32_len(n_exp, ns).unwrap();
        let b_bytes = b_u32 * 4;
        let bb = ctx.allocate(b_bytes).unwrap();
        let sb = ctx.allocate(ns * 4).unwrap();
        let db = ctx.allocate(ns * 4).unwrap();

        for iter in 0..16 {
            let mut f = ctx.frame();
            f.gguf_moe_group_ids(GgufMoeGroupCall {
                ids: ib.range(0, ns * 4).unwrap(),
                expert_bounds: bb.range(0, b_bytes).unwrap(),
                ids_src: sb.range(0, ns * 4).unwrap(),
                ids_dst: db.range(0, ns * 4).unwrap(),
                n_tokens: nt,
                top_k: tk,
                n_expert: n_exp,
            })
            .expect("group ids");
            f.drain().expect("drain group ids");

            let bounds: Vec<u32> = bb
                .read(0, (n_exp + 1) * 4)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let srcs: Vec<u32> = sb
                .read(0, ns * 4)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let dsts: Vec<u32> = db
                .read(0, ns * 4)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();

            assert_eq!(
                bounds, ref_bounds,
                "bounds mismatch n_exp={n_exp} iter={iter}"
            );
            assert_eq!(srcs, ref_src, "ids_src mismatch n_exp={n_exp} iter={iter}");
            assert_eq!(dsts, ref_dst, "ids_dst mismatch n_exp={n_exp} iter={iter}");
            for e in 0..n_exp {
                let s0 = bounds[e] as usize;
                let s1 = bounds[e + 1] as usize;
                for w in dsts[s0..s1].windows(2) {
                    assert!(
                        w[0] < w[1],
                        "non-ascending slot order for n_exp={n_exp} e={e} iter={iter}: {w:?}"
                    );
                }
            }
        }
    }

    // Verify repeated grouped MMA dispatches with an exact 35-slot hot expert (32 + 3 tail).
    let n_exp = 128usize;
    let rows = 37usize;
    let k = 256usize;
    let mut raw_ids: Vec<i32> = (0..ns)
        .map(|s| ((s * 73 + 19) % (n_exp - 1)) as i32)
        .collect();
    for s in (0..ns).step_by(22) {
        raw_ids[s] = (n_exp - 1) as i32;
    }
    let ib = upload_i32s(&ctx, &raw_ids);
    let b_bytes = moe_bounds_u32_len(n_exp, ns).unwrap() * 4;
    let bb = ctx.allocate(b_bytes).unwrap();
    let sb = ctx.allocate(ns * 4).unwrap();
    let db = ctx.allocate(ns * 4).unwrap();
    let x: Vec<f32> = (0..nt * k)
        .map(|i| (((i * 19 + 5) % 37) as f32 - 18.0) * 0.04)
        .collect();
    let x_buf = upload_f32s(&ctx, &x);

    for (q_idx, &quant) in [MetalQuantType::Q4K, MetalQuantType::Q80]
        .iter()
        .enumerate()
    {
        let w_bytes = make_blocks(quant, n_exp * rows, k, 41001 + q_idx as u64 * 97);
        let w_buf = ctx.upload(&w_bytes).unwrap();
        let mut baseline: Option<Vec<f32>> = None;
        for iter in 0..8 {
            let y_buf = upload_f32s(&ctx, &vec![-55.0f32; ns * rows]);
            let mut f = ctx.frame();
            f.gguf_moe_group_ids(GgufMoeGroupCall {
                ids: ib.range(0, ns * 4).unwrap(),
                expert_bounds: bb.range(0, b_bytes).unwrap(),
                ids_src: sb.range(0, ns * 4).unwrap(),
                ids_dst: db.range(0, ns * 4).unwrap(),
                n_tokens: nt,
                top_k: tk,
                n_expert: n_exp,
            })
            .expect("group ids");
            f.gguf_matvec_expert_grouped_with_mma(
                GgufGroupedExpertCall {
                    quant,
                    w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                    expert_bounds: bb.range(0, b_bytes).unwrap(),
                    ids_src: sb.range(0, ns * 4).unwrap(),
                    ids_dst: db.range(0, ns * 4).unwrap(),
                    x: x_buf.range(0, x_buf.bytes()).unwrap(),
                    x_per_slot: false,
                    y: y_buf.range(0, y_buf.bytes()).unwrap(),
                    y_slot_stride: rows,
                    y_col_off: 0,
                    k,
                    rows,
                    n_expert: n_exp,
                    n_tokens: nt,
                    top_k: tk,
                },
                true,
            )
            .expect("grouped expert mma");
            f.drain().expect("drain grouped expert mma");
            let got = read_f32s(&y_buf, ns * rows);
            if let Some(ref want) = baseline {
                for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "grouped MMA drift {quant:?} iter={iter} idx={i}: {g} vs {w}"
                    );
                }
            } else {
                baseline = Some(got);
            }
        }
    }

    // Verify slice-boundary edge cases for the 8-simdgroup parallel deterministic scatter.
    for &(edge_nt, edge_tk) in &[(1usize, 1usize), (3, 3), (512, 8)] {
        let edge_ns = edge_nt * edge_tk;
        let edge_exp = 128usize;
        let raw_ids: Vec<i32> = (0..edge_ns)
            .map(|s| ((s * 37 + 11) % edge_exp) as i32)
            .collect();
        let mut ref_bounds = vec![0u32; edge_exp + 1];
        for &id in &raw_ids {
            ref_bounds[id as usize + 1] += 1;
        }
        for e in 1..=edge_exp {
            ref_bounds[e] += ref_bounds[e - 1];
        }
        let mut cursor = ref_bounds[..edge_exp].to_vec();
        let mut ref_src = vec![0u32; edge_ns];
        let mut ref_dst = vec![0u32; edge_ns];
        for (s, &id) in raw_ids.iter().enumerate() {
            let e = id as usize;
            let pos = cursor[e] as usize;
            cursor[e] += 1;
            ref_src[pos] = (s / edge_tk) as u32;
            ref_dst[pos] = s as u32;
        }
        let ib = upload_i32s(&ctx, &raw_ids);
        let b_bytes = moe_bounds_u32_len(edge_exp, edge_ns).unwrap() * 4;
        let bb = ctx.allocate(b_bytes).unwrap();
        let sb = ctx.allocate(edge_ns * 4).unwrap();
        let db = ctx.allocate(edge_ns * 4).unwrap();
        let mut f = ctx.frame();
        f.gguf_moe_group_ids(GgufMoeGroupCall {
            ids: ib.range(0, edge_ns * 4).unwrap(),
            expert_bounds: bb.range(0, b_bytes).unwrap(),
            ids_src: sb.range(0, edge_ns * 4).unwrap(),
            ids_dst: db.range(0, edge_ns * 4).unwrap(),
            n_tokens: edge_nt,
            top_k: edge_tk,
            n_expert: edge_exp,
        })
        .expect("edge group ids");
        f.drain().expect("drain edge group ids");
        let bounds: Vec<u32> = bb
            .read(0, (edge_exp + 1) * 4)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let srcs: Vec<u32> = sb
            .read(0, edge_ns * 4)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let dsts: Vec<u32> = db
            .read(0, edge_ns * 4)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(bounds, ref_bounds, "edge bounds ({edge_nt}, {edge_tk})");
        assert_eq!(srcs, ref_src, "edge ids_src ({edge_nt}, {edge_tk})");
        assert_eq!(dsts, ref_dst, "edge ids_dst ({edge_nt}, {edge_tk})");
    }
}

fn compute_l1_norms(w_ref: &[f32], x: &[f32], max_m: usize, rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; max_m * rows];
    for t in 0..max_m {
        let xrow = &x[t * cols..(t + 1) * cols];
        for r in 0..rows {
            let wrow = &w_ref[r * cols..(r + 1) * cols];
            out[t * rows + r] = wrow
                .iter()
                .zip(xrow)
                .map(|(&wv, &xv)| (f64::from(wv) * f64::from(xv)).abs())
                .sum();
        }
    }
    out
}

struct SplitTailRefs<'a> {
    vec1: &'a [f32],
    scalar: Option<&'a [f32]>,
    l1: &'a [f64],
}

fn check_split_tail_non_mma(
    quant: MetalQuantType,
    mode: MatvecDecodeMode,
    m: usize,
    rows: usize,
    got: &[f32],
    refs: SplitTailRefs<'_>,
) {
    let use_vec1_exact =
        (m <= 4 && !matches!(mode, MatvecDecodeMode::Scalar)) || quant.block_size() == 32;
    let exact_ref = if use_vec1_exact {
        refs.vec1
    } else {
        refs.scalar.expect("Q4K scalar reference")
    };
    for (i, (&g, &w)) in got.iter().zip(exact_ref).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{quant:?} {mode:?} non-MMA m={m} t={} r={}: got={g} ({:#x}) vs ref={w} ({:#x})",
            i / rows,
            i % rows,
            g.to_bits(),
            w.to_bits()
        );
    }
    if !use_vec1_exact {
        for (i, (&g, &w)) in got.iter().zip(refs.vec1).enumerate() {
            let tol = (5e-6 * refs.l1[i]).max(1e-5);
            let diff = (f64::from(g) - f64::from(w)).abs();
            assert!(
                diff <= tol,
                "{quant:?} {mode:?} non-MMA m={m} t={} r={}: got={g} vs vec1={w} (diff={diff} > tol={tol}, l1={})",
                i / rows,
                i % rows,
                refs.l1[i]
            );
        }
    }
}

fn check_split_tail_mma(
    quant: MetalQuantType,
    m: usize,
    rows: usize,
    got: &[f32],
    ref_vec1: &[f32],
    l1: &[f64],
) {
    for (i, (&g, &w)) in got.iter().zip(ref_vec1).enumerate() {
        assert!(
            g.is_finite(),
            "{quant:?} MMA m={m} t={} r={} non-finite: {g}",
            i / rows,
            i % rows
        );
        let tol = (5e-6 * l1[i]).max(1e-5);
        let diff = (f64::from(g) - f64::from(w)).abs();
        assert!(
            diff <= tol,
            "{quant:?} MMA m={m} t={} r={}: got={g} vs vec1={w} (diff={diff} > tol={tol}, l1={})",
            i / rows,
            i % rows,
            l1[i]
        );
    }
}

#[test]
fn gguf_matvec_mma_disabled_matches_single_row_across_split_tail_widths() {
    let ctx = MetalContext::new().expect("Metal context");
    // rows=1280, cols=256 crosses mma64 (M=54/56: 40 tiles) and mma64x64 (M=128: 40 tiles).
    let rows = 1280usize;
    let cols = 256usize;
    let max_m = 128usize;
    let x: Vec<f32> = (0..max_m * cols)
        .map(|i| (((i * 29 + 11) % 37) as f32 - 18.0) * 0.05)
        .collect();
    let x_buf = upload_f32s(&ctx, &x);
    let formats = [
        MetalQuantType::Q80,
        MetalQuantType::Q4K,
        MetalQuantType::Mxfp4,
    ];
    let out_bytes = max_m * rows * 4;
    let y_ref_vec1_buf = ctx.allocate(out_bytes).unwrap();
    let y_ref_scalar_buf = ctx.allocate(out_bytes).unwrap();
    let y_out_buf = ctx.allocate(out_bytes).unwrap();

    for (idx, &quant) in formats.iter().enumerate() {
        let w_bytes = make_blocks(quant, rows, cols, 51_001 + idx as u64 * 173);
        let w_ref = dequant_matrix(quant, &w_bytes, rows, cols);
        let l1 = compute_l1_norms(&w_ref, &x, max_m, rows, cols);
        let w_buf = ctx.upload(&w_bytes).unwrap();

        {
            let mut f_vec1 = ctx.frame();
            for t in 0..max_m {
                f_vec1
                    .gguf_matvec_mode_with_mma(
                        GgufMatvecCall {
                            shape: DenseGemvShape::packed(1, rows, cols),
                            quant,
                            w: w_buf.range(0, w_buf.bytes()).unwrap(),
                            x: x_buf.range(t * cols * 4, cols * 4).unwrap(),
                            y: y_ref_vec1_buf.range(t * rows * 4, rows * 4).unwrap(),
                        },
                        MatvecDecodeMode::Vec1,
                        false,
                    )
                    .expect("encode ref vec1");
            }
            f_vec1.drain().expect("drain ref vec1");
        }
        let ref_vec1 = read_f32s(&y_ref_vec1_buf, max_m * rows);

        let ref_scalar = if quant.block_size() == 256 {
            {
                let mut f_scalar = ctx.frame();
                for t in 0..max_m {
                    f_scalar
                        .gguf_matvec_mode_with_mma(
                            GgufMatvecCall {
                                shape: DenseGemvShape::packed(1, rows, cols),
                                quant,
                                w: w_buf.range(0, w_buf.bytes()).unwrap(),
                                x: x_buf.range(t * cols * 4, cols * 4).unwrap(),
                                y: y_ref_scalar_buf.range(t * rows * 4, rows * 4).unwrap(),
                            },
                            MatvecDecodeMode::Scalar,
                            false,
                        )
                        .expect("encode ref scalar");
                }
                f_scalar.drain().expect("drain ref scalar");
            }
            Some(read_f32s(&y_ref_scalar_buf, max_m * rows))
        } else {
            None
        };

        let non_mma_cases = [
            (4usize, MatvecDecodeMode::Vec1),
            (4, MatvecDecodeMode::Scalar), // exercises gemm4
            (8, MatvecDecodeMode::Vec1),
            (16, MatvecDecodeMode::Vec1),
            (48, MatvecDecodeMode::Vec1),
            (54, MatvecDecodeMode::Vec1),
            (56, MatvecDecodeMode::Vec1),
            (64, MatvecDecodeMode::Vec1),
            (128, MatvecDecodeMode::Vec1),
        ];
        for (m, mode) in non_mma_cases {
            let span = m * rows;
            {
                let mut f = ctx.frame();
                f.gguf_matvec_mode_with_mma(
                    GgufMatvecCall {
                        shape: DenseGemvShape::packed(m, rows, cols),
                        quant,
                        w: w_buf.range(0, w_buf.bytes()).unwrap(),
                        x: x_buf.range(0, m * cols * 4).unwrap(),
                        y: y_out_buf.range(0, span * 4).unwrap(),
                    },
                    mode,
                    false,
                )
                .expect("encode non-mma");
                f.drain().expect("drain non-mma");
            }
            let got = read_f32s(&y_out_buf, span);
            check_split_tail_non_mma(
                quant,
                mode,
                m,
                rows,
                &got,
                SplitTailRefs {
                    vec1: &ref_vec1[..span],
                    scalar: ref_scalar.as_deref().map(|s| &s[..span]),
                    l1: &l1[..span],
                },
            );
        }

        for m in [48usize, 54, 56, 64, 128] {
            let span = m * rows;
            {
                let mut f = ctx.frame();
                f.gguf_matvec_mode_with_mma(
                    GgufMatvecCall {
                        shape: DenseGemvShape::packed(m, rows, cols),
                        quant,
                        w: w_buf.range(0, w_buf.bytes()).unwrap(),
                        x: x_buf.range(0, m * cols * 4).unwrap(),
                        y: y_out_buf.range(0, span * 4).unwrap(),
                    },
                    MatvecDecodeMode::Vec1,
                    true,
                )
                .expect("encode mma");
                f.drain().expect("drain mma");
            }
            let got = read_f32s(&y_out_buf, span);
            check_split_tail_mma(quant, m, rows, &got, &ref_vec1[..span], &l1[..span]);
        }
    }
}
