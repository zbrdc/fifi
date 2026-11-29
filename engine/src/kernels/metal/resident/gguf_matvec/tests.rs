use half::f16;

use super::super::super::{DeviceBuffer, MetalContext};
use super::{
    DenseGemvShape, GgufExpertMatvecCall, GgufGroupedExpertCall, GgufMatvecCall, GgufMoeGroupCall,
    MetalQuantType,
};
use crate::EngError;
use crate::weights::dequantize;

const ALL_FORMATS: [MetalQuantType; 6] = [
    MetalQuantType::Q80,
    MetalQuantType::Q40,
    MetalQuantType::Q50,
    MetalQuantType::Q4K,
    MetalQuantType::Q5K,
    MetalQuantType::Q6K,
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
fn gguf_matvec_dense_matches_dequant_oracle_for_all_six_formats() {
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
fn gguf_gemm_tiled_matches_single_row_matvec_bit_for_bit_for_all_six_formats() {
    let ctx = MetalContext::new().expect("Metal context");
    for (idx, &quant) in ALL_FORMATS.iter().enumerate() {
        let cols = if quant.block_size() == 32 { 288 } else { 512 };
        let rows = 13usize;
        let w_bytes = make_blocks(quant, rows, cols, 7777 + idx as u64 * 131);
        let w_buf = ctx.upload(&w_bytes).unwrap();

        for m in [3usize, 7, 19] {
            let ld_x = cols + 4;
            let ld_y = rows + 3;
            let x: Vec<f32> = (0..m * ld_x)
                .map(|i| (((i * 37 + 13) % 41) as f32 - 20.0) * 0.05)
                .collect();
            let x_buf = upload_f32s(&ctx, &x);
            let y_tiled = upload_f32s(&ctx, &vec![-99.0f32; m * ld_y]);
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
                y: y_tiled.range(0, y_span).unwrap(),
            })
            .expect("tiled gguf_matvec");

            let got_tiled = read_f32s(&y_tiled, m * ld_y);
            let y_single = upload_f32s(&ctx, &vec![0.0f32; rows]);
            for t in 0..m {
                ctx.gguf_matvec(GgufMatvecCall {
                    shape: DenseGemvShape::packed(1, rows, cols),
                    quant,
                    w: w_buf.range(0, w_buf.bytes()).unwrap(),
                    x: x_buf.range(t * ld_x * 4, cols * 4).unwrap(),
                    y: y_single.range(0, rows * 4).unwrap(),
                })
                .expect("single-row gguf_matvec");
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
fn gguf_grouped_expert_gemm_matches_per_token_matvec_bit_for_bit_for_all_six_formats() {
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
    let bounds_buf = ctx.allocate((n_expert + 1) * 4).unwrap();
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
                    expert_bounds: bounds_buf.range(0, (n_expert + 1) * 4).unwrap(),
                    ids_src: src_buf.range(0, slots * 4).unwrap(),
                    ids_dst: dst_buf.range(0, slots * 4).unwrap(),
                    n_tokens,
                    top_k,
                    n_expert,
                })
                .expect("group ids");
            frame
                .gguf_matvec_expert_grouped(GgufGroupedExpertCall {
                    quant,
                    w_stack: w_buf.range(0, w_buf.bytes()).unwrap(),
                    expert_bounds: bounds_buf.range(0, (n_expert + 1) * 4).unwrap(),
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
                })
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
                ctx.gguf_matvec_expert(GgufExpertMatvecCall {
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
                })
                .expect("ref per-token expert");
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
