use super::*;

#[test]
#[ignore = "requires an admitted CUDA device"]
fn exact_native_row_uses_f32_and_preserves_arena_boundaries() {
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let (k, rows) = (32, 2);
    let ty = QuantType::Q80;
    let mut blocks = vec![0; ty.weight_bytes(rows, k).unwrap()];
    for (index, row) in blocks
        .chunks_exact_mut(ty.weight_bytes(1, k).unwrap())
        .enumerate()
    {
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // f16 scale 1
        row[2] = (index + 1) as u8;
    }
    let matrix =
        NativeWeight::from_buffer(ctx.upload(&blocks).unwrap(), ty, k, rows, None).unwrap();
    let stack =
        NativeWeight::from_buffer(ctx.upload(&blocks).unwrap(), ty, k, rows, Some(2)).unwrap();
    let mut values = vec![0.0f32; k + 4];
    values[4] = 0.125;
    values[5] = 2.0; // Zero weight, but this would set the activation scale of a q8_1 row.
    let bytes: Vec<_> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let input = ctx.upload(&bytes).unwrap();
    let output = ctx.upload(&[0xa5; 16]).unwrap();
    let call = NativeRow {
        weight: &matrix,
        input: input.range(16, k * 4).unwrap(),
        output: output.range(4, rows * 4).unwrap(),
    };
    let read = || {
        let mut buf = [0; 16];
        output.read_at(&stream, 0, &mut buf).unwrap();
        buf
    };
    assert!(matches!(
        NativeRow {
            weight: &stack,
            ..call
        }
        .exact(&ctx, &stream),
        Err(EngError::BadRequest(_))
    ));
    assert_eq!(read(), [0xa5; 16]);
    call.exact(&ctx, &stream).unwrap();
    let got = read();
    assert_eq!(&got[..4], &[0xa5; 4]);
    assert_eq!(&got[4..8], &0.125f32.to_ne_bytes());
    assert_eq!(&got[8..12], &0.25f32.to_ne_bytes());
    assert_eq!(&got[12..], &[0xa5; 4]);
}

#[test]
#[ignore = "requires an admitted CUDA device"]
fn projection_reads_the_planned_activation_at_the_matvec_boundary() {
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let (k, rows, max) = (256, 2, 9);
    let ty = QuantType::Q80;
    let mut blocks = vec![0; ty.weight_bytes(rows, k).unwrap()];
    for row in blocks.chunks_exact_mut(ty.weight_bytes(1, k).unwrap()) {
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        row[2] = 1;
    }
    let weight =
        NativeWeight::from_buffer(ctx.upload(&blocks).unwrap(), ty, k, rows, None).unwrap();
    // Deliberately disagree: the matvec pack yields zero; either f32-consuming path yields one.
    let packed = ctx.upload(&vec![0; q8(k, max)]).unwrap();
    let float = ctx.upload(&1.0f32.to_ne_bytes().repeat(k * max)).unwrap();
    let output = ctx.allocate(rows * max * 4).unwrap();
    let io = StepIo::<Cuda> {
        family: "projection test",
        ctx: &ctx,
        stream: &stream,
        weights: &CudaWeights::from_weights(Vec::new()).unwrap(),
        derived: None,
        product_q8: &ctx.allocate(gemm_q_act_bytes(k, max).unwrap()).unwrap(),
        fixup: &ctx.allocate(ctx.gemm_q_fixup_bytes().unwrap()).unwrap(),
        exact: false,
    };
    let both = Rows::both(&packed, &float);
    let only = Rows::q8(&packed);
    let exact = StepIo { exact: true, ..io };
    assert!(io.reads_q8(&weight, both, 8));
    assert!(!io.reads_q8(&weight, both, 9));
    assert!(io.reads_q8(&weight, only, 9));
    let check = |step: StepIo<'_, Cuda>, role, input, n, expect_pack| {
        let out = Out::packed(&output, n, rows).unwrap();
        output
            .write_at(&stream, 0, &vec![0xff; n * rows * 4])
            .unwrap();
        step.project_role_into(role, &weight, input, n, out)
            .unwrap();
        let mut bytes = vec![0; n * rows * 4];
        output.read_at(&stream, 0, &mut bytes).unwrap();
        for word in bytes.as_chunks::<4>().0 {
            let v = f32::from_ne_bytes(*word);
            assert!((v - if expect_pack { 0.0 } else { 1.0 }).abs() < 0.001);
        }
    };
    check(io, "", both, 8, true);
    let rollback = match std::env::var("FIFI_CUDA_DECODE_DQ_ROLES").as_deref() {
        Err(std::env::VarError::NotPresent) => false,
        Ok("0") => true,
        _ => panic!("run with FIFI_CUDA_DECODE_DQ_ROLES unset or 0"),
    };
    assert_eq!(io.role_reads_q8("attn_q", &weight, 8), rollback);
    check(io, "attn_q", both, 8, rollback);
    check(io, "", both, 9, false);
    check(io, "", only, 9, true);
    check(exact, "", both, 8, false);
    let out = Out::packed(&output, 8, rows).unwrap();
    assert!(matches!(
        exact.project_into(&weight, only, 8, out),
        Err(EngError::BadRequest(_))
    ));
}

fn fill_valid_quant_blocks(ty: QuantType, rows: usize, k: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; ty.weight_bytes(rows, k).unwrap()];
    let block_bytes = ty.weight_bytes(1, ty.block_size()).unwrap();
    let d_scale = 0x2400u16.to_le_bytes(); // 2^-6
    let dmin_scale = 0x1c00u16.to_le_bytes(); // 2^-8
    for (bi, blk) in bytes.chunks_exact_mut(block_bytes).enumerate() {
        let seed = ((bi.wrapping_mul(37)) & 0xff) as u8;
        match ty {
            QuantType::Q80 => {
                blk[..2].copy_from_slice(&0x2c00u16.to_le_bytes()); // 2^-4
                for (i, b) in blk[2..].iter_mut().enumerate() {
                    *b = (((i as u8).wrapping_add(seed) % 31) as i8 - 15) as u8;
                }
            }
            QuantType::Q4K => {
                blk[..2].copy_from_slice(&d_scale);
                blk[2..4].copy_from_slice(&dmin_scale);
                for (i, b) in blk[4..16].iter_mut().enumerate() {
                    *b = ((i as u8).wrapping_add(seed) & 0x3f).max(1);
                }
                for (i, b) in blk[16..].iter_mut().enumerate() {
                    *b = (i as u8).wrapping_mul(13).wrapping_add(seed);
                }
            }
            other => panic!("unsupported test quant {other:?}"),
        }
    }
    bytes
}

#[test]
#[ignore = "requires an admitted CUDA device"]
fn gemm_q_min_rows_crossover_parity_and_scaling() {
    use crate::kernels::cuda::resident::quantize_q8_1::QuantizeCall;

    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let is_ampere = ctx.is_ampere().unwrap_or(false);

    let (k_small, rows_small, max_small) = (256, 2, 9);
    let small_bytes = fill_valid_quant_blocks(QuantType::Q80, rows_small, k_small);
    let small_w = NativeWeight::from_buffer(
        ctx.upload(&small_bytes).unwrap(),
        QuantType::Q80,
        k_small,
        rows_small,
        None,
    )
    .unwrap();
    let empty_weights = CudaWeights::from_weights(Vec::new()).unwrap();
    let full_q8 = ctx
        .allocate(gemm_q_act_bytes(k_small, max_small).unwrap())
        .unwrap();
    let full_fixup = ctx.allocate(ctx.gemm_q_fixup_bytes().unwrap()).unwrap();
    let tiny_q8 = ctx.allocate(4).unwrap();
    let tiny_fixup = ctx.allocate(4).unwrap();
    let io_full = StepIo::<Cuda> {
        family: "crossover test",
        ctx: &ctx,
        stream: &stream,
        weights: &empty_weights,
        derived: None,
        product_q8: &full_q8,
        fixup: &full_fixup,
        exact: false,
    };
    let io_no_q8 = StepIo {
        product_q8: &tiny_q8,
        ..io_full
    };
    let io_no_fixup = StepIo {
        fixup: &tiny_fixup,
        ..io_full
    };
    let io_exact = StepIo {
        exact: true,
        ..io_full
    };
    for n in 1..=3 {
        assert_eq!(io_full.batched_with_min_rows(&small_w, n, 4), None);
    }
    for n in 4..=8 {
        let want = is_ampere.then_some(gemm_q::DenseProduct::GemmQ);
        assert_eq!(io_full.batched_with_min_rows(&small_w, n, 4), want);
        assert_eq!(io_no_q8.batched_with_min_rows(&small_w, n, 4), None);
        assert_eq!(io_no_fixup.batched_with_min_rows(&small_w, n, 4), None);
        assert_eq!(io_exact.batched_with_min_rows(&small_w, n, 4), None);
    }
    if !is_ampere {
        return;
    }

    // Verify strided (packed == false) gemm_q_dense_native output matches matvec_native at m = 4.
    {
        let m = 4usize;
        let ld = rows_small + 2;
        let col_off = 1usize;
        let x_small_host: Vec<f32> = (0..m * k_small)
            .map(|i| (((i.wrapping_mul(1103515245)) & 0xff) as f32 / 128.0) - 1.0)
            .collect();
        let x_small_bytes: Vec<u8> = x_small_host.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let x_small_f32 = ctx.upload(&x_small_bytes).unwrap();
        let x_small_q8 = ctx.allocate(q8(k_small, m)).unwrap();
        let y_small_ref = ctx.allocate(m * rows_small * 4).unwrap();
        let y_small_strided = ctx.upload(&vec![0xa5u8; m * ld * 4]).unwrap();
        ctx.quantize_q8_1_rows(
            &stream,
            QuantizeCall {
                x: x_small_f32.range(0, m * k_small * 4).unwrap(),
                y: x_small_q8.range(0, q8(k_small, m)).unwrap(),
                k: k_small,
                ncols: m,
            },
        )
        .unwrap();
        ctx.matvec_native(
            &stream,
            &small_w,
            x_small_q8.range(0, q8(k_small, m)).unwrap(),
            y_small_ref.range(0, m * rows_small * 4).unwrap(),
            m,
        )
        .unwrap();
        let act_small = full_q8
            .range(0, gemm_q_act_bytes(k_small, m).unwrap())
            .unwrap();
        ctx.gemm_q_quantize(
            &stream,
            GemmQQuantizeCall {
                k: k_small,
                row_stride: k_small,
                m,
                x: x_small_f32.range(0, m * k_small * 4).unwrap(),
                y: act_small,
            },
        )
        .unwrap();
        ctx.gemm_q_dense_native(
            &stream,
            GemmQDenseNativeCall {
                weight: &small_w,
                w_seg: None,
                m,
                q8_1: act_small,
                dst: y_small_strided.range(0, m * ld * 4).unwrap(),
                ld,
                col_off,
                fixup: full_fixup.range(0, full_fixup.bytes()).unwrap(),
            },
        )
        .unwrap();
        let mut ref_raw = vec![0u8; m * rows_small * 4];
        let mut got_raw = vec![0u8; m * ld * 4];
        y_small_ref.read_at(&stream, 0, &mut ref_raw).unwrap();
        y_small_strided.read_at(&stream, 0, &mut got_raw).unwrap();
        for col in 0..m {
            let pre = &got_raw[col * ld * 4..(col * ld + col_off) * 4];
            assert!(pre.iter().all(|&b| b == 0xa5), "col={col} prefix mutated");
            let post = &got_raw[(col * ld + col_off + rows_small) * 4..(col * ld + ld) * 4];
            assert!(post.iter().all(|&b| b == 0xa5), "col={col} suffix mutated");
            for r in 0..rows_small {
                let ri = (col * rows_small + r) * 4;
                let gi = (col * ld + col_off + r) * 4;
                let rv = f32::from_ne_bytes(ref_raw[ri..ri + 4].try_into().unwrap());
                let gv = f32::from_ne_bytes(got_raw[gi..gi + 4].try_into().unwrap());
                assert!(rv.is_finite() && gv.is_finite());
                assert!((gv - rv).abs() < 5e-2, "col={col} r={r}: {gv} vs {rv}");
            }
        }
    }

    let (k, rows, max_m) = (4096usize, 4096usize, 16usize);
    let x_host: Vec<f32> = (0..max_m * k)
        .map(|i| (((i.wrapping_mul(2654435761)) & 0x3ff) as f32 / 512.0) - 1.0)
        .collect();
    let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let x_f32 = ctx.upload(&x_bytes).unwrap();
    let x_q8 = ctx.allocate(q8(k, max_m)).unwrap();
    let product_q8 = ctx.allocate(gemm_q_act_bytes(k, max_m).unwrap()).unwrap();
    let fixup = ctx.allocate(ctx.gemm_q_fixup_bytes().unwrap()).unwrap();
    let y_ref = ctx.allocate(max_m * rows * 4).unwrap();
    let y_got = ctx.allocate(max_m * rows * 4).unwrap();

    for ty in [QuantType::Q4K, QuantType::Q80] {
        let w_bytes = fill_valid_quant_blocks(ty, rows, k);
        let weight =
            NativeWeight::from_buffer(ctx.upload(&w_bytes).unwrap(), ty, k, rows, None).unwrap();
        assert!(
            gemm_q::dense_gemm_q_serves(&ctx, &weight),
            "{ty:?} must be gemm_q-eligible on Ampere"
        );
        for m in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 16] {
            let x_range = x_f32.range(0, m * k * 4).unwrap();
            let q8_range = x_q8.range(0, q8(k, m)).unwrap();
            let act_range = product_q8
                .range(0, gemm_q_act_bytes(k, m).unwrap())
                .unwrap();
            let fix_range = fixup.range(0, fixup.bytes()).unwrap();
            let ref_range = y_ref.range(0, m * rows * 4).unwrap();
            let got_range = y_got.range(0, m * rows * 4).unwrap();

            for _ in 0..3 {
                ctx.quantize_q8_1_rows(
                    &stream,
                    QuantizeCall {
                        x: x_range,
                        y: q8_range,
                        k,
                        ncols: m,
                    },
                )
                .unwrap();
                ctx.matvec_native(&stream, &weight, q8_range, ref_range, m)
                    .unwrap();
                ctx.gemm_q_quantize(
                    &stream,
                    GemmQQuantizeCall {
                        k,
                        row_stride: k,
                        m,
                        x: x_range,
                        y: act_range,
                    },
                )
                .unwrap();
                ctx.gemm_q_dense_native(
                    &stream,
                    GemmQDenseNativeCall {
                        weight: &weight,
                        w_seg: None,
                        m,
                        q8_1: act_range,
                        dst: got_range,
                        ld: rows,
                        col_off: 0,
                        fixup: fix_range,
                    },
                )
                .unwrap();
            }
            stream.synchronize().unwrap();

            let iters = 20usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                ctx.quantize_q8_1_rows(
                    &stream,
                    QuantizeCall {
                        x: x_range,
                        y: q8_range,
                        k,
                        ncols: m,
                    },
                )
                .unwrap();
                ctx.matvec_native(&stream, &weight, q8_range, ref_range, m)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let matvec_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                ctx.gemm_q_quantize(
                    &stream,
                    GemmQQuantizeCall {
                        k,
                        row_stride: k,
                        m,
                        x: x_range,
                        y: act_range,
                    },
                )
                .unwrap();
                ctx.gemm_q_dense_native(
                    &stream,
                    GemmQDenseNativeCall {
                        weight: &weight,
                        w_seg: None,
                        m,
                        q8_1: act_range,
                        dst: got_range,
                        ld: rows,
                        col_off: 0,
                        fixup: fix_range,
                    },
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            let gemm_q_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let mut ref_raw = vec![0u8; m * rows * 4];
            let mut got_raw = vec![0u8; m * rows * 4];
            y_ref.read_at(&stream, 0, &mut ref_raw).unwrap();
            y_got.read_at(&stream, 0, &mut got_raw).unwrap();
            let mut max_abs = 0.0f64;
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (rb, gb) in ref_raw
                .as_chunks::<4>()
                .0
                .iter()
                .zip(got_raw.as_chunks::<4>().0.iter())
            {
                let rv = f32::from_ne_bytes(*rb) as f64;
                let gv = f32::from_ne_bytes(*gb) as f64;
                assert!(rv.is_finite() && gv.is_finite(), "{ty:?} m={m}: non-finite");
                let d = (gv - rv).abs();
                if d > max_abs {
                    max_abs = d;
                }
                err_sq += d * d;
                ref_sq += rv * rv;
            }
            assert!(ref_sq > 0.0, "{ty:?} m={m}: reference output is all zeros");
            let rel_l2 = (err_sq / ref_sq).sqrt();
            eprintln!(
                "crossover {ty:?} m={m}: matvec_ms={matvec_ms:.4} gemm_q_ms={gemm_q_ms:.4} max_abs={max_abs:.4e} rel_l2={rel_l2:.4e}"
            );
            assert!(rel_l2 < 1e-2, "{ty:?} m={m}: rel_l2={rel_l2:.4e}");
        }
    }
}
