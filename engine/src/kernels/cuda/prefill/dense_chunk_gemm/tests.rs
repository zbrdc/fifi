//! The tensor-core gemm of a chunk gives the same rows as the column-invariant matvec on the
//! same quantized activations. They match up to the f32 order of the sums, at the shapes of the
//! Bolt projections.

use super::*;
use crate::kernels::cuda::QuantTensor;
use crate::kernels::cuda::resident::add_rmsnorm_q8::tests::as_f32;
use crate::kernels::cuda::resident::matvec_q::tests::reference;
use crate::kernels::cuda::resident::matvec_q::{MatvecCall, QuantType};
use crate::kernels::cuda::resident::quantize_q8_1::{
    QuantizeCall, q8_1_bytes as decode_q8_1_bytes,
};
use crate::kernels::cuda::testkit;

/// The dense chunk GEMM is an Ampere tensor-core kernel. It refuses a card below sm_80 (the
/// Xavier's sm_72). Thus its tests skip by name there and say why.
fn ampere_or_skip(name: &str) -> Option<CudaContext> {
    if !testkit::device_present(name) {
        return None;
    }
    let ctx = CudaContext::new().expect("context");
    if ctx.is_ampere().expect("arch") {
        Some(ctx)
    } else {
        println!("SKIPPED {name}: the dense chunk GEMM needs an Ampere (sm_80) or newer device");
        None
    }
}

#[test]
fn the_gemm_matches_the_invariant_matvec_at_the_bolt_shapes() {
    let Some(ctx) = ampere_or_skip("the_gemm_matches_the_invariant_matvec_at_the_bolt_shapes")
    else {
        return;
    };
    let stream = ctx.stream().expect("stream");
    let gemm = DenseChunkGemm::new(&ctx, 10_240, 64).expect("scratch");
    let mut rng = testkit::Rng::new(9);
    for (rows, k, m) in [
        (2048usize, 2560usize, 33usize),
        (512, 2560, 64),
        (2560, 2048, 17),
        (10_240, 2560, 40),
        (2560, 10_240, 33),
    ] {
        let w_bytes = reference::build_weight(QuantType::Q80, rows, k, &mut rng);
        let w_dev = testkit::upload_bytes(&ctx, &w_bytes);
        let weight = {
            let tensor = QuantTensor {
                name: "test",
                ty: crate::weights::GgufType::Q80,
                n_rows: rows,
                k,
                source_len: w_bytes.len(),
            };
            ctx.upload_native(tensor, 1 << 20, &mut |at, part| {
                part.copy_from_slice(&w_bytes[at..at + part.len()]);
                Ok(())
            })
            .expect("native weight")
        };
        let x: Vec<f32> = (0..m * k).map(|_| (rng.normal() as f32) * 0.5).collect();
        let x_dev = testkit::upload_f32(&ctx, &x);
        let q8_bytes = decode_q8_1_bytes(k, m).expect("q8 bytes");
        let q8 = testkit::upload_filled(&ctx, 0, q8_bytes);
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: x_dev.range(0, m * k * 4).expect("x"),
                y: q8.range(0, q8_bytes).expect("q8"),
                k,
                ncols: m,
            },
        )
        .expect("quantize");
        let want = testkit::upload_filled(&ctx, 0, m * rows * 4);
        for first in (0..m).step_by(8) {
            let cols = 8.min(m - first);
            let row_bytes = decode_q8_1_bytes(k, 1).expect("row bytes");
            ctx.matvec_q_invariant(
                &stream,
                MatvecCall {
                    ty: QuantType::Q80,
                    w: w_dev.range(0, w_bytes.len()).expect("w"),
                    x_q8: q8.range(first * row_bytes, cols * row_bytes).expect("x q8"),
                    y: want.range(first * rows * 4, cols * rows * 4).expect("want"),
                    k,
                    rows,
                    ncols: cols,
                },
            )
            .expect("matvec");
        }
        let got = testkit::upload_filled(&ctx, 0, m * rows * 4);
        let want = as_f32(&testkit::read_bytes(&ctx, &want, m * rows * 4));
        let scale = want.iter().fold(0f32, |acc, v| acc.max(v.abs()));
        gemm.input(
            &ctx,
            &stream,
            &weight,
            x_dev.range(0, m * k * 4).expect("x"),
            m,
        )
        .expect("input");
        gemm.project(
            &ctx,
            &stream,
            &weight,
            m,
            got.range(0, m * rows * 4).expect("got"),
        )
        .expect("project");
        stream.synchronize().expect("drain");
        let got = as_f32(&testkit::read_bytes(&ctx, &got, m * rows * 4));
        let worst = want
            .iter()
            .zip(&got)
            .fold(0f32, |acc, (a, b)| acc.max((a - b).abs()));
        eprintln!("rows {rows} k {k} m {m}: max |dy| {worst:.3e} of max |y| {scale:.3e}");
        // `quantize_q8_1` quantizes against the stored fp16 `d` of `block_q8_1`, while `gemm_q`
        // keeps an fp32 scale; boundary ties shift individual codes by +-1 (~1.5e-3 relative
        // across k = 2560..10240).
        assert!(
            worst <= scale * 2.5e-3,
            "rows {rows} k {k} m {m}: {worst} over {scale}"
        );
    }
}

/// The plane gemm over a weight in another owner's buffer gives the bits of the chunk gemm over the
/// same native blocks. That holds for a plane at an offset in packed rows and a strided output. It
/// refuses a plane off the 16-byte grid.
#[test]
fn the_plane_gemm_matches_the_chunk_gemm_bit_for_bit() {
    let Some(ctx) = ampere_or_skip("the_plane_gemm_matches_the_chunk_gemm_bit_for_bit") else {
        return;
    };
    let stream = ctx.stream().expect("stream");
    let mut rng = testkit::Rng::new(11);
    let mut planes = PlaneGemm::default();
    for (ty, gguf, rows, k, m) in [
        (QuantType::Q80, GgufType::Q80, 3072usize, 2304usize, 64usize),
        (QuantType::Q6K, GgufType::Q6K, 1024, 2304, 63),
        (QuantType::Q80, GgufType::Q80, 2304, 3072, 128),
    ] {
        let gemm = DenseChunkGemm::new(&ctx, k, m).expect("scratch");
        let w_bytes = reference::build_weight(ty, rows, k, &mut rng);
        let owned = ctx
            .upload_native(
                QuantTensor {
                    name: "test",
                    ty: gguf,
                    n_rows: rows,
                    k,
                    source_len: w_bytes.len(),
                },
                1 << 20,
                &mut |at, part| {
                    part.copy_from_slice(&w_bytes[at..at + part.len()]);
                    Ok(())
                },
            )
            .expect("native weight");
        let codes = testkit::upload_bytes(&ctx, &w_bytes);
        let x: Vec<f32> = (0..m * k).map(|_| (rng.normal() as f32) * 0.5).collect();
        // Packed rows: a plane of 256 other values, then the projected plane.
        let ld_x = k + 256;
        let packed: Vec<f32> = x
            .chunks_exact(k)
            .flat_map(|row| std::iter::repeat_n(9.0, 256).chain(row.iter().copied()))
            .collect();
        let x_dev = testkit::upload_f32(&ctx, &x);
        let packed_dev = testkit::upload_f32(&ctx, &packed);
        gemm.input(
            &ctx,
            &stream,
            &owned,
            x_dev.range(0, m * k * 4).expect("x"),
            m,
        )
        .expect("input");
        let want = testkit::upload_filled(&ctx, 0, m * rows * 4);
        gemm.project(
            &ctx,
            &stream,
            &owned,
            m,
            want.range(0, m * rows * 4).expect("want"),
        )
        .expect("project");
        let ld_y = rows + 5;
        let got = testkit::upload_filled(&ctx, 0x7f, m * ld_y * 4);
        let x_plane = packed_dev
            .range(256 * 4, ((m - 1) * ld_x + k) * 4)
            .expect("plane");
        let y = got.range(0, ((m - 1) * ld_y + rows) * 4).expect("y");
        let whole = codes.range(0, codes.bytes()).expect("codes");
        let weight = PlaneGemm::weight(whole, gguf, [rows, k], (m, &x_plane, ld_x), ld_y)
            .expect("the gemm takes the weight");
        let off_grid = packed_dev
            .range(4, ((m - 1) * ld_x + k) * 4)
            .expect("off grid");
        assert!(PlaneGemm::weight(whole, gguf, [rows, k], (m, &off_grid, ld_x), ld_y).is_none());
        let call = PlaneProjection {
            weight,
            plane: 1,
            x: x_plane,
            y,
            ld_x,
            ld_y,
        };
        planes
            .project(&ctx, &stream, &[call], m)
            .expect("plane project");
        stream.synchronize().expect("drain");
        let want = testkit::read_bytes(&ctx, &want, m * rows * 4);
        let got = testkit::read_bytes(&ctx, &got, m * ld_y * 4);
        for (j, row) in got.chunks_exact(ld_y * 4).enumerate() {
            assert!(
                row[..rows * 4] == want[j * rows * 4..(j + 1) * rows * 4],
                "{ty:?} rows {rows} k {k} m {m}: row {j} differs"
            );
            assert!(
                row[rows * 4..].iter().all(|&b| b == 0x7f),
                "row {j} padding"
            );
        }
    }
}

/// The plane gemm serves non-`gemm_q` quant types (`Q5_K`) via `gemm_dq` alongside `gemm_q`
/// types (`Q8_0`, `Q4_K`, and codebook formats `IQ3_XXS`, `IQ4_XS`) across multiple planes while
/// reusing one Q8_1 scratch buffer.
#[test]
fn the_plane_gemm_serves_mixed_gemm_q_and_gemm_dq_types() {
    if !testkit::device_present("the_plane_gemm_serves_mixed_gemm_q_and_gemm_dq_types") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut rng = testkit::Rng::new(29);
    let mut planes = PlaneGemm::default();
    let (rows, k, m) = (256usize, 512usize, 33usize);
    let ld_x = k + 64;
    let ld_y = rows + 4;
    let x0: Vec<f32> = (0..m * ld_x).map(|_| (rng.normal() as f32) * 0.4).collect();
    let x1: Vec<f32> = (0..m * ld_x).map(|_| (rng.normal() as f32) * 0.4).collect();
    let x0_dev = testkit::upload_f32(&ctx, &x0);
    let x1_dev = testkit::upload_f32(&ctx, &x1);
    let x0_range = x0_dev.range(0, ((m - 1) * ld_x + k) * 4).expect("x0");
    let x1_range = x1_dev.range(0, ((m - 1) * ld_x + k) * 4).expect("x1");

    let cases = [
        (QuantType::Q80, GgufType::Q80, 0usize, x0_range),
        (QuantType::Q5K, GgufType::Q5K, 0usize, x0_range),
        (QuantType::Q40, GgufType::Q40, 0usize, x0_range),
        (QuantType::Iq3Xxs, GgufType::Iq3Xxs, 1usize, x1_range),
        (QuantType::Iq4Xs, GgufType::Iq4Xs, 1usize, x1_range),
        (QuantType::Q4K, GgufType::Q4K, 1usize, x1_range),
    ];
    let weights_buf: Vec<_> = cases
        .iter()
        .map(|&(ty, _, _, _)| {
            let bytes = reference::build_weight(ty, rows, k, &mut rng);
            testkit::upload_bytes(&ctx, &bytes)
        })
        .collect();
    let outs: Vec<_> = cases
        .iter()
        .map(|_| testkit::upload_filled(&ctx, 0x5a, m * ld_y * 4))
        .collect();
    let refs: Vec<_> = cases
        .iter()
        .map(|_| testkit::upload_filled(&ctx, 0x5a, m * ld_y * 4))
        .collect();

    let calls: Vec<_> = cases
        .iter()
        .enumerate()
        .map(|(i, &(_, gguf, plane, x))| {
            let whole = weights_buf[i]
                .range(0, weights_buf[i].bytes())
                .expect("codes");
            let y = outs[i].range(0, ((m - 1) * ld_y + rows) * 4).expect("y");
            let weight = PlaneGemm::weight(whole, gguf, [rows, k], (m, &x, ld_x), ld_y)
                .expect("plane gemm accepts weight");
            PlaneProjection {
                weight,
                plane,
                x,
                y,
                ld_x,
                ld_y,
            }
        })
        .collect();
    planes
        .project(&ctx, &stream, &calls, m)
        .expect("mixed plane project");

    for (i, &(ty, _, _, x)) in cases.iter().enumerate() {
        let w = weights_buf[i].range(0, weights_buf[i].bytes()).expect("w");
        let y = refs[i].range(0, ((m - 1) * ld_y + rows) * 4).expect("ref");
        if ctx.is_ampere().expect("arch") && GemmQType::of_prefill(ty).is_some() {
            let mut single = PlaneGemm::default();
            let weight = BorrowedNativeWeight::new(w, ty, k, rows).expect("borrowed");
            single
                .project(
                    &ctx,
                    &stream,
                    &[PlaneProjection {
                        weight,
                        plane: 0,
                        x,
                        y,
                        ld_x,
                        ld_y,
                    }],
                    m,
                )
                .expect("single plane project");
        } else {
            ctx.gemm_dq(
                &stream,
                ty,
                GemmDqTypedCall {
                    w,
                    x,
                    y,
                    k,
                    rows,
                    ncols: m,
                    x_col_stride: ld_x,
                    y_col_stride: ld_y,
                    x_f32: true,
                },
            )
            .expect("direct gemm_dq");
        }
    }
    stream.synchronize().expect("drain");
    for (i, &(ty, _, _, _)) in cases.iter().enumerate() {
        let got = testkit::read_bytes(&ctx, &outs[i], m * ld_y * 4);
        let want = testkit::read_bytes(&ctx, &refs[i], m * ld_y * 4);
        assert_eq!(got, want, "{ty:?} plane gemm differs from reference");
    }
}

/// This test uses a mixed Q4_K / Q4_K / Q6_K projection group that matches Bolt E4B Q4_K_M's Q/K/V
/// layers. The group shares one universal `DenseChunkGemm::input` call bit-for-bit with separate
/// per-weight quantization. The group also matches `matvec_q_invariant` across Bolt sliding
/// and global attention geometries.
#[test]
fn mixed_q4k_q4k_q6k_group_shares_universal_input_and_matches_matvec() {
    if !testkit::device_present("mixed_q4k_q4k_q6k_group_shares_universal_input_and_matches_matvec")
    {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    if !ctx.is_ampere().expect("arch") {
        return;
    }
    let stream = ctx.stream().expect("stream");
    let gemm = DenseChunkGemm::new(&ctx, 2560, 64).expect("scratch");
    let mut rng = testkit::Rng::new(0x4b6a_0042);

    let upload_native = |ty: QuantType, gguf: GgufType, rows: usize, k: usize, bytes: &[u8]| {
        let tensor = QuantTensor {
            name: "mixed_qkv",
            ty: gguf,
            n_rows: rows,
            k,
            source_len: bytes.len(),
        };
        let weight = ctx
            .upload_native(tensor, 1 << 20, &mut |at, part| {
                part.copy_from_slice(&bytes[at..at + part.len()]);
                Ok(())
            })
            .expect("native weight");
        assert_eq!(weight.quant(), ty);
        weight
    };

    for (label, q_rows, kv_rows) in [("sliding", 2048usize, 512usize), ("global", 4096, 1024)] {
        let k = 2560usize;
        let specs = [
            ("attn_q", QuantType::Q4K, GgufType::Q4K, q_rows),
            ("attn_k", QuantType::Q4K, GgufType::Q4K, kv_rows),
            ("attn_v", QuantType::Q6K, GgufType::Q6K, kv_rows),
        ];
        let raw_weights: Vec<Vec<u8>> = specs
            .iter()
            .map(|&(_, ty, _, rows)| reference::build_weight(ty, rows, k, &mut rng))
            .collect();
        let dev_raw: Vec<DeviceBuffer> = raw_weights
            .iter()
            .map(|b| testkit::upload_bytes(&ctx, b))
            .collect();
        let native_weights: Vec<NativeWeight> = specs
            .iter()
            .zip(&raw_weights)
            .map(|(&(_, ty, gguf, rows), b)| upload_native(ty, gguf, rows, k, b))
            .collect();

        for m in [16usize, 33, 64] {
            let x: Vec<f32> = (0..m * k).map(|_| (rng.normal() as f32) * 0.5).collect();
            let x_dev = testkit::upload_f32(&ctx, &x);
            let q8_bytes = decode_q8_1_bytes(k, m).expect("q8 bytes");
            let q8 = testkit::upload_filled(&ctx, 0, q8_bytes);
            ctx.quantize_q8_1(
                &stream,
                QuantizeCall {
                    x: x_dev.range(0, m * k * 4).expect("x"),
                    y: q8.range(0, q8_bytes).expect("q8"),
                    k,
                    ncols: m,
                },
            )
            .expect("quantize");

            // Shared single input quantization followed by mixed Q4_K / Q4_K / Q6_K projections.
            gemm.input(
                &ctx,
                &stream,
                &native_weights[0],
                x_dev.range(0, m * k * 4).expect("x"),
                m,
            )
            .expect("shared input");
            let shared_outs: Vec<DeviceBuffer> = specs
                .iter()
                .zip(&native_weights)
                .map(|(&(_, _, _, rows), w)| {
                    let out = testkit::upload_filled(&ctx, 0, m * rows * 4);
                    gemm.project(&ctx, &stream, w, m, out.range(0, m * rows * 4).expect("y"))
                        .expect("shared project");
                    out
                })
                .collect();

            // Separate per-weight input quantization + matvec_q_invariant references.
            for (idx, &(role, ty, _, rows)) in specs.iter().enumerate() {
                let solo = testkit::upload_filled(&ctx, 0, m * rows * 4);
                gemm.input(
                    &ctx,
                    &stream,
                    &native_weights[idx],
                    x_dev.range(0, m * k * 4).expect("x"),
                    m,
                )
                .expect("solo input");
                gemm.project(
                    &ctx,
                    &stream,
                    &native_weights[idx],
                    m,
                    solo.range(0, m * rows * 4).expect("solo y"),
                )
                .expect("solo project");

                let want = testkit::upload_filled(&ctx, 0, m * rows * 4);
                let row_bytes = decode_q8_1_bytes(k, 1).expect("row bytes");
                for first in (0..m).step_by(8) {
                    let cols = 8.min(m - first);
                    ctx.matvec_q_invariant(
                        &stream,
                        MatvecCall {
                            ty,
                            w: dev_raw[idx].range(0, raw_weights[idx].len()).expect("w"),
                            x_q8: q8.range(first * row_bytes, cols * row_bytes).expect("q8"),
                            y: want.range(first * rows * 4, cols * rows * 4).expect("want"),
                            k,
                            rows,
                            ncols: cols,
                        },
                    )
                    .expect("matvec");
                }
                stream.synchronize().expect("drain");

                let shared_bytes = testkit::read_bytes(&ctx, &shared_outs[idx], m * rows * 4);
                let solo_bytes = testkit::read_bytes(&ctx, &solo, m * rows * 4);
                assert_eq!(
                    shared_bytes, solo_bytes,
                    "{label} {role} ({ty:?}) m={m}: shared universal input must match solo bit-for-bit"
                );
                let got = as_f32(&shared_bytes);
                let want = as_f32(&testkit::read_bytes(&ctx, &want, m * rows * 4));
                let scale = want.iter().fold(0f32, |acc, v| acc.max(v.abs()));
                let worst = want
                    .iter()
                    .zip(&got)
                    .fold(0f32, |acc, (a, b)| acc.max((a - b).abs()));
                eprintln!(
                    "{label} {role} ({ty:?}) m={m}: max |dy| {worst:.3e} of max |y| {scale:.3e}"
                );
                assert!(
                    worst <= scale * 2.5e-3,
                    "{label} {role} ({ty:?}) m={m}: {worst} over {scale}"
                );
            }
        }
    }
}
