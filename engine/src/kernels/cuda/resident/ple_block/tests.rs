//! Tests of the PLE block launches against host arithmetic and the GGUF dequantizer. Device runs
//! need a card. Without a card, each test returns.

use super::*;
use crate::kernels::cuda::{CudaContext, DeviceBuffer, testkit};
use crate::weights::{GgufType, dequantize};

fn byte_range(buffer: &DeviceBuffer, offset: usize, bytes: usize) -> DeviceRange<'_> {
    buffer.range(offset, bytes).expect("range")
}

/// A uniform value in `[-scale, scale)`.
fn spread(rng: &mut testkit::Rng, scale: f32) -> f32 {
    ((rng.unit() * 2.0 - 1.0) * f64::from(scale)) as f32
}

/// `len` values of [`spread`].
fn spread_vec(rng: &mut testkit::Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| spread(rng, scale)).collect()
}

fn close(got: f32, want: f32) -> bool {
    (got - want).abs() <= 2e-4 * want.abs().max(1.0)
}

#[test]
fn the_rows_decode_like_the_host_dequantizer() {
    if !testkit::device_present("ple rows") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (rows, head_dim) = (5usize, 128usize);
    let mut rng = testkit::Rng::new(7);
    let mut raw = Vec::new();
    for _ in 0..rows * head_dim / 32 {
        let d = 0.05 + spread(&mut rng, 0.02).abs();
        raw.extend_from_slice(&testkit::f16_bits(d).to_le_bytes());
        for _ in 0..16 {
            let low = (spread(&mut rng, 8.0) as i32 + 8) as u8;
            let high = (spread(&mut rng, 8.0) as i32 + 8) as u8;
            raw.push(low | (high << 4));
        }
    }
    let want: Vec<f32> = dequantize(GgufType::Iq4Nl, &raw)
        .expect("host decode")
        .iter()
        .map(|v| v * 0.5)
        .collect();
    let raw_dev = ctx.upload(&raw).expect("raw");
    let out_dev = testkit::upload_filled(&ctx, 0xff, rows * head_dim * 4);
    ctx.ple_rows(
        &stream,
        PleRowsCall {
            out: out_dev.range(0, rows * head_dim * 4).expect("out"),
            raw: raw_dev.range(0, raw.len()).expect("raw"),
            scale: 0.5,
            rows,
            head_dim,
        },
    )
    .expect("rows");
    stream.synchronize().expect("drain");
    let got = testkit::floats(&testkit::read_bytes(&ctx, &out_dev, rows * head_dim * 4));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(close(*g, *w), "value {i}: {g} against {w}");
    }
}

fn zero_centered_rms_ref(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert!(!x.is_empty());
    assert_eq!(x.len(), weight.len());
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let denom = (mean + eps).sqrt();
    x.iter()
        .zip(weight)
        .map(|(v, w)| v * (1.0 + w) / denom)
        .collect()
}

#[test]
fn the_gate_follows_the_host_step() {
    if !testkit::device_present("ple gate") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (branches, hidden, eps) = (4usize, 256usize, 1e-6f32);
    let width = branches * hidden;
    let mut rng = testkit::Rng::new(11);
    let keys = spread_vec(&mut rng, width, 2.0);
    let hyper = spread_vec(&mut rng, width, 3.0);
    let value = spread_vec(&mut rng, hidden, 1.5);
    let nk = spread_vec(&mut rng, width, 0.3);
    let nq = spread_vec(&mut rng, width, 0.3);
    let nc = spread_vec(&mut rng, width, 0.3);
    let (mut gated, mut normed) = (vec![0f32; width], vec![0f32; width]);
    for b in 0..branches {
        let (lo, hi) = (b * hidden, (b + 1) * hidden);
        let kn = zero_centered_rms_ref(&keys[lo..hi], &nk[lo..hi], eps);
        let qn = zero_centered_rms_ref(&hyper[lo..hi], &nq[lo..hi], eps);
        let dot = kn.iter().zip(&qn).map(|(k, q)| k * q).sum::<f32>();
        let d = f64::from(dot / (hidden as f32).sqrt());
        let shaped = d.abs().max(1e-6).sqrt().copysign(d);
        let g = (1.0 / (1.0 + (-shaped).exp())) as f32;
        for (out, v) in gated[lo..hi].iter_mut().zip(&value) {
            *out = g * v;
        }
        normed[lo..hi].copy_from_slice(&zero_centered_rms_ref(&gated[lo..hi], &nc[lo..hi], eps));
    }
    let up = |v: &[f32]| testkit::upload_f32(&ctx, v);
    let (keys_d, hyper_d, value_d) = (up(&keys), up(&hyper), up(&value));
    let (nk_d, nq_d, nc_d) = (up(&nk), up(&nq), up(&nc));
    let gated_d = testkit::upload_filled(&ctx, 0xff, width * 4);
    let normed_d = testkit::upload_filled(&ctx, 0xff, width * 4);
    let width_bytes = width * 4;
    ctx.ple_gate(
        &stream,
        PleGateCall {
            keys: byte_range(&keys_d, 0, width_bytes),
            hyper: byte_range(&hyper_d, 0, width_bytes),
            value: byte_range(&value_d, 0, hidden * 4),
            norm_key: byte_range(&nk_d, 0, width_bytes),
            norm_query: byte_range(&nq_d, 0, width_bytes),
            norm_conv: byte_range(&nc_d, 0, width_bytes),
            gated: byte_range(&gated_d, 0, width_bytes),
            normed: byte_range(&normed_d, 0, width_bytes),
            eps,
            branches,
            hidden,
        },
    )
    .expect("gate");
    stream.synchronize().expect("drain");
    let got_gated = testkit::floats(&testkit::read_bytes(&ctx, &gated_d, width * 4));
    let got_normed = testkit::floats(&testkit::read_bytes(&ctx, &normed_d, width * 4));
    for i in 0..width {
        assert!(
            close(got_gated[i], gated[i]),
            "gated {i}: {} against {}",
            got_gated[i],
            gated[i]
        );
        assert!(
            close(got_normed[i], normed[i]),
            "normed {i}: {} against {}",
            got_normed[i],
            normed[i]
        );
    }
}

#[test]
fn the_convolution_and_its_ring_follow_the_host_over_three_tokens() {
    if !testkit::device_present("ple conv") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (width, conv_kernel, ngram) = (96usize, 4usize, 3usize);
    let (taps, stride) = (conv_kernel - 1, (conv_kernel - 1) * ngram);
    let mut rng = testkit::Rng::new(23);
    let conv = spread_vec(&mut rng, width * conv_kernel, 0.7);
    let mut ring = spread_vec(&mut rng, width * stride, 1.0);
    let conv_d = testkit::upload_f32(&ctx, &conv);
    let ring_d = testkit::upload_f32(&ctx, &ring);
    let out_d = testkit::upload_filled(&ctx, 0xff, width * 4);
    for token in 0..3 {
        let gated = spread_vec(&mut rng, width, 1.0);
        let normed = spread_vec(&mut rng, width, 1.0);
        let mut want = vec![0f32; width];
        for c in 0..width {
            let kernel = &conv[c * conv_kernel..(c + 1) * conv_kernel];
            let slot = &mut ring[c * stride..(c + 1) * stride];
            let mut a = kernel[taps] * normed[c];
            for (k, w) in kernel[..taps].iter().enumerate() {
                a += w * slot[k * ngram];
            }
            let sigmoid = 1.0 / (1.0 + (-a).exp());
            want[c] = gated[c] + a * sigmoid;
            slot.copy_within(1.., 0);
            slot[stride - 1] = normed[c];
        }
        let gated_d = testkit::upload_f32(&ctx, &gated);
        let normed_d = testkit::upload_f32(&ctx, &normed);
        ctx.ple_conv(
            &stream,
            PleConvCall {
                gated: gated_d.range(0, width * 4).expect("gated"),
                normed: normed_d.range(0, width * 4).expect("normed"),
                conv: conv_d.range(0, conv.len() * 4).expect("conv"),
                ring: ring_d.range(0, ring.len() * 4).expect("ring"),
                out: out_d.range(0, width * 4).expect("out"),
                width,
                conv_kernel,
                ngram,
            },
        )
        .expect("conv");
        stream.synchronize().expect("drain");
        let got = testkit::floats(&testkit::read_bytes(&ctx, &out_d, width * 4));
        for c in 0..width {
            assert!(
                close(got[c], want[c]),
                "token {token} channel {c}: {} against {}",
                got[c],
                want[c]
            );
        }
        let got_ring = testkit::floats(&testkit::read_bytes(&ctx, &ring_d, ring.len() * 4));
        assert_eq!(got_ring, ring, "the ring after token {token}");
    }
}

#[test]
fn a_short_range_is_refused_by_name_before_any_native_call() {
    if !testkit::device_present("ple refusal") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let small = testkit::upload_filled(&ctx, 0, 64);
    let r = small.range(0, 64).expect("range");
    let error = ctx
        .ple_conv(
            &stream,
            PleConvCall {
                gated: r,
                normed: r,
                conv: r,
                ring: r,
                out: r,
                width: 64,
                conv_kernel: 4,
                ngram: 3,
            },
        )
        .expect_err("every range is short");
    assert!(
        matches!(
            &error,
            EngError::BadRequest(text)
                if text.as_str() == "the CUDA gated range holds 64 bytes but the call needs 256"
        ),
        "{error:?}"
    );
}

/// Every range is large enough and aligned. The range `out` has its first byte halfway through
/// `gated`. The report names the pair later name first, as `all_apart` visits it.
#[test]
fn an_overlapping_written_range_is_refused_by_name_before_any_native_call() {
    if !testkit::device_present("ple overlap refusal") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (width, conv_kernel, ngram) = (64usize, 4usize, 3usize);
    let conv_bytes = width * conv_kernel * 4;
    let ring_bytes = width * (conv_kernel - 1) * ngram * 4;
    let normed = testkit::upload_filled(&ctx, 0, width * 4);
    let shared = testkit::upload_filled(&ctx, 0, 2 * width * 4);
    let weights = testkit::upload_filled(&ctx, 0, conv_bytes + ring_bytes);
    let error = ctx
        .ple_conv(
            &stream,
            PleConvCall {
                gated: byte_range(&shared, 0, width * 4),
                normed: byte_range(&normed, 0, width * 4),
                conv: byte_range(&weights, 0, conv_bytes),
                ring: byte_range(&weights, conv_bytes, ring_bytes),
                out: byte_range(&shared, width * 2, width * 4),
                width,
                conv_kernel,
                ngram,
            },
        )
        .expect_err("out shares bytes with gated");
    assert!(
        matches!(
            &error,
            EngError::BadRequest(text) if text.as_str() == "the CUDA out and gated ranges overlap"
        ),
        "{error:?}"
    );
}

mod the_shared_block {
    //! The composition the shared step runs. The rows decode, and the two projections run over the
    //! whole chunk. Every token gates against its own streams and advances the ring in order.
    use super::*;
    use crate::family::step::input_rows::NgramBlock;
    use crate::kernels::cuda::resident::dense_gemv::DenseDtype;

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// One IQ4_NL block of 32 values: a scale and sixteen bytes of two nibbles each.
    fn iq4_block(rng: &mut testkit::Rng) -> Vec<u8> {
        let mut block = testkit::f16_bits(0.05 + spread(rng, 0.02).abs())
            .to_le_bytes()
            .to_vec();
        for _ in 0..16 {
            let low = (spread(rng, 8.0) as i32 + 8) as u8;
            let high = (spread(rng, 8.0) as i32 + 8) as u8;
            block.push(low | (high << 4));
        }
        block
    }

    /// The block folds a chunk of tokens exactly as the host arithmetic does, ring included. The
    /// rows decode, and the two projections run over the whole chunk. Every token gates against its
    /// own streams and advances the ring in order.
    #[test]
    fn the_block_folds_a_chunk_like_the_host_step() {
        if !testkit::device_present("ngram block") {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        // The stream width is a multiple of 32, which the shared row add folds in.
        let (branches, hidden, row_dim, rows_per_token, conv_kernel, ngram, tokens) =
            (2usize, 16usize, 32usize, 2usize, 3usize, 2usize, 3usize);
        let (width, embed) = (branches * hidden, rows_per_token * row_dim);
        let (eps, scale) = (1e-6f32, 0.5f32);
        let stride = (conv_kernel - 1) * ngram;
        let ring_len = width * stride;
        let mut rng = testkit::Rng::new(23);

        let mut raw = Vec::new();
        for _ in 0..tokens * rows_per_token {
            raw.extend_from_slice(&iq4_block(&mut rng));
        }
        let decoded: Vec<f32> = dequantize(GgufType::Iq4Nl, &raw)
            .expect("host decode")
            .iter()
            .map(|v| v * scale)
            .collect();

        let key = spread_vec(&mut rng, width * embed, 0.2);
        let value_w = spread_vec(&mut rng, hidden * embed, 0.2);
        let norm_key = spread_vec(&mut rng, width, 0.3);
        let norm_query = spread_vec(&mut rng, width, 0.3);
        let norm_conv = spread_vec(&mut rng, width, 0.3);
        let conv = spread_vec(&mut rng, width * conv_kernel, 0.5);
        let streams = spread_vec(&mut rng, tokens * width, 1.0);

        // The host reference, token by token, with the ring advancing.
        let mut ring = vec![0f32; ring_len];
        let mut want = Vec::with_capacity(tokens * width);
        for token in 0..tokens {
            let emb = &decoded[token * embed..(token + 1) * embed];
            let keys: Vec<f32> = (0..width)
                .map(|f| {
                    key[f * embed..(f + 1) * embed]
                        .iter()
                        .zip(emb)
                        .map(|(w, x)| w * x)
                        .sum()
                })
                .collect();
            let value: Vec<f32> = (0..hidden)
                .map(|f| {
                    value_w[f * embed..(f + 1) * embed]
                        .iter()
                        .zip(emb)
                        .map(|(w, x)| w * x)
                        .sum()
                })
                .collect();
            let hyper = &streams[token * width..(token + 1) * width];
            let (mut gated, mut normed) = (vec![0f32; width], vec![0f32; width]);
            for b in 0..branches {
                let (lo, hi) = (b * hidden, (b + 1) * hidden);
                let kn = zero_centered_rms_ref(&keys[lo..hi], &norm_key[lo..hi], eps);
                let qn = zero_centered_rms_ref(&hyper[lo..hi], &norm_query[lo..hi], eps);
                let dot: f32 = kn.iter().zip(&qn).map(|(k, q)| k * q).sum();
                let d = f64::from(dot / (hidden as f32).sqrt());
                let shaped = d.abs().max(1e-6).sqrt().copysign(d);
                let g = (1.0 / (1.0 + (-shaped).exp())) as f32;
                for (out, v) in gated[lo..hi].iter_mut().zip(&value) {
                    *out = g * v;
                }
                normed[lo..hi].copy_from_slice(&zero_centered_rms_ref(
                    &gated[lo..hi],
                    &norm_conv[lo..hi],
                    eps,
                ));
            }
            let taps = conv_kernel - 1;
            let mut out = vec![0f32; width];
            for c in 0..width {
                let kernel = &conv[c * conv_kernel..(c + 1) * conv_kernel];
                let mut a = kernel[taps] * normed[c];
                for (k, w) in kernel[..taps].iter().enumerate() {
                    a += w * ring[c * stride + k * ngram];
                }
                out[c] = gated[c] + silu(a);
            }
            let mut next_ring = vec![0f32; ring_len];
            for c in 0..width {
                let old = &ring[c * stride..(c + 1) * stride];
                let slot = &mut next_ring[c * stride..(c + 1) * stride];
                slot[..stride - 1].copy_from_slice(&old[1..]);
                slot[stride - 1] = normed[c];
            }
            ring = next_ring;
            for (s, o) in hyper.iter().zip(&out) {
                want.push(s + o);
            }
        }

        const GUARD: usize = 256;
        let guarded = |bytes: &[u8]| {
            let mut buf = vec![0xaau8; GUARD];
            buf.extend_from_slice(bytes);
            buf.resize(buf.len() + GUARD, 0xaa);
            ctx.upload(&buf).expect("guarded upload")
        };
        let guarded_filled = |fill: u8, len: usize| guarded(&vec![fill; len]);
        let assert_guards = |buf: &crate::kernels::cuda::DeviceBuffer, len: usize, what: &str| {
            let all = testkit::read_bytes(&ctx, buf, GUARD + len + GUARD);
            assert!(
                all[..GUARD].iter().all(|&b| b == 0xaa),
                "{what} leading guard"
            );
            assert!(
                all[GUARD + len..].iter().all(|&b| b == 0xaa),
                "{what} trailing guard"
            );
            all
        };

        let up = |v: &[f32]| testkit::upload_f32(&ctx, v);
        let raw_d = guarded(&raw);
        let (key_d, value_d) = (up(&key), up(&value_w));
        let (nk_d, nq_d, nc_d, conv_d) =
            (up(&norm_key), up(&norm_query), up(&norm_conv), up(&conv));
        let cur_d = up(&streams);
        let next_d = testkit::upload_filled(&ctx, 0xff, tokens * width * 4);
        let rows_d = guarded_filled(0xff, tokens * embed * 4);
        let keys_d = guarded_filled(0xff, tokens * width * 4);
        let projected_d = guarded_filled(0xff, tokens * hidden * 4);
        let gated_d = guarded_filled(0xff, width * 4);
        let normed_d = guarded_filled(0xff, width * 4);
        let update_d = guarded_filled(0xff, tokens * width * 4);
        let ring_d = guarded_filled(0, ring_len * 4);

        let row_bytes = raw.len() / (tokens * rows_per_token);
        let block = NgramBlock {
            branches,
            hidden,
            embed,
            rows_per_token,
            row_dim,
            row_bytes,
            conv_kernel,
            ngram,
            eps,
            scale,
            key_dtype: DenseDtype::F32,
            value_dtype: DenseDtype::F32,
            key: key_d.range(0, key.len() * 4).expect("key"),
            value: value_d.range(0, value_w.len() * 4).expect("value"),
            norm_key: nk_d.range(0, width * 4).expect("norm key"),
            norm_query: nq_d.range(0, width * 4).expect("norm query"),
            norm_conv: nc_d.range(0, width * 4).expect("norm conv"),
            conv: conv_d.range(0, conv.len() * 4).expect("conv"),
            raw: raw_d.range(GUARD, raw.len()).expect("raw range"),
            rows: rows_d.range(GUARD, tokens * embed * 4).expect("rows range"),
            keys: keys_d.range(GUARD, tokens * width * 4).expect("keys range"),
            projected: projected_d
                .range(GUARD, tokens * hidden * 4)
                .expect("projected range"),
            gated: gated_d.range(GUARD, width * 4).expect("gated range"),
            normed: normed_d.range(GUARD, width * 4).expect("normed range"),
            update: update_d
                .range(GUARD, tokens * width * 4)
                .expect("update range"),
            ring: ring_d.range(GUARD, ring_len * 4).expect("ring range"),
        };
        assert_eq!(block.ring_len().expect("ring"), ring_len);
        block.check().expect("check");
        // What a step charges to its workspace: the stored rows, the decoded rows, the keys, the
        // value, the update and the two single-token scratch rows.
        let floats = |count: usize| (count * 4) as u64;
        let want_workspace = (tokens * rows_per_token * row_bytes) as u64
            + floats(tokens * embed)
            + floats(tokens * width)
            + floats(tokens * hidden)
            + floats(tokens * width)
            + floats(width)
            + floats(width);
        assert_eq!(
            block.workspace_bytes(tokens).expect("workspace"),
            want_workspace
        );
        block.project(&ctx, &stream, tokens).expect("project");
        block
            .fold(
                &ctx,
                &stream,
                cur_d.range(0, tokens * width * 4).expect("cur"),
                next_d.range(0, tokens * width * 4).expect("next"),
                tokens,
            )
            .expect("fold");
        stream.synchronize().expect("drain");

        let got = testkit::floats(&testkit::read_bytes(&ctx, &next_d, tokens * width * 4));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(close(*g, *w), "stream {i}: {g} against {w}");
        }
        let _ = assert_guards(&raw_d, raw.len(), "raw");
        let _ = assert_guards(&rows_d, tokens * embed * 4, "rows");
        let _ = assert_guards(&keys_d, tokens * width * 4, "keys");
        let _ = assert_guards(&projected_d, tokens * hidden * 4, "projected");
        let _ = assert_guards(&gated_d, width * 4, "gated");
        let _ = assert_guards(&normed_d, width * 4, "normed");
        let _ = assert_guards(&update_d, tokens * width * 4, "update");
        let ring_all = assert_guards(&ring_d, ring_len * 4, "ring");
        let got_ring = testkit::floats(&ring_all[GUARD..GUARD + ring_len * 4]);
        for (i, (g, w)) in got_ring.iter().zip(&ring).enumerate() {
            assert!(close(*g, *w), "ring {i}: {g} against {w}");
        }
    }
}
