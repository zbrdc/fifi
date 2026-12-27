//! Device parity and M4 Max timing tests for `native/tail_reduce.metal` against f64 host math.

use std::time::Instant;

use super::{ROW_SCORE_BYTES, SHORTLIST_K, TailScratch};
use crate::EngError;
use crate::family::scoring::{CompactRow, TopLogprob, assert_compact_row_close};
use crate::kernels::metal::testkit::f32_bytes;
use crate::kernels::metal::{DeviceBuffer, DeviceRange, MetalContext};

fn full(buf: &DeviceBuffer) -> DeviceRange<'_> {
    buf.range(0, buf.bytes()).expect("full buffer range")
}

fn host_row_score_f64(row: &[f32], n: usize, selected: u32) -> CompactRow {
    let mut items: Vec<(u32, f64)> = row[..n]
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i as u32, f64::from(v)))
        .collect();
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_v = items[0].1;
    let z: f64 = items.iter().map(|&(_, v)| (v - max_v).exp()).sum();
    let log_z = z.ln();
    let entropy: f64 = items
        .iter()
        .map(|&(_, v)| {
            let lp = (v - max_v) - log_z;
            -lp.exp() * lp
        })
        .sum();
    let selected_logprob = (f64::from(row[selected as usize]) - max_v) - log_z;
    let top = items
        .iter()
        .take(5)
        .map(|&(token, v)| TopLogprob {
            token,
            logprob: (v - max_v) - log_z,
        })
        .collect();
    CompactRow {
        selected_logprob,
        entropy: entropy.max(0.0),
        argmax: items[0].0,
        runner_up: items[1].0,
        margin: items[0].1 - f64::from(row[selected as usize]),
        top,
    }
}

fn host_argmax(logits: &[f32]) -> Result<u32, ()> {
    let mut best_id = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(());
        }
        if v > best_v {
            best_v = v;
            best_id = i as u32;
        }
    }
    Ok(best_id)
}

fn host_shortlist(logits: &[f32], mask: Option<&[u32]>) -> Result<Vec<(u32, f32)>, ()> {
    let mut items = Vec::new();
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(());
        }
        if let Some(words) = mask
            && (words[i >> 5] & (1u32 << (i & 31))) == 0
        {
            continue;
        }
        items.push((i as u32, v));
    }
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items.truncate(SHORTLIST_K);
    Ok(items)
}

#[test]
fn metal_argmax_matches_host_handles_ties_and_rejects_non_finite() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let mut logits: Vec<f32> = (0..1031)
        .map(|i| (((i * 29 + 7) % 101) as f32) * 0.125 - 6.0)
        .collect();
    // Exact tie: lowest id (42) must win over 999.
    logits[42] = 9.5;
    logits[999] = 9.5;
    let d_logits = ctx.upload(&f32_bytes(&logits)).unwrap();
    assert_eq!(ctx.argmax_f32(full(&d_logits), logits.len()).unwrap(), 42);
    assert_eq!(host_argmax(&logits).unwrap(), 42);

    logits[77] = f32::NAN;
    let d_nan = ctx.upload(&f32_bytes(&logits)).unwrap();
    assert!(matches!(
        ctx.argmax_f32(full(&d_nan), logits.len()),
        Err(EngError::ModelOutput(_))
    ));
}

#[test]
fn metal_shortlist_masked_and_mass_match_host_f64() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let n = 1029usize;
    let mut logits: Vec<f32> = (0..n)
        .map(|i| (((i * 37 + 13) % 97) as f32) * 0.125 - 6.0)
        .collect();
    logits[11] = 7.25;
    logits[500] = 7.25;
    let mut mask = vec![0u32; n.div_ceil(32)];
    for id in [1, 7, 11, 15, 29, 31, 500, 1024, 1028] {
        mask[id >> 5] |= 1u32 << (id & 31);
    }
    let mask_bytes: Vec<u8> = mask.iter().flat_map(|w| w.to_le_bytes()).collect();
    let d_mask = ctx.upload(&mask_bytes).unwrap();

    let inv_temp = (1.0f64 / 0.85f64) as f32;
    // Poison at a masked-out token (NaN, +inf, -inf) must fail closed on both unmasked and masked.
    for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        logits[3] = poison;
        let d_poison = ctx.upload(&f32_bytes(&logits)).unwrap();
        assert!(matches!(
            ctx.shortlist_f32(full(&d_poison), None, n),
            Err(EngError::ModelOutput(_))
        ));
        assert!(matches!(
            ctx.shortlist_f32(full(&d_poison), Some(full(&d_mask)), n),
            Err(EngError::ModelOutput(_))
        ));
        assert!(matches!(
            ctx.shortlist_with_mass_f32(full(&d_poison), Some(full(&d_mask)), n, inv_temp),
            Err(EngError::ModelOutput(_))
        ));
    }
    // Invalid inv_temp must fail before launch.
    logits[3] = -1.25;
    let d_clean = ctx.upload(&f32_bytes(&logits)).unwrap();
    assert!(matches!(
        ctx.shortlist_with_mass_f32(full(&d_clean), Some(full(&d_mask)), n, 0.0),
        Err(EngError::BadRequest(_))
    ));
    // Clean masked shortlist matches host tie-breaking and mass.
    let (got, got_mass) = ctx
        .shortlist_with_mass_f32(full(&d_clean), Some(full(&d_mask)), n, inv_temp)
        .unwrap();
    let want = host_shortlist(&logits, Some(&mask)).unwrap();
    assert_eq!(got, want);
    let max_v = f64::from(want[0].1);
    let want_mass: f64 = [1, 7, 11, 15, 29, 31, 500, 1024, 1028]
        .iter()
        .map(|&id| ((f64::from(logits[id]) - max_v) * f64::from(inv_temp)).exp())
        .sum();
    let rel_err = (got_mass - want_mass).abs() / want_mass.max(1e-12);
    assert!(
        rel_err < 1e-5,
        "got={got_mass} want={want_mass} rel={rel_err}"
    );

    // Unmasked valid vector (no NaN) matches full top-20 and mass.
    let (got_u, got_mass_u) = ctx
        .shortlist_with_mass_f32(full(&d_clean), None, n, inv_temp)
        .unwrap();
    let want_u = host_shortlist(&logits, None).unwrap();
    assert_eq!(got_u, want_u);
    let max_u = f64::from(want_u[0].1);
    let want_mass_u: f64 = logits
        .iter()
        .map(|&v| ((f64::from(v) - max_u) * f64::from(inv_temp)).exp())
        .sum();
    let rel_u = (got_mass_u - want_mass_u).abs() / want_mass_u.max(1e-12);
    assert!(
        rel_u < 1e-5,
        "got={got_mass_u} want={want_mass_u} rel={rel_u}"
    );
}

#[test]
fn metal_tail_scratch_masked_shortlist_grows_and_matches_host() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let mut scratch = TailScratch::new(&ctx).unwrap();
    let inv_temp = (1.0f64 / 0.8f64) as f32;

    // Small vocab first, then larger vocab to exercise lazy buffer growth and reuse.
    for (n, allowed) in [
        (128usize, vec![2usize, 5, 31, 64, 127]),
        (1029usize, vec![1, 7, 11, 15, 29, 31, 500, 1024, 1028]),
    ] {
        let mut logits: Vec<f32> = (0..n)
            .map(|i| (((i * 37 + 13) % 97) as f32) * 0.125 - 6.0)
            .collect();
        if n > 500 {
            logits[11] = 7.25;
            logits[500] = 7.25;
        }
        let mut mask = vec![0u32; n.div_ceil(32)];
        for &id in &allowed {
            mask[id >> 5] |= 1u32 << (id & 31);
        }
        let d_logits = ctx.upload(&f32_bytes(&logits)).unwrap();

        let mut frame = ctx.frame();
        scratch
            .encode_shortlist_masked(&ctx, &mut frame, full(&d_logits), &mask, n, true, inv_temp)
            .unwrap();
        frame.drain().unwrap();
        let (got, got_mass) = scratch.read_shortlist_with_mass(n).unwrap();
        let want = host_shortlist(&logits, Some(&mask)).unwrap();
        assert_eq!(got, want, "n={n}");
        let max_v = f64::from(want[0].1);
        let want_mass: f64 = allowed
            .iter()
            .map(|&id| ((f64::from(logits[id]) - max_v) * f64::from(inv_temp)).exp())
            .sum();
        let rel = (got_mass - want_mass).abs() / want_mass.max(1e-12);
        assert!(
            rel < 1e-5,
            "n={n}: got={got_mass} want={want_mass} rel={rel}"
        );

        // Closed draw (with_mass = false) reuses the grown buffer cleanly.
        let mut frame = ctx.frame();
        scratch
            .encode_shortlist_masked(&ctx, &mut frame, full(&d_logits), &mask, n, false, 1.0)
            .unwrap();
        frame.drain().unwrap();
        assert_eq!(scratch.read_shortlist(n).unwrap(), want, "closed n={n}");

        // Short bitmask fails before encoding.
        let mut bad_frame = ctx.frame();
        assert!(matches!(
            scratch.encode_shortlist_masked(
                &ctx,
                &mut bad_frame,
                full(&d_logits),
                &mask[..mask.len() - 1],
                n,
                false,
                1.0,
            ),
            Err(EngError::BadRequest(_))
        ));
        bad_frame.drain().unwrap();
    }

    // All-masked empty shortlist and >= 20 allowed tokens (no EMPTY_ID trailer).
    let n = 64usize;
    let logits: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
    let d_logits = ctx.upload(&f32_bytes(&logits)).unwrap();
    for mask in [vec![0u32; 2], vec![0x00ff_ffffu32, 0x0000_00ffu32]] {
        let mut frame = ctx.frame();
        scratch
            .encode_shortlist_masked(&ctx, &mut frame, full(&d_logits), &mask, n, false, 1.0)
            .unwrap();
        frame.drain().unwrap();
        assert_eq!(
            scratch.read_shortlist(n).unwrap(),
            host_shortlist(&logits, Some(&mask)).unwrap()
        );
    }
}

#[test]
#[ignore]
fn metal_batched_lm_head_microbenchmark() {
    use crate::kernels::metal::resident::dense_gemv::DenseGemvShape as MetalDenseGemvShape;
    use crate::kernels::metal::resident::gguf_matvec::{GgufMatvecCall, MetalQuantType};
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let vocab = 248_320usize;
    let k = 2_048usize;
    let batch = 64usize;
    let w_bytes = MetalQuantType::Q80
        .weight_bytes(vocab, k)
        .expect("weight bytes");
    let w = ctx.allocate(w_bytes).expect("weight buf");
    let x = ctx.allocate(batch * k * 4).expect("x buf");
    let mut scratch = TailScratch::new(&ctx).expect("tail scratch");
    let tile_cap = scratch
        .ensure_row_score_batch(&ctx, vocab, batch)
        .expect("batch scratch");
    assert_eq!(tile_cap, batch, "64 rows fit within 64 MiB logits budget");
    let sel: Vec<u32> = (0..batch).map(|i| (i * 17 + 1) as u32).collect();
    let y1 = ctx.allocate(vocab * 4).expect("y1 buf");
    let single_sel = ctx.upload(&1u32.to_le_bytes()).expect("sel1");
    let single_out = ctx.allocate(ROW_SCORE_BYTES).expect("out1");

    // Warmup both paths.
    for _ in 0..2 {
        let mut frame = ctx.frame();
        frame
            .gguf_matvec(GgufMatvecCall {
                shape: MetalDenseGemvShape {
                    m: 1,
                    rows: vocab,
                    cols: k,
                    ld_x: k,
                    ld_y: vocab,
                },
                quant: MetalQuantType::Q80,
                w: full(&w),
                x: x.range(0, k * 4).expect("x0"),
                y: full(&y1),
            })
            .expect("warmup serial matvec");
        frame
            .row_score_batch_f32(
                full(&y1),
                full(&single_sel),
                full(&single_out),
                vocab,
                vocab,
                1,
                None,
            )
            .expect("warmup serial score");
        frame.drain().expect("warmup serial drain");
        let _ = single_out
            .read(0, ROW_SCORE_BYTES)
            .expect("warmup serial read");
    }
    let t0 = Instant::now();
    for i in 0..batch {
        let mut frame = ctx.frame();
        frame
            .gguf_matvec(GgufMatvecCall {
                shape: MetalDenseGemvShape {
                    m: 1,
                    rows: vocab,
                    cols: k,
                    ld_x: k,
                    ld_y: vocab,
                },
                quant: MetalQuantType::Q80,
                w: full(&w),
                x: x.range(i * k * 4, k * 4).expect("xi"),
                y: full(&y1),
            })
            .expect("serial matvec");
        frame
            .row_score_batch_f32(
                full(&y1),
                full(&single_sel),
                full(&single_out),
                vocab,
                vocab,
                1,
                None,
            )
            .expect("serial score");
        frame.drain().expect("serial drain");
        let _ = single_out.read(0, ROW_SCORE_BYTES).expect("serial read");
    }
    let serial_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Warmup + measure batched MMA64X64 path (1 matvec + 1 row_score_batch_f32 + 1 drain).
    for _ in 0..2 {
        let mut frame = ctx.frame();
        frame
            .gguf_matvec(GgufMatvecCall {
                shape: MetalDenseGemvShape {
                    m: batch,
                    rows: vocab,
                    cols: k,
                    ld_x: k,
                    ld_y: vocab,
                },
                quant: MetalQuantType::Q80,
                w: full(&w),
                x: full(&x),
                y: full(scratch.batch_logits().expect("batch logits")),
            })
            .expect("warmup batch matvec");
        scratch
            .encode_row_score_batch(&mut frame, &sel, vocab, vocab, None)
            .expect("warmup batch score");
        frame.drain().expect("warmup batch drain");
        let _ = scratch
            .read_row_score_batch(batch, vocab)
            .expect("warmup batch read");
    }
    let iters = 5usize;
    let t1 = Instant::now();
    for _ in 0..iters {
        let mut frame = ctx.frame();
        frame
            .gguf_matvec(GgufMatvecCall {
                shape: MetalDenseGemvShape {
                    m: batch,
                    rows: vocab,
                    cols: k,
                    ld_x: k,
                    ld_y: vocab,
                },
                quant: MetalQuantType::Q80,
                w: full(&w),
                x: full(&x),
                y: full(scratch.batch_logits().expect("batch logits")),
            })
            .expect("batch matvec");
        scratch
            .encode_row_score_batch(&mut frame, &sel, vocab, vocab, None)
            .expect("batch score");
        frame.drain().expect("batch drain");
        let _ = scratch
            .read_row_score_batch(batch, vocab)
            .expect("batch read");
    }
    let batch_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
    println!(
        "metal_lm_head_score q8_0 vocab={vocab} k={k} batch={batch}: serial={serial_ms:.2}ms batch={batch_ms:.2}ms speedup={:.2}x",
        serial_ms / batch_ms
    );
}

#[test]
fn metal_row_score_batch_matches_host_and_rejects_invalid_inputs() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let n = 517usize;
    let ld = 528usize;
    let count = 17usize;
    let mut rows = vec![f32::NEG_INFINITY; (count - 1) * ld + n];
    let mut selected = Vec::with_capacity(count);
    for r in 0..count {
        for c in 0..n {
            rows[r * ld + c] = if (c + r) % 13 == 0 {
                f32::NEG_INFINITY
            } else {
                (((c * 31 + r * 17 + 5) % 89) as f32) * 0.125 - 5.5
            };
        }
        let mut sel = (r * 23 + 1) % n;
        if rows[r * ld + sel].is_infinite() {
            sel = (sel + 1) % n;
        }
        selected.push(sel as u32);
    }
    assert_eq!(ROW_SCORE_BYTES, 60);
    let d_rows = ctx.upload(&f32_bytes(&rows)).unwrap();
    let got = ctx
        .row_score_batch_f32(full(&d_rows), &selected, n, ld)
        .unwrap();
    assert_eq!(got.len(), count);
    for (r, &sel) in selected.iter().enumerate() {
        let want = host_row_score_f64(&rows[r * ld..r * ld + n], n, sel);
        assert_compact_row_close(&got[r], &want);
    }

    // Masked selected token -> status 4 error; n < 2 and OOB selected rejected before launch.
    let mut bad_sel = selected.clone();
    bad_sel[0] = 0; // (0 + 0) % 13 == 0 -> -inf
    assert!(matches!(
        ctx.row_score_batch_f32(full(&d_rows), &bad_sel, n, ld),
        Err(EngError::BadRequest(_))
    ));
    let mut oob_sel = selected.clone();
    oob_sel[0] = n as u32;
    assert!(matches!(
        ctx.row_score_batch_f32(full(&d_rows), &oob_sel, n, ld),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.row_score_batch_f32(full(&d_rows), &[0], 1, 1),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn metal_row_score_online_handles_softcap_increasing_and_extremes() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let n = 4_099usize;
    let mut rows = vec![0.0f32; 4 * n];
    // Row 0: strictly increasing slope 0.001 (exercises frequent online rescaling).
    for (j, slot) in rows.iter_mut().enumerate().take(n) {
        *slot = j as f32 * 0.001 - 2.0;
    }
    // Row 1: gentle slope 1e-4 with ties and -inf holes.
    for j in 0..n {
        rows[n + j] = if j % 17 == 0 {
            f32::NEG_INFINITY
        } else {
            (j / 3) as f32 * 1e-4
        };
    }
    // Row 2: extreme dynamic range (> 50 cutoff and subnormal-free gap).
    rows[2 * n..3 * n].fill(-1e30);
    rows[2 * n + 11] = 1e30;
    rows[2 * n + 12] = 1e30;
    rows[2 * n + 13] = 1e30 - 1e20;
    // Row 3: values spanning softcap linear, exp, and saturation regimes (plus -0.0).
    for j in 0..n {
        rows[3 * n + j] = (j as f32 - 2_048.0) * 0.25;
    }
    rows[3 * n + 7] = -0.0;
    let sel = [4_000u32, 4_098u32, 12u32, 3_000u32];
    let d_rows = ctx.upload(&f32_bytes(&rows)).unwrap();
    let got = ctx.row_score_batch_f32(full(&d_rows), &sel, n, n).unwrap();
    for (r, &s) in sel.iter().enumerate() {
        let want = host_row_score_f64(&rows[r * n..(r + 1) * n], n, s);
        assert_compact_row_close(&got[r], &want);
    }

    // Fused softcap matches standalone softcap_in_place + row_score_batch_f32 (and host f64).
    use crate::kernels::metal::resident::softcap::SoftcapCall;
    let cap = 30.0f32;
    let got_cap = ctx
        .row_score_batch_f32_capped(full(&d_rows), &sel, n, n, Some(cap))
        .unwrap();
    let d_capped = ctx.upload(&f32_bytes(&rows)).unwrap();
    {
        let mut frame = ctx.frame();
        frame
            .softcap_in_place(SoftcapCall {
                x: full(&d_capped),
                n: 4 * n,
                cap,
            })
            .unwrap();
        frame.drain().unwrap();
    }
    let sep_cap = ctx
        .row_score_batch_f32(full(&d_capped), &sel, n, n)
        .unwrap();
    let capped_raw = d_capped.read(0, 4 * n * 4).unwrap();
    let capped_host: Vec<f32> = capped_raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    for (r, &s) in sel.iter().enumerate() {
        assert_eq!(got_cap[r].argmax, sep_cap[r].argmax, "row {r} fused argmax");
        assert_eq!(
            got_cap[r].runner_up, sep_cap[r].runner_up,
            "row {r} fused runner_up"
        );
        let want = host_row_score_f64(&capped_host[r * n..(r + 1) * n], n, s);
        assert_compact_row_close(&got_cap[r], &want);
    }
    assert!(matches!(
        ctx.row_score_batch_f32_capped(full(&d_rows), &sel, n, n, Some(0.0)),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        ctx.row_score_batch_f32_capped(full(&d_rows), &sel, n, n, Some(f32::NAN)),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn metal_logit_mask_masks_disallowed_ids_in_place() {
    let Ok(ctx) = MetalContext::new() else {
        return;
    };
    let n = 100usize;
    let logits: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 5.0).collect();
    let allowed = [0usize, 5, 31, 32, 63, 99];
    let mut mask = vec![0u32; n.div_ceil(32)];
    for &id in &allowed {
        mask[id >> 5] |= 1u32 << (id & 31);
    }
    let mask_bytes: Vec<u8> = mask.iter().flat_map(|w| w.to_le_bytes()).collect();
    let d_logits = ctx.upload(&f32_bytes(&logits)).unwrap();
    let d_mask = ctx.upload(&mask_bytes).unwrap();
    let mut frame = ctx.frame();
    frame
        .logit_mask_f32(full(&d_logits), full(&d_mask), n)
        .unwrap();
    frame.drain().unwrap();
    let raw = d_logits.read(0, n * 4).unwrap();
    let got: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    for (id, &val) in got.iter().enumerate() {
        let want = if allowed.contains(&id) {
            logits[id]
        } else {
            f32::NEG_INFINITY
        };
        assert_eq!(val.to_bits(), want.to_bits(), "id={id}");
    }
}

#[test]
#[ignore = "Metal GPU timing characterization; run explicitly on Apple Silicon"]
fn metal_tail_reduce_248k_timing_probe() {
    let ctx = MetalContext::new().expect("Metal context");
    let n = 248_320usize;
    let logits: Vec<f32> = (0..n)
        .map(|i| (((i * 29 + 7) % 101) as f32) * 0.125 - 6.0)
        .collect();
    let d_logits = ctx.upload(&f32_bytes(&logits)).unwrap();
    // Warm up pipeline compilation.
    let _ = ctx.argmax_f32(full(&d_logits), n).unwrap();
    let _ = ctx.shortlist_f32(full(&d_logits), None, n).unwrap();

    let iters = 200usize;
    let t0 = Instant::now();
    let mut acc = 0u32;
    for _ in 0..iters {
        acc ^= ctx.argmax_f32(full(&d_logits), n).unwrap();
    }
    let gpu_argmax_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t1 = Instant::now();
    let mut cpu_acc = 0u32;
    for _ in 0..iters {
        cpu_acc ^= host_argmax(&logits).unwrap();
    }
    let cpu_argmax_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t2 = Instant::now();
    for _ in 0..iters {
        let s = ctx.shortlist_f32(full(&d_logits), None, n).unwrap();
        acc ^= s[0].0;
    }
    let gpu_shortlist_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let batch = 32usize;
    let rows: Vec<f32> = (0..batch * n)
        .map(|i| (((i * 29 + 7) % 101) as f32) * 0.125 - 6.0)
        .collect();
    let sel = vec![1u32; batch];
    let d_rows = ctx.upload(&f32_bytes(&rows)).unwrap();
    let _ = ctx.row_score_batch_f32(full(&d_rows), &sel, n, n).unwrap();
    let t3 = Instant::now();
    let mut score_sum = 0.0f64;
    for _ in 0..20 {
        let out = ctx.row_score_batch_f32(full(&d_rows), &sel, n, n).unwrap();
        score_sum += out[0].selected_logprob;
    }
    let gpu_score32_us = t3.elapsed().as_secs_f64() * 1e6 / 20.0;

    let t4 = Instant::now();
    let mut cpu_score_sum = 0.0f64;
    for _ in 0..4 {
        for r in 0..batch {
            let out = host_row_score_f64(&rows[r * n..(r + 1) * n], n, sel[r]);
            cpu_score_sum += out.selected_logprob;
        }
    }
    let cpu_score32_us = t4.elapsed().as_secs_f64() * 1e6 / 4.0;

    eprintln!(
        "METAL_TAIL_248K gpu_argmax_us={gpu_argmax_us:.2} cpu_argmax_us={cpu_argmax_us:.2} \
         gpu_shortlist_us={gpu_shortlist_us:.2} gpu_score32_us={gpu_score32_us:.2} \
         cpu_score32_us={cpu_score32_us:.2} acc={acc}/{cpu_acc} sum={score_sum:.4}/{cpu_score_sum:.4}"
    );
}
