use super::{MAX_ROWS, Plan, ResidentController, TILE_BYTES, WORD};
use crate::{
    EngError,
    family::inkling2::cuda_projection::Resident,
    kernels::cuda::{
        CudaContext, DeviceRange, DeviceStream, device_present, resident::dense_gemv::DenseDtype,
    },
};

const EPS: (f32, f32) = (1e-6, 1e-5);

#[test]
fn plans_wide_tiles_and_bounds_input() {
    let plan = Plan::new([511, 2304, 256]).unwrap();
    assert!(plan.tile > 64);
    assert!(plan.tile < 511);
    assert!(plan.allocation()[1] <= TILE_BYTES);
    assert_eq!(plan.allocation()[2], 511 * (2304 + 3) * WORD);
    for shape in [
        [1, 2304, 256],
        [MAX_ROWS + 1, 2304, 256],
        [2, 2305, 256],
        [2, 2304, 0],
        [2, 4097, 256],
    ] {
        assert!(Plan::new(shape).is_none(), "{shape:?}");
    }
}

fn upload(
    ctx: &CudaContext,
    stream: &DeviceStream,
    shape: [usize; 2],
    f: impl Fn(usize, usize) -> f32,
) -> Resident {
    let [rows, cols] = shape;
    let mut raw = Vec::with_capacity(rows * cols * WORD);
    for i in 0..rows {
        for j in 0..cols {
            raw.extend_from_slice(&f(i, j).to_ne_bytes());
        }
    }
    let codes = ctx.allocate(raw.len()).unwrap();
    codes.write_at(stream, 0, &raw).unwrap();
    Resident { codes, shape }
}

fn read(ctx: &CudaContext, source: DeviceRange<'_>) -> Vec<f32> {
    // The consumer is on a different stream, as in the prefill router.
    let stream = ctx.stream().unwrap();
    let mut host = ctx.pinned_buf(source.bytes()).unwrap();
    ctx.copy_to_pinned(&stream, source, &mut host, 0).unwrap();
    host.synchronize(&stream).unwrap();
    let mut out = vec![0.0; source.bytes() / WORD];
    host.read_f32(0, &mut out).unwrap();
    out
}

fn scale(x: &[f32], eps: f32) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps)
        .sqrt()
        .recip()
}

#[test]
fn outputs_match_host_across_full_and_tail_tiles() {
    if !device_present("wide Inkling MLP controller") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let producer = ctx.stream().unwrap();
    let shape @ [rows, h, rank] = [129, 2304, 4];
    let mut scratch = ResidentController::allocate(&ctx, shape).unwrap().unwrap();
    assert!(rows > scratch.tile_rows() && !rows.is_multiple_of(scratch.tile_rows()));
    let x: Vec<Vec<_>> = (0..rows)
        .map(|i| {
            (0..h)
                .map(|j| ((i * 7 + j) % 97) as f32 / 49.0 - 1.0)
                .collect()
        })
        .collect();
    let msg: Vec<Vec<_>> = (0..rows)
        .map(|i| {
            (0..h)
                .map(|j| ((i + j * 3) % 79) as f32 / 43.0 - 1.0)
                .collect()
        })
        .collect();
    let gamma: Vec<_> = (0..h).map(|j| 0.75 + (j % 21) as f32 / 37.0).collect();
    let down_col = |i: usize| if i < 2 { i * 99 } else { h + i * 37 };
    let down = upload(&ctx, &producer, [rank, 2 * h], |i, j| {
        if j == down_col(i) { 0.5 } else { 0.0 }
    });
    let gain = upload(&ctx, &producer, [h, rank], |i, j| {
        if j == i % rank { 0.35 } else { 0.0 }
    });
    let forget = upload(&ctx, &producer, [h, rank], |i, j| {
        if j == (i + 1) % rank { -0.6 } else { 0.0 }
    });
    let weights = [&down, &gain, &forget].map(|w| (w, DenseDtype::F32));
    assert!(ResidentController::admits(shape, weights));
    let truncated = Resident {
        codes: ctx.allocate(WORD).unwrap(),
        shape: down.shape,
    };
    assert!(!ResidentController::admits(
        shape,
        [(&truncated, DenseDtype::F32), weights[1], weights[2]],
    ));
    let tf32_on = ctx.is_ampere().unwrap_or(false)
        && crate::kernels::cuda::resident::dense_gemv::fp_tc_enabled();
    for count in [rows, scratch.tile_rows() + 1, 3] {
        let normalized = scratch
            .run(&ctx, weights, (&x[..count], &msg[..count], &gamma), EPS)
            .unwrap();
        let got = read(&ctx, normalized);
        let tol = if tf32_on && count >= 16 { 2e-3 } else { 1.5e-5 };
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (row, actual) in got.chunks_exact(h).enumerate() {
            let (x, msg) = (&x[row], &msg[row]);
            let inv = [scale(x, EPS.0), scale(msg, EPS.0)];
            let r: Vec<_> = (0..rank)
                .map(|i| {
                    let col = down_col(i);
                    let half = usize::from(col >= h);
                    let value = [x, msg][half][col % h];
                    (value * inv[half]) * 0.5
                })
                .collect();
            let expected: Vec<_> = (0..h)
                .map(|i| {
                    let gain = r[i % rank] * 0.35;
                    let forget = r[(i + 1) % rank] * -0.6;
                    (x[i] - forget.tanh() * x[i]) + gain.tanh() * msg[i]
                })
                .collect();
            let inv = scale(&expected, EPS.1);
            for (i, (&actual, value)) in actual.iter().zip(expected).enumerate() {
                let value = (value * inv) * gamma[i];
                let diff = actual - value;
                assert!(
                    actual.is_finite() && diff.abs() <= tol,
                    "row {row} element {i}: {actual} vs {value} (tol {tol})"
                );
                num += f64::from(diff) * f64::from(diff);
                den += f64::from(value) * f64::from(value);
            }
        }
        if tf32_on && count >= 16 {
            assert!(num / den < 5e-5, "count {count}: TF32 NMSE {}", num / den);
        }
        assert_eq!(got.len(), count * h);
    }
}

#[test]
fn separate_gate_and_final_norm_health_and_clean_reuse() {
    if !device_present("wide Inkling MLP gate health") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let shape @ [rows, h, rank] = [2, 8, 1];
    let mut scratch = ResidentController::allocate(&ctx, shape).unwrap().unwrap();
    let down = upload(&ctx, &stream, [rank, 2 * h], |_, _| 0.0);
    let project = upload(&ctx, &stream, [h, rank], |_, _| 0.0);
    let weights = [&down, &project, &project].map(|w| (w, DenseDtype::F32));
    let mut msg = vec![vec![1.0; h]; rows];
    msg[1][0] = 2.0e19; // Gate sum overflows while apply and final norm remain finite.
    let input = vec![vec![1.0; h]; rows];
    let gamma = vec![1.0; h];
    let check_health = |result: Result<DeviceRange<'_>, EngError>| {
        assert!(matches!(result, Err(EngError::Checkpoint(message))
            if message == "Inkling 2 Mini: non-finite resident Inkling prefill controller"));
    };
    check_health(scratch.run(&ctx, weights, (&input, &msg, &gamma), EPS));
    msg[1][0] = 1.0;
    let large = vec![vec![4.0e18; h]; rows];
    check_health(scratch.run(&ctx, weights, (&large, &msg, &gamma), (EPS.0, f32::MAX)));
    let mut invalid_gamma = gamma.clone();
    invalid_gamma[h - 1] = f32::NAN;
    check_health(scratch.run(&ctx, weights, (&input, &msg, &invalid_gamma), EPS));
    let result = scratch
        .run(&ctx, weights, (&input, &msg, &gamma), EPS)
        .unwrap();
    assert!(
        read(&ctx, result)
            .iter()
            .all(|&v| (v - 1.0 / (1.0 + EPS.1).sqrt()).abs() < 1e-6)
    );
}

#[test]
fn device_written_path_keeps_health_sized_pinned_transfer_and_host_path_grows_on_demand() {
    if !device_present("wide Inkling MLP controller right-sized pinned transfer") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let producer = ctx.stream().unwrap();
    let shape @ [rows, h, rank] = [16, 64, 4];
    let mut scratch = ResidentController::allocate(&ctx, shape).unwrap().unwrap();
    let health_bytes = 3 * rows * WORD;
    assert_eq!(scratch.transfer_bytes(), health_bytes);

    let down = upload(&ctx, &producer, [rank, 2 * h], |_, _| 0.0);
    let project = upload(&ctx, &producer, [h, rank], |_, _| 0.0);
    let weights = [&down, &project, &project].map(|w| (w, DenseDtype::F32));

    // Device-written single-stream path (`run_written_on`) keeps the health-only pinned transfer.
    let [pairs_dst, gamma_dst] = scratch.inputs(rows).unwrap();
    let pairs_src = upload(&ctx, &producer, [rows, 2 * h], |_, _| 1.0);
    let gamma_src = upload(&ctx, &producer, [1, h], |_, _| 1.0);
    ctx.copy_device(
        &producer,
        pairs_src.codes.range(0, pairs_src.codes.bytes()).unwrap(),
        pairs_dst,
    )
    .unwrap();
    ctx.copy_device(
        &producer,
        gamma_src.codes.range(0, gamma_src.codes.bytes()).unwrap(),
        gamma_dst,
    )
    .unwrap();
    let out = scratch
        .run_written_on(&ctx, &producer, weights, rows, EPS)
        .unwrap();
    producer.synchronize().unwrap();
    let written_out = read(&ctx, out);
    scratch.verify_health_on(&producer, rows).unwrap();
    assert!(
        written_out
            .iter()
            .all(|&v| (v - 1.0 / (1.0 + EPS.1).sqrt()).abs() < 1e-6)
    );
    assert_eq!(scratch.transfer_bytes(), health_bytes);

    // Host-upload path (`run`) grows the pinned transfer lazily and matches.
    let input = vec![vec![1.0; h]; rows];
    let msg = vec![vec![1.0; h]; rows];
    let gamma = vec![1.0; h];
    let host_out = scratch
        .run(&ctx, weights, (&input, &msg, &gamma), EPS)
        .unwrap();
    assert!(
        read(&ctx, host_out)
            .iter()
            .all(|&v| (v - 1.0 / (1.0 + EPS.1).sqrt()).abs() < 1e-6)
    );
    assert!(scratch.transfer_bytes() >= (2 * rows + 1) * h * WORD);
}

#[test]
fn single_stream_and_deferred_health_match_host_and_detect_nonfinite() {
    if !device_present("wide Inkling MLP controller single-stream and deferred health") {
        return;
    }
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let shape @ [rows, h, rank] = [16, 64, 4];
    let mut scratch = ResidentController::allocate(&ctx, shape).unwrap().unwrap();
    let down = upload(&ctx, &stream, [rank, 2 * h], |i, j| {
        if j == i * 7 { 0.25 } else { 0.0 }
    });
    let gain = upload(&ctx, &stream, [h, rank], |i, j| {
        if j == i % rank { 0.3 } else { 0.0 }
    });
    let forget = upload(&ctx, &stream, [h, rank], |i, j| {
        if j == (i + 1) % rank { -0.4 } else { 0.0 }
    });
    let weights = [&down, &gain, &forget].map(|w| (w, DenseDtype::F32));

    let pairs_src = upload(&ctx, &stream, [rows, 2 * h], |r, c| {
        ((r * 11 + c * 3) % 53) as f32 * 0.03 - 0.7
    });
    let gamma_src = upload(&ctx, &stream, [1, h], |_, c| 0.8 + (c % 13) as f32 * 0.02);

    // 1. Single-stream U3a path (`run_written_on` + `verify_health_on`).
    let [pairs_dst, gamma_dst] = scratch.inputs(rows).unwrap();
    ctx.copy_device(
        &stream,
        pairs_src.codes.range(0, pairs_src.codes.bytes()).unwrap(),
        pairs_dst,
    )
    .unwrap();
    ctx.copy_device(
        &stream,
        gamma_src.codes.range(0, gamma_src.codes.bytes()).unwrap(),
        gamma_dst,
    )
    .unwrap();
    let on_out = {
        let out = scratch
            .run_written_on(&ctx, &stream, weights, rows, EPS)
            .unwrap();
        let mut host = ctx.pinned_buf(out.bytes()).unwrap();
        ctx.copy_to_pinned(&stream, out, &mut host, 0).unwrap();
        host.synchronize(&stream).unwrap();
        let mut values = vec![0.0; out.bytes() / WORD];
        host.read_f32(0, &mut values).unwrap();
        values
    };
    scratch.verify_health_on(&stream, rows).unwrap();

    // 2. Single-stream U3b deferred health path (`run_written_deferred_on`).
    let health_buf = ctx.allocate(3 * rows * WORD).unwrap();
    let [pairs_dst, gamma_dst] = scratch.inputs(rows).unwrap();
    ctx.copy_device(
        &stream,
        pairs_src.codes.range(0, pairs_src.codes.bytes()).unwrap(),
        pairs_dst,
    )
    .unwrap();
    ctx.copy_device(
        &stream,
        gamma_src.codes.range(0, gamma_src.codes.bytes()).unwrap(),
        gamma_dst,
    )
    .unwrap();
    let deferred_out = {
        let out = scratch
            .run_written_deferred_on(
                &ctx,
                &stream,
                weights,
                rows,
                EPS,
                health_buf.range(0, health_buf.bytes()).unwrap(),
            )
            .unwrap();
        let mut host = ctx.pinned_buf(out.bytes()).unwrap();
        ctx.copy_to_pinned(&stream, out, &mut host, 0).unwrap();
        host.synchronize(&stream).unwrap();
        let mut values = vec![0.0; out.bytes() / WORD];
        host.read_f32(0, &mut values).unwrap();
        values
    };
    let mut health_bytes = vec![0u8; health_buf.bytes()];
    health_buf.read_at(&stream, 0, &mut health_bytes).unwrap();
    assert!(
        health_bytes
            .as_chunks::<WORD>()
            .0
            .iter()
            .all(|w| f32::from_ne_bytes(*w) == 0.0)
    );
    assert_eq!(
        deferred_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        on_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // 3. Non-finite gate input is caught on both U3a (`verify_health_on`) and U3b (`health_buf`).
    let bad_pairs = upload(&ctx, &stream, [rows, 2 * h], |r, c| {
        if r == rows - 1 && c == h {
            2.0e19
        } else {
            1.0
        }
    });
    let [pairs_dst, gamma_dst] = scratch.inputs(rows).unwrap();
    ctx.copy_device(
        &stream,
        bad_pairs.codes.range(0, bad_pairs.codes.bytes()).unwrap(),
        pairs_dst,
    )
    .unwrap();
    ctx.copy_device(
        &stream,
        gamma_src.codes.range(0, gamma_src.codes.bytes()).unwrap(),
        gamma_dst,
    )
    .unwrap();
    let _ = scratch
        .run_written_on(&ctx, &stream, weights, rows, EPS)
        .unwrap();
    assert!(matches!(
        scratch.verify_health_on(&stream, rows),
        Err(EngError::Checkpoint(msg)) if msg == "Inkling 2 Mini: non-finite resident Inkling prefill controller"
    ));

    let [pairs_dst, gamma_dst] = scratch.inputs(rows).unwrap();
    ctx.copy_device(
        &stream,
        bad_pairs.codes.range(0, bad_pairs.codes.bytes()).unwrap(),
        pairs_dst,
    )
    .unwrap();
    ctx.copy_device(
        &stream,
        gamma_src.codes.range(0, gamma_src.codes.bytes()).unwrap(),
        gamma_dst,
    )
    .unwrap();
    let _ = scratch
        .run_written_deferred_on(
            &ctx,
            &stream,
            weights,
            rows,
            EPS,
            health_buf.range(0, health_buf.bytes()).unwrap(),
        )
        .unwrap();
    health_buf.read_at(&stream, 0, &mut health_bytes).unwrap();
    assert!(
        health_bytes
            .as_chunks::<WORD>()
            .0
            .iter()
            .any(|w| f32::from_ne_bytes(*w) != 0.0)
    );
}
