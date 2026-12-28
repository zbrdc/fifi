use super::{read_greedy_step, read_step, read_step_rows, select};
use crate::{
    EngError,
    family::flint::math,
    kernels::MlxKernels,
    tensor::{Dtype, ExecutionTensor, Tensor},
};

fn input(k: &mut MlxKernels, shape: &[u32], values: &[f32]) -> ExecutionTensor {
    let host = Tensor::try_from_host(
        Dtype::F32,
        shape.to_vec(),
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
    .unwrap();
    k.import_tensor(&host).unwrap()
}

fn bytes(k: &mut MlxKernels, x: &ExecutionTensor) -> Vec<u8> {
    k.readback(x).unwrap().host_bytes().unwrap().to_vec()
}

#[test]
fn device_sigmoid_top6_matches_reference_and_saturated_ties() {
    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    let cases: [[f32; 256]; 3] = [
        std::array::from_fn(|i| ((i * 37) % 256) as f32 / 32.0 - 4.0),
        [0.0; 256],
        std::array::from_fn(|i| 20.0 + i as f32),
    ];
    for row in cases {
        let expected = math::route(&row).unwrap();
        let raw = input(&mut k, &[1, 256], &row);
        #[cfg(feature = "native-fault-qualification")]
        k.qualification_reset_timing();
        let route = select(&mut k, &raw).unwrap();
        #[cfg(feature = "native-fault-qualification")]
        {
            let timing = k.qualification_timing();
            assert_eq!(timing.import_calls, 0);
            assert_eq!(timing.readback_calls, 0);
            assert_eq!(timing.evaluate_calls, 0);
        }
        assert_eq!(route.ids.bound(), 256);
        assert_eq!(route.weights.shape(), [1, 6, 1]);
        assert_eq!(route.weights.dtype(), Dtype::F32);
        assert_eq!(route.health.shape(), [2]);
        let ids: Vec<_> = bytes(&mut k, route.ids.ids())
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect();
        assert_eq!(ids, expected.indices);
        let weights = bytes(&mut k, &route.weights);
        for (value, expected) in weights.as_chunks::<4>().0.iter().zip(expected.weights) {
            let actual = f32::from_le_bytes(*value);
            assert!((actual - expected).abs() < 2e-7, "{actual} != {expected}");
        }
        assert_eq!(read_step(&mut k, None, &[route.health]).unwrap(), None);
    }
}

#[test]
fn raw_nonfinite_and_zero_mass_fail_at_the_step_boundary() {
    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut row = [0.0; 256];
        row[255] = bad;
        let raw = input(&mut k, &[1, 256], &row);
        let route = select(&mut k, &raw).unwrap();
        assert!(matches!(
            read_step(&mut k, None, &[route.health]),
            Err(EngError::Backend { .. })
        ));
    }
    let raw = input(&mut k, &[1, 256], &[-1000.0; 256]);
    let route = select(&mut k, &raw).unwrap();
    assert!(matches!(
        read_step(&mut k, None, &[route.health]),
        Err(EngError::Backend { .. })
    ));
    let short = input(&mut k, &[1, 255], &[0.0; 255]);
    assert!(matches!(
        select(&mut k, &short),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn combined_export_keeps_bf16_logits_and_rejects_bad_health() {
    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    k.allow_bf16(true);
    let values: Vec<_> = (0..150_144)
        .map(|i| (i % 13) as f32 * 0.1 + 0.001)
        .collect();
    let logits = input(&mut k, &[1, 150_144], &values);
    let logits = k.cast(&logits, Dtype::Bf16).unwrap();
    let health = input(&mut k, &[2], &[1.0, 3.0]);
    let second = input(&mut k, &[2], &[1.0, 2.0]);
    let actual = read_step(&mut k, Some(&logits), &[health, second])
        .unwrap()
        .unwrap();
    assert_eq!(actual.len(), values.len());
    for (actual, expected) in actual.into_iter().zip(values) {
        let bits = expected.to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
        assert_eq!(actual.to_bits(), rounded);
    }
    for (flag, mass) in [
        (0.0, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, f32::NAN),
        (1.0, f32::INFINITY),
    ] {
        let bad = input(&mut k, &[2], &[flag, mass]);
        assert!(matches!(
            read_step(&mut k, Some(&logits), &[bad]),
            Err(EngError::Backend { .. })
        ));
    }
    let malformed = input(&mut k, &[1], &[1.0]);
    assert!(matches!(
        read_step(&mut k, None, &[malformed]),
        Err(EngError::BadRequest(_))
    ));
}

#[test]
fn batch_sigmoid_routes_keep_each_rows_top6_and_mass() {
    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    let rows: [[f32; 256]; 3] = [
        std::array::from_fn(|i| ((i * 37) % 256) as f32 / 32.0 - 4.0),
        [0.0; 256],
        std::array::from_fn(|i| 20.0 + i as f32),
    ];
    let flat: Vec<_> = rows.iter().flatten().copied().collect();
    let raw = input(&mut k, &[3, 256], &flat);
    #[cfg(feature = "native-fault-qualification")]
    k.qualification_reset_timing();
    let route = select(&mut k, &raw).unwrap();
    #[cfg(feature = "native-fault-qualification")]
    {
        let timing = k.qualification_timing();
        assert_eq!(
            (
                timing.import_calls,
                timing.readback_calls,
                timing.evaluate_calls
            ),
            (0, 0, 0)
        );
    }
    assert_eq!(route.ids.ids().shape(), [18]);
    assert_eq!(route.weights.shape(), [3, 6, 1]);
    assert_eq!(route.health.shape(), [4]);
    let ids = bytes(&mut k, route.ids.ids());
    let weights = bytes(&mut k, &route.weights);
    for (row, (ids, weights)) in rows.iter().zip(
        ids.as_chunks::<24>()
            .0
            .iter()
            .zip(weights.as_chunks::<24>().0),
    ) {
        let expected = math::route(row).unwrap();
        let actual: Vec<_> = ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect();
        assert_eq!(actual, expected.indices);
        for (value, expected) in weights.as_chunks::<4>().0.iter().zip(expected.weights) {
            assert!((f32::from_le_bytes(*value) - expected).abs() < 2e-7);
        }
    }
    let health = bytes(&mut k, &route.health);
    let health: Vec<_> = health
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect();
    assert_eq!(health[0], 1.0);
    assert!(health[1].is_finite() && health[1] > 0.0);
    assert_eq!(&health[2..], &[3.0, 6.0]);
    assert_eq!(read_step(&mut k, None, &[route.health]).unwrap(), None);
}

#[test]
fn batch_health_rejects_a_bad_row_without_exporting_a_partial_block() {
    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut rows = [0.0; 3 * 256];
        rows[256 + 255] = bad;
        let raw = input(&mut k, &[3, 256], &rows);
        let route = select(&mut k, &raw).unwrap();
        assert!(matches!(
            read_step(&mut k, None, &[route.health]),
            Err(EngError::Backend { .. })
        ));
    }
    let mut rows = [0.0; 3 * 256];
    rows[512..].fill(-1000.0);
    let raw = input(&mut k, &[3, 256], &rows);
    let route = select(&mut k, &raw).unwrap();
    assert!(matches!(
        read_step(&mut k, None, &[route.health]),
        Err(EngError::Backend { .. })
    ));
}

#[test]
fn greedy_raw_bf16_matches_ties_rejects_bad_inputs_and_times_paths() {
    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    k.allow_bf16(true);
    let health = input(&mut k, &[2], &[1.0, 3.0]);

    // Tie at indices 42 and 149,999 must pick the lower index (42).
    let mut values = vec![-1.0f32; 150_144];
    values[42] = 7.5;
    values[149_999] = 7.5;
    let raw_tie = input(&mut k, &[1, 150_144], &values);
    let logits = k.cast(&raw_tie, Dtype::Bf16).unwrap();
    assert_eq!(
        read_greedy_step(&mut k, &logits, &[health.share()], super::VOCAB).unwrap(),
        42
    );

    // Padding logit beyond sampler_vocab must not beat a visible winner inside 0..sampler_vocab.
    values[150_000] = 99.0;
    let raw_padded = input(&mut k, &[1, 150_144], &values);
    let padded = k.cast(&raw_padded, Dtype::Bf16).unwrap();
    assert_eq!(
        read_greedy_step(&mut k, &padded, &[health.share()], 150_000).unwrap(),
        42
    );
    assert_eq!(
        read_greedy_step(&mut k, &padded, &[health.share()], super::VOCAB).unwrap(),
        150_000
    );
    values[150_000] = -1.0;

    for bad_vocab in [0u32, super::VOCAB + 1] {
        assert!(matches!(
            read_greedy_step(&mut k, &logits, &[health.share()], bad_vocab),
            Err(EngError::Backend { .. })
        ));
    }

    values[149_999] = 9.0;
    let raw_hi = input(&mut k, &[1, 150_144], &values);
    let hi_logits = k.cast(&raw_hi, Dtype::Bf16).unwrap();
    assert_eq!(
        read_greedy_step(&mut k, &hi_logits, &[health.share()], super::VOCAB).unwrap(),
        149_999
    );
    assert_eq!(
        read_greedy_step(&mut k, &hi_logits, &[], super::VOCAB).unwrap(),
        149_999
    );
    assert_eq!(
        read_greedy_step(&mut k, &raw_hi, &[health.share()], super::VOCAB).unwrap(),
        149_999
    );

    // IEEE-754 signed zeros compare equal, so lower index (0) wins over +0.0 at index 1.
    let mut signed_zero = vec![-1.0f32; 150_144];
    signed_zero[0] = -0.0;
    signed_zero[1] = 0.0;
    let sz_f32 = input(&mut k, &[1, 150_144], &signed_zero);
    assert_eq!(
        read_greedy_step(&mut k, &sz_f32, &[], super::VOCAB).unwrap(),
        0
    );

    // F32 and BF16 non-finite logits in padding fail at the greedy boundary.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_row = vec![0.0f32; 150_144];
        bad_row[150_000] = bad;
        let bad_f32 = input(&mut k, &[1, 150_144], &bad_row);
        assert!(matches!(
            read_greedy_step(&mut k, &bad_f32, &[health.share()], 150_000),
            Err(EngError::Backend { .. })
        ));
        let bad_bf16 = k.cast(&bad_f32, Dtype::Bf16).unwrap();
        assert!(matches!(
            read_greedy_step(&mut k, &bad_bf16, &[], 150_000),
            Err(EngError::Backend { .. })
        ));
    }

    for (flag, mass) in [(0.0, 1.0), (1.0, 0.0), (1.0, f32::NAN)] {
        let bad = input(&mut k, &[2], &[flag, mass]);
        assert!(matches!(
            read_greedy_step(&mut k, &hi_logits, &[bad], super::VOCAB),
            Err(EngError::Backend { .. })
        ));
    }
    let wrong_shape = input(&mut k, &[1, 32], &[0.0; 32]);
    assert!(matches!(
        read_greedy_step(&mut k, &wrong_shape, &[health.share()], super::VOCAB),
        Err(EngError::Backend { .. })
    ));

    // Steady-state 3-way comparison with router health attached (200 iters, 10 warmups).
    let old_path = |k: &mut MlxKernels, l: &ExecutionTensor, h: &ExecutionTensor| {
        let f32_l = k.cast(l, Dtype::F32).unwrap();
        let flat = k.reshape(&f32_l, &[super::VOCAB]).unwrap();
        let combined = k.concatenate(&[&flat, h], 0).unwrap();
        let host = k.readback(&combined).unwrap();
        let bytes = host.host_bytes().unwrap();
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let (mut bi, mut bv, mut ok) = (0u32, f32::NEG_INFINITY, true);
        for (i, &v) in vals[..super::VOCAB as usize].iter().enumerate() {
            ok &= v.is_finite();
            if v > bv {
                bv = v;
                bi = i as u32;
            }
        }
        (bi, ok, vals[super::VOCAB as usize])
    };
    let iters = 200u32;
    for _ in 0..10 {
        std::hint::black_box(old_path(&mut k, &hi_logits, &health));
        std::hint::black_box(read_step(&mut k, Some(&hi_logits), &[health.share()]).unwrap());
        std::hint::black_box(
            read_greedy_step(&mut k, &hi_logits, &[health.share()], super::VOCAB).unwrap(),
        );
    }
    let t_old = std::time::Instant::now();
    for _ in 0..iters {
        std::hint::black_box(old_path(&mut k, &hi_logits, &health));
    }
    let old_ms = t_old.elapsed().as_secs_f64() * 1000.0;
    let t_step = std::time::Instant::now();
    for _ in 0..iters {
        let r = read_step(&mut k, Some(&hi_logits), &[health.share()])
            .unwrap()
            .unwrap();
        let (mut bi, mut bv, mut ok) = (0u32, f32::NEG_INFINITY, true);
        for (i, &v) in r.iter().enumerate() {
            ok &= v.is_finite();
            if v > bv {
                bv = v;
                bi = i as u32;
            }
        }
        std::hint::black_box((bi, ok));
    }
    let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
    let t_greedy = std::time::Instant::now();
    for _ in 0..iters {
        std::hint::black_box(
            read_greedy_step(&mut k, &hi_logits, &[health.share()], super::VOCAB).unwrap(),
        );
    }
    let greedy_ms = t_greedy.elapsed().as_secs_f64() * 1000.0;
    let t_greedy_no_h = std::time::Instant::now();
    for _ in 0..iters {
        std::hint::black_box(read_greedy_step(&mut k, &hi_logits, &[], super::VOCAB).unwrap());
    }
    let greedy_no_h_ms = t_greedy_no_h.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "FLINT_RAW_BF16_BENCH iters={iters} old_cast_concat_us={:.2} new_read_step_us={:.2} new_greedy_health_us={:.2} new_greedy_no_health_us={:.2} (old_ms={old_ms:.3} step_ms={step_ms:.3} greedy_ms={greedy_ms:.3} no_h_ms={greedy_no_h_ms:.3})",
        old_ms * 1000.0 / iters as f64,
        step_ms * 1000.0 / iters as f64,
        greedy_ms * 1000.0 / iters as f64,
        greedy_no_h_ms * 1000.0 / iters as f64,
    );
}

#[test]
fn read_step_rows_batches_bf16_and_f32_and_checks_health() {
    let _serial = crate::native_test_lock();
    let mut k = MlxKernels::try_new().unwrap();
    k.allow_bf16(true);
    let vocab = super::VOCAB as usize;
    let values: Vec<f32> = (0..2 * vocab)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
        .collect();
    let f32_logits = input(&mut k, &[2, super::VOCAB], &values);
    let bf16_logits = k.cast(&f32_logits, Dtype::Bf16).unwrap();
    let health = input(&mut k, &[3], &[1.0, 2.5, 4.0]);

    let rows_f32 = read_step_rows(&mut k, &f32_logits, &[health.share()], 2).unwrap();
    assert_eq!(rows_f32.len(), 2);
    assert_eq!(rows_f32[0], values[..vocab]);
    assert_eq!(rows_f32[1], values[vocab..]);

    let rows_bf16 = read_step_rows(&mut k, &bf16_logits, &[health.share()], 2).unwrap();
    assert_eq!(rows_bf16.len(), 2);
    assert_eq!(rows_bf16[0], values[..vocab]);
    assert_eq!(rows_bf16[1], values[vocab..]);

    for bad_health in [
        [0.0, 2.5, 4.0],
        [f32::NAN, 2.5, 4.0],
        [1.0, 0.0, 4.0],
        [1.0, 2.5, f32::INFINITY],
    ] {
        let bad = input(&mut k, &[3], &bad_health);
        assert!(matches!(
            read_step_rows(&mut k, &bf16_logits, &[bad], 2),
            Err(EngError::Backend { .. })
        ));
    }
    assert!(matches!(
        read_step_rows(&mut k, &f32_logits, &[], 1),
        Err(EngError::Backend { .. })
    ));
    let short_health = input(&mut k, &[2], &[1.0, 2.5]);
    assert!(matches!(
        read_step_rows(&mut k, &f32_logits, &[short_health], 2),
        Err(EngError::BadRequest(_))
    ));
}
