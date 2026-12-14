use super::*;
use crate::family::sampler::{Sampler, SamplingParams};
use crate::kernels::cuda::testkit;

struct RowEvidence {
    row: Vec<f32>,
    candidates: Vec<(u32, f32)>,
    non_finite: u32,
}

fn device_rows() -> Result<Vec<RowEvidence>, EngError> {
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let mut evidence = Vec::new();
    for n in [1, 3, 19, 20, 21, 257, 248_077] {
        let mut row: Vec<f32> = (0..n)
            .map(|i| ((i * 37 + 11) % 1021) as f32 / 32.0 - 15.9375)
            .collect();
        if n == 3 {
            row = vec![-0.0, 0.0, -0.0];
        }
        let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        let input = ctx.upload(&raw)?;
        let scratch = ctx.upload(&[0u8; 3072])?;
        ctx.shortlist(
            &stream,
            ShortlistCall {
                k: K,
                logits: input.range(0, n * 4)?,
                scratch: scratch.range(0, 3072)?,
                n,
            },
        )?;
        let mut bytes = [0u8; RESULT_BYTES];
        scratch.read_at(&stream, RESULT_OFFSET, &mut bytes)?;
        let candidates = (0..n.min(K))
            .map(|i| {
                let o = i * 8;
                (
                    u32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]),
                    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]),
                )
            })
            .collect();
        evidence.push(RowEvidence {
            row,
            candidates,
            non_finite: u32::from_le_bytes([bytes[160], bytes[161], bytes[162], bytes[163]]),
        });
    }
    Ok(evidence)
}

#[test]
fn device_shortlist_preserves_stable_ids_bits_and_seeded_host_tokens() {
    if !testkit::device_present("device shortlist parity") {
        return;
    }
    // Device owners are gone before any assertion, so a failed oracle cannot latch CUDA.
    let evidence = device_rows().expect("device phase");
    for RowEvidence {
        row,
        candidates,
        non_finite,
    } in evidence
    {
        assert_eq!(non_finite, 0);
        let mut expected: Vec<(u32, f32)> = row
            .iter()
            .copied()
            .enumerate()
            .map(|(i, x)| (i as u32, x))
            .collect();
        expected.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        expected.truncate(K);
        assert_eq!(
            candidates
                .iter()
                .map(|(id, x)| (*id, x.to_bits()))
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|(id, x)| (*id, x.to_bits()))
                .collect::<Vec<_>>()
        );
        assert_eq!(candidates[0].0, Sampler::greedy().sample(&row).unwrap());
        for seed in [0, 7, u64::MAX] {
            let settings = SamplingParams::new(1.0, 0.95, 20).unwrap();
            let mut host = Sampler::new(settings, seed);
            let mut compact = Sampler::new(settings, seed);
            for _ in 0..128 {
                assert_eq!(
                    compact.sample_shortlist(&candidates, row.len()).unwrap(),
                    host.sample(&row).unwrap()
                );
            }
        }
    }
}

fn device_range_checks() -> Result<(u32, Vec<bool>), EngError> {
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let mut row = vec![1.0f32; 257];
    row[256] = f32::NEG_INFINITY;
    let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
    let input = ctx.upload(&raw)?;
    let scratch = ctx.upload(&[0u8; 3072])?;
    let call = || -> Result<ShortlistCall<'_>, EngError> {
        Ok(ShortlistCall {
            k: K,
            logits: input.range(0, 257 * 4)?,
            scratch: scratch.range(0, 3072)?,
            n: 257,
        })
    };
    ctx.shortlist(&stream, call()?)?;
    let mut bytes = [0u8; RESULT_BYTES];
    scratch.read_at(&stream, RESULT_OFFSET, &mut bytes)?;
    let mut refusals = Vec::new();
    let mut bad = call()?;
    bad.n = 0;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    let mut bad = call()?;
    bad.n = 258;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    let mut bad = call()?;
    bad.scratch = scratch.range(0, SCRATCH_BYTES - 1)?;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    let mut bad = call()?;
    bad.scratch = scratch.range(1, 3071)?;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    let mut bad = call()?;
    bad.logits = scratch.range(0, 257 * 4)?;
    refusals.push(ctx.shortlist(&stream, bad).is_err());
    Ok((
        u32::from_le_bytes([bytes[160], bytes[161], bytes[162], bytes[163]]),
        refusals,
    ))
}

#[test]
fn device_shortlist_rejects_bad_ranges_and_certifies_the_entire_row() {
    if !testkit::device_present("device shortlist bounds") {
        return;
    }
    let (non_finite, refusals) = device_range_checks().expect("device phase");
    assert_eq!(non_finite, 1);
    assert!(refusals.into_iter().all(|refused| refused));
}

/// The device softmax mass and the host f64 total of the same row at the same temperature.
fn device_mass(row: &[f32], temperature: f64) -> Result<(f64, f64), EngError> {
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let n = row.len();
    let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
    let input = ctx.upload(&raw)?;
    let scratch = ctx.upload(&[0u8; 3072])?;
    ctx.shortlist(
        &stream,
        ShortlistCall {
            k: K,
            logits: input.range(0, n * 4)?,
            scratch: scratch.range(0, 3072)?,
            n,
        },
    )?;
    ctx.shortlist_mass(
        &stream,
        ShortlistMassCall {
            k: K,
            logits: input.range(0, n * 4)?,
            scratch: scratch.range(0, 3072)?,
            n,
            inv_temperature: (1.0 / temperature) as f32,
        },
    )?;
    let mut parts = [0u8; MASS_PARTS * 8];
    scratch.read_at(&stream, MASS_OFFSET, &mut parts)?;
    let device: f64 = parts
        .as_chunks::<8>()
        .0
        .iter()
        .map(|part| f64::from_le_bytes(*part))
        .sum();
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut weights: Vec<f64> = row
        .iter()
        .map(|&x| ((f64::from(x) - f64::from(top)) / temperature).exp())
        .collect();
    weights.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let host = weights.iter().sum();
    Ok((device, host))
}

#[test]
fn the_device_mass_is_the_host_total_within_the_sampler_bound() {
    if !testkit::device_present("device shortlist mass") {
        return;
    }
    let bound = crate::family::sampler::DEVICE_MASS_RELATIVE_BOUND;
    let mut worst = 0.0_f64;
    for n in [1, 3, 20, 257, 4_096, 248_077, 248_320] {
        for temperature in [0.3, 0.7, 1.0, 1.5] {
            // A row shaped like a model row: strong head, wide spread, flat tail.
            let row: Vec<f32> = (0..n)
                .map(|i| {
                    let noise = ((i * 7919 + 13) % 1009) as f32 / 1009.0 * 4.0;
                    let head = if i < 12 { 12.0 - i as f32 } else { 0.0 };
                    noise + head
                })
                .collect();
            let (device, host) = device_mass(&row, temperature).expect("device phase");
            let relative = ((device - host) / host).abs();
            worst = worst.max(relative);
            assert!(
                relative < bound / 3.0,
                "n {n} T {temperature}: device {device} host {host} relative {relative}"
            );
        }
    }
    eprintln!("worst relative error of the device mass: {worst:e} (sampler bound {bound:e})");
}

#[test]
fn the_mass_launch_refuses_a_bad_temperature_or_a_short_scratch() {
    if !testkit::device_present("device shortlist mass bounds") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let row = vec![1.0f32; 257];
    let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
    let input = ctx.upload(&raw).expect("upload");
    let scratch = ctx.upload(&[0u8; 3072]).expect("upload");
    let call = |inv_temperature: f32, scratch_bytes: usize, n: usize| ShortlistMassCall {
        k: K,
        logits: input.range(0, 257 * 4).expect("range"),
        scratch: scratch.range(0, scratch_bytes).expect("range"),
        n,
        inv_temperature,
    };
    assert!(ctx.shortlist_mass(&stream, call(0.0, 3072, 257)).is_err());
    assert!(
        ctx.shortlist_mass(&stream, call(f32::NAN, 3072, 257))
            .is_err()
    );
    assert!(
        ctx.shortlist_mass(&stream, call(1.0, MASS_SCRATCH_BYTES - 1, 257))
            .is_err()
    );
    assert!(ctx.shortlist_mass(&stream, call(1.0, 3072, 258)).is_err());
    assert!(ctx.shortlist_mass(&stream, call(1.0, 3072, 0)).is_err());
}

#[test]
fn shortlist_fast_handles_k64_tie_storms_and_signed_zeros() {
    if !testkit::device_present("shortlist_fast_handles_k64_tie_storms_and_signed_zeros") {
        return;
    }
    const CHILD_MARK: &str = "CUDA_SHORTLIST_FAST_TEST_CHILD";
    const TEST_NAME: &str = "kernels::cuda::resident::shortlist::tests::shortlist_fast_handles_k64_tie_storms_and_signed_zeros";
    if std::env::var_os(CHILD_MARK).is_none()
        && std::env::var("FIFI_CUDA_SHORTLIST_FAST").as_deref() != Ok("1")
    {
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", TEST_NAME, "--test-threads", "1"])
            .env(CHILD_MARK, "1")
            .env("FIFI_CUDA_SHORTLIST_FAST", "1")
            .output()
            .expect("spawn shortlist fast child");
        assert!(
            output.status.success(),
            "shortlist fast child failed with {}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");

    // Sparse-finite tile with NaN/±INF where tile 0 has 16 finite elements (< K=20):
    // 10 high-bin values + 6 deep-negative (warp-7) values, exercising the < K tile path.
    let mut sparse_k20 = vec![f32::NAN; 320];
    for (i, slot) in sparse_k20.iter_mut().enumerate().take(10) {
        *slot = 10.0 + i as f32;
    }
    for (i, slot) in sparse_k20[10..14].iter_mut().enumerate() {
        *slot = -2.0f32.powi(24) - i as f32;
    }
    sparse_k20[14] = -1.0e35f32;
    sparse_k20[15] = -2.0e35f32;
    sparse_k20[16] = f32::INFINITY;
    sparse_k20[17] = f32::NEG_INFINITY;

    let mut cases: Vec<(&str, usize, Vec<f32>)> = vec![
        (
            "bolt_vocab_262144",
            WIDE_K,
            (0..262_144usize)
                .map(|i| (((i.wrapping_mul(2_654_435_761) >> 12) & 0xFFFF) as f32) / 512.0 - 64.0)
                .collect(),
        ),
        ("tie_storm_all_equal", WIDE_K, vec![3.25f32; 32_768]),
        (
            "signed_zero_storm",
            WIDE_K,
            (0..4096usize)
                .map(|i| if i % 2 == 0 { -0.0f32 } else { 0.0f32 })
                .collect(),
        ),
        ("sparse_finite_with_nan_k20", K, sparse_k20),
    ];

    // Small-n regression cases where tiles have strictly fewer than K finite elements.
    for &(label, k, n) in &[
        ("small_k20_n1", K, 1usize),
        ("small_k20_n3", K, 3),
        ("small_k20_n19", K, 19),
        ("small_k20_n20", K, 20),
        ("small_k20_n21", K, 21),
        ("small_k20_n257", K, 257),
        ("small_k64_n1", WIDE_K, 1),
        ("small_k64_n63", WIDE_K, 63),
        ("small_k64_n64", WIDE_K, 64),
        ("small_k64_n257", WIDE_K, 257),
    ] {
        let row: Vec<f32> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    -1.0e30f32 - i as f32
                } else {
                    ((i * 37 + 11) % 1021) as f32 / 32.0 - 15.9375
                }
            })
            .collect();
        cases.push((label, k, row));
    }

    for (label, k_val, row) in cases {
        let sh = shape(k_val).expect("shape");
        let n = row.len();
        let raw: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        let input = ctx.upload(&raw).expect("upload");
        let scratch = ctx.upload(&vec![0u8; sh.scratch_bytes]).expect("scratch");
        ctx.shortlist(
            &stream,
            ShortlistCall {
                k: k_val,
                logits: input.range(0, n * 4).expect("logits"),
                scratch: scratch.range(0, sh.scratch_bytes).expect("scratch"),
                n,
            },
        )
        .expect("shortlist");
        let mut bytes = vec![0u8; sh.part_bytes];
        scratch
            .read_at(&stream, sh.result_offset, &mut bytes)
            .expect("read");
        let got: Vec<(u32, f32)> = (0..k_val)
            .map(|i| {
                let o = i * 8;
                (
                    u32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]),
                    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]),
                )
            })
            .collect();
        let nf_off = k_val * 8;
        let got_non_finite = u32::from_le_bytes([
            bytes[nf_off],
            bytes[nf_off + 1],
            bytes[nf_off + 2],
            bytes[nf_off + 3],
        ]);
        let expected_non_finite = u32::from(row.iter().any(|v| !v.is_finite()));
        assert_eq!(
            got_non_finite, expected_non_finite,
            "{label}: non_finite flag mismatch"
        );

        let mut expected: Vec<(u32, f32)> = row
            .iter()
            .enumerate()
            .filter(|&(_, v)| v.is_finite())
            .map(|(i, &v)| (i as u32, v))
            .collect();
        expected.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .expect("finite")
                .then_with(|| a.0.cmp(&b.0))
        });
        let valid = expected.len().min(k_val);
        // Canonicalize -0.0 and +0.0 tie ordering: IEEE equal -> lower index first.
        if label == "signed_zero_storm" {
            for (rank, &(id, val)) in got.iter().enumerate() {
                assert_eq!(id, rank as u32, "{label} rank {rank} id mismatch");
                assert_eq!(val, 0.0f32, "{label} rank {rank} val mismatch");
            }
        } else {
            for (rank, (&(gid, gval), &(eid, eval))) in got[..valid]
                .iter()
                .zip(expected[..valid].iter())
                .enumerate()
            {
                assert_eq!(gid, eid, "{label} rank {rank} id mismatch: {gid} vs {eid}");
                assert_eq!(
                    gval.to_bits(),
                    eval.to_bits(),
                    "{label} rank {rank} logit mismatch: {gval} vs {eval}"
                );
            }
            for (rank, &(gid, gval)) in got[valid..].iter().enumerate() {
                assert_eq!(
                    gid,
                    u32::MAX,
                    "{label} empty rank {} id mismatch: {gid}",
                    valid + rank
                );
                assert_eq!(
                    gval.to_bits(),
                    f32::NEG_INFINITY.to_bits(),
                    "{label} empty rank {} val mismatch: {gval}",
                    valid + rank
                );
            }
        }
    }
}
