//! Shared host-side decoding and branchless greedy scanning over raw MLX logits readbacks.
//!
//! Avoids device BF16-to-F32 widening casts and full-row `Vec<f32>` heap allocations while
//! enforcing full-row finiteness across `0..vocab` and lowest-index tie-breaking across
//! `0..sampler_vocab`.

use crate::{
    EngError,
    tensor::{Dtype, Tensor},
};

type Result<T> = std::result::Result<T, EngError>;

fn invalid(operation: &'static str, message: &str) -> EngError {
    EngError::Backend {
        operation,
        message: message.into(),
    }
}

fn check_raw_logits_shape<'a>(
    host: &'a Tensor,
    dtype: Dtype,
    shape: [u32; 2],
    operation: &'static str,
) -> Result<&'a [u8]> {
    if shape[0] == 0 || shape[1] == 0 || host.dtype() != dtype || host.shape() != shape {
        return Err(invalid(
            operation,
            "step returned an unexpected dtype or shape",
        ));
    }
    host.host_bytes()
        .ok_or_else(|| invalid(operation, "step readback has no host bytes"))
}

fn check_raw_logits<'a>(
    host: &'a Tensor,
    dtype: Dtype,
    vocab: u32,
    operation: &'static str,
) -> Result<&'a [u8]> {
    check_raw_logits_shape(host, dtype, [1, vocab], operation)
}

fn decode_raw_bytes(bytes: &[u8], dtype: Dtype, operation: &'static str) -> Result<Vec<f32>> {
    Ok(match dtype {
        Dtype::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect(),
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        _ => {
            return Err(invalid(
                operation,
                "step returned an unexpected dtype or shape",
            ));
        }
    })
}

/// Decodes a raw `[1, vocab]` BF16 or F32 readback into an owned F32 vector.
pub(crate) fn decode_logits_bytes(
    host: &Tensor,
    dtype: Dtype,
    vocab: u32,
    operation: &'static str,
) -> Result<Vec<f32>> {
    let bytes = check_raw_logits(host, dtype, vocab, operation)?;
    decode_raw_bytes(bytes, dtype, operation)
}

/// Decodes a raw `[rows, vocab]` BF16 or F32 readback into `rows` owned F32 vectors.
pub(crate) fn decode_logits_rows_bytes(
    host: &Tensor,
    dtype: Dtype,
    rows: u32,
    vocab: u32,
    operation: &'static str,
) -> Result<Vec<Vec<f32>>> {
    let bytes = check_raw_logits_shape(host, dtype, [rows, vocab], operation)?;
    let decoded = decode_raw_bytes(bytes, dtype, operation)?;
    Ok(decoded
        .chunks_exact(vocab as usize)
        .map(|row| row.to_vec())
        .collect())
}

/// Two-level branchless chunk-max greedy scan over raw little-endian slices.
///
/// Uses integer exponent masks for finiteness and 8 independent accumulators per 64-element
/// block. Runs the scalar lowest-index scan on a block whose maximum exceeds `best_v`.
#[inline]
fn scan_greedy_block<T: Copy, const EXP_MASK: u32>(
    chunks: &[T],
    sampler_vocab: usize,
    decode_bits: impl Fn(T) -> u32,
    operation: &'static str,
) -> Result<u32> {
    const BLOCK: usize = 64;
    let (visible, tail) = chunks.split_at(sampler_vocab);
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    let mut bad = false;

    let (vis_blocks, vis_rem) = visible.as_chunks::<BLOCK>();
    for (block_idx, block) in vis_blocks.iter().enumerate() {
        let mut m0 = f32::NEG_INFINITY;
        let mut m1 = f32::NEG_INFINITY;
        let mut m2 = f32::NEG_INFINITY;
        let mut m3 = f32::NEG_INFINITY;
        let mut m4 = f32::NEG_INFINITY;
        let mut m5 = f32::NEG_INFINITY;
        let mut m6 = f32::NEG_INFINITY;
        let mut m7 = f32::NEG_INFINITY;
        let mut block_bad = 0u32;
        for row in block.as_chunks::<8>().0 {
            let b0 = decode_bits(row[0]);
            let b1 = decode_bits(row[1]);
            let b2 = decode_bits(row[2]);
            let b3 = decode_bits(row[3]);
            let b4 = decode_bits(row[4]);
            let b5 = decode_bits(row[5]);
            let b6 = decode_bits(row[6]);
            let b7 = decode_bits(row[7]);
            block_bad |= u32::from((b0 & EXP_MASK) == EXP_MASK)
                | u32::from((b1 & EXP_MASK) == EXP_MASK)
                | u32::from((b2 & EXP_MASK) == EXP_MASK)
                | u32::from((b3 & EXP_MASK) == EXP_MASK)
                | u32::from((b4 & EXP_MASK) == EXP_MASK)
                | u32::from((b5 & EXP_MASK) == EXP_MASK)
                | u32::from((b6 & EXP_MASK) == EXP_MASK)
                | u32::from((b7 & EXP_MASK) == EXP_MASK);
            m0 = m0.max(f32::from_bits(b0));
            m1 = m1.max(f32::from_bits(b1));
            m2 = m2.max(f32::from_bits(b2));
            m3 = m3.max(f32::from_bits(b3));
            m4 = m4.max(f32::from_bits(b4));
            m5 = m5.max(f32::from_bits(b5));
            m6 = m6.max(f32::from_bits(b6));
            m7 = m7.max(f32::from_bits(b7));
        }
        bad |= block_bad != 0;
        let cmax = m0.max(m1).max(m2.max(m3)).max(m4.max(m5).max(m6.max(m7)));
        if cmax > best_v {
            let base = block_idx * BLOCK;
            for (j, &raw) in block.iter().enumerate() {
                let v = f32::from_bits(decode_bits(raw));
                if v > best_v {
                    best_v = v;
                    best_i = (base + j) as u32;
                }
            }
        }
    }
    let rem_base = vis_blocks.len() * BLOCK;
    for (j, &raw) in vis_rem.iter().enumerate() {
        let bits = decode_bits(raw);
        bad |= (bits & EXP_MASK) == EXP_MASK;
        let v = f32::from_bits(bits);
        if v > best_v {
            best_v = v;
            best_i = (rem_base + j) as u32;
        }
    }
    let mut tail_bad = 0u32;
    for &raw in tail {
        tail_bad |= u32::from((decode_bits(raw) & EXP_MASK) == EXP_MASK);
    }
    if bad || tail_bad != 0 {
        return Err(invalid(operation, "logits hold a non-finite value"));
    }
    Ok(best_i)
}

/// Picks the greedy token directly from a raw `[1, vocab]` BF16 or F32 host readback.
///
/// Requires `1..=vocab`, rejects non-finite logits in `0..vocab`, and picks the lowest index
/// in `0..sampler_vocab`.
#[inline]
pub(crate) fn scan_greedy_bytes(
    host: &Tensor,
    dtype: Dtype,
    vocab: u32,
    sampler_vocab: usize,
    operation: &'static str,
) -> Result<u32> {
    if sampler_vocab == 0 || sampler_vocab > vocab as usize {
        return Err(invalid(operation, "sampler vocabulary out of range"));
    }
    let bytes = check_raw_logits(host, dtype, vocab, operation)?;
    match dtype {
        Dtype::Bf16 => {
            let chunks = bytes.as_chunks::<2>().0;
            if chunks.len() != vocab as usize {
                return Err(invalid(
                    operation,
                    "step returned an unexpected dtype or shape",
                ));
            }
            scan_greedy_block::<[u8; 2], 0x7F80_0000>(
                chunks,
                sampler_vocab,
                |c| u32::from(u16::from_le_bytes(c)) << 16,
                operation,
            )
        }
        Dtype::F32 => {
            let chunks = bytes.as_chunks::<4>().0;
            if chunks.len() != vocab as usize {
                return Err(invalid(
                    operation,
                    "step returned an unexpected dtype or shape",
                ));
            }
            scan_greedy_block::<[u8; 4], 0x7F80_0000>(
                chunks,
                sampler_vocab,
                u32::from_le_bytes,
                operation,
            )
        }
        _ => Err(invalid(
            operation,
            "step returned an unexpected dtype or shape",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_tensor(vals: &[f32]) -> Tensor {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        Tensor::try_from_host(Dtype::Bf16, vec![1, vals.len() as u32], bytes).unwrap()
    }

    fn f32_tensor(vals: &[f32]) -> Tensor {
        let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Tensor::try_from_host(Dtype::F32, vec![1, vals.len() as u32], bytes).unwrap()
    }

    #[test]
    fn scan_greedy_bytes_handles_bf16_f32_ties_and_narrow_vocab() {
        let vals = [1.0f32, 3.0, 3.0, 2.0, 9.0, 0.0];
        let bf16 = bf16_tensor(&vals);
        let f32t = f32_tensor(&vals);
        assert_eq!(scan_greedy_bytes(&bf16, Dtype::Bf16, 6, 6, "t").unwrap(), 4);
        assert_eq!(scan_greedy_bytes(&f32t, Dtype::F32, 6, 6, "t").unwrap(), 4);
        // Narrowing hides index 4 and breaks the 1 vs 2 tie by lowest index.
        assert_eq!(scan_greedy_bytes(&bf16, Dtype::Bf16, 6, 4, "t").unwrap(), 1);
        assert_eq!(scan_greedy_bytes(&f32t, Dtype::F32, 6, 4, "t").unwrap(), 1);
        assert_eq!(
            decode_logits_bytes(&bf16, Dtype::Bf16, 6, "t").unwrap(),
            vals
        );
        assert_eq!(
            decode_logits_bytes(&f32t, Dtype::F32, 6, "t").unwrap(),
            vals
        );
    }

    #[test]
    fn scan_greedy_bytes_rejects_non_finite_in_visible_and_padding_tail() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let vis = f32_tensor(&[0.0, bad, 1.0, 2.0]);
            assert!(scan_greedy_bytes(&vis, Dtype::F32, 4, 2, "t").is_err());
            let tail = f32_tensor(&[0.0, 1.0, bad, 2.0]);
            assert!(scan_greedy_bytes(&tail, Dtype::F32, 4, 2, "t").is_err());
            let bf16_tail = bf16_tensor(&[0.0, 1.0, bad, 2.0]);
            assert!(scan_greedy_bytes(&bf16_tail, Dtype::Bf16, 4, 2, "t").is_err());
        }
        let ok = f32_tensor(&[0.0, 1.0, 2.0, 3.0]);
        assert!(scan_greedy_bytes(&ok, Dtype::F32, 4, 0, "t").is_err());
        assert!(scan_greedy_bytes(&ok, Dtype::F32, 4, 5, "t").is_err());
        assert!(scan_greedy_bytes(&ok, Dtype::Bf16, 4, 4, "t").is_err());
    }

    #[test]
    fn scan_greedy_bytes_block_boundaries_and_signed_zero() {
        let mut vals = vec![-2.0f32; 131];
        vals[63] = -0.0;
        vals[64] = 0.0;
        vals[128] = 0.0;
        assert_eq!(
            scan_greedy_bytes(&f32_tensor(&vals), Dtype::F32, 131, 131, "t").unwrap(),
            63
        );
        assert_eq!(
            scan_greedy_bytes(&bf16_tensor(&vals), Dtype::Bf16, 131, 131, "t").unwrap(),
            63
        );
        vals[130] = 5.0;
        assert_eq!(
            scan_greedy_bytes(&f32_tensor(&vals), Dtype::F32, 131, 131, "t").unwrap(),
            130
        );
        assert_eq!(
            scan_greedy_bytes(&bf16_tensor(&vals), Dtype::Bf16, 131, 131, "t").unwrap(),
            130
        );
        for pos in [0usize, 7, 8, 63, 64, 65, 127, 128, 130] {
            let mut bad = vec![0.0f32; 131];
            bad[pos] = f32::NAN;
            assert!(scan_greedy_bytes(&f32_tensor(&bad), Dtype::F32, 131, 128, "t").is_err());
            assert!(scan_greedy_bytes(&bf16_tensor(&bad), Dtype::Bf16, 131, 128, "t").is_err());
        }
    }

    #[test]
    fn decode_logits_rows_bytes_splits_rows_and_rejects_bad_shapes() {
        let vals = [1.0f32, -2.5, 3.0, 4.5, -0.0, 6.25];
        let bf16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let bf16 = Tensor::try_from_host(Dtype::Bf16, vec![2, 3], bf16_bytes).unwrap();
        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f32t = Tensor::try_from_host(Dtype::F32, vec![2, 3], f32_bytes).unwrap();
        assert_eq!(
            decode_logits_rows_bytes(&bf16, Dtype::Bf16, 2, 3, "t").unwrap(),
            vec![vec![1.0, -2.5, 3.0], vec![4.5, -0.0, 6.25]]
        );
        assert_eq!(
            decode_logits_rows_bytes(&f32t, Dtype::F32, 2, 3, "t").unwrap(),
            vec![vec![1.0, -2.5, 3.0], vec![4.5, -0.0, 6.25]]
        );
        assert!(decode_logits_rows_bytes(&f32t, Dtype::F32, 0, 3, "t").is_err());
        assert!(decode_logits_rows_bytes(&f32t, Dtype::F32, 2, 0, "t").is_err());
        assert!(decode_logits_rows_bytes(&f32t, Dtype::F32, 1, 6, "t").is_err());
        assert!(decode_logits_rows_bytes(&f32t, Dtype::Bf16, 2, 3, "t").is_err());
    }
}

#[cfg(all(
    test,
    feature = "native-mlx",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod qwen36_head_bench {
    use super::*;
    use crate::kernels::MlxKernels;
    use crate::tensor::ExecutionTensor;
    use std::time::Instant;

    const Q36_VOCAB: u32 = 248_320;
    const WARMUPS: usize = 10;
    const ITERS: usize = 200;

    fn f32_shaped(shape: Vec<u32>, vals: &[f32]) -> Tensor {
        let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Tensor::try_from_host(Dtype::F32, shape, bytes).unwrap()
    }

    fn make_row(k: &mut MlxKernels, dtype: Dtype) -> ExecutionTensor {
        let mut vals = vec![0.0f32; Q36_VOCAB as usize];
        vals[123_456] = 7.5;
        let t = f32_shaped(vec![1, Q36_VOCAB], &vals);
        let raw = k.import_tensor(&t).unwrap();
        if dtype == Dtype::Bf16 {
            k.cast(&raw, Dtype::Bf16).unwrap()
        } else {
            raw
        }
    }

    fn run_old(
        k: &mut MlxKernels,
        logits: &ExecutionTensor,
        health: &ExecutionTensor,
        dtype: Dtype,
    ) -> u32 {
        // Baseline Q36 StepMode::Logits: argmax + u32_to_f32 + concat([token, health])
        // + evaluate + readback(out) [sync 1] + readback(logits) + Vec<f32> [sync 2].
        let next = k.argmax(logits, 1, false).unwrap();
        let tok = k.u32_to_f32(&next).unwrap();
        let out = k.concatenate(&[&tok, health], 0).unwrap();
        k.evaluate(&[&out, logits]).unwrap();
        let h_out = k.readback(&out).unwrap();
        let h_bytes = h_out.host_bytes().unwrap();
        let id = f32::from_le_bytes(h_bytes[..4].try_into().unwrap()) as u32;
        let h_val = f32::from_le_bytes(h_bytes[4..8].try_into().unwrap());
        assert!(h_val.is_finite());
        let h_log = k.readback(logits).unwrap();
        let decoded = decode_logits_bytes(&h_log, dtype, Q36_VOCAB, "bench").unwrap();
        assert!(decoded.iter().all(|v| v.is_finite()));
        id
    }

    fn run_raw(
        k: &mut MlxKernels,
        logits: &ExecutionTensor,
        health: &ExecutionTensor,
        dtype: Dtype,
    ) -> u32 {
        // Shared raw greedy: NO argmax, ONE readback_pair(logits, health), NO Vec<f32>.
        let (h_log, h_health) = k.readback_pair(logits, health).unwrap();
        let h_val = f32::from_le_bytes(h_health.host_bytes().unwrap()[..4].try_into().unwrap());
        assert!(h_val.is_finite());
        scan_greedy_bytes(&h_log, dtype, Q36_VOCAB, Q36_VOCAB as usize, "bench").unwrap()
    }

    fn run_dev_finite(
        k: &mut MlxKernels,
        logits: &ExecutionTensor,
        health: &ExecutionTensor,
        _dtype: Dtype,
    ) -> u32 {
        // Device argmax + finite_health + concat([tok, finite, health]), ONE readback (12 B).
        let finite = k.finite_health(logits).unwrap();
        let next = k.argmax(logits, 1, false).unwrap();
        let tok = k.u32_to_f32(&next).unwrap();
        let out = k.concatenate(&[&tok, &finite, health], 0).unwrap();
        let h_out = k.readback(&out).unwrap();
        let b = h_out.host_bytes().unwrap();
        let id = f32::from_le_bytes(b[..4].try_into().unwrap()) as u32;
        let fin = f32::from_le_bytes(b[4..8].try_into().unwrap());
        let h_val = f32::from_le_bytes(b[8..12].try_into().unwrap());
        assert_eq!(fin, 1.0);
        assert!(h_val.is_finite());
        id
    }

    fn run_dev_no_finite(
        k: &mut MlxKernels,
        logits: &ExecutionTensor,
        health: &ExecutionTensor,
        _dtype: Dtype,
    ) -> u32 {
        // Reference floor ONLY (skips logit finiteness!): StepMode::Generate (8 B).
        let next = k.argmax(logits, 1, false).unwrap();
        let tok = k.u32_to_f32(&next).unwrap();
        let out = k.concatenate(&[&tok, health], 0).unwrap();
        let h_out = k.readback(&out).unwrap();
        let b = h_out.host_bytes().unwrap();
        let id = f32::from_le_bytes(b[..4].try_into().unwrap()) as u32;
        let h_val = f32::from_le_bytes(b[4..8].try_into().unwrap());
        assert!(h_val.is_finite());
        id
    }

    #[test]
    fn qwen36_vocab_head_readback_bench() {
        let _serial = crate::native_test_lock();
        let mut k = MlxKernels::try_new().unwrap();
        k.allow_bf16(true);
        let health_t = f32_shaped(vec![1], &[1.0]);
        let health = k.import_tensor(&health_t).unwrap();
        k.evaluate(&[&health]).unwrap();

        type Arm = fn(&mut MlxKernels, &ExecutionTensor, &ExecutionTensor, Dtype) -> u32;
        let arms: [(&str, Arm); 4] = [
            ("old_logits_2sync", run_old),
            ("raw_pair_branchless", run_raw),
            ("dev_argmax_finite", run_dev_finite),
            ("dev_argmax_no_finite_floor", run_dev_no_finite),
        ];

        for dtype in [Dtype::Bf16, Dtype::F32] {
            let logits = make_row(&mut k, dtype);
            k.evaluate(&[&logits]).unwrap();
            for (label, f) in arms {
                for _ in 0..WARMUPS {
                    assert_eq!(f(&mut k, &logits, &health, dtype), 123_456);
                }
                let t0 = Instant::now();
                for _ in 0..ITERS {
                    std::hint::black_box(f(&mut k, &logits, &health, dtype));
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
                println!("Q36_HEAD_BENCH dtype={dtype:?} arm={label} us_per_iter={us:.2}");
            }
            // Split readback vs host scan cost for raw_pair_branchless.
            let (mut read_ns, mut scan_ns) = (0u128, 0u128);
            for _ in 0..ITERS {
                let t0 = Instant::now();
                let (h_log, h_health) = k.readback_pair(&logits, &health).unwrap();
                read_ns += t0.elapsed().as_nanos();
                let t1 = Instant::now();
                let h_val =
                    f32::from_le_bytes(h_health.host_bytes().unwrap()[..4].try_into().unwrap());
                assert!(h_val.is_finite());
                let tok = scan_greedy_bytes(&h_log, dtype, Q36_VOCAB, Q36_VOCAB as usize, "bench")
                    .unwrap();
                scan_ns += t1.elapsed().as_nanos();
                std::hint::black_box(tok);
            }
            println!(
                "Q36_HEAD_SPLIT dtype={dtype:?} read_us={:.2} scan_us={:.2}",
                read_ns as f64 / 1e3 / ITERS as f64,
                scan_ns as f64 / 1e3 / ITERS as f64
            );
        }
    }
}
