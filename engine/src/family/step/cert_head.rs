//! Lossless certified quantized greedy output head.
//!
//! Full-vocabulary projection on every greedy decode step spends most of its bandwidth scoring rows
//! that cannot beat the winning logit. This module builds an 8-bit symmetric row-quantized
//! screening table alongside exact per-row quantization error norms. Thus greedy argmax can prune
//! provably losing rows and rescore only the surviving candidates with the exact head weights.
//!
//! # Mathematical soundness
//!
//! Each vocabulary row `w_v` of dimension `d` is quantized to `q_v in [-127, 127]^d` with
//! per-row `f32` scale `s_v`, defining the reconstructed row `w_hat_v = s_v * q_v`. For every row,
//! we precompute upper bounds on the quantization residual `r_v = w_v - w_hat_v`:
//!
//! - `err_l2[v] >= ||r_v||_2`
//! - `err_linf[v] >= ||r_v||_inf`
//!
//! Given a finite hidden vector `x in R^d`, we compute sound upper bounds on `||x||_2` and
//! `||x||_1`, then evaluate the fast screened dot product `approx_v = s_v * (q_v . x)` in `f64`.
//! By Cauchy-Schwarz and Holder's inequality:
//!
//! ```text
//! |w_v . x - w_hat_v . x| = |r_v . x| <= min(||r_v||_2 * ||x||_2, ||r_v||_inf * ||x||_1)
//! ```
//!
//! Adding a conservative floating-point summation rounding margin yields an interval
//! `[lower_v, upper_v]` guaranteed to contain `exact_row(v)`. Let `best_lb = max_v lower_v`. Any
//! row with `upper_v < best_lb` is strictly below the true maximum and can be pruned without
//! affecting either the argmax value or lowest-id tie breaking.

use crate::EngError;

/// Exact argmax result produced by [`CertifiedHeadScreen::certify_argmax`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CertArgmaxResult {
    /// Winning vocabulary token id (lowest id on exact ties).
    pub(crate) token_id: u32,
    /// Exact logit of `token_id` returned by the caller's exact scorer.
    pub(crate) exact_logit: f64,
    /// Number of candidate rows that survived interval screening and were rescored exactly.
    pub(crate) candidates_rescored: usize,
    /// Total vocabulary size screened.
    pub(crate) vocab: usize,
}

impl CertArgmaxResult {
    /// Fraction of the vocabulary pruned before exact rescoring, in `[0.0, 1.0)`.
    pub(crate) fn pruning_ratio(&self) -> f64 {
        if self.vocab == 0 {
            return 0.0;
        }
        1.0 - (self.candidates_rescored as f64 / self.vocab as f64)
    }
}

/// Compact 8-bit screening table with precomputed sound residual norms for lossless greedy head
/// pruning.
#[derive(Debug, Clone)]
pub(crate) struct CertifiedHeadScreen {
    vocab: usize,
    dim: usize,
    quantized: Vec<i8>,
    scales: Vec<f32>,
    err_l2: Vec<f64>,
    err_linf: Vec<f64>,
}

/// Computes the exact `f64`-accumulated dot product between two `f32` slices of equal length.
pub(crate) fn exact_dot_f64(row: &[f32], x: &[f32]) -> f64 {
    debug_assert_eq!(row.len(), x.len());
    row.iter()
        .zip(x.iter())
        .fold(0.0f64, |acc, (&w, &xv)| acc + (w as f64) * (xv as f64))
}

/// Relative rounding slack covering `n` floating-point accumulations plus square-root / scaling.
fn accumulation_slack(dim: usize) -> f64 {
    (dim as f64 + 4.0) * f64::EPSILON
}

/// Quantizes one validated finite row and returns `(scale, err_l2_upper, err_linf_upper)`.
fn quantize_row(row: &[f32], out_q: &mut [i8]) -> Result<(f32, f64, f64), EngError> {
    let dim = row.len();
    let mut max_abs = 0.0f32;
    for &w in row {
        if !w.is_finite() {
            return Err(EngError::BadRequest(
                "certified head screen: weight contains non-finite value".to_owned(),
            ));
        }
        max_abs = max_abs.max(w.abs());
    }

    if max_abs == 0.0 {
        out_q.fill(0);
        return Ok((0.0, 0.0, 0.0));
    }

    let scale = ((max_abs as f64) / 127.0) as f32;
    let slack = accumulation_slack(dim);

    if scale == 0.0 {
        // Subnormal row whose scale underflows f32: represent as all zeros with exact norm bound.
        out_q.fill(0);
        let mut sum_sq = 0.0f64;
        for &w in row {
            let wf = w as f64;
            sum_sq += wf * wf;
        }
        let l2 = sum_sq.sqrt() * (1.0 + slack) + f64::MIN_POSITIVE;
        let linf = (max_abs as f64) * (1.0 + 4.0 * f64::EPSILON) + f64::MIN_POSITIVE;
        return Ok((0.0, l2, linf));
    }

    let s_f64 = scale as f64;
    let inv_scale = 1.0 / s_f64;
    let mut sum_sq = 0.0f64;
    let mut max_diff = 0.0f64;

    for (&w, q_dst) in row.iter().zip(out_q.iter_mut()) {
        let wf = w as f64;
        let q = (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
        *q_dst = q;
        // `s_f64` has 24 significand bits and `q` has 7, so `s_f64 * q` is exact in f64.
        let recon = s_f64 * (q as f64);
        let diff = (wf - recon).abs();
        let diff_upper = diff + 2.0 * f64::EPSILON * (wf.abs() + recon.abs());
        sum_sq += diff_upper * diff_upper;
        if diff_upper > max_diff {
            max_diff = diff_upper;
        }
    }

    let err_l2 = if sum_sq == 0.0 {
        0.0
    } else {
        sum_sq.sqrt() * (1.0 + slack) + f64::MIN_POSITIVE
    };
    let err_linf = if max_diff == 0.0 {
        0.0
    } else {
        max_diff * (1.0 + 4.0 * f64::EPSILON) + f64::MIN_POSITIVE
    };
    Ok((scale, err_l2, err_linf))
}

impl CertifiedHeadScreen {
    /// Builds a screening table from a contiguous row-major `[vocab, dim]` `f32` matrix.
    pub(crate) fn from_row_major(
        weights: &[f32],
        vocab: usize,
        dim: usize,
    ) -> Result<Self, EngError> {
        if vocab == 0 {
            return Err(EngError::BadRequest(
                "certified head screen: vocabulary size must be positive".to_owned(),
            ));
        }
        if dim == 0 {
            return Err(EngError::BadRequest(
                "certified head screen: hidden dimension must be positive".to_owned(),
            ));
        }
        let expected = vocab.checked_mul(dim).ok_or_else(|| {
            EngError::BadRequest("certified head screen: vocab * dim overflows".to_owned())
        })?;
        if weights.len() != expected {
            return Err(EngError::BadRequest(format!(
                "certified head screen: weight length {} does not match {vocab} x {dim}",
                weights.len()
            )));
        }
        Self::from_rows(vocab, dim, weights.chunks_exact(dim))
    }

    /// Builds a screening table from an iterator yielding `vocab` rows of length `dim`.
    pub(crate) fn from_rows<'a>(
        vocab: usize,
        dim: usize,
        rows: impl IntoIterator<Item = &'a [f32]>,
    ) -> Result<Self, EngError> {
        if vocab == 0 {
            return Err(EngError::BadRequest(
                "certified head screen: vocabulary size must be positive".to_owned(),
            ));
        }
        if dim == 0 {
            return Err(EngError::BadRequest(
                "certified head screen: hidden dimension must be positive".to_owned(),
            ));
        }
        if u32::try_from(vocab - 1).is_err() {
            return Err(EngError::BadRequest(format!(
                "certified head screen: vocabulary size {vocab} exceeds u32 token id range"
            )));
        }
        let total = vocab.checked_mul(dim).ok_or_else(|| {
            EngError::BadRequest("certified head screen: vocab * dim overflows".to_owned())
        })?;

        let mut quantized = vec![0i8; total];
        let mut scales = Vec::with_capacity(vocab);
        let mut err_l2 = Vec::with_capacity(vocab);
        let mut err_linf = Vec::with_capacity(vocab);

        let mut seen = 0usize;
        for row in rows {
            if seen >= vocab {
                return Err(EngError::BadRequest(format!(
                    "certified head screen: row iterator yielded more than {vocab} rows"
                )));
            }
            if row.len() != dim {
                return Err(EngError::BadRequest(format!(
                    "certified head screen: row {seen} length {} does not match dim {dim}",
                    row.len()
                )));
            }
            let dst = &mut quantized[seen * dim..(seen + 1) * dim];
            let (scale, l2, linf) = quantize_row(row, dst)?;
            scales.push(scale);
            err_l2.push(l2);
            err_linf.push(linf);
            seen += 1;
        }
        if seen != vocab {
            return Err(EngError::BadRequest(format!(
                "certified head screen: expected {vocab} rows, got {seen}"
            )));
        }

        Ok(Self {
            vocab,
            dim,
            quantized,
            scales,
            err_l2,
            err_linf,
        })
    }

    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn quantized_weights(&self) -> &[i8] {
        &self.quantized
    }

    pub(crate) fn quantized_row(&self, row: usize) -> Option<&[i8]> {
        if row >= self.vocab {
            return None;
        }
        Some(&self.quantized[row * self.dim..(row + 1) * self.dim])
    }

    pub(crate) fn scales(&self) -> &[f32] {
        &self.scales
    }

    pub(crate) fn err_l2(&self) -> &[f64] {
        &self.err_l2
    }

    pub(crate) fn err_linf(&self) -> &[f64] {
        &self.err_linf
    }

    /// Total byte footprint of the compact screening arrays.
    pub(crate) fn screen_bytes(&self) -> usize {
        self.quantized.len()
            + self.scales.len() * size_of::<f32>()
            + self.err_l2.len() * size_of::<f64>()
            + self.err_linf.len() * size_of::<f64>()
    }

    /// Computes the exact greedy argmax over the vocabulary with lowest-id tie breaking.
    ///
    /// Screens every row with the 8-bit table. The method invokes `exact_row(v)` only for rows
    /// whose sound upper bound is at least the best lower bound across all rows.
    pub(crate) fn certify_argmax(
        &self,
        x: &[f32],
        mut exact_row: impl FnMut(usize) -> f64,
    ) -> Result<CertArgmaxResult, EngError> {
        if x.len() != self.dim {
            return Err(EngError::BadRequest(format!(
                "certified head screen: input length {} does not match dim {}",
                x.len(),
                self.dim
            )));
        }

        let mut x_sq_sum = 0.0f64;
        let mut x_abs_sum = 0.0f64;
        for &v in x {
            if !v.is_finite() {
                return Err(EngError::BadRequest(
                    "certified head screen: input contains non-finite value".to_owned(),
                ));
            }
            let vf = v as f64;
            x_sq_sum += vf * vf;
            x_abs_sum += vf.abs();
        }

        let slack = accumulation_slack(self.dim);
        let x_l2 = if x_sq_sum == 0.0 {
            0.0
        } else {
            x_sq_sum.sqrt() * (1.0 + slack) + f64::MIN_POSITIVE
        };
        let x_l1 = if x_abs_sum == 0.0 {
            0.0
        } else {
            x_abs_sum * (1.0 + slack) + f64::MIN_POSITIVE
        };
        if !x_l2.is_finite() || !x_l1.is_finite() {
            return Err(EngError::BadRequest(
                "certified head screen: input norm overflowed f64".to_owned(),
            ));
        }

        let rounding_scale = 4.0 * slack;
        let mut uppers = Vec::with_capacity(self.vocab);
        let mut best_lb = f64::NEG_INFINITY;

        for v in 0..self.vocab {
            let scale = self.scales[v] as f64;
            let q_row = &self.quantized[v * self.dim..(v + 1) * self.dim];
            let approx = if scale == 0.0 {
                0.0
            } else {
                let mut q_dot = 0.0f64;
                for (&q, &xv) in q_row.iter().zip(x.iter()) {
                    q_dot += (q as f64) * (xv as f64);
                }
                scale * q_dot
            };

            let bound_l2 = self.err_l2[v] * x_l2;
            let bound_linf = self.err_linf[v] * x_l1;
            let quant_bound = bound_l2.min(bound_linf);
            let row_max_bound = scale * 127.0;
            let rounding_eps =
                rounding_scale * row_max_bound * x_l1 + 4.0 * f64::EPSILON * approx.abs();
            let margin = quant_bound + rounding_eps;

            let lower = approx - margin;
            let upper = approx + margin;
            if lower > best_lb {
                best_lb = lower;
            }
            uppers.push(upper);
        }

        let mut best_id = 0usize;
        let mut best_exact = f64::NEG_INFINITY;
        let mut rescored = 0usize;

        for (v, &upper) in uppers.iter().enumerate() {
            if upper < best_lb {
                continue;
            }
            let logit = exact_row(v);
            if !logit.is_finite() {
                return Err(EngError::ModelOutput(format!(
                    "certified head screen: exact scorer returned non-finite logit for token {v}"
                )));
            }
            rescored += 1;
            // Strict greater-than on ascending `v` preserves lowest-id tie breaking.
            if rescored == 1 || logit > best_exact {
                best_exact = logit;
                best_id = v;
            }
        }

        if rescored == 0 {
            return Err(EngError::ModelOutput(
                "certified head screen: screening produced zero candidate rows".to_owned(),
            ));
        }

        Ok(CertArgmaxResult {
            token_id: best_id as u32,
            exact_logit: best_exact,
            candidates_rescored: rescored,
            vocab: self.vocab,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64 generator for reproducible test matrices.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Uniform in `[-1.0, 1.0)`.
        fn signed_f32(&mut self) -> f32 {
            let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            unit * 2.0 - 1.0
        }
    }

    fn brute_force_argmax(weights: &[f32], vocab: usize, dim: usize, x: &[f32]) -> (u32, f64) {
        let mut best_id = 0u32;
        let mut best_val = f64::NEG_INFINITY;
        for v in 0..vocab {
            let row = &weights[v * dim..(v + 1) * dim];
            let val = exact_dot_f64(row, x);
            if v == 0 || val > best_val {
                best_val = val;
                best_id = v as u32;
            }
        }
        (best_id, best_val)
    }

    #[test]
    fn cert_head_matches_brute_force_across_skewed_flat_negative_and_zero_cases() {
        let mut rng = Rng(0x5EED_CAFE_0001);
        let vocab = 256;
        let dim = 64;

        // 1. Random signed weights with a few all-zero rows and strong negative rows.
        let mut weights = vec![0.0f32; vocab * dim];
        for v in 0..vocab {
            if v == 0 || v == 17 || v == vocab - 1 {
                continue;
            }
            let row_scale = if v % 5 == 0 { -2.5 } else { 1.0 };
            for d in 0..dim {
                weights[v * dim + d] = rng.signed_f32() * row_scale;
            }
        }

        let screen = CertifiedHeadScreen::from_row_major(&weights, vocab, dim).unwrap();
        assert_eq!(screen.vocab(), vocab);
        assert_eq!(screen.dim(), dim);
        assert_eq!(screen.err_l2()[0], 0.0);
        assert_eq!(screen.scales()[0], 0.0);

        for trial in 0..40 {
            let mut x = vec![0.0f32; dim];
            for v in &mut x {
                *v = rng.signed_f32() * (if trial % 4 == 0 { 0.01 } else { 3.0 });
            }
            // Also test all-negative logits (where winning row is a zero row with logit 0.0).
            if trial == 39 {
                for row in weights.chunks_exact_mut(dim).skip(1) {
                    for w in row {
                        *w = -w.abs() - 0.5;
                    }
                }
                let neg_screen = CertifiedHeadScreen::from_row_major(&weights, vocab, dim).unwrap();
                let pos_x = vec![1.0f32; dim];
                let (bf_id, bf_val) = brute_force_argmax(&weights, vocab, dim, &pos_x);
                let got = neg_screen
                    .certify_argmax(&pos_x, |v| {
                        exact_dot_f64(&weights[v * dim..(v + 1) * dim], &pos_x)
                    })
                    .unwrap();
                assert_eq!(got.token_id, bf_id);
                assert_eq!(got.exact_logit, bf_val);
                break;
            }

            let (bf_id, bf_val) = brute_force_argmax(&weights, vocab, dim, &x);
            let got = screen
                .certify_argmax(&x, |v| exact_dot_f64(&weights[v * dim..(v + 1) * dim], &x))
                .unwrap();
            assert_eq!(got.token_id, bf_id, "trial {trial} argmax mismatch");
            assert_eq!(got.exact_logit, bf_val, "trial {trial} logit mismatch");
        }
    }

    #[test]
    fn cert_head_preserves_lowest_id_tie_breaking_and_near_ties() {
        let vocab = 64;
        let dim = 32;
        let mut weights = vec![0.0f32; vocab * dim];

        // Exact ties at rows 7, 19, and 53 with identical non-trivial fractions.
        let base_row: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.137 - 2.1).sin()).collect();
        for &idx in &[7usize, 19, 53] {
            weights[idx * dim..(idx + 1) * dim].copy_from_slice(&base_row);
        }
        // Near-tie row 3 slightly below exact ties.
        for (d, &v) in base_row.iter().enumerate() {
            weights[3 * dim + d] = v * (1.0 - 1e-6);
        }

        let x: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.29 + 0.5).cos()).collect();
        let screen = CertifiedHeadScreen::from_row_major(&weights, vocab, dim).unwrap();
        let (bf_id, bf_val) = brute_force_argmax(&weights, vocab, dim, &x);
        let got = screen
            .certify_argmax(&x, |v| exact_dot_f64(&weights[v * dim..(v + 1) * dim], &x))
            .unwrap();
        assert_eq!(bf_id, 7);
        assert_eq!(got.token_id, 7);
        assert_eq!(got.exact_logit, bf_val);

        // Zero input makes every row tie at 0.0 -> lowest id 0 must win.
        let zero_x = vec![0.0f32; dim];
        let got_zero = screen
            .certify_argmax(&zero_x, |v| {
                exact_dot_f64(&weights[v * dim..(v + 1) * dim], &zero_x)
            })
            .unwrap();
        assert_eq!(got_zero.token_id, 0);
        assert_eq!(got_zero.exact_logit, 0.0);
    }

    #[test]
    fn cert_head_survives_adversarial_quantization_residual_aligned_with_x() {
        // Construct two rows that quantize to identical i8 vectors and scales, while differing
        // strictly inside the half-step quantization residual aligned along `x`.
        let dim = 64;
        let vocab = 16;
        let mut weights = vec![0.0f32; vocab * dim];

        // Scale will be 127.0 / 127.0 = 1.0 because element 0 is 127.0.
        // Elements 1..dim sit near integers +/- 0.49 so they quantize identically to 0.
        let mut x = vec![0.0f32; dim];
        x[0] = 0.0;
        for v in x.iter_mut().skip(1) {
            *v = 1.0;
        }

        for v in 0..vocab {
            weights[v * dim] = 127.0;
            let residual = if v == 11 {
                0.49f32
            } else if v == 4 {
                0.4899f32
            } else {
                -0.49f32
            };
            for d in 1..dim {
                weights[v * dim + d] = residual;
            }
        }

        let screen = CertifiedHeadScreen::from_row_major(&weights, vocab, dim).unwrap();
        // Verify row 4 and row 11 really quantized to identical codes and scales.
        assert_eq!(screen.scales()[4], screen.scales()[11]);
        assert_eq!(screen.quantized_row(4), screen.quantized_row(11));

        let (bf_id, bf_val) = brute_force_argmax(&weights, vocab, dim, &x);
        let got = screen
            .certify_argmax(&x, |v| exact_dot_f64(&weights[v * dim..(v + 1) * dim], &x))
            .unwrap();
        assert_eq!(bf_id, 11);
        assert_eq!(got.token_id, bf_id);
        assert_eq!(got.exact_logit, bf_val);
    }

    #[test]
    fn cert_head_peaked_realistic_vocab_rescores_under_ten_percent() {
        let mut rng = Rng(0xA11C_E501_0042);
        let vocab = 4096;
        let dim = 128;
        let mut weights = vec![0.0f32; vocab * dim];
        for w in &mut weights {
            *w = rng.signed_f32() * 0.25;
        }
        let mut x = vec![0.0f32; dim];
        for xv in &mut x {
            *xv = rng.signed_f32();
        }
        // Align one winning row strongly with `x` (typical peaked next-token logit distribution).
        let winner = 2718;
        for d in 0..dim {
            weights[winner * dim + d] = x[d] * 1.5;
        }

        let screen = CertifiedHeadScreen::from_row_major(&weights, vocab, dim).unwrap();
        let (bf_id, bf_val) = brute_force_argmax(&weights, vocab, dim, &x);
        let got = screen
            .certify_argmax(&x, |v| exact_dot_f64(&weights[v * dim..(v + 1) * dim], &x))
            .unwrap();

        assert_eq!(got.token_id, winner as u32);
        assert_eq!(got.token_id, bf_id);
        assert_eq!(got.exact_logit, bf_val);
        assert!(
            got.candidates_rescored * 10 < vocab,
            "expected <10% candidates rescored, got {} / {}",
            got.candidates_rescored,
            vocab
        );
        assert!(got.pruning_ratio() > 0.90);
        assert!(screen.screen_bytes() < weights.len() * size_of::<f32>());
    }

    #[test]
    fn cert_head_refuses_invalid_shapes_and_non_finite_values() {
        assert!(CertifiedHeadScreen::from_row_major(&[], 0, 4).is_err());
        assert!(CertifiedHeadScreen::from_row_major(&[], 4, 0).is_err());
        assert!(CertifiedHeadScreen::from_row_major(&[1.0; 7], 2, 4).is_err());
        assert!(CertifiedHeadScreen::from_row_major(&[1.0, f32::NAN, 0.0, 0.0], 1, 4).is_err());
        assert!(
            CertifiedHeadScreen::from_row_major(&[1.0, f32::INFINITY, 0.0, 0.0], 1, 4).is_err()
        );

        let screen = CertifiedHeadScreen::from_row_major(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        assert!(screen.certify_argmax(&[1.0], |_| 0.0).is_err());
        assert!(screen.certify_argmax(&[1.0, f32::NAN], |_| 0.0).is_err());
        assert!(
            screen
                .certify_argmax(&[1.0, f32::NEG_INFINITY], |_| 0.0)
                .is_err()
        );
        assert!(matches!(
            screen.certify_argmax(&[1.0, 1.0], |_| f64::NAN),
            Err(EngError::ModelOutput(_))
        ));
    }
}
