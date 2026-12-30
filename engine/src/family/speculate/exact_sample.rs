//! Counter-hash deterministic exact speculative rejection sampling.
//!
//! Random draws are pure functions of `(seed, abs_pos, case)` using SplitMix64 mixing of `seed`
//! and `3 * abs_pos + case`. Thus every acceptance decision and residual draw is invariant to batch
//! size, row ordering, speculation depth, and prefix cache hits.
//!
//! Given target distribution `q` and draft distribution `p`, the verifier accepts proposed token
//! `d` with probability `min(1, q(d) / p(d))`. It evaluates that probability in log space. On the
//! first rejection, it samples a corrected token from the normalized residual distribution
//! `max(q - alpha * p, 0)`. That residual uses `alpha = exp(-5e-5)`. For negligible residual mass,
//! the verifier falls back to `q`. The verifier sets any remaining draft positions after an
//! end-of-sequence token to zero.

use super::accept::Accepted;
use crate::{
    EngError,
    family::sampler::{SamplingParams, truncation_keep},
};

/// Residual damping factor `exp(-5e-5)` preventing total cancellation for equal `q` and `p`.
const RESIDUAL_LOG_ALPHA: f64 = -5e-5;
/// Minimum total residual mass before falling back cleanly to the target distribution `q`.
const RESIDUAL_MIN_SUM: f64 = 1e-12;

/// Independent stateless random stream lane at a sequence position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum SampleCase {
    /// Direct draw from the target distribution (plain decode or bonus row).
    Main = 0,
    /// Corrected draw from the residual distribution after draft rejection.
    Residual = 1,
    /// Acceptance coin flip against `min(1, q(d) / p(d))`.
    Accept = 2,
}

fn splitmix64_mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Stateless counter-based uniform draw in `[0, 1)` from `(seed, abs_pos, case)`.
///
/// Mixes `seed` and `3 * abs_pos + case` through SplitMix64 and converts the top 53 bits to a
/// double-precision unit interval value.
pub(crate) fn counter_uniform(seed: u64, abs_pos: u64, case: SampleCase) -> f64 {
    let counter = abs_pos.wrapping_mul(3).wrapping_add(case as u64);
    let mixed = splitmix64_mix(splitmix64_mix(seed) ^ counter.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (mixed >> 11) as f64 / 9_007_199_254_740_992.0
}

/// The drafter's probability distribution for a proposed token.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DraftProb<'a> {
    /// Deterministic lookup or argmax draft where `p(draft) = 1` and `p(other) = 0`.
    OneHot,
    /// Full draft probability distribution over the same vocabulary as the target row.
    Distribution(&'a [f64]),
}

/// Verdict of exact speculative rejection sampling on one draft row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RowVerdict {
    /// True for an accepted proposed draft token.
    pub(crate) accepted: bool,
    /// Committed token: `draft` on acceptance, or the residual draw on rejection.
    pub(crate) token: u32,
    /// Acceptance probability `min(1, q(draft) / p(draft))` in `[0, 1]`.
    pub(crate) accept_prob: f64,
    /// Per-row calibration metric `1 - sum(residual)` in `[0, 1]`.
    pub(crate) overlap: f64,
}

/// Verdict of exact speculative rejection sampling across a window of drafts plus bonus row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ChainVerdict {
    /// Number of draft tokens accepted before the first rejection, EOS, or output limit.
    pub(crate) accepted_drafts: usize,
    /// Committed tokens in order: accepted drafts followed by the corrected or bonus token.
    pub(crate) tokens: Vec<u32>,
    /// True for a last committed token triggering the caller's EOS predicate.
    pub(crate) stopped: bool,
    /// Per-row calibration metric `1 - sum(residual)` for each draft position (0.0 after EOS).
    pub(crate) row_overlaps: Vec<f64>,
}

impl ChainVerdict {
    /// Converts this verdict into the window `Accepted` form consumed by `Window::commit`.
    pub(crate) fn to_accepted(&self) -> Accepted {
        Accepted {
            tokens: self.tokens.clone(),
            stopped: self.stopped,
        }
    }
}

/// Converts raw logits under `SamplingParams` into a normalized target probability vector `q`.
pub(crate) fn probs_from_logits(
    logits: &[f32],
    params: SamplingParams,
) -> Result<Vec<f64>, EngError> {
    if logits.is_empty() {
        return Err(EngError::ModelOutput("empty logits row".into()));
    }
    if logits.iter().any(|x| !x.is_finite()) {
        return Err(EngError::ModelOutput("non-finite logit in row".into()));
    }
    if params.is_greedy() {
        let mut best_id = 0usize;
        let mut best_val = logits[0];
        for (id, &val) in logits.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_id = id;
            }
        }
        let mut probs = vec![0.0; logits.len()];
        probs[best_id] = 1.0;
        return Ok(probs);
    }

    let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if params.top_k() > 0 && (params.top_k() as usize) < ranked.len() {
        ranked.truncate(params.top_k() as usize);
    }

    let inv_temp = 1.0 / params.temperature();
    let max_logit = f64::from(ranked[0].1);
    let mut weights = Vec::with_capacity(ranked.len());
    for &(_, logit) in &ranked {
        let w = ((f64::from(logit) - max_logit) * inv_temp).exp();
        weights.push(w);
    }

    let keep = truncation_keep(params, &weights);
    let kept_mass: f64 = weights
        .iter()
        .zip(&keep)
        .filter(|&(_, &kept)| kept)
        .map(|(&weight, _)| weight)
        .sum();
    let mut probs = vec![0.0; logits.len()];
    if kept_mass > 0.0 {
        for (&(id, _), (&w, &kept)) in ranked.iter().zip(weights.iter().zip(&keep)) {
            if kept {
                probs[id] = w / kept_mass;
            }
        }
    } else {
        probs[ranked[0].0] = 1.0;
    }
    Ok(probs)
}

/// Draws a token directly from target distribution `target_q` using `SampleCase::Main`.
pub(crate) fn sample_target_row(
    target_q: &[f64],
    seed: u64,
    abs_pos: u64,
) -> Result<u32, EngError> {
    let q_sum = validate_distribution(target_q, "target")?;
    let u = counter_uniform(seed, abs_pos, SampleCase::Main);
    Ok(sample_categorical_weighted(target_q, q_sum, u))
}

/// Runs exact speculative rejection sampling on one draft token at absolute position `abs_pos`.
pub(crate) fn verify_speculative_row(
    draft: u32,
    target_q: &[f64],
    draft_p: DraftProb<'_>,
    seed: u64,
    abs_pos: u64,
) -> Result<RowVerdict, EngError> {
    let q_sum = validate_distribution(target_q, "target")?;
    let draft_idx = draft as usize;
    if draft_idx >= target_q.len() {
        return Err(EngError::BadRequest(format!(
            "draft token {draft} exceeds vocabulary size {}",
            target_q.len()
        )));
    }
    let q_d = target_q[draft_idx] / q_sum;
    let u_accept = counter_uniform(seed, abs_pos, SampleCase::Accept);

    match draft_p {
        DraftProb::OneHot => {
            let accept_prob = if q_d > 0.0 {
                q_d.ln().min(0.0).exp()
            } else {
                0.0
            };
            let overlap = accept_prob.clamp(0.0, 1.0);
            if accept_prob > u_accept {
                return Ok(RowVerdict {
                    accepted: true,
                    token: draft,
                    accept_prob,
                    overlap,
                });
            }
            let u_res = counter_uniform(seed, abs_pos, SampleCase::Residual);
            let res_sum = (q_sum - target_q[draft_idx]).max(0.0);
            let token = if res_sum > RESIDUAL_MIN_SUM * q_sum {
                sample_categorical_excluding(target_q, draft_idx, res_sum, u_res)
            } else {
                sample_categorical_weighted(target_q, q_sum, u_res)
            };
            Ok(RowVerdict {
                accepted: false,
                token,
                accept_prob,
                overlap,
            })
        }
        DraftProb::Distribution(p) => {
            if p.len() != target_q.len() {
                return Err(EngError::BadRequest(format!(
                    "draft distribution length {} does not match target length {}",
                    p.len(),
                    target_q.len()
                )));
            }
            let p_sum = validate_distribution(p, "draft")?;
            let p_d = p[draft_idx] / p_sum;
            let accept_prob = if q_d <= 0.0 {
                0.0
            } else if p_d <= 0.0 {
                1.0
            } else {
                (q_d.ln() - p_d.ln()).min(0.0).exp()
            };

            let alpha = RESIDUAL_LOG_ALPHA.exp();
            let mut residual = Vec::with_capacity(target_q.len());
            let mut res_sum = 0.0;
            for (&qi, &pi) in target_q.iter().zip(p.iter()) {
                let r = (qi / q_sum - alpha * (pi / p_sum)).max(0.0);
                residual.push(r);
                res_sum += r;
            }
            let overlap = (1.0 - res_sum).clamp(0.0, 1.0);
            if accept_prob > u_accept {
                return Ok(RowVerdict {
                    accepted: true,
                    token: draft,
                    accept_prob,
                    overlap,
                });
            }
            let u_res = counter_uniform(seed, abs_pos, SampleCase::Residual);
            let token = if res_sum > RESIDUAL_MIN_SUM {
                sample_categorical_weighted(&residual, res_sum, u_res)
            } else {
                sample_categorical_weighted(target_q, q_sum, u_res)
            };
            Ok(RowVerdict {
                accepted: false,
                token,
                accept_prob,
                overlap,
            })
        }
    }
}

/// Builds the exact chain verdict from the device OneHot verifier's `(token, accepted)` rows. Row
/// `i < drafts.len()` is a draft row, and the last row is the bonus row. The rule stops at the
/// first rejection, EOS, or output limit, exactly as [`verify_speculative_chain`] does.
pub(crate) fn assemble_onehot_chain(
    rows: &[(u32, i32)],
    drafts: &[u32],
    eos: &[u32],
    limit: usize,
) -> ChainVerdict {
    let mut tokens = Vec::with_capacity(drafts.len() + 1);
    let mut accepted_drafts = 0usize;
    let mut stopped = false;
    let mut rejected = false;
    for (token, accepted) in rows.iter().take(drafts.len()) {
        if tokens.len() >= limit {
            break;
        }
        tokens.push(*token);
        if *accepted != 0 {
            accepted_drafts += 1;
            if eos.contains(token) {
                stopped = true;
                break;
            }
        } else {
            rejected = true;
            if eos.contains(token) {
                stopped = true;
            }
            break;
        }
    }
    if !rejected && !stopped && tokens.len() < limit {
        let bonus = rows[drafts.len()].0;
        tokens.push(bonus);
        if eos.contains(&bonus) {
            stopped = true;
        }
    }
    ChainVerdict {
        accepted_drafts,
        tokens,
        stopped,
        row_overlaps: vec![0.0; drafts.len()],
    }
}

/// Verifies a speculative chain of `k` drafts against `k + 1` target rows (`0..=k`).
///
/// Stops at the first rejection, EOS token, or `limit`. Remaining draft positions after EOS
/// receive zero acceptance and `0.0` overlap.
pub(crate) fn verify_speculative_chain(
    drafts: &[u32],
    target_rows: &[&[f64]],
    draft_rows: &[DraftProb<'_>],
    seed: u64,
    base_abs_pos: u64,
    limit: usize,
    is_eos: impl Fn(u32) -> bool,
) -> Result<ChainVerdict, EngError> {
    if target_rows.len() != drafts.len() + 1 {
        return Err(EngError::BadRequest(format!(
            "speculative chain expected {} target rows for {} drafts, got {}",
            drafts.len() + 1,
            drafts.len(),
            target_rows.len()
        )));
    }
    if draft_rows.len() != drafts.len() {
        return Err(EngError::BadRequest(format!(
            "speculative chain expected {} draft distributions, got {}",
            drafts.len(),
            draft_rows.len()
        )));
    }

    // Validate every row and draft up front in row order so malformed inputs are refused
    // deterministically, even when the output limit or an early EOS/rejection would stop before
    // reaching them. The device OneHot verifier marks every invalid row before chain assembly,
    // so this keeps host and device refusal order aligned.
    for (i, &draft) in drafts.iter().enumerate() {
        let target_q = target_rows[i];
        validate_distribution(target_q, "target")
            .map_err(|e| EngError::BadRequest(format!("row {i}: {}", e.describe())))?;
        if draft as usize >= target_q.len() {
            return Err(EngError::BadRequest(format!(
                "draft token {draft} at row {i} exceeds vocabulary size {}",
                target_q.len()
            )));
        }
        if let DraftProb::Distribution(p) = draft_rows[i] {
            if p.len() != target_q.len() {
                return Err(EngError::BadRequest(format!(
                    "draft distribution length {} at row {i} does not match target length {}",
                    p.len(),
                    target_q.len()
                )));
            }
            validate_distribution(p, "draft")
                .map_err(|e| EngError::BadRequest(format!("row {i}: {}", e.describe())))?;
        }
    }
    validate_distribution(target_rows[drafts.len()], "target")
        .map_err(|e| EngError::BadRequest(format!("row {}: {}", drafts.len(), e.describe())))?;

    let mut tokens = Vec::with_capacity(drafts.len() + 1);
    let mut row_overlaps = vec![0.0; drafts.len()];
    let mut accepted_drafts = 0usize;
    let mut stopped = false;

    if limit == 0 {
        return Ok(ChainVerdict {
            accepted_drafts: 0,
            tokens,
            stopped: false,
            row_overlaps,
        });
    }

    let mut rejected = false;
    for (i, (&draft, &draft_p)) in drafts.iter().zip(draft_rows.iter()).enumerate() {
        if tokens.len() >= limit {
            break;
        }
        let abs_pos = base_abs_pos + i as u64;
        let verdict = verify_speculative_row(draft, target_rows[i], draft_p, seed, abs_pos)?;
        row_overlaps[i] = verdict.overlap;
        tokens.push(verdict.token);
        if verdict.accepted {
            accepted_drafts += 1;
            if is_eos(verdict.token) {
                stopped = true;
                break;
            }
        } else {
            rejected = true;
            if is_eos(verdict.token) {
                stopped = true;
            }
            break;
        }
    }

    if !rejected && !stopped && tokens.len() < limit {
        let bonus_pos = base_abs_pos + drafts.len() as u64;
        let bonus = sample_target_row(target_rows[drafts.len()], seed, bonus_pos)?;
        tokens.push(bonus);
        if is_eos(bonus) {
            stopped = true;
        }
    }

    Ok(ChainVerdict {
        accepted_drafts,
        tokens,
        stopped,
        row_overlaps,
    })
}

fn validate_distribution(probs: &[f64], label: &str) -> Result<f64, EngError> {
    if probs.is_empty() {
        return Err(EngError::BadRequest(format!(
            "{label} distribution is empty"
        )));
    }
    let mut sum = 0.0;
    for &p in probs {
        if !p.is_finite() || p < 0.0 {
            return Err(EngError::BadRequest(format!(
                "{label} distribution holds invalid probability {p}"
            )));
        }
        sum += p;
    }
    if sum <= 0.0 {
        return Err(EngError::BadRequest(format!(
            "{label} distribution has zero mass"
        )));
    }
    Ok(sum)
}

fn sample_categorical_weighted(weights: &[f64], total: f64, u: f64) -> u32 {
    let target = u * total;
    let mut acc = 0.0;
    let mut last_nonzero = 0usize;
    for (idx, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            last_nonzero = idx;
            acc += w;
            if acc > target {
                return idx as u32;
            }
        }
    }
    last_nonzero as u32
}

fn sample_categorical_excluding(weights: &[f64], skip: usize, total: f64, u: f64) -> u32 {
    let target = u * total;
    let mut acc = 0.0;
    let mut last_nonzero = 0usize;
    for (idx, &w) in weights.iter().enumerate() {
        if idx == skip {
            continue;
        }
        if w > 0.0 {
            last_nonzero = idx;
            acc += w;
            if acc > target {
                return idx as u32;
            }
        }
    }
    last_nonzero as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Computes the two-sided one-sample Kolmogorov-Smirnov p-value for sorted `u in [0, 1)`.
    fn ks_uniform_p_value(sorted_u: &[f64]) -> f64 {
        let n = sorted_u.len() as f64;
        let mut d = 0.0_f64;
        for (i, &u) in sorted_u.iter().enumerate() {
            let hi = (i + 1) as f64 / n - u;
            let lo = u - i as f64 / n;
            d = d.max(hi).max(lo);
        }
        let sqrt_n = n.sqrt();
        // Stephens finite-sample adjustment to the asymptotic Kolmogorov distribution.
        let z = (sqrt_n + 0.12 + 0.11 / sqrt_n) * d;
        if z <= 0.0 {
            return 1.0;
        }
        let mut sum = 0.0;
        for k in 1..=64 {
            let kf = k as f64;
            let term = (-2.0 * kf * kf * z * z).exp();
            if k % 2 == 1 {
                sum += term;
            } else {
                sum -= term;
            }
            if term < 1e-15 {
                break;
            }
        }
        (2.0 * sum).clamp(0.0, 1.0)
    }

    fn randomized_pit_ks(samples: &[u32], target_q: &[f64], pit_seed: u64) -> f64 {
        let mut cdf = Vec::with_capacity(target_q.len() + 1);
        cdf.push(0.0);
        let mut acc = 0.0;
        for &q in target_q {
            acc += q;
            cdf.push(acc);
        }
        let mut pit_values = Vec::with_capacity(samples.len());
        for (i, &tok) in samples.iter().enumerate() {
            let idx = tok as usize;
            let jitter = counter_uniform(pit_seed, i as u64, SampleCase::Main);
            let u = cdf[idx] + jitter * target_q[idx];
            pit_values.push(u.clamp(0.0, 1.0));
        }
        pit_values.sort_by(f64::total_cmp);
        ks_uniform_p_value(&pit_values)
    }

    #[test]
    fn counter_uniform_is_in_unit_interval_and_invariant_to_batch_and_depth() {
        let seed = 0xDEAD_BEEF_CAFE_BABEu64;
        for pos in 0..256u64 {
            let m = counter_uniform(seed, pos, SampleCase::Main);
            let r = counter_uniform(seed, pos, SampleCase::Residual);
            let a = counter_uniform(seed, pos, SampleCase::Accept);
            assert!((0.0..1.0).contains(&m));
            assert!((0.0..1.0).contains(&r));
            assert!((0.0..1.0).contains(&a));
            assert_ne!(m, r);
            assert_ne!(r, a);
            assert_ne!(m, a);
        }

        // Same (seed, abs_pos) yields identical verdicts regardless of window depth or batch layout.
        let q = [0.55, 0.25, 0.12, 0.08];
        let p = [0.40, 0.35, 0.15, 0.10];
        let abs_pos = 42u64;
        let single =
            verify_speculative_row(1, &q, DraftProb::Distribution(&p), seed, abs_pos).unwrap();

        for depth in [1usize, 2, 4, 8] {
            let mut drafts = vec![1u32; depth];
            drafts[0] = 1;
            let target_rows = vec![&q[..]; depth + 1];
            let draft_rows = vec![DraftProb::Distribution(&p); depth];
            let chain = verify_speculative_chain(
                &drafts,
                &target_rows,
                &draft_rows,
                seed,
                abs_pos,
                100,
                |_| false,
            )
            .unwrap();
            assert_eq!(chain.tokens[0], single.token, "depth={depth}");
            assert_eq!(chain.accepted_drafts >= 1, single.accepted, "depth={depth}");
        }
    }

    #[test]
    fn forced_reject_commits_zero_drafts_and_matches_solo_target() {
        // Peaked / greedy target: all wrong drafts rejected, committed token equals solo target.
        let q_greedy = [0.0, 0.0, 1.0, 0.0];
        let drafts = [0u32, 1, 3];
        let target_rows = [&q_greedy[..], &q_greedy[..], &q_greedy[..], &q_greedy[..]];
        let draft_rows = [DraftProb::OneHot, DraftProb::OneHot, DraftProb::OneHot];

        for seed in 0..32u64 {
            for pos in 0..16u64 {
                let chain = verify_speculative_chain(
                    &drafts,
                    &target_rows,
                    &draft_rows,
                    seed,
                    pos,
                    16,
                    |_| false,
                )
                .unwrap();
                let solo = sample_target_row(&q_greedy, seed, pos).unwrap();
                assert_eq!(chain.accepted_drafts, 0);
                assert_eq!(chain.tokens, vec![solo]);
                assert_eq!(chain.row_overlaps, vec![0.0, 0.0, 0.0]);
            }
        }

        // Stochastic target with zero-support drafts: accepted=0, exact residual equals q.
        let q_stoch = [0.0, 0.6, 0.3, 0.1];
        let p_wrong = [1.0, 0.0, 0.0, 0.0];
        let mut samples = Vec::with_capacity(12_000);
        for pos in 0..12_000u64 {
            let verdict =
                verify_speculative_row(0, &q_stoch, DraftProb::Distribution(&p_wrong), 777, pos)
                    .unwrap();
            assert!(!verdict.accepted);
            assert_eq!(verdict.accept_prob, 0.0);
            assert!(verdict.overlap < 1e-12);
            samples.push(verdict.token);
        }
        let p_val = randomized_pit_ks(&samples, &q_stoch, 9_999);
        assert!(p_val > 1e-4, "forced-reject KS p-value too low: {p_val}");
    }

    #[test]
    fn eos_zeroes_remaining_acceptance_and_skips_bonus() {
        let q_eos = [0.0, 1.0, 0.0, 0.0];
        let q_next = [0.0, 0.0, 1.0, 0.0];
        let drafts = [1u32, 2, 2];
        let target_rows = [&q_eos[..], &q_next[..], &q_next[..], &q_next[..]];
        let draft_rows = [DraftProb::OneHot; 3];

        let chain =
            verify_speculative_chain(&drafts, &target_rows, &draft_rows, 123, 10, 100, |tok| {
                tok == 1
            })
            .unwrap();
        assert!(chain.stopped);
        assert_eq!(chain.accepted_drafts, 1);
        assert_eq!(chain.tokens, vec![1]);
        assert_eq!(chain.row_overlaps, vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn tiny_residual_falls_back_cleanly_to_target() {
        let q = [0.7, 0.2, 0.1];
        // When q == p exactly and accept_prob == 1.0, draft is accepted cleanly.
        let ok = verify_speculative_row(0, &q, DraftProb::Distribution(&q), 9, 5).unwrap();
        assert!(ok.accepted);
        assert_eq!(ok.token, 0);
        assert!((ok.overlap - 1.0).abs() < 1e-3);

        // One-hot draft where target puts 100% mass on the draft token still handles cleanly.
        let one_hot_q = [0.0, 1.0, 0.0];
        let verdict = verify_speculative_row(1, &one_hot_q, DraftProb::OneHot, 9, 6).unwrap();
        assert!(verdict.accepted);
        assert_eq!(verdict.token, 1);
        assert_eq!(verdict.overlap, 1.0);
    }

    #[test]
    fn randomized_pit_ks_test_proves_exact_distribution_match() {
        const N: usize = 20_000;

        // 1. Skewed target distribution with mismatched draft distribution.
        let q_skewed = [0.52, 0.24, 0.12, 0.06, 0.035, 0.015, 0.007, 0.003];
        let p_skewed = [0.30, 0.35, 0.15, 0.08, 0.05, 0.04, 0.02, 0.01];
        let mut spec_skewed = Vec::with_capacity(N);
        let mut direct_skewed = Vec::with_capacity(N);
        for pos in 0..N as u64 {
            let u_draft = counter_uniform(0x1111_2222, pos, SampleCase::Main);
            let draft = sample_categorical_weighted(&p_skewed, 1.0, u_draft);
            let v = verify_speculative_row(
                draft,
                &q_skewed,
                DraftProb::Distribution(&p_skewed),
                0x3333_4444,
                pos,
            )
            .unwrap();
            spec_skewed.push(v.token);
            direct_skewed.push(sample_target_row(&q_skewed, 0x5555_6666, pos).unwrap());
        }
        let p_spec_skewed = randomized_pit_ks(&spec_skewed, &q_skewed, 0xABCD_0001);
        let p_direct_skewed = randomized_pit_ks(&direct_skewed, &q_skewed, 0xABCD_0002);
        assert!(
            p_spec_skewed > 1e-4,
            "skewed speculative KS p-value failed: {p_spec_skewed}"
        );
        assert!(
            p_direct_skewed > 1e-4,
            "skewed direct KS p-value failed: {p_direct_skewed}"
        );

        // 2. Flat/uniform target distribution with heavily skewed draft distribution.
        let q_flat = [0.125; 8];
        let p_peaked = [0.65, 0.15, 0.05, 0.05, 0.04, 0.03, 0.02, 0.01];
        let mut spec_flat = Vec::with_capacity(N);
        for pos in 0..N as u64 {
            let u_draft = counter_uniform(0x7777_8888, pos, SampleCase::Main);
            let draft = sample_categorical_weighted(&p_peaked, 1.0, u_draft);
            let v = verify_speculative_row(
                draft,
                &q_flat,
                DraftProb::Distribution(&p_peaked),
                0x9999_AAAA,
                pos,
            )
            .unwrap();
            spec_flat.push(v.token);
        }
        let p_spec_flat = randomized_pit_ks(&spec_flat, &q_flat, 0xABCD_0003);
        assert!(
            p_spec_flat > 1e-4,
            "flat speculative KS p-value failed: {p_spec_flat}"
        );

        // 3. One-hot deterministic lookup draft against skewed target distribution.
        let mut spec_onehot = Vec::with_capacity(N);
        for pos in 0..N as u64 {
            let draft = (pos % 3) as u32;
            let v = verify_speculative_row(draft, &q_skewed, DraftProb::OneHot, 0xBBBB_CCCC, pos)
                .unwrap();
            spec_onehot.push(v.token);
        }
        let p_onehot = randomized_pit_ks(&spec_onehot, &q_skewed, 0xABCD_0004);
        assert!(
            p_onehot > 1e-4,
            "one-hot speculative KS p-value failed: {p_onehot}"
        );
    }

    #[test]
    fn probs_from_logits_respects_greedy_and_filtering() {
        let logits = [1.0f32, 3.0, 2.0, 0.5];
        let greedy = probs_from_logits(&logits, SamplingParams::greedy()).unwrap();
        assert_eq!(greedy, vec![0.0, 1.0, 0.0, 0.0]);

        let filtered =
            probs_from_logits(&logits, SamplingParams::new(1.0, 1.0, 2).unwrap()).unwrap();
        assert_eq!(filtered[0], 0.0);
        assert_eq!(filtered[3], 0.0);
        assert!((filtered[1] + filtered[2] - 1.0).abs() < 1e-12);
        assert!(filtered[1] > filtered[2]);
    }

    #[test]
    fn strict_chain_validation_refuses_later_malformed_inputs_before_early_stop() {
        let q = [1.0, 0.0, 0.0];
        let target_rows = [&q[..]; 4];
        let drafts = [0u32, 3, 4];
        let draft_rows = [DraftProb::OneHot; 3];

        // Row 0 is accepted and hits EOS, so the legacy chain would stop before rows 1 and 2.
        // Strict row-order validation still refuses the first malformed later draft (row 1).
        for limit in [8usize, 0usize] {
            let err = verify_speculative_chain(
                &drafts,
                &target_rows,
                &draft_rows,
                123,
                10,
                limit,
                |tok| tok == 0,
            )
            .unwrap_err();
            assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
            let msg = err.describe();
            assert!(msg.contains("at row 1"), "limit={limit}: {msg}");
            assert!(
                msg.contains("exceeds vocabulary size 3"),
                "limit={limit}: {msg}"
            );
        }

        // A malformed later target row is likewise refused even though row 0 stops the chain.
        let bad_q = [f64::NAN, 0.0, 0.0];
        let rows = [&q[..], &bad_q[..], &q[..]];
        let drafts = [0u32, 1];
        let draft_rows = [DraftProb::OneHot; 2];
        let err = verify_speculative_chain(&drafts, &rows, &draft_rows, 123, 10, 8, |tok| tok == 0)
            .unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
        let msg = err.describe();
        assert!(msg.contains("row 1"), "{msg}");
        assert!(msg.contains("target distribution"), "{msg}");
    }
}

#[cfg(test)]
mod onehot_chain_tests {
    use super::assemble_onehot_chain;

    #[test]
    fn all_drafts_accepted_adds_the_bonus_row() {
        let rows = vec![(10, 1), (11, 1), (12, 0)];
        let verdict = assemble_onehot_chain(&rows, &[10, 11], &[], 8);
        assert_eq!(verdict.accepted_drafts, 2);
        assert_eq!(verdict.tokens, vec![10, 11, 12]);
        assert!(!verdict.stopped);
    }

    #[test]
    fn first_rejection_commits_the_corrected_token_and_stops() {
        let rows = vec![(10, 1), (99, 0), (12, 0)];
        let verdict = assemble_onehot_chain(&rows, &[10, 11], &[], 8);
        assert_eq!(verdict.accepted_drafts, 1);
        assert_eq!(verdict.tokens, vec![10, 99]);
        assert!(!verdict.stopped);
    }

    #[test]
    fn eos_on_an_accepted_draft_stops_before_the_bonus() {
        let rows = vec![(10, 1), (7, 1), (12, 0)];
        let verdict = assemble_onehot_chain(&rows, &[10, 7], &[7], 8);
        assert_eq!(verdict.accepted_drafts, 2);
        assert_eq!(verdict.tokens, vec![10, 7]);
        assert!(verdict.stopped);
    }

    #[test]
    fn eos_on_a_rejected_row_stops_with_the_corrected_token() {
        let rows = vec![(10, 1), (7, 0), (12, 0)];
        let verdict = assemble_onehot_chain(&rows, &[10, 11], &[7], 8);
        assert_eq!(verdict.accepted_drafts, 1);
        assert_eq!(verdict.tokens, vec![10, 7]);
        assert!(verdict.stopped);
    }

    #[test]
    fn output_limit_truncates_before_the_bonus_row() {
        let rows = vec![(10, 1), (11, 1), (12, 0)];
        let verdict = assemble_onehot_chain(&rows, &[10, 11], &[], 2);
        assert_eq!(verdict.accepted_drafts, 2);
        assert_eq!(verdict.tokens, vec![10, 11]);
        assert!(!verdict.stopped);

        // limit == 0 emits no tokens and never stops.
        let empty = assemble_onehot_chain(&rows, &[10, 11], &[10], 0);
        assert_eq!(empty.accepted_drafts, 0);
        assert!(empty.tokens.is_empty());
        assert!(!empty.stopped);
        assert_eq!(empty.row_overlaps, vec![0.0, 0.0]);

        // limit < drafts.len() truncates mid-chain.
        let mid = assemble_onehot_chain(&rows, &[10, 11], &[], 1);
        assert_eq!(mid.accepted_drafts, 1);
        assert_eq!(mid.tokens, vec![10]);
        assert!(!mid.stopped);

        // EOS on the bonus row stops the chain after committing the bonus token.
        let eos_bonus = assemble_onehot_chain(&[(10, 1), (11, 1), (7, 0)], &[10, 11], &[7], 8);
        assert_eq!(eos_bonus.accepted_drafts, 2);
        assert_eq!(eos_bonus.tokens, vec![10, 11, 7]);
        assert!(eos_bonus.stopped);

        // Property sweep: assemble_onehot_chain matches verify_speculative_chain (OneHot, peaked
        // target distributions) across random drafts, target tokens, EOS masks, and output limits.
        use proptest::prelude::*;
        use proptest::test_runner::{Config, RngSeed, TestRunner};
        use std::cell::Cell;

        const VOCAB: usize = 8;
        let name = "speculate_onehot_chain_equiv";
        let seed = crate::property::report::seed_for(name);
        let cases = crate::property::report::bounded_cases();
        let started = std::time::Instant::now();
        let mut runner = TestRunner::new(Config {
            cases,
            failure_persistence: None,
            rng_seed: RngSeed::Fixed(seed),
            ..Config::default()
        });
        let strategy = (0usize..=6).prop_flat_map(|draft_len| {
            (
                proptest::collection::vec(0u32..(VOCAB as u32), draft_len),
                proptest::collection::vec(0u32..(VOCAB as u32), draft_len + 1),
                any::<u8>(),
                0usize..=(draft_len + 2),
                any::<u64>(),
            )
        });
        let checked_tokens = Cell::new(0u64);
        runner
            .run(&strategy, |(drafts, chosen, eos_mask, limit, case_seed)| {
                let rows: Vec<(u32, i32)> = chosen
                    .iter()
                    .enumerate()
                    .map(|(i, &tok)| {
                        let accepted = drafts.get(i).is_some_and(|&d| d == tok);
                        (tok, i32::from(accepted))
                    })
                    .collect();
                let eos: Vec<u32> = (0u32..(VOCAB as u32))
                    .filter(|&t| (eos_mask & (1u8 << t)) != 0)
                    .collect();
                let onehot_rows: Vec<[f64; VOCAB]> = chosen
                    .iter()
                    .map(|&tok| {
                        let mut row = [0.0; VOCAB];
                        row[tok as usize] = 1.0;
                        row
                    })
                    .collect();
                let target_refs: Vec<&[f64]> = onehot_rows.iter().map(|r| &r[..]).collect();
                let draft_probs = vec![super::DraftProb::OneHot; drafts.len()];

                let got = assemble_onehot_chain(&rows, &drafts, &eos, limit);
                let expected = super::verify_speculative_chain(
                    &drafts,
                    &target_refs,
                    &draft_probs,
                    case_seed,
                    0,
                    limit,
                    |t| eos.contains(&t),
                )
                .expect("peaked OneHot chain");

                prop_assert_eq!(got.accepted_drafts, expected.accepted_drafts);
                prop_assert_eq!(&got.tokens, &expected.tokens);
                prop_assert_eq!(got.stopped, expected.stopped);
                prop_assert_eq!(got.row_overlaps.len(), drafts.len());
                prop_assert!(got.tokens.len() <= limit);
                checked_tokens.set(checked_tokens.get() + got.tokens.len() as u64);
                Ok(())
            })
            .expect("assemble_onehot_chain equivalence property failed");
        crate::property::report::PropertyRun::new(
            name,
            seed,
            cases,
            started.elapsed(),
            vec![("checked_tokens", checked_tokens.get())],
        )
        .finish();
    }
}
