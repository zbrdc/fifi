//! Shared numerical parity helpers for host, CUDA, and Metal unit tests.
//!
//! Ordinary float comparisons (`f32::max`, raw `.to_bits()` equality, and unguarded error loops)
//! can mask `NaN` or `±Inf` values when both paths fail identically or when `0.0f32.max(NaN)` drops
//! `NaN`. Every parity check here fails closed on any non-finite input or derived value.

fn strict_max_abs_diff_iter<I, J>(a_len: usize, b_len: usize, a: I, b: J) -> f64
where
    I: IntoIterator<Item = f64>,
    J: IntoIterator<Item = f64>,
{
    if a_len != b_len {
        return f64::INFINITY;
    }
    let mut max_abs = 0.0f64;
    for (x, y) in a.into_iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return f64::INFINITY;
        }
        let diff = (x - y).abs();
        if !diff.is_finite() {
            return f64::INFINITY;
        }
        if diff > max_abs {
            max_abs = diff;
        }
    }
    max_abs
}

fn strict_rel_err_stats_iter<I, J>(
    a_len: usize,
    b_len: usize,
    a: I,
    b: J,
    floor: f64,
) -> Option<(f64, f64)>
where
    I: IntoIterator<Item = f64>,
    J: IntoIterator<Item = f64>,
{
    if a_len != b_len || !floor.is_finite() || floor <= 0.0 {
        return None;
    }
    let mut max_rel = 0.0f64;
    let mut sum_rel = 0.0f64;
    for (x, y) in a.into_iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let diff = (x - y).abs();
        let denom = x.abs().max(y.abs()).max(floor);
        let rel = diff / denom;
        if !rel.is_finite() {
            return None;
        }
        if rel > max_rel {
            max_rel = rel;
        }
        sum_rel += rel;
        if !sum_rel.is_finite() {
            return None;
        }
    }
    Some((max_rel, sum_rel))
}

fn f64_to_strict_f32_bound(v: f64) -> f32 {
    let f = v as f32;
    if f.is_finite() { f } else { f32::INFINITY }
}

/// Panics on the first non-finite `f32` value in `values`.
pub(crate) fn assert_all_finite(label: &str, values: &[f32]) {
    for (i, &v) in values.iter().enumerate() {
        assert!(
            v.is_finite(),
            "{label}: non-finite f32 at index {i}: {v:?} (bits=0x{:08x})",
            v.to_bits()
        );
    }
}

/// Panics on the first non-finite `f64` value in `values`.
pub(crate) fn assert_all_finite_f64(label: &str, values: &[f64]) {
    for (i, &v) in values.iter().enumerate() {
        assert!(
            v.is_finite(),
            "{label}: non-finite f64 at index {i}: {v:?} (bits=0x{:016x})",
            v.to_bits()
        );
    }
}

/// Asserts `min_max_abs` is finite and positive, and `values` is non-empty, all finite,
/// and reaches at least `min_max_abs`.
pub(crate) fn assert_non_trivial_finite(label: &str, values: &[f32], min_max_abs: f32) {
    assert!(
        min_max_abs.is_finite() && min_max_abs > 0.0,
        "{label}: invalid non-trivial threshold min_max_abs={min_max_abs:?}"
    );
    assert!(!values.is_empty(), "{label}: output buffer is empty");
    assert_all_finite(label, values);
    let max_abs = values.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(
        max_abs >= min_max_abs,
        "{label}: trivial zero/underflow signal max_abs={max_abs:.6e} < {min_max_abs:.6e}"
    );
}

/// Maximum `|a[i] - b[i]|`, returning `f32::INFINITY` on length mismatch or any non-finite input.
pub(crate) fn strict_max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    let diff = strict_max_abs_diff_iter(
        a.len(),
        b.len(),
        a.iter().copied().map(f64::from),
        b.iter().copied().map(f64::from),
    );
    let diff32 = diff as f32;
    if diff32.is_finite() {
        diff32
    } else {
        f32::INFINITY
    }
}

/// Maximum `|a[i] - b[i]|` for `f64`, returning `f64::INFINITY` on length mismatch or non-finite values.
pub(crate) fn strict_max_abs_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    strict_max_abs_diff_iter(a.len(), b.len(), a.iter().copied(), b.iter().copied())
}

/// Maximum `|a[i] - b[i]| / max(|a[i]|, |b[i]|, floor)`, returning `f32::INFINITY` on length
/// mismatch, non-positive `floor`, or any non-finite input.
pub(crate) fn strict_max_rel_err(a: &[f32], b: &[f32], floor: f32) -> f32 {
    if !floor.is_finite() || floor <= 0.0 {
        return f32::INFINITY;
    }
    strict_rel_err_stats_iter(
        a.len(),
        b.len(),
        a.iter().copied().map(f64::from),
        b.iter().copied().map(f64::from),
        f64::from(floor),
    )
    .map_or(f32::INFINITY, |(max_rel, _)| {
        f64_to_strict_f32_bound(max_rel)
    })
}

/// Mean `|a[i] - b[i]| / max(|a[i]|, |b[i]|, floor)`, returning `f32::INFINITY` on empty slices,
/// length mismatch, non-positive `floor`, or any non-finite input.
pub(crate) fn strict_mean_rel_err(a: &[f32], b: &[f32], floor: f32) -> f32 {
    if a.is_empty() || !floor.is_finite() || floor <= 0.0 {
        return f32::INFINITY;
    }
    strict_rel_err_stats_iter(
        a.len(),
        b.len(),
        a.iter().copied().map(f64::from),
        b.iter().copied().map(f64::from),
        f64::from(floor),
    )
    .map_or(f32::INFINITY, |(_, sum_rel)| {
        f64_to_strict_f32_bound(sum_rel / a.len() as f64)
    })
}

/// `f64` variant of [`strict_max_rel_err`].
pub(crate) fn strict_max_rel_err_f64(a: &[f64], b: &[f64], floor: f64) -> f64 {
    strict_rel_err_stats_iter(
        a.len(),
        b.len(),
        a.iter().copied(),
        b.iter().copied(),
        floor,
    )
    .map_or(f64::INFINITY, |(max_rel, _)| max_rel)
}

/// Verifies equal length, finiteness on both `want` and `got`, and exact IEEE-754 bit equality.
///
/// Finite `-0.0` vs `+0.0` stays distinct; finite subnormals compare cleanly; any `NaN` or `±Inf`
/// (even bit-identical pairs) panics immediately.
pub(crate) fn assert_bits_eq_finite(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: length mismatch (got={}, want={})",
        got.len(),
        want.len()
    );
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            w.is_finite(),
            "{label}: non-finite reference at index {i}: {w:?} (bits=0x{:08x})",
            w.to_bits()
        );
        assert!(
            g.is_finite(),
            "{label}: non-finite candidate at index {i}: {g:?} (bits=0x{:08x})",
            g.to_bits()
        );
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}: bitwise mismatch at index {i}: got={g:?} (0x{:08x}), want={w:?} (0x{:08x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn ordered_f32_index(x: f32) -> i32 {
    let bits = x.to_bits();
    let mag = (bits & 0x7fff_ffff) as i32;
    if (bits & 0x8000_0000) != 0 { -mag } else { mag }
}

/// Exact ULP distance between finite `a` and `b`, or `Err` if either operand is non-finite.
pub(crate) fn strict_ulp_apart(a: f32, b: f32) -> Result<u32, String> {
    if !a.is_finite() || !b.is_finite() {
        return Err(format!(
            "non-finite ULP operand: a={a:?} (0x{:08x}), b={b:?} (0x{:08x})",
            a.to_bits(),
            b.to_bits()
        ));
    }
    Ok(ordered_f32_index(a).abs_diff(ordered_f32_index(b)))
}

/// Verifies equal length, finiteness, and `strict_ulp_apart(g, w) <= max_ulp` for every element.
pub(crate) fn assert_ulp_within(label: &str, got: &[f32], want: &[f32], max_ulp: u32) {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: length mismatch (got={}, want={})",
        got.len(),
        want.len()
    );
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let ulp = strict_ulp_apart(g, w)
            .unwrap_or_else(|err| panic!("{label}: non-finite ULP at index {i}: {err}"));
        assert!(
            ulp <= max_ulp,
            "{label}: ULP mismatch at index {i}: got={g:?} (0x{:08x}), want={w:?} (0x{:08x}), ulp={ulp} > max_ulp={max_ulp}",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// Strict cosine similarity in `f64`, propagating `f64::NAN` on any non-finite element,
/// overflowed norm/dot, length mismatch, or `||a|| * ||b|| < min_denom`.
pub(crate) fn strict_cosine(a: &[f32], b: &[f32], min_denom: f64) -> f64 {
    if a.len() != b.len() || a.is_empty() || !min_denom.is_finite() || min_denom <= 0.0 {
        return f64::NAN;
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return f64::NAN;
        }
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    if !dot.is_finite() || !na.is_finite() || !nb.is_finite() {
        return f64::NAN;
    }
    let denom = na.sqrt() * nb.sqrt();
    if !denom.is_finite() || denom < min_denom {
        return f64::NAN;
    }
    let cos = dot / denom;
    if cos.is_finite() { cos } else { f64::NAN }
}

/// Strict root-mean-square magnitude in `f64`, returning `f32::NAN` on an empty slice, any
/// non-finite element, or non-finite result.
pub(crate) fn strict_rms(values: &[f32]) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    let mut sum_sq = 0.0f64;
    for &v in values {
        if !v.is_finite() {
            return f32::NAN;
        }
        let fv = f64::from(v);
        sum_sq += fv * fv;
    }
    if !sum_sq.is_finite() {
        return f32::NAN;
    }
    let rms = (sum_sq / values.len() as f64).sqrt() as f32;
    if rms.is_finite() { rms } else { f32::NAN }
}

/// Bounds for cross-precision numerical checks comparing distinct arithmetic paths (for example
/// CPU unquantized `f32` vs GPU `Q8_1` activation-quantized execution).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CrossPrecisionBounds {
    /// Minimum required `max(|want|)` to reject trivial zero or underflow reference vectors.
    pub(crate) min_ref_max_abs: f32,
    /// Minimum required cosine similarity (`strict_cosine(got, want, 1e-12)`).
    pub(crate) min_cosine: f64,
    /// Maximum allowed `max(|got - want|) / strict_rms(want)`.
    pub(crate) max_rms_rel_abs: f32,
    /// Relative-error denominator floor as a fraction of `strict_rms(want)` so near-zero
    /// cancellation coordinates remain bounded against signal scale (`expert_cpu_q8k.rs` style).
    pub(crate) floor_rms_fraction: f32,
    /// Absolute positive minimum floor on the relative-error denominator.
    pub(crate) min_floor: f32,
    /// Exclusive upper bound on mean relative error `strict_mean_rel_err(got, want, floor)`.
    pub(crate) max_mean_rel_err: f32,
    /// Exclusive upper bound on worst-coordinate relative error `strict_max_rel_err(got, want, floor)`.
    pub(crate) max_rel_err: f32,
}

/// Measured summary returned by [`assert_cross_precision_parity`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct CrossPrecisionMetrics {
    pub(crate) rms: f32,
    pub(crate) cosine: f64,
    pub(crate) max_abs: f32,
    pub(crate) rel_floor: f32,
    pub(crate) mean_rel_err: f32,
    pub(crate) max_rel_err: f32,
}

/// Verifies directional fidelity, RMS-normalized maximum absolute error, and RMS-floored mean/max
/// relative errors between a cross-precision candidate `got` and reference `want`, failing closed
/// on any non-finite value, degenerate vector, or invalid threshold.
pub(crate) fn assert_cross_precision_parity(
    label: &str,
    got: &[f32],
    want: &[f32],
    bounds: CrossPrecisionBounds,
) -> CrossPrecisionMetrics {
    assert!(
        bounds.min_ref_max_abs.is_finite() && bounds.min_ref_max_abs > 0.0,
        "{label}: invalid min_ref_max_abs={:?}",
        bounds.min_ref_max_abs
    );
    assert!(
        bounds.min_cosine.is_finite() && (-1.0..=1.0).contains(&bounds.min_cosine),
        "{label}: invalid min_cosine={:?}",
        bounds.min_cosine
    );
    assert!(
        bounds.max_rms_rel_abs.is_finite() && bounds.max_rms_rel_abs > 0.0,
        "{label}: invalid max_rms_rel_abs={:?}",
        bounds.max_rms_rel_abs
    );
    assert!(
        bounds.floor_rms_fraction.is_finite() && bounds.floor_rms_fraction > 0.0,
        "{label}: invalid floor_rms_fraction={:?}",
        bounds.floor_rms_fraction
    );
    assert!(
        bounds.min_floor.is_finite() && bounds.min_floor > 0.0,
        "{label}: invalid min_floor={:?}",
        bounds.min_floor
    );
    assert!(
        bounds.max_mean_rel_err.is_finite() && bounds.max_mean_rel_err > 0.0,
        "{label}: invalid max_mean_rel_err={:?}",
        bounds.max_mean_rel_err
    );
    assert!(
        bounds.max_rel_err.is_finite() && bounds.max_rel_err > 0.0,
        "{label}: invalid max_rel_err={:?}",
        bounds.max_rel_err
    );
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: length mismatch (got={}, want={})",
        got.len(),
        want.len()
    );

    assert_non_trivial_finite(&format!("{label} want"), want, bounds.min_ref_max_abs);
    assert_all_finite(&format!("{label} got"), got);

    let rms = strict_rms(want);
    assert!(
        rms.is_finite() && rms > 0.0,
        "{label}: non-finite or zero reference RMS {rms:?}"
    );
    let cosine = strict_cosine(got, want, 1e-12);
    assert!(
        cosine.is_finite() && cosine >= bounds.min_cosine,
        "{label}: cross-precision cosine diverged: cos={cosine:?} < {}",
        bounds.min_cosine
    );
    let max_abs = strict_max_abs_diff(got, want);
    let max_abs_limit = bounds.max_rms_rel_abs * rms;
    assert!(
        max_abs.is_finite() && max_abs_limit.is_finite() && max_abs <= max_abs_limit,
        "{label}: cross-precision max_abs={max_abs:.6e} > {}*rms ({max_abs_limit:.6e}, rms={rms:.6e})",
        bounds.max_rms_rel_abs
    );
    let rel_floor = (bounds.floor_rms_fraction * rms).max(bounds.min_floor);
    assert!(
        rel_floor.is_finite() && rel_floor > 0.0,
        "{label}: invalid derived rel_floor={rel_floor:?}"
    );
    let mean_rel_err = strict_mean_rel_err(got, want, rel_floor);
    assert!(
        mean_rel_err.is_finite() && mean_rel_err < bounds.max_mean_rel_err,
        "{label}: cross-precision mean_rel_err={mean_rel_err:.6e} >= {} (floor={rel_floor:.6e}, rms={rms:.6e})",
        bounds.max_mean_rel_err
    );
    let max_rel_err = strict_max_rel_err(got, want, rel_floor);
    assert!(
        max_rel_err.is_finite() && max_rel_err < bounds.max_rel_err,
        "{label}: cross-precision max_rel_err={max_rel_err:.6e} >= {} (floor={rel_floor:.6e}, max_abs={max_abs:.6e}, rms={rms:.6e}, cos={cosine:.8})",
        bounds.max_rel_err
    );
    CrossPrecisionMetrics {
        rms,
        cosine,
        max_abs,
        rel_floor,
        mean_rel_err,
        max_rel_err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_edge_cases_pass() {
        let edge_f32 = [0.0f32, -0.0, 1e-40, -1e-40, f32::MIN_POSITIVE, 42.5];
        assert_all_finite("edge_f32", &edge_f32);
        assert_bits_eq_finite("edge_f32", &edge_f32, &edge_f32);
        assert_all_finite_f64("edge_f64", &[0.0f64, -0.0, 1e-308, -1e-308, 1.0]);
        assert_non_trivial_finite("edge_f32", &edge_f32, 1.0);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn assert_all_finite_rejects_nan() {
        assert_all_finite("nan_case", &[1.0, f32::NAN]);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn assert_all_finite_rejects_pos_inf() {
        assert_all_finite("inf_case", &[1.0, f32::INFINITY]);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn assert_all_finite_rejects_neg_inf() {
        assert_all_finite("ninf_case", &[f32::NEG_INFINITY]);
    }

    #[test]
    #[should_panic(expected = "non-finite f64")]
    fn assert_all_finite_f64_rejects_nan() {
        assert_all_finite_f64("f64_nan", &[0.0, f64::NAN]);
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn assert_bits_eq_finite_rejects_bitwise_identical_nan_pair() {
        let bits = [f32::NAN, f32::NAN];
        assert_bits_eq_finite("bit_equal_nan", &bits, &bits);
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn assert_bits_eq_finite_rejects_bitwise_identical_pos_inf_pair() {
        let bits = [f32::INFINITY, 1.0];
        assert_bits_eq_finite("bit_equal_inf", &bits, &bits);
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn assert_bits_eq_finite_rejects_bitwise_identical_neg_inf_pair() {
        let bits = [f32::NEG_INFINITY, 1.0];
        assert_bits_eq_finite("bit_equal_ninf", &bits, &bits);
    }

    #[test]
    #[should_panic(expected = "bitwise mismatch")]
    fn assert_bits_eq_finite_preserves_signed_zero_distinction() {
        assert_bits_eq_finite("signed_zero", &[-0.0], &[0.0]);
    }

    #[test]
    #[should_panic(expected = "trivial zero/underflow")]
    fn assert_non_trivial_finite_rejects_all_zeros() {
        assert_non_trivial_finite("zeros", &[0.0; 4], 1e-4);
    }

    #[test]
    #[should_panic(expected = "invalid non-trivial threshold")]
    fn assert_non_trivial_finite_rejects_non_positive_or_nan_threshold() {
        assert_non_trivial_finite("bad_thresh", &[1.0], 0.0);
    }

    #[test]
    #[should_panic(expected = "invalid non-trivial threshold")]
    fn assert_non_trivial_finite_rejects_nan_threshold() {
        assert_non_trivial_finite("nan_thresh", &[1.0], f32::NAN);
    }

    #[test]
    fn strict_max_diffs_and_rel_errors_never_drop_non_finite() {
        assert_eq!(strict_max_abs_diff(&[1.0, 2.5], &[1.0, 2.0]), 0.5);
        assert_eq!(strict_max_abs_diff(&[1.0], &[1.0, 2.0]), f32::INFINITY);
        assert_eq!(
            strict_max_abs_diff(&[1.0, f32::NAN], &[1.0, 2.0]),
            f32::INFINITY
        );
        assert_eq!(
            strict_max_abs_diff(&[f32::INFINITY], &[f32::INFINITY]),
            f32::INFINITY
        );
        assert_eq!(
            strict_max_abs_diff(&[f32::NEG_INFINITY], &[0.0]),
            f32::INFINITY
        );

        assert_eq!(strict_max_abs_diff_f64(&[1.0, 4.0], &[1.0, 2.5]), 1.5);
        assert_eq!(
            strict_max_abs_diff_f64(&[0.0, f64::NAN], &[0.0, 1.0]),
            f64::INFINITY
        );
        assert_eq!(
            strict_max_abs_diff_f64(&[f64::INFINITY], &[f64::INFINITY]),
            f64::INFINITY
        );

        assert!((strict_max_rel_err(&[10.0], &[10.5], 1e-3) - (0.5 / 10.5)).abs() < 1e-6);
        assert_eq!(
            strict_max_rel_err(&[1.0, f32::NAN], &[1.0, f32::NAN], 1e-3),
            f32::INFINITY
        );
        assert_eq!(
            strict_max_rel_err(&[f32::INFINITY], &[1.0], 1e-3),
            f32::INFINITY
        );
        assert_eq!(strict_max_rel_err(&[1.0], &[1.0], 0.0), f32::INFINITY);
        assert_eq!(
            strict_max_rel_err_f64(&[1.0, f64::NEG_INFINITY], &[1.0, 0.0], 1e-6),
            f64::INFINITY
        );
        assert_eq!(strict_max_rel_err_f64(&[10.0], &[10.5], 1e-3), 0.5 / 10.5);
    }

    #[test]
    fn ulp_distance_and_cosine_fail_closed_on_non_finite() {
        assert_eq!(strict_ulp_apart(-0.0, 0.0), Ok(0));
        let sub_neg = f32::from_bits(0x8000_0001);
        let sub_pos = f32::from_bits(0x0000_0001);
        assert_eq!(strict_ulp_apart(sub_neg, sub_pos), Ok(2));
        let one_plus = f32::from_bits(1.0f32.to_bits() + 2);
        assert_eq!(strict_ulp_apart(1.0, one_plus), Ok(2));
        assert!(strict_ulp_apart(f32::NAN, f32::NAN).is_err());
        assert!(strict_ulp_apart(f32::INFINITY, 1.0).is_err());
        assert!(strict_ulp_apart(1.0, f32::NEG_INFINITY).is_err());

        assert_ulp_within(
            "finite_edges",
            &[-0.0, sub_neg, 1.0],
            &[0.0, sub_pos, f32::from_bits(1.0f32.to_bits() + 2)],
            2,
        );

        let cos_id = strict_cosine(&[1.0, -2.0, 0.5], &[1.0, -2.0, 0.5], 1e-12);
        assert!((cos_id - 1.0).abs() < 1e-12);
        assert!(strict_cosine(&[1.0, f32::NAN], &[1.0, 2.0], 1e-12).is_nan());
        assert!(strict_cosine(&[f32::INFINITY], &[1.0], 1e-12).is_nan());
        assert!(strict_cosine(&[f32::NEG_INFINITY], &[f32::NEG_INFINITY], 1e-12).is_nan());
        assert!(strict_cosine(&[0.0, 0.0], &[0.0, 0.0], 1e-12).is_nan());
        assert!(strict_cosine(&[1.0], &[1.0, 2.0], 1e-12).is_nan());
    }

    #[test]
    #[should_panic(expected = "non-finite ULP")]
    fn assert_ulp_within_rejects_nan_pair() {
        assert_ulp_within("nan_ulp", &[f32::NAN], &[f32::NAN], 0);
    }

    #[test]
    #[should_panic(expected = "ULP mismatch")]
    fn assert_ulp_within_rejects_excess_ulp() {
        let one_plus2 = f32::from_bits(1.0f32.to_bits() + 2);
        assert_ulp_within("too_far", &[one_plus2], &[1.0], 1);
    }

    fn cross_bounds_sample() -> CrossPrecisionBounds {
        CrossPrecisionBounds {
            min_ref_max_abs: 1e-3,
            min_cosine: 0.9999,
            max_rms_rel_abs: 2.5e-3,
            floor_rms_fraction: 0.05,
            min_floor: 1e-3,
            max_mean_rel_err: 1e-2,
            max_rel_err: 5e-2,
        }
    }

    #[test]
    fn strict_rms_and_cross_precision_parity_cover_valid_and_degenerate_inputs() {
        assert!((strict_rms(&[3.0, -4.0]) - (12.5f64).sqrt() as f32).abs() < 1e-6);
        assert!(strict_rms(&[]).is_nan());
        assert!(strict_rms(&[1.0, f32::NAN]).is_nan());
        assert!(strict_rms(&[f32::INFINITY, 1.0]).is_nan());
        assert!(strict_rms(&[f32::NEG_INFINITY, 1.0]).is_nan());
        // `f64` accumulation prevents intermediate square overflow up to `f32::MAX`.
        assert_eq!(strict_rms(&[f32::MAX; 4]), f32::MAX);

        assert_eq!(strict_mean_rel_err(&[], &[], 1e-3), f32::INFINITY);
        assert_eq!(
            strict_mean_rel_err(&[1.0, f32::NAN], &[1.0, 2.0], 1e-3),
            f32::INFINITY
        );
        assert!(
            (strict_mean_rel_err(&[10.0, 10.0], &[10.5, 10.0], 1e-3) - 0.5 / 21.0).abs() < 1e-6
        );

        let want = [80.0, -80.0, 1.0, 90.0];
        let got = [80.04, -80.02, 1.04, 89.97];
        let metrics = assert_cross_precision_parity("cross_ok", &got, &want, cross_bounds_sample());
        assert!(metrics.cosine >= 0.9999);
        assert!(metrics.max_abs <= 2.5e-3 * metrics.rms);
        assert!(metrics.mean_rel_err < 1e-2);
        assert!(metrics.max_rel_err < 5e-2);
    }

    #[test]
    #[should_panic(expected = "non-finite f32")]
    fn assert_cross_precision_parity_rejects_nan_got() {
        assert_cross_precision_parity(
            "cross_nan",
            &[80.0, f32::NAN, 80.0, 80.0],
            &[80.0, 80.0, 80.0, 80.0],
            cross_bounds_sample(),
        );
    }

    #[test]
    #[should_panic(expected = "cross-precision cosine diverged")]
    fn assert_cross_precision_parity_rejects_cosine_violation() {
        let mut bounds = cross_bounds_sample();
        bounds.max_rms_rel_abs = 2.0;
        bounds.max_mean_rel_err = 2.0;
        bounds.max_rel_err = 2.0;
        assert_cross_precision_parity("cross_cos", &[80.0, -80.0], &[80.0, 80.0], bounds);
    }

    #[test]
    #[should_panic(expected = "cross-precision max_abs=")]
    fn assert_cross_precision_parity_rejects_excess_rms_rel_abs() {
        assert_cross_precision_parity(
            "cross_abs",
            &[80.5, 80.0, 80.0, 80.0],
            &[80.0, 80.0, 80.0, 80.0],
            cross_bounds_sample(),
        );
    }

    #[test]
    #[should_panic(expected = "cross-precision mean_rel_err=")]
    fn assert_cross_precision_parity_rejects_excess_mean_rel_err() {
        let mut bounds = cross_bounds_sample();
        bounds.max_rms_rel_abs = 1e-2;
        bounds.max_mean_rel_err = 1e-3;
        bounds.max_rel_err = 0.2;
        assert_cross_precision_parity(
            "cross_mean",
            &[80.15, 80.15, 80.15, 80.15],
            &[80.0, 80.0, 80.0, 80.0],
            bounds,
        );
    }

    #[test]
    #[should_panic(expected = "cross-precision max_rel_err=")]
    fn assert_cross_precision_parity_rejects_excess_max_rel_err() {
        let mut bounds = cross_bounds_sample();
        bounds.max_rms_rel_abs = 5e-3;
        bounds.max_mean_rel_err = 5e-2;
        bounds.max_rel_err = 2e-2;
        // Put the deviation at the near-zero cancellation element (`1.0` vs `1.25`) so
        // `max_abs = 0.25 <= 5e-3 * rms` and `mean_rel < 5e-2` both pass while `max_rel_err > 2e-2`.
        assert_cross_precision_parity(
            "cross_max_rel",
            &[80.0, 80.0, 80.0, 1.25],
            &[80.0, 80.0, 80.0, 1.0],
            bounds,
        );
    }

    #[test]
    #[should_panic(expected = "invalid max_rms_rel_abs=")]
    fn assert_cross_precision_parity_rejects_nan_bound() {
        let mut bounds = cross_bounds_sample();
        bounds.max_rms_rel_abs = f32::NAN;
        assert_cross_precision_parity("cross_bad_bound", &[80.0], &[80.0], bounds);
    }
}
