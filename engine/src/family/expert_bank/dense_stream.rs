//! Amortized per-token transfer cost pricing for streamed layer passes.

use crate::EngError;

fn driver_error(detail: String) -> EngError {
    EngError::BadRequest(format!("dense layer stream: {detail}"))
}

/// Effective per-token transfer cost across concurrent sequences and verification windows.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct AmortizedPassCost {
    pub(crate) streamed_bytes: u64,
    pub(crate) bw_gb_s: f64,
    pub(crate) active_rows: usize,
    pub(crate) verify_rows: usize,
    /// Total token rows amortized across one full pass (`active_rows * verify_rows`).
    pub(crate) effective_rows: usize,
    /// Total transfer wall time of one full weight pass at `bw_gb_s`, in milliseconds.
    pub(crate) pass_ms: f64,
    /// Effective weight bytes streamed per token row.
    pub(crate) bytes_per_token: f64,
    /// Effective transfer time per token row, in milliseconds.
    pub(crate) ms_per_token: f64,
    /// Bandwidth-ceiling token throughput (`effective_rows / pass_seconds`).
    pub(crate) tokens_per_second: f64,
}

/// Prices the effective per-token read cost of streaming `streamed_bytes` at `bw_gb_s` GB/s across
/// `active_rows` concurrent sequences each verifying `verify_rows` tokens in one pass.
pub(crate) fn amortized_pass_cost(
    streamed_bytes: u64,
    bw_gb_s: f64,
    active_rows: usize,
    verify_rows: usize,
) -> Result<AmortizedPassCost, EngError> {
    if !bw_gb_s.is_finite() || bw_gb_s <= 0.0 {
        return Err(driver_error(format!(
            "bandwidth {bw_gb_s} GB/s must be finite and positive"
        )));
    }
    if active_rows == 0 || verify_rows == 0 {
        return Err(driver_error(format!(
            "active_rows ({active_rows}) and verify_rows ({verify_rows}) must be positive"
        )));
    }
    let effective_rows = active_rows
        .checked_mul(verify_rows)
        .ok_or_else(|| driver_error("active_rows * verify_rows overflows usize".to_owned()))?;
    let pass_seconds = streamed_bytes as f64 / (bw_gb_s * 1e9);
    let pass_ms = pass_seconds * 1e3;
    let denom = effective_rows as f64;
    let bytes_per_token = streamed_bytes as f64 / denom;
    let ms_per_token = pass_ms / denom;
    let tokens_per_second = if pass_seconds > 0.0 {
        denom / pass_seconds
    } else {
        f64::INFINITY
    };
    Ok(AmortizedPassCost {
        streamed_bytes,
        bw_gb_s,
        active_rows,
        verify_rows,
        effective_rows,
        pass_ms,
        bytes_per_token,
        ms_per_token,
        tokens_per_second,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amortized_pass_cost_scales_with_active_sequences_and_verify_windows() {
        let solo = amortized_pass_cost(30_000_000_000, 30.0, 1, 1).unwrap();
        assert_eq!(solo.effective_rows, 1);
        assert!((solo.pass_ms - 1_000.0).abs() < 1e-6);
        assert!((solo.ms_per_token - 1_000.0).abs() < 1e-6);
        assert!((solo.tokens_per_second - 1.0).abs() < 1e-6);

        let batched = amortized_pass_cost(30_000_000_000, 30.0, 4, 4).unwrap();
        assert_eq!(batched.effective_rows, 16);
        assert!((batched.bytes_per_token - 30_000_000_000.0 / 16.0).abs() < 1e-3);
        assert!((batched.ms_per_token - 62.5).abs() < 1e-6);
        assert!((batched.tokens_per_second - 16.0).abs() < 1e-6);

        assert!(amortized_pass_cost(1_000, 0.0, 1, 1).is_err());
        assert!(amortized_pass_cost(1_000, f64::NAN, 1, 1).is_err());
        assert!(amortized_pass_cost(1_000, 10.0, 0, 1).is_err());
        assert!(amortized_pass_cost(1_000, 10.0, 1, 0).is_err());
    }
}
