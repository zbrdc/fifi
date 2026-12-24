//! Bounded ddmin-style sequence reducer.
//!
//! The reducer is deliberately independent of proptest's structural shrinking so a failing
//! operation sequence can be minimized semantically (whole operations, not just enum values).

pub(crate) struct ShrinkResult<T> {
    pub value: Vec<T>,
    pub attempts: usize,
}

/// Returns a 1-minimal subsequence for which `still_fails` remains true. For an input that
/// does not fail, the result is the input itself. Each candidate is replayed on a fresh
/// model, so the predicate must be deterministic and side-effect free outside its own
/// model.
pub(crate) fn ddmin<T: Clone>(
    input: &[T],
    mut still_fails: impl FnMut(&[T]) -> bool,
) -> ShrinkResult<T> {
    let mut current = input.to_vec();
    if !still_fails(&current) {
        return ShrinkResult {
            value: current,
            attempts: 1,
        };
    }
    let max_attempts = std::env::var("FIFI_PROPERTY_SHRINK_MAX")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(256);
    let mut attempts = 1usize;
    let mut granularity = 2usize;
    while current.len() >= 2 && attempts < max_attempts {
        let chunks = granularity.min(current.len());
        let chunk_len = current.len().div_ceil(chunks);
        let mut reduced = false;
        let mut start = 0usize;
        while start < current.len() && attempts < max_attempts {
            let end = (start + chunk_len).min(current.len());
            let mut complement = Vec::with_capacity(current.len() - (end - start));
            complement.extend_from_slice(&current[..start]);
            complement.extend_from_slice(&current[end..]);
            attempts += 1;
            if still_fails(&complement) {
                current = complement;
                granularity = granularity.saturating_sub(1).max(2);
                reduced = true;
                break;
            }
            start = end;
        }
        if reduced {
            continue;
        }
        if granularity >= current.len() {
            break;
        }
        granularity = granularity.saturating_mul(2).min(current.len());
    }
    ShrinkResult {
        value: current,
        attempts,
    }
}

/// Asserts that deleting any single remaining operation no longer reproduces the failure.
pub(crate) fn assert_one_minimal<T: Clone + std::fmt::Debug>(
    minimal: &[T],
    mut still_fails: impl FnMut(&[T]) -> bool,
) {
    for index in 0..minimal.len() {
        let mut candidate = Vec::with_capacity(minimal.len() - 1);
        candidate.extend_from_slice(&minimal[..index]);
        candidate.extend_from_slice(&minimal[index + 1..]);
        assert!(
            !still_fails(&candidate),
            "sequence is not 1-minimal: deleting step {index} still fails: {candidate:?}"
        );
    }
}
