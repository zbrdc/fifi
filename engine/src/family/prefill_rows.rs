//! Format-independent chunked prefill row bounds and job-table sizing helpers.
//!
//! Shared across Flash-Next configuration validation, `ChunkDriver` window checks, and
//! `StepPlan` prefill-arena sizing without coupling to any weight-format module.

/// Most rows of one routed-expert tile.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) const PREFILL_EXPERT_TILE_ROWS: usize = 64;

/// Default rows window for chunked prefill planning and step scratch.
pub(crate) const DEFAULT_PREFILL_ROWS: usize = 256;

/// Supported rows ceiling for `FlashOptions::prefill_rows`, `ring_rows`, and shared prefill
/// admission across host configuration and device planning.
pub(crate) const SUPPORTED_PREFILL_ROWS: usize = 2048;

/// `i32` words of one device job-table descriptor.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) const PREFILL_JOB_WORDS: usize = 4;

/// Returns the supported shared-prefill row ceiling (`SUPPORTED_PREFILL_ROWS`).
pub(crate) fn prefill_rows_ceiling() -> Result<usize, String> {
    Ok(SUPPORTED_PREFILL_ROWS)
}

/// Upper bound on routed job descriptors for `routed` pairs across `experts` experts.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn max_prefill_jobs(experts: usize, routed: usize) -> usize {
    experts + routed.div_ceil(PREFILL_EXPERT_TILE_ROWS)
}

/// Byte sizes `(dense_bytes, perm_bytes)` for chunked prefill job tables and row lists.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn prefill_job_bytes(
    rows: usize,
    tile_rows: usize,
    experts: usize,
    top_k: usize,
) -> Option<(usize, usize)> {
    if tile_rows == 0 {
        return None;
    }
    let routed = rows.checked_mul(top_k)?;
    experts.checked_add(routed)?;
    let table_words = max_prefill_jobs(experts, routed).checked_mul(PREFILL_JOB_WORDS)?;
    let perm_words = routed.checked_mul(2)?.checked_add(table_words)?;
    let dense_words = rows.div_ceil(tile_rows).checked_mul(PREFILL_JOB_WORDS)?;
    Some((
        dense_words.checked_mul(size_of::<i32>())?,
        perm_words.checked_mul(size_of::<i32>())?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_rows_ceiling_matches_supported_width() {
        assert_eq!(prefill_rows_ceiling().unwrap(), SUPPORTED_PREFILL_ROWS);
    }

    #[test]
    fn shared_prefill_job_bytes_cover_dense_tiles_and_routed_lists() {
        assert_eq!(prefill_job_bytes(64, 256, 512, 10), Some((16, 13_472)));
        assert_eq!(prefill_job_bytes(2048, 256, 512, 10), Some((128, 177_152)));
        assert_eq!(prefill_job_bytes(257, 256, 1, 1), Some((32, 2152)));
    }

    #[test]
    fn shared_prefill_job_bytes_refuse_zero_tiles_and_overflow() {
        assert_eq!(prefill_job_bytes(1, 0, 512, 10), None);
        assert_eq!(prefill_job_bytes(usize::MAX, 256, 512, 10), None);
        assert_eq!(prefill_job_bytes(1, 256, usize::MAX, 1), None);
        assert_eq!(prefill_job_bytes(usize::MAX, 1, 0, 0), None);
    }
}
