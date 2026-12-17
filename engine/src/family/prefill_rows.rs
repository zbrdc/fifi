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

/// Bounds an active chunk capacity (`> 1`) by the supported prefill rows ceiling.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn bounded_chunk_rows(cap: usize) -> Option<usize> {
    (cap > 1).then(|| cap.min(SUPPORTED_PREFILL_ROWS))
}

/// Splits `tokens` into grouped prefill chunks of at least two rows (`piece.max(2)`),
/// routing any trailing single-token remainder through `feed_single` against `target`.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) fn feed_grouped_chunks<T: ?Sized>(
    target: &mut T,
    tokens: &[u32],
    piece: usize,
    mut feed_group: impl FnMut(&mut T, &[u32]) -> Result<(), crate::EngError>,
    mut feed_single: impl FnMut(&mut T, u32) -> Result<(), crate::EngError>,
) -> Result<(), crate::EngError> {
    for chunk in tokens.chunks(piece.max(2)) {
        if chunk.len() > 1 {
            feed_group(target, chunk)?;
        } else if let Some(&tok) = chunk.first() {
            feed_single(target, tok)?;
        }
    }
    Ok(())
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
        assert_eq!(bounded_chunk_rows(0), None);
        assert_eq!(bounded_chunk_rows(1), None);
        assert_eq!(bounded_chunk_rows(512), Some(512));
        assert_eq!(
            bounded_chunk_rows(SUPPORTED_PREFILL_ROWS + 64),
            Some(SUPPORTED_PREFILL_ROWS)
        );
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

    #[test]
    fn grouped_prefill_chunks_respect_piece_and_single_token_tails() {
        let mut log = (Vec::new(), Vec::new());
        let tokens: Vec<u32> = (0..11).collect();
        feed_grouped_chunks(
            &mut log,
            &tokens,
            5,
            |dst, chunk| {
                dst.0.push(chunk.to_vec());
                Ok(())
            },
            |dst, tok| {
                dst.1.push(tok);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(log.0, vec![vec![0, 1, 2, 3, 4], vec![5, 6, 7, 8, 9]]);
        assert_eq!(log.1, vec![10]);

        log.0.clear();
        log.1.clear();
        feed_grouped_chunks(
            &mut log,
            &[7, 8, 9],
            1,
            |dst, chunk| {
                dst.0.push(chunk.to_vec());
                Ok(())
            },
            |dst, tok| {
                dst.1.push(tok);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(log.0, vec![vec![7, 8]]);
        assert_eq!(log.1, vec![9]);
    }
}
