//! Parameter-free embedding RMSNorm shared by models whose lookups are normalized before the
//! trunk (a `NormedEmbedding` family).

/// Parameter-free RMSNorm over each `hidden`-wide embedding row: `x / sqrt(mean(x^2) + eps)`.
///
/// The model's embedding lookup returns raw rows. Applying this before the trunk matches a
/// reference `RMSNorm(with_scale = false)`. Rows are normalized in place without scaling weights.
pub(crate) fn norm_embed_rows(rows: &mut [f32], hidden: usize, eps: f32) {
    if hidden == 0 {
        return;
    }
    for row in rows.chunks_exact_mut(hidden) {
        let mean_sq = row.iter().map(|&x| x * x).sum::<f32>() / hidden as f32;
        let inv = (mean_sq + eps).sqrt().recip();
        for x in row.iter_mut() {
            *x *= inv;
        }
    }
}

/// Replicates each of `token_count` embedding rows `streams` times for multi-stream sites.
///
/// Single-stream steps (`streams <= 1`) and empty inputs return `rows` untouched without copying.
pub(crate) fn expand_embed_streams(
    rows: Vec<f32>,
    token_count: usize,
    streams: usize,
) -> Result<Vec<f32>, crate::EngError> {
    if streams <= 1 || token_count == 0 {
        return Ok(rows);
    }
    if !rows.len().is_multiple_of(token_count) {
        return Err(crate::EngError::BadRequest(format!(
            "embed rows length {} is not divisible by token count {token_count}",
            rows.len()
        )));
    }
    let hidden = rows.len() / token_count;
    if hidden == 0 {
        return Err(crate::EngError::BadRequest(format!(
            "embed rows are empty for token count {token_count}"
        )));
    }
    let cap = rows
        .len()
        .checked_mul(streams)
        .filter(|&n| {
            n.checked_mul(size_of::<f32>())
                .is_some_and(|b| b <= isize::MAX as usize)
        })
        .ok_or_else(|| crate::EngError::MemoryPlan("expanded embed rows overflow".to_owned()))?;
    let mut out = Vec::with_capacity(cap);
    for row in rows.chunks_exact(hidden) {
        for _ in 0..streams {
            out.extend_from_slice(row);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{expand_embed_streams, norm_embed_rows};

    #[test]
    fn norm_embed_rows_normalizes_each_row_without_scaling_weights() {
        // Two rows of different magnitudes normalize to unit RMS; a zero row stays zero.
        let mut rows = vec![3.0, 4.0, 6.0, 8.0, 0.0, 0.0];
        norm_embed_rows(&mut rows, 2, 1e-6);
        for row in rows.as_chunks::<2>().0 {
            let rms = (row.iter().map(|x| x * x).sum::<f32>() / 2.0).sqrt();
            if row.iter().any(|&x| x != 0.0) {
                assert!((rms - 1.0).abs() < 1e-4, "row rms {rms}");
            }
        }
        assert_eq!(&rows[4..6], &[0.0, 0.0]);
        assert!((rows[0] / rows[1] - 0.75).abs() < 1e-5);
    }

    #[test]
    fn expand_embed_streams_preserves_single_and_replicates_multi_stream() {
        assert_eq!(
            expand_embed_streams(vec![1.0, 2.0, 3.0, 4.0], 2, 1).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            expand_embed_streams(Vec::new(), 0, 4).unwrap(),
            Vec::<f32>::new()
        );
        assert_eq!(
            expand_embed_streams(vec![1.0, 2.0, 3.0, 4.0], 2, 4).unwrap(),
            vec![
                1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0
            ]
        );
        assert!(expand_embed_streams(vec![1.0, 2.0, 3.0], 2, 4).is_err());
        assert!(expand_embed_streams(Vec::new(), 2, 4).is_err());
    }
}
