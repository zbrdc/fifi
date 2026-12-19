//! Parameter-free embedding RMSNorm shared by models whose lookups are normalized before the
//! trunk (a `NormedEmbedding` family).

/// Parameter-free RMSNorm over each `hidden`-wide embedding row: `x / sqrt(mean(x^2) + eps)`.
///
/// The model's embedding lookup returns raw rows; applying this before the trunk matches a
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

#[cfg(test)]
mod tests {
    use super::norm_embed_rows;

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
}
