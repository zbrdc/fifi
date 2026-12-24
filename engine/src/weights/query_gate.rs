//! The query-and-gate projection of an attention layer whose checkpoint keeps the two matrices
//! apart. The shared attention kernels read the gate off the Q projection's own output row. In that
//! row, head `h` ends as its `head_dim` query values followed by its `head_dim` gate values. Two
//! matrices of one type and width give that row in a per-head merge. The merge is byte-exact
//! because every GGUF type stores a matrix as whole rows.

use crate::EngError;
use crate::weights::gguf::GgufType;

/// One attention layer whose checkpoint keeps the output gate apart from the query. A loader merges
/// the gate's rows behind each head's query rows into ONE matrix under the query name. The gate
/// never becomes resident. `head_dim` rows make a head.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GateFuse {
    pub(crate) query: String,
    pub(crate) gate: String,
    pub(crate) head_dim: usize,
}

/// `(rows, k)` of the matrix [`merge_per_head`] builds from the query part `q` and the gate part
/// `gate`. Each part is the type and the GGUF dimensions of one tensor. The result is twice the
/// query rows over the query width. Refuses a gate of another type or width, and a query whose row
/// count is not a whole number of heads.
pub(crate) fn fused_shape(
    q: (GgufType, &[u64]),
    gate: (GgufType, &[u64]),
    head_dim: usize,
) -> Result<(usize, usize), EngError> {
    let (q_type, q_dims) = q;
    let (gate_type, gate_dims) = gate;
    let unusable =
        || EngError::Checkpoint("a fused query needs a two-dimensional query and gate".into());
    let shape = |dims: &[u64]| -> Option<(usize, usize)> {
        let [k, rows] = *dims else {
            return None;
        };
        Some((usize::try_from(rows).ok()?, usize::try_from(k).ok()?))
    };
    let ((q_rows, k), (gate_rows, gate_k)) = match (shape(q_dims), shape(gate_dims)) {
        (Some(query), Some(gate)) => (query, gate),
        _ => return Err(unusable()),
    };
    if gate_type != q_type || gate_k != k {
        return Err(EngError::Checkpoint(format!(
            "a fused query needs a gate of the query's type and width: the query is {q_type:?} \
             of width {k}, the gate is {gate_type:?} of width {gate_k}"
        )));
    }
    if head_dim == 0 || q_rows == 0 || gate_rows != q_rows || !q_rows.is_multiple_of(head_dim) {
        return Err(EngError::Checkpoint(format!(
            "a fused query needs a query and a gate of one row count that is a whole number of \
             {head_dim}-row heads: the query has {q_rows} rows, the gate {gate_rows}"
        )));
    }
    Ok((q_rows * 2, k))
}

/// The bytes of the fused matrix: for each head in turn, its `head_dim` rows of `q` and then its
/// `head_dim` rows of `gate`. A row is `row_bytes` long.
#[cfg_attr(
    feature = "native-cuda",
    allow(
        dead_code,
        reason = "the Metal weights merge on the host through it; the CUDA load streams the two \
                  file ranges into the device upload and holds no merged copy"
    )
)]
pub(crate) fn merge_per_head(
    q: &[u8],
    gate: &[u8],
    row_bytes: usize,
    head_dim: usize,
) -> Result<Vec<u8>, EngError> {
    let head_bytes = row_bytes
        .checked_mul(head_dim)
        .filter(|bytes| *bytes > 0 && !q.is_empty() && q.len().is_multiple_of(*bytes))
        .ok_or_else(|| {
            EngError::Checkpoint(format!(
                "a fused query needs a query and a gate of one length that is a whole number of \
                 {head_dim}-row heads of {row_bytes} bytes: {} and {} bytes",
                q.len(),
                gate.len()
            ))
        })?;
    if q.len() != gate.len() {
        return Err(EngError::Checkpoint(format!(
            "a fused query needs a gate of the query's size: the query is {} bytes, the gate {}",
            q.len(),
            gate.len()
        )));
    }
    let mut fused = Vec::with_capacity(2 * q.len());
    for (q_head, gate_head) in q
        .chunks_exact(head_bytes)
        .zip(gate.chunks_exact(head_bytes))
    {
        fused.extend_from_slice(q_head);
        fused.extend_from_slice(gate_head);
    }
    Ok(fused)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: &[u64] = &[2048, 4096];

    #[test]
    fn fused_shape_doubles_the_query_rows_over_the_query_width() {
        let q = (GgufType::Q4K, SQUARE);
        assert_eq!(fused_shape(q, q, 128), Ok((8192, 2048)));
    }

    #[test]
    fn fused_shape_refuses_another_type_width_or_row_count() {
        let q = (GgufType::Q4K, SQUARE);
        let short: &[u64] = &[1024, 4096];
        let narrow: &[u64] = &[2048, 2048];
        let vector: &[u64] = &[4096];
        let block: &[u64] = &[2048, 32, 128];
        assert!(fused_shape(q, (GgufType::Q6K, SQUARE), 128).is_err());
        assert!(fused_shape(q, (GgufType::Q4K, narrow), 128).is_err());
        assert!(fused_shape(q, (GgufType::Q4K, short), 128).is_err());
        assert!(fused_shape(q, q, 0).is_err());
        assert!(fused_shape((GgufType::Q4K, vector), q, 128).is_err());
        assert!(fused_shape((GgufType::Q4K, block), (GgufType::Q4K, block), 128).is_err());
    }

    #[test]
    fn fused_shape_refuses_a_query_that_is_not_a_whole_number_of_heads() {
        let odd: &[u64] = &[2048, 2000];
        assert!(fused_shape((GgufType::Q4K, odd), (GgufType::Q4K, odd), 128).is_err());
    }

    #[test]
    fn merge_interleaves_the_heads_and_keeps_every_row_whole() {
        let q: Vec<u8> = (0..8).collect();
        let gate: Vec<u8> = (10..18).collect();
        assert_eq!(
            merge_per_head(&q, &gate, 1, 2),
            Ok(vec![0, 1, 10, 11, 2, 3, 12, 13, 4, 5, 14, 15, 6, 7, 16, 17])
        );
        let wide: Vec<u8> = (0..16).collect();
        let merged = merge_per_head(&wide, &wide, 4, 2).unwrap();
        assert_eq!(merged.len(), 32);
        assert_eq!(&merged[..4], &wide[..4]);
        assert_eq!(&merged[4..8], &wide[4..8]);
        assert_eq!(&merged[8..12], &wide[..4]);
    }

    #[test]
    fn merge_refuses_a_partial_head_and_a_gate_of_another_size() {
        assert!(merge_per_head(&[0; 3], &[0; 3], 2, 2).is_err());
        assert!(merge_per_head(&[0; 4], &[0; 2], 1, 2).is_err());
        assert!(merge_per_head(&[], &[], 1, 2).is_err());
        assert!(merge_per_head(&[0; 4], &[0; 4], 0, 2).is_err());
    }
}
