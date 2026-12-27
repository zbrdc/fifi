//! Qwen3.6 sparse-attention gate and shared executor re-exports.

#[allow(
    unused_imports,
    reason = "re-exported for qwen36 callers and device qualification tests"
)]
pub(crate) use crate::family::step::sparse_exec::{
    SparseConfig, SparseExec, SparseGeometry, plane_bytes, projection_basis,
};

/// Whether the sparse path is armed at all. The default is off. The function reads the environment
/// variable once per process.
pub(crate) fn armed() -> bool {
    static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ARMED.get_or_init(|| std::env::var("INFERENCE_QWEN36_SPARSE_ATTN").as_deref() == Ok("1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_without_env() {
        assert_eq!(
            std::env::var("INFERENCE_QWEN36_SPARSE_ATTN"),
            Err(std::env::VarError::NotPresent)
        );
        assert!(!armed());
    }

    #[test]
    fn planes_cover_every_full_attention_layer_of_the_production_layout() {
        use crate::family::spec::{AttentionKind, QWEN3_6_35B_A3B};
        let full: Vec<usize> = QWEN3_6_35B_A3B
            .layers_attention
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == AttentionKind::Full)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(full.len(), 10, "production 3.6-35B has 10 Full layers");
        let g = SparseGeometry {
            n_q_head: 32,
            n_kv_head: 8,
            head_dim: 128,
            layers: full.len(),
            capacity: 1 << 17,
        };
        for ordinal in 0..full.len() {
            assert_eq!(g.plane_of(ordinal), Some(ordinal));
        }
        assert_eq!(g.plane_of(full.len()), None);
    }
}
