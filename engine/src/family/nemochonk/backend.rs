//! Backend selection for the NemoChonk family: a GGUF set or the
//! consolidated safetensors checkpoint directory.

use std::path::{Path, PathBuf};

use crate::{
    EngError,
    family::{
        gguf_select,
        nemochonk::{ARCHITECTURE, ModelConfig, PARAMS_JSON_MAX_BYTES, weights::LIMITS},
    },
};

/// Whether this directory carries the consolidated checkpoint marker files:
/// `params.json` and `consolidated.safetensors.index.json`.
pub(crate) fn has_checkpoint(model: &Path) -> bool {
    model.is_dir()
        && model.join("params.json").is_file()
        && model.join("consolidated.safetensors.index.json").is_file()
}

/// The backend selected for one model path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Backend {
    Gguf(PathBuf),
    Checkpoint(PathBuf),
}

#[cfg(any(feature = "server", test))]
pub(crate) fn weight_format(model: &Path) -> &'static str {
    match select_backend(model) {
        Ok(Backend::Checkpoint(_)) => "safetensors",
        _ => "gguf",
    }
}

/// Selects the GGUF set for a path that carries one, otherwise the consolidated checkpoint
/// directory. The checkpoint fallback is explicit and header-checked
/// later by `CheckpointManifest::open`.
pub(crate) fn select_backend(model: &Path) -> Result<Backend, EngError> {
    match select_gguf(model) {
        Ok(file) => Ok(Backend::Gguf(file)),
        Err(_) if has_checkpoint(model) => Ok(Backend::Checkpoint(model.to_path_buf())),
        Err(error) => Err(error),
    }
}

/// The context the model was trained for, from `params.json`.
pub(crate) fn checkpoint_context(directory: &Path) -> Result<u32, EngError> {
    crate::storage_guard::require_local(directory, "NemoChonk checkpoint")?;
    let path = directory.join("params.json");
    let metadata = std::fs::metadata(&path)
        .map_err(|error| EngError::Checkpoint(format!("read params.json metadata: {error}")))?;
    if metadata.len() > PARAMS_JSON_MAX_BYTES as u64 {
        return Err(EngError::MemoryPlan(format!(
            "params.json is {} bytes, limit is {PARAMS_JSON_MAX_BYTES}",
            metadata.len()
        )));
    }
    let bytes = std::fs::read(&path)
        .map_err(|error| EngError::Checkpoint(format!("read params.json: {error}")))?;
    let config = ModelConfig::from_json(&bytes)?;
    u32::try_from(config.max_positions).map_err(|_| {
        EngError::Checkpoint("NemoChonk checkpoint context length exceeds the serving limit".into())
    })
}

/// An explicit file selects its own shard set. In a directory select only the text architecture.
pub(crate) fn select_gguf(model: &Path) -> Result<PathBuf, EngError> {
    gguf_select::select_by_architecture(
        model,
        ARCHITECTURE,
        "NemoChonk model",
        "NemoChonk weights",
        LIMITS.max_header_bytes,
        "nemochonk",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_directory_selects_checkpoint_backend_and_context() {
        let Some(root) = crate::test_paths::or_skip("NEMOCHONK_REFERENCE_DIR") else {
            return;
        };
        let Some(params) = crate::family::nemochonk::pinned_bytes(&root.join("params.json")) else {
            return;
        };
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("params.json"), &params).unwrap();
        assert!(!has_checkpoint(directory.path()));
        assert!(select_backend(directory.path()).is_err());
        std::fs::write(
            directory.path().join("consolidated.safetensors.index.json"),
            b"{}",
        )
        .unwrap();
        assert!(has_checkpoint(directory.path()));
        assert_eq!(
            select_backend(directory.path()).unwrap(),
            Backend::Checkpoint(directory.path().to_path_buf())
        );
        assert_eq!(weight_format(directory.path()), "safetensors");
        assert_eq!(checkpoint_context(directory.path()).unwrap(), 1_048_576);
    }
}
