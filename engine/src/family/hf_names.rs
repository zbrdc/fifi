//! HuggingFace-style layer tensor naming helpers shared by model loaders and steps.

const LAYER_ROOT: &str = "model.language_model.layers";
pub(in crate::family) const EMBED_NAME: &str = "model.language_model.embed_tokens.weight";

/// Where the layers of a walk live in the checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::family) enum Root {
    Layers,
}

impl Root {
    /// The full tensor name of `suffix` in `layer`.
    pub(in crate::family) fn name(self, layer: usize, suffix: &str) -> String {
        let root = match self {
            Self::Layers => LAYER_ROOT,
        };
        format!("{root}.{layer}.{suffix}")
    }
}

/// The full tensor name of `suffix` in `layer`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in crate::family) fn layer_name(layer: usize, suffix: &str) -> String {
    Root::Layers.name(layer, suffix)
}
