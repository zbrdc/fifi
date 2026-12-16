//! HuggingFace-style layer and expert tensor naming helpers shared by model loaders and steps.

const LAYER_ROOT: &str = "model.language_model.layers";
pub(in crate::family) const EMBED_NAME: &str = "model.language_model.embed_tokens.weight";
#[allow(
    dead_code,
    reason = "used by loader walks and checkpoint naming tests under native-cuda/test"
)]
pub(in crate::family) const HEAD_PREFIX: &str = "lm_head";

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

/// The router weight of a layer under `root`: a plain tensor of expert scores.
#[allow(dead_code, reason = "used by routed-expert loaders and step tests")]
pub(in crate::family) fn router_name_in(root: Root, layer: usize) -> String {
    root.name(layer, "mlp.gate.weight")
}

/// The sigmoid gate of the shared expert under `root`: a plain tensor of one row.
#[allow(dead_code, reason = "used by routed-expert loaders and step tests")]
pub(in crate::family) fn shared_gate_name_in(root: Root, layer: usize) -> String {
    root.name(layer, "mlp.shared_expert_gate.weight")
}

/// One projection of one routed expert under `root`.
#[allow(dead_code, reason = "used by routed-expert loaders and step tests")]
pub(in crate::family) fn expert_name_in(
    root: Root,
    layer: usize,
    expert: usize,
    part: ExpertPart,
) -> String {
    root.name(layer, &format!("mlp.experts.{expert}.{}", part.suffix()))
}

/// One projection of the shared expert under `root`.
#[allow(dead_code, reason = "used by routed-expert loaders and step tests")]
pub(in crate::family) fn shared_name_in(root: Root, layer: usize, part: ExpertPart) -> String {
    root.name(layer, &format!("mlp.shared_expert.{}", part.suffix()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code, reason = "used by routed-expert loaders and step tests")]
pub(in crate::family) enum ExpertPart {
    Gate,
    Up,
    Down,
}

impl ExpertPart {
    #[allow(dead_code, reason = "used by routed-expert loaders and step tests")]
    pub(in crate::family) const ALL: [Self; 3] = [Self::Gate, Self::Up, Self::Down];

    fn suffix(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }
}
