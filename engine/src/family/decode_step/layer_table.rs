//! Family-neutral `(layer, role) -> tensor name` lookup and per-kind layer ordinals
//! for resident decode steps.

use crate::{
    EngError,
    family::{AttentionKind, gguf_model::Role},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::family) struct LayerEntry {
    pub(in crate::family) kind: AttentionKind,
    pub(in crate::family) ordinal: usize,
    pub(in crate::family) names: Vec<(Role, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::family) struct LayerTable {
    pub(in crate::family) layers: Vec<LayerEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::family) struct LayerSlot {
    pub(in crate::family) kind: AttentionKind,
    pub(in crate::family) ordinal: usize,
}

/// Extracts the layer index of `blk.<layer>.<suffix>`, or `None` for global tensors.
pub(in crate::family) fn layer_of(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (number, _) = rest.split_once('.')?;
    number.parse().ok()
}

impl LayerTable {
    pub(in crate::family) fn len(&self) -> usize {
        self.layers.len()
    }

    pub(in crate::family) fn slot(&self, layer: usize) -> Result<LayerSlot, EngError> {
        let entry = self.entry(layer)?;
        Ok(LayerSlot {
            kind: entry.kind,
            ordinal: entry.ordinal,
        })
    }

    pub(in crate::family) fn name(&self, layer: usize, role: Role) -> Result<&str, EngError> {
        self.entry(layer)?
            .names
            .iter()
            .find(|(candidate, _)| *candidate == role)
            .map(|(_, name)| name.as_str())
            .ok_or_else(|| {
                EngError::Checkpoint(format!("layer table: layer {layer} has no role {role:?}"))
            })
    }

    fn entry(&self, layer: usize) -> Result<&LayerEntry, EngError> {
        self.layers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!(
                "layer table: layer {layer} is outside {} layers",
                self.layers.len()
            ))
        })
    }
}
