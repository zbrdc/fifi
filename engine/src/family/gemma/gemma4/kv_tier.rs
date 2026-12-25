//! The Bolt engine's use of the shared on-disk prefix tier. A Bolt prefix is a host copy of the
//! kept positions of every physical layer (`BoltSnapshot`). The kept positions are `0..fed` of a
//! full-attention layer and the last window of a sliding layer, in position order. The family tells
//! the shared host-store adapter (`kv_disk::VecFamily`) how many cells a snapshot covers and how an
//! entry is cut into one object per physical layer. The family tells the adapter how a snapshot is
//! rebuilt from a verified read. The policy (at what time to write, how long a stop may wait, how a
//! damaged entry falls back) is the tier's.
use super::resident::bolt::BoltSnapshot;
use crate::{
    EngError,
    family::kv_disk::{FamilyContract, LoadIdentity, SnapshotView, VecFamily},
};

/// What the shared tier calls this engine in its log lines.
pub(super) const TIER_LABEL: &str = "gemma4 bolt";

/// Names the layout of a snapshot's bytes. Bump it for a `BoltSnapshot` that stores them
/// differently. Version 2 keeps only the last window of each sliding layer, in position order. An
/// entry of version 1 holds every position of every layer and must never be read as one.
const LAYOUT_TAG: &str = "bolt-kv8-snapshot-v2";

/// What a Bolt single-card CUDA load fixes about the entries it writes.
const CONTRACT: FamilyContract = FamilyContract {
    adapter: "gemma4.bolt",
    backend: "cuda.single-card",
    snapshot_schema: "gemma4.bolt.kv8-cells.v2",
    payload_abi: "kv8-planes-by-physical-layer.v1",
    position_policy: "absolute-rope-from-zero",
    render_mode: "chat",
};

/// The layout of an entry: one object per physical layer, each the layer's part of the snapshot.
/// The objects sit back to back in the order the snapshot stores them.
#[cfg(test)]
pub(super) fn entry_slab(layer_bytes: &[usize]) -> crate::family::kv_disk::SlabLayout {
    crate::family::kv_disk::object_per_part(layer_bytes)
}

/// The Bolt model as the host-store adapter sees it: the bytes of each physical layer's part of
/// a snapshot of any number of cells.
pub(crate) struct BoltFamily<'a> {
    pub(super) layer_bytes: Box<dyn Fn(usize) -> Vec<usize> + 'a>,
    /// The cells of a session of this load: the longest entry it can hold.
    pub(super) context_cells: usize,
}

impl VecFamily for BoltFamily<'_> {
    type Snapshot = BoltSnapshot;
    type Path = crate::family::session::PrefixIdentity;
    const LABEL: &'static str = TIER_LABEL;

    fn longest_entry(&self) -> usize {
        self.context_cells
    }

    fn part_bytes(&self, positions: usize) -> Result<Vec<usize>, EngError> {
        Ok((self.layer_bytes)(positions))
    }

    fn view_of(&self, snapshot: &BoltSnapshot) -> Option<SnapshotView> {
        Some(SnapshotView {
            positions: snapshot.fed(),
            bytes: snapshot.bytes() as u64,
            slot: snapshot.hold(),
        })
    }

    fn finish(&mut self, landing: Vec<u8>, positions: usize) -> Result<BoltSnapshot, EngError> {
        Ok(BoltSnapshot::from_parts(positions, landing))
    }
}

/// What names a Bolt load to an entry kept outside the process. Its numeric path names the
/// attention split count (see `split_path_name`).
pub(super) fn load_identity(
    weights: &str,
    text: &crate::tokenizer::TokenizerIdentity,
    layer_bytes: &[usize],
    attention_splits: Option<usize>,
) -> LoadIdentity {
    LoadIdentity::unscoped(
        weights,
        crate::weights::sha256_hex(&text.tokenizer_json),
        crate::weights::sha256_hex(&text.chat_template_jinja),
        crate::capability::tuning::split_path_name(
            "bolt-kv8",
            attention_splits,
            super::resident::bolt::ATTN_SPLIT_MAX,
        ),
        format!(
            "{LAYOUT_TAG}; {} physical layers; bytes per cell by layer {layer_bytes:?}",
            layer_bytes.len()
        ),
        CONTRACT,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_disk::{ObjectRole, Run};

    fn text() -> crate::tokenizer::TokenizerIdentity {
        crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1; 32],
            tokenizer_config_json: [2; 32],
            chat_template_jinja: [3; 32],
            generation_config_json: [4; 32],
        }
    }

    #[test]
    fn an_entry_has_one_object_per_physical_layer_back_to_back() {
        let shape = entry_slab(&[100, 40, 60]);
        assert_eq!(shape.object_bytes(), vec![100, 40, 60]);
        assert_eq!(
            shape.flat(),
            vec![
                Run {
                    slab: 0,
                    bytes: 100
                },
                Run {
                    slab: 100,
                    bytes: 40
                },
                Run {
                    slab: 140,
                    bytes: 60
                },
            ]
        );
        assert!(shape.roles.iter().all(|role| *role == ObjectRole::Pages));
    }

    #[test]
    fn an_entry_of_the_first_layout_is_not_found_by_this_load() {
        let now = load_identity("w1", &text(), &[8, 16], Some(32));
        // The identity the first layout wrote under: its layout tag and its schema name.
        let first = LoadIdentity {
            layout: now.layout.replace("snapshot-v2", "snapshot-v1"),
            family: FamilyContract {
                snapshot_schema: "gemma4.bolt.kv8-cells.v1",
                ..now.family.clone()
            },
            ..now.clone()
        };
        assert_ne!(first.layout, now.layout);
        assert_ne!(first.namespace(), now.namespace());
        // Either change alone already separates the two, so a missed bump of one still fails.
        let tag_only = LoadIdentity {
            layout: first.layout.clone(),
            ..now.clone()
        };
        let schema_only = LoadIdentity {
            family: first.family.clone(),
            ..now.clone()
        };
        assert_ne!(tag_only.namespace(), now.namespace());
        assert_ne!(schema_only.namespace(), now.namespace());
    }

    #[test]
    fn the_load_identity_names_the_weights_the_text_and_the_layout() {
        let one = load_identity("w1", &text(), &[8, 16], Some(32));
        assert!(one.is_complete());
        let other_weights = load_identity("w2", &text(), &[8, 16], Some(32));
        let other_layout = load_identity("w1", &text(), &[8, 24], Some(32));
        let other_split = load_identity("w1", &text(), &[8, 16], None);
        let namespace = |load: &LoadIdentity| {
            format!("{:?}", (&load.weights, &load.layout, &load.numeric_path))
        };
        assert_ne!(namespace(&one), namespace(&other_weights));
        assert_ne!(namespace(&one), namespace(&other_layout));
        assert_ne!(namespace(&one), namespace(&other_split));
        // The tuned card keeps the name entries were written under; another count is another
        // numeric path.
        assert_eq!(one.numeric_path, "bolt-kv8 attention-split true");
        let small = load_identity("w1", &text(), &[8, 16], Some(8));
        assert_ne!(namespace(&one), namespace(&small));
    }
}
