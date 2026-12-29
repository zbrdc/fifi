//! Generic trunk layer-list builder shared by models with delta/attention mixers and plain or
//! two-stream routed residuals.
//!
//! Models supply header-derived [`LoopShape`], [`RopePlan`], [`Visit`] order, and [`Blocks`]
//! layout as data; [`layers`] produces the [`Layer`] list consumed by `family::step`.

use crate::family::step::loop_shape::{LoopShape, RopePlan};
use crate::family::step::recipe::{Forward, Layer, Mixer, Site};
use crate::family::step::{attend::Scoring, delta::DeltaNames, moe};

/// One visit of the trunk, in the order the walk takes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Visit {
    /// The block whose tensors the visit reads (`blk.<block>`).
    pub(crate) block: usize,
    /// Whether the mixer is the delta rule; otherwise it is the gated attention.
    pub(crate) recurrent: bool,
    pub(crate) streams: Streams,
}

/// How a visit holds its residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Streams {
    One,
    /// Two routed streams; `fork` starts both from the one residual.
    Two {
        fork: bool,
    },
}

/// The visits of a trunk whose every `interval`-th block attends and which has no repeated
/// range: `block_count` visits, one per block.
pub(crate) fn every_nth_attends(block_count: usize, interval: usize) -> Vec<Visit> {
    (0..block_count)
        .map(|block| Visit {
            block,
            recurrent: interval == 0 || (block + 1) % interval != 0,
            streams: Streams::One,
        })
        .collect()
}

/// What a model stores in every block, beside the visit order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Blocks {
    /// Whether the delta rule's four input projections are stored apart; otherwise they are
    /// fused into two matrices.
    pub(crate) split_delta_inputs: bool,
    /// Whether the feed-forward is a routed block of experts with a gated shared expert;
    /// otherwise it is one dense gated feed-forward.
    pub(crate) experts: bool,
}

impl Blocks {
    fn forward(self, stem: &str) -> Forward {
        let three = |tail: &str| {
            ["gate", "up", "down"].map(|part| format!("{stem}.ffn_{part}{tail}.weight"))
        };
        if self.experts {
            Forward::Routed(moe::Names {
                router: format!("{stem}.ffn_gate_inp.weight"),
                rule: moe::Router::Softmax {
                    shared_gate: format!("{stem}.ffn_gate_inp_shexp.weight"),
                },
                stacks: three("_exps"),
                shared: three("_shexp"),
            })
        } else {
            Forward::Dense(three(""))
        }
    }
}

/// A model trunk as its header describes it: what the step is opened with.
pub(crate) struct Model {
    pub(crate) family: &'static str,
    pub(crate) shape: LoopShape,
    pub(crate) visits: Vec<Visit>,
    pub(crate) blocks: Blocks,
    /// The experts of a routed feed-forward and how many a row keeps.
    pub(crate) experts: Option<(usize, usize)>,
    pub(crate) rope: RopePlan,
    /// The checkpoint's own identity: its declared architecture and weight format.
    pub(crate) identity: crate::family::kv_format::policy::CheckpointIdentity,
}

/// The slots a layer list needs: one delta state per visit that carries one, one attention
/// cache per visit that attends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlotCount {
    pub(crate) delta: usize,
    pub(crate) attend: usize,
}

/// The layers of `visits`. A delta visit takes the slot of its position in the walk; the
/// attention visits take cache slots in walk order.
pub(crate) fn layers(visits: &[Visit], blocks: Blocks) -> (Vec<Layer>, SlotCount) {
    let mut delta = 0;
    let mut attend = 0;
    let layers = visits
        .iter()
        .map(|visit| {
            let stem = format!("blk.{}", visit.block);
            let n = |name: &str| format!("{stem}.{name}");
            Layer {
                norms: [n("attn_norm.weight"), n("post_attention_norm.weight")].map(Some),
                site: match visit.streams {
                    Streams::One => Site::Plain,
                    #[cfg(feature = "native-cuda")]
                    Streams::Two { fork } => Site::Routed {
                        routers: [
                            [n("hc_attn_fn.weight"), n("hc_attn_fn.bias")],
                            [n("hc_ffn_fn.weight"), n("hc_ffn_fn.bias")],
                        ],
                        fork,
                    },
                    #[cfg(not(feature = "native-cuda"))]
                    Streams::Two { .. } => Site::Plain,
                },
                mixer: if visit.recurrent {
                    let slot = delta;
                    delta += 1;
                    Mixer::Delta {
                        names: Box::new(if blocks.split_delta_inputs {
                            DeltaNames::split(&stem)
                        } else {
                            DeltaNames::fused(&stem)
                        }),
                        slot,
                    }
                } else {
                    let slot = attend;
                    attend += 1;
                    Mixer::Attend {
                        scoring: Scoring::rotary(stem.clone(), None, true),
                        slot,
                    }
                },
                forward: blocks.forward(&stem),
            }
        })
        .collect();
    let slots = SlotCount { delta, attend };
    (layers, slots)
}

/// Every tensor a card holds for `layers`, in load order.
/// Includes the head and each unique block. Non-gated sites add `output_norm.weight`.
/// `Site::Gated` omits `output_norm.weight`. The embedding stays on the host.
pub(crate) fn tensors(layers: &[Layer]) -> Vec<String> {
    crate::family::step::recipe::tensors(layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_interval_of_four_puts_attention_on_every_fourth_block() {
        let visits = every_nth_attends(40, 4);
        let attending: Vec<usize> = visits
            .iter()
            .filter(|v| !v.recurrent)
            .map(|v| v.block)
            .collect();
        assert_eq!(attending, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
        assert!(visits.iter().all(|v| v.streams == Streams::One));
    }

    #[test]
    fn attention_visits_take_cache_slots_in_walk_order() {
        let blocks = Blocks {
            split_delta_inputs: true,
            experts: true,
        };
        let (layers, slots) = layers(&every_nth_attends(8, 4), blocks);
        let Forward::Routed(names) = &layers[0].forward else {
            panic!("a block of experts is a routed feed-forward");
        };
        assert_eq!(names.stacks[2], "blk.0.ffn_down_exps.weight");
        assert_eq!(names.shared[0], "blk.0.ffn_gate_shexp.weight");
        assert_eq!(names.rule.side(), Some("blk.0.ffn_gate_inp_shexp.weight"));
        assert_eq!(
            slots,
            SlotCount {
                delta: 6,
                attend: 2
            }
        );
        let caches: Vec<(usize, &str)> = layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                Mixer::Attend {
                    scoring: Scoring::Rotary { stem, .. },
                    slot,
                } => Some((*slot, stem.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(caches, [(0, "blk.3"), (1, "blk.7")]);
        assert!(matches!(&layers[2].mixer, Mixer::Delta { slot: 2, .. }));
        assert!(matches!(&layers[4].mixer, Mixer::Delta { slot: 3, .. }));
        assert_eq!(
            layers[5].norms[1].as_deref(),
            Some("blk.5.post_attention_norm.weight")
        );
    }
}
