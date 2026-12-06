//! The layer list of MiniCPM5 for the shared step: one [`Layer`] per block of the checkpoint.
//!
//! Every block attends with rotary scoring and an output gate of its own, under no query or key
//! norm. The leading block has a dense feed-forward; the routed blocks score their experts by
//! sigmoid with a correction bias and scale the normalized kept weights. The tensor names are
//! the GGUF file's, which the opener checks against the inventory.
//!
//! The device step that runs this list is the next slice; until it exists, the tests are its
//! only reader.

use super::{MiniCPM5Spec, ROUTED_SUM_FLOOR};
use crate::family::step::recipe::{Forward, Layer, Mixer, Site};
use crate::family::step::{attend::Scoring, moe};

/// One [`Layer`] per block of `spec`, in block order: block `n` owns attention slot `n`.
pub(crate) fn layers(spec: MiniCPM5Spec) -> Vec<Layer> {
    (0..spec.layers)
        .map(|layer| {
            let stem = format!("blk.{layer}");
            let name = |tail: &str| format!("{stem}.{tail}");
            Layer {
                norms: [
                    Some(name("attn_norm.weight")),
                    Some(name("ffn_norm.weight")),
                ],
                site: Site::Plain,
                mixer: Mixer::Attend {
                    scoring: Scoring::Rotary {
                        stem: stem.clone(),
                        gate: Some(name("attn_gate.weight")),
                        norms: false,
                        sinks: None,
                    },
                    slot: layer,
                },
                forward: if spec.moe(layer) {
                    Forward::Routed(moe::Names {
                        router: name("ffn_gate_inp.weight"),
                        // `Host`, not `Device`: the reference rounds its sigmoid and its scores as
                        // Rust does, so parity is judged against this rule before the kernel's own.
                        rule: moe::Router::Sigmoid {
                            bias: Some(name("exp_probs_b.bias")),
                            rule: moe::SigmoidRule::Host {
                                floor: ROUTED_SUM_FLOOR,
                                scale: spec.routed_scale,
                            },
                        },
                        stacks: [
                            "ffn_gate_exps.weight",
                            "ffn_up_exps.weight",
                            "ffn_down_exps.weight",
                        ]
                        .map(name),
                        shared: [
                            "ffn_gate_shexp.weight",
                            "ffn_up_shexp.weight",
                            "ffn_down_shexp.weight",
                        ]
                        .map(name),
                    })
                } else {
                    Forward::Dense(
                        ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"].map(name),
                    )
                },
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::minicpm::minicpm5::MINICPM5_15B_A2B5;

    #[test]
    fn every_block_attends_with_its_own_gate_and_no_head_norm() {
        let layers = layers(MINICPM5_15B_A2B5);
        assert_eq!(layers.len(), 28);
        for (layer, block) in layers.iter().enumerate() {
            assert_eq!(
                block.norms,
                [
                    Some(format!("blk.{layer}.attn_norm.weight")),
                    Some(format!("blk.{layer}.ffn_norm.weight")),
                ]
            );
            assert!(matches!(block.site, Site::Plain));
            let Mixer::Attend {
                scoring:
                    Scoring::Rotary {
                        stem,
                        gate,
                        norms,
                        sinks,
                    },
                slot,
            } = &block.mixer
            else {
                panic!("block {layer} does not attend");
            };
            assert!(sinks.is_none());
            assert_eq!(
                (stem.as_str(), gate.as_deref(), *norms, *slot),
                (
                    format!("blk.{layer}").as_str(),
                    Some(format!("blk.{layer}.attn_gate.weight").as_str()),
                    false,
                    layer,
                )
            );
        }
    }

    #[test]
    fn the_leading_block_is_dense_and_the_rest_route_by_sigmoid_with_a_scale() {
        let layers = layers(MINICPM5_15B_A2B5);
        let Forward::Dense(dense) = &layers[0].forward else {
            panic!("block 0 is not dense");
        };
        assert_eq!(
            dense,
            &[
                "blk.0.ffn_gate.weight",
                "blk.0.ffn_up.weight",
                "blk.0.ffn_down.weight",
            ]
            .map(str::to_owned)
        );
        for (layer, block) in layers.iter().enumerate().skip(1) {
            let Forward::Routed(routed) = &block.forward else {
                panic!("block {layer} is not routed");
            };
            assert_eq!(routed.router, format!("blk.{layer}.ffn_gate_inp.weight"));
            assert_eq!(
                routed.stacks,
                [
                    "ffn_gate_exps.weight",
                    "ffn_up_exps.weight",
                    "ffn_down_exps.weight",
                ]
                .map(|tail| format!("blk.{layer}.{tail}"))
            );
            assert_eq!(
                routed.shared,
                [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ]
                .map(|tail| format!("blk.{layer}.{tail}"))
            );
            let moe::Router::Sigmoid {
                bias,
                rule: moe::SigmoidRule::Host { floor, scale },
            } = &routed.rule
            else {
                panic!("block {layer} does not score by sigmoid with the host's rule");
            };
            assert_eq!(
                bias.as_deref(),
                Some(format!("blk.{layer}.exp_probs_b.bias").as_str())
            );
            // Literals, not the recipe's own constants: this pins the checkpoint's rule.
            assert_eq!((*floor, *scale), (1e-20, 3.66));
        }
    }

    #[test]
    fn the_layers_name_exactly_the_checkpoint_tensors_beside_the_embedding() {
        let spec = MINICPM5_15B_A2B5;
        let mut inventory: Vec<String> = spec
            .inventory()
            .into_iter()
            .map(|tensor| tensor.name)
            .collect();
        assert_eq!(inventory.len(), 418);
        inventory.retain(|name| name != "token_embd.weight");
        let mut named: Vec<String> = layers(spec).iter().flat_map(Layer::tensors).collect();
        named.extend(["output.weight".to_owned(), "output_norm.weight".to_owned()]);
        // Sorted lists with duplicates kept: a set comparison would hide a tensor named twice.
        inventory.sort();
        named.sort();
        assert_eq!(named, inventory);
    }
}
