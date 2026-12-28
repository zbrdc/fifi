//! Shared Raon-1 [`Layer`] recipe builder consumed by both CUDA (`LoopStep`/`Raon1Device`) and
//! Apple Silicon Metal (`MetalStepRunner`).

use super::{LOOP_CORE, RAON_1_MINI_PREVIEW, Raon1Spec, reference::Hyper};
use crate::EngError;
use crate::family::step::recipe::{
    Forward, Layer, Mixer, Scoring, Site, attention_slots, looped_visits, number_slots,
};
use crate::family::step::{attend::latent, delta, moe};

/// The three convolutions of a delta-rule layer in column order, and the joined derived name.
pub(crate) const CONVS: [&str; 3] = ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"];
pub(crate) const CONV: &str = "ssm_conv1d.weight";
pub(crate) const TIME_RANK: usize = RAON_1_MINI_PREVIEW.time_step_rank as usize;

/// Builds the shared [`Layer`] descriptor for physical Raon-1 layer `layer`.
pub(crate) fn layer_recipe(spec: Raon1Spec, hy: &Hyper, layer: usize) -> Layer {
    let latent = spec.mla_layers.contains(&layer);
    let ordinal = (0..layer)
        .filter(|l| spec.mla_layers.contains(l) == latent)
        .count();
    let n = |suffix: &str| format!("blk.{layer}.{suffix}");
    let three =
        |stem: &str, tail: &str| ["gate", "up", "down"].map(|t| n(&format!("{stem}{t}{tail}")));
    let site = |name: &str| ["fn", "base", "scale"].map(|t| n(&format!("hc_{name}_{t}.weight")));
    let mixer = if latent {
        Mixer::Attend {
            slot: ordinal,
            scoring: Scoring::Latent(Box::new(latent::Names {
                query_low: n("attn_q_a.weight"),
                query_norm: n("attn_q_a_norm.weight"),
                query: n("attn_q_b.weight"),
                latent: n("attn_kv_a_mqa.weight"),
                latent_norm: n("attn_kv_a_norm.weight"),
                gate: n("attn_gate.weight"),
                out: n("attn_output.weight"),
            })),
        }
    } else {
        Mixer::Delta {
            slot: ordinal,
            names: Box::new(delta::DeltaNames {
                rule: delta::RuleNames::Channels {
                    inputs: ["attn_q", "attn_k", "attn_v", "ssm_g"]
                        .map(|t| n(&format!("{t}.weight"))),
                    decay_a: n("ssm_f_a.weight"),
                    decay_b: n("ssm_f_b.weight"),
                    rank: TIME_RANK,
                    beta: n("ssm_beta.weight"),
                    delta: n("ssm_rda.weight"),
                    lower_bound: hy.gate_lower_bound,
                    norm_eps: hy.norm_eps,
                },
                out: n("attn_output.weight"),
                conv: n(CONV),
                a: n("ssm_a"),
                dt_bias: n("ssm_dt.bias"),
                norm: n("ssm_norm.weight"),
            }),
        }
    };
    let forward = if layer >= spec.leading_dense {
        Forward::Routed(moe::Names {
            router: n("ffn_gate_inp.weight"),
            rule: moe::Router::Sigmoid {
                bias: Some(n("exp_probs_b.bias")),
                rule: moe::SigmoidRule::Device,
            },
            stacks: three("ffn_", "_exps.weight"),
            shared: three("ffn_", "_shexp.weight"),
        })
    } else {
        Forward::Dense(three("ffn_", ".weight"))
    };
    Layer {
        norms: [n("attn_norm.weight"), n("ffn_norm.weight")].map(Some),
        site: Site::Mixed {
            halves: [site("attn"), site("ffn")],
        },
        mixer,
        forward,
    }
}

/// Expands Raon-1's looped-depth core for `passes` and assigns unique slot ordinals.
/// Returns `(layers, mla_of_slot)`.
pub(crate) fn build_loop_layers(
    spec: Raon1Spec,
    hy: &Hyper,
    passes: usize,
) -> Result<(Vec<Layer>, Vec<usize>), EngError> {
    let visits = looped_visits(spec.layers, LOOP_CORE.0..=LOOP_CORE.1, passes)?;
    let mla_of_slot = attention_slots(&visits, spec.mla_layers);
    let mut layers: Vec<Layer> = visits
        .into_iter()
        .map(|v| layer_recipe(spec, hy, v.layer))
        .collect();
    number_slots(&mut layers);
    Ok((layers, mla_of_slot))
}
