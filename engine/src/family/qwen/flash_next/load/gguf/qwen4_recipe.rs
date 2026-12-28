//! The published Qwen4 checkpoint as the shared recipe's layer list.
//!
//! This is the descriptor half of the execution-inheritance migration recorded in
//! `docs/plans/qwen-family-unification.md`: the shared step takes `family::step::recipe::Layer`s,
//! and this module builds them for `qwen4exp` from the family spec and the file's own tensor
//! table. It is host-only and reads no weights, so it answers what the shared path can express
//! for Qwen4 before any device work depends on the answer.
//!
//! The recipe-and-map side is already proven: `tests.rs::the_published_file_serves_the_qwen4_recipe`
//! checks every role against the published file with n-gram rows folded in, and every one of its
//! 882 tensors is named by the map. What nothing proves yet is that `Recipe::layers` — the list
//! the shared step actually runs — builds for this file, and what it refuses.
//!
//! What the shared recipe already carries for this checkpoint: forty visits with a QSA layer
//! every fourth, the gated hyper-connection site over `hc_*`, the fused delta inputs, the routed
//! feed-forward over `ffn_*`, and the indexer's projections and norms.
//! [`step::qwen4_step_plan`] resolves both the forty shared layers and the layer-1 n-gram input
//! rows. [`step::qwen4_input_rows`] names the input rows on their own.

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the descriptor step of the inheritance migration; no step opens it yet"
    )
)]

use crate::{
    EngError,
    family::{recipe::Recipe, spec::QWEN4_35B_A3B},
};

/// The shared recipe of Qwen4-35B-A3B: the family spec's visits, residual, indexer and
/// feed-forward, with one token row per step.
pub(in super::super) fn qwen4_recipe() -> Result<Recipe, EngError> {
    Recipe::from_spec(&QWEN4_35B_A3B)
}

/// The builds that compile the step's recipe, which is where `Recipe::layers` lives.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
mod step {
    use super::super::GgufModel;
    use super::qwen4_recipe;
    use crate::{
        EngError,
        family::{
            recipe::{NgramInput, StepPlan},
            step::{
                delta::RuleNames,
                recipe::{Forward, Layer, Mixer, Scoring, Site},
            },
        },
    };

    /// The shared step's layers for `model`, named from the file's own tensors.
    pub(in super::super::super) fn qwen4_layers(model: &GgufModel) -> Result<Vec<Layer>, EngError> {
        qwen4_recipe()?.layers(model.map())
    }

    /// What a step stages to fold Qwen4's n-gram rows in: the six PLE tensors of stored layer 1
    /// and the table their rows come from, named by the recipe through the file's own map.
    pub(in super::super::super) fn qwen4_input_rows(
        model: &GgufModel,
    ) -> Result<NgramInput, EngError> {
        qwen4_recipe()?
            .with_ngram_rows(1)?
            .input_rows(model.map())?
            .ok_or_else(|| EngError::Checkpoint("the qwen4 recipe names no input rows".to_owned()))
    }

    /// The shared step plan for `model`: forty layers plus layer-1 n-gram input rows.
    pub(in crate::family::qwen::flash_next) fn qwen4_step_plan(
        model: &GgufModel,
    ) -> Result<StepPlan, EngError> {
        qwen4_recipe()?.with_ngram_rows(1)?.step_plan(model.map())
    }

    /// What a layer list holds, counted by the variants the shared step dispatches on.
    #[derive(Debug, Default, PartialEq, Eq)]
    pub(in super::super::super) struct Shape {
        pub(in super::super::super) layers: usize,
        pub(in super::super::super) gated_sites: usize,
        pub(in super::super::super) delta_visits: usize,
        pub(in super::super::super) sparse_visits: usize,
        pub(in super::super::super) rotary_visits: usize,
        pub(in super::super::super) routed_forwards: usize,
        pub(in super::super::super) fused_delta_inputs: usize,
    }

    /// Counts the variants of `layers`.
    pub(in super::super::super) fn shape_of(layers: &[Layer]) -> Shape {
        let mut shape = Shape {
            layers: layers.len(),
            ..Shape::default()
        };
        for layer in layers {
            if matches!(layer.site, Site::Gated { .. }) {
                shape.gated_sites += 1;
            }
            match &layer.mixer {
                Mixer::Delta { names, .. } => {
                    shape.delta_visits += 1;
                    if matches!(names.rule, RuleNames::Heads { ref inputs } if inputs.len() == 2) {
                        shape.fused_delta_inputs += 1;
                    }
                }
                Mixer::Attend { scoring, .. } => match scoring {
                    Scoring::Sparse { .. } => shape.sparse_visits += 1,
                    Scoring::Rotary { .. } => shape.rotary_visits += 1,
                    _ => {}
                },
                Mixer::Mamba { .. } | Mixer::None => {}
            }
            if matches!(layer.forward, Forward::Routed(_)) {
                shape.routed_forwards += 1;
            }
        }
        shape
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(in crate::family::qwen::flash_next) use self::step::qwen4_step_plan;

#[cfg(test)]
mod tests {
    use super::*;

    /// The spec alone: no checkpoint, no device. This is the shape the shared recipe builds for
    /// Qwen4 before any tensor is named.
    #[test]
    fn the_spec_recipe_carries_the_published_shape() {
        let recipe = qwen4_recipe().expect("the Qwen4 family spec is a valid recipe");
        assert_eq!(recipe.visits.len(), 40);
        assert_eq!(recipe.count(crate::family::spec::AttentionKind::Qsa), 10);
        assert_eq!(
            recipe.count(crate::family::spec::AttentionKind::DeltaNet),
            30
        );
        assert!(recipe.indexer.is_some(), "the QSA visits need the indexer");
        assert!(
            matches!(recipe.residual, crate::family::recipe::Residual::Hyper(_)),
            "hyper_connection.count = 4 is a gated residual of streams"
        );
        assert_eq!(recipe.stored_layers(), 40);
    }

    /// The published checkpoint: the shared recipe's layers named from the file's own tensors.
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    #[test]
    #[ignore = "requires the published Qwen4 shards on local storage (QWEN4_PUBLISHED)"]
    fn the_published_checkpoint_opens_as_shared_layers() {
        use crate::family::step::recipe::Layer as StepLayer;
        let dir = std::env::var_os("QWEN4_PUBLISHED").expect("the published shards' directory");
        let first = std::path::Path::new(&dir).join("Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf");
        let model = super::super::GgufModel::open(&first)
            .expect("open")
            .expect("a qwen4exp model");
        let layers = step::qwen4_layers(&model).expect("the shared recipe names this checkpoint");
        let shape = step::shape_of(&layers);
        eprintln!("qwen4 shared layers: {shape:?}");
        assert_eq!(shape.layers, 40);
        assert_eq!(
            shape.gated_sites, 40,
            "every block is a gated residual of streams"
        );
        assert_eq!(shape.delta_visits, 30);
        assert_eq!(
            shape.sparse_visits, 10,
            "layers 3, 7, .. 39 mix by the indexer"
        );
        assert_eq!(shape.rotary_visits, 0);
        assert_eq!(shape.routed_forwards, 40);
        assert_eq!(
            shape.fused_delta_inputs, 30,
            "attn_qkv_gate and ssm_beta_alpha are fused"
        );
        let named: Vec<String> = layers.iter().flat_map(StepLayer::tensors).collect();
        for wanted in [
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.hc_ffn_up.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_inp_shexp.weight",
            "blk.0.ffn_down_exps.weight",
            "blk.3.indexer.q_proj.weight",
            "blk.3.indexer.k_norm.weight",
            "blk.3.attn_q.weight",
            "blk.0.attn_qkv_gate.weight",
            "blk.0.ssm_beta_alpha.weight",
        ] {
            assert!(
                named.iter().any(|name| name == wanted),
                "the shared layers do not name {wanted}"
            );
        }
        // What a step stages to fold the rows in, named by the generic recipe.
        let rows = step::qwen4_input_rows(&model).expect("the recipe names the input rows");
        eprintln!("qwen4 input rows: {rows:?}");
        assert_eq!(rows.layer, 1, "the rows fold in after stored layer 1");
        assert_eq!(rows.key, "blk.1.ple_key.weight");
        assert_eq!(rows.value, "blk.1.ple_value.weight");
        assert_eq!(rows.norm_key, "blk.1.ple_norm_key.weight");
        assert_eq!(rows.norm_query, "blk.1.ple_norm_query.weight");
        assert_eq!(rows.norm_conv, "blk.1.ple_norm_conv.weight");
        assert_eq!(rows.conv, "blk.1.ple_conv1d.weight");
        assert_eq!(rows.table, "per_layer_token_embd.weight");

        let plan = step::qwen4_step_plan(&model).expect("the shared step plan resolves qwen4");
        assert_eq!(plan.layers.len(), 40);
        assert_eq!(plan.input_rows, Some(rows));
    }

    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    #[test]
    fn the_synthetic_qwen4_checkpoint_opens_as_a_shared_step_plan() {
        let geometry = super::super::testkit::Geometry::qwen4();
        let written = super::super::testkit::write_full(
            &super::super::testkit::Spec::for_geometry(&geometry),
            &geometry,
        );
        let model = super::super::GgufModel::open(&written.first)
            .expect("open")
            .expect("a qwen4exp model");
        let plan = step::qwen4_step_plan(&model).expect("the shared step plan resolves qwen4");
        let shape = step::shape_of(&plan.layers);
        assert_eq!(shape.layers, 40);
        assert_eq!(shape.gated_sites, 40);
        assert_eq!(shape.delta_visits, 30);
        assert_eq!(shape.sparse_visits, 10);
        assert_eq!(shape.rotary_visits, 0);
        assert_eq!(shape.routed_forwards, 40);
        assert_eq!(shape.fused_delta_inputs, 30);
        let rows = plan.input_rows.expect("layer 1 n-gram input rows");
        assert_eq!(rows.layer, 1);
        assert_eq!(rows.key, "blk.1.ple_key.weight");
        assert_eq!(rows.value, "blk.1.ple_value.weight");
        assert_eq!(rows.norm_key, "blk.1.ple_norm_key.weight");
        assert_eq!(rows.norm_query, "blk.1.ple_norm_query.weight");
        assert_eq!(rows.norm_conv, "blk.1.ple_norm_conv.weight");
        assert_eq!(rows.conv, "blk.1.ple_conv1d.weight");
        assert_eq!(rows.table, "per_layer_token_embd.weight");
    }
}
