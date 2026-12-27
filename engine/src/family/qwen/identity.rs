//! The `qwen` family: which of its models a checkpoint is, and which executor serves it.
//!
//! The family is the lineage; a [`FamilySpec`] names one model of it. A model is identified from
//! its checkpoint, never named by the operator and never by an architecture string alone: the
//! `qwen4exp` GGUF architecture is shared by every model of the next shape. A `config.json`
//! `model_type` names a candidate, and the geometry the file declares must be that model's
//! exactly, with the tensor inventory in agreement; a GGUF of the next shape is identified by
//! the geometry its metadata and tensor table declare. A geometry that matches no model, or a
//! `model_type` whose geometry is another model's, is refused with the differences named. The
//! executor follows from the model's execution [`Shape`], and the loaders read every dimension
//! from the checkpoint: a spec's dimensions are a reference and a test oracle, never what a
//! step reads.

use std::collections::BTreeSet;
use std::path::Path;

use crate::EngError;
use crate::capability::inspect;
use crate::family::qwen::flash_next::load::Dims;
use crate::family::spec::{
    AttentionKind, FamilySpec, QWEN_FAMILY, QWEN_VARIANTS, QWEN3_6_35B_A3B, QWEN3_8_FLASH_NEXT,
};
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
use crate::{
    family::{
        FLASH_NEXT_PROTOCOL, QWEN_PROTOCOL, QWEN4_PROTOCOL,
        spec::{QWEN3_8_27B_DENSE, QWEN4_35B_A3B},
    },
    tokenizer::ChatProtocol,
};

/// The two execution shapes of the lineage: which executor serves a model and which readers
/// its loader has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    /// Qwen3.6-Flash: group-norm attention, MoE, standard residual.
    Hybrid,
    /// Qwen3.8-Flash-Next and Qwen4-35B-A3B: DeltaNet and QSA in alternation, 4-branch hyper
    /// connections, PLE n-grams, MoE.
    Next,
}

impl Shape {
    /// The family name the server keys its starters, protocols, reuse defaults and option gates
    /// by: the representative of the shape. Every model of a shape takes that starter, and a
    /// model's own name is known to the loaders through the checkpoint they read.
    pub(crate) fn family(self) -> &'static str {
        match self {
            Self::Hybrid => QWEN3_6_35B_A3B.name,
            Self::Next => QWEN3_8_FLASH_NEXT.name,
        }
    }
}

/// The execution shape of a model of the family.
pub(crate) fn shape_of(spec: &FamilySpec) -> Shape {
    if spec.hyper.is_some() {
        Shape::Next
    } else {
        Shape::Hybrid
    }
}

/// The model whose `model_type` is among `seen`; `None` when none is. Shared model types
/// between two models are refused by the spec tests.
pub(crate) fn by_model_type(seen: &[String]) -> Option<&'static FamilySpec> {
    QWEN_VARIANTS.iter().find(|spec| {
        seen.iter()
            .any(|mt| spec.model_types.contains(&mt.as_str()))
    })
}

/// The model whose [`FamilySpec`] a weights file's `general.architecture` belongs to: the
/// representative of the shape the architecture serves. Of the next shape that is only a
/// candidate, since both its models carry `qwen4exp`: [`identify`] tells them apart by geometry.
pub(crate) fn by_architecture(architecture: &str) -> Option<&'static FamilySpec> {
    match architecture {
        "qwen35moe" => Some(&QWEN3_6_35B_A3B),
        "qwen4exp" => Some(&QWEN3_8_FLASH_NEXT),
        _ => None,
    }
}

/// The model of `shape` whose geometry is exactly `dims`; `Err` names every candidate's
/// differences when none matches.
fn by_dims(dims: &Dims, shape: Shape) -> Result<&'static FamilySpec, EngError> {
    let candidates: Vec<(&FamilySpec, Vec<String>)> = QWEN_VARIANTS
        .iter()
        .filter(|spec| shape_of(spec) == shape)
        .map(|spec| (spec, dims.differences_from(spec)))
        .collect();
    if let Some(&(spec, _)) = candidates
        .iter()
        .find(|(_, differences)| differences.is_empty())
    {
        return Ok(spec);
    }
    let report = candidates
        .iter()
        .map(|(spec, differences)| format!("{}: {}", spec.name, differences.join(", ")))
        .collect::<Vec<_>>()
        .join("; ");
    Err(EngError::Checkpoint(format!(
        "family {QWEN_FAMILY}: geometry {} matches no model of the family ({report})",
        dims.describe()
    )))
}

/// The chat protocol of a model of the lineage.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
pub(crate) fn protocol_of(spec: &FamilySpec) -> ChatProtocol {
    let name = spec.name;
    if name == QWEN3_6_35B_A3B.name || name == QWEN3_8_27B_DENSE.name {
        QWEN_PROTOCOL
    } else if name == QWEN3_8_FLASH_NEXT.name {
        FLASH_NEXT_PROTOCOL
    } else if name == QWEN4_35B_A3B.name {
        QWEN4_PROTOCOL
    } else {
        unreachable!("a spec of {QWEN_FAMILY} has a protocol: {name}")
    }
}

/// The protocol of the next-shape model a `config.json` declares. Geometry alone: a starter that
/// has already taken its weights (a pack, a GGUF) is bound from what the checkpoint declares of
/// itself, not from an inventory it may not keep in the stock layout.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn protocol_of_config(config: &[u8]) -> Result<ChatProtocol, EngError> {
    Ok(protocol_of(by_dims(&Dims::read(config)?, Shape::Next)?))
}

/// The protocol of the next-shape model a GGUF's declared geometry identifies. Its callers are
/// the CUDA start of a GGUF and the GGUF tests; a Metal start widens this when it reads the
/// geometry.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(in crate::family::qwen) fn protocol_of_dims(dims: &Dims) -> Result<ChatProtocol, EngError> {
    Ok(protocol_of(by_dims(dims, Shape::Next)?))
}

/// The protocol of the next-shape model a checkpoint directory declares in its `config.json`.
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn protocol_of_dir(dir: &Path) -> Result<ChatProtocol, EngError> {
    let path = dir.join("config.json");
    let config = std::fs::read(&path)
        .map_err(|error| EngError::Checkpoint(format!("{}: {error}", path.display())))?;
    protocol_of_config(&config)
}

/// The model of a weights directory: by `config.json` `model_type`, else by the metadata of its
/// largest weights file of a lineage architecture (for one model, size orders the quantizations
/// by bits per weight). `Err` names the directory and what was looked for or found.
pub(crate) fn identify(model_dir: &Path) -> Result<&'static FamilySpec, EngError> {
    let inspection = inspect::inspect(model_dir, model_dir)?;
    if let Some(spec) = by_model_type(&inspection.config_model_types) {
        return from_config(model_dir, spec, &inspection.config_model_types);
    }
    let known = |file: &&inspect::GgufFact| {
        file.architecture
            .as_deref()
            .is_some_and(|architecture| by_architecture(architecture).is_some())
    };
    let file = inspection
        .gguf_files
        .iter()
        .filter(known)
        .max_by_key(|file| file.file_bytes);
    let Some(file) = file else {
        return Err(names_no_model(model_dir, &inspection));
    };
    let path = model_dir.join(&file.file);
    let Some(architecture) = file.architecture.as_deref() else {
        return Err(names_no_model(model_dir, &inspection));
    };
    match architecture {
        "qwen4exp" => {
            // The architecture string names the shape, never the model.
            let dims = gguf_dims(&path).map_err(|error| {
                EngError::Checkpoint(format!(
                    "family {QWEN_FAMILY}: {}: a qwen4exp file is identified by its geometry, not \
                     its architecture string, and the geometry cannot be read: {}",
                    path.display(),
                    error.describe()
                ))
            })?;
            by_dims(&dims, Shape::Next)
        }
        _ => by_architecture(architecture).ok_or_else(|| names_no_model(model_dir, &inspection)),
    }
}

fn names_no_model(model_dir: &Path, inspection: &inspect::ModelInspection) -> EngError {
    let model_types = QWEN_VARIANTS
        .iter()
        .flat_map(|spec| spec.model_types.iter().copied())
        .collect::<Vec<_>>()
        .join(", ");
    let architectures = ["qwen35moe", "qwen4exp"];
    let mut looked = format!("config.json model_type among [{model_types}]");
    for file in &inspection.gguf_files {
        if let Some(architecture) = &file.architecture {
            looked.push_str(&format!(
                ", {} (general.architecture {architecture})",
                file.file
            ));
        }
    }
    EngError::Checkpoint(format!(
        "family {QWEN_FAMILY}: {}: names no model of the family: looked for {looked}; \
         GGUF general.architecture among {architectures:?}",
        model_dir.display()
    ))
}

/// The model a `config.json` names, with its geometry and its tensor inventory checked. A
/// hybrid-shape model has no geometry reader yet and is taken by its model type alone; its
/// loader checks every field it reads.
fn from_config(
    model_dir: &Path,
    spec: &'static FamilySpec,
    seen: &[String],
) -> Result<&'static FamilySpec, EngError> {
    if shape_of(spec) != Shape::Next {
        return Ok(spec);
    }
    let config = std::fs::read(model_dir.join("config.json")).map_err(|error| {
        EngError::Checkpoint(format!(
            "family {QWEN_FAMILY}: {}: cannot read config.json: {error}",
            model_dir.display()
        ))
    })?;
    let dims = Dims::read(&config).map_err(|error| {
        EngError::Checkpoint(format!(
            "family {QWEN_FAMILY}: {}: config.json model_type {seen:?} names {}, but its \
             geometry is invalid: {}",
            model_dir.display(),
            spec.name,
            error.describe()
        ))
    })?;
    let differences = dims.differences_from(spec);
    if !differences.is_empty() {
        let other = QWEN_VARIANTS.iter().find(|other| {
            shape_of(other) == Shape::Next && dims.differences_from(other).is_empty()
        });
        return Err(EngError::Checkpoint(match other {
            Some(other) => format!(
                "family {QWEN_FAMILY}: {}: contradictory metadata: config.json model_type \
                 {seen:?} names {}, but the geometry is {}'s ({})",
                model_dir.display(),
                spec.name,
                other.name,
                differences.join(", ")
            ),
            None => format!(
                "family {QWEN_FAMILY}: {}: config.json model_type {seen:?} names {}, but its \
                 geometry matches no model of the family ({})",
                model_dir.display(),
                spec.name,
                differences.join(", ")
            ),
        }));
    }
    // A single-file checkpoint has no index; its loader reads the tensors themselves.
    let index = model_dir.join("model.safetensors.index.json");
    if index.is_file() {
        let names = tensor_names(&index)?;
        dims.check_inventory(names.iter().map(String::as_str))
            .map_err(|error| {
                EngError::Checkpoint(format!(
                    "family {QWEN_FAMILY}: {}: {}",
                    model_dir.display(),
                    error.describe()
                ))
            })?;
    }
    Ok(spec)
}

/// The tensor names a `model.safetensors.index.json` maps; a file without a `weight_map` names
/// none, which the inventory check refuses.
fn tensor_names(index: &Path) -> Result<Vec<String>, EngError> {
    let text = std::fs::read_to_string(index)
        .map_err(|error| EngError::Checkpoint(format!("{}: {error}", index.display())))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| EngError::Checkpoint(format!("{}: {error}", index.display())))?;
    Ok(value
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .map(|map| map.keys().cloned().collect())
        .unwrap_or_default())
}

/// The geometry a `qwen4exp` GGUF declares: its metadata and tensor table read into [`Dims`].
/// Both models of the next shape carry that architecture string, so this is what identifies them.
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(in crate::family::qwen) fn gguf_dims(path: &std::path::Path) -> Result<Dims, EngError> {
    let limits = crate::family::qwen::flash_next::load::gguf::LIMITS;
    let weights = crate::weights::GgufWeights::open_any_type(path, limits, None)?;
    Ok(crate::family::qwen::flash_next::load::gguf::config::GgufConfig::read(&weights)?.dims)
}

/// This build compiles no GGUF reader for the next shape; the architecture string alone is never
/// an identity, so such a file is refused rather than guessed at.
#[cfg(not(any(test, all(feature = "native-cuda", target_os = "linux"))))]
pub(in crate::family::qwen) fn gguf_dims(path: &std::path::Path) -> Result<Dims, EngError> {
    Err(EngError::Checkpoint(format!(
        "{}: this build has no GGUF reader for the next shape; the architecture string alone names \
         no model",
        path.display()
    )))
}

impl Dims {
    /// The lineage fields of the geometry with the checkpoint's value and the spec's where they
    /// differ; empty when the checkpoint has the spec's geometry.
    pub(in crate::family::qwen) fn differences_from(&self, spec: &FamilySpec) -> Vec<String> {
        let mut differences = Vec::new();
        for (name, seen, want) in [
            ("hidden_size", self.hidden, spec.hidden),
            ("num_hidden_layers", self.kinds.len() as u32, spec.layers),
            ("num_attention_heads", self.heads_q, spec.heads_q),
            ("num_key_value_heads", self.heads_kv, spec.heads_kv),
            ("head_dim", self.head_dim, spec.head_dim),
            ("vocab_size", self.vocab, spec.vocab),
            ("num_experts", self.experts, spec.experts),
            ("num_experts_per_tok", self.top_k, spec.top_k),
            ("moe_intermediate_size", self.moe_inter, spec.moe_inter),
            (
                "shared_expert_intermediate_size",
                self.shared_inter,
                spec.shared_inter,
            ),
        ] {
            if seen != want {
                differences.push(format!("{name} {seen} (spec {want})"));
            }
        }
        if self.theta != spec.rope_theta {
            differences.push(format!(
                "rope_theta {} (spec {})",
                self.theta, spec.rope_theta
            ));
        }
        if self.eps != spec.rms_norm_eps {
            differences.push(format!(
                "rms_norm_eps {} (spec {})",
                self.eps, spec.rms_norm_eps
            ));
        }
        if self.kinds.len() == spec.layers_attention.len()
            && self
                .kinds
                .iter()
                .zip(spec.layers_attention)
                .any(|(&qsa, kind)| qsa != (*kind == AttentionKind::Qsa))
        {
            differences.push("layer_types (the attention layers differ from the spec's)".into());
        }
        if let Some(linear) = &spec.linear {
            for (name, seen, want) in [
                ("linear_num_key_heads", self.key_heads, linear.key_heads),
                ("linear_key_head_dim", self.key_dim, linear.key_head_dim),
                (
                    "linear_num_value_heads",
                    self.value_heads,
                    linear.value_heads,
                ),
                (
                    "linear_value_head_dim",
                    self.value_dim,
                    linear.value_head_dim,
                ),
                (
                    "linear_conv_kernel_dim",
                    self.conv_kernel,
                    linear.conv_kernel,
                ),
            ] {
                if seen != want {
                    differences.push(format!("{name} {seen} (spec {want})"));
                }
            }
        }
        if let Some(hyper) = &spec.hyper {
            for (name, seen, want) in [
                ("hc_count", self.branches, hyper.branches),
                ("hc_lowrank", self.rank, hyper.rank),
            ] {
                if seen != want {
                    differences.push(format!("{name} {seen} (spec {want})"));
                }
            }
        }
        differences
    }

    /// The geometry as the fields the lineage's models differ in.
    pub(in crate::family::qwen) fn describe(&self) -> String {
        format!(
            "hidden_size {}, num_hidden_layers {}, num_attention_heads {}, num_experts {}, num_experts_per_tok {}, moe_intermediate_size {}, hc_lowrank {}",
            self.hidden,
            self.kinds.len(),
            self.heads_q,
            self.experts,
            self.top_k,
            self.moe_inter,
            self.rank
        )
    }

    /// Whether the tensor names of a `config.json` checkpoint satisfy this geometry: every layer
    /// present once, the PLE block at its layer alone, the n-gram table in its parts and every
    /// layer's experts counted. `Err` names the first disagreement.
    pub(in crate::family::qwen) fn check_inventory<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<(), EngError> {
        let refuse = |what: String| {
            EngError::Checkpoint(format!(
                "tensor inventory disagrees with config.json: {what}"
            ))
        };
        let mut layers = BTreeSet::new();
        let mut ple = BTreeSet::new();
        let mut shards = 0usize;
        let mut fused = BTreeSet::new();
        let mut numbered: std::collections::BTreeMap<u32, BTreeSet<u32>> =
            std::collections::BTreeMap::new();
        for name in names {
            let Some(rest) = name
                .strip_prefix("model.language_model.layers.")
                .or_else(|| name.strip_prefix("language_model.model.layers."))
            else {
                continue;
            };
            let Some((layer, tail)) = rest.split_once('.') else {
                continue;
            };
            let Ok(layer) = layer.parse::<u32>() else {
                continue;
            };
            layers.insert(layer);
            if tail.starts_with("ple.") {
                ple.insert(layer);
                if tail.starts_with("ple.ple_embedding.ngram_embedding.shard_")
                    || (tail.starts_with("ple.ple_embedding.ngram_embedding.shards.")
                        && tail.ends_with(".weight"))
                {
                    shards += 1;
                }
            }
            if tail.starts_with("mlp.switch_mlp.gate_proj.")
                || tail.starts_with("mlp.switch_mlp.down_proj.")
            {
                fused.insert(layer);
                continue;
            }
            let Some(expert) = tail.strip_prefix("mlp.experts.") else {
                continue;
            };
            if expert.starts_with("gate_up_proj") || expert.starts_with("down_proj") {
                fused.insert(layer);
            } else if let Some((id, _)) = expert.split_once('.')
                && let Ok(id) = id.parse::<u32>()
            {
                numbered.entry(layer).or_default().insert(id);
            }
        }
        let layer_count = self.kinds.len() as u32;
        let expected: BTreeSet<u32> = (0..layer_count).collect();
        if let Some(&missing) = expected.difference(&layers).next() {
            return Err(refuse(format!(
                "layer {missing} has no tensors for num_hidden_layers {layer_count}"
            )));
        }
        if let Some(&extra) = layers.difference(&expected).next() {
            return Err(refuse(format!(
                "layer {extra} has tensors beyond num_hidden_layers {layer_count}"
            )));
        }
        let ple_layer = self.ple_layer as u32;
        let ple_id = ple_layer + 1;
        if !ple.contains(&ple_layer) {
            return Err(refuse(format!(
                "layer {ple_layer} has no PLE block for ple_layer_ids [{ple_id}]"
            )));
        }
        if let Some(&other) = ple.iter().find(|&&layer| layer != ple_layer) {
            return Err(refuse(format!(
                "layer {other} carries a PLE block; ple_layer_ids is [{ple_id}]"
            )));
        }
        if let Some(parts) = self.ngram_parts
            && shards != parts as usize
        {
            return Err(refuse(format!(
                "n-gram table in {shards} shards, split_ngram_parts is {parts}"
            )));
        }
        for layer in expected {
            let seen = if fused.contains(&layer) {
                self.experts
            } else {
                numbered.get(&layer).map_or(0, |ids| ids.len() as u32)
            };
            if seen != self.experts {
                return Err(refuse(format!(
                    "layer {layer} has {seen} experts in its tensors, num_experts is {}",
                    self.experts
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::spec::QWEN3_8_27B_DENSE;
    use serde_json::Value;

    const QWEN4_CONFIG: &str = include_str!("../../../tests/fixtures/qwen4_35b_a3b_config.json");
    const FLASH_NEXT_CONFIG: &str =
        include_str!("../../../tests/fixtures/qwen3_8_flash_next_config.json");

    fn dims(text: &str) -> Dims {
        Dims::read(text.as_bytes()).expect("a config the loader reads")
    }

    fn config_dir(text: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.json"), text).expect("config");
        dir
    }

    /// An inventory of `layers` MoE layers in the published bf16 layout: fused expert stacks,
    /// and the PLE block with its n-gram shards at `ple_layer`.
    fn write_index(dir: &Path, layers: usize, ple_layer: usize, shards: usize) {
        let mut names = vec![
            "lm_head.weight".to_string(),
            "model.language_model.embed_tokens.weight".to_string(),
        ];
        for layer in 0..layers {
            let at = format!("model.language_model.layers.{layer}.");
            names.push(format!("{at}mlp.experts.gate_up_proj"));
            names.push(format!("{at}mlp.experts.down_proj"));
            names.push(format!("{at}self_attn.q_proj.weight"));
            if layer == ple_layer {
                names.push(format!("{at}ple.key_proj.weight"));
                for shard in 0..shards {
                    names.push(format!(
                        "{at}ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
                    ));
                }
            }
        }
        let weight_map: serde_json::Map<String, Value> = names
            .into_iter()
            .map(|name| {
                (
                    name,
                    Value::String("model-00001-of-00001.safetensors".into()),
                )
            })
            .collect();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({ "weight_map": weight_map }).to_string(),
        )
        .expect("index");
    }

    #[test]
    fn a_shape_follows_from_the_residual_and_names_the_starter_that_serves_it() {
        assert_eq!(shape_of(&QWEN3_6_35B_A3B), Shape::Hybrid);
        assert_eq!(shape_of(&QWEN3_8_FLASH_NEXT), Shape::Next);
        assert_eq!(shape_of(&crate::family::spec::QWEN4_35B_A3B), Shape::Next);
        assert_eq!(Shape::Hybrid.family(), "qwen3_6_35b_a3b");
        assert_eq!(Shape::Next.family(), "qwen3_8_flash_next");
    }

    #[test]
    fn a_model_type_names_one_model_and_an_unknown_one_names_none() {
        assert_eq!(
            by_model_type(&["qwen4_moe".to_string()]).map(|spec| spec.name),
            Some("qwen4_35b_a3b")
        );
        assert_eq!(
            by_model_type(&["qwen3_5_moe".to_string()]).map(|spec| spec.name),
            Some("qwen3_6_35b_a3b")
        );
        assert_eq!(by_model_type(&["qwen3_8_dense".to_string()]), None);
        assert_eq!(by_model_type(&["llama".to_string()]), None);
    }

    #[test]
    fn the_geometry_of_a_checkpoint_names_one_model_of_the_next_shape() {
        assert_eq!(
            by_dims(&dims(QWEN4_CONFIG), Shape::Next).map(|spec| spec.name),
            Ok("qwen4_35b_a3b")
        );
        assert_eq!(
            by_dims(&dims(FLASH_NEXT_CONFIG), Shape::Next).map(|spec| spec.name),
            Ok("qwen3_8_flash_next")
        );
        let mut unknown: Value = serde_json::from_str(QWEN4_CONFIG).expect("json");
        unknown["text_config"]["num_experts"] = Value::from(128);
        let refused = by_dims(&dims(&unknown.to_string()), Shape::Next)
            .expect_err("a geometry of no model")
            .describe();
        assert!(
            refused.contains("matches no model of the family")
                && refused.contains("qwen4_35b_a3b: num_experts 128 (spec 256)")
                && refused.contains("qwen3_8_flash_next: hidden_size 2048 (spec 2560)"),
            "{refused}"
        );
    }

    #[test]
    fn a_config_is_identified_with_its_geometry_and_its_inventory() {
        let dir = config_dir(QWEN4_CONFIG);
        assert_eq!(
            identify(dir.path()).map(|spec| spec.name),
            Ok("qwen4_35b_a3b"),
            "a directory without an index is taken by its config; its loader reads the tensors"
        );
        write_index(dir.path(), 40, 1, 128);
        assert_eq!(
            identify(dir.path()).map(|spec| spec.name),
            Ok("qwen4_35b_a3b")
        );

        let other = config_dir(QWEN4_CONFIG);
        write_index(other.path(), 48, 1, 128);
        let text = identify(other.path())
            .expect_err("48 layers of tensors")
            .describe();
        assert!(
            text.contains(
                "tensor inventory disagrees with config.json: layer 40 has tensors beyond \
                 num_hidden_layers 40"
            ),
            "{text}"
        );

        let other = config_dir(QWEN4_CONFIG);
        write_index(other.path(), 40, 1, 127);
        let text = identify(other.path())
            .expect_err("127 n-gram shards")
            .describe();
        assert!(
            text.contains("n-gram table in 127 shards, split_ngram_parts is 128"),
            "{text}"
        );

        let other = config_dir(QWEN4_CONFIG);
        write_index(other.path(), 40, 2, 128);
        let text = identify(other.path())
            .expect_err("the PLE block at another layer")
            .describe();
        assert!(
            text.contains("layer 1 has no PLE block for ple_layer_ids [2]"),
            "{text}"
        );
    }

    #[test]
    fn a_config_accepts_an_mlx_pack_tensor_inventory_and_rejects_mismatches() {
        let write_mlx_index = |dir: &Path, layers: usize, ple_layer: usize, shards: usize| {
            let mut weight_map = serde_json::Map::new();
            let mut add = |name: String| {
                weight_map.insert(
                    name,
                    Value::String("model-00001-of-00001.safetensors".into()),
                );
            };
            add("language_model.lm_head.weight".into());
            add("language_model.model.embed_tokens.weight".into());
            for layer in 0..layers {
                let at = format!("language_model.model.layers.{layer}.");
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    for suffix in ["weight", "scales", "biases"] {
                        add(format!("{at}mlp.switch_mlp.{proj}.{suffix}"));
                    }
                }
                if layer == ple_layer {
                    add(format!("{at}ple.key_proj.weight"));
                    for shard in 0..shards {
                        for suffix in ["weight", "scales", "biases"] {
                            add(format!(
                                "{at}ple.ple_embedding.ngram_embedding.shards.{shard}.{suffix}"
                            ));
                        }
                    }
                }
            }
            std::fs::write(
                dir.join("model.safetensors.index.json"),
                serde_json::json!({ "weight_map": weight_map }).to_string(),
            )
            .expect("index");
        };

        let dir = config_dir(QWEN4_CONFIG);
        write_mlx_index(dir.path(), 40, 1, 128);
        assert_eq!(
            identify(dir.path()).map(|spec| spec.name),
            Ok("qwen4_35b_a3b")
        );

        let missing_shard = config_dir(QWEN4_CONFIG);
        write_mlx_index(missing_shard.path(), 40, 1, 127);
        let text = identify(missing_shard.path())
            .expect_err("127 n-gram shards")
            .describe();
        assert!(
            text.contains("n-gram table in 127 shards, split_ngram_parts is 128"),
            "{text}"
        );

        let extra_layer = config_dir(QWEN4_CONFIG);
        write_mlx_index(extra_layer.path(), 41, 1, 128);
        let text = identify(extra_layer.path())
            .expect_err("41 layers of tensors")
            .describe();
        assert!(
            text.contains("layer 40 has tensors beyond num_hidden_layers 40"),
            "{text}"
        );
    }

    #[test]
    fn a_config_that_contradicts_its_model_type_is_refused() {
        let mut wrong: Value = serde_json::from_str(FLASH_NEXT_CONFIG).expect("json");
        wrong["model_type"] = Value::from("qwen4_moe");
        wrong["text_config"]["model_type"] = Value::from("qwen4_moe_text");
        let dir = config_dir(&wrong.to_string());
        let text = identify(dir.path())
            .expect_err("a Qwen4 model type on Flash-Next geometry")
            .describe();
        assert!(
            text.contains("contradictory metadata")
                && text.contains("names qwen4_35b_a3b, but the geometry is qwen3_8_flash_next's")
                && text.contains("hidden_size 2560 (spec 2048)"),
            "{text}"
        );

        let mut mixed: Value = serde_json::from_str(QWEN4_CONFIG).expect("json");
        mixed["text_config"]["num_experts"] = Value::from(128);
        let dir = config_dir(&mixed.to_string());
        let text = identify(dir.path())
            .expect_err("a geometry of no model")
            .describe();
        assert!(
            text.contains("matches no model of the family")
                && text.contains("num_experts 128 (spec 256)"),
            "{text}"
        );
    }

    #[test]
    fn a_config_with_an_inconsistent_geometry_is_refused_by_name() {
        let mut bad: Value = serde_json::from_str(QWEN4_CONFIG).expect("json");
        bad["text_config"]["layer_types"]
            .as_array_mut()
            .expect("layer_types is an array")
            .push(Value::from("full_attention"));
        let dir = config_dir(&bad.to_string());
        let text = identify(dir.path())
            .expect_err("41 layer types for 40 layers")
            .describe();
        assert!(
            text.contains("geometry is invalid") && text.contains("layer_types"),
            "{text}"
        );
    }

    #[test]
    fn a_qwen4exp_file_without_geometry_is_ambiguous_and_a_foreign_file_names_no_model() {
        let dir = tempfile::tempdir().expect("tempdir");
        let text = identify(dir.path())
            .expect_err("an empty directory")
            .describe();
        assert!(
            text.contains("family qwen")
                && text.contains("names no model")
                && text.contains("qwen4_moe")
                && text.contains("qwen4exp"),
            "{text}"
        );

        let tiny = |architecture: &str| {
            crate::tokenizer::gguf::tests::tiny_gguf(architecture, "qwen35", "tiny")
        };
        let gguf = |architecture: &str| {
            let dir = tempfile::tempdir().expect("tempdir");
            std::fs::write(dir.path().join("model.gguf"), tiny(architecture)).expect("gguf");
            dir
        };
        let text = identify(gguf("qwen4exp").path())
            .expect_err("the architecture string alone names no model")
            .describe();
        assert!(
            text.contains("identified by its geometry, not its architecture string")
                && !text.contains("qwen3_8_flash_next"),
            "{text}"
        );
        assert_eq!(
            identify(gguf("qwen35moe").path()).map(|spec| spec.name),
            Ok("qwen3_6_35b_a3b"),
            "the hybrid shape has no geometry reader yet; its loader checks the file"
        );
        let text = identify(gguf("llama").path())
            .expect_err("a foreign architecture")
            .describe();
        assert!(
            text.contains(r#"GGUF general.architecture among ["qwen35moe", "qwen4exp"]"#),
            "{text}"
        );
        assert_eq!(by_architecture("llama"), None);
        assert_eq!(
            by_architecture("qwen4exp").map(|spec| spec.name),
            Some("qwen3_8_flash_next")
        );
        assert_eq!(
            shape_of(&QWEN3_8_27B_DENSE),
            Shape::Hybrid,
            "the dense model is of the family but has no GGUF architecture here"
        );
    }

    #[test]
    fn model_shape_reads_the_qwen4_config_through_the_same_dimensions() {
        // Qwen4-35B-A3B is the Flash-Next shape in other sizes; nothing in the step is told
        // which model it is, every dimension comes from the configuration.
        let (shape, kinds) = crate::family::qwen::flash_next::load::model_shape(include_bytes!(
            "../../../tests/fixtures/qwen4_35b_a3b_config.json"
        ))
        .unwrap();
        assert_eq!(shape.hyper.branches(), 4, "hyper branches");
        assert_eq!(shape.hyper.hidden(), 2048, "hidden");
        assert_eq!(shape.hyper.rank(), 256, "hyper rank");
        assert_eq!(shape.hyper.width(), 8192, "hyper width");
        assert_eq!(
            (shape.moe.experts(), shape.moe.top_k(), shape.moe.inter()),
            (256, 8, 512)
        );
        assert_eq!(
            (shape.delta.key_heads(), shape.delta.value_heads()),
            (16, 32)
        );
        assert_eq!(shape.ple_layer, 1, "ple layer");
        assert_eq!(shape.vocab, 248_320, "vocabulary size");
        assert_eq!(kinds.len(), 40, "layer kind count");
        let qsa: Vec<usize> = kinds
            .iter()
            .enumerate()
            .filter(|(_, is_qsa)| **is_qsa)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(
            qsa,
            [3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
            "QSA layer indices"
        );
    }

    #[test]
    fn a_model_names_its_protocol_and_the_next_shape_binds_it_from_the_checkpoint_alone() {
        // The protocol is the model's, read from what the checkpoint declares of itself: the
        // next shape's starter serves Flash-Next and Qwen4, and a pack or a GGUF keeps no
        // inventory to check, so geometry alone binds it.
        assert_eq!(protocol_of(&QWEN3_6_35B_A3B).name, "qwen");
        assert_eq!(protocol_of(&QWEN3_8_27B_DENSE).name, "qwen");
        for (config, name) in [
            (FLASH_NEXT_CONFIG, "qwen_flash_next"),
            (QWEN4_CONFIG, "qwen4"),
        ] {
            assert_eq!(protocol_of_config(config.as_bytes()).unwrap().name, name);
            assert_eq!(protocol_of_dims(&dims(config)).unwrap().name, name);
            assert_eq!(
                protocol_of_dir(config_dir(config).path()).unwrap().name,
                name
            );
        }
        let elsewhere = tempfile::tempdir().expect("tempdir");
        let text = protocol_of_dir(elsewhere.path())
            .expect_err("no config.json")
            .describe();
        assert!(text.contains("config.json"), "{text}");
        let mut other: Value = serde_json::from_str(QWEN4_CONFIG).expect("json");
        other["text_config"]["hidden_size"] = Value::from(2049);
        let text = protocol_of_config(other.to_string().as_bytes())
            .expect_err("the geometry of neither model")
            .describe();
        assert!(text.contains("matches no model"), "{text}");
    }
}
