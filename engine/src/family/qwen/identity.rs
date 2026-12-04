//! The `qwen` family: which of its models a checkpoint is, and which executor serves it.
//!
//! The family is the lineage; a [`FamilySpec`] names one model of it. A model is identified from
//! its checkpoint, never named by the operator: `config.json` `model_type` (root or
//! `text_config`) selects a spec of [`QWEN_VARIANTS`], else the `general.architecture` of the
//! weights file does. The executor follows from the model's execution [`Shape`], not from its
//! name, and both loaders read every dimension from the checkpoint: a spec's dimensions are a
//! reference and a test oracle, never what a step reads.

use std::path::Path;

use crate::EngError;
use crate::capability::inspect;
use crate::family::spec::{FamilySpec, QWEN_VARIANTS, QWEN3_6_35B_A3B, QWEN3_8_FLASH_NEXT};

/// The execution shapes of the lineage: what a step is made of, hence which starter serves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    /// DeltaNet and full attention behind RMS norms, one residual, MoE or dense feed-forward.
    Hybrid,
    /// DeltaNet and QSA under hyper-connections, n-gram input rows, MoE.
    Next,
}

impl Shape {
    /// The model name the server keys its starters, protocols, reuse defaults and option gates
    /// by: the representative of the shape. Every model of a shape takes that starter.
    pub(crate) fn family(self) -> &'static str {
        match self {
            Self::Hybrid => QWEN3_6_35B_A3B.name,
            Self::Next => QWEN3_8_FLASH_NEXT.name,
        }
    }
}

/// The shape of a model from what its descriptor says a step is made of: the hyper-connection
/// residual comes with QSA and the n-gram input, and only the next shape has it.
pub(crate) fn shape_of(spec: &FamilySpec) -> Shape {
    if spec.hyper.is_some() {
        Shape::Next
    } else {
        Shape::Hybrid
    }
}

/// The one spec of the lineage whose `model_types` holds a `model_type` of `seen`; `None` when
/// none does. The table's model types are disjoint, so two cannot match.
pub(crate) fn by_model_type(seen: &[String]) -> Option<&'static FamilySpec> {
    QWEN_VARIANTS
        .iter()
        .find(|spec| spec.matches_model_type(seen))
}

/// The spec of a weights file's `general.architecture`, when a starter of the family serves
/// it. A file carries no model type, so the architecture names the shape's representative; the
/// file's own metadata gives the dimensions.
pub(crate) fn by_architecture(architecture: &str) -> Option<&'static FamilySpec> {
    match architecture {
        "qwen35moe" => Some(&QWEN3_6_35B_A3B),
        "qwen4exp" => Some(&QWEN3_8_FLASH_NEXT),
        _ => None,
    }
}

/// The model of a weights directory: by `config.json` `model_type`, else by the architecture of
/// its largest weights file (for one model, size orders the quantizations by bits per weight).
/// `Err` names the directory and what was looked for.
pub(crate) fn identify(model_dir: &Path) -> Result<&'static FamilySpec, EngError> {
    let inspection = inspect::inspect(model_dir, model_dir)?;
    if let Some(spec) = by_model_type(&inspection.config_model_types) {
        return Ok(spec);
    }
    let known = |file: &&inspect::GgufFact| {
        file.architecture
            .as_deref()
            .is_some_and(|a| by_architecture(a).is_some())
    };
    let by_file = inspection
        .gguf_files
        .iter()
        .filter(known)
        .max_by_key(|file| file.file_bytes)
        .and_then(|file| file.architecture.as_deref())
        .and_then(by_architecture);
    by_file.ok_or_else(|| {
        let architectures: Vec<&str> = inspection
            .gguf_files
            .iter()
            .filter_map(|file| file.architecture.as_deref())
            .collect();
        let model_types = QWEN_VARIANTS
            .iter()
            .flat_map(|spec| spec.model_types.iter().copied())
            .collect::<Vec<_>>()
            .join(", ");
        EngError::Checkpoint(format!(
            "family {}: {} names no model of the family (config.json model_type {:?}; GGUF architectures {:?}); expected a model_type of {model_types} or a GGUF of architecture qwen35moe or qwen4exp",
            crate::family::spec::QWEN_FAMILY,
            model_dir.display(),
            inspection.config_model_types,
            architectures
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::spec::{QWEN3_8_27B_DENSE, QWEN4_35B_A3B};

    #[test]
    fn a_shape_follows_from_the_residual_and_names_the_starter_that_serves_it() {
        assert_eq!(shape_of(&QWEN3_6_35B_A3B), Shape::Hybrid);
        assert_eq!(shape_of(&QWEN3_8_27B_DENSE), Shape::Hybrid);
        assert_eq!(shape_of(&QWEN3_8_FLASH_NEXT), Shape::Next);
        assert_eq!(shape_of(&QWEN4_35B_A3B), Shape::Next);
        assert_eq!(Shape::Hybrid.family(), "qwen3_6_35b_a3b");
        assert_eq!(Shape::Next.family(), "qwen3_8_flash_next");
        // Every model takes the starter of its shape.
        for spec in QWEN_VARIANTS {
            let shape = shape_of(spec);
            assert!(
                spec.name == shape.family()
                    || (spec.name == QWEN3_8_27B_DENSE.name && shape == Shape::Hybrid)
                    || (spec.name == QWEN4_35B_A3B.name && shape == Shape::Next),
                "{} has no starter of its shape",
                spec.name
            );
        }
    }

    #[test]
    fn a_model_type_names_one_model_and_an_unknown_one_names_none() {
        let seen = |types: &[&str]| types.iter().map(|t| t.to_string()).collect::<Vec<_>>();
        assert_eq!(
            by_model_type(&seen(&["qwen3_5_moe"])).map(|s| s.name),
            Some("qwen3_6_35b_a3b")
        );
        assert_eq!(
            by_model_type(&seen(&["qwen4_moe"])).map(|s| s.name),
            Some("qwen4_35b_a3b")
        );
        assert_eq!(by_model_type(&seen(&["qwen4_moe_vision"])), None);
        assert_eq!(by_model_type(&[]), None);
        assert_eq!(
            by_architecture("qwen35moe").map(|s| s.name),
            Some("qwen3_6_35b_a3b")
        );
        assert_eq!(
            by_architecture("qwen4exp").map(|s| s.name),
            Some("qwen3_8_flash_next")
        );
        assert_eq!(by_architecture("llama"), None);
    }

    #[test]
    fn a_directory_is_identified_by_its_config_then_by_its_largest_gguf() {
        let dir = tempfile::tempdir().expect("tempdir");
        let refused = identify(dir.path()).expect_err("an empty directory");
        let text = refused.describe();
        assert!(
            text.contains("family qwen") && text.contains("names no model"),
            "{text}"
        );
        assert!(
            text.contains("qwen4_moe") && text.contains("qwen4exp"),
            "{text}"
        );

        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )
        .expect("config");
        assert_eq!(identify(dir.path()).map(|s| s.name), Ok("qwen4_35b_a3b"));

        let other = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            other.path().join("config.json"),
            r#"{"model_type":"llama"}"#,
        )
        .expect("config");
        assert!(
            identify(other.path()).is_err(),
            "another model's type names nothing"
        );

        let tiny = |architecture: &str| {
            crate::tokenizer::gguf::tests::tiny_gguf(architecture, "qwen35", "tiny")
        };
        let gguf = |architecture: &str| {
            let dir = tempfile::tempdir().expect("tempdir");
            std::fs::write(dir.path().join("model.gguf"), tiny(architecture)).expect("gguf");
            dir
        };
        assert_eq!(
            identify(gguf("qwen4exp").path()).map(|s| s.name),
            Ok("qwen3_8_flash_next"),
            "a qwen4exp file names the next shape; its metadata gives the dimensions"
        );
        assert_eq!(
            identify(gguf("qwen35moe").path()).map(|s| s.name),
            Ok("qwen3_6_35b_a3b")
        );
        let text = identify(gguf("llama").path())
            .expect_err("a foreign architecture")
            .describe();
        assert!(text.contains(r#"GGUF architectures ["llama"]"#), "{text}");
    }
}
