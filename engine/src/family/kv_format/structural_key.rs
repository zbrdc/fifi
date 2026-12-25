//! The normalized structural facts a KV numerical qualification receipt is scoped to.
//!
//! A key derives from the existing authoritative descriptors — [`FamilySpec`]
//! and [`LoopShape`] — plus the checkpoint's own `general.architecture`. A key is never a
//! second model descriptor and never a family-name dispatch table. A key answers one
//! question: may this receipt be compared against this loaded model at all?
//!
//! Structural equality is **not** numerical qualification equivalence. A key carries no quality
//! claim. [`super::policy::KvQualificationScope`] owns the numerical evidence, and the existing
//! compatibility contracts keep owning weight quantization, the context envelope, attention
//! topology and cached-state identity. An equal key is a precondition for reusing a receipt, never
//! a sufficient proof of qualification.

use std::borrow::Cow;

use crate::EngError;
use crate::family::spec::FamilySpec;
use crate::family::step::loop_shape::LoopShape;

/// The meaning of a key's fields. Persisted qualification evidence carries it, and a key of
/// another schema is refused rather than reinterpreted.
pub(crate) const KV_STRUCTURAL_KEY_SCHEMA: u32 = 1;

fn malformed(what: &str) -> EngError {
    EngError::Checkpoint(format!("kv qualification: {what}"))
}

/// The feed-forward topology a receipt was taken on. A key states it, so an architecture and an
/// attention geometry alone never qualify a model whose feed-forward the receipt does not cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvFeedForward {
    /// Dense layers of one intermediate width.
    Dense { intermediate: u32 },
    /// A routed feed-forward as a [`LoopShape`] plus the model's expert counts can express it. It
    /// states less than the [`FamilySpec`] form, so the two never compare equal: a receipt taken
    /// on one descriptor's statement never transfers to the other.
    RoutedLoop {
        experts: u32,
        top_k: u32,
        expert_width: u32,
    },
}

/// The structural identity a KV numerical qualification receipt is scoped to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct KvStructuralKey {
    pub(crate) schema: u32,
    /// The checkpoint's authoritative GGUF `general.architecture`.
    pub(crate) architecture: Cow<'static, str>,
    pub(crate) heads_q: u32,
    pub(crate) heads_kv: u32,
    pub(crate) head_dim: u32,
    pub(crate) feed_forward: KvFeedForward,
}

fn architecture_of(architecture: &str) -> Result<Cow<'static, str>, EngError> {
    let trimmed = architecture.trim();
    if trimmed.is_empty() {
        return Err(malformed(
            "the checkpoint declares no general.architecture, so no receipt may be compared to it",
        ));
    }
    Ok(Cow::Owned(trimmed.to_owned()))
}

fn nonzero(what: &str, value: u32) -> Result<u32, EngError> {
    if value == 0 {
        return Err(malformed(&format!("{what} is zero")));
    }
    Ok(value)
}

impl KvStructuralKey {
    /// The key of a model described by a [`FamilySpec`], under the checkpoint's own architecture.
    ///
    /// This function resolves the full-attention geometry through [`FamilySpec::full_head_dim`]
    /// and [`FamilySpec::full_heads_kv`], the single resolver of the zero-selects-the-base rule.
    /// Thus a spec that inherits and a spec that states the same values explicitly normalize to one
    /// key. A zero that survives the resolver is malformed, not an absent geometry.
    pub(crate) fn from_family_spec(
        spec: &FamilySpec,
        architecture: &str,
    ) -> Result<Self, EngError> {
        let architecture = architecture_of(architecture)?;
        let heads_q = nonzero("the query head count", spec.heads_q)?;
        let heads_kv = nonzero("the key/value head count", spec.heads_kv)?;
        let head_dim = nonzero("the head dimension", spec.head_dim)?;
        // The canonical statement states one attention geometry. A spec whose full-attention
        // layers are that geometry normalizes to it; a spec with a distinct full-attention
        // geometry is not expressible here, so resolution defers rather than inventing.
        if spec.full_head_dim() != spec.head_dim || spec.full_heads_kv() != spec.heads_kv {
            return Err(malformed(
                "the spec declares a full-attention geometry distinct from its attention geometry",
            ));
        }
        let feed_forward = match spec.feed_forward.as_ref() {
            Some(dense) => {
                if spec.experts != 0
                    || spec.top_k != 0
                    || spec.moe_inter != 0
                    || spec.shared_inter != 0
                    || spec.leading_dense != 0
                    || spec.leading_dense_inter != 0
                {
                    return Err(malformed(
                        "a dense feed-forward spec declares routed-expert dimensions",
                    ));
                }
                KvFeedForward::Dense {
                    intermediate: nonzero("the dense intermediate width", dense.intermediate)?,
                }
            }
            None => {
                if spec.experts == 0 {
                    return Err(malformed(
                        "the spec is neither dense nor routed, so its feed-forward topology is unknown",
                    ));
                }
                // The canonical statement carries one expert width. A spec whose shared expert
                // is as wide as its experts, behind no leading dense prefix, states the same
                // execution semantics as a loop shape; anything else is not expressible here, so
                // resolution defers rather than inventing a statement for it.
                if spec.shared_inter != spec.moe_inter || spec.leading_dense != 0 {
                    return Err(malformed(
                        "the spec's routed topology is not one the canonical statement expresses",
                    ));
                }
                KvFeedForward::RoutedLoop {
                    experts: nonzero("the expert count", spec.experts)?,
                    top_k: nonzero("the experts a row keeps", spec.top_k)?,
                    expert_width: nonzero("the expert width", spec.moe_inter)?,
                }
            }
        };
        Ok(Self {
            schema: KV_STRUCTURAL_KEY_SCHEMA,
            architecture,
            heads_q,
            heads_kv,
            head_dim,
            feed_forward,
        })
    }

    /// The key of a model described by a [`LoopShape`], under the checkpoint's own architecture.
    ///
    /// A loop shape states one attention geometry and one dense feed-forward width. The shape has
    /// no separate full-attention geometry to inherit or declare: `full_attention` is `None` rather
    /// than a copy of the base values. No routed-expert field is invented for the shape.
    pub(crate) fn from_loop_shape(
        shape: &LoopShape,
        architecture: &str,
        experts: Option<(usize, usize)>,
    ) -> Result<Self, EngError> {
        let architecture = architecture_of(architecture)?;
        let width = |what: &str, value: usize| {
            u32::try_from(value)
                .map_err(|_| malformed(&format!("{what} does not fit a u32")))
                .and_then(|value| nonzero(what, value))
        };
        Ok(Self {
            schema: KV_STRUCTURAL_KEY_SCHEMA,
            architecture,
            heads_q: width("the query head count", shape.heads_q)?,
            heads_kv: width("the key/value head count", shape.heads_kv)?,
            head_dim: width("the head dimension", shape.head_dim)?,
            feed_forward: match experts {
                // A loop shape's `feed_forward` is the expert width of a routed model, not a
                // dense width, so the expert counts decide which topology this is.
                Some((count, used)) => KvFeedForward::RoutedLoop {
                    experts: width("the expert count", count)?,
                    top_k: width("the experts a row keeps", used)?,
                    expert_width: width("the expert width", shape.feed_forward)?,
                },
                None => KvFeedForward::Dense {
                    intermediate: width("the dense feed-forward width", shape.feed_forward)?,
                },
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::spec::{DenseMlp, QWEN3_6_35B_A3B, QWEN4_35B_A3B};

    fn loop_shape() -> LoopShape {
        LoopShape {
            hidden: 4096,
            feed_forward: 8192,
            heads_q: 16,
            heads_kv: 4,
            head_dim: 256,
            delta_key_heads: 16,
            delta_key_dim: 128,
            delta_value_heads: 32,
            delta_value_dim: 128,
            conv_kernel: 4,
            vocab: 248_320,
            context: 262_144,
            eps: 1e-6,
        }
    }

    #[test]
    fn an_inherited_and_an_explicit_full_geometry_normalize_to_one_key() {
        let inherited = KvStructuralKey::from_family_spec(&QWEN3_6_35B_A3B, "qwen35moe").unwrap();
        let explicit_spec = FamilySpec {
            global_head_dim: QWEN3_6_35B_A3B.head_dim,
            global_heads_kv: QWEN3_6_35B_A3B.heads_kv,
            ..QWEN3_6_35B_A3B
        };
        let explicit = KvStructuralKey::from_family_spec(&explicit_spec, "qwen35moe").unwrap();
        assert_eq!(inherited, explicit);
    }

    #[test]
    fn metadata_outside_the_key_does_not_change_it() {
        let base = KvStructuralKey::from_family_spec(&QWEN3_6_35B_A3B, "qwen35moe").unwrap();
        let other = FamilySpec {
            vocab: QWEN3_6_35B_A3B.vocab + 1,
            rope_theta: 1.0,
            rms_norm_eps: 1e-5,
            quant_bits: 8,
            quant_group: 32,
            mtp: true,
            ..QWEN3_6_35B_A3B
        };
        assert_eq!(
            base,
            KvStructuralKey::from_family_spec(&other, "qwen35moe").unwrap()
        );
    }

    #[test]
    fn two_architectures_of_one_geometry_and_topology_stay_distinct() {
        let qwen36 = KvStructuralKey::from_family_spec(&QWEN3_6_35B_A3B, "qwen35moe").unwrap();
        let qwen4 = KvStructuralKey::from_family_spec(&QWEN4_35B_A3B, "qwen4_moe").unwrap();
        assert_eq!(qwen36.heads_q, qwen4.heads_q);
        assert_eq!(qwen36.heads_kv, qwen4.heads_kv);
        assert_eq!(qwen36.head_dim, qwen4.head_dim);
        assert_eq!(qwen36.feed_forward, qwen4.feed_forward);
        assert_ne!(qwen36, qwen4);
    }

    #[test]
    fn a_loop_shape_states_one_attention_geometry_and_its_feed_forward() {
        let key = KvStructuralKey::from_loop_shape(&loop_shape(), "sensenova_loop", None).unwrap();
        assert_eq!(
            key.feed_forward,
            KvFeedForward::Dense { intermediate: 8192 }
        );
    }

    #[test]
    fn a_routed_loop_shape_is_not_a_dense_one() {
        let routed =
            KvStructuralKey::from_loop_shape(&loop_shape(), "qwen35moe", Some((256, 8))).unwrap();
        let dense = KvStructuralKey::from_loop_shape(&loop_shape(), "qwen35moe", None).unwrap();
        assert_ne!(routed, dense);
        assert_eq!(
            routed.feed_forward,
            KvFeedForward::RoutedLoop {
                experts: 256,
                top_k: 8,
                expert_width: 8192
            }
        );
    }

    #[test]
    fn a_loop_shape_and_a_spec_of_different_widths_stay_distinct() {
        // Both constructors now speak the one canonical statement, so a difference in what they
        // describe is a difference in the key rather than a difference in form.
        let routed =
            KvStructuralKey::from_loop_shape(&loop_shape(), "qwen35moe", Some((256, 8))).unwrap();
        let spec = KvStructuralKey::from_family_spec(&QWEN3_6_35B_A3B, "qwen35moe").unwrap();
        assert_ne!(routed.feed_forward, spec.feed_forward);
        assert_ne!(routed, spec);
    }

    #[test]
    fn a_spec_whose_full_attention_differs_defers_instead_of_inventing_a_statement() {
        // The canonical statement carries one attention geometry. A spec that states a distinct
        // full-attention geometry is not expressible in it, so the constructor refuses and
        // resolution defers rather than keying the model as something it is not.
        let distinct = FamilySpec {
            global_head_dim: 128,
            ..QWEN3_6_35B_A3B
        };
        assert!(KvStructuralKey::from_family_spec(&distinct, "qwen35moe").is_err());
    }

    #[test]
    fn a_spec_whose_routed_topology_is_not_expressible_defers() {
        let wider_shared = FamilySpec {
            shared_inter: QWEN3_6_35B_A3B.moe_inter + 1,
            ..QWEN3_6_35B_A3B
        };
        assert!(KvStructuralKey::from_family_spec(&wider_shared, "qwen35moe").is_err());
        let prefixed = FamilySpec {
            leading_dense: 1,
            ..QWEN3_6_35B_A3B
        };
        assert!(KvStructuralKey::from_family_spec(&prefixed, "qwen35moe").is_err());
    }

    #[test]
    fn malformed_metadata_never_normalizes_into_a_key() {
        let empty = KvStructuralKey::from_family_spec(&QWEN3_6_35B_A3B, "  ");
        assert!(empty.is_err());
        let zero_dim = FamilySpec {
            head_dim: 0,
            ..QWEN3_6_35B_A3B
        };
        assert!(KvStructuralKey::from_family_spec(&zero_dim, "qwen35moe").is_err());
        let zero_kv = FamilySpec {
            heads_kv: 0,
            ..QWEN3_6_35B_A3B
        };
        assert!(KvStructuralKey::from_family_spec(&zero_kv, "qwen35moe").is_err());
        let dense_with_experts = FamilySpec {
            feed_forward: Some(DenseMlp {
                intermediate: 1024,
                context_limit: 0,
            }),
            ..QWEN3_6_35B_A3B
        };
        assert!(KvStructuralKey::from_family_spec(&dense_with_experts, "qwen35moe").is_err());
        let neither = FamilySpec {
            experts: 0,
            ..QWEN3_6_35B_A3B
        };
        assert!(KvStructuralKey::from_family_spec(&neither, "qwen35moe").is_err());
        let zero_width = LoopShape {
            feed_forward: 0,
            ..loop_shape()
        };
        assert!(KvStructuralKey::from_loop_shape(&zero_width, "sensenova_loop", None).is_err());
        assert!(KvStructuralKey::from_loop_shape(&loop_shape(), "", None).is_err());
    }
}
