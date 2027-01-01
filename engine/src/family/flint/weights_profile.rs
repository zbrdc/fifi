//! The Flint architecture's tensor inventory. The names and logical shapes come from the family
//! recipe. The stored shapes and the affine bit widths come from the shard headers of the pack.

use std::collections::BTreeMap;

use crate::{EngError, tensor::Dtype};

use super::super::config::{AFFINE_GROUP, affine_bits_supported};

/// What the architecture requires of one tensor name.
enum Role {
    /// An unpacked BF16 tensor of this shape.
    Plain(Vec<u32>),
    /// The payload of an affine-quantized stem of this logical shape. The stem's `scales` and
    /// `biases` are BF16 tensors of the same shape with the last extent divided by
    /// [`AFFINE_GROUP`](super::super::config::AFFINE_GROUP).
    Packed(Vec<u32>),
}

#[derive(Default)]
pub(super) struct Profile {
    pub(super) tensors: BTreeMap<String, (Dtype, Vec<u32>)>,
    pub(super) packed: BTreeMap<String, (Vec<u32>, u8)>,
}

impl Profile {
    /// Builds the profile from the shard headers and checks it against the architecture.
    /// `header_tensors` is the number of tensors the headers hold and `stored` answers one
    /// name's `(dtype, shape)`. Every architecture tensor must be present and consistent, and
    /// the pack must hold no other tensor.
    pub(super) fn derive(
        header_tensors: usize,
        stored: impl Fn(&str) -> Option<(Dtype, Vec<u32>)>,
    ) -> Result<Self, EngError> {
        let mut profile = Self::default();
        for (name, role) in Self::architecture() {
            let get = |tensor: &str| {
                stored(tensor).ok_or_else(|| {
                    super::invalid(&format!(
                        "tensor {tensor} is missing or has an incorrect shape/dtype"
                    ))
                })
            };
            match role {
                Role::Plain(shape) => {
                    let (dtype, found) = get(&name)?;
                    if dtype != Dtype::Bf16 || found != shape {
                        return Err(missing(&name));
                    }
                    profile.tensors.insert(name, (dtype, found));
                }
                Role::Packed(logical) => {
                    let stem = name
                        .strip_suffix(".weight")
                        .expect("a packed entry names the payload")
                        .to_owned();
                    let scales = format!("{stem}.scales");
                    let biases = format!("{stem}.biases");
                    let payload = get(&name)?;
                    let scale_entry = get(&scales)?;
                    let bias_entry = get(&biases)?;
                    let bits = packed_bits(&payload, &scale_entry, &bias_entry, &logical)?;
                    profile.tensors.insert(name, payload);
                    profile.tensors.insert(scales, scale_entry);
                    profile.tensors.insert(biases, bias_entry);
                    profile.packed.insert(stem, (logical, bits));
                }
            }
        }
        if header_tensors != profile.tensors.len() {
            return Err(super::invalid(
                "tensor inventory differs from the Flint architecture",
            ));
        }
        Ok(profile)
    }

    /// The architecture: every tensor name with its role.
    fn architecture() -> BTreeMap<String, Role> {
        let mut arch = BTreeMap::new();
        arch.insert(
            format!("{}.weight", super::EMBEDDING),
            Role::Packed(vec![150144, 2048]),
        );
        arch.insert("lm_head.weight".into(), Role::Packed(vec![150144, 2048]));
        arch.insert("model.norm.weight".into(), Role::Plain(vec![2048]));
        for layer in 0..super::super::config::LAYERS {
            let prefix = format!("model.layers.{layer}");
            for name in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                arch.insert(format!("{prefix}.{name}"), Role::Plain(vec![2048]));
            }
            for name in ["q_norm.weight", "k_norm.weight"] {
                arch.insert(format!("{prefix}.self_attn.{name}"), Role::Plain(vec![128]));
            }
            arch.insert(
                format!("{prefix}.self_attn.softmax_offset"),
                Role::Plain(vec![32]),
            );
            for (name, shape) in [
                ("q_proj", [4096, 2048]),
                ("k_proj", [512, 2048]),
                ("v_proj", [512, 2048]),
                ("o_proj", [2048, 4096]),
            ] {
                arch.insert(
                    format!("{prefix}.self_attn.{name}.weight"),
                    Role::Packed(shape.to_vec()),
                );
            }
            if layer < 2 {
                ffn(&mut arch, &format!("{prefix}.mlp"), 6144, false);
            } else {
                arch.insert(
                    format!("{prefix}.mlp.gate.weight"),
                    Role::Plain(vec![256, 2048]),
                );
                ffn(
                    &mut arch,
                    &format!("{prefix}.mlp.shared_expert"),
                    1024,
                    false,
                );
                ffn(&mut arch, &format!("{prefix}.mlp.switch_mlp"), 512, true);
            }
        }
        arch
    }

    /// The header entries of a pack of the architecture at one affine bit width. The embedding
    /// stays INT8, as the embedding reader requires.
    #[cfg(test)]
    pub(super) fn header_entries(bits: u8) -> BTreeMap<String, (Dtype, Vec<u32>)> {
        let mut entries = BTreeMap::new();
        for (name, role) in Self::architecture() {
            match role {
                Role::Plain(shape) => {
                    entries.insert(name, (Dtype::Bf16, shape));
                }
                Role::Packed(logical) => {
                    let stem = name
                        .strip_suffix(".weight")
                        .expect("a packed entry names the payload")
                        .to_owned();
                    let bits = if stem == super::EMBEDDING { 8 } else { bits };
                    let last = logical.len() - 1;
                    let mut payload = logical.clone();
                    payload[last] = logical[last] / 8 * u32::from(bits);
                    let mut groups = logical.clone();
                    groups[last] /= AFFINE_GROUP;
                    entries.insert(name, (Dtype::U8, payload));
                    entries.insert(format!("{stem}.scales"), (Dtype::Bf16, groups.clone()));
                    entries.insert(format!("{stem}.biases"), (Dtype::Bf16, groups));
                }
            }
        }
        entries
    }
}

fn ffn(arch: &mut BTreeMap<String, Role>, stem: &str, intermediate: u32, stacked: bool) {
    for (name, rows, width) in [
        ("gate_proj", intermediate, 2048),
        ("up_proj", intermediate, 2048),
        ("down_proj", 2048, intermediate),
    ] {
        let shape = if stacked {
            vec![256, rows, width]
        } else {
            vec![rows, width]
        };
        arch.insert(format!("{stem}.{name}.weight"), Role::Packed(shape));
    }
}

/// The affine bit width of one packed stem, checked against the logical shape and the group size.
fn packed_bits(
    payload: &(Dtype, Vec<u32>),
    scales: &(Dtype, Vec<u32>),
    biases: &(Dtype, Vec<u32>),
    logical: &[u32],
) -> Result<u8, EngError> {
    let bad = |message: &str| super::invalid(&format!("packed tensor: {message}"));
    let last = logical.len() - 1;
    let leading = &logical[..last];
    let groups = logical[last] / AFFINE_GROUP;
    if payload.0 != Dtype::U8 || payload.1.len() != logical.len() || &payload.1[..last] != leading {
        return Err(bad(
            "the payload must be a U8 tensor of the logical rank and leading extents",
        ));
    }
    for (label, (dtype, shape)) in [("scales", scales), ("biases", biases)] {
        if *dtype != Dtype::Bf16
            || shape.len() != logical.len()
            || &shape[..last] != leading
            || !logical[last].is_multiple_of(AFFINE_GROUP)
            || shape[last] != groups
        {
            return Err(bad(&format!(
                "{label} must be a BF16 tensor of the group shape"
            )));
        }
    }
    let payload_bits = u64::from(payload.1[last]) * 8;
    let width = u64::from(logical[last]);
    if payload_bits == 0 || payload_bits % width != 0 {
        return Err(bad(
            "the payload extent is not a whole number of bits per weight",
        ));
    }
    // The payload is read as little-endian U32 words.
    if !payload.1[last].is_multiple_of(4) {
        return Err(bad("the payload extent is not whole U32 words"));
    }
    u8::try_from(payload_bits / width)
        .ok()
        .filter(|bits| affine_bits_supported(u64::from(*bits)))
        .ok_or_else(|| bad("the affine bit width must be 2 to 6 or 8"))
}

fn missing(name: &str) -> EngError {
    super::invalid(&format!(
        "tensor {name} is missing or has an incorrect shape/dtype"
    ))
}
