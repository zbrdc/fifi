//! The tensor inventory a GGUF family checks a checkpoint against.
//!
//! A family's spec generates the inventory of expected tensors. This module owns the check.
//! Thus every family that uses the module rejects a file for the same reasons, in the same order,
//! with the same words.

use crate::{
    EngError,
    weights::{GgufHeader, GgufType},
};

/// One expected tensor: the name, the exact GGUF type, and the exact dims.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expected {
    pub name: String,
    pub ty: GgufType,
    pub dims: Vec<u64>,
}

/// A quantized role takes any type a kernel reads, so other quantizations and fine-tunes open. A
/// float role takes only its own type.
pub(crate) fn type_accepted(published: GgufType, found: GgufType) -> bool {
    if published.is_tiled_block_quant() {
        found.is_tiled_block_quant()
    } else {
        found == published
    }
}

/// Checks that `header` holds exactly the tensors of `inventory`, and nothing else.
///
/// `family` names the model in the one message that carries it, and `reject` builds
/// the family's error from a message.
pub(crate) fn check_tensors(
    header: &GgufHeader,
    family: &str,
    inventory: &[Expected],
    reject: impl Fn(String) -> EngError,
) -> Result<(), EngError> {
    check_tensors_with(
        header,
        family,
        inventory,
        |expected, found| type_accepted(expected.ty, found),
        reject,
    )
}

/// Checks `header` against `inventory` using `accept` to decide whether a tensor's stored type
/// is accepted for its expected role.
pub(crate) fn check_tensors_with(
    header: &GgufHeader,
    family: &str,
    inventory: &[Expected],
    accept: impl Fn(&Expected, GgufType) -> bool,
    reject: impl Fn(String) -> EngError,
) -> Result<(), EngError> {
    for tensor in header.tensors() {
        if !inventory
            .iter()
            .any(|expected| expected.name == tensor.name())
        {
            return Err(reject(format!(
                "tensor {} is not in the {family} inventory",
                tensor.name()
            )));
        }
    }
    for expected in inventory {
        let tensor = header
            .tensor(&expected.name)
            .ok_or_else(|| reject(format!("tensor {} is missing", expected.name)))?;
        let ty = tensor.ggml_type();
        if !accept(expected, ty) {
            return Err(reject(format!(
                "tensor {} has type {}, which no kernel route takes for this role (the published \
                 file has {}; a quantized role takes Q4_K, Q5_0, Q6_K or Q8_0)",
                expected.name,
                ty.name(),
                expected.ty.name()
            )));
        }
        if tensor.dims() != expected.dims.as_slice() {
            return Err(reject(format!(
                "tensor {} has dims {:?}, expected {:?}",
                expected.name,
                tensor.dims(),
                expected.dims
            )));
        }
    }
    Ok(())
}
