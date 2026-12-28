//! Portable F32 NemotronH block forwards, without cache or backend state.

mod attention;

pub use attention::attention_block_forward;
pub(crate) use attention::attention_block_step_with_projector;
pub mod mamba;
pub mod moe;

use crate::{
    EngError,
    tensor::{Dtype, Tensor},
};

fn norm_invalid(message: &str) -> EngError {
    EngError::BadRequest(format!("NemotronH norm: {message}"))
}

pub(super) fn f32_bytes<'a>(
    t: &'a Tensor,
    shape: &[u32],
    err: fn(&str) -> EngError,
    shape_msg: &str,
    host_msg: &str,
) -> Result<&'a [u8], EngError> {
    if t.dtype() != Dtype::F32 || t.shape() != shape {
        return Err(err(shape_msg));
    }
    t.host_bytes().ok_or_else(|| err(host_msg))
}

pub(super) fn check_finite<'a>(
    t: &Tensor,
    bytes: &'a [u8],
    err: fn(&str) -> EngError,
    msg: &str,
) -> Result<&'a [u8], EngError> {
    if !t.is_f32_finite() {
        return Err(err(msg));
    }
    Ok(bytes)
}

pub(super) fn read_f32_le(
    bytes: &[u8],
    err: fn(&str) -> EngError,
    msg: &str,
) -> Result<Vec<f32>, EngError> {
    let mut values = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*chunk);
        if !value.is_finite() {
            return Err(err(msg));
        }
        values.push(value);
    }
    Ok(values)
}

/// NemotronHRMSNorm.forward lines 585-590: F32 RMS, then weight*x, not (1+weight)*x.
pub(crate) fn rms_norm(hidden: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, EngError> {
    let &[tokens, width] = hidden.shape() else {
        return Err(norm_invalid("hidden must have shape [T, hidden_size]"));
    };
    if tokens == 0 || width == 0 || !eps.is_finite() || eps <= 0.0 {
        return Err(norm_invalid(
            "dimensions and epsilon must be positive and finite",
        ));
    }
    if hidden.dtype() != Dtype::F32 || weight.dtype() != Dtype::F32 || weight.shape() != [width] {
        return Err(norm_invalid(
            "expected F32 hidden and norm weight [hidden_size]",
        ));
    }
    let len = (tokens as usize)
        .checked_mul(width as usize)
        .filter(|n| {
            n.checked_mul(4)
                .is_some_and(|bytes| bytes <= isize::MAX as usize)
        })
        .ok_or_else(|| norm_invalid("tensor byte length exceeds host limits"))?;
    let input = hidden
        .host_bytes()
        .ok_or_else(|| norm_invalid("hidden is not host-backed"))?;
    let weights = weight
        .host_bytes()
        .ok_or_else(|| norm_invalid("weight is not host-backed"))?;
    let fin = "input tensors must contain finite values";
    let (input, weights) = (
        read_f32_le(input, norm_invalid, fin)?,
        read_f32_le(weights, norm_invalid, fin)?,
    );
    let mut normalized = Vec::with_capacity(len * 4);
    for row in input.chunks_exact(width as usize) {
        let mean = row.iter().map(|x| x * x).sum::<f32>() / width as f32;
        let variance = mean + eps;
        if !variance.is_finite() {
            return Err(norm_invalid("RMS variance is not finite"));
        }
        let inverse_rms = variance.sqrt().recip();
        normalized.extend(
            row.iter()
                .zip(&weights)
                .flat_map(|(x, w)| (w * (x * inverse_rms)).to_le_bytes()),
        );
    }
    Tensor::try_from_host(Dtype::F32, vec![tokens, width], normalized)
}
