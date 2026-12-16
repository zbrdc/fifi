//! Host tensor widening and little-endian byte encoding helpers shared across loaders and feeds.

use half::{bf16, f16};

use crate::{
    EngError,
    tensor::{Dtype, Tensor},
};

/// Widens a finite F16, BF16, or F32 host tensor with `values` total elements into F32.
#[allow(
    dead_code,
    reason = "used by host checkpoint feeds under native-cuda and unit tests"
)]
pub(in crate::family) fn widen_f32(
    tensor: &Tensor,
    values: usize,
    what: &str,
) -> Result<Vec<f32>, EngError> {
    let elements = tensor.shape().iter().try_fold(1usize, |count, &dim| {
        count.checked_mul(usize::try_from(dim).ok()?)
    });
    if elements != Some(values) {
        return Err(EngError::Checkpoint(format!(
            "tensor {what}: shape {:?}, expected {values} values",
            tensor.shape()
        )));
    }
    let bytes = tensor
        .host_bytes()
        .ok_or_else(|| EngError::Checkpoint(format!("tensor {what} requires host storage")))?;
    let widened: Vec<f32> = match tensor.dtype() {
        Dtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| f16::from_bits(u16::from_le_bytes(*w)).to_f32())
            .collect(),
        Dtype::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| bf16::from_bits(u16::from_le_bytes(*w)).to_f32())
            .collect(),
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect(),
        other => {
            return Err(EngError::Checkpoint(format!(
                "tensor {what}: dtype {other:?} is not F16, BF16 or F32"
            )));
        }
    };
    if widened.len() != values || widened.iter().any(|value| !value.is_finite()) {
        return Err(EngError::Checkpoint(format!(
            "tensor {what} has a bad length or a nonfinite value"
        )));
    }
    Ok(widened)
}

/// Little-endian bytes of F32 values, the form device copies read.
pub(in crate::family) fn f32_le_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_keeps_each_stored_value_and_refuses_bad_input() {
        let half = Tensor::try_from_host(
            Dtype::F16,
            vec![2, 2],
            [0x3c00u16, 0xc000, 0x0000, 0x3800]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        )
        .unwrap();
        assert_eq!(
            widen_f32(&half, 4, "t").unwrap(),
            [1.0, -2.0, 0.0, 0.5],
            "F16"
        );
        let brain = Tensor::try_from_host(
            Dtype::Bf16,
            vec![2],
            [0x3f80u16, 0xbf80]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        )
        .unwrap();
        assert_eq!(widen_f32(&brain, 2, "t").unwrap(), [1.0, -1.0], "BF16");
        assert!(widen_f32(&brain, 3, "t").is_err());
        let bad =
            Tensor::try_from_host(Dtype::F16, vec![1], 0x7c00u16.to_le_bytes().to_vec()).unwrap();
        assert!(widen_f32(&bad, 1, "t").is_err());
        let integer = Tensor::try_from_host(Dtype::I16, vec![1], vec![0; 2]).unwrap();
        assert!(widen_f32(&integer, 1, "t").is_err());
        assert_eq!(
            f32_le_bytes(&[1.0, -2.0]),
            [0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0]
        );
    }
}
