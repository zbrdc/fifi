//! Checked byte-extent and file-slice arithmetic for Metal safetensors projection and decode.
//!
//! Shared between [`super::inkling_metal`] and [`super::inkling_metal_decode`] on Apple Silicon
//! Metal builds and compiled/tested across all host targets so truncated shards or overflowing
//! dimensions return structured [`EngError::BadRequest`] errors instead of slicing or arithmetic
//! panics.

use std::ops::Range;

use crate::EngError;

/// Computes `rows * cols * 2` (bytes of a BF16 matrix) with overflow checking.
pub(super) fn checked_bf16_byte_len(
    rows: usize,
    cols: usize,
    context: &str,
) -> Result<usize, EngError> {
    rows.checked_mul(cols)
        .and_then(|elems| elems.checked_mul(2))
        .ok_or_else(|| EngError::BadRequest(format!("{context} overflows")))
}

/// Returns `&file_bytes[abs..abs + len]` after checked addition and length validation.
pub(super) fn checked_file_slice<'a>(
    file_bytes: &'a [u8],
    abs: usize,
    len: usize,
    context: &str,
) -> Result<&'a [u8], EngError> {
    let end = abs
        .checked_add(len)
        .ok_or_else(|| EngError::BadRequest(format!("{context} offset overflows")))?;
    file_bytes.get(abs..end).ok_or_else(|| {
        EngError::BadRequest(format!(
            "{context} escapes mapped file ({end} > {})",
            file_bytes.len()
        ))
    })
}

/// Computes the 4-byte-aligned Metal range `(base, off, span)` for `[abs..abs + len)` without
/// integer overflow.
pub(super) fn checked_aligned_span(
    abs: usize,
    len: usize,
    context: &str,
) -> Result<(usize, usize, usize), EngError> {
    let base = abs & !3usize;
    let off = abs & 3usize;
    let span = off
        .checked_add(len)
        .and_then(|bytes| bytes.checked_next_multiple_of(4))
        .ok_or_else(|| EngError::BadRequest(format!("{context} aligned span overflows")))?;
    base.checked_add(span)
        .ok_or_else(|| EngError::BadRequest(format!("{context} aligned end overflows")))?;
    Ok((base, off, span))
}

/// Computes the 4-byte-aligned span `(base, off, span)` for `count * stride` bytes starting at `abs`.
pub(super) fn checked_strided_aligned_span(
    abs: usize,
    count: usize,
    stride: usize,
    context: &str,
) -> Result<(usize, usize, usize), EngError> {
    let total = count
        .checked_mul(stride)
        .ok_or_else(|| EngError::BadRequest(format!("{context} byte extent overflows")))?;
    checked_aligned_span(abs, total, context)
}

/// Validates byte subrange `[element * elem_len .. +elem_len)` within `tensor_range` and
/// `file_len`, returning the absolute offset in `file_bytes`.
pub(super) fn checked_tensor_subrange(
    tensor_range: &Range<usize>,
    element: usize,
    elem_len: usize,
    file_len: usize,
    name: &str,
) -> Result<usize, EngError> {
    let rel_off = element
        .checked_mul(elem_len)
        .ok_or_else(|| EngError::BadRequest(format!("{name}[{element}] offset overflows")))?;
    let rel_end = rel_off
        .checked_add(elem_len)
        .ok_or_else(|| EngError::BadRequest(format!("{name}[{element}] extent overflows")))?;
    if rel_end > tensor_range.len() {
        return Err(EngError::BadRequest(format!(
            "{name}[{element}] escapes tensor bounds ({rel_end} > {})",
            tensor_range.len()
        )));
    }
    let abs_start = tensor_range
        .start
        .checked_add(rel_off)
        .ok_or_else(|| EngError::BadRequest(format!("{name}[{element}] offset overflows")))?;
    let abs_end = abs_start
        .checked_add(elem_len)
        .ok_or_else(|| EngError::BadRequest(format!("{name}[{element}] end overflows")))?;
    if abs_end > file_len {
        return Err(EngError::BadRequest(format!(
            "{name}[{element}] escapes mapped file ({abs_end} > {file_len})"
        )));
    }
    Ok(abs_start)
}

/// Parameters for validating a 3D packed MoE code and scale stack against safetensors bounds.
pub(super) struct MoeExtentCheck<'a> {
    pub(super) n_experts: usize,
    pub(super) code_len: usize,
    pub(super) scale_len: usize,
    pub(super) codes: &'a Range<usize>,
    pub(super) scales: &'a Range<usize>,
    pub(super) file_len: usize,
    pub(super) name: &'a str,
}

/// Validates packed 3D MoE code and scale stack byte extents against shard metadata ranges and
/// `file_len`, returning `(codes_abs, code_bytes_total, scales_abs, scale_bytes_total)`.
pub(super) fn checked_moe_stack_extents(
    spec: MoeExtentCheck<'_>,
) -> Result<(usize, usize, usize, usize), EngError> {
    let code_bytes_total = spec
        .n_experts
        .checked_mul(spec.code_len)
        .ok_or_else(|| EngError::BadRequest(format!("{} MoE codes extent overflows", spec.name)))?;
    let scale_bytes_total = spec
        .n_experts
        .checked_mul(spec.scale_len)
        .ok_or_else(|| EngError::BadRequest(format!("{}_scale MoE extent overflows", spec.name)))?;
    let codes_abs =
        checked_tensor_subrange(spec.codes, 0, code_bytes_total, spec.file_len, spec.name)?;
    let scales_abs = checked_tensor_subrange(
        spec.scales,
        0,
        scale_bytes_total,
        spec.file_len,
        &format!("{}_scale", spec.name),
    )?;
    // Verify aligned Metal copy/range spans also stay representable without usize overflow.
    checked_aligned_span(codes_abs, code_bytes_total, spec.name)?;
    checked_aligned_span(
        scales_abs,
        scale_bytes_total,
        &format!("{}_scale", spec.name),
    )?;
    Ok((codes_abs, code_bytes_total, scales_abs, scale_bytes_total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_byte_len_rejects_overflow_and_accepts_valid_shapes() {
        assert_eq!(checked_bf16_byte_len(128, 256, "head").unwrap(), 65_536);
        let err = checked_bf16_byte_len(usize::MAX / 2 + 1, 2, "head").unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)));
        let err2 = checked_bf16_byte_len(usize::MAX, 2, "head").unwrap_err();
        assert!(matches!(err2, EngError::BadRequest(_)));
    }

    #[test]
    fn moe_stack_extents_reject_overflow_short_tensor_range_and_truncated_file() {
        let codes_ok = 64..576; // 512 B (e.g. 4 experts * 128 B)
        let scales_ok = 576..704; // 128 B (4 experts * 32 B)
        let got = checked_moe_stack_extents(MoeExtentCheck {
            n_experts: 4,
            code_len: 128,
            scale_len: 32,
            codes: &codes_ok,
            scales: &scales_ok,
            file_len: 1024,
            name: "w13",
        })
        .expect("valid MoE stack fits shard and file");
        assert_eq!(got, (64, 512, 576, 128));

        // 1. Overflow in `n_experts * code_len` (before our fix: unchecked `*` wrapped silently).
        let err_mul = checked_moe_stack_extents(MoeExtentCheck {
            n_experts: usize::MAX / 64 + 1,
            code_len: 128,
            scale_len: 32,
            codes: &codes_ok,
            scales: &scales_ok,
            file_len: 1024,
            name: "w13",
        })
        .unwrap_err();
        assert!(matches!(err_mul, EngError::BadRequest(_)));

        // 2. Tensor range shorter than `n_experts * code_len`.
        let err_range = checked_moe_stack_extents(MoeExtentCheck {
            n_experts: 8,
            code_len: 128,
            scale_len: 32,
            codes: &codes_ok,
            scales: &scales_ok,
            file_len: 4096,
            name: "w13",
        })
        .unwrap_err();
        assert!(matches!(err_range, EngError::BadRequest(_)));

        // 3. Truncated mapped file where header declares range past EOF (`abs + len > file_len`).
        let err_eof = checked_moe_stack_extents(MoeExtentCheck {
            n_experts: 4,
            code_len: 128,
            scale_len: 32,
            codes: &codes_ok,
            scales: &scales_ok,
            file_len: 700,
            name: "w13",
        })
        .unwrap_err();
        assert!(matches!(err_eof, EngError::BadRequest(_)));
    }

    #[test]
    fn file_slice_and_aligned_span_reject_truncation_and_wraparound() {
        let backing = vec![0xAAu8; 32];
        assert_eq!(
            checked_file_slice(&backing, 8, 16, "moe").unwrap().len(),
            16
        );

        let trunc = checked_file_slice(&backing, 20, 16, "moe").unwrap_err();
        assert!(matches!(trunc, EngError::BadRequest(_)));

        let wrap = checked_file_slice(&backing, usize::MAX - 4, 16, "moe").unwrap_err();
        assert!(matches!(wrap, EngError::BadRequest(_)));

        assert_eq!(checked_aligned_span(5, 10, "moe").unwrap(), (4, 1, 12));
        let span_ovf = checked_aligned_span(7, usize::MAX - 2, "moe").unwrap_err();
        assert!(matches!(span_ovf, EngError::BadRequest(_)));
        let strided_ovf =
            checked_strided_aligned_span(0, usize::MAX / 4 + 1, 8, "moe").unwrap_err();
        assert!(matches!(strided_ovf, EngError::BadRequest(_)));
    }

    #[test]
    fn tensor_subrange_rejects_escaped_scalar_and_expert_elements() {
        let range = 100..116; // 4 x f32 scalars
        assert_eq!(
            checked_tensor_subrange(&range, 3, 4, 200, "amax").unwrap(),
            112
        );
        let err_oob = checked_tensor_subrange(&range, 4, 4, 200, "amax").unwrap_err();
        assert!(matches!(err_oob, EngError::BadRequest(_)));
        let err_eof = checked_tensor_subrange(&range, 3, 4, 114, "amax").unwrap_err();
        assert!(matches!(err_eof, EngError::BadRequest(_)));
    }
}
