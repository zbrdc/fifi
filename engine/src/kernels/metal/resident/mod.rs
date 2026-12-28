//! Resident-decode operations: the kernels a decode step runs with its weights and state on
//! the device. Each op states its contract, refuses before any native call, and keeps its tests
//! beside it, the shape of the CUDA adapter's resident tree.
//!
//! Every op checks its ranges the same way, with [`require_range`] and [`overlaps`]. A range
//! belongs to the call's own context and holds the bytes the op reads or writes. The range starts
//! on the alignment the op's loads need. A result shares no byte with an input.

use crate::EngError;

use super::context::{DeviceRange, Shared};

pub(crate) mod ane_io;
pub(crate) mod attn_decode;
pub(crate) mod attn_full_rows;
pub(crate) mod attn_prep;
pub(crate) mod block_ops;
pub(crate) mod dense_gemm;
pub(crate) mod dense_gemv;
pub(crate) mod depth_attention;
pub(crate) mod derived_k2v1_attn;
pub(crate) mod fp_quant_matvec;
pub(crate) mod gdn_conv;
pub(crate) mod gdn_delta;
pub(crate) mod gdp_dsa;
pub(crate) mod gguf_matvec;
pub(crate) mod hyper;
pub(crate) mod matvec_expert;
pub(crate) mod mla;
pub(crate) mod moe_combine;
pub(crate) mod ple_block;
pub(crate) mod qsa_attn;
pub(crate) mod qsa_index;
pub(crate) mod qsa_select;
pub(crate) mod relative_attention;
pub(crate) mod relative_prep;
pub(crate) mod rms_norm;
pub(crate) mod router;
pub(crate) mod row_add;
pub(crate) mod short_conv;
pub(crate) mod softcap;
pub(crate) mod swiglu_rows;
pub(crate) mod tail_reduce;

/// The alignment Metal requires of a bound buffer range.
pub(super) const RANGE_ALIGN: usize = 4;

/// A range of a call: of this context, at least `need` bytes, at a multiple of `align` bytes
/// into its buffer.
pub(super) fn require_range(
    shared: &Shared,
    what: &str,
    range: &DeviceRange<'_>,
    need: usize,
    align: usize,
) -> Result<(), EngError> {
    let same = range.owner() == shared.id();
    let fits = range.bytes() >= need && range.offset().is_multiple_of(align);
    if !same || !fits {
        let whose = if same { "" } else { " of another adapter" };
        return Err(EngError::BadRequest(format!(
            "the call needs {need} bytes of {what} at a multiple of {align} in a buffer of its own Metal context; the range holds {} bytes at offset {}{whose}",
            range.bytes(),
            range.offset(),
        )));
    }
    Ok(())
}

/// Whether two ranges share an address.
pub(super) fn overlaps(a: &DeviceRange<'_>, b: &DeviceRange<'_>) -> bool {
    a.address() < b.address() + b.bytes() && b.address() < a.address() + a.bytes()
}

/// Multiplies `factors` with checked arithmetic for a Metal resident op named `what`.
pub(super) fn checked_byte_len(what: &str, factors: &[usize]) -> Result<usize, EngError> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or_else(|| EngError::BadRequest(format!("Metal {what} byte size overflows")))
}

/// Encodes little-endian `u32` parameter words into a fixed-size byte array.
pub(super) fn write_words<const B: usize>(words: &[u32]) -> [u8; B] {
    debug_assert_eq!(words.len() * 4, B);
    let mut out = [0u8; B];
    for (slot, &w) in words.iter().enumerate() {
        out[slot * 4..slot * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}
