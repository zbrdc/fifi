//! Shared CUDA raw-tensor staging and tri-state selection helpers for gated, sparse-attention,
//! and n-gram PLE checkpoints loaded onto [`super::loop_step::step::LoopStep`].
//!
//! `BorrowedLoader::upload` uploads `Q8_0` matrices as `CudaWeight::Native`, widens small 1D
//! `F16`/`BF16` vectors to `F32`, and rejects 2D `BF16`. Gated hyper-connection and PLE kernels
//! expect raw `Q8_0`/`F16`/`BF16` buffers (with GGUF `1 + w` norms shifted to `w`). Staging those
//! explicit override tensors separately leaves `BorrowedLoader::upload` defaults untouched for
//! every existing family.

use std::collections::HashMap;

use half::{bf16, f16};

use crate::{
    EngError,
    weights::{GgufType, dequantize},
};

/// Transform applied to a raw override tensor from a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RawStageKind {
    /// Keep stored bytes unchanged (raw `Q8_0` hyper matrices or `F32` vectors).
    AsStored,
    /// Dequantize, subtract `1.0` from each value (GGUF `1 + w` to zero-centered `w`), and
    /// re-encode to the resolved plain-float target type with finite checks.
    GammaOnePlusWShift,
    /// Dequantize and encode as little-endian `F16` with finite checks.
    CastF16,
}

/// Output storage type for a staged raw override tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RawTargetDtype {
    AsStored,
    F16,
    Bf16,
    F32,
}

/// One tensor that stages through raw buffers instead of `BorrowedLoader::upload`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawStageEntry {
    pub(crate) name: String,
    pub(crate) kind: RawStageKind,
    pub(crate) target: RawTargetDtype,
}

fn alloc_encoded(name: &str, count: usize, elem_bytes: usize) -> Result<Vec<u8>, EngError> {
    let capacity = count.checked_mul(elem_bytes).ok_or_else(|| {
        EngError::MemoryPlan(format!("raw stage tensor {name}: encoded size overflows"))
    })?;
    let mut out = Vec::new();
    out.try_reserve_exact(capacity).map_err(|_| {
        EngError::MemoryPlan(format!(
            "raw stage tensor {name}: failed to reserve {capacity} bytes"
        ))
    })?;
    Ok(out)
}

fn encode_f16_le(name: &str, values: &[f32]) -> Result<Vec<u8>, EngError> {
    let mut out = alloc_encoded(name, values.len(), size_of::<u16>())?;
    for &v in values {
        let encoded = f16::from_f32(v);
        if !v.is_finite() || !encoded.is_finite() {
            return Err(EngError::Checkpoint(format!(
                "raw stage tensor {name}: value {v} cannot be represented as finite F16"
            )));
        }
        out.extend_from_slice(&encoded.to_bits().to_le_bytes());
    }
    Ok(out)
}

fn encode_bf16_le(name: &str, values: &[f32]) -> Result<Vec<u8>, EngError> {
    let mut out = alloc_encoded(name, values.len(), size_of::<u16>())?;
    for &v in values {
        let encoded = bf16::from_f32(v);
        if !v.is_finite() || !encoded.is_finite() {
            return Err(EngError::Checkpoint(format!(
                "raw stage tensor {name}: value {v} cannot be represented as finite BF16"
            )));
        }
        out.extend_from_slice(&encoded.to_bits().to_le_bytes());
    }
    Ok(out)
}

fn encode_f32_le(name: &str, values: &[f32]) -> Result<Vec<u8>, EngError> {
    let mut out = alloc_encoded(name, values.len(), size_of::<f32>())?;
    for &v in values {
        if !v.is_finite() {
            return Err(EngError::Checkpoint(format!(
                "raw stage tensor {name}: value {v} is not finite"
            )));
        }
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn resolve_float_target(
    name: &str,
    src_ty: GgufType,
    target: RawTargetDtype,
) -> Result<GgufType, EngError> {
    match target {
        RawTargetDtype::F16 => Ok(GgufType::F16),
        RawTargetDtype::Bf16 => Ok(GgufType::Bf16),
        RawTargetDtype::F32 => Ok(GgufType::F32),
        RawTargetDtype::AsStored => {
            if src_ty.is_plain_float() {
                Ok(src_ty)
            } else {
                Err(EngError::Checkpoint(format!(
                    "raw stage tensor {name}: cannot preserve {src_ty:?} after GammaOnePlusW shift"
                )))
            }
        }
    }
}

/// Converts one raw override tensor's bytes using `kind` and `target`.
///
/// Empty payloads and lengths misaligned to `src_ty.block_bytes()` fail closed. `GammaOnePlusWShift`
/// with an explicit plain-float target dequantizes `src_ty` first and checks finite values after
/// subtracting `1.0`. `CastF16` requires `RawTargetDtype::F16`.
pub(crate) fn encode_raw_stage_bytes(
    name: &str,
    src_ty: GgufType,
    src_bytes: &[u8],
    kind: RawStageKind,
    target: RawTargetDtype,
) -> Result<(GgufType, Vec<u8>), EngError> {
    if src_bytes.is_empty() {
        return Err(EngError::Checkpoint(format!(
            "raw stage tensor {name}: payload is empty"
        )));
    }
    let block_bytes = usize::try_from(src_ty.block_bytes()).map_err(|_| {
        EngError::Checkpoint(format!(
            "raw stage tensor {name}: block size for {src_ty:?} exceeds usize"
        ))
    })?;
    if block_bytes == 0 || !src_bytes.len().is_multiple_of(block_bytes) {
        return Err(EngError::Checkpoint(format!(
            "raw stage tensor {name}: byte length {} is not a multiple of {src_ty:?} block size {block_bytes}",
            src_bytes.len()
        )));
    }
    match kind {
        RawStageKind::AsStored => {
            if target != RawTargetDtype::AsStored {
                return Err(EngError::BadRequest(format!(
                    "raw stage tensor {name}: AsStored requires RawTargetDtype::AsStored"
                )));
            }
            Ok((src_ty, src_bytes.to_vec()))
        }
        RawStageKind::GammaOnePlusWShift => {
            let out_ty = resolve_float_target(name, src_ty, target)?;
            let shifted: Vec<f32> = dequantize(src_ty, src_bytes)?
                .into_iter()
                .map(|v| v - 1.0)
                .collect();
            let bytes = match out_ty {
                GgufType::F16 => encode_f16_le(name, &shifted)?,
                GgufType::Bf16 => encode_bf16_le(name, &shifted)?,
                GgufType::F32 => encode_f32_le(name, &shifted)?,
                _ => unreachable!("resolve_float_target only returns F16, Bf16, or F32"),
            };
            Ok((out_ty, bytes))
        }
        RawStageKind::CastF16 => {
            if target != RawTargetDtype::F16 {
                return Err(EngError::BadRequest(format!(
                    "raw stage tensor {name}: CastF16 requires RawTargetDtype::F16"
                )));
            }
            let vals = dequantize(src_ty, src_bytes)?;
            Ok((GgufType::F16, encode_f16_le(name, &vals)?))
        }
    }
}

/// Splits `all_names` into loader-managed names (excluding overrides) and deduplicated override
/// entries, preserving original order in both lists.
///
/// Repeated entries with identical `(kind, target)` collapse to one entry. Repeated entries with
/// conflicting `(kind, target)` fail closed with `BadRequest`.
pub(crate) fn partition_raw_overrides(
    all_names: &[String],
    overrides: &[RawStageEntry],
) -> Result<(Vec<String>, Vec<RawStageEntry>), EngError> {
    let mut seen: HashMap<&str, (RawStageKind, RawTargetDtype)> =
        HashMap::with_capacity(overrides.len());
    let mut deduped = Vec::with_capacity(overrides.len());
    for entry in overrides {
        match seen.get(entry.name.as_str()) {
            Some(&(kind, target)) if (kind, target) != (entry.kind, entry.target) => {
                return Err(EngError::BadRequest(format!(
                    "raw stage tensor {}: conflicting override specs ({kind:?}, {target:?}) vs ({:?}, {:?})",
                    entry.name, entry.kind, entry.target
                )));
            }
            Some(_) => {}
            None => {
                seen.insert(entry.name.as_str(), (entry.kind, entry.target));
                deduped.push(entry.clone());
            }
        }
    }
    let loader_names = all_names
        .iter()
        .filter(|name| !seen.contains_key(name.as_str()))
        .cloned()
        .collect();
    Ok((loader_names, deduped))
}

/// Pure tri-state opt-in resolver for gated/sparse/PLE shared CUDA `LoopStep` paths.
///
/// Unset, empty, or `"0"` keeps the path off (explicit rollback). `"1"` requires `has_cuda` and
/// `has_gguf`. Any other string fails closed with `BadRequest`.
pub(crate) fn resolve_gated_loop_step_selection(
    env_var: &str,
    env_val: Option<&str>,
    has_cuda: bool,
    has_gguf: bool,
) -> Result<bool, EngError> {
    match env_val.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => {
            if !has_cuda {
                return Err(EngError::BadRequest(format!(
                    "engine config: {env_var}=1 requires a native-cuda build"
                )));
            }
            if !has_gguf {
                return Err(EngError::BadRequest(format!(
                    "engine config: {env_var}=1 requires a supported GGUF checkpoint"
                )));
            }
            Ok(true)
        }
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: {env_var} must be 0 or 1, found {other:?}"
        ))),
    }
}

/// Reads and uploads explicit raw override tensors into `CudaWeight::Raw` buffers.
///
/// Duplicate names fail closed before reading or uploading any tensor. Each tensor is read,
/// encoded, and uploaded in turn to bound peak host memory to one tensor.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn stage_raw_cuda_weights(
    ctx: &crate::kernels::cuda::CudaContext,
    gguf: &crate::weights::GgufWeights,
    entries: &[RawStageEntry],
) -> Result<Vec<crate::family::project::cuda::CudaWeight>, EngError> {
    let mut seen = std::collections::HashSet::with_capacity(entries.len());
    for entry in entries {
        if !seen.insert(entry.name.as_str()) {
            return Err(EngError::BadRequest(format!(
                "raw stage tensor {}: duplicate entry in stage_raw_cuda_weights",
                entry.name
            )));
        }
    }
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let (src_ty, src_bytes) = gguf.read_tensor(&entry.name)?;
        let (ty, encoded) =
            encode_raw_stage_bytes(&entry.name, src_ty, &src_bytes, entry.kind, entry.target)?;
        if encoded.is_empty() {
            return Err(EngError::Checkpoint(format!(
                "raw stage tensor {}: encoded payload is empty",
                entry.name
            )));
        }
        let buffer = ctx.upload(&encoded)?;
        out.push(crate::family::project::cuda::CudaWeight::Raw {
            name: entry.name.clone(),
            ty,
            buffer,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn raw_stage_preserves_as_stored_shifts_gamma_and_fails_closed() {
        let q8_bytes = vec![0u8; 34];
        let (ty, out) = encode_raw_stage_bytes(
            "blk.0.hc_attn_up.weight",
            GgufType::Q80,
            &q8_bytes,
            RawStageKind::AsStored,
            RawTargetDtype::AsStored,
        )
        .expect("as stored q8_0");
        assert_eq!(ty, GgufType::Q80);
        assert_eq!(out, q8_bytes);

        let src_f32 = raw_f32_bytes(&[1.25, 0.5, 1.0]);
        for (target, want_ty) in [
            (RawTargetDtype::F16, GgufType::F16),
            (RawTargetDtype::Bf16, GgufType::Bf16),
            (RawTargetDtype::F32, GgufType::F32),
            (RawTargetDtype::AsStored, GgufType::F32),
        ] {
            let (ty, encoded) = encode_raw_stage_bytes(
                "blk.0.hc_attn_norm.weight",
                GgufType::F32,
                &src_f32,
                RawStageKind::GammaOnePlusWShift,
                target,
            )
            .expect("shift gamma");
            assert_eq!(ty, want_ty);
            assert_eq!(
                dequantize(ty, &encoded).expect("decode shifted"),
                vec![0.25, -0.5, 0.0]
            );
        }

        let (cast_ty, cast_bytes) = encode_raw_stage_bytes(
            "blk.1.ple_key.weight",
            GgufType::F32,
            &raw_f32_bytes(&[1.5, -2.0]),
            RawStageKind::CastF16,
            RawTargetDtype::F16,
        )
        .expect("cast f16");
        assert_eq!(cast_ty, GgufType::F16);
        assert_eq!(
            dequantize(cast_ty, &cast_bytes).expect("decode"),
            vec![1.5, -2.0]
        );

        // Non-finite inputs fail closed across F16, BF16, and F32 targets.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let payload = raw_f32_bytes(&[bad]);
            for target in [
                RawTargetDtype::F16,
                RawTargetDtype::Bf16,
                RawTargetDtype::F32,
            ] {
                assert!(
                    encode_raw_stage_bytes(
                        "bad.nf",
                        GgufType::F32,
                        &payload,
                        RawStageKind::GammaOnePlusWShift,
                        target,
                    )
                    .is_err()
                );
            }
            assert!(
                encode_raw_stage_bytes(
                    "bad.cast_nf",
                    GgufType::F32,
                    &payload,
                    RawStageKind::CastF16,
                    RawTargetDtype::F16,
                )
                .is_err()
            );
        }

        // Narrowing overflow fails closed for F16 (> 65504) and BF16 (f32::MAX rounds to +inf).
        assert!(
            encode_raw_stage_bytes(
                "bad.f16_ovf",
                GgufType::F32,
                &raw_f32_bytes(&[70_000.0]),
                RawStageKind::CastF16,
                RawTargetDtype::F16,
            )
            .is_err()
        );
        assert!(
            encode_raw_stage_bytes(
                "bad.f16_shift_ovf",
                GgufType::F32,
                &raw_f32_bytes(&[70_000.0]),
                RawStageKind::GammaOnePlusWShift,
                RawTargetDtype::F16,
            )
            .is_err()
        );
        assert!(
            encode_raw_stage_bytes(
                "bad.bf16_ovf",
                GgufType::F32,
                &raw_f32_bytes(&[f32::MAX]),
                RawStageKind::GammaOnePlusWShift,
                RawTargetDtype::Bf16,
            )
            .is_err()
        );

        // Empty and block-misaligned payloads fail closed across all kinds.
        for (kind, target) in [
            (RawStageKind::AsStored, RawTargetDtype::AsStored),
            (RawStageKind::GammaOnePlusWShift, RawTargetDtype::F32),
            (RawStageKind::CastF16, RawTargetDtype::F16),
        ] {
            assert!(encode_raw_stage_bytes("bad.empty", GgufType::F32, &[], kind, target).is_err());
        }
        assert!(
            encode_raw_stage_bytes(
                "bad.misaligned_q8",
                GgufType::Q80,
                &[0u8; 33],
                RawStageKind::AsStored,
                RawTargetDtype::AsStored,
            )
            .is_err()
        );

        // Incompatible kind/target pairings fail closed.
        assert!(
            encode_raw_stage_bytes(
                "bad.q8",
                GgufType::Q80,
                &q8_bytes,
                RawStageKind::GammaOnePlusWShift,
                RawTargetDtype::AsStored,
            )
            .is_err()
        );
        assert!(
            encode_raw_stage_bytes(
                "bad.cast_as_stored",
                GgufType::F32,
                &src_f32,
                RawStageKind::CastF16,
                RawTargetDtype::AsStored,
            )
            .is_err()
        );
        assert!(
            encode_raw_stage_bytes(
                "bad.cast_bf16",
                GgufType::F32,
                &src_f32,
                RawStageKind::CastF16,
                RawTargetDtype::Bf16,
            )
            .is_err()
        );
    }

    #[test]
    fn partition_and_tri_state_selector_fail_closed() {
        let all = vec![
            "blk.0.attn_q.weight".to_owned(),
            "blk.0.hc_attn_norm.weight".to_owned(),
            "blk.0.hc_attn_down_inject.weight".to_owned(),
        ];
        let norm = RawStageEntry {
            name: "blk.0.hc_attn_norm.weight".to_owned(),
            kind: RawStageKind::GammaOnePlusWShift,
            target: RawTargetDtype::F16,
        };
        let fused = RawStageEntry {
            name: "blk.0.hc_attn_down_inject.weight".to_owned(),
            kind: RawStageKind::AsStored,
            target: RawTargetDtype::AsStored,
        };
        let (loader, raw) =
            partition_raw_overrides(&all, &[norm.clone(), fused.clone(), fused.clone()])
                .expect("identical repeats deduplicate");
        assert_eq!(loader, vec!["blk.0.attn_q.weight"]);
        assert_eq!(raw, vec![norm.clone(), fused]);

        let conflicting = RawStageEntry {
            name: norm.name.clone(),
            kind: RawStageKind::AsStored,
            target: RawTargetDtype::AsStored,
        };
        assert!(partition_raw_overrides(&all, &[norm, conflicting]).is_err());

        assert!(!resolve_gated_loop_step_selection("FIFI_TEST", None, true, true).unwrap());
        assert!(!resolve_gated_loop_step_selection("FIFI_TEST", Some(""), true, true).unwrap());
        assert!(!resolve_gated_loop_step_selection("FIFI_TEST", Some("0"), true, true).unwrap());
        assert!(resolve_gated_loop_step_selection("FIFI_TEST", Some("1"), true, true).unwrap());
        assert!(resolve_gated_loop_step_selection("FIFI_TEST", Some("1"), false, true).is_err());
        assert!(resolve_gated_loop_step_selection("FIFI_TEST", Some("1"), true, false).is_err());
        assert!(resolve_gated_loop_step_selection("FIFI_TEST", Some("yes"), true, true).is_err());
    }
}
