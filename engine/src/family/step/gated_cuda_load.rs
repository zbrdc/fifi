//! Shared CUDA raw-tensor staging and tri-state selection helpers for gated, sparse-attention,
//! and n-gram PLE checkpoints loaded onto [`super::loop_step::step::LoopStep`].
//!
//! `BorrowedLoader::upload` uploads `Q8_0` matrices as `CudaWeight::Native`, widens small 1D
//! `F16`/`BF16` vectors to `F32`, and rejects 2D `BF16`. Gated hyper-connection and PLE kernels
//! expect raw `Q8_0`/`F16`/`BF16` buffers (with GGUF `1 + w` norms shifted to `w`). Staging those
//! explicit override tensors separately leaves `BorrowedLoader::upload` defaults untouched for
//! every existing family.

use std::collections::{HashMap, HashSet};

use half::{bf16, f16};

use crate::{
    EngError,
    weights::{GgufType, check_dequantizable, dequantize},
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

/// Contiguous row range of a 2D `[k, out_rows]` GGUF matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowSlice {
    pub(crate) first_row: u64,
    pub(crate) row_count: u64,
}

/// One tensor (or 2D row slice) that stages through raw buffers instead of
/// `BorrowedLoader::upload`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawStageEntry {
    pub(crate) name: String,
    pub(crate) source_name: Option<String>,
    pub(crate) rows: Option<RowSlice>,
    pub(crate) kind: RawStageKind,
    pub(crate) target: RawTargetDtype,
}

impl RawStageEntry {
    /// Stages a whole tensor under its own checkpoint name.
    pub(crate) fn whole(
        name: impl Into<String>,
        kind: RawStageKind,
        target: RawTargetDtype,
    ) -> Self {
        Self {
            name: name.into(),
            source_name: None,
            rows: None,
            kind,
            target,
        }
    }

    /// Stages a contiguous 2D row slice of `source_name` under derived weight name `name`.
    pub(crate) fn row_slice(
        name: impl Into<String>,
        source_name: impl Into<String>,
        rows: RowSlice,
        kind: RawStageKind,
        target: RawTargetDtype,
    ) -> Self {
        Self {
            name: name.into(),
            source_name: Some(source_name.into()),
            rows: Some(rows),
            kind,
            target,
        }
    }

    /// Returns the checkpoint tensor name read for this entry.
    pub(crate) fn source_name(&self) -> &str {
        self.source_name.as_deref().unwrap_or(&self.name)
    }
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

/// Computes the tensor-relative byte offset and length of `rows` in a 2D `[k, out_rows]` tensor.
pub(crate) fn slice_row_bytes(
    name: &str,
    ty: GgufType,
    dims: &[u64],
    rows: RowSlice,
) -> Result<(u64, usize), EngError> {
    let [k, out_rows] = dims else {
        return Err(EngError::Checkpoint(format!(
            "raw stage tensor {name}: row slice requires 2D dims, found {dims:?}"
        )));
    };
    let block_elems = ty.block_elems();
    let block_bytes = ty.block_bytes();
    if *k == 0 || block_elems == 0 || block_bytes == 0 || !k.is_multiple_of(block_elems) {
        return Err(EngError::Checkpoint(format!(
            "raw stage tensor {name}: row width {k} incompatible with {ty:?} block geometry ({block_elems}, {block_bytes})"
        )));
    }
    if rows.row_count == 0
        || rows
            .first_row
            .checked_add(rows.row_count)
            .is_none_or(|end| end > *out_rows)
    {
        return Err(EngError::BadRequest(format!(
            "raw stage tensor {name}: row slice [{}, +{}) outside {out_rows} rows",
            rows.first_row, rows.row_count
        )));
    }
    let row_bytes = (k / block_elems).checked_mul(block_bytes).ok_or_else(|| {
        EngError::MemoryPlan(format!(
            "raw stage tensor {name}: row byte stride overflows"
        ))
    })?;
    let offset = rows.first_row.checked_mul(row_bytes).ok_or_else(|| {
        EngError::MemoryPlan(format!("raw stage tensor {name}: row offset overflows"))
    })?;
    let len_u64 = rows.row_count.checked_mul(row_bytes).ok_or_else(|| {
        EngError::MemoryPlan(format!("raw stage tensor {name}: slice length overflows"))
    })?;
    let len = usize::try_from(len_u64).map_err(|_| {
        EngError::MemoryPlan(format!(
            "raw stage tensor {name}: slice length exceeds usize"
        ))
    })?;
    Ok((offset, len))
}

/// Computes the exact device byte length of one staged raw override for startup reserve planning.
pub(crate) fn planned_raw_stage_bytes(
    name: &str,
    src_ty: GgufType,
    dims: &[u64],
    kind: RawStageKind,
    target: RawTargetDtype,
    rows: Option<RowSlice>,
) -> Result<u64, EngError> {
    let (src_elems, src_bytes) = match rows {
        Some(slice) => {
            let (_, len) = slice_row_bytes(name, src_ty, dims, slice)?;
            let elems = dims[0].checked_mul(slice.row_count).ok_or_else(|| {
                EngError::MemoryPlan(format!("raw stage tensor {name}: element count overflows"))
            })?;
            (elems, len as u64)
        }
        None => {
            if dims.is_empty() || dims.contains(&0) {
                return Err(EngError::Checkpoint(format!(
                    "raw stage tensor {name}: dims {dims:?} must be non-empty and positive"
                )));
            }
            let block_elems = src_ty.block_elems();
            let block_bytes = src_ty.block_bytes();
            if block_elems == 0 || block_bytes == 0 || !dims[0].is_multiple_of(block_elems) {
                return Err(EngError::Checkpoint(format!(
                    "raw stage tensor {name}: inner dim {} incompatible with {src_ty:?}",
                    dims[0]
                )));
            }
            let mut elems = 1u64;
            for &d in dims {
                elems = elems.checked_mul(d).ok_or_else(|| {
                    EngError::MemoryPlan(format!(
                        "raw stage tensor {name}: element count overflows"
                    ))
                })?;
            }
            let bytes = (elems / block_elems)
                .checked_mul(block_bytes)
                .ok_or_else(|| {
                    EngError::MemoryPlan(format!("raw stage tensor {name}: byte count overflows"))
                })?;
            (elems, bytes)
        }
    };
    match kind {
        RawStageKind::AsStored => {
            if target != RawTargetDtype::AsStored {
                return Err(EngError::BadRequest(format!(
                    "raw stage tensor {name}: AsStored requires RawTargetDtype::AsStored"
                )));
            }
            Ok(src_bytes)
        }
        RawStageKind::GammaOnePlusWShift => {
            check_dequantizable(src_ty)?;
            let out_ty = resolve_float_target(name, src_ty, target)?;
            let elem_bytes = if matches!(out_ty, GgufType::F16 | GgufType::Bf16) {
                size_of::<u16>() as u64
            } else {
                size_of::<f32>() as u64
            };
            src_elems.checked_mul(elem_bytes).ok_or_else(|| {
                EngError::MemoryPlan(format!("raw stage tensor {name}: output bytes overflow"))
            })
        }
        RawStageKind::CastF16 => {
            check_dequantizable(src_ty)?;
            if target != RawTargetDtype::F16 {
                return Err(EngError::BadRequest(format!(
                    "raw stage tensor {name}: CastF16 requires RawTargetDtype::F16"
                )));
            }
            src_elems
                .checked_mul(size_of::<u16>() as u64)
                .ok_or_else(|| {
                    EngError::MemoryPlan(format!("raw stage tensor {name}: output bytes overflow"))
                })
        }
    }
}

/// Plans raw staging entries for a fused `[down; inject]` hyper-connection matrix.
///
/// `Q8_0` keeps `down` rows as stored `Q8_0` and casts `inject` rows to `F16` under distinct
/// names. `F16`/`BF16` stages one whole buffer for equal names or two `AsStored` slices.
/// `F32` casts to `F16` as one whole buffer for equal names or two row slices.
pub(crate) fn plan_fused_down_inject_entries(
    down_inject_name: &str,
    src_ty: GgufType,
    rank: u64,
    branches: u64,
    down_name: &str,
    inject_name: &str,
) -> Result<Vec<RawStageEntry>, EngError> {
    if rank == 0 || branches == 0 || rank.checked_add(branches).is_none() {
        return Err(EngError::BadRequest(format!(
            "raw stage tensor {down_inject_name}: rank ({rank}) and branches ({branches}) must be positive and fit u64"
        )));
    }
    let down_rows = RowSlice {
        first_row: 0,
        row_count: rank,
    };
    let inject_rows = RowSlice {
        first_row: rank,
        row_count: branches,
    };
    match src_ty {
        GgufType::Q80 => {
            if down_name == inject_name {
                return Err(EngError::BadRequest(format!(
                    "raw stage tensor {down_inject_name}: Q8_0 requires distinct down and F16 inject names"
                )));
            }
            Ok(vec![
                RawStageEntry::row_slice(
                    down_name,
                    down_inject_name,
                    down_rows,
                    RawStageKind::AsStored,
                    RawTargetDtype::AsStored,
                ),
                RawStageEntry::row_slice(
                    inject_name,
                    down_inject_name,
                    inject_rows,
                    RawStageKind::CastF16,
                    RawTargetDtype::F16,
                ),
            ])
        }
        GgufType::F16 | GgufType::Bf16 => {
            if down_name == inject_name {
                if down_name != down_inject_name {
                    return Err(EngError::BadRequest(format!(
                        "raw stage tensor {down_inject_name}: equal down/inject name {down_name} must match source name"
                    )));
                }
                Ok(vec![RawStageEntry::whole(
                    down_inject_name,
                    RawStageKind::AsStored,
                    RawTargetDtype::AsStored,
                )])
            } else {
                Ok(vec![
                    RawStageEntry::row_slice(
                        down_name,
                        down_inject_name,
                        down_rows,
                        RawStageKind::AsStored,
                        RawTargetDtype::AsStored,
                    ),
                    RawStageEntry::row_slice(
                        inject_name,
                        down_inject_name,
                        inject_rows,
                        RawStageKind::AsStored,
                        RawTargetDtype::AsStored,
                    ),
                ])
            }
        }
        GgufType::F32 => {
            if down_name == inject_name {
                if down_name != down_inject_name {
                    return Err(EngError::BadRequest(format!(
                        "raw stage tensor {down_inject_name}: equal down/inject name {down_name} must match source name"
                    )));
                }
                Ok(vec![RawStageEntry::whole(
                    down_inject_name,
                    RawStageKind::CastF16,
                    RawTargetDtype::F16,
                )])
            } else {
                Ok(vec![
                    RawStageEntry::row_slice(
                        down_name,
                        down_inject_name,
                        down_rows,
                        RawStageKind::CastF16,
                        RawTargetDtype::F16,
                    ),
                    RawStageEntry::row_slice(
                        inject_name,
                        down_inject_name,
                        inject_rows,
                        RawStageKind::CastF16,
                        RawTargetDtype::F16,
                    ),
                ])
            }
        }
        other => Err(EngError::Checkpoint(format!(
            "raw stage tensor {down_inject_name}: unsupported fused hyper dtype {other:?}"
        ))),
    }
}

/// Splits a fused `[k, rank + branches]` hyper-connection matrix into `::down` and `::inject`
/// entries. Rewrites `half[1]` and `half[3]` in place. Drops the fused source name from
/// `f16_cast` so fused `F32` tensors upload once.
pub(crate) fn rewrite_fused_down_inject_half(
    family: &str,
    header: &crate::weights::GgufHeader,
    half: &mut [String; 4],
    rank: u64,
    branches: u64,
    f16_cast: Option<&mut Vec<String>>,
) -> Result<(GgufType, Vec<RawStageEntry>), EngError> {
    let want_rows = rank.checked_add(branches).ok_or_else(|| {
        EngError::MemoryPlan(format!("{family}: hyper rank + branches overflows"))
    })?;
    let src = half[1].clone();
    let tensor = header
        .tensor(&src)
        .ok_or_else(|| EngError::Checkpoint(format!("{family}: missing tensor {src}")))?;
    let dims = tensor.dims();
    if dims.len() != 2 || dims[1] != want_rows {
        return Err(EngError::Checkpoint(format!(
            "{family}: fused hyper tensor {src} must be 2D with {want_rows} rows, found {dims:?}"
        )));
    }
    let src_ty = tensor.ggml_type();
    let down_name = format!("{src}::down");
    let inject_name = format!("{src}::inject");
    let entries =
        plan_fused_down_inject_entries(&src, src_ty, rank, branches, &down_name, &inject_name)?;
    half[1] = down_name;
    half[3] = inject_name;
    if let Some(list) = f16_cast {
        list.retain(|name| name != &src);
    }
    Ok((src_ty, entries))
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

/// Splits `all_names` into loader-managed names (excluding every override's source tensor) and
/// deduplicated override entries, preserving original order in both lists.
///
/// Repeated entries with identical `(name, source_name, rows, kind, target)` collapse to one
/// entry. Repeated entries with conflicting specs sharing `name` fail closed with `BadRequest`.
pub(crate) fn partition_raw_overrides(
    all_names: &[String],
    overrides: &[RawStageEntry],
) -> Result<(Vec<String>, Vec<RawStageEntry>), EngError> {
    let mut seen: HashMap<&str, (&str, Option<RowSlice>, RawStageKind, RawTargetDtype)> =
        HashMap::with_capacity(overrides.len());
    let mut excluded_sources: HashSet<&str> = HashSet::with_capacity(overrides.len());
    let mut deduped = Vec::with_capacity(overrides.len());
    for entry in overrides {
        let spec = (entry.source_name(), entry.rows, entry.kind, entry.target);
        match seen.get(entry.name.as_str()) {
            Some(&prev) if prev != spec => {
                return Err(EngError::BadRequest(format!(
                    "raw stage tensor {}: conflicting override specs {prev:?} vs {spec:?}",
                    entry.name
                )));
            }
            Some(_) => {}
            None => {
                seen.insert(entry.name.as_str(), spec);
                excluded_sources.insert(entry.source_name());
                excluded_sources.insert(entry.name.as_str());
                deduped.push(entry.clone());
            }
        }
    }
    let mut target_index: HashMap<&str, usize> = HashMap::with_capacity(deduped.len());
    for (idx, entry) in deduped.iter().enumerate() {
        target_index.insert(entry.name.as_str(), idx);
    }
    for (idx, entry) in deduped.iter().enumerate() {
        if let Some(&other_idx) = target_index.get(entry.source_name())
            && other_idx != idx
        {
            return Err(EngError::BadRequest(format!(
                "raw stage tensor {}: source name {} collides with another override target",
                entry.name,
                entry.source_name()
            )));
        }
    }
    let loader_names = all_names
        .iter()
        .filter(|name| !excluded_sources.contains(name.as_str()))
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

/// Reads and uploads explicit raw override tensors and 2D row slices into `CudaWeight::Raw`
/// buffers.
///
/// Duplicate target names fail closed before reading or uploading any tensor. Each entry is
/// processed in turn to bound peak host memory to one tensor or slice.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn stage_raw_cuda_weights(
    ctx: &crate::kernels::cuda::CudaContext,
    gguf: &crate::weights::GgufWeights,
    entries: &[RawStageEntry],
) -> Result<Vec<crate::family::project::cuda::CudaWeight>, EngError> {
    let mut seen = HashSet::with_capacity(entries.len());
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
        let src_name = entry.source_name();
        let (src_ty, src_bytes) = match entry.rows {
            Some(slice) => {
                let info = gguf.header().tensor(src_name).ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "raw stage tensor {}: missing source tensor {src_name}",
                        entry.name
                    ))
                })?;
                let (offset, len) =
                    slice_row_bytes(&entry.name, info.ggml_type(), info.dims(), slice)?;
                let mut buf = alloc_encoded(&entry.name, len, 1)?;
                buf.resize(len, 0);
                gguf.read_range(src_name, offset, &mut buf)?;
                (info.ggml_type(), buf)
            }
            None => gguf.read_tensor(src_name)?,
        };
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
    fn rewrite_fused_down_inject_half_validates_and_drops_f32_cast() {
        let header = |ty: GgufType, dims: &[u64]| -> crate::weights::GgufHeader {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("hc.gguf");
            let mut buf = b"GGUF".to_vec();
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            let name = "blk.0.hc_attn_down_inject.weight";
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.id().to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            let data_start = (buf.len() + 31) & !31;
            let elems: u64 = dims.iter().product();
            let data_bytes = elems / ty.block_elems() * ty.block_bytes();
            buf.resize(data_start + data_bytes as usize, 0);
            std::fs::write(&path, &buf).expect("write");
            let mut file = std::fs::File::open(&path).expect("open");
            crate::weights::GgufHeader::parse(&mut file, buf.len() as u64, 1 << 20).expect("parse")
        };
        let mut half = [
            "blk.0.hc_attn_norm.weight".to_owned(),
            "blk.0.hc_attn_down_inject.weight".to_owned(),
            "blk.0.hc_attn_up.weight".to_owned(),
            "blk.0.hc_attn_down_inject.weight".to_owned(),
        ];
        let mut f16_cast = vec!["blk.0.hc_attn_down_inject.weight".to_owned()];
        let h_f32 = header(GgufType::F32, &[32, 6]);
        let (ty, entries) =
            rewrite_fused_down_inject_half("test", &h_f32, &mut half, 4, 2, Some(&mut f16_cast))
                .expect("rewrite f32");
        assert_eq!(ty, GgufType::F32);
        assert_eq!(entries.len(), 2);
        assert_eq!(half[1], "blk.0.hc_attn_down_inject.weight::down");
        assert_eq!(half[3], "blk.0.hc_attn_down_inject.weight::inject");
        assert!(
            f16_cast.is_empty(),
            "fused F32 must drop duplicate f16_cast"
        );

        let mut bad_half = [
            "blk.0.hc_attn_norm.weight".to_owned(),
            "blk.0.hc_attn_down_inject.weight".to_owned(),
            "blk.0.hc_attn_up.weight".to_owned(),
            "blk.0.hc_attn_down_inject.weight".to_owned(),
        ];
        let h_bad = header(GgufType::Q80, &[32, 5]);
        assert!(rewrite_fused_down_inject_half("test", &h_bad, &mut bad_half, 4, 2, None).is_err());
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
        let norm = RawStageEntry::whole(
            "blk.0.hc_attn_norm.weight",
            RawStageKind::GammaOnePlusWShift,
            RawTargetDtype::F16,
        );
        let fused = RawStageEntry::whole(
            "blk.0.hc_attn_down_inject.weight",
            RawStageKind::AsStored,
            RawTargetDtype::AsStored,
        );
        let (loader, raw) =
            partition_raw_overrides(&all, &[norm.clone(), fused.clone(), fused.clone()])
                .expect("identical repeats deduplicate");
        assert_eq!(loader, vec!["blk.0.attn_q.weight"]);
        assert_eq!(raw, vec![norm.clone(), fused]);

        let conflicting = RawStageEntry::whole(
            norm.name.clone(),
            RawStageKind::AsStored,
            RawTargetDtype::AsStored,
        );
        assert!(partition_raw_overrides(&all, &[norm, conflicting]).is_err());

        assert!(!resolve_gated_loop_step_selection("FIFI_TEST", None, true, true).unwrap());
        assert!(!resolve_gated_loop_step_selection("FIFI_TEST", Some(""), true, true).unwrap());
        assert!(!resolve_gated_loop_step_selection("FIFI_TEST", Some("0"), true, true).unwrap());
        assert!(resolve_gated_loop_step_selection("FIFI_TEST", Some("1"), true, true).unwrap());
        assert!(resolve_gated_loop_step_selection("FIFI_TEST", Some("1"), false, true).is_err());
        assert!(resolve_gated_loop_step_selection("FIFI_TEST", Some("1"), true, false).is_err());
        assert!(resolve_gated_loop_step_selection("FIFI_TEST", Some("yes"), true, true).is_err());
    }

    #[test]
    fn slice_row_bytes_and_planned_bytes_cover_q80_and_plain_floats() {
        let down = RowSlice {
            first_row: 0,
            row_count: 32,
        };
        let inject = RowSlice {
            first_row: 32,
            row_count: 4,
        };
        assert_eq!(
            slice_row_bytes("hc.down", GgufType::Q80, &[64, 36], down).expect("q80 down"),
            (0, 2176)
        );
        assert_eq!(
            slice_row_bytes("hc.inject", GgufType::Q80, &[64, 36], inject).expect("q80 inject"),
            (2176, 272)
        );
        assert_eq!(
            planned_raw_stage_bytes(
                "hc.down",
                GgufType::Q80,
                &[64, 36],
                RawStageKind::AsStored,
                RawTargetDtype::AsStored,
                Some(down),
            )
            .expect("planned q80 down"),
            2176
        );
        assert_eq!(
            planned_raw_stage_bytes(
                "hc.inject",
                GgufType::Q80,
                &[64, 36],
                RawStageKind::CastF16,
                RawTargetDtype::F16,
                Some(inject),
            )
            .expect("planned f16 inject"),
            512
        );
        assert_eq!(
            planned_raw_stage_bytes(
                "hc.norm",
                GgufType::F32,
                &[64],
                RawStageKind::GammaOnePlusWShift,
                RawTargetDtype::F16,
                None,
            )
            .expect("planned norm"),
            128
        );
        assert_eq!(
            planned_raw_stage_bytes(
                "hc.norm_f32",
                GgufType::F32,
                &[64],
                RawStageKind::GammaOnePlusWShift,
                RawTargetDtype::AsStored,
                None,
            )
            .expect("planned norm f32"),
            256
        );
        // Cross-check planned byte lengths against actual encoder outputs.
        assert_eq!(
            encode_raw_stage_bytes(
                "hc.down",
                GgufType::Q80,
                &[0u8; 2176],
                RawStageKind::AsStored,
                RawTargetDtype::AsStored,
            )
            .expect("encode q80 down")
            .1
            .len() as u64,
            2176
        );
        assert_eq!(
            encode_raw_stage_bytes(
                "hc.inject",
                GgufType::Q80,
                &[0u8; 272],
                RawStageKind::CastF16,
                RawTargetDtype::F16,
            )
            .expect("encode f16 inject")
            .1
            .len() as u64,
            512
        );
        let f32_norm = raw_f32_bytes(&vec![1.5; 64]);
        assert_eq!(
            encode_raw_stage_bytes(
                "hc.norm",
                GgufType::F32,
                &f32_norm,
                RawStageKind::GammaOnePlusWShift,
                RawTargetDtype::F16,
            )
            .expect("encode norm f16")
            .1
            .len() as u64,
            128
        );
        assert_eq!(
            encode_raw_stage_bytes(
                "hc.norm_f32",
                GgufType::F32,
                &f32_norm,
                RawStageKind::GammaOnePlusWShift,
                RawTargetDtype::AsStored,
            )
            .expect("encode norm f32")
            .1
            .len() as u64,
            256
        );
        // Non-dequantizable types fail closed in planner just like encoder.
        for bad_ty in [GgufType::I32, GgufType::F64] {
            for (kind, target) in [
                (RawStageKind::GammaOnePlusWShift, RawTargetDtype::F16),
                (RawStageKind::CastF16, RawTargetDtype::F16),
            ] {
                assert!(
                    planned_raw_stage_bytes("bad.deq", bad_ty, &[64], kind, target, None).is_err()
                );
            }
        }
        assert!(slice_row_bytes("bad.1d", GgufType::F16, &[64], down).is_err());
        assert!(
            slice_row_bytes(
                "bad.zero",
                GgufType::F16,
                &[64, 36],
                RowSlice {
                    first_row: 0,
                    row_count: 0
                }
            )
            .is_err()
        );
        assert!(
            slice_row_bytes(
                "bad.oob",
                GgufType::F16,
                &[64, 36],
                RowSlice {
                    first_row: 33,
                    row_count: 4
                }
            )
            .is_err()
        );
        assert!(slice_row_bytes("bad.k", GgufType::Q80, &[30, 36], down).is_err());
        assert!(
            planned_raw_stage_bytes(
                "bad.empty",
                GgufType::F32,
                &[],
                RawStageKind::AsStored,
                RawTargetDtype::AsStored,
                None
            )
            .is_err()
        );
    }

    #[test]
    fn fused_down_inject_plans_and_shared_source_partition() {
        let src = "blk.0.hc_attn_down_inject.weight";
        let q8 = plan_fused_down_inject_entries(
            src,
            GgufType::Q80,
            32,
            4,
            "blk.0.hc_attn_down.weight",
            "blk.0.hc_attn_inject.weight",
        )
        .expect("q8 split");
        assert_eq!(q8.len(), 2);
        assert_eq!(q8[0].source_name(), src);
        assert_eq!(q8[1].source_name(), src);
        assert_eq!(q8[0].kind, RawStageKind::AsStored);
        assert_eq!(q8[1].kind, RawStageKind::CastF16);
        assert_eq!(q8[1].target, RawTargetDtype::F16);

        assert!(plan_fused_down_inject_entries(src, GgufType::Q80, 32, 4, src, src).is_err());
        assert!(plan_fused_down_inject_entries(src, GgufType::Q4K, 32, 4, "d", "i").is_err());
        assert!(plan_fused_down_inject_entries(src, GgufType::F16, 0, 4, src, src).is_err());
        assert!(plan_fused_down_inject_entries(src, GgufType::F16, 32, 0, src, src).is_err());
        assert!(plan_fused_down_inject_entries(src, GgufType::F16, u64::MAX, 1, src, src).is_err());
        assert!(
            plan_fused_down_inject_entries(src, GgufType::F16, 32, 4, "other", "other").is_err()
        );
        assert!(
            plan_fused_down_inject_entries(src, GgufType::F32, 32, 4, "other", "other").is_err()
        );

        for half_ty in [GgufType::F16, GgufType::Bf16] {
            let whole =
                plan_fused_down_inject_entries(src, half_ty, 32, 4, src, src).expect("half whole");
            assert_eq!(whole.len(), 1);
            assert!(whole[0].rows.is_none());
            assert_eq!(whole[0].kind, RawStageKind::AsStored);

            let split =
                plan_fused_down_inject_entries(src, half_ty, 32, 4, "d", "i").expect("half split");
            assert_eq!(split.len(), 2);
            assert_eq!(split[0].kind, RawStageKind::AsStored);
            assert_eq!(split[1].kind, RawStageKind::AsStored);
        }

        let f32_whole =
            plan_fused_down_inject_entries(src, GgufType::F32, 32, 4, src, src).expect("f32 whole");
        assert_eq!(f32_whole.len(), 1);
        assert_eq!(f32_whole[0].kind, RawStageKind::CastF16);

        let f32_split =
            plan_fused_down_inject_entries(src, GgufType::F32, 32, 4, "d", "i").expect("f32 split");
        assert_eq!(f32_split.len(), 2);
        assert_eq!(f32_split[0].kind, RawStageKind::CastF16);
        assert_eq!(f32_split[1].kind, RawStageKind::CastF16);

        let all = vec!["blk.0.attn_q.weight".to_owned(), src.to_owned()];
        let (loader, overrides) = partition_raw_overrides(&all, &q8).expect("shared source");
        assert_eq!(loader, vec!["blk.0.attn_q.weight"]);
        assert_eq!(overrides.len(), 2);
        assert_eq!(overrides[0].name, "blk.0.hc_attn_down.weight");
        assert_eq!(overrides[1].name, "blk.0.hc_attn_inject.weight");

        let slice = RowSlice {
            first_row: 0,
            row_count: 1,
        };
        let whole_x = RawStageEntry::whole("X", RawStageKind::AsStored, RawTargetDtype::AsStored);
        let slice_from_x = RawStageEntry::row_slice(
            "D",
            "X",
            slice,
            RawStageKind::AsStored,
            RawTargetDtype::AsStored,
        );
        assert!(partition_raw_overrides(&all, &[whole_x, slice_from_x]).is_err());

        let chain_1 = RawStageEntry::row_slice(
            "X",
            "Y",
            slice,
            RawStageKind::AsStored,
            RawTargetDtype::AsStored,
        );
        let chain_2 = RawStageEntry::row_slice(
            "Z",
            "X",
            slice,
            RawStageKind::AsStored,
            RawTargetDtype::AsStored,
        );
        assert!(partition_raw_overrides(&all, &[chain_1, chain_2]).is_err());
    }
}
