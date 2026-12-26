//! Resident sigmoid routing. Numerical validation happens at the token boundary.
use crate::{
    EngError,
    kernels::{BinaryOp, BoundedIndices, MlxKernels, ReduceOp, UnaryOp},
    tensor::{Dtype, ExecutionTensor, Tensor},
};

type Result<T> = std::result::Result<T, EngError>;
pub(super) const VOCAB: u32 = 150_144;

pub(super) struct Route {
    pub(super) ids: BoundedIndices,
    pub(super) weights: ExecutionTensor,
    pub(super) health: ExecutionTensor,
}

pub(super) fn select(k: &mut MlxKernels, raw: &ExecutionTensor) -> Result<Route> {
    let &[rows, 256] = raw.shape() else {
        return Err(EngError::BadRequest(
            "Flint router requires [T,256] logits".into(),
        ));
    };
    if rows == 0 || !matches!(raw.dtype(), Dtype::F32 | Dtype::Bf16) {
        return Err(EngError::BadRequest(
            "Flint router requires positive floating rows".into(),
        ));
    }
    let pairs = rows
        .checked_mul(6)
        .ok_or_else(|| EngError::MemoryPlan("Flint routed pair count overflows".into()))?;
    let raw = k.cast(raw, Dtype::F32)?;
    let finite = k.finite_health(&raw)?;
    let scores = k.unary(UnaryOp::Sigmoid, &raw)?;
    // Sort scores, not logits: F32 sigmoid saturation introduces lower-ID ties.
    let negative = k.unary(UnaryOp::Neg, &scores)?;
    let order = k.argsort(&negative, 1)?;
    let ids = k.slice(&order, &[0, 0], &[rows, 6])?;
    let top = k.take_along_axis(&scores, &ids, 1)?;
    let ids = k.reshape(&ids, &[pairs])?;
    let ids = k.bound_indices(&ids, 256)?;
    let mass = k.reduce(ReduceOp::Sum, &top, 1, true)?;
    let weights = k.binary(BinaryOp::Div, &top, &mass)?;
    let weights = k.reshape(&weights, &[rows, 6, 1])?;
    let mass = k.reshape(&mass, &[rows])?;
    // A zero mass may build NaNs; no result becomes valid before read_step rejects it.
    let health = k.concatenate(&[&finite, &mass], 0)?;
    Ok(Route {
        ids,
        weights,
        health,
    })
}

fn validate_health_width(health: &[ExecutionTensor]) -> Result<u32> {
    let health_width = health
        .first()
        .and_then(|h| h.shape().first())
        .copied()
        .unwrap_or(2);
    if health_width < 2
        || health
            .iter()
            .any(|h| h.dtype() != Dtype::F32 || h.shape() != [health_width])
    {
        return Err(EngError::BadRequest(
            "Flint router health must be matching F32[1+T] rows".into(),
        ));
    }
    Ok(health_width)
}

fn validate_health_rows(rows: &[f32], health_width: u32) -> Result<()> {
    for row in rows.chunks_exact(health_width as usize) {
        if row[0] != 1.0 {
            return Err(invalid("router logits must be finite before sigmoid"));
        }
        if row[1..]
            .iter()
            .any(|mass| !mass.is_finite() || *mass <= 0.0)
        {
            return Err(invalid("router selected mass must be finite and positive"));
        }
    }
    Ok(())
}

fn read_f32_values(host: &Tensor, expected: u32) -> Result<Vec<f32>> {
    if host.dtype() != Dtype::F32 || host.shape() != [expected] {
        return Err(invalid("step returned an unexpected dtype or shape"));
    }
    let bytes = host
        .host_bytes()
        .ok_or_else(|| invalid("step readback has no host bytes"))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect())
}

fn merge_health(
    k: &mut MlxKernels,
    health: &[ExecutionTensor],
    health_width: u32,
) -> Result<Option<(ExecutionTensor, u32)>> {
    if health.is_empty() {
        return Ok(None);
    }
    let expected = u32::try_from(health.len())
        .ok()
        .and_then(|n| n.checked_mul(health_width))
        .ok_or_else(|| EngError::MemoryPlan("Flint health export size overflows".into()))?;
    let merged = match health {
        [single] => single.share(),
        many => {
            let refs: Vec<_> = many.iter().collect();
            k.concatenate(&refs, 0)?
        }
    };
    Ok(Some((merged, expected)))
}

fn read_logits_with_health(
    k: &mut MlxKernels,
    logits: &ExecutionTensor,
    health: &[ExecutionTensor],
    health_width: u32,
) -> Result<Tensor> {
    let Some((merged, expected)) = merge_health(k, health, health_width)? else {
        return k.readback(logits);
    };
    let (host_logits, host_health) = k.readback_pair(logits, &merged)?;
    let values = read_f32_values(&host_health, expected)?;
    validate_health_rows(&values, health_width)?;
    Ok(host_logits)
}

fn validate_logits(logits: &ExecutionTensor) -> Result<Dtype> {
    if logits.shape() != [1, VOCAB] {
        return Err(invalid("head returned an unexpected shape"));
    }
    if !matches!(logits.dtype(), Dtype::Bf16 | Dtype::F32) {
        return Err(invalid("step returned an unexpected dtype or shape"));
    }
    Ok(logits.dtype())
}

fn decode_logits_bytes(host: &Tensor, dtype: Dtype) -> Result<Vec<f32>> {
    if host.dtype() != dtype || host.shape() != [1, VOCAB] {
        return Err(invalid("step returned an unexpected dtype or shape"));
    }
    let bytes = host
        .host_bytes()
        .ok_or_else(|| invalid("step readback has no host bytes"))?;
    Ok(match dtype {
        Dtype::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect(),
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        _ => return Err(invalid("step returned an unexpected dtype or shape")),
    })
}

fn scan_greedy_f32(values: impl Iterator<Item = f32> + Clone, sampler_vocab: usize) -> Result<u32> {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    let mut all_ok = true;
    for (idx, v) in values.clone().take(sampler_vocab).enumerate() {
        all_ok &= v.is_finite();
        if v > best_v {
            best_v = v;
            best_i = idx as u32;
        }
    }
    for v in values.skip(sampler_vocab) {
        all_ok &= v.is_finite();
    }
    if !all_ok {
        return Err(invalid("logits hold a non-finite value"));
    }
    Ok(best_i)
}

fn scan_greedy_bytes(host: &Tensor, dtype: Dtype, sampler_vocab: usize) -> Result<u32> {
    if host.dtype() != dtype || host.shape() != [1, VOCAB] {
        return Err(invalid("step returned an unexpected dtype or shape"));
    }
    let bytes = host
        .host_bytes()
        .ok_or_else(|| invalid("step readback has no host bytes"))?;
    match dtype {
        Dtype::Bf16 => scan_greedy_f32(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)),
            sampler_vocab,
        ),
        Dtype::F32 => scan_greedy_f32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
            sampler_vocab,
        ),
        _ => Err(invalid("step returned an unexpected dtype or shape")),
    }
}

/// Reads router health and optional logits directly in BF16 or F32 without a device cast.
///
/// Widens BF16 on the host with zero precision loss and skips concatenating the logits row
/// with the health scalars.
pub(super) fn read_step(
    k: &mut MlxKernels,
    logits: Option<&ExecutionTensor>,
    health: &[ExecutionTensor],
) -> Result<Option<Vec<f32>>> {
    let health_width = validate_health_width(health)?;
    let dtype = logits.map(validate_logits).transpose()?;
    if let Some((logits, dtype)) = logits.zip(dtype) {
        let host = read_logits_with_health(k, logits, health, health_width)?;
        return decode_logits_bytes(&host, dtype).map(Some);
    }
    let Some((merged, expected)) = merge_health(k, health, health_width)? else {
        return Ok(None);
    };
    let host = k.readback(&merged)?;
    let values = read_f32_values(&host, expected)?;
    validate_health_rows(&values, health_width)?;
    Ok(None)
}

/// Reads the greedy token id directly from raw BF16 or F32 logits without a device cast.
///
/// Evaluates logits and router health in one readback scope, skips the 600,576-byte `Vec<f32>`
/// allocation, checks finiteness across all `VOCAB` ids, and picks the lowest-index winner in
/// `0..sampler_vocab`.
pub(super) fn read_greedy_step(
    k: &mut MlxKernels,
    logits: &ExecutionTensor,
    health: &[ExecutionTensor],
    sampler_vocab: u32,
) -> Result<u32> {
    let health_width = validate_health_width(health)?;
    let dtype = validate_logits(logits)?;
    if sampler_vocab == 0 || sampler_vocab > VOCAB {
        return Err(invalid("sampler vocabulary out of range"));
    }
    let host = read_logits_with_health(k, logits, health, health_width)?;
    scan_greedy_bytes(&host, dtype, sampler_vocab as usize)
}

fn invalid(message: &str) -> EngError {
    EngError::Backend {
        operation: "flint step",
        message: message.into(),
    }
}

#[cfg(test)]
#[path = "mlx_route_tests.rs"]
mod tests;
