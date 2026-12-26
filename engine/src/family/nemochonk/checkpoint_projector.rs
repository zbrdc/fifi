//! Ranged projection from the consolidated NemoChonk safetensors checkpoint.
//!
//! Owned matrix handles carry only tensor names and checked shapes. The
//! manifest keeps shard headers, and the reader loads payloads in bounded ranges
//! for on-demand projection with host F32 activations. The loader quantizes
//! BF16 trunk weights with a block `qscale_weight` to E4M3FN with an E8M0
//! exponent. Packed MXFP4 experts decode E2M1 values with UE8M0 scales.

use std::sync::{Arc, Mutex, MutexGuard};

use crate::{
    EngError,
    family::{
        math::dot,
        nemochonk::checkpoint::{CheckpointManifest, StorageClass},
        project::Projector,
    },
    kernels::nvfp4::{E2M1_VALUES, E4M3_VALUES},
};

const CHUNK_BYTES: usize = 16 << 20;
const BLOCK: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatrixKind {
    Bf16,
    Mxfp8,
    Mxfp4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowPermutation {
    pub(crate) groups: usize,
    pub(crate) updates: usize,
    pub(crate) width: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct CheckpointMatrix {
    #[allow(dead_code, reason = "keeps shard manifest alive")]
    manifest: Arc<Mutex<CheckpointManifest>>,
    name: String,
    scale: Option<String>,
    kind: MatrixKind,
    rows: usize,
    cols: usize,
    permute: Option<RowPermutation>,
}

impl CheckpointMatrix {
    /// A BF16 matrix, or MXFP8 with a `qscale_weight` tensor. The
    /// checkpoint header records the block scale tensor.
    pub(crate) fn auto(
        manifest: Arc<Mutex<CheckpointManifest>>,
        name: String,
        rows: usize,
        cols: usize,
        permute: Option<RowPermutation>,
    ) -> Result<Self, EngError> {
        let scale_name = scale_name(&name, MatrixKind::Mxfp8)?;
        let has_scale = {
            let guard = lock(&manifest)?;
            guard.tensor(&name).is_some() && guard.tensor(&scale_name).is_some()
        };
        let kind = if has_scale {
            MatrixKind::Mxfp8
        } else {
            MatrixKind::Bf16
        };
        Self::new(manifest, name, rows, cols, kind, permute)
    }

    pub(crate) fn new(
        manifest: Arc<Mutex<CheckpointManifest>>,
        name: String,
        rows: usize,
        cols: usize,
        kind: MatrixKind,
        permute: Option<RowPermutation>,
    ) -> Result<Self, EngError> {
        if rows == 0 || cols == 0 {
            return Err(bad(format!("tensor {name} has a zero dimension")));
        }
        let row_bytes = match kind {
            MatrixKind::Bf16 | MatrixKind::Mxfp8 => cols
                .checked_mul(2)
                .ok_or_else(|| bad(format!("tensor {name} row byte size overflows")))?,
            MatrixKind::Mxfp4 => {
                if !cols.is_multiple_of(BLOCK) {
                    return Err(bad(format!(
                        "tensor {name} width {cols} is not a multiple of {BLOCK}"
                    )));
                }
                cols / 2
            }
        };
        if row_bytes > CHUNK_BYTES {
            return Err(bad(format!(
                "tensor {name} row of {row_bytes} bytes exceeds the host chunk"
            )));
        }
        if let Some(perm) = permute {
            let expected = perm
                .groups
                .checked_mul(perm.updates)
                .and_then(|v| v.checked_mul(perm.width))
                .ok_or_else(|| bad(format!("tensor {name} permutation overflows")))?;
            if perm.groups == 0 || perm.updates == 0 || perm.width == 0 || expected != rows {
                return Err(bad(format!(
                    "tensor {name} permutation does not cover {rows} rows"
                )));
            }
        }
        let scale = match kind {
            MatrixKind::Bf16 => None,
            MatrixKind::Mxfp8 => {
                if !cols.is_multiple_of(BLOCK) {
                    return Err(bad(format!(
                        "tensor {name} width {cols} is not a multiple of {BLOCK}"
                    )));
                }
                Some(scale_name(&name, kind)?)
            }
            MatrixKind::Mxfp4 => {
                if !cols.is_multiple_of(BLOCK) {
                    return Err(bad(format!(
                        "tensor {name} width {cols} is not a multiple of {BLOCK}"
                    )));
                }
                Some(scale_name(&name, kind)?)
            }
        };
        {
            let guard = lock(&manifest)?;
            let fact = guard
                .tensor(&name)
                .ok_or_else(|| bad(format!("tensor {name} is missing")))?;
            let expected = match kind {
                MatrixKind::Bf16 | MatrixKind::Mxfp8 => vec![rows as u64, cols as u64],
                MatrixKind::Mxfp4 => vec![rows as u64, (cols / 2) as u64],
            };
            let expected_storage = match kind {
                MatrixKind::Bf16 | MatrixKind::Mxfp8 => StorageClass::Bf16,
                MatrixKind::Mxfp4 => StorageClass::PackedMxfp4,
            };
            if fact.shape != expected || fact.storage != expected_storage {
                return Err(bad(format!(
                    "tensor {name} has unexpected shape {:?} or storage {:?}",
                    fact.shape, fact.storage
                )));
            }
            if let Some(scale_name) = &scale {
                let scale = guard
                    .tensor(scale_name)
                    .ok_or_else(|| bad(format!("scale tensor {scale_name} is missing")))?;
                let (shape, storage) = match kind {
                    MatrixKind::Mxfp8 => {
                        (vec![rows as u64, (cols / BLOCK) as u64], StorageClass::F32)
                    }
                    MatrixKind::Mxfp4 => (
                        vec![rows as u64, (cols / BLOCK) as u64],
                        StorageClass::PackedMxfp4Scale,
                    ),
                    MatrixKind::Bf16 => unreachable!(),
                };
                if scale.shape != shape || scale.storage != storage {
                    return Err(bad(format!(
                        "scale tensor {scale_name} has unexpected shape {:?} or storage {:?}",
                        scale.shape, scale.storage
                    )));
                }
            }
        }
        Ok(Self {
            manifest,
            name,
            scale,
            kind,
            rows,
            cols,
            permute,
        })
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }
    pub(crate) fn cols(&self) -> usize {
        self.cols
    }
    fn scale_name(&self) -> Option<&str> {
        self.scale.as_deref()
    }
}

fn scale_name(name: &str, kind: MatrixKind) -> Result<String, EngError> {
    match kind {
        MatrixKind::Bf16 => Err(bad("BF16 matrix has no scale tensor".into())),
        MatrixKind::Mxfp8 => name
            .strip_suffix(".weight")
            .map(|prefix| format!("{prefix}.qscale_weight"))
            .ok_or_else(|| bad(format!("matrix tensor {name} does not end in .weight"))),
        MatrixKind::Mxfp4 => name
            .strip_suffix(".weight")
            .map(|prefix| format!("{prefix}.weight_scale"))
            .ok_or_else(|| bad(format!("matrix tensor {name} does not end in .weight"))),
    }
}

pub(crate) struct CheckpointProjector {
    manifest: Arc<Mutex<CheckpointManifest>>,
    raw: Vec<u8>,
    scales: Vec<u8>,
    row: Vec<f32>,
}

impl CheckpointProjector {
    pub(crate) fn new(manifest: Arc<Mutex<CheckpointManifest>>) -> Self {
        Self {
            manifest,
            raw: Vec::new(),
            scales: Vec::new(),
            row: Vec::new(),
        }
    }

    pub(crate) fn linear(
        &mut self,
        matrix: &CheckpointMatrix,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        if x.len() != matrix.cols {
            return Err(EngError::BadRequest(format!(
                "checkpoint projection: {} takes {} inputs, got {}",
                matrix.name,
                matrix.cols,
                x.len()
            )));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(matrix.rows)
            .map_err(|error| EngError::MemoryPlan(error.to_string()))?;
        result.resize(matrix.rows, 0.0);
        match matrix.kind {
            MatrixKind::Bf16 => self.linear_bf16(matrix, x, &mut result)?,
            MatrixKind::Mxfp8 => self.linear_mxfp8(matrix, x, &mut result)?,
            MatrixKind::Mxfp4 => self.linear_mxfp4(matrix, x, &mut result)?,
        }
        Ok(result)
    }

    fn read_manifest_range(
        &mut self,
        name: &str,
        offset: u64,
        length: usize,
        scale: bool,
    ) -> Result<(), EngError> {
        let Self {
            manifest,
            raw,
            scales,
            ..
        } = self;
        let mut guard = lock(manifest)?;
        let buffer = if scale { &mut *scales } else { &mut *raw };
        buffer.resize(length, 0);
        guard.read_tensor_range_into(name, offset, buffer)
    }

    fn linear_bf16(
        &mut self,
        matrix: &CheckpointMatrix,
        x: &[f32],
        result: &mut [f32],
    ) -> Result<(), EngError> {
        let row_bytes = matrix
            .cols
            .checked_mul(2)
            .ok_or_else(|| bad(format!("tensor {} row size overflows", matrix.name)))?;
        let chunk_rows = (CHUNK_BYTES / row_bytes).max(1);
        for first in (0..matrix.rows).step_by(chunk_rows) {
            let count = (matrix.rows - first).min(chunk_rows);
            self.read_manifest_range(
                &matrix.name,
                (first as u64)
                    .checked_mul(row_bytes as u64)
                    .ok_or_else(|| bad(format!("tensor {} offset overflows", matrix.name)))?,
                count * row_bytes,
                false,
            )?;
            self.row.resize(matrix.cols, 0.0);
            for index in 0..count {
                decode_bf16_row(
                    &self.raw[index * row_bytes..(index + 1) * row_bytes],
                    &mut self.row,
                );
                let value = dot(x, &self.row)?;
                let source = first + index;
                if let Some(perm) = matrix.permute {
                    result[permuted_row(perm, source)] = value;
                } else {
                    result[source] = value;
                }
            }
        }
        Ok(())
    }

    fn linear_mxfp8(
        &mut self,
        matrix: &CheckpointMatrix,
        x: &[f32],
        result: &mut [f32],
    ) -> Result<(), EngError> {
        let scale_name = matrix
            .scale_name()
            .ok_or_else(|| bad(format!("tensor {} is missing its scale name", matrix.name)))?;
        let row_bytes = matrix
            .cols
            .checked_mul(2)
            .ok_or_else(|| bad(format!("tensor {} row size overflows", matrix.name)))?;
        let scale_row_bytes = (matrix.cols / BLOCK)
            .checked_mul(4)
            .ok_or_else(|| bad(format!("tensor {} scale row overflows", matrix.name)))?;
        let chunk_rows = (CHUNK_BYTES / (row_bytes + scale_row_bytes)).max(1);
        for first in (0..matrix.rows).step_by(chunk_rows) {
            let count = (matrix.rows - first).min(chunk_rows);
            let offset = (first as u64)
                .checked_mul(row_bytes as u64)
                .ok_or_else(|| bad(format!("tensor {} offset overflows", matrix.name)))?;
            self.read_manifest_range(&matrix.name, offset, count * row_bytes, false)?;
            let scale_offset = (first as u64)
                .checked_mul(scale_row_bytes as u64)
                .ok_or_else(|| bad(format!("tensor {scale_name} offset overflows")))?;
            self.read_manifest_range(scale_name, scale_offset, count * scale_row_bytes, true)?;
            self.row.resize(matrix.cols, 0.0);
            for index in 0..count {
                let weights = &self.raw[index * row_bytes..(index + 1) * row_bytes];
                let scales = &self.scales[index * scale_row_bytes..(index + 1) * scale_row_bytes];
                for (block, block_scale) in scales.as_chunks::<4>().0.iter().enumerate() {
                    let scale = f32::from_le_bytes(*block_scale);
                    qscale_exponent(scale, matrix, block)?;
                    let codes = &weights[block * BLOCK * 2..(block + 1) * BLOCK * 2];
                    for (j, pair) in codes.as_chunks::<2>().0.iter().enumerate() {
                        let raw = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
                        let scaled = quantize_e4m3(raw / scale)?;
                        self.row[block * BLOCK + j] = scaled * scale;
                    }
                }
                let value = dot(x, &self.row)?;
                let source = first + index;
                if let Some(perm) = matrix.permute {
                    result[permuted_row(perm, source)] = value;
                } else {
                    result[source] = value;
                }
            }
        }
        Ok(())
    }

    fn linear_mxfp4(
        &mut self,
        matrix: &CheckpointMatrix,
        x: &[f32],
        result: &mut [f32],
    ) -> Result<(), EngError> {
        let scale_name = matrix
            .scale_name()
            .ok_or_else(|| bad(format!("tensor {} is missing its scale name", matrix.name)))?;
        let packed_row_bytes = matrix.cols / 2;
        let scale_row_bytes = matrix.cols / BLOCK;
        let chunk_rows = (CHUNK_BYTES / (packed_row_bytes + scale_row_bytes)).max(1);
        for first in (0..matrix.rows).step_by(chunk_rows) {
            let count = (matrix.rows - first).min(chunk_rows);
            self.read_manifest_range(
                &matrix.name,
                (first as u64)
                    .checked_mul(packed_row_bytes as u64)
                    .ok_or_else(|| bad(format!("tensor {} offset overflows", matrix.name)))?,
                count * packed_row_bytes,
                false,
            )?;
            self.read_manifest_range(
                scale_name,
                (first as u64)
                    .checked_mul(scale_row_bytes as u64)
                    .ok_or_else(|| bad(format!("tensor {scale_name} offset overflows")))?,
                count * scale_row_bytes,
                true,
            )?;
            self.row.resize(matrix.cols, 0.0);
            for index in 0..count {
                let packed = &self.raw[index * packed_row_bytes..(index + 1) * packed_row_bytes];
                let scales = &self.scales[index * scale_row_bytes..(index + 1) * scale_row_bytes];
                for (block, &code) in scales.iter().enumerate() {
                    let scale = e8m0_scale(code)?;
                    let bytes = &packed[block * (BLOCK / 2)..(block + 1) * (BLOCK / 2)];
                    for (j, &byte) in bytes.iter().enumerate() {
                        self.row[block * BLOCK + 2 * j] =
                            E2M1_VALUES[usize::from(byte & 0x0f)] * scale;
                        self.row[block * BLOCK + 2 * j + 1] =
                            E2M1_VALUES[usize::from(byte >> 4)] * scale;
                    }
                }
                let value = dot(x, &self.row)?;
                let source = first + index;
                if let Some(perm) = matrix.permute {
                    result[permuted_row(perm, source)] = value;
                } else {
                    result[source] = value;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn rows(
        &mut self,
        table: &CheckpointMatrix,
        wanted: &[u32],
    ) -> Result<Vec<f32>, EngError> {
        if table.kind != MatrixKind::Bf16 || table.permute.is_some() {
            return Err(bad(format!(
                "tensor {} is not a plain BF16 embedding table",
                table.name
            )));
        }
        let mut out = Vec::new();
        let values = wanted
            .len()
            .checked_mul(table.cols)
            .ok_or_else(|| EngError::MemoryPlan("checkpoint embedding size overflows".into()))?;
        out.try_reserve_exact(values)
            .map_err(|error| EngError::MemoryPlan(error.to_string()))?;
        let row_bytes = table
            .cols
            .checked_mul(2)
            .ok_or_else(|| bad(format!("tensor {} row size overflows", table.name)))?;
        self.row.resize(table.cols, 0.0);
        for &id in wanted {
            let row = id as usize;
            if row >= table.rows {
                return Err(EngError::BadRequest(format!(
                    "checkpoint embedding: token {id} is out of range"
                )));
            }
            self.read_manifest_range(
                &table.name,
                (row as u64)
                    .checked_mul(row_bytes as u64)
                    .ok_or_else(|| bad(format!("tensor {} offset overflows", table.name)))?,
                row_bytes,
                false,
            )?;
            decode_bf16_row(&self.raw[..row_bytes], &mut self.row);
            out.extend_from_slice(&self.row);
        }
        Ok(out)
    }
}

impl Projector for CheckpointProjector {
    type Weight = CheckpointMatrix;

    fn linear(&mut self, weight: &CheckpointMatrix, x: &[f32]) -> Result<Vec<f32>, EngError> {
        CheckpointProjector::linear(self, weight, x)
    }

    fn expert_linear(
        &mut self,
        _stack: &CheckpointMatrix,
        _expert: u32,
        _x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        Err(EngError::BadRequest(
            "checkpoint matrices do not have an expert axis".into(),
        ))
    }

    fn rows(&mut self, table: &CheckpointMatrix, wanted: &[u32]) -> Result<Vec<f32>, EngError> {
        CheckpointProjector::rows(self, table, wanted)
    }
}

fn lock<'a>(
    manifest: &'a Arc<Mutex<CheckpointManifest>>,
) -> Result<MutexGuard<'a, CheckpointManifest>, EngError> {
    manifest
        .lock()
        .map_err(|_| EngError::Checkpoint("nemochonk checkpoint: manifest lock poisoned".into()))
}

pub(crate) fn permuted_row(perm: RowPermutation, source: usize) -> usize {
    let d = source % perm.width;
    let t = source / perm.width;
    let update = t % perm.updates;
    let head = t / perm.updates;
    (update * perm.groups + head) * perm.width + d
}

fn decode_bf16_row(bytes: &[u8], out: &mut [f32]) {
    for (value, raw) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *value = f32::from_bits(u32::from(u16::from_le_bytes(*raw)) << 16);
    }
}

fn qscale_exponent(scale: f32, matrix: &CheckpointMatrix, block: usize) -> Result<u32, EngError> {
    let bits = scale.to_bits();
    let exponent = (bits >> 23) & 0xff;
    if bits & 0x807f_ffff != 0 || exponent == 0 || exponent > 254 {
        return Err(bad(format!(
            "tensor {} block {block} qscale is not a positive normal power of two",
            matrix.name
        )));
    }
    Ok(exponent)
}

fn quantize_e4m3(value: f32) -> Result<f32, EngError> {
    if !value.is_finite() {
        return Err(bad("non-finite weight scaled for E4M3FN".into()));
    }
    let magnitude = value.abs().min(448.0);
    let rounded = if magnitude < 0.015625 {
        (magnitude / 0.001953125).round_ties_even() * 0.001953125
    } else {
        let exponent = ((magnitude.to_bits() >> 23) as i32) - 127;
        let step_bits = u32::try_from(exponent - 3 + 127)
            .map_err(|_| bad("E4M3FN rounding exponent out of range".into()))?;
        let step = f32::from_bits(step_bits << 23);
        (magnitude / step).round_ties_even() * step
    };
    let rounded = rounded.min(448.0);
    let code = e4m3_code(rounded)?;
    Ok(E4M3_VALUES[usize::from(code)] * value.signum())
}

fn e4m3_code(magnitude: f32) -> Result<u8, EngError> {
    if magnitude == 0.0 {
        return Ok(0);
    }
    if magnitude > 448.0 {
        return Err(bad("E4M3FN magnitude exceeds 448".into()));
    }
    let exponent = ((magnitude.to_bits() >> 23) as i32) - 127;
    if exponent < -6 {
        let fraction = (magnitude / 0.001953125).round() as u8;
        return Ok(fraction.min(7));
    }
    let significand = magnitude / f32::from_bits(((exponent + 127) as u32) << 23);
    let mut fraction = ((significand - 1.0) * 8.0).round() as i32;
    let mut exponent = exponent;
    if fraction == 8 {
        fraction = 0;
        exponent += 1;
    }
    if exponent > 8 || (exponent == 8 && fraction > 6) {
        return Ok(0x7e);
    }
    Ok((((exponent + 7) << 3) | fraction) as u8)
}

fn e8m0_scale(code: u8) -> Result<f32, EngError> {
    if code == 255 {
        return Err(bad("MXFP4 E8M0 scale is NaN".into()));
    }
    Ok(f32::from_bits(if code == 0 {
        1 << 22
    } else {
        u32::from(code) << 23
    }))
}

fn bad(message: String) -> EngError {
    EngError::Checkpoint(format!("checkpoint projection: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_permutation_moves_updates_before_heads() {
        let perm = RowPermutation {
            groups: 2,
            updates: 3,
            width: 2,
        };
        // Source layout [head][update][element] -> output [update][head][element].
        let source = [10usize, 11, 20, 21, 30, 31, 40, 41, 50, 51, 60, 61];
        let mut output = [0usize; 12];
        for (row, &value) in source.iter().enumerate() {
            output[permuted_row(perm, row)] = value;
        }
        assert_eq!(output, [10, 11, 40, 41, 20, 21, 50, 51, 30, 31, 60, 61]);
    }

    #[test]
    fn e4m3_quantization_matches_ties_to_even_and_clamps() {
        for (value, want) in [
            (0.0, 0.0),
            (448.0, 448.0),
            (449.0, 448.0),
            (0.001953125, 0.001953125),
            (0.0009765625, 0.0),
            (0.015625, 0.015625),
            (0.0029296875, 0.00390625),
            (-448.0, -448.0),
            (1.0625, 1.0),
            (1.125, 1.125),
        ] {
            assert_eq!(quantize_e4m3(value).unwrap(), want, "{value}");
        }
        assert_eq!(e4m3_code(1.0).unwrap(), 0x38);
        assert_eq!(e4m3_code(448.0).unwrap(), 0x7e);
        assert_eq!(e4m3_code(0.001953125).unwrap(), 0x01);
    }
}
