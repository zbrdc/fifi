//! GGUF weight loader for `nemotron_h_moe` backed by Fifi's shared [`GgufWeights`]
//! and [`dequantize_into`] (supporting `Q8_0`, `Q5_0`, `IQ4_NL`, `MXFP4`, `F32`, `F16`, `BF16`).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::{
    EngError,
    tensor::{Dtype, Tensor},
    weights::{GgufLimits, GgufTensor, GgufType, GgufWeights, dequantize_into},
};

use super::{FAMILY, NemotronHMoeSpec};

/// Maximum accepted GGUF header and single-tensor payload bounds for `nemotron_h_moe`.
pub(crate) const LIMITS: GgufLimits = GgufLimits {
    max_header_bytes: 64 << 20,
    max_tensor_bytes: 16 << 30,
};

/// Selects the single `.gguf` file in `model_dir` (or accepts `model_dir` if it is a `.gguf` file).
pub(crate) fn select_gguf(model_dir: &Path) -> Result<PathBuf, EngError> {
    if model_dir.is_file() {
        return Ok(model_dir.to_path_buf());
    }
    let mut found = Vec::new();
    let entries = std::fs::read_dir(model_dir)
        .map_err(|e| err(format!("read {}: {e}", model_dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| err(format!("read dir entry: {e}")))?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            found.push(path);
        }
    }
    found.sort();
    match found.as_slice() {
        [single] => Ok(single.clone()),
        [] => Err(err(format!("no .gguf file found in {}", model_dir.display()))),
        many => Err(err(format!(
            "found {} .gguf files in {}; keep one model file per directory",
            many.len(),
            model_dir.display()
        ))),
    }
}

/// Validated `nemotron_h_moe` GGUF handle with shared on-demand tensor reading & dequantization.
pub(crate) struct Weights {
    pub(crate) spec: NemotronHMoeSpec,
    gguf: Arc<GgufWeights>,
}

impl Weights {
    /// Opens a `nemotron_h_moe` GGUF file, parses its spec, and validates every expected tensor.
    pub(crate) fn open(path: &Path) -> Result<Self, EngError> {
        let gguf = Arc::new(GgufWeights::open_any_type(path, LIMITS, None)?);
        let spec = NemotronHMoeSpec::from_header_file(gguf.header(), path)?;
        let weights = Self { spec, gguf };
        weights.verify_inventory()?;
        Ok(weights)
    }

    pub(crate) fn spec(&self) -> &NemotronHMoeSpec {
        &self.spec
    }

    pub(crate) fn path(&self) -> &Path {
        &self.gguf.paths()[0]
    }

    pub(crate) fn tensor_info(&self, name: &str) -> Result<&GgufTensor, EngError> {
        self.gguf
            .header()
            .tensor(name)
            .ok_or_else(|| err(format!("missing required tensor {name}")))
    }

    fn verify_inventory(&self) -> Result<(), EngError> {
        for name in self.spec.expected_tensors() {
            let info = self.tensor_info(&name)?;
            if !supported_type(info.ggml_type()) {
                return Err(err(format!(
                    "tensor {name} uses unsupported GGUF type {:?}",
                    info.ggml_type()
                )));
            }
        }
        Ok(())
    }

    /// Reads one full tensor into host F32 bytes, dequantizing through shared `gguf_dequant`.
    pub(crate) fn read_f32(&self, name: &str) -> Result<Vec<f32>, EngError> {
        let info = self.tensor_info(name)?;
        let values = info.element_count() as usize;
        let (ty, raw) = self.gguf.read_tensor(name)?;
        let mut out = vec![0.0f32; values];
        dequantize_into(ty, &raw, &mut out)
            .map_err(|e| err(format!("dequantize {name} ({ty:?}): {e:?}")))?;
        Ok(out)
    }

    /// Reads one full tensor as an F32 [`Tensor`] with the requested row-major shape.
    pub(crate) fn read_f32_tensor(&self, name: &str, shape: &[u32]) -> Result<Tensor, EngError> {
        let vals = self.read_f32(name)?;
        let expected = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| err(format!("tensor {name} shape overflow")))?;
        if vals.len() != expected {
            return Err(err(format!(
                "tensor {name} has {} elements, expected {expected} for shape {shape:?}",
                vals.len()
            )));
        }
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Tensor::try_from_host(Dtype::F32, shape.to_vec(), bytes)
    }

    /// Reads a GGUF `ssm_a` tensor (stored as `-exp(A_log)`) and returns `A_log = (-ssm_a).ln()`
    /// so Fifi's shared `nemotron35::forward::mamba` receives the exact `A_log` parameter.
    pub(crate) fn read_ssm_a_as_log(&self, name: &str, heads: u32) -> Result<Tensor, EngError> {
        let vals = self.read_f32(name)?;
        if vals.len() != heads as usize {
            return Err(err(format!(
                "{name} has {} elements, expected {heads}",
                vals.len()
            )));
        }
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for (i, a) in vals.into_iter().enumerate() {
            if !a.is_finite() || a >= 0.0 {
                return Err(err(format!(
                    "{name}[{i}] = {a}; expected strictly negative finite -exp(A_log)"
                )));
            }
            bytes.extend_from_slice(&(-a).ln().to_le_bytes());
        }
        Tensor::try_from_host(Dtype::F32, vec![heads], bytes)
    }

    /// Reads one contiguous row `[cols]` from a 2D matrix or one expert slice `[rows, cols]`
    /// from a 3D stacked expert tensor (`dims = [cols, rows, experts]`) without reading the
    /// whole tensor.
    pub(crate) fn read_slice_f32(
        &self,
        name: &str,
        slice_index: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<f32>, EngError> {
        let info = self.tensor_info(name)?;
        let ty = info.ggml_type();
        let values_per_slice = cols
            .checked_mul(rows)
            .ok_or_else(|| err(format!("tensor {name} slice overflow")))?;
        let block_values = ty.block_elems() as usize;
        let block_bytes = ty.block_bytes() as usize;
        if !values_per_slice.is_multiple_of(block_values) {
            return Err(err(format!(
                "tensor {name} slice {values_per_slice} is not divisible by {ty:?} block size {block_values}",
            )));
        }
        let slice_bytes = (values_per_slice / block_values)
            .checked_mul(block_bytes)
            .ok_or_else(|| err(format!("tensor {name} slice bytes overflow")))?;
        let offset = slice_index
            .checked_mul(slice_bytes)
            .ok_or_else(|| err(format!("tensor {name} offset overflow")))?;
        let mut raw = vec![0u8; slice_bytes];
        self.gguf.read_range(name, offset as u64, &mut raw)?;
        let mut out = vec![0.0f32; values_per_slice];
        dequantize_into(ty, &raw, &mut out)
            .map_err(|e| err(format!("dequantize {name}[{slice_index}] ({ty:?}): {e:?}")))?;
        Ok(out)
    }

    /// Reads one expert matrix `[rows, cols]` from a 3D expert stack as an F32 [`Tensor`].
    pub(crate) fn read_expert_tensor(
        &self,
        name: &str,
        expert_index: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor, EngError> {
        let vals = self.read_slice_f32(name, expert_index, cols, rows)?;
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Tensor::try_from_host(Dtype::F32, vec![rows as u32, cols as u32], bytes)
    }
}

/// Every GGML quant type used by FiskQ Cascade-3 (`Q8_0`, `Q5_0`, `IQ4_NL`, `MXFP4`) plus plain floats.
pub(crate) fn supported_type(ty: GgufType) -> bool {
    matches!(
        ty,
        GgufType::F32
            | GgufType::F16
            | GgufType::Bf16
            | GgufType::Q80
            | GgufType::Q50
            | GgufType::Iq4Nl
            | GgufType::Mxfp4
            | GgufType::Q40
            | GgufType::Q4K
            | GgufType::Q5K
            | GgufType::Q6K
    )
}

fn err(msg: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("{FAMILY} weights: {}", msg.into()))
}
