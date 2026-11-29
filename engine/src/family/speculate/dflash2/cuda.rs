//! CUDA linear projection backend for the shared DFlash2 drafter.
//!
//! Uploads the `2 + 9 * block_count` dense projection matrices (`fc.weight`, `selector_hidden.weight`,
//! and per-layer attention/FFN/conv projections) in their native GGUF quantization (`Q8_0`, `BF16`,
//! `F16`, `F32`) and executes them through the shared `dense_gemv` kernel. Selector codebooks
//! (`selector_predecessor.weight`, `selector_successor.weight`) remain on host because only
//! `1 + selector_top_k` rows are read per draft position.

use std::collections::HashMap;

use super::{Dflash2Config, bad, block::Rows};
use crate::{
    EngError,
    kernels::cuda::{
        CHUNK_LIMIT, CudaContext, DeviceBuffer, DeviceStream,
        resident::dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape, dense_gemv_bytes},
    },
    weights::GgufWeights,
};

struct DeviceMatrix {
    dtype: DenseDtype,
    rows: usize,
    cols: usize,
    weights: DeviceBuffer,
}

/// Resident CUDA projection matrices and reusable activation scratch for one DFlash2 drafter.
pub(crate) struct Dflash2Cuda {
    matrices: HashMap<String, DeviceMatrix>,
    scratch_x: DeviceBuffer,
    scratch_y: DeviceBuffer,
    tile_rows: usize,
    stream: DeviceStream,
    resident_bytes: usize,
}

impl Dflash2Cuda {
    /// Validates geometry and VRAM headroom against `reserve_floor`, then uploads all DFlash2
    /// projection matrices onto `cuda`.
    pub(crate) fn load(
        cuda: &CudaContext,
        weights: &GgufWeights,
        config: &Dflash2Config,
        reserve_floor: impl Fn(u64) -> u64,
    ) -> Result<Self, EngError> {
        let names = projection_names(config.block_count);
        let h = weights.header();
        let mut weight_bytes = 0u128;
        let mut max_width = 0usize;
        let mut shapes = Vec::with_capacity(names.len());
        for name in &names {
            let tensor = h
                .tensor(name)
                .ok_or_else(|| bad(format!("missing DFlash2 tensor {name}")))?;
            let dims = tensor.dims();
            if dims.len() != 2 {
                return Err(bad(format!("DFlash2 tensor {name} is not 2D")));
            }
            let cols = dims[0] as usize;
            let rows = dims[1] as usize;
            let dtype = DenseDtype::from_gguf(tensor.ggml_type()).ok_or_else(|| {
                bad(format!(
                    "unsupported CUDA DFlash2 matrix dtype for {name}: {}",
                    tensor.ggml_type().name()
                ))
            })?;
            dense_gemv_bytes(DenseGemvShape::packed(1, rows, cols), dtype)?;
            weight_bytes += tensor.byte_len() as u128;
            max_width = max_width.max(cols).max(rows);
            shapes.push((name.clone(), dtype, rows, cols));
        }

        let row_bytes = size_of::<f32>() * max_width;
        let max_tile = DenseGemvShape::MAX_ACTIVATION_ROWS.min((CHUNK_LIMIT / row_bytes).max(1));
        let tile_rows = config.block_size.max(64).min(max_tile);
        let scratch_bytes = tile_rows * row_bytes;
        let total_bytes = weight_bytes + 2 * scratch_bytes as u128;
        let total_bytes = usize::try_from(total_bytes)
            .map_err(|_| EngError::MemoryPlan("CUDA DFlash2 allocation size overflows".into()))?;

        let before = cuda.memory_info()?.free as u64;
        let available = before.saturating_sub(reserve_floor(total_bytes as u64));
        if before < reserve_floor(0) || total_bytes as u64 > available {
            return Err(EngError::MemoryPlan(format!(
                "CUDA DFlash2 needs {total_bytes} device bytes after target placement and headroom, {available} available"
            )));
        }

        let mut matrices = HashMap::with_capacity(shapes.len());
        for (name, dtype, rows, cols) in shapes {
            let (_, raw) = weights.read_tensor(&name)?;
            let buffer = cuda.allocate(raw.len())?;
            for (idx, chunk) in raw.chunks(CHUNK_LIMIT).enumerate() {
                cuda.upload_at(&buffer, idx * CHUNK_LIMIT, chunk)?;
            }
            matrices.insert(
                name,
                DeviceMatrix {
                    dtype,
                    rows,
                    cols,
                    weights: buffer,
                },
            );
        }

        let scratch_x = cuda.allocate(scratch_bytes)?;
        let scratch_y = cuda.allocate(scratch_bytes)?;
        let stream = cuda.stream()?;

        let free = cuda.memory_info()?.free as u64;
        let charged = before.saturating_sub(free);
        if free < reserve_floor(charged) {
            return Err(EngError::MemoryPlan(format!(
                "CUDA DFlash2 left {free} free device bytes after allocation, below the reserve floor"
            )));
        }

        Ok(Self {
            matrices,
            scratch_x,
            scratch_y,
            tile_rows,
            stream,
            resident_bytes: total_bytes,
        })
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub(crate) fn project(
        &self,
        cuda: &CudaContext,
        name: &str,
        rows: &Rows,
    ) -> Result<Rows, EngError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mat = self
            .matrices
            .get(name)
            .ok_or_else(|| bad(format!("CUDA DFlash2 missing resident matrix {name}")))?;
        let mut out = Vec::with_capacity(rows.len());
        for tile in rows.chunks(self.tile_rows) {
            if tile.iter().any(|r| r.len() != mat.cols) {
                return Err(bad(format!(
                    "CUDA DFlash2 input width mismatch for {name} (expected {})",
                    mat.cols
                )));
            }
            let shape = DenseGemvShape::packed(tile.len(), mat.rows, mat.cols);
            let input: Vec<u8> = tile
                .iter()
                .flat_map(|r| r.iter())
                .flat_map(|x| x.to_le_bytes())
                .collect();
            self.scratch_x.write_at_enqueue(&self.stream, 0, &input)?;
            let mut raw_out = vec![0u8; tile.len() * mat.rows * 4];
            cuda.dense_gemv(
                &self.stream,
                DenseGemvCall {
                    shape,
                    dtype: mat.dtype,
                    w: mat.weights.range(0, mat.weights.bytes())?,
                    x: self.scratch_x.range(0, input.len())?,
                    y: self.scratch_y.range(0, raw_out.len())?,
                },
            )?;
            self.scratch_y.read_at(&self.stream, 0, &mut raw_out)?;
            for row_bytes in raw_out.chunks_exact(mat.rows * 4) {
                out.push(
                    row_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .collect(),
                );
            }
        }
        Ok(out)
    }
}

fn projection_names(block_count: usize) -> Vec<String> {
    let mut names = Vec::with_capacity(2 + block_count * 9);
    names.push("fc.weight".to_owned());
    names.push("selector_hidden.weight".to_owned());
    for i in 0..block_count {
        for suffix in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
            "attn_conv_proj",
            "ffn_conv_proj",
        ] {
            names.push(format!("blk.{i}.{suffix}.weight"));
        }
    }
    names
}
