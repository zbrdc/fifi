//! CUDA linear projection backend for the shared DFlash2 drafter.
//!
//! Uploads the `2 + 9 * block_count` dense projection matrices (`fc.weight`, `selector_hidden.weight`,
//! and per-layer attention/FFN/conv projections) in their native GGUF quantization (`Q8_0`, `BF16`,
//! `F16`, `F32`) and executes them through the shared `dense_gemv` kernel. Wide matrices such as
//! `fc.weight` (whose concatenated target taps exceed `dense_gemv`'s 12,288-column kernel cap, e.g.
//! `20,480` on SenseNova-Loop and `51,200` on Raon-1) are transparently split along columns into
//! block-aligned slices and summed across slices. Selector codebooks (`selector_predecessor.weight`,
//! `selector_successor.weight`) remain on host because only `1 + selector_top_k` rows are read per
//! draft position.

use std::collections::HashMap;

use super::{Dflash2Config, bad, block::Rows};
use crate::{
    EngError,
    kernels::cuda::{
        BorrowedNativeWeight, CHUNK_LIMIT, CudaContext, DeviceBuffer, DeviceStream,
        prefill::gemm_q::{
            self, GemmQDenseNativeCall, GemmQQuantizeCall, gemm_q_act_bytes,
            gemm_q_fixup_bytes_for_sm,
        },
        resident::{
            dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape, dense_gemv_bytes},
            matvec_q::{MatvecCall, QuantType},
            quantize_q8_1::{QuantizeCall, q8_1_bytes},
        },
    },
    weights::{GgufType, GgufWeights},
};

/// Safe column slice ceiling for `dense_gemv` (<= `GEMV_MAX_COLS = 12288`, block-aligned).
const MAX_DENSE_COL_CHUNK: usize = 8192;
/// Safe column slice ceiling for native `matvec_q_invariant` / `gemm_q` (<= `K_MAX = 32768`).
const MAX_NATIVE_COL_CHUNK: usize = 24_576;
/// Maximum columns handled in one `matvec_q_invariant` launch.
const MAX_INVARIANT_COLS: usize = 16;

struct MatrixChunk {
    col_start: usize,
    cols: usize,
    weights: DeviceBuffer,
}

struct DeviceMatrix {
    dtype: DenseDtype,
    quant: Option<QuantType>,
    rows: usize,
    cols: usize,
    chunks: Vec<MatrixChunk>,
}

/// Resident CUDA projection matrices and reusable activation scratch for one DFlash2 drafter.
pub(crate) struct Dflash2Cuda {
    matrices: HashMap<String, DeviceMatrix>,
    scratch_x: DeviceBuffer,
    scratch_q8: DeviceBuffer,
    scratch_y: DeviceBuffer,
    fixup: DeviceBuffer,
    ampere: bool,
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
        let mut max_gemm_k = 0usize;
        let mut specs = Vec::with_capacity(names.len());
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
            let gguf_ty = tensor.ggml_type();
            let quant = QuantType::from_gguf(gguf_ty).filter(|&q| gemm_q::dense_takes(q));
            let dtype = if gguf_ty == GgufType::F32 {
                DenseDtype::F32
            } else {
                DenseDtype::from_gguf(gguf_ty).ok_or_else(|| {
                    bad(format!(
                        "unsupported CUDA DFlash2 matrix dtype for {name}: {}",
                        gguf_ty.name()
                    ))
                })?
            };
            let max_chunk = if quant.is_some() {
                MAX_NATIVE_COL_CHUNK
            } else {
                MAX_DENSE_COL_CHUNK
            };
            let chunk_ranges = column_chunks(cols, gguf_ty.block_elems() as usize, max_chunk)?;
            for &(_, chunk_cols) in &chunk_ranges {
                if quant.is_none() {
                    dense_gemv_bytes(DenseGemvShape::packed(1, rows, chunk_cols), dtype)?;
                } else if chunk_cols >= 256 && chunk_cols.is_multiple_of(256) {
                    max_gemm_k = max_gemm_k.max(chunk_cols);
                }
                max_width = max_width.max(chunk_cols);
            }
            weight_bytes += tensor.byte_len() as u128;
            max_width = max_width.max(rows);
            specs.push((
                name.clone(),
                gguf_ty,
                dtype,
                quant,
                rows,
                cols,
                chunk_ranges,
            ));
        }

        let row_bytes = size_of::<f32>() * max_width;
        let max_tile = DenseGemvShape::MAX_ACTIVATION_ROWS.min((CHUNK_LIMIT / row_bytes).max(1));
        let tile_rows = config.block_size.max(64).min(max_tile);
        let scratch_bytes = tile_rows * row_bytes;
        let q8_matvec = q8_1_bytes(max_width, tile_rows).ok_or_else(|| {
            EngError::MemoryPlan("CUDA DFlash2 q8_1 scratch size overflows".into())
        })?;
        let q8_gemm = if max_gemm_k >= 256 {
            gemm_q_act_bytes(max_gemm_k, tile_rows)?
        } else {
            0
        };
        let q8_bytes = q8_matvec.max(q8_gemm);
        let fixup_bytes = gemm_q_fixup_bytes_for_sm(cuda.sm_count() as usize)?;
        let total_bytes =
            weight_bytes + 2 * scratch_bytes as u128 + q8_bytes as u128 + fixup_bytes as u128;
        let total_bytes = usize::try_from(total_bytes)
            .map_err(|_| EngError::MemoryPlan("CUDA DFlash2 allocation size overflows".into()))?;

        let before = cuda.memory_info()?.free as u64;
        let available = before.saturating_sub(reserve_floor(total_bytes as u64));
        if before < reserve_floor(0) || total_bytes as u64 > available {
            return Err(EngError::MemoryPlan(format!(
                "CUDA DFlash2 needs {total_bytes} device bytes after target placement and headroom, {available} available"
            )));
        }

        let mut matrices = HashMap::with_capacity(specs.len());
        for (name, gguf_ty, dtype, quant, rows, cols, chunk_ranges) in specs {
            let (_, raw) = weights.read_tensor(&name)?;
            let mut chunks = Vec::with_capacity(chunk_ranges.len());
            if chunk_ranges.len() == 1 {
                let buffer = upload_buffer(cuda, &raw)?;
                chunks.push(MatrixChunk {
                    col_start: 0,
                    cols,
                    weights: buffer,
                });
            } else {
                let block_elems = gguf_ty.block_elems() as usize;
                let block_bytes = gguf_ty.block_bytes() as usize;
                let full_row_bytes = (cols / block_elems) * block_bytes;
                for (col_start, chunk_cols) in chunk_ranges {
                    let byte_off = (col_start / block_elems) * block_bytes;
                    let slice_bytes = (chunk_cols / block_elems) * block_bytes;
                    let mut packed = Vec::with_capacity(rows * slice_bytes);
                    for r in 0..rows {
                        let base = r * full_row_bytes + byte_off;
                        packed.extend_from_slice(&raw[base..base + slice_bytes]);
                    }
                    let buffer = upload_buffer(cuda, &packed)?;
                    chunks.push(MatrixChunk {
                        col_start,
                        cols: chunk_cols,
                        weights: buffer,
                    });
                }
            }
            matrices.insert(
                name,
                DeviceMatrix {
                    dtype,
                    quant,
                    rows,
                    cols,
                    chunks,
                },
            );
        }

        let scratch_x = cuda.allocate(scratch_bytes)?;
        let scratch_q8 = cuda.allocate(q8_bytes)?;
        let scratch_y = cuda.allocate(scratch_bytes)?;
        let fixup = cuda.allocate(fixup_bytes)?;
        let ampere = cuda.is_ampere().unwrap_or(false);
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
            scratch_q8,
            scratch_y,
            fixup,
            ampere,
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
            let mut accum = vec![vec![0.0f32; mat.rows]; tile.len()];
            let mut raw_out = vec![0u8; tile.len() * mat.rows * 4];
            for (chunk_idx, chunk) in mat.chunks.iter().enumerate() {
                let m = tile.len();
                let col_end = chunk.col_start + chunk.cols;
                let input: Vec<u8> = tile
                    .iter()
                    .flat_map(|r| r[chunk.col_start..col_end].iter())
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
                self.scratch_x.write_at_enqueue(&self.stream, 0, &input)?;
                let x_range = self.scratch_x.range(0, input.len())?;
                let y_range = self.scratch_y.range(0, raw_out.len())?;
                let w_range = chunk.weights.range(0, chunk.weights.bytes())?;
                if let Some(quant) = mat.quant {
                    if m > MAX_INVARIANT_COLS
                        && self.ampere
                        && gemm_q::dense_takes(quant)
                        && chunk.cols.is_multiple_of(256)
                    {
                        let q8_len = gemm_q_act_bytes(chunk.cols, m)?;
                        let q8_range = self.scratch_q8.range(0, q8_len)?;
                        cuda.gemm_q_quantize(
                            &self.stream,
                            GemmQQuantizeCall {
                                k: chunk.cols,
                                row_stride: chunk.cols,
                                m,
                                x: x_range,
                                y: q8_range,
                            },
                        )?;
                        let weight =
                            BorrowedNativeWeight::new(w_range, quant, chunk.cols, mat.rows)?;
                        cuda.gemm_q_dense_native(
                            &self.stream,
                            GemmQDenseNativeCall {
                                weight: &weight,
                                w_seg: None,
                                m,
                                q8_1: q8_range,
                                dst: y_range,
                                ld: mat.rows,
                                col_off: 0,
                                fixup: self.fixup.range(0, self.fixup.bytes())?,
                            },
                        )?;
                    } else {
                        let row_q8 = q8_1_bytes(chunk.cols, 1)
                            .ok_or_else(|| bad("CUDA DFlash2 q8_1 row size overflows"))?;
                        let q8_range = self.scratch_q8.range(0, row_q8 * m)?;
                        cuda.quantize_q8_1(
                            &self.stream,
                            QuantizeCall {
                                x: x_range,
                                y: q8_range,
                                k: chunk.cols,
                                ncols: m,
                            },
                        )?;
                        for first in (0..m).step_by(MAX_INVARIANT_COLS) {
                            let n = MAX_INVARIANT_COLS.min(m - first);
                            cuda.matvec_q_invariant(
                                &self.stream,
                                MatvecCall {
                                    ty: quant,
                                    w: w_range,
                                    x_q8: self.scratch_q8.range(first * row_q8, n * row_q8)?,
                                    y: self
                                        .scratch_y
                                        .range(first * mat.rows * 4, n * mat.rows * 4)?,
                                    k: chunk.cols,
                                    rows: mat.rows,
                                    ncols: n,
                                },
                            )?;
                        }
                    }
                } else {
                    let shape = DenseGemvShape::packed(m, mat.rows, chunk.cols);
                    cuda.dense_gemv(
                        &self.stream,
                        DenseGemvCall {
                            shape,
                            dtype: mat.dtype,
                            w: w_range,
                            x: x_range,
                            y: y_range,
                        },
                    )?;
                }
                self.scratch_y.read_at(&self.stream, 0, &mut raw_out)?;
                for (dst_row, row_bytes) in accum.iter_mut().zip(raw_out.chunks_exact(mat.rows * 4))
                {
                    if chunk_idx == 0 {
                        for (dst, &b) in dst_row.iter_mut().zip(row_bytes.as_chunks::<4>().0) {
                            *dst = f32::from_le_bytes(b);
                        }
                    } else {
                        for (dst, &b) in dst_row.iter_mut().zip(row_bytes.as_chunks::<4>().0) {
                            *dst += f32::from_le_bytes(b);
                        }
                    }
                }
            }
            out.extend(accum);
        }
        Ok(out)
    }
}

fn upload_buffer(cuda: &CudaContext, raw: &[u8]) -> Result<DeviceBuffer, EngError> {
    let buffer = cuda.allocate(raw.len())?;
    for (idx, chunk) in raw.chunks(CHUNK_LIMIT).enumerate() {
        cuda.upload_at(&buffer, idx * CHUNK_LIMIT, chunk)?;
    }
    Ok(buffer)
}

fn column_chunks(
    cols: usize,
    block_elems: usize,
    chunk_ceiling: usize,
) -> Result<Vec<(usize, usize)>, EngError> {
    if cols == 0 || block_elems == 0 || !cols.is_multiple_of(block_elems) {
        return Err(bad(format!(
            "CUDA DFlash2 column width {cols} is not a multiple of block width {block_elems}"
        )));
    }
    let max_chunk = (chunk_ceiling / block_elems) * block_elems;
    if max_chunk == 0 {
        return Err(bad("CUDA DFlash2 block width exceeds chunk ceiling"));
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start < cols {
        let len = (cols - start).min(max_chunk);
        out.push((start, len));
        start += len;
    }
    Ok(out)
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
