//! GPU-resident CUDA execution backend for the shared DFlash2 block drafter.
//!
//! Uploads all `2 + 9 * block_count` projection matrices (`fc.weight`, `selector_hidden.weight`,
//! and per-layer attention/FFN/conv projections). Also uploads the `2 + 6 * block_count` F32 norm
//! and `conv_base` tensors, per-layer device ring KV caches, and reusable scratch buffers.
//! [`Dflash2Cuda::enqueue_hidden_and_selector`] runs the full multi-layer DFlash2 forward pass
//! and `selector_hidden` projection on a single CUDA stream with zero inter-layer host round-trips.
//! It signals `hidden_ready` right after `output_norm` so the target head stream can consume
//! `self.ws.x` without a D2H/H2D round-trip.

use std::collections::HashMap;
use std::sync::Arc;

use super::{
    Dflash2Config, bad,
    block::{Rows, row_fingerprint},
};
use crate::{
    EngError,
    family::speculate::{
        driver::{DeviceTaps, DraftOutput, TargetConditioning, TopKRow},
        taps::FINAL_NORM_TAP_SENTINEL,
    },
    kernels::cuda::{
        BorrowedNativeWeight, CHUNK_LIMIT, CudaContext, DeviceBuffer, DeviceEvent, DeviceRange,
        DeviceStream,
        prefill::gemm_q::{
            self, GemmQDenseNativeCall, GemmQQuantizeCall, gemm_q_act_bytes,
            gemm_q_fixup_bytes_for_sm,
        },
        resident::{
            dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape, dense_gemv_bytes},
            dflash2_ops::{
                Dflash2AddInplaceCall, Dflash2AttendCall, Dflash2ConvCall, Dflash2KvAppendCall,
                Dflash2RmsNormCall, Dflash2RopeCall, Dflash2SliceColsCall, Dflash2SwigluCall,
            },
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
const F32: usize = size_of::<f32>();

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

struct DeviceLayerKv {
    k: DeviceBuffer,
    v: DeviceBuffer,
}

struct DeviceKvState {
    cap: usize,
    ring_start: usize,
    start: usize,
    through: usize,
    head_fingerprint: u64,
    tail_fingerprint: u64,
    lineage: Option<Arc<()>>,
}

impl DeviceKvState {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            ring_start: 0,
            start: 0,
            through: 0,
            head_fingerprint: 0,
            tail_fingerprint: 0,
            lineage: None,
        }
    }

    fn invalidate(&mut self) {
        self.ring_start = 0;
        self.start = 0;
        self.through = 0;
        self.head_fingerprint = 0;
        self.tail_fingerprint = 0;
        self.lineage = None;
    }

    fn is_valid_prefix(&self, ctx: &TargetConditioning<'_>, new_start: usize) -> bool {
        if self.through == 0 || self.through > ctx.features.len() || self.start > new_start {
            return false;
        }
        if self
            .lineage
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, ctx.lineage))
        {
            return false;
        }
        if new_start >= self.through {
            return false;
        }
        row_fingerprint(&ctx.features[self.start]) == self.head_fingerprint
            && row_fingerprint(&ctx.features[self.through - 1]) == self.tail_fingerprint
    }

    fn trim_before(&mut self, new_start: usize) {
        if new_start > self.start {
            let drop_n = new_start - self.start;
            self.ring_start = (self.ring_start + drop_n) % self.cap;
            self.start = new_start;
        }
    }
}

struct DeviceScratch {
    taps: DeviceBuffer,
    new_ctx: DeviceBuffer,
    new_k: DeviceBuffer,
    new_v: DeviceBuffer,
    x: DeviceBuffer,
    y: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    d: DeviceBuffer,
    q: DeviceBuffer,
    dk: DeviceBuffer,
    dv: DeviceBuffer,
    attn_out: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    sel: DeviceBuffer,
}

/// Resident CUDA weights, ring KV cache, and reusable workspace for one DFlash2 drafter.
pub(crate) struct Dflash2Cuda {
    matrices: HashMap<String, DeviceMatrix>,
    small: HashMap<String, DeviceBuffer>,
    kv: Vec<DeviceLayerKv>,
    kv_state: DeviceKvState,
    ws: DeviceScratch,
    scratch_x: DeviceBuffer,
    scratch_q8: DeviceBuffer,
    scratch_y: DeviceBuffer,
    fixup: DeviceBuffer,
    ampere: bool,
    tile_rows: usize,
    stream: DeviceStream,
    hidden_ready: DeviceEvent,
    resident_bytes: usize,
}

/// Output of [`Dflash2Cuda::project_draft_top_k_and_read_selector`]: compact top-`k` rows on the
/// fast path, or host `draft_hidden` for full-logits fallback, alongside `selector_proj`.
pub(crate) struct DraftProjection {
    pub(crate) top_k: Option<Vec<TopKRow>>,
    pub(crate) draft_hidden: Option<Rows>,
    pub(crate) selector_proj: Rows,
}

/// Reports whether `dt` matches the drafter's tap layout.
/// Requires matching tap visits (with at most one constant offset), target width,
/// a non-empty valid window, and enough buffer bytes for each tap slab.
fn device_taps_usable(dt: &DeviceTaps<'_>, config: &Dflash2Config) -> bool {
    let visits_match = dt.visits.len() == config.target_visits.len() && {
        let mut offset: Option<usize> = None;
        dt.visits
            .iter()
            .zip(&config.target_visits)
            .all(|(&resolved, &cfg)| {
                if cfg == FINAL_NORM_TAP_SENTINEL {
                    resolved == FINAL_NORM_TAP_SENTINEL
                } else if let Some(diff) = cfg.checked_sub(resolved)
                    && diff <= 1
                {
                    *offset.get_or_insert(diff) == diff
                } else {
                    false
                }
            })
    };
    visits_match
        && dt.per_tap_width == config.target_hidden_size
        && dt.valid_rows > 0
        && dt.valid_rows <= dt.window_rows
        && dt
            .visits
            .len()
            .checked_mul(dt.window_rows)
            .and_then(|s| s.checked_mul(dt.per_tap_width))
            .and_then(|s| s.checked_mul(F32))
            .is_some_and(|need| dt.buf.bytes() >= need)
}

/// Bounds a tile from `tile_start` (at most `tile_n` rows) to one side of the device tap
/// window. Returns the row count and whether `dt` supplies the tile.
fn device_tap_span(dt: Option<&DeviceTaps<'_>>, tile_start: usize, tile_n: usize) -> (usize, bool) {
    let Some(dt) = dt else {
        return (tile_n, false);
    };
    let dev_end = dt.start_pos.saturating_add(dt.valid_rows);
    if tile_start < dt.start_pos {
        (tile_n.min(dt.start_pos - tile_start), false)
    } else if tile_start < dev_end {
        (tile_n.min(dev_end - tile_start), true)
    } else {
        (tile_n, false)
    }
}

/// Packs committed host feature rows into the little-endian tap-major upload layout.
fn pack_host_tap_tile(rows: &[Arc<[f32]>], tap_width: usize) -> Vec<u8> {
    let mut tap_bytes = Vec::with_capacity(rows.len() * tap_width * F32);
    for row in rows {
        for &v in row.iter() {
            tap_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    tap_bytes
}

impl Dflash2Cuda {
    /// Validates geometry and VRAM headroom against `reserve_floor`, then uploads all DFlash2
    /// projection matrices, F32 norms/conv bases, and allocates device KV & scratch buffers.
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
            let quant = QuantType::from_gguf(gguf_ty)
                .filter(|&q| q != QuantType::Q5K && gemm_q::dense_takes(q));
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

        let small_names = small_tensor_names(config.block_count);
        let mut small_bytes = 0u128;
        for name in &small_names {
            let tensor = h
                .tensor(name)
                .ok_or_else(|| bad(format!("missing DFlash2 tensor {name}")))?;
            small_bytes += tensor.byte_len() as u128;
        }

        let row_bytes = F32 * max_width;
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
        let fixup_bytes = gemm_q_fixup_bytes_for_sm(cuda.device_multiprocessors()?)?;

        let kv_cap = config.sliding_window.max(1);
        let kv_layer_bytes = kv_cap * config.kv_width() * F32;
        let kv_total_bytes = 2u128 * config.block_count as u128 * kv_layer_bytes as u128;

        let m = config.block_size;
        let taps_bytes = tile_rows * config.tap_width() * F32;
        let new_ctx_bytes = tile_rows * config.hidden * F32;
        let new_kv_bytes = tile_rows * config.kv_width() * F32;
        let hid_bytes = m * config.hidden * F32;
        let d_bytes = m * config.conv_proj_width() * F32;
        let q_bytes = m * config.q_width() * F32;
        let dkv_bytes = m * config.kv_width() * F32;
        let ffn_bytes = m * config.ffn_hidden * F32;
        let sel_bytes = m * config.selector_rank * F32;
        let ws_bytes = (taps_bytes
            + new_ctx_bytes
            + 2 * new_kv_bytes
            + 4 * hid_bytes
            + d_bytes
            + 2 * q_bytes
            + 2 * dkv_bytes
            + 2 * ffn_bytes
            + sel_bytes) as u128;

        let total_bytes = weight_bytes
            + small_bytes
            + kv_total_bytes
            + ws_bytes
            + 2 * scratch_bytes as u128
            + q8_bytes as u128
            + fixup_bytes as u128;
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
            let block_elems = gguf_ty.block_elems() as usize;
            let block_bytes = gguf_ty.block_bytes() as usize;
            let full_row_bytes = (cols / block_elems) * block_bytes;
            let mut chunks = Vec::with_capacity(chunk_ranges.len());
            for (col_start, chunk_cols) in chunk_ranges {
                let byte_off = (col_start / block_elems) * block_bytes;
                let slice_bytes = (chunk_cols / block_elems) * block_bytes;
                let total_bytes = rows.checked_mul(slice_bytes).ok_or_else(|| {
                    EngError::MemoryPlan(format!("CUDA DFlash2 chunk size overflows for {name}"))
                })?;
                let buffer = cuda.upload_raw_blocks(
                    &name,
                    total_bytes,
                    slice_bytes,
                    CHUNK_LIMIT,
                    &mut |at, dst| {
                        read_col_chunk_range(
                            at,
                            dst,
                            full_row_bytes,
                            byte_off,
                            slice_bytes,
                            |off, part| weights.read_range(&name, off, part),
                        )
                    },
                )?;
                chunks.push(MatrixChunk {
                    col_start,
                    cols: chunk_cols,
                    weights: buffer,
                });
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

        let mut small = HashMap::with_capacity(small_names.len());
        for name in small_names {
            let (ty, raw) = weights.read_tensor(&name)?;
            let buf = if ty == GgufType::F32 {
                upload_buffer(cuda, &raw)?
            } else {
                let vals = crate::weights::dequantize(ty, &raw)?;
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                upload_buffer(cuda, &bytes)?
            };
            small.insert(name, buf);
        }

        let mut kv = Vec::with_capacity(config.block_count);
        for _ in 0..config.block_count {
            kv.push(DeviceLayerKv {
                k: cuda.allocate(kv_layer_bytes)?,
                v: cuda.allocate(kv_layer_bytes)?,
            });
        }

        let ws = DeviceScratch {
            taps: cuda.allocate(taps_bytes)?,
            new_ctx: cuda.allocate(new_ctx_bytes)?,
            new_k: cuda.allocate(new_kv_bytes)?,
            new_v: cuda.allocate(new_kv_bytes)?,
            x: cuda.allocate(hid_bytes)?,
            y: cuda.allocate(hid_bytes)?,
            a: cuda.allocate(hid_bytes)?,
            b: cuda.allocate(hid_bytes)?,
            d: cuda.allocate(d_bytes)?,
            q: cuda.allocate(q_bytes)?,
            dk: cuda.allocate(dkv_bytes)?,
            dv: cuda.allocate(dkv_bytes)?,
            attn_out: cuda.allocate(q_bytes)?,
            gate: cuda.allocate(ffn_bytes)?,
            up: cuda.allocate(ffn_bytes)?,
            sel: cuda.allocate(sel_bytes)?,
        };

        let scratch_x = cuda.allocate(scratch_bytes)?;
        let scratch_q8 = cuda.allocate(q8_bytes)?;
        let scratch_y = cuda.allocate(scratch_bytes)?;
        let fixup = cuda.allocate(fixup_bytes)?;
        let ampere = cuda.is_ampere().unwrap_or(false);
        let stream = cuda.stream()?;
        let hidden_ready = cuda.event()?;

        let free = cuda.memory_info()?.free as u64;
        let charged = before.saturating_sub(free);
        if free < reserve_floor(charged) {
            return Err(EngError::MemoryPlan(format!(
                "CUDA DFlash2 left {free} free device bytes after allocation, below the reserve floor"
            )));
        }

        Ok(Self {
            matrices,
            small,
            kv,
            kv_state: DeviceKvState::new(kv_cap),
            ws,
            scratch_x,
            scratch_q8,
            scratch_y,
            fixup,
            ampere,
            tile_rows,
            stream,
            hidden_ready,
            resident_bytes: total_bytes,
        })
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub(crate) fn invalidate_cache(&mut self) {
        self.kv_state.invalidate();
    }

    fn small_range(&self, name: &str) -> Result<DeviceRange<'_>, EngError> {
        let buf = self
            .small
            .get(name)
            .ok_or_else(|| bad(format!("CUDA DFlash2 missing resident F32 tensor {name}")))?;
        buf.range(0, buf.bytes())
    }

    /// Launches a single chunk projection `[m, chunk.cols] -> [m, mat.rows]` on `self.stream`.
    fn launch_chunk(
        &self,
        cuda: &CudaContext,
        mat: &DeviceMatrix,
        chunk: &MatrixChunk,
        m: usize,
        x_range: DeviceRange<'_>,
        y_range: DeviceRange<'_>,
    ) -> Result<(), EngError> {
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
                let weight = BorrowedNativeWeight::new(w_range, quant, chunk.cols, mat.rows)?;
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
                            y: y_range.slice(first * mat.rows * F32, n * mat.rows * F32)?,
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
        Ok(())
    }

    /// Projects `[m, mat.cols]` in `x_buf` into `[m, mat.rows]` in `y_buf` on `self.stream`
    /// without synchronizing. Requires `m <= self.tile_rows` and distinct `x_buf`, `y_buf`.
    fn project_device(
        &self,
        cuda: &CudaContext,
        name: &str,
        x_buf: &DeviceBuffer,
        m: usize,
        y_buf: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let mat = self
            .matrices
            .get(name)
            .ok_or_else(|| bad(format!("CUDA DFlash2 missing resident matrix {name}")))?;
        let x_bytes = m * mat.cols * F32;
        let y_bytes = m * mat.rows * F32;
        let x_full = x_buf.range(0, x_bytes)?;
        let y_out = y_buf.range(0, y_bytes)?;
        if mat.chunks.len() == 1 {
            return self.launch_chunk(cuda, mat, &mat.chunks[0], m, x_full, y_out);
        }
        for (chunk_idx, chunk) in mat.chunks.iter().enumerate() {
            let chunk_x_bytes = m * chunk.cols * F32;
            let chunk_x = self.scratch_x.range(0, chunk_x_bytes)?;
            cuda.dflash2_slice_cols(
                &self.stream,
                Dflash2SliceColsCall {
                    src: x_full,
                    dst: chunk_x,
                    rows: m,
                    full_cols: mat.cols,
                    col_start: chunk.col_start,
                    chunk_cols: chunk.cols,
                },
            )?;
            if chunk_idx == 0 {
                self.launch_chunk(cuda, mat, chunk, m, chunk_x, y_out)?;
            } else {
                let partial_y = self.scratch_y.range(0, y_bytes)?;
                self.launch_chunk(cuda, mat, chunk, m, chunk_x, partial_y)?;
                cuda.dflash2_add_inplace(
                    &self.stream,
                    Dflash2AddInplaceCall {
                        dst: y_out,
                        src: partial_y,
                        n: m * mat.rows,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Copies `tile_n` committed rows from the device tap slabs in `dt` into the tap-major
    /// `self.ws.taps` staging rows with device-to-device copies on `self.stream`.
    fn copy_device_tap_tile(
        &self,
        cuda: &CudaContext,
        dt: &DeviceTaps<'_>,
        tile_start: usize,
        tile_n: usize,
    ) -> Result<(), EngError> {
        let n_taps = dt.visits.len();
        let row_bytes = dt.per_tap_width * F32;
        let tap_width_bytes = n_taps * row_bytes;
        for row in 0..tile_n {
            let src_row = (tile_start + row) - dt.start_pos;
            for slot in 0..n_taps {
                let src_off = (slot * dt.window_rows + src_row) * row_bytes;
                let dst_off = row * tap_width_bytes + slot * row_bytes;
                cuda.copy_device_pinned(
                    &self.stream,
                    dt.buf.range(src_off, row_bytes)?,
                    self.ws.taps.range(dst_off, row_bytes)?,
                )?;
            }
        }
        Ok(())
    }

    /// Runs the full GPU-resident DFlash2 forward pass with incremental device KV caching
    /// and computes `selector_hidden` for the `count` draft positions (`1..=count`). Records
    /// `hidden_ready` immediately after `output_norm` so the draft head can consume `self.ws.x` on
    /// its own stream while `selector_hidden` executes on `self.stream`.
    pub(crate) fn enqueue_hidden_and_selector(
        &mut self,
        cuda: &CudaContext,
        config: &Dflash2Config,
        ctx: &TargetConditioning<'_>,
        noise: &Rows,
        start: usize,
        count: usize,
    ) -> Result<(), EngError> {
        let committed_len = ctx.features.len();
        let m = noise.len();
        if m != config.block_size || count >= m {
            return Err(bad("CUDA DFlash2 noise/count mismatch"));
        }
        let new_from = if self.kv_state.is_valid_prefix(ctx, start) {
            self.kv_state.trim_before(start);
            self.kv_state.through
        } else {
            self.kv_state.invalidate();
            self.kv_state.start = start;
            self.kv_state.through = start;
            start
        };

        let cap = self.kv_state.cap;
        let kv_width = config.kv_width();
        let q_width = config.q_width();
        let hidden = config.hidden;
        let ffn = config.ffn_hidden;

        // 1. Incrementally encode any newly committed target taps into per-layer device ring KV.
        // When `ctx.device_taps` covers a tile on the same CUDA device, wait on its `ready` event
        // and copy tap-major rows straight into `self.ws.taps` via D2D (`copy_device_pinned`),
        // eliminating CPU packing and the H2D re-upload (e.g. 640 KiB/step at m=8, H=4096, 5 taps).
        let dev_taps = ctx.device_taps.filter(|dt| device_taps_usable(dt, config));
        struct TapReadGuard<'a> {
            stream: &'a DeviceStream,
            consumed_pending: Option<&'a std::cell::Cell<bool>>,
            active: bool,
        }
        impl Drop for TapReadGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let _ = self.stream.synchronize();
                    if let Some(pending) = self.consumed_pending {
                        pending.set(false);
                    }
                }
            }
        }
        let mut waited_device_taps = false;
        let mut tap_guard = TapReadGuard {
            stream: &self.stream,
            consumed_pending: dev_taps.map(|dt| dt.consumed_pending),
            active: false,
        };
        let mut tile_start = new_from;
        while tile_start < committed_len {
            let (tile_n, use_dev) = device_tap_span(
                dev_taps.as_ref(),
                tile_start,
                (committed_len - tile_start).min(self.tile_rows),
            );
            if use_dev {
                let dt = dev_taps.expect("use_dev implies Some(dt)");
                if !waited_device_taps {
                    self.stream.wait(dt.ready)?;
                    waited_device_taps = true;
                }
                // Arm drop-sync before the first D2D enqueue so any error (mid-loop, record, or
                // step 2) drains `self.stream` before `dt.buf` can be reused or dropped.
                tap_guard.active = true;
                self.copy_device_tap_tile(cuda, &dt, tile_start, tile_n)?;
            } else {
                let tap_bytes = pack_host_tap_tile(
                    &ctx.features[tile_start..tile_start + tile_n],
                    config.tap_width(),
                );
                self.ws.taps.write_at_enqueue(&self.stream, 0, &tap_bytes)?;
            }
            self.project_device(cuda, "fc.weight", &self.ws.taps, tile_n, &self.ws.new_ctx)?;
            cuda.dflash2_rmsnorm(
                &self.stream,
                Dflash2RmsNormCall {
                    x: self.ws.new_ctx.range(0, tile_n * hidden * F32)?,
                    w: self.small_range("enc.output_norm.weight")?,
                    y: self.ws.new_ctx.range(0, tile_n * hidden * F32)?,
                    rows: tile_n,
                    width: hidden,
                    group_len: hidden,
                    eps: config.rms_eps,
                },
            )?;
            let write_pos = (self.kv_state.ring_start + (tile_start - self.kv_state.start)) % cap;
            for i in 0..config.block_count {
                let p = format!("blk.{i}");
                self.project_device(
                    cuda,
                    &format!("{p}.attn_k.weight"),
                    &self.ws.new_ctx,
                    tile_n,
                    &self.ws.new_k,
                )?;
                let new_k_range = self.ws.new_k.range(0, tile_n * kv_width * F32)?;
                cuda.dflash2_rmsnorm(
                    &self.stream,
                    Dflash2RmsNormCall {
                        x: new_k_range,
                        w: self.small_range(&format!("{p}.attn_k_norm.weight"))?,
                        y: new_k_range,
                        rows: tile_n,
                        width: kv_width,
                        group_len: config.head_dim,
                        eps: config.rms_eps,
                    },
                )?;
                cuda.dflash2_rope(
                    &self.stream,
                    Dflash2RopeCall {
                        x: new_k_range,
                        rows: tile_n,
                        n_heads: config.heads_kv,
                        head_dim: config.head_dim,
                        pos_start: tile_start,
                        theta: config.rope_theta,
                    },
                )?;
                cuda.dflash2_kv_append(
                    &self.stream,
                    Dflash2KvAppendCall {
                        src: new_k_range,
                        ring: self.kv[i].k.range(0, cap * kv_width * F32)?,
                        n_new: tile_n,
                        kv_width,
                        cap,
                        write_pos,
                    },
                )?;
                self.project_device(
                    cuda,
                    &format!("{p}.attn_v.weight"),
                    &self.ws.new_ctx,
                    tile_n,
                    &self.ws.new_v,
                )?;
                cuda.dflash2_kv_append(
                    &self.stream,
                    Dflash2KvAppendCall {
                        src: self.ws.new_v.range(0, tile_n * kv_width * F32)?,
                        ring: self.kv[i].v.range(0, cap * kv_width * F32)?,
                        n_new: tile_n,
                        kv_width,
                        cap,
                        write_pos,
                    },
                )?;
            }
            tile_start += tile_n;
        }
        if let Some(dt) = dev_taps
            && tap_guard.active
        {
            self.stream.record(dt.consumed)?;
            dt.consumed_pending.set(true);
        }

        let ctx_len = committed_len.saturating_sub(self.kv_state.start);
        let ring_start = self.kv_state.ring_start;

        // 2. Upload anchor + mask embeddings and run all DFlash2 blocks entirely on GPU.
        let mut noise_bytes = Vec::with_capacity(m * hidden * F32);
        for row in noise {
            if row.len() != hidden {
                return Err(bad("CUDA DFlash2 noise width mismatch"));
            }
            for &v in row {
                noise_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.ws.x.write_at_enqueue(&self.stream, 0, &noise_bytes)?;

        let x_bytes = m * hidden * F32;
        let d_bytes = m * config.conv_proj_width() * F32;
        let q_bytes = m * q_width * F32;
        let dkv_bytes = m * kv_width * F32;
        let ffn_bytes = m * ffn * F32;

        for i in 0..config.block_count {
            let p = format!("blk.{i}");
            // Attention sub-block
            let attn_base = format!("{p}.attn_conv_base");
            cuda.dflash2_rmsnorm(
                &self.stream,
                Dflash2RmsNormCall {
                    x: self.ws.x.range(0, x_bytes)?,
                    w: self.small_range(&format!("{p}.attn_norm.weight"))?,
                    y: self.ws.y.range(0, x_bytes)?,
                    rows: m,
                    width: hidden,
                    group_len: hidden,
                    eps: config.rms_eps,
                },
            )?;
            self.project_device(
                cuda,
                &format!("{p}.attn_conv_proj.weight"),
                &self.ws.y,
                m,
                &self.ws.d,
            )?;
            cuda.dflash2_conv(
                &self.stream,
                Dflash2ConvCall {
                    x: self.ws.y.range(0, x_bytes)?,
                    d: self.ws.d.range(0, d_bytes)?,
                    base: self.small_range(&attn_base)?,
                    out: self.ws.a.range(0, x_bytes)?,
                    rows: m,
                    hidden,
                    ck: config.conv_kernel_size,
                    group_size: config.conv_group_size,
                    side: 0,
                    accumulate: false,
                },
            )?;
            self.project_device(
                cuda,
                &format!("{p}.attn_q.weight"),
                &self.ws.a,
                m,
                &self.ws.q,
            )?;
            self.project_device(
                cuda,
                &format!("{p}.attn_k.weight"),
                &self.ws.a,
                m,
                &self.ws.dk,
            )?;
            self.project_device(
                cuda,
                &format!("{p}.attn_v.weight"),
                &self.ws.a,
                m,
                &self.ws.dv,
            )?;
            let q_range = self.ws.q.range(0, q_bytes)?;
            let dk_range = self.ws.dk.range(0, dkv_bytes)?;
            let dv_range = self.ws.dv.range(0, dkv_bytes)?;
            cuda.dflash2_rmsnorm(
                &self.stream,
                Dflash2RmsNormCall {
                    x: q_range,
                    w: self.small_range(&format!("{p}.attn_q_norm.weight"))?,
                    y: q_range,
                    rows: m,
                    width: q_width,
                    group_len: config.head_dim,
                    eps: config.rms_eps,
                },
            )?;
            cuda.dflash2_rmsnorm(
                &self.stream,
                Dflash2RmsNormCall {
                    x: dk_range,
                    w: self.small_range(&format!("{p}.attn_k_norm.weight"))?,
                    y: dk_range,
                    rows: m,
                    width: kv_width,
                    group_len: config.head_dim,
                    eps: config.rms_eps,
                },
            )?;
            cuda.dflash2_rope(
                &self.stream,
                Dflash2RopeCall {
                    x: q_range,
                    rows: m,
                    n_heads: config.heads_q,
                    head_dim: config.head_dim,
                    pos_start: committed_len,
                    theta: config.rope_theta,
                },
            )?;
            cuda.dflash2_rope(
                &self.stream,
                Dflash2RopeCall {
                    x: dk_range,
                    rows: m,
                    n_heads: config.heads_kv,
                    head_dim: config.head_dim,
                    pos_start: committed_len,
                    theta: config.rope_theta,
                },
            )?;
            cuda.dflash2_attend(
                &self.stream,
                Dflash2AttendCall {
                    q: q_range,
                    ctx_k: self.kv[i].k.range(0, cap * kv_width * F32)?,
                    ctx_v: self.kv[i].v.range(0, cap * kv_width * F32)?,
                    draft_k: dk_range,
                    draft_v: dv_range,
                    out: self.ws.attn_out.range(0, q_bytes)?,
                    m,
                    ctx_len,
                    ring_start,
                    cap,
                    heads_q: config.heads_q,
                    heads_kv: config.heads_kv,
                    head_dim: config.head_dim,
                    causal: config.causal,
                    sliding: config.sliding_window_pattern[i],
                    sliding_window: config.sliding_window,
                },
            )?;
            self.project_device(
                cuda,
                &format!("{p}.attn_output.weight"),
                &self.ws.attn_out,
                m,
                &self.ws.b,
            )?;
            cuda.dflash2_conv(
                &self.stream,
                Dflash2ConvCall {
                    x: self.ws.b.range(0, x_bytes)?,
                    d: self.ws.d.range(0, d_bytes)?,
                    base: self.small_range(&attn_base)?,
                    out: self.ws.x.range(0, x_bytes)?,
                    rows: m,
                    hidden,
                    ck: config.conv_kernel_size,
                    group_size: config.conv_group_size,
                    side: 1,
                    accumulate: true,
                },
            )?;

            // FFN sub-block
            let ffn_base = format!("{p}.ffn_conv_base");
            cuda.dflash2_rmsnorm(
                &self.stream,
                Dflash2RmsNormCall {
                    x: self.ws.x.range(0, x_bytes)?,
                    w: self.small_range(&format!("{p}.ffn_norm.weight"))?,
                    y: self.ws.y.range(0, x_bytes)?,
                    rows: m,
                    width: hidden,
                    group_len: hidden,
                    eps: config.rms_eps,
                },
            )?;
            self.project_device(
                cuda,
                &format!("{p}.ffn_conv_proj.weight"),
                &self.ws.y,
                m,
                &self.ws.d,
            )?;
            cuda.dflash2_conv(
                &self.stream,
                Dflash2ConvCall {
                    x: self.ws.y.range(0, x_bytes)?,
                    d: self.ws.d.range(0, d_bytes)?,
                    base: self.small_range(&ffn_base)?,
                    out: self.ws.a.range(0, x_bytes)?,
                    rows: m,
                    hidden,
                    ck: config.conv_kernel_size,
                    group_size: config.conv_group_size,
                    side: 0,
                    accumulate: false,
                },
            )?;
            self.project_device(
                cuda,
                &format!("{p}.ffn_gate.weight"),
                &self.ws.a,
                m,
                &self.ws.gate,
            )?;
            self.project_device(
                cuda,
                &format!("{p}.ffn_up.weight"),
                &self.ws.a,
                m,
                &self.ws.up,
            )?;
            cuda.dflash2_swiglu(
                &self.stream,
                Dflash2SwigluCall {
                    gate: self.ws.gate.range(0, ffn_bytes)?,
                    up: self.ws.up.range(0, ffn_bytes)?,
                    n: m * ffn,
                },
            )?;
            self.project_device(
                cuda,
                &format!("{p}.ffn_down.weight"),
                &self.ws.gate,
                m,
                &self.ws.b,
            )?;
            cuda.dflash2_conv(
                &self.stream,
                Dflash2ConvCall {
                    x: self.ws.b.range(0, x_bytes)?,
                    d: self.ws.d.range(0, d_bytes)?,
                    base: self.small_range(&ffn_base)?,
                    out: self.ws.x.range(0, x_bytes)?,
                    rows: m,
                    hidden,
                    ck: config.conv_kernel_size,
                    group_size: config.conv_group_size,
                    side: 1,
                    accumulate: true,
                },
            )?;
        }

        // 3. Final norm, signal hidden_ready before selector_hidden so the target head stream can
        // overlap quantize+GEMV+shortlist over the read-only self.ws.x buffer.
        cuda.dflash2_rmsnorm(
            &self.stream,
            Dflash2RmsNormCall {
                x: self.ws.x.range(0, x_bytes)?,
                w: self.small_range("output_norm.weight")?,
                y: self.ws.x.range(0, x_bytes)?,
                rows: m,
                width: hidden,
                group_len: hidden,
                eps: config.rms_eps,
            },
        )?;
        if count > 0 {
            self.stream.record(&self.hidden_ready)?;
        }
        self.project_device(cuda, "selector_hidden.weight", &self.ws.x, m, &self.ws.sel)?;

        // Update device KV cache metadata now that all work is queued.
        if start < committed_len {
            self.kv_state.start = start;
            self.kv_state.through = committed_len;
            self.kv_state.head_fingerprint = row_fingerprint(&ctx.features[start]);
            self.kv_state.tail_fingerprint = row_fingerprint(&ctx.features[committed_len - 1]);
            self.kv_state.lineage = Some(Arc::clone(ctx.lineage));
        } else {
            self.kv_state.invalidate();
        }
        tap_guard.active = false;
        Ok(())
    }

    fn read_rows(&self, buf: &DeviceBuffer, rows: usize, width: usize) -> Result<Rows, EngError> {
        let mut raw = vec![0u8; rows * width * F32];
        buf.read_at(&self.stream, width * F32, &mut raw)?;
        Ok(raw
            .chunks_exact(width * F32)
            .map(|row| {
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect()
            })
            .collect())
    }

    /// Where supported, consumes `self.ws.x[1..=count]` directly on `output`'s stream via
    /// `hidden_ready`, avoiding the hidden-state D2H/H2D round-trip. Falls back to reading
    /// `self.ws.x` only for an `Ok(None)` result from `project_device_top_k`. Always drains
    /// `self.stream` before returning so `self.ws.x` and `self.ws.sel` are quiescent for the
    /// next step.
    pub(crate) fn project_draft_top_k_and_read_selector(
        &self,
        config: &Dflash2Config,
        count: usize,
        k: usize,
        output: &dyn DraftOutput,
        record_head_ms: impl Fn(f64),
        profile: bool,
    ) -> Result<DraftProjection, EngError> {
        if count == 0 {
            self.stream.synchronize()?;
            return Ok(DraftProjection {
                top_k: Some(Vec::new()),
                draft_hidden: None,
                selector_proj: Vec::new(),
            });
        }
        let hidden = config.hidden;
        let hidden_range = match self.ws.x.range(hidden * F32, count * hidden * F32) {
            Ok(range) => range,
            Err(err) => {
                let _ = self.stream.synchronize();
                return Err(err);
            }
        };
        let t_h = profile.then(std::time::Instant::now);
        let top_k = match output.project_device_top_k(hidden_range, &self.hidden_ready, count, k) {
            Ok(val) => val,
            Err(err) => {
                let _ = self.stream.synchronize();
                return Err(err);
            }
        };
        if let Some(t) = t_h
            && top_k.is_some()
        {
            record_head_ms(t.elapsed().as_secs_f64() * 1000.0);
        }
        let draft_hidden = if top_k.is_none() {
            Some(self.read_rows(&self.ws.x, count, hidden)?)
        } else {
            None
        };
        let selector_proj = self.read_rows(&self.ws.sel, count, config.selector_rank)?;
        Ok(DraftProjection {
            top_k,
            draft_hidden,
            selector_proj,
        })
    }

    #[cfg(test)]
    pub(crate) fn forward_hidden_and_selector_cached(
        &mut self,
        cuda: &CudaContext,
        config: &Dflash2Config,
        ctx: &TargetConditioning<'_>,
        noise: &Rows,
        start: usize,
        count: usize,
    ) -> Result<(Rows, Rows), EngError> {
        self.enqueue_hidden_and_selector(cuda, config, ctx, noise, start, count)?;
        if count == 0 {
            self.stream.synchronize()?;
            return Ok((Vec::new(), Vec::new()));
        }
        let draft_hidden = self.read_rows(&self.ws.x, count, config.hidden)?;
        let selector_proj = self.read_rows(&self.ws.sel, count, config.selector_rank)?;
        Ok((draft_hidden, selector_proj))
    }

    #[cfg(test)]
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
            let mut raw_out = vec![0u8; tile.len() * mat.rows * F32];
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
                self.launch_chunk(cuda, mat, chunk, m, x_range, y_range)?;
                self.scratch_y.read_at(&self.stream, 0, &mut raw_out)?;
                for (dst_row, row_bytes) in
                    accum.iter_mut().zip(raw_out.chunks_exact(mat.rows * F32))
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

fn read_col_chunk_range(
    at: usize,
    dst: &mut [u8],
    full_row_bytes: usize,
    byte_off: usize,
    slice_bytes: usize,
    mut read_at: impl FnMut(u64, &mut [u8]) -> Result<(), EngError>,
) -> Result<(), EngError> {
    if slice_bytes == 0
        || byte_off
            .checked_add(slice_bytes)
            .is_none_or(|end| end > full_row_bytes)
    {
        return Err(bad("CUDA DFlash2 column slice exceeds row bounds"));
    }
    if byte_off == 0 && slice_bytes == full_row_bytes {
        return read_at(at as u64, dst);
    }
    let mut out = 0usize;
    while out < dst.len() {
        let pos = at
            .checked_add(out)
            .ok_or_else(|| bad("CUDA DFlash2 column chunk offset overflow"))?;
        let row = pos / slice_bytes;
        let col_off = pos % slice_bytes;
        let take = (dst.len() - out).min(slice_bytes - col_off);
        let src_off = row
            .checked_mul(full_row_bytes)
            .and_then(|base| base.checked_add(byte_off))
            .and_then(|base| base.checked_add(col_off))
            .ok_or_else(|| bad("CUDA DFlash2 column source offset overflow"))?;
        read_at(src_off as u64, &mut dst[out..out + take])?;
        out += take;
    }
    Ok(())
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

fn small_tensor_names(block_count: usize) -> Vec<String> {
    let mut names = Vec::with_capacity(2 + block_count * 6);
    names.push("enc.output_norm.weight".to_owned());
    names.push("output_norm.weight".to_owned());
    for i in 0..block_count {
        for suffix in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "attn_conv_base",
            "ffn_conv_base",
        ] {
            names.push(format!("blk.{i}.{suffix}"));
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::read_col_chunk_range;
    use crate::EngError;

    #[test]
    fn read_col_chunk_range_streams_single_and_sliced_rows() {
        let matrix: Vec<u8> = (0u8..48).collect();
        let mut calls = Vec::new();
        let mut full = vec![0u8; 16];
        read_col_chunk_range(16, &mut full, 8, 0, 8, |off, dst| {
            calls.push((off, dst.len()));
            dst.copy_from_slice(&matrix[off as usize..off as usize + dst.len()]);
            Ok(())
        })
        .expect("single-chunk contiguous read");
        assert_eq!(calls, vec![(16, 16)]);
        assert_eq!(full, &matrix[16..32]);

        // Slice columns [2..5) of a 6-row, 8-byte-wide matrix across an unaligned read window.
        calls.clear();
        let mut sliced = vec![0u8; 7];
        read_col_chunk_range(4, &mut sliced, 8, 2, 3, |off, dst| {
            calls.push((off, dst.len()));
            dst.copy_from_slice(&matrix[off as usize..off as usize + dst.len()]);
            Ok(())
        })
        .expect("sliced row read");
        assert_eq!(calls, vec![(11, 2), (18, 3), (26, 2)]);
        assert_eq!(sliced, vec![11, 12, 18, 19, 20, 26, 27]);

        assert!(read_col_chunk_range(0, &mut sliced, 8, 0, 0, |_, _| Ok(())).is_err());
        assert!(read_col_chunk_range(0, &mut sliced, 8, 6, 3, |_, _| Ok(())).is_err());
        let err = read_col_chunk_range(0, &mut sliced, 8, 2, 3, |_, _| {
            Err(EngError::Checkpoint("injected read failure".into()))
        });
        assert!(matches!(err, Err(EngError::Checkpoint(msg)) if msg == "injected read failure"));
    }
}
