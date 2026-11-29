//! Zero-copy Metal GPU projection backend for safetensors checkpoints (e.g. Inkling 2 Mini).
//!
//! Wraps the mapped safetensors file once via [`MetalContext::wrap_mapped`] and accelerates:
//! - BF16 dense projections via [`MetalContext::dense_gemv`], and
//! - ModelOpt NVFP4 / MXFP8 routed-expert projections via [`MetalContext::fp_quant_matvec`].
//!
//! Callers MUST ensure [`MetalSafetensorsProjection`] is dropped before the backing
//! [`crate::family::mapped_file::MappedFile`] is unmapped (declare the Metal field first).

use std::cell::RefCell;
use std::collections::HashMap;

use crate::EngError;
use crate::kernels::metal::{
    DenseDtype, DenseGemvCall, DenseGemvShape, DeviceBuffer, FpQuantMatvecCall, FpQuantMode,
    MetalContext,
};

const INITIAL_X_FLOATS: usize = 16_384;
const INITIAL_Y_FLOATS: usize = 204_800;

/// Zero-copy Metal projection accelerator over an already-mapped safetensors shard.
pub(crate) struct MetalSafetensorsProjection {
    ctx: MetalContext,
    pages: DeviceBuffer,
    /// Fallback copies for tensors cut by the last partial page or misaligned BF16 offsets.
    copies: RefCell<HashMap<(usize, usize), DeviceBuffer>>,
    x_buf: RefCell<DeviceBuffer>,
    y_buf: RefCell<DeviceBuffer>,
    file_len: usize,
}

impl MetalSafetensorsProjection {
    /// Wraps `mapped_bytes` zero-copy into one Metal buffer and touches every page once.
    pub(crate) fn open(mapped_bytes: &[u8]) -> Result<Self, EngError> {
        let ctx = MetalContext::new()?;
        let longest = ctx.max_buffer_length()?;
        if mapped_bytes.len() > longest {
            return Err(EngError::BadRequest(format!(
                "safetensors shard is {} bytes, exceeding Metal maxBufferLength {longest}",
                mapped_bytes.len()
            )));
        }
        let pages = ctx.wrap_mapped(mapped_bytes)?;
        ctx.read_pages(&pages)?;
        let x_buf = ctx.allocate(INITIAL_X_FLOATS * 4)?;
        let y_buf = ctx.allocate(INITIAL_Y_FLOATS * 4)?;
        Ok(Self {
            ctx,
            pages,
            copies: RefCell::new(HashMap::new()),
            x_buf: RefCell::new(x_buf),
            y_buf: RefCell::new(y_buf),
            file_len: mapped_bytes.len(),
        })
    }

    pub(crate) fn live_bytes(&self) -> usize {
        self.ctx.live_bytes()
    }

    pub(crate) fn live_buffers(&self) -> usize {
        self.ctx.live_buffers()
    }

    fn ensure_scratch(&self, x_len: usize, y_len: usize) -> Result<(), EngError> {
        let x_need = x_len * 4;
        if self.x_buf.borrow().bytes() < x_need {
            *self.x_buf.borrow_mut() = self.ctx.allocate(x_need)?;
        }
        let y_need = y_len * 4;
        if self.y_buf.borrow().bytes() < y_need {
            *self.y_buf.borrow_mut() = self.ctx.allocate(y_need)?;
        }
        Ok(())
    }

    fn write_x(&self, x: &[f32]) -> Result<(), EngError> {
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.x_buf.borrow().write(0, &bytes)
    }

    fn read_y(&self, rows: usize) -> Result<Vec<f32>, EngError> {
        let raw = self.y_buf.borrow().read(0, rows * 4)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// Computes a BF16 dense matrix-vector product `y = W * x` where `W` sits at `abs_start`
    /// inside the mapped safetensors file.
    pub(crate) fn project_bf16(
        &self,
        file_bytes: &[u8],
        abs_start: usize,
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let weight_bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| EngError::BadRequest("BF16 projection size overflows".to_owned()))?;
        let abs_end = abs_start
            .checked_add(weight_bytes)
            .filter(|&e| e <= self.file_len)
            .ok_or_else(|| EngError::BadRequest("BF16 tensor escapes mapped file".to_owned()))?;

        self.ensure_scratch(cols, rows)?;
        self.write_x(x)?;

        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let x_range = x_buf.range(0, cols * 4)?;
        let y_range = y_buf.range(0, rows * 4)?;
        let shape = DenseGemvShape::packed(1, rows, cols);

        if abs_start.is_multiple_of(4) && abs_end <= self.pages.bytes() {
            let w_range = self.pages.range(abs_start, weight_bytes)?;
            self.ctx.dense_gemv(DenseGemvCall {
                shape,
                dtype: DenseDtype::Bf16,
                w: w_range,
                x: x_range,
                y: y_range,
            })?;
        } else {
            let key = (abs_start, weight_bytes);
            if !self.copies.borrow().contains_key(&key) {
                let mut padded = file_bytes[abs_start..abs_end].to_vec();
                let aligned = padded.len().next_multiple_of(4);
                padded.resize(aligned, 0);
                let uploaded = self.ctx.upload(&padded)?;
                self.copies.borrow_mut().insert(key, uploaded);
            }
            let copies = self.copies.borrow();
            let buf = copies.get(&key).expect("cached BF16 copy");
            let w_range = buf.range(0, weight_bytes)?;
            self.ctx.dense_gemv(DenseGemvCall {
                shape,
                dtype: DenseDtype::Bf16,
                w: w_range,
                x: x_range,
                y: y_range,
            })?;
        }
        drop(x_buf);
        drop(y_buf);
        self.read_y(rows)
    }

    /// Computes an NVFP4 or MXFP8 matrix-vector product `y = outer * W * x` where `codes` and
    /// `scales` sit at `codes_abs` and `scales_abs` inside the mapped safetensors file.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_fp_quant(
        &self,
        file_bytes: &[u8],
        mode: FpQuantMode,
        codes_abs: usize,
        scales_abs: usize,
        rows: usize,
        cols: usize,
        outer: f32,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let Some((code_bytes, scale_bytes)) = mode.byte_lengths(rows, cols) else {
            return Err(EngError::BadRequest(format!(
                "invalid fp_quant geometry {mode:?} {rows}x{cols}"
            )));
        };
        let codes_end = codes_abs
            .checked_add(code_bytes)
            .filter(|&e| e <= self.file_len)
            .ok_or_else(|| EngError::BadRequest("fp_quant codes escape mapped file".to_owned()))?;
        let scales_end = scales_abs
            .checked_add(scale_bytes)
            .filter(|&e| e <= self.file_len)
            .ok_or_else(|| EngError::BadRequest("fp_quant scales escape mapped file".to_owned()))?;

        self.ensure_scratch(cols, rows)?;
        self.write_x(x)?;

        let c_base = codes_abs & !3usize;
        let c_off = codes_abs & 3usize;
        let c_span = (c_off + code_bytes).next_multiple_of(4);
        let s_base = scales_abs & !3usize;
        let s_off = scales_abs & 3usize;
        let s_span = (s_off + scale_bytes).next_multiple_of(4);

        let c_in_pages = c_base + c_span <= self.pages.bytes();
        let s_in_pages = s_base + s_span <= self.pages.bytes();

        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let x_range = x_buf.range(0, cols * 4)?;
        let y_range = y_buf.range(0, rows * 4)?;

        if c_in_pages && s_in_pages {
            let codes_range = self.pages.range(c_base, c_span)?;
            let scales_range = self.pages.range(s_base, s_span)?;
            self.ctx.fp_quant_matvec(FpQuantMatvecCall {
                mode,
                rows,
                cols,
                codes: codes_range,
                codes_off: c_off,
                scales: scales_range,
                scales_off: s_off,
                outer,
                x: x_range,
                y: y_range,
            })?;
        } else {
            let mut c_copy = file_bytes[codes_abs..codes_end].to_vec();
            c_copy.resize(c_copy.len().next_multiple_of(4), 0);
            let mut s_copy = file_bytes[scales_abs..scales_end].to_vec();
            s_copy.resize(s_copy.len().next_multiple_of(4), 0);
            let c_dev = self.ctx.upload(&c_copy)?;
            let s_dev = self.ctx.upload(&s_copy)?;
            self.ctx.fp_quant_matvec(FpQuantMatvecCall {
                mode,
                rows,
                cols,
                codes: c_dev.range(0, c_dev.bytes())?,
                codes_off: 0,
                scales: s_dev.range(0, s_dev.bytes())?,
                scales_off: 0,
                outer,
                x: x_range,
                y: y_range,
            })?;
        }
        drop(x_buf);
        drop(y_buf);
        self.read_y(rows)
    }
}
