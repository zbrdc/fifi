//! Resident NVFP4 and MXFP8 matrix-vector product on Metal.
//!
//! Computes `y = outer * W * x` for ModelOpt NVFP4 (4-bit E2M1 + per-16 E4M3FN scale + f32 outer)
//! and MXFP8 (8-bit E4M3FN + per-32 E8M0 scale) matrices directly over mapped safetensors buffers.

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

const SOURCE: &str = include_str!("../native/fp_quant_matvec.metal");
const KERNEL: &str = "fp_quant_matvec";
const THREADGROUP_WIDTH: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FpQuantMode {
    Nvfp4,
    Mxfp8,
}

impl FpQuantMode {
    const fn code(self) -> u32 {
        match self {
            Self::Nvfp4 => 0,
            Self::Mxfp8 => 1,
        }
    }

    pub(crate) const fn group_size(self) -> usize {
        match self {
            Self::Nvfp4 => 16,
            Self::Mxfp8 => 32,
        }
    }

    pub(crate) fn byte_lengths(self, rows: usize, cols: usize) -> Option<(usize, usize)> {
        let group = self.group_size();
        if rows == 0 || cols == 0 || !cols.is_multiple_of(group) {
            return None;
        }
        let elems = rows.checked_mul(cols)?;
        let code_bytes = match self {
            Self::Nvfp4 => elems / 2,
            Self::Mxfp8 => elems,
        };
        let scale_bytes = elems / group;
        Some((code_bytes, scale_bytes))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FpQuantMatvecCall<'b> {
    pub(crate) mode: FpQuantMode,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) codes: DeviceRange<'b>,
    pub(crate) codes_off: usize,
    pub(crate) scales: DeviceRange<'b>,
    pub(crate) scales_off: usize,
    pub(crate) outer: f32,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FpQuantParams {
    rows: u32,
    cols: u32,
    mode: u32,
    codes_off: u32,
    scales_off: u32,
    outer: f32,
    pad0: u32,
    pad1: u32,
}

const _: () = assert!(std::mem::size_of::<FpQuantParams>() == 32);

impl FpQuantParams {
    fn bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let words = [
            self.rows,
            self.cols,
            self.mode,
            self.codes_off,
            self.scales_off,
            self.outer.to_bits(),
            self.pad0,
            self.pad1,
        ];
        for (slot, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *slot = word.to_le_bytes();
        }
        out
    }
}

struct Plan {
    bindings: [Binding; 4],
    params: FpQuantParams,
    rows: usize,
}

impl MetalContext {
    pub(crate) fn fp_quant_matvec(&self, call: FpQuantMatvecCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.fp_quant_matvec(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn fp_quant_matvec(&mut self, call: FpQuantMatvecCall<'_>) -> Result<(), EngError> {
        let plan = plan_fp_quant_matvec(self.shared(), call)?;
        let kernel = self.shared().kernel(KERNEL, SOURCE)?;
        let grid: Grid = [plan.rows * THREADGROUP_WIDTH, 1, 1];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params.bytes(),
            grid,
            [THREADGROUP_WIDTH, 1, 1],
            1,
        )
    }
}

fn plan_fp_quant_matvec(shared: &Shared, call: FpQuantMatvecCall<'_>) -> Result<Plan, EngError> {
    let Some((code_bytes, scale_bytes)) = call.mode.byte_lengths(call.rows, call.cols) else {
        return Err(EngError::BadRequest(format!(
            "invalid Metal fp_quant_matvec geometry: {:?} {}x{}",
            call.mode, call.rows, call.cols
        )));
    };
    if !call.outer.is_finite() {
        return Err(EngError::BadRequest(format!(
            "Metal fp_quant_matvec outer scale must be finite, got {}",
            call.outer
        )));
    }
    let code_need = call
        .codes_off
        .checked_add(code_bytes)
        .ok_or_else(|| EngError::BadRequest("fp_quant_matvec codes offset overflows".to_owned()))?;
    let scale_need = call.scales_off.checked_add(scale_bytes).ok_or_else(|| {
        EngError::BadRequest("fp_quant_matvec scales offset overflows".to_owned())
    })?;
    let x_need = call
        .cols
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("fp_quant_matvec x size overflows".to_owned()))?;
    let y_need = call
        .rows
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("fp_quant_matvec y size overflows".to_owned()))?;

    require_range(shared, "codes", &call.codes, code_need, RANGE_ALIGN)?;
    require_range(shared, "scales", &call.scales, scale_need, RANGE_ALIGN)?;
    require_range(shared, "x", &call.x, x_need, RANGE_ALIGN)?;
    require_range(shared, "y", &call.y, y_need, RANGE_ALIGN)?;
    if overlaps(&call.y, &call.x)
        || overlaps(&call.y, &call.codes)
        || overlaps(&call.y, &call.scales)
    {
        return Err(EngError::BadRequest(
            "Metal fp_quant_matvec output overlaps input".to_owned(),
        ));
    }

    let rows = u32::try_from(call.rows)
        .map_err(|_| EngError::BadRequest("fp_quant_matvec rows overflow u32".to_owned()))?;
    let cols = u32::try_from(call.cols)
        .map_err(|_| EngError::BadRequest("fp_quant_matvec cols overflow u32".to_owned()))?;
    let codes_off = u32::try_from(call.codes_off)
        .map_err(|_| EngError::BadRequest("fp_quant_matvec codes_off overflows u32".to_owned()))?;
    let scales_off = u32::try_from(call.scales_off)
        .map_err(|_| EngError::BadRequest("fp_quant_matvec scales_off overflows u32".to_owned()))?;

    Ok(Plan {
        bindings: [
            call.codes.binding(),
            call.scales.binding(),
            call.x.binding(),
            call.y.binding(),
        ],
        params: FpQuantParams {
            rows,
            cols,
            mode: call.mode.code(),
            codes_off,
            scales_off,
            outer: call.outer,
            pad0: 0,
            pad1: 0,
        },
        rows: call.rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::nvfp4::E4M3_VALUES;

    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    fn read_f32(buf: &super::super::super::DeviceBuffer, n: usize) -> Vec<f32> {
        let raw = buf.read(0, n * 4).expect("read");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn metal_fp_quant_matvec_matches_cpu_for_nvfp4_and_mxfp8() {
        let ctx = MetalContext::new().expect("metal context");
        let rows = 17usize;
        let cols = 64usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i % 11) as f32 - 5.0) * 0.13).collect();
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_buf = ctx.upload(&x_bytes).expect("upload x");
        let y_buf = ctx.allocate(rows * 4).expect("alloc y");

        // 1. NVFP4 with nonzero sub-word offset (codes_off = 3, scales_off = 1).
        let outer = 0.375f32;
        let mut codes = vec![0u8; 3];
        let mut scales = vec![0u8; 1];
        let mut expected = vec![0.0f32; rows];
        for (r, exp_slot) in expected.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for g in 0..(cols / 16) {
                let sc_byte = 0x30u8 + (((r * 7 + g * 5) % 24) as u8);
                scales.push(sc_byte);
                let sc = E4M3_VALUES[sc_byte as usize];
                let mut gdot = 0.0f32;
                for b in 0..8 {
                    let lo = ((r * 3 + g * 5 + b) % 16) as u8;
                    let hi = ((r * 5 + g * 3 + b * 7 + 1) % 16) as u8;
                    codes.push(lo | (hi << 4));
                    gdot += E2M1[lo as usize] * x[g * 16 + b * 2];
                    gdot += E2M1[hi as usize] * x[g * 16 + b * 2 + 1];
                }
                sum += sc * gdot;
            }
            *exp_slot = sum * outer;
        }
        codes.resize(codes.len().next_multiple_of(4), 0);
        scales.resize(scales.len().next_multiple_of(4), 0);
        let c_buf = ctx.upload(&codes).expect("upload nvfp4 codes");
        let s_buf = ctx.upload(&scales).expect("upload nvfp4 scales");
        ctx.fp_quant_matvec(FpQuantMatvecCall {
            mode: FpQuantMode::Nvfp4,
            rows,
            cols,
            codes: c_buf.range(0, c_buf.bytes()).expect("c range"),
            codes_off: 3,
            scales: s_buf.range(0, s_buf.bytes()).expect("s range"),
            scales_off: 1,
            outer,
            x: x_buf.range(0, cols * 4).expect("x range"),
            y: y_buf.range(0, rows * 4).expect("y range"),
        })
        .expect("nvfp4 matvec");
        let got = read_f32(&y_buf, rows);
        for (r, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4,
                "nvfp4 row {r}: got {g}, expected {e}"
            );
        }

        // 2. MXFP8
        let mut codes8 = Vec::new();
        let mut scales8 = Vec::new();
        let mut expected8 = vec![0.0f32; rows];
        for (r, exp_slot) in expected8.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for g in 0..(cols / 32) {
                let sc_byte = 125u8 + (((r + g) % 5) as u8);
                scales8.push(sc_byte);
                let sc = f32::from_bits(u32::from(sc_byte) << 23);
                let mut gdot = 0.0f32;
                for i in 0..32 {
                    let w_byte = 0x20u8 + (((r * 13 + g * 7 + i * 3) % 64) as u8);
                    codes8.push(w_byte);
                    gdot += E4M3_VALUES[w_byte as usize] * x[g * 32 + i];
                }
                sum += sc * gdot;
            }
            *exp_slot = sum;
        }
        codes8.resize(codes8.len().next_multiple_of(4), 0);
        scales8.resize(scales8.len().next_multiple_of(4), 0);
        let c8_buf = ctx.upload(&codes8).expect("upload mxfp8 codes");
        let s8_buf = ctx.upload(&scales8).expect("upload mxfp8 scales");
        ctx.fp_quant_matvec(FpQuantMatvecCall {
            mode: FpQuantMode::Mxfp8,
            rows,
            cols,
            codes: c8_buf.range(0, c8_buf.bytes()).expect("c8 range"),
            codes_off: 0,
            scales: s8_buf.range(0, s8_buf.bytes()).expect("s8 range"),
            scales_off: 0,
            outer: 1.0,
            x: x_buf.range(0, cols * 4).expect("x range"),
            y: y_buf.range(0, rows * 4).expect("y range"),
        })
        .expect("mxfp8 matvec");
        let got8 = read_f32(&y_buf, rows);
        for (r, (&g, &e)) in got8.iter().zip(&expected8).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4,
                "mxfp8 row {r}: got {g}, expected {e}"
            );
        }
    }
}
