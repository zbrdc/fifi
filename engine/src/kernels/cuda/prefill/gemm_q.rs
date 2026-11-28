//! Safe wrappers for the in-house Ampere INT8 Tensor Core dense prefill quantized GEMM
//! (`native/prefill/gemm_q.cu`): [`CudaContext::gemm_q_quantize`] and
//! [`CudaContext::gemm_q_dense`].
//!
//! All five supported weight formats (`Q5_0`, `Q8_0`, `Q4_K`, `Q6_K`, `NVFP4`) read native GGUF
//! block layouts directly without repacking and share ONE universal packed Q8_1 activation buffer
//! produced by [`CudaContext::gemm_q_quantize`]. Both launches allocate no device memory, hold no
//! mutable global device state, and are safe under CUDA Graph capture.
//!
//! Every refusal is a `BadRequest` tagged `gemm_q: <rule>` and occurs before any native call so a
//! bad argument can never latch the CUDA backend.
#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged in-house prefill quantized GEMM pending qualification"
    )
)]

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::prefill::gemm_q::{
    GemmQDenseInts, GemmQDenseRaw, GemmQQuantizeInts, GemmQQuantizeRaw, gemm_q_dense_launch,
    gemm_q_quantize_launch,
};
use crate::kernels::cuda::resident::matvec_q::QuantType;

/// Minimum reduction dimension and required multiple for all five types.
pub(crate) const K_GRID: usize = 256;
/// Maximum reduction dimension (`MAX_DIM`).
pub(crate) const K_MAX: usize = 32_768;
/// Maximum columns (tokens) per prefill chunk.
pub(crate) const M_MAX: usize = 4_096;
/// Maximum input row stride in floats.
const ROW_STRIDE_MAX: usize = 1 << 30;
/// Upper bound on total tile-k iterations (`ceil(n/64) * ceil(m/16) * (k/256)`).
const GRID_LIMIT: usize = 1 << 30;
/// Minimum compute capability required by the Ampere INT8 Tensor Core kernels.
const MIN_AMPERE_CC: i32 = 800;

/// Weight formats served by [`CudaContext::gemm_q_dense`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GemmQType {
    Q50,
    Q80,
    Q4K,
    Q6K,
    Nvfp4,
}

impl GemmQType {
    pub(crate) const ALL: [Self; 5] = [Self::Q50, Self::Q80, Self::Q4K, Self::Q6K, Self::Nvfp4];

    /// Maps a [`QuantType`] onto its dense `gemm_q` variant when supported.
    pub(crate) fn of(ty: QuantType) -> Option<Self> {
        match ty {
            QuantType::Q50 => Some(Self::Q50),
            QuantType::Q80 => Some(Self::Q80),
            QuantType::Q4K => Some(Self::Q4K),
            QuantType::Q6K => Some(Self::Q6K),
            _ => None,
        }
    }

    /// GGUF / `ggml_type` discriminant.
    pub(crate) fn ggml(self) -> c_int {
        match self {
            Self::Q50 => 6,
            Self::Q80 => 8,
            Self::Q4K => 12,
            Self::Q6K => 14,
            Self::Nvfp4 => 40,
        }
    }

    /// Values per native weight block.
    pub(crate) fn block_values(self) -> usize {
        match self {
            Self::Q50 | Self::Q80 => 32,
            Self::Q4K | Self::Q6K => 256,
            Self::Nvfp4 => 64,
        }
    }

    /// Bytes per native weight block.
    pub(crate) fn block_bytes(self) -> usize {
        match self {
            Self::Q50 => 22,
            Self::Q80 => 34,
            Self::Q4K => 144,
            Self::Q6K => 210,
            Self::Nvfp4 => 36,
        }
    }

    /// Exact byte size of `[n][k / block_values]` native weight blocks.
    pub(crate) fn weight_bytes(self, n: usize, k: usize) -> Option<usize> {
        if !k.is_multiple_of(self.block_values()) {
            return None;
        }
        n.checked_mul(k / self.block_values())?
            .checked_mul(self.block_bytes())
    }
}

/// Byte capacities required by one [`CudaContext::gemm_q_dense`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GemmQDenseNeeds {
    pub(crate) w: usize,
    pub(crate) y: usize,
    pub(crate) dst: usize,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("gemm_q: {tag}: {detail}"))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{tag} is {value}, above i32::MAX")))
}

fn pad16(v: usize) -> Option<usize> {
    v.checked_add(15).map(|x| x & !15)
}

fn align256(v: usize) -> Option<usize> {
    v.checked_add(255).map(|x| x & !255)
}

/// Exact packed Q8_1 activation buffer size in bytes for `(k, m)`.
///
/// Layout: `[0 .. k * m)` holds `int8_t x_qs`, followed by
/// `(k / 128) * 8 * pad16(m) * 4` bytes of FP32 `x_ds` (`d` and `s`).
pub(crate) fn gemm_q_act_bytes(k: usize, m: usize) -> Result<usize, EngError> {
    if !(K_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_GRID) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {K_GRID} in {K_GRID}..={K_MAX}"),
        ));
    }
    if m == 0 || m > M_MAX {
        return Err(rule("M", &format!("m is {m}, outside 1..={M_MAX}")));
    }
    let m_pad = pad16(m).ok_or_else(|| rule("size overflow", "m_pad overflows"))?;
    let qs = k
        .checked_mul(m)
        .ok_or_else(|| rule("size overflow", "x_qs bytes overflow"))?;
    let ds = (k / 128)
        .checked_mul(8)
        .and_then(|v| v.checked_mul(m_pad))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("size overflow", "x_ds bytes overflow"))?;
    qs.checked_add(ds)
        .ok_or_else(|| rule("size overflow", "activation buffer bytes overflow"))
}

/// Maximum caller-owned fixup scratch size in bytes for any dense launch on an `nsm`-SM device.
///
/// Includes the 256-byte-aligned Stream-K sync flag prefix (`2 * nsm * 4` rounded up to 256 B)
/// plus `nsm * 128 * 128 * 4` bytes of partial tiles (which also bounds all Split-K launches).
pub(crate) fn gemm_q_fixup_bytes_for_sm(nsm: usize) -> Result<usize, EngError> {
    if nsm == 0 {
        return Err(rule("nsm", "nsm must be positive"));
    }
    let flags_raw = nsm
        .checked_mul(2)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("size overflow", "fixup flags bytes overflow"))?;
    let flags = align256(flags_raw)
        .ok_or_else(|| rule("size overflow", "aligned fixup flags bytes overflow"))?;
    let partials = nsm
        .checked_mul(128 * 128 * 4)
        .ok_or_else(|| rule("size overflow", "fixup partials bytes overflow"))?;
    flags
        .checked_add(partials)
        .ok_or_else(|| rule("size overflow", "fixup total bytes overflow"))
}

/// Checks scalar rules of [`CudaContext::gemm_q_quantize`].
pub(crate) fn check_quantize_rules(
    k: usize,
    row_stride: usize,
    m: usize,
) -> Result<GemmQQuantizeInts, EngError> {
    if !(K_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_GRID) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {K_GRID} in {K_GRID}..={K_MAX}"),
        ));
    }
    if row_stride < k || !row_stride.is_multiple_of(4) || row_stride > ROW_STRIDE_MAX {
        return Err(rule(
            "row_stride",
            &format!(
                "row_stride is {row_stride}, must be a multiple of 4 in {k}..={ROW_STRIDE_MAX}"
            ),
        ));
    }
    if m == 0 || m > M_MAX {
        return Err(rule("M", &format!("m is {m}, outside 1..={M_MAX}")));
    }
    Ok(GemmQQuantizeInts {
        k: to_int("k", k)?,
        row_stride: to_int("row_stride", row_stride)?,
        m: to_int("m", m)?,
    })
}

/// Checks scalar rules of [`CudaContext::gemm_q_dense`].
pub(crate) fn check_dense_rules(
    ty: GemmQType,
    k: usize,
    n: usize,
    m: usize,
    ld: usize,
    col_off: usize,
    has_y_scale: bool,
) -> Result<GemmQDenseInts, EngError> {
    if !(K_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_GRID) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {K_GRID} in {K_GRID}..={K_MAX}"),
        ));
    }
    if n == 0 {
        return Err(rule("N", "n must be positive"));
    }
    if m == 0 || m > M_MAX {
        return Err(rule("M", &format!("m is {m}, outside 1..={M_MAX}")));
    }
    let col_end = col_off
        .checked_add(n)
        .ok_or_else(|| rule("ld", "col_off + n overflows"))?;
    if ld < col_end {
        return Err(rule(
            "ld",
            &format!("ld is {ld}, smaller than col_off + n ({col_end})"),
        ));
    }
    let reach = (m - 1)
        .checked_mul(ld)
        .and_then(|lead| lead.checked_add(col_end))
        .ok_or_else(|| rule("dst reach", "destination reach overflows"))?;
    if reach > i32::MAX as usize {
        return Err(rule(
            "dst reach",
            &format!("destination reach {reach} exceeds i32::MAX"),
        ));
    }
    let grid = n
        .div_ceil(64)
        .checked_mul(m.div_ceil(16))
        .and_then(|tiles| tiles.checked_mul(k / K_GRID))
        .ok_or_else(|| rule("grid limit", "tile grid product overflows"))?;
    if grid >= GRID_LIMIT {
        return Err(rule(
            "grid limit",
            &format!("tile grid {grid} reaches limit {GRID_LIMIT}"),
        ));
    }
    if has_y_scale && ty != GemmQType::Nvfp4 {
        return Err(rule(
            "y_scale",
            &format!("y_scale is only supported for NVFP4, not {ty:?}"),
        ));
    }
    Ok(GemmQDenseInts {
        ty: ty.ggml(),
        k: to_int("k", k)?,
        n: to_int("n", n)?,
        m: to_int("m", m)?,
        ld: to_int("ld", ld)?,
        col_off: to_int("col_off", col_off)?,
    })
}

/// Computes exact byte capacities required by one dense call.
pub(crate) fn gemm_q_dense_needs(
    ty: GemmQType,
    k: usize,
    n: usize,
    m: usize,
    ld: usize,
    col_off: usize,
) -> Result<GemmQDenseNeeds, EngError> {
    let w = ty
        .weight_bytes(n, k)
        .ok_or_else(|| rule("size overflow", "weight bytes overflow"))?;
    let y = gemm_q_act_bytes(k, m)?;
    let dst = m
        .checked_sub(1)
        .and_then(|last| last.checked_mul(ld))
        .and_then(|lead| lead.checked_add(col_off))
        .and_then(|reach| reach.checked_add(n))
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(|| rule("size overflow", "destination bytes overflow"))?;
    Ok(GemmQDenseNeeds { w, y, dst })
}

/// Arguments for [`CudaContext::gemm_q_quantize`].
pub(crate) struct GemmQQuantizeCall<'b> {
    pub(crate) k: usize,
    pub(crate) row_stride: usize,
    pub(crate) m: usize,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
}

/// Arguments for [`CudaContext::gemm_q_dense`].
pub(crate) struct GemmQDenseCall<'b> {
    pub(crate) ty: GemmQType,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) m: usize,
    pub(crate) ld: usize,
    pub(crate) col_off: usize,
    pub(crate) w: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) dst: DeviceRange<'b>,
    pub(crate) fixup: DeviceRange<'b>,
    pub(crate) y_scale: Option<DeviceRange<'b>>,
}

impl CudaContext {
    /// Maximum caller-owned fixup scratch size in bytes for [`Self::gemm_q_dense`] on this device.
    pub(crate) fn gemm_q_fixup_bytes(&self) -> Result<usize, EngError> {
        gemm_q_fixup_bytes_for_sm(self.mmq_device_facts()?.nsm)
    }

    /// Enqueues the universal Q8_1 activation quantizer on `stream`, converting `[m][row_stride]`
    /// FP32 activations in `call.x` into the packed `[x_qs][x_ds]` buffer `call.y`.
    pub(crate) fn gemm_q_quantize(
        &self,
        stream: &DeviceStream,
        call: GemmQQuantizeCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = check_quantize_rules(call.k, call.row_stride, call.m)?;
        let x_need = (call.m - 1)
            .checked_mul(call.row_stride)
            .and_then(|lead| lead.checked_add(call.k))
            .and_then(|floats| floats.checked_mul(4))
            .ok_or_else(|| rule("size overflow", "x bytes overflow"))?;
        let y_need = gemm_q_act_bytes(call.k, call.m)?;
        require_fit("x", &call.x, x_need, 16)?;
        require_fit("y", &call.y, y_need, 16)?;
        require_apart(
            &Claim::of("y", &call.y, y_need),
            &Claim::of("x", &call.x, x_need),
        )?;
        let raw = GemmQQuantizeRaw {
            x: self.raw_range(&call.x)?,
            y: self.raw_range(&call.y)?,
            ints,
        };
        self.launch_on(stream, move |stream| gemm_q_quantize_launch(stream, raw))
    }

    /// Enqueues the in-house Ampere INT8 Tensor Core dense quantized GEMM on `stream`,
    /// writing `dst[j * ld + col_off + i]` for `i < n`, `j < m`.
    pub(crate) fn gemm_q_dense(
        &self,
        stream: &DeviceStream,
        call: GemmQDenseCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let facts = self.mmq_device_facts()?;
        if facts.cc < MIN_AMPERE_CC {
            return Err(rule(
                "arch",
                &format!(
                    "compute capability {} is below Ampere ({MIN_AMPERE_CC})",
                    facts.cc
                ),
            ));
        }
        let ints = check_dense_rules(
            call.ty,
            call.k,
            call.n,
            call.m,
            call.ld,
            call.col_off,
            call.y_scale.is_some(),
        )?;
        let need = gemm_q_dense_needs(call.ty, call.k, call.n, call.m, call.ld, call.col_off)?;
        let fixup_floor = gemm_q_fixup_bytes_for_sm(facts.nsm)?;
        let ys_need = call
            .m
            .checked_mul(4)
            .ok_or_else(|| rule("size overflow", "y_scale bytes overflow"))?;

        require_fit("weight", &call.w, need.w, 16)?;
        require_fit("q8_1", &call.y, need.y, 16)?;
        require_fit("dst", &call.dst, need.dst, 4)?;
        require_fit("fixup", &call.fixup, fixup_floor, 16)?;
        if let Some(ys) = &call.y_scale {
            require_fit("y_scale", ys, ys_need, 4)?;
        }

        let w_claim = Claim::of("weight", &call.w, need.w);
        let y_claim = Claim::of("q8_1", &call.y, need.y);
        let dst_claim = Claim::of("dst", &call.dst, need.dst);
        let fixup_claim = Claim::of("fixup", &call.fixup, call.fixup.bytes());
        require_apart(&dst_claim, &w_claim)?;
        require_apart(&dst_claim, &y_claim)?;
        require_apart(&fixup_claim, &w_claim)?;
        require_apart(&fixup_claim, &y_claim)?;
        require_apart(&fixup_claim, &dst_claim)?;
        if let Some(ys) = &call.y_scale {
            let ys_claim = Claim::of("y_scale", ys, ys_need);
            require_apart(&dst_claim, &ys_claim)?;
            require_apart(&fixup_claim, &ys_claim)?;
        }

        let y_scale = match &call.y_scale {
            Some(ys) => Some(self.raw_range(ys)?),
            None => None,
        };
        let raw = GemmQDenseRaw {
            w: self.raw_range(&call.w)?,
            y: self.raw_range(&call.y)?,
            dst: self.raw_range(&call.dst)?,
            fixup: self.raw_range(&call.fixup)?,
            y_scale,
            ints,
        };
        self.launch_on(stream, move |stream| gemm_q_dense_launch(stream, raw))
    }
}

#[cfg(test)]
mod tests;
