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
    GemmQBuildIdsInts, GemmQBuildIdsRaw, GemmQDenseInts, GemmQDenseRaw, GemmQMmidInts,
    GemmQMmidRaw, GemmQQuantizeGatherInts, GemmQQuantizeGatherRaw, GemmQQuantizeInts,
    GemmQQuantizeRaw, gemm_q_build_ids_launch, gemm_q_dense_launch, gemm_q_mmid_launch,
    gemm_q_quantize_gather_launch, gemm_q_quantize_launch,
};
use crate::kernels::cuda::resident::matvec_q::QuantType;

/// Minimum reduction dimension and required multiple for all five types.
pub(crate) const K_GRID: usize = 256;
/// Maximum reduction dimension (`MAX_DIM`).
pub(crate) const K_MAX: usize = 32_768;
/// Maximum columns (tokens) per prefill chunk.
pub(crate) const M_MAX: usize = 4_096;
/// Maximum experts in a grouped `mmid` launch.
pub(crate) const MAX_EXPERTS: usize = 65_535;
/// Maximum routed experts per token (`top_k`).
pub(crate) const MAX_TOP_K: usize = 32;
/// Maximum compact columns (`m * top_k`) in a grouped launch.
pub(crate) const GROUPED_COLS_MAX: usize = M_MAX * MAX_TOP_K;
/// Prefill status word mask 1: a router fault row (all slots `-1`).
pub(crate) const IDS_ROUTER_FAULT: i32 = 0x1;
/// Prefill status word mask 8: any other flagged router id row.
pub(crate) const IDS_BAD_ROW: i32 = 0x8;
/// Maximum input row stride in floats.
const ROW_STRIDE_MAX: usize = 1 << 30;
/// Upper bound on total tile-k iterations (`ceil(n/64) * ceil(m/16) * (k/256)`).
const GRID_LIMIT: usize = 1 << 30;
/// Minimum compute capability required by the Ampere INT8 Tensor Core kernels.
const MIN_AMPERE_CC: (u32, u32) = (8, 0);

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
pub(in crate::kernels::cuda) fn check_quantize_rules(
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
pub(in crate::kernels::cuda) fn check_dense_rules(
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
        gemm_q_fixup_bytes_for_sm(self.device_attributes_cached()?.sm_count as usize)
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
        let attrs = self.device_attributes_cached()?;
        if attrs.compute_capability < MIN_AMPERE_CC {
            return Err(rule(
                "arch",
                &format!(
                    "compute capability {}.{} is below Ampere ({}.{})",
                    attrs.compute_capability.0,
                    attrs.compute_capability.1,
                    MIN_AMPERE_CC.0,
                    MIN_AMPERE_CC.1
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
        let fixup_floor = gemm_q_fixup_bytes_for_sm(attrs.sm_count as usize)?;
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

/// Exact packed Q8_1 activation buffer size in bytes for grouped `(k, total_cols)`.
pub(crate) fn gemm_q_grouped_act_bytes(k: usize, total_cols: usize) -> Result<usize, EngError> {
    if !(K_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_GRID) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {K_GRID} in {K_GRID}..={K_MAX}"),
        ));
    }
    if total_cols == 0 || total_cols > GROUPED_COLS_MAX {
        return Err(rule(
            "total_cols",
            &format!("total_cols is {total_cols}, outside 1..={GROUPED_COLS_MAX}"),
        ));
    }
    let cols_pad = pad16(total_cols).ok_or_else(|| rule("size overflow", "cols_pad overflows"))?;
    let qs = k
        .checked_mul(total_cols)
        .ok_or_else(|| rule("size overflow", "x_qs bytes overflow"))?;
    let ds = (k / 128)
        .checked_mul(8)
        .and_then(|v| v.checked_mul(cols_pad))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("size overflow", "x_ds bytes overflow"))?;
    qs.checked_add(ds)
        .ok_or_else(|| rule("size overflow", "grouped activation bytes overflow"))
}

/// Shape of one routed-expert id set (`m` tokens × `top_k` picks over `n_experts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GemmQIdsShape {
    pub(crate) n_experts: usize,
    pub(crate) m: usize,
    pub(crate) top_k: usize,
}

impl GemmQIdsShape {
    pub(crate) fn total_cols(&self) -> usize {
        self.m.saturating_mul(self.top_k)
    }
}

/// Checks scalar rules of [`CudaContext::gemm_q_build_ids`].
pub(in crate::kernels::cuda) fn check_build_ids_rules(
    shape: GemmQIdsShape,
) -> Result<GemmQBuildIdsInts, EngError> {
    if shape.n_experts == 0 || shape.n_experts > MAX_EXPERTS {
        return Err(rule(
            "n_experts",
            &format!(
                "n_experts is {}, outside 1..={MAX_EXPERTS}",
                shape.n_experts
            ),
        ));
    }
    if shape.m == 0 || shape.m > M_MAX {
        return Err(rule("M", &format!("m is {}, outside 1..={M_MAX}", shape.m)));
    }
    let top_k_max = MAX_TOP_K.min(shape.n_experts);
    if shape.top_k == 0 || shape.top_k > top_k_max {
        return Err(rule(
            "top_k",
            &format!("top_k is {}, outside 1..={top_k_max}", shape.top_k),
        ));
    }
    Ok(GemmQBuildIdsInts {
        n_experts: to_int("n_experts", shape.n_experts)?,
        m: to_int("m", shape.m)?,
        top_k: to_int("top_k", shape.top_k)?,
    })
}

/// Checks scalar rules of [`CudaContext::gemm_q_quantize_gather`].
pub(in crate::kernels::cuda) fn check_quantize_gather_rules(
    k: usize,
    row_stride: usize,
    total_cols: usize,
    x_div: usize,
    src_rows: usize,
) -> Result<GemmQQuantizeGatherInts, EngError> {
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
    if total_cols == 0 || total_cols > GROUPED_COLS_MAX {
        return Err(rule(
            "total_cols",
            &format!("total_cols is {total_cols}, outside 1..={GROUPED_COLS_MAX}"),
        ));
    }
    if x_div == 0 || x_div > MAX_TOP_K || !total_cols.is_multiple_of(x_div) {
        return Err(rule(
            "x_div",
            &format!("x_div is {x_div}, must divide total_cols ({total_cols}) in 1..={MAX_TOP_K}"),
        ));
    }
    let min_src_rows = total_cols / x_div;
    if src_rows < min_src_rows || src_rows > GROUPED_COLS_MAX {
        return Err(rule(
            "src_rows",
            &format!("src_rows is {src_rows}, outside {min_src_rows}..={GROUPED_COLS_MAX}"),
        ));
    }
    Ok(GemmQQuantizeGatherInts {
        k: to_int("k", k)?,
        row_stride: to_int("row_stride", row_stride)?,
        total_cols: to_int("total_cols", total_cols)?,
        x_div: to_int("x_div", x_div)?,
        src_rows: to_int("src_rows", src_rows)?,
    })
}

/// Checks scalar rules of [`CudaContext::gemm_q_mmid`].
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::cuda) fn check_mmid_rules(
    ty: GemmQType,
    k: usize,
    n: usize,
    n_experts: usize,
    expert_stride: usize,
    total_cols: usize,
    m: usize,
    ld: usize,
    col_off: usize,
    has_y_scale: bool,
) -> Result<GemmQMmidInts, EngError> {
    if !(K_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_GRID) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {K_GRID} in {K_GRID}..={K_MAX}"),
        ));
    }
    if n == 0 {
        return Err(rule("N", "n must be positive"));
    }
    if n_experts == 0 || n_experts > MAX_EXPERTS {
        return Err(rule(
            "n_experts",
            &format!("n_experts is {n_experts}, outside 1..={MAX_EXPERTS}"),
        ));
    }
    if m == 0 || m > M_MAX {
        return Err(rule("M", &format!("m is {m}, outside 1..={M_MAX}")));
    }
    if total_cols < m || !total_cols.is_multiple_of(m) {
        return Err(rule(
            "total_cols",
            &format!("total_cols ({total_cols}) must be a positive multiple of m ({m})"),
        ));
    }
    let top_k = total_cols / m;
    let top_k_max = MAX_TOP_K.min(n_experts);
    if top_k == 0 || top_k > top_k_max {
        return Err(rule(
            "top_k",
            &format!("top_k ({top_k}) outside 1..={top_k_max}"),
        ));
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
    let reach = (total_cols - 1)
        .checked_mul(ld)
        .and_then(|lead| lead.checked_add(col_end))
        .ok_or_else(|| rule("dst reach", "destination reach overflows"))?;
    if reach > i32::MAX as usize {
        return Err(rule(
            "dst reach",
            &format!("destination reach {reach} exceeds i32::MAX"),
        ));
    }
    let one_expert = ty
        .weight_bytes(n, k)
        .ok_or_else(|| rule("size overflow", "expert weight bytes overflow"))?;
    if expert_stride < one_expert || !expert_stride.is_multiple_of(16) {
        return Err(rule(
            "expert_stride",
            &format!("expert_stride ({expert_stride}) must be 16-byte aligned and >= {one_expert}"),
        ));
    }
    (n_experts - 1)
        .checked_mul(expert_stride)
        .and_then(|v| v.checked_add(one_expert))
        .ok_or_else(|| rule("size overflow", "weight stack bytes overflow"))?;
    let active_experts = total_cols.min(n_experts);
    let worst_blocks = n
        .div_ceil(64)
        .checked_mul(
            total_cols
                .div_ceil(16)
                .checked_add(active_experts)
                .ok_or_else(|| rule("grid limit", "column tile count overflows"))?,
        )
        .ok_or_else(|| rule("grid limit", "grouped block count overflows"))?;
    if worst_blocks >= GRID_LIMIT {
        return Err(rule(
            "grid limit",
            &format!("grouped grid {worst_blocks} reaches limit {GRID_LIMIT}"),
        ));
    }
    if has_y_scale && ty != GemmQType::Nvfp4 {
        return Err(rule(
            "y_scale",
            &format!("y_scale is only supported for NVFP4, not {ty:?}"),
        ));
    }
    Ok(GemmQMmidInts {
        ty: ty.ggml(),
        k: to_int("k", k)?,
        n: to_int("n", n)?,
        n_experts: to_int("n_experts", n_experts)?,
        total_cols: to_int("total_cols", total_cols)?,
        m: to_int("m", m)?,
        ld: to_int("ld", ld)?,
        col_off: to_int("col_off", col_off)?,
        expert_stride,
    })
}

/// Byte capacities required by one grouped [`CudaContext::gemm_q_mmid`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GemmQMmidNeeds {
    pub(crate) w: usize,
    pub(crate) y: usize,
    pub(crate) ids_dst: usize,
    pub(crate) expert_bounds: usize,
    pub(crate) dst: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q_mmid_needs(
    ty: GemmQType,
    k: usize,
    n: usize,
    n_experts: usize,
    expert_stride: usize,
    total_cols: usize,
    ld: usize,
    col_off: usize,
) -> Result<GemmQMmidNeeds, EngError> {
    let one_expert = ty
        .weight_bytes(n, k)
        .ok_or_else(|| rule("size overflow", "expert weight bytes overflow"))?;
    let w = n_experts
        .checked_sub(1)
        .and_then(|e| e.checked_mul(expert_stride))
        .and_then(|v| v.checked_add(one_expert))
        .ok_or_else(|| rule("size overflow", "weight stack bytes overflow"))?;
    let y = gemm_q_grouped_act_bytes(k, total_cols)?;
    let ids_dst = total_cols
        .checked_mul(4)
        .ok_or_else(|| rule("size overflow", "ids_dst bytes overflow"))?;
    let expert_bounds = n_experts
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| rule("size overflow", "expert_bounds bytes overflow"))?;
    let dst = total_cols
        .checked_sub(1)
        .and_then(|last| last.checked_mul(ld))
        .and_then(|lead| lead.checked_add(col_off))
        .and_then(|reach| reach.checked_add(n))
        .and_then(|floats| floats.checked_mul(4))
        .ok_or_else(|| rule("size overflow", "destination bytes overflow"))?;
    Ok(GemmQMmidNeeds {
        w,
        y,
        ids_dst,
        expert_bounds,
        dst,
    })
}

/// Output ranges written by [`CudaContext::gemm_q_build_ids`].
pub(crate) struct GemmQBuildIdsCall<'b> {
    pub(crate) shape: GemmQIdsShape,
    pub(crate) ids: DeviceRange<'b>,
    pub(crate) ids_g: DeviceRange<'b>,
    pub(crate) ids_src1: DeviceRange<'b>,
    pub(crate) ids_dst: DeviceRange<'b>,
    pub(crate) expert_bounds: DeviceRange<'b>,
    pub(crate) status: Option<DeviceRange<'b>>,
}

/// Validated, constructor-only routed-expert id tables produced by
/// [`CudaContext::gemm_q_build_ids`]. Private fields guarantee `gemm_q_quantize_gather` and
/// `gemm_q_mmid` never consume unguarded caller-supplied device indices.
pub(crate) struct GemmQIds<'b> {
    shape: GemmQIdsShape,
    ids_src1: DeviceRange<'b>,
    ids_dst: DeviceRange<'b>,
    expert_bounds: DeviceRange<'b>,
}

impl<'b> GemmQIds<'b> {
    pub(crate) fn shape(&self) -> GemmQIdsShape {
        self.shape
    }

    pub(crate) fn ids_src1(&self) -> &DeviceRange<'b> {
        &self.ids_src1
    }

    pub(crate) fn ids_dst(&self) -> &DeviceRange<'b> {
        &self.ids_dst
    }

    pub(crate) fn expert_bounds(&self) -> &DeviceRange<'b> {
        &self.expert_bounds
    }
}

/// Arguments for [`CudaContext::gemm_q_quantize_gather`].
pub(crate) struct GemmQQuantizeGatherCall<'b> {
    pub(crate) k: usize,
    pub(crate) row_stride: usize,
    /// `top_k` for gate/up (reads token rows `[m][row_stride]`), `1` for down (reads `[m*top_k][row_stride]`).
    pub(crate) x_div: usize,
    pub(crate) src_rows: usize,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
}

/// Arguments for [`CudaContext::gemm_q_mmid`].
pub(crate) struct GemmQMmidCall<'b> {
    pub(crate) ty: GemmQType,
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) expert_stride: usize,
    pub(crate) ld: usize,
    pub(crate) col_off: usize,
    pub(crate) w: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) dst: DeviceRange<'b>,
    pub(crate) y_scale: Option<DeviceRange<'b>>,
}

fn require_written_apart(written: &[Claim<'_>], read: &[Claim<'_>]) -> Result<(), EngError> {
    for (i, claim) in written.iter().enumerate() {
        for other in written[i + 1..].iter().chain(read) {
            require_apart(claim, other)?;
        }
    }
    Ok(())
}

impl CudaContext {
    /// Guards router ids into `ids_g` and builds compact `expert_bounds`, `ids_dst`, and
    /// `ids_src1` on `stream`, returning a validated [`GemmQIds`] handle.
    pub(crate) fn gemm_q_build_ids<'b>(
        &self,
        stream: &DeviceStream,
        call: GemmQBuildIdsCall<'b>,
    ) -> Result<GemmQIds<'b>, EngError> {
        self.ensure_usable()?;
        let ints = check_build_ids_rules(call.shape)?;
        let rows_bytes = call.shape.total_cols() * 4;
        let bounds_bytes = (call.shape.n_experts + 1) * 4;
        require_fit("ids", &call.ids, rows_bytes, 4)?;
        require_fit("ids_g", &call.ids_g, rows_bytes, 4)?;
        require_fit("ids_src1", &call.ids_src1, rows_bytes, 4)?;
        require_fit("ids_dst", &call.ids_dst, rows_bytes, 4)?;
        require_fit("expert_bounds", &call.expert_bounds, bounds_bytes, 4)?;
        let mut written = vec![
            Claim::of("ids_g", &call.ids_g, rows_bytes),
            Claim::of("ids_src1", &call.ids_src1, rows_bytes),
            Claim::of("ids_dst", &call.ids_dst, rows_bytes),
            Claim::of("expert_bounds", &call.expert_bounds, bounds_bytes),
        ];
        if let Some(status) = &call.status {
            require_fit("status", status, 4, 4)?;
            written.push(Claim::of("status", status, 4));
        }
        require_written_apart(&written, &[Claim::of("ids", &call.ids, rows_bytes)])?;
        let status = match &call.status {
            Some(s) => Some(self.raw_range(s)?),
            None => None,
        };
        let raw = GemmQBuildIdsRaw {
            ids: self.raw_range(&call.ids)?,
            ids_g: self.raw_range(&call.ids_g)?,
            ids_src1: self.raw_range(&call.ids_src1)?,
            ids_dst: self.raw_range(&call.ids_dst)?,
            expert_bounds: self.raw_range(&call.expert_bounds)?,
            status,
            ints,
        };
        self.launch_on(stream, move |stream| gemm_q_build_ids_launch(stream, raw))?;
        Ok(GemmQIds {
            shape: call.shape,
            ids_src1: call.ids_src1,
            ids_dst: call.ids_dst,
            expert_bounds: call.expert_bounds,
        })
    }

    /// Gather-quantizes FP32 activation rows `x[ids_dst[col] / x_div]` into compact
    /// expert-contiguous Q8_1 `(x_qs, x_ds)` ordered by `ids.expert_bounds`.
    pub(crate) fn gemm_q_quantize_gather(
        &self,
        stream: &DeviceStream,
        ids: &GemmQIds<'_>,
        call: GemmQQuantizeGatherCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let total_cols = ids.shape.total_cols();
        let ints = check_quantize_gather_rules(
            call.k,
            call.row_stride,
            total_cols,
            call.x_div,
            call.src_rows,
        )?;
        let x_need = (call.src_rows - 1)
            .checked_mul(call.row_stride)
            .and_then(|lead| lead.checked_add(call.k))
            .and_then(|floats| floats.checked_mul(4))
            .ok_or_else(|| rule("size overflow", "x bytes overflow"))?;
        let ids_need = total_cols * 4;
        let y_need = gemm_q_grouped_act_bytes(call.k, total_cols)?;
        require_fit("x", &call.x, x_need, 16)?;
        require_fit("ids_dst", &ids.ids_dst, ids_need, 4)?;
        require_fit("y", &call.y, y_need, 16)?;
        let y_claim = Claim::of("y", &call.y, y_need);
        require_apart(&y_claim, &Claim::of("x", &call.x, x_need))?;
        require_apart(&y_claim, &Claim::of("ids_dst", &ids.ids_dst, ids_need))?;
        let raw = GemmQQuantizeGatherRaw {
            x: self.raw_range(&call.x)?,
            ids_dst: self.raw_range(&ids.ids_dst)?,
            y: self.raw_range(&call.y)?,
            ints,
        };
        self.launch_on(stream, move |stream| {
            gemm_q_quantize_gather_launch(stream, raw)
        })
    }

    /// Enqueues the in-house Ampere INT8 Tensor Core grouped routed-expert GEMM on `stream`,
    /// scattering `dst[ids_dst[col] * ld + col_off + i]` for each expert's compact columns.
    pub(crate) fn gemm_q_mmid(
        &self,
        stream: &DeviceStream,
        ids: &GemmQIds<'_>,
        call: GemmQMmidCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let attrs = self.device_attributes_cached()?;
        if attrs.compute_capability < MIN_AMPERE_CC {
            return Err(rule(
                "arch",
                &format!(
                    "compute capability {}.{} is below Ampere ({}.{})",
                    attrs.compute_capability.0,
                    attrs.compute_capability.1,
                    MIN_AMPERE_CC.0,
                    MIN_AMPERE_CC.1
                ),
            ));
        }
        let total_cols = ids.shape.total_cols();
        let ints = check_mmid_rules(
            call.ty,
            call.k,
            call.n,
            ids.shape.n_experts,
            call.expert_stride,
            total_cols,
            ids.shape.m,
            call.ld,
            call.col_off,
            call.y_scale.is_some(),
        )?;
        let need = gemm_q_mmid_needs(
            call.ty,
            call.k,
            call.n,
            ids.shape.n_experts,
            call.expert_stride,
            total_cols,
            call.ld,
            call.col_off,
        )?;
        let ys_need = total_cols * 4;
        require_fit("weight", &call.w, need.w, 16)?;
        require_fit("q8_1", &call.y, need.y, 16)?;
        require_fit("ids_dst", &ids.ids_dst, need.ids_dst, 4)?;
        require_fit("expert_bounds", &ids.expert_bounds, need.expert_bounds, 4)?;
        require_fit("dst", &call.dst, need.dst, 4)?;
        if let Some(ys) = &call.y_scale {
            require_fit("y_scale", ys, ys_need, 4)?;
        }

        let dst_claim = Claim::of("dst", &call.dst, need.dst);
        require_apart(&dst_claim, &Claim::of("weight", &call.w, need.w))?;
        require_apart(&dst_claim, &Claim::of("q8_1", &call.y, need.y))?;
        require_apart(
            &dst_claim,
            &Claim::of("ids_dst", &ids.ids_dst, need.ids_dst),
        )?;
        require_apart(
            &dst_claim,
            &Claim::of("expert_bounds", &ids.expert_bounds, need.expert_bounds),
        )?;
        if let Some(ys) = &call.y_scale {
            require_apart(&dst_claim, &Claim::of("y_scale", ys, ys_need))?;
        }

        let y_scale = match &call.y_scale {
            Some(ys) => Some(self.raw_range(ys)?),
            None => None,
        };
        let raw = GemmQMmidRaw {
            w: self.raw_range(&call.w)?,
            y: self.raw_range(&call.y)?,
            ids_dst: self.raw_range(&ids.ids_dst)?,
            expert_bounds: self.raw_range(&ids.expert_bounds)?,
            dst: self.raw_range(&call.dst)?,
            y_scale,
            ints,
        };
        self.launch_on(stream, move |stream| gemm_q_mmid_launch(stream, raw))
    }
}

#[cfg(test)]
mod tests;
