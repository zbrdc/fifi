//! Safe wrappers for the in-house Ampere INT8 Tensor Core dense prefill quantized GEMM
//! (`native/prefill/gemm_q.cu`): [`CudaContext::gemm_q_quantize`] and
//! [`CudaContext::gemm_q_dense`].
//!
//! All supported weight formats read native GGUF block layouts directly without repacking. These
//! formats are `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, and `NVFP4`. They also include the
//! `K=256` codebook types `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ3_S`, `IQ2_S`, `IQ4_XS`,
//! and `IQ1_M`. They also include the `K=128` types `Q4_0`, `IQ4_NL`, `Q2_0`, and `MXFP4`. All
//! formats share ONE universal packed Q8_1 activation buffer produced by
//! [`CudaContext::gemm_q_quantize`]. Both launches allocate no device memory, hold no mutable
//! global device state, and are safe under CUDA Graph capture.
//!
//! Every refusal is a `BadRequest` tagged `gemm_q: <rule>` and occurs before any native call so a
//! bad argument can never latch the CUDA backend.

use std::ffi::c_int;

use crate::EngError;
#[cfg(test)]
use crate::kernels::cuda::context::DeviceBuffer;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::prefill::gemm_q::{
    GemmQBuildIdsInts, GemmQBuildIdsRaw, GemmQDenseInts, GemmQDenseRaw, GemmQMmidInts,
    GemmQMmidRaw, GemmQQuantizeGatherInts, GemmQQuantizeGatherRaw, GemmQQuantizeInts,
    GemmQQuantizeRaw, GemmQZeroInactiveInts, GemmQZeroInactiveRaw, gemm_q_build_ids_launch,
    gemm_q_dense_launch, gemm_q_mmid_launch, gemm_q_quantize_gather_launch, gemm_q_quantize_launch,
    gemm_q_zero_inactive_launch,
};
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::kernels::cuda::{NativeBlocks, NativeWeight};

/// Minimum reduction dimension and required multiple for universal Q8_1 activations and `K=64` types.
pub(crate) const K_ACT_GRID: usize = 64;
/// Minimum reduction dimension and required multiple for `K=128` weight types (`NVFP4`, `Q4_0`, `IQ4_NL`, `Q2_0`, `MXFP4`).
pub(crate) const K_GRID_128: usize = 128;
/// Minimum reduction dimension and required multiple for `K=256` weight types.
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
#[cfg(test)]
pub(crate) const IDS_ROUTER_FAULT: i32 = 0x1;
/// Prefill status word mask 8: any other flagged router id row.
#[cfg(test)]
pub(crate) const IDS_BAD_ROW: i32 = 0x8;
/// Maximum input row stride in floats.
const ROW_STRIDE_MAX: usize = 1 << 30;
/// Upper bound on total tile-k iterations (`ceil(n/64) * ceil(m/16) * (k / ty.k_grid())`).
const GRID_LIMIT: usize = 1 << 30;
/// Minimum compute capability required by the Ampere INT8 Tensor Core kernels.
const MIN_AMPERE_CC: (u32, u32) = (8, 0);

/// Weight formats served by [`CudaContext::gemm_q_dense`] and [`CudaContext::gemm_q_mmid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GemmQType {
    Q50,
    Q80,
    Q4K,
    Q5K,
    Q6K,
    Nvfp4,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    Iq1M,
    Q20,
    Mxfp4,
    Q40,
    Q2K,
    Q3K,
}

impl GemmQType {
    pub(crate) const ALL: [Self; 20] = [
        Self::Q50,
        Self::Q80,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Nvfp4,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq3Xxs,
        Self::Iq1S,
        Self::Iq4Nl,
        Self::Iq3S,
        Self::Iq2S,
        Self::Iq4Xs,
        Self::Iq1M,
        Self::Q20,
        Self::Mxfp4,
        Self::Q40,
        Self::Q2K,
        Self::Q3K,
    ];

    /// Maps a default-enabled [`QuantType`] onto its `gemm_q` variant.
    ///
    /// [`Self::of_prefill`] enables codebook types for prefill by default. That separation keeps
    /// callers of [`Self::of`] that assume 16-column matvec fallback (such as `dflash2`) on their
    /// existing path. Set `FIFI_CUDA_GEMM_Q_CODEBOOK=0` to roll back.
    pub(crate) fn of(ty: QuantType) -> Option<Self> {
        match ty {
            QuantType::Q50 => Some(Self::Q50),
            QuantType::Q80 => Some(Self::Q80),
            QuantType::Q4K => Some(Self::Q4K),
            QuantType::Q5K => Some(Self::Q5K),
            QuantType::Q6K => Some(Self::Q6K),
            _ => None,
        }
    }

    /// Maps a codebook / 2-bit [`QuantType`] served by `gemm_q_codebook.cuh` onto its `gemm_q`
    /// variant.
    ///
    /// `Q2_K` stays intentionally excluded (and out of [`Self::of`]) so [`Self::of_prefill`]
    /// returns `None` until the kernel is GPU-qualified and promoted in a follow-up slice.
    pub(crate) fn of_codebook(ty: QuantType) -> Option<Self> {
        match ty {
            QuantType::Iq2Xxs => Some(Self::Iq2Xxs),
            QuantType::Iq2Xs => Some(Self::Iq2Xs),
            QuantType::Iq3Xxs => Some(Self::Iq3Xxs),
            QuantType::Iq1S => Some(Self::Iq1S),
            QuantType::Iq4Nl => Some(Self::Iq4Nl),
            QuantType::Iq3S => Some(Self::Iq3S),
            QuantType::Iq2S => Some(Self::Iq2S),
            QuantType::Iq4Xs => Some(Self::Iq4Xs),
            QuantType::Iq1M => Some(Self::Iq1M),
            QuantType::Q20 => Some(Self::Q20),
            QuantType::Mxfp4 => Some(Self::Mxfp4),
            QuantType::Q40 => Some(Self::Q40),
            QuantType::Q3K => Some(Self::Q3K),
            _ => None,
        }
    }

    /// Maps a [`QuantType`] onto its `gemm_q` prefill variant, including codebook formats by
    /// default on Ampere+ (`FIFI_CUDA_GEMM_Q_CODEBOOK=0` rolls back codebook types and
    /// `FIFI_CUDA_GEMM_Q_Q5K=0` rolls back `Q5_K` to `gemm_dq`).
    pub(crate) fn of_prefill(ty: QuantType) -> Option<Self> {
        if ty == QuantType::Q5K && !q5k_prefill_enabled() {
            return None;
        }
        Self::of(ty).or_else(|| {
            codebook_prefill_enabled()
                .then(|| Self::of_codebook(ty))
                .flatten()
        })
    }

    /// Minimum reduction dimension and required multiple for this weight format (`64` for
    /// `Q5_0`/`Q8_0`/`Q4_0`/`IQ4_NL`/`Q2_0`/`MXFP4`, `128` for `NVFP4`, `256` for all other
    /// formats).
    pub(crate) fn k_grid(self) -> usize {
        match self {
            Self::Q50 | Self::Q80 | Self::Q40 | Self::Iq4Nl | Self::Q20 | Self::Mxfp4 => K_ACT_GRID,
            Self::Nvfp4 => K_GRID_128,
            _ => K_GRID,
        }
    }

    /// Whether `k` is enabled for model prefill dispatch on this weight format and device.
    /// Qualified `sm_86` cards enable sub-256 `Q5_0`/`Q8_0`/`Q4_0`/`IQ4_NL`/`Q2_0`/`MXFP4` (`K=64`)
    /// and `NVFP4` (`K=128`) by default. `FIFI_CUDA_GEMM_Q_SUB256=0` rolls back. Other Ampere+
    /// cards keep legacy gates (`K=256` for `Q5_0`/`Q8_0`/`NVFP4`, `K=128` for
    /// `Q4_0`/`IQ4_NL`/`Q2_0`/`MXFP4`) without `FIFI_CUDA_GEMM_Q_SUB256=1`.
    pub(crate) fn prefill_k_valid(self, ctx: &CudaContext, k: usize) -> bool {
        let g = match self {
            Self::Q50 | Self::Q80 | Self::Nvfp4 if !sub256_prefill_enabled(ctx) => K_GRID,
            Self::Q40 | Self::Iq4Nl | Self::Q20 | Self::Mxfp4 if !sub256_prefill_enabled(ctx) => {
                K_GRID_128
            }
            _ => self.k_grid(),
        };
        (g..=K_MAX).contains(&k) && k.is_multiple_of(g)
    }

    /// GGUF / `ggml_type` discriminant.
    pub(crate) fn ggml(self) -> c_int {
        match self {
            Self::Q50 => 6,
            Self::Q80 => 8,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Nvfp4 => 40,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::Iq1M => 29,
            Self::Q20 => 42,
            Self::Mxfp4 => 39,
            Self::Q40 => 2,
            Self::Q2K => 10,
            Self::Q3K => 11,
        }
    }

    /// Values per native weight block.
    pub(crate) fn block_values(self) -> usize {
        match self {
            Self::Q50 | Self::Q80 | Self::Q40 | Self::Iq4Nl | Self::Mxfp4 => 32,
            Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q2K
            | Self::Q3K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq1S
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Iq1M => 256,
            Self::Nvfp4 | Self::Q20 => 64,
        }
    }

    /// Bytes per native weight block.
    pub(crate) fn block_bytes(self) -> usize {
        match self {
            Self::Q50 => 22,
            Self::Q80 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Nvfp4 => 36,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq3Xxs => 98,
            Self::Iq1S => 50,
            Self::Q40 | Self::Iq4Nl | Self::Q20 => 18,
            Self::Q2K => 84,
            Self::Q3K | Self::Iq3S => 110,
            Self::Iq2S => 82,
            Self::Iq4Xs => 136,
            Self::Iq1M => 56,
            Self::Mxfp4 => 17,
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

/// Whether codebook weight formats take the `gemm_q` prefill path: default on Ampere+, and
/// `FIFI_CUDA_GEMM_Q_CODEBOOK=0` rolls back to `gemm_dq`.
pub(crate) fn codebook_prefill_enabled() -> bool {
    crate::env_switch::rollback_default_on("FIFI_CUDA_GEMM_Q_CODEBOOK")
}

/// Whether `Q5_K` takes the Ampere INT8 `gemm_q` prefill path: default on Ampere+, and
/// `FIFI_CUDA_GEMM_Q_Q5K=0` rolls back to `gemm_dq`.
pub(crate) fn q5k_prefill_enabled() -> bool {
    crate::env_switch::rollback_default_on("FIFI_CUDA_GEMM_Q_Q5K")
}

/// Evaluates `FIFI_CUDA_DENSE_GEMM_Q_CODEBOOK` (default off, opt-in `1`/`true`/`on`).
pub(crate) fn dense_gemm_q_codebook_enabled_for(env: Option<&std::ffi::OsStr>) -> bool {
    crate::env_switch::eval_scoped_switch("FIFI_CUDA_DENSE_GEMM_Q_CODEBOOK", env, false)
}

/// Whether dense `gemm_q` dispatch admits formats in `GemmQType::of_codebook` (codebook,
/// 2-bit, `Q3_K`, `Q4_0`, and `MXFP4`) through `GemmQType::of_prefill`.
/// Default off during qualification. Set `FIFI_CUDA_DENSE_GEMM_Q_CODEBOOK=1` to opt in
/// (still subject to `FIFI_CUDA_GEMM_Q_CODEBOOK=0` rollback).
pub(crate) fn dense_gemm_q_codebook_enabled() -> bool {
    let env = std::env::var_os("FIFI_CUDA_DENSE_GEMM_Q_CODEBOOK");
    dense_gemm_q_codebook_enabled_for(env.as_deref())
}

/// Resolves the dense `gemm_q` type for `quant` given whether codebook opt-in is active.
/// With `codebook_opt_in` true, delegates to [`GemmQType::of_prefill`] so
/// `FIFI_CUDA_GEMM_Q_Q5K=0` and `FIFI_CUDA_GEMM_Q_CODEBOOK=0` stay authoritative rollbacks.
pub(crate) fn dense_gemm_q_type(quant: QuantType, codebook_opt_in: bool) -> Option<GemmQType> {
    if codebook_opt_in {
        GemmQType::of_prefill(quant)
    } else {
        GemmQType::of(quant).filter(|&ty| ty != GemmQType::Q5K || q5k_prefill_enabled())
    }
}

/// Policy for sub-256 reduction grids (`K=64` for `Q8_0`/`Q5_0`/`Q4_0`/`IQ4_NL`/`Q2_0`/`MXFP4`
/// and `K=128` for `NVFP4`):
/// - `FIFI_CUDA_GEMM_Q_SUB256=0` rolls back to legacy gates (`K=256` for `Q5_0`/`Q8_0`/`NVFP4`,
///   `K=128` for `Q4_0`/`IQ4_NL`/`Q2_0`/`MXFP4`) on every card.
/// - `FIFI_CUDA_GEMM_Q_SUB256=1` opts in on any Ampere+ card (`sm_80+`).
/// - Unset enables automatically on qualified `sm_86` hardware. Other architectures stay on the
///   legacy gates until qualified on hardware.
///
/// Malformed or non-UTF-8 overrides warn and fail closed to `false`.
pub(crate) fn sub256_prefill_enabled_for(cc: (u32, u32), env: Option<&std::ffi::OsStr>) -> bool {
    let enabled =
        crate::env_switch::eval_scoped_switch("FIFI_CUDA_GEMM_Q_SUB256", env, cc == (8, 6));
    enabled && cc >= MIN_AMPERE_CC
}

/// Whether sub-256 reduction grids take the `gemm_q` prefill path on `ctx`.
pub(crate) fn sub256_prefill_enabled(ctx: &CudaContext) -> bool {
    let Ok(attrs) = ctx.device_attributes_cached() else {
        return false;
    };
    let env = std::env::var_os("FIFI_CUDA_GEMM_Q_SUB256");
    sub256_prefill_enabled_for(attrs.compute_capability, env.as_deref())
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("gemm_q: {tag}: {detail}"))
}

/// The Ampere gate of the in-house INT8 Tensor Core GEMMs, named so a refusal reaches the
/// hardware capability record.
fn require_ampere(
    gate: &str,
    attrs: &crate::kernels::cuda::native::device_info::DeviceAttributes,
) -> Result<(), EngError> {
    if attrs.compute_capability >= MIN_AMPERE_CC {
        return Ok(());
    }
    let reason = format!(
        "compute capability {}.{} is below Ampere ({}.{})",
        attrs.compute_capability.0, attrs.compute_capability.1, MIN_AMPERE_CC.0, MIN_AMPERE_CC.1
    );
    crate::family::hardware_capability::record_refusal(gate, &reason);
    Err(rule("arch", &reason))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{tag} is {value}, above i32::MAX")))
}

fn pad16(v: usize) -> Option<usize> {
    v.checked_add(15).map(|x| x & !15)
}

fn pad128(v: usize) -> Option<usize> {
    v.checked_add(127).map(|x| x & !127)
}

fn align256(v: usize) -> Option<usize> {
    v.checked_add(255).map(|x| x & !255)
}

/// Exact packed Q8_1 activation buffer size in bytes for `(k, m)`.
///
/// Layout: `[0 .. pad128(k) * m)` holds `int8_t x_qs`, followed by
/// `(pad128(k) / 128) * 8 * pad16(m) * 4` bytes of FP32 `x_ds` (`d` and `s`).
pub(crate) fn gemm_q_act_bytes(k: usize, m: usize) -> Result<usize, EngError> {
    if !(K_ACT_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_ACT_GRID) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {K_ACT_GRID} in {K_ACT_GRID}..={K_MAX}"),
        ));
    }
    if m == 0 || m > M_MAX {
        return Err(rule("M", &format!("m is {m}, outside 1..={M_MAX}")));
    }
    let m_pad = pad16(m).ok_or_else(|| rule("size overflow", "m_pad overflows"))?;
    let k_pad = pad128(k).ok_or_else(|| rule("size overflow", "k_pad overflows"))?;
    let qs = k_pad
        .checked_mul(m)
        .ok_or_else(|| rule("size overflow", "x_qs bytes overflow"))?;
    let ds = (k_pad / 128)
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
    if !(K_ACT_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_ACT_GRID) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {K_ACT_GRID} in {K_ACT_GRID}..={K_MAX}"),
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
    let k_grid = ty.k_grid();
    if !(k_grid..=K_MAX).contains(&k) || !k.is_multiple_of(k_grid) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {k_grid} in {k_grid}..={K_MAX}"),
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
        .and_then(|tiles| tiles.checked_mul(k / k_grid))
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

/// Checks that `ncols` is within the prefill chunk cap `1..=M_MAX`.
pub(crate) fn check_ncols_domain(ncols: usize) -> Result<(), EngError> {
    if ncols == 0 || ncols > M_MAX {
        return Err(rule(
            "chunk cap",
            &format!("ncols {ncols} is outside 1..={M_MAX}"),
        ));
    }
    Ok(())
}

/// Capacity in `i32` elements of `expert_bounds` (`n_experts + 1`).
pub(crate) fn expert_bounds_ints(n_experts: usize) -> Result<usize, EngError> {
    n_experts
        .checked_add(1)
        .ok_or_else(|| rule("size overflow", "expert_bounds capacity overflows"))
}

/// Capacity in `i32` elements of `ids_src1` (`total_cols`).
pub(crate) fn ids_src1_ints(total_cols: usize) -> usize {
    total_cols
}

/// Capacity in `i32` elements of `ids_dst` (`total_cols`).
pub(crate) fn ids_dst_ints(total_cols: usize) -> usize {
    total_cols
}

/// Whether `gemm_q` implements the quantized type `ty`.
pub(crate) fn dense_takes(ty: QuantType) -> bool {
    GemmQType::of(ty).is_some()
}

/// Whether the Ampere INT8 Tensor Core dense GEMM serves `weight` on `ctx`.
pub(crate) fn dense_gemm_q_serves<W: NativeBlocks + ?Sized>(ctx: &CudaContext, weight: &W) -> bool {
    if !ctx.is_ampere().unwrap_or(false) {
        return false;
    }
    let (quant, k) = (weight.quant(), weight.k());
    let Some(ty) = dense_gemm_q_type(quant, dense_gemm_q_codebook_enabled()) else {
        return false;
    };
    if !ty.prefill_k_valid(ctx, k) {
        return false;
    }
    weight.offset().is_multiple_of(16)
        && ty.weight_bytes(weight.n_rows(), k).is_some_and(|need| {
            weight
                .offset()
                .checked_add(need)
                .is_some_and(|end| weight.buffer().bytes() >= end)
        })
}

/// Whether `weight` is served by batched dense prefill (`gemm_q` on Ampere+ with `k % 256 == 0`,
/// or `gemm_dq` otherwise for supported GGUF types).
pub(crate) fn dense_serves<W: NativeBlocks + ?Sized>(ctx: &CudaContext, weight: &W) -> bool {
    dense_product(ctx, weight).is_some()
}

/// Dense product selected before preparing the activation. Both consume the original f32 rows. Only
/// GemmQ packs them into its own scratch. Neither reads the matvec's Q8_1 rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DenseProduct {
    GemmQ,
    GemmDq,
}

/// Resolve the existing static prefill policy once. An ineligible weight stays on matvec. A launch
/// or scratch error after selection is never a reason to retry with other arithmetic.
pub(crate) fn dense_product<W: NativeBlocks + ?Sized>(
    ctx: &CudaContext,
    weight: &W,
) -> Option<DenseProduct> {
    if dense_gemm_q_serves(ctx, weight) {
        return Some(DenseProduct::GemmQ);
    }
    let (quant, k) = (weight.quant(), weight.k());
    let unit = quant.block_size().max(64);
    (k > 0
        && k.is_multiple_of(unit)
        && quant.weight_bytes(weight.n_rows(), k).is_some_and(|need| {
            weight
                .offset()
                .checked_add(need)
                .is_some_and(|end| weight.buffer().bytes() >= end)
        }))
    .then_some(DenseProduct::GemmDq)
}

/// Arguments for [`CudaContext::gemm_q_dense_native`], over a [`NativeBlocks`] weight with an
/// optional `(row_offset, rows)` segment.
pub(crate) struct GemmQDenseNativeCall<'b, W: ?Sized = NativeWeight> {
    pub(crate) weight: &'b W,
    pub(crate) w_seg: Option<(usize, usize)>,
    pub(crate) m: usize,
    pub(crate) q8_1: DeviceRange<'b>,
    pub(crate) dst: DeviceRange<'b>,
    pub(crate) ld: usize,
    pub(crate) col_off: usize,
    pub(crate) fixup: DeviceRange<'b>,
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
        require_ampere("prefill.gemm_q_dense", attrs)?;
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
        #[cfg(all(test, feature = "cuda-arms-qualification"))]
        let partition_sms = match self.q4k_partition_sms.get() {
            Some(sms) if call.ty == GemmQType::Q4K => {
                if crate::kernels::cuda::native::prefill::gemm_q::full_k_requested() {
                    return Err(rule(
                        "partition_sms",
                        "partition_sms is mutually exclusive with FIFI_TEST_GEMM_Q_FULL_K",
                    ));
                }
                let max_sms = i32::try_from(attrs.sm_count)
                    .map_err(|_| rule("partition_sms", "device SM count overflows i32"))?;
                if !(1..=max_sms).contains(&sms) {
                    return Err(rule(
                        "partition_sms",
                        &format!("partition_sms {sms} outside 1..={max_sms}"),
                    ));
                }
                Some(sms)
            }
            _ => None,
        };
        let raw = GemmQDenseRaw {
            #[cfg(all(test, feature = "cuda-arms-qualification"))]
            partition_sms,
            w: self.raw_range(&call.w)?,
            y: self.raw_range(&call.y)?,
            dst: self.raw_range(&call.dst)?,
            fixup: self.raw_range(&call.fixup)?,
            y_scale,
            ints,
        };
        self.launch_on(stream, move |stream| gemm_q_dense_launch(stream, raw))
    }

    /// Enqueues a dense `gemm_q` projection over a [`NativeBlocks`] weight (or a `(row_off, rows)`
    /// segment of it).
    pub(crate) fn gemm_q_dense_native<W: NativeBlocks + ?Sized>(
        &self,
        stream: &DeviceStream,
        call: GemmQDenseNativeCall<'_, W>,
    ) -> Result<(), EngError> {
        let (quant, k) = (call.weight.quant(), call.weight.k());
        let ty = GemmQType::of(quant)
            .or_else(|| GemmQType::of_codebook(quant))
            .ok_or_else(|| rule("type", &format!("{quant:?} has no gemm_q case")))?;
        let (w_off, n) = match call.w_seg {
            Some((off, rows)) => {
                let end = off
                    .checked_add(rows)
                    .ok_or_else(|| rule("weight segment", "segment row extent overflows"))?;
                if rows == 0 || end > call.weight.n_rows() {
                    return Err(rule(
                        "weight segment",
                        &format!(
                            "rows {rows} at offset {off} leave the weight's {} rows",
                            call.weight.n_rows()
                        ),
                    ));
                }
                (off, rows)
            }
            None => (0, call.weight.n_rows()),
        };
        let row_bytes = ty
            .weight_bytes(1, k)
            .ok_or_else(|| rule("size overflow", "row bytes overflow"))?;
        let w_bytes = ty
            .weight_bytes(n, k)
            .ok_or_else(|| rule("size overflow", "weight bytes overflow"))?;
        let w_start = w_off
            .checked_mul(row_bytes)
            .and_then(|start| start.checked_add(call.weight.offset()))
            .ok_or_else(|| rule("size overflow", "weight offset overflows"))?;
        let w = call.weight.buffer().range(w_start, w_bytes)?;
        self.gemm_q_dense(
            stream,
            GemmQDenseCall {
                ty,
                k,
                n,
                m: call.m,
                ld: call.ld,
                col_off: call.col_off,
                w,
                y: call.q8_1,
                dst: call.dst,
                fixup: call.fixup,
                y_scale: None,
            },
        )
    }
}

/// Exact packed Q8_1 activation buffer size in bytes for grouped `(k, total_cols)`.
pub(crate) fn gemm_q_grouped_act_bytes(k: usize, total_cols: usize) -> Result<usize, EngError> {
    if !(K_ACT_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_ACT_GRID) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {K_ACT_GRID} in {K_ACT_GRID}..={K_MAX}"),
        ));
    }
    if total_cols == 0 || total_cols > GROUPED_COLS_MAX {
        return Err(rule(
            "total_cols",
            &format!("total_cols is {total_cols}, outside 1..={GROUPED_COLS_MAX}"),
        ));
    }
    let cols_pad = pad16(total_cols).ok_or_else(|| rule("size overflow", "cols_pad overflows"))?;
    let k_pad = pad128(k).ok_or_else(|| rule("size overflow", "k_pad overflows"))?;
    let qs = k_pad
        .checked_mul(total_cols)
        .ok_or_else(|| rule("size overflow", "x_qs bytes overflow"))?;
    let ds = (k_pad / 128)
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
    if !(K_ACT_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_ACT_GRID) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {K_ACT_GRID} in {K_ACT_GRID}..={K_MAX}"),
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
    let k_grid = ty.k_grid();
    if !(k_grid..=K_MAX).contains(&k) || !k.is_multiple_of(k_grid) {
        return Err(rule(
            "K",
            &format!("k is {k}, must be a multiple of {k_grid} in {k_grid}..={K_MAX}"),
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

/// Arguments for [`CudaContext::gemm_q_zero_inactive`].
pub(crate) struct GemmQZeroInactiveCall<'b> {
    pub(crate) total_cols: usize,
    pub(crate) rows: usize,
    pub(crate) ld: usize,
    pub(crate) ids_g: DeviceRange<'b>,
    pub(crate) dst: DeviceRange<'b>,
}

/// Device output ranges for host-built or wrapped [`GemmQIds`].
pub(crate) struct GemmQIdsOut<'b> {
    pub(crate) ids_src1: DeviceRange<'b>,
    pub(crate) ids_dst: DeviceRange<'b>,
    pub(crate) expert_bounds: DeviceRange<'b>,
}

/// Caller-built routed-expert id tables on the host (`ids_dst` compact-column-to-slot permutation
/// and `expert_bounds` cumulative counts).
pub(crate) struct HostIds<'h> {
    pub(crate) ids_dst: &'h [i32],
    pub(crate) expert_bounds: &'h [i32],
}

/// Checked, constructor-only routed-expert id tables produced by [`CudaContext::gemm_q_build_ids`],
/// [`GemmQIds::from_host`], or [`GemmQIds::wrap`].
pub(crate) struct GemmQIds<'b> {
    shape: GemmQIdsShape,
    #[cfg_attr(not(test), allow(dead_code))]
    ids_src1: DeviceRange<'b>,
    ids_dst: DeviceRange<'b>,
    expert_bounds: DeviceRange<'b>,
    inactive_ids_g: Option<DeviceRange<'b>>,
}

fn check_bounds_span(
    shape: &GemmQIdsShape,
    bounds: &[i32],
    base: usize,
    end: usize,
) -> Result<(), EngError> {
    let (first, last) = (bounds[0], bounds[shape.n_experts]);
    if usize::try_from(first).ok() != Some(base) || usize::try_from(last).ok() != Some(end) {
        return Err(rule(
            "ids values",
            &format!("expert_bounds runs from {first} to {last}, not from {base} to {end}"),
        ));
    }
    for (expert, pair) in bounds.windows(2).enumerate() {
        let count = pair[1]
            .checked_sub(pair[0])
            .and_then(|d| usize::try_from(d).ok())
            .ok_or_else(|| {
                rule(
                    "ids values",
                    &format!("expert {expert} bounds fall: {}..{}", pair[0], pair[1]),
                )
            })?;
        if count > shape.m {
            return Err(rule(
                "ids values",
                &format!("expert {expert} holds {count} columns, above m {}", shape.m),
            ));
        }
    }
    Ok(())
}

/// Checks caller-built host id invariants and returns the derived inverse map `ids_src1`.
pub(crate) fn check_host_ids(
    shape: &GemmQIdsShape,
    host: &HostIds<'_>,
) -> Result<Vec<i32>, EngError> {
    let (ne, e) = (shape.total_cols(), shape.n_experts);
    let (n_dst, n_bounds) = (host.ids_dst.len(), host.expert_bounds.len());
    if n_dst != ne || n_bounds != e + 1 {
        return Err(rule(
            "ids values",
            &format!(
                "ids_dst holds {n_dst} entries and expert_bounds {n_bounds}, not {ne} and {}",
                e + 1
            ),
        ));
    }
    check_bounds_span(shape, host.expert_bounds, 0, ne)?;
    let mut inverse = vec![-1i32; ne];
    for (c, (&slot, column)) in host.ids_dst.iter().zip(0..).enumerate() {
        let index = usize::try_from(slot)
            .ok()
            .filter(|&index| index < ne)
            .ok_or_else(|| {
                rule(
                    "ids values",
                    &format!("ids_dst[{c}] is {slot}, outside 0..{ne}"),
                )
            })?;
        if inverse[index] != -1 {
            return Err(rule(
                "ids values",
                &format!("ids_dst[{c}] repeats the token slot {slot}"),
            ));
        }
        inverse[index] = column;
    }
    Ok(inverse)
}

fn check_host_ids_span(
    shape: &GemmQIdsShape,
    host: &HostIds<'_>,
    span: (usize, usize),
) -> Result<(), EngError> {
    let (ne, e) = (shape.total_cols(), shape.n_experts);
    let (n_dst, n_bounds) = (host.ids_dst.len(), host.expert_bounds.len());
    if n_dst != ne || n_bounds != e + 1 {
        return Err(rule(
            "ids values",
            &format!(
                "ids_dst holds {n_dst} entries and expert_bounds {n_bounds}, not {ne} and {}",
                e + 1
            ),
        ));
    }
    check_bounds_span(shape, host.expert_bounds, span.0, span.1)?;
    let mut seen = vec![false; ne];
    for (c, &slot) in host.ids_dst.iter().enumerate() {
        let index = usize::try_from(slot)
            .ok()
            .filter(|&index| index < ne)
            .ok_or_else(|| {
                rule(
                    "ids values",
                    &format!("ids_dst[{c}] is {slot}, outside 0..{ne}"),
                )
            })?;
        if seen[index] {
            return Err(rule(
                "ids values",
                &format!("ids_dst[{c}] repeats the token slot {slot}"),
            ));
        }
        seen[index] = true;
    }
    Ok(())
}

fn ids_out_claims<'a>(
    out: &'a GemmQIdsOut<'a>,
    shape: &GemmQIdsShape,
) -> Result<[Claim<'a>; 3], EngError> {
    let rows_bytes = shape.total_cols() * 4;
    let bounds_bytes = (shape.n_experts + 1) * 4;
    require_fit("ids_src1", &out.ids_src1, rows_bytes, 4)?;
    require_fit("ids_dst", &out.ids_dst, rows_bytes, 4)?;
    require_fit("expert_bounds", &out.expert_bounds, bounds_bytes, 4)?;
    Ok([
        Claim::of("ids_src1", &out.ids_src1, rows_bytes),
        Claim::of("ids_dst", &out.ids_dst, rows_bytes),
        Claim::of("expert_bounds", &out.expert_bounds, bounds_bytes),
    ])
}

fn write_ints(
    stream: &DeviceStream,
    range: &DeviceRange<'_>,
    ints: &[i32],
) -> Result<(), EngError> {
    let mut bytes = Vec::with_capacity(ints.len() * 4);
    for &v in ints {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    // `bytes` is a pageable host `Vec<u8>`: `cudaMemcpyAsync` consumes pageable sources
    // before returning without needing a blocking `cudaStreamSynchronize`.
    range
        .buffer()
        .write_at_enqueue(stream, range.offset(), &bytes)
}

impl<'b> GemmQIds<'b> {
    /// Checks host id invariants, derives `ids_src1`, and uploads all three tables on `stream`.
    pub(crate) fn from_host(
        stream: &DeviceStream,
        shape: GemmQIdsShape,
        host: HostIds<'_>,
        out: GemmQIdsOut<'b>,
    ) -> Result<Self, EngError> {
        check_build_ids_rules(shape)?;
        let inverse = check_host_ids(&shape, &host)?;
        Claim::require_written_apart(&ids_out_claims(&out, &shape)?, &[])?;
        write_ints(stream, &out.ids_dst, host.ids_dst)?;
        write_ints(stream, &out.ids_src1, &inverse)?;
        write_ints(stream, &out.expert_bounds, host.expert_bounds)?;
        Ok(Self {
            shape,
            ids_src1: out.ids_src1,
            ids_dst: out.ids_dst,
            expert_bounds: out.expert_bounds,
            inactive_ids_g: None,
        })
    }

    /// Checks invariants over `span` without uploading (wrapping an already-uploaded table for
    /// adjacent bank/cold spans).
    pub(crate) fn wrap(
        shape: GemmQIdsShape,
        host: HostIds<'_>,
        span: (usize, usize),
        out: GemmQIdsOut<'b>,
    ) -> Result<Self, EngError> {
        check_build_ids_rules(shape)?;
        check_host_ids_span(&shape, &host, span)?;
        Claim::require_written_apart(&ids_out_claims(&out, &shape)?, &[])?;
        Ok(Self {
            shape,
            ids_src1: out.ids_src1,
            ids_dst: out.ids_dst,
            expert_bounds: out.expert_bounds,
            inactive_ids_g: None,
        })
    }

    pub(crate) fn shape(&self) -> GemmQIdsShape {
        self.shape
    }

    #[cfg(test)]
    pub(crate) fn ids_src1(&self) -> &DeviceRange<'b> {
        &self.ids_src1
    }

    pub(crate) fn ids_dst(&self) -> &DeviceRange<'b> {
        &self.ids_dst
    }

    pub(crate) fn expert_bounds(&self) -> &DeviceRange<'b> {
        &self.expert_bounds
    }

    /// Returns the guarded `ids_g` buffer for a build with zero-weight dummy-slot filtering
    /// (`weights: Some`).
    pub(crate) fn inactive_ids_g(&self) -> Option<DeviceRange<'b>> {
        self.inactive_ids_g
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

impl CudaContext {
    /// Guards router ids into `ids_g` and builds compact `expert_bounds`, `ids_dst`, and `ids_src1`
    /// on `stream`, returning a checked [`GemmQIds`] handle.
    pub(crate) fn gemm_q_build_ids<'b>(
        &self,
        stream: &DeviceStream,
        call: GemmQBuildIdsCall<'b>,
    ) -> Result<GemmQIds<'b>, EngError> {
        self.gemm_q_build_ids_weighted(stream, call, None)
    }

    /// Guards router ids into `ids_g` with optional router `weights` (`[m][top_k] f32`). For
    /// `weights` set to `Some`, this call filters out slots with weight `0.0` as inactive (`-1`)
    /// before range/duplicate validation and expert-bounds compaction. This allows duplicate
    /// or padded zero-weight dummy slots without faulting.
    pub(crate) fn gemm_q_build_ids_weighted<'b>(
        &self,
        stream: &DeviceStream,
        call: GemmQBuildIdsCall<'b>,
        weights_range: Option<DeviceRange<'b>>,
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
        let mut read = vec![Claim::of("ids", &call.ids, rows_bytes)];
        if let Some(weights) = &weights_range {
            require_fit("weights", weights, rows_bytes, 4)?;
            read.push(Claim::of("weights", weights, rows_bytes));
        }
        Claim::require_written_apart(&written, &read)?;
        let status = match &call.status {
            Some(s) => Some(self.raw_range(s)?),
            None => None,
        };
        let weights = match &weights_range {
            Some(w) => Some(self.raw_range(w)?),
            None => None,
        };
        let raw = GemmQBuildIdsRaw {
            ids: self.raw_range(&call.ids)?,
            ids_g: self.raw_range(&call.ids_g)?,
            ids_src1: self.raw_range(&call.ids_src1)?,
            ids_dst: self.raw_range(&call.ids_dst)?,
            expert_bounds: self.raw_range(&call.expert_bounds)?,
            status,
            weights,
            ints,
        };
        self.launch_on(stream, move |stream| gemm_q_build_ids_launch(stream, raw))?;
        Ok(GemmQIds {
            shape: call.shape,
            ids_src1: call.ids_src1,
            ids_dst: call.ids_dst,
            expert_bounds: call.expert_bounds,
            inactive_ids_g: weights_range.map(|_| call.ids_g),
        })
    }

    /// Zeroes destination slot rows whose guarded id in `call.ids_g` is negative (inactive
    /// zero-weight dummy slots) so downstream weighted combine never multiplies `0.0` by stale
    /// `NaN`/`Inf` scratch values.
    pub(crate) fn gemm_q_zero_inactive(
        &self,
        stream: &DeviceStream,
        call: GemmQZeroInactiveCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.total_cols == 0 || call.total_cols > GROUPED_COLS_MAX {
            return Err(rule(
                "total_cols",
                &format!(
                    "total_cols is {}, outside 1..={GROUPED_COLS_MAX}",
                    call.total_cols
                ),
            ));
        }
        if call.rows == 0 {
            return Err(rule("rows", "rows must be positive"));
        }
        if call.ld < call.rows {
            return Err(rule(
                "ld",
                &format!("ld is {}, smaller than rows ({})", call.ld, call.rows),
            ));
        }
        let reach = (call.total_cols - 1)
            .checked_mul(call.ld)
            .and_then(|lead| lead.checked_add(call.rows))
            .ok_or_else(|| rule("dst reach", "destination reach overflows"))?;
        if reach > i32::MAX as usize {
            return Err(rule(
                "dst reach",
                &format!("destination reach {reach} exceeds i32::MAX"),
            ));
        }
        let ids_need = call.total_cols * 4;
        let dst_need = reach
            .checked_mul(4)
            .ok_or_else(|| rule("size overflow", "destination bytes overflow"))?;
        require_fit("ids_g", &call.ids_g, ids_need, 4)?;
        require_fit("dst", &call.dst, dst_need, 4)?;
        require_apart(
            &Claim::of("dst", &call.dst, dst_need),
            &Claim::of("ids_g", &call.ids_g, ids_need),
        )?;
        let raw = GemmQZeroInactiveRaw {
            ids_g: self.raw_range(&call.ids_g)?,
            dst: self.raw_range(&call.dst)?,
            ints: GemmQZeroInactiveInts {
                total_cols: to_int("total_cols", call.total_cols)?,
                rows: to_int("rows", call.rows)?,
                ld: to_int("ld", call.ld)?,
            },
        };
        self.launch_on(stream, move |stream| {
            gemm_q_zero_inactive_launch(stream, raw)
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
        require_ampere("prefill.gemm_q_mmid", attrs)?;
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

/// Checked shape and exact byte capacities of one dense NVFP4 `gemm_q` projection.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Nvfp4DenseShape {
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) m: usize,
    pub(crate) needs: GemmQDenseNeeds,
}

#[cfg(test)]
impl Nvfp4DenseShape {
    pub(crate) fn new(k: usize, n: usize, m: usize) -> Result<Self, EngError> {
        check_dense_rules(GemmQType::Nvfp4, k, n, m, n, 0, true)?;
        let needs = gemm_q_dense_needs(GemmQType::Nvfp4, k, n, m, n, 0)?;
        Ok(Self { k, n, m, needs })
    }
}

/// Prepared dense NVFP4 `gemm_q` plan owning the replicated per-row scalar factor buffer.
#[cfg(test)]
pub(crate) struct Nvfp4DensePlan<'b> {
    shape: Nvfp4DenseShape,
    weight: DeviceRange<'b>,
    y_scale: DeviceBuffer,
}

/// Arguments for [`CudaContext::gemm_q_nvfp4_dense`].
#[cfg(test)]
pub(crate) struct Nvfp4DenseCall<'a, 'b> {
    pub(crate) plan: &'a Nvfp4DensePlan<'b>,
    pub(crate) q8_1: DeviceRange<'b>,
    pub(crate) dst: DeviceRange<'b>,
    pub(crate) fixup: DeviceRange<'b>,
}

#[cfg(test)]
impl CudaContext {
    /// Builds a dense NVFP4 `gemm_q` plan over `weight` (`[k, n, m]`) with tensor scale `factor`.
    pub(crate) fn gemm_q_nvfp4_dense_plan<'b>(
        &self,
        weight: DeviceRange<'b>,
        [k, n, m]: [usize; 3],
        factor: f32,
    ) -> Result<Nvfp4DensePlan<'b>, EngError> {
        self.ensure_usable()?;
        if !factor.is_finite() {
            return Err(rule("factor", "NVFP4 tensor scale must be finite"));
        }
        let shape = Nvfp4DenseShape::new(k, n, m)?;
        require_fit("weight", &weight, shape.needs.w, 16)?;
        let mut scale_bytes = Vec::with_capacity(m * 4);
        for _ in 0..m {
            scale_bytes.extend_from_slice(&factor.to_ne_bytes());
        }
        let y_scale = self.upload(&scale_bytes)?;
        Ok(Nvfp4DensePlan {
            shape,
            weight,
            y_scale,
        })
    }

    /// Quantizes `[m][k]` FP32 activations into the packed Q8_1 input for `plan`.
    pub(crate) fn gemm_q_nvfp4_dense_input(
        &self,
        stream: &DeviceStream,
        plan: &Nvfp4DensePlan<'_>,
        x: DeviceRange<'_>,
        y: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let s = plan.shape;
        require_apart(
            &Claim::of("y", &y, s.needs.y),
            &Claim::of("weight", &plan.weight, s.needs.w),
        )?;
        self.gemm_q_quantize(
            stream,
            GemmQQuantizeCall {
                k: s.k,
                row_stride: s.k,
                m: s.m,
                x,
                y,
            },
        )
    }

    /// Enqueues the dense NVFP4 `gemm_q` projection described by `call`.
    pub(crate) fn gemm_q_nvfp4_dense(
        &self,
        stream: &DeviceStream,
        call: Nvfp4DenseCall<'_, '_>,
    ) -> Result<(), EngError> {
        let s = call.plan.shape;
        self.gemm_q_dense(
            stream,
            GemmQDenseCall {
                ty: GemmQType::Nvfp4,
                k: s.k,
                n: s.n,
                m: s.m,
                ld: s.n,
                col_off: 0,
                w: call.plan.weight,
                y: call.q8_1,
                dst: call.dst,
                fixup: call.fixup,
                y_scale: Some(call.plan.y_scale.range(0, s.m * 4)?),
            },
        )
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use tests::projection::measure_projection;
