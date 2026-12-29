//! Host-validated compute wrappers for the Stage 1 Vulkan shaders.
//!
//! Every wrapper validates dimensions, alignment, overflow, and workgroup limits before recording
//! into [`VulkanFrame`]. Optional shader inputs fall back to [`VulkanFrame::dummy_range`] because
//! core Vulkan 1.3 requires valid buffer descriptors for every binding.

use super::context::VulkanContext;
use super::device::{VulkanRange, check_bindings};
use super::frame::VulkanFrame;
use super::pipeline::{PipelineId, checked_workgroups};
use super::shader::{
    ATTN_DECODE_GQA, ATTN_DECODE_GQA_MERGE_W32, ATTN_DECODE_GQA_SPLIT_W32, ATTN_DECODE_GQA_W32,
    ATTN_PREFILL_GQA_W32, ATTN_PREP_ROPE, SWIGLU_F32,
};
use super::weights::{VulkanWeight, VulkanWeightEncoding};
use crate::EngError;

/// Flag bits shared with `attn_prep_rope.comp`.
const PREP_FLAG_GATE: u32 = 1 << 0;
const PREP_FLAG_Q_NORM: u32 = 1 << 1;
const PREP_FLAG_K_NORM: u32 = 1 << 2;
const PREP_FLAG_INV_FREQ: u32 = 1 << 3;
const PREP_FLAG_IMM_POS: u32 = 1 << 4;

/// Flag bits shared with `attn_decode_gqa.comp`.
const DECODE_FLAG_GATE: u32 = 1 << 0;
const DECODE_FLAG_SINKS: u32 = 1 << 1;
const DECODE_FLAG_IMM_KV_LEN: u32 = 1 << 2;

/// Maximum immediate position or KV length mirrored from `kMaxPos` and `kMaxKvLen`.
const MAX_IMMEDIATE_POS: u64 = 0x4000_0000;

/// Maximum `head_dim` supported by `attn_prep_rope.comp` and `attn_decode_gqa.comp`.
pub const MAX_ATTN_HEAD_DIM: usize = 256;

fn validate_immediate_prep_pos(
    p0: i32,
    m: usize,
    rows: usize,
    ring: usize,
) -> Result<(), EngError> {
    if p0 < 0 {
        return Err(EngError::BadRequest(format!(
            "attn_prep immediate p0 must be non-negative, got {p0}"
        )));
    }
    let p0_u = p0 as u64;
    if p0_u >= MAX_IMMEDIATE_POS {
        return Err(EngError::BadRequest(format!(
            "attn_prep immediate p0 {p0} exceeds limit {MAX_IMMEDIATE_POS}"
        )));
    }
    if ring == 0 {
        let end = p0_u
            .checked_add(m as u64)
            .ok_or_else(|| EngError::BadRequest("attn_prep position range overflows".to_owned()))?;
        if end > rows as u64 {
            return Err(EngError::BadRequest(format!(
                "attn_prep immediate range {p0}..{end} exceeds rows {rows}"
            )));
        }
    }
    Ok(())
}

fn validate_immediate_kv_len(
    kv_len: i32,
    m: usize,
    cache_rows: usize,
    ring: usize,
) -> Result<(), EngError> {
    if kv_len < 1 {
        return Err(EngError::BadRequest(format!(
            "attn_decode immediate kv_len must be at least 1, got {kv_len}"
        )));
    }
    let kv_u = kv_len as u64;
    if kv_u >= MAX_IMMEDIATE_POS {
        return Err(EngError::BadRequest(format!(
            "attn_decode immediate kv_len {kv_len} exceeds limit {MAX_IMMEDIATE_POS}"
        )));
    }
    if ring == 0 {
        let end = kv_u
            .checked_add(m.saturating_sub(1) as u64)
            .ok_or_else(|| EngError::BadRequest("attn_decode kv_len range overflows".to_owned()))?;
        if end > cache_rows as u64 {
            return Err(EngError::BadRequest(format!(
                "attn_decode immediate kv_len {kv_len} with m={m} exceeds cache_rows {cache_rows}"
            )));
        }
    }
    Ok(())
}

/// Parameters for [`rms_norm_f32`].
pub struct RmsNormCall<'a> {
    pub rows: usize,
    pub n: usize,
    pub eps: f32,
    pub add_one_weight: bool,
    pub x: VulkanRange<'a>,
    pub delta: Option<VulkanRange<'a>>,
    pub weight: VulkanRange<'a>,
    pub out: VulkanRange<'a>,
}

/// Parameters for [`swiglu_f32`].
pub struct SwigluCall<'a> {
    pub rows: usize,
    pub n_ff: usize,
    pub gate_offset: usize,
    pub up_offset: usize,
    pub ld_gate: usize,
    pub ld_up: usize,
    pub ld_out: usize,
    pub gate: VulkanRange<'a>,
    pub up: VulkanRange<'a>,
    pub out: VulkanRange<'a>,
}

/// Parameters for [`matvec_gguf`].
pub struct GgufMatvecCall<'a> {
    pub weight: &'a VulkanWeight,
    pub w_range: VulkanRange<'a>,
    pub x: VulkanRange<'a>,
    pub y: VulkanRange<'a>,
    pub n_tokens: usize,
    pub ld_y: usize,
    pub col_off: usize,
}

/// Position source for [`attn_prep_rope`].
pub enum PrepPosition<'a> {
    /// Reads the starting position from `pos[0]` on the device and ORs `4` into `status[0]` on
    /// out-of-range positions.
    Device {
        pos: VulkanRange<'a>,
        status: VulkanRange<'a>,
    },
    /// Supplies the starting position as a push constant.
    Immediate(i32),
}

/// Parameters for [`attn_prep_rope`].
pub struct AttnPrepCall<'a> {
    pub m: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub ld: usize,
    pub rows: usize,
    pub ring: usize,
    pub has_gate: bool,
    pub eps: f32,
    pub rope_base: f32,
    pub proj: VulkanRange<'a>,
    pub q_norm: Option<VulkanRange<'a>>,
    pub k_norm: Option<VulkanRange<'a>>,
    pub inv_freq: Option<VulkanRange<'a>>,
    pub position: PrepPosition<'a>,
    pub k_cache: VulkanRange<'a>,
    pub v_cache: VulkanRange<'a>,
    pub q_out: VulkanRange<'a>,
}

/// Sequence-length source for [`attn_decode_gqa`].
pub enum DecodeKvLen<'a> {
    /// Reads `kv_len[0]` from a device buffer.
    Device(VulkanRange<'a>),
    /// Supplies `kv_len` as a push constant.
    Immediate(i32),
}

/// Parameters for [`attn_decode_gqa`].
pub struct AttnDecodeCall<'a> {
    pub m: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub ld: usize,
    pub cache_rows: usize,
    pub window: usize,
    pub ring: usize,
    pub scale: f32,
    pub has_gate: bool,
    pub kv_len: DecodeKvLen<'a>,
    pub q: VulkanRange<'a>,
    pub k_cache: VulkanRange<'a>,
    pub v_cache: VulkanRange<'a>,
    pub proj: Option<VulkanRange<'a>>,
    pub sinks: Option<VulkanRange<'a>>,
    pub out: VulkanRange<'a>,
}

fn checked_f32_bytes(elems: usize, what: &str) -> Result<u64, EngError> {
    elems
        .checked_mul(4)
        .map(|v| v as u64)
        .ok_or_else(|| EngError::BadRequest(format!("{what} byte size overflows")))
}

fn checked_u32(val: usize, what: &str) -> Result<u32, EngError> {
    u32::try_from(val).map_err(|_| EngError::BadRequest(format!("{what} exceeds u32::MAX: {val}")))
}

fn checked_grid_y(val: u32, max_y: u32, what: &str) -> Result<u32, EngError> {
    if val == 0 || val > max_y {
        return Err(EngError::BadRequest(format!(
            "{what} ({val}) is outside 1..={max_y}"
        )));
    }
    Ok(val)
}

fn checked_stride_span(
    rows: usize,
    ld: usize,
    offset: usize,
    width: usize,
) -> Result<u64, EngError> {
    if rows == 0 {
        return Ok(0);
    }
    let end_col = offset
        .checked_add(width)
        .ok_or_else(|| EngError::BadRequest("strided column offset overflows".to_owned()))?;
    if end_col > ld {
        return Err(EngError::BadRequest(format!(
            "strided range ({offset} + {width}) exceeds leading dimension {ld}"
        )));
    }
    let span = (rows - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(end_col))
        .ok_or_else(|| EngError::BadRequest("strided element count overflows".to_owned()))?;
    checked_f32_bytes(span, "strided buffer")
}

/// Dispatches `rms_norm_f32` onto `frame`.
///
/// Updates `x` in place before normalizing for `Some(delta)`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] on invalid sizes, alignment, or limits, and
/// [`EngError::Backend`] for driver failures.
pub fn rms_norm_f32(
    context: &VulkanContext,
    frame: &VulkanFrame,
    call: RmsNormCall<'_>,
) -> Result<(), EngError> {
    if call.rows == 0 {
        return Ok(());
    }
    if call.n == 0 {
        return Err(EngError::BadRequest(
            "rms_norm_f32 needs width above zero".to_owned(),
        ));
    }
    if !call.eps.is_finite() || call.eps < 0.0 {
        return Err(EngError::BadRequest(format!(
            "rms_norm_f32 eps must be finite and non-negative, got {}",
            call.eps
        )));
    }
    let rows_u32 = checked_u32(call.rows, "rms_norm rows")?;
    let n_u32 = checked_u32(call.n, "rms_norm width")?;
    checked_grid_y(
        rows_u32,
        context.capabilities().max_compute_workgroup_count[1],
        "rms_norm rows",
    )?;
    let total_bytes = checked_f32_bytes(
        call.rows
            .checked_mul(call.n)
            .ok_or_else(|| EngError::BadRequest("rms_norm element count overflows".to_owned()))?,
        "rms_norm tensor",
    )?;
    let w_bytes = checked_f32_bytes(call.n, "rms_norm weight")?;
    let delta_range = call.delta.unwrap_or_else(|| frame.dummy_range());
    let delta_need = if call.delta.is_some() { total_bytes } else { 4 };
    check_bindings(
        context,
        &[
            ("x", call.x, total_bytes),
            ("delta", delta_range, delta_need),
            ("weight", call.weight, w_bytes),
            ("out", call.out, total_bytes),
        ],
    )?;
    let mut push = [0u8; 16];
    push[0..4].copy_from_slice(&n_u32.to_le_bytes());
    push[4..8].copy_from_slice(&call.eps.to_le_bytes());
    push[8..12].copy_from_slice(&u32::from(call.delta.is_some()).to_le_bytes());
    push[12..16].copy_from_slice(&u32::from(call.add_one_weight).to_le_bytes());
    frame.dispatch(
        context,
        PipelineId::RmsNormF32,
        &[call.x, delta_range, call.weight, call.out],
        &push,
        [1, rows_u32, 1],
    )
}

/// Dispatches `swiglu_f32` onto `frame`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] on invalid sizes, strides, or limits, and
/// [`EngError::Backend`] for driver failures.
pub fn swiglu_f32(
    context: &VulkanContext,
    frame: &VulkanFrame,
    call: SwigluCall<'_>,
) -> Result<(), EngError> {
    if call.rows == 0 || call.n_ff == 0 {
        return Ok(());
    }
    let rows_u32 = checked_u32(call.rows, "swiglu rows")?;
    let n_ff_u32 = checked_u32(call.n_ff, "swiglu width")?;
    let gate_off_u32 = checked_u32(call.gate_offset, "swiglu gate_offset")?;
    let up_off_u32 = checked_u32(call.up_offset, "swiglu up_offset")?;
    let ld_gate_u32 = checked_u32(call.ld_gate, "swiglu ld_gate")?;
    let ld_up_u32 = checked_u32(call.ld_up, "swiglu ld_up")?;
    let ld_out_u32 = checked_u32(call.ld_out, "swiglu ld_out")?;
    let gate_bytes = checked_stride_span(call.rows, call.ld_gate, call.gate_offset, call.n_ff)?;
    let up_bytes = checked_stride_span(call.rows, call.ld_up, call.up_offset, call.n_ff)?;
    let out_bytes = checked_stride_span(call.rows, call.ld_out, 0, call.n_ff)?;
    check_bindings(
        context,
        &[
            ("gate", call.gate, gate_bytes),
            ("up", call.up, up_bytes),
            ("out", call.out, out_bytes),
        ],
    )?;
    let caps = context.capabilities();
    let groups = checked_workgroups(
        n_ff_u32,
        SWIGLU_F32.workgroup_size,
        caps.max_compute_workgroup_count[0],
    )?;
    checked_grid_y(rows_u32, caps.max_compute_workgroup_count[1], "swiglu rows")?;
    let mut push = [0u8; 28];
    push[0..4].copy_from_slice(&rows_u32.to_le_bytes());
    push[4..8].copy_from_slice(&n_ff_u32.to_le_bytes());
    push[8..12].copy_from_slice(&gate_off_u32.to_le_bytes());
    push[12..16].copy_from_slice(&up_off_u32.to_le_bytes());
    push[16..20].copy_from_slice(&ld_gate_u32.to_le_bytes());
    push[20..24].copy_from_slice(&ld_up_u32.to_le_bytes());
    push[24..28].copy_from_slice(&ld_out_u32.to_le_bytes());
    frame.dispatch(
        context,
        PipelineId::SwigluF32,
        &[call.gate, call.up, call.out],
        &push,
        [groups[0], rows_u32, 1],
    )
}

const MATVEC_ROW_TILE: u32 = 4;
const MATVEC_TOK_TILE: u32 = 4;
const MATVEC_MM_TOK_TILE: u32 = 16;

fn quant_encoding_index(encoding: VulkanWeightEncoding) -> Result<usize, EngError> {
    match encoding {
        VulkanWeightEncoding::Q80 => Ok(0),
        VulkanWeightEncoding::Q4K => Ok(1),
        VulkanWeightEncoding::Q6K => Ok(2),
        VulkanWeightEncoding::F32 => Err(EngError::BadRequest(
            "matvec_gguf handles quantized matrices; use dense_matvec_f32_on for F32".to_owned(),
        )),
    }
}

fn select_matvec_pipeline(
    encoding: VulkanWeightEncoding,
    n_tokens: usize,
    caps: &super::context::VulkanCapabilities,
) -> Result<(PipelineId, u32), EngError> {
    const MM_W32: [PipelineId; 3] = [
        PipelineId::MatvecQ8_0MmWave32,
        PipelineId::MatvecQ4KMmWave32,
        PipelineId::MatvecQ6KMmWave32,
    ];
    const DECODE_W32: [PipelineId; 3] = [
        PipelineId::MatvecQ8_0Wave32,
        PipelineId::MatvecQ4KWave32,
        PipelineId::MatvecQ6KWave32,
    ];
    const DECODE_SUB: [PipelineId; 3] = [
        PipelineId::MatvecQ8_0Decode,
        PipelineId::MatvecQ4KDecode,
        PipelineId::MatvecQ6KDecode,
    ];
    const PORTABLE: [PipelineId; 3] = [
        PipelineId::MatvecQ8_0,
        PipelineId::MatvecQ4K,
        PipelineId::MatvecQ6K,
    ];
    let idx = quant_encoding_index(encoding)?;
    let has_w32 = caps.subgroup_arithmetic
        && (caps.subgroup_size_32_control
            || (caps.subgroup_size == 32
                && caps.min_subgroup_size == 32
                && caps.max_subgroup_size == 32));
    let min_sub = if caps.min_subgroup_size > 0 {
        caps.min_subgroup_size
    } else {
        caps.subgroup_size
    };
    if n_tokens > 1 && has_w32 {
        Ok((MM_W32[idx], MATVEC_MM_TOK_TILE))
    } else if n_tokens == 1 && has_w32 {
        Ok((DECODE_W32[idx], MATVEC_TOK_TILE))
    } else if n_tokens == 1 && caps.subgroup_arithmetic && min_sub >= 4 {
        Ok((DECODE_SUB[idx], MATVEC_TOK_TILE))
    } else {
        Ok((PORTABLE[idx], MATVEC_TOK_TILE))
    }
}

/// Dispatches a quantized GGUF (`Q8_0`, `Q4_K`, `Q6_K`) matrix-vector or multi-row product into
/// strided `y`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] for unsupported encodings, unaligned widths, invalid output
/// strides, or exceeded dispatch limits, and [`EngError::Backend`] for driver failures.
pub fn matvec_gguf(
    context: &VulkanContext,
    frame: &VulkanFrame,
    call: GgufMatvecCall<'_>,
) -> Result<(), EngError> {
    let rows = call.weight.n_rows();
    let cols = call.weight.k();
    if rows == 0 || call.n_tokens == 0 {
        return Ok(());
    }
    let encoding = call.weight.encoding();
    let caps = context.capabilities();
    let (pipeline, tok_tile) = select_matvec_pipeline(encoding, call.n_tokens, caps)?;
    let w_bytes = encoding.byte_len(rows, cols)?;
    let w_word_bytes = w_bytes
        .max(4)
        .checked_next_multiple_of(4)
        .ok_or_else(|| EngError::BadRequest("matvec weight bytes overflow u64".to_owned()))?;
    checked_u32(
        usize::try_from(w_word_bytes)
            .map_err(|_| EngError::BadRequest("matvec weight bytes overflow usize".to_owned()))?,
        "matvec weight bytes",
    )?;
    if !call.w_range.offset().is_multiple_of(4) {
        return Err(EngError::BadRequest(format!(
            "quantized weight offset {} is not 4-byte aligned",
            call.w_range.offset()
        )));
    }
    if !call.x.offset().is_multiple_of(16) {
        return Err(EngError::BadRequest(format!(
            "quantized matvec x offset {} is not 16-byte aligned",
            call.x.offset()
        )));
    }
    let x_elems = call
        .n_tokens
        .checked_mul(cols)
        .ok_or_else(|| EngError::BadRequest("matvec x element count overflows".to_owned()))?;
    checked_u32(x_elems, "matvec x elements")?;
    let x_bytes = checked_f32_bytes(x_elems, "matvec x")?;
    let y_bytes = checked_stride_span(call.n_tokens, call.ld_y, call.col_off, rows)?;
    checked_u32(
        usize::try_from(y_bytes)
            .map_err(|_| EngError::BadRequest("matvec output bytes overflow usize".to_owned()))?,
        "matvec output bytes",
    )?;
    let rows_u32 = checked_u32(rows, "matvec rows")?;
    let cols_u32 = checked_u32(cols, "matvec cols")?;
    let n_tokens_u32 = checked_u32(call.n_tokens, "matvec n_tokens")?;
    let ld_y_u32 = checked_u32(call.ld_y, "matvec ld_y")?;
    let col_off_u32 = checked_u32(call.col_off, "matvec col_off")?;
    let grid_x = rows_u32.div_ceil(MATVEC_ROW_TILE);
    let grid_y = n_tokens_u32.div_ceil(tok_tile);
    checked_grid_y(
        grid_x,
        caps.max_compute_workgroup_count[0],
        "matvec row tiles",
    )?;
    checked_grid_y(
        grid_y,
        caps.max_compute_workgroup_count[1],
        "matvec token tiles",
    )?;
    check_bindings(
        context,
        &[
            ("w", call.w_range, w_word_bytes),
            ("x", call.x, x_bytes),
            ("y", call.y, y_bytes),
        ],
    )?;
    let mut push = [0u8; 20];
    push[0..4].copy_from_slice(&rows_u32.to_le_bytes());
    push[4..8].copy_from_slice(&cols_u32.to_le_bytes());
    push[8..12].copy_from_slice(&n_tokens_u32.to_le_bytes());
    push[12..16].copy_from_slice(&ld_y_u32.to_le_bytes());
    push[16..20].copy_from_slice(&col_off_u32.to_le_bytes());
    frame.dispatch(
        context,
        pipeline,
        &[call.w_range, call.x, call.y],
        &push,
        [grid_x, grid_y, 1],
    )
}

/// Validates `attn_prep_rope` geometry and returns `(proj, q_out, kv, norm, inv_freq)` byte sizes.
fn validate_attn_prep_geometry(
    call: &AttnPrepCall<'_>,
) -> Result<(u64, u64, u64, u64, u64), EngError> {
    if call.n_head == 0
        || call.n_kv_head == 0
        || call.head_dim == 0
        || call.head_dim > MAX_ATTN_HEAD_DIM
        || !call.head_dim.is_multiple_of(2)
        || call.n_rot > call.head_dim
        || !call.n_rot.is_multiple_of(2)
    {
        return Err(EngError::BadRequest(format!(
            "invalid attn_prep geometry: hq={} hkv={} hd={} n_rot={}",
            call.n_head, call.n_kv_head, call.head_dim, call.n_rot
        )));
    }
    if call.ring > 0 && call.m > call.ring {
        return Err(EngError::BadRequest(format!(
            "attn_prep chunk m={} exceeds ring capacity {}",
            call.m, call.ring
        )));
    }
    if !call.eps.is_finite() || call.eps < 0.0 {
        return Err(EngError::BadRequest(format!(
            "attn_prep eps must be finite and non-negative, got {}",
            call.eps
        )));
    }
    if call.inv_freq.is_none()
        && call.n_rot > 0
        && (!call.rope_base.is_finite() || call.rope_base <= 0.0)
    {
        return Err(EngError::BadRequest(format!(
            "attn_prep rope_base must be finite and positive, got {}",
            call.rope_base
        )));
    }
    let q_stride = if call.has_gate {
        call.head_dim * 2
    } else {
        call.head_dim
    };
    let proj_width = call
        .n_head
        .checked_mul(q_stride)
        .and_then(|v| v.checked_add(call.n_kv_head.checked_mul(call.head_dim * 2)?))
        .ok_or_else(|| EngError::BadRequest("attn_prep projection width overflows".to_owned()))?;
    let proj_bytes = checked_stride_span(call.m, call.ld, 0, proj_width)?;
    let q_out_bytes = checked_f32_bytes(
        call.m
            .checked_mul(call.n_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .ok_or_else(|| EngError::BadRequest("attn_prep q_out overflows".to_owned()))?,
        "attn_prep q_out",
    )?;
    let cache_slots = if call.ring > 0 { call.ring } else { call.rows };
    if cache_slots == 0 {
        return Err(EngError::BadRequest(
            "attn_prep cache capacity must be above zero".to_owned(),
        ));
    }
    let kv_bytes = cache_slots
        .checked_mul(call.n_kv_head)
        .and_then(|v| v.checked_mul(call.head_dim))
        .and_then(|v| v.checked_mul(2))
        .map(|v| v as u64)
        .ok_or_else(|| EngError::BadRequest("attn_prep kv cache overflows".to_owned()))?;
    let norm_bytes = checked_f32_bytes(call.head_dim, "attn_prep norm")?;
    let inv_freq_bytes = if call.n_rot > 0 {
        checked_f32_bytes(call.n_rot / 2, "attn_prep inv_freq")?
    } else {
        4
    };
    Ok((
        proj_bytes,
        q_out_bytes,
        kv_bytes,
        norm_bytes,
        inv_freq_bytes,
    ))
}

/// Dispatches `attn_prep_rope` onto `frame`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] on invalid geometry, range sizes, or limits, and
/// [`EngError::Backend`] for driver failures.
pub fn attn_prep_rope(
    context: &VulkanContext,
    frame: &VulkanFrame,
    call: AttnPrepCall<'_>,
) -> Result<(), EngError> {
    if call.m == 0 {
        return Ok(());
    }
    let (proj_bytes, q_out_bytes, kv_bytes, norm_bytes, inv_freq_bytes) =
        validate_attn_prep_geometry(&call)?;

    let mut flags = 0u32;
    if call.has_gate {
        flags |= PREP_FLAG_GATE;
    }
    let q_norm = call.q_norm.inspect(|_| flags |= PREP_FLAG_Q_NORM);
    let k_norm = call.k_norm.inspect(|_| flags |= PREP_FLAG_K_NORM);
    let inv_freq = call.inv_freq.inspect(|_| flags |= PREP_FLAG_INV_FREQ);
    let (pos_range, status_range, pos_need, status_need, imm_pos) = match call.position {
        PrepPosition::Device { pos, status } => (pos, status, 4u64, 4u64, 0i32),
        PrepPosition::Immediate(p0) => {
            validate_immediate_prep_pos(p0, call.m, call.rows, call.ring)?;
            flags |= PREP_FLAG_IMM_POS;
            (frame.dummy_range(), frame.dummy_range(), 4u64, 4u64, p0)
        }
    };

    let q_norm_range = q_norm.unwrap_or_else(|| frame.dummy_range());
    let k_norm_range = k_norm.unwrap_or_else(|| frame.dummy_range());
    let inv_freq_range = inv_freq.unwrap_or_else(|| frame.dummy_range());
    let q_norm_need = if q_norm.is_some() { norm_bytes } else { 4 };
    let k_norm_need = if k_norm.is_some() { norm_bytes } else { 4 };
    let inv_freq_need = if inv_freq.is_some() {
        inv_freq_bytes
    } else {
        4
    };

    check_bindings(
        context,
        &[
            ("proj", call.proj, proj_bytes),
            ("q_norm", q_norm_range, q_norm_need),
            ("k_norm", k_norm_range, k_norm_need),
            ("inv_freq", inv_freq_range, inv_freq_need),
            ("pos", pos_range, pos_need),
            ("k_cache", call.k_cache, kv_bytes),
            ("v_cache", call.v_cache, kv_bytes),
            ("q_out", call.q_out, q_out_bytes),
            ("status", status_range, status_need),
        ],
    )?;

    let total_heads = call
        .n_kv_head
        .checked_mul(2)
        .and_then(|v| v.checked_add(call.n_head))
        .ok_or_else(|| EngError::BadRequest("attn_prep head grid overflows".to_owned()))?;
    let grid_x = checked_u32(total_heads, "attn_prep head grid")?;
    let grid_y = checked_u32(call.m, "attn_prep token grid")?;
    let caps = context.capabilities();
    checked_grid_y(grid_x, caps.max_compute_workgroup_count[0], "attn_prep x")?;
    checked_grid_y(grid_y, caps.max_compute_workgroup_count[1], "attn_prep y")?;
    debug_assert_eq!(ATTN_PREP_ROPE.bindings, 9);

    let mut push = [0u8; 48];
    push[0..4].copy_from_slice(&checked_u32(call.m, "m")?.to_le_bytes());
    push[4..8].copy_from_slice(&checked_u32(call.n_head, "n_head")?.to_le_bytes());
    push[8..12].copy_from_slice(&checked_u32(call.n_kv_head, "n_kv_head")?.to_le_bytes());
    push[12..16].copy_from_slice(&checked_u32(call.head_dim, "head_dim")?.to_le_bytes());
    push[16..20].copy_from_slice(&checked_u32(call.n_rot, "n_rot")?.to_le_bytes());
    push[20..24].copy_from_slice(&checked_u32(call.ld, "ld")?.to_le_bytes());
    push[24..28].copy_from_slice(&checked_u32(call.rows, "rows")?.to_le_bytes());
    push[28..32].copy_from_slice(&checked_u32(call.ring, "ring")?.to_le_bytes());
    push[32..36].copy_from_slice(&flags.to_le_bytes());
    push[36..40].copy_from_slice(&call.eps.to_le_bytes());
    push[40..44].copy_from_slice(&call.rope_base.to_le_bytes());
    push[44..48].copy_from_slice(&imm_pos.to_le_bytes());
    frame.dispatch(
        context,
        PipelineId::AttnPrepRope,
        &[
            call.proj,
            q_norm_range,
            k_norm_range,
            inv_freq_range,
            pos_range,
            call.k_cache,
            call.v_cache,
            call.q_out,
            status_range,
        ],
        &push,
        [grid_x, grid_y, 1],
    )
}

/// Dispatches `attn_decode_gqa` onto `frame`.
///
/// # Errors
///
/// Returns [`EngError::BadRequest`] on invalid geometry, range sizes, or limits, and
/// [`EngError::Backend`] for driver failures.
pub fn attn_decode_gqa(
    context: &VulkanContext,
    frame: &VulkanFrame,
    call: AttnDecodeCall<'_>,
) -> Result<(), EngError> {
    if call.m == 0 {
        return Ok(());
    }
    if call.n_head == 0
        || call.n_kv_head == 0
        || !call.n_head.is_multiple_of(call.n_kv_head)
        || call.head_dim == 0
        || call.head_dim > MAX_ATTN_HEAD_DIM
        || !call.head_dim.is_multiple_of(2)
    {
        return Err(EngError::BadRequest(format!(
            "invalid attn_decode geometry: hq={} hkv={} hd={}",
            call.n_head, call.n_kv_head, call.head_dim
        )));
    }
    if !call.scale.is_finite() {
        return Err(EngError::BadRequest(format!(
            "attn_decode scale must be finite, got {}",
            call.scale
        )));
    }
    if call.has_gate && call.proj.is_none() {
        return Err(EngError::BadRequest(
            "attn_decode has_gate requires proj range".to_owned(),
        ));
    }
    let q_bytes = checked_f32_bytes(
        call.m
            .checked_mul(call.n_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .ok_or_else(|| EngError::BadRequest("attn_decode q size overflows".to_owned()))?,
        "attn_decode q/out",
    )?;
    let cache_slots = if call.ring > 0 {
        call.ring
    } else {
        call.cache_rows
    };
    if cache_slots == 0 {
        return Err(EngError::BadRequest(
            "attn_decode cache capacity must be above zero".to_owned(),
        ));
    }
    let kv_bytes = cache_slots
        .checked_mul(call.n_kv_head)
        .and_then(|v| v.checked_mul(call.head_dim))
        .and_then(|v| v.checked_mul(2))
        .map(|v| v as u64)
        .ok_or_else(|| EngError::BadRequest("attn_decode kv cache overflows".to_owned()))?;
    let mut flags = 0u32;
    if call.has_gate {
        flags |= DECODE_FLAG_GATE;
    }
    let (kv_len_range, imm_kv_len) = match call.kv_len {
        DecodeKvLen::Device(range) => (range, 0i32),
        DecodeKvLen::Immediate(len) => {
            validate_immediate_kv_len(len, call.m, call.cache_rows, call.ring)?;
            flags |= DECODE_FLAG_IMM_KV_LEN;
            (frame.dummy_range(), len)
        }
    };
    let proj_range = call.proj.unwrap_or_else(|| frame.dummy_range());
    let proj_need = if call.has_gate {
        let gate_width = call
            .n_head
            .checked_mul(2)
            .and_then(|v| v.checked_mul(call.head_dim))
            .ok_or_else(|| EngError::BadRequest("attn_decode gate width overflows".to_owned()))?;
        checked_stride_span(call.m, call.ld, 0, gate_width)?
    } else {
        4
    };
    let sinks_range = call.sinks.unwrap_or_else(|| frame.dummy_range());
    let sinks_need = if call.sinks.is_some() {
        flags |= DECODE_FLAG_SINKS;
        checked_f32_bytes(call.n_head, "attn_decode sinks")?
    } else {
        4
    };
    check_bindings(
        context,
        &[
            ("q", call.q, q_bytes),
            ("k_cache", call.k_cache, kv_bytes),
            ("v_cache", call.v_cache, kv_bytes),
            ("kv_len", kv_len_range, 4),
            ("proj", proj_range, proj_need),
            ("sinks", sinks_range, sinks_need),
            ("out", call.out, q_bytes),
        ],
    )?;
    let grid_x = checked_u32(call.n_head, "attn_decode heads")?;
    let m_u32 = checked_u32(call.m, "attn_decode tokens")?;
    let caps = context.capabilities();
    debug_assert_eq!(ATTN_DECODE_GQA.bindings, 7);
    debug_assert_eq!(ATTN_DECODE_GQA_W32.bindings, 7);
    debug_assert_eq!(ATTN_PREFILL_GQA_W32.bindings, 7);
    let mut push = [0u8; 48];
    push[0..4].copy_from_slice(&checked_u32(call.m, "m")?.to_le_bytes());
    push[4..8].copy_from_slice(&checked_u32(call.n_head, "n_head")?.to_le_bytes());
    push[8..12].copy_from_slice(&checked_u32(call.n_kv_head, "n_kv_head")?.to_le_bytes());
    push[12..16].copy_from_slice(&checked_u32(call.head_dim, "head_dim")?.to_le_bytes());
    push[16..20].copy_from_slice(&checked_u32(call.ld, "ld")?.to_le_bytes());
    push[20..24].copy_from_slice(&checked_u32(call.cache_rows, "cache_rows")?.to_le_bytes());
    push[24..28].copy_from_slice(&checked_u32(call.window, "window")?.to_le_bytes());
    push[28..32].copy_from_slice(&checked_u32(call.ring, "ring")?.to_le_bytes());
    push[32..36].copy_from_slice(&flags.to_le_bytes());
    push[36..40].copy_from_slice(&call.scale.to_le_bytes());
    push[40..44].copy_from_slice(&imm_kv_len.to_le_bytes());
    if try_dispatch_flash_decode(
        context,
        frame,
        &call,
        cache_slots,
        grid_x,
        kv_len_range,
        proj_range,
        sinks_range,
        &mut push,
    )? {
        return Ok(());
    }
    let (pipeline, grid_y) = if caps.subgroup_arithmetic && caps.subgroup_size_32_control {
        if call.m >= 8 {
            (PipelineId::AttnPrefillGqaWave32, m_u32.div_ceil(8))
        } else {
            (PipelineId::AttnDecodeGqaWave32, m_u32)
        }
    } else {
        (PipelineId::AttnDecodeGqa, m_u32)
    };
    checked_grid_y(grid_x, caps.max_compute_workgroup_count[0], "attn_decode x")?;
    checked_grid_y(grid_y, caps.max_compute_workgroup_count[1], "attn_decode y")?;
    frame.dispatch(
        context,
        pipeline,
        &[
            call.q,
            call.k_cache,
            call.v_cache,
            kv_len_range,
            proj_range,
            sinks_range,
            call.out,
        ],
        &push[..44],
        [grid_x, grid_y, 1],
    )
}

#[allow(clippy::too_many_arguments)]
fn try_dispatch_flash_decode(
    context: &VulkanContext,
    frame: &VulkanFrame,
    call: &AttnDecodeCall<'_>,
    cache_slots: usize,
    grid_x: u32,
    kv_len_range: VulkanRange<'_>,
    proj_range: VulkanRange<'_>,
    sinks_range: VulkanRange<'_>,
    push: &mut [u8; 48],
) -> Result<bool, EngError> {
    let caps = context.capabilities();
    if call.m != 1 || !caps.subgroup_arithmetic || !caps.subgroup_size_32_control {
        return Ok(false);
    }
    let Some(partials) = frame.flash_decode_range() else {
        return Ok(false);
    };
    let qualifies = match call.kv_len {
        DecodeKvLen::Immediate(len) => len >= 256,
        DecodeKvLen::Device(_) => cache_slots >= 256,
    };
    if !qualifies {
        return Ok(false);
    }
    let per_split_bytes = call
        .n_head
        .checked_mul(
            call.head_dim.checked_add(2).ok_or_else(|| {
                EngError::BadRequest("flash decode head_dim overflows".to_owned())
            })?,
        )
        .and_then(|v| v.checked_mul(4))
        .map(|v| v as u64)
        .ok_or_else(|| EngError::BadRequest("flash decode partials size overflows".to_owned()))?;
    let max_y = caps.max_compute_workgroup_count[1];
    let Some(n_splits) = [32u32, 16, 8].into_iter().find(|&s| {
        s <= max_y
            && per_split_bytes
                .checked_mul(u64::from(s))
                .is_some_and(|bytes| bytes <= partials.bytes() as u64)
    }) else {
        return Ok(false);
    };
    let need = per_split_bytes.saturating_mul(u64::from(n_splits));
    check_bindings(context, &[("partials", partials, need)])?;
    checked_grid_y(grid_x, caps.max_compute_workgroup_count[0], "attn_decode x")?;
    checked_grid_y(n_splits, max_y, "attn_decode n_splits")?;
    debug_assert_eq!(ATTN_DECODE_GQA_SPLIT_W32.bindings, 6);
    debug_assert_eq!(ATTN_DECODE_GQA_MERGE_W32.bindings, 4);
    push[44..48].copy_from_slice(&n_splits.to_le_bytes());
    frame.dispatch(
        context,
        PipelineId::AttnDecodeGqaSplitWave32,
        &[
            call.q,
            call.k_cache,
            call.v_cache,
            kv_len_range,
            sinks_range,
            partials,
        ],
        push,
        [grid_x, n_splits, 1],
    )?;
    frame.dispatch(
        context,
        PipelineId::AttnDecodeGqaMergeWave32,
        &[partials, kv_len_range, proj_range, call.out],
        push,
        [grid_x, 1, 1],
    )?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immediate_prep_pos_mirrors_shader_bounds() {
        validate_immediate_prep_pos(0, 4, 4, 0).expect("exact fit");
        validate_immediate_prep_pos(4, 2, 1, 2).expect("ring ignores rows");
        assert!(matches!(
            validate_immediate_prep_pos(-1, 1, 8, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            validate_immediate_prep_pos(5, 4, 8, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            validate_immediate_prep_pos(MAX_IMMEDIATE_POS as i32, 1, 0, 4),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn immediate_kv_len_mirrors_shader_bounds() {
        validate_immediate_kv_len(1, 4, 4, 0).expect("exact fit");
        validate_immediate_kv_len(8, 2, 1, 4).expect("ring ignores cache_rows");
        assert!(matches!(
            validate_immediate_kv_len(0, 1, 8, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            validate_immediate_kv_len(6, 4, 8, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            validate_immediate_kv_len(MAX_IMMEDIATE_POS as i32, 1, 0, 4),
            Err(EngError::BadRequest(_))
        ));
    }
}
