//! Safe CUDA wrappers for Phase C genuine packed KV append and disjoint-register key-parallel
//! peak split-KV decode attention (`native/resident/kv_packed_attn.cu`).
//!
//! Derives every physical plane byte extent directly from authoritative
//! [`crate::family::kv_format::KvFormat`] and [`crate::family::kv_format::KvPlanePair`] rather
//! than hardcoding fixed `Int8G32` strides.
#![allow(
    dead_code,
    reason = "Phase C P1/P2 packed KV kernels verified by device parity, storage, and timing gates before serving promotion"
)]

use std::ffi::c_int;

use crate::EngError;
use crate::family::kv_format::{KvFormat, KvPlanePair, KvRowShape};
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::kv_packed_attn::{
    AttnPackedDecodeRaw, KV_PACKED_INT4_ASYM_G32, KV_PACKED_INT4_SYM_G32, KV_PACKED_INT4_SYM_G64,
    KV_PACKED_INT5_SYM_G32, KV_PACKED_INT6_SYM_G32, KV_PACKED_INT8_SYM_G32, KvPackedPackRaw,
    KvPackedSlotRowSpec, PACKED_HADAMARD_SKIP_SEED, PACKED_SLOT_ROW_BYTES,
    attn_packed_decode_launch, attn_packed_prefill_launch, encode_packed_slot_rows,
    kv_packed_pack_launch,
};
use crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES;

pub(crate) const HADAMARD_SKIP_SEED: u64 = PACKED_HADAMARD_SKIP_SEED;

const MAX_HEADS: usize = 256;
const MAX_KV_HEADS: usize = 64;
const MAX_ROWS: usize = 65_535;
const MAX_CELLS: usize = (1 << 30) - 1;
const MAX_SPLITS: usize = 128;

/// Backend ABI projection of supported packed KV plane modes, derived strictly from authoritative
/// [`KvFormat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum KvPackedPlaneMode {
    Int4SymG32,
    Int4SymG64,
    Int4AsymG32,
    Int6SymG32,
    Int5SymG32,
    Int8SymG32,
}

impl KvPackedPlaneMode {
    /// Projects an authoritative [`KvFormat`] onto the CUDA packed plane ABI, failing closed on
    /// unsupported representations.
    pub(crate) fn from_kv_format(fmt: KvFormat) -> Result<Self, EngError> {
        match fmt {
            KvFormat::Int4 {
                group: 32,
                scale_bytes: 2,
            } => Ok(Self::Int4SymG32),
            KvFormat::Int4 {
                group: 64,
                scale_bytes: 2,
            } => Ok(Self::Int4SymG64),
            KvFormat::Int4Asym {
                group: 32,
                param_bytes: 2,
            } => Ok(Self::Int4AsymG32),
            KvFormat::Int6 {
                group: 32,
                scale_bytes: 2,
            } => Ok(Self::Int6SymG32),
            KvFormat::Int5 {
                group: 32,
                scale_bytes: 2,
            } => Ok(Self::Int5SymG32),
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            } => Ok(Self::Int8SymG32),
            other => Err(EngError::BadRequest(format!(
                "kv_packed_attn: unsupported KvFormat {other:?}"
            ))),
        }
    }

    pub(crate) const fn kv_format(self) -> KvFormat {
        match self {
            Self::Int4SymG32 => KvFormat::INT4_G32,
            Self::Int4SymG64 => KvFormat::INT4_G64,
            Self::Int4AsymG32 => KvFormat::INT4_ASYM_G32,
            Self::Int6SymG32 => KvFormat::INT6_G32,
            Self::Int5SymG32 => KvFormat::INT5_G32,
            Self::Int8SymG32 => KvFormat::INT8_G32,
        }
    }

    pub(crate) const fn abi_code(self) -> c_int {
        match self {
            Self::Int4SymG32 => KV_PACKED_INT4_SYM_G32,
            Self::Int4SymG64 => KV_PACKED_INT4_SYM_G64,
            Self::Int4AsymG32 => KV_PACKED_INT4_ASYM_G32,
            Self::Int6SymG32 => KV_PACKED_INT6_SYM_G32,
            Self::Int5SymG32 => KV_PACKED_INT5_SYM_G32,
            Self::Int8SymG32 => KV_PACKED_INT8_SYM_G32,
        }
    }

    /// Returns `(lo_bytes, hi_bytes, scale_bytes)` for `[n_kv_head][cells][head_dim]`, derived
    /// directly from authoritative [`KvFormat`] byte arithmetic.
    pub(crate) fn plane_buffer_bytes(
        self,
        n_kv_head: usize,
        cells: usize,
        head_dim: usize,
    ) -> Result<(usize, usize, usize), EngError> {
        let row = KvRowShape {
            heads_kv: n_kv_head as u64,
            head_dim: head_dim as u64,
        };
        let fmt = self.kv_format();
        let (lo_row, hi_row) = fmt.split_plane_bytes(row)?;
        let sc_row = fmt.scale_bytes(row)?;
        let mul = |r: u64| -> Result<usize, EngError> {
            let r_us = usize::try_from(r)
                .map_err(|_| EngError::MemoryPlan("kv_packed_attn: row bytes overflow".into()))?;
            r_us.checked_mul(cells)
                .ok_or_else(|| EngError::MemoryPlan("kv_packed_attn: plane bytes overflow".into()))
        };
        Ok((mul(lo_row)?, mul(hi_row)?, mul(sc_row)?))
    }
}

/// Pure byte size of the split-KV partial scratch buffer for `m` rows
/// (`f32 [m][n_kv_head][splits][G][2 + D]`).
pub(crate) fn attn_packed_part_bytes_for(
    m: usize,
    n_head: usize,
    splits: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    m.checked_mul(n_head)
        .and_then(|v| v.checked_mul(splits))
        .and_then(|v| v.checked_mul(2 + head_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::MemoryPlan("attn_packed_part_bytes overflow".into()))
}

/// Pure byte size of the 1-row split-KV partial scratch buffer (`f32 [n_kv_head][splits][G][2 + D]`).
pub(crate) fn attn_packed_part_bytes(
    n_head: usize,
    splits: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    attn_packed_part_bytes_for(1, n_head, splits, head_dim)
}

/// Pure byte size of the FA2 WMMA split-KV prefill partial scratch buffer:
/// `q_blks * n_kv_head * splits * 128 * (2 + head_dim) * 4`, where `q_blks = ceil(m / (128 / G))`.
pub(crate) fn attn_packed_prefill_part_bytes(
    m: usize,
    n_head: usize,
    n_kv_head: usize,
    splits: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    if n_kv_head == 0 || !n_head.is_multiple_of(n_kv_head) {
        return Err(rule(
            "attn_packed_prefill_part_bytes",
            "invalid n_head/n_kv_head",
        ));
    }
    let g = n_head / n_kv_head;
    if g == 0 || !128usize.is_multiple_of(g) {
        return Err(rule("attn_packed_prefill_part_bytes", "unsupported G"));
    }
    let q_toks = 128 / g;
    let q_blks = m.div_ceil(q_toks);
    q_blks
        .checked_mul(n_kv_head)
        .and_then(|v| v.checked_mul(splits))
        .and_then(|v| v.checked_mul(128))
        .and_then(|v| v.checked_mul(2 + head_dim))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::MemoryPlan("attn_packed_prefill_part_bytes overflow".into()))
}

/// Chooses the FA2 WMMA prefill split count that fills available SMs while staying within
/// `part_bytes` (returns `1` when `kv_len` is small or `part_bytes` cannot hold >= 2 splits).
pub(crate) fn attn_packed_prefill_splits_for(
    part_bytes: usize,
    m: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    kv_len: usize,
    sm_count: usize,
) -> usize {
    if kv_len < 512 || part_bytes == 0 || n_kv_head == 0 || !n_head.is_multiple_of(n_kv_head) {
        return 1;
    }
    let g = n_head / n_kv_head;
    if g == 0 || !128usize.is_multiple_of(g) {
        return 1;
    }
    let q_toks = 128 / g;
    let q_blks = m.div_ceil(q_toks);
    let base_blocks = q_blks.saturating_mul(n_kv_head).max(1);
    let target_blocks = sm_count.max(1).saturating_mul(2);
    let want_sm = target_blocks.div_ceil(base_blocks).max(1);
    let max_by_keys = (kv_len / 256).max(1);
    let one_split =
        attn_packed_prefill_part_bytes(m, n_head, n_kv_head, 1, head_dim).unwrap_or(usize::MAX);
    let max_by_part = part_bytes.checked_div(one_split).unwrap_or(0);
    if max_by_part < 2 {
        return 1;
    }
    want_sm.min(max_by_keys).min(max_by_part).clamp(1, 64)
}

/// Pure byte size of a pooled packed KV slot table holding `n` concurrent sequence rows.
pub(crate) const fn kv_packed_slot_table_bytes(n: usize) -> usize {
    n * PACKED_SLOT_ROW_BYTES
}

/// Pure byte size of one FP16 sink sidecar plane (`fp16 [n_kv_head][sink_tokens][head_dim]`).
pub(crate) fn sink_sidecar_plane_bytes(
    n_kv_head: usize,
    sink_tokens: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    n_kv_head
        .checked_mul(sink_tokens)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| EngError::MemoryPlan("sink_sidecar_plane_bytes overflow".into()))
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("{tag}: {detail}"))
}

fn to_int(tag: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule(tag, &format!("{value} exceeds i32::MAX")))
}

fn check_geometry(
    tag: &str,
    head_dim: usize,
    n_head: Option<usize>,
    n_kv_head: usize,
) -> Result<(), EngError> {
    if head_dim != 128 && head_dim != 256 {
        return Err(rule(
            tag,
            &format!("head_dim {head_dim} not in {{128, 256}}"),
        ));
    }
    if !(1..=MAX_KV_HEADS).contains(&n_kv_head) {
        return Err(rule(tag, &format!("n_kv_head {n_kv_head} out of range")));
    }
    if let Some(nh) = n_head {
        if !(1..=MAX_HEADS).contains(&nh) || !nh.is_multiple_of(n_kv_head) {
            return Err(rule(
                tag,
                &format!("invalid n_head={nh} for n_kv_head={n_kv_head}"),
            ));
        }
        let g = nh / n_kv_head;
        let ok = matches!((head_dim, g), (256, 8) | (256, 4) | (128, 8) | (128, 16));
        if !ok {
            return Err(rule(
                tag,
                &format!("unsupported (head_dim={head_dim}, G={g}) peak geometry"),
            ));
        }
    }
    Ok(())
}

/// Borrowed device ranges for one packed K or V plane (`lo` + optional split-plane `hi` + `scales`).
pub(crate) struct KvPackedPlane<'b> {
    pub(crate) mode: KvPackedPlaneMode,
    pub(crate) lo: DeviceRange<'b>,
    pub(crate) hi: Option<DeviceRange<'b>>,
    pub(crate) scales: DeviceRange<'b>,
}

/// Append/pack call for `[rows][n_kv_head][head_dim]` F32 K/V inputs into genuine packed planes.
pub(crate) struct KvPackedPackCall<'b> {
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) k_plane: KvPackedPlane<'b>,
    pub(crate) v_plane: KvPackedPlane<'b>,
    pub(crate) k_sink: Option<DeviceRange<'b>>,
    pub(crate) v_sink: Option<DeviceRange<'b>>,
    /// Optional device `i32` position word (CUDA graph safe; overrides `pos0` when `Some`).
    pub(crate) pos_ptr: Option<DeviceRange<'b>>,
    /// Optional device `i32` status word written `1` on out-of-range device position.
    pub(crate) status_ptr: Option<DeviceRange<'b>>,
    pub(crate) sign_seed: u64,
    pub(crate) pos0: usize,
    pub(crate) rows: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cells: usize,
    pub(crate) sink_tokens: usize,
}

/// Split-KV peak decode attention call over genuine packed K/V planes.
pub(crate) struct AttnPackedDecodeCall<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) k_plane: KvPackedPlane<'b>,
    pub(crate) v_plane: KvPackedPlane<'b>,
    pub(crate) k_sink: Option<DeviceRange<'b>>,
    pub(crate) v_sink: Option<DeviceRange<'b>>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    /// Optional device `i32` key count word for token 0 (token `t` attends to `kv_len + t`).
    pub(crate) kv_len_ptr: Option<DeviceRange<'b>>,
    /// Optional `[m][ld]` strided Q|gate projection for fused Qwen/LoopStep SiLU output gate.
    pub(crate) proj: Option<DeviceRange<'b>>,
    /// Optional per-query-head learned attention-sink logits (`f32 [n_head]`, raw unscaled, zero
    /// value), folded exactly once into softmax normalization across split reductions. Strictly
    /// distinct from `sink_tokens` (`k_sink`/`v_sink` FP16 leading-token sidecars).
    pub(crate) learned_sinks: Option<DeviceRange<'b>>,
    pub(crate) sign_seed: u64,
    pub(crate) scale: f32,
    pub(crate) m: usize,
    pub(crate) ld: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cells: usize,
    pub(crate) kv_len: usize,
    pub(crate) splits: usize,
    pub(crate) sink_tokens: usize,
    pub(crate) apply_inverse_out: bool,
}

/// WMMA Tensor Core FA2 tiled causal chunk prefill call directly over genuine packed K/V planes.
pub(crate) struct AttnPackedPrefillCall<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) k_plane: KvPackedPlane<'b>,
    pub(crate) v_plane: KvPackedPlane<'b>,
    pub(crate) k_sink: Option<DeviceRange<'b>>,
    pub(crate) v_sink: Option<DeviceRange<'b>>,
    /// Optional split-KV partial scratch (`attn_packed_prefill_part_bytes`) when `splits > 1`.
    pub(crate) part: Option<DeviceRange<'b>>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    /// Optional per-query-head learned attention-sink logits (`f32 [n_head]`, raw unscaled, zero
    /// value), folded exactly once into softmax normalization across split reductions. Strictly
    /// distinct from `sink_tokens` (`k_sink`/`v_sink` FP16 leading-token sidecars).
    pub(crate) learned_sinks: Option<DeviceRange<'b>>,
    pub(crate) sign_seed: u64,
    pub(crate) scale: f32,
    pub(crate) m: usize,
    pub(crate) ld: usize,
    pub(crate) p0: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cells: usize,
    pub(crate) kv_len: usize,
    pub(crate) splits: usize,
    pub(crate) sink_tokens: usize,
    pub(crate) apply_inverse_out: bool,
    /// `true` when caller already applied forward Hadamard `H_d(D q)` to `q`.
    pub(crate) q_rotated: bool,
}

/// One sequence slot inside a batched pooled decode window (`slot_table`).
pub(crate) struct KvPackedSlotEntry<'b> {
    pub(crate) k_plane: KvPackedPlane<'b>,
    pub(crate) v_plane: KvPackedPlane<'b>,
    pub(crate) k_sink: Option<DeviceRange<'b>>,
    pub(crate) v_sink: Option<DeviceRange<'b>>,
    pub(crate) params: DeviceRange<'b>,
    pub(crate) cells: usize,
}

/// Batched pooled multi-sequence packed KV append (`slot_table`).
pub(crate) struct KvPackedPackSlotsCall<'b> {
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) slot_table: DeviceRange<'b>,
    pub(crate) k_mode: KvPackedPlaneMode,
    pub(crate) v_mode: KvPackedPlaneMode,
    pub(crate) sign_seed: u64,
    pub(crate) rows: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) sink_tokens: usize,
}

/// Batched pooled multi-sequence split-KV peak decode (`slot_table`).
pub(crate) struct AttnPackedDecodeSlotsCall<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) slot_table: DeviceRange<'b>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    /// Optional per-query-head learned attention-sink logits (`f32 [n_head]`, raw unscaled, zero
    /// value), folded exactly once into softmax normalization across split reductions. Strictly
    /// distinct from `sink_tokens` (`k_sink`/`v_sink` FP16 leading-token sidecars).
    pub(crate) learned_sinks: Option<DeviceRange<'b>>,
    pub(crate) k_mode: KvPackedPlaneMode,
    pub(crate) v_mode: KvPackedPlaneMode,
    pub(crate) sign_seed: u64,
    pub(crate) scale: f32,
    pub(crate) m: usize,
    pub(crate) ld: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) splits: usize,
    pub(crate) sink_tokens: usize,
    pub(crate) apply_inverse_out: bool,
}

fn plane_lo_align(mode: KvPackedPlaneMode, head_dim: usize) -> usize {
    if mode == KvPackedPlaneMode::Int8SymG32 && head_dim == 256 {
        8
    } else {
        4
    }
}

fn sink_ptr_align(head_dim: usize) -> usize {
    if head_dim == 256 { 16 } else { 8 }
}

fn check_plane(
    tag: &str,
    prefix: &str,
    plane: &KvPackedPlane<'_>,
    n_kv_head: usize,
    cells: usize,
    head_dim: usize,
) -> Result<(usize, usize, usize), EngError> {
    let (lo_need, hi_need, sc_need) = plane.mode.plane_buffer_bytes(n_kv_head, cells, head_dim)?;
    require_fit(
        prefix,
        &plane.lo,
        lo_need,
        plane_lo_align(plane.mode, head_dim),
    )?;
    require_fit(prefix, &plane.scales, sc_need, 4)?;
    if hi_need > 0 {
        let hi = plane
            .hi
            .as_ref()
            .ok_or_else(|| rule(tag, "split-plane mode requires hi buffer"))?;
        require_fit(prefix, hi, hi_need, 4)?;
    }
    Ok((lo_need, hi_need, sc_need))
}

fn check_disjoint(written: &[Claim<'_>], read: &[Claim<'_>]) -> Result<(), EngError> {
    for (i, w) in written.iter().enumerate() {
        for other in written[i + 1..].iter().chain(read.iter()) {
            require_apart(w, other)?;
        }
    }
    Ok(())
}

impl CudaContext {
    /// Packs `[rows][n_kv_head][head_dim]` F32 K/V inputs into genuine packed physical planes.
    pub(crate) fn kv_packed_pack(
        &self,
        stream: &DeviceStream,
        call: KvPackedPackCall<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "kv_packed_pack";
        self.ensure_usable()?;
        check_geometry(TAG, call.head_dim, None, call.n_kv_head)?;
        if !(1..=MAX_ROWS).contains(&call.rows) || !(1..=MAX_CELLS).contains(&call.cells) {
            return Err(rule(TAG, "rows or cells out of range"));
        }
        if call.pos_ptr.is_none()
            && call
                .pos0
                .checked_add(call.rows)
                .is_none_or(|e| e > call.cells)
        {
            return Err(rule(TAG, "pos0 + rows exceeds cells"));
        }
        let in_bytes = call
            .rows
            .checked_mul(call.n_kv_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::MemoryPlan("kv_packed_pack input bytes overflow".into()))?;
        require_fit("k", &call.k, in_bytes, 4)?;
        require_fit("v", &call.v, in_bytes, 4)?;
        let (k_lo_b, k_hi_b, k_sc_b) = check_plane(
            TAG,
            "k_plane",
            &call.k_plane,
            call.n_kv_head,
            call.cells,
            call.head_dim,
        )?;
        let (v_lo_b, v_hi_b, v_sc_b) = check_plane(
            TAG,
            "v_plane",
            &call.v_plane,
            call.n_kv_head,
            call.cells,
            call.head_dim,
        )?;

        let mut written = vec![
            Claim::of("k_lo", &call.k_plane.lo, k_lo_b),
            Claim::of("k_scales", &call.k_plane.scales, k_sc_b),
            Claim::of("v_lo", &call.v_plane.lo, v_lo_b),
            Claim::of("v_scales", &call.v_plane.scales, v_sc_b),
        ];
        if let Some(ref hi) = call.k_plane.hi {
            written.push(Claim::of("k_hi", hi, k_hi_b));
        }
        if let Some(ref hi) = call.v_plane.hi {
            written.push(Claim::of("v_hi", hi, v_hi_b));
        }
        if call.sink_tokens > 0 {
            let sbytes = sink_sidecar_plane_bytes(call.n_kv_head, call.sink_tokens, call.head_dim)?;
            let ks = call
                .k_sink
                .as_ref()
                .ok_or_else(|| rule(TAG, "sink_tokens > 0 requires k_sink"))?;
            let vs = call
                .v_sink
                .as_ref()
                .ok_or_else(|| rule(TAG, "sink_tokens > 0 requires v_sink"))?;
            let sink_al = sink_ptr_align(call.head_dim);
            require_fit("k_sink", ks, sbytes, sink_al)?;
            require_fit("v_sink", vs, sbytes, sink_al)?;
            written.push(Claim::of("k_sink", ks, sbytes));
            written.push(Claim::of("v_sink", vs, sbytes));
        }
        let mut read = vec![
            Claim::of("k", &call.k, in_bytes),
            Claim::of("v", &call.v, in_bytes),
        ];
        if let Some(ref pos) = call.pos_ptr {
            require_fit("pos_ptr", pos, 4, 4)?;
            read.push(Claim::of("pos_ptr", pos, 4));
        }
        if let Some(ref st) = call.status_ptr {
            require_fit("status_ptr", st, 4, 4)?;
            written.push(Claim::of("status_ptr", st, 4));
        }
        check_disjoint(&written, &read)?;

        let raw = KvPackedPackRaw {
            k: self.raw_range(&call.k)?,
            v: self.raw_range(&call.v)?,
            k_lo: Some(self.raw_range(&call.k_plane.lo)?),
            k_hi: call
                .k_plane
                .hi
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            k_scales: Some(self.raw_range(&call.k_plane.scales)?),
            v_lo: Some(self.raw_range(&call.v_plane.lo)?),
            v_hi: call
                .v_plane
                .hi
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            v_scales: Some(self.raw_range(&call.v_plane.scales)?),
            k_sink: call
                .k_sink
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            v_sink: call
                .v_sink
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            pos_ptr: call
                .pos_ptr
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            status_ptr: call
                .status_ptr
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            slot_table: None,
            sign_seed: call.sign_seed,
            k_mode: call.k_plane.mode.abi_code(),
            v_mode: call.v_plane.mode.abi_code(),
            pos0: to_int(TAG, call.pos0)?,
            rows: to_int(TAG, call.rows)?,
            n_kv_head: to_int(TAG, call.n_kv_head)?,
            head_dim: to_int(TAG, call.head_dim)?,
            cells: to_int(TAG, call.cells)?,
            sink_tokens: to_int(TAG, call.sink_tokens)?,
        };
        self.launch_on(stream, move |raw_stream| {
            kv_packed_pack_launch(raw_stream, raw)
        })
    }

    /// Runs disjoint-register key-parallel peak split-KV decode attention over genuine packed K/V.
    pub(crate) fn attn_packed_decode(
        &self,
        stream: &DeviceStream,
        call: AttnPackedDecodeCall<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "attn_packed_decode";
        self.ensure_usable()?;
        check_geometry(TAG, call.head_dim, Some(call.n_head), call.n_kv_head)?;
        if !call.scale.is_finite() || call.scale <= 0.0 {
            return Err(rule(TAG, "scale must be positive and finite"));
        }
        if !(1..=16).contains(&call.m)
            || !(1..=MAX_CELLS).contains(&call.cells)
            || !(1..=MAX_SPLITS).contains(&call.splits)
        {
            return Err(rule(TAG, "m, cells, or splits out of range"));
        }
        if call.kv_len_ptr.is_none()
            && (call.kv_len == 0
                || call
                    .kv_len
                    .checked_add(call.m - 1)
                    .is_none_or(|e| e > call.cells))
        {
            return Err(rule(TAG, "kv_len out of range"));
        }
        let qo_bytes = call
            .m
            .checked_mul(call.n_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::MemoryPlan("attn_packed_decode qo bytes overflow".into()))?;
        let part_bytes =
            attn_packed_part_bytes_for(call.m, call.n_head, call.splits, call.head_dim)?;
        require_fit("q", &call.q, qo_bytes, 16)?;
        require_fit("part", &call.part, part_bytes, 8)?;
        require_fit("out", &call.out, qo_bytes, 4)?;
        let (k_lo_b, k_hi_b, k_sc_b) = check_plane(
            TAG,
            "k_plane",
            &call.k_plane,
            call.n_kv_head,
            call.cells,
            call.head_dim,
        )?;
        let (v_lo_b, v_hi_b, v_sc_b) = check_plane(
            TAG,
            "v_plane",
            &call.v_plane,
            call.n_kv_head,
            call.cells,
            call.head_dim,
        )?;

        let written = [
            Claim::of("part", &call.part, part_bytes),
            Claim::of("out", &call.out, qo_bytes),
        ];
        let mut read = vec![
            Claim::of("q", &call.q, qo_bytes),
            Claim::of("k_lo", &call.k_plane.lo, k_lo_b),
            Claim::of("k_scales", &call.k_plane.scales, k_sc_b),
            Claim::of("v_lo", &call.v_plane.lo, v_lo_b),
            Claim::of("v_scales", &call.v_plane.scales, v_sc_b),
        ];
        if let Some(ref hi) = call.k_plane.hi {
            read.push(Claim::of("k_hi", hi, k_hi_b));
        }
        if let Some(ref hi) = call.v_plane.hi {
            read.push(Claim::of("v_hi", hi, v_hi_b));
        }
        if let Some(ref kvl) = call.kv_len_ptr {
            require_fit("kv_len_ptr", kvl, 4, 4)?;
            read.push(Claim::of("kv_len_ptr", kvl, 4));
        }
        if let Some(ref proj) = call.proj {
            let min_ld = 2 * call.n_head * call.head_dim;
            if call.ld < min_ld {
                return Err(rule(TAG, "proj ld smaller than 2 * n_head * head_dim"));
            }
            let proj_bytes = call
                .m
                .checked_mul(call.ld)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| EngError::MemoryPlan("attn_packed_decode proj overflow".into()))?;
            require_fit("proj", proj, proj_bytes, 4)?;
            read.push(Claim::of("proj", proj, proj_bytes));
        }
        if let Some(ref ls) = call.learned_sinks {
            let ls_bytes = call.n_head.checked_mul(4).ok_or_else(|| {
                EngError::MemoryPlan("attn_packed_decode learned_sinks overflow".into())
            })?;
            require_fit("learned_sinks", ls, ls_bytes, 4)?;
            read.push(Claim::of("learned_sinks", ls, ls_bytes));
        }
        if call.sink_tokens > 0 {
            let sbytes = sink_sidecar_plane_bytes(call.n_kv_head, call.sink_tokens, call.head_dim)?;
            let ks = call
                .k_sink
                .as_ref()
                .ok_or_else(|| rule(TAG, "sink_tokens > 0 requires k_sink"))?;
            let vs = call
                .v_sink
                .as_ref()
                .ok_or_else(|| rule(TAG, "sink_tokens > 0 requires v_sink"))?;
            let sink_al = sink_ptr_align(call.head_dim);
            require_fit("k_sink", ks, sbytes, sink_al)?;
            require_fit("v_sink", vs, sbytes, sink_al)?;
            read.push(Claim::of("k_sink", ks, sbytes));
            read.push(Claim::of("v_sink", vs, sbytes));
        }
        check_disjoint(&written, &read)?;

        let raw = AttnPackedDecodeRaw {
            q: self.raw_range(&call.q)?,
            k_lo: Some(self.raw_range(&call.k_plane.lo)?),
            k_hi: call
                .k_plane
                .hi
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            k_scales: Some(self.raw_range(&call.k_plane.scales)?),
            v_lo: Some(self.raw_range(&call.v_plane.lo)?),
            v_hi: call
                .v_plane
                .hi
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            v_scales: Some(self.raw_range(&call.v_plane.scales)?),
            k_sink: call
                .k_sink
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            v_sink: call
                .v_sink
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            part: Some(self.raw_range(&call.part)?),
            out: self.raw_range(&call.out)?,
            kv_len_ptr: call
                .kv_len_ptr
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            proj: call.proj.as_ref().map(|r| self.raw_range(r)).transpose()?,
            slot_table: None,
            learned_sinks: call
                .learned_sinks
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            sign_seed: call.sign_seed,
            scale: call.scale,
            k_mode: call.k_plane.mode.abi_code(),
            v_mode: call.v_plane.mode.abi_code(),
            n_head: to_int(TAG, call.n_head)?,
            n_kv_head: to_int(TAG, call.n_kv_head)?,
            head_dim: to_int(TAG, call.head_dim)?,
            cells: to_int(TAG, call.cells)?,
            kv_len: to_int(TAG, call.kv_len)?,
            splits: to_int(TAG, call.splits)?,
            sink_tokens: to_int(TAG, call.sink_tokens)?,
            apply_inverse_out: call.apply_inverse_out,
            m: to_int(TAG, call.m)?,
            ld: to_int(TAG, call.ld)?,
            p0: 0,
            q_rotated: false,
        };
        self.launch_on(stream, move |raw_stream| {
            attn_packed_decode_launch(raw_stream, raw)
        })
    }

    /// Runs tiled causal chunk prefill (`BQ=16, BK=16`) directly over genuine packed K/V planes.
    pub(crate) fn attn_packed_prefill(
        &self,
        stream: &DeviceStream,
        call: AttnPackedPrefillCall<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "attn_packed_prefill";
        self.ensure_usable()?;
        check_geometry(TAG, call.head_dim, Some(call.n_head), call.n_kv_head)?;
        if !call.scale.is_finite() || call.scale <= 0.0 {
            return Err(rule(TAG, "scale must be positive and finite"));
        }
        if !(1..=MAX_ROWS).contains(&call.m)
            || !(1..=MAX_CELLS).contains(&call.cells)
            || !(1..=call.cells).contains(&call.kv_len)
            || call.p0.checked_add(call.m).is_none_or(|e| e > call.kv_len)
        {
            return Err(rule(TAG, "m, p0, cells, or kv_len out of range"));
        }
        let qo_bytes = call
            .m
            .checked_mul(call.n_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::MemoryPlan("attn_packed_prefill qo bytes overflow".into()))?;
        require_fit("q", &call.q, qo_bytes, 16)?;
        require_fit("out", &call.out, qo_bytes, 4)?;
        let (k_lo_b, k_hi_b, k_sc_b) = check_plane(
            TAG,
            "k_plane",
            &call.k_plane,
            call.n_kv_head,
            call.cells,
            call.head_dim,
        )?;
        let (v_lo_b, v_hi_b, v_sc_b) = check_plane(
            TAG,
            "v_plane",
            &call.v_plane,
            call.n_kv_head,
            call.cells,
            call.head_dim,
        )?;

        let splits = call.splits.max(1);
        if splits > MAX_SPLITS {
            return Err(rule(TAG, "splits out of range"));
        }
        let mut written = vec![Claim::of("out", &call.out, qo_bytes)];
        if splits > 1 {
            let pbytes = attn_packed_prefill_part_bytes(
                call.m,
                call.n_head,
                call.n_kv_head,
                splits,
                call.head_dim,
            )?;
            let part = call
                .part
                .as_ref()
                .ok_or_else(|| rule(TAG, "splits > 1 requires part buffer"))?;
            require_fit("part", part, pbytes, 8)?;
            written.push(Claim::of("part", part, pbytes));
        }
        let mut read = vec![
            Claim::of("q", &call.q, qo_bytes),
            Claim::of("k_lo", &call.k_plane.lo, k_lo_b),
            Claim::of("k_scales", &call.k_plane.scales, k_sc_b),
            Claim::of("v_lo", &call.v_plane.lo, v_lo_b),
            Claim::of("v_scales", &call.v_plane.scales, v_sc_b),
        ];
        if let Some(ref hi) = call.k_plane.hi {
            read.push(Claim::of("k_hi", hi, k_hi_b));
        }
        if let Some(ref hi) = call.v_plane.hi {
            read.push(Claim::of("v_hi", hi, v_hi_b));
        }
        if let Some(ref proj) = call.proj {
            let min_ld = 2 * call.n_head * call.head_dim;
            if call.ld < min_ld {
                return Err(rule(TAG, "proj ld smaller than 2 * n_head * head_dim"));
            }
            let proj_bytes = call
                .m
                .checked_mul(call.ld)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| EngError::MemoryPlan("attn_packed_prefill proj overflow".into()))?;
            require_fit("proj", proj, proj_bytes, 4)?;
            read.push(Claim::of("proj", proj, proj_bytes));
        }
        if let Some(ref ls) = call.learned_sinks {
            let ls_bytes = call.n_head.checked_mul(4).ok_or_else(|| {
                EngError::MemoryPlan("attn_packed_prefill learned_sinks overflow".into())
            })?;
            require_fit("learned_sinks", ls, ls_bytes, 4)?;
            read.push(Claim::of("learned_sinks", ls, ls_bytes));
        }
        if call.sink_tokens > 0 {
            let sbytes = sink_sidecar_plane_bytes(call.n_kv_head, call.sink_tokens, call.head_dim)?;
            let ks = call
                .k_sink
                .as_ref()
                .ok_or_else(|| rule(TAG, "sink_tokens > 0 requires k_sink"))?;
            let vs = call
                .v_sink
                .as_ref()
                .ok_or_else(|| rule(TAG, "sink_tokens > 0 requires v_sink"))?;
            let sink_al = sink_ptr_align(call.head_dim);
            require_fit("k_sink", ks, sbytes, sink_al)?;
            require_fit("v_sink", vs, sbytes, sink_al)?;
            read.push(Claim::of("k_sink", ks, sbytes));
            read.push(Claim::of("v_sink", vs, sbytes));
        }
        check_disjoint(&written, &read)?;

        let raw = AttnPackedDecodeRaw {
            q: self.raw_range(&call.q)?,
            k_lo: Some(self.raw_range(&call.k_plane.lo)?),
            k_hi: call
                .k_plane
                .hi
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            k_scales: Some(self.raw_range(&call.k_plane.scales)?),
            v_lo: Some(self.raw_range(&call.v_plane.lo)?),
            v_hi: call
                .v_plane
                .hi
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            v_scales: Some(self.raw_range(&call.v_plane.scales)?),
            k_sink: call
                .k_sink
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            v_sink: call
                .v_sink
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            part: if splits > 1 {
                call.part.as_ref().map(|r| self.raw_range(r)).transpose()?
            } else {
                None
            },
            out: self.raw_range(&call.out)?,
            kv_len_ptr: None,
            proj: call.proj.as_ref().map(|r| self.raw_range(r)).transpose()?,
            slot_table: None,
            learned_sinks: call
                .learned_sinks
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            sign_seed: call.sign_seed,
            scale: call.scale,
            k_mode: call.k_plane.mode.abi_code(),
            v_mode: call.v_plane.mode.abi_code(),
            n_head: to_int(TAG, call.n_head)?,
            n_kv_head: to_int(TAG, call.n_kv_head)?,
            head_dim: to_int(TAG, call.head_dim)?,
            cells: to_int(TAG, call.cells)?,
            kv_len: to_int(TAG, call.kv_len)?,
            splits: to_int(TAG, splits)?,
            sink_tokens: to_int(TAG, call.sink_tokens)?,
            apply_inverse_out: call.apply_inverse_out,
            m: to_int(TAG, call.m)?,
            ld: to_int(TAG, call.ld)?,
            p0: to_int(TAG, call.p0)?,
            q_rotated: call.q_rotated,
        };
        self.launch_on(stream, move |raw_stream| {
            attn_packed_prefill_launch(raw_stream, raw)
        })
    }

    /// Encodes and uploads a pooled multi-sequence packed KV `slot_table` (`80 B` per sequence)
    /// into `dst` at `dst_offset` (stream-ordered H2D copy).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_kv_packed_slot_table_at(
        &self,
        stream: &DeviceStream,
        dst: &crate::kernels::cuda::DeviceBuffer,
        dst_offset: usize,
        entries: &[KvPackedSlotEntry<'_>],
        n_kv_head: usize,
        head_dim: usize,
        sink_tokens: usize,
    ) -> Result<(), EngError> {
        const TAG: &str = "upload_kv_packed_slot_table";
        self.ensure_usable()?;
        if entries.is_empty() || entries.len() > 16 {
            return Err(rule(TAG, "slot count must be in 1..=16"));
        }
        check_geometry(TAG, head_dim, None, n_kv_head)?;
        let need_bytes = kv_packed_slot_table_bytes(entries.len());
        let dst_range = dst.range(dst_offset, need_bytes)?;
        require_fit("slot_table", &dst_range, need_bytes, 8)?;
        let sbytes = if sink_tokens > 0 {
            sink_sidecar_plane_bytes(n_kv_head, sink_tokens, head_dim)?
        } else {
            0
        };
        let sink_al = sink_ptr_align(head_dim);
        let mut specs = Vec::with_capacity(entries.len());
        for (idx, e) in entries.iter().enumerate() {
            if !(1..=MAX_CELLS).contains(&e.cells) {
                return Err(rule(TAG, &format!("slot {idx} cells out of range")));
            }
            check_plane(TAG, "k_plane", &e.k_plane, n_kv_head, e.cells, head_dim)?;
            check_plane(TAG, "v_plane", &e.v_plane, n_kv_head, e.cells, head_dim)?;
            require_fit("params", &e.params, STEP_PARAMS_BYTES, 4)?;
            if sink_tokens > 0 {
                let ks = e
                    .k_sink
                    .as_ref()
                    .ok_or_else(|| rule(TAG, "sink_tokens > 0 requires k_sink"))?;
                let vs = e
                    .v_sink
                    .as_ref()
                    .ok_or_else(|| rule(TAG, "sink_tokens > 0 requires v_sink"))?;
                require_fit("k_sink", ks, sbytes, sink_al)?;
                require_fit("v_sink", vs, sbytes, sink_al)?;
            }
            specs.push(KvPackedSlotRowSpec {
                k_lo: self.raw_range(&e.k_plane.lo)?,
                k_hi: e
                    .k_plane
                    .hi
                    .as_ref()
                    .map(|r| self.raw_range(r))
                    .transpose()?,
                k_scales: self.raw_range(&e.k_plane.scales)?,
                v_lo: self.raw_range(&e.v_plane.lo)?,
                v_hi: e
                    .v_plane
                    .hi
                    .as_ref()
                    .map(|r| self.raw_range(r))
                    .transpose()?,
                v_scales: self.raw_range(&e.v_plane.scales)?,
                k_sink: e.k_sink.as_ref().map(|r| self.raw_range(r)).transpose()?,
                v_sink: e.v_sink.as_ref().map(|r| self.raw_range(r)).transpose()?,
                params: self.raw_range(&e.params)?,
                cells: to_int(TAG, e.cells)?,
            });
        }
        let bytes = encode_packed_slot_rows(&specs);
        dst.write_at_enqueue(stream, dst_offset, &bytes)
    }

    /// Encodes and uploads a pooled multi-sequence packed KV `slot_table` at offset `0`.
    #[cfg(test)]
    pub(crate) fn upload_kv_packed_slot_table(
        &self,
        stream: &DeviceStream,
        dst: &crate::kernels::cuda::DeviceBuffer,
        entries: &[KvPackedSlotEntry<'_>],
        n_kv_head: usize,
        head_dim: usize,
        sink_tokens: usize,
    ) -> Result<(), EngError> {
        self.upload_kv_packed_slot_table_at(
            stream,
            dst,
            0,
            entries,
            n_kv_head,
            head_dim,
            sink_tokens,
        )
    }

    /// Packs `rows` concurrent pooled-window K/V rows into per-sequence packed caches via
    /// `slot_table`.
    pub(crate) fn kv_packed_pack_slots(
        &self,
        stream: &DeviceStream,
        call: KvPackedPackSlotsCall<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "kv_packed_pack_slots";
        self.ensure_usable()?;
        check_geometry(TAG, call.head_dim, None, call.n_kv_head)?;
        if !(1..=16).contains(&call.rows) {
            return Err(rule(TAG, "rows must be in 1..=16"));
        }
        let in_bytes = call
            .rows
            .checked_mul(call.n_kv_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::MemoryPlan("kv_packed_pack_slots input overflow".into()))?;
        require_fit("k", &call.k, in_bytes, 4)?;
        require_fit("v", &call.v, in_bytes, 4)?;
        require_fit(
            "slot_table",
            &call.slot_table,
            kv_packed_slot_table_bytes(call.rows),
            8,
        )?;
        let raw = KvPackedPackRaw {
            k: self.raw_range(&call.k)?,
            v: self.raw_range(&call.v)?,
            k_lo: None,
            k_hi: None,
            k_scales: None,
            v_lo: None,
            v_hi: None,
            v_scales: None,
            k_sink: None,
            v_sink: None,
            pos_ptr: None,
            status_ptr: None,
            slot_table: Some(self.raw_range(&call.slot_table)?),
            sign_seed: call.sign_seed,
            k_mode: call.k_mode.abi_code(),
            v_mode: call.v_mode.abi_code(),
            pos0: 0,
            rows: to_int(TAG, call.rows)?,
            n_kv_head: to_int(TAG, call.n_kv_head)?,
            head_dim: to_int(TAG, call.head_dim)?,
            cells: 1,
            sink_tokens: to_int(TAG, call.sink_tokens)?,
        };
        self.launch_on(stream, move |raw_stream| {
            kv_packed_pack_launch(raw_stream, raw)
        })
    }

    /// Runs batched pooled-window split-KV peak decode attention over `m` concurrent sequences via
    /// `slot_table`.
    pub(crate) fn attn_packed_decode_slots(
        &self,
        stream: &DeviceStream,
        call: AttnPackedDecodeSlotsCall<'_>,
    ) -> Result<(), EngError> {
        const TAG: &str = "attn_packed_decode_slots";
        self.ensure_usable()?;
        check_geometry(TAG, call.head_dim, Some(call.n_head), call.n_kv_head)?;
        if !call.scale.is_finite() || call.scale <= 0.0 {
            return Err(rule(TAG, "scale must be positive and finite"));
        }
        if !(1..=16).contains(&call.m) || !(1..=MAX_SPLITS).contains(&call.splits) {
            return Err(rule(TAG, "m or splits out of range"));
        }
        let qo_bytes = call
            .m
            .checked_mul(call.n_head)
            .and_then(|v| v.checked_mul(call.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::MemoryPlan("attn_packed_decode_slots qo overflow".into()))?;
        let part_bytes =
            attn_packed_part_bytes_for(call.m, call.n_head, call.splits, call.head_dim)?;
        require_fit("q", &call.q, qo_bytes, 16)?;
        require_fit("part", &call.part, part_bytes, 8)?;
        require_fit("out", &call.out, qo_bytes, 4)?;
        require_fit(
            "slot_table",
            &call.slot_table,
            kv_packed_slot_table_bytes(call.m),
            8,
        )?;
        let written = [
            Claim::of("part", &call.part, part_bytes),
            Claim::of("out", &call.out, qo_bytes),
        ];
        let mut read = vec![
            Claim::of("q", &call.q, qo_bytes),
            Claim::of(
                "slot_table",
                &call.slot_table,
                kv_packed_slot_table_bytes(call.m),
            ),
        ];
        if let Some(ref proj) = call.proj {
            let min_ld = 2 * call.n_head * call.head_dim;
            if call.ld < min_ld {
                return Err(rule(TAG, "proj ld smaller than 2 * n_head * head_dim"));
            }
            let proj_bytes = call
                .m
                .checked_mul(call.ld)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    EngError::MemoryPlan("attn_packed_decode_slots proj overflow".into())
                })?;
            require_fit("proj", proj, proj_bytes, 4)?;
            read.push(Claim::of("proj", proj, proj_bytes));
        }
        if let Some(ref ls) = call.learned_sinks {
            let ls_bytes = call.n_head.checked_mul(4).ok_or_else(|| {
                EngError::MemoryPlan("attn_packed_decode_slots learned_sinks overflow".into())
            })?;
            require_fit("learned_sinks", ls, ls_bytes, 4)?;
            read.push(Claim::of("learned_sinks", ls, ls_bytes));
        }
        check_disjoint(&written, &read)?;

        let raw = AttnPackedDecodeRaw {
            q: self.raw_range(&call.q)?,
            k_lo: None,
            k_hi: None,
            k_scales: None,
            v_lo: None,
            v_hi: None,
            v_scales: None,
            k_sink: None,
            v_sink: None,
            part: Some(self.raw_range(&call.part)?),
            out: self.raw_range(&call.out)?,
            kv_len_ptr: None,
            proj: call.proj.as_ref().map(|r| self.raw_range(r)).transpose()?,
            slot_table: Some(self.raw_range(&call.slot_table)?),
            learned_sinks: call
                .learned_sinks
                .as_ref()
                .map(|r| self.raw_range(r))
                .transpose()?,
            sign_seed: call.sign_seed,
            scale: call.scale,
            k_mode: call.k_mode.abi_code(),
            v_mode: call.v_mode.abi_code(),
            n_head: to_int(TAG, call.n_head)?,
            n_kv_head: to_int(TAG, call.n_kv_head)?,
            head_dim: to_int(TAG, call.head_dim)?,
            cells: 1,
            kv_len: 1,
            splits: to_int(TAG, call.splits)?,
            sink_tokens: to_int(TAG, call.sink_tokens)?,
            apply_inverse_out: call.apply_inverse_out,
            m: to_int(TAG, call.m)?,
            ld: to_int(TAG, call.ld)?,
            p0: 0,
            q_rotated: false,
        };
        self.launch_on(stream, move |raw_stream| {
            attn_packed_decode_launch(raw_stream, raw)
        })
    }
}

/// Checks whether a [`KvPlanePair`] maps directly onto a compiled packed peak kernel.
pub(crate) fn pair_modes(
    pair: KvPlanePair,
) -> Result<(KvPackedPlaneMode, KvPackedPlaneMode), EngError> {
    let km = KvPackedPlaneMode::from_kv_format(pair.k)?;
    let vm = KvPackedPlaneMode::from_kv_format(pair.v)?;
    Ok((km, vm))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_format::{DEFAULT_PLANE_ALIGN, KvBlockReprDesc, KvTransformMeta};
    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceMetrics,
    };
    use crate::kernels::cuda::DeviceBuffer;
    use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
    use crate::kernels::cuda::resident::attn_decode_q8::{
        AttnDecodeQ8Call, AttnQ8Shape, attn_q8_part_bytes,
    };
    use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
    use crate::kernels::cuda::testkit;

    fn rademacher_sign(seed: u64, idx: usize) -> f32 {
        if seed == 0 {
            return 1.0;
        }
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul((idx + 1) as u64));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        if (z & 1) != 0 { -1.0 } else { 1.0 }
    }

    fn fwht_cpu(x: &mut [f32]) {
        let n = x.len();
        let mut stride = 1;
        while stride < n {
            let mut base = 0;
            while base < n {
                for j in 0..stride {
                    let u = x[base + j];
                    let w = x[base + j + stride];
                    x[base + j] = u + w;
                    x[base + j + stride] = u - w;
                }
                base += stride << 1;
            }
            stride <<= 1;
        }
        let norm = 1.0 / (n as f32).sqrt();
        for v in x.iter_mut() {
            *v *= norm;
        }
    }

    fn rotate_fwd_cpu(src: &[f32], seed: u64) -> Vec<f32> {
        if seed == HADAMARD_SKIP_SEED {
            return src.to_vec();
        }
        let mut out: Vec<f32> = src
            .iter()
            .enumerate()
            .map(|(i, &v)| v * rademacher_sign(seed, i))
            .collect();
        fwht_cpu(&mut out);
        out
    }

    fn rotate_inv_cpu(src: &[f32], seed: u64) -> Vec<f32> {
        if seed == HADAMARD_SKIP_SEED {
            return src.to_vec();
        }
        let mut out = src.to_vec();
        fwht_cpu(&mut out);
        for (i, v) in out.iter_mut().enumerate() {
            *v *= rademacher_sign(seed, i);
        }
        out
    }

    fn f16_roundtrip(v: f32) -> f32 {
        half::f16::from_f32(v).to_f32()
    }

    fn quant_dequant_cpu(vals: &[f32], mode: KvPackedPlaneMode) -> Vec<f32> {
        let mut out = vec![0.0f32; vals.len()];
        match mode {
            KvPackedPlaneMode::Int4SymG32 | KvPackedPlaneMode::Int4SymG64 => {
                let g = if mode == KvPackedPlaneMode::Int4SymG64 {
                    64
                } else {
                    32
                };
                for chunk in (0..vals.len()).step_by(g) {
                    let amax = vals[chunk..chunk + g]
                        .iter()
                        .fold(0.0f32, |a, &x| a.max(x.abs()));
                    let s = f16_roundtrip(amax / 7.0);
                    for i in chunk..chunk + g {
                        let q = if s == 0.0 {
                            0
                        } else {
                            (vals[i] / s).round_ties_even().clamp(-7.0, 7.0) as i32
                        };
                        out[i] = (q as f32) * s;
                    }
                }
            }
            KvPackedPlaneMode::Int4AsymG32 => {
                for chunk in (0..vals.len()).step_by(32) {
                    let mn = vals[chunk..chunk + 32]
                        .iter()
                        .fold(f32::INFINITY, |a, &x| a.min(x));
                    let mx = vals[chunk..chunk + 32]
                        .iter()
                        .fold(f32::NEG_INFINITY, |a, &x| a.max(x));
                    let fmin = f16_roundtrip(mn);
                    let s = f16_roundtrip((mx - fmin).max(0.0) / 15.0);
                    for i in chunk..chunk + 32 {
                        let q = if s == 0.0 {
                            0
                        } else {
                            ((vals[i] - fmin) / s).round_ties_even().clamp(0.0, 15.0) as i32
                        };
                        out[i] = (q as f32) * s + fmin;
                    }
                }
            }
            KvPackedPlaneMode::Int6SymG32 => {
                for chunk in (0..vals.len()).step_by(32) {
                    let amax = vals[chunk..chunk + 32]
                        .iter()
                        .fold(0.0f32, |a, &x| a.max(x.abs()));
                    let s = f16_roundtrip(amax / 31.0);
                    for i in chunk..chunk + 32 {
                        let q = if s == 0.0 {
                            0
                        } else {
                            (vals[i] / s).round_ties_even().clamp(-31.0, 31.0) as i32
                        };
                        out[i] = (q as f32) * s;
                    }
                }
            }
            KvPackedPlaneMode::Int5SymG32 => {
                for chunk in (0..vals.len()).step_by(32) {
                    let amax = vals[chunk..chunk + 32]
                        .iter()
                        .fold(0.0f32, |a, &x| a.max(x.abs()));
                    let s = f16_roundtrip(amax / 15.0);
                    for i in chunk..chunk + 32 {
                        let q = if s == 0.0 {
                            0
                        } else {
                            (vals[i] / s).round_ties_even().clamp(-15.0, 15.0) as i32
                        };
                        out[i] = (q as f32) * s;
                    }
                }
            }
            KvPackedPlaneMode::Int8SymG32 => {
                for chunk in (0..vals.len()).step_by(32) {
                    let amax = vals[chunk..chunk + 32]
                        .iter()
                        .fold(0.0f32, |a, &x| a.max(x.abs()));
                    let s = f16_roundtrip(amax / 127.0);
                    for i in chunk..chunk + 32 {
                        let q = if s == 0.0 {
                            0
                        } else {
                            (vals[i] / s).round_ties_even().clamp(-127.0, 127.0) as i32
                        };
                        out[i] = (q as f32) * s;
                    }
                }
            }
        }
        out
    }

    fn f32_slice_to_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &v in xs {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_f32(bs: &[u8]) -> Vec<f32> {
        bs.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn synth_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            let mult = if i % 97 == 0 { 6.5 } else { 1.4 };
            out.push(u * mult);
        }
        out
    }

    struct PackedKvBuffers {
        mode: KvPackedPlaneMode,
        lo: DeviceBuffer,
        hi: Option<DeviceBuffer>,
        scales: DeviceBuffer,
        total_bytes: usize,
    }

    impl PackedKvBuffers {
        fn allocate(
            ctx: &CudaContext,
            mode: KvPackedPlaneMode,
            n_kv_head: usize,
            cells: usize,
            head_dim: usize,
        ) -> Result<Self, EngError> {
            let (lo_b, hi_b, sc_b) = mode.plane_buffer_bytes(n_kv_head, cells, head_dim)?;
            let lo = ctx.allocate(lo_b)?;
            let hi = if hi_b > 0 {
                Some(ctx.allocate(hi_b)?)
            } else {
                None
            };
            let scales = ctx.allocate(sc_b)?;
            Ok(Self {
                mode,
                lo,
                hi,
                scales,
                total_bytes: lo_b + hi_b + sc_b,
            })
        }

        fn as_plane(&self) -> Result<KvPackedPlane<'_>, EngError> {
            Ok(KvPackedPlane {
                mode: self.mode,
                lo: self.lo.range(0, self.lo.bytes())?,
                hi: self
                    .hi
                    .as_ref()
                    .map(|b| b.range(0, b.bytes()))
                    .transpose()?,
                scales: self.scales.range(0, self.scales.bytes())?,
            })
        }
    }

    struct ParityCase {
        name: &'static str,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        k_mode: KvPackedPlaneMode,
        v_mode: KvPackedPlaneMode,
        sign_seed: u64,
        sink_tokens: usize,
        kv_len: usize,
    }

    #[test]
    fn phase_c_packed_kv_parity_storage_and_ledger_across_all_modes_and_geometries() {
        if !testkit::device_present("phase_c_packed_kv_parity") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");

        let cases = [
            ParityCase {
                name: "q36_int4_g32_dh_s4",
                n_head: 16,
                n_kv_head: 2,
                head_dim: 256,
                k_mode: KvPackedPlaneMode::Int4SymG32,
                v_mode: KvPackedPlaneMode::Int4SymG32,
                sign_seed: KvTransformMeta::FWHT_D256_SINK4_F16.layer_seed(0),
                sink_tokens: 4,
                kv_len: 257,
            },
            ParityCase {
                name: "q36_int4_g64_dh_s4",
                n_head: 16,
                n_kv_head: 2,
                head_dim: 256,
                k_mode: KvPackedPlaneMode::Int4SymG64,
                v_mode: KvPackedPlaneMode::Int4SymG64,
                sign_seed: KvTransformMeta::FWHT_D256_SINK4_F16.layer_seed(1),
                sink_tokens: 4,
                kv_len: 257,
            },
            ParityCase {
                name: "q36_int6_g32_dh",
                n_head: 16,
                n_kv_head: 2,
                head_dim: 256,
                k_mode: KvPackedPlaneMode::Int6SymG32,
                v_mode: KvPackedPlaneMode::Int6SymG32,
                sign_seed: KvTransformMeta::FWHT_Q8_D256.layer_seed(2),
                sink_tokens: 0,
                kv_len: 193,
            },
            ParityCase {
                name: "q36_int4_asym_h_s4",
                n_head: 16,
                n_kv_head: 2,
                head_dim: 256,
                k_mode: KvPackedPlaneMode::Int4AsymG32,
                v_mode: KvPackedPlaneMode::Int4AsymG32,
                sign_seed: 0,
                sink_tokens: 4,
                kv_len: 193,
            },
            ParityCase {
                name: "q36_int5_g32_dh",
                n_head: 16,
                n_kv_head: 2,
                head_dim: 256,
                k_mode: KvPackedPlaneMode::Int5SymG32,
                v_mode: KvPackedPlaneMode::Int5SymG32,
                sign_seed: KvTransformMeta::FWHT_Q8_D256.layer_seed(3),
                sink_tokens: 0,
                kv_len: 193,
            },
            ParityCase {
                name: "q36_k8v4_sym_dh",
                n_head: 16,
                n_kv_head: 2,
                head_dim: 256,
                k_mode: KvPackedPlaneMode::Int8SymG32,
                v_mode: KvPackedPlaneMode::Int4SymG32,
                sign_seed: KvTransformMeta::FWHT_Q8_D256.layer_seed(4),
                sink_tokens: 0,
                kv_len: 193,
            },
            ParityCase {
                name: "q36_k8v4_asym_h",
                n_head: 16,
                n_kv_head: 2,
                head_dim: 256,
                k_mode: KvPackedPlaneMode::Int8SymG32,
                v_mode: KvPackedPlaneMode::Int4AsymG32,
                sign_seed: 0,
                sink_tokens: 0,
                kv_len: 193,
            },
            ParityCase {
                name: "q36_k6v4_sym_dh",
                n_head: 16,
                n_kv_head: 2,
                head_dim: 256,
                k_mode: KvPackedPlaneMode::Int6SymG32,
                v_mode: KvPackedPlaneMode::Int4SymG32,
                sign_seed: KvTransformMeta::FWHT_Q8_D256.layer_seed(5),
                sink_tokens: 0,
                kv_len: 193,
            },
            ParityCase {
                name: "sensenova_d256_g4_int4_s4",
                n_head: 8,
                n_kv_head: 2,
                head_dim: 256,
                k_mode: KvPackedPlaneMode::Int4SymG32,
                v_mode: KvPackedPlaneMode::Int4SymG32,
                sign_seed: KvTransformMeta::FWHT_D256_SINK4_F16.layer_seed(0),
                sink_tokens: 4,
                kv_len: 131,
            },
            ParityCase {
                name: "flint_d128_g8_int6_dh",
                n_head: 16,
                n_kv_head: 2,
                head_dim: 128,
                k_mode: KvPackedPlaneMode::Int6SymG32,
                v_mode: KvPackedPlaneMode::Int6SymG32,
                sign_seed: KvTransformMeta::FWHT_Q8_D128.layer_seed(0),
                sink_tokens: 0,
                kv_len: 131,
            },
            ParityCase {
                name: "minicpm5_d128_g16_int4_g64_s4",
                n_head: 32,
                n_kv_head: 2,
                head_dim: 128,
                k_mode: KvPackedPlaneMode::Int4SymG64,
                v_mode: KvPackedPlaneMode::Int4SymG64,
                sign_seed: KvTransformMeta::FWHT_Q8_D128_SINK4_F16.layer_seed(0),
                sink_tokens: 4,
                kv_len: 131,
            },
            ParityCase {
                name: "minicpm5_d128_g16_int5_plain",
                n_head: 32,
                n_kv_head: 2,
                head_dim: 128,
                k_mode: KvPackedPlaneMode::Int5SymG32,
                v_mode: KvPackedPlaneMode::Int5SymG32,
                sign_seed: HADAMARD_SKIP_SEED,
                sink_tokens: 0,
                kv_len: 131,
            },
        ];

        for &ParityCase {
            name,
            n_head,
            n_kv_head,
            head_dim,
            k_mode,
            v_mode,
            sign_seed,
            sink_tokens,
            kv_len,
        } in &cases
        {
            let cells = kv_len + 16;
            let g = n_head / n_kv_head;
            let scale = 1.0 / (head_dim as f32).sqrt();

            let q_host = synth_vec(n_head * head_dim, 0x1001 + kv_len as u64);
            let k_host = synth_vec(kv_len * n_kv_head * head_dim, 0x2002 + head_dim as u64);
            let v_host = synth_vec(kv_len * n_kv_head * head_dim, 0x3003 + g as u64);

            let d_q = ctx.upload(&f32_slice_to_bytes(&q_host)).unwrap();
            let d_k = ctx.upload(&f32_slice_to_bytes(&k_host)).unwrap();
            let d_v = ctx.upload(&f32_slice_to_bytes(&v_host)).unwrap();

            let k_bufs =
                PackedKvBuffers::allocate(&ctx, k_mode, n_kv_head, cells, head_dim).unwrap();
            let v_bufs =
                PackedKvBuffers::allocate(&ctx, v_mode, n_kv_head, cells, head_dim).unwrap();
            let sink_bytes = if sink_tokens > 0 {
                sink_sidecar_plane_bytes(n_kv_head, sink_tokens, head_dim).unwrap()
            } else {
                0
            };
            let d_k_sink = (sink_bytes > 0).then(|| ctx.allocate(sink_bytes).unwrap());
            let d_v_sink = (sink_bytes > 0).then(|| ctx.allocate(sink_bytes).unwrap());

            // Verify genuine packed physical byte count matches authoritative KvPlanePair +
            // KvBlockReprDesc + ResourceLedger (strictly smaller than Int8G32 carrier!).
            let pair = KvPlanePair::asymmetric(
                k_mode.kv_format(),
                v_mode.kv_format(),
                KvTransformMeta::NONE,
            );
            let row_shape = KvRowShape {
                heads_kv: n_kv_head as u64,
                head_dim: head_dim as u64,
            };
            let expected_kv_bytes =
                (pair.layer_position_bytes(row_shape).unwrap() as usize) * cells;
            assert_eq!(k_bufs.total_bytes + v_bufs.total_bytes, expected_kv_bytes);
            let q8_bytes =
                (KvFormat::INT8_G32.layer_position_bytes(row_shape).unwrap() as usize) * cells;
            assert!(k_bufs.total_bytes + v_bufs.total_bytes < q8_bytes);

            let ledger = ResourceLedger::discrete(24 << 30, 64 << 30);
            let actual_alloc = (k_bufs.total_bytes + v_bufs.total_bytes + 2 * sink_bytes) as u64;
            let live_occ = (pair.layer_position_bytes(row_shape).unwrap() * kv_len as u64)
                + (2 * sink_bytes) as u64;
            ledger.set_category_for_test(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
                ResourceMetrics {
                    logical_bytes: actual_alloc,
                    backed_bytes: actual_alloc,
                    occupied_bytes: live_occ,
                    live_bytes: actual_alloc,
                    peak_live_bytes: actual_alloc,
                    ..ResourceMetrics::default()
                },
            );
            let snap = ledger.snapshot();
            assert_eq!(
                snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                    .backed_bytes,
                actual_alloc
            );
            assert_eq!(
                snap.domain(PhysicalMemoryDomain::DiscreteDevice)
                    .occupied_bytes,
                live_occ
            );
            let desc =
                KvBlockReprDesc::derive(pair, row_shape, 1, 128, DEFAULT_PLANE_ALIGN).unwrap();
            assert_eq!(
                desc.numerical_bytes_per_block().unwrap(),
                (pair.layer_position_bytes(row_shape).unwrap() as usize) * 128
            );

            // Pack in two chunks to exercise non-zero pos0 + sink boundary.
            let c1 = 11.min(kv_len);
            ctx.kv_packed_pack(
                &stream,
                KvPackedPackCall {
                    k: d_k.range(0, c1 * n_kv_head * head_dim * 4).unwrap(),
                    v: d_v.range(0, c1 * n_kv_head * head_dim * 4).unwrap(),
                    k_plane: k_bufs.as_plane().unwrap(),
                    v_plane: v_bufs.as_plane().unwrap(),
                    k_sink: d_k_sink.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                    v_sink: d_v_sink.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                    pos_ptr: None,
                    status_ptr: None,
                    sign_seed,
                    pos0: 0,
                    rows: c1,
                    n_kv_head,
                    head_dim,
                    cells,
                    sink_tokens,
                },
            )
            .unwrap();
            if kv_len > c1 {
                let off = c1 * n_kv_head * head_dim * 4;
                let rem = (kv_len - c1) * n_kv_head * head_dim * 4;
                ctx.kv_packed_pack(
                    &stream,
                    KvPackedPackCall {
                        k: d_k.range(off, rem).unwrap(),
                        v: d_v.range(off, rem).unwrap(),
                        k_plane: k_bufs.as_plane().unwrap(),
                        v_plane: v_bufs.as_plane().unwrap(),
                        k_sink: d_k_sink.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        v_sink: d_v_sink.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        pos_ptr: None,
                        status_ptr: None,
                        sign_seed,
                        pos0: c1,
                        rows: kv_len - c1,
                        n_kv_head,
                        head_dim,
                        cells,
                        sink_tokens,
                    },
                )
                .unwrap();
            }

            let mut gpu_outs = Vec::new();
            for splits in [1usize, 8usize] {
                let part_b = attn_packed_part_bytes(n_head, splits, head_dim).unwrap();
                let d_part = ctx.allocate(part_b).unwrap();
                let d_out = ctx.allocate(n_head * head_dim * 4).unwrap();
                ctx.attn_packed_decode(
                    &stream,
                    AttnPackedDecodeCall {
                        q: d_q.range(0, d_q.bytes()).unwrap(),
                        k_plane: k_bufs.as_plane().unwrap(),
                        v_plane: v_bufs.as_plane().unwrap(),
                        k_sink: d_k_sink.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        v_sink: d_v_sink.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        part: d_part.range(0, d_part.bytes()).unwrap(),
                        out: d_out.range(0, d_out.bytes()).unwrap(),
                        kv_len_ptr: None,
                        proj: None,
                        learned_sinks: None,
                        sign_seed,
                        scale,
                        m: 1,
                        ld: 0,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells,
                        kv_len,
                        splits,
                        sink_tokens,
                        apply_inverse_out: true,
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut raw_out = vec![0u8; d_out.bytes()];
                ctx.download(&d_out, &mut raw_out).unwrap();
                gpu_outs.push(bytes_to_f32(&raw_out));
            }

            // CPU FP32 reference for the identical quantized representation + sink sidecar.
            let mut ref_out = vec![0.0f32; n_head * head_dim];
            for kvh in 0..n_kv_head {
                let mut k_deq = Vec::with_capacity(kv_len);
                let mut v_deq = Vec::with_capacity(kv_len);
                for pos in 0..kv_len {
                    let base = (pos * n_kv_head + kvh) * head_dim;
                    let kr = rotate_fwd_cpu(&k_host[base..base + head_dim], sign_seed);
                    let vr = rotate_fwd_cpu(&v_host[base..base + head_dim], sign_seed);
                    if pos < sink_tokens {
                        k_deq.push(kr.into_iter().map(f16_roundtrip).collect::<Vec<_>>());
                        v_deq.push(vr.into_iter().map(f16_roundtrip).collect::<Vec<_>>());
                    } else {
                        k_deq.push(quant_dequant_cpu(&kr, k_mode));
                        v_deq.push(quant_dequant_cpu(&vr, v_mode));
                    }
                }
                for gh in 0..g {
                    let h = kvh * g + gh;
                    let qr = rotate_fwd_cpu(&q_host[h * head_dim..(h + 1) * head_dim], sign_seed);
                    let mut scores = Vec::with_capacity(kv_len);
                    let mut max_s = f32::NEG_INFINITY;
                    for kv in &k_deq {
                        let dot: f32 = qr.iter().zip(kv.iter()).map(|(&a, &b)| a * b).sum();
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let mut sum_w = 0.0f32;
                    let mut acc = vec![0.0f32; head_dim];
                    for (pos, &sc) in scores.iter().enumerate() {
                        let w = (sc - max_s).exp();
                        sum_w += w;
                        for d in 0..head_dim {
                            acc[d] += w * v_deq[pos][d];
                        }
                    }
                    for v in acc.iter_mut() {
                        *v /= sum_w;
                    }
                    let inv = rotate_inv_cpu(&acc, sign_seed);
                    ref_out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&inv);
                }
            }

            for (idx, splits) in [1usize, 8usize].into_iter().enumerate() {
                let got = &gpu_outs[idx];
                let mut max_abs = 0.0f32;
                let mut sq_err = 0.0f64;
                let mut sq_ref = 0.0f64;
                for (&a, &b) in got.iter().zip(ref_out.iter()) {
                    assert!(
                        a.is_finite(),
                        "{name} splits={splits}: non-finite GPU output"
                    );
                    max_abs = max_abs.max((a - b).abs());
                    let d = (a - b) as f64;
                    sq_err += d * d;
                    sq_ref += (b as f64) * (b as f64);
                }
                let rel_l2 = (sq_err / sq_ref.max(1e-30)).sqrt();
                println!(
                    "[phase_c_parity] {name:30} splits={splits} max_abs={max_abs:.3e} rel_l2={rel_l2:.3e} bytes={actual_alloc} vs_q8={:.2}%",
                    (actual_alloc as f64 / q8_bytes as f64 - 1.0) * 100.0
                );
                assert!(
                    rel_l2 < 1e-4 && max_abs < 2e-4,
                    "{name} splits={splits}: parity failed (rel_l2={rel_l2:.3e}, max_abs={max_abs:.3e})"
                );
            }
        }
        testkit::record_gpu_passed(
            "phase_c_packed_kv_parity_storage_and_ledger_across_all_modes_and_geometries",
        );
    }

    fn sample_gpu_power_watts() -> Option<f64> {
        let out = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=power.draw", "--format=csv,noheader,nounits"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8(out.stdout).ok()?;
        text.lines().next()?.trim().parse::<f64>().ok()
    }

    fn sample_window_power_watts() -> Option<f64> {
        std::thread::sleep(std::time::Duration::from_millis(250));
        let w0 = sample_gpu_power_watts()?;
        std::thread::sleep(std::time::Duration::from_millis(250));
        let w1 = sample_gpu_power_watts()?;
        std::thread::sleep(std::time::Duration::from_millis(250));
        let w2 = sample_gpu_power_watts()?;
        Some((w0 + w1 + w2) / 3.0)
    }

    #[test]
    fn phase_c_s2_prefill_multirow_gate_device_ptrs_and_degenerate_parity() {
        if !testkit::device_present("phase_c_s2_expanded_parity") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");

        // 1. Causal chunk prefill (`attn_packed_prefill`) with fused SiLU proj gate, Hadamard,
        //    FP16 sink boundary crossing, and non-multiple-of-16 row counts (`m in {1, 7, 16, 33}`).
        type PrefillCase = (
            &'static str,
            usize,
            usize,
            usize,
            KvPackedPlaneMode,
            KvPackedPlaneMode,
            u64,
            usize,
            usize,
            usize,
        );
        let prefill_cases: &[PrefillCase] = &[
            (
                "pf_q36_int4_g32_dh_s4_p0",
                16,
                2,
                256,
                KvPackedPlaneMode::Int4SymG32,
                KvPackedPlaneMode::Int4SymG32,
                KvTransformMeta::FWHT_D256_SINK4_F16.layer_seed(0),
                4,
                0,
                33,
            ),
            (
                "pf_q36_int4_g64_dh_s4_cont",
                16,
                2,
                256,
                KvPackedPlaneMode::Int4SymG64,
                KvPackedPlaneMode::Int4SymG64,
                KvTransformMeta::FWHT_D256_SINK4_F16.layer_seed(1),
                4,
                13,
                19,
            ),
            (
                "pf_q36_int6_g32_dh",
                16,
                2,
                256,
                KvPackedPlaneMode::Int6SymG32,
                KvPackedPlaneMode::Int6SymG32,
                KvTransformMeta::FWHT_Q8_D256.layer_seed(2),
                0,
                0,
                16,
            ),
            (
                "pf_q36_int5_g32_dh",
                16,
                2,
                256,
                KvPackedPlaneMode::Int5SymG32,
                KvPackedPlaneMode::Int5SymG32,
                KvTransformMeta::FWHT_Q8_D256.layer_seed(3),
                0,
                7,
                17,
            ),
            (
                "pf_q36_k8v4_sym_dh",
                16,
                2,
                256,
                KvPackedPlaneMode::Int8SymG32,
                KvPackedPlaneMode::Int4SymG32,
                KvTransformMeta::FWHT_Q8_D256.layer_seed(4),
                0,
                0,
                7,
            ),
            (
                "pf_q36_k8v4_asym_h",
                16,
                2,
                256,
                KvPackedPlaneMode::Int8SymG32,
                KvPackedPlaneMode::Int4AsymG32,
                0,
                0,
                0,
                16,
            ),
            (
                "pf_q36_int4_asym_h_s4",
                16,
                2,
                256,
                KvPackedPlaneMode::Int4AsymG32,
                KvPackedPlaneMode::Int4AsymG32,
                0,
                4,
                2,
                15,
            ),
            (
                "pf_minicpm5_d128_g16_int4_s4",
                32,
                2,
                128,
                KvPackedPlaneMode::Int4SymG32,
                KvPackedPlaneMode::Int4SymG32,
                KvTransformMeta::FWHT_Q8_D128_SINK4_F16.layer_seed(0),
                4,
                0,
                21,
            ),
            (
                "pf_flint_d128_g8_int6_plain",
                16,
                2,
                128,
                KvPackedPlaneMode::Int6SymG32,
                KvPackedPlaneMode::Int6SymG32,
                HADAMARD_SKIP_SEED,
                0,
                5,
                11,
            ),
            (
                "pf_sensenova_d256_g4_k6v4",
                8,
                2,
                256,
                KvPackedPlaneMode::Int6SymG32,
                KvPackedPlaneMode::Int4SymG32,
                KvTransformMeta::FWHT_Q8_D256.layer_seed(5),
                0,
                0,
                1,
            ),
        ];

        for &(name, n_head, n_kv_head, head_dim, k_mode, v_mode, sign_seed, sink_tokens, p0, m) in
            prefill_cases
        {
            let kv_len = p0 + m;
            let cells = kv_len + 8;
            let g = n_head / n_kv_head;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let ld = 2 * n_head * head_dim + 2 * n_kv_head * head_dim;

            let q_host = synth_vec(m * n_head * head_dim, 0x4100 + m as u64);
            let k_host = synth_vec(kv_len * n_kv_head * head_dim, 0x4200 + p0 as u64);
            let v_host = synth_vec(kv_len * n_kv_head * head_dim, 0x4300 + head_dim as u64);
            let proj_host = synth_vec(m * ld, 0x4400 + n_head as u64);

            let d_q = ctx.upload(&f32_slice_to_bytes(&q_host)).unwrap();
            let d_k = ctx.upload(&f32_slice_to_bytes(&k_host)).unwrap();
            let d_v = ctx.upload(&f32_slice_to_bytes(&v_host)).unwrap();
            let d_proj = ctx.upload(&f32_slice_to_bytes(&proj_host)).unwrap();
            let d_out = ctx.allocate(m * n_head * head_dim * 4).unwrap();

            let kb = PackedKvBuffers::allocate(&ctx, k_mode, n_kv_head, cells, head_dim).unwrap();
            let vb = PackedKvBuffers::allocate(&ctx, v_mode, n_kv_head, cells, head_dim).unwrap();
            let sbytes = if sink_tokens > 0 {
                sink_sidecar_plane_bytes(n_kv_head, sink_tokens, head_dim).unwrap()
            } else {
                0
            };
            let d_ks = (sbytes > 0).then(|| ctx.allocate(sbytes).unwrap());
            let d_vs = (sbytes > 0).then(|| ctx.allocate(sbytes).unwrap());

            ctx.kv_packed_pack(
                &stream,
                KvPackedPackCall {
                    k: d_k.range(0, d_k.bytes()).unwrap(),
                    v: d_v.range(0, d_v.bytes()).unwrap(),
                    k_plane: kb.as_plane().unwrap(),
                    v_plane: vb.as_plane().unwrap(),
                    k_sink: d_ks.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                    v_sink: d_vs.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                    pos_ptr: None,
                    status_ptr: None,
                    sign_seed,
                    pos0: 0,
                    rows: kv_len,
                    n_kv_head,
                    head_dim,
                    cells,
                    sink_tokens,
                },
            )
            .unwrap();
            let pf_splits_list: &[usize] = if kv_len >= 32 { &[1, 4] } else { &[1] };
            for &pf_splits in pf_splits_list {
                let d_pf_part = (pf_splits > 1).then(|| {
                    let pb =
                        attn_packed_prefill_part_bytes(m, n_head, n_kv_head, pf_splits, head_dim)
                            .unwrap();
                    ctx.allocate(pb).unwrap()
                });
                ctx.attn_packed_prefill(
                    &stream,
                    AttnPackedPrefillCall {
                        q: d_q.range(0, d_q.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: d_ks.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        v_sink: d_vs.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        part: d_pf_part.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        out: d_out.range(0, d_out.bytes()).unwrap(),
                        proj: Some(d_proj.range(0, d_proj.bytes()).unwrap()),
                        learned_sinks: None,
                        sign_seed,
                        scale,
                        m,
                        ld,
                        p0,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells,
                        kv_len,
                        splits: pf_splits,
                        sink_tokens,
                        apply_inverse_out: true,
                        q_rotated: false,
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut raw = vec![0u8; d_out.bytes()];
                ctx.download(&d_out, &mut raw).unwrap();
                let got = bytes_to_f32(&raw);

                let mut ref_out = vec![0.0f32; m * n_head * head_dim];
                for kvh in 0..n_kv_head {
                    let mut k_deq = Vec::with_capacity(kv_len);
                    let mut v_deq = Vec::with_capacity(kv_len);
                    for pos in 0..kv_len {
                        let base = (pos * n_kv_head + kvh) * head_dim;
                        let kr = rotate_fwd_cpu(&k_host[base..base + head_dim], sign_seed);
                        let vr = rotate_fwd_cpu(&v_host[base..base + head_dim], sign_seed);
                        if pos < sink_tokens {
                            k_deq.push(kr.into_iter().map(f16_roundtrip).collect::<Vec<_>>());
                            v_deq.push(vr.into_iter().map(f16_roundtrip).collect::<Vec<_>>());
                        } else {
                            k_deq.push(quant_dequant_cpu(&kr, k_mode));
                            v_deq.push(quant_dequant_cpu(&vr, v_mode));
                        }
                    }
                    for r in 0..m {
                        let lim = p0 + r + 1;
                        for gh in 0..g {
                            let h = kvh * g + gh;
                            let q_off = (r * n_head + h) * head_dim;
                            let qr = rotate_fwd_cpu(&q_host[q_off..q_off + head_dim], sign_seed);
                            let mut scores = Vec::with_capacity(lim);
                            let mut max_s = f32::NEG_INFINITY;
                            for kv in &k_deq[..lim] {
                                let dot: f32 = qr.iter().zip(kv.iter()).map(|(&a, &b)| a * b).sum();
                                let s = dot * scale;
                                max_s = max_s.max(s);
                                scores.push(s);
                            }
                            let mut sum_w = 0.0f32;
                            let mut acc = vec![0.0f32; head_dim];
                            for (pos, &sc) in scores.iter().enumerate() {
                                let w = (sc - max_s).exp();
                                sum_w += w;
                                for d in 0..head_dim {
                                    acc[d] += w * v_deq[pos][d];
                                }
                            }
                            for v in acc.iter_mut() {
                                *v /= sum_w;
                            }
                            let mut inv = rotate_inv_cpu(&acc, sign_seed);
                            let gate_off = r * ld + h * 2 * head_dim + head_dim;
                            for d in 0..head_dim {
                                let sig = 1.0 / (1.0 + (-proj_host[gate_off + d]).exp());
                                inv[d] *= sig;
                            }
                            ref_out[q_off..q_off + head_dim].copy_from_slice(&inv);
                        }
                    }
                }
                let mut max_abs = 0.0f32;
                let mut sq_err = 0.0f64;
                let mut sq_ref = 0.0f64;
                for (&a, &b) in got.iter().zip(ref_out.iter()) {
                    assert!(
                        a.is_finite(),
                        "{name} (splits={pf_splits}): non-finite prefill output"
                    );
                    max_abs = max_abs.max((a - b).abs());
                    let diff = (a - b) as f64;
                    sq_err += diff * diff;
                    sq_ref += (b as f64) * (b as f64);
                }
                let rel_l2 = (sq_err / sq_ref.max(1e-30)).sqrt();
                println!(
                    "[phase_c_s3_prefill] {name:30} p0={p0:2} m={m:2} splits={pf_splits} max_abs={max_abs:.3e} rel_l2={rel_l2:.3e}"
                );
                // FA2 WMMA rounds Q, K, V, and P to FP16 (~5e-4 relative precision), matching
                // production Int8G32 FA2 prefill (`attn_prefill_q8_d256.cuh`).
                assert!(
                    rel_l2 < 3e-3 && max_abs < 5e-3,
                    "{name} (splits={pf_splits}): WMMA prefill parity failed (rel_l2={rel_l2:.3e}, max_abs={max_abs:.3e})"
                );
            }
        }

        // 2. Multi-row device-pointer (`pos_ptr`, `kv_len_ptr`, `status_ptr`) + fused SiLU gate
        //    + OOB status_ptr safety + degenerate extreme inputs (zeros, constants, +-1e4 outliers).
        {
            let (n_head, n_kv_head, head_dim, cells, m) =
                (16usize, 2usize, 256usize, 48usize, 3usize);
            let ld = 2 * n_head * head_dim + 2 * n_kv_head * head_dim;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let seed = KvTransformMeta::FWHT_D256_SINK4_F16.layer_seed(0);
            let mut k_host = vec![0.0f32; 16 * n_kv_head * head_dim];
            let mut v_host = vec![0.0f32; 16 * n_kv_head * head_dim];
            for pos in 0..16 {
                for kvh in 0..n_kv_head {
                    let base = (pos * n_kv_head + kvh) * head_dim;
                    match pos {
                        0..=3 => {
                            // Sink rows: mixed constant + large outlier
                            for d in 0..head_dim {
                                k_host[base + d] = if d == 17 { 100.0 } else { 0.25 };
                                v_host[base + d] = if d == 5 { -50.0 } else { 1.5 };
                            }
                        }
                        4 | 5 => {
                            // All-zeros rows (zero scale edge case)
                        }
                        6 | 7 => {
                            // Constant non-zero rows (zero dynamic range for Int4Asym)
                            for d in 0..head_dim {
                                k_host[base + d] = 3.25;
                                v_host[base + d] = -2.75;
                            }
                        }
                        _ => {
                            let s = synth_vec(head_dim, 0x8800 + (pos * 7 + kvh) as u64);
                            k_host[base..base + head_dim].copy_from_slice(&s);
                            v_host[base..base + head_dim].copy_from_slice(&s);
                            if pos == 10 {
                                k_host[base + 3] = 512.0;
                                v_host[base + 11] = -512.0;
                            }
                        }
                    }
                }
            }
            let d_k = ctx.upload(&f32_slice_to_bytes(&k_host)).unwrap();
            let d_v = ctx.upload(&f32_slice_to_bytes(&v_host)).unwrap();
            let q_host = synth_vec(m * n_head * head_dim, 0x9901);
            let proj_host = synth_vec(m * ld, 0x9902);
            let d_q = ctx.upload(&f32_slice_to_bytes(&q_host)).unwrap();
            let d_proj = ctx.upload(&f32_slice_to_bytes(&proj_host)).unwrap();
            let d_pos = ctx.upload(&0i32.to_le_bytes()).unwrap();
            let d_status = ctx.upload(&0i32.to_le_bytes()).unwrap();
            let d_kv_len = ctx.upload(&14i32.to_le_bytes()).unwrap(); // rows 0,1,2 attend to 14,15,16

            for &(label, km, vm, s_seed) in &[
                (
                    "degen_int4_g32_dh_s4",
                    KvPackedPlaneMode::Int4SymG32,
                    KvPackedPlaneMode::Int4SymG32,
                    seed,
                ),
                (
                    "degen_int4_asym_h_s4",
                    KvPackedPlaneMode::Int4AsymG32,
                    KvPackedPlaneMode::Int4AsymG32,
                    0u64,
                ),
                (
                    "degen_int6_g32_dh_s4",
                    KvPackedPlaneMode::Int6SymG32,
                    KvPackedPlaneMode::Int6SymG32,
                    seed,
                ),
                (
                    "degen_int5_g32_dh_s4",
                    KvPackedPlaneMode::Int5SymG32,
                    KvPackedPlaneMode::Int5SymG32,
                    seed,
                ),
            ] {
                let kb = PackedKvBuffers::allocate(&ctx, km, n_kv_head, cells, head_dim).unwrap();
                let vb = PackedKvBuffers::allocate(&ctx, vm, n_kv_head, cells, head_dim).unwrap();
                let sb = sink_sidecar_plane_bytes(n_kv_head, 4, head_dim).unwrap();
                let d_ks = ctx.allocate(sb).unwrap();
                let d_vs = ctx.allocate(sb).unwrap();
                let d_part = ctx
                    .allocate(attn_packed_part_bytes_for(m, n_head, 4, head_dim).unwrap())
                    .unwrap();
                let d_out = ctx.allocate(m * n_head * head_dim * 4).unwrap();
                let d_out_pf = ctx.allocate(m * n_head * head_dim * 4).unwrap();

                ctx.kv_packed_pack(
                    &stream,
                    KvPackedPackCall {
                        k: d_k.range(0, d_k.bytes()).unwrap(),
                        v: d_v.range(0, d_v.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: Some(d_ks.range(0, d_ks.bytes()).unwrap()),
                        v_sink: Some(d_vs.range(0, d_vs.bytes()).unwrap()),
                        pos_ptr: Some(d_pos.range(0, 4).unwrap()),
                        status_ptr: Some(d_status.range(0, 4).unwrap()),
                        sign_seed: s_seed,
                        pos0: 0,
                        rows: 16,
                        n_kv_head,
                        head_dim,
                        cells,
                        sink_tokens: 4,
                    },
                )
                .unwrap();
                ctx.attn_packed_decode(
                    &stream,
                    AttnPackedDecodeCall {
                        q: d_q.range(0, d_q.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: Some(d_ks.range(0, d_ks.bytes()).unwrap()),
                        v_sink: Some(d_vs.range(0, d_vs.bytes()).unwrap()),
                        part: d_part.range(0, d_part.bytes()).unwrap(),
                        out: d_out.range(0, d_out.bytes()).unwrap(),
                        kv_len_ptr: Some(d_kv_len.range(0, 4).unwrap()),
                        proj: Some(d_proj.range(0, d_proj.bytes()).unwrap()),
                        learned_sinks: None,
                        sign_seed: s_seed,
                        scale,
                        m,
                        ld,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells,
                        kv_len: 0,
                        splits: 4,
                        sink_tokens: 4,
                        apply_inverse_out: true,
                    },
                )
                .unwrap();
                ctx.attn_packed_prefill(
                    &stream,
                    AttnPackedPrefillCall {
                        q: d_q.range(0, d_q.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: Some(d_ks.range(0, d_ks.bytes()).unwrap()),
                        v_sink: Some(d_vs.range(0, d_vs.bytes()).unwrap()),
                        part: None,
                        out: d_out_pf.range(0, d_out_pf.bytes()).unwrap(),
                        proj: Some(d_proj.range(0, d_proj.bytes()).unwrap()),
                        learned_sinks: None,
                        sign_seed: s_seed,
                        scale,
                        m,
                        ld,
                        p0: 13,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells,
                        kv_len: 16,
                        splits: 1,
                        sink_tokens: 4,
                        apply_inverse_out: true,
                        q_rotated: false,
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut b1 = vec![0u8; d_out.bytes()];
                let mut b2 = vec![0u8; d_out_pf.bytes()];
                ctx.download(&d_out, &mut b1).unwrap();
                ctx.download(&d_out_pf, &mut b2).unwrap();
                let o1 = bytes_to_f32(&b1);
                let o2 = bytes_to_f32(&b2);
                let mut max_abs = 0.0f32;
                let mut sq_err = 0.0f64;
                let mut sq_ref = 0.0f64;
                for (&x, &y) in o1.iter().zip(o2.iter()) {
                    assert!(
                        x.is_finite() && y.is_finite(),
                        "{label}: non-finite on degenerate input"
                    );
                    max_abs = max_abs.max((x - y).abs());
                    let d = (x - y) as f64;
                    sq_err += d * d;
                    sq_ref += (x as f64) * (x as f64);
                }
                let rel_l2 = (sq_err / sq_ref.max(1e-30)).sqrt();
                println!(
                    "[phase_c_s3_degen] {label:24} m={m} decode_vs_prefill max_abs={max_abs:.3e} rel_l2={rel_l2:.3e}"
                );
                assert!(
                    rel_l2 < 3e-3,
                    "{label}: decode vs WMMA prefill mismatch rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}"
                );
            }

            // OOB device pos_ptr sets status_ptr = 1 cleanly without illegal memory access.
            let d_oob_pos = ctx.upload(&(cells as i32).to_le_bytes()).unwrap();
            let d_oob_status = ctx.upload(&0i32.to_le_bytes()).unwrap();
            let kb = PackedKvBuffers::allocate(
                &ctx,
                KvPackedPlaneMode::Int4SymG32,
                n_kv_head,
                cells,
                head_dim,
            )
            .unwrap();
            let vb = PackedKvBuffers::allocate(
                &ctx,
                KvPackedPlaneMode::Int4SymG32,
                n_kv_head,
                cells,
                head_dim,
            )
            .unwrap();
            ctx.kv_packed_pack(
                &stream,
                KvPackedPackCall {
                    k: d_k.range(0, n_kv_head * head_dim * 4).unwrap(),
                    v: d_v.range(0, n_kv_head * head_dim * 4).unwrap(),
                    k_plane: kb.as_plane().unwrap(),
                    v_plane: vb.as_plane().unwrap(),
                    k_sink: None,
                    v_sink: None,
                    pos_ptr: Some(d_oob_pos.range(0, 4).unwrap()),
                    status_ptr: Some(d_oob_status.range(0, 4).unwrap()),
                    sign_seed: HADAMARD_SKIP_SEED,
                    pos0: 0,
                    rows: 1,
                    n_kv_head,
                    head_dim,
                    cells,
                    sink_tokens: 0,
                },
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut st_bytes = [0u8; 4];
            ctx.download(&d_oob_status, &mut st_bytes).unwrap();
            assert_eq!(
                i32::from_le_bytes(st_bytes),
                1,
                "OOB device pos_ptr must set status=1"
            );
        }

        // 3. Pooled `SlotTable` batched multi-sequence decode parity (3 heterogeneous-length
        //    sequences in one `kv_packed_pack_slots` + `attn_packed_decode_slots` launch vs
        //    serial single-sequence `kv_packed_pack` + `attn_packed_decode`, bit-exact `0.0`).
        {
            use crate::kernels::cuda::resident::step_params::StepParams;
            let (n_head, n_kv_head, head_dim) = (16usize, 2usize, 256usize);
            let ld = 2 * n_head * head_dim + 2 * n_kv_head * head_dim;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let splits = 4usize;
            let slot_cases = [
                (
                    "slot_int4_g32_dh_s4",
                    KvPackedPlaneMode::Int4SymG32,
                    KvPackedPlaneMode::Int4SymG32,
                    KvTransformMeta::FWHT_D256_SINK4_F16.layer_seed(0),
                    4usize,
                ),
                (
                    "slot_int6_g32_dh",
                    KvPackedPlaneMode::Int6SymG32,
                    KvPackedPlaneMode::Int6SymG32,
                    KvTransformMeta::FWHT_Q8_D256.layer_seed(1),
                    0usize,
                ),
                (
                    "slot_k8v4_sym_dh",
                    KvPackedPlaneMode::Int8SymG32,
                    KvPackedPlaneMode::Int4SymG32,
                    KvTransformMeta::FWHT_Q8_D256.layer_seed(2),
                    0usize,
                ),
            ];
            let seq_specs: &[(usize, usize)] = &[(24, 11), (40, 29), (32, 3)];
            for &(label, k_mode, v_mode, sign_seed, sink_tokens) in &slot_cases {
                let m = seq_specs.len();
                let mut k_bufs = Vec::with_capacity(m);
                let mut v_bufs = Vec::with_capacity(m);
                let mut ks_bufs = Vec::with_capacity(m);
                let mut vs_bufs = Vec::with_capacity(m);
                let mut p_bufs = Vec::with_capacity(m);
                let mut q_all = Vec::with_capacity(m * n_head * head_dim);
                let mut k_new_all = Vec::with_capacity(m * n_kv_head * head_dim);
                let mut v_new_all = Vec::with_capacity(m * n_kv_head * head_dim);
                let mut proj_all = Vec::with_capacity(m * ld);
                let mut ref_outs = Vec::with_capacity(m * n_head * head_dim);

                let d_part_1 = ctx
                    .allocate(attn_packed_part_bytes_for(1, n_head, splits, head_dim).unwrap())
                    .unwrap();
                let d_out_1 = ctx.allocate(n_head * head_dim * 4).unwrap();
                let sbytes = if sink_tokens > 0 {
                    sink_sidecar_plane_bytes(n_kv_head, sink_tokens, head_dim).unwrap()
                } else {
                    0
                };

                for (si, &(cells, pos)) in seq_specs.iter().enumerate() {
                    let kb_ref =
                        PackedKvBuffers::allocate(&ctx, k_mode, n_kv_head, cells, head_dim)
                            .unwrap();
                    let vb_ref =
                        PackedKvBuffers::allocate(&ctx, v_mode, n_kv_head, cells, head_dim)
                            .unwrap();
                    let kb_bat =
                        PackedKvBuffers::allocate(&ctx, k_mode, n_kv_head, cells, head_dim)
                            .unwrap();
                    let vb_bat =
                        PackedKvBuffers::allocate(&ctx, v_mode, n_kv_head, cells, head_dim)
                            .unwrap();
                    let ks_ref = (sbytes > 0).then(|| ctx.allocate(sbytes).unwrap());
                    let vs_ref = (sbytes > 0).then(|| ctx.allocate(sbytes).unwrap());
                    let ks_bat = (sbytes > 0).then(|| ctx.allocate(sbytes).unwrap());
                    let vs_bat = (sbytes > 0).then(|| ctx.allocate(sbytes).unwrap());

                    let k_pre = synth_vec(pos * n_kv_head * head_dim, 0x3100 + si as u64);
                    let v_pre = synth_vec(pos * n_kv_head * head_dim, 0x3200 + si as u64);
                    let d_k_pre = ctx.upload(&f32_slice_to_bytes(&k_pre)).unwrap();
                    let d_v_pre = ctx.upload(&f32_slice_to_bytes(&v_pre)).unwrap();
                    for (kb, vb, ks, vs) in [
                        (&kb_ref, &vb_ref, &ks_ref, &vs_ref),
                        (&kb_bat, &vb_bat, &ks_bat, &vs_bat),
                    ] {
                        ctx.kv_packed_pack(
                            &stream,
                            KvPackedPackCall {
                                k: d_k_pre.range(0, d_k_pre.bytes()).unwrap(),
                                v: d_v_pre.range(0, d_v_pre.bytes()).unwrap(),
                                k_plane: kb.as_plane().unwrap(),
                                v_plane: vb.as_plane().unwrap(),
                                k_sink: ks.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                                v_sink: vs.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                                pos_ptr: None,
                                status_ptr: None,
                                sign_seed,
                                pos0: 0,
                                rows: pos,
                                n_kv_head,
                                head_dim,
                                cells,
                                sink_tokens,
                            },
                        )
                        .unwrap();
                    }

                    let q_row = synth_vec(n_head * head_dim, 0x3300 + si as u64);
                    let k_row = synth_vec(n_kv_head * head_dim, 0x3400 + si as u64);
                    let v_row = synth_vec(n_kv_head * head_dim, 0x3500 + si as u64);
                    let proj_row = synth_vec(ld, 0x3600 + si as u64);
                    q_all.extend_from_slice(&q_row);
                    k_new_all.extend_from_slice(&k_row);
                    v_new_all.extend_from_slice(&v_row);
                    proj_all.extend_from_slice(&proj_row);

                    let d_q1 = ctx.upload(&f32_slice_to_bytes(&q_row)).unwrap();
                    let d_k1 = ctx.upload(&f32_slice_to_bytes(&k_row)).unwrap();
                    let d_v1 = ctx.upload(&f32_slice_to_bytes(&v_row)).unwrap();
                    let d_p1 = ctx.upload(&f32_slice_to_bytes(&proj_row)).unwrap();
                    ctx.kv_packed_pack(
                        &stream,
                        KvPackedPackCall {
                            k: d_k1.range(0, d_k1.bytes()).unwrap(),
                            v: d_v1.range(0, d_v1.bytes()).unwrap(),
                            k_plane: kb_ref.as_plane().unwrap(),
                            v_plane: vb_ref.as_plane().unwrap(),
                            k_sink: ks_ref.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                            v_sink: vs_ref.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                            pos_ptr: None,
                            status_ptr: None,
                            sign_seed,
                            pos0: pos,
                            rows: 1,
                            n_kv_head,
                            head_dim,
                            cells,
                            sink_tokens,
                        },
                    )
                    .unwrap();
                    ctx.attn_packed_decode(
                        &stream,
                        AttnPackedDecodeCall {
                            q: d_q1.range(0, d_q1.bytes()).unwrap(),
                            k_plane: kb_ref.as_plane().unwrap(),
                            v_plane: vb_ref.as_plane().unwrap(),
                            k_sink: ks_ref.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                            v_sink: vs_ref.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                            part: d_part_1.range(0, d_part_1.bytes()).unwrap(),
                            out: d_out_1.range(0, d_out_1.bytes()).unwrap(),
                            kv_len_ptr: None,
                            proj: Some(d_p1.range(0, d_p1.bytes()).unwrap()),
                            learned_sinks: None,
                            sign_seed,
                            scale,
                            m: 1,
                            ld,
                            n_head,
                            n_kv_head,
                            head_dim,
                            cells,
                            kv_len: pos + 1,
                            splits,
                            sink_tokens,
                            apply_inverse_out: true,
                        },
                    )
                    .unwrap();
                    stream.synchronize().unwrap();
                    let mut raw1 = vec![0u8; d_out_1.bytes()];
                    ctx.download(&d_out_1, &mut raw1).unwrap();
                    ref_outs.extend_from_slice(&bytes_to_f32(&raw1));

                    let sp = StepParams::new(0, pos as i32).unwrap();
                    p_bufs.push(ctx.upload(&sp.to_bytes()).unwrap());
                    k_bufs.push(kb_bat);
                    v_bufs.push(vb_bat);
                    ks_bufs.push(ks_bat);
                    vs_bufs.push(vs_bat);
                }

                let d_q_all = ctx.upload(&f32_slice_to_bytes(&q_all)).unwrap();
                let d_k_all = ctx.upload(&f32_slice_to_bytes(&k_new_all)).unwrap();
                let d_v_all = ctx.upload(&f32_slice_to_bytes(&v_new_all)).unwrap();
                let d_proj_all = ctx.upload(&f32_slice_to_bytes(&proj_all)).unwrap();
                let d_part_m = ctx
                    .allocate(attn_packed_part_bytes_for(m, n_head, splits, head_dim).unwrap())
                    .unwrap();
                let d_out_m = ctx.allocate(m * n_head * head_dim * 4).unwrap();
                let d_st = ctx.allocate(kv_packed_slot_table_bytes(m)).unwrap();

                let entries: Vec<KvPackedSlotEntry<'_>> = (0..m)
                    .map(|si| KvPackedSlotEntry {
                        k_plane: k_bufs[si].as_plane().unwrap(),
                        v_plane: v_bufs[si].as_plane().unwrap(),
                        k_sink: ks_bufs[si].as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        v_sink: vs_bufs[si].as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        params: p_bufs[si].range(0, STEP_PARAMS_BYTES).unwrap(),
                        cells: seq_specs[si].0,
                    })
                    .collect();
                ctx.upload_kv_packed_slot_table(
                    &stream,
                    &d_st,
                    &entries,
                    n_kv_head,
                    head_dim,
                    sink_tokens,
                )
                .unwrap();
                ctx.kv_packed_pack_slots(
                    &stream,
                    KvPackedPackSlotsCall {
                        k: d_k_all.range(0, d_k_all.bytes()).unwrap(),
                        v: d_v_all.range(0, d_v_all.bytes()).unwrap(),
                        slot_table: d_st.range(0, d_st.bytes()).unwrap(),
                        k_mode,
                        v_mode,
                        sign_seed,
                        rows: m,
                        n_kv_head,
                        head_dim,
                        sink_tokens,
                    },
                )
                .unwrap();
                ctx.attn_packed_decode_slots(
                    &stream,
                    AttnPackedDecodeSlotsCall {
                        q: d_q_all.range(0, d_q_all.bytes()).unwrap(),
                        slot_table: d_st.range(0, d_st.bytes()).unwrap(),
                        part: d_part_m.range(0, d_part_m.bytes()).unwrap(),
                        out: d_out_m.range(0, d_out_m.bytes()).unwrap(),
                        proj: Some(d_proj_all.range(0, d_proj_all.bytes()).unwrap()),
                        learned_sinks: None,
                        k_mode,
                        v_mode,
                        sign_seed,
                        scale,
                        m,
                        ld,
                        n_head,
                        n_kv_head,
                        head_dim,
                        splits,
                        sink_tokens,
                        apply_inverse_out: true,
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut raw_m = vec![0u8; d_out_m.bytes()];
                ctx.download(&d_out_m, &mut raw_m).unwrap();
                let got_m = bytes_to_f32(&raw_m);
                let mut max_abs = 0.0f32;
                for (&a, &b) in got_m.iter().zip(ref_outs.iter()) {
                    max_abs = max_abs.max((a - b).abs());
                }
                println!("[phase_c_s3_slot_table] {label:22} m={m} max_abs={max_abs:.3e}");
                assert_eq!(
                    max_abs, 0.0,
                    "{label}: pooled SlotTable output must match serial single-seq bit-for-bit"
                );
            }
        }
        testkit::record_gpu_passed(
            "phase_c_s2_prefill_multirow_gate_device_ptrs_and_degenerate_parity",
        );
    }

    #[test]
    fn phase_c_packed_kv_decode_bandwidth_benchmark_vs_q8_peak() {
        if !testkit::device_present("phase_c_packed_kv_bench") {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");

        let n_head = 16usize;
        let n_kv_head = 2usize;
        let head_dim = 256usize;
        let kv_len = 32_768usize;
        let cells = kv_len;
        // 82 splits * 2 kv_heads = 164 blocks = exact 2 blocks/SM across RTX 3090's 82 SMs.
        let splits = 82usize;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let iters = 40usize;
        // >= 1.0 s measurement windows per arm after 500 ms GPU clock stabilization pre-warm.
        let energy_iters = 16_000usize;

        let q_host = synth_vec(n_head * head_dim, 0x9911);
        let d_q = ctx.upload(&f32_slice_to_bytes(&q_host)).unwrap();
        let d_out = ctx.allocate(n_head * head_dim * 4).unwrap();

        let q8_code_b = n_kv_head * cells * head_dim;
        let q8_scale_b = n_kv_head * cells * (head_dim / 32) * 2;
        let d_k8 = ctx.allocate(q8_code_b).unwrap();
        let d_ks8 = ctx.allocate(q8_scale_b).unwrap();
        let d_v8 = ctx.allocate(q8_code_b).unwrap();
        let d_vs8 = ctx.allocate(q8_scale_b).unwrap();
        let chunk_vals = synth_vec(64 * n_kv_head * head_dim, 0x7777);
        let d_k_in = ctx.upload(&f32_slice_to_bytes(&chunk_vals)).unwrap();
        let d_v_in = ctx.upload(&f32_slice_to_bytes(&chunk_vals)).unwrap();
        let e0 = ctx.event_timing().unwrap();
        let e1 = ctx.event_timing().unwrap();
        stream.synchronize().unwrap();
        stream.record_timing(&e0).unwrap();
        for p in (0..kv_len).step_by(64) {
            ctx.kv8_chunk(
                &stream,
                Kv8Shape::linear(64, n_kv_head, head_dim, cells, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: d_k_in.range(0, d_k_in.bytes()).unwrap(),
                    v: d_v_in.range(0, d_v_in.bytes()).unwrap(),
                    k_codes: d_k8.range(0, d_k8.bytes()).unwrap(),
                    k_scales: d_ks8.range(0, d_ks8.bytes()).unwrap(),
                    v_codes: d_v8.range(0, d_v8.bytes()).unwrap(),
                    v_scales: d_vs8.range(0, d_vs8.bytes()).unwrap(),
                },
                p,
            )
            .unwrap();
        }
        stream.record_timing(&e1).unwrap();
        stream.synchronize().unwrap();
        let q8_pack_ms = e0.elapsed_ms_since(&e1).unwrap() as f64;
        let q8_pack_us_per_64 = q8_pack_ms * 1000.0 / ((kv_len / 64) as f64);
        let q8_pack_tok_s = (kv_len as f64) / (q8_pack_ms * 1e-3);
        let d_kv_len = ctx.upload(&(kv_len as i32).to_le_bytes()).unwrap();
        let q8_part_b = attn_q8_part_bytes(1, n_kv_head, head_dim, splits).unwrap();
        let d_q8_part = ctx.allocate(q8_part_b).unwrap();
        let q8_shape = AttnQ8Shape {
            m: 1,
            n_head,
            n_kv_head,
            head_dim,
            cells,
            ld: 0,
        };
        let q8_split = AttnSplit {
            max_splits: splits,
            min_keys: 256,
        };
        for _ in 0..5 {
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: q8_shape,
                    span: AttnSpan::FULL,
                    split: q8_split,
                    scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    proj: None,
                    k_codes: d_k8.range(0, d_k8.bytes()).unwrap(),
                    k_scales: d_ks8.range(0, d_ks8.bytes()).unwrap(),
                    v_codes: d_v8.range(0, d_v8.bytes()).unwrap(),
                    v_scales: d_vs8.range(0, d_vs8.bytes()).unwrap(),
                    kv_len: d_kv_len.range(0, 4).unwrap(),
                    part: d_q8_part.range(0, d_q8_part.bytes()).unwrap(),
                    out: d_out.range(0, d_out.bytes()).unwrap(),
                },
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        stream.record_timing(&e0).unwrap();
        for _ in 0..iters {
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: q8_shape,
                    span: AttnSpan::FULL,
                    split: q8_split,
                    scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    proj: None,
                    k_codes: d_k8.range(0, d_k8.bytes()).unwrap(),
                    k_scales: d_ks8.range(0, d_ks8.bytes()).unwrap(),
                    v_codes: d_v8.range(0, d_v8.bytes()).unwrap(),
                    v_scales: d_vs8.range(0, d_vs8.bytes()).unwrap(),
                    kv_len: d_kv_len.range(0, 4).unwrap(),
                    part: d_q8_part.range(0, d_q8_part.bytes()).unwrap(),
                    out: d_out.range(0, d_out.bytes()).unwrap(),
                },
            )
            .unwrap();
        }
        stream.record_timing(&e1).unwrap();
        stream.synchronize().unwrap();
        let q8_us = (e0.elapsed_ms_since(&e1).unwrap() as f64) * 1000.0 / (iters as f64);
        let q8_bytes = (2 * (q8_code_b + q8_scale_b)) as f64;
        let q8_gbps = q8_bytes / (q8_us * 1e3);
        println!(
            "[phase_c_bench T=32768 D=256 G=8 splits={splits}] int8_g32_peak   | bytes={:.2} MiB | lat={q8_us:.1} us | bw={q8_gbps:.1} GB/s | pack64={q8_pack_us_per_64:.1} us ({:.1}M tok/s)",
            q8_bytes / (1024.0 * 1024.0),
            q8_pack_tok_s / 1e6
        );
        // Pre-warm GPU clocks to steady P0 (~500 ms) BEFORE any energy measurement so the first
        // arm never samples a cold-start power ramp.
        for _ in 0..8000 {
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: q8_shape,
                    span: AttnSpan::FULL,
                    split: q8_split,
                    scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    proj: None,
                    k_codes: d_k8.range(0, d_k8.bytes()).unwrap(),
                    k_scales: d_ks8.range(0, d_ks8.bytes()).unwrap(),
                    v_codes: d_v8.range(0, d_v8.bytes()).unwrap(),
                    v_scales: d_vs8.range(0, d_vs8.bytes()).unwrap(),
                    kv_len: d_kv_len.range(0, 4).unwrap(),
                    part: d_q8_part.range(0, d_q8_part.bytes()).unwrap(),
                    out: d_out.range(0, d_out.bytes()).unwrap(),
                },
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        // Forward-pass warmed energy sample for int8_g32_peak (counterbalanced reverse pass below).
        stream.record_timing(&e0).unwrap();
        for _ in 0..energy_iters {
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: q8_shape,
                    span: AttnSpan::FULL,
                    split: q8_split,
                    scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    proj: None,
                    k_codes: d_k8.range(0, d_k8.bytes()).unwrap(),
                    k_scales: d_ks8.range(0, d_ks8.bytes()).unwrap(),
                    v_codes: d_v8.range(0, d_v8.bytes()).unwrap(),
                    v_scales: d_vs8.range(0, d_vs8.bytes()).unwrap(),
                    kv_len: d_kv_len.range(0, 4).unwrap(),
                    part: d_q8_part.range(0, d_q8_part.bytes()).unwrap(),
                    out: d_out.range(0, d_out.bytes()).unwrap(),
                },
            )
            .unwrap();
        }
        stream.record_timing(&e1).unwrap();
        let w_q8_fwd = sample_window_power_watts();
        stream.synchronize().unwrap();
        let q8_fwd_ms = e0.elapsed_ms_since(&e1).unwrap() as f64;
        if let Some(w) = w_q8_fwd {
            let mj = w * q8_fwd_ms / (energy_iters as f64);
            println!(
                "[phase_c_energy_fwd T=32768 D=256 G=8] int8_g32_peak   | power={w:.1} W | span={q8_fwd_ms:.1} ms | energy={mj:.3} mJ/layer-step"
            );
        }
        // Matched Hadamard Q8 peak baseline (`attn_decode_q8_hadamard`).
        let q8_dh_seed = KvTransformMeta::FWHT_Q8_D256.layer_seed(0);
        for _ in 0..5 {
            ctx.attn_decode_q8_hadamard(
                &stream,
                AttnDecodeQ8Call {
                    shape: q8_shape,
                    span: AttnSpan::FULL,
                    split: q8_split,
                    scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    proj: None,
                    k_codes: d_k8.range(0, d_k8.bytes()).unwrap(),
                    k_scales: d_ks8.range(0, d_ks8.bytes()).unwrap(),
                    v_codes: d_v8.range(0, d_v8.bytes()).unwrap(),
                    v_scales: d_vs8.range(0, d_vs8.bytes()).unwrap(),
                    kv_len: d_kv_len.range(0, 4).unwrap(),
                    part: d_q8_part.range(0, d_q8_part.bytes()).unwrap(),
                    out: d_out.range(0, d_out.bytes()).unwrap(),
                },
                q8_dh_seed,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        stream.record_timing(&e0).unwrap();
        for _ in 0..iters {
            ctx.attn_decode_q8_hadamard(
                &stream,
                AttnDecodeQ8Call {
                    shape: q8_shape,
                    span: AttnSpan::FULL,
                    split: q8_split,
                    scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    proj: None,
                    k_codes: d_k8.range(0, d_k8.bytes()).unwrap(),
                    k_scales: d_ks8.range(0, d_ks8.bytes()).unwrap(),
                    v_codes: d_v8.range(0, d_v8.bytes()).unwrap(),
                    v_scales: d_vs8.range(0, d_vs8.bytes()).unwrap(),
                    kv_len: d_kv_len.range(0, 4).unwrap(),
                    part: d_q8_part.range(0, d_q8_part.bytes()).unwrap(),
                    out: d_out.range(0, d_out.bytes()).unwrap(),
                },
                q8_dh_seed,
            )
            .unwrap();
        }
        stream.record_timing(&e1).unwrap();
        stream.synchronize().unwrap();
        let q8_dh_us = (e0.elapsed_ms_since(&e1).unwrap() as f64) * 1000.0 / (iters as f64);
        let q8_dh_gbps = q8_bytes / (q8_dh_us * 1e3);
        println!(
            "[phase_c_bench T=32768 D=256 G=8 splits={splits}] int8_g32_dh_pk  | bytes={:.2} MiB | lat={q8_dh_us:.1} us | bw={q8_dh_gbps:.1} GB/s",
            q8_bytes / (1024.0 * 1024.0)
        );
        stream.record_timing(&e0).unwrap();
        for _ in 0..energy_iters {
            ctx.attn_decode_q8_hadamard(
                &stream,
                AttnDecodeQ8Call {
                    shape: q8_shape,
                    span: AttnSpan::FULL,
                    split: q8_split,
                    scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    proj: None,
                    k_codes: d_k8.range(0, d_k8.bytes()).unwrap(),
                    k_scales: d_ks8.range(0, d_ks8.bytes()).unwrap(),
                    v_codes: d_v8.range(0, d_v8.bytes()).unwrap(),
                    v_scales: d_vs8.range(0, d_vs8.bytes()).unwrap(),
                    kv_len: d_kv_len.range(0, 4).unwrap(),
                    part: d_q8_part.range(0, d_q8_part.bytes()).unwrap(),
                    out: d_out.range(0, d_out.bytes()).unwrap(),
                },
                q8_dh_seed,
            )
            .unwrap();
        }
        stream.record_timing(&e1).unwrap();
        let w_q8_dh = sample_window_power_watts();
        stream.synchronize().unwrap();
        if let Some(w) = w_q8_dh {
            let ms = e0.elapsed_ms_since(&e1).unwrap() as f64;
            let mj = w * ms / (energy_iters as f64);
            println!(
                "[phase_c_energy_fwd T=32768 D=256 G=8] int8_g32_dh_pk  | power={w:.1} W | span={ms:.1} ms | energy={mj:.3} mJ/layer-step"
            );
        }

        let part_b = attn_packed_part_bytes(n_head, splits, head_dim).unwrap();
        let d_part = ctx.allocate(part_b).unwrap();
        let d_ksink = ctx
            .allocate(sink_sidecar_plane_bytes(n_kv_head, 4, head_dim).unwrap())
            .unwrap();
        let d_vsink = ctx
            .allocate(sink_sidecar_plane_bytes(n_kv_head, 4, head_dim).unwrap())
            .unwrap();

        let bench_cases: &[(&str, KvPackedPlaneMode, KvPackedPlaneMode, u64, usize)] = &[
            (
                "int4_g32_plain",
                KvPackedPlaneMode::Int4SymG32,
                KvPackedPlaneMode::Int4SymG32,
                HADAMARD_SKIP_SEED,
                0,
            ),
            (
                "int4_g32_dh_s4",
                KvPackedPlaneMode::Int4SymG32,
                KvPackedPlaneMode::Int4SymG32,
                KvTransformMeta::FWHT_D256_SINK4_F16.layer_seed(0),
                4,
            ),
            (
                "int4_g64_plain",
                KvPackedPlaneMode::Int4SymG64,
                KvPackedPlaneMode::Int4SymG64,
                HADAMARD_SKIP_SEED,
                0,
            ),
            (
                "int4_g64_dh_s4",
                KvPackedPlaneMode::Int4SymG64,
                KvPackedPlaneMode::Int4SymG64,
                KvTransformMeta::FWHT_D256_SINK4_F16.layer_seed(0),
                4,
            ),
            (
                "int4_asym_h_s4",
                KvPackedPlaneMode::Int4AsymG32,
                KvPackedPlaneMode::Int4AsymG32,
                0,
                4,
            ),
            (
                "int6_g32_plain",
                KvPackedPlaneMode::Int6SymG32,
                KvPackedPlaneMode::Int6SymG32,
                HADAMARD_SKIP_SEED,
                0,
            ),
            (
                "int6_g32_dh",
                KvPackedPlaneMode::Int6SymG32,
                KvPackedPlaneMode::Int6SymG32,
                KvTransformMeta::FWHT_Q8_D256.layer_seed(0),
                0,
            ),
            (
                "int5_g32_dh",
                KvPackedPlaneMode::Int5SymG32,
                KvPackedPlaneMode::Int5SymG32,
                KvTransformMeta::FWHT_Q8_D256.layer_seed(0),
                0,
            ),
            (
                "k8v4_sym_dh",
                KvPackedPlaneMode::Int8SymG32,
                KvPackedPlaneMode::Int4SymG32,
                KvTransformMeta::FWHT_Q8_D256.layer_seed(0),
                0,
            ),
            (
                "k8v4_asym_h",
                KvPackedPlaneMode::Int8SymG32,
                KvPackedPlaneMode::Int4AsymG32,
                0,
                0,
            ),
        ];

        for &(label, km, vm, seed, sinks) in bench_cases {
            let kb = PackedKvBuffers::allocate(&ctx, km, n_kv_head, cells, head_dim).unwrap();
            let vb = PackedKvBuffers::allocate(&ctx, vm, n_kv_head, cells, head_dim).unwrap();
            stream.synchronize().unwrap();
            stream.record_timing(&e0).unwrap();
            for p in (0..kv_len).step_by(64) {
                ctx.kv_packed_pack(
                    &stream,
                    KvPackedPackCall {
                        k: d_k_in.range(0, d_k_in.bytes()).unwrap(),
                        v: d_v_in.range(0, d_v_in.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: (sinks > 0).then(|| d_ksink.range(0, d_ksink.bytes()).unwrap()),
                        v_sink: (sinks > 0).then(|| d_vsink.range(0, d_vsink.bytes()).unwrap()),
                        pos_ptr: None,
                        status_ptr: None,
                        sign_seed: seed,
                        pos0: p,
                        rows: 64,
                        n_kv_head,
                        head_dim,
                        cells,
                        sink_tokens: sinks,
                    },
                )
                .unwrap();
            }
            stream.record_timing(&e1).unwrap();
            stream.synchronize().unwrap();
            let pack_ms = e0.elapsed_ms_since(&e1).unwrap() as f64;
            let pack_us_64 = pack_ms * 1000.0 / ((kv_len / 64) as f64);
            let pack_tok_s = (kv_len as f64) / (pack_ms * 1e-3);
            for _ in 0..5 {
                ctx.attn_packed_decode(
                    &stream,
                    AttnPackedDecodeCall {
                        q: d_q.range(0, d_q.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: (sinks > 0).then(|| d_ksink.range(0, d_ksink.bytes()).unwrap()),
                        v_sink: (sinks > 0).then(|| d_vsink.range(0, d_vsink.bytes()).unwrap()),
                        part: d_part.range(0, d_part.bytes()).unwrap(),
                        out: d_out.range(0, d_out.bytes()).unwrap(),
                        kv_len_ptr: None,
                        proj: None,
                        learned_sinks: None,
                        sign_seed: seed,
                        scale,
                        m: 1,
                        ld: 0,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells,
                        kv_len,
                        splits,
                        sink_tokens: sinks,
                        apply_inverse_out: true,
                    },
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            stream.record_timing(&e0).unwrap();
            for _ in 0..iters {
                ctx.attn_packed_decode(
                    &stream,
                    AttnPackedDecodeCall {
                        q: d_q.range(0, d_q.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: (sinks > 0).then(|| d_ksink.range(0, d_ksink.bytes()).unwrap()),
                        v_sink: (sinks > 0).then(|| d_vsink.range(0, d_vsink.bytes()).unwrap()),
                        part: d_part.range(0, d_part.bytes()).unwrap(),
                        out: d_out.range(0, d_out.bytes()).unwrap(),
                        kv_len_ptr: None,
                        proj: None,
                        learned_sinks: None,
                        sign_seed: seed,
                        scale,
                        m: 1,
                        ld: 0,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells,
                        kv_len,
                        splits,
                        sink_tokens: sinks,
                        apply_inverse_out: true,
                    },
                )
                .unwrap();
            }
            stream.record_timing(&e1).unwrap();
            stream.synchronize().unwrap();
            let us = (e0.elapsed_ms_since(&e1).unwrap() as f64) * 1000.0 / (iters as f64);
            let total_b = (kb.total_bytes + vb.total_bytes) as f64;
            let gbps = total_b / (us * 1e3);
            let speedup = q8_us / us;
            println!(
                "[phase_c_bench T=32768 D=256 G=8 splits={splits}] {label:15} | bytes={:.2} MiB ({:+.1}%) | lat={us:.1} us ({speedup:.2}x vs Q8) | bw={gbps:.1} GB/s | pack64={pack_us_64:.1} us ({:.1}M tok/s)",
                total_b / (1024.0 * 1024.0),
                (total_b / q8_bytes - 1.0) * 100.0,
                pack_tok_s / 1e6
            );
            if matches!(
                label,
                "int4_g32_plain"
                    | "int4_g32_dh_s4"
                    | "int4_g64_dh_s4"
                    | "int6_g32_dh"
                    | "k8v4_sym_dh"
            ) {
                stream.record_timing(&e0).unwrap();
                for _ in 0..energy_iters {
                    ctx.attn_packed_decode(
                        &stream,
                        AttnPackedDecodeCall {
                            q: d_q.range(0, d_q.bytes()).unwrap(),
                            k_plane: kb.as_plane().unwrap(),
                            v_plane: vb.as_plane().unwrap(),
                            k_sink: (sinks > 0).then(|| d_ksink.range(0, d_ksink.bytes()).unwrap()),
                            v_sink: (sinks > 0).then(|| d_vsink.range(0, d_vsink.bytes()).unwrap()),
                            part: d_part.range(0, d_part.bytes()).unwrap(),
                            out: d_out.range(0, d_out.bytes()).unwrap(),
                            kv_len_ptr: None,
                            proj: None,
                            learned_sinks: None,
                            sign_seed: seed,
                            scale,
                            m: 1,
                            ld: 0,
                            n_head,
                            n_kv_head,
                            head_dim,
                            cells,
                            kv_len,
                            splits,
                            sink_tokens: sinks,
                            apply_inverse_out: true,
                        },
                    )
                    .unwrap();
                }
                stream.record_timing(&e1).unwrap();
                let w_mode = sample_window_power_watts();
                stream.synchronize().unwrap();
                if let Some(w) = w_mode {
                    let ms = e0.elapsed_ms_since(&e1).unwrap() as f64;
                    let mj = w * ms / (energy_iters as f64);
                    println!(
                        "[phase_c_energy_fwd T=32768 D=256 G=8] {label:15} | power={w:.1} W | span={ms:.1} ms | energy={mj:.3} mJ/layer-step"
                    );
                }
            }
        }
        // Counterbalanced reverse pass (Q8 DH then Q8 plain) to verify zero thermal/clock drift.
        for &(rev_label, use_dh) in &[("int8_g32_dh_pk", true), ("int8_g32_peak", false)] {
            stream.record_timing(&e0).unwrap();
            for _ in 0..energy_iters {
                let call = AttnDecodeQ8Call {
                    shape: q8_shape,
                    span: AttnSpan::FULL,
                    split: q8_split,
                    scale,
                    q: d_q.range(0, d_q.bytes()).unwrap(),
                    proj: None,
                    k_codes: d_k8.range(0, d_k8.bytes()).unwrap(),
                    k_scales: d_ks8.range(0, d_ks8.bytes()).unwrap(),
                    v_codes: d_v8.range(0, d_v8.bytes()).unwrap(),
                    v_scales: d_vs8.range(0, d_vs8.bytes()).unwrap(),
                    kv_len: d_kv_len.range(0, 4).unwrap(),
                    part: d_q8_part.range(0, d_q8_part.bytes()).unwrap(),
                    out: d_out.range(0, d_out.bytes()).unwrap(),
                };
                if use_dh {
                    ctx.attn_decode_q8_hadamard(&stream, call, q8_dh_seed)
                        .unwrap();
                } else {
                    ctx.attn_decode_q8(&stream, call).unwrap();
                }
            }
            stream.record_timing(&e1).unwrap();
            let w_rev = sample_window_power_watts();
            stream.synchronize().unwrap();
            if let Some(w) = w_rev {
                let ms = e0.elapsed_ms_since(&e1).unwrap() as f64;
                let mj = w * ms / (energy_iters as f64);
                println!(
                    "[phase_c_energy_rev T=32768 D=256 G=8] {rev_label:15} | power={w:.1} W | span={ms:.1} ms | energy={mj:.3} mJ/layer-step"
                );
            }
        }
        drop((d_k8, d_ks8, d_v8, d_vs8, d_q8_part));
        // MiniCPM5 geometry (D=128, G=16, n_head=32, n_kv_head=2) at T=32768.
        let m_n_head = 32usize;
        let m_n_kv = 2usize;
        let m_d = 128usize;
        let m_scale = 1.0 / (m_d as f32).sqrt();
        let d_mq = ctx
            .upload(&f32_slice_to_bytes(&synth_vec(m_n_head * m_d, 0x5511)))
            .unwrap();
        let d_mout = ctx.allocate(m_n_head * m_d * 4).unwrap();
        let d_mpart = ctx
            .allocate(attn_packed_part_bytes(m_n_head, splits, m_d).unwrap())
            .unwrap();
        let d_mksink = ctx
            .allocate(sink_sidecar_plane_bytes(m_n_kv, 4, m_d).unwrap())
            .unwrap();
        let d_mvsink = ctx
            .allocate(sink_sidecar_plane_bytes(m_n_kv, 4, m_d).unwrap())
            .unwrap();
        let m_chunk = synth_vec(64 * m_n_kv * m_d, 0x3311);
        let d_mk_in = ctx.upload(&f32_slice_to_bytes(&m_chunk)).unwrap();
        let d_mv_in = ctx.upload(&f32_slice_to_bytes(&m_chunk)).unwrap();
        let m_q8_bytes = (m_n_kv * cells * 272) as f64;
        println!(
            "[phase_c_bench T=32768 D=128 G=16 splits={splits}] int8_q8_peak_ref| bytes=17.00 MiB (ref MiniCPM5 2026-12-09-convergence.md: avg=61.2 us, min=56.5 us, bw=291.2 GB/s)"
        );
        for &(label, km, vm, seed, sinks) in &[
            (
                "int4_g32_plain",
                KvPackedPlaneMode::Int4SymG32,
                KvPackedPlaneMode::Int4SymG32,
                HADAMARD_SKIP_SEED,
                0usize,
            ),
            (
                "int4_g32_dh_s4",
                KvPackedPlaneMode::Int4SymG32,
                KvPackedPlaneMode::Int4SymG32,
                KvTransformMeta::FWHT_Q8_D128_SINK4_F16.layer_seed(0),
                4usize,
            ),
            (
                "int4_g64_dh_s4",
                KvPackedPlaneMode::Int4SymG64,
                KvPackedPlaneMode::Int4SymG64,
                KvTransformMeta::FWHT_Q8_D128_SINK4_F16.layer_seed(0),
                4usize,
            ),
            (
                "int6_g32_dh",
                KvPackedPlaneMode::Int6SymG32,
                KvPackedPlaneMode::Int6SymG32,
                KvTransformMeta::FWHT_Q8_D128.layer_seed(0),
                0usize,
            ),
            (
                "k8v4_sym_dh",
                KvPackedPlaneMode::Int8SymG32,
                KvPackedPlaneMode::Int4SymG32,
                KvTransformMeta::FWHT_Q8_D128.layer_seed(0),
                0usize,
            ),
        ] {
            let kb = PackedKvBuffers::allocate(&ctx, km, m_n_kv, cells, m_d).unwrap();
            let vb = PackedKvBuffers::allocate(&ctx, vm, m_n_kv, cells, m_d).unwrap();
            for p in (0..kv_len).step_by(64) {
                ctx.kv_packed_pack(
                    &stream,
                    KvPackedPackCall {
                        k: d_mk_in.range(0, d_mk_in.bytes()).unwrap(),
                        v: d_mv_in.range(0, d_mv_in.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: (sinks > 0).then(|| d_mksink.range(0, d_mksink.bytes()).unwrap()),
                        v_sink: (sinks > 0).then(|| d_mvsink.range(0, d_mvsink.bytes()).unwrap()),
                        pos_ptr: None,
                        status_ptr: None,
                        sign_seed: seed,
                        pos0: p,
                        rows: 64,
                        n_kv_head: m_n_kv,
                        head_dim: m_d,
                        cells,
                        sink_tokens: sinks,
                    },
                )
                .unwrap();
            }
            for _ in 0..5 {
                ctx.attn_packed_decode(
                    &stream,
                    AttnPackedDecodeCall {
                        q: d_mq.range(0, d_mq.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: (sinks > 0).then(|| d_mksink.range(0, d_mksink.bytes()).unwrap()),
                        v_sink: (sinks > 0).then(|| d_mvsink.range(0, d_mvsink.bytes()).unwrap()),
                        part: d_mpart.range(0, d_mpart.bytes()).unwrap(),
                        out: d_mout.range(0, d_mout.bytes()).unwrap(),
                        kv_len_ptr: None,
                        proj: None,
                        learned_sinks: None,
                        sign_seed: seed,
                        scale: m_scale,
                        m: 1,
                        ld: 0,
                        n_head: m_n_head,
                        n_kv_head: m_n_kv,
                        head_dim: m_d,
                        cells,
                        kv_len,
                        splits,
                        sink_tokens: sinks,
                        apply_inverse_out: true,
                    },
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            stream.record_timing(&e0).unwrap();
            for _ in 0..iters {
                ctx.attn_packed_decode(
                    &stream,
                    AttnPackedDecodeCall {
                        q: d_mq.range(0, d_mq.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: (sinks > 0).then(|| d_mksink.range(0, d_mksink.bytes()).unwrap()),
                        v_sink: (sinks > 0).then(|| d_mvsink.range(0, d_mvsink.bytes()).unwrap()),
                        part: d_mpart.range(0, d_mpart.bytes()).unwrap(),
                        out: d_mout.range(0, d_mout.bytes()).unwrap(),
                        kv_len_ptr: None,
                        proj: None,
                        learned_sinks: None,
                        sign_seed: seed,
                        scale: m_scale,
                        m: 1,
                        ld: 0,
                        n_head: m_n_head,
                        n_kv_head: m_n_kv,
                        head_dim: m_d,
                        cells,
                        kv_len,
                        splits,
                        sink_tokens: sinks,
                        apply_inverse_out: true,
                    },
                )
                .unwrap();
            }
            stream.record_timing(&e1).unwrap();
            stream.synchronize().unwrap();
            let us = (e0.elapsed_ms_since(&e1).unwrap() as f64) * 1000.0 / (iters as f64);
            let total_b = (kb.total_bytes + vb.total_bytes) as f64;
            let gbps = total_b / (us * 1e3);
            println!(
                "[phase_c_bench T=32768 D=128 G=16] {label:14} | bytes={:.2} MiB ({:+.1}%) | lat={us:.1} us | bw={gbps:.1} GB/s",
                total_b / (1024.0 * 1024.0),
                (total_b / m_q8_bytes - 1.0) * 100.0
            );
        }
        testkit::record_gpu_passed("phase_c_packed_kv_decode_bandwidth_benchmark_vs_q8_peak");
    }

    #[test]
    fn nb1_active_split_non_finite_propagates_while_empty_splits_stay_finite() {
        if !testkit::device_present(
            "nb1_active_split_non_finite_propagates_while_empty_splits_stay_finite",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("stream");
        let n_head = 16usize;
        let n_kv_head = 2usize;
        let head_dim = 256usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let sign_seed = 0x51a7_beef_cafe_1234u64;
        // kv_len=64 with splits=9 produces:
        // - decode: chunk = ceil(64 / 9) = 8 -> splits 0..7 active [0..64), split 8 genuinely empty [64..64)
        // - FA2 prefill: tile-aligned chunk = 32 -> splits 0..1 active [0..64), splits 2..8 genuinely empty
        let kv_len = 64usize;
        let cells = 64usize;
        let splits = 9usize;
        let mode = KvPackedPlaneMode::Int4SymG32;
        let groups_per_row = head_dim / 32;

        let q_dec_host = synth_vec(n_head * head_dim, 0x9101);
        let q_pf_host = synth_vec(16 * n_head * head_dim, 0x9102);
        let k_host = synth_vec(kv_len * n_kv_head * head_dim, 0x9103);
        let v_host = synth_vec(kv_len * n_kv_head * head_dim, 0x9104);

        let d_q_dec = ctx.upload(&f32_slice_to_bytes(&q_dec_host)).unwrap();
        let d_q_pf = ctx.upload(&f32_slice_to_bytes(&q_pf_host)).unwrap();
        let d_k = ctx.upload(&f32_slice_to_bytes(&k_host)).unwrap();
        let d_v = ctx.upload(&f32_slice_to_bytes(&v_host)).unwrap();
        let d_out_dec = ctx.allocate(n_head * head_dim * 4).unwrap();
        let d_out_pf = ctx.allocate(16 * n_head * head_dim * 4).unwrap();
        let d_part_dec = ctx
            .allocate(attn_packed_part_bytes(n_head, splits, head_dim).unwrap())
            .unwrap();
        let d_part_pf = ctx
            .allocate(
                attn_packed_prefill_part_bytes(16, n_head, n_kv_head, splits, head_dim).unwrap(),
            )
            .unwrap();

        let kb = PackedKvBuffers::allocate(&ctx, mode, n_kv_head, cells, head_dim).unwrap();
        let vb = PackedKvBuffers::allocate(&ctx, mode, n_kv_head, cells, head_dim).unwrap();

        let pack_clean = || {
            ctx.kv_packed_pack(
                &stream,
                KvPackedPackCall {
                    k: d_k.range(0, d_k.bytes()).unwrap(),
                    v: d_v.range(0, d_v.bytes()).unwrap(),
                    k_plane: kb.as_plane().unwrap(),
                    v_plane: vb.as_plane().unwrap(),
                    k_sink: None,
                    v_sink: None,
                    pos_ptr: None,
                    status_ptr: None,
                    sign_seed,
                    pos0: 0,
                    rows: kv_len,
                    n_kv_head,
                    head_dim,
                    cells,
                    sink_tokens: 0,
                },
            )
            .unwrap();
            stream.synchronize().unwrap();
        };

        let run_decode = || -> Vec<f32> {
            ctx.attn_packed_decode(
                &stream,
                AttnPackedDecodeCall {
                    q: d_q_dec.range(0, d_q_dec.bytes()).unwrap(),
                    k_plane: kb.as_plane().unwrap(),
                    v_plane: vb.as_plane().unwrap(),
                    k_sink: None,
                    v_sink: None,
                    part: d_part_dec.range(0, d_part_dec.bytes()).unwrap(),
                    out: d_out_dec.range(0, d_out_dec.bytes()).unwrap(),
                    kv_len_ptr: None,
                    proj: None,
                    learned_sinks: None,
                    sign_seed,
                    scale,
                    m: 1,
                    ld: 0,
                    n_head,
                    n_kv_head,
                    head_dim,
                    cells,
                    kv_len,
                    splits,
                    sink_tokens: 0,
                    apply_inverse_out: true,
                },
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut raw = vec![0u8; d_out_dec.bytes()];
            ctx.download(&d_out_dec, &mut raw).unwrap();
            bytes_to_f32(&raw)
        };

        let run_prefill = |pf_splits: usize| -> Vec<f32> {
            ctx.attn_packed_prefill(
                &stream,
                AttnPackedPrefillCall {
                    q: d_q_pf.range(0, d_q_pf.bytes()).unwrap(),
                    k_plane: kb.as_plane().unwrap(),
                    v_plane: vb.as_plane().unwrap(),
                    k_sink: None,
                    v_sink: None,
                    part: (pf_splits > 1).then(|| d_part_pf.range(0, d_part_pf.bytes()).unwrap()),
                    out: d_out_pf.range(0, d_out_pf.bytes()).unwrap(),
                    proj: None,
                    learned_sinks: None,
                    sign_seed,
                    scale,
                    m: 16,
                    ld: 0,
                    p0: 48,
                    n_head,
                    n_kv_head,
                    head_dim,
                    cells,
                    kv_len,
                    splits: pf_splits,
                    sink_tokens: 0,
                    apply_inverse_out: true,
                    q_rotated: false,
                },
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut raw = vec![0u8; d_out_pf.bytes()];
            ctx.download(&d_out_pf, &mut raw).unwrap();
            bytes_to_f32(&raw)
        };

        // 1. Positive control: valid finite active splits + empty (-inf) splits stay finite.
        pack_clean();
        let clean_dec = run_decode();
        assert!(
            clean_dec.iter().all(|v| v.is_finite()),
            "clean multi-split decode with empty splits must remain finite"
        );
        let clean_pf_multi = run_prefill(splits);
        assert!(
            clean_pf_multi.iter().all(|v| v.is_finite()),
            "clean multi-split FA2 prefill must remain finite"
        );
        let clean_pf_single = run_prefill(1);
        assert!(
            clean_pf_single.iter().all(|v| v.is_finite()),
            "clean single-split FA2 prefill must remain finite"
        );

        // 2a. Negative control A1: corrupt a single key (pos=35) inside one active split with
        //     FP16 NaN scale while all other keys in that split and all other splits stay finite.
        let mut sc_bytes = vec![0u8; kb.scales.bytes()];
        ctx.download(&kb.scales, &mut sc_bytes).unwrap();
        let clean_sc_bytes = sc_bytes.clone();
        let fp16_nan = 0x7e00u16.to_le_bytes();
        for kvh in 0..n_kv_head {
            let row_off = ((kvh * cells + 35) * groups_per_row) * 2;
            sc_bytes[row_off..row_off + 2].copy_from_slice(&fp16_nan);
        }
        ctx.upload_at(&kb.scales, 0, &sc_bytes).unwrap();

        let single_key_dec = run_decode();
        assert!(
            single_key_dec.iter().all(|v| !v.is_finite()),
            "NB1: single NaN key inside an active decode split must propagate non-finite"
        );
        let single_key_pf_multi = run_prefill(splits);
        assert!(
            single_key_pf_multi.iter().all(|v| !v.is_finite()),
            "NB1: single NaN key inside an active FA2 prefill split must propagate non-finite"
        );

        // 2b. Negative control A2: corrupt an entire active split range (positions 32..64) with
        //     FP16 NaN scales while positions 0..32 stay finite (and empty splits remain empty).
        //     Exercises both all-NaN tile handling in attn_packed_peak_part_k and split-combine.
        sc_bytes.copy_from_slice(&clean_sc_bytes);
        for kvh in 0..n_kv_head {
            for pos in 32..kv_len {
                let row_off = ((kvh * cells + pos) * groups_per_row) * 2;
                sc_bytes[row_off..row_off + 2].copy_from_slice(&fp16_nan);
            }
        }
        ctx.upload_at(&kb.scales, 0, &sc_bytes).unwrap();

        let bad_dec = run_decode();
        assert!(
            bad_dec.iter().all(|v| !v.is_finite()),
            "NB1: NaN across an entire active decode split must propagate non-finite (not be treated as empty)"
        );
        let bad_pf_multi = run_prefill(splits);
        assert!(
            bad_pf_multi.iter().all(|v| !v.is_finite()),
            "NB1: NaN across an active FA2 prefill split must propagate non-finite"
        );
        let bad_pf_single = run_prefill(1);
        assert!(
            bad_pf_single.iter().all(|v| !v.is_finite()),
            "NB1: NaN in single-split FA2 prefill must propagate non-finite"
        );

        // 3. Negative control B: corrupt ALL active splits with FP16 +inf scales so every active
        //    split has non-finite M/L; output must propagate non-finite (never map to 0.0).
        let fp16_inf = 0x7c00u16.to_le_bytes();
        for chunk in sc_bytes.as_chunks_mut::<2>().0 {
            chunk.copy_from_slice(&fp16_inf);
        }
        ctx.upload_at(&kb.scales, 0, &sc_bytes).unwrap();

        let inf_dec = run_decode();
        assert!(
            inf_dec.iter().all(|v| !v.is_finite()),
            "NB1: +inf across all active decode splits must propagate non-finite (not 0.0)"
        );
        let inf_pf_multi = run_prefill(splits);
        assert!(
            inf_pf_multi.iter().all(|v| !v.is_finite()),
            "NB1: +inf across all active FA2 prefill splits must propagate non-finite (not 0.0)"
        );
        let inf_pf_single = run_prefill(1);
        assert!(
            inf_pf_single.iter().all(|v| !v.is_finite()),
            "NB1: +inf across single-split FA2 prefill must propagate non-finite (not 0.0)"
        );

        testkit::record_gpu_passed(
            "nb1_active_split_non_finite_propagates_while_empty_splits_stay_finite",
        );
    }

    #[test]
    fn packed_kv_learned_sinks_parity_split_invariance_and_sink4_orthogonality() {
        if !testkit::device_present(
            "packed_kv_learned_sinks_parity_split_invariance_and_sink4_orthogonality",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("open CUDA device 0");
        let stream = ctx.stream().expect("create stream");

        // Exercise both Flint global geometry (D=128, G=8, ungated) and Qwen geometry (D=256, G=8,
        // gated) with simultaneous learned attention sinks (`learned_sinks`) AND protected
        // leading-token FP16 `sink4` sidecars + full-head DH rotation.
        let configs = [
            (
                "flint_d128_g8_int4_g32_dh_s4_learned_sinks",
                128usize,
                16usize,
                2usize,
                KvPackedPlaneMode::Int4SymG32,
                KvPackedPlaneMode::Int4SymG32,
                0x517c_c1b7_2722_0a95u64,
                4usize,
            ),
            (
                "flint_d128_g8_int6_g32_dh_learned_sinks",
                128usize,
                16usize,
                2usize,
                KvPackedPlaneMode::Int6SymG32,
                KvPackedPlaneMode::Int6SymG32,
                0x9e37_79b9_7f4a_7c15u64,
                0usize,
            ),
            (
                "qwen_d256_g8_int4_g64_dh_s4_learned_sinks",
                256usize,
                16usize,
                2usize,
                KvPackedPlaneMode::Int4SymG64,
                KvPackedPlaneMode::Int4SymG64,
                0x517c_c1b7_2722_0a95u64,
                4usize,
            ),
        ];

        for &(label, head_dim, n_head, n_kv_head, k_mode, v_mode, sign_seed, sink_tokens) in
            &configs
        {
            let g_ratio = n_head / n_kv_head;
            let kv_len = 96usize;
            let cells = 128usize;
            let m_pf = 16usize;
            let p0_pf = kv_len - m_pf;
            let scale = 1.0f32 / (head_dim as f32).sqrt();

            let k_host = synth_vec(kv_len * n_kv_head * head_dim, 0x1101 ^ head_dim as u64);
            let v_host = synth_vec(kv_len * n_kv_head * head_dim, 0x2202 ^ head_dim as u64);
            let q_pf_host = synth_vec(m_pf * n_head * head_dim, 0x3303 ^ head_dim as u64);
            let q_dec_host = q_pf_host[(m_pf - 1) * n_head * head_dim..].to_vec();
            let learned_sinks_host: Vec<f32> =
                (0..n_head).map(|h| -1.5 + 0.35 * (h as f32)).collect();

            // CPU quantized reference in f64 with exact learned-sink denominator folding.
            let mut k_ref = vec![0.0f32; kv_len * n_kv_head * head_dim];
            let mut v_ref = vec![0.0f32; kv_len * n_kv_head * head_dim];
            for pos in 0..kv_len {
                for kvh in 0..n_kv_head {
                    let base = (pos * n_kv_head + kvh) * head_dim;
                    let kr = rotate_fwd_cpu(&k_host[base..base + head_dim], sign_seed);
                    let vr = rotate_fwd_cpu(&v_host[base..base + head_dim], sign_seed);
                    if pos < sink_tokens {
                        for d in 0..head_dim {
                            k_ref[base + d] = f16_roundtrip(kr[d]);
                            v_ref[base + d] = f16_roundtrip(vr[d]);
                        }
                    } else {
                        let kd = quant_dequant_cpu(&kr, k_mode);
                        let vd = quant_dequant_cpu(&vr, v_mode);
                        k_ref[base..base + head_dim].copy_from_slice(&kd);
                        v_ref[base..base + head_dim].copy_from_slice(&vd);
                    }
                }
            }
            let cpu_attend_row =
                |q_row: &[f32], lim: usize, sinks_opt: Option<&[f32]>| -> Vec<f32> {
                    let mut out = vec![0.0f32; n_head * head_dim];
                    for h in 0..n_head {
                        let kvh = h / g_ratio;
                        let qr =
                            rotate_fwd_cpu(&q_row[h * head_dim..(h + 1) * head_dim], sign_seed);
                        let mut scores = Vec::with_capacity(lim);
                        let mut m_max = f64::NEG_INFINITY;
                        for pos in 0..lim {
                            let kb = (pos * n_kv_head + kvh) * head_dim;
                            let mut dot = 0.0f64;
                            for d in 0..head_dim {
                                dot += f64::from(qr[d]) * f64::from(k_ref[kb + d]);
                            }
                            let s = dot * f64::from(scale);
                            if s > m_max {
                                m_max = s;
                            }
                            scores.push(s);
                        }
                        let sink_val = sinks_opt.map(|s| f64::from(s[h]));
                        if let Some(sv) = sink_val
                            && sv > m_max
                        {
                            m_max = sv;
                        }
                        let mut denom = match sink_val {
                            Some(sv) if sv != f64::NEG_INFINITY => (sv - m_max).exp(),
                            _ => 0.0f64,
                        };
                        let mut acc = vec![0.0f64; head_dim];
                        for (pos, &s) in scores.iter().enumerate() {
                            let w = (s - m_max).exp();
                            denom += w;
                            let vb = (pos * n_kv_head + kvh) * head_dim;
                            for d in 0..head_dim {
                                acc[d] += w * f64::from(v_ref[vb + d]);
                            }
                        }
                        let rot_out: Vec<f32> = acc.iter().map(|&a| (a / denom) as f32).collect();
                        let inv = rotate_inv_cpu(&rot_out, sign_seed);
                        out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&inv);
                    }
                    out
                };

            let ref_dec_sinks = cpu_attend_row(&q_dec_host, kv_len, Some(&learned_sinks_host));
            let ref_dec_none = cpu_attend_row(&q_dec_host, kv_len, None);
            let mut diff_no_sink = 0.0f32;
            for (&a, &b) in ref_dec_sinks.iter().zip(&ref_dec_none) {
                diff_no_sink = diff_no_sink.max((a - b).abs());
            }
            assert!(
                diff_no_sink > 1e-2,
                "{label}: learned_sinks must meaningfully shift output (diff={diff_no_sink})"
            );

            let kb = PackedKvBuffers::allocate(&ctx, k_mode, n_kv_head, cells, head_dim).unwrap();
            let vb = PackedKvBuffers::allocate(&ctx, v_mode, n_kv_head, cells, head_dim).unwrap();
            let d_k = ctx.upload(&f32_slice_to_bytes(&k_host)).unwrap();
            let d_v = ctx.upload(&f32_slice_to_bytes(&v_host)).unwrap();
            let d_ks = (sink_tokens > 0).then(|| {
                ctx.allocate(sink_sidecar_plane_bytes(n_kv_head, sink_tokens, head_dim).unwrap())
                    .unwrap()
            });
            let d_vs = (sink_tokens > 0).then(|| {
                ctx.allocate(sink_sidecar_plane_bytes(n_kv_head, sink_tokens, head_dim).unwrap())
                    .unwrap()
            });
            ctx.kv_packed_pack(
                &stream,
                KvPackedPackCall {
                    k: d_k.range(0, d_k.bytes()).unwrap(),
                    v: d_v.range(0, d_v.bytes()).unwrap(),
                    k_plane: kb.as_plane().unwrap(),
                    v_plane: vb.as_plane().unwrap(),
                    k_sink: d_ks.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                    v_sink: d_vs.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                    pos_ptr: None,
                    status_ptr: None,
                    sign_seed,
                    pos0: 0,
                    rows: kv_len,
                    n_kv_head,
                    head_dim,
                    cells,
                    sink_tokens,
                },
            )
            .unwrap();

            let d_q_dec = ctx.upload(&f32_slice_to_bytes(&q_dec_host)).unwrap();
            let d_q_pf = ctx.upload(&f32_slice_to_bytes(&q_pf_host)).unwrap();
            let d_sinks = ctx
                .upload(&f32_slice_to_bytes(&learned_sinks_host))
                .unwrap();
            let d_out_dec = ctx.allocate(n_head * head_dim * 4).unwrap();
            let d_out_pf = ctx.allocate(m_pf * n_head * head_dim * 4).unwrap();

            // 1. Decode across splits in {1, 4, 8, 9} (splits=9 creates empty splits for kv_len=96):
            //    every split count must match CPU reference to <= 2e-5 (proving once-only sink).
            let mut dec_s1 = Vec::new();
            for &sp in &[1usize, 4, 8, 9] {
                let d_part = ctx
                    .allocate(attn_packed_part_bytes(n_head, sp, head_dim).unwrap())
                    .unwrap();
                ctx.attn_packed_decode(
                    &stream,
                    AttnPackedDecodeCall {
                        q: d_q_dec.range(0, d_q_dec.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: d_ks.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        v_sink: d_vs.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        part: d_part.range(0, d_part.bytes()).unwrap(),
                        out: d_out_dec.range(0, d_out_dec.bytes()).unwrap(),
                        kv_len_ptr: None,
                        proj: None,
                        learned_sinks: Some(d_sinks.range(0, d_sinks.bytes()).unwrap()),
                        sign_seed,
                        scale,
                        m: 1,
                        ld: 0,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells,
                        kv_len,
                        splits: sp,
                        sink_tokens,
                        apply_inverse_out: true,
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut raw = vec![0u8; d_out_dec.bytes()];
                ctx.download(&d_out_dec, &mut raw).unwrap();
                let got = bytes_to_f32(&raw);
                let mut max_err = 0.0f32;
                for (&g, &r) in got.iter().zip(&ref_dec_sinks) {
                    assert!(g.is_finite(), "{label} decode splits={sp} non-finite");
                    max_err = max_err.max((g - r).abs());
                }
                assert!(
                    max_err <= 2e-5,
                    "{label} decode splits={sp} learned_sinks max_err={max_err:.3e}"
                );
                if sp == 1 {
                    dec_s1 = got;
                } else {
                    let mut split_drift = 0.0f32;
                    for (&a, &b) in got.iter().zip(&dec_s1) {
                        split_drift = split_drift.max((a - b).abs());
                    }
                    assert!(
                        split_drift <= 2e-5,
                        "{label} decode splits={sp} vs splits=1 drift={split_drift:.3e}"
                    );
                }
            }

            // 2. FA2 prefill single-split (splits=1) AND multi-split (splits=4, 8):
            //    verify all m_pf causal rows match CPU reference (once-only sink across splits).
            let mut ref_pf = Vec::with_capacity(m_pf * n_head * head_dim);
            for t in 0..m_pf {
                let row = &q_pf_host[t * n_head * head_dim..(t + 1) * n_head * head_dim];
                ref_pf.extend_from_slice(&cpu_attend_row(
                    row,
                    p0_pf + t + 1,
                    Some(&learned_sinks_host),
                ));
            }
            for &sp in &[1usize, 4, 8] {
                let d_pf_part = (sp > 1).then(|| {
                    ctx.allocate(
                        attn_packed_prefill_part_bytes(m_pf, n_head, n_kv_head, sp, head_dim)
                            .unwrap(),
                    )
                    .unwrap()
                });
                ctx.attn_packed_prefill(
                    &stream,
                    AttnPackedPrefillCall {
                        q: d_q_pf.range(0, d_q_pf.bytes()).unwrap(),
                        k_plane: kb.as_plane().unwrap(),
                        v_plane: vb.as_plane().unwrap(),
                        k_sink: d_ks.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        v_sink: d_vs.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        part: d_pf_part.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                        out: d_out_pf.range(0, d_out_pf.bytes()).unwrap(),
                        proj: None,
                        learned_sinks: Some(d_sinks.range(0, d_sinks.bytes()).unwrap()),
                        sign_seed,
                        scale,
                        m: m_pf,
                        ld: 0,
                        p0: p0_pf,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cells,
                        kv_len,
                        splits: sp,
                        sink_tokens,
                        apply_inverse_out: true,
                        q_rotated: false,
                    },
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut raw = vec![0u8; d_out_pf.bytes()];
                ctx.download(&d_out_pf, &mut raw).unwrap();
                let got = bytes_to_f32(&raw);
                let mut max_err = 0.0f32;
                for (&g, &r) in got.iter().zip(&ref_pf) {
                    assert!(g.is_finite(), "{label} prefill splits={sp} non-finite");
                    max_err = max_err.max((g - r).abs());
                }
                // FA2 casts Q/K/V tiles to FP16 for Tensor Core MMA.
                assert!(
                    max_err <= 2e-3,
                    "{label} prefill splits={sp} learned_sinks max_err={max_err:.3e}"
                );
            }

            // 3. Negative / neutral sink controls on first config:
            //    -inf matches learned_sinks=None bit-for-bit; NaN and +inf propagate non-finite.
            if head_dim == 128 && sink_tokens == 4 {
                let d_part = ctx
                    .allocate(attn_packed_part_bytes(n_head, 4, head_dim).unwrap())
                    .unwrap();
                let d_pf_part = ctx
                    .allocate(
                        attn_packed_prefill_part_bytes(m_pf, n_head, n_kv_head, 4, head_dim)
                            .unwrap(),
                    )
                    .unwrap();
                let run_dec_with =
                    |s_opt: Option<&crate::kernels::cuda::DeviceBuffer>| -> Vec<f32> {
                        ctx.attn_packed_decode(
                            &stream,
                            AttnPackedDecodeCall {
                                q: d_q_dec.range(0, d_q_dec.bytes()).unwrap(),
                                k_plane: kb.as_plane().unwrap(),
                                v_plane: vb.as_plane().unwrap(),
                                k_sink: d_ks.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                                v_sink: d_vs.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                                part: d_part.range(0, d_part.bytes()).unwrap(),
                                out: d_out_dec.range(0, d_out_dec.bytes()).unwrap(),
                                kv_len_ptr: None,
                                proj: None,
                                learned_sinks: s_opt.map(|b| b.range(0, b.bytes()).unwrap()),
                                sign_seed,
                                scale,
                                m: 1,
                                ld: 0,
                                n_head,
                                n_kv_head,
                                head_dim,
                                cells,
                                kv_len,
                                splits: 4,
                                sink_tokens,
                                apply_inverse_out: true,
                            },
                        )
                        .unwrap();
                        stream.synchronize().unwrap();
                        let mut raw = vec![0u8; d_out_dec.bytes()];
                        ctx.download(&d_out_dec, &mut raw).unwrap();
                        bytes_to_f32(&raw)
                    };
                let run_pf_with = |sp: usize,
                                   s_opt: Option<&crate::kernels::cuda::DeviceBuffer>|
                 -> Vec<f32> {
                    ctx.attn_packed_prefill(
                        &stream,
                        AttnPackedPrefillCall {
                            q: d_q_pf.range(0, d_q_pf.bytes()).unwrap(),
                            k_plane: kb.as_plane().unwrap(),
                            v_plane: vb.as_plane().unwrap(),
                            k_sink: d_ks.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                            v_sink: d_vs.as_ref().map(|b| b.range(0, b.bytes()).unwrap()),
                            part: (sp > 1).then(|| d_pf_part.range(0, d_pf_part.bytes()).unwrap()),
                            out: d_out_pf.range(0, d_out_pf.bytes()).unwrap(),
                            proj: None,
                            learned_sinks: s_opt.map(|b| b.range(0, b.bytes()).unwrap()),
                            sign_seed,
                            scale,
                            m: m_pf,
                            ld: 0,
                            p0: p0_pf,
                            n_head,
                            n_kv_head,
                            head_dim,
                            cells,
                            kv_len,
                            splits: sp,
                            sink_tokens,
                            apply_inverse_out: true,
                            q_rotated: false,
                        },
                    )
                    .unwrap();
                    stream.synchronize().unwrap();
                    let mut raw = vec![0u8; d_out_pf.bytes()];
                    ctx.download(&d_out_pf, &mut raw).unwrap();
                    bytes_to_f32(&raw)
                };

                let d_neg_inf = ctx
                    .upload(&f32_slice_to_bytes(&vec![f32::NEG_INFINITY; n_head]))
                    .unwrap();
                assert_eq!(
                    run_dec_with(None),
                    run_dec_with(Some(&d_neg_inf)),
                    "-inf learned_sinks must equal learned_sinks=None bit-for-bit on decode"
                );
                assert_eq!(
                    run_pf_with(1, None),
                    run_pf_with(1, Some(&d_neg_inf)),
                    "-inf learned_sinks must equal learned_sinks=None bit-for-bit on single-split prefill"
                );
                assert_eq!(
                    run_pf_with(4, None),
                    run_pf_with(4, Some(&d_neg_inf)),
                    "-inf learned_sinks must equal learned_sinks=None bit-for-bit on multi-split prefill"
                );

                for &(bad_name, bad_val) in &[("NaN", f32::NAN), ("+inf", f32::INFINITY)] {
                    let d_bad = ctx
                        .upload(&f32_slice_to_bytes(&vec![bad_val; n_head]))
                        .unwrap();
                    assert!(
                        run_dec_with(Some(&d_bad)).iter().all(|v| !v.is_finite()),
                        "NB1: {bad_name} learned_sinks must propagate non-finite on decode"
                    );
                    assert!(
                        run_pf_with(1, Some(&d_bad)).iter().all(|v| !v.is_finite()),
                        "NB1: {bad_name} learned_sinks must propagate non-finite on single-split prefill"
                    );
                    assert!(
                        run_pf_with(4, Some(&d_bad)).iter().all(|v| !v.is_finite()),
                        "NB1: {bad_name} learned_sinks must propagate non-finite on multi-split prefill"
                    );
                }
            }
        }

        testkit::record_gpu_passed(
            "packed_kv_learned_sinks_parity_split_invariance_and_sink4_orthogonality",
        );
    }
}
