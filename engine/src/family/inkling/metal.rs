//! Zero-copy Metal GPU projection backend for safetensors checkpoints (e.g. Inkling 2 Mini).
//!
//! Wraps the mapped safetensors file once via [`MetalContext::wrap_mapped`] and accelerates:
//! - BF16 dense projections via [`MetalContext::dense_gemv`].
//! - ModelOpt NVFP4 / MXFP8 routed-expert projections via [`MetalContext::fp_quant_matvec`].
//!
//! Callers MUST ensure [`MetalSafetensorsProjection`] is dropped before the backing
//! [`crate::family::mapped_file::MappedFile`] is unmapped (declare the Metal field first).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;

use crate::EngError;
use crate::family::expert_group_plan::{
    ExpertGroupPlan, ExpertGroupScratch, GroupPlanConfig, INACTIVE_COL, ResidencyTier, TileOrder,
};
use crate::kernels::metal::{
    DenseDtype, DenseGemvCall, DenseGemvShape, DeviceBuffer, FP_QUANT_MAX_MOE_EXPERTS,
    FP_QUANT_MOE_GROUP_TILE_M, FP_QUANT_MOE_INACTIVE_PAIR, FpQuantMatvecCall, FpQuantMode,
    FpQuantMoeCall, FpQuantMoeGroup, FpQuantMoeGroupedCall, FpQuantMoeSlot, FpQuantMoeTokenSlot,
    GEMM_MAX_M, MetalContext, RelativeAttentionBatchCall, RelativeAttentionCall,
    RelativeAttentionShape, dense_gemm_mma_enabled,
};
use crate::weights::safetensors_shards::SafetensorsShardReader;

use super::metal_bounds::{
    MoeExtentCheck, checked_aligned_span, checked_bf16_byte_len, checked_file_slice,
    checked_moe_stack_extents, checked_strided_aligned_span, checked_tensor_subrange,
};

const INITIAL_X_FLOATS: usize = 16_384;
const INITIAL_Y_FLOATS: usize = 204_800;
const INITIAL_MID_FLOATS: usize = 32_768;
const INITIAL_MOE_GROUP_BYTES: usize = 65_536;
const INITIAL_MOE_SLOT_BYTES: usize = 16_384;

/// Per-token `[Query, Key, Value]` cross-pass controller `(gate, bias)` outputs.
pub(crate) type ControllerBatchOutputs = Vec<[[Vec<f32>; 2]; 3]>;

pub(crate) fn batch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::env_switch::rollback_default_on("FIFI_METAL_INKLING_BATCH"))
}

pub(crate) fn fused_moe_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::env_switch::rollback_default_on("FIFI_METAL_INKLING_FUSED_MOE"))
}

/// Expert-grouped multi-row MoE prefill, default-on for qualified native Metal prefill. Fail-safe
/// rollback uses `env_switch::env_allows_default_on`. Setting `FIFI_METAL_INKLING_GROUPED_MOE=0`
/// or any non-enable value restores token-major `fp_quant_moe`.
pub(crate) fn grouped_moe_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| crate::env_switch::env_allows_default_on("FIFI_METAL_INKLING_GROUPED_MOE"))
}

/// Q-tiled multi-query relative attention prefill, default-on for qualified native
/// Metal prefill. Fail-safe rollback uses `env_switch::env_allows_default_on`. Setting
/// `FIFI_METAL_INKLING_TILED_REL_ATTN=0` or any non-enable value restores
/// token-by-token `relative_attention`.
pub(crate) fn tiled_rel_attn_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::env_switch::env_allows_default_on("FIFI_METAL_INKLING_TILED_REL_ATTN")
    })
}

/// Empirical expert-reuse counters for profiling grouped MoE prefill traffic.
pub(crate) mod grouped_moe_stats {
    use std::sync::atomic::{AtomicU64, Ordering};

    static ASSIGNMENTS: AtomicU64 = AtomicU64::new(0);
    static UNIQUE_EXPERTS: AtomicU64 = AtomicU64::new(0);
    static TILED_GROUPS: AtomicU64 = AtomicU64::new(0);
    static CALLS: AtomicU64 = AtomicU64::new(0);

    #[cfg(test)]
    pub(crate) fn reset() {
        ASSIGNMENTS.store(0, Ordering::Relaxed);
        UNIQUE_EXPERTS.store(0, Ordering::Relaxed);
        TILED_GROUPS.store(0, Ordering::Relaxed);
        CALLS.store(0, Ordering::Relaxed);
    }

    pub(in crate::family::inkling) fn record(assigned: usize, unique: usize, tiled: usize) {
        ASSIGNMENTS.fetch_add(assigned as u64, Ordering::Relaxed);
        UNIQUE_EXPERTS.fetch_add(unique as u64, Ordering::Relaxed);
        TILED_GROUPS.fetch_add(tiled as u64, Ordering::Relaxed);
        CALLS.fetch_add(1, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn snapshot() -> (u64, u64, u64, u64) {
        (
            ASSIGNMENTS.load(Ordering::Relaxed),
            UNIQUE_EXPERTS.load(Ordering::Relaxed),
            TILED_GROUPS.load(Ordering::Relaxed),
            CALLS.load(Ordering::Relaxed),
        )
    }
}

/// Cached 3D safetensors expert weight stack descriptor (populated once per layer).
#[derive(Clone)]
pub(super) struct MoeStackMeta {
    pub(super) mode: FpQuantMode,
    pub(super) n_experts: usize,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) codes_abs: usize,
    pub(super) code_bytes_total: usize,
    pub(super) scales_abs: usize,
    pub(super) scale_bytes_total: usize,
    pub(super) outer_scales: Vec<f32>,
}

/// One BF16 projection in a batched `MetalFrame` dispatch.
#[derive(Clone, Copy)]
pub(crate) struct Bf16BatchItem {
    pub(crate) input_idx: usize,
    pub(crate) abs_start: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

/// One routed NVFP4/MXFP8 expert (`w13` + `w2` + route weight) in a batched MoE `MetalFrame`.
#[derive(Clone, Copy)]
pub(crate) struct FpQuantExpertItem {
    pub(crate) w13_mode: FpQuantMode,
    pub(crate) w13_codes_abs: usize,
    pub(crate) w13_scales_abs: usize,
    pub(crate) w13_rows: usize,
    pub(crate) w13_cols: usize,
    pub(crate) w13_outer: f32,
    pub(crate) w2_mode: FpQuantMode,
    pub(crate) w2_codes_abs: usize,
    pub(crate) w2_scales_abs: usize,
    pub(crate) w2_rows: usize,
    pub(crate) w2_cols: usize,
    pub(crate) w2_outer: f32,
    pub(crate) route_weight: f32,
}

/// Prepared inputs for one token of Metal resident relative attention.
pub(crate) struct RelativeAttnInput<'a> {
    pub(crate) q: &'a [f32],
    pub(crate) k: &'a [f32],
    pub(crate) v: &'a [f32],
    pub(crate) relative: &'a [f32],
    pub(crate) sinks: &'a [f32],
    pub(crate) gates: &'a [f32],
}

/// Persistent Metal KV ring buffers for one Inkling visit slot.
pub(super) struct RelativeRing {
    pub(super) shape: RelativeAttentionShape,
    pub(super) k_cache: DeviceBuffer,
    pub(super) v_cache: DeviceBuffer,
}

/// Zero-copy Metal projection and resident-attention accelerator over an already-mapped
/// safetensors shard.
pub(crate) struct MetalSafetensorsProjection {
    pub(super) ctx: MetalContext,
    pub(super) pages: DeviceBuffer,
    /// Fallback copies for tensors cut by the last partial page or misaligned BF16 offsets.
    pub(super) copies: RefCell<HashMap<(usize, usize), DeviceBuffer>>,
    /// Cached BF16 matrix file offsets `(name, rows, cols) -> Option<abs_start>`.
    pub(super) bf16_cache: RefCell<HashMap<(String, usize, usize), Option<usize>>>,
    /// Cached 3D MoE expert stack descriptors `name -> MoeStackMeta`.
    pub(super) moe_cache: RefCell<HashMap<String, MoeStackMeta>>,
    /// Persistent Metal KV rings for resident relative attention (one per visit slot).
    pub(super) rel_rings: RefCell<Vec<RelativeRing>>,
    /// Cached per-layer relative bias tables `[d_rel][rel_extent]` on Metal.
    pub(super) rel_tables: RefCell<HashMap<String, DeviceBuffer>>,
    /// Reusable host byte staging buffer for `write_x` / batch uploads.
    pub(super) scratch_bytes: RefCell<Vec<u8>>,
    /// Reusable backend-neutral expert-grouping scratch & plan (0 heap allocs per MoE layer).
    pub(super) moe_group_scratch: RefCell<ExpertGroupScratch>,
    pub(super) moe_group_plan: RefCell<ExpertGroupPlan>,
    pub(super) moe_active_scratch: RefCell<Vec<(u32, u32, u32)>>,
    x_buf: RefCell<DeviceBuffer>,
    y_buf: RefCell<DeviceBuffer>,
    mid_buf: RefCell<DeviceBuffer>,
    acc_buf: RefCell<DeviceBuffer>,
    moe_group_buf: RefCell<DeviceBuffer>,
    moe_slot_buf: RefCell<DeviceBuffer>,
    pub(super) attn_pos_buf: RefCell<DeviceBuffer>,
    pub(super) attn_status_buf: RefCell<DeviceBuffer>,
    pub(super) resident_decode: RefCell<Option<super::metal_decode::InklingResidentDecode>>,
    pub(super) resident_prefill: RefCell<Option<super::metal_prefill::InklingResidentPrefill>>,
    pub(super) batched_decode_scratch:
        RefCell<Option<super::metal_prefill::InklingBatchedDecodeScratch>>,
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
        let mid_buf = ctx.allocate(INITIAL_MID_FLOATS * 4)?;
        let acc_buf = ctx.allocate(INITIAL_MID_FLOATS * 4)?;
        let moe_group_buf = ctx.allocate(INITIAL_MOE_GROUP_BYTES)?;
        let moe_slot_buf = ctx.allocate(INITIAL_MOE_SLOT_BYTES)?;
        let attn_pos_buf = ctx.allocate(256 * 4)?;
        let attn_status_buf = ctx.upload(&0i32.to_le_bytes())?;
        Ok(Self {
            ctx,
            pages,
            copies: RefCell::new(HashMap::new()),
            bf16_cache: RefCell::new(HashMap::new()),
            moe_cache: RefCell::new(HashMap::new()),
            rel_rings: RefCell::new(Vec::new()),
            rel_tables: RefCell::new(HashMap::new()),
            scratch_bytes: RefCell::new(Vec::with_capacity(INITIAL_X_FLOATS * 4)),
            moe_group_scratch: RefCell::new(ExpertGroupScratch::default()),
            moe_group_plan: RefCell::new(ExpertGroupPlan::default()),
            moe_active_scratch: RefCell::new(Vec::with_capacity(64 * 8)),
            x_buf: RefCell::new(x_buf),
            y_buf: RefCell::new(y_buf),
            mid_buf: RefCell::new(mid_buf),
            acc_buf: RefCell::new(acc_buf),
            moe_group_buf: RefCell::new(moe_group_buf),
            moe_slot_buf: RefCell::new(moe_slot_buf),
            attn_pos_buf: RefCell::new(attn_pos_buf),
            attn_status_buf: RefCell::new(attn_status_buf),
            resident_decode: RefCell::new(None),
            resident_prefill: RefCell::new(None),
            batched_decode_scratch: RefCell::new(None),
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

    fn ensure_moe_meta(&self, group_bytes: usize, slot_bytes: usize) -> Result<(), EngError> {
        let g_need = group_bytes.max(80);
        if self.moe_group_buf.borrow().bytes() < g_need {
            *self.moe_group_buf.borrow_mut() = self.ctx.allocate(g_need)?;
        }
        let s_need = slot_bytes.max(8);
        if self.moe_slot_buf.borrow().bytes() < s_need {
            *self.moe_slot_buf.borrow_mut() = self.ctx.allocate(s_need)?;
        }
        Ok(())
    }

    fn write_x(&self, x: &[f32]) -> Result<(), EngError> {
        let mut bytes = self.scratch_bytes.borrow_mut();
        bytes.clear();
        bytes.reserve(x.len() * 4);
        for &v in x {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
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
        let weight_bytes = checked_bf16_byte_len(rows, cols, "BF16 projection size")?;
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
                let mut padded =
                    checked_file_slice(file_bytes, abs_start, weight_bytes, "BF16 tensor")?
                        .to_vec();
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

        let (c_base, c_off, c_span) =
            checked_aligned_span(codes_abs, code_bytes, "fp_quant codes")?;
        let (s_base, s_off, s_span) =
            checked_aligned_span(scales_abs, scale_bytes, "fp_quant scales")?;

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
            let _ = (codes_end, scales_end);
            let mut c_copy =
                checked_file_slice(file_bytes, codes_abs, code_bytes, "fp_quant codes")?.to_vec();
            c_copy.resize(c_copy.len().next_multiple_of(4), 0);
            let mut s_copy =
                checked_file_slice(file_bytes, scales_abs, scale_bytes, "fp_quant scales")?
                    .to_vec();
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

    fn ensure_aux(&self, mid_len: usize, acc_len: usize) -> Result<(), EngError> {
        let mid_need = mid_len * 4;
        if self.mid_buf.borrow().bytes() < mid_need {
            *self.mid_buf.borrow_mut() = self.ctx.allocate(mid_need)?;
        }
        let acc_need = acc_len * 4;
        if self.acc_buf.borrow().bytes() < acc_need {
            *self.acc_buf.borrow_mut() = self.ctx.allocate(acc_need)?;
        }
        Ok(())
    }

    pub(super) fn ensure_bf16_copy(
        &self,
        file_bytes: &[u8],
        abs_start: usize,
        weight_bytes: usize,
    ) -> Result<(), EngError> {
        let abs_end = abs_start
            .checked_add(weight_bytes)
            .filter(|&e| e <= self.file_len)
            .ok_or_else(|| EngError::BadRequest("BF16 tensor escapes mapped file".to_owned()))?;
        if abs_start.is_multiple_of(4) && abs_end <= self.pages.bytes() {
            return Ok(());
        }
        let key = (abs_start, weight_bytes);
        if !self.copies.borrow().contains_key(&key) {
            let mut padded =
                checked_file_slice(file_bytes, abs_start, weight_bytes, "BF16 tensor")?.to_vec();
            padded.resize(padded.len().next_multiple_of(4), 0);
            let uploaded = self.ctx.upload(&padded)?;
            self.copies.borrow_mut().insert(key, uploaded);
        }
        Ok(())
    }

    /// Encodes a batch of BF16 projections over up to 3 input rows into one `MetalFrame` (1 sync).
    pub(crate) fn project_bf16_batch<const N: usize>(
        &self,
        file_bytes: &[u8],
        inputs: [&[f32]; 3],
        items: [Option<Bf16BatchItem>; N],
    ) -> Result<[Vec<f32>; N], EngError> {
        let mut in_offs = [0usize; 3];
        let mut x_floats = 0usize;
        for (i, inp) in inputs.iter().enumerate() {
            in_offs[i] = x_floats;
            x_floats += inp.len().next_multiple_of(4);
        }
        let mut out_offs = [0usize; N];
        let mut y_floats = 0usize;
        for (i, item) in items.iter().enumerate() {
            if let Some(it) = item {
                let w_bytes =
                    checked_bf16_byte_len(it.rows, it.cols, "BF16 batch projection size")?;
                self.ensure_bf16_copy(file_bytes, it.abs_start, w_bytes)?;
                out_offs[i] = y_floats;
                y_floats += it.rows;
            }
        }
        if y_floats == 0 {
            return Ok(std::array::from_fn(|_| Vec::new()));
        }
        self.ensure_scratch(x_floats, y_floats)?;
        {
            let mut x_bytes = self.scratch_bytes.borrow_mut();
            x_bytes.clear();
            x_bytes.resize(x_floats * 4, 0);
            for (i, inp) in inputs.iter().enumerate() {
                let base = in_offs[i] * 4;
                for (j, &v) in inp.iter().enumerate() {
                    x_bytes[base + j * 4..base + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            self.x_buf.borrow().write(0, &x_bytes)?;
        }

        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let copies = self.copies.borrow();
        let mut frame = self.ctx.frame();
        for (i, item) in items.iter().enumerate() {
            let Some(it) = item else {
                continue;
            };
            let w_bytes = it.rows * it.cols * 2;
            let x_range = x_buf.range(in_offs[it.input_idx] * 4, it.cols * 4)?;
            let y_range = y_buf.range(out_offs[i] * 4, it.rows * 4)?;
            let shape = DenseGemvShape::packed(1, it.rows, it.cols);
            let abs_end = it.abs_start + w_bytes;
            let w_range = if it.abs_start.is_multiple_of(4) && abs_end <= self.pages.bytes() {
                self.pages.range(it.abs_start, w_bytes)?
            } else {
                let buf = copies
                    .get(&(it.abs_start, w_bytes))
                    .expect("cached BF16 copy");
                buf.range(0, w_bytes)?
            };
            frame.dense_gemv(DenseGemvCall {
                shape,
                dtype: DenseDtype::Bf16,
                w: w_range,
                x: x_range,
                y: y_range,
            })?;
        }
        frame.drain()?;
        drop(copies);
        drop(x_buf);
        drop(y_buf);

        let all_y = self.read_y(y_floats)?;
        let mut out = std::array::from_fn(|_| Vec::new());
        for (i, item) in items.iter().enumerate() {
            if let Some(it) = item {
                let start = out_offs[i];
                out[i] = all_y[start..start + it.rows].to_vec();
            }
        }
        Ok(out)
    }

    /// Encodes a 3-projection cross-pass controller (`down` -> `gain`, `forget`) in one `MetalFrame`.
    pub(crate) fn project_bf16_controller(
        &self,
        file_bytes: &[u8],
        [down_abs, gain_abs, forget_abs]: [usize; 3],
        [rank, hidden]: [usize; 2],
        x: &[f32],
    ) -> Result<[Vec<f32>; 2], EngError> {
        let down_bytes = rank * x.len() * 2;
        let up_bytes = hidden * rank * 2;
        self.ensure_bf16_copy(file_bytes, down_abs, down_bytes)?;
        self.ensure_bf16_copy(file_bytes, gain_abs, up_bytes)?;
        self.ensure_bf16_copy(file_bytes, forget_abs, up_bytes)?;
        self.ensure_scratch(x.len(), 2 * hidden)?;
        self.ensure_aux(rank, 1)?;
        self.write_x(x)?;

        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let mid_buf = self.mid_buf.borrow();
        let copies = self.copies.borrow();
        let mut frame = self.ctx.frame();

        let range_of = |abs: usize, bytes: usize| {
            if abs.is_multiple_of(4) && abs + bytes <= self.pages.bytes() {
                self.pages.range(abs, bytes)
            } else {
                copies
                    .get(&(abs, bytes))
                    .expect("cached BF16 copy")
                    .range(0, bytes)
            }
        };
        frame.dense_gemv(DenseGemvCall {
            shape: DenseGemvShape::packed(1, rank, x.len()),
            dtype: DenseDtype::Bf16,
            w: range_of(down_abs, down_bytes)?,
            x: x_buf.range(0, x.len() * 4)?,
            y: mid_buf.range(0, rank * 4)?,
        })?;
        frame.dense_gemv(DenseGemvCall {
            shape: DenseGemvShape::packed(1, hidden, rank),
            dtype: DenseDtype::Bf16,
            w: range_of(gain_abs, up_bytes)?,
            x: mid_buf.range(0, rank * 4)?,
            y: y_buf.range(0, hidden * 4)?,
        })?;
        frame.dense_gemv(DenseGemvCall {
            shape: DenseGemvShape::packed(1, hidden, rank),
            dtype: DenseDtype::Bf16,
            w: range_of(forget_abs, up_bytes)?,
            x: mid_buf.range(0, rank * 4)?,
            y: y_buf.range(hidden * 4, hidden * 4)?,
        })?;
        frame.drain()?;
        drop(copies);
        drop(mid_buf);
        drop(x_buf);
        drop(y_buf);

        let both = self.read_y(2 * hidden)?;
        Ok([both[..hidden].to_vec(), both[hidden..].to_vec()])
    }

    /// Encodes up to 3 independent cross-pass controllers (`Query`, `Key`, `Value`) into ONE
    /// `MetalFrame` (9 BF16 projections, 1 GPU sync instead of 3).
    pub(crate) fn controllers_batch(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        names: [[&str; 3]; 3],
        inputs: [&[f32]; 3],
        [rank, hidden]: [usize; 2],
    ) -> Result<Option<[[Vec<f32>; 2]; 3]>, EngError> {
        if !batch_enabled() {
            return Ok(None);
        }
        let mut abs = [[0usize; 3]; 3];
        let mut in_offs = [0usize; 3];
        let mut x_floats = 0usize;
        let rank_stride = rank.next_multiple_of(4);
        for c in 0..3 {
            let x_len = inputs[c].len();
            in_offs[c] = x_floats;
            x_floats += x_len.next_multiple_of(4);
            let (Some(d), Some(g), Some(f)) = (
                self.cached_bf16_start(metadata, names[c][0], rank, x_len)?,
                self.cached_bf16_start(metadata, names[c][1], hidden, rank)?,
                self.cached_bf16_start(metadata, names[c][2], hidden, rank)?,
            ) else {
                return Ok(None);
            };
            self.ensure_bf16_copy(file_bytes, d, rank * x_len * 2)?;
            self.ensure_bf16_copy(file_bytes, g, hidden * rank * 2)?;
            self.ensure_bf16_copy(file_bytes, f, hidden * rank * 2)?;
            abs[c] = [d, g, f];
        }
        self.ensure_scratch(x_floats, 6 * hidden)?;
        self.ensure_aux(3 * rank_stride, 1)?;
        {
            let mut x_bytes = self.scratch_bytes.borrow_mut();
            x_bytes.clear();
            x_bytes.resize(x_floats * 4, 0);
            for (c, inp) in inputs.iter().enumerate() {
                let base = in_offs[c] * 4;
                for (j, &v) in inp.iter().enumerate() {
                    x_bytes[base + j * 4..base + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            self.x_buf.borrow().write(0, &x_bytes)?;
        }

        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let mid_buf = self.mid_buf.borrow();
        let copies = self.copies.borrow();
        let mut frame = self.ctx.frame();
        let range_of = |a: usize, bytes: usize| {
            if a.is_multiple_of(4) && a + bytes <= self.pages.bytes() {
                self.pages.range(a, bytes)
            } else {
                copies
                    .get(&(a, bytes))
                    .expect("cached BF16 copy")
                    .range(0, bytes)
            }
        };
        let up_bytes = hidden * rank * 2;
        for c in 0..3 {
            let x_len = inputs[c].len();
            let down_bytes = rank * x_len * 2;
            let mid_off = c * rank_stride * 4;
            let y_off = c * 2 * hidden * 4;
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, rank, x_len),
                dtype: DenseDtype::Bf16,
                w: range_of(abs[c][0], down_bytes)?,
                x: x_buf.range(in_offs[c] * 4, x_len * 4)?,
                y: mid_buf.range(mid_off, rank * 4)?,
            })?;
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, hidden, rank),
                dtype: DenseDtype::Bf16,
                w: range_of(abs[c][1], up_bytes)?,
                x: mid_buf.range(mid_off, rank * 4)?,
                y: y_buf.range(y_off, hidden * 4)?,
            })?;
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, hidden, rank),
                dtype: DenseDtype::Bf16,
                w: range_of(abs[c][2], up_bytes)?,
                x: mid_buf.range(mid_off, rank * 4)?,
                y: y_buf.range(y_off + hidden * 4, hidden * 4)?,
            })?;
        }
        frame.drain()?;
        drop(copies);
        drop(mid_buf);
        drop(x_buf);
        drop(y_buf);

        let all = self.read_y(6 * hidden)?;
        Ok(Some(std::array::from_fn(|c| {
            let base = c * 2 * hidden;
            [
                all[base..base + hidden].to_vec(),
                all[base + hidden..base + 2 * hidden].to_vec(),
            ]
        })))
    }

    /// Encodes all routed experts (`w13` -> softcap SwiGLU -> `w2` -> weighted sum) into one
    /// `MetalFrame` (1 GPU sync per MoE layer instead of `2 * top_k`, zero CPU activation work).
    pub(crate) fn project_moe_experts(
        &self,
        file_bytes: &[u8],
        input: &[f32],
        hidden: usize,
        caps: [f32; 2],
        experts: &[FpQuantExpertItem],
    ) -> Result<Vec<f32>, EngError> {
        if experts.is_empty() {
            return Ok(vec![0.0; hidden]);
        }
        let max_pairs = experts.iter().map(|e| e.w13_rows).max().unwrap_or(0);
        let max_mid = experts.iter().map(|e| e.w2_cols).max().unwrap_or(0);
        self.ensure_scratch(input.len(), max_pairs.max(hidden))?;
        self.ensure_aux(max_mid, hidden)?;
        self.write_x(input)?;

        // Keep fallback copies alive for the frame's lifetime if any expert touches the last partial page.
        let mut fallback_bufs: Vec<DeviceBuffer> = Vec::new();
        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let mid_buf = self.mid_buf.borrow();
        let acc_buf = self.acc_buf.borrow();

        let mut frame = self.ctx.frame();
        frame.zero(&acc_buf.range(0, hidden * 4)?)?;

        for ex in experts {
            if ex.w13_outer == 0.0 || ex.w2_outer == 0.0 || ex.route_weight == 0.0 {
                continue;
            }
            let Some((c13_len, s13_len)) = ex.w13_mode.byte_lengths(ex.w13_rows, ex.w13_cols)
            else {
                return Err(EngError::BadRequest(format!(
                    "invalid w13 fp_quant geometry {:?} {}x{}",
                    ex.w13_mode, ex.w13_rows, ex.w13_cols
                )));
            };
            let Some((c2_len, s2_len)) = ex.w2_mode.byte_lengths(ex.w2_rows, ex.w2_cols) else {
                return Err(EngError::BadRequest(format!(
                    "invalid w2 fp_quant geometry {:?} {}x{}",
                    ex.w2_mode, ex.w2_rows, ex.w2_cols
                )));
            };
            // Encode w13: x_buf -> y_buf[0..w13_rows]
            encode_fp_quant(
                &self.ctx,
                &self.pages,
                file_bytes,
                self.file_len,
                &mut fallback_bufs,
                &mut frame,
                ex.w13_mode,
                ex.w13_codes_abs,
                c13_len,
                ex.w13_scales_abs,
                s13_len,
                ex.w13_rows,
                ex.w13_cols,
                ex.w13_outer,
                x_buf.range(0, ex.w13_cols * 4)?,
                y_buf.range(0, ex.w13_rows * 4)?,
            )?;
            // Encode softcap SwiGLU: y_buf[0..2*w2_cols] -> mid_buf[0..w2_cols]
            frame.fp_quant_softcap_swiglu(
                y_buf.range(0, ex.w2_cols * 8)?,
                mid_buf.range(0, ex.w2_cols * 4)?,
                ex.w2_cols,
                caps[0],
                caps[1],
            )?;
            // Encode w2: mid_buf[0..w2_cols] -> y_buf[0..w2_rows]
            encode_fp_quant(
                &self.ctx,
                &self.pages,
                file_bytes,
                self.file_len,
                &mut fallback_bufs,
                &mut frame,
                ex.w2_mode,
                ex.w2_codes_abs,
                c2_len,
                ex.w2_scales_abs,
                s2_len,
                ex.w2_rows,
                ex.w2_cols,
                ex.w2_outer,
                mid_buf.range(0, ex.w2_cols * 4)?,
                y_buf.range(0, ex.w2_rows * 4)?,
            )?;
            // Accumulate acc_buf += route_weight * y_buf[0..hidden]
            frame.fp_quant_weighted_add(
                acc_buf.range(0, hidden * 4)?,
                y_buf.range(0, hidden * 4)?,
                hidden,
                ex.route_weight,
            )?;
        }
        frame.drain()?;
        drop(fallback_bufs);
        let raw = acc_buf.read(0, hidden * 4)?;
        drop(acc_buf);
        drop(mid_buf);
        drop(x_buf);
        drop(y_buf);
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// Resolves `name` as a BF16 2D projection and returns its file byte start. For any non-BF16
    /// tensor, it returns `Ok(None)`.
    fn bf16_start(
        metadata: &SafetensorsShardReader,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<usize>, EngError> {
        let Some(tensor) = metadata.tensor(name) else {
            return Err(EngError::BadRequest(format!("missing {name}")));
        };
        if tensor.dtype() != "BF16" {
            return Ok(None);
        }
        let [stored_rows, stored_cols] = tensor.shape() else {
            return Err(EngError::BadRequest(format!("{name} is not a matrix")));
        };
        if *stored_cols != cols as u64 || *stored_rows < rows as u64 || cols == 0 {
            return Err(EngError::BadRequest(format!(
                "{name} projection dimensions disagree with its input or output"
            )));
        }
        Ok(metadata.absolute_range(name).map(|r| r.start))
    }

    /// Reads one f32/bf16 scalar from `name` at index `idx`.
    fn read_scalar(
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        name: &str,
        idx: usize,
    ) -> Result<f32, EngError> {
        let tensor = metadata
            .tensor(name)
            .ok_or_else(|| EngError::BadRequest(format!("missing {name}")))?;
        let width = match tensor.dtype() {
            "BF16" => 2usize,
            "F32" => 4usize,
            _ => return Err(EngError::BadRequest(format!("expected float in {name}"))),
        };
        let range = metadata
            .absolute_range(name)
            .ok_or_else(|| EngError::BadRequest(format!("missing range for {name}")))?;
        let off = checked_tensor_subrange(&range, idx, width, file_bytes.len(), name)?;
        let slice = checked_file_slice(file_bytes, off, width, name)?;
        Ok(if width == 2 {
            f32::from_bits(u32::from(u16::from_le_bytes([slice[0], slice[1]])) << 16)
        } else {
            f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
        })
    }

    fn expert_descriptor(
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        name: &str,
        expert: usize,
    ) -> Result<(FpQuantMode, usize, usize, usize, usize, f32), EngError> {
        let tensor = metadata
            .tensor(name)
            .ok_or_else(|| EngError::BadRequest(format!("missing {name}")))?;
        let [experts, rows, stored_cols] = tensor.shape() else {
            return Err(EngError::BadRequest(format!(
                "{name} must have expert, row and column axes"
            )));
        };
        if expert >= *experts as usize {
            return Err(EngError::BadRequest(format!(
                "expert {expert} escapes {name}"
            )));
        }
        let (mode, cols, outer) = match tensor.dtype() {
            "U8" => {
                let amax =
                    Self::read_scalar(metadata, file_bytes, &format!("{name}_amax"), expert)?;
                let divisor = Self::read_scalar(
                    metadata,
                    file_bytes,
                    &format!("{name}_outer_scale_denominator"),
                    0,
                )?;
                let scale = amax / divisor;
                if !amax.is_finite()
                    || amax < 0.0
                    || !divisor.is_finite()
                    || divisor <= 0.0
                    || !scale.is_finite()
                    || (scale == 0.0 && amax != 0.0)
                {
                    return Err(EngError::BadRequest(format!(
                        "invalid NVFP4 outer scale for {name}"
                    )));
                }
                let cols = (*stored_cols as usize)
                    .checked_mul(2)
                    .ok_or_else(|| EngError::BadRequest(format!("{name} NVFP4 width overflows")))?;
                (FpQuantMode::Nvfp4, cols, scale)
            }
            "F8_E4M3" => (FpQuantMode::Mxfp8, *stored_cols as usize, 1.0),
            _ => {
                return Err(EngError::BadRequest(format!(
                    "unsupported expert precision for {name}"
                )));
            }
        };
        let rows = *rows as usize;
        let Some((code_len, scale_len)) = mode.byte_lengths(rows, cols) else {
            return Err(EngError::BadRequest(format!(
                "invalid packed expert geometry for {name}"
            )));
        };
        let codes_range = metadata
            .absolute_range(name)
            .ok_or_else(|| EngError::BadRequest(format!("missing {name}")))?;
        let scales_range = metadata
            .absolute_range(&format!("{name}_scale"))
            .ok_or_else(|| EngError::BadRequest(format!("missing {name}_scale")))?;
        let codes_abs =
            checked_tensor_subrange(&codes_range, expert, code_len, file_bytes.len(), name)?;
        let scales_abs = checked_tensor_subrange(
            &scales_range,
            expert,
            scale_len,
            file_bytes.len(),
            &format!("{name}_scale"),
        )?;
        Ok((mode, codes_abs, scales_abs, rows, cols, outer))
    }

    /// Cached version of [`Self::bf16_start`].
    pub(super) fn cached_bf16_start(
        &self,
        metadata: &SafetensorsShardReader,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<usize>, EngError> {
        let key = (name.to_owned(), rows, cols);
        if let Some(&cached) = self.bf16_cache.borrow().get(&key) {
            return Ok(cached);
        }
        let val = Self::bf16_start(metadata, name, rows, cols)?;
        self.bf16_cache.borrow_mut().insert(key, val);
        Ok(val)
    }

    pub(super) fn cached_moe_stack(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        name: &str,
    ) -> Result<MoeStackMeta, EngError> {
        if let Some(meta) = self.moe_cache.borrow().get(name) {
            return Ok(meta.clone());
        }
        let tensor = metadata
            .tensor(name)
            .ok_or_else(|| EngError::BadRequest(format!("missing {name}")))?;
        let [experts, rows, stored_cols] = tensor.shape() else {
            return Err(EngError::BadRequest(format!(
                "{name} must have expert, row and column axes"
            )));
        };
        let n_experts = *experts as usize;
        let rows = *rows as usize;
        let (mode, cols, outer_scales) = match tensor.dtype() {
            "U8" => {
                let divisor = Self::read_scalar(
                    metadata,
                    file_bytes,
                    &format!("{name}_outer_scale_denominator"),
                    0,
                )?;
                if !divisor.is_finite() || divisor <= 0.0 {
                    return Err(EngError::BadRequest(format!(
                        "invalid NVFP4 outer scale denominator for {name}"
                    )));
                }
                let amax_name = format!("{name}_amax");
                let mut scales = Vec::with_capacity(n_experts);
                for e in 0..n_experts {
                    let amax = Self::read_scalar(metadata, file_bytes, &amax_name, e)?;
                    let scale = amax / divisor;
                    if !amax.is_finite()
                        || amax < 0.0
                        || !scale.is_finite()
                        || (scale == 0.0 && amax != 0.0)
                    {
                        return Err(EngError::BadRequest(format!(
                            "invalid NVFP4 outer scale for {name}"
                        )));
                    }
                    scales.push(scale);
                }
                let cols = (*stored_cols as usize)
                    .checked_mul(2)
                    .ok_or_else(|| EngError::BadRequest(format!("{name} NVFP4 width overflows")))?;
                (FpQuantMode::Nvfp4, cols, scales)
            }
            "F8_E4M3" => (
                FpQuantMode::Mxfp8,
                *stored_cols as usize,
                vec![1.0; n_experts],
            ),
            _ => {
                return Err(EngError::BadRequest(format!(
                    "unsupported expert precision for {name}"
                )));
            }
        };
        let Some((code_len, scale_len)) = mode.byte_lengths(rows, cols) else {
            return Err(EngError::BadRequest(format!(
                "invalid packed expert geometry for {name}"
            )));
        };
        let codes_range = metadata
            .absolute_range(name)
            .ok_or_else(|| EngError::BadRequest(format!("missing {name}")))?;
        let scales_range = metadata
            .absolute_range(&format!("{name}_scale"))
            .ok_or_else(|| EngError::BadRequest(format!("missing {name}_scale")))?;
        let (codes_abs, code_bytes_total, scales_abs, scale_bytes_total) =
            checked_moe_stack_extents(MoeExtentCheck {
                n_experts,
                code_len,
                scale_len,
                codes: &codes_range,
                scales: &scales_range,
                file_len: file_bytes.len().min(self.file_len),
                name,
            })?;
        let meta = MoeStackMeta {
            mode,
            n_experts,
            rows,
            cols,
            codes_abs,
            code_bytes_total,
            scales_abs,
            scale_bytes_total,
            outer_scales,
        };
        self.moe_cache
            .borrow_mut()
            .insert(name.to_owned(), meta.clone());
        Ok(meta)
    }

    /// Batched BF16 attention projections driven directly from shard metadata (1 MetalFrame sync).
    pub(crate) fn attention_projections<const N: usize>(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        inputs: [&[f32]; 3],
        requests: [Option<(usize, &str, usize)>; N],
    ) -> Result<Option<[Vec<f32>; N]>, EngError> {
        if !batch_enabled() {
            return Ok(None);
        }
        let mut items: [Option<Bf16BatchItem>; N] = [None; N];
        for (i, req) in requests.into_iter().enumerate() {
            let Some((input_idx, name, rows)) = req else {
                continue;
            };
            let cols = inputs[input_idx].len();
            let Some(abs_start) = self.cached_bf16_start(metadata, name, rows, cols)? else {
                return Ok(None);
            };
            items[i] = Some(Bf16BatchItem {
                input_idx,
                abs_start,
                rows,
                cols,
            });
        }
        self.project_bf16_batch(file_bytes, inputs, items).map(Some)
    }

    /// Batched 3-projection cross-pass controller driven from shard metadata (1 MetalFrame sync).
    pub(crate) fn controller(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        [down, gain, forget]: [&str; 3],
        x: &[f32],
        [rank, hidden]: [usize; 2],
    ) -> Result<Option<[Vec<f32>; 2]>, EngError> {
        if !batch_enabled() {
            return Ok(None);
        }
        let (Some(d), Some(g), Some(f)) = (
            self.cached_bf16_start(metadata, down, rank, x.len())?,
            self.cached_bf16_start(metadata, gain, hidden, rank)?,
            self.cached_bf16_start(metadata, forget, hidden, rank)?,
        ) else {
            return Ok(None);
        };
        self.project_bf16_controller(file_bytes, [d, g, f], [rank, hidden], x)
            .map(Some)
    }

    /// Single-expert fallback projection driven from shard metadata.
    pub(crate) fn single_expert(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        name: &str,
        expert: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let (mode, codes_abs, scales_abs, rows, cols, outer) =
            Self::expert_descriptor(metadata, file_bytes, name, expert)?;
        if x.len() != cols {
            return Err(EngError::BadRequest(format!(
                "invalid packed expert input for {name}"
            )));
        }
        if outer == 0.0 {
            return Ok(vec![0.0; rows]);
        }
        self.project_fp_quant(
            file_bytes, mode, codes_abs, scales_abs, rows, cols, outer, x,
        )
    }

    /// Batched all-experts MoE (`w13` -> softcap SwiGLU -> `w2` -> weighted sum) in one `MetalFrame`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn batched_experts(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        [gate_up, down]: [&str; 2],
        selected: &[usize],
        input: &[f32],
        hidden: usize,
        caps: [f32; 2],
        weight_of: impl Fn(usize) -> f32,
    ) -> Result<Option<Vec<f32>>, EngError> {
        if !batch_enabled() {
            return Ok(None);
        }
        if selected.is_empty() {
            return Ok(Some(vec![0.0; hidden]));
        }
        if fused_moe_enabled() && selected.len() <= FP_QUANT_MAX_MOE_EXPERTS {
            let w13 = self.cached_moe_stack(metadata, file_bytes, gate_up)?;
            let w2 = self.cached_moe_stack(metadata, file_bytes, down)?;
            if input.len() != w13.cols
                || w13.rows != 2 * w2.cols
                || w2.rows != hidden
                || w13.n_experts != w2.n_experts
            {
                return Err(EngError::BadRequest(format!(
                    "invalid Inkling expert shapes for {gate_up}/{down}"
                )));
            }
            let mut slots = Vec::with_capacity(selected.len());
            let mut max_id = 0usize;
            for &id in selected {
                if id >= w13.n_experts {
                    return Err(EngError::BadRequest(format!(
                        "expert {id} escapes {gate_up}"
                    )));
                }
                max_id = max_id.max(id);
                slots.push(FpQuantMoeSlot {
                    expert_id: id as u32,
                    w13_outer: w13.outer_scales[id],
                    w2_outer: w2.outer_scales[id],
                    route_weight: weight_of(id),
                });
            }
            let eff_experts = max_id + 1;
            let c13_stride = w13.code_bytes_total / w13.n_experts;
            let s13_stride = w13.scale_bytes_total / w13.n_experts;
            let c2_stride = w2.code_bytes_total / w2.n_experts;
            let s2_stride = w2.scale_bytes_total / w2.n_experts;
            let (c13_base, c13_off, c13_span) = checked_strided_aligned_span(
                w13.codes_abs,
                eff_experts,
                c13_stride,
                "batched w13 codes",
            )?;
            let (s13_base, s13_off, s13_span) = checked_strided_aligned_span(
                w13.scales_abs,
                eff_experts,
                s13_stride,
                "batched w13 scales",
            )?;
            let (c2_base, c2_off, c2_span) = checked_strided_aligned_span(
                w2.codes_abs,
                eff_experts,
                c2_stride,
                "batched w2 codes",
            )?;
            let (s2_base, s2_off, s2_span) = checked_strided_aligned_span(
                w2.scales_abs,
                eff_experts,
                s2_stride,
                "batched w2 scales",
            )?;
            let pb = self.pages.bytes();
            if c13_base + c13_span <= pb
                && s13_base + s13_span <= pb
                && c2_base + c2_span <= pb
                && s2_base + s2_span <= pb
            {
                let n_used = slots.len();
                let n_pairs = w2.cols;
                self.ensure_scratch(input.len(), n_used * hidden)?;
                self.ensure_aux(n_used * n_pairs, hidden)?;
                self.write_x(input)?;

                let x_buf = self.x_buf.borrow();
                let y_buf = self.y_buf.borrow();
                let mid_buf = self.mid_buf.borrow();
                let acc_buf = self.acc_buf.borrow();
                let mut frame = self.ctx.frame();
                frame.fp_quant_moe(FpQuantMoeCall {
                    w13_mode: w13.mode,
                    w13_codes: self.pages.range(c13_base, c13_span)?,
                    w13_codes_off: c13_off,
                    w13_scales: self.pages.range(s13_base, s13_span)?,
                    w13_scales_off: s13_off,
                    w2_mode: w2.mode,
                    w2_codes: self.pages.range(c2_base, c2_span)?,
                    w2_codes_off: c2_off,
                    w2_scales: self.pages.range(s2_base, s2_span)?,
                    w2_scales_off: s2_off,
                    n_experts: eff_experts,
                    n_pairs,
                    hidden,
                    caps,
                    slots: &slots,
                    x: x_buf.range(0, hidden * 4)?,
                    mid: mid_buf.range(0, n_used * n_pairs * 4)?,
                    y_slots: y_buf.range(0, n_used * hidden * 4)?,
                    out: acc_buf.range(0, hidden * 4)?,
                })?;
                frame.drain()?;
                let raw = acc_buf.read(0, hidden * 4)?;
                drop(acc_buf);
                drop(mid_buf);
                drop(x_buf);
                drop(y_buf);
                return Ok(Some(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect(),
                ));
            }
        }
        let mut items = Vec::with_capacity(selected.len());
        for &id in selected {
            let (w13_mode, w13_codes_abs, w13_scales_abs, w13_rows, w13_cols, w13_outer) =
                Self::expert_descriptor(metadata, file_bytes, gate_up, id)?;
            let (w2_mode, w2_codes_abs, w2_scales_abs, w2_rows, w2_cols, w2_outer) =
                Self::expert_descriptor(metadata, file_bytes, down, id)?;
            if input.len() != w13_cols || w13_rows != 2 * w2_cols || w2_rows != hidden {
                return Err(EngError::BadRequest(format!(
                    "invalid Inkling expert shapes for {gate_up}/{down}"
                )));
            }
            items.push(FpQuantExpertItem {
                w13_mode,
                w13_codes_abs,
                w13_scales_abs,
                w13_rows,
                w13_cols,
                w13_outer,
                w2_mode,
                w2_codes_abs,
                w2_scales_abs,
                w2_rows,
                w2_cols,
                w2_outer,
                route_weight: weight_of(id),
            });
        }
        self.project_moe_experts(file_bytes, input, hidden, caps, &items)
            .map(Some)
    }
}

/// Owned per-session Metal KV rings and short-conv histories for Inkling 2 Mini.
pub(crate) struct MetalRelativePart {
    pub(super) rings: Vec<RelativeRing>,
    pub(super) convs: Vec<super::metal_decode::VisitConvBufs>,
    pub(super) conv_synced: bool,
}

fn allocate_relative_rings(
    ctx: &MetalContext,
    shapes: &[RelativeAttentionShape],
) -> Result<Vec<RelativeRing>, EngError> {
    let mut rings = Vec::with_capacity(shapes.len());
    for &shape in shapes {
        let Some(bytes) = shape.region_bytes() else {
            return Err(EngError::BadRequest(format!(
                "invalid Metal relative attention shape: {shape:?}"
            )));
        };
        let k_cache = ctx.allocate(bytes[1])?;
        let v_cache = ctx.allocate(bytes[2])?;
        rings.push(RelativeRing {
            shape,
            k_cache,
            v_cache,
        });
    }
    Ok(rings)
}

pub(super) fn validate_relative_part(
    active_rings: &[RelativeRing],
    rd_dims: Option<(Option<usize>, Option<usize>)>,
    part: &MetalRelativePart,
) -> Result<(), EngError> {
    let n = active_rings.len();
    if n == 0 || n != part.rings.len() || part.convs.len() != n {
        return Err(EngError::BadRequest(format!(
            "Inkling Metal part count mismatch: active {n}, rings {}, convs {}",
            part.rings.len(),
            part.convs.len()
        )));
    }
    let head_bytes = super::metal_decode::SCONV_PAST
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("conv header byte overflow".to_owned()))?;
    let head_dim = crate::kernels::metal::RELATIVE_HEAD_DIM;
    for ((active, cand), conv) in active_rings
        .iter()
        .zip(part.rings.iter())
        .zip(part.convs.iter())
    {
        if active.shape != cand.shape {
            return Err(EngError::BadRequest(
                "Inkling Metal part visit shape mismatch".to_owned(),
            ));
        }
        let shape_kv = cand
            .shape
            .kv_heads
            .checked_mul(head_dim)
            .and_then(|w| w.checked_mul(head_bytes));
        let kv_ok = shape_kv == Some(conv.k_hist.bytes())
            && shape_kv == Some(conv.v_hist.bytes())
            && rd_dims.is_none_or(|(rd_kv, _)| rd_kv == shape_kv);
        let h_ok = match rd_dims {
            Some((_, rd_h)) => {
                rd_h == Some(conv.attn_hist.bytes()) && rd_h == Some(conv.mlp_hist.bytes())
            }
            None => {
                conv.attn_hist.bytes() > 0
                    && conv.attn_hist.bytes() == conv.mlp_hist.bytes()
                    && conv.attn_hist.bytes().is_multiple_of(head_bytes)
            }
        };
        if !kv_ok || !h_ok {
            return Err(EngError::BadRequest(
                "Inkling Metal part conv buffer size mismatch".to_owned(),
            ));
        }
    }
    Ok(())
}

impl MetalSafetensorsProjection {
    /// Allocates persistent Metal KV rings for every Inkling visit slot.
    pub(crate) fn init_relative_rings(
        &self,
        shapes: &[RelativeAttentionShape],
    ) -> Result<(), EngError> {
        let rings = allocate_relative_rings(&self.ctx, shapes)?;
        *self.rel_rings.borrow_mut() = rings;
        Ok(())
    }

    /// Allocates an isolated per-session KV-ring and conv-history set for Inkling Metal serving.
    pub(crate) fn allocate_relative_part(
        &self,
        shapes: &[RelativeAttentionShape],
        hidden: usize,
        kv_ch: usize,
    ) -> Result<MetalRelativePart, EngError> {
        if shapes.is_empty() || hidden == 0 || kv_ch == 0 {
            return Err(EngError::BadRequest(
                "Inkling Metal part requires non-empty shapes and positive dims".to_owned(),
            ));
        }
        let head_dim = crate::kernels::metal::RELATIVE_HEAD_DIM;
        for (i, shape) in shapes.iter().enumerate() {
            let expected = shape.kv_heads.checked_mul(head_dim);
            if expected != Some(kv_ch) {
                return Err(EngError::BadRequest(format!(
                    "Inkling Metal part visit {i} kv_ch mismatch: got {kv_ch}, expected {expected:?}"
                )));
            }
        }
        let rings = allocate_relative_rings(&self.ctx, shapes)?;
        let convs =
            super::metal_decode::allocate_visit_convs(&self.ctx, shapes.len(), hidden, kv_ch)?;
        Ok(MetalRelativePart {
            rings,
            convs,
            conv_synced: false,
        })
    }

    /// Returns the total byte footprint of one matching per-session KV-ring and conv-history set.
    pub(crate) fn relative_part_bytes(&self, hidden: usize) -> Result<u64, EngError> {
        let rings = self.rel_rings.borrow();
        if rings.is_empty() || hidden == 0 {
            return Err(EngError::BadRequest(
                "Inkling Metal part bytes require initialized rings and positive hidden".to_owned(),
            ));
        }
        let head_dim = crate::kernels::metal::RELATIVE_HEAD_DIM;
        let conv_header = super::metal_decode::SCONV_PAST
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("conv header byte overflow".to_owned()))?;
        let mut total = 0u64;
        for ring in rings.iter() {
            let Some(bytes) = ring.shape.region_bytes() else {
                return Err(EngError::BadRequest(format!(
                    "invalid Metal relative attention shape: {:?}",
                    ring.shape
                )));
            };
            let kv_ch =
                ring.shape.kv_heads.checked_mul(head_dim).ok_or_else(|| {
                    EngError::BadRequest("Inkling Metal kv_ch overflow".to_owned())
                })?;
            let conv_elems = kv_ch
                .checked_mul(2)
                .and_then(|n| n.checked_add(hidden.checked_mul(2)?))
                .and_then(|n| n.checked_mul(conv_header))
                .ok_or_else(|| {
                    EngError::BadRequest("Inkling Metal conv bytes overflow".to_owned())
                })?;
            let ring_bytes = (bytes[1] as u64)
                .checked_add(bytes[2] as u64)
                .and_then(|n| n.checked_add(conv_elems as u64))
                .ok_or_else(|| {
                    EngError::BadRequest("Inkling Metal part bytes overflow".to_owned())
                })?;
            total = total.checked_add(ring_bytes).ok_or_else(|| {
                EngError::BadRequest("Inkling Metal part bytes overflow".to_owned())
            })?;
        }
        Ok(total)
    }

    /// Allocates a new [`MetalRelativePart`] matching the active session rings and `hidden`.
    pub(crate) fn allocate_matching_relative_part(
        &self,
        hidden: usize,
    ) -> Result<MetalRelativePart, EngError> {
        let shapes: Vec<RelativeAttentionShape> =
            self.rel_rings.borrow().iter().map(|r| r.shape).collect();
        if shapes.is_empty() {
            return Err(EngError::BadRequest(
                "Inkling Metal rings must be initialized before allocating a session part"
                    .to_owned(),
            ));
        }
        let kv_ch = shapes[0]
            .kv_heads
            .checked_mul(crate::kernels::metal::RELATIVE_HEAD_DIM)
            .ok_or_else(|| EngError::BadRequest("Inkling Metal kv_ch overflow".to_owned()))?;
        self.allocate_relative_part(&shapes, hidden, kv_ch)
    }

    /// Atomically swaps `part` with the active session KV rings and conv histories.
    ///
    /// Rejects shape, count, or conv byte-size mismatches before modifying active state. Keep
    /// `part.conv_synced` false before resident decode initializes so no synced state is lost.
    pub(crate) fn swap_relative_part(&self, part: &mut MetalRelativePart) -> Result<(), EngError> {
        let mut active_rings = self
            .rel_rings
            .try_borrow_mut()
            .map_err(|_| EngError::BadRequest("Inkling Metal rings already borrowed".to_owned()))?;
        let mut rd_opt = self.resident_decode.try_borrow_mut().map_err(|_| {
            EngError::BadRequest("Inkling resident decode already borrowed".to_owned())
        })?;
        let head_bytes = super::metal_decode::SCONV_PAST
            .checked_mul(4)
            .ok_or_else(|| EngError::BadRequest("conv header byte overflow".to_owned()))?;
        let n = active_rings.len();
        let rd_dims = match rd_opt.as_ref() {
            Some(rd) if rd.n_visits == n && rd.visit_convs.len() == n => Some((
                rd.kv_ch.checked_mul(head_bytes),
                rd.hidden.checked_mul(head_bytes),
            )),
            Some(_) => {
                return Err(EngError::BadRequest(
                    "Inkling Metal part visit count mismatches resident decode".to_owned(),
                ));
            }
            None if part.conv_synced => {
                return Err(EngError::BadRequest(
                    "Inkling Metal part holds synced convs without active resident decode"
                        .to_owned(),
                ));
            }
            None => None,
        };
        validate_relative_part(&active_rings, rd_dims, part)?;
        std::mem::swap(&mut *active_rings, &mut part.rings);
        if let Some(rd) = rd_opt.as_mut() {
            std::mem::swap(&mut rd.visit_convs, &mut part.convs);
            std::mem::swap(&mut rd.conv_synced, &mut part.conv_synced);
        }
        Ok(())
    }

    pub(crate) fn has_relative_rings(&self) -> bool {
        !self.rel_rings.borrow().is_empty()
    }

    /// Returns the active [`crate::kernels::metal::RelativeKvFormat`] of `visit_slot`'s ring.
    pub(crate) fn relative_ring_format(
        &self,
        visit_slot: usize,
    ) -> Option<crate::kernels::metal::RelativeKvFormat> {
        self.rel_rings
            .borrow()
            .get(visit_slot)
            .map(|r| r.shape.format)
    }

    /// Reads logical positions `first_pos..first_pos + count` directly from `visit_slot`'s Metal K
    /// and V rings. Data arrives in canonical oldest-first raw-byte order with zero float
    /// conversion. Ring wraparound uses at most two contiguous bulk transfers per plane.
    pub(crate) fn read_relative_ring_raw_range(
        &self,
        visit_slot: usize,
        position: usize,
        first_pos: usize,
        count: usize,
        k_out: &mut [u8],
        v_out: &mut [u8],
    ) -> Result<(), EngError> {
        let rings = self.rel_rings.borrow();
        let Some(ring) = rings.get(visit_slot) else {
            return Err(EngError::Checkpoint(format!(
                "Inkling Metal raw ring read: missing visit {visit_slot}"
            )));
        };
        let capacity = ring.shape.capacity;
        let row_bytes = ring.shape.kv_heads * ring.shape.format.head_bytes();
        let need_bytes = count.checked_mul(row_bytes).ok_or_else(|| {
            EngError::MemoryPlan("Inkling Metal raw ring read byte size overflows".into())
        })?;
        if k_out.len() != need_bytes || v_out.len() != need_bytes {
            return Err(EngError::Checkpoint(format!(
                "Inkling Metal raw ring read visit {visit_slot}: buffer len ({}, {}) != expected {need_bytes}",
                k_out.len(),
                v_out.len()
            )));
        }
        let oldest = position.saturating_sub(capacity);
        if first_pos < oldest || first_pos.saturating_add(count) > position {
            return Err(EngError::Checkpoint(format!(
                "Inkling Metal raw ring read visit {visit_slot}: range {first_pos}..{} outside active {oldest}..{position}",
                first_pos.saturating_add(count)
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let start_slot = first_pos % capacity;
        let first_chunk = count.min(capacity - start_slot);
        let second_chunk = count - first_chunk;
        let first_bytes = first_chunk * row_bytes;
        k_out[..first_bytes]
            .copy_from_slice(&ring.k_cache.read(start_slot * row_bytes, first_bytes)?);
        v_out[..first_bytes]
            .copy_from_slice(&ring.v_cache.read(start_slot * row_bytes, first_bytes)?);
        if second_chunk > 0 {
            let second_bytes = second_chunk * row_bytes;
            k_out[first_bytes..].copy_from_slice(&ring.k_cache.read(0, second_bytes)?);
            v_out[first_bytes..].copy_from_slice(&ring.v_cache.read(0, second_bytes)?);
        }
        Ok(())
    }

    /// Writes `count` logical rows starting at `first_pos` (canonical oldest-first raw native
    /// bytes) directly into `visit_slot`'s Metal K or V ring. Set `is_value = false` for K
    /// and `is_value = true` for V. Writes land at exact modulo-capacity ring slots in at most two
    /// bulk transfers.
    pub(crate) fn write_relative_ring_raw_slice(
        &self,
        visit_slot: usize,
        first_pos: usize,
        count: usize,
        is_value: bool,
        src: &[u8],
    ) -> Result<(), EngError> {
        let rings = self.rel_rings.borrow();
        let Some(ring) = rings.get(visit_slot) else {
            return Err(EngError::Checkpoint(format!(
                "Inkling Metal raw ring write: missing visit {visit_slot}"
            )));
        };
        let capacity = ring.shape.capacity;
        let row_bytes = ring.shape.kv_heads * ring.shape.format.head_bytes();
        let need_bytes = count.checked_mul(row_bytes).ok_or_else(|| {
            EngError::MemoryPlan("Inkling Metal raw ring write byte size overflows".into())
        })?;
        if count > capacity || src.len() != need_bytes {
            return Err(EngError::Checkpoint(format!(
                "Inkling Metal raw ring write visit {visit_slot}: count={count} capacity={capacity} len={} != {need_bytes}",
                src.len()
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let target = if is_value {
            &ring.v_cache
        } else {
            &ring.k_cache
        };
        let start_slot = first_pos % capacity;
        let first_chunk = count.min(capacity - start_slot);
        let second_chunk = count - first_chunk;
        let first_bytes = first_chunk * row_bytes;
        target.write(start_slot * row_bytes, &src[..first_bytes])?;
        if second_chunk > 0 {
            target.write(0, &src[first_bytes..])?;
        }
        Ok(())
    }

    /// Reads canonical row-major K/V planes and leading fixed conv bytes directly into
    /// `self.rel_rings` unified-memory Metal buffers via shared `direct_restore_metal_rings`.
    pub(crate) fn try_direct_streaming_restore_relative_rings(
        &self,
        shape: &crate::family::step::snapshot::SnapshotShape,
        positions: usize,
        read: &mut dyn FnMut(
            &mut [crate::family::kv_disk::SlabTarget<'_>],
        ) -> std::result::Result<(), bool>,
    ) -> std::result::Result<Option<Vec<u8>>, bool> {
        let Ok(mut rings) = self.rel_rings.try_borrow_mut() else {
            return Ok(None);
        };
        try_direct_restore_relative_rings_slice(&mut rings, shape, positions, read)
    }

    /// Reads the active K and V rows (`min(position, capacity)`) for `visit_slot` from the
    /// persistent Metal relative-attention rings (`F32`, `F16`, or `Int8`), returning
    /// `(keys, values)` in canonical newest-first order widened to `f32`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn read_relative_ring_rows(
        &self,
        visit_slot: usize,
        position: usize,
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngError> {
        let rings = self.rel_rings.borrow();
        let Some(ring) = rings.get(visit_slot) else {
            return Ok(None);
        };
        let capacity = ring.shape.capacity;
        let kv_heads = ring.shape.kv_heads;
        let kv_width = kv_heads * crate::kernels::metal::RELATIVE_HEAD_DIM;
        let n_rows = position.min(capacity);
        if n_rows == 0 {
            return Ok(Some((Vec::new(), Vec::new())));
        }
        let row_bytes = kv_heads * ring.shape.format.head_bytes();
        let read_slots = if position <= capacity {
            n_rows
        } else {
            capacity
        };
        let keys = {
            let k_raw = ring.k_cache.read(0, read_slots * row_bytes)?;
            unpack_ring_newest_first(
                ring.shape.format,
                &k_raw,
                position,
                capacity,
                kv_heads,
                kv_width,
            )
        };
        let values = {
            let v_raw = ring.v_cache.read(0, read_slots * row_bytes)?;
            unpack_ring_newest_first(
                ring.shape.format,
                &v_raw,
                position,
                capacity,
                kv_heads,
                kv_width,
            )
        };
        Ok(Some((keys, values)))
    }

    /// Writes `keys_newest_first` and `values_newest_first` (length `min(position, capacity)`)
    /// back into the persistent Metal rings (`F32`, `F16`, or `Int8`) for `visit_slot` at their
    /// exact modulo-capacity ring slots.
    pub(crate) fn write_relative_ring_rows(
        &self,
        visit_slot: usize,
        position: usize,
        keys_newest_first: &std::collections::VecDeque<std::sync::Arc<Vec<f32>>>,
        values_newest_first: &std::collections::VecDeque<std::sync::Arc<Vec<f32>>>,
    ) -> Result<(), EngError> {
        let rings = self.rel_rings.borrow();
        let Some(ring) = rings.get(visit_slot) else {
            return Ok(());
        };
        let capacity = ring.shape.capacity;
        let kv_heads = ring.shape.kv_heads;
        let kv_width = kv_heads * crate::kernels::metal::RELATIVE_HEAD_DIM;
        let n_rows = position.min(capacity);
        if keys_newest_first.len() != n_rows || values_newest_first.len() != n_rows {
            return Err(EngError::Checkpoint(format!(
                "Inkling Metal ring restore visit {visit_slot}: row count ({}, {}) != expected {n_rows}",
                keys_newest_first.len(),
                values_newest_first.len()
            )));
        }
        if n_rows == 0 {
            return Ok(());
        }
        {
            let k_buf = pack_ring_newest_first(
                ring.shape.format,
                keys_newest_first,
                position,
                capacity,
                kv_heads,
                kv_width,
            )?;
            ring.k_cache.write(0, &k_buf)?;
        }
        {
            let v_buf = pack_ring_newest_first(
                ring.shape.format,
                values_newest_first,
                position,
                capacity,
                kv_heads,
                kv_width,
            )?;
            ring.v_cache.write(0, &v_buf)?;
        }
        Ok(())
    }

    pub(super) fn ensure_rel_table(&self, name: &str, values: &[f32]) -> Result<(), EngError> {
        if self.rel_tables.borrow().contains_key(name) {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let buf = self.ctx.upload(&bytes)?;
        self.rel_tables.borrow_mut().insert(name.to_owned(), buf);
        Ok(())
    }

    fn ensure_pos_buf(&self, count: usize) -> Result<(), EngError> {
        let need = count.max(1) * 4;
        if self.attn_pos_buf.borrow().bytes() < need {
            *self.attn_pos_buf.borrow_mut() = self.ctx.allocate(need)?;
        }
        Ok(())
    }

    fn pack_rel_inputs(
        &self,
        rows: &[RelativeAttnInput<'_>],
        use_tiled: bool,
        [q_ch, kv_ch, rel_len, sinks_len]: [usize; 4],
        row_floats: usize,
    ) -> Result<(), EngError> {
        fn planes<'a>(
            r: &RelativeAttnInput<'a>,
            [q, kv, rel, sinks]: [usize; 4],
        ) -> [(&'a [f32], usize); 6] {
            [
                (r.q, q),
                (r.k, kv),
                (r.v, kv),
                (r.relative, rel),
                (r.sinks, sinks),
                (r.gates, q),
            ]
        }
        let lens = [q_ch, kv_ch, rel_len, sinks_len];
        let mut in_bytes = self.scratch_bytes.borrow_mut();
        in_bytes.clear();
        in_bytes.reserve(rows.len() * row_floats * 4);
        if use_tiled {
            // Pack 6 contiguous per-plane buffers: Q, K, V, relative, sinks, gates.
            for p in 0..6 {
                for r in rows {
                    let (src, want) = planes(r, lens)[p];
                    debug_assert_eq!(src.len(), want);
                    for &v in src {
                        in_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        } else {
            for r in rows {
                for (src, want) in planes(r, lens) {
                    debug_assert_eq!(src.len(), want);
                    for &v in src {
                        in_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        self.x_buf.borrow().write(0, &in_bytes)
    }

    /// Runs causal resident Metal relative attention for `rows.len()` consecutive tokens starting
    /// at `first_pos` and chains the `wo_name` BF16 output projection in ONE `MetalFrame`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn relative_attention_prefill_batch(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        visit_slot: usize,
        first_pos: usize,
        table_name: &str,
        table_f32: &[f32],
        wo_name: &str,
        hidden: usize,
        rows: &[RelativeAttnInput<'_>],
    ) -> Result<Option<Vec<Vec<f32>>>, EngError> {
        let m = rows.len();
        if m == 0 {
            return Ok(Some(Vec::new()));
        }
        let shape = {
            let rings = self.rel_rings.borrow();
            let Some(ring) = rings.get(visit_slot) else {
                return Ok(None);
            };
            ring.shape
        };
        let q_ch = shape.query_heads * crate::kernels::metal::RELATIVE_HEAD_DIM;
        let kv_ch = shape.kv_heads * crate::kernels::metal::RELATIVE_HEAD_DIM;
        let rel_len = shape.query_heads * shape.relative_dims;
        let sinks_len = shape.query_heads;
        let Some(wo_abs) = self.cached_bf16_start(metadata, wo_name, hidden, q_ch)? else {
            return Ok(None);
        };
        let wo_bytes = hidden * q_ch * 2;
        self.ensure_bf16_copy(file_bytes, wo_abs, wo_bytes)?;
        self.ensure_rel_table(table_name, table_f32)?;

        let use_tiled = m >= 2 && m <= shape.capacity && tiled_rel_attn_enabled();
        let row_floats = q_ch + kv_ch + kv_ch + rel_len + sinks_len + q_ch;
        self.ensure_scratch(m * row_floats, m * hidden)?;
        self.ensure_aux(m * q_ch, 1)?;
        if !use_tiled {
            self.ensure_pos_buf(m)?;
        }

        let first_pos_i32 = i32::try_from(first_pos)
            .map_err(|_| EngError::BadRequest("position overflows i32".to_owned()))?;
        self.pack_rel_inputs(
            rows,
            use_tiled,
            [q_ch, kv_ch, rel_len, sinks_len],
            row_floats,
        )?;
        if !use_tiled {
            let mut pos_bytes = Vec::with_capacity(m * 4);
            for t in 0..m {
                let p = i32::try_from(first_pos + t)
                    .map_err(|_| EngError::BadRequest("position overflows i32".to_owned()))?;
                pos_bytes.extend_from_slice(&p.to_le_bytes());
            }
            self.attn_pos_buf.borrow().write(0, &pos_bytes)?;
        }
        self.attn_status_buf
            .borrow()
            .write(0, &0i32.to_le_bytes())?;

        let rings = self.rel_rings.borrow();
        let ring = &rings[visit_slot];
        let tables = self.rel_tables.borrow();
        let table_buf = tables.get(table_name).expect("cached rel table");
        let x_buf = self.x_buf.borrow();
        let mid_buf = self.mid_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let pos_buf = self.attn_pos_buf.borrow();
        let status_buf = self.attn_status_buf.borrow();
        let copies = self.copies.borrow();

        let mut frame = self.ctx.frame();
        if use_tiled {
            let o_q = 0usize;
            let o_k = o_q + m * q_ch;
            let o_v = o_k + m * kv_ch;
            let o_rel = o_v + m * kv_ch;
            let o_sinks = o_rel + m * rel_len;
            let o_gates = o_sinks + m * sinks_len;
            frame.relative_attention_batch(RelativeAttentionBatchCall {
                shape,
                n_tokens: m,
                first_pos: first_pos_i32,
                out: mid_buf.range(0, m * q_ch * 4)?,
                k_cache: ring.k_cache.range(0, ring.k_cache.bytes())?,
                v_cache: ring.v_cache.range(0, ring.v_cache.bytes())?,
                status: status_buf.range(0, 4)?,
                q: x_buf.range(o_q * 4, m * q_ch * 4)?,
                k: x_buf.range(o_k * 4, m * kv_ch * 4)?,
                v: x_buf.range(o_v * 4, m * kv_ch * 4)?,
                relative: x_buf.range(o_rel * 4, m * rel_len * 4)?,
                table: table_buf.range(0, table_buf.bytes())?,
                sinks: x_buf.range(o_sinks * 4, m * sinks_len * 4)?,
                gates: x_buf.range(o_gates * 4, m * q_ch * 4)?,
            })?;
        } else {
            for t in 0..m {
                let base = t * row_floats;
                let o_q = base;
                let o_k = o_q + q_ch;
                let o_v = o_k + kv_ch;
                let o_rel = o_v + kv_ch;
                let o_sinks = o_rel + rel_len;
                let o_gates = o_sinks + sinks_len;
                frame.relative_attention(RelativeAttentionCall {
                    shape,
                    out: mid_buf.range(t * q_ch * 4, q_ch * 4)?,
                    k_cache: ring.k_cache.range(0, ring.k_cache.bytes())?,
                    v_cache: ring.v_cache.range(0, ring.v_cache.bytes())?,
                    status: status_buf.range(0, 4)?,
                    q: x_buf.range(o_q * 4, q_ch * 4)?,
                    k: x_buf.range(o_k * 4, kv_ch * 4)?,
                    v: x_buf.range(o_v * 4, kv_ch * 4)?,
                    relative: x_buf.range(o_rel * 4, rel_len * 4)?,
                    table: table_buf.range(0, table_buf.bytes())?,
                    sinks: x_buf.range(o_sinks * 4, sinks_len * 4)?,
                    gates: x_buf.range(o_gates * 4, q_ch * 4)?,
                    pos: pos_buf.range(t * 4, 4)?,
                })?;
            }
        }
        let w_range = if wo_abs.is_multiple_of(4) && wo_abs + wo_bytes <= self.pages.bytes() {
            self.pages.range(wo_abs, wo_bytes)?
        } else {
            copies
                .get(&(wo_abs, wo_bytes))
                .expect("cached BF16 copy")
                .range(0, wo_bytes)?
        };
        encode_bf16_tiled(&mut frame, w_range, &mid_buf, 0, &y_buf, 0, m, hidden, q_ch)?;
        frame.drain()?;

        let status_raw = status_buf.read(0, 4)?;
        let status =
            i32::from_le_bytes([status_raw[0], status_raw[1], status_raw[2], status_raw[3]]);
        drop(copies);
        drop(status_buf);
        drop(pos_buf);
        drop(y_buf);
        drop(mid_buf);
        drop(x_buf);
        drop(tables);
        drop(rings);
        if status != 0 {
            return Err(EngError::Backend {
                operation: "inkling_metal_relative_attention",
                message: format!("non-finite or invalid step state (status={status:#x})"),
            });
        }
        let all_y = self.read_y(m * hidden)?;
        Ok(Some(
            all_y.chunks_exact(hidden).map(|c| c.to_vec()).collect(),
        ))
    }

    /// Runs one single-token decode step of resident Metal relative attention + chained `wo_ud`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn relative_attention_step(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        visit_slot: usize,
        pos: usize,
        table_name: &str,
        table_f32: &[f32],
        wo_name: &str,
        hidden: usize,
        row: RelativeAttnInput<'_>,
    ) -> Result<Option<Vec<f32>>, EngError> {
        let Some(mut out) = self.relative_attention_prefill_batch(
            metadata,
            file_bytes,
            visit_slot,
            pos,
            table_name,
            table_f32,
            wo_name,
            hidden,
            &[row],
        )?
        else {
            return Ok(None);
        };
        Ok(out.pop())
    }

    /// Runs one BF16 projection across `inputs.len()` rows using tiled `dense_gemm` in 1 frame.
    pub(crate) fn project_bf16_multi(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        name: &str,
        rows: usize,
        inputs: &[&[f32]],
    ) -> Result<Option<Vec<Vec<f32>>>, EngError> {
        let m = inputs.len();
        if m == 0 {
            return Ok(Some(Vec::new()));
        }
        let cols = inputs[0].len();
        let Some(abs_start) = self.cached_bf16_start(metadata, name, rows, cols)? else {
            return Ok(None);
        };
        let w_bytes = rows * cols * 2;
        self.ensure_bf16_copy(file_bytes, abs_start, w_bytes)?;
        self.ensure_scratch(m * cols, m * rows)?;
        {
            let mut x_bytes = self.scratch_bytes.borrow_mut();
            x_bytes.clear();
            x_bytes.reserve(m * cols * 4);
            for inp in inputs {
                for &v in *inp {
                    x_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            self.x_buf.borrow().write(0, &x_bytes)?;
        }
        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let copies = self.copies.borrow();
        let w_range = if abs_start.is_multiple_of(4) && abs_start + w_bytes <= self.pages.bytes() {
            self.pages.range(abs_start, w_bytes)?
        } else {
            copies
                .get(&(abs_start, w_bytes))
                .expect("cached BF16 copy")
                .range(0, w_bytes)?
        };
        let mut frame = self.ctx.frame();
        encode_bf16_tiled(&mut frame, w_range, &x_buf, 0, &y_buf, 0, m, rows, cols)?;
        frame.drain()?;
        drop(copies);
        drop(x_buf);
        drop(y_buf);
        let all_y = self.read_y(m * rows)?;
        Ok(Some(all_y.chunks_exact(rows).map(|c| c.to_vec()).collect()))
    }

    /// Runs 3 cross-pass controllers (`Query`, `Key`, `Value`) across `m` tokens in 1 `MetalFrame`.
    pub(crate) fn controllers_batch_multi(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        names: [[&str; 3]; 3],
        inputs: &[[&[f32]; 3]],
        [rank, hidden]: [usize; 2],
    ) -> Result<Option<ControllerBatchOutputs>, EngError> {
        let m = inputs.len();
        if m == 0 || !batch_enabled() {
            return Ok(Some(Vec::new()));
        }
        let mut abs = [[0usize; 3]; 3];
        let mut in_offs = [0usize; 3];
        let mut x_lens = [0usize; 3];
        let mut x_floats = 0usize;
        for c in 0..3 {
            let x_len = inputs[0][c].len();
            x_lens[c] = x_len;
            in_offs[c] = x_floats;
            x_floats += (m * x_len).next_multiple_of(4);
            let (Some(d), Some(g), Some(f)) = (
                self.cached_bf16_start(metadata, names[c][0], rank, x_len)?,
                self.cached_bf16_start(metadata, names[c][1], hidden, rank)?,
                self.cached_bf16_start(metadata, names[c][2], hidden, rank)?,
            ) else {
                return Ok(None);
            };
            self.ensure_bf16_copy(file_bytes, d, rank * x_len * 2)?;
            self.ensure_bf16_copy(file_bytes, g, hidden * rank * 2)?;
            self.ensure_bf16_copy(file_bytes, f, hidden * rank * 2)?;
            abs[c] = [d, g, f];
        }
        let mid_stride = (m * rank).next_multiple_of(4);
        let out_stride = m * hidden;
        self.ensure_scratch(x_floats, 6 * out_stride)?;
        self.ensure_aux(3 * mid_stride, 1)?;
        {
            let mut x_bytes = self.scratch_bytes.borrow_mut();
            x_bytes.clear();
            x_bytes.resize(x_floats * 4, 0);
            for c in 0..3 {
                let mut cursor = in_offs[c] * 4;
                for row in inputs {
                    for &v in row[c] {
                        x_bytes[cursor..cursor + 4].copy_from_slice(&v.to_le_bytes());
                        cursor += 4;
                    }
                }
            }
            self.x_buf.borrow().write(0, &x_bytes)?;
        }

        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let mid_buf = self.mid_buf.borrow();
        let copies = self.copies.borrow();
        let mut frame = self.ctx.frame();
        let range_of = |a: usize, bytes: usize| {
            if a.is_multiple_of(4) && a + bytes <= self.pages.bytes() {
                self.pages.range(a, bytes)
            } else {
                copies
                    .get(&(a, bytes))
                    .expect("cached BF16 copy")
                    .range(0, bytes)
            }
        };
        for c in 0..3 {
            let x_len = x_lens[c];
            let [d_abs, g_abs, f_abs] = abs[c];
            encode_bf16_tiled(
                &mut frame,
                range_of(d_abs, rank * x_len * 2)?,
                &x_buf,
                in_offs[c],
                &mid_buf,
                c * mid_stride,
                m,
                rank,
                x_len,
            )?;
            encode_bf16_tiled(
                &mut frame,
                range_of(g_abs, hidden * rank * 2)?,
                &mid_buf,
                c * mid_stride,
                &y_buf,
                (2 * c) * out_stride,
                m,
                hidden,
                rank,
            )?;
            encode_bf16_tiled(
                &mut frame,
                range_of(f_abs, hidden * rank * 2)?,
                &mid_buf,
                c * mid_stride,
                &y_buf,
                (2 * c + 1) * out_stride,
                m,
                hidden,
                rank,
            )?;
        }
        frame.drain()?;
        drop(copies);
        drop(mid_buf);
        drop(x_buf);
        drop(y_buf);

        let all_y = self.read_y(6 * out_stride)?;
        let mut results = Vec::with_capacity(m);
        for t in 0..m {
            let row = std::array::from_fn(|c| {
                let g0 = (2 * c) * out_stride + t * hidden;
                let f0 = (2 * c + 1) * out_stride + t * hidden;
                [
                    all_y[g0..g0 + hidden].to_vec(),
                    all_y[f0..f0 + hidden].to_vec(),
                ]
            });
            results.push(row);
        }
        Ok(Some(results))
    }

    /// Runs 1 cross-pass controller (`down` -> `gain`, `forget`) across `m` tokens in 1 frame.
    pub(crate) fn controller_multi(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        [down, gain, forget]: [&str; 3],
        inputs: &[&[f32]],
        [rank, hidden]: [usize; 2],
    ) -> Result<Option<Vec<[Vec<f32>; 2]>>, EngError> {
        let m = inputs.len();
        if m == 0 || !batch_enabled() {
            return Ok(Some(Vec::new()));
        }
        let x_len = inputs[0].len();
        let (Some(d_abs), Some(g_abs), Some(f_abs)) = (
            self.cached_bf16_start(metadata, down, rank, x_len)?,
            self.cached_bf16_start(metadata, gain, hidden, rank)?,
            self.cached_bf16_start(metadata, forget, hidden, rank)?,
        ) else {
            return Ok(None);
        };
        self.ensure_bf16_copy(file_bytes, d_abs, rank * x_len * 2)?;
        self.ensure_bf16_copy(file_bytes, g_abs, hidden * rank * 2)?;
        self.ensure_bf16_copy(file_bytes, f_abs, hidden * rank * 2)?;
        let out_stride = m * hidden;
        self.ensure_scratch(m * x_len, 2 * out_stride)?;
        self.ensure_aux(m * rank, 1)?;
        {
            let mut x_bytes = self.scratch_bytes.borrow_mut();
            x_bytes.clear();
            x_bytes.reserve(m * x_len * 4);
            for inp in inputs {
                for &v in *inp {
                    x_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            self.x_buf.borrow().write(0, &x_bytes)?;
        }

        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let mid_buf = self.mid_buf.borrow();
        let copies = self.copies.borrow();
        let mut frame = self.ctx.frame();
        let range_of = |a: usize, bytes: usize| {
            if a.is_multiple_of(4) && a + bytes <= self.pages.bytes() {
                self.pages.range(a, bytes)
            } else {
                copies
                    .get(&(a, bytes))
                    .expect("cached BF16 copy")
                    .range(0, bytes)
            }
        };
        encode_bf16_tiled(
            &mut frame,
            range_of(d_abs, rank * x_len * 2)?,
            &x_buf,
            0,
            &mid_buf,
            0,
            m,
            rank,
            x_len,
        )?;
        encode_bf16_tiled(
            &mut frame,
            range_of(g_abs, hidden * rank * 2)?,
            &mid_buf,
            0,
            &y_buf,
            0,
            m,
            hidden,
            rank,
        )?;
        encode_bf16_tiled(
            &mut frame,
            range_of(f_abs, hidden * rank * 2)?,
            &mid_buf,
            0,
            &y_buf,
            out_stride,
            m,
            hidden,
            rank,
        )?;
        frame.drain()?;
        drop(copies);
        drop(mid_buf);
        drop(x_buf);
        drop(y_buf);

        let all_y = self.read_y(2 * out_stride)?;
        let mut out = Vec::with_capacity(m);
        for t in 0..m {
            let g0 = t * hidden;
            let f0 = out_stride + t * hidden;
            out.push([
                all_y[g0..g0 + hidden].to_vec(),
                all_y[f0..f0 + hidden].to_vec(),
            ]);
        }
        Ok(Some(out))
    }

    /// Runs up to `N` BF16 attention projections across `m` tokens in 1 `MetalFrame`.
    pub(crate) fn attention_projections_multi<const N: usize>(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        inputs: &[[&[f32]; 3]],
        requests: [Option<(usize, &str, usize)>; N],
    ) -> Result<Option<Vec<[Vec<f32>; N]>>, EngError> {
        let m = inputs.len();
        if m == 0 || !batch_enabled() {
            return Ok(Some(Vec::new()));
        }
        let mut in_offs = [0usize; 3];
        let mut x_floats = 0usize;
        for c in 0..3 {
            in_offs[c] = x_floats;
            x_floats += (m * inputs[0][c].len()).next_multiple_of(4);
        }
        let mut items: [Option<Bf16BatchItem>; N] = [None; N];
        let mut out_offs = [0usize; N];
        let mut y_floats = 0usize;
        for (i, req) in requests.into_iter().enumerate() {
            let Some((input_idx, name, rows)) = req else {
                continue;
            };
            let cols = inputs[0][input_idx].len();
            let Some(abs_start) = self.cached_bf16_start(metadata, name, rows, cols)? else {
                return Ok(None);
            };
            self.ensure_bf16_copy(file_bytes, abs_start, rows * cols * 2)?;
            items[i] = Some(Bf16BatchItem {
                input_idx,
                abs_start,
                rows,
                cols,
            });
            out_offs[i] = y_floats;
            y_floats += m * rows;
        }
        if y_floats == 0 {
            return Ok(Some(vec![std::array::from_fn(|_| Vec::new()); m]));
        }
        self.ensure_scratch(x_floats, y_floats)?;
        {
            let mut x_bytes = self.scratch_bytes.borrow_mut();
            x_bytes.clear();
            x_bytes.resize(x_floats * 4, 0);
            for c in 0..3 {
                let mut cursor = in_offs[c] * 4;
                for row in inputs {
                    for &v in row[c] {
                        x_bytes[cursor..cursor + 4].copy_from_slice(&v.to_le_bytes());
                        cursor += 4;
                    }
                }
            }
            self.x_buf.borrow().write(0, &x_bytes)?;
        }

        let x_buf = self.x_buf.borrow();
        let y_buf = self.y_buf.borrow();
        let copies = self.copies.borrow();
        let mut frame = self.ctx.frame();
        for (i, item) in items.iter().enumerate() {
            let Some(it) = item else {
                continue;
            };
            let w_bytes = it.rows * it.cols * 2;
            let w_range =
                if it.abs_start.is_multiple_of(4) && it.abs_start + w_bytes <= self.pages.bytes() {
                    self.pages.range(it.abs_start, w_bytes)?
                } else {
                    copies
                        .get(&(it.abs_start, w_bytes))
                        .expect("cached BF16 copy")
                        .range(0, w_bytes)?
                };
            encode_bf16_tiled(
                &mut frame,
                w_range,
                &x_buf,
                in_offs[it.input_idx],
                &y_buf,
                out_offs[i],
                m,
                it.rows,
                it.cols,
            )?;
        }
        frame.drain()?;
        drop(copies);
        drop(x_buf);
        drop(y_buf);

        let all_y = self.read_y(y_floats)?;
        let mut results = Vec::with_capacity(m);
        for t in 0..m {
            let row = std::array::from_fn(|i| match items[i] {
                Some(it) => {
                    let s = out_offs[i] + t * it.rows;
                    all_y[s..s + it.rows].to_vec()
                }
                None => Vec::new(),
            });
            results.push(row);
        }
        Ok(Some(results))
    }

    fn write_inputs_x(&self, inputs: &[&[f32]], total_floats: usize) -> Result<(), EngError> {
        let mut st = self.scratch_bytes.borrow_mut();
        st.clear();
        st.reserve(total_floats * 4);
        for inp in inputs {
            for &v in *inp {
                st.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.x_buf.borrow().write(0, &st)
    }

    fn stack_spans(s: &MultiMoeStacks, n: usize) -> Result<[usize; 4], EngError> {
        let (w1, w2, d) = (&s.w13, &s.w2, s.strides);
        let sp = checked_strided_aligned_span;
        Ok([
            sp(w1.codes_abs, n, d[0], "multi w13 codes")?.2,
            sp(w1.scales_abs, n, d[1], "multi w13 scales")?.2,
            sp(w2.codes_abs, n, d[2], "multi w2 codes")?.2,
            sp(w2.scales_abs, n, d[3], "multi w2 scales")?.2,
        ])
    }

    fn run_grouped_moe(
        &self,
        s: &MultiMoeStacks,
        spans: [usize; 4],
        inputs: &[&[f32]],
        all_slots: &[Vec<FpQuantMoeSlot>],
        fused_mask: &[bool],
        dims: (usize, usize),
    ) -> Result<Vec<u8>, EngError> {
        let (max_used, max_fused_experts) = dims;
        let m = inputs.len();
        let (n_pairs, hidden) = (s.n_pairs, s.hidden);
        // Expert-grouped multi-row MoE via shared `ExpertGroupPlan` (reusable scratch -> 0
        // per-layer heap allocs): tiles up to FP_QUANT_MOE_GROUP_TILE_M (32) tokens in LPT order
        // with contiguous `col_base..col_base+count` storage while preserving per-token reduction.
        let mut active = self.moe_active_scratch.borrow_mut();
        active.clear();
        for (t, slots) in all_slots.iter().enumerate() {
            if !fused_mask[t] {
                continue;
            }
            for (slot_i, slot) in slots.iter().enumerate() {
                if slot.w13_outer != 0.0 && slot.w2_outer != 0.0 && slot.route_weight != 0.0 {
                    active.push((t as u32, slot_i as u32, slot.expert_id));
                }
            }
        }
        let mut plan_scratch = self.moe_group_scratch.borrow_mut();
        let mut plan = self.moe_group_plan.borrow_mut();
        plan.build_filtered(
            &mut plan_scratch,
            m,
            max_used,
            max_fused_experts,
            &active,
            GroupPlanConfig {
                tile_m: Some(FP_QUANT_MOE_GROUP_TILE_M as u32),
                order: TileOrder::LptDesc,
                keep_tiers_contiguous: false,
            },
            |_| ResidencyTier::Card,
        )?;
        let (total_pairs, n_groups) = (plan.total_active, plan.tiles.len());
        grouped_moe_stats::record(total_pairs, plan.unique_experts, n_groups);
        let group_bytes = n_groups * std::mem::size_of::<FpQuantMoeGroup>();
        let groups_padded = group_bytes.next_multiple_of(64).max(64);
        let tok_bytes = (total_pairs * 4).max(4);
        let slot_bytes = (m * max_used) * std::mem::size_of::<FpQuantMoeTokenSlot>();
        self.ensure_scratch(m * hidden, total_pairs.max(1) * hidden)?;
        self.ensure_aux(total_pairs.max(1) * n_pairs, m * hidden)?;
        self.ensure_moe_meta(groups_padded + tok_bytes, slot_bytes)?;
        self.write_inputs_x(inputs, m * hidden)?;
        {
            let mut st = self.scratch_bytes.borrow_mut();
            if n_groups > 0 {
                st.clear();
                st.reserve(groups_padded + tok_bytes);
                for tile in &plan.tiles {
                    let eid = tile.expert_id as usize;
                    FpQuantMoeGroup {
                        expert_id: tile.expert_id,
                        count: tile.count,
                        pair_base: tile.col_base,
                        _pad0: 0,
                        w13_outer: s.w13.outer_scales[eid],
                        w2_outer: s.w2.outer_scales[eid],
                        _pad1: 0,
                        _pad2: 0,
                    }
                    .write_le_bytes(&mut st);
                }
                st.resize(groups_padded, 0);
                for &t in &plan.tok_of_col {
                    st.extend_from_slice(&t.to_le_bytes());
                }
                self.moe_group_buf.borrow().write(0, &st)?;
            }
            st.clear();
            st.reserve(slot_bytes);
            for (t, slots) in all_slots.iter().enumerate() {
                for (si, &col) in plan.col_of_pair[t * max_used..(t + 1) * max_used]
                    .iter()
                    .enumerate()
                {
                    let (pair_idx, route_weight) = if col == INACTIVE_COL {
                        (FP_QUANT_MOE_INACTIVE_PAIR, 0.0)
                    } else {
                        (col, slots[si].route_weight)
                    };
                    FpQuantMoeTokenSlot {
                        pair_idx,
                        route_weight,
                    }
                    .write_le_bytes(&mut st);
                }
            }
            self.moe_slot_buf.borrow().write(0, &st)?;
        }
        drop((plan, plan_scratch, active));
        let (x_buf, y_buf, mid_buf, acc_buf) = (
            self.x_buf.borrow(),
            self.y_buf.borrow(),
            self.mid_buf.borrow(),
            self.acc_buf.borrow(),
        );
        let (grp_buf, ts_buf) = (self.moe_group_buf.borrow(), self.moe_slot_buf.borrow());
        let mut frame = self.ctx.frame();
        frame.fp_quant_moe_grouped(FpQuantMoeGroupedCall {
            w13_mode: s.w13.mode,
            w13_codes: self.pages.range(s.bases[0], spans[0])?,
            w13_codes_off: s.offs[0],
            w13_scales: self.pages.range(s.bases[1], spans[1])?,
            w13_scales_off: s.offs[1],
            w2_mode: s.w2.mode,
            w2_codes: self.pages.range(s.bases[2], spans[2])?,
            w2_codes_off: s.offs[2],
            w2_scales: self.pages.range(s.bases[3], spans[3])?,
            w2_scales_off: s.offs[3],
            n_experts: max_fused_experts,
            n_tokens: m,
            max_used,
            n_pairs,
            hidden,
            n_groups,
            total_pairs,
            caps: s.caps,
            x: x_buf.range(0, m * hidden * 4)?,
            mid: mid_buf.range(0, total_pairs.max(1) * n_pairs * 4)?,
            y_slots: y_buf.range(0, total_pairs.max(1) * hidden * 4)?,
            out: acc_buf.range(0, m * hidden * 4)?,
            groups: grp_buf.range(0, group_bytes.max(std::mem::size_of::<FpQuantMoeGroup>()))?,
            tile_toks: grp_buf.range(groups_padded, tok_bytes)?,
            token_slots: ts_buf.range(0, slot_bytes)?,
        })?;
        frame.drain()?;
        acc_buf.read(0, m * hidden * 4)
    }

    fn run_ungrouped_moe(
        &self,
        s: &MultiMoeStacks,
        spans: [usize; 4],
        inputs: &[&[f32]],
        all_slots: &[Vec<FpQuantMoeSlot>],
        fused_mask: &[bool],
        dims: (usize, usize),
    ) -> Result<Vec<u8>, EngError> {
        let (max_used, max_fused_experts) = dims;
        let m = inputs.len();
        let (n_pairs, hidden) = (s.n_pairs, s.hidden);
        self.ensure_scratch(m * hidden, max_used * hidden)?;
        self.ensure_aux(max_used * n_pairs, m * hidden)?;
        self.write_inputs_x(inputs, m * hidden)?;
        let (x_buf, y_buf, mid_buf, acc_buf) = (
            self.x_buf.borrow(),
            self.y_buf.borrow(),
            self.mid_buf.borrow(),
            self.acc_buf.borrow(),
        );
        let mut frame = self.ctx.frame();
        for (t, slots) in all_slots.iter().enumerate() {
            if !fused_mask[t] {
                continue;
            }
            let n_used = slots.len();
            frame.fp_quant_moe(FpQuantMoeCall {
                w13_mode: s.w13.mode,
                w13_codes: self.pages.range(s.bases[0], spans[0])?,
                w13_codes_off: s.offs[0],
                w13_scales: self.pages.range(s.bases[1], spans[1])?,
                w13_scales_off: s.offs[1],
                w2_mode: s.w2.mode,
                w2_codes: self.pages.range(s.bases[2], spans[2])?,
                w2_codes_off: s.offs[2],
                w2_scales: self.pages.range(s.bases[3], spans[3])?,
                w2_scales_off: s.offs[3],
                n_experts: max_fused_experts,
                n_pairs,
                hidden,
                caps: s.caps,
                slots,
                x: x_buf.range(t * hidden * 4, hidden * 4)?,
                mid: mid_buf.range(0, n_used * n_pairs * 4)?,
                y_slots: y_buf.range(0, n_used * hidden * 4)?,
                out: acc_buf.range(t * hidden * 4, hidden * 4)?,
            })?;
        }
        frame.drain()?;
        acc_buf.read(0, m * hidden * 4)
    }

    /// Runs fused `fp_quant_moe` across `m` tokens in ONE `MetalFrame` (eliminating `m - 1` syncs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn batched_experts_multi(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        [gate_up, down]: [&str; 2],
        inputs: &[&[f32]],
        routes: &[&[usize]],
        hidden: usize,
        caps: [f32; 2],
        weight_of: impl Fn(usize, usize) -> f32,
    ) -> Result<Option<Vec<Vec<f32>>>, EngError> {
        let m = inputs.len();
        if m == 0 {
            return Ok(Some(Vec::new()));
        }
        if !batch_enabled() || !fused_moe_enabled() {
            return Ok(None);
        }
        let max_used = routes.iter().map(|r| r.len()).max().unwrap_or(0);
        if max_used == 0 {
            return Ok(Some(vec![vec![0.0; hidden]; m]));
        }
        if max_used > FP_QUANT_MAX_MOE_EXPERTS {
            return Ok(None);
        }
        let w13 = self.cached_moe_stack(metadata, file_bytes, gate_up)?;
        let w2 = self.cached_moe_stack(metadata, file_bytes, down)?;
        if inputs[0].len() != w13.cols
            || w13.rows != 2 * w2.cols
            || w2.rows != hidden
            || w13.n_experts != w2.n_experts
        {
            return Err(EngError::BadRequest(format!(
                "invalid Inkling expert shapes for {gate_up}/{down}"
            )));
        }
        let (mut bases, mut offs) = ([0usize; 4], [0usize; 4]);
        let abs = [w13.codes_abs, w13.scales_abs, w2.codes_abs, w2.scales_abs];
        for (i, label) in [
            "multi w13 codes",
            "multi w13 scales",
            "multi w2 codes",
            "multi w2 scales",
        ]
        .into_iter()
        .enumerate()
        {
            (bases[i], offs[i], _) = checked_aligned_span(abs[i], 0, label)?;
        }
        let stacks = MultiMoeStacks {
            strides: [
                w13.code_bytes_total / w13.n_experts,
                w13.scale_bytes_total / w13.n_experts,
                w2.code_bytes_total / w2.n_experts,
                w2.scale_bytes_total / w2.n_experts,
            ],
            bases,
            offs,
            n_pairs: w2.cols,
            hidden,
            caps,
            w13,
            w2,
        };
        let pb = self.pages.bytes();
        let mut all_slots: Vec<Vec<FpQuantMoeSlot>> = Vec::with_capacity(m);
        let mut fused_mask: Vec<bool> = Vec::with_capacity(m);
        let mut max_fused_experts = 0usize;
        for (t, sel) in routes.iter().enumerate() {
            let mut slots = Vec::with_capacity(sel.len());
            let mut row_max_id = 0usize;
            for &id in *sel {
                if id >= stacks.w13.n_experts {
                    return Err(EngError::BadRequest(format!(
                        "expert {id} escapes {gate_up}"
                    )));
                }
                row_max_id = row_max_id.max(id);
                slots.push(FpQuantMoeSlot {
                    expert_id: id as u32,
                    w13_outer: stacks.w13.outer_scales[id],
                    w2_outer: stacks.w2.outer_scales[id],
                    route_weight: weight_of(t, id),
                });
            }
            let fits = Self::stack_spans(&stacks, row_max_id + 1)
                .is_ok_and(|sp| (0..4).all(|i| stacks.bases[i] + sp[i] <= pb));
            let can_fuse = !slots.is_empty() && fits;
            if can_fuse {
                max_fused_experts = max_fused_experts.max(row_max_id + 1);
            }
            fused_mask.push(can_fuse);
            all_slots.push(slots);
        }
        let mut results: Vec<Vec<f32>> = vec![vec![0.0; hidden]; m];
        if max_fused_experts > 0 {
            let (spans, dims) = (
                Self::stack_spans(&stacks, max_fused_experts)?,
                (max_used, max_fused_experts),
            );
            let raw = if m >= 2 && grouped_moe_enabled() {
                self.run_grouped_moe(&stacks, spans, inputs, &all_slots, &fused_mask, dims)?
            } else {
                self.run_ungrouped_moe(&stacks, spans, inputs, &all_slots, &fused_mask, dims)?
            };
            let chunks = raw.as_chunks::<4>().0;
            for (t, dst) in results
                .iter_mut()
                .enumerate()
                .filter(|(t, _)| fused_mask[*t])
            {
                for (d, c) in dst.iter_mut().zip(&chunks[t * hidden..(t + 1) * hidden]) {
                    *d = f32::from_le_bytes(*c);
                }
            }
        }
        // Any token routing to an expert cut by the final partial page runs via cached per-expert
        // fallback on Metal.
        for t in 0..m {
            if !all_slots[t].is_empty() && !fused_mask[t] {
                let Some(out) = self.batched_experts(
                    metadata,
                    file_bytes,
                    [gate_up, down],
                    routes[t],
                    inputs[t],
                    hidden,
                    caps,
                    |id| weight_of(t, id),
                )?
                else {
                    return Ok(None);
                };
                results[t] = out;
            }
        }
        Ok(Some(results))
    }
}

struct MultiMoeStacks {
    w13: MoeStackMeta,
    w2: MoeStackMeta,
    strides: [usize; 4],
    bases: [usize; 4],
    offs: [usize; 4],
    n_pairs: usize,
    hidden: usize,
    caps: [f32; 2],
}

/// Encodes a multi-row BF16 projection. For `m >= 2` with hardware MMA enabled, it uses shared
/// `frame.dense_gemm_mma` as a single dispatch. Otherwise it uses tiled `frame.dense_gemm`
/// (`2..=16` rows per tile) and `frame.dense_gemv` for single-row tails.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_bf16_tiled<'a>(
    frame: &mut crate::kernels::metal::Frame,
    w: crate::kernels::metal::DeviceRange<'a>,
    x_buf: &'a DeviceBuffer,
    x_base_floats: usize,
    y_buf: &'a DeviceBuffer,
    y_base_floats: usize,
    m: usize,
    rows: usize,
    cols: usize,
) -> Result<(), EngError> {
    if m >= 2 && dense_gemm_mma_enabled() {
        return frame.dense_gemm_mma(DenseGemvCall {
            shape: DenseGemvShape::packed(m, rows, cols),
            dtype: DenseDtype::Bf16,
            w,
            x: x_buf.range(x_base_floats * 4, m * cols * 4)?,
            y: y_buf.range(y_base_floats * 4, m * rows * 4)?,
        });
    }
    let mut done = 0usize;
    while done < m {
        let take = (m - done).min(GEMM_MAX_M);
        let call = DenseGemvCall {
            shape: DenseGemvShape::packed(take, rows, cols),
            dtype: DenseDtype::Bf16,
            w,
            x: x_buf.range((x_base_floats + done * cols) * 4, take * cols * 4)?,
            y: y_buf.range((y_base_floats + done * rows) * 4, take * rows * 4)?,
        };
        if take >= 2 {
            frame.dense_gemm(call)?;
        } else {
            frame.dense_gemv(call)?;
        }
        done += take;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_fp_quant<'a>(
    ctx: &MetalContext,
    pages: &DeviceBuffer,
    file_bytes: &[u8],
    file_len: usize,
    fallback_bufs: &mut Vec<DeviceBuffer>,
    frame: &mut crate::kernels::metal::Frame,
    mode: FpQuantMode,
    codes_abs: usize,
    code_bytes: usize,
    scales_abs: usize,
    scale_bytes: usize,
    rows: usize,
    cols: usize,
    outer: f32,
    x: crate::kernels::metal::DeviceRange<'a>,
    y: crate::kernels::metal::DeviceRange<'a>,
) -> Result<(), EngError> {
    let _codes_end = codes_abs
        .checked_add(code_bytes)
        .filter(|&e| e <= file_len)
        .ok_or_else(|| EngError::BadRequest("fp_quant codes escape mapped file".to_owned()))?;
    let _scales_end = scales_abs
        .checked_add(scale_bytes)
        .filter(|&e| e <= file_len)
        .ok_or_else(|| EngError::BadRequest("fp_quant scales escape mapped file".to_owned()))?;

    let (c_base, c_off, c_span) = checked_aligned_span(codes_abs, code_bytes, "fp_quant codes")?;
    let (s_base, s_off, s_span) = checked_aligned_span(scales_abs, scale_bytes, "fp_quant scales")?;

    if c_base + c_span <= pages.bytes() && s_base + s_span <= pages.bytes() {
        frame.fp_quant_matvec(FpQuantMatvecCall {
            mode,
            rows,
            cols,
            codes: pages.range(c_base, c_span)?,
            codes_off: c_off,
            scales: pages.range(s_base, s_span)?,
            scales_off: s_off,
            outer,
            x,
            y,
        })
    } else {
        let mut c_copy =
            checked_file_slice(file_bytes, codes_abs, code_bytes, "fp_quant codes")?.to_vec();
        c_copy.resize(c_copy.len().next_multiple_of(4), 0);
        let mut s_copy =
            checked_file_slice(file_bytes, scales_abs, scale_bytes, "fp_quant scales")?.to_vec();
        s_copy.resize(s_copy.len().next_multiple_of(4), 0);
        let c_dev = ctx.upload(&c_copy)?;
        let s_dev = ctx.upload(&s_copy)?;
        let c_idx = fallback_bufs.len();
        fallback_bufs.push(c_dev);
        let s_idx = fallback_bufs.len();
        fallback_bufs.push(s_dev);
        frame.fp_quant_matvec(FpQuantMatvecCall {
            mode,
            rows,
            cols,
            codes: fallback_bufs[c_idx].range(0, fallback_bufs[c_idx].bytes())?,
            codes_off: 0,
            scales: fallback_bufs[s_idx].range(0, fallback_bufs[s_idx].bytes())?,
            scales_off: 0,
            outer,
            x,
            y,
        })
    }
}

fn unpack_ring_newest_first(
    format: crate::kernels::metal::RelativeKvFormat,
    raw: &[u8],
    position: usize,
    capacity: usize,
    kv_heads: usize,
    kv_width: usize,
) -> Vec<Vec<f32>> {
    match format {
        crate::kernels::metal::RelativeKvFormat::F32 => {
            unpack_f32_ring_newest_first(raw, position, capacity, kv_width)
        }
        crate::kernels::metal::RelativeKvFormat::F16 => {
            unpack_f16_ring_newest_first(raw, position, capacity, kv_width)
        }
        crate::kernels::metal::RelativeKvFormat::Int8 => {
            unpack_int8_ring_newest_first(raw, position, capacity, kv_heads, kv_width)
        }
    }
}

fn pack_ring_newest_first(
    format: crate::kernels::metal::RelativeKvFormat,
    rows_newest_first: &std::collections::VecDeque<std::sync::Arc<Vec<f32>>>,
    position: usize,
    capacity: usize,
    kv_heads: usize,
    kv_width: usize,
) -> Result<Vec<u8>, EngError> {
    match format {
        crate::kernels::metal::RelativeKvFormat::F32 => {
            pack_f32_ring_newest_first(rows_newest_first, position, capacity, kv_width)
        }
        crate::kernels::metal::RelativeKvFormat::F16 => {
            pack_f16_ring_newest_first(rows_newest_first, position, capacity, kv_width)
        }
        crate::kernels::metal::RelativeKvFormat::Int8 => {
            pack_int8_ring_newest_first(rows_newest_first, position, capacity, kv_heads, kv_width)
        }
    }
}

fn unpack_f32_ring_newest_first(
    raw: &[u8],
    position: usize,
    capacity: usize,
    kv_width: usize,
) -> Vec<Vec<f32>> {
    let n_rows = position.min(capacity);
    let oldest = position.saturating_sub(n_rows);
    let row_bytes = kv_width * 4;
    let mut rows = Vec::with_capacity(n_rows);
    for p in (oldest..position).rev() {
        let slot = p % capacity;
        let slice = &raw[slot * row_bytes..(slot + 1) * row_bytes];
        let mut row = Vec::with_capacity(kv_width);
        for &quad in slice.as_chunks::<4>().0 {
            row.push(f32::from_le_bytes(quad));
        }
        rows.push(row);
    }
    rows
}

fn pack_encoded_ring_newest_first(
    rows_newest_first: &std::collections::VecDeque<std::sync::Arc<Vec<f32>>>,
    position: usize,
    capacity: usize,
    kv_width: usize,
    row_bytes: usize,
    encode_row: impl Fn(&[f32], &mut [u8]),
) -> Result<Vec<u8>, EngError> {
    let n_rows = position.min(capacity);
    let write_slots = if position <= capacity {
        n_rows
    } else {
        capacity
    };
    let mut out = vec![0u8; write_slots * row_bytes];
    for (idx, row) in rows_newest_first.iter().enumerate() {
        if row.len() != kv_width {
            return Err(EngError::Checkpoint(format!(
                "Inkling Metal ring restore row width {} != expected {kv_width}",
                row.len()
            )));
        }
        let p = position - 1 - idx;
        let slot = p % capacity;
        encode_row(row, &mut out[slot * row_bytes..(slot + 1) * row_bytes]);
    }
    Ok(out)
}

fn pack_f32_ring_newest_first(
    rows_newest_first: &std::collections::VecDeque<std::sync::Arc<Vec<f32>>>,
    position: usize,
    capacity: usize,
    kv_width: usize,
) -> Result<Vec<u8>, EngError> {
    pack_encoded_ring_newest_first(
        rows_newest_first,
        position,
        capacity,
        kv_width,
        kv_width * 4,
        |row, dst| {
            for (dst_quad, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(row.iter()) {
                *dst_quad = val.to_le_bytes();
            }
        },
    )
}

fn unpack_int8_ring_newest_first(
    raw: &[u8],
    position: usize,
    capacity: usize,
    kv_heads: usize,
    kv_width: usize,
) -> Vec<Vec<f32>> {
    const HEAD_DIM: usize = crate::kernels::metal::RELATIVE_HEAD_DIM;
    const GROUP: usize = 32;
    const HEAD_BYTES: usize = HEAD_DIM + (HEAD_DIM / GROUP) * 2;
    let n_rows = position.min(capacity);
    let oldest = position.saturating_sub(n_rows);
    let row_bytes = kv_heads * HEAD_BYTES;
    let mut rows = Vec::with_capacity(n_rows);
    for p in (oldest..position).rev() {
        let slot = p % capacity;
        let slice = &raw[slot * row_bytes..(slot + 1) * row_bytes];
        let mut row = Vec::with_capacity(kv_width);
        for h in 0..kv_heads {
            let head = &slice[h * HEAD_BYTES..(h + 1) * HEAD_BYTES];
            let codes = &head[..HEAD_DIM];
            let scales_raw = &head[HEAD_DIM..];
            for g in 0..(HEAD_DIM / GROUP) {
                let scale =
                    half::f16::from_le_bytes([scales_raw[g * 2], scales_raw[g * 2 + 1]]).to_f32();
                for &byte in &codes[g * GROUP..(g + 1) * GROUP] {
                    row.push(f32::from(byte as i8) * scale);
                }
            }
        }
        rows.push(row);
    }
    rows
}

fn pack_int8_group(grp: &[f32], dst_codes: &mut [u8], dst_scale: &mut [u8]) {
    let mut magnitude = 0.0f32;
    for &x in grp {
        let ax = x.abs();
        magnitude = if magnitude.is_nan() || ax.is_nan() {
            f32::NAN
        } else {
            magnitude.max(ax)
        };
    }
    let stored = half::f16::from_f32(magnitude / 127.0);
    let scale_f32 = stored.to_f32();
    let zero_scale = stored.to_bits() == 0;
    for (dst, &x) in dst_codes.iter_mut().zip(grp) {
        let q = if zero_scale { f32::NAN } else { x / scale_f32 };
        let code: i8 = if q.is_nan() {
            0
        } else {
            q.round_ties_even().clamp(-127.0, 127.0) as i8
        };
        *dst = code as u8;
    }
    dst_scale.copy_from_slice(&stored.to_le_bytes());
}

/// Packs newest-first `f32` rows into Metal's `RelativeKvFormat::Int8` layout (128 `i8` codes
/// followed by 4 `f16` per-32-group scales per K/V head), matching `relative_attention_commit_int8`.
fn pack_int8_ring_newest_first(
    rows_newest_first: &std::collections::VecDeque<std::sync::Arc<Vec<f32>>>,
    position: usize,
    capacity: usize,
    kv_heads: usize,
    kv_width: usize,
) -> Result<Vec<u8>, EngError> {
    const HEAD_DIM: usize = crate::kernels::metal::RELATIVE_HEAD_DIM;
    const GROUP: usize = 32;
    const HEAD_BYTES: usize = HEAD_DIM + (HEAD_DIM / GROUP) * 2;
    let write_slots = position.min(capacity);
    let row_bytes = kv_heads * HEAD_BYTES;
    let mut out = vec![0u8; write_slots * row_bytes];
    for (idx, row) in rows_newest_first.iter().enumerate() {
        if row.len() != kv_width {
            return Err(EngError::Checkpoint(format!(
                "Inkling Metal ring restore row width {} != expected {kv_width}",
                row.len()
            )));
        }
        let slot = (position - 1 - idx) % capacity;
        let dst_row = &mut out[slot * row_bytes..(slot + 1) * row_bytes];
        for h in 0..kv_heads {
            let src_head = &row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            let dst_head = &mut dst_row[h * HEAD_BYTES..(h + 1) * HEAD_BYTES];
            let (codes_all, scales_all) = dst_head.split_at_mut(HEAD_DIM);
            for g in 0..(HEAD_DIM / GROUP) {
                pack_int8_group(
                    &src_head[g * GROUP..(g + 1) * GROUP],
                    &mut codes_all[g * GROUP..(g + 1) * GROUP],
                    &mut scales_all[g * 2..g * 2 + 2],
                );
            }
        }
    }
    Ok(out)
}

fn unpack_f16_ring_newest_first(
    raw: &[u8],
    position: usize,
    capacity: usize,
    kv_width: usize,
) -> Vec<Vec<f32>> {
    let n_rows = position.min(capacity);
    let oldest = position.saturating_sub(n_rows);
    let row_bytes = kv_width * 2;
    let mut rows = Vec::with_capacity(n_rows);
    for p in (oldest..position).rev() {
        let slot = p % capacity;
        let slice = &raw[slot * row_bytes..(slot + 1) * row_bytes];
        let mut row = Vec::with_capacity(kv_width);
        for &pair in slice.as_chunks::<2>().0 {
            row.push(half::f16::from_le_bytes(pair).to_f32());
        }
        rows.push(row);
    }
    rows
}

fn pack_f16_ring_newest_first(
    rows_newest_first: &std::collections::VecDeque<std::sync::Arc<Vec<f32>>>,
    position: usize,
    capacity: usize,
    kv_width: usize,
) -> Result<Vec<u8>, EngError> {
    pack_encoded_ring_newest_first(
        rows_newest_first,
        position,
        capacity,
        kv_width,
        kv_width * 2,
        |row, dst| {
            for (dst_pair, &val) in dst.as_chunks_mut::<2>().0.iter_mut().zip(row.iter()) {
                *dst_pair = half::f16::from_f32(val).to_le_bytes();
            }
        },
    )
}

/// Maps a Metal relative-ring KV format enum to the canonical snapshot [`KvFormat`].
pub(crate) fn map_relative_kv_format(
    fmt: crate::kernels::metal::RelativeKvFormat,
) -> crate::family::kv_format::KvFormat {
    match fmt {
        crate::kernels::metal::RelativeKvFormat::F32 => crate::family::kv_format::KvFormat::F32,
        crate::kernels::metal::RelativeKvFormat::F16 => crate::family::kv_format::KvFormat::F16,
        crate::kernels::metal::RelativeKvFormat::Int8 => crate::family::kv_format::KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        },
    }
}

/// Delegates `rings` to shared `state_disk::direct_restore_metal_rings`.
fn try_direct_restore_relative_rings_slice(
    rings: &mut [RelativeRing],
    shape: &crate::family::step::snapshot::SnapshotShape,
    positions: usize,
    read: &mut dyn FnMut(
        &mut [crate::family::kv_disk::SlabTarget<'_>],
    ) -> std::result::Result<(), bool>,
) -> std::result::Result<Option<Vec<u8>>, bool> {
    let targets = rings
        .iter_mut()
        .map(|r| {
            let row_bytes = r.shape.kv_heads * r.shape.format.head_bytes();
            (&mut r.k_cache, &mut r.v_cache, r.shape.capacity, row_bytes)
        })
        .collect();
    crate::family::step::state_disk::direct_restore_metal_rings(targets, shape, positions, read)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Arc;

    #[test]
    fn metal_f16_ring_snapshot_restore_roundtrips_unwrapped_and_wrapped_gpu() {
        let ctx = MetalContext::new().expect("Metal device");
        let shape = RelativeAttentionShape {
            query_heads: 24,
            kv_heads: 8,
            relative_dims: 16,
            relative_extent: 1024,
            capacity: 8,
            format: crate::kernels::metal::RelativeKvFormat::F16,
        };
        let kv_width = shape.kv_heads * crate::kernels::metal::RELATIVE_HEAD_DIM;
        let row_bytes = kv_width * 2;
        let bytes = shape.region_bytes().expect("region bytes");
        let k_cache = ctx.allocate(bytes[1]).expect("k_cache");
        let v_cache = ctx.allocate(bytes[2]).expect("v_cache");

        for position in [5usize, 8usize, 13usize] {
            let n_rows = position.min(shape.capacity);
            let oldest = position - n_rows;
            // Fill ring slots with distinct exact F16 values per logical position p.
            let mut k_init = vec![0u8; shape.capacity * row_bytes];
            let mut v_init = vec![0u8; shape.capacity * row_bytes];
            for p in oldest..position {
                let slot = p % shape.capacity;
                for c in 0..kv_width {
                    let kv = half::f16::from_f32(((p * 7 + c) % 97) as f32 * 0.25);
                    let vv = half::f16::from_f32(-(((p * 11 + c) % 89) as f32) * 0.5);
                    let off = slot * row_bytes + c * 2;
                    k_init[off..off + 2].copy_from_slice(&kv.to_le_bytes());
                    v_init[off..off + 2].copy_from_slice(&vv.to_le_bytes());
                }
            }
            k_cache.write(0, &k_init).expect("write k");
            v_cache.write(0, &v_init).expect("write v");

            // Read back in newest-first order.
            let read_slots = if position <= shape.capacity {
                n_rows
            } else {
                shape.capacity
            };
            let k_raw = k_cache.read(0, read_slots * row_bytes).expect("read k");
            let v_raw = v_cache.read(0, read_slots * row_bytes).expect("read v");
            let k_rows = unpack_f16_ring_newest_first(&k_raw, position, shape.capacity, kv_width);
            let v_rows = unpack_f16_ring_newest_first(&v_raw, position, shape.capacity, kv_width);
            assert_eq!(k_rows.len(), n_rows);
            assert_eq!(v_rows.len(), n_rows);
            // Index 0 must be newest (position - 1), last must be oldest.
            assert_eq!(
                k_rows[0][0],
                half::f16::from_f32((((position - 1) * 7) % 97) as f32 * 0.25).to_f32()
            );
            assert_eq!(
                k_rows[n_rows - 1][0],
                half::f16::from_f32(((oldest * 7) % 97) as f32 * 0.25).to_f32()
            );

            // Zero GPU buffers, then restore from newest-first rows and verify bit-exact match.
            let zeros = vec![0u8; shape.capacity * row_bytes];
            k_cache.write(0, &zeros).expect("zero k");
            v_cache.write(0, &zeros).expect("zero v");
            let k_deq: VecDeque<Arc<Vec<f32>>> = k_rows.into_iter().map(Arc::new).collect();
            let v_deq: VecDeque<Arc<Vec<f32>>> = v_rows.into_iter().map(Arc::new).collect();
            let k_packed = pack_f16_ring_newest_first(&k_deq, position, shape.capacity, kv_width)
                .expect("pack k");
            let v_packed = pack_f16_ring_newest_first(&v_deq, position, shape.capacity, kv_width)
                .expect("pack v");
            k_cache.write(0, &k_packed).expect("restore k");
            v_cache.write(0, &v_packed).expect("restore v");
            let k_after = k_cache.read(0, read_slots * row_bytes).expect("verify k");
            let v_after = v_cache.read(0, read_slots * row_bytes).expect("verify v");
            assert_eq!(k_after, k_raw, "K ring mismatch at position={position}");
            assert_eq!(v_after, v_raw, "V ring mismatch at position={position}");
        }
    }

    #[test]
    fn metal_int8_ring_snapshot_restore_roundtrips_and_matches_commit_gpu() {
        use crate::kernels::metal::{RelativeAttentionBatchCall, RelativeKvFormat};

        let ctx = MetalContext::new().expect("Metal device");
        let shape = RelativeAttentionShape {
            query_heads: 24,
            kv_heads: 8,
            relative_dims: 16,
            relative_extent: 1024,
            capacity: 8,
            format: RelativeKvFormat::Int8,
        };
        let kv_width = shape.kv_heads * crate::kernels::metal::RELATIVE_HEAD_DIM;
        let row_bytes = shape.kv_heads * shape.format.head_bytes();
        let bytes = shape.region_bytes().expect("region bytes");

        // 1. Verify host Int8 packer matches GPU `relative_attention_commit_batch_int8` bit-for-bit.
        let n_tokens = 6usize;
        let mut k_f32 = vec![0.0f32; n_tokens * kv_width];
        let mut v_f32 = vec![0.0f32; n_tokens * kv_width];
        for t in 0..n_tokens {
            for c in 0..kv_width {
                let s = ((t * 37 + c * 13) % 251) as f32 - 125.0;
                // Include an all-zero group on head 1, group 2 to test zero-scale handling.
                if t == 2 && (128 + 64..128 + 96).contains(&c) {
                    k_f32[t * kv_width + c] = 0.0;
                    v_f32[t * kv_width + c] = 0.0;
                } else {
                    k_f32[t * kv_width + c] = s * 0.0173;
                    v_f32[t * kv_width + c] = -s * 0.0231;
                }
            }
        }
        let to_bytes =
            |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let k_cache = ctx.allocate(bytes[1]).expect("k_cache");
        let v_cache = ctx.allocate(bytes[2]).expect("v_cache");
        let out_buf = ctx.allocate(bytes[0] * n_tokens).expect("out");
        let status = ctx.upload(&0i32.to_le_bytes()).expect("status");
        let q_buf = ctx.upload(&vec![0u8; bytes[4] * n_tokens]).expect("q");
        let k_buf = ctx.upload(&to_bytes(&k_f32)).expect("k");
        let v_buf = ctx.upload(&to_bytes(&v_f32)).expect("v");
        let rel_buf = ctx.upload(&vec![0u8; bytes[7] * n_tokens]).expect("rel");
        let table_buf = ctx.upload(&vec![0u8; bytes[8]]).expect("table");
        let sinks_buf = ctx.upload(&vec![0u8; bytes[9] * n_tokens]).expect("sinks");
        let gates_buf = ctx.upload(&vec![0u8; bytes[10] * n_tokens]).expect("gates");
        let mut frame = ctx.frame();
        frame
            .relative_attention_batch(RelativeAttentionBatchCall {
                shape,
                n_tokens,
                first_pos: 0,
                out: out_buf.range(0, out_buf.bytes()).expect("out range"),
                k_cache: k_cache.range(0, k_cache.bytes()).expect("kc range"),
                v_cache: v_cache.range(0, v_cache.bytes()).expect("vc range"),
                status: status.range(0, 4).expect("status range"),
                q: q_buf.range(0, q_buf.bytes()).expect("q range"),
                k: k_buf.range(0, k_buf.bytes()).expect("k range"),
                v: v_buf.range(0, v_buf.bytes()).expect("v range"),
                relative: rel_buf.range(0, rel_buf.bytes()).expect("rel range"),
                table: table_buf.range(0, table_buf.bytes()).expect("table range"),
                sinks: sinks_buf.range(0, sinks_buf.bytes()).expect("sinks range"),
                gates: gates_buf.range(0, gates_buf.bytes()).expect("gates range"),
            })
            .expect("encode int8 batch");
        frame.drain().expect("drain int8 batch");
        let gpu_k = k_cache.read(0, n_tokens * row_bytes).expect("read gpu k");
        let gpu_v = v_cache.read(0, n_tokens * row_bytes).expect("read gpu v");

        let k_newest: VecDeque<Arc<Vec<f32>>> = (0..n_tokens)
            .rev()
            .map(|t| Arc::new(k_f32[t * kv_width..(t + 1) * kv_width].to_vec()))
            .collect();
        let v_newest: VecDeque<Arc<Vec<f32>>> = (0..n_tokens)
            .rev()
            .map(|t| Arc::new(v_f32[t * kv_width..(t + 1) * kv_width].to_vec()))
            .collect();
        let host_k = pack_int8_ring_newest_first(
            &k_newest,
            n_tokens,
            shape.capacity,
            shape.kv_heads,
            kv_width,
        )
        .expect("pack host k");
        let host_v = pack_int8_ring_newest_first(
            &v_newest,
            n_tokens,
            shape.capacity,
            shape.kv_heads,
            kv_width,
        )
        .expect("pack host v");
        assert_eq!(host_k, gpu_k, "host Int8 packer diverged from GPU K commit");
        assert_eq!(host_v, gpu_v, "host Int8 packer diverged from GPU V commit");

        // 2. Verify unwrapped, full, and wrapped snapshot/restore round-trip is idempotent.
        for position in [5usize, 8usize, 13usize] {
            let n_rows = position.min(shape.capacity);
            let oldest = position - n_rows;
            let k_src: VecDeque<Arc<Vec<f32>>> = (oldest..position)
                .rev()
                .map(|p| {
                    Arc::new(
                        (0..kv_width)
                            .map(|c| (((p * 19 + c * 7) % 211) as f32 - 105.0) * 0.015)
                            .collect(),
                    )
                })
                .collect();
            let v_src: VecDeque<Arc<Vec<f32>>> = (oldest..position)
                .rev()
                .map(|p| {
                    Arc::new(
                        (0..kv_width)
                            .map(|c| -(((p * 23 + c * 11) % 197) as f32 - 98.0) * 0.02)
                            .collect(),
                    )
                })
                .collect();
            let k_packed = pack_int8_ring_newest_first(
                &k_src,
                position,
                shape.capacity,
                shape.kv_heads,
                kv_width,
            )
            .expect("pack k");
            let v_packed = pack_int8_ring_newest_first(
                &v_src,
                position,
                shape.capacity,
                shape.kv_heads,
                kv_width,
            )
            .expect("pack v");
            k_cache.write(0, &k_packed).expect("write k");
            v_cache.write(0, &v_packed).expect("write v");

            let read_slots = if position <= shape.capacity {
                n_rows
            } else {
                shape.capacity
            };
            let k_raw = k_cache.read(0, read_slots * row_bytes).expect("read k");
            let v_raw = v_cache.read(0, read_slots * row_bytes).expect("read v");
            let k_rows = unpack_int8_ring_newest_first(
                &k_raw,
                position,
                shape.capacity,
                shape.kv_heads,
                kv_width,
            );
            let v_rows = unpack_int8_ring_newest_first(
                &v_raw,
                position,
                shape.capacity,
                shape.kv_heads,
                kv_width,
            );
            assert_eq!(k_rows.len(), n_rows);
            assert_eq!(v_rows.len(), n_rows);
            // Re-packing already-quantized values must preserve every ring byte identically.
            let k_deq: VecDeque<Arc<Vec<f32>>> = k_rows.into_iter().map(Arc::new).collect();
            let v_deq: VecDeque<Arc<Vec<f32>>> = v_rows.into_iter().map(Arc::new).collect();
            let k_repacked = pack_int8_ring_newest_first(
                &k_deq,
                position,
                shape.capacity,
                shape.kv_heads,
                kv_width,
            )
            .expect("repack k");
            let v_repacked = pack_int8_ring_newest_first(
                &v_deq,
                position,
                shape.capacity,
                shape.kv_heads,
                kv_width,
            )
            .expect("repack v");
            assert_eq!(
                k_repacked, k_raw,
                "Int8 K ring mismatch at position={position}"
            );
            assert_eq!(
                v_repacked, v_raw,
                "Int8 V ring mismatch at position={position}"
            );
        }
    }

    #[test]
    fn slice12_env_switches_follow_fail_safe_default_on_policy() {
        const CHILD: &str = "family::inkling::metal::tests::slice12_env_switches_follow_fail_safe_default_on_policy";
        if std::env::var_os("INKLING_SLICE12_SWITCH_CHILD").is_some() {
            println!(
                "slice12_switches: grouped_moe={} tiled_rel_attn={}",
                grouped_moe_enabled(),
                tiled_rel_attn_enabled()
            );
            return;
        }
        let exe = std::env::current_exe().expect("test binary");
        let cases: &[(Option<&str>, Option<&str>, bool, bool)] = &[
            (None, None, true, true),
            (Some("1"), Some("1"), true, true),
            (Some("true"), Some(" ON "), true, true),
            (Some("0"), None, false, true),
            (None, Some("0"), true, false),
            (Some("0"), Some("0"), false, false),
            (Some("false"), Some("off"), false, false),
            (Some(""), Some("maybe"), false, false),
            (Some("0\r"), Some("flase"), false, false),
        ];
        for &(moe_val, attn_val, want_moe, want_attn) in cases {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                .env("INKLING_SLICE12_SWITCH_CHILD", "1")
                .env_remove("FIFI_METAL_INKLING_GROUPED_MOE")
                .env_remove("FIFI_METAL_INKLING_TILED_REL_ATTN");
            if let Some(v) = moe_val {
                cmd.env("FIFI_METAL_INKLING_GROUPED_MOE", v);
            }
            if let Some(v) = attn_val {
                cmd.env("FIFI_METAL_INKLING_TILED_REL_ATTN", v);
            }
            let out = cmd.output().expect("spawn switch child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let want =
                format!("slice12_switches: grouped_moe={want_moe} tiled_rel_attn={want_attn}");
            assert!(
                out.status.success() && stdout.contains(&want),
                "case ({moe_val:?}, {attn_val:?}) expected {want:?}, got status={} stdout:\n{stdout}",
                out.status
            );
        }
        // Non-UTF-8 rollback values must fail safe to disabled on both switches.
        {
            use std::os::unix::ffi::OsStrExt;
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                .env("INKLING_SLICE12_SWITCH_CHILD", "1")
                .env(
                    "FIFI_METAL_INKLING_GROUPED_MOE",
                    std::ffi::OsStr::from_bytes(b"\xff"),
                )
                .env(
                    "FIFI_METAL_INKLING_TILED_REL_ATTN",
                    std::ffi::OsStr::from_bytes(b"\xff"),
                );
            let out = cmd.output().expect("spawn non-utf8 switch child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success()
                    && stdout.contains("slice12_switches: grouped_moe=false tiled_rel_attn=false"),
                "non-UTF-8 rollback failed:\n{stdout}"
            );
        }
    }

    #[test]
    fn metal_raw_ring_range_io_roundtrips_wrapped_f16_and_int8_gpu() {
        use crate::kernels::metal::RelativeKvFormat;

        let ctx = MetalContext::new().expect("Metal context");
        let capacity = 64usize;
        let kv_heads = 8usize;
        for fmt in [RelativeKvFormat::F16, RelativeKvFormat::Int8] {
            let row_bytes = kv_heads * fmt.head_bytes();
            let ring_bytes = capacity * row_bytes;
            let k_cache = ctx.allocate(ring_bytes).expect("k_cache");
            let v_cache = ctx.allocate(ring_bytes).expect("v_cache");
            for &position in &[17usize, 64, 95, 193] {
                let oldest = position.saturating_sub(capacity);
                let stored = position - oldest;
                // Generate deterministic per-position native rows (oldest..position).
                let mut k_expect = Vec::with_capacity(stored * row_bytes);
                let mut v_expect = Vec::with_capacity(stored * row_bytes);
                for pos in oldest..position {
                    for b in 0..row_bytes {
                        k_expect.push(((pos * 37 + b * 13) & 0xFF) as u8);
                        v_expect.push(((pos * 53 + b * 7 + 19) & 0xFF) as u8);
                    }
                }
                // Write in 3 arbitrary chunks across modulo wrap boundaries (mirroring streaming restore).
                let splits = [0usize, stored / 3, (stored * 2) / 3, stored];
                for win in splits.windows(2) {
                    let lo = win[0];
                    let hi = win[1];
                    let cnt = hi - lo;
                    if cnt == 0 {
                        continue;
                    }
                    let first_pos = oldest + lo;
                    let start_slot = first_pos % capacity;
                    let first_chunk = cnt.min(capacity - start_slot);
                    let second_chunk = cnt - first_chunk;
                    let fb = first_chunk * row_bytes;
                    let k_slice = &k_expect[lo * row_bytes..hi * row_bytes];
                    let v_slice = &v_expect[lo * row_bytes..hi * row_bytes];
                    k_cache
                        .write(start_slot * row_bytes, &k_slice[..fb])
                        .expect("k w1");
                    v_cache
                        .write(start_slot * row_bytes, &v_slice[..fb])
                        .expect("v w1");
                    if second_chunk > 0 {
                        k_cache.write(0, &k_slice[fb..]).expect("k w2");
                        v_cache.write(0, &v_slice[fb..]).expect("v w2");
                    }
                }
                // Read back an arbitrary sub-range (testing sparse dirty readback across wraparound).
                let sub_start = oldest + stored / 4;
                let sub_count = stored - stored / 4;
                let start_slot = sub_start % capacity;
                let first_chunk = sub_count.min(capacity - start_slot);
                let second_chunk = sub_count - first_chunk;
                let fb = first_chunk * row_bytes;
                let mut k_got = vec![0u8; sub_count * row_bytes];
                let mut v_got = vec![0u8; sub_count * row_bytes];
                k_got[..fb]
                    .copy_from_slice(&k_cache.read(start_slot * row_bytes, fb).expect("k r1"));
                v_got[..fb]
                    .copy_from_slice(&v_cache.read(start_slot * row_bytes, fb).expect("v r1"));
                if second_chunk > 0 {
                    let sb = second_chunk * row_bytes;
                    k_got[fb..].copy_from_slice(&k_cache.read(0, sb).expect("k r2"));
                    v_got[fb..].copy_from_slice(&v_cache.read(0, sb).expect("v r2"));
                }
                let off = (sub_start - oldest) * row_bytes;
                assert_eq!(
                    k_got,
                    k_expect[off..off + sub_count * row_bytes],
                    "fmt={fmt:?} pos={position}"
                );
                assert_eq!(
                    v_got,
                    v_expect[off..off + sub_count * row_bytes],
                    "fmt={fmt:?} pos={position}"
                );
            }
        }
    }

    #[test]
    fn metal_direct_streaming_restore_relative_rings_wrapped_f16_and_int8_gpu() {
        use crate::family::kv_format::{KvFormat, KvRowShape};
        use crate::family::step::snapshot::{
            SnapshotShape, VisitSnapshotShape, WindowSnapshotSpec,
        };
        use crate::kernels::metal::RelativeKvFormat;

        let ctx = MetalContext::new().expect("Metal context");
        let capacity = 64usize;
        let kv_heads = 4usize;
        let head_dim = crate::kernels::metal::RELATIVE_HEAD_DIM as u64;
        let base_live = ctx.live_bytes();

        let make_ring = |format: RelativeKvFormat| {
            let row_bytes = kv_heads * format.head_bytes();
            let ring_bytes = capacity * row_bytes;
            RelativeRing {
                shape: RelativeAttentionShape {
                    query_heads: kv_heads,
                    kv_heads,
                    relative_dims: 32,
                    relative_extent: capacity,
                    capacity,
                    format,
                },
                k_cache: ctx.allocate(ring_bytes).expect("k_cache"),
                v_cache: ctx.allocate(ring_bytes).expect("v_cache"),
            }
        };

        let mut rings = vec![
            make_ring(RelativeKvFormat::F16),
            make_ring(RelativeKvFormat::Int8),
        ];
        let live_with_rings = ctx.live_bytes();
        assert!(live_with_rings > base_live);

        let f16_fmt = KvFormat::F16;
        let int8_fmt = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let row_shape = KvRowShape {
            heads_kv: kv_heads as u64,
            head_dim,
        };
        let window = Some(WindowSnapshotSpec {
            window: capacity,
            rollback_slack: 0,
        });
        let fixed_len = 128usize;
        let shape = SnapshotShape::from_visits(
            Some(fixed_len),
            None,
            vec![
                VisitSnapshotShape {
                    row_shape,
                    k_format: f16_fmt,
                    v_format: Some(f16_fmt),
                    window,
                    indexer: None,
                },
                VisitSnapshotShape {
                    row_shape,
                    k_format: int8_fmt,
                    v_format: Some(int8_fmt),
                    window,
                    indexer: None,
                },
            ],
        );

        // `positions = 95` with `capacity = 64` starts at `31` and wraps `33 + 31` rows.
        let positions = 95usize;
        let (total_bytes, fixed_bytes, planes) =
            crate::family::step::state_disk::plan_snapshot_slab(&shape, positions)
                .expect("plan slab");
        assert_eq!(fixed_bytes, fixed_len);
        let slab: Vec<u8> = (0..total_bytes)
            .map(|i: usize| ((i.wrapping_mul(67) ^ (i >> 7).wrapping_mul(41)) & 0xFF) as u8)
            .collect();

        // Fallback cases return Ok(None) without invoking `read`.
        let mut bad_shape = shape.clone();
        bad_shape.extra_fixed = Some(16);
        assert_eq!(
            try_direct_restore_relative_rings_slice(&mut rings, &bad_shape, positions, &mut |_| {
                panic!("read must not run on fallback shape")
            }),
            Ok(None)
        );
        let mut mismatch_shape = shape.clone();
        mismatch_shape.visits[0].k_format = int8_fmt;
        assert_eq!(
            try_direct_restore_relative_rings_slice(
                &mut rings,
                &mismatch_shape,
                positions,
                &mut |_| panic!("read must not run on row_bytes mismatch")
            ),
            Ok(None)
        );

        // Read errors propagate cleanly without allocating new Metal buffers.
        assert_eq!(
            try_direct_restore_relative_rings_slice(&mut rings, &shape, positions, &mut |_| {
                Err(true)
            }),
            Err(true)
        );
        assert_eq!(ctx.live_bytes(), live_with_rings);

        // Full wrapped restore writes fixed bytes and both F16/Int8 rings bit-for-bit.
        let conv_buf = try_direct_restore_relative_rings_slice(
            &mut rings,
            &shape,
            positions,
            &mut |targets| {
                for (slab_start, dst) in targets.iter_mut() {
                    let len = dst.len();
                    dst.copy_from_slice(&slab[*slab_start..*slab_start + len]);
                }
                Ok(())
            },
        )
        .expect("direct restore ok")
        .expect("direct restore active");
        assert_eq!(conv_buf.as_slice(), &slab[..fixed_len]);
        assert_eq!(ctx.live_bytes(), live_with_rings);

        let oldest = positions - capacity;
        assert_eq!(oldest % capacity, 31);
        for span in planes {
            let ring = &rings[span.visit_slot];
            let buf = if span.is_value {
                &ring.v_cache
            } else {
                &ring.k_cache
            };
            let rows = (span.slab_end - span.slab_start) / span.row_bytes;
            let start_slot = span.first_logical_pos % capacity;
            let first_rows = rows.min(capacity - start_slot);
            let rem_rows = rows - first_rows;
            assert!(rem_rows > 0, "expected wrapped ring split");
            let first_bytes = first_rows * span.row_bytes;
            let mut got = buf
                .read(start_slot * span.row_bytes, first_bytes)
                .expect("read head");
            got.extend_from_slice(&buf.read(0, rem_rows * span.row_bytes).expect("read wrap"));
            assert_eq!(got.as_slice(), &slab[span.slab_start..span.slab_end]);
        }
    }

    #[repr(C, align(16384))]
    struct AlignedPage([u8; 16384]);

    #[test]
    fn metal_relative_part_swap_isolates_kv_rings_and_refuses_mismatch() {
        use crate::kernels::metal::RelativeKvFormat;

        let backing = Box::new(AlignedPage([0u8; 16384]));
        let proj = MetalSafetensorsProjection::open(&backing.0).expect("open proj");
        let head_dim = crate::kernels::metal::RELATIVE_HEAD_DIM;
        let shape_f16 = RelativeAttentionShape {
            query_heads: 2,
            kv_heads: 1,
            relative_dims: 4,
            relative_extent: 8,
            capacity: 4,
            format: RelativeKvFormat::F16,
        };
        let shape_i8 = RelativeAttentionShape {
            format: RelativeKvFormat::Int8,
            ..shape_f16
        };
        let shapes = [shape_f16, shape_i8];
        let kv_ch = shape_f16.kv_heads * head_dim;
        let hidden = 16usize;

        let mut before_init = proj
            .allocate_relative_part(&shapes, hidden, kv_ch)
            .expect("alloc before init");
        assert!(proj.swap_relative_part(&mut before_init).is_err());

        proj.init_relative_rings(&shapes).expect("init rings");
        let expected_part_bytes = shapes
            .iter()
            .map(|s| {
                let rb = s.region_bytes().expect("region bytes");
                let conv = 2 * (kv_ch + hidden) * super::super::metal_decode::SCONV_PAST * 4;
                (rb[1] + rb[2] + conv) as u64
            })
            .sum::<u64>();
        assert_eq!(
            proj.relative_part_bytes(hidden).expect("part bytes"),
            expected_part_bytes
        );
        assert!(proj.relative_part_bytes(0).is_err());
        let mut matched_part = proj
            .allocate_matching_relative_part(hidden)
            .expect("alloc matching");
        assert_eq!(matched_part.rings.len(), shapes.len());
        assert_eq!(matched_part.convs.len(), shapes.len());
        proj.swap_relative_part(&mut matched_part)
            .expect("swap matching");
        proj.swap_relative_part(&mut matched_part)
            .expect("swap matching back");
        let a_k0 = vec![0x11u8; proj.rel_rings.borrow()[0].k_cache.bytes()];
        let a_v1 = vec![0x22u8; proj.rel_rings.borrow()[1].v_cache.bytes()];
        proj.rel_rings.borrow()[0]
            .k_cache
            .write(0, &a_k0)
            .expect("write A k0");
        proj.rel_rings.borrow()[1]
            .v_cache
            .write(0, &a_v1)
            .expect("write A v1");

        assert!(proj.allocate_relative_part(&[], hidden, kv_ch).is_err());
        assert!(
            proj.allocate_relative_part(&shapes, hidden, kv_ch + 1)
                .is_err()
        );
        let mut part_b = proj
            .allocate_relative_part(&shapes, hidden, kv_ch)
            .expect("alloc part B");

        let mut wrong_count = proj
            .allocate_relative_part(&[shape_f16], hidden, kv_ch)
            .expect("alloc 1-visit");
        assert!(proj.swap_relative_part(&mut wrong_count).is_err());

        let mut wrong_shape = proj
            .allocate_relative_part(&[shape_f16, shape_f16], hidden, kv_ch)
            .expect("alloc wrong fmt");
        assert!(proj.swap_relative_part(&mut wrong_shape).is_err());

        let mut synced_without_rd = proj
            .allocate_relative_part(&shapes, hidden, kv_ch)
            .expect("alloc synced");
        synced_without_rd.conv_synced = true;
        assert!(proj.swap_relative_part(&mut synced_without_rd).is_err());

        assert_eq!(
            proj.rel_rings.borrow()[0]
                .k_cache
                .read(0, a_k0.len())
                .expect("read A k0 intact"),
            a_k0
        );

        proj.swap_relative_part(&mut part_b).expect("swap in B");
        let b_k0 = vec![0xAAu8; proj.rel_rings.borrow()[0].k_cache.bytes()];
        let b_v1 = vec![0xBBu8; proj.rel_rings.borrow()[1].v_cache.bytes()];
        proj.rel_rings.borrow()[0]
            .k_cache
            .write(0, &b_k0)
            .expect("write B k0");
        proj.rel_rings.borrow()[1]
            .v_cache
            .write(0, &b_v1)
            .expect("write B v1");

        proj.swap_relative_part(&mut part_b).expect("swap back A");
        assert_eq!(
            proj.rel_rings.borrow()[0]
                .k_cache
                .read(0, a_k0.len())
                .expect("read A k0"),
            a_k0
        );
        assert_eq!(
            proj.rel_rings.borrow()[1]
                .v_cache
                .read(0, a_v1.len())
                .expect("read A v1"),
            a_v1
        );
        assert_eq!(
            part_b.rings[0]
                .k_cache
                .read(0, b_k0.len())
                .expect("read B k0"),
            b_k0
        );
        assert_eq!(
            part_b.rings[1]
                .v_cache
                .read(0, b_v1.len())
                .expect("read B v1"),
            b_v1
        );
    }

    #[test]
    fn metal_relative_part_swap_isolates_visit_convs_and_synced_flag() {
        use crate::family::inkling::inkling2::{Attention, LayerVisit};
        use crate::kernels::metal::RelativeKvFormat;

        let backing = Box::new(AlignedPage([0u8; 16384]));
        let proj = MetalSafetensorsProjection::open(&backing.0).expect("open proj");
        let head_dim = crate::kernels::metal::RELATIVE_HEAD_DIM;
        let shape = RelativeAttentionShape {
            query_heads: 2,
            kv_heads: 1,
            relative_dims: 4,
            relative_extent: 8,
            capacity: 4,
            format: RelativeKvFormat::F16,
        };
        let kv_ch = shape.kv_heads * head_dim;
        let hidden = 16usize;
        let visits = [LayerVisit {
            weight_layer: 0,
            state_slot: 0,
            attention: Attention::Local,
        }];
        let cfg = super::super::metal_decode::InklingDecodeConfig {
            visits: &visits,
            core_start: 0,
            core_end: 0,
            num_passes: 1,
            n_layers_per_attn_res_block: 1,
            hidden,
            gate_rank: 4,
            q_heads: shape.query_heads,
            kv_heads: shape.kv_heads,
            d_rel: shape.relative_dims,
            rel_extent: shape.relative_extent,
            n_routed_experts: 2,
            top_k: 1,
            vocab: 8,
            rms_norm_eps: 1e-6,
            qk_l2_clip: 0.0,
            rel_l2_clip: 0.0,
            log_floor: 0,
            log_alpha: 0.0,
            mlp_caps: [0.0, 0.0],
            route_scale: 1.0,
            final_logit_softcap: 0.0,
        };
        proj.init_relative_rings(&[shape]).expect("init ring");
        let mut rd = super::super::metal_decode::InklingResidentDecode::new(&proj.ctx, &cfg, 4)
            .expect("init resident decode");
        let kv_bytes = rd.visit_convs[0].k_hist.bytes();
        let h_bytes = rd.visit_convs[0].attn_hist.bytes();
        let a_kv = vec![0x33u8; kv_bytes];
        let a_h = vec![0x44u8; h_bytes];
        rd.visit_convs[0].k_hist.write(0, &a_kv).expect("A k_hist");
        rd.visit_convs[0].v_hist.write(0, &a_kv).expect("A v_hist");
        rd.visit_convs[0].attn_hist.write(0, &a_h).expect("A attn");
        rd.visit_convs[0].mlp_hist.write(0, &a_h).expect("A mlp");
        rd.conv_synced = true;
        *proj.resident_decode.borrow_mut() = Some(rd);

        let mut bad_conv = proj
            .allocate_relative_part(&[shape], hidden + 4, kv_ch)
            .expect("alloc wrong hidden");
        assert!(proj.swap_relative_part(&mut bad_conv).is_err());
        assert!(proj.resident_decode_convs_active());

        let mut part_b = proj
            .allocate_relative_part(&[shape], hidden, kv_ch)
            .expect("alloc part B");
        proj.swap_relative_part(&mut part_b).expect("swap in B");
        assert!(!proj.resident_decode_convs_active());
        assert!(part_b.conv_synced);
        let b_kv = vec![0xCCu8; kv_bytes];
        let b_h = vec![0xDDu8; h_bytes];
        {
            let mut rd_opt = proj.resident_decode.borrow_mut();
            let rd = rd_opt.as_mut().expect("active rd");
            assert_eq!(
                rd.visit_convs[0].k_hist.read(0, kv_bytes).expect("zero B"),
                vec![0u8; kv_bytes]
            );
            rd.visit_convs[0].k_hist.write(0, &b_kv).expect("B k_hist");
            rd.visit_convs[0].attn_hist.write(0, &b_h).expect("B attn");
            rd.conv_synced = true;
        }

        proj.swap_relative_part(&mut part_b).expect("swap back A");
        assert!(proj.resident_decode_convs_active());
        assert!(part_b.conv_synced);
        let rd_opt = proj.resident_decode.borrow();
        let rd = rd_opt.as_ref().expect("active rd");
        assert_eq!(
            rd.visit_convs[0].k_hist.read(0, kv_bytes).expect("A k"),
            a_kv
        );
        assert_eq!(
            rd.visit_convs[0].v_hist.read(0, kv_bytes).expect("A v"),
            a_kv
        );
        assert_eq!(
            rd.visit_convs[0].attn_hist.read(0, h_bytes).expect("A a"),
            a_h
        );
        assert_eq!(
            rd.visit_convs[0].mlp_hist.read(0, h_bytes).expect("A m"),
            a_h
        );
        assert_eq!(part_b.convs[0].k_hist.read(0, kv_bytes).expect("B k"), b_kv);
        assert_eq!(
            part_b.convs[0].attn_hist.read(0, h_bytes).expect("B a"),
            b_h
        );
    }
}
