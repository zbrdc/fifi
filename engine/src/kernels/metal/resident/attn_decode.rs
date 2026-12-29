//! Causal GQA attention over fp16 KV caches on Metal (single-token decode and causal chunk
//! prefill). The options are an output gate, per-head zero-value sink logits, and a sliding
//! window + ring cache layout.

use std::sync::OnceLock;

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{MetalKvFormat, RANGE_ALIGN, kv_head_bytes, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/attn_decode.metal");
const KERNEL: &str = "attn_decode";
const KERNEL_Q8: &str = "attn_decode_q8";
const KERNEL_REDUCE: &str = "attn_decode_reduce";

fn split_simd_kernel(head_dim: usize, kv_format: MetalKvFormat) -> &'static str {
    match (kv_format, head_dim) {
        (MetalKvFormat::F16, 64) => "attn_decode_split_simd_d64",
        (MetalKvFormat::F16, 128) => "attn_decode_split_simd_d128",
        (MetalKvFormat::F16, 256) => "attn_decode_split_simd_d256",
        (MetalKvFormat::Int8G32, 64) => "attn_decode_split_simd_q8_d64",
        (MetalKvFormat::Int8G32, 128) => "attn_decode_split_simd_q8_d128",
        (MetalKvFormat::Int8G32, 256) => "attn_decode_split_simd_q8_d256",
        _ => unreachable!("validated head_dim in {{64, 128, 256}}"),
    }
}

fn prefill_tiled_kernel(head_dim: usize, bq: usize, kv_format: MetalKvFormat) -> &'static str {
    match (kv_format, bq, head_dim) {
        (MetalKvFormat::F16, 16, 64) => "attn_prefill_q16_d64",
        (MetalKvFormat::F16, 16, 128) => "attn_prefill_q16_d128",
        (MetalKvFormat::F16, 16, 256) => "attn_prefill_q16_d256",
        (MetalKvFormat::F16, 32, 64) => "attn_prefill_q32_d64",
        (MetalKvFormat::F16, 32, 128) => "attn_prefill_q32_d128",
        (MetalKvFormat::F16, 32, 256) => "attn_prefill_q32_d256",
        (MetalKvFormat::Int8G32, 16, 64) => "attn_prefill_q16_q8_d64",
        (MetalKvFormat::Int8G32, 16, 128) => "attn_prefill_q16_q8_d128",
        (MetalKvFormat::Int8G32, 16, 256) => "attn_prefill_q16_q8_d256",
        (MetalKvFormat::Int8G32, 32, 64) => "attn_prefill_q32_q8_d64",
        (MetalKvFormat::Int8G32, 32, 128) => "attn_prefill_q32_q8_d128",
        (MetalKvFormat::Int8G32, 32, 256) => "attn_prefill_q32_q8_d256",
        _ => unreachable!("validated prefill tile geometry"),
    }
}

/// Selects the FlashAttention-2 query tile height for tiled prefill. The height is `16` (2
/// simdgroups, 64 threads) for short chunks `16..24` to avoid idle simdgroups. The height is `32`
/// (4 simdgroups, 128 threads) for `m >= 24`, measured +6.5% faster and -2.1% mJ/tok on M4 Max at
/// 4K prefill.
fn prefill_tile_bq(m: usize) -> usize {
    if m < 24 { 16 } else { 32 }
}

/// Shared default-on switch for tiled FlashAttention-2 Metal prefill attention.
/// Set `FIFI_METAL_PREFILL_ATTN_TILED=0` to roll back `m >= 16` calls to FP32 `attn_decode` or
/// `attn_decode_q8`. Any non-true or malformed value also rolls back safely.
pub(crate) fn prefill_attn_tiled_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| crate::env_switch::env_allows_default_on("FIFI_METAL_PREFILL_ATTN_TILED"))
}

const MAX_TOKENS: usize = 65_535;
const MAX_HEADS: usize = 256;
const MAX_KV_HEADS: usize = 64;
const MAX_ROWS: usize = (1 << 30) - 1;
const MAX_SPLITS: usize = 128;
const MAX_GQA_GROUP: usize = 8;
const SCALE_LIMIT: f32 = 1e30;

/// Scratch bytes required by split-KV attention for `m` rows, `n_head` query heads, `head_dim`
/// channels, and `n_splits` KV partitions.
pub(crate) fn attn_decode_part_bytes(
    m: usize,
    n_head: usize,
    head_dim: usize,
    n_splits: usize,
) -> Result<usize, EngError> {
    if m == 0
        || n_head == 0
        || !matches!(head_dim, 64 | 128 | 256)
        || !(1..=MAX_SPLITS).contains(&n_splits)
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal attn_decode_part_bytes geometry: m={m} n_head={n_head} head_dim={head_dim} n_splits={n_splits}"
        )));
    }
    m.checked_mul(n_head)
        .and_then(|v| v.checked_mul(n_splits))
        .and_then(|v| v.checked_mul(head_dim + 2))
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| EngError::BadRequest("Metal attn_decode part size overflows".to_owned()))
}

const FLAG_GATE: u32 = 1 << 0;
const FLAG_SINKS: u32 = 1 << 1;
const FLAG_IMM_KV_LEN: u32 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnShape {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cache_rows: usize,
    pub(crate) ld: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnSpan {
    pub(crate) window: usize,
    pub(crate) ring: usize,
}

impl AttnSpan {
    pub(crate) const FULL: Self = Self { window: 0, ring: 0 };
}

#[derive(Clone, Copy)]
pub(crate) struct AttnDecodeCall<'b> {
    pub(crate) shape: AttnShape,
    pub(crate) span: AttnSpan,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) kv_len: DeviceRange<'b>,
    pub(crate) sinks: Option<DeviceRange<'b>>,
    pub(crate) out: DeviceRange<'b>,
}

/// Chunk variant of [`AttnDecodeCall`] taking an immediate `kv_len` (for causal prefill starting
/// at `p0`, `kv_len = p0 + 1` so token `t` attends over `0..=p0 + t`).
#[derive(Clone, Copy)]
pub(crate) struct AttnDecodeChunkCall<'b> {
    pub(crate) shape: AttnShape,
    pub(crate) span: AttnSpan,
    pub(crate) scale: f32,
    pub(crate) kv_len: usize,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) sinks: Option<DeviceRange<'b>>,
    pub(crate) out: DeviceRange<'b>,
}

/// Split-KV variant of [`AttnDecodeCall`] distributing the KV span across `n_splits` threadgroups
/// into `part`, followed by a reduction pass into `out`.
#[derive(Clone, Copy)]
pub(crate) struct AttnDecodeSplitCall<'b> {
    pub(crate) call: AttnDecodeCall<'b>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) n_splits: usize,
}

/// Split-KV variant of [`AttnDecodeChunkCall`].
#[derive(Clone, Copy)]
pub(crate) struct AttnDecodeChunkSplitCall<'b> {
    pub(crate) call: AttnDecodeChunkCall<'b>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) n_splits: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnDecodeParams {
    m: u32,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    ld: u32,
    cache_rows: u32,
    window: u32,
    ring: u32,
    flags: u32,
    scale: f32,
    imm_kv_len: i32,
    n_splits: u32,
}

const _: () = assert!(std::mem::size_of::<AttnDecodeParams>() == 48);

impl AttnDecodeParams {
    fn bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        let words = [
            self.m,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            self.ld,
            self.cache_rows,
            self.window,
            self.ring,
            self.flags,
            self.scale.to_bits(),
            self.imm_kv_len as u32,
            self.n_splits,
        ];
        for (slot, word) in words.into_iter().enumerate() {
            out[slot * 4..slot * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

struct DecodePlan {
    bindings: [Binding; 7],
    params: AttnDecodeParams,
    n_head: usize,
    n_kv_head: usize,
    m: usize,
    head_dim: usize,
}

impl DecodePlan {
    fn gqa_groups(&self) -> usize {
        let group = self.n_head / self.n_kv_head;
        let gqa_tiles = group.div_ceil(MAX_GQA_GROUP);
        self.n_kv_head * gqa_tiles
    }

    fn gqa_grid_x(&self) -> usize {
        self.gqa_groups() * self.head_dim
    }
}

enum KvLenSource<'b> {
    Device(DeviceRange<'b>),
    Immediate(usize),
}

impl MetalContext {
    pub(crate) fn attn_decode(&self, call: AttnDecodeCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_decode(call)?;
        frame.drain().map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn attn_decode_q8(&self, call: AttnDecodeCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_decode_q8(call)?;
        frame.drain().map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn attn_decode_split(&self, call: AttnDecodeSplitCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_decode_split(call)?;
        frame.drain().map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn attn_decode_split_q8(
        &self,
        call: AttnDecodeSplitCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_decode_split_q8(call)?;
        frame.drain().map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn attn_decode_chunk_q8(
        &self,
        call: AttnDecodeChunkCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_decode_chunk_q8(call)?;
        frame.drain().map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn attn_decode_chunk_split_q8(
        &self,
        call: AttnDecodeChunkSplitCall<'_>,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_decode_chunk_split_q8(call)?;
        frame.drain().map(|_| ())
    }

    #[cfg(test)]
    pub(crate) fn attn_prefill_tiled_bq(
        &self,
        call: AttnDecodeChunkCall<'_>,
        bq: usize,
    ) -> Result<(), EngError> {
        let mut frame = self.frame();
        let plan = plan_attn_decode(
            frame.shared(),
            call.shape,
            call.span,
            call.scale,
            MetalKvFormat::F16,
            call.q,
            call.proj,
            call.k_cache,
            call.v_cache,
            KvLenSource::Immediate(call.kv_len),
            call.sinks,
            call.out,
            1,
        )?;
        frame.encode_attn_prefill_tiled(plan, bq, MetalKvFormat::F16)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn attn_decode(&mut self, call: AttnDecodeCall<'_>) -> Result<(), EngError> {
        self.attn_decode_with_format(call, MetalKvFormat::F16)
    }

    pub(crate) fn attn_decode_q8(&mut self, call: AttnDecodeCall<'_>) -> Result<(), EngError> {
        self.attn_decode_with_format(call, MetalKvFormat::Int8G32)
    }

    fn attn_decode_with_format(
        &mut self,
        call: AttnDecodeCall<'_>,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        let plan = plan_attn_decode(
            self.shared(),
            call.shape,
            call.span,
            call.scale,
            kv_format,
            call.q,
            call.proj,
            call.k_cache,
            call.v_cache,
            KvLenSource::Device(call.kv_len),
            call.sinks,
            call.out,
            1,
        )?;
        self.encode_attn_decode(plan, kv_format)
    }

    pub(crate) fn attn_decode_split(
        &mut self,
        call: AttnDecodeSplitCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_split_with_format(call, MetalKvFormat::F16)
    }

    pub(crate) fn attn_decode_split_q8(
        &mut self,
        call: AttnDecodeSplitCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_split_with_format(call, MetalKvFormat::Int8G32)
    }

    fn attn_decode_split_with_format(
        &mut self,
        call: AttnDecodeSplitCall<'_>,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        if call.n_splits <= 1 {
            return self.attn_decode_with_format(call.call, kv_format);
        }
        let c = call.call;
        let part_need =
            attn_decode_part_bytes(c.shape.m, c.shape.n_head, c.shape.head_dim, call.n_splits)?;
        require_range(self.shared(), "part", &call.part, part_need, RANGE_ALIGN)?;
        for other in [c.q, c.k_cache, c.v_cache, c.kv_len, c.out] {
            if overlaps(&call.part, &other) {
                return Err(EngError::BadRequest(
                    "Metal attn_decode_split part overlaps another buffer".to_owned(),
                ));
            }
        }
        for opt in [c.proj, c.sinks].into_iter().flatten() {
            if overlaps(&call.part, &opt) {
                return Err(EngError::BadRequest(
                    "Metal attn_decode_split part overlaps proj or sinks".to_owned(),
                ));
            }
        }
        let plan = plan_attn_decode(
            self.shared(),
            c.shape,
            c.span,
            c.scale,
            kv_format,
            c.q,
            c.proj,
            c.k_cache,
            c.v_cache,
            KvLenSource::Device(c.kv_len),
            c.sinks,
            c.out,
            call.n_splits,
        )?;
        self.encode_attn_decode_split(plan, call.part.binding(), call.n_splits, kv_format)
    }

    pub(crate) fn attn_decode_chunk(
        &mut self,
        call: AttnDecodeChunkCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_chunk_with_format(call, MetalKvFormat::F16)
    }

    pub(crate) fn attn_decode_chunk_q8(
        &mut self,
        call: AttnDecodeChunkCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_chunk_with_format(call, MetalKvFormat::Int8G32)
    }

    fn attn_decode_chunk_with_format(
        &mut self,
        call: AttnDecodeChunkCall<'_>,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        let plan = plan_attn_decode(
            self.shared(),
            call.shape,
            call.span,
            call.scale,
            kv_format,
            call.q,
            call.proj,
            call.k_cache,
            call.v_cache,
            KvLenSource::Immediate(call.kv_len),
            call.sinks,
            call.out,
            1,
        )?;
        self.encode_attn_decode(plan, kv_format)
    }

    pub(crate) fn attn_decode_chunk_split(
        &mut self,
        call: AttnDecodeChunkSplitCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_chunk_split_with_format(call, MetalKvFormat::F16)
    }

    pub(crate) fn attn_decode_chunk_split_q8(
        &mut self,
        call: AttnDecodeChunkSplitCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_chunk_split_with_format(call, MetalKvFormat::Int8G32)
    }

    fn attn_decode_chunk_split_with_format(
        &mut self,
        call: AttnDecodeChunkSplitCall<'_>,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        if call.n_splits <= 1 {
            return self.attn_decode_chunk_with_format(call.call, kv_format);
        }
        let c = call.call;
        let part_need =
            attn_decode_part_bytes(c.shape.m, c.shape.n_head, c.shape.head_dim, call.n_splits)?;
        require_range(self.shared(), "part", &call.part, part_need, RANGE_ALIGN)?;
        for other in [c.q, c.k_cache, c.v_cache, c.out] {
            if overlaps(&call.part, &other) {
                return Err(EngError::BadRequest(
                    "Metal attn_decode_chunk_split part overlaps another buffer".to_owned(),
                ));
            }
        }
        for opt in [c.proj, c.sinks].into_iter().flatten() {
            if overlaps(&call.part, &opt) {
                return Err(EngError::BadRequest(
                    "Metal attn_decode_chunk_split part overlaps proj or sinks".to_owned(),
                ));
            }
        }
        let plan = plan_attn_decode(
            self.shared(),
            c.shape,
            c.span,
            c.scale,
            kv_format,
            c.q,
            c.proj,
            c.k_cache,
            c.v_cache,
            KvLenSource::Immediate(c.kv_len),
            c.sinks,
            c.out,
            call.n_splits,
        )?;
        self.encode_attn_decode_split(plan, call.part.binding(), call.n_splits, kv_format)
    }

    fn encode_attn_decode(
        &mut self,
        plan: DecodePlan,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        if plan.m >= 16 && prefill_attn_tiled_enabled() {
            return match (kv_format, plan.head_dim) {
                (MetalKvFormat::F16, 128) => {
                    self.encode_attn_prefill_dsplit(plan, "attn_prefill_dsplit_q16_d128", 16)
                }
                (MetalKvFormat::F16, 256) => {
                    self.encode_attn_prefill_dsplit(plan, "attn_prefill_dsplit_q8_d256", 8)
                }
                _ => {
                    let bq = prefill_tile_bq(plan.m);
                    self.encode_attn_prefill_tiled(plan, bq, kv_format)
                }
            };
        }
        let name = match kv_format {
            MetalKvFormat::F16 => KERNEL,
            MetalKvFormat::Int8G32 => KERNEL_Q8,
        };
        let kernel = self.shared().kernel(name, SOURCE)?;
        let grid: Grid = [plan.gqa_grid_x(), plan.m, 1];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params.bytes(),
            grid,
            [plan.head_dim, 1, 1],
            1,
        )
    }

    fn encode_attn_prefill_dsplit(
        &mut self,
        plan: DecodePlan,
        name: &'static str,
        bq: usize,
    ) -> Result<(), EngError> {
        let kernel = self.shared().kernel(name, SOURCE)?;
        let threads = 128usize;
        let q_blocks = plan.m.div_ceil(bq);
        let grid: Grid = [plan.n_head * threads, q_blocks, 1];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params.bytes(),
            grid,
            [threads, 1, 1],
            1,
        )
    }

    fn encode_attn_prefill_tiled(
        &mut self,
        plan: DecodePlan,
        bq: usize,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        let kernel = self
            .shared()
            .kernel(prefill_tiled_kernel(plan.head_dim, bq, kv_format), SOURCE)?;
        let threads = (bq / 8) * 32;
        let q_blocks = plan.m.div_ceil(bq);
        let grid: Grid = [plan.n_head * threads, q_blocks, 1];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params.bytes(),
            grid,
            [threads, 1, 1],
            1,
        )
    }

    fn encode_attn_decode_split(
        &mut self,
        plan: DecodePlan,
        part: Binding,
        n_splits: usize,
        kv_format: MetalKvFormat,
    ) -> Result<(), EngError> {
        let split_kernel = self
            .shared()
            .kernel(split_simd_kernel(plan.head_dim, kv_format), SOURCE)?;
        let reduce_kernel = self.shared().kernel(KERNEL_REDUCE, SOURCE)?;
        let params = plan.params.bytes();
        // bindings: [q(0), proj(1), k_cache(2), v_cache(3), kv_len(4), sinks(5), out(6)]
        let split_bindings = [
            plan.bindings[0],
            plan.bindings[2],
            plan.bindings[3],
            plan.bindings[4],
            part,
        ];
        let group = plan.n_head / plan.n_kv_head;
        let tg_simds = group.min(MAX_GQA_GROUP);
        let tg_threads = tg_simds * 32;
        self.encode(
            &split_kernel,
            &split_bindings,
            &params,
            [plan.gqa_groups() * tg_threads, plan.m, n_splits],
            [tg_threads, 1, 1],
            1,
        )?;
        let reduce_bindings = [
            part,
            plan.bindings[1],
            plan.bindings[4],
            plan.bindings[5],
            plan.bindings[6],
        ];
        self.encode(
            &reduce_kernel,
            &reduce_bindings,
            &params,
            [plan.n_head * plan.head_dim, plan.m, 1],
            [plan.head_dim, 1, 1],
            1,
        )
    }
}

fn validate_attn_decode_geometry(s: AttnShape, span: AttnSpan, scale: f32) -> Result<(), EngError> {
    if !matches!(s.head_dim, 64 | 128 | 256) {
        return Err(EngError::BadRequest(format!(
            "Metal attn_decode requires head_dim in {{64, 128, 256}}, got {}",
            s.head_dim
        )));
    }
    if !(1..=MAX_TOKENS).contains(&s.m)
        || !(1..=MAX_HEADS).contains(&s.n_head)
        || !(1..=MAX_KV_HEADS).contains(&s.n_kv_head)
        || !s.n_head.is_multiple_of(s.n_kv_head)
        || !(1..=MAX_ROWS).contains(&s.cache_rows)
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal attn_decode geometry: {s:?}"
        )));
    }
    if span.ring != 0
        && (span.window == 0
            || span.window.saturating_add(s.m - 1) > span.ring
            || span.ring > s.cache_rows)
    {
        return Err(EngError::BadRequest(format!(
            "invalid Metal attn_decode ring/window span: {span:?} with cache_rows={}, m={}",
            s.cache_rows, s.m
        )));
    }
    if !scale.is_finite() || scale <= 0.0 || scale >= SCALE_LIMIT {
        return Err(EngError::BadRequest(format!(
            "Metal attn_decode scale must be finite in (0, {SCALE_LIMIT}), got {scale}"
        )));
    }
    Ok(())
}

fn validate_attn_decode_required_ranges(
    shared: &Shared,
    s: AttnShape,
    kv_format: MetalKvFormat,
    q: &DeviceRange<'_>,
    k_cache: &DeviceRange<'_>,
    v_cache: &DeviceRange<'_>,
    out: &DeviceRange<'_>,
) -> Result<(), EngError> {
    let q_need =
        s.m.checked_mul(s.n_head)
            .and_then(|v| v.checked_mul(s.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("Metal attn_decode q size overflows".to_owned()))?;
    let head_bytes = kv_head_bytes(s.head_dim, kv_format);
    let cache_need = s
        .cache_rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(head_bytes))
        .ok_or_else(|| EngError::BadRequest("Metal attn_decode cache size overflows".to_owned()))?;

    require_range(shared, "q", q, q_need, RANGE_ALIGN)?;
    require_range(shared, "k_cache", k_cache, cache_need, RANGE_ALIGN)?;
    require_range(shared, "v_cache", v_cache, cache_need, RANGE_ALIGN)?;
    require_range(shared, "out", out, q_need, RANGE_ALIGN)?;
    Ok(())
}

fn resolve_attn_decode_optional<'a>(
    shared: &Shared,
    s: AttnShape,
    fallback: DeviceRange<'a>,
    proj: Option<DeviceRange<'a>>,
    sinks: Option<DeviceRange<'a>>,
    flags: &mut u32,
) -> Result<(DeviceRange<'a>, usize, DeviceRange<'a>), EngError> {
    let (proj_range, ld) = match proj {
        Some(proj) => {
            let min_ld = s.n_head * 2 * s.head_dim;
            if s.ld < min_ld {
                return Err(EngError::BadRequest(format!(
                    "Metal attn_decode ld {} is below {min_ld}",
                    s.ld
                )));
            }
            let proj_need = (s.m - 1)
                .checked_mul(s.ld)
                .and_then(|v| v.checked_add(min_ld))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    EngError::BadRequest("Metal attn_decode proj size overflows".to_owned())
                })?;
            require_range(shared, "proj", &proj, proj_need, RANGE_ALIGN)?;
            *flags |= FLAG_GATE;
            (proj, s.ld)
        }
        None => (fallback, 0),
    };
    let sinks_range = match sinks {
        Some(sinks) => {
            require_range(shared, "sinks", &sinks, s.n_head * 4, RANGE_ALIGN)?;
            *flags |= FLAG_SINKS;
            sinks
        }
        None => fallback,
    };
    Ok((proj_range, ld, sinks_range))
}

fn resolve_kv_len_source(
    shared: &Shared,
    s: AttnShape,
    span: AttnSpan,
    q: DeviceRange<'_>,
    out: DeviceRange<'_>,
    kv_len_source: KvLenSource<'_>,
) -> Result<(Binding, i32, u32), EngError> {
    match kv_len_source {
        KvLenSource::Device(kv_len) => {
            require_range(shared, "kv_len", &kv_len, 4, RANGE_ALIGN)?;
            if overlaps(&out, &kv_len) {
                return Err(EngError::BadRequest(
                    "Metal attn_decode out overlaps kv_len".to_owned(),
                ));
            }
            Ok((kv_len.binding(), 0i32, 0))
        }
        KvLenSource::Immediate(kv_len) => {
            let kv_len_i32 = i32::try_from(kv_len).map_err(|_| {
                EngError::BadRequest(format!(
                    "Metal attn_decode_chunk kv_len {kv_len} exceeds i32::MAX"
                ))
            })?;
            let valid = (1..(1usize << 30)).contains(&kv_len)
                && (span.ring != 0
                    || kv_len
                        .checked_add(s.m - 1)
                        .is_some_and(|end| end <= s.cache_rows));
            if !valid {
                return Err(EngError::BadRequest(format!(
                    "Metal attn_decode_chunk kv_len {kv_len} invalid for m={}, cache_rows={}",
                    s.m, s.cache_rows
                )));
            }
            Ok((q.binding(), kv_len_i32, FLAG_IMM_KV_LEN))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_attn_decode(
    shared: &Shared,
    s: AttnShape,
    span: AttnSpan,
    scale: f32,
    kv_format: MetalKvFormat,
    q: DeviceRange<'_>,
    proj: Option<DeviceRange<'_>>,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
    kv_len_source: KvLenSource<'_>,
    sinks: Option<DeviceRange<'_>>,
    out: DeviceRange<'_>,
    n_splits: usize,
) -> Result<DecodePlan, EngError> {
    validate_attn_decode_geometry(s, span, scale)?;
    validate_attn_decode_required_ranges(shared, s, kv_format, &q, &k_cache, &v_cache, &out)?;

    let mut flags = 0u32;
    let (proj_range, ld, sinks_range) =
        resolve_attn_decode_optional(shared, s, q, proj, sinks, &mut flags)?;
    let (kv_len_binding, imm_kv_len, kv_len_flag) =
        resolve_kv_len_source(shared, s, span, q, out, kv_len_source)?;
    flags |= kv_len_flag;

    for inp in [q, k_cache, v_cache] {
        if overlaps(&out, &inp) {
            return Err(EngError::BadRequest(
                "Metal attn_decode out overlaps an input range".to_owned(),
            ));
        }
    }
    for opt in [proj, sinks].into_iter().flatten() {
        if overlaps(&out, &opt) {
            return Err(EngError::BadRequest(
                "Metal attn_decode out overlaps proj or sinks".to_owned(),
            ));
        }
    }

    Ok(DecodePlan {
        bindings: [
            q.binding(),
            proj_range.binding(),
            k_cache.binding(),
            v_cache.binding(),
            kv_len_binding,
            sinks_range.binding(),
            out.binding(),
        ],
        params: AttnDecodeParams {
            m: s.m as u32,
            n_head: s.n_head as u32,
            n_kv_head: s.n_kv_head as u32,
            head_dim: s.head_dim as u32,
            ld: ld as u32,
            cache_rows: s.cache_rows as u32,
            window: span.window as u32,
            ring: span.ring as u32,
            flags,
            scale,
            imm_kv_len,
            n_splits: n_splits as u32,
        },
        n_head: s.n_head,
        n_kv_head: s.n_kv_head,
        m: s.m,
        head_dim: s.head_dim,
    })
}
