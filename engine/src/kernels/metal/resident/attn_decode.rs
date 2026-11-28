//! Causal GQA attention over fp16 KV caches on Metal (single-token decode and causal chunk
//! prefill), with optional output gate, optional per-head zero-value sink logits, and optional
//! sliding window + ring cache layout.

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

#[cfg(test)]
mod tests;

const SOURCE: &str = include_str!("../native/attn_decode.metal");
const KERNEL: &str = "attn_decode";

const MAX_TOKENS: usize = 65_535;
const MAX_HEADS: usize = 256;
const MAX_KV_HEADS: usize = 64;
const MAX_ROWS: usize = (1 << 30) - 1;
const SCALE_LIMIT: f32 = 1e30;

const FLAG_GATE: u32 = 1 << 0;
const FLAG_SINKS: u32 = 1 << 1;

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
    pad0: u32,
    pad1: u32,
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
            self.pad0,
            self.pad1,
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
    m: usize,
    head_dim: usize,
}

impl MetalContext {
    pub(crate) fn attn_decode(&self, call: AttnDecodeCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_decode(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn attn_decode(&mut self, call: AttnDecodeCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_attn_decode(shared, &call)?;
        let kernel = shared.kernel(KERNEL, SOURCE)?;
        let grid: Grid = [plan.n_head * plan.head_dim, plan.m, 1];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params.bytes(),
            grid,
            [plan.head_dim, 1, 1],
            1,
        )
    }
}

fn plan_attn_decode(shared: &Shared, call: &AttnDecodeCall<'_>) -> Result<DecodePlan, EngError> {
    let s = call.shape;
    let span = call.span;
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
    if !call.scale.is_finite() || call.scale <= 0.0 || call.scale >= SCALE_LIMIT {
        return Err(EngError::BadRequest(format!(
            "Metal attn_decode scale must be finite in (0, {SCALE_LIMIT}), got {}",
            call.scale
        )));
    }

    let q_need =
        s.m.checked_mul(s.n_head)
            .and_then(|v| v.checked_mul(s.head_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| EngError::BadRequest("Metal attn_decode q size overflows".to_owned()))?;
    let cache_need = s
        .cache_rows
        .checked_mul(s.n_kv_head)
        .and_then(|v| v.checked_mul(s.head_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| EngError::BadRequest("Metal attn_decode cache size overflows".to_owned()))?;

    require_range(shared, "q", &call.q, q_need, RANGE_ALIGN)?;
    require_range(shared, "k_cache", &call.k_cache, cache_need, RANGE_ALIGN)?;
    require_range(shared, "v_cache", &call.v_cache, cache_need, RANGE_ALIGN)?;
    require_range(shared, "kv_len", &call.kv_len, 4, RANGE_ALIGN)?;
    require_range(shared, "out", &call.out, q_need, RANGE_ALIGN)?;

    let mut flags = 0u32;
    let (proj_range, ld) = match call.proj {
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
            flags |= FLAG_GATE;
            (proj, s.ld)
        }
        None => (call.q, 0),
    };
    let sinks_range = match call.sinks {
        Some(sinks) => {
            require_range(shared, "sinks", &sinks, s.n_head * 4, RANGE_ALIGN)?;
            flags |= FLAG_SINKS;
            sinks
        }
        None => call.q,
    };

    for inp in [call.q, call.k_cache, call.v_cache, call.kv_len] {
        if overlaps(&call.out, &inp) {
            return Err(EngError::BadRequest(
                "Metal attn_decode out overlaps an input range".to_owned(),
            ));
        }
    }
    for opt in [call.proj, call.sinks].into_iter().flatten() {
        if overlaps(&call.out, &opt) {
            return Err(EngError::BadRequest(
                "Metal attn_decode out overlaps proj or sinks".to_owned(),
            ));
        }
    }

    Ok(DecodePlan {
        bindings: [
            call.q.binding(),
            proj_range.binding(),
            call.k_cache.binding(),
            call.v_cache.binding(),
            call.kv_len.binding(),
            sinks_range.binding(),
            call.out.binding(),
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
            scale: call.scale,
            pad0: 0,
            pad1: 0,
        },
        n_head: s.n_head,
        m: s.m,
        head_dim: s.head_dim,
    })
}
