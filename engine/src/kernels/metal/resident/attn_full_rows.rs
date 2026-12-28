//! Non-causal full-row GQA attention over `f32` queries and `f16` key/value rows on Metal
//! (matching `attn_prep_chunk` linear `SlotMode::Position` output) with an optional sigmoid output
//! gate.
//!
//! [`Frame::attn_full_rows`] encodes one dispatch into the open command buffer of a frame. Every
//! validation error returns `EngError::BadRequest` before any native call so invalid arguments
//! never latch the backend terminal.

use crate::EngError;

use super::super::context::{Grid, Shared};
use super::super::frame::Frame;
use super::super::native::Binding;
use super::super::{DeviceRange, MetalContext};
use super::{RANGE_ALIGN, overlaps, require_range};

const SOURCE: &str = include_str!("../native/attn_full_rows.metal");
const KERNEL: &str = "attn_full_rows";

const FLAG_GATE: u32 = 1 << 0;
const SIMD_WIDTH: usize = 32;
const SIMD_PER_TG: usize = 8;
const THREADGROUP: usize = SIMD_WIDTH * SIMD_PER_TG;

pub(crate) const ATTN_FULL_ROWS_MAX_ROWS: usize = 32_768;
const MAX_HEADS: usize = 256;
const MAX_KV_HEADS: usize = 64;
const MAX_HEAD_DIM: usize = 256;
const SCALE_LIMIT: f32 = 1e30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnFullRowsShape {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) q_off: usize,
    pub(crate) gate_off: usize,
    pub(crate) gate_step: usize,
    pub(crate) k_off: usize,
    pub(crate) v_off: usize,
    pub(crate) out_off: usize,
    pub(crate) ld_q: usize,
    pub(crate) ld_gate: usize,
    pub(crate) ld_k: usize,
    pub(crate) ld_v: usize,
    pub(crate) ld_out: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct AttnFullRowsCall<'b> {
    pub(crate) shape: AttnFullRowsShape,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) gate: Option<DeviceRange<'b>>,
    pub(crate) k: DeviceRange<'b>,
    pub(crate) v: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnFullRowsParams {
    m: u32,
    n_head: u32,
    n_kv_head: u32,
    head_dim: u32,
    q_off: u32,
    gate_off: u32,
    gate_step: u32,
    k_off: u32,
    v_off: u32,
    out_off: u32,
    ld_q: u32,
    ld_gate: u32,
    ld_k: u32,
    ld_v: u32,
    ld_out: u32,
    flags: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const _: () = assert!(std::mem::size_of::<AttnFullRowsParams>() == 80);

impl AttnFullRowsParams {
    fn bytes(self) -> [u8; 80] {
        super::write_words(&[
            self.m,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            self.q_off,
            self.gate_off,
            self.gate_step,
            self.k_off,
            self.v_off,
            self.out_off,
            self.ld_q,
            self.ld_gate,
            self.ld_k,
            self.ld_v,
            self.ld_out,
            self.flags,
            self.scale.to_bits(),
            self.pad0,
            self.pad1,
            self.pad2,
        ])
    }
}

struct FullRowsPlan {
    bindings: [Binding; 5],
    params: AttnFullRowsParams,
    pairs: usize,
}

impl MetalContext {
    #[cfg(test)]
    pub(crate) fn attn_full_rows(&self, call: AttnFullRowsCall<'_>) -> Result<(), EngError> {
        let mut frame = self.frame();
        frame.attn_full_rows(call)?;
        frame.drain().map(|_| ())
    }
}

impl Frame {
    pub(crate) fn attn_full_rows(&mut self, call: AttnFullRowsCall<'_>) -> Result<(), EngError> {
        let shared = self.shared();
        let plan = plan_attn_full_rows(shared, &call)?;
        let kernel = shared.kernel(KERNEL, SOURCE)?;
        let tgs = plan.pairs.div_ceil(SIMD_PER_TG);
        let grid: Grid = [tgs * THREADGROUP, 1, 1];
        self.encode(
            &kernel,
            &plan.bindings,
            &plan.params.bytes(),
            grid,
            [THREADGROUP, 1, 1],
            1,
        )
    }
}

fn bad(msg: impl Into<String>) -> EngError {
    EngError::BadRequest(msg.into())
}

fn span_bytes(
    rows: usize,
    ld: usize,
    off: usize,
    width: usize,
    elem_bytes: usize,
) -> Result<usize, EngError> {
    debug_assert!(rows >= 1);
    let tail = off
        .checked_add(width)
        .ok_or_else(|| bad("Metal attn_full_rows span overflows"))?;
    let elems = (rows - 1)
        .checked_mul(ld)
        .and_then(|n| n.checked_add(tail))
        .ok_or_else(|| bad("Metal attn_full_rows byte size overflows"))?;
    elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| bad("Metal attn_full_rows byte size overflows"))
}

fn plan_attn_full_rows(
    shared: &Shared,
    call: &AttnFullRowsCall<'_>,
) -> Result<FullRowsPlan, EngError> {
    let s = call.shape;
    if !(1..=ATTN_FULL_ROWS_MAX_ROWS).contains(&s.m)
        || !(1..=MAX_HEADS).contains(&s.n_head)
        || !(1..=MAX_KV_HEADS).contains(&s.n_kv_head)
        || !s.n_head.is_multiple_of(s.n_kv_head)
        || s.head_dim == 0
        || s.head_dim > MAX_HEAD_DIM
    {
        return Err(bad(format!("invalid Metal attn_full_rows shape: {s:?}")));
    }
    if !call.scale.is_finite() || call.scale.abs() > SCALE_LIMIT {
        return Err(bad(format!(
            "invalid Metal attn_full_rows scale: {}",
            call.scale
        )));
    }
    let q_width = s
        .n_head
        .checked_mul(s.head_dim)
        .ok_or_else(|| bad("Metal attn_full_rows q_width overflows"))?;
    let kv_width = s
        .n_kv_head
        .checked_mul(s.head_dim)
        .ok_or_else(|| bad("Metal attn_full_rows kv_width overflows"))?;
    let q_end = s
        .q_off
        .checked_add(q_width)
        .ok_or_else(|| bad("Metal attn_full_rows q range overflows"))?;
    let k_end = s
        .k_off
        .checked_add(kv_width)
        .ok_or_else(|| bad("Metal attn_full_rows k range overflows"))?;
    let v_end = s
        .v_off
        .checked_add(kv_width)
        .ok_or_else(|| bad("Metal attn_full_rows v range overflows"))?;
    let o_end = s
        .out_off
        .checked_add(q_width)
        .ok_or_else(|| bad("Metal attn_full_rows out range overflows"))?;
    if s.ld_q < q_end || s.ld_k < k_end || s.ld_v < v_end || s.ld_out < o_end {
        return Err(bad(format!(
            "Metal attn_full_rows stride smaller than row end: {s:?}"
        )));
    }

    let q_need = span_bytes(s.m, s.ld_q, s.q_off, q_width, 4)?;
    let k_need = span_bytes(s.m, s.ld_k, s.k_off, kv_width, 2)?;
    let v_need = span_bytes(s.m, s.ld_v, s.v_off, kv_width, 2)?;
    let o_need = span_bytes(s.m, s.ld_out, s.out_off, q_width, 4)?;

    require_range(shared, "attn_full_rows q", &call.q, q_need, RANGE_ALIGN)?;
    require_range(shared, "attn_full_rows k", &call.k, k_need, RANGE_ALIGN)?;
    require_range(shared, "attn_full_rows v", &call.v, v_need, RANGE_ALIGN)?;
    require_range(shared, "attn_full_rows out", &call.out, o_need, RANGE_ALIGN)?;
    if overlaps(&call.out, &call.q) || overlaps(&call.out, &call.k) || overlaps(&call.out, &call.v)
    {
        return Err(bad("Metal attn_full_rows output must not overlap inputs"));
    }

    let (gate_range, flags) = if let Some(g) = call.gate {
        if s.gate_step < s.head_dim {
            return Err(bad("Metal attn_full_rows gate_step < head_dim"));
        }
        let g_width = (s.n_head - 1)
            .checked_mul(s.gate_step)
            .and_then(|n| n.checked_add(s.head_dim))
            .ok_or_else(|| bad("Metal attn_full_rows gate width overflows"))?;
        let g_end = s
            .gate_off
            .checked_add(g_width)
            .ok_or_else(|| bad("Metal attn_full_rows gate end overflows"))?;
        if s.ld_gate < g_end {
            return Err(bad("Metal attn_full_rows ld_gate smaller than gate end"));
        }
        let g_need = span_bytes(s.m, s.ld_gate, s.gate_off, g_width, 4)?;
        require_range(shared, "attn_full_rows gate", &g, g_need, RANGE_ALIGN)?;
        if overlaps(&call.out, &g) {
            return Err(bad("Metal attn_full_rows output must not overlap gate"));
        }
        (g, FLAG_GATE)
    } else {
        (call.q, 0)
    };

    let pairs =
        s.m.checked_mul(s.n_head)
            .ok_or_else(|| bad("Metal attn_full_rows grid overflows"))?;
    let to_u32 = |v: usize, label: &str| {
        u32::try_from(v).map_err(|_| bad(format!("Metal attn_full_rows {label} overflows u32")))
    };
    let params = AttnFullRowsParams {
        m: to_u32(s.m, "m")?,
        n_head: to_u32(s.n_head, "n_head")?,
        n_kv_head: to_u32(s.n_kv_head, "n_kv_head")?,
        head_dim: to_u32(s.head_dim, "head_dim")?,
        q_off: to_u32(s.q_off, "q_off")?,
        gate_off: to_u32(s.gate_off, "gate_off")?,
        gate_step: to_u32(s.gate_step, "gate_step")?,
        k_off: to_u32(s.k_off, "k_off")?,
        v_off: to_u32(s.v_off, "v_off")?,
        out_off: to_u32(s.out_off, "out_off")?,
        ld_q: to_u32(s.ld_q, "ld_q")?,
        ld_gate: to_u32(s.ld_gate, "ld_gate")?,
        ld_k: to_u32(s.ld_k, "ld_k")?,
        ld_v: to_u32(s.ld_v, "ld_v")?,
        ld_out: to_u32(s.ld_out, "ld_out")?,
        flags,
        scale: call.scale,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    Ok(FullRowsPlan {
        bindings: [
            call.q.binding(),
            gate_range.binding(),
            call.k.binding(),
            call.v.binding(),
            call.out.binding(),
        ],
        params,
        pairs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_bytes(xs: &[f32]) -> Vec<u8> {
        xs.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn read_f32s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn f32_to_f16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7f_ffff;
        if exp == 255 {
            return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7c00;
        }
        if e <= 0 {
            return sign;
        }
        sign | ((e as u16) << 10) | ((mant >> 13) as u16)
    }

    fn f16_to_f64(bits: u16) -> f64 {
        let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
        let exp = ((bits >> 10) & 0x1f) as i32;
        let mant = (bits & 0x03ff) as f64;
        if exp == 0 {
            sign * mant * 2f64.powi(-24)
        } else if exp == 31 {
            if mant == 0.0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        } else {
            sign * (1.0 + mant / 1024.0) * 2f64.powi(exp - 15)
        }
    }

    #[test]
    fn metal_attn_full_rows_matches_f64_reference_gated_gqa() {
        let ctx = match MetalContext::new() {
            Ok(c) => c,
            Err(_) => return,
        };
        let (m, n_head, n_kv_head, head_dim) = (17usize, 4usize, 2usize, 256usize);
        let q_w = n_head * head_dim;
        let kv_w = n_kv_head * head_dim;
        let ld_gate = 2 * q_w + 2 * kv_w;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..m * q_w)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let k_f16: Vec<u16> = (0..m * kv_w)
            .map(|i| f32_to_f16_bits((((i * 29) % 89) as f32 - 44.0) * 0.02))
            .collect();
        let v_f16: Vec<u16> = (0..m * kv_w)
            .map(|i| f32_to_f16_bits((((i * 53) % 97) as f32 - 48.0) * 0.02))
            .collect();
        let gate: Vec<f32> = (0..m * ld_gate)
            .map(|i| (((i * 19) % 67) as f32 - 33.0) * 0.05)
            .collect();

        let k_bytes: Vec<u8> = k_f16.iter().flat_map(|h| h.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v_f16.iter().flat_map(|h| h.to_le_bytes()).collect();

        let q_buf = ctx.upload(&f32_bytes(&q)).unwrap();
        let k_buf = ctx.upload(&k_bytes).unwrap();
        let v_buf = ctx.upload(&v_bytes).unwrap();
        let g_buf = ctx.upload(&f32_bytes(&gate)).unwrap();
        let o_buf = ctx.allocate(m * q_w * 4).unwrap();

        ctx.attn_full_rows(AttnFullRowsCall {
            shape: AttnFullRowsShape {
                m,
                n_head,
                n_kv_head,
                head_dim,
                q_off: 0,
                gate_off: head_dim,
                gate_step: 2 * head_dim,
                k_off: 0,
                v_off: 0,
                out_off: 0,
                ld_q: q_w,
                ld_gate,
                ld_k: kv_w,
                ld_v: kv_w,
                ld_out: q_w,
            },
            scale,
            q: q_buf.range(0, q_buf.bytes()).unwrap(),
            gate: Some(g_buf.range(0, g_buf.bytes()).unwrap()),
            k: k_buf.range(0, k_buf.bytes()).unwrap(),
            v: v_buf.range(0, v_buf.bytes()).unwrap(),
            out: o_buf.range(0, o_buf.bytes()).unwrap(),
        })
        .unwrap();

        let got = read_f32s(&o_buf.read(0, o_buf.bytes()).unwrap());
        let gqa = n_head / n_kv_head;
        let mut max_err = 0.0f64;
        for t in 0..m {
            for h in 0..n_head {
                let kvh = h / gqa;
                let mut scores = Vec::with_capacity(m);
                let mut m_val = f64::NEG_INFINITY;
                for s in 0..m {
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        let qv = q[(t * n_head + h) * head_dim + d] as f64;
                        let kv = f16_to_f64(k_f16[(s * n_kv_head + kvh) * head_dim + d]);
                        dot += qv * kv;
                    }
                    let sc = dot * (scale as f64);
                    m_val = m_val.max(sc);
                    scores.push(sc);
                }
                let sum: f64 = scores.iter().map(|sc| (sc - m_val).exp()).sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for s in 0..m {
                        let w = (scores[s] - m_val).exp() / sum;
                        acc += w * f16_to_f64(v_f16[(s * n_kv_head + kvh) * head_dim + d]);
                    }
                    let g = gate[t * ld_gate + head_dim + h * (2 * head_dim) + d] as f64;
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let expected = acc * sig;
                    let actual = got[(t * n_head + h) * head_dim + d] as f64;
                    max_err = max_err.max((actual - expected).abs());
                }
            }
        }
        assert!(max_err < 1e-5, "max_err={max_err}");
    }

    #[test]
    fn metal_attn_full_rows_ungated_and_validation_rejections() {
        let ctx = match MetalContext::new() {
            Ok(c) => c,
            Err(_) => return,
        };
        let (m, n_head, n_kv_head, head_dim) = (9usize, 2usize, 1usize, 64usize);
        let q_w = n_head * head_dim;
        let kv_w = n_kv_head * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..m * q_w)
            .map(|i| (((i * 41) % 83) as f32 - 41.0) * 0.025)
            .collect();
        let k_f16: Vec<u16> = (0..m * kv_w)
            .map(|i| f32_to_f16_bits((((i * 23) % 79) as f32 - 39.0) * 0.025))
            .collect();
        let v_f16: Vec<u16> = (0..m * kv_w)
            .map(|i| f32_to_f16_bits((((i * 31) % 71) as f32 - 35.0) * 0.025))
            .collect();

        let k_bytes: Vec<u8> = k_f16.iter().flat_map(|h| h.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v_f16.iter().flat_map(|h| h.to_le_bytes()).collect();

        let q_buf = ctx.upload(&f32_bytes(&q)).unwrap();
        let k_buf = ctx.upload(&k_bytes).unwrap();
        let v_buf = ctx.upload(&v_bytes).unwrap();
        let o_buf = ctx.allocate(m * q_w * 4).unwrap();

        let base_shape = AttnFullRowsShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            q_off: 0,
            gate_off: 0,
            gate_step: 0,
            k_off: 0,
            v_off: 0,
            out_off: 0,
            ld_q: q_w,
            ld_gate: 0,
            ld_k: kv_w,
            ld_v: kv_w,
            ld_out: q_w,
        };
        let run_call = |shape, sc, out_buf: &crate::kernels::metal::DeviceBuffer| {
            ctx.attn_full_rows(AttnFullRowsCall {
                shape,
                scale: sc,
                q: q_buf.range(0, q_buf.bytes()).unwrap(),
                gate: None,
                k: k_buf.range(0, k_buf.bytes()).unwrap(),
                v: v_buf.range(0, v_buf.bytes()).unwrap(),
                out: out_buf.range(0, out_buf.bytes()).unwrap(),
            })
        };

        // Invalid calls must return BadRequest without latching the backend terminal.
        assert!(matches!(
            run_call(AttnFullRowsShape { m: 0, ..base_shape }, scale, &o_buf),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            run_call(
                AttnFullRowsShape {
                    head_dim: 0,
                    ..base_shape
                },
                scale,
                &o_buf,
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            run_call(base_shape, f32::NAN, &o_buf),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            run_call(base_shape, scale, &q_buf),
            Err(EngError::BadRequest(_))
        ));

        // Valid ungated call must still succeed and match the FP64 reference.
        run_call(base_shape, scale, &o_buf).unwrap();
        let got = read_f32s(&o_buf.read(0, o_buf.bytes()).unwrap());
        let gqa = n_head / n_kv_head;
        let mut max_err = 0.0f64;
        for t in 0..m {
            for h in 0..n_head {
                let kvh = h / gqa;
                let mut scores = Vec::with_capacity(m);
                let mut m_val = f64::NEG_INFINITY;
                for s in 0..m {
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        let qv = q[(t * n_head + h) * head_dim + d] as f64;
                        let kv = f16_to_f64(k_f16[(s * n_kv_head + kvh) * head_dim + d]);
                        dot += qv * kv;
                    }
                    let sc = dot * (scale as f64);
                    m_val = m_val.max(sc);
                    scores.push(sc);
                }
                let sum: f64 = scores.iter().map(|sc| (sc - m_val).exp()).sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f64;
                    for s in 0..m {
                        let w = (scores[s] - m_val).exp() / sum;
                        acc += w * f16_to_f64(v_f16[(s * n_kv_head + kvh) * head_dim + d]);
                    }
                    let actual = got[(t * n_head + h) * head_dim + d] as f64;
                    max_err = max_err.max((actual - acc).abs());
                }
            }
        }
        assert!(max_err < 1e-5, "max_err={max_err}");
    }

    #[test]
    fn metal_attn_full_rows_edge_cases_and_overlap_rejections() {
        let ctx = match MetalContext::new() {
            Ok(c) => c,
            Err(_) => return,
        };
        let check_parity = |m: usize, n_head: usize, n_kv_head: usize, head_dim: usize| {
            let q_w = n_head * head_dim;
            let kv_w = n_kv_head * head_dim;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let q: Vec<f32> = (0..m * q_w)
                .map(|i| (((i * 29) % 73) as f32 - 36.0) * 0.03)
                .collect();
            let k_f16: Vec<u16> = (0..m * kv_w)
                .map(|i| f32_to_f16_bits((((i * 17) % 67) as f32 - 33.0) * 0.03))
                .collect();
            let v_f16: Vec<u16> = (0..m * kv_w)
                .map(|i| f32_to_f16_bits((((i * 43) % 61) as f32 - 30.0) * 0.03))
                .collect();
            let k_bytes: Vec<u8> = k_f16.iter().flat_map(|h| h.to_le_bytes()).collect();
            let v_bytes: Vec<u8> = v_f16.iter().flat_map(|h| h.to_le_bytes()).collect();
            let q_buf = ctx.upload(&f32_bytes(&q)).unwrap();
            let k_buf = ctx.upload(&k_bytes).unwrap();
            let v_buf = ctx.upload(&v_bytes).unwrap();
            let o_buf = ctx.allocate(m * q_w * 4).unwrap();
            ctx.attn_full_rows(AttnFullRowsCall {
                shape: AttnFullRowsShape {
                    m,
                    n_head,
                    n_kv_head,
                    head_dim,
                    q_off: 0,
                    gate_off: 0,
                    gate_step: 0,
                    k_off: 0,
                    v_off: 0,
                    out_off: 0,
                    ld_q: q_w,
                    ld_gate: 0,
                    ld_k: kv_w,
                    ld_v: kv_w,
                    ld_out: q_w,
                },
                scale,
                q: q_buf.range(0, q_buf.bytes()).unwrap(),
                gate: None,
                k: k_buf.range(0, k_buf.bytes()).unwrap(),
                v: v_buf.range(0, v_buf.bytes()).unwrap(),
                out: o_buf.range(0, o_buf.bytes()).unwrap(),
            })
            .unwrap();
            let got = read_f32s(&o_buf.read(0, o_buf.bytes()).unwrap());
            let gqa = n_head / n_kv_head;
            let mut max_err = 0.0f64;
            for t in 0..m {
                for h in 0..n_head {
                    let kvh = h / gqa;
                    let mut scores = Vec::with_capacity(m);
                    let mut m_val = f64::NEG_INFINITY;
                    for s in 0..m {
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += (q[(t * n_head + h) * head_dim + d] as f64)
                                * f16_to_f64(k_f16[(s * n_kv_head + kvh) * head_dim + d]);
                        }
                        let sc = dot * (scale as f64);
                        m_val = m_val.max(sc);
                        scores.push(sc);
                    }
                    let sum: f64 = scores.iter().map(|sc| (sc - m_val).exp()).sum();
                    for d in 0..head_dim {
                        let mut acc = 0.0f64;
                        for s in 0..m {
                            acc += ((scores[s] - m_val).exp() / sum)
                                * f16_to_f64(v_f16[(s * n_kv_head + kvh) * head_dim + d]);
                        }
                        max_err =
                            max_err.max((got[(t * n_head + h) * head_dim + d] as f64 - acc).abs());
                    }
                }
            }
            assert!(
                max_err < 1e-5,
                "m={m} head_dim={head_dim} max_err={max_err}"
            );
        };
        check_parity(3, 2, 1, 17);
        check_parity(1, 2, 1, 64);

        let (m, n_head, n_kv_head, head_dim) = (2usize, 4usize, 2usize, 16usize);
        let q_w = n_head * head_dim;
        let kv_w = n_kv_head * head_dim;
        let g_w = q_w;
        let q_buf = ctx.allocate(m * q_w * 4).unwrap();
        let k_buf = ctx.allocate(m * kv_w * 2).unwrap();
        let v_buf = ctx.allocate(m * kv_w * 2).unwrap();
        let g_buf = ctx.allocate(m * g_w * 4).unwrap();
        let o_buf = ctx.allocate(m * q_w * 4).unwrap();
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let valid = AttnFullRowsShape {
            m,
            n_head,
            n_kv_head,
            head_dim,
            q_off: 0,
            gate_off: 0,
            gate_step: head_dim,
            k_off: 0,
            v_off: 0,
            out_off: 0,
            ld_q: q_w,
            ld_gate: g_w,
            ld_k: kv_w,
            ld_v: kv_w,
            ld_out: q_w,
        };
        let reject = |shape,
                      gate: Option<DeviceRange<'_>>,
                      k: DeviceRange<'_>,
                      v: DeviceRange<'_>,
                      out: DeviceRange<'_>| {
            assert!(matches!(
                ctx.attn_full_rows(AttnFullRowsCall {
                    shape,
                    scale,
                    q: q_buf.range(0, q_buf.bytes()).unwrap(),
                    gate,
                    k,
                    v,
                    out,
                }),
                Err(EngError::BadRequest(_))
            ));
            crate::kernels::metal::ensure_usable(&crate::kernels::metal::TERMINAL).unwrap();
        };
        let kr = k_buf.range(0, k_buf.bytes()).unwrap();
        let vr = v_buf.range(0, v_buf.bytes()).unwrap();
        let gr = g_buf.range(0, g_buf.bytes()).unwrap();
        let or = o_buf.range(0, o_buf.bytes()).unwrap();
        reject(AttnFullRowsShape { n_head: 3, ..valid }, None, kr, vr, or);
        reject(
            AttnFullRowsShape {
                head_dim: 257,
                ..valid
            },
            None,
            kr,
            vr,
            or,
        );
        reject(
            AttnFullRowsShape {
                gate_step: head_dim - 1,
                ..valid
            },
            Some(gr),
            kr,
            vr,
            or,
        );
        reject(
            AttnFullRowsShape {
                ld_gate: g_w - 1,
                ..valid
            },
            Some(gr),
            kr,
            vr,
            or,
        );
        let qr = q_buf.range(0, q_buf.bytes()).unwrap();
        reject(valid, Some(gr), kr, vr, gr);
        reject(valid, None, kr, vr, kr);
        reject(valid, None, kr, vr, vr);
        reject(valid, None, kr, vr, qr);
    }
}
