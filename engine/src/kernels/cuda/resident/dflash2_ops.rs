//! Safe launch wrappers for GPU-resident DFlash2 block operations.

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::dflash2_ops::{
    Dflash2AddInplaceRaw, Dflash2AttendRaw, Dflash2ConvRaw, Dflash2KvAppendRaw, Dflash2RmsNormRaw,
    Dflash2RopeRaw, Dflash2SliceColsRaw, Dflash2SwigluRaw, add_inplace_launch, attend_launch,
    conv_launch, kv_append_launch, rmsnorm_launch, rope_launch, slice_cols_launch, swiglu_launch,
};

const F32: usize = size_of::<f32>();

pub(crate) struct Dflash2RmsNormCall<'b> {
    pub(crate) x: DeviceRange<'b>,
    pub(crate) w: DeviceRange<'b>,
    pub(crate) y: DeviceRange<'b>,
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) group_len: usize,
    pub(crate) eps: f32,
}

pub(crate) struct Dflash2RopeCall<'b> {
    pub(crate) x: DeviceRange<'b>,
    pub(crate) rows: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) pos_start: usize,
    pub(crate) theta: f32,
}

pub(crate) struct Dflash2ConvCall<'b> {
    pub(crate) x: DeviceRange<'b>,
    pub(crate) d: DeviceRange<'b>,
    pub(crate) base: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) rows: usize,
    pub(crate) hidden: usize,
    pub(crate) ck: usize,
    pub(crate) group_size: usize,
    pub(crate) side: usize,
    pub(crate) accumulate: bool,
}

pub(crate) struct Dflash2KvAppendCall<'b> {
    pub(crate) src: DeviceRange<'b>,
    pub(crate) ring: DeviceRange<'b>,
    pub(crate) n_new: usize,
    pub(crate) kv_width: usize,
    pub(crate) cap: usize,
    pub(crate) write_pos: usize,
}

pub(crate) struct Dflash2AttendCall<'b> {
    pub(crate) q: DeviceRange<'b>,
    pub(crate) ctx_k: DeviceRange<'b>,
    pub(crate) ctx_v: DeviceRange<'b>,
    pub(crate) draft_k: DeviceRange<'b>,
    pub(crate) draft_v: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) m: usize,
    pub(crate) ctx_len: usize,
    pub(crate) ring_start: usize,
    pub(crate) cap: usize,
    pub(crate) heads_q: usize,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) causal: bool,
    pub(crate) sliding: bool,
    pub(crate) sliding_window: usize,
}

pub(crate) struct Dflash2SwigluCall<'b> {
    pub(crate) gate: DeviceRange<'b>,
    pub(crate) up: DeviceRange<'b>,
    pub(crate) n: usize,
}

pub(crate) struct Dflash2SliceColsCall<'b> {
    pub(crate) src: DeviceRange<'b>,
    pub(crate) dst: DeviceRange<'b>,
    pub(crate) rows: usize,
    pub(crate) full_cols: usize,
    pub(crate) col_start: usize,
    pub(crate) chunk_cols: usize,
}

pub(crate) struct Dflash2AddInplaceCall<'b> {
    pub(crate) dst: DeviceRange<'b>,
    pub(crate) src: DeviceRange<'b>,
    pub(crate) n: usize,
}

fn bad(msg: &'static str) -> EngError {
    EngError::BadRequest(msg.to_owned())
}

impl CudaContext {
    pub(crate) fn dflash2_rmsnorm(
        &self,
        stream: &DeviceStream,
        call: Dflash2RmsNormCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.rows == 0
            || call.width == 0
            || call.group_len == 0
            || !call.width.is_multiple_of(call.group_len)
            || !call.eps.is_finite()
            || call.eps <= 0.0
        {
            return Err(bad("dflash2_rmsnorm invalid shape"));
        }
        let xy_bytes = call
            .rows
            .checked_mul(call.width)
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_rmsnorm size overflow"))?;
        let w_bytes = call
            .group_len
            .checked_mul(F32)
            .ok_or_else(|| bad("dflash2_rmsnorm weight overflow"))?;
        require_fit("dflash2_rmsnorm x", &call.x, xy_bytes, F32)?;
        require_fit("dflash2_rmsnorm w", &call.w, w_bytes, F32)?;
        require_fit("dflash2_rmsnorm y", &call.y, xy_bytes, F32)?;
        let y_claim = Claim::of("dflash2_rmsnorm y", &call.y, xy_bytes);
        require_apart(&y_claim, &Claim::of("dflash2_rmsnorm w", &call.w, w_bytes))?;
        let same_slice =
            std::ptr::eq(call.x.buffer(), call.y.buffer()) && call.x.offset() == call.y.offset();
        if !same_slice {
            require_apart(&y_claim, &Claim::of("dflash2_rmsnorm x", &call.x, xy_bytes))?;
        }
        let raw = Dflash2RmsNormRaw {
            x: self.raw_range(&call.x)?,
            w: self.raw_range(&call.w)?,
            y: self.raw_range(&call.y)?,
            rows: call.rows,
            width: call.width,
            group_len: call.group_len,
            eps: call.eps,
        };
        self.launch_on(stream, |s| rmsnorm_launch(s, &raw))
    }

    pub(crate) fn dflash2_rope(
        &self,
        stream: &DeviceStream,
        call: Dflash2RopeCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.rows == 0
            || call.n_heads == 0
            || call.head_dim == 0
            || !call.head_dim.is_multiple_of(2)
            || !call.theta.is_finite()
            || call.theta <= 0.0
        {
            return Err(bad("dflash2_rope invalid shape"));
        }
        let bytes = call
            .rows
            .checked_mul(call.n_heads)
            .and_then(|n| n.checked_mul(call.head_dim))
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_rope size overflow"))?;
        require_fit("dflash2_rope x", &call.x, bytes, F32)?;
        let raw = Dflash2RopeRaw {
            x: self.raw_range(&call.x)?,
            rows: call.rows,
            n_heads: call.n_heads,
            head_dim: call.head_dim,
            pos_start: call.pos_start,
            theta: call.theta,
        };
        self.launch_on(stream, |s| rope_launch(s, &raw))
    }

    pub(crate) fn dflash2_conv(
        &self,
        stream: &DeviceStream,
        call: Dflash2ConvCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.rows == 0
            || call.hidden == 0
            || call.ck == 0
            || call.group_size == 0
            || !call.hidden.is_multiple_of(call.group_size)
            || call.side > 1
        {
            return Err(bad("dflash2_conv invalid shape"));
        }
        let groups = call.hidden / call.group_size;
        let x_bytes = call
            .rows
            .checked_mul(call.hidden)
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_conv x overflow"))?;
        let d_bytes = call
            .rows
            .checked_mul(2)
            .and_then(|n| n.checked_mul(call.ck))
            .and_then(|n| n.checked_mul(groups))
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_conv d overflow"))?;
        let base_bytes = 2usize
            .checked_mul(call.ck)
            .and_then(|n| n.checked_mul(call.hidden))
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_conv base overflow"))?;
        require_fit("dflash2_conv x", &call.x, x_bytes, F32)?;
        require_fit("dflash2_conv d", &call.d, d_bytes, F32)?;
        require_fit("dflash2_conv base", &call.base, base_bytes, F32)?;
        require_fit("dflash2_conv out", &call.out, x_bytes, F32)?;
        let out_claim = Claim::of("dflash2_conv out", &call.out, x_bytes);
        require_apart(&out_claim, &Claim::of("dflash2_conv x", &call.x, x_bytes))?;
        require_apart(&out_claim, &Claim::of("dflash2_conv d", &call.d, d_bytes))?;
        require_apart(
            &out_claim,
            &Claim::of("dflash2_conv base", &call.base, base_bytes),
        )?;
        let raw = Dflash2ConvRaw {
            x: self.raw_range(&call.x)?,
            d: self.raw_range(&call.d)?,
            base: self.raw_range(&call.base)?,
            out: self.raw_range(&call.out)?,
            rows: call.rows,
            hidden: call.hidden,
            ck: call.ck,
            group_size: call.group_size,
            side: call.side,
            accumulate: call.accumulate,
        };
        self.launch_on(stream, |s| conv_launch(s, &raw))
    }

    pub(crate) fn dflash2_kv_append(
        &self,
        stream: &DeviceStream,
        call: Dflash2KvAppendCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.n_new == 0
            || call.kv_width == 0
            || call.cap == 0
            || call.n_new > call.cap
            || call.write_pos >= call.cap
        {
            return Err(bad("dflash2_kv_append invalid shape"));
        }
        let src_bytes = call
            .n_new
            .checked_mul(call.kv_width)
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_kv_append src overflow"))?;
        let ring_bytes = call
            .cap
            .checked_mul(call.kv_width)
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_kv_append ring overflow"))?;
        require_fit("dflash2_kv_append src", &call.src, src_bytes, F32)?;
        require_fit("dflash2_kv_append ring", &call.ring, ring_bytes, F32)?;
        require_apart(
            &Claim::of("dflash2_kv_append ring", &call.ring, ring_bytes),
            &Claim::of("dflash2_kv_append src", &call.src, src_bytes),
        )?;
        let raw = Dflash2KvAppendRaw {
            src: self.raw_range(&call.src)?,
            ring: self.raw_range(&call.ring)?,
            n_new: call.n_new,
            kv_width: call.kv_width,
            cap: call.cap,
            write_pos: call.write_pos,
        };
        self.launch_on(stream, |s| kv_append_launch(s, &raw))
    }

    pub(crate) fn dflash2_attend(
        &self,
        stream: &DeviceStream,
        call: Dflash2AttendCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.m == 0
            || call.cap == 0
            || call.ctx_len > call.cap
            || call.ring_start >= call.cap
            || call.heads_q == 0
            || call.heads_kv == 0
            || !call.heads_q.is_multiple_of(call.heads_kv)
            || call.head_dim == 0
            || call.head_dim > 512
            || (call.sliding && call.sliding_window == 0)
        {
            return Err(bad("dflash2_attend invalid shape"));
        }
        let q_bytes = call
            .m
            .checked_mul(call.heads_q)
            .and_then(|n| n.checked_mul(call.head_dim))
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_attend q overflow"))?;
        let ctx_bytes = call
            .cap
            .checked_mul(call.heads_kv)
            .and_then(|n| n.checked_mul(call.head_dim))
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_attend ctx overflow"))?;
        let dkv_bytes = call
            .m
            .checked_mul(call.heads_kv)
            .and_then(|n| n.checked_mul(call.head_dim))
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_attend draft kv overflow"))?;
        require_fit("dflash2_attend q", &call.q, q_bytes, F32)?;
        require_fit("dflash2_attend ctx_k", &call.ctx_k, ctx_bytes, F32)?;
        require_fit("dflash2_attend ctx_v", &call.ctx_v, ctx_bytes, F32)?;
        require_fit("dflash2_attend draft_k", &call.draft_k, dkv_bytes, F32)?;
        require_fit("dflash2_attend draft_v", &call.draft_v, dkv_bytes, F32)?;
        require_fit("dflash2_attend out", &call.out, q_bytes, F32)?;
        let out_claim = Claim::of("dflash2_attend out", &call.out, q_bytes);
        require_apart(&out_claim, &Claim::of("dflash2_attend q", &call.q, q_bytes))?;
        require_apart(
            &out_claim,
            &Claim::of("dflash2_attend ctx_k", &call.ctx_k, ctx_bytes),
        )?;
        require_apart(
            &out_claim,
            &Claim::of("dflash2_attend ctx_v", &call.ctx_v, ctx_bytes),
        )?;
        require_apart(
            &out_claim,
            &Claim::of("dflash2_attend draft_k", &call.draft_k, dkv_bytes),
        )?;
        require_apart(
            &out_claim,
            &Claim::of("dflash2_attend draft_v", &call.draft_v, dkv_bytes),
        )?;
        let raw = Dflash2AttendRaw {
            q: self.raw_range(&call.q)?,
            ctx_k: self.raw_range(&call.ctx_k)?,
            ctx_v: self.raw_range(&call.ctx_v)?,
            draft_k: self.raw_range(&call.draft_k)?,
            draft_v: self.raw_range(&call.draft_v)?,
            out: self.raw_range(&call.out)?,
            m: call.m,
            ctx_len: call.ctx_len,
            ring_start: call.ring_start,
            cap: call.cap,
            heads_q: call.heads_q,
            heads_kv: call.heads_kv,
            head_dim: call.head_dim,
            causal: call.causal,
            sliding: call.sliding,
            sliding_window: call.sliding_window,
        };
        self.launch_on(stream, |s| attend_launch(s, &raw))
    }

    pub(crate) fn dflash2_swiglu(
        &self,
        stream: &DeviceStream,
        call: Dflash2SwigluCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.n == 0 {
            return Err(bad("dflash2_swiglu invalid n"));
        }
        let bytes = call
            .n
            .checked_mul(F32)
            .ok_or_else(|| bad("dflash2_swiglu overflow"))?;
        require_fit("dflash2_swiglu gate", &call.gate, bytes, F32)?;
        require_fit("dflash2_swiglu up", &call.up, bytes, F32)?;
        require_apart(
            &Claim::of("dflash2_swiglu gate", &call.gate, bytes),
            &Claim::of("dflash2_swiglu up", &call.up, bytes),
        )?;
        let raw = Dflash2SwigluRaw {
            gate: self.raw_range(&call.gate)?,
            up: self.raw_range(&call.up)?,
            n: call.n,
        };
        self.launch_on(stream, |s| swiglu_launch(s, &raw))
    }

    pub(crate) fn dflash2_slice_cols(
        &self,
        stream: &DeviceStream,
        call: Dflash2SliceColsCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.rows == 0
            || call.full_cols == 0
            || call.chunk_cols == 0
            || call
                .col_start
                .checked_add(call.chunk_cols)
                .is_none_or(|e| e > call.full_cols)
        {
            return Err(bad("dflash2_slice_cols invalid shape"));
        }
        let src_bytes = call
            .rows
            .checked_mul(call.full_cols)
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_slice_cols src overflow"))?;
        let dst_bytes = call
            .rows
            .checked_mul(call.chunk_cols)
            .and_then(|n| n.checked_mul(F32))
            .ok_or_else(|| bad("dflash2_slice_cols dst overflow"))?;
        require_fit("dflash2_slice_cols src", &call.src, src_bytes, F32)?;
        require_fit("dflash2_slice_cols dst", &call.dst, dst_bytes, F32)?;
        require_apart(
            &Claim::of("dflash2_slice_cols dst", &call.dst, dst_bytes),
            &Claim::of("dflash2_slice_cols src", &call.src, src_bytes),
        )?;
        let raw = Dflash2SliceColsRaw {
            src: self.raw_range(&call.src)?,
            dst: self.raw_range(&call.dst)?,
            rows: call.rows,
            full_cols: call.full_cols,
            col_start: call.col_start,
            chunk_cols: call.chunk_cols,
        };
        self.launch_on(stream, |s| slice_cols_launch(s, &raw))
    }

    pub(crate) fn dflash2_add_inplace(
        &self,
        stream: &DeviceStream,
        call: Dflash2AddInplaceCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.n == 0 {
            return Err(bad("dflash2_add_inplace invalid n"));
        }
        let bytes = call
            .n
            .checked_mul(F32)
            .ok_or_else(|| bad("dflash2_add_inplace overflow"))?;
        require_fit("dflash2_add_inplace dst", &call.dst, bytes, F32)?;
        require_fit("dflash2_add_inplace src", &call.src, bytes, F32)?;
        require_apart(
            &Claim::of("dflash2_add_inplace dst", &call.dst, bytes),
            &Claim::of("dflash2_add_inplace src", &call.src, bytes),
        )?;
        let raw = Dflash2AddInplaceRaw {
            dst: self.raw_range(&call.dst)?,
            src: self.raw_range(&call.src)?,
            n: call.n,
        };
        self.launch_on(stream, |s| add_inplace_launch(s, &raw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::CapturePlan;

    struct AttendCase {
        label: &'static str,
        m: usize,
        ctx_len: usize,
        ring_start: usize,
        cap: usize,
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        causal: bool,
        sliding: bool,
        sliding_window: usize,
    }

    fn cpu_attend_ref(
        case: &AttendCase,
        q: &[f32],
        ctx_k: &[f32],
        ctx_v: &[f32],
        draft_k: &[f32],
        draft_v: &[f32],
    ) -> Vec<f32> {
        let gqa = case.heads_q / case.heads_kv;
        let q_width = case.heads_q * case.head_dim;
        let kv_width = case.heads_kv * case.head_dim;
        let inv_sqrt_d = 1.0f64 / (case.head_dim as f64).sqrt();
        let total_kv = case.ctx_len + case.m;
        let mut out = vec![0.0f32; case.m * q_width];
        for i in 0..case.m {
            let q_pos = case.ctx_len + i;
            for h in 0..case.heads_q {
                let kv_h = h / gqa;
                let q_row =
                    &q[i * q_width + h * case.head_dim..i * q_width + (h + 1) * case.head_dim];
                let mut scores = Vec::new();
                let mut max_s = f64::NEG_INFINITY;
                for j in 0..total_kv {
                    let dist = j.abs_diff(q_pos);
                    if (case.causal && j > q_pos) || (case.sliding && dist >= case.sliding_window) {
                        continue;
                    }
                    let k_row = if j < case.ctx_len {
                        let slot = (case.ring_start + j) % case.cap;
                        let off = slot * kv_width + kv_h * case.head_dim;
                        &ctx_k[off..off + case.head_dim]
                    } else {
                        let off = (j - case.ctx_len) * kv_width + kv_h * case.head_dim;
                        &draft_k[off..off + case.head_dim]
                    };
                    let mut dot = 0.0f64;
                    for d in 0..case.head_dim {
                        dot += f64::from(q_row[d]) * f64::from(k_row[d]);
                    }
                    let s = dot * inv_sqrt_d;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push((j, s));
                }
                let mut denom = 0.0f64;
                let mut acc = vec![0.0f64; case.head_dim];
                for &(j, s) in &scores {
                    let w = (s - max_s).exp();
                    denom += w;
                    let v_row = if j < case.ctx_len {
                        let slot = (case.ring_start + j) % case.cap;
                        let off = slot * kv_width + kv_h * case.head_dim;
                        &ctx_v[off..off + case.head_dim]
                    } else {
                        let off = (j - case.ctx_len) * kv_width + kv_h * case.head_dim;
                        &draft_v[off..off + case.head_dim]
                    };
                    for d in 0..case.head_dim {
                        acc[d] += w * f64::from(v_row[d]);
                    }
                }
                let o_row = &mut out
                    [i * q_width + h * case.head_dim..i * q_width + (h + 1) * case.head_dim];
                if denom > 0.0 {
                    for d in 0..case.head_dim {
                        o_row[d] = (acc[d] / denom) as f32;
                    }
                }
            }
        }
        out
    }

    fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * F32);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
        b.as_chunks::<F32>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    fn synth_vec(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                ((i as f32 * 0.037 + seed).sin() * 0.6) + ((i as f32 * 0.011 - seed).cos() * 0.3)
            })
            .collect()
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn dflash2_attend_matches_cpu_across_shapes_and_ring_wrap() {
        let cuda = CudaContext::new().expect("cuda context");
        let stream = cuda.stream().expect("stream");
        let cases = [
            AttendCase {
                label: "vec4_256_empty_ctx",
                m: 8,
                ctx_len: 0,
                ring_start: 0,
                cap: 16,
                heads_q: 4,
                heads_kv: 2,
                head_dim: 256,
                causal: false,
                sliding: true,
                sliding_window: 16,
            },
            AttendCase {
                label: "vec4_256_tiny_ctx1",
                m: 4,
                ctx_len: 1,
                ring_start: 5,
                cap: 16,
                heads_q: 4,
                heads_kv: 2,
                head_dim: 256,
                causal: false,
                sliding: true,
                sliding_window: 16,
            },
            AttendCase {
                label: "vec4_256_tiny_ctx3",
                m: 4,
                ctx_len: 3,
                ring_start: 14,
                cap: 16,
                heads_q: 4,
                heads_kv: 2,
                head_dim: 256,
                causal: true,
                sliding: true,
                sliding_window: 16,
            },
            AttendCase {
                label: "vec4_256_odd_ctx13",
                m: 8,
                ctx_len: 13,
                ring_start: 0,
                cap: 32,
                heads_q: 8,
                heads_kv: 2,
                head_dim: 256,
                causal: false,
                sliding: true,
                sliding_window: 2048,
            },
            AttendCase {
                label: "vec4_256_causal_wrap",
                m: 8,
                ctx_len: 199,
                ring_start: 200,
                cap: 256,
                heads_q: 8,
                heads_kv: 2,
                head_dim: 256,
                causal: true,
                sliding: true,
                sliding_window: 64,
            },
            AttendCase {
                label: "vec4_256_full_sliding_wrap",
                m: 8,
                ctx_len: 2047,
                ring_start: 1337,
                cap: 2048,
                heads_q: 16,
                heads_kv: 4,
                head_dim: 256,
                causal: false,
                sliding: true,
                sliding_window: 2048,
            },
            AttendCase {
                label: "vec4_256_full_noslide_wrap",
                m: 8,
                ctx_len: 2047,
                ring_start: 1337,
                cap: 2048,
                heads_q: 16,
                heads_kv: 4,
                head_dim: 256,
                causal: false,
                sliding: false,
                sliding_window: 2048,
            },
            AttendCase {
                label: "vec4_128_odd_wrap",
                m: 8,
                ctx_len: 513,
                ring_start: 900,
                cap: 1024,
                heads_q: 16,
                heads_kv: 4,
                head_dim: 128,
                causal: false,
                sliding: true,
                sliding_window: 512,
            },
            AttendCase {
                label: "vec4_512_odd_wrap",
                m: 4,
                ctx_len: 71,
                ring_start: 60,
                cap: 128,
                heads_q: 4,
                heads_kv: 2,
                head_dim: 512,
                causal: false,
                sliding: true,
                sliding_window: 64,
            },
            AttendCase {
                label: "scalar_48_odd_wrap",
                m: 6,
                ctx_len: 37,
                ring_start: 50,
                cap: 64,
                heads_q: 8,
                heads_kv: 2,
                head_dim: 48,
                causal: false,
                sliding: true,
                sliding_window: 32,
            },
            AttendCase {
                label: "scalar_48_causal_tight",
                m: 6,
                ctx_len: 17,
                ring_start: 10,
                cap: 32,
                heads_q: 4,
                heads_kv: 2,
                head_dim: 48,
                causal: true,
                sliding: true,
                sliding_window: 5,
            },
        ];

        for case in &cases {
            let q = synth_vec(case.m * case.heads_q * case.head_dim, 0.3);
            let ctx_k = synth_vec(case.cap * case.heads_kv * case.head_dim, 1.1);
            let ctx_v = synth_vec(case.cap * case.heads_kv * case.head_dim, 2.3);
            let dk = synth_vec(case.m * case.heads_kv * case.head_dim, 3.7);
            let dv = synth_vec(case.m * case.heads_kv * case.head_dim, 4.9);

            let ref_out = cpu_attend_ref(case, &q, &ctx_k, &ctx_v, &dk, &dv);

            let d_q = cuda.allocate(q.len() * F32).unwrap();
            let d_ck = cuda.allocate(ctx_k.len() * F32).unwrap();
            let d_cv = cuda.allocate(ctx_v.len() * F32).unwrap();
            let d_dk = cuda.allocate(dk.len() * F32).unwrap();
            let d_dv = cuda.allocate(dv.len() * F32).unwrap();
            let d_out = cuda.allocate(q.len() * F32).unwrap();
            d_q.write_at_enqueue(&stream, 0, &f32_to_bytes(&q)).unwrap();
            d_ck.write_at_enqueue(&stream, 0, &f32_to_bytes(&ctx_k))
                .unwrap();
            d_cv.write_at_enqueue(&stream, 0, &f32_to_bytes(&ctx_v))
                .unwrap();
            d_dk.write_at_enqueue(&stream, 0, &f32_to_bytes(&dk))
                .unwrap();
            d_dv.write_at_enqueue(&stream, 0, &f32_to_bytes(&dv))
                .unwrap();

            let launch = || {
                cuda.dflash2_attend(
                    &stream,
                    Dflash2AttendCall {
                        q: d_q.range(0, q.len() * F32)?,
                        ctx_k: d_ck.range(0, ctx_k.len() * F32)?,
                        ctx_v: d_cv.range(0, ctx_v.len() * F32)?,
                        draft_k: d_dk.range(0, dk.len() * F32)?,
                        draft_v: d_dv.range(0, dv.len() * F32)?,
                        out: d_out.range(0, q.len() * F32)?,
                        m: case.m,
                        ctx_len: case.ctx_len,
                        ring_start: case.ring_start,
                        cap: case.cap,
                        heads_q: case.heads_q,
                        heads_kv: case.heads_kv,
                        head_dim: case.head_dim,
                        causal: case.causal,
                        sliding: case.sliding,
                        sliding_window: case.sliding_window,
                    },
                )
            };
            launch().unwrap();
            let mut raw = vec![0u8; q.len() * F32];
            d_out.read_at(&stream, 0, &mut raw).unwrap();
            let got = bytes_to_f32(&raw);
            let mut max_err = 0.0f32;
            for (&a, &b) in ref_out.iter().zip(got.iter()) {
                assert!(b.is_finite(), "{}: non-finite output {b}", case.label);
                max_err = max_err.max((a - b).abs());
            }
            assert!(
                max_err < 1e-4,
                "{}: max_abs_err {max_err} exceeded 1e-4",
                case.label
            );

            // Verify CUDA Graph capture + replay matches eager output bit-for-bit across every
            // dispatch specialization (`vec4<1>`, `vec4<2>`, `vec4<4>`, and scalar fallback).
            let (graph, ()) = cuda
                .capture(
                    &stream,
                    CapturePlan {
                        pins: &[],
                        holds: Vec::new(),
                    },
                    launch,
                )
                .expect("capture dflash2_attend");
            d_out
                .write_at(&stream, 0, &vec![0xFFu8; q.len() * F32])
                .unwrap();
            graph.launch(&stream).expect("replay dflash2_attend");
            let mut raw_replay = vec![0u8; q.len() * F32];
            d_out.read_at(&stream, 0, &mut raw_replay).unwrap();
            assert_eq!(
                raw, raw_replay,
                "{}: CUDA Graph replay bytes diverged from eager launch",
                case.label
            );
            eprintln!(
                "dflash2_attend parity {:28}: max_abs_err={max_err:.3e} graph_replay=exact",
                case.label
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn dflash2_attend_sensenova_2048_bench() {
        let cuda = CudaContext::new().expect("cuda context");
        let stream = cuda.stream().expect("stream");
        let (m, ctx_len, ring_start, cap, hq, hkv, hd, sw) =
            (8, 2047, 1337, 2048, 16, 4, 256, 2048);
        let q = synth_vec(m * hq * hd, 0.3);
        let ctx_k = synth_vec(cap * hkv * hd, 1.1);
        let ctx_v = synth_vec(cap * hkv * hd, 2.3);
        let dk = synth_vec(m * hkv * hd, 3.7);
        let dv = synth_vec(m * hkv * hd, 4.9);

        let d_q = cuda.allocate(q.len() * F32).unwrap();
        let d_ck = cuda.allocate(ctx_k.len() * F32).unwrap();
        let d_cv = cuda.allocate(ctx_v.len() * F32).unwrap();
        let d_dk = cuda.allocate(dk.len() * F32).unwrap();
        let d_dv = cuda.allocate(dv.len() * F32).unwrap();
        let d_out = cuda.allocate(q.len() * F32).unwrap();
        d_q.write_at_enqueue(&stream, 0, &f32_to_bytes(&q)).unwrap();
        d_ck.write_at_enqueue(&stream, 0, &f32_to_bytes(&ctx_k))
            .unwrap();
        d_cv.write_at_enqueue(&stream, 0, &f32_to_bytes(&ctx_v))
            .unwrap();
        d_dk.write_at_enqueue(&stream, 0, &f32_to_bytes(&dk))
            .unwrap();
        d_dv.write_at_enqueue(&stream, 0, &f32_to_bytes(&dv))
            .unwrap();
        stream.synchronize().unwrap();

        let launch_five = |sliding_pattern: &[bool; 5]| {
            for &sliding in sliding_pattern {
                cuda.dflash2_attend(
                    &stream,
                    Dflash2AttendCall {
                        q: d_q.range(0, q.len() * F32).unwrap(),
                        ctx_k: d_ck.range(0, ctx_k.len() * F32).unwrap(),
                        ctx_v: d_cv.range(0, ctx_v.len() * F32).unwrap(),
                        draft_k: d_dk.range(0, dk.len() * F32).unwrap(),
                        draft_v: d_dv.range(0, dv.len() * F32).unwrap(),
                        out: d_out.range(0, q.len() * F32).unwrap(),
                        m,
                        ctx_len,
                        ring_start,
                        cap,
                        heads_q: hq,
                        heads_kv: hkv,
                        head_dim: hd,
                        causal: false,
                        sliding,
                        sliding_window: sw,
                    },
                )
                .unwrap();
            }
        };
        let pattern = [true, true, true, true, false];
        for _ in 0..15 {
            launch_five(&pattern);
        }
        stream.synchronize().unwrap();
        let iters = 100usize;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            launch_five(&pattern);
            stream.synchronize().unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let p50 = samples[iters / 2];
        let p95 = samples[(iters * 95) / 100];
        let p99 = samples[(iters * 99) / 100];
        let mean = samples.iter().sum::<f64>() / iters as f64;
        let per_layer_p50 = p50 / 5.0;
        let unique_kv_bytes = (ctx_len * hkv * hd * F32 * 2) as f64;
        let unique_gb_s = (unique_kv_bytes / (per_layer_p50 / 1000.0)) / 1e9;
        let logical_read_bytes = (m * hq * ctx_len * hd * F32 * 2) as f64;
        let logical_gb_s = (logical_read_bytes / (per_layer_p50 / 1000.0)) / 1e9;
        eprintln!(
            "dflash2_attend_sensenova_2048_bench (5 layers): mean={mean:.3}ms p50={p50:.3}ms p95={p95:.3}ms p99={p99:.3}ms | per_layer_p50={per_layer_p50:.3}ms | unique_kv_bw={unique_gb_s:.1} GB/s logical_bw={logical_gb_s:.1} GB/s"
        );
    }
}
