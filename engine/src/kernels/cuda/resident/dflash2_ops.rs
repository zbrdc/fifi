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
