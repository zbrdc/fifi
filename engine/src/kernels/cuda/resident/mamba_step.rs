//! Safe resident wrappers for the shared Mamba-2 decode-step kernels in `native/mamba_step.cu`:
//! causal depthwise conv1d step, selective SSM update, SiLU-gated grouped RMSNorm, and residual add.
//!
//! Available to every Mamba-2 architecture (`nemotron35`, `nemotron_h_moe`, and future hybrid SSM
//! families) through [`CudaContext`]. Every call is launch-only on the caller's [`DeviceStream`].

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "shared Mamba-2 device wrapper staged for Walk/LoopStep mixer wiring"
    )
)]

use crate::EngError;
use crate::kernels::cuda::context::{Claim, require_apart, require_fit};
use crate::kernels::cuda::native::resident::mamba_step::{
    MambaConv1dRaw, MambaGatedNormRaw, MambaResidualRaw, MambaSsmRaw, mamba_conv1d_step_launch,
    mamba_gated_norm_launch, mamba_residual_launch, mamba_ssm_step_launch,
};
use crate::kernels::cuda::{CudaContext, DeviceRange, DeviceStream};

const FLOAT: usize = size_of::<f32>();

pub(crate) struct MambaConv1dCall<'b> {
    pub(crate) conv_state: DeviceRange<'b>,
    pub(crate) xbc: DeviceRange<'b>,
    pub(crate) weight: DeviceRange<'b>,
    pub(crate) bias: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) nonfinite: DeviceRange<'b>,
    pub(crate) conv_dim: usize,
    pub(crate) conv_kernel: usize,
}

pub(crate) struct MambaSsmCall<'b> {
    pub(crate) ssm_state: DeviceRange<'b>,
    pub(crate) x: DeviceRange<'b>,
    pub(crate) b: DeviceRange<'b>,
    pub(crate) c: DeviceRange<'b>,
    pub(crate) dt: DeviceRange<'b>,
    pub(crate) dt_bias: DeviceRange<'b>,
    pub(crate) a_log: DeviceRange<'b>,
    pub(crate) d: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) nonfinite: DeviceRange<'b>,
    pub(crate) num_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) state_size: usize,
    pub(crate) n_groups: usize,
    pub(crate) time_step_min: f32,
}

pub(crate) struct MambaGatedNormCall<'b> {
    pub(crate) scan: DeviceRange<'b>,
    pub(crate) gate: DeviceRange<'b>,
    pub(crate) weight: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) nonfinite: DeviceRange<'b>,
    pub(crate) total: usize,
    pub(crate) group_size: usize,
    pub(crate) eps: f32,
}

pub(crate) struct MambaResidualCall<'b> {
    pub(crate) y: DeviceRange<'b>,
    pub(crate) residual: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
    pub(crate) nonfinite: DeviceRange<'b>,
    pub(crate) total: usize,
}

fn bad(msg: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("mamba_step: {}", msg.into()))
}

impl CudaContext {
    pub(crate) fn mamba_conv1d_step(
        &self,
        stream: &DeviceStream,
        call: MambaConv1dCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let state_bytes = call
            .conv_dim
            .checked_mul(call.conv_kernel)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("conv state byte size overflow"))?;
        let vec_bytes = call
            .conv_dim
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("conv vector byte size overflow"))?;
        if call.conv_dim == 0 || call.conv_kernel == 0 {
            return Err(bad("conv_dim and conv_kernel must be positive"));
        }
        require_fit("conv_state", &call.conv_state, state_bytes, FLOAT)?;
        require_fit("xbc", &call.xbc, vec_bytes, FLOAT)?;
        require_fit("weight", &call.weight, state_bytes, FLOAT)?;
        require_fit("bias", &call.bias, vec_bytes, FLOAT)?;
        require_fit("out", &call.out, vec_bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let st = Claim::of("conv_state", &call.conv_state, state_bytes);
        let xbc = Claim::of("xbc", &call.xbc, vec_bytes);
        let w = Claim::of("weight", &call.weight, state_bytes);
        let b = Claim::of("bias", &call.bias, vec_bytes);
        let out = Claim::of("out", &call.out, vec_bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        for other in [&xbc, &w, &b, &out, &nf] {
            require_apart(&st, other)?;
        }
        for other in [&xbc, &w, &b, &nf] {
            require_apart(&out, other)?;
        }
        let raw = MambaConv1dRaw {
            conv_state: self.raw_range(&call.conv_state)?,
            xbc: self.raw_range(&call.xbc)?,
            weight: self.raw_range(&call.weight)?,
            bias: self.raw_range(&call.bias)?,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            conv_dim: call.conv_dim,
            conv_kernel: call.conv_kernel,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_conv1d_step_launch(raw_stream, &raw)
        })
    }

    pub(crate) fn mamba_ssm_step(
        &self,
        stream: &DeviceStream,
        call: MambaSsmCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.num_heads == 0
            || call.head_dim == 0
            || call.state_size == 0
            || call.n_groups == 0
            || !call.num_heads.is_multiple_of(call.n_groups)
            || !call.time_step_min.is_finite()
        {
            return Err(bad("invalid SSM geometry or time_step_min"));
        }
        let total = call
            .num_heads
            .checked_mul(call.head_dim)
            .ok_or_else(|| bad("SSM total width overflow"))?;
        let state_bytes = total
            .checked_mul(call.state_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("SSM state byte size overflow"))?;
        let total_bytes = total
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("SSM vector byte size overflow"))?;
        let group_bytes = call
            .n_groups
            .checked_mul(call.state_size)
            .and_then(|n| n.checked_mul(FLOAT))
            .ok_or_else(|| bad("SSM group byte size overflow"))?;
        let head_bytes = call
            .num_heads
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("SSM head byte size overflow"))?;
        require_fit("ssm_state", &call.ssm_state, state_bytes, FLOAT)?;
        require_fit("x", &call.x, total_bytes, FLOAT)?;
        require_fit("b", &call.b, group_bytes, FLOAT)?;
        require_fit("c", &call.c, group_bytes, FLOAT)?;
        require_fit("dt", &call.dt, head_bytes, FLOAT)?;
        require_fit("dt_bias", &call.dt_bias, head_bytes, FLOAT)?;
        require_fit("a_log", &call.a_log, head_bytes, FLOAT)?;
        require_fit("d", &call.d, head_bytes, FLOAT)?;
        require_fit("out", &call.out, total_bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let st = Claim::of("ssm_state", &call.ssm_state, state_bytes);
        let out = Claim::of("out", &call.out, total_bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        let inputs = [
            Claim::of("x", &call.x, total_bytes),
            Claim::of("b", &call.b, group_bytes),
            Claim::of("c", &call.c, group_bytes),
            Claim::of("dt", &call.dt, head_bytes),
            Claim::of("dt_bias", &call.dt_bias, head_bytes),
            Claim::of("a_log", &call.a_log, head_bytes),
            Claim::of("d", &call.d, head_bytes),
        ];
        for input in &inputs {
            require_apart(&st, input)?;
        }
        require_apart(&st, &out)?;
        require_apart(&st, &nf)?;
        require_apart(&out, &nf)?;
        let raw = MambaSsmRaw {
            ssm_state: self.raw_range(&call.ssm_state)?,
            x: self.raw_range(&call.x)?,
            b: self.raw_range(&call.b)?,
            c: self.raw_range(&call.c)?,
            dt: self.raw_range(&call.dt)?,
            dt_bias: self.raw_range(&call.dt_bias)?,
            a_log: self.raw_range(&call.a_log)?,
            d: self.raw_range(&call.d)?,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            num_heads: call.num_heads,
            head_dim: call.head_dim,
            state_size: call.state_size,
            n_groups: call.n_groups,
            time_step_min: call.time_step_min,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_ssm_step_launch(raw_stream, &raw)
        })
    }

    pub(crate) fn mamba_gated_norm(
        &self,
        stream: &DeviceStream,
        call: MambaGatedNormCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.total == 0
            || call.group_size == 0
            || !call.total.is_multiple_of(call.group_size)
            || !call.eps.is_finite()
        {
            return Err(bad("invalid gated norm geometry or epsilon"));
        }
        let bytes = call
            .total
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("gated norm byte size overflow"))?;
        require_fit("scan", &call.scan, bytes, FLOAT)?;
        require_fit("gate", &call.gate, bytes, FLOAT)?;
        require_fit("weight", &call.weight, bytes, FLOAT)?;
        require_fit("out", &call.out, bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let out = Claim::of("out", &call.out, bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        require_apart(&out, &nf)?;
        let raw = MambaGatedNormRaw {
            scan: self.raw_range(&call.scan)?,
            gate: self.raw_range(&call.gate)?,
            weight: self.raw_range(&call.weight)?,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            total: call.total,
            group_size: call.group_size,
            eps: call.eps,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_gated_norm_launch(raw_stream, &raw)
        })
    }

    pub(crate) fn mamba_residual_add(
        &self,
        stream: &DeviceStream,
        call: MambaResidualCall<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        if call.total == 0 {
            return Err(bad("total must be positive"));
        }
        let bytes = call
            .total
            .checked_mul(FLOAT)
            .ok_or_else(|| bad("residual byte size overflow"))?;
        require_fit("y", &call.y, bytes, FLOAT)?;
        require_fit("residual", &call.residual, bytes, FLOAT)?;
        require_fit("out", &call.out, bytes, FLOAT)?;
        require_fit("nonfinite", &call.nonfinite, FLOAT, FLOAT)?;
        let out = Claim::of("out", &call.out, bytes);
        let nf = Claim::of("nonfinite", &call.nonfinite, FLOAT);
        require_apart(&out, &nf)?;
        let raw = MambaResidualRaw {
            y: self.raw_range(&call.y)?,
            residual: self.raw_range(&call.residual)?,
            out: self.raw_range(&call.out)?,
            nonfinite: self.raw_range(&call.nonfinite)?,
            total: call.total,
        };
        self.launch_on(stream, move |raw_stream| {
            mamba_residual_launch(raw_stream, &raw)
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests {
    use super::*;
    use crate::kernels::cuda::testkit::{self, Rng};

    fn silu_ref(x: f32) -> f32 {
        x * if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            x.exp() / (1.0 + x.exp())
        }
    }

    fn softplus_ref(x: f32) -> f32 {
        if x > 20.0 { x } else { x.exp().ln_1p() }
    }

    fn draw(rng: &mut Rng, n: usize, scale: f64) -> Vec<f32> {
        (0..n).map(|_| (rng.normal() * scale) as f32).collect()
    }

    fn read_u32(ctx: &CudaContext, buf: &crate::kernels::cuda::DeviceBuffer) -> u32 {
        let bytes = testkit::read_bytes(ctx, buf, 4);
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        let mut max_diff = 0.0f32;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let d = (g - w).abs();
            assert!(
                d <= tol && g.is_finite(),
                "{label}[{i}]: got {g}, want {w}, diff {d} > {tol}"
            );
            max_diff = max_diff.max(d);
        }
        assert!(max_diff <= tol);
    }

    #[test]
    fn mamba_conv1d_step_matches_host_and_rejects_bad_calls() {
        const NAME: &str = "mamba_conv1d_step_matches_host_and_rejects_bad_calls";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut rng = Rng::new(0xC041_1D57);
        let (conv_dim, conv_kernel) = (24usize, 4usize);
        let mut st_ref = draw(&mut rng, conv_dim * conv_kernel, 0.7);
        let xbc = draw(&mut rng, conv_dim, 2.0);
        let weight = draw(&mut rng, conv_dim * conv_kernel, 0.5);
        let bias = draw(&mut rng, conv_dim, 0.3);

        let st_buf = testkit::upload_f32(&ctx, &st_ref);
        let xbc_buf = testkit::upload_f32(&ctx, &xbc);
        let w_buf = testkit::upload_f32(&ctx, &weight);
        let b_buf = testkit::upload_f32(&ctx, &bias);
        let out_buf = testkit::upload_f32(&ctx, &vec![0.0; conv_dim]);
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        // Host refusals must not latch TERMINAL.
        assert!(matches!(
            ctx.mamba_conv1d_step(
                &stream,
                MambaConv1dCall {
                    conv_state: st_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                    weight: w_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    bias: b_buf.range(0, conv_dim * 4).unwrap(),
                    out: out_buf.range(0, conv_dim * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    conv_dim: 0,
                    conv_kernel,
                }
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            ctx.mamba_conv1d_step(
                &stream,
                MambaConv1dCall {
                    conv_state: st_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                    weight: w_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                    bias: b_buf.range(0, conv_dim * 4).unwrap(),
                    out: st_buf.range(0, conv_dim * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    conv_dim,
                    conv_kernel,
                }
            ),
            Err(EngError::BadRequest(_))
        ));

        let mut want_out = Vec::with_capacity(conv_dim);
        for ch in 0..conv_dim {
            let s = &mut st_ref[ch * conv_kernel..(ch + 1) * conv_kernel];
            s.rotate_left(1);
            s[conv_kernel - 1] = xbc[ch];
            let w = &weight[ch * conv_kernel..(ch + 1) * conv_kernel];
            let sum = s.iter().zip(w).map(|(a, b)| a * b).sum::<f32>() + bias[ch];
            want_out.push(silu_ref(sum));
        }

        ctx.mamba_conv1d_step(
            &stream,
            MambaConv1dCall {
                conv_state: st_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                xbc: xbc_buf.range(0, conv_dim * 4).unwrap(),
                weight: w_buf.range(0, conv_dim * conv_kernel * 4).unwrap(),
                bias: b_buf.range(0, conv_dim * 4).unwrap(),
                out: out_buf.range(0, conv_dim * 4).unwrap(),
                nonfinite: nf_buf.range(0, 4).unwrap(),
                conv_dim,
                conv_kernel,
            },
        )
        .expect("conv1d launch");
        stream.synchronize().expect("sync");

        assert_eq!(read_u32(&ctx, &nf_buf), 0);
        let got_out = testkit::floats(&testkit::read_bytes(&ctx, &out_buf, conv_dim * 4));
        let got_st = testkit::floats(&testkit::read_bytes(
            &ctx,
            &st_buf,
            conv_dim * conv_kernel * 4,
        ));
        assert_close("conv1d_out", &got_out, &want_out, 1e-5);
        assert_close("conv1d_state", &got_st, &st_ref, 0.0);
        testkit::record_gpu_passed(NAME);
    }

    #[test]
    fn mamba_ssm_step_matches_host_and_rejects_bad_calls() {
        const NAME: &str = "mamba_ssm_step_matches_host_and_rejects_bad_calls";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut rng = Rng::new(0x55AA_51E9);
        let (num_heads, head_dim, state_size, n_groups) = (4usize, 8usize, 16usize, 2usize);
        let total = num_heads * head_dim;
        let time_step_min = 0.001f32;
        let mut st_ref = draw(&mut rng, total * state_size, 0.4);
        let x = draw(&mut rng, total, 0.8);
        let b = draw(&mut rng, n_groups * state_size, 0.5);
        let c = draw(&mut rng, n_groups * state_size, 0.5);
        // Exercise threshold-20 softplus shortcut, normal range, and lower dt clamp.
        let dt = vec![25.0, -10.0, 0.25, -1.5];
        let dt_bias = vec![0.5, 0.0, -0.1, 0.2];
        let a_log = vec![-2.0, 0.1, -0.7, 0.5];
        let d = vec![0.25, -0.5, 1.0, 0.0];

        let st_buf = testkit::upload_f32(&ctx, &st_ref);
        let x_buf = testkit::upload_f32(&ctx, &x);
        let b_buf = testkit::upload_f32(&ctx, &b);
        let c_buf = testkit::upload_f32(&ctx, &c);
        let dt_buf = testkit::upload_f32(&ctx, &dt);
        let dtb_buf = testkit::upload_f32(&ctx, &dt_bias);
        let al_buf = testkit::upload_f32(&ctx, &a_log);
        let d_buf = testkit::upload_f32(&ctx, &d);
        let out_buf = testkit::upload_f32(&ctx, &vec![0.0; total]);
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        assert!(matches!(
            ctx.mamba_ssm_step(
                &stream,
                MambaSsmCall {
                    ssm_state: st_buf.range(0, total * state_size * 4).unwrap(),
                    x: x_buf.range(0, total * 4).unwrap(),
                    b: b_buf.range(0, n_groups * state_size * 4).unwrap(),
                    c: c_buf.range(0, n_groups * state_size * 4).unwrap(),
                    dt: dt_buf.range(0, num_heads * 4).unwrap(),
                    dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                    a_log: al_buf.range(0, num_heads * 4).unwrap(),
                    d: d_buf.range(0, num_heads * 4).unwrap(),
                    out: out_buf.range(0, total * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    num_heads,
                    head_dim,
                    state_size,
                    n_groups: 3,
                    time_step_min,
                }
            ),
            Err(EngError::BadRequest(_))
        ));

        let mut want_out = vec![0.0; total];
        for h in 0..num_heads {
            let step = softplus_ref(dt[h] + dt_bias[h]).max(time_step_min);
            let a = -a_log[h].exp();
            let decay = (step * a).exp();
            let group = h / (num_heads / n_groups);
            for dim in 0..head_dim {
                let i = h * head_dim + dim;
                let mut y = 0.0f32;
                for n in 0..state_size {
                    let s = &mut st_ref[i * state_size + n];
                    let go = group * state_size + n;
                    *s = *s * decay + (step * b[go]) * x[i];
                    y += *s * c[go];
                }
                want_out[i] = y + d[h] * x[i];
            }
        }

        ctx.mamba_ssm_step(
            &stream,
            MambaSsmCall {
                ssm_state: st_buf.range(0, total * state_size * 4).unwrap(),
                x: x_buf.range(0, total * 4).unwrap(),
                b: b_buf.range(0, n_groups * state_size * 4).unwrap(),
                c: c_buf.range(0, n_groups * state_size * 4).unwrap(),
                dt: dt_buf.range(0, num_heads * 4).unwrap(),
                dt_bias: dtb_buf.range(0, num_heads * 4).unwrap(),
                a_log: al_buf.range(0, num_heads * 4).unwrap(),
                d: d_buf.range(0, num_heads * 4).unwrap(),
                out: out_buf.range(0, total * 4).unwrap(),
                nonfinite: nf_buf.range(0, 4).unwrap(),
                num_heads,
                head_dim,
                state_size,
                n_groups,
                time_step_min,
            },
        )
        .expect("ssm launch");
        stream.synchronize().expect("sync");

        assert_eq!(read_u32(&ctx, &nf_buf), 0);
        let got_out = testkit::floats(&testkit::read_bytes(&ctx, &out_buf, total * 4));
        let got_st = testkit::floats(&testkit::read_bytes(&ctx, &st_buf, total * state_size * 4));
        assert_close("ssm_out", &got_out, &want_out, 1e-5);
        assert_close("ssm_state", &got_st, &st_ref, 1e-5);
        testkit::record_gpu_passed(NAME);
    }

    #[test]
    fn mamba_gated_norm_and_residual_match_host_and_reject_bad_calls() {
        const NAME: &str = "mamba_gated_norm_and_residual_match_host_and_reject_bad_calls";
        if !testkit::device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let mut rng = Rng::new(0x6A7E_D001);
        let (total, group_size, eps) = (32usize, 16usize, 1e-5f32);
        let scan = draw(&mut rng, total, 1.0);
        let gate = draw(&mut rng, total, 1.5);
        let weight = draw(&mut rng, total, 0.8);
        let resid = draw(&mut rng, total, 0.6);

        let scan_buf = testkit::upload_f32(&ctx, &scan);
        let gate_buf = testkit::upload_f32(&ctx, &gate);
        let w_buf = testkit::upload_f32(&ctx, &weight);
        let norm_out_buf = testkit::upload_f32(&ctx, &vec![0.0; total]);
        let resid_buf = testkit::upload_f32(&ctx, &resid);
        let out_buf = testkit::upload_f32(&ctx, &vec![0.0; total]);
        let nf_buf = testkit::upload_f32(&ctx, &[0.0]);

        assert!(matches!(
            ctx.mamba_gated_norm(
                &stream,
                MambaGatedNormCall {
                    scan: scan_buf.range(0, total * 4).unwrap(),
                    gate: gate_buf.range(0, total * 4).unwrap(),
                    weight: w_buf.range(0, total * 4).unwrap(),
                    out: norm_out_buf.range(0, total * 4).unwrap(),
                    nonfinite: nf_buf.range(0, 4).unwrap(),
                    total,
                    group_size: 12,
                    eps,
                }
            ),
            Err(EngError::BadRequest(_))
        ));

        let mut want_norm = Vec::with_capacity(total);
        for ((sc, gt), w) in scan
            .chunks_exact(group_size)
            .zip(gate.chunks_exact(group_size))
            .zip(weight.chunks_exact(group_size))
        {
            let gated: Vec<f32> = sc.iter().zip(gt).map(|(&s, &g)| s * silu_ref(g)).collect();
            let var = gated.iter().map(|v| v * v).sum::<f32>() / group_size as f32 + eps;
            let inv = var.sqrt().recip();
            for (&g, &wi) in gated.iter().zip(w) {
                want_norm.push((g * inv) * wi);
            }
        }
        let want_res: Vec<f32> = want_norm.iter().zip(&resid).map(|(&y, &r)| y + r).collect();

        ctx.mamba_gated_norm(
            &stream,
            MambaGatedNormCall {
                scan: scan_buf.range(0, total * 4).unwrap(),
                gate: gate_buf.range(0, total * 4).unwrap(),
                weight: w_buf.range(0, total * 4).unwrap(),
                out: norm_out_buf.range(0, total * 4).unwrap(),
                nonfinite: nf_buf.range(0, 4).unwrap(),
                total,
                group_size,
                eps,
            },
        )
        .expect("gated_norm launch");
        ctx.mamba_residual_add(
            &stream,
            MambaResidualCall {
                y: norm_out_buf.range(0, total * 4).unwrap(),
                residual: resid_buf.range(0, total * 4).unwrap(),
                out: out_buf.range(0, total * 4).unwrap(),
                nonfinite: nf_buf.range(0, 4).unwrap(),
                total,
            },
        )
        .expect("residual launch");
        stream.synchronize().expect("sync");

        assert_eq!(read_u32(&ctx, &nf_buf), 0);
        let got_norm = testkit::floats(&testkit::read_bytes(&ctx, &norm_out_buf, total * 4));
        let got_res = testkit::floats(&testkit::read_bytes(&ctx, &out_buf, total * 4));
        assert_close("gated_norm", &got_norm, &want_norm, 1e-5);
        assert_close("residual", &got_res, &want_res, 1e-5);
        testkit::record_gpu_passed(NAME);
    }
}
