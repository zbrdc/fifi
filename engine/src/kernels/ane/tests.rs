use std::sync::Arc;
use std::time::Instant;

use half::f16;

use super::{AneProgram, AneSurface, AneWorker, ane_available};

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 40) as i32 - (1 << 23)) as f32 / (1u32 << 23) as f32;
        out.push(u * scale);
    }
    out
}

fn cpu_linear_f64(x: &[f32], w: &[f32], rows: usize, in_dim: usize, out_dim: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; rows * out_dim];
    for t in 0..rows {
        let xr = &x[t * in_dim..(t + 1) * in_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f64;
            for i in 0..in_dim {
                acc += f64::from(f16::from_f32(xr[i]).to_f32())
                    * f64::from(f16::from_f32(wr[i]).to_f32());
            }
            y[t * out_dim + o] = acc;
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn cpu_swiglu_f64(
    x: &[f32],
    wg: &[f32],
    wu: &[f32],
    wd: &[f32],
    ws: Option<&[f32]>,
    rows: usize,
    hidden: usize,
    inter: usize,
) -> Vec<f64> {
    let g = cpu_linear_f64(x, wg, rows, hidden, inter);
    let u = cpu_linear_f64(x, wu, rows, hidden, inter);
    let mut act = vec![0.0f32; rows * inter];
    for i in 0..act.len() {
        let gv = g[i];
        let sig = 1.0 / (1.0 + (-gv).exp());
        act[i] = (gv * sig * u[i]) as f32;
    }
    let mut y = cpu_linear_f64(&act, wd, rows, inter, hidden);
    if let Some(w_scale) = ws {
        let sc = cpu_linear_f64(x, w_scale, rows, hidden, 1);
        for t in 0..rows {
            let s = 1.0 / (1.0 + (-sc[t]).exp());
            for c in 0..hidden {
                y[t * hidden + c] *= s;
            }
        }
    }
    y
}

#[test]
fn ane_linear_matches_f64_reference_across_shapes() {
    assert!(
        ane_available(),
        "Apple Neural Engine must be available on Apple Silicon"
    );
    for (in_dim, out_dim, spatial, rows) in
        [(64usize, 128usize, 32usize, 19usize), (256, 512, 64, 64)]
    {
        let w = deterministic_vec(out_dim * in_dim, 1001 + in_dim as u64, 0.25);
        let x = deterministic_vec(rows * in_dim, 2003 + out_dim as u64, 0.5);
        let prog = AneProgram::linear_f32(in_dim, out_dim, spatial, &w).expect("compile linear");
        let in_surf = AneSurface::new(in_dim, spatial).expect("in surface");
        let out_surf = AneSurface::new(out_dim, spatial).expect("out surface");
        in_surf.write_f32_rows(&x, rows).expect("write in");
        let ns = prog.eval_sync(&in_surf, &out_surf).expect("eval linear");
        assert!(ns > 0, "ANE eval must report positive duration");
        let mut got = vec![0.0f32; rows * out_dim];
        out_surf.read_f32_rows(&mut got, rows).expect("read out");
        let want = cpu_linear_f64(&x, &w, rows, in_dim, out_dim);
        let mut max_abs = 0.0f64;
        let mut max_rel = 0.0f64;
        for (idx, (&g, &e)) in got.iter().zip(&want).enumerate() {
            let diff = (f64::from(g) - e).abs();
            max_abs = max_abs.max(diff);
            max_rel = max_rel.max(diff / e.abs().max(1.0));
            assert!(
                diff <= 2e-2 * e.abs().max(1.0),
                "ANE linear ({in_dim}->{out_dim} S={spatial}) idx={idx}: got={g} want={e} diff={diff}"
            );
        }
        eprintln!(
            "ANE_LINEAR_OK in={in_dim} out={out_dim} S={spatial} M={rows} eval_us={:.1} max_abs={max_abs:.5} max_rel={max_rel:.5}",
            ns as f64 / 1e3
        );
    }
}

#[test]
fn ane_swiglu_mlp_matches_f64_reference_plain_and_gated() {
    assert!(ane_available(), "ANE unavailable");
    let hidden = 256usize;
    let inter = 128usize;
    let spatial = 32usize;
    let rows = 25usize;
    let x = deterministic_vec(rows * hidden, 3001, 0.3);
    let wg = deterministic_vec(inter * hidden, 3002, 0.15);
    let wu = deterministic_vec(inter * hidden, 3003, 0.15);
    let wd = deterministic_vec(hidden * inter, 3004, 0.15);
    let ws = deterministic_vec(hidden, 3005, 0.25);

    for with_scale in [false, true] {
        let scale_opt = with_scale.then_some(ws.as_slice());
        let prog = AneProgram::swiglu_mlp_f32(hidden, inter, spatial, &wg, &wu, &wd, scale_opt)
            .expect("compile swiglu");
        let in_surf = AneSurface::new(hidden, spatial).expect("in surface");
        let out_surf = AneSurface::new(hidden, spatial).expect("out surface");
        in_surf.write_f32_rows(&x, rows).expect("write in");
        let ns = prog.eval_sync(&in_surf, &out_surf).expect("eval swiglu");
        let mut got = vec![0.0f32; rows * hidden];
        out_surf.read_f32_rows(&mut got, rows).expect("read out");
        let want = cpu_swiglu_f64(&x, &wg, &wu, &wd, scale_opt, rows, hidden, inter);
        let mut max_abs = 0.0f64;
        for (idx, (&g, &e)) in got.iter().zip(&want).enumerate() {
            let diff = (f64::from(g) - e).abs();
            max_abs = max_abs.max(diff);
            assert!(
                diff <= 3e-2 * e.abs().max(1.0),
                "ANE SwiGLU (scale={with_scale}) idx={idx}: got={g} want={e} diff={diff}"
            );
        }
        eprintln!(
            "ANE_SWIGLU_OK hidden={hidden} inter={inter} S={spatial} M={rows} gated={with_scale} eval_us={:.1} max_abs={max_abs:.5}",
            ns as f64 / 1e3
        );
    }
}

#[cfg(feature = "native-metal")]
#[test]
fn ane_metal_zero_copy_iosurface_and_concurrent_overlap() {
    use crate::kernels::metal::{
        AneIoShape, DenseDtype, DenseGemvCall, DenseGemvShape, MetalContext,
    };

    assert!(ane_available(), "ANE unavailable");
    let ctx = MetalContext::new().expect("metal context");
    let worker = AneWorker::spawn().expect("ane worker");

    // Qwen3.6 shared expert geometry: hidden=2048, inter=512, spatial=64.
    let hidden = 2048usize;
    let inter = 512usize;
    let spatial = 64usize;
    let rows = 51usize; // non-aligned M < S exercises zero-padding in Metal pack kernel

    let x = deterministic_vec(rows * hidden, 4001, 0.12);
    let wg = deterministic_vec(inter * hidden, 4002, 0.06);
    let wu = deterministic_vec(inter * hidden, 4003, 0.06);
    let wd = deterministic_vec(hidden * inter, 4004, 0.06);
    let ws = deterministic_vec(hidden, 4005, 0.12);
    let base_out = deterministic_vec(rows * hidden, 4006, 0.5);

    let prog = Arc::new(
        AneProgram::swiglu_mlp_f32(hidden, inter, spatial, &wg, &wu, &wd, Some(&ws))
            .expect("compile q36 shared expert on ANE"),
    );
    let in_surf = Arc::new(AneSurface::new(hidden, spatial).expect("in surf"));
    let out_surf = Arc::new(AneSurface::new(hidden, spatial).expect("out surf"));

    // Zero-copy bind both IOSurfaces directly into Metal!
    let in_mtl = ctx
        .wrap_iosurface(in_surf.iosurface_ptr())
        .expect("wrap in IOSurface");
    let out_mtl = ctx
        .wrap_iosurface(out_surf.iosurface_ptr())
        .expect("wrap out IOSurface");

    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let base_bytes: Vec<u8> = base_out.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x_buf = ctx.upload(&x_bytes).expect("upload x");
    let dst_buf = ctx.upload(&base_bytes).expect("upload base dst");

    // Concurrent Metal work while ANE executes: BF16 2048x2048 matmul on Metal GPU.
    let w_mtl_f16: Vec<u8> = deterministic_vec(hidden * hidden, 4007, 0.05)
        .into_iter()
        .flat_map(|v| f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let w_mtl_buf = ctx.upload(&w_mtl_f16).expect("upload metal weight");
    let y_mtl_buf = ctx.allocate(rows * hidden * 4).expect("alloc metal y");

    let io_shape = AneIoShape {
        rows,
        channels: hidden,
        spatial,
        ld_row: hidden,
    };

    // 1. Metal packs f32 [rows, hidden] -> shared IOSurface f16 [hidden, spatial] (zero copy).
    let mut f_pack = ctx.frame();
    f_pack
        .ane_pack_f32_to_f16(
            x_buf.range(0, rows * hidden * 4).unwrap(),
            in_mtl.range(0, hidden * spatial * 2).unwrap(),
            io_shape,
        )
        .expect("encode ane_pack");
    f_pack.drain().expect("drain ane_pack");

    // 2. Submit ANE shared-expert evaluation asynchronously WHILE running Metal GPU work!
    let t_both = Instant::now();
    let ticket = worker
        .submit(
            Arc::clone(&prog),
            Arc::clone(&in_surf),
            Arc::clone(&out_surf),
        )
        .expect("submit ANE");
    let mut f_gpu = ctx.frame();
    f_gpu
        .dense_gemv(DenseGemvCall {
            shape: DenseGemvShape::packed(rows, hidden, hidden),
            dtype: DenseDtype::F16,
            w: w_mtl_buf.range(0, w_mtl_buf.bytes()).unwrap(),
            x: x_buf.range(0, rows * hidden * 4).unwrap(),
            y: y_mtl_buf.range(0, rows * hidden * 4).unwrap(),
        })
        .expect("encode concurrent metal");
    let gpu_ns = f_gpu.drain().expect("drain concurrent metal");
    let ane_ns = ticket.wait().expect("wait ANE");
    let both_us = t_both.elapsed().as_secs_f64() * 1e6;

    // 3. Metal unpacks shared output IOSurface f16 and accumulates directly into dst_buf (+=).
    let mut f_unpack = ctx.frame();
    f_unpack
        .ane_unpack_f16_to_f32(
            out_mtl.range(0, hidden * spatial * 2).unwrap(),
            dst_buf.range(0, rows * hidden * 4).unwrap(),
            io_shape,
            true,
        )
        .expect("encode ane_unpack");
    f_unpack.drain().expect("drain ane_unpack");

    let raw = dst_buf.read(0, rows * hidden * 4).expect("read dst");
    let got: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let want_ane = cpu_swiglu_f64(&x, &wg, &wu, &wd, Some(&ws), rows, hidden, inter);
    let mut max_abs = 0.0f64;
    for (idx, ((&g, &b), &a)) in got.iter().zip(&base_out).zip(&want_ane).enumerate() {
        let want = f64::from(b) + a;
        let diff = (f64::from(g) - want).abs();
        max_abs = max_abs.max(diff);
        assert!(
            diff <= 3e-2 * want.abs().max(1.0),
            "Metal+ANE zero-copy idx={idx}: got={g} want={want} (base={b} ane={a}) diff={diff}"
        );
    }
    eprintln!(
        "METAL_ANE_OVERLAP_OK rows={rows} gpu_us={:.1} ane_us={:.1} concurrent_wall_us={both_us:.1} max_abs={max_abs:.5}",
        gpu_ns as f64 / 1e3,
        ane_ns as f64 / 1e3
    );
}

#[cfg(feature = "native-metal")]
#[test]
#[ignore = "benchmarks Metal-only vs ANE-only vs concurrent Metal+ANE on M4 Max"]
fn ane_vs_metal_m4_max_benchmark() {
    use crate::kernels::metal::{
        AneIoShape, DenseGemvShape, GgufMatvecCall, MetalContext, MetalQuantType, SwigluRowsCall,
        SwigluRowsShape,
    };

    assert!(ane_available(), "ANE unavailable");
    let ctx = MetalContext::new().expect("metal context");
    let worker = AneWorker::spawn().expect("ane worker");

    // 1. Qwen3.6 Shared Expert SwiGLU (hidden=2048, inter=512, gated) across M = 32, 64, 128.
    let hidden = 2048usize;
    let inter = 512usize;
    let wg = deterministic_vec(inter * hidden, 5001, 0.06);
    let wu = deterministic_vec(inter * hidden, 5002, 0.06);
    let wd = deterministic_vec(hidden * inter, 5003, 0.06);
    let ws = deterministic_vec(hidden, 5004, 0.12);

    // Dummy Q8_0 weights of identical Qwen3.6 shared-expert shapes for Metal MMA comparison.
    let make_q80 = |rows: usize, cols: usize| -> Vec<u8> {
        let rb = MetalQuantType::Q80.row_bytes(cols).unwrap();
        let mut out = vec![0u8; rows * rb];
        let d_bits = f16::from_f32(0.015625).to_bits().to_le_bytes();
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let off = r * rb + b * 34;
                out[off..off + 2].copy_from_slice(&d_bits);
                out[off + 2..off + 34].fill(3u8);
            }
        }
        out
    };
    let q_wg = ctx.upload(&make_q80(inter, hidden)).unwrap();
    let q_wu = ctx.upload(&make_q80(inter, hidden)).unwrap();
    let q_wd = ctx.upload(&make_q80(hidden, inter)).unwrap();
    // Simulated routed-MoE Metal workload (~1.0-1.6 ms at M=64): 4x dense 4096x2048 Q8_0 MMA.
    let q_heavy = ctx.upload(&make_q80(4096, hidden)).unwrap();

    for &m in &[32usize, 64, 128] {
        let t_comp = Instant::now();
        let prog = Arc::new(
            AneProgram::swiglu_mlp_f32(hidden, inter, m, &wg, &wu, &wd, Some(&ws))
                .expect("compile ANE shared expert"),
        );
        let compile_ms = t_comp.elapsed().as_secs_f64() * 1e3;

        let in_surf = Arc::new(AneSurface::new(hidden, m).unwrap());
        let out_surf = Arc::new(AneSurface::new(hidden, m).unwrap());
        let in_mtl = ctx.wrap_iosurface(in_surf.iosurface_ptr()).unwrap();
        let out_mtl = ctx.wrap_iosurface(out_surf.iosurface_ptr()).unwrap();

        let x_data = deterministic_vec(m * hidden, 5100 + m as u64, 0.1);
        let x_bytes: Vec<u8> = x_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_buf = ctx.upload(&x_bytes).unwrap();
        let gu_buf = ctx.allocate(m * 2 * inter * 4).unwrap();
        let act_buf = ctx.allocate(m * inter * 4).unwrap();
        let y_shared = ctx.allocate(m * hidden * 4).unwrap();
        let y_heavy = ctx.allocate(m * 4096 * 4).unwrap();
        let io_shape = AneIoShape {
            rows: m,
            channels: hidden,
            spatial: m,
            ld_row: hidden,
        };

        // Warmup both engines
        for _ in 0..4 {
            let _ = prog.eval_sync(&in_surf, &out_surf).unwrap();
            let mut f = ctx.frame();
            f.gguf_matvec(GgufMatvecCall {
                shape: DenseGemvShape::packed(m, inter, hidden),
                quant: MetalQuantType::Q80,
                w: q_wg.range(0, q_wg.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                y: gu_buf.range(0, m * inter * 4).unwrap(),
            })
            .unwrap();
            f.drain().unwrap();
        }

        let iters = 20usize;

        // A. Metal-only shared expert (Q8_0 MMA gate + up + swiglu + down)
        let t0 = Instant::now();
        let mut metal_shared_gpu_ns = 0u64;
        for _ in 0..iters {
            let mut f = ctx.frame();
            f.gguf_matvec(GgufMatvecCall {
                shape: DenseGemvShape {
                    m,
                    rows: inter,
                    cols: hidden,
                    ld_x: hidden,
                    ld_y: 2 * inter,
                },
                quant: MetalQuantType::Q80,
                w: q_wg.range(0, q_wg.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                y: gu_buf.range(0, ((m - 1) * 2 * inter + inter) * 4).unwrap(),
            })
            .unwrap();
            f.gguf_matvec(GgufMatvecCall {
                shape: DenseGemvShape {
                    m,
                    rows: inter,
                    cols: hidden,
                    ld_x: hidden,
                    ld_y: 2 * inter,
                },
                quant: MetalQuantType::Q80,
                w: q_wu.range(0, q_wu.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                y: gu_buf
                    .range(inter * 4, ((m - 1) * 2 * inter + inter) * 4)
                    .unwrap(),
            })
            .unwrap();
            f.swiglu_rows(SwigluRowsCall {
                shape: SwigluRowsShape {
                    rows: m,
                    n_ff: inter,
                    up_off: inter,
                    ld_in: 2 * inter,
                    ld_out: inter,
                },
                gu: gu_buf.range(0, gu_buf.bytes()).unwrap(),
                act: act_buf.range(0, act_buf.bytes()).unwrap(),
            })
            .unwrap();
            f.gguf_matvec(GgufMatvecCall {
                shape: DenseGemvShape::packed(m, hidden, inter),
                quant: MetalQuantType::Q80,
                w: q_wd.range(0, q_wd.bytes()).unwrap(),
                x: act_buf.range(0, act_buf.bytes()).unwrap(),
                y: y_shared.range(0, y_shared.bytes()).unwrap(),
            })
            .unwrap();
            metal_shared_gpu_ns += f.drain().unwrap();
        }
        let metal_shared_wall_us = (t0.elapsed().as_secs_f64() * 1e6) / iters as f64;
        let metal_shared_gpu_us = (metal_shared_gpu_ns as f64 / 1e3) / iters as f64;

        // B. ANE-only shared expert (Metal pack + ANE eval + Metal unpack)
        let t0 = Instant::now();
        let mut ane_only_hw_ns = 0u64;
        for _ in 0..iters {
            let mut fp = ctx.frame();
            fp.ane_pack_f32_to_f16(
                x_buf.range(0, x_buf.bytes()).unwrap(),
                in_mtl.range(0, hidden * m * 2).unwrap(),
                io_shape,
            )
            .unwrap();
            fp.drain().unwrap();
            ane_only_hw_ns += prog.eval_sync(&in_surf, &out_surf).unwrap();
            let mut fu = ctx.frame();
            fu.ane_unpack_f16_to_f32(
                out_mtl.range(0, hidden * m * 2).unwrap(),
                y_shared.range(0, y_shared.bytes()).unwrap(),
                io_shape,
                true,
            )
            .unwrap();
            fu.drain().unwrap();
        }
        let ane_e2e_us = (t0.elapsed().as_secs_f64() * 1e6) / iters as f64;
        let ane_hw_us = (ane_only_hw_ns as f64 / 1e3) / iters as f64;

        // C. Sequential Metal-only: heavy Metal (simulated routed MoE) + Metal shared expert
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut f = ctx.frame();
            for _ in 0..4 {
                f.gguf_matvec(GgufMatvecCall {
                    shape: DenseGemvShape::packed(m, 4096, hidden),
                    quant: MetalQuantType::Q80,
                    w: q_heavy.range(0, q_heavy.bytes()).unwrap(),
                    x: x_buf.range(0, x_buf.bytes()).unwrap(),
                    y: y_heavy.range(0, y_heavy.bytes()).unwrap(),
                })
                .unwrap();
            }
            f.gguf_matvec(GgufMatvecCall {
                shape: DenseGemvShape {
                    m,
                    rows: inter,
                    cols: hidden,
                    ld_x: hidden,
                    ld_y: 2 * inter,
                },
                quant: MetalQuantType::Q80,
                w: q_wg.range(0, q_wg.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                y: gu_buf.range(0, ((m - 1) * 2 * inter + inter) * 4).unwrap(),
            })
            .unwrap();
            f.gguf_matvec(GgufMatvecCall {
                shape: DenseGemvShape {
                    m,
                    rows: inter,
                    cols: hidden,
                    ld_x: hidden,
                    ld_y: 2 * inter,
                },
                quant: MetalQuantType::Q80,
                w: q_wu.range(0, q_wu.bytes()).unwrap(),
                x: x_buf.range(0, x_buf.bytes()).unwrap(),
                y: gu_buf
                    .range(inter * 4, ((m - 1) * 2 * inter + inter) * 4)
                    .unwrap(),
            })
            .unwrap();
            f.swiglu_rows(SwigluRowsCall {
                shape: SwigluRowsShape {
                    rows: m,
                    n_ff: inter,
                    up_off: inter,
                    ld_in: 2 * inter,
                    ld_out: inter,
                },
                gu: gu_buf.range(0, gu_buf.bytes()).unwrap(),
                act: act_buf.range(0, act_buf.bytes()).unwrap(),
            })
            .unwrap();
            f.gguf_matvec(GgufMatvecCall {
                shape: DenseGemvShape::packed(m, hidden, inter),
                quant: MetalQuantType::Q80,
                w: q_wd.range(0, q_wd.bytes()).unwrap(),
                x: act_buf.range(0, act_buf.bytes()).unwrap(),
                y: y_shared.range(0, y_shared.bytes()).unwrap(),
            })
            .unwrap();
            f.drain().unwrap();
        }
        let seq_metal_us = (t0.elapsed().as_secs_f64() * 1e6) / iters as f64;

        // D. Concurrent Metal (heavy routed MoE) + ANE (shared expert) with zero-copy IOSurface
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut fp = ctx.frame();
            fp.ane_pack_f32_to_f16(
                x_buf.range(0, x_buf.bytes()).unwrap(),
                in_mtl.range(0, hidden * m * 2).unwrap(),
                io_shape,
            )
            .unwrap();
            fp.drain().unwrap();
            let ticket = worker
                .submit(
                    Arc::clone(&prog),
                    Arc::clone(&in_surf),
                    Arc::clone(&out_surf),
                )
                .unwrap();
            let mut fh = ctx.frame();
            for _ in 0..4 {
                fh.gguf_matvec(GgufMatvecCall {
                    shape: DenseGemvShape::packed(m, 4096, hidden),
                    quant: MetalQuantType::Q80,
                    w: q_heavy.range(0, q_heavy.bytes()).unwrap(),
                    x: x_buf.range(0, x_buf.bytes()).unwrap(),
                    y: y_heavy.range(0, y_heavy.bytes()).unwrap(),
                })
                .unwrap();
            }
            fh.drain().unwrap();
            ticket.wait().unwrap();
            let mut fu = ctx.frame();
            fu.ane_unpack_f16_to_f32(
                out_mtl.range(0, hidden * m * 2).unwrap(),
                y_shared.range(0, y_shared.bytes()).unwrap(),
                io_shape,
                true,
            )
            .unwrap();
            fu.drain().unwrap();
        }
        let conc_us = (t0.elapsed().as_secs_f64() * 1e6) / iters as f64;

        let flops = 3.0 * 2.0 * (m as f64) * (hidden as f64) * (inter as f64);
        let ane_tflops = (flops / (ane_hw_us * 1e-6)) / 1e12;
        println!(
            "ANE_BENCH_SWIGLU M={m:3} compile_ms={compile_ms:6.1} metal_shared_gpu_us={metal_shared_gpu_us:6.1} \
             metal_shared_wall_us={metal_shared_wall_us:6.1} ane_hw_us={ane_hw_us:6.1} ane_tflops={ane_tflops:5.2} \
             ane_e2e_us={ane_e2e_us:6.1} seq_metal_us={seq_metal_us:7.1} conc_metal_ane_us={conc_us:7.1} \
             overlap_speedup={:.3}x",
            seq_metal_us / conc_us
        );
    }

    // 2. Standalone dense linear comparison (2048x2048, 2048x6144) at M = 64.
    for &(in_d, out_d) in &[(2048usize, 2048usize), (2048, 6144)] {
        let m = 64usize;
        let w = deterministic_vec(out_d * in_d, 6001 + out_d as u64, 0.05);
        let t_comp = Instant::now();
        let prog = AneProgram::linear_f32(in_d, out_d, m, &w).expect("compile linear");
        let compile_ms = t_comp.elapsed().as_secs_f64() * 1e3;
        let in_s = AneSurface::new(in_d, m).unwrap();
        let out_s = AneSurface::new(out_d, m).unwrap();
        let q_w = ctx.upload(&make_q80(out_d, in_d)).unwrap();
        let x_b = ctx.allocate(m * in_d * 4).unwrap();
        let y_b = ctx.allocate(m * out_d * 4).unwrap();

        for _ in 0..4 {
            let _ = prog.eval_sync(&in_s, &out_s).unwrap();
        }
        let iters = 20usize;
        let mut ane_ns = 0u64;
        for _ in 0..iters {
            ane_ns += prog.eval_sync(&in_s, &out_s).unwrap();
        }
        let mut mtl_ns = 0u64;
        for _ in 0..iters {
            let mut f = ctx.frame();
            f.gguf_matvec(GgufMatvecCall {
                shape: DenseGemvShape::packed(m, out_d, in_d),
                quant: MetalQuantType::Q80,
                w: q_w.range(0, q_w.bytes()).unwrap(),
                x: x_b.range(0, x_b.bytes()).unwrap(),
                y: y_b.range(0, y_b.bytes()).unwrap(),
            })
            .unwrap();
            mtl_ns += f.drain().unwrap();
        }
        let ane_us = (ane_ns as f64 / 1e3) / iters as f64;
        let mtl_us = (mtl_ns as f64 / 1e3) / iters as f64;
        let flops = 2.0 * (m as f64) * (in_d as f64) * (out_d as f64);
        let ane_tflops = (flops / (ane_us * 1e-6)) / 1e12;
        println!(
            "ANE_BENCH_LINEAR {in_d}x{out_d} M={m} compile_ms={compile_ms:6.1} metal_mma_gpu_us={mtl_us:6.1} \
             ane_hw_us={ane_us:6.1} ane_tflops={ane_tflops:5.2}"
        );
    }
}
