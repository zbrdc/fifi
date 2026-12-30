//! Device tests compare the block_ops row operations against host references at ragged shapes.
//! Those shapes include one row, seven rows, row strides wider than the row, a cache position past
//! zero, and split keys. Device runs go through the card lease only, with one test thread.
use super::*;
use crate::kernels::cuda::prefill::gdn_scan_seq::{
    GDN_SCAN_EPS, GdnChannelScanCall, GdnForm, GdnGate, GdnKeyHeads, GdnL2, ScanShape,
};
use crate::kernels::cuda::resident::block_ops::{MlaShape, RdaInputs, RdaPacked, RowOutputs};
use crate::kernels::cuda::resident::hyper::{HyperApplyCall, HyperMixApplyCall, HyperShape};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream, testkit};

struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
}

fn rig(test: &str) -> Option<Rig> {
    if !testkit::device_present(test) {
        return None;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    Some(Rig { ctx, stream })
}

impl Rig {
    fn up(&self, values: &[f32]) -> DeviceBuffer {
        testkit::upload_f32(&self.ctx, values)
    }

    fn zeros(&self, count: usize) -> DeviceBuffer {
        testkit::upload_filled(&self.ctx, 0, count * 4)
    }

    fn zero_bytes(&self, bytes: usize) -> DeviceBuffer {
        testkit::upload_filled(&self.ctx, 0, bytes)
    }

    fn run(&self, op: BlockOp<'_>) {
        self.ctx.block_op(&self.stream, op).expect("block op");
        self.stream.synchronize().expect("drain");
    }

    fn read(&self, buffer: &DeviceBuffer, count: usize) -> Vec<f32> {
        testkit::floats(&testkit::read_bytes(&self.ctx, buffer, count * 4))
    }
}

fn whole(buffer: &DeviceBuffer) -> DeviceRange<'_> {
    buffer.range(0, buffer.bytes()).expect("range")
}

fn data(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut rng = testkit::Rng::new(seed);
    (0..count).map(|_| rng.normal() as f32 * scale).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn assert_close(name: &str, got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let range = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        worst <= tolerance * range,
        "{name}: worst difference {worst} over range {range} exceeds {tolerance}"
    );
}

/// The q8_1 rows read back as f32: `d * q` per value, rows at the padded stride.
fn dequant_q8(bytes: &[u8], rows: usize, width: usize) -> Vec<f32> {
    let stride = q8_1_bytes(width, 1).expect("row bytes");
    let mut out = Vec::new();
    for row in 0..rows {
        for block in 0..width / 32 {
            let at = row * stride + block * 36;
            let d = half::f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32();
            out.extend((0..32).map(|i| d * f32::from(bytes[at + 4 + i] as i8)));
        }
    }
    out
}

fn rows_of(b: &DeviceBuffer, from: usize, rows: usize, per: usize) -> DeviceRange<'_> {
    b.range(from * per * 4, rows * per * 4).expect("slice")
}

fn q8_tolerance(values: &[f32]) -> f32 {
    // One code step of a 32-value block is amax / 127; half of it is the rounding bound.
    values
        .chunks(32)
        .map(|b| b.iter().fold(0f32, |a, v| a.max(v.abs())))
        .fold(0f32, f32::max)
        / 127.0
}

#[test]
fn fill_writes_the_value() {
    let Some(r) = rig("block_ops fill") else {
        return;
    };
    let buffer = r.zeros(37);
    r.run(BlockOp::fill(37, 2.5, whole(&buffer)).expect("op"));
    assert!(r.read(&buffer, 37).iter().all(|&v| v == 2.5));
}

/// The fused norm and quantize kernel at the widths Raon needs (576 is off the old 256 grid).
#[test]
fn the_shared_norm_takes_a_width_on_the_32_grid_at_ragged_rows() {
    let Some(r) = rig("add_rmsnorm_q8 width 576") else {
        return;
    };
    for (n, d) in [(1usize, 576usize), (7, 576), (3, 2560), (2, 32)] {
        let x = data(11 + n as u64, n * d, 1.0);
        let w = data(5, d, 1.0);
        let (xb, wb) = (r.up(&x), r.up(&w));
        let y = r.zeros(n * d);
        let q8 = r.zero_bytes(q8_1_bytes(d, n).expect("q8"));
        r.ctx
            .add_rmsnorm_q8(
                &r.stream,
                crate::kernels::cuda::resident::add_rmsnorm_q8::AddNormQ8Call {
                    n: d,
                    eps: 1e-5,
                    h: whole(&xb),
                    delta: None,
                    weight: whole(&wb),
                    norm_out: whole(&y),
                    q8: whole(&q8),
                    rows: n,
                },
            )
            .expect("norm");
        r.stream.synchronize().expect("drain");
        let mut want = Vec::new();
        for t in 0..n {
            let row = &x[t * d..(t + 1) * d];
            let scale = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-5).sqrt();
            want.extend(row.iter().zip(&w).map(|(v, w)| v * scale * w));
        }
        assert_close("norm f32", &r.read(&y, n * d), &want, 1e-5);
        let codes = dequant_q8(&testkit::read_bytes(&r.ctx, &q8, q8.bytes()), n, d);
        let tol = q8_tolerance(&want);
        assert!(
            codes.iter().zip(&want).all(|(a, b)| (a - b).abs() <= tol),
            "norm q8 rows differ beyond one code step"
        );
    }
}

#[test]
fn situ_and_gated_quant_match_the_host() {
    let Some(r) = rig("block_ops situ_quant") else {
        return;
    };
    let (rows, w, ld) = (7usize, 96usize, 224usize);
    let gate = data(21, rows * ld, 3.0);
    let up = data(22, rows * ld, 30.0);
    let (gb, ub) = (r.up(&gate), r.up(&up));
    let y = r.zeros(rows * w);
    let q8 = r.zero_bytes(q8_1_bytes(w, rows).expect("q8"));
    r.run(
        BlockOp::situ_quant(
            rows,
            w,
            ld,
            ld,
            (4.0, 25.0),
            whole(&gb),
            whole(&ub),
            RowOutputs {
                q8: Some(whole(&q8)),
                f32: Some(whole(&y)),
            },
        )
        .expect("op"),
    );
    let mut want = Vec::new();
    for t in 0..rows {
        for i in 0..w {
            let (g, u) = (gate[t * ld + i], up[t * ld + i]);
            want.push((g / 4.0).tanh() * 4.0 * sigmoid(g) * ((u / 25.0).tanh() * 25.0));
        }
    }
    assert_close("situ f32", &r.read(&y, rows * w), &want, 1e-5);
    let codes = dequant_q8(&testkit::read_bytes(&r.ctx, &q8, q8.bytes()), rows, w);
    let tol = q8_tolerance(&want);
    assert!(codes.iter().zip(&want).all(|(a, b)| (a - b).abs() <= tol));
    // The gated form, with and without the gate.
    let x = data(23, rows * w, 1.0);
    let g = data(24, rows * w, 2.0);
    let (xb, gb) = (r.up(&x), r.up(&g));
    let out = r.zeros(rows * w);
    r.run(
        BlockOp::gated_quant(
            rows,
            w,
            whole(&xb),
            Some(whole(&gb)),
            RowOutputs {
                q8: None,
                f32: Some(whole(&out)),
            },
        )
        .expect("op"),
    );
    let want: Vec<f32> = x.iter().zip(&g).map(|(x, g)| x * sigmoid(*g)).collect();
    assert_close("gated", &r.read(&out, rows * w), &want, 1e-5);
    r.run(
        BlockOp::gated_quant(
            rows,
            w,
            whole(&xb),
            None,
            RowOutputs {
                q8: None,
                f32: Some(whole(&out)),
            },
        )
        .expect("op"),
    );
    assert_close("plain", &r.read(&out, rows * w), &x, 1e-6);
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
        .collect()
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_mixed_residual_read_apply_and_mean_match_the_host() {
    let Some(r) = rig("block_ops hc") else { return };
    let (h, hc, mix) = (64usize, 4usize, 17usize);
    for n in [1usize, 4, 7] {
        let inp = data(31 + n as u64, n * hc * h, 1.0);
        let fn_w: Vec<f32> = data(32, mix * hc * h, 0.05)
            .into_iter()
            .map(|v| half::f16::from_f32(v).to_f32())
            .collect();
        let base = data(33, mix, 0.5);
        let scale = [0.7f32, 0.9, 0.3, 0.2];
        let (ib, wb) = (r.up(&inp), r.up_bytes(&f16_bytes(&fn_w)));
        let (bb, sb) = (r.up(&base), r.up(&scale));
        let (branch, post, comb) = (r.zeros(n * h), r.zeros(n * hc), r.zeros(n * 16));
        r.run(
            BlockOp::hc_read(
                n,
                h,
                1e-5,
                2.0,
                HcFnDtype::F16,
                whole(&ib),
                whole(&wb),
                whole(&bb),
                whole(&sb),
                whole(&branch),
                whole(&post),
                whole(&comb),
            )
            .expect("op"),
        );
        let (mut want_branch, mut want_post, mut want_comb) = (vec![], vec![], vec![]);
        for t in 0..n {
            let x = &inp[t * hc * h..(t + 1) * hc * h];
            let rms = (x.iter().map(|v| v * v).sum::<f32>() / (hc * h) as f32 + 1e-5).sqrt();
            let mixes: Vec<f32> = (0..mix)
                .map(|m| {
                    fn_w[m * hc * h..(m + 1) * hc * h]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        / rms
                })
                .collect();
            let pre: Vec<f32> = (0..hc)
                .map(|s| sigmoid(mixes[s] * scale[0] + base[s]))
                .collect();
            want_post
                .extend((0..hc).map(|s| 2.0 * sigmoid(mixes[hc + s] * scale[1] + base[hc + s])));
            let z = |j: usize, q: usize| mixes[8 + j * 3 + q] * scale[2] + base[8 + j * 3 + q];
            let helmert = |i: usize, j: usize| {
                let v = if i <= j {
                    1.0
                } else if i == j + 1 {
                    -((j + 1) as f32)
                } else {
                    0.0
                };
                v / (((j + 1) * (j + 2)) as f32).sqrt()
            };
            let mut e = [[0f32; 4]; 4];
            let mut rho = 0f32;
            for i in 0..4 {
                for xx in 0..4 {
                    for j in 0..3 {
                        for q in 0..3 {
                            e[i][xx] += helmert(xx, q) * z(j, q) * helmert(i, j);
                        }
                    }
                    let chart = 0.5 * if i == xx { 1.0 } else { 0.0 } + 0.125;
                    rho = rho.max(-e[i][xx] / chart);
                }
            }
            let rho = 1.0 + rho.max(0.0);
            let gamma = sigmoid(scale[3]);
            let mut c = [0f32; 16];
            for i in 0..4 {
                for xx in 0..4 {
                    let ident = if i == xx { 1.0 } else { 0.0 };
                    let phi = e[i][xx] / rho + 0.5 * ident + 0.125;
                    c[i + xx * 4] = ident + gamma * (phi - ident);
                }
            }
            want_comb.extend(c);
            want_branch.extend((0..h).map(|k| (0..hc).map(|s| x[s * h + k] * pre[s]).sum::<f32>()));
        }
        assert_close("branch", &r.read(&branch, n * h), &want_branch, 1e-4);
        assert_close("post", &r.read(&post, n * hc), &want_post, 1e-4);
        assert_close("comb", &r.read(&comb, n * 16), &want_comb, 1e-4);
        // apply: out[dst] = sum_src comb[dst + 4 src] inp[src] + post[dst] branch
        let out = r.zeros(n * hc * h);
        r.ctx
            .hyper_mix_apply(
                &r.stream,
                HyperMixApplyCall {
                    shape: HyperShape {
                        m: n,
                        branches: hc,
                        hidden: h,
                        rank: 1,
                    },
                    x: whole(&ib),
                    out: whole(&out),
                    mix: whole(&comb),
                    gate: whole(&post),
                    block: whole(&branch),
                },
            )
            .expect("mix apply");
        r.stream.synchronize().expect("drain");
        let mut want = vec![0f32; n * hc * h];
        for t in 0..n {
            for dst in 0..hc {
                for k in 0..h {
                    let mut acc = 0f32;
                    for src in 0..hc {
                        acc += inp[(t * hc + src) * h + k] * want_comb[t * 16 + dst + src * 4];
                    }
                    want[(t * hc + dst) * h + k] =
                        acc + want_branch[t * h + k] * want_post[t * hc + dst];
                }
            }
        }
        assert_close("apply", &r.read(&out, n * hc * h), &want, 1e-4);
        let mean = r.zeros(h);
        r.run(BlockOp::hc_mean(n - 1, h, whole(&ib), whole(&mean)).expect("op"));
        let row = n - 1;
        let want: Vec<f32> = (0..h)
            .map(|k| (0..hc).map(|s| inp[(row * hc + s) * h + k]).sum::<f32>() / 4.0)
            .collect();
        assert_close("mean", &r.read(&mean, h), &want, 1e-6);
    }
}

impl Rig {
    fn up_bytes(&self, bytes: &[u8]) -> DeviceBuffer {
        self.ctx.upload(bytes).expect("upload")
    }
}

#[test]
fn the_packed_delta_scan_matches_the_host_and_carries_its_state_between_calls() {
    let Some(r) = rig("block_ops rda_pack and the shared scan") else {
        return;
    };
    let (heads, hd, n) = (3usize, 128usize, 7usize);
    let width = heads * hd;
    let q = data(41, n * width, 1.0);
    let k = data(42, n * width, 1.0);
    let v = data(43, n * width, 1.0);
    let g1 = data(44, n * width, 0.5);
    let dt = data(45, width, 0.3);
    let a = [0.4f32, 0.8, 1.2];
    let beta = data(46, n * heads, 1.0);
    let delta = data(47, n * heads, 1.0);
    let norm_w = data(48, hd, 1.0);
    let g2 = data(49, n * width, 1.0);
    let bufs: Vec<DeviceBuffer> = [&q, &k, &v, &g1, &dt, &a[..], &beta, &delta, &norm_w, &g2]
        .iter()
        .map(|d| r.up(d))
        .collect();
    // The conv rows as the scan reads them, `[q | k | v]` per token; the op scales `v` in place.
    let rows_qkv: Vec<f32> = (0..n)
        .flat_map(|t| [&q, &k, &v].map(|part| part[t * width..(t + 1) * width].to_vec()))
        .flatten()
        .collect();
    let packed_qkv = r.up(&rows_qkv);
    let packed_decay = r.zeros(n * width);
    let packed_proj = r.zeros(n * (width + heads));
    let host_scan = |from: usize, to: usize, state: &mut Vec<f32>| -> Vec<f32> {
        let mut out = vec![0f32; (to - from) * width];
        for head in 0..heads {
            let s = &mut state[head * hd * hd..(head + 1) * hd * hd]; // s[w * hd + u]
            for t in from..to {
                let col =
                    |buf: &[f32]| buf[t * width + head * hd..t * width + (head + 1) * hd].to_vec();
                let (mut qv, mut kv) = (col(&q), col(&k));
                for x in [&mut qv, &mut kv] {
                    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                    x.iter_mut().for_each(|v| *v /= norm);
                }
                let bi = beta[t * heads + head];
                let de = bi + delta[t * heads + head];
                let sp = |x: f32| if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                let fold = (sp(-bi) - sp(-de)).exp();
                let bscan = sigmoid(bi);
                let mut o = vec![0f32; hd];
                for w in 0..hd {
                    let mut sk = 0f32;
                    for u in 0..hd {
                        let raw = (g1[t * width + head * hd + u] + dt[head * hd + u]) * a[head];
                        s[w * hd + u] *= (-5.0 * sigmoid(-raw)).exp();
                        sk += s[w * hd + u] * kv[u];
                    }
                    let dw = (v[t * width + head * hd + w] * fold - sk) * bscan;
                    let mut acc = 0f32;
                    for u in 0..hd {
                        s[w * hd + u] += kv[u] * dw;
                        acc += s[w * hd + u] * qv[u];
                    }
                    o[w] = acc / (hd as f32).sqrt();
                }
                let rn = 1.0 / (o.iter().map(|v| v * v).sum::<f32>() / hd as f32 + 1e-5).sqrt();
                for w in 0..hd {
                    out[(t - from) * width + head * hd + w] =
                        o[w] * rn * norm_w[w] * sigmoid(g2[t * width + head * hd + w]);
                }
            }
        }
        out
    };
    let state = r.zeros(heads * hd * hd);
    let out = r.zeros(n * width);
    let mut host_state = vec![0f32; heads * hd * hd];
    // Two calls (3 rows, then 4 rows) against one host pass: the state carries over.
    for (from, to) in [(0usize, 3usize), (3, n)] {
        let rows = to - from;
        let slice = |b, per: usize| rows_of(b, from, rows, per);
        r.run(
            BlockOp::rda_pack(
                rows,
                heads,
                hd,
                -5.0,
                RdaInputs {
                    g1: slice(&bufs[3], width),
                    dt_bias: whole(&bufs[4]),
                    a: whole(&bufs[5]),
                    beta: slice(&bufs[6], heads),
                    delta: slice(&bufs[7], heads),
                    g2: slice(&bufs[9], width),
                },
                RdaPacked {
                    qkv: rows_of(&packed_qkv, from, rows, 3 * width),
                    decay: rows_of(&packed_decay, from, rows, width),
                    proj: rows_of(&packed_proj, from, rows, width + heads),
                },
            )
            .expect("op"),
        );
        r.ctx
            .gdn_scan_seq_channel_decay(
                &r.stream,
                GdnChannelScanCall {
                    shape: ScanShape {
                        m: rows,
                        p0: 0,
                        ctx_tokens: rows,
                        n_k_heads: heads,
                        n_v_heads: heads,
                        head_dim: hd,
                        conv_ld: 3 * width,
                        ld: width + heads,
                        z_off: 0,
                        beta_off: width,
                        alpha_off: width,
                    },
                    eps: GDN_SCAN_EPS,
                    norm_eps: 1e-5,
                    conv: rows_of(&packed_qkv, from, rows, 3 * width),
                    proj: rows_of(&packed_proj, from, rows, width + heads),
                    decay: rows_of(&packed_decay, from, rows, width),
                    norm_w: whole(&bufs[8]),
                    state: whole(&state),
                    o_out: out.range(from * width * 4, rows * width * 4).expect("out"),
                    status: None,
                },
                GdnForm {
                    key_heads: GdnKeyHeads::Tiled,
                    l2: GdnL2::Ggml,
                    gate: GdnGate::Sigmoid,
                },
            )
            .expect("shared scan");
        r.stream.synchronize().expect("drain");
        let want = host_scan(from, to, &mut host_state);
        assert_close(
            "scan",
            &r.read(&out, n * width)[from * width..to * width],
            &want,
            2e-3,
        );
    }
}

#[test]
fn the_latent_attention_matches_the_host_with_split_keys() {
    let Some(r) = rig("block_ops mla") else {
        return;
    };
    let (heads, nope, rope, rank) = (8usize, 128usize, 64usize, 512usize);
    let (n, pos0, cells) = (3usize, 300usize, 320usize);
    let shape = MlaShape {
        n,
        heads,
        nope,
        rope,
        rank,
    };
    let qb = data(51, n * heads * (nope + rope), 1.0);
    let wk_b = data(52, heads * rank * nope, 0.1);
    let kv = data(53, n * (rank + rope), 1.0);
    let norm_w = data(54, rank, 1.0);
    let (qbb, wkb, kvb, nwb) = (r.up(&qb), r.up(&wk_b), r.up(&kv), r.up(&norm_w));
    let qeff = r.zeros(n * heads * (rank + rope));
    r.run(BlockOp::mla_q_absorb(shape, whole(&qbb), whole(&wkb), whole(&qeff)).expect("op"));
    let got = r.read(&qeff, n * heads * (rank + rope));
    let mut want = Vec::new();
    for t in 0..n {
        for h in 0..heads {
            let q = &qb[(t * heads + h) * (nope + rope)..(t * heads + h + 1) * (nope + rope)];
            want.extend((0..rank).map(|c| {
                (0..nope)
                    .map(|d| wk_b[(h * rank + c) * nope + d] * q[d])
                    .sum::<f32>()
            }));
            want.extend(&q[nope..]);
        }
    }
    assert_close("q absorb", &got, &want, 1e-4);
    // The cache holds earlier positions filled with random latents; the op appends rows 300..302.
    let history = data(55, pos0 * (rank + rope), 1.0);
    let mut cache_values = history.clone();
    cache_values.extend(vec![0f32; (cells - pos0) * (rank + rope)]);
    let cache = r.up_bytes(&f16_bytes(&cache_values));
    r.run(
        BlockOp::mla_kv_prep(
            n,
            rank,
            rope,
            pos0,
            cells,
            1e-6,
            whole(&kvb),
            whole(&nwb),
            whole(&cache),
        )
        .expect("op"),
    );
    let raw = testkit::read_bytes(&r.ctx, &cache, cache.bytes());
    let rows: Vec<f32> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_le_bytes(*c).to_f32())
        .collect();
    let round = |v: f32| half::f16::from_f32(v).to_f32();
    let mut keys: Vec<Vec<f32>> = (0..pos0)
        .map(|p| {
            history[p * (rank + rope)..(p + 1) * (rank + rope)]
                .iter()
                .map(|&v| round(v))
                .collect()
        })
        .collect();
    for t in 0..n {
        let row = &kv[t * (rank + rope)..(t + 1) * (rank + rope)];
        let scale =
            1.0 / (row[..rank].iter().map(|v| v * v).sum::<f32>() / rank as f32 + 1e-6).sqrt();
        let mut key: Vec<f32> = (0..rank)
            .map(|i| round(row[i] * scale * norm_w[i]))
            .collect();
        key.extend(row[rank..].iter().map(|&v| round(v)));
        let at = (pos0 + t) * (rank + rope);
        assert_close("cache row", &rows[at..at + rank + rope], &key, 1e-3);
        keys.push(key);
    }
    // Attention over two splits of 160 keys; compare the combined mix.
    let (splits, per_split) = (2usize, 160usize);
    let part = r.zeros(n * (heads / 8) * splits * 8 * (rank + 4));
    let scale = 1.0 / 192f32.sqrt();
    r.run(
        BlockOp::mla_attn(
            shape,
            pos0,
            splits,
            per_split,
            scale,
            whole(&qeff),
            whole(&cache),
            whole(&part),
        )
        .expect("op"),
    );
    let mix = r.zeros(n * heads * rank);
    r.run(BlockOp::mla_reduce(n, heads, rank, splits, whole(&part), whole(&mix)).expect("op"));
    let got = r.read(&mix, n * heads * rank);
    let qe = r.read(&qeff, n * heads * (rank + rope));
    let mut want = Vec::new();
    for t in 0..n {
        let visible = pos0 + t + 1;
        for h in 0..heads {
            let q = &qe[(t * heads + h) * (rank + rope)..(t * heads + h + 1) * (rank + rope)];
            let scores: Vec<f32> = keys[..visible]
                .iter()
                .map(|k| k.iter().zip(q.iter()).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
            let total: f32 = exps.iter().sum();
            for c in 0..rank {
                want.push(
                    exps.iter()
                        .zip(&keys[..visible])
                        .map(|(p, k)| p * k[c])
                        .sum::<f32>()
                        / total,
                );
            }
        }
    }
    assert_close("mix", &got, &want, 2e-3);
    // Projection through wv_b.
    let v_dim = 128usize;
    let wv_b = data(56, heads * v_dim * rank, 0.1);
    let (wvb, out) = (r.up(&wv_b), r.zeros(n * heads * v_dim));
    r.run(
        BlockOp::mla_project(n, heads, rank, v_dim, whole(&mix), whole(&wvb), whole(&out))
            .expect("op"),
    );
    let mut want = Vec::new();
    for t in 0..n {
        for h in 0..heads {
            let m = &got[(t * heads + h) * rank..(t * heads + h + 1) * rank];
            want.extend((0..v_dim).map(|v| {
                (0..rank)
                    .map(|c| wv_b[(h * v_dim + v) * rank + c] * m[c])
                    .sum::<f32>()
            }));
        }
    }
    assert_close("project", &r.read(&out, n * heads * v_dim), &want, 1e-4);
}

/// Compares the chunk score against the row score over the same queries and cache. The test covers
/// a ragged chunk (a last query tile of five rows), two head groups, and a chunk that starts at
/// position zero. It also covers three key splits of which the last ends inside a tile.
#[test]
fn the_chunk_latent_score_matches_the_row_score() {
    let Some(r) = rig("block_ops mla chunk score") else {
        return;
    };
    let (heads, rope, rank) = (16usize, 64usize, 512usize);
    let scale = 1.0 / 192f32.sqrt();
    for (n, pos0, splits, per_split) in [(21usize, 300usize, 3usize, 128usize), (37, 0, 1, 64)] {
        let shape = MlaShape {
            n,
            heads,
            nope: 128,
            rope,
            rank,
        };
        let keys = pos0 + n;
        let qeff = r.up(&data(71 + n as u64, n * heads * (rank + rope), 1.0));
        let cache = r.up_bytes(&f16_bytes(&data(72 + n as u64, keys * (rank + rope), 1.0)));
        let cells = n * (heads / 8) * splits * 8 * (rank + 4);
        let mut mixes = Vec::new();
        for chunk in [false, true] {
            // Stale partials must not survive: every cell a reduce reads is written.
            let part = r.up(&vec![f32::NAN; cells]);
            let op = if chunk {
                BlockOp::mla_attn_chunk
            } else {
                BlockOp::mla_attn
            };
            r.run(
                op(
                    shape,
                    pos0,
                    splits,
                    per_split,
                    scale,
                    whole(&qeff),
                    whole(&cache),
                    whole(&part),
                )
                .expect("op"),
            );
            let mix = r.zeros(n * heads * rank);
            r.run(
                BlockOp::mla_reduce(n, heads, rank, splits, whole(&part), whole(&mix)).expect("op"),
            );
            mixes.push(r.read(&mix, n * heads * rank));
        }
        assert!(
            mixes[1].iter().all(|v| v.is_finite()),
            "chunk mix is finite"
        );
        assert_close("chunk mix", &mixes[1], &mixes[0], 5e-3);
    }
}

#[test]
fn the_shared_sigmoid_select_ranks_by_score_plus_bias_and_weights_the_scores() {
    let Some(r) = rig("router sigmoid select with a bias") else {
        return;
    };
    use crate::kernels::cuda::resident::router::{
        RouterShape, RouterSigmoidBias, RouterSigmoidCall,
    };
    let (e, k) = (16usize, 4usize);
    for n in [1usize, 4, 7] {
        let logits = data(61 + n as u64, n * e, 2.0);
        let bias = data(63, e, 0.5);
        let (lb, bb) = (r.up(&logits), r.up(&bias));
        let ids = r.zero_bytes(n * k * 4);
        let weights = r.zeros(n * k);
        let status = r.zero_bytes(4);
        r.ctx
            .router_sigmoid_select_rows(
                &r.stream,
                RouterSigmoidCall {
                    shape: RouterShape {
                        m: n,
                        hidden: 256,
                        n_expert: e,
                        top_k: k,
                    },
                    logits: whole(&lb),
                    ids: whole(&ids),
                    weights: whole(&weights),
                    status: whole(&status),
                    bias: Some(RouterSigmoidBias::KernelRounded(whole(&bb))),
                },
            )
            .expect("select");
        r.stream.synchronize().expect("drain");
        let got_ids: Vec<i32> = testkit::read_bytes(&r.ctx, &ids, n * k * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let got_w = r.read(&weights, n * k);
        for t in 0..n {
            let probs: Vec<f32> = (0..e).map(|ex| sigmoid(logits[t * e + ex])).collect();
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &b| {
                (probs[b] + bias[b])
                    .total_cmp(&(probs[a] + bias[a]))
                    .then(a.cmp(&b))
            });
            let picked = &order[..k];
            let total: f32 = picked.iter().map(|&i| probs[i]).sum();
            for (slot, &ex) in picked.iter().enumerate() {
                assert_eq!(got_ids[t * k + slot], ex as i32, "token {t} slot {slot}");
                assert!((got_w[t * k + slot] - probs[ex] / total).abs() < 1e-5);
            }
        }
        // Without a bias the same call ranks by the scores.
        r.ctx
            .router_sigmoid_select_rows(
                &r.stream,
                RouterSigmoidCall {
                    shape: RouterShape {
                        m: n,
                        hidden: 256,
                        n_expert: e,
                        top_k: k,
                    },
                    logits: whole(&lb),
                    ids: whole(&ids),
                    weights: whole(&weights),
                    status: whole(&status),
                    bias: None,
                },
            )
            .expect("select without bias");
        r.stream.synchronize().expect("drain");
        let plain: Vec<i32> = testkit::read_bytes(&r.ctx, &ids, n * k * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        for t in 0..n {
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &b| {
                logits[t * e + b]
                    .total_cmp(&logits[t * e + a])
                    .then(a.cmp(&b))
            });
            assert_eq!(
                &plain[t * k..(t + 1) * k],
                &order[..k].iter().map(|&i| i as i32).collect::<Vec<_>>()[..]
            );
        }
    }
}

#[test]
fn refusals_name_the_slot() {
    let Some(r) = rig("block_ops refusals") else {
        return;
    };
    let small = r.zeros(4);
    let err = r
        .ctx
        .block_op(
            &r.stream,
            BlockOp::fill(64, 1.0, whole(&small)).expect("op"),
        )
        .expect_err("short range refused");
    assert!(matches!(err, crate::EngError::BadRequest(_)), "{err:?}");
}

/// With an identity matrix the mixing apply writes the bits of the in-place apply that the
/// Flash-Next step uses.
#[test]
fn the_mixing_apply_with_an_identity_matrix_is_the_in_place_apply() {
    let Some(r) = rig("hyper mix apply identity") else {
        return;
    };
    let (m, b, h) = (7usize, 4usize, 96usize);
    let x = data(71, m * b * h, 1.0);
    let gate = data(72, m * b, 1.0);
    let block = data(73, m * h, 1.0);
    let identity: Vec<f32> = (0..m * b * b)
        .map(|i| {
            if (i % (b * b)) % (b + 1) == 0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let (xb, gb, bb, mb) = (r.up(&x), r.up(&gate), r.up(&block), r.up(&identity));
    let shape = HyperShape {
        m,
        branches: b,
        hidden: h,
        rank: 1,
    };
    let out = r.zeros(m * b * h);
    r.ctx
        .hyper_mix_apply(
            &r.stream,
            HyperMixApplyCall {
                shape,
                x: whole(&xb),
                out: whole(&out),
                mix: whole(&mb),
                gate: whole(&gb),
                block: whole(&bb),
            },
        )
        .expect("mix apply");
    r.ctx
        .hyper_apply(
            &r.stream,
            HyperApplyCall {
                shape,
                x: whole(&xb),
                gate: whole(&gb),
                block: whole(&bb),
            },
        )
        .expect("apply");
    r.stream.synchronize().expect("drain");
    let (mixed, in_place) = (r.read(&out, m * b * h), r.read(&xb, m * b * h));
    assert!(
        mixed
            .iter()
            .zip(&in_place)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the two applies differ"
    );
}

#[test]
fn the_stream_broadcast_copies_each_row_into_every_stream_bit_for_bit() {
    let Some(r) = rig("block_ops hc_broadcast") else {
        return;
    };
    let (n, streams, h) = (7usize, 4usize, 300usize);
    let mut src = data(81, n * h, 2.0);
    // Include signed zero and subnormal bit patterns to check a bitwise copy.
    src[0] = -0.0;
    src[h + 1] = f32::from_bits(1);
    let sb = r.up(&src);
    let dst = r.zeros(n * streams * h);
    r.run(BlockOp::hc_broadcast(n, streams, h, whole(&sb), whole(&dst)).expect("op"));
    let got = r.read(&dst, n * streams * h);
    for t in 0..n {
        let row = &src[t * h..(t + 1) * h];
        for s in 0..streams {
            let at = (t * streams + s) * h;
            assert!(
                got[at..at + h]
                    .iter()
                    .zip(row)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {t} stream {s} differs"
            );
        }
    }
}

/// Compares the single-row shared-KV decode score against the row score for both host and device
/// positions. Those positions include empty splits at small depth and multi-tile splits at depth.
/// The test also compares device-pos KV prep against host-pos KV prep.
#[test]
fn the_decode_latent_score_and_step_kv_prep_match_the_row_path() {
    let Some(r) = rig("block_ops mla decode score") else {
        return;
    };
    let (rope, rank) = (64usize, 512usize);
    let scale = 1.0 / 192f32.sqrt();
    // Device-pos KV prep equals host-pos KV prep bit for bit.
    let kv = r.up(&data(90, rank + rope, 1.0));
    let nw = r.up(&data(91, rank, 1.0));
    let cells = 64usize;
    let cache_host = r.zero_bytes(cells * (rank + rope) * 2);
    let cache_step = r.zero_bytes(cells * (rank + rope) * 2);
    let pos_val = 19i32;
    let pos_buf = r.up_bytes(&pos_val.to_le_bytes());
    r.run(
        BlockOp::mla_kv_prep(
            1,
            rank,
            rope,
            pos_val as usize,
            cells,
            1e-6,
            whole(&kv),
            whole(&nw),
            whole(&cache_host),
        )
        .expect("prep host"),
    );
    r.run(
        BlockOp::mla_kv_prep_step(
            rank,
            rope,
            cells,
            1e-6,
            whole(&kv),
            whole(&nw),
            whole(&cache_step),
            whole(&pos_buf),
        )
        .expect("prep step"),
    );
    assert_eq!(
        testkit::read_bytes(&r.ctx, &cache_host, cache_host.bytes()),
        testkit::read_bytes(&r.ctx, &cache_step, cache_step.bytes()),
        "step kv prep differs from host kv prep"
    );
    for (heads, pos, splits, use_dev_pos) in [
        (8usize, 7usize, 16usize, true),
        (16, 300, 32, false),
        (40, 1500, 16, true),
        (40, 1500, 64, true),
        (40, 1500, 128, true),
        (64, 128, 16, true),
        (64, 4100, 128, true),
        (72, 200, 16, true),
    ] {
        let shape = MlaShape {
            n: 1,
            heads,
            nope: 128,
            rope,
            rank,
        };
        let keys = pos + 1;
        let qeff = r.up(&data(92 + heads as u64, heads * (rank + rope), 1.0));
        let cache = r.up_bytes(&f16_bytes(&data(
            93 + pos as u64,
            (keys + 16) * (rank + rope),
            1.0,
        )));
        let ref_splits = keys.div_ceil(128).clamp(1, 32);
        let ref_kps = keys.div_ceil(ref_splits).div_ceil(32) * 32;
        let part_ref = r.up(&vec![f32::NAN; (heads / 8) * ref_splits * 8 * (rank + 4)]);
        r.run(
            BlockOp::mla_attn(
                shape,
                pos,
                ref_splits,
                ref_kps,
                scale,
                whole(&qeff),
                cache.range(0, keys * (rank + rope) * 2).expect("cache"),
                whole(&part_ref),
            )
            .expect("ref"),
        );
        let mix_ref = r.zeros(heads * rank);
        r.run(
            BlockOp::mla_reduce(
                1,
                heads,
                rank,
                ref_splits,
                whole(&part_ref),
                whole(&mix_ref),
            )
            .expect("reduce ref"),
        );
        let part_dec = r.up(&vec![f32::NAN; (heads / 8) * splits * 8 * (rank + 4)]);
        let dev_pos = r.up_bytes(&(pos as i32).to_le_bytes());
        r.run(
            BlockOp::mla_attn_decode(
                shape,
                splits,
                pos,
                keys + 16,
                scale,
                whole(&qeff),
                whole(&cache),
                whole(&part_dec),
                use_dev_pos.then(|| whole(&dev_pos)),
            )
            .expect("decode"),
        );
        let mix_dec = r.zeros(heads * rank);
        r.run(
            BlockOp::mla_reduce(1, heads, rank, splits, whole(&part_dec), whole(&mix_dec))
                .expect("reduce dec"),
        );
        let got = r.read(&mix_dec, heads * rank);
        let want = r.read(&mix_ref, heads * rank);
        assert!(got.iter().all(|v| v.is_finite()), "decode mix is finite");
        assert_close("decode mix", &got, &want, 5e-3);
    }
    // An all-NaN trailing split must propagate NaN through mla_reduce rather than be dropped.
    let (heads, pos, splits) = (8usize, 32usize, 2usize);
    let shape = MlaShape {
        n: 1,
        heads,
        nope: 128,
        rope,
        rank,
    };
    let keys = pos + 1;
    let qeff = r.up(&data(99, heads * (rank + rope), 0.5));
    let mut cache_vals = data(100, keys * (rank + rope), 0.5);
    for v in &mut cache_vals[32 * (rank + rope)..] {
        *v = f32::NAN;
    }
    let cache = r.up_bytes(&f16_bytes(&cache_vals));
    let part = r.zeros((heads / 8) * splits * 8 * (rank + 4));
    r.run(
        BlockOp::mla_attn_decode(
            shape,
            splits,
            pos,
            keys,
            scale,
            whole(&qeff),
            whole(&cache),
            whole(&part),
            None,
        )
        .expect("decode nan"),
    );
    let mix = r.zeros(heads * rank);
    r.run(BlockOp::mla_reduce(1, heads, rank, splits, whole(&part), whole(&mix)).expect("reduce"));
    assert!(
        r.read(&mix, heads * rank).iter().all(|v| v.is_nan()),
        "all-NaN split must propagate NaN through mla_reduce"
    );
}

/// Batched f16 tensor-core GEMM against the host f32 reference across aligned, Raon-like,
/// cols%4==0 && cols%8!=0, ragged odd, and 4-byte-only-aligned sub-slice shapes.
#[test]
fn the_f16_gemm_matches_the_host_across_aligned_and_ragged_shapes() {
    let Some(r) = rig("block_ops f16 gemm") else {
        return;
    };
    for (n, rows, cols, offset_floats) in [
        (64usize, 64usize, 256usize, 0usize),
        (37, 40, 256, 0),
        (32, 48, 36, 0),
        (19, 35, 77, 0),
        (5, 7, 13, 0),
        (33, 33, 64, 1),
    ] {
        let x_host = data(101 + n as u64 + cols as u64, n * cols, 0.5);
        let w_raw = data(102 + rows as u64 + cols as u64, rows * cols, 0.5);
        let w_f16: Vec<f32> = w_raw
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let mut x_pad = vec![0f32; offset_floats];
        x_pad.extend_from_slice(&x_host);
        let mut w_pad = vec![0f32; offset_floats * 2];
        w_pad.extend_from_slice(&w_raw);
        let x_dev = r.up(&x_pad);
        let w_dev = r.up_bytes(&f16_bytes(&w_pad));
        let y_dev = r.up(&vec![f32::NAN; n * rows]);
        r.run(
            BlockOp::f16_gemm(
                n,
                rows,
                cols,
                x_dev.range(offset_floats * 4, n * cols * 4).expect("x"),
                w_dev.range(offset_floats * 4, rows * cols * 2).expect("w"),
                whole(&y_dev),
            )
            .expect("f16_gemm"),
        );
        let got = r.read(&y_dev, n * rows);
        let mut want = Vec::with_capacity(n * rows);
        for t in 0..n {
            let xr = &x_host[t * cols..(t + 1) * cols];
            for row in 0..rows {
                let wr = &w_f16[row * cols..(row + 1) * cols];
                let sum: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                want.push(sum);
            }
        }
        assert!(got.iter().all(|v| v.is_finite()), "f16_gemm output finite");
        // x rounds to f16 on load into shared memory (~1e-3 relative per product over cols).
        assert_close("f16_gemm", &got, &want, 2e-2);
    }
}

/// Compares batched tf32 tensor-core MLA absorb and project against the scalar row ops. The test
/// covers full aligned chunks, ragged token counts, odd multi-tile head value widths,
/// and 4B-aligned slices.
#[test]
fn the_chunk_latent_absorb_and_project_match_the_row_path() {
    let Some(r) = rig("block_ops mla chunk gemm") else {
        return;
    };
    let (nope, rope, rank) = (128usize, 64usize, 512usize);
    for (n, heads, v_dim, offset_floats) in [
        (64usize, 16usize, 128usize, 0usize),
        (37, 8, 128, 0),
        (19, 4, 13, 0),
        (19, 4, 77, 1),
    ] {
        let shape = MlaShape {
            n,
            heads,
            nope,
            rope,
            rank,
        };
        let qb_vals = data(
            111 + n as u64 + v_dim as u64,
            n * heads * (nope + rope),
            0.5,
        );
        let mut qb_pad = vec![0f32; offset_floats];
        qb_pad.extend_from_slice(&qb_vals);
        let qb = r.up(&qb_pad);
        let wk = r.up(&data(112 + heads as u64, heads * rank * nope, 0.25));
        let qeff_ref = r.up(&vec![f32::NAN; n * heads * (rank + rope)]);
        let qeff_tc = r.up(&vec![f32::NAN; offset_floats + n * heads * (rank + rope)]);
        let qb_range = qb
            .range(offset_floats * 4, n * heads * (nope + rope) * 4)
            .expect("qb");
        let qeff_tc_range = qeff_tc
            .range(offset_floats * 4, n * heads * (rank + rope) * 4)
            .expect("qeff");
        r.run(
            BlockOp::mla_q_absorb(shape, qb_range, whole(&wk), whole(&qeff_ref))
                .expect("absorb ref"),
        );
        r.run(
            BlockOp::mla_q_absorb_chunk(shape, qb_range, whole(&wk), qeff_tc_range)
                .expect("absorb chunk"),
        );
        let got_q =
            r.read(&qeff_tc, offset_floats + n * heads * (rank + rope))[offset_floats..].to_vec();
        let want_q = r.read(&qeff_ref, n * heads * (rank + rope));
        assert!(got_q.iter().all(|v| v.is_finite()), "absorb chunk finite");
        assert_close("mla_q_absorb_chunk", &got_q, &want_q, 2e-2);
        // The trailing rope lanes are copied bit-for-bit.
        for t in 0..n {
            for h in 0..heads {
                let off = (t * heads + h) * (rank + rope) + rank;
                for j in 0..rope {
                    assert_eq!(
                        got_q[off + j].to_bits(),
                        want_q[off + j].to_bits(),
                        "rope bits mismatch at t={t} h={h} j={j}"
                    );
                }
            }
        }

        let mix = r.up(&data(113 + n as u64, n * heads * rank, 0.5));
        let wv = r.up(&data(114 + v_dim as u64, heads * v_dim * rank, 0.25));
        let out_ref = r.up(&vec![f32::NAN; n * heads * v_dim]);
        let out_tc = r.up(&vec![f32::NAN; n * heads * v_dim]);
        r.run(
            BlockOp::mla_project(
                n,
                heads,
                rank,
                v_dim,
                whole(&mix),
                whole(&wv),
                whole(&out_ref),
            )
            .expect("project ref"),
        );
        r.run(
            BlockOp::mla_project_chunk(
                n,
                heads,
                rank,
                v_dim,
                whole(&mix),
                whole(&wv),
                whole(&out_tc),
            )
            .expect("project chunk"),
        );
        let got_o = r.read(&out_tc, n * heads * v_dim);
        let want_o = r.read(&out_ref, n * heads * v_dim);
        assert!(got_o.iter().all(|v| v.is_finite()), "project chunk finite");
        assert_close("mla_project_chunk", &got_o, &want_o, 2e-2);
    }
}

/// Compares tiled unabsorbed latent KV expansion and FlashAttention against the absorbed row path.
/// It covers single-tile and multi-tile non-aligned causal schedules. Future cache rows are
/// NaN-poisoned, and output/state buffers are NaN-initialized.
#[test]
fn the_unabsorbed_latent_expand_and_attention_match_the_absorbed_path() {
    let Some(r) = rig("block_ops mla unabsorbed") else {
        return;
    };
    let (nope, rope, rank, v_dim) = (128usize, 64usize, 512usize, 128usize);
    let row = rank + rope;
    let scale = 1.0f32 / ((nope + rope) as f32).sqrt();
    for (n, pos0, heads, tile_keys, q_scale) in [
        (17usize, 0usize, 8usize, 64usize, 0.35f32),
        (135, 37, 16, 64, 0.35),
        (65, 0, 8, 32, 0.35),
        // Multi-M-tile expand (k_len > 64, gridDim.y = 2 with partial second tile) and
        // larger score magnitude to exercise online-softmax max rescaling across tiles.
        (100, 37, 8, 96, 1.2),
    ] {
        let total_keys = pos0 + n;
        let cells = total_keys + 32;
        let shape = MlaShape {
            n,
            heads,
            nope,
            rope,
            rank,
        };
        let qb = r.up(&data(201 + n as u64, n * heads * (nope + rope), q_scale));
        let wk = r.up(&data(202 + heads as u64, heads * rank * nope, 0.12));
        let wv = r.up(&data(203 + heads as u64, heads * v_dim * rank, 0.12));

        // Fill active cache rows with finite f16 values and trailing rows with f16 NaN.
        let mut cache_bytes = f16_bytes(&data(204 + pos0 as u64, total_keys * row, 0.4));
        cache_bytes.extend(0x7E00u16.to_le_bytes().repeat((cells - total_keys) * row));
        let cache = r.up_bytes(&cache_bytes);

        // Reference: absorbed exact-f32 row path.
        let qeff = r.zeros(n * heads * row);
        let splits = 1usize;
        let kps = total_keys.next_multiple_of(32);
        let part = r.zeros(n * (heads / MLA_GROUP) * splits * MLA_GROUP * (rank + 4));
        let mix = r.zeros(n * heads * rank);
        let out_ref = r.zeros(n * heads * v_dim);
        r.run(BlockOp::mla_q_absorb(shape, whole(&qb), whole(&wk), whole(&qeff)).expect("absorb"));
        r.run(
            BlockOp::mla_attn(
                shape,
                pos0,
                splits,
                kps,
                scale,
                whole(&qeff),
                whole(&cache),
                whole(&part),
            )
            .expect("attn"),
        );
        r.run(
            BlockOp::mla_reduce(n, heads, rank, splits, whole(&part), whole(&mix)).expect("reduce"),
        );
        r.run(
            BlockOp::mla_project(
                n,
                heads,
                rank,
                v_dim,
                whole(&mix),
                whole(&wv),
                whole(&out_ref),
            )
            .expect("project"),
        );
        let want = r.read(&out_ref, n * heads * v_dim);

        // Candidate: tiled unabsorbed expand + attention with NaN-poisoned tile/output/ml buffers.
        let k_buf = r.up_bytes(&0x7E00u16.to_le_bytes().repeat(heads * tile_keys * nope));
        let v_buf = r.up_bytes(&0x7E00u16.to_le_bytes().repeat(heads * tile_keys * v_dim));
        let out_unab = r.up(&vec![f32::NAN; n * heads * v_dim]);
        let ml = r.up(&vec![f32::NAN; n * heads * 2]);
        let mut k_base = 0;
        while k_base < total_keys {
            let k_len = tile_keys.min(total_keys - k_base);
            let k_tile = k_buf.range(0, heads * k_len * nope * 2).expect("k_tile");
            let v_tile = v_buf.range(0, heads * k_len * v_dim * 2).expect("v_tile");
            r.run(
                BlockOp::mla_kv_expand(
                    k_len,
                    heads,
                    rank,
                    rope,
                    nope,
                    k_base,
                    true,
                    whole(&cache),
                    whole(&wk),
                    k_tile,
                )
                .expect("expand k"),
            );
            r.run(
                BlockOp::mla_kv_expand(
                    k_len,
                    heads,
                    rank,
                    rope,
                    v_dim,
                    k_base,
                    false,
                    whole(&cache),
                    whole(&wv),
                    v_tile,
                )
                .expect("expand v"),
            );
            r.run(
                BlockOp::mla_attn_unabsorbed(
                    shape,
                    v_dim,
                    (pos0, k_base, k_len),
                    scale,
                    [whole(&qb), k_tile, whole(&cache), v_tile],
                    whole(&out_unab),
                    whole(&ml),
                )
                .expect("unabsorbed attn"),
            );
            k_base += k_len;
        }
        let got = r.read(&out_unab, n * heads * v_dim);
        assert!(
            got.iter().all(|v| v.is_finite()),
            "unabsorbed output finite (n={n} pos0={pos0})"
        );
        assert_close("mla_unabsorbed", &got, &want, 2e-2);
    }

    // Argument refusals: misaligned tile output and k_base >= pos0 + n must be rejected.
    let shape = MlaShape {
        n: 8,
        heads: 8,
        nope,
        rope,
        rank,
    };
    let qb = r.zeros(8 * 8 * (nope + rope));
    let wk = r.zeros(8 * rank * nope);
    let cache = r.zero_bytes(32 * row * 2);
    let k_buf = r.zero_bytes(8 * 32 * nope * 2 + 16);
    let v_buf = r.zero_bytes(8 * 32 * v_dim * 2);
    let out = r.zeros(8 * 8 * v_dim);
    let ml = r.zeros(8 * 8 * 2);
    assert!(
        r.ctx
            .block_op(
                &r.stream,
                BlockOp::mla_kv_expand(
                    8,
                    8,
                    rank,
                    rope,
                    nope,
                    0,
                    true,
                    whole(&cache),
                    whole(&wk),
                    k_buf.range(4, 8 * 8 * nope * 2).expect("misaligned"),
                )
                .expect("build op"),
            )
            .is_err(),
        "misaligned mla_kv_expand output should be refused"
    );
    assert!(
        r.ctx
            .block_op(
                &r.stream,
                BlockOp::mla_attn_unabsorbed(
                    shape,
                    v_dim,
                    (0, 8, 8),
                    scale,
                    [
                        whole(&qb),
                        k_buf.range(0, 8 * 8 * nope * 2).expect("k"),
                        whole(&cache),
                        v_buf.range(0, 8 * 8 * v_dim * 2).expect("v"),
                    ],
                    whole(&out),
                    whole(&ml),
                )
                .expect("build op"),
            )
            .is_err(),
        "k_base >= pos0 + n should be refused"
    );
}

/// Pipelined 128x128 unabsorbed KV expand matches the legacy 64x64 kernel bit-for-bit across
/// partial and multi-tile `k_len`. Also, 2-stage `ex2.approx` unabsorbed attention matches the
/// legacy unabsorbed attention across 1-, 2-, and multi-stage key loops (and `scale == 0`).
#[test]
fn the_unabsorbed_latent_fast_kernels_match_legacy() {
    let Some(r) = rig("block_ops mla unabsorbed fast") else {
        return;
    };
    let (nope, rope, rank, v_dim) = (128usize, 64usize, 512usize, 128usize);
    let row = rank + rope;
    let scale = 1.0f32 / ((nope + rope) as f32).sqrt();

    // 1. Bit-exact expand parity across partial (<128), exact (128), and multi-tile (>128) sizes.
    let heads = 8usize;
    let wk = r.up(&data(301, heads * rank * nope, 0.15));
    let wv = r.up(&data(302, heads * v_dim * rank, 0.15));
    let total_rows = 300usize;
    let mut cache_bytes = f16_bytes(&data(303, total_rows * row, 0.4));
    cache_bytes.extend(0x7E00u16.to_le_bytes().repeat(64 * row));
    let cache = r.up_bytes(&cache_bytes);

    for (k_base, k_len) in [
        (0usize, 1usize),
        (3, 17),
        (0, 64),
        (7, 128),
        (11, 129),
        (19, 257),
    ] {
        for (transpose_w, w) in [(true, &wk), (false, &wv)] {
            let bytes = heads * k_len * nope * 2;
            let out_legacy = r.up_bytes(&0x7E00u16.to_le_bytes().repeat(heads * k_len * nope));
            let out_fast = r.up_bytes(&0x7E00u16.to_le_bytes().repeat(heads * k_len * nope));
            r.run(
                BlockOp::mla_kv_expand_mode(
                    k_len,
                    heads,
                    rank,
                    rope,
                    nope,
                    k_base,
                    transpose_w,
                    false,
                    whole(&cache),
                    whole(w),
                    whole(&out_legacy),
                )
                .expect("legacy expand"),
            );
            r.run(
                BlockOp::mla_kv_expand_mode(
                    k_len,
                    heads,
                    rank,
                    rope,
                    nope,
                    k_base,
                    transpose_w,
                    true,
                    whole(&cache),
                    whole(w),
                    whole(&out_fast),
                )
                .expect("fast expand"),
            );
            let got_legacy = testkit::read_bytes(&r.ctx, &out_legacy, bytes);
            let got_fast = testkit::read_bytes(&r.ctx, &out_fast, bytes);
            assert_eq!(
                got_fast, got_legacy,
                "mla_kv_expand fast vs legacy must be bit-exact (transpose_w={transpose_w} k_base={k_base} k_len={k_len})"
            );
        }
    }

    // 2. End-to-end fast vs legacy unabsorbed attention (including k_len=1 and scale=0).
    for (n, pos0, heads, tile_keys, q_scale, attn_scale) in [
        (1usize, 0usize, 8usize, 1usize, 0.35f32, scale),
        (17, 0, 8, 32, 0.35, 0.0),
        (17, 0, 8, 32, 0.35, scale),
        (64, 0, 8, 64, 0.8, scale),
        (137, 275, 16, 160, 1.2, scale),
    ] {
        let total_keys = pos0 + n;
        let cells = total_keys + 32;
        let shape = MlaShape {
            n,
            heads,
            nope,
            rope,
            rank,
        };
        let qb = r.up(&data(401 + n as u64, n * heads * (nope + rope), q_scale));
        let wk = r.up(&data(402 + heads as u64, heads * rank * nope, 0.12));
        let wv = r.up(&data(403 + heads as u64, heads * v_dim * rank, 0.12));
        let mut cache_bytes = f16_bytes(&data(404 + pos0 as u64, total_keys * row, 0.4));
        cache_bytes.extend(0x7E00u16.to_le_bytes().repeat((cells - total_keys) * row));
        let cache = r.up_bytes(&cache_bytes);

        let run_mode = |fast_mode: bool| -> Vec<f32> {
            let k_buf = r.up_bytes(&0x7E00u16.to_le_bytes().repeat(heads * tile_keys * nope));
            let v_buf = r.up_bytes(&0x7E00u16.to_le_bytes().repeat(heads * tile_keys * v_dim));
            let out_unab = r.up(&vec![f32::NAN; n * heads * v_dim]);
            let ml = r.up(&vec![f32::NAN; n * heads * 2]);
            let mut k_base = 0;
            while k_base < total_keys {
                let k_len = tile_keys.min(total_keys - k_base);
                let k_tile = k_buf.range(0, heads * k_len * nope * 2).expect("k_tile");
                let v_tile = v_buf.range(0, heads * k_len * v_dim * 2).expect("v_tile");
                r.run(
                    BlockOp::mla_kv_expand_mode(
                        k_len,
                        heads,
                        rank,
                        rope,
                        nope,
                        k_base,
                        true,
                        fast_mode,
                        whole(&cache),
                        whole(&wk),
                        k_tile,
                    )
                    .expect("expand k"),
                );
                r.run(
                    BlockOp::mla_kv_expand_mode(
                        k_len,
                        heads,
                        rank,
                        rope,
                        v_dim,
                        k_base,
                        false,
                        fast_mode,
                        whole(&cache),
                        whole(&wv),
                        v_tile,
                    )
                    .expect("expand v"),
                );
                r.run(
                    BlockOp::mla_attn_unabsorbed_mode(
                        shape,
                        v_dim,
                        (pos0, k_base, k_len),
                        attn_scale,
                        fast_mode,
                        [whole(&qb), k_tile, whole(&cache), v_tile],
                        whole(&out_unab),
                        whole(&ml),
                    )
                    .expect("unabsorbed attn"),
                );
                k_base += k_len;
            }
            r.read(&out_unab, n * heads * v_dim)
        };

        let got_legacy = run_mode(false);
        let got_fast = run_mode(true);
        assert!(
            got_fast.iter().all(|v| v.is_finite()),
            "fast unabsorbed output finite (n={n} pos0={pos0})"
        );
        assert_close(
            "mla_unabsorbed fast vs legacy",
            &got_fast,
            &got_legacy,
            2e-3,
        );
    }
}

fn host_rms_plain(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len().max(1) as f64;
    let scale = 1.0 / (mean + f64::from(eps)).sqrt();
    x.iter()
        .zip(weight)
        .map(|(v, w)| ((f64::from(*v) * scale) as f32) * w)
        .collect()
}

fn host_delta_rule(
    rec: &mut [f32],
    (q, k, v): (&[f32], &[f32], &[f32]),
    (decay, beta): (f32, f32),
) -> Vec<f32> {
    let dot64 = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum()
    };
    let mut out = Vec::with_capacity(v.len());
    for (row, value) in rec.chunks_mut(k.len()).zip(v) {
        for s in row.iter_mut() {
            *s *= decay;
        }
        let delta = (value - dot64(row, k) as f32) * beta;
        for (s, key) in row.iter_mut().zip(k) {
            *s += key * delta;
        }
        out.push(dot64(row, q) as f32);
    }
    out
}

#[test]
fn wide_step_ops_match_host_formulas_on_device() {
    let Some(r) = rig("block_ops wide step") else {
        return;
    };
    let (hyper, dim, eps) = (3usize, 16usize, 1e-5f32);
    let streams: Vec<f32> = (0..hyper * dim).map(|i| (i as f32) * 0.13 - 2.0).collect();
    let read_w = [0.2f32, 0.5, 0.3];
    let norm_w: Vec<f32> = (0..dim).map(|i| 0.5 + (i as f32) * 0.05).collect();
    let d_streams = r.up(&streams);
    let d_read_w = r.up(&read_w);
    let d_norm_w = r.up(&norm_w);
    let d_out = r.zeros(dim);
    // hc_static_read with and without norm_w
    r.run(
        BlockOp::hc_static_read(
            hyper,
            dim,
            eps,
            whole(&d_streams),
            whole(&d_read_w),
            None,
            whole(&d_out),
        )
        .unwrap(),
    );
    let mut mixed = vec![0.0f32; dim];
    for (s, &w) in read_w.iter().enumerate() {
        for d in 0..dim {
            mixed[d] += w * streams[s * dim + d];
        }
    }
    assert_close("hc_static_read unnorm", &r.read(&d_out, dim), &mixed, 1e-6);

    r.run(
        BlockOp::hc_static_read(
            hyper,
            dim,
            eps,
            whole(&d_streams),
            whole(&d_read_w),
            Some(whole(&d_norm_w)),
            whole(&d_out),
        )
        .unwrap(),
    );
    let got_hc = r.read(&d_out, dim);
    let exp_hc = host_rms_plain(&mixed, &norm_w, eps);
    assert_close("hc_static_read normed", &got_hc, &exp_hc, 1e-6);

    // clamped_relu2 (clamped + NaN propagation, plus unclamped clamp <= 0)
    let act_in = [f32::NAN, -2.0, 0.0, 1.0, 40.0];
    let d_act_in = r.up(&act_in);
    let d_act_out = r.zeros(act_in.len());
    r.run(BlockOp::clamped_relu2(act_in.len(), 16.0, whole(&d_act_in), whole(&d_act_out)).unwrap());
    let got_act = r.read(&d_act_out, act_in.len());
    assert!(got_act[0].is_nan());
    let c1 = 16.0f32 * (1.0f32 / 16.0).tanh();
    let c40 = 16.0f32 * (40.0f32 / 16.0).tanh();
    assert_close(
        "clamped_relu2 clamped",
        &got_act[1..],
        &[0.0, 0.0, c1 * c1, c40 * c40],
        1e-6,
    );
    r.run(BlockOp::clamped_relu2(act_in.len(), 0.0, whole(&d_act_in), whole(&d_act_out)).unwrap());
    let got_unclamped = r.read(&d_act_out, act_in.len());
    assert!(got_unclamped[0].is_nan());
    assert_close(
        "clamped_relu2 unclamped",
        &got_unclamped[1..],
        &[0.0, 0.0, 1.0, 1600.0],
        1e-6,
    );

    // layer_norm
    let ln_b: Vec<f32> = (0..dim).map(|i| (i as f32) * -0.02).collect();
    let d_ln_b = r.up(&ln_b);
    let d_ln_out = r.zeros(dim);
    r.run(
        BlockOp::layer_norm(
            dim,
            1e-6,
            whole(&d_out),
            whole(&d_norm_w),
            whole(&d_ln_b),
            whole(&d_ln_out),
        )
        .unwrap(),
    );
    let got_ln = r.read(&d_ln_out, dim);
    let mean: f64 = got_hc.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
    let var: f64 = got_hc
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / dim as f64;
    let ln_inv = 1.0 / (var + 1e-6).sqrt();
    let exp_ln: Vec<f32> = got_hc
        .iter()
        .zip(norm_w.iter().zip(&ln_b))
        .map(|(&v, (&w, &b))| (((f64::from(v) - mean) * ln_inv) as f32) * w + b)
        .collect();
    assert_close("layer_norm", &got_ln, &exp_ln, 1e-6);

    // rms_plain, vec_add, weighted_sum_rows
    let d_rms = r.zeros(dim);
    r.run(BlockOp::rms_plain(dim, eps, whole(&d_ln_out), whole(&d_norm_w), whole(&d_rms)).unwrap());
    let got_rms = r.read(&d_rms, dim);
    let exp_rms = host_rms_plain(&got_ln, &norm_w, eps);
    assert_close("rms_plain", &got_rms, &exp_rms, 1e-6);

    let d_add = r.zeros(dim);
    r.run(BlockOp::vec_add(dim, whole(&d_out), whole(&d_rms), whole(&d_add)).unwrap());
    let got_add = r.read(&d_add, dim);
    let exp_add: Vec<f32> = got_hc.iter().zip(&got_rms).map(|(a, b)| a + b).collect();
    assert_close("vec_add", &got_add, &exp_add, 1e-6);

    let rows2: Vec<f32> = got_hc.iter().chain(&got_rms).copied().collect();
    let d_rows2 = r.up(&rows2);
    let d_wr = r.up(&[0.25f32, 0.75]);
    let d_ws = r.zeros(dim);
    r.run(BlockOp::weighted_sum_rows(2, dim, whole(&d_rows2), whole(&d_wr), whole(&d_ws)).unwrap());
    let exp_ws: Vec<f32> = got_hc
        .iter()
        .zip(&got_rms)
        .map(|(a, b)| 0.25 * a + 0.75 * b)
        .collect();
    assert_close("weighted_sum_rows", &r.read(&d_ws, dim), &exp_ws, 1e-6);

    // sigmoid_bias_route: NaN propagation + finite score-space & logit-space + bias + -0.0/+0.0 + tiebreak
    let d_ids = r.zeros(2);
    let d_ws2 = r.zeros(2);
    let r_logits_nan = [0.1f32, 0.9, 0.1, f32::NAN, -0.5];
    let r_bias_zero = [0.0f32; 5];
    let d_rl = r.up(&r_logits_nan);
    let d_rb = r.up(&r_bias_zero);
    r.run(
        BlockOp::sigmoid_bias_route(
            5,
            2,
            false,
            2.0,
            whole(&d_rl),
            whole(&d_rb),
            whole(&d_ids),
            whole(&d_ws2),
        )
        .unwrap(),
    );
    let ids: Vec<i32> = r
        .read(&d_ids, 2)
        .iter()
        .map(|v| v.to_bits() as i32)
        .collect();
    let w_nan = r.read(&d_ws2, 2);
    assert_eq!(ids, vec![3, 1], "NaN key must become +inf and win slot 0");
    assert!(
        w_nan[0].is_nan() && w_nan[1].is_nan(),
        "NaN mass must propagate"
    );

    let r_logits = [0.0f32, -0.0, 0.5, 0.5, -1.0];
    let r_bias = [0.0f32, 0.0, -0.2, 0.1, 2.0];
    let d_rl2 = r.up(&r_logits);
    let d_rb2 = r.up(&r_bias);
    for bias_on_logits in [false, true] {
        r.run(
            BlockOp::sigmoid_bias_route(
                5,
                2,
                bias_on_logits,
                3.16,
                whole(&d_rl2),
                whole(&d_rb2),
                whole(&d_ids),
                whole(&d_ws2),
            )
            .unwrap(),
        );
        let got_ids: Vec<i32> = r
            .read(&d_ids, 2)
            .iter()
            .map(|v| v.to_bits() as i32)
            .collect();
        let got_w = r.read(&d_ws2, 2);
        let scores: Vec<f32> = r_logits.iter().map(|&v| sigmoid(v)).collect();
        let mut rank: Vec<(i32, usize)> = (0..5)
            .map(|e| {
                let key = if bias_on_logits {
                    r_logits[e] + r_bias[e]
                } else {
                    scores[e] + r_bias[e]
                };
                let bits = key.to_bits();
                let rk = if (bits & 0x8000_0000) != 0 {
                    (bits ^ 0x7fff_ffff) as i32
                } else {
                    bits as i32
                };
                (rk, e)
            })
            .collect();
        rank.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        rank.truncate(2);
        let mass: f32 = rank.iter().map(|&(_, e)| scores[e]).sum();
        let exp_ids: Vec<i32> = rank.iter().map(|&(_, e)| e as i32).collect();
        let exp_w: Vec<f32> = rank.iter().map(|&(_, e)| scores[e] / mass * 3.16).collect();
        assert_eq!(
            got_ids, exp_ids,
            "route ids bias_on_logits={bias_on_logits}"
        );
        assert_close("route weights", &got_w, &exp_w, 1e-6);
    }

    // +0.0 ranks above -0.0; equal keys tiebreak to lower expert id.
    // IEEE-754: (-0.0) + (+0.0) = +0.0, so pass -0.0 bias on expert 0 to keep key_f = -0.0.
    let d_rl_zero = r.up(&[-0.0f32, 0.0, 0.0]);
    let d_rb_zero = r.up(&[-0.0f32, 0.0, 0.0]);
    r.run(
        BlockOp::sigmoid_bias_route(
            3,
            2,
            true,
            1.0,
            whole(&d_rl_zero),
            whole(&d_rb_zero),
            whole(&d_ids),
            whole(&d_ws2),
        )
        .unwrap(),
    );
    let zero_ids: Vec<i32> = r
        .read(&d_ids, 2)
        .iter()
        .map(|v| v.to_bits() as i32)
        .collect();
    assert_eq!(zero_ids, vec![1, 2], "+0.0 beats -0.0, tiebreak lower id");

    // gdp_step: exact 2-step host parity for out, conv_state, rec_state, mixed (with & without decay_min)
    for decay_min in [Some(-0.25f32), None] {
        let (qkh, d, vh, dv, hh) = (2usize, 4usize, 2usize, 4usize, 3usize);
        let q_dim = qkh * d;
        let inner = vh * dv;
        let conv_dim = q_dim + q_dim * hh + inner * hh;
        let alpha = [0.4f32, -0.2];
        let beta: Vec<f32> = (0..qkh * hh).map(|i| 0.2 * i as f32 - 0.4).collect();
        let gate: Vec<f32> = (0..inner).map(|i| 0.1 * i as f32 - 0.2).collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.07)
            .collect();
        let a_w = [-0.5f32, -0.3];
        let dt_bias = [0.1f32, 0.2];
        let g_norm: Vec<f32> = (0..inner).map(|i| 0.8 + 0.05 * i as f32).collect();
        let d_g_alpha = r.up(&alpha);
        let d_g_beta = r.up(&beta);
        let d_g_gate = r.up(&gate);
        let d_g_cw = r.up(&conv_w);
        let d_g_a = r.up(&a_w);
        let d_g_dt = r.up(&dt_bias);
        let d_g_nw = r.up(&g_norm);
        let d_g_cs = r.zeros(conv_dim * 3);
        let d_g_rs = r.zeros(inner * d);
        let d_g_out = r.zeros(inner);
        let d_g_mix = r.zeros(conv_dim);

        let mut h_cs = vec![0.0f32; conv_dim * 3];
        let mut h_rs = vec![0.0f32; inner * d];
        for step in 0..2usize {
            let raw: Vec<f32> = (0..conv_dim)
                .map(|i| (i as f32 + step as f32 * 5.0) * 0.05 - 0.3)
                .collect();
            let d_g_raw = r.up(&raw);
            r.run(
                BlockOp::gdp_step(
                    (qkh, d, vh, dv),
                    (4, hh),
                    (eps, decay_min),
                    (
                        whole(&d_g_raw),
                        whole(&d_g_alpha),
                        whole(&d_g_beta),
                        whole(&d_g_gate),
                    ),
                    (
                        whole(&d_g_cw),
                        whole(&d_g_a),
                        whole(&d_g_dt),
                        whole(&d_g_nw),
                    ),
                    (
                        whole(&d_g_cs),
                        whole(&d_g_rs),
                        whole(&d_g_out),
                        whole(&d_g_mix),
                    ),
                )
                .unwrap(),
            );
            let mut h_mix = vec![0.0f32; conv_dim];
            for ch in 0..conv_dim {
                let hist = ch * 3;
                let taps = &conv_w[ch * 4..ch * 4 + 4];
                let v = taps[0] * h_cs[hist]
                    + taps[1] * h_cs[hist + 1]
                    + taps[2] * h_cs[hist + 2]
                    + taps[3] * raw[ch];
                h_cs[hist] = h_cs[hist + 1];
                h_cs[hist + 1] = h_cs[hist + 2];
                h_cs[hist + 2] = raw[ch];
                h_mix[ch] = v * sigmoid(v);
            }
            let l2 = |s: &[f32]| -> Vec<f32> {
                let sum: f32 = s.iter().map(|v| v * v).sum();
                let inv = 1.0f32 / (sum + 1e-6).sqrt();
                s.iter().map(|v| v * inv).collect()
            };
            let q_scale = 1.0f32 / (d as f32).sqrt();
            let v_base = q_dim + q_dim * hh;
            let zero_q = vec![0.0f32; d];
            let mut h_out = vec![0.0f32; inner];
            for h in 0..vh {
                let qn: Vec<f32> = l2(&h_mix[h * d..(h + 1) * d])
                    .into_iter()
                    .map(|v| v * q_scale)
                    .collect();
                let sp = if alpha[h] + dt_bias[h] > 20.0 {
                    alpha[h] + dt_bias[h]
                } else {
                    (alpha[h] + dt_bias[h]).exp().ln_1p()
                };
                let mut ld = a_w[h] * sp;
                if let Some(m) = decay_min {
                    ld = ld.max(m);
                }
                let decay = ld.exp();
                let slice = &mut h_rs[h * dv * d..(h + 1) * dv * d];
                for st in 0..hh {
                    let qv = if st == hh - 1 { &qn[..] } else { &zero_q[..] };
                    let kn = l2(&h_mix[q_dim + (st * qkh + h) * d..q_dim + (st * qkh + h + 1) * d]);
                    let vv = &h_mix[v_base + (st * qkh + h) * dv..v_base + (st * qkh + h + 1) * dv];
                    let b = sigmoid(beta[st * qkh + h]);
                    let o = host_delta_rule(
                        slice,
                        (qv, &kn, vv),
                        (if st == 0 { decay } else { 1.0 }, b),
                    );
                    if st == hh - 1 {
                        for j in 0..dv {
                            let g = gate[h * dv + j];
                            h_out[h * dv + j] = o[j] * (g * sigmoid(g));
                        }
                    }
                }
                let norm = host_rms_plain(
                    &h_out[h * dv..(h + 1) * dv],
                    &g_norm[h * dv..(h + 1) * dv],
                    eps,
                );
                h_out[h * dv..(h + 1) * dv].copy_from_slice(&norm);
            }
            assert_close("gdp mixed", &r.read(&d_g_mix, conv_dim), &h_mix, 1e-5);
            assert_close(
                "gdp conv_state",
                &r.read(&d_g_cs, conv_dim * 3),
                &h_cs,
                1e-5,
            );
            assert_close("gdp rec_state", &r.read(&d_g_rs, inner * d), &h_rs, 1e-5);
            assert_close("gdp out", &r.read(&d_g_out, inner), &h_out, 1e-5);
        }
    }

    // dsa_attend: GQA kv_h=2, heads=4 verifying dense (<= topk), sparse (> topk) via
    // qsa_select_signed (total_cmp), non-destructive scores, and multi-KV-head grouping.
    let (heads, kv_h, hd, dsa_h, dsa_hd, topk, max_ctx) =
        (4usize, 2usize, 4usize, 2usize, 4usize, 2usize, 5usize);
    let (attn_scale, weight_scale) = (0.5f32, 0.25f32);
    let d_kc = r.zeros(max_ctx * kv_h * hd);
    let d_vc = r.zeros(max_ctx * kv_h * hd);
    let d_ic = r.zeros(max_ctx * dsa_hd);
    let d_sc = r.zeros(max_ctx);
    let d_sel = r.zeros(topk);
    let d_ao = r.zeros(heads * hd);
    let mut h_kc = Vec::<f32>::new();
    let mut h_vc = Vec::<f32>::new();
    let mut h_ic = Vec::<f32>::new();
    for pos in 0..max_ctx {
        let q: Vec<f32> = (0..heads * hd)
            .map(|i| ((i + pos * 3) as f32 * 0.21).sin())
            .collect();
        let k: Vec<f32> = (0..kv_h * hd)
            .map(|i| ((i + pos * 5) as f32 * 0.37).cos())
            .collect();
        let v: Vec<f32> = (0..kv_h * hd)
            .map(|i| (pos as f32) * 0.5 + (i as f32) * 0.11 - 0.8)
            .collect();
        let qi: Vec<f32> = (0..dsa_h * dsa_hd)
            .map(|i| ((i + pos) as f32 * 0.43).sin())
            .collect();
        let wi: Vec<f32> = (0..dsa_h)
            .map(|i| if i == 0 { -0.5 } else { 0.4 + 0.3 * i as f32 })
            .collect();
        let ki: Vec<f32> = (0..dsa_hd)
            .map(|i| ((pos * 7 + i * 2) as f32 * 0.29).cos())
            .collect();
        h_kc.extend_from_slice(&k);
        h_vc.extend_from_slice(&v);
        h_ic.extend_from_slice(&ki);
        let d_dq = r.up(&q);
        let d_dk = r.up(&k);
        let d_dv = r.up(&v);
        let d_qi = r.up(&qi);
        let d_wi = r.up(&wi);
        let d_ki = r.up(&ki);
        r.ctx
            .dsa_attend(
                &r.stream,
                (pos, max_ctx),
                (heads, kv_h, hd),
                (dsa_h, dsa_hd, topk),
                (attn_scale, weight_scale),
                (
                    whole(&d_dq),
                    whole(&d_dk),
                    whole(&d_dv),
                    whole(&d_qi),
                    whole(&d_wi),
                    whole(&d_ki),
                ),
                (
                    whole(&d_kc),
                    whole(&d_vc),
                    whole(&d_ic),
                    whole(&d_sc),
                    whole(&d_sel),
                    whole(&d_ao),
                ),
            )
            .unwrap();
        let rows = pos + 1;
        let selected: Vec<usize> = if rows <= topk {
            (0..rows).collect()
        } else {
            let gpu_scores = r.read(&d_sc, rows);
            assert!(
                gpu_scores.iter().all(|s| s.is_finite()),
                "qsa_select_signed must leave scores intact (no -NaN sentinel)"
            );
            let mut sc: Vec<(f32, usize)> = (0..rows)
                .map(|row| {
                    let mut s = 0.0f32;
                    for h in 0..dsa_h {
                        let d: f64 = (0..dsa_hd)
                            .map(|j| {
                                f64::from(qi[h * dsa_hd + j]) * f64::from(h_ic[row * dsa_hd + j])
                            })
                            .sum();
                        let df = d as f32;
                        if df > 0.0 {
                            s += (wi[h] * weight_scale) * df;
                        }
                    }
                    (s, row)
                })
                .collect();
            sc.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            sc.truncate(topk);
            let mut out: Vec<usize> = sc.into_iter().map(|(_, r)| r).collect();
            out.sort_unstable();
            out
        };
        let group = heads / kv_h;
        let kv_w = kv_h * hd;
        let mut exp = vec![0.0f32; heads * hd];
        for h in 0..heads {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut logits: Vec<f32> = selected
                .iter()
                .map(|&row| {
                    (0..hd)
                        .map(|j| qh[j] * h_kc[row * kv_w + kvh * hd + j])
                        .sum::<f32>()
                        * attn_scale
                })
                .collect();
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for l in &mut logits {
                *l = (*l - mx).exp();
                sum += *l;
            }
            for (slot, &row) in selected.iter().enumerate() {
                let w = logits[slot] / sum;
                for j in 0..hd {
                    exp[h * hd + j] += w * h_vc[row * kv_w + kvh * hd + j];
                }
            }
        }
        assert_close(
            &format!("dsa_attend pos={pos}"),
            &r.read(&d_ao, heads * hd),
            &exp,
            1e-5,
        );
    }

    // Refusal tests must reject in Rust constructors with BadRequest without latching TERMINAL.
    let err_eps = BlockOp::rms_plain(dim, 0.0, whole(&d_ln_out), whole(&d_norm_w), whole(&d_rms));
    assert!(matches!(err_eps, Err(EngError::BadRequest(_))));
    let err_nan =
        BlockOp::clamped_relu2(act_in.len(), f32::NAN, whole(&d_act_in), whole(&d_act_out));
    assert!(matches!(err_nan, Err(EngError::BadRequest(_))));
    let err_dsa = r.ctx.dsa_attend(
        &r.stream,
        (max_ctx, max_ctx),
        (heads, kv_h, hd),
        (dsa_h, dsa_hd, topk),
        (attn_scale, weight_scale),
        (
            whole(&d_ao),
            whole(&d_ao),
            whole(&d_ao),
            whole(&d_ic),
            whole(&d_sc),
            whole(&d_ic),
        ),
        (
            whole(&d_kc),
            whole(&d_vc),
            whole(&d_ic),
            whole(&d_sc),
            whole(&d_sel),
            whole(&d_ao),
        ),
    );
    assert!(matches!(err_dsa, Err(EngError::BadRequest(_))));
    // Refusal in `gqa` (`out` overlapping `q`) must reject before `append` mutates caches.
    let d_kc_clean = r.zeros(max_ctx * kv_h * hd);
    let d_vc_clean = r.zeros(max_ctx * kv_h * hd);
    let d_ic_clean = r.zeros(max_ctx * dsa_hd);
    let d_sc_clean = r.zeros(max_ctx);
    let d_q_alias = r.up(&vec![1.0f32; heads * hd]);
    let d_k_ok = r.up(&vec![2.0f32; kv_h * hd]);
    let d_v_ok = r.up(&vec![3.0f32; kv_h * hd]);
    let d_qi_ok = r.up(&vec![0.5f32; dsa_h * dsa_hd]);
    let d_wi_ok = r.up(&vec![0.5f32; dsa_h]);
    let d_ki_ok = r.up(&vec![0.5f32; dsa_hd]);
    let err_gqa = r.ctx.dsa_attend(
        &r.stream,
        (0, max_ctx),
        (heads, kv_h, hd),
        (dsa_h, dsa_hd, topk),
        (attn_scale, weight_scale),
        (
            whole(&d_q_alias),
            whole(&d_k_ok),
            whole(&d_v_ok),
            whole(&d_qi_ok),
            whole(&d_wi_ok),
            whole(&d_ki_ok),
        ),
        (
            whole(&d_kc_clean),
            whole(&d_vc_clean),
            whole(&d_ic_clean),
            whole(&d_sc_clean),
            whole(&d_sel),
            whole(&d_q_alias),
        ),
    );
    assert!(matches!(err_gqa, Err(EngError::BadRequest(_))));
    assert!(
        r.read(&d_kc_clean, kv_h * hd).iter().all(|&x| x == 0.0),
        "refused dsa_attend must not mutate k_cache before failing in gqa"
    );
    assert!(
        r.ctx.ensure_usable().is_ok(),
        "host-side BlockOp refusals must not latch TERMINAL"
    );
}

#[test]
fn batched_block_ops_match_serial_rows_and_ties() {
    let Some(r) = rig("batched_block_ops_match_serial_rows_and_ties") else {
        return;
    };
    let rows = 5usize;
    let hyper = 4usize;
    let dim = 32usize;
    let eps = 1e-5f32;
    let streams: Vec<f32> = (0..rows * hyper * dim)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let read_w: Vec<f32> = (0..hyper).map(|i| 0.1 + 0.2 * i as f32).collect();
    let norm_w: Vec<f32> = (0..dim).map(|i| 0.5 + 0.02 * i as f32).collect();
    let ln_b: Vec<f32> = (0..dim).map(|i| -0.1 + 0.01 * i as f32).collect();
    let d_streams = r.up(&streams);
    let d_read_w = r.up(&read_w);
    let d_norm_w = r.up(&norm_w);
    let d_ln_b = r.up(&ln_b);
    let d_hc_batched = r.zeros(rows * dim);
    let d_hc_serial = r.zeros(rows * dim);
    r.run(
        BlockOp::hc_static_read_rows(
            rows,
            hyper,
            dim,
            eps,
            whole(&d_streams),
            whole(&d_read_w),
            Some(whole(&d_norm_w)),
            whole(&d_hc_batched),
        )
        .unwrap(),
    );
    for row in 0..rows {
        r.run(
            BlockOp::hc_static_read(
                hyper,
                dim,
                eps,
                d_streams
                    .range(row * hyper * dim * 4, hyper * dim * 4)
                    .unwrap(),
                whole(&d_read_w),
                Some(whole(&d_norm_w)),
                d_hc_serial.range(row * dim * 4, dim * 4).unwrap(),
            )
            .unwrap(),
        );
    }
    assert_eq!(
        r.read(&d_hc_batched, rows * dim),
        r.read(&d_hc_serial, rows * dim)
    );

    let d_ln_batched = r.zeros(rows * dim);
    let d_ln_serial = r.zeros(rows * dim);
    r.run(
        BlockOp::layer_norm_rows(
            rows,
            dim,
            eps,
            whole(&d_hc_batched),
            whole(&d_norm_w),
            whole(&d_ln_b),
            whole(&d_ln_batched),
        )
        .unwrap(),
    );
    for row in 0..rows {
        r.run(
            BlockOp::layer_norm(
                dim,
                eps,
                d_hc_batched.range(row * dim * 4, dim * 4).unwrap(),
                whole(&d_norm_w),
                whole(&d_ln_b),
                d_ln_serial.range(row * dim * 4, dim * 4).unwrap(),
            )
            .unwrap(),
        );
    }
    assert_eq!(
        r.read(&d_ln_batched, rows * dim),
        r.read(&d_ln_serial, rows * dim)
    );

    let d_rms_batched = r.zeros(rows * dim);
    let d_rms_serial = r.zeros(rows * dim);
    r.run(
        BlockOp::rms_plain_rows(
            rows,
            dim,
            eps,
            whole(&d_ln_batched),
            whole(&d_norm_w),
            whole(&d_rms_batched),
        )
        .unwrap(),
    );
    for row in 0..rows {
        r.run(
            BlockOp::rms_plain(
                dim,
                eps,
                d_ln_batched.range(row * dim * 4, dim * 4).unwrap(),
                whole(&d_norm_w),
                d_rms_serial.range(row * dim * 4, dim * 4).unwrap(),
            )
            .unwrap(),
        );
    }
    assert_eq!(
        r.read(&d_rms_batched, rows * dim),
        r.read(&d_rms_serial, rows * dim)
    );

    // Unnormalized hc_static_read_rows (norm_w = None).
    let d_hc_unnorm_batched = r.zeros(rows * dim);
    let d_hc_unnorm_serial = r.zeros(rows * dim);
    r.run(
        BlockOp::hc_static_read_rows(
            rows,
            hyper,
            dim,
            eps,
            whole(&d_streams),
            whole(&d_read_w),
            None,
            whole(&d_hc_unnorm_batched),
        )
        .unwrap(),
    );
    for row in 0..rows {
        r.run(
            BlockOp::hc_static_read(
                hyper,
                dim,
                eps,
                d_streams
                    .range(row * hyper * dim * 4, hyper * dim * 4)
                    .unwrap(),
                whole(&d_read_w),
                None,
                d_hc_unnorm_serial.range(row * dim * 4, dim * 4).unwrap(),
            )
            .unwrap(),
        );
    }
    assert_eq!(
        r.read(&d_hc_unnorm_batched, rows * dim),
        r.read(&d_hc_unnorm_serial, rows * dim)
    );

    // Parallel sigmoid_bias_route_rows parity across multi-iteration stride (experts=131),
    // top-6 NaN/+inf, -0.0 vs +0.0, and equal-key lower-id tiebreak.
    let experts = 131usize;
    let top_k = 6usize;
    let mut logits: Vec<f32> = (0..rows * experts)
        .map(|i| ((i as f32) * 0.37).cos() * 2.0)
        .collect();
    logits[3] = f32::NAN;
    logits[129] = 9.0; // exercises e >= 128 second stride iteration
    for e in 0..experts {
        logits[experts + e] = -5.0;
    }
    logits[experts + 4] = -0.0;
    logits[experts + 9] = 0.0;
    logits[experts + 130] = -0.0;
    logits[2 * experts + 5] = 8.0;
    logits[2 * experts + 7] = 8.0;
    logits[2 * experts + 128] = 8.0;
    let mut bias: Vec<f32> = (0..experts)
        .map(|i| ((i as f32) * 0.19).sin() * 0.4)
        .collect();
    bias[4] = -0.0;
    bias[9] = 0.0;
    bias[130] = -0.0;
    bias[5] = 0.25;
    bias[7] = 0.25;
    bias[128] = 0.25;
    let d_logits = r.up(&logits);
    let d_bias = r.up(&bias);
    let d_ids = r.zeros(rows * top_k);
    let d_w = r.zeros(rows * top_k);
    for bias_on_logits in [false, true] {
        r.run(
            BlockOp::sigmoid_bias_route_rows(
                rows,
                experts,
                top_k,
                bias_on_logits,
                2.5,
                whole(&d_logits),
                whole(&d_bias),
                whole(&d_ids),
                whole(&d_w),
            )
            .unwrap(),
        );
        let got_ids: Vec<i32> = r
            .read(&d_ids, rows * top_k)
            .iter()
            .map(|v| v.to_bits() as i32)
            .collect();
        let got_w = r.read(&d_w, rows * top_k);
        for row in 0..rows {
            let rl = &logits[row * experts..(row + 1) * experts];
            let scores: Vec<f32> = rl.iter().map(|&v| 1.0f32 / (1.0f32 + (-v).exp())).collect();
            let mut rank: Vec<(i32, usize)> = (0..experts)
                .map(|e| {
                    let key_f = if bias_on_logits {
                        rl[e] + bias[e]
                    } else {
                        scores[e] + bias[e]
                    };
                    let key_f = if key_f.is_nan() { f32::INFINITY } else { key_f };
                    let bits = key_f.to_bits();
                    let rk = if (bits & 0x8000_0000) != 0 {
                        (bits ^ 0x7fff_ffff) as i32
                    } else {
                        bits as i32
                    };
                    (rk, e)
                })
                .collect();
            rank.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            rank.truncate(top_k);
            let exp_ids: Vec<i32> = rank.iter().map(|&(_, e)| e as i32).collect();
            let mass: f32 = rank.iter().map(|&(_, e)| scores[e]).sum();
            let exp_w: Vec<f32> = rank.iter().map(|&(_, e)| scores[e] / mass * 2.5).collect();
            assert_eq!(
                &got_ids[row * top_k..(row + 1) * top_k],
                exp_ids.as_slice(),
                "row={row} bias_on_logits={bias_on_logits}"
            );
            let row_w = &got_w[row * top_k..(row + 1) * top_k];
            for k in 0..top_k {
                if exp_w[k].is_nan() {
                    assert!(row_w[k].is_nan(), "row={row} k={k}");
                } else {
                    assert!((row_w[k] - exp_w[k]).abs() <= 1e-6, "row={row} k={k}");
                }
            }
        }
    }
    // Single-expert edge case (experts == 1, top_k == 1) and row-count bounds.
    let d_l1 = r.up(&[0.25f32, -0.5]);
    let d_b1 = r.up(&[0.1f32]);
    let d_i1 = r.zeros(2);
    let d_w1 = r.zeros(2);
    r.run(
        BlockOp::sigmoid_bias_route_rows(
            2,
            1,
            1,
            true,
            3.0,
            whole(&d_l1),
            whole(&d_b1),
            whole(&d_i1),
            whole(&d_w1),
        )
        .unwrap(),
    );
    let i1: Vec<i32> = r
        .read(&d_i1, 2)
        .iter()
        .map(|v| v.to_bits() as i32)
        .collect();
    assert_eq!(i1, vec![0, 0]);
    for w in r.read(&d_w1, 2) {
        assert!((w - 3.0).abs() <= 1e-6);
    }
    for bad_rows in [0usize, 65536] {
        assert!(matches!(
            BlockOp::sigmoid_bias_route_rows(
                bad_rows,
                experts,
                top_k,
                false,
                1.0,
                whole(&d_logits),
                whole(&d_bias),
                whole(&d_ids),
                whole(&d_w),
            ),
            Err(EngError::BadRequest(_))
        ));
    }
    assert!(matches!(
        BlockOp::rms_plain_rows(
            65536,
            dim,
            eps,
            whole(&d_ln_batched),
            whole(&d_norm_w),
            whole(&d_rms_batched)
        ),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        BlockOp::layer_norm_rows(
            65536,
            dim,
            eps,
            whole(&d_hc_batched),
            whole(&d_norm_w),
            whole(&d_ln_b),
            whole(&d_ln_batched)
        ),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        BlockOp::hc_static_read_rows(
            65536,
            hyper,
            dim,
            eps,
            whole(&d_streams),
            whole(&d_read_w),
            None,
            whole(&d_hc_unnorm_batched)
        ),
        Err(EngError::BadRequest(_))
    ));
    assert!(r.ctx.ensure_usable().is_ok());
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_mixed_residual_read_bf16_matches_the_host_and_rejects_bad_dtype() {
    let Some(r) = rig("block_ops hc bf16") else {
        return;
    };
    let (h, hc, mix) = (64usize, 4usize, 17usize);
    let fn_w: Vec<f32> = data(42, mix * hc * h, 0.05)
        .into_iter()
        .map(|v| half::bf16::from_f32(v).to_f32())
        .collect();
    let base = data(43, mix, 0.5);
    let scale = [0.7f32, 0.9, 0.3, 0.2];
    let wb = r.up_bytes(&bf16_bytes(&fn_w));
    let (bb, sb) = (r.up(&base), r.up(&scale));
    for n in [2usize, 6] {
        let inp = data(41 + n as u64, n * hc * h, 1.0);
        let ib = r.up(&inp);
        let (branch, post, comb) = (r.zeros(n * h), r.zeros(n * hc), r.zeros(n * 16));
        r.run(
            BlockOp::hc_read(
                n,
                h,
                1e-5,
                2.0,
                HcFnDtype::Bf16,
                whole(&ib),
                whole(&wb),
                whole(&bb),
                whole(&sb),
                whole(&branch),
                whole(&post),
                whole(&comb),
            )
            .expect("bf16 hc_read"),
        );
        let (mut want_branch, mut want_post, mut want_comb) = (vec![], vec![], vec![]);
        for t in 0..n {
            let x = &inp[t * hc * h..(t + 1) * hc * h];
            let rms = (x.iter().map(|v| v * v).sum::<f32>() / (hc * h) as f32 + 1e-5).sqrt();
            let mixes: Vec<f32> = (0..mix)
                .map(|m| {
                    fn_w[m * hc * h..(m + 1) * hc * h]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        / rms
                })
                .collect();
            let pre: Vec<f32> = (0..hc)
                .map(|s| sigmoid(mixes[s] * scale[0] + base[s]))
                .collect();
            want_post
                .extend((0..hc).map(|s| 2.0 * sigmoid(mixes[hc + s] * scale[1] + base[hc + s])));
            let z = |j: usize, q: usize| mixes[8 + j * 3 + q] * scale[2] + base[8 + j * 3 + q];
            let helmert = |i: usize, j: usize| {
                let v = if i <= j {
                    1.0
                } else if i == j + 1 {
                    -((j + 1) as f32)
                } else {
                    0.0
                };
                v / (((j + 1) * (j + 2)) as f32).sqrt()
            };
            let mut e = [[0f32; 4]; 4];
            let mut rho = 0f32;
            for i in 0..4 {
                for xx in 0..4 {
                    for j in 0..3 {
                        for q in 0..3 {
                            e[i][xx] += helmert(xx, q) * z(j, q) * helmert(i, j);
                        }
                    }
                    let chart = 0.5 * if i == xx { 1.0 } else { 0.0 } + 0.125;
                    rho = rho.max(-e[i][xx] / chart);
                }
            }
            let rho = 1.0 + rho.max(0.0);
            let gamma = sigmoid(scale[3]);
            let mut c = [0f32; 16];
            for i in 0..4 {
                for xx in 0..4 {
                    let ident = if i == xx { 1.0 } else { 0.0 };
                    let phi = e[i][xx] / rho + 0.5 * ident + 0.125;
                    c[i + xx * 4] = ident + gamma * (phi - ident);
                }
            }
            want_comb.extend(c);
            want_branch.extend((0..h).map(|k| (0..hc).map(|s| x[s * h + k] * pre[s]).sum::<f32>()));
        }
        assert_close("bf16 branch", &r.read(&branch, n * h), &want_branch, 1e-4);
        assert_close("bf16 post", &r.read(&post, n * hc), &want_post, 1e-4);
        assert_close("bf16 comb", &r.read(&comb, n * 16), &want_comb, 1e-4);
    }

    // Host validation rejects bad geometry before launch without latching TERMINAL.
    let ib = r.zeros(hc * h);
    let (branch, post, comb) = (r.zeros(h), r.zeros(hc), r.zeros(16));
    for (n, hh, eps) in [
        (0usize, h, 1e-5f32),
        (1, 63, 1e-5),
        (1, 65, 1e-5),
        (1, h, 0.0),
        (1, h, f32::NAN),
    ] {
        assert!(matches!(
            BlockOp::hc_read(
                n,
                hh,
                eps,
                2.0,
                HcFnDtype::Bf16,
                whole(&ib),
                whole(&wb),
                whole(&bb),
                whole(&sb),
                whole(&branch),
                whole(&post),
                whole(&comb),
            ),
            Err(EngError::BadRequest(_))
        ));
    }
    // Host validate_block_op also refuses mutated fn_dtype == 2 and non-positive eps as BadRequest without latching TERMINAL.
    let make_bad = || {
        BlockOp::hc_read(
            1,
            h,
            1e-5,
            2.0,
            HcFnDtype::Bf16,
            whole(&ib),
            whole(&wb),
            whole(&bb),
            whole(&sb),
            whole(&branch),
            whole(&post),
            whole(&comb),
        )
        .expect("valid host op")
    };
    let mut bad = make_bad();
    bad.ints[2] = 2;
    let err = r.ctx.block_op(&r.stream, bad);
    assert!(
        matches!(err, Err(EngError::BadRequest(_))),
        "expected BadRequest for fn_dtype=2, got {err:?}"
    );
    assert!(r.ctx.ensure_usable().is_ok());
    let mut bad = make_bad();
    bad.floats[0] = 0.0;
    let err = r.ctx.block_op(&r.stream, bad);
    assert!(
        matches!(err, Err(EngError::BadRequest(_))),
        "expected BadRequest for eps=0, got {err:?}"
    );
    assert!(r.ctx.ensure_usable().is_ok());
}

#[test]
fn rows_add_scaled_bias_matches_host_and_rejects_bad_args() {
    let Some(r) = rig("rows_add_scaled_bias") else {
        return;
    };
    let rows = 5usize;
    for dim in [512usize, 300usize] {
        let init: Vec<f32> = (0..rows * dim)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.03125)
            .collect();
        let bias: Vec<f32> = (0..dim)
            .map(|d| ((d % 41) as f32 - 20.0) * 0.0625)
            .collect();
        let scale = 0.05f32;
        let dx = r.up(&init);
        let db = r.up(&bias);
        r.ctx
            .block_op(
                &r.stream,
                BlockOp::rows_add_scaled_bias(rows, dim, scale, whole(&dx), whole(&db))
                    .expect("valid op"),
            )
            .expect("launch");
        let got = r.read(&dx, rows * dim);
        for row in 0..rows {
            for d in 0..dim {
                let want = init[row * dim + d] + scale * bias[d];
                assert!(
                    (got[row * dim + d] - want).abs() <= 1e-6,
                    "dim={dim} row={row} d={d}: got={} want={want}",
                    got[row * dim + d]
                );
            }
        }
        // scale == 0.0 leaves x bit-identical.
        let dx0 = r.up(&init);
        r.ctx
            .block_op(
                &r.stream,
                BlockOp::rows_add_scaled_bias(rows, dim, 0.0, whole(&dx0), whole(&db))
                    .expect("zero scale op"),
            )
            .expect("launch zero scale");
        let got0 = r.read(&dx0, rows * dim);
        for i in 0..init.len() {
            assert_eq!(got0[i].to_bits(), init[i].to_bits());
        }
    }
    let dx = r.zeros(4 * 64);
    let db = r.zeros(64);
    for (rows, dim, scale) in [
        (0, 64, 0.1f32),
        (65_536, 64, 0.1),
        (4, 0, 0.1),
        (4, 65_537, 0.1),
        (4, 64, f32::NAN),
    ] {
        assert!(matches!(
            BlockOp::rows_add_scaled_bias(rows, dim, scale, whole(&dx), whole(&db)),
            Err(EngError::BadRequest(_))
        ));
    }
    // Aliasing x and bias fails host-side without latching TERMINAL.
    let err = r.ctx.block_op(
        &r.stream,
        BlockOp::rows_add_scaled_bias(1, 64, 0.5, whole(&db), whole(&db)).expect("alias op"),
    );
    assert!(matches!(err, Err(EngError::BadRequest(_))));
    assert!(r.ctx.ensure_usable().is_ok());
    // Mutated op 35 scalar fails in validate_block_op pre-launch_on without latching TERMINAL.
    let mut bad = BlockOp::rows_add_scaled_bias(4, 64, 0.5, whole(&dx), whole(&db)).expect("op");
    bad.floats[0] = f32::INFINITY;
    let err = r.ctx.block_op(&r.stream, bad);
    assert!(matches!(err, Err(EngError::BadRequest(_))));
    assert!(r.ctx.ensure_usable().is_ok());
}
