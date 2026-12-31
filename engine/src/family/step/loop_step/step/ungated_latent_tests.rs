//! Synthetic 2-block `Site::StaticHyper` + `Forward::DenseUngated` + `Forward::RoutedUngatedLatent`
//! CUDA parity, 3-tier `UngatedExpertStore` (`Resident`, `HostPinned`, `Disk`), and fail-closed
//! load-validation tests for shared `LoopStep`.

use std::rc::Rc;
use std::sync::Arc;

use half::f16;

use super::*;
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::project::cuda::{CudaWeight, CudaWeights};
use crate::family::step::expert_store_ungated::{
    UngatedExpertStore, UngatedLayerNames, UngatedStoreConfig,
};
use crate::family::step::moe_ungated::LatentUngatedConfig;
use crate::family::step::recipe::{Forward, LatentUngatedNames, Layer, Mixer, Scoring, Site};
use crate::family::step::site::StaticHyperSpec;
use crate::kernels::cuda::{CudaContext, QuantTensor, device_present};
use crate::weights::{GgufLimits, GgufType, GgufWeights};

const FAMILY: &str = "static_hyper_ungated_synth";
const BRANCHES: usize = 3;
const HIDDEN: usize = 64;
const LATENT: usize = 32;
const DENSE_FF: usize = 64;
const EXPERT_INTER: usize = 64;
const SHARED_FF: usize = 32;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const VOCAB: usize = 64;
const HQ: usize = 8;
const HKV: usize = 1;
const HD: usize = 128;
const ROT_DIMS: usize = 16;
const FREQ_BASE: f32 = 10_000.0;
const EPS: f32 = 1e-5;
const CLAMP: f32 = 7.0;
const ROUTED_SCALE: f32 = 1.5;
const CACHE_ROWS: usize = 16;
const PREFILL_ROWS: usize = 8;

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
}

fn rand_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = seed;
    (0..len).map(|_| lcg(&mut rng) * scale).collect()
}

fn encode_q8_0(rows: usize, cols: usize, seed: u64, scale: f32) -> (Vec<u8>, Vec<f64>) {
    let bpr = cols / 32;
    let row_bytes = bpr * 34;
    let mut data = vec![0u8; rows * row_bytes];
    let mut decoded = Vec::with_capacity(rows * cols);
    let mut rng = seed;
    let d_h = f16::from_f32(scale);
    let d_bits = d_h.to_le_bytes();
    let d = f64::from(d_h.to_f32());
    for r in 0..rows {
        for b in 0..bpr {
            let off = r * row_bytes + b * 34;
            data[off..off + 2].copy_from_slice(&d_bits);
            for j in 0..32 {
                let q = (lcg(&mut rng) * 48.0).round().clamp(-64.0, 63.0) as i8;
                data[off + 2 + j] = q as u8;
                decoded.push(d * f64::from(q));
            }
        }
    }
    (data, decoded)
}

fn broadcast_f32(vals: &[f32], rows: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(vals.len() * rows);
    for _ in 0..rows {
        out.extend_from_slice(vals);
    }
    out
}

fn transpose_mix(mix: &[f32], branches: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; branches * branches];
    for dst in 0..branches {
        for src in 0..branches {
            out[src * branches + dst] = mix[dst * branches + src];
        }
    }
    out
}

fn rms_norm_f64(x: &[f64], w: &[f32], eps: f32) -> Vec<f64> {
    let ss: f64 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f64 + f64::from(eps)).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, &wt)| v * inv * f64::from(wt))
        .collect()
}

fn matvec_f64(w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    (0..rows)
        .map(|r| {
            let row = &w[r * cols..(r + 1) * cols];
            row.iter().zip(x).map(|(a, b)| a * b).sum()
        })
        .collect()
}

fn clamped_relu2_f64(x: &[f64], clamp: f32) -> Vec<f64> {
    let c = f64::from(clamp);
    x.iter()
        .map(|&v| {
            let y = c * (v / c).tanh();
            if y > 0.0 || y.is_nan() { y * y } else { 0.0 }
        })
        .collect()
}

fn static_read_f64(streams: &[f64], read_w: &[f32], norm_w: &[f32]) -> Vec<f64> {
    let mut coll = vec![0.0f64; HIDDEN];
    for (s, &rw) in read_w.iter().enumerate() {
        for j in 0..HIDDEN {
            coll[j] += f64::from(rw) * streams[s * HIDDEN + j];
        }
    }
    rms_norm_f64(&coll, norm_w, EPS)
}

fn static_apply_f64(streams: &[f64], mix: &[f32], write: &[f32], branch: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; BRANCHES * HIDDEN];
    for d in 0..BRANCHES {
        for j in 0..HIDDEN {
            let mut acc = f64::from(write[d]) * branch[j];
            for s in 0..BRANCHES {
                acc += f64::from(mix[d * BRANCHES + s]) * streams[s * HIDDEN + j];
            }
            out[d * HIDDEN + j] = acc;
        }
    }
    out
}

fn apply_rope_f64(v: &mut [f64], pos: usize) {
    let half = ROT_DIMS / 2;
    for h in 0..(v.len() / HD) {
        let base = h * HD;
        for i in 0..half {
            let freq = f64::from(FREQ_BASE).powf(-(2.0 * i as f64) / ROT_DIMS as f64);
            let ang = (pos as f64) * freq;
            let (sin, cos) = ang.sin_cos();
            let a = v[base + i];
            let b = v[base + i + half];
            v[base + i] = a * cos - b * sin;
            v[base + i + half] = a * sin + b * cos;
        }
    }
}

struct SynthRef {
    half_r: [[Vec<f32>; 2]; 2],
    half_n: [[Vec<f32>; 2]; 2],
    half_mix: [[Vec<f32>; 2]; 2],
    half_w: [[Vec<f32>; 2]; 2],
    b0_up: Vec<f64>,
    b0_dn: Vec<f64>,
    sc_r: Vec<f32>,
    sc_n: Vec<f32>,
    attn_q: Vec<f64>,
    attn_k: Vec<f64>,
    attn_v: Vec<f64>,
    attn_o: Vec<f64>,
    router: Vec<f32>,
    bias: Vec<f32>,
    lat_dn: Vec<f64>,
    routed_norm: Vec<f32>,
    lat_up: Vec<f64>,
    exp_up: Vec<f64>,
    exp_dn: Vec<f64>,
    sh_up: Vec<f64>,
    sh_dn: Vec<f64>,
    head_r: Vec<f32>,
    out_n: Vec<f32>,
    head: Vec<f64>,
}

struct RefKv {
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
}

impl SynthRef {
    fn step(&self, embed: &[f32], pos: usize, kv: &mut RefKv) -> Vec<f32> {
        let mut streams = Vec::with_capacity(BRANCHES * HIDDEN);
        for _ in 0..BRANCHES {
            streams.extend(embed.iter().map(|&v| f64::from(v)));
        }
        // Block 0: Mixer::None, Forward::DenseUngated
        let f0_in = static_read_f64(&streams, &self.half_r[0][1], &self.half_n[0][1]);
        let f0_up = matvec_f64(&self.b0_up, DENSE_FF, HIDDEN, &f0_in);
        let f0_act = clamped_relu2_f64(&f0_up, CLAMP);
        let f0_out = matvec_f64(&self.b0_dn, HIDDEN, DENSE_FF, &f0_act);
        streams = static_apply_f64(&streams, &self.half_mix[0][1], &self.half_w[0][1], &f0_out);

        // Block 1: capture pre-attention shortcut, then Rotary Attention, then Latent MoE
        let shortcut = static_read_f64(&streams, &self.sc_r, &self.sc_n);
        let a1_in = static_read_f64(&streams, &self.half_r[1][0], &self.half_n[1][0]);
        let mut q = matvec_f64(&self.attn_q, HQ * HD, HIDDEN, &a1_in);
        let mut k = matvec_f64(&self.attn_k, HKV * HD, HIDDEN, &a1_in);
        let v = matvec_f64(&self.attn_v, HKV * HD, HIDDEN, &a1_in);
        apply_rope_f64(&mut q, pos);
        apply_rope_f64(&mut k, pos);
        kv.k.push(k);
        kv.v.push(v);
        let scale = 1.0 / (HD as f64).sqrt();
        let mut att = vec![0.0f64; HQ * HD];
        for h in 0..HQ {
            let kvh = h / (HQ / HKV);
            let qh = &q[h * HD..(h + 1) * HD];
            let mut logits = Vec::with_capacity(kv.k.len());
            for kt in &kv.k {
                let kh = &kt[kvh * HD..(kvh + 1) * HD];
                logits.push(qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f64>() * scale);
            }
            let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = logits.iter().map(|l| (l - max_l).exp()).collect();
            let inv_s = 1.0 / exps.iter().sum::<f64>();
            for (t, e) in exps.iter().enumerate() {
                let vt = &kv.v[t][kvh * HD..(kvh + 1) * HD];
                for j in 0..HD {
                    att[h * HD + j] += e * inv_s * vt[j];
                }
            }
        }
        let a1_out = matvec_f64(&self.attn_o, HIDDEN, HQ * HD, &att);
        streams = static_apply_f64(&streams, &self.half_mix[1][0], &self.half_w[1][0], &a1_out);

        // Block 1 FFN: Latent ungated MoE routed from pre-attention `shortcut` + shared from `f1_in`
        let f1_in = static_read_f64(&streams, &self.half_r[1][1], &self.half_n[1][1]);
        let r_f64: Vec<f64> = self.router.iter().map(|&v| f64::from(v)).collect();
        let r_logits = matvec_f64(&r_f64, EXPERTS, HIDDEN, &shortcut);
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|&a, &b| {
            let ka = r_logits[a] + f64::from(self.bias[a]);
            let kb = r_logits[b] + f64::from(self.bias[b]);
            kb.total_cmp(&ka).then_with(|| a.cmp(&b))
        });
        let picks = &order[..TOP_K];
        let sigs: Vec<f64> = picks
            .iter()
            .map(|&e| 1.0 / (1.0 + (-r_logits[e]).exp()))
            .collect();
        let sum_s: f64 = sigs.iter().sum();
        let lat = matvec_f64(&self.lat_dn, LATENT, HIDDEN, &shortcut);
        let mut routed = vec![0.0f64; LATENT];
        for (&e, &sig) in picks.iter().zip(&sigs) {
            let w = sig / sum_s * f64::from(ROUTED_SCALE);
            let eu = &self.exp_up[e * EXPERT_INTER * LATENT..(e + 1) * EXPERT_INTER * LATENT];
            let ed = &self.exp_dn[e * LATENT * EXPERT_INTER..(e + 1) * LATENT * EXPERT_INTER];
            let up = matvec_f64(eu, EXPERT_INTER, LATENT, &lat);
            let act = clamped_relu2_f64(&up, CLAMP);
            let dn = matvec_f64(ed, LATENT, EXPERT_INTER, &act);
            for j in 0..LATENT {
                routed[j] += w * dn[j];
            }
        }
        let rn = rms_norm_f64(&routed, &self.routed_norm, EPS);
        let r_up = matvec_f64(&self.lat_up, HIDDEN, LATENT, &rn);
        let sh_u = matvec_f64(&self.sh_up, SHARED_FF, HIDDEN, &f1_in);
        let sh_a = clamped_relu2_f64(&sh_u, CLAMP);
        let sh_o = matvec_f64(&self.sh_dn, HIDDEN, SHARED_FF, &sh_a);
        let branch: Vec<f64> = r_up.iter().zip(&sh_o).map(|(a, b)| a + b).collect();
        streams = static_apply_f64(&streams, &self.half_mix[1][1], &self.half_w[1][1], &branch);

        let head_in = static_read_f64(&streams, &self.head_r, &self.out_n);
        matvec_f64(&self.head, VOCAB, HIDDEN, &head_in)
            .into_iter()
            .map(|v| v as f32)
            .collect()
    }
}

fn write_synth_expert_gguf(
    up_bytes: &[u8],
    down_bytes: &[u8],
) -> (tempfile::NamedTempFile, Arc<GgufWeights>) {
    let entries = [
        (
            "blk.1.ffn_up_exps.weight",
            [LATENT as u64, EXPERT_INTER as u64, EXPERTS as u64],
            up_bytes,
        ),
        (
            "blk.1.ffn_down_exps.weight",
            [EXPERT_INTER as u64, LATENT as u64, EXPERTS as u64],
            down_bytes,
        ),
    ];
    let mut offsets = Vec::with_capacity(entries.len());
    let mut cursor = 0u64;
    for (_, _, payload) in &entries {
        offsets.push(cursor);
        cursor = (cursor + payload.len() as u64).div_ceil(32) * 32;
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    for ((name, dims, _), &off) in entries.iter().zip(&offsets) {
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        for d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
        out.extend_from_slice(&off.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    let data_start = out.len();
    for ((_, _, payload), &off) in entries.iter().zip(&offsets) {
        let at = data_start + off as usize;
        if out.len() < at + payload.len() {
            out.resize(at + payload.len(), 0);
        }
        out[at..at + payload.len()].copy_from_slice(payload);
    }
    let mut tmp = tempfile::NamedTempFile::new().expect("temp gguf");
    std::io::Write::write_all(&mut tmp, &out).expect("write gguf");
    let limits = GgufLimits {
        max_header_bytes: 1 << 20,
        max_tensor_bytes: 16 << 20,
    };
    let gguf = Arc::new(GgufWeights::open_any_type(tmp.path(), limits, None).expect("open gguf"));
    (tmp, gguf)
}

fn push_raw_f32(ctx: &CudaContext, list: &mut Vec<CudaWeight>, name: &str, vals: &[f32]) {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buffer = ctx.upload(&bytes).expect("upload raw f32");
    list.push(CudaWeight::Raw {
        name: name.to_owned(),
        ty: GgufType::F32,
        buffer,
    });
}

fn push_q8_0(
    ctx: &CudaContext,
    list: &mut Vec<CudaWeight>,
    name: &str,
    rows: usize,
    cols: usize,
    seed: u64,
    scale: f32,
) -> Vec<f64> {
    let (data, decoded) = encode_q8_0(rows, cols, seed, scale);
    let qt = QuantTensor {
        name: "synth",
        ty: GgufType::Q80,
        n_rows: rows,
        k: cols,
        source_len: data.len(),
    };
    let weight = ctx
        .upload_native(qt, 1024 * 1024, &mut |at, dst| {
            dst.copy_from_slice(&data[at..at + dst.len()]);
            Ok(())
        })
        .expect("upload q8_0");
    list.push(CudaWeight::Native {
        name: name.to_owned(),
        weight,
    });
    decoded
}

fn build_fixture(
    ctx: &CudaContext,
) -> (
    CudaWeights,
    SynthRef,
    tempfile::NamedTempFile,
    Arc<GgufWeights>,
) {
    let mut map = Vec::new();
    let mut half_r: [[Vec<f32>; 2]; 2] = Default::default();
    let mut half_n: [[Vec<f32>; 2]; 2] = Default::default();
    let mut half_mix: [[Vec<f32>; 2]; 2] = Default::default();
    let mut half_w: [[Vec<f32>; 2]; 2] = Default::default();
    for b in 0..2 {
        for h in 0..2 {
            // Block 0's spec has no attention half. Build only the tensors it references.
            if b == 0 && h == 0 {
                continue;
            }
            let tag = if h == 0 { "attn" } else { "ffn" };
            let seed = 0x1000 + (b as u64) * 100 + (h as u64) * 17;
            half_r[b][h] = rand_vec(BRANCHES, seed + 1, 0.4);
            half_n[b][h] = rand_vec(HIDDEN, seed + 2, 0.25)
                .into_iter()
                .map(|v| v + 1.0)
                .collect();
            let mut m = rand_vec(BRANCHES * BRANCHES, seed + 3, 0.15);
            for i in 0..BRANCHES {
                m[i * BRANCHES + i] += 0.85;
            }
            half_mix[b][h] = m;
            half_w[b][h] = rand_vec(BRANCHES, seed + 4, 0.4);
            push_raw_f32(
                ctx,
                &mut map,
                &format!("blk.{b}.hc_{tag}_read.weight"),
                &half_r[b][h],
            );
            push_raw_f32(
                ctx,
                &mut map,
                &format!("blk.{b}.{tag}_norm.weight"),
                &half_n[b][h],
            );
            let mt = transpose_mix(&half_mix[b][h], BRANCHES);
            push_raw_f32(
                ctx,
                &mut map,
                &format!("blk.{b}.hc_{tag}_mix_t.weight"),
                &broadcast_f32(&mt, PREFILL_ROWS),
            );
            push_raw_f32(
                ctx,
                &mut map,
                &format!("blk.{b}.hc_{tag}_write.weight"),
                &broadcast_f32(&half_w[b][h], PREFILL_ROWS),
            );
        }
    }
    let b0_up = push_q8_0(
        ctx,
        &mut map,
        "blk.0.ffn_up.weight",
        DENSE_FF,
        HIDDEN,
        201,
        0.02,
    );
    let b0_dn = push_q8_0(
        ctx,
        &mut map,
        "blk.0.ffn_down.weight",
        HIDDEN,
        DENSE_FF,
        202,
        0.02,
    );
    let sc_r = rand_vec(BRANCHES, 301, 0.4);
    let sc_n: Vec<f32> = rand_vec(HIDDEN, 302, 0.25)
        .into_iter()
        .map(|v| v + 1.0)
        .collect();
    push_raw_f32(ctx, &mut map, "blk.1.hc_moe_read.weight", &sc_r);
    push_raw_f32(ctx, &mut map, "blk.1.ffn_pre_exp_norm.weight", &sc_n);
    let attn_q = push_q8_0(
        ctx,
        &mut map,
        "blk.1.attn_q.weight",
        HQ * HD,
        HIDDEN,
        401,
        0.02,
    );
    let attn_k = push_q8_0(
        ctx,
        &mut map,
        "blk.1.attn_k.weight",
        HKV * HD,
        HIDDEN,
        402,
        0.02,
    );
    let attn_v = push_q8_0(
        ctx,
        &mut map,
        "blk.1.attn_v.weight",
        HKV * HD,
        HIDDEN,
        403,
        0.02,
    );
    let attn_o = push_q8_0(
        ctx,
        &mut map,
        "blk.1.attn_output.weight",
        HIDDEN,
        HQ * HD,
        404,
        0.02,
    );
    let router = rand_vec(EXPERTS * HIDDEN, 501, 0.25);
    let bias = rand_vec(EXPERTS, 502, 0.1);
    let routed_norm: Vec<f32> = rand_vec(LATENT, 503, 0.25)
        .into_iter()
        .map(|v| v + 1.0)
        .collect();
    push_raw_f32(ctx, &mut map, "blk.1.ffn_gate_inp.weight", &router);
    push_raw_f32(ctx, &mut map, "blk.1.exp_probs_b.bias", &bias);
    push_raw_f32(
        ctx,
        &mut map,
        "blk.1.ffn_post_exp_norm.weight",
        &routed_norm,
    );
    let lat_dn = push_q8_0(
        ctx,
        &mut map,
        "blk.1.ffn_lat_down.weight",
        LATENT,
        HIDDEN,
        504,
        0.02,
    );
    let lat_up = push_q8_0(
        ctx,
        &mut map,
        "blk.1.ffn_lat_up.weight",
        HIDDEN,
        LATENT,
        505,
        0.02,
    );
    let sh_up = push_q8_0(
        ctx,
        &mut map,
        "blk.1.ffn_up_shexp.weight",
        SHARED_FF,
        HIDDEN,
        506,
        0.02,
    );
    let sh_dn = push_q8_0(
        ctx,
        &mut map,
        "blk.1.ffn_down_shexp.weight",
        HIDDEN,
        SHARED_FF,
        507,
        0.02,
    );
    let (exp_up_bytes, exp_up) = encode_q8_0(EXPERTS * EXPERT_INTER, LATENT, 601, 0.02);
    let (exp_dn_bytes, exp_dn) = encode_q8_0(EXPERTS * LATENT, EXPERT_INTER, 602, 0.02);
    let (tmp, gguf) = write_synth_expert_gguf(&exp_up_bytes, &exp_dn_bytes);
    let head_r = rand_vec(BRANCHES, 701, 0.4);
    let out_n: Vec<f32> = rand_vec(HIDDEN, 702, 0.25)
        .into_iter()
        .map(|v| v + 1.0)
        .collect();
    push_raw_f32(ctx, &mut map, "hc_head_read.weight", &head_r);
    push_raw_f32(ctx, &mut map, "output_norm.weight", &out_n);
    let head = push_q8_0(ctx, &mut map, "output.weight", VOCAB, HIDDEN, 703, 0.02);

    let weights = CudaWeights::from_weights(map).expect("weights");
    let ref_model = SynthRef {
        half_r,
        half_n,
        half_mix,
        half_w,
        b0_up,
        b0_dn,
        sc_r,
        sc_n,
        attn_q,
        attn_k,
        attn_v,
        attn_o,
        router,
        bias,
        lat_dn,
        routed_norm,
        lat_up,
        exp_up,
        exp_dn,
        sh_up,
        sh_dn,
        head_r,
        out_n,
        head,
    };
    (weights, ref_model, tmp, gguf)
}

fn build_spec(store: Option<UngatedExpertStore>, with_static_hyper: bool) -> StepSpec {
    let layers = vec![
        Layer {
            norms: [None, None],
            site: Site::StaticHyper {
                // Block 0 has no mixer, so its site declares no attention half: the recipe requires
                // that half exactly when the mixer is active, and the oracle reads only the
                // feed-forward half here.
                halves: [
                    None,
                    Some([
                        "blk.0.hc_ffn_read.weight".into(),
                        "blk.0.ffn_norm.weight".into(),
                        "blk.0.hc_ffn_mix_t.weight".into(),
                        "blk.0.hc_ffn_write.weight".into(),
                    ]),
                ],
            },
            mixer: Mixer::None,
            forward: Forward::DenseUngated {
                up: "blk.0.ffn_up.weight".into(),
                down: "blk.0.ffn_down.weight".into(),
                clamp: CLAMP,
            },
        },
        Layer {
            norms: [None, None],
            site: Site::StaticHyper {
                halves: [
                    Some([
                        "blk.1.hc_attn_read.weight".into(),
                        "blk.1.attn_norm.weight".into(),
                        "blk.1.hc_attn_mix_t.weight".into(),
                        "blk.1.hc_attn_write.weight".into(),
                    ]),
                    Some([
                        "blk.1.hc_ffn_read.weight".into(),
                        "blk.1.ffn_norm.weight".into(),
                        "blk.1.hc_ffn_mix_t.weight".into(),
                        "blk.1.hc_ffn_write.weight".into(),
                    ]),
                ],
            },
            mixer: Mixer::Attend {
                scoring: Scoring::Rotary {
                    stem: "blk.1".into(),
                    gate: None,
                    norms: false,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::RoutedUngatedLatent(Box::new(LatentUngatedNames {
                shortcut: Some([
                    "blk.1.hc_moe_read.weight".into(),
                    "blk.1.ffn_pre_exp_norm.weight".into(),
                ]),
                router: "blk.1.ffn_gate_inp.weight".into(),
                bias: "blk.1.exp_probs_b.bias".into(),
                latent_down: "blk.1.ffn_lat_down.weight".into(),
                routed_norm: "blk.1.ffn_post_exp_norm.weight".into(),
                latent_up: "blk.1.ffn_lat_up.weight".into(),
                stacks: [
                    "blk.1.ffn_up_exps.weight".into(),
                    "blk.1.ffn_down_exps.weight".into(),
                ],
                shared: Some([
                    "blk.1.ffn_up_shexp.weight".into(),
                    "blk.1.ffn_down_shexp.weight".into(),
                ]),
                store_slot: 0,
            })),
        },
    ];
    let shape = LoopShape {
        hidden: HIDDEN,
        feed_forward: EXPERT_INTER,
        heads_q: HQ,
        heads_kv: HKV,
        head_dim: HD,
        delta_key_heads: 0,
        delta_key_dim: 0,
        delta_value_heads: 0,
        delta_value_dim: 0,
        conv_kernel: 1,
        vocab: VOCAB,
        context: CACHE_ROWS,
        eps: EPS,
    };
    let inv_freq: Vec<f32> = (0..(ROT_DIMS / 2))
        .map(|i| 1.0 / FREQ_BASE.powf(2.0 * i as f32 / ROT_DIMS as f32))
        .collect();
    let plan_spec = StepPlanSpec::from_parts(
        FAMILY,
        [0, 0, 0, 1],
        [HQ, HKV, HD],
        false,
        (
            ROT_DIMS,
            [ROT_DIMS / 2, 0, 0, 0],
            FREQ_BASE,
            1.0,
            CACHE_ROWS,
        ),
    )
    .with_layers_of(&layers)
    .expect("layers plan");
    let attn_dims = attend::Dims {
        heads: HQ,
        kv_heads: HKV,
        head_dim: HD,
        scale: 1.0 / (HD as f32).sqrt(),
        eps: EPS,
        rot_dims: ROT_DIMS,
        freq_base: FREQ_BASE,
        row_splits: MAX_SPLITS,
    };
    StepSpec {
        family: FAMILY,
        shape,
        routing: Routing::PLAIN,
        layers,
        experts: None,
        gated_shared: false,
        dense_ff: DENSE_FF,
        shared_ff: SHARED_FF,
        has_gate: false,
        delta_dims: delta::Dims {
            key_heads: 0,
            key_dim: 0,
            value_heads: 0,
            value_dim: 0,
            conv_kernel: 1,
            conv_dim: 0,
        },
        attn_dims,
        attn_slot_dims: vec![attn_dims],
        attn_slot_window: vec![None],
        inv_freq,
        softcap: None,
        embed_norm_eps: None,
        mamba_dims: None,
        ungated_moe_rule: None,
        extensions: StepExtensions {
            streams: BRANCHES,
            static_hyper: with_static_hyper.then(|| StaticHyperSpec {
                branches: BRANCHES,
                head_read: "hc_head_read.weight".into(),
            }),
            latent_ungated: Some(LatentUngatedConfig {
                latent: LATENT,
                experts: EXPERTS,
                top_k: TOP_K,
                shared_ff: SHARED_FF,
                clamp: CLAMP,
                eps: EPS,
                router_bias_on_logits: true,
                routed_scale: ROUTED_SCALE,
                stage_slots: 2,
                expert_inter: EXPERT_INTER,
            }),
            ungated_expert_store: store,
            ..StepExtensions::default()
        },
        plan_spec,
    }
}

fn open_store(
    ctx: &CudaContext,
    gguf: Arc<GgufWeights>,
    resident_layers: usize,
    host_budget_bytes: u64,
) -> UngatedExpertStore {
    UngatedExpertStore::from_gguf(
        ctx,
        gguf,
        &[UngatedLayerNames {
            up: "blk.1.ffn_up_exps.weight".into(),
            down: "blk.1.ffn_down_exps.weight".into(),
        }],
        UngatedStoreConfig {
            hidden: LATENT,
            inter: EXPERT_INTER,
            experts: EXPERTS,
            top_k: TOP_K,
            stage_slots: 2,
            resident_layers,
            host_budget_bytes,
            host_mapped: false,
            clamp: CLAMP,
        },
    )
    .expect("open ungated store")
}

fn read_logits(step: &LoopStep<'_>) -> Vec<f32> {
    let mut bytes = vec![0u8; VOCAB * 4];
    step.logits_row()
        .read_at(&step.stream, 0, &mut bytes)
        .expect("read logits");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn loop_step_static_hyper_latent_ungated_matches_oracle_all_tiers() {
    if !device_present("loop_step_static_hyper_latent_ungated_matches_oracle_all_tiers") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let (weights, synth_ref, _tmp, gguf) = build_fixture(&ctx);
    let embeds = rand_vec(4 * HIDDEN, 909, 0.5);
    let mut ref_kv = RefKv {
        k: Vec::new(),
        v: Vec::new(),
    };
    let expected: Vec<Vec<f32>> = (0..4)
        .map(|pos| synth_ref.step(&embeds[pos * HIDDEN..(pos + 1) * HIDDEN], pos, &mut ref_kv))
        .collect();

    let mut baseline_seq: Option<Vec<Vec<f32>>> = None;
    for (label, resident, host_budget) in [
        ("resident", 1usize, 0u64),
        ("host_pinned", 0usize, u64::MAX),
        ("disk", 0usize, 0u64),
    ] {
        let store = open_store(&ctx, Arc::clone(&gguf), resident, host_budget);
        let mut none_store = None;
        let mut step = LoopStep::open_spec_with(
            Rc::clone(&ctx),
            &weights,
            build_spec(Some(store), true),
            CACHE_ROWS,
            false,
            None,
            &mut none_store,
            false,
            CACHE_ROWS,
            PREFILL_ROWS,
            Some(crate::family::kv_format::KvTransformMeta::NONE),
            (1, 0),
        )
        .expect("open static-hyper LoopStep");
        let ledger = Arc::new(ResourceLedger::discrete(16 << 30, 16 << 30));
        step.bind_accounting_ledger(&ledger);
        step.dq = true;
        step.exact_chunks = true;

        let mut seq = Vec::new();
        for pos in 0..4 {
            step.decode(&embeds[pos * HIDDEN..(pos + 1) * HIDDEN], pos)
                .expect("decode exact");
            assert!(!step.replayed(), "{label}: graph capture must stay off");
            let got = read_logits(&step);
            let diff = max_abs_diff(&got, &expected[pos]);
            assert!(diff <= 2e-2, "{label} pos {pos}: max diff {diff} > 2e-2");
            seq.push(got);
        }
        if let Some(base) = &baseline_seq {
            for pos in 0..4 {
                assert!(
                    max_abs_diff(&seq[pos], &base[pos]) <= 1e-6,
                    "{label} diverges from resident at pos {pos}"
                );
            }
        } else {
            baseline_seq = Some(seq.clone());
        }

        // Chunked prefill (3 + 1) parity vs sequential decode.
        step.reset().expect("reset");
        step.prefill(&embeds[..3 * HIDDEN], 0).expect("prefill 3");
        assert!(
            max_abs_diff(&read_logits(&step), &seq[2]) <= 1e-2,
            "{label}: prefill pos 2 diverged"
        );
        step.decode(&embeds[3 * HIDDEN..], 3).expect("decode 3");
        assert!(
            max_abs_diff(&read_logits(&step), &seq[3]) <= 1e-2,
            "{label}: post-prefill pos 3 diverged"
        );

        let st = step.ungated_expert_store().expect("store").borrow();
        assert!(st.resource_ledger().is_some());
        match label {
            "resident" => assert_eq!(st.resident_layer_count(), 1),
            "host_pinned" => {
                assert_eq!(st.host_pinned_layer_count(), 1);
                assert!(st.pinned_stage_calls() > 0);
            }
            "disk" => {
                assert_eq!(st.disk_layer_count(), 1);
                assert!(st.disk_stage_calls() > 0);
            }
            _ => unreachable!(),
        }
    }
    eprintln!("STATIC_HYPER_UNGATED_LATENT_ALL_TIERS_OK=1");
}

#[test]
fn loop_step_static_hyper_latent_validation_fails_closed() {
    if !device_present("loop_step_static_hyper_latent_validation_fails_closed") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let (weights, _, _tmp, gguf) = build_fixture(&ctx);
    let try_open = |spec: StepSpec| {
        let mut none_store = None;
        LoopStep::open_spec_with(
            Rc::clone(&ctx),
            &weights,
            spec,
            CACHE_ROWS,
            false,
            None,
            &mut none_store,
            false,
            CACHE_ROWS,
            PREFILL_ROWS,
            Some(crate::family::kv_format::KvTransformMeta::NONE),
            (1, 0),
        )
        .err()
    };

    // 1. Missing static_hyper spec.
    let s1 = build_spec(Some(open_store(&ctx, Arc::clone(&gguf), 1, 0)), false);
    assert!(try_open(s1).is_some(), "missing static_hyper must fail");

    // 2. Missing ungated_expert_store.
    let s2 = build_spec(None, true);
    assert!(try_open(s2).is_some(), "missing store must fail");

    // 3. Mismatched latent config vs store config.
    let mut s3 = build_spec(Some(open_store(&ctx, Arc::clone(&gguf), 1, 0)), true);
    s3.extensions.latent_ungated.as_mut().unwrap().latent = LATENT + 16;
    assert!(try_open(s3).is_some(), "latent mismatch must fail");

    // 4. Speculative verify rejected on static-hyper step.
    let mut none_store = None;
    let mut step = LoopStep::open_spec_with(
        Rc::clone(&ctx),
        &weights,
        build_spec(Some(open_store(&ctx, Arc::clone(&gguf), 1, 0)), true),
        CACHE_ROWS,
        false,
        None,
        &mut none_store,
        false,
        CACHE_ROWS,
        PREFILL_ROWS,
        Some(crate::family::kv_format::KvTransformMeta::NONE),
        (1, 0),
    )
    .expect("valid open");
    assert!(step.enable_verify_spec(1).is_err());
}
