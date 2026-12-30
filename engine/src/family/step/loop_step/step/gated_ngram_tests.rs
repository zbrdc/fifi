//! Synthetic 2-layer Qwen4 CUDA GPU parity and fail-closed tests for `LoopStep`:
//! - Layer 0: `Site::Gated` (`F16` mixer / `Q80AndF16` forward), `Mixer::Delta`
//!   (`DeltaNames::fused`, `GdnHeadsForm::AddEpsSigmoid`), `Forward::Routed` (gated shared)
//! - PLE n-gram block before layer 1: `IQ4_NL` table (`ngram = 2`, `conv_kernel = 4`)
//! - Layer 1: `Site::Gated`, `Mixer::Attend` (`Scoring::Sparse`, `Int8G32` indexer,
//!   `budget = 4`, `ratio = 4`, `F16` KV), `Forward::Routed` (gated shared)
//! - Head: gated `output_hc_{norm,down,up}.weight` (`F16`) + `output.weight`

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use half::f16;

use super::*;
use crate::family::project::cuda::{CudaWeight, CudaWeights};
use crate::family::spec::IndexerGeometry;
use crate::family::step::delta::{DeltaNames, GdnHeadsForm};
use crate::family::step::indexer::{Indexer, IndexerNames};
use crate::family::step::input_rows::{LoopStepNgramSpec, NgramRowSource, RowPlan};
use crate::family::step::layout::{QsaIndexFormat, QsaIndexerSpec};
use crate::family::step::recipe::{Forward, Layer, Mixer, Scoring, Site};
use crate::family::step::rows::HyperDtype;
use crate::family::step::site::GatedSpec;
use crate::kernels::cuda::resident::dense_gemv::DenseDtype;
use crate::kernels::cuda::{CudaContext, QuantTensor, device_present};
use crate::weights::{GgufType, KVALUES_IQ4NL, dequantize};

const FAMILY: &str = "qwen4_synth";
const BRANCHES: usize = 4;
const HIDDEN: usize = 256;
const WIDTH: usize = BRANCHES * HIDDEN;
const RANK: usize = 32;
const EPS: f32 = 1e-6;
const KH: usize = 2;
const KD: usize = 128;
const VH: usize = 4;
const VD: usize = 128;
const CONV_K: usize = 4;
const CONV_DIM: usize = (2 * KH + VH) * VD;
const V_DIM: usize = VH * VD;
const HQ: usize = 4;
const HKV: usize = 1;
const HD: usize = 256;
const ROT_DIMS: usize = 32;
const FREQ_BASE: f32 = 10_000.0;
const IDX_HEADS: usize = 2;
const IDX_DIM: usize = 32;
const RATIO: usize = 4;
const BUDGET: usize = 4;
const EXPERTS: usize = 4;
const USED: usize = 2;
const FF: usize = 256;
const SHARED_FF: usize = 256;
const VOCAB: usize = 64;
const NGRAM_ORDER: usize = 2;
const NGRAM_ROWS_PER_TOK: usize = 2;
const NGRAM_ROW_DIM: usize = 32;
const NGRAM_ROW_BYTES: usize = 18;
const NGRAM_EMBED: usize = NGRAM_ROWS_PER_TOK * NGRAM_ROW_DIM;
const NGRAM_CONV_K: usize = 4;
const NGRAM_SCALE: f32 = 0.25;
const CACHE_ROWS: usize = 16;
const PREFILL_ROWS: usize = 8;

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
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

fn encode_f16(len: usize, seed: u64, scale: f32) -> (Vec<u8>, Vec<f64>) {
    let mut data = Vec::with_capacity(len * 2);
    let mut decoded = Vec::with_capacity(len);
    let mut rng = seed;
    for _ in 0..len {
        let h = f16::from_f32(lcg(&mut rng) * scale);
        data.extend_from_slice(&h.to_le_bytes());
        decoded.push(f64::from(h.to_f32()));
    }
    (data, decoded)
}

fn encode_iq4_nl_table(vocab: usize, seed: u64) -> Vec<u8> {
    let mut data = vec![0u8; vocab * NGRAM_ROW_BYTES];
    let mut rng = seed;
    for r in 0..vocab {
        let off = r * NGRAM_ROW_BYTES;
        let d = f16::from_f32(0.08 + 0.04 * (lcg(&mut rng) + 1.0));
        data[off..off + 2].copy_from_slice(&d.to_le_bytes());
        for j in 0..16 {
            let lo = ((lcg(&mut rng) + 1.0) * 7.5).round().clamp(0.0, 15.0) as u8;
            let hi = ((lcg(&mut rng) + 1.0) * 7.5).round().clamp(0.0, 15.0) as u8;
            data[off + 2 + j] = lo | (hi << 4);
        }
    }
    assert_eq!(KVALUES_IQ4NL.len(), 16);
    data
}

struct SynthNgramSource {
    table: Vec<u8>,
}

impl NgramRowSource for SynthNgramSource {
    fn row_dim(&self) -> usize {
        NGRAM_ROW_DIM
    }
    fn row_bytes(&self) -> usize {
        NGRAM_ROW_BYTES
    }
    fn plan(&self, history: &[u32], token: u32) -> Result<RowPlan, EngError> {
        let prev = history.last().copied().unwrap_or(0);
        let r0 = u64::from(token % VOCAB as u32);
        let r1 = u64::from((prev.wrapping_mul(3).wrapping_add(token)) % VOCAB as u32);
        Ok(RowPlan {
            rows: vec![r0, r1],
            history: vec![token],
        })
    }
    fn read_rows(&self, rows: &[u64], out: &mut Vec<u8>) -> Result<(), EngError> {
        for &row in rows {
            let off = row as usize * NGRAM_ROW_BYTES;
            out.extend_from_slice(&self.table[off..off + NGRAM_ROW_BYTES]);
        }
        Ok(())
    }
}

struct Builder {
    ctx: Rc<CudaContext>,
    weights: Vec<CudaWeight>,
    refs: HashMap<String, Vec<f64>>,
}

impl Builder {
    fn new(ctx: Rc<CudaContext>) -> Self {
        Self {
            ctx,
            weights: Vec::new(),
            refs: HashMap::new(),
        }
    }

    fn q8_native(&mut self, name: &str, rows: usize, k: usize, seed: u64, scale: f32) {
        let (bytes, decoded) = encode_q8_0(rows, k, seed, scale);
        let source_len = bytes.len();
        let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
            dst.copy_from_slice(&bytes[at..at + dst.len()]);
            Ok(())
        };
        let weight = self
            .ctx
            .upload_native(
                QuantTensor {
                    name: "synth",
                    ty: GgufType::Q80,
                    n_rows: rows,
                    k,
                    source_len,
                },
                1 << 20,
                &mut read,
            )
            .expect("upload q8_0 native");
        self.weights.push(CudaWeight::Native {
            name: name.to_owned(),
            weight,
        });
        self.refs.insert(name.to_owned(), decoded);
    }

    fn raw_f32(&mut self, name: &str, vals: Vec<f32>) {
        let buffer = self.ctx.upload(&le_f32(&vals)).expect("upload raw f32");
        self.weights.push(CudaWeight::Raw {
            name: name.to_owned(),
            ty: GgufType::F32,
            buffer,
        });
        self.refs
            .insert(name.to_owned(), vals.into_iter().map(f64::from).collect());
    }

    fn raw_f16(&mut self, name: &str, len: usize, seed: u64, scale: f32) {
        let (bytes, decoded) = encode_f16(len, seed, scale);
        let buffer = self.ctx.upload(&bytes).expect("upload raw f16");
        self.weights.push(CudaWeight::Raw {
            name: name.to_owned(),
            ty: GgufType::F16,
            buffer,
        });
        self.refs.insert(name.to_owned(), decoded);
    }

    fn raw_q8_0(&mut self, name: &str, rows: usize, cols: usize, seed: u64, scale: f32) {
        let (bytes, decoded) = encode_q8_0(rows, cols, seed, scale);
        let buffer = self.ctx.upload(&bytes).expect("upload raw q8_0");
        self.weights.push(CudaWeight::Raw {
            name: name.to_owned(),
            ty: GgufType::Q80,
            buffer,
        });
        self.refs.insert(name.to_owned(), decoded);
    }

    fn add_hyper_half(&mut self, prefix: &str, dtype: HyperDtype, seed: u64) {
        self.raw_f16(&format!("{prefix}_norm.weight"), WIDTH, seed, 0.25);
        match dtype {
            HyperDtype::F16 | HyperDtype::Bf16 => {
                self.raw_f16(
                    &format!("{prefix}_down.weight"),
                    RANK * WIDTH,
                    seed + 1,
                    0.08,
                );
                self.raw_f16(&format!("{prefix}_up.weight"), WIDTH * RANK, seed + 2, 0.25);
            }
            HyperDtype::Q80AndF16 => {
                self.raw_q8_0(
                    &format!("{prefix}_down.weight"),
                    RANK,
                    WIDTH,
                    seed + 1,
                    0.002,
                );
                self.raw_q8_0(&format!("{prefix}_up.weight"), WIDTH, RANK, seed + 2, 0.006);
            }
        }
        self.raw_f16(
            &format!("{prefix}_inject.weight"),
            BRANCHES * WIDTH,
            seed + 3,
            0.08,
        );
    }

    fn add_moe(&mut self, stem: &str, seed: u64) {
        let mut rng = seed;
        let router: Vec<f32> = (0..EXPERTS * HIDDEN)
            .map(|_| lcg(&mut rng) * 0.08)
            .collect();
        self.raw_f32(&format!("{stem}.ffn_gate_inp.weight"), router);
        let sg: Vec<f32> = (0..HIDDEN).map(|_| lcg(&mut rng) * 0.05).collect();
        self.raw_f32(&format!("{stem}.ffn_gate_inp_shexp.weight"), sg);
        self.q8_native(
            &format!("{stem}.ffn_gate_exps.weight"),
            EXPERTS * FF,
            HIDDEN,
            seed + 1,
            0.002,
        );
        self.q8_native(
            &format!("{stem}.ffn_up_exps.weight"),
            EXPERTS * FF,
            HIDDEN,
            seed + 2,
            0.002,
        );
        self.q8_native(
            &format!("{stem}.ffn_down_exps.weight"),
            EXPERTS * HIDDEN,
            FF,
            seed + 3,
            0.002,
        );
        self.q8_native(
            &format!("{stem}.ffn_gate_shexp.weight"),
            SHARED_FF,
            HIDDEN,
            seed + 4,
            0.002,
        );
        self.q8_native(
            &format!("{stem}.ffn_up_shexp.weight"),
            SHARED_FF,
            HIDDEN,
            seed + 5,
            0.002,
        );
        self.q8_native(
            &format!("{stem}.ffn_down_shexp.weight"),
            HIDDEN,
            SHARED_FF,
            seed + 6,
            0.002,
        );
    }
}

struct SynthRef {
    inv_freq: Vec<f32>,
    ple_table: Vec<u8>,
    tensors: HashMap<String, Vec<f64>>,
    eviction_checks: Mutex<usize>,
}

struct RefState {
    conv_ring: Vec<f64>,
    rec: Vec<f64>,
    history: Vec<u32>,
    ple_ring: Vec<f64>,
    k_cache: Vec<Vec<f64>>,
    v_cache: Vec<Vec<f64>>,
    idx_ring: Vec<Vec<f64>>,
    idx_keys: Vec<Vec<f64>>,
}

impl RefState {
    fn new() -> Self {
        Self {
            conv_ring: vec![0.0; CONV_DIM * (CONV_K - 1)],
            rec: vec![0.0; VH * KD * VD],
            history: Vec::new(),
            ple_ring: vec![0.0; WIDTH * (NGRAM_CONV_K - 1) * NGRAM_ORDER],
            k_cache: vec![vec![0.0; HKV * HD]; CACHE_ROWS],
            v_cache: vec![vec![0.0; HKV * HD]; CACHE_ROWS],
            idx_ring: vec![vec![0.0; IDX_DIM]; RATIO],
            idx_keys: Vec::new(),
        }
    }
}

impl SynthRef {
    fn w(&self, name: &str) -> &[f64] {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing ref tensor {name}"))
    }

    fn matvec_slice(w: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        (0..rows)
            .map(|r| {
                w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x)
                    .map(|(&a, &b)| a * b)
                    .sum()
            })
            .collect()
    }

    fn matvec(&self, name: &str, x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        Self::matvec_slice(self.w(name), x, rows, cols)
    }

    fn sigmoid(x: f64) -> f64 {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        }
    }

    fn silu(x: f64) -> f64 {
        x * Self::sigmoid(x)
    }

    fn rms_plain(x: &[f64], w: &[f64]) -> Vec<f64> {
        let ss: f64 = x.iter().map(|&v| v * v).sum();
        let denom = (ss / x.len() as f64 + f64::from(EPS)).sqrt();
        x.iter().zip(w).map(|(&v, &wi)| v * wi / denom).collect()
    }

    fn rms_zero_centered(x: &[f64], w: &[f64]) -> Vec<f64> {
        let ss: f64 = x.iter().map(|&v| v * v).sum();
        let denom = (ss / x.len() as f64 + f64::from(EPS)).sqrt();
        x.iter()
            .zip(w)
            .map(|(&v, &wi)| v * (1.0 + wi) / denom)
            .collect()
    }

    fn rope(x: &mut [f64], inv_freq: &[f32], pos: usize) {
        let half = inv_freq.len();
        for j in 0..half {
            let (sn, cs) = (pos as f64 * f64::from(inv_freq[j])).sin_cos();
            let (a, b) = (x[j], x[j + half]);
            x[j] = a * cs - b * sn;
            x[j + half] = a * sn + b * cs;
        }
    }

    fn round_trip_int8g32(src: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; src.len()];
        for g in 0..(src.len() / 32) {
            let lo = g * 32;
            let amax = src[lo..lo + 32]
                .iter()
                .fold(0.0f64, |acc, &v| acc.max(v.abs()));
            let scale = f16::from_f32((amax as f32) / 127.0).to_f64();
            for (dst, &val) in out[lo..lo + 32].iter_mut().zip(&src[lo..lo + 32]) {
                let q = if scale == 0.0 || !scale.is_finite() {
                    0.0f32
                } else {
                    ((val as f32) / (scale as f32))
                        .round_ties_even()
                        .clamp(-127.0, 127.0)
                };
                *dst = f64::from(q) * scale;
            }
        }
        out
    }

    fn hyper_read(
        &self,
        resid: &[f64],
        prefix: &str,
        with_inject: bool,
    ) -> (Vec<f64>, Option<Vec<f64>>) {
        let nw = self.w(&format!("{prefix}_norm.weight"));
        let mut normed = vec![0.0; WIDTH];
        for b in 0..BRANCHES {
            let off = b * HIDDEN;
            normed[off..off + HIDDEN].copy_from_slice(&Self::rms_zero_centered(
                &resid[off..off + HIDDEN],
                &nw[off..off + HIDDEN],
            ));
        }
        let bf = BRANCHES as f64;
        let low: Vec<f64> = self
            .matvec(&format!("{prefix}_down.weight"), &normed, RANK, WIDTH)
            .into_iter()
            .map(|v| Self::silu(v / bf))
            .collect();
        let gate = with_inject.then(|| {
            self.matvec(&format!("{prefix}_inject.weight"), &normed, BRANCHES, WIDTH)
                .into_iter()
                .map(|v| 2.0 * Self::sigmoid(v / bf))
                .collect()
        });
        let mix = self.matvec(&format!("{prefix}_up.weight"), &low, WIDTH, RANK);
        let mixed: Vec<f64> = (0..HIDDEN)
            .map(|d| {
                (0..BRANCHES)
                    .map(|b| Self::sigmoid(mix[b * HIDDEN + d]) * normed[b * HIDDEN + d])
                    .sum::<f64>()
                    / bf
            })
            .collect();
        (mixed, gate)
    }

    fn hyper_apply(resid: &mut [f64], gate: &[f64], branch: &[f64]) {
        for b in 0..BRANCHES {
            for d in 0..HIDDEN {
                resid[b * HIDDEN + d] += gate[b] * branch[d];
            }
        }
    }

    fn delta_step(&self, x: &[f64], conv_ring: &mut [f64], rec: &mut [f64]) -> Vec<f64> {
        let q_dim = KH * KD;
        let qkv_gate = self.matvec("blk.0.attn_qkv_gate.weight", x, CONV_DIM + V_DIM, HIDDEN);
        let ba = self.matvec("blk.0.ssm_beta_alpha.weight", x, 2 * VH, HIDDEN);
        let taps = self.w("blk.0.ssm_conv1d.weight");
        let mut conv = vec![0.0; CONV_DIM];
        for c in 0..CONV_DIM {
            let mut acc = taps[c * CONV_K + (CONV_K - 1)] * qkv_gate[c];
            for k in 0..(CONV_K - 1) {
                acc += taps[c * CONV_K + k] * conv_ring[c * (CONV_K - 1) + k];
            }
            conv[c] = Self::silu(acc);
            conv_ring.copy_within(
                (c * (CONV_K - 1) + 1)..((c + 1) * (CONV_K - 1)),
                c * (CONV_K - 1),
            );
            conv_ring[c * (CONV_K - 1) + (CONV_K - 2)] = qkv_gate[c];
        }
        let a_w = self.w("blk.0.ssm_a");
        let dt_b = self.w("blk.0.ssm_dt.bias");
        let norm_w = self.w("blk.0.ssm_norm.weight");
        let z = &qkv_gate[CONV_DIM..];
        let mut read = vec![0.0; V_DIM];
        let inv_sqrt_d = 1.0 / (KD as f64).sqrt();
        for h in 0..VH {
            let k_head = h % KH;
            let q_raw = &conv[k_head * KD..(k_head + 1) * KD];
            let k_raw = &conv[q_dim + k_head * KD..q_dim + (k_head + 1) * KD];
            let v_raw = &conv[2 * q_dim + h * VD..2 * q_dim + (h + 1) * VD];
            let q_ss: f64 = q_raw.iter().map(|&u| u * u).sum();
            let k_ss: f64 = k_raw.iter().map(|&u| u * u).sum();
            let q_inv = 1.0 / (q_ss + f64::from(EPS)).sqrt() * inv_sqrt_d;
            let k_inv = 1.0 / (k_ss + f64::from(EPS)).sqrt();
            let sq: Vec<f64> = q_raw.iter().map(|&u| u * q_inv).collect();
            let sk: Vec<f64> = k_raw.iter().map(|&u| u * k_inv).collect();
            let alpha = ba[VH + h] + dt_b[h];
            let sp = if alpha > 20.0 {
                alpha
            } else {
                (1.0 + alpha.exp()).ln()
            };
            let decay = (sp * a_w[h]).exp();
            let beta = Self::sigmoid(ba[h]);
            let st = &mut rec[h * KD * VD..(h + 1) * KD * VD];
            let mut o = vec![0.0; VD];
            for j in 0..VD {
                let mut pred = 0.0;
                for i in 0..KD {
                    st[i * VD + j] *= decay;
                    pred += st[i * VD + j] * sk[i];
                }
                let delta = (v_raw[j] - pred) * beta;
                let mut oj = 0.0;
                for i in 0..KD {
                    st[i * VD + j] += sk[i] * delta;
                    oj += st[i * VD + j] * sq[i];
                }
                o[j] = oj;
            }
            let o_norm = Self::rms_plain(&o, norm_w);
            // GdnForm::FLASH_NEXT_GGUF applies sigmoid(z), not silu(z).
            for j in 0..VD {
                read[h * VD + j] = o_norm[j] * Self::sigmoid(z[h * VD + j]);
            }
        }
        self.matvec("blk.0.ssm_out.weight", &read, HIDDEN, V_DIM)
    }

    fn moe_step(&self, stem: &str, x: &[f64]) -> Vec<f64> {
        let logits = self.matvec(&format!("{stem}.ffn_gate_inp.weight"), x, EXPERTS, HIDDEN);
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let mut probs: Vec<(usize, f64)> = exps
            .into_iter()
            .enumerate()
            .map(|(i, e)| (i, e / sum_e))
            .collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let top_sum: f64 = probs[..USED].iter().map(|p| p.1).sum();
        let g_exps = self.w(&format!("{stem}.ffn_gate_exps.weight"));
        let u_exps = self.w(&format!("{stem}.ffn_up_exps.weight"));
        let d_exps = self.w(&format!("{stem}.ffn_down_exps.weight"));
        let mut out = vec![0.0; HIDDEN];
        for &(eid, raw_p) in &probs[..USED] {
            let weight = raw_p / top_sum;
            let g_off = eid * FF * HIDDEN;
            let d_off = eid * HIDDEN * FF;
            let g = Self::matvec_slice(&g_exps[g_off..g_off + FF * HIDDEN], x, FF, HIDDEN);
            let u = Self::matvec_slice(&u_exps[g_off..g_off + FF * HIDDEN], x, FF, HIDDEN);
            let act: Vec<f64> = g
                .into_iter()
                .zip(u)
                .map(|(gi, ui)| Self::silu(gi) * ui)
                .collect();
            let down = Self::matvec_slice(&d_exps[d_off..d_off + HIDDEN * FF], &act, HIDDEN, FF);
            for (dst, &dv) in out.iter_mut().zip(&down) {
                *dst += weight * dv;
            }
        }
        let sg_w = self.w(&format!("{stem}.ffn_gate_inp_shexp.weight"));
        let sg_gate = Self::sigmoid(sg_w.iter().zip(x).map(|(&a, &b)| a * b).sum());
        let sg = self.matvec(
            &format!("{stem}.ffn_gate_shexp.weight"),
            x,
            SHARED_FF,
            HIDDEN,
        );
        let su = self.matvec(&format!("{stem}.ffn_up_shexp.weight"), x, SHARED_FF, HIDDEN);
        let s_act: Vec<f64> = sg
            .into_iter()
            .zip(su)
            .map(|(gi, ui)| Self::silu(gi) * ui)
            .collect();
        let s_down = self.matvec(
            &format!("{stem}.ffn_down_shexp.weight"),
            &s_act,
            HIDDEN,
            SHARED_FF,
        );
        for (dst, &sv) in out.iter_mut().zip(&s_down) {
            *dst += sg_gate * sv;
        }
        out
    }

    fn ple_step(&self, tok: u32, history: &mut Vec<u32>, resid: &mut [f64], ring: &mut [f64]) {
        let prev = history.last().copied().unwrap_or(0);
        *history = vec![tok];
        let r0 = (tok as usize) % VOCAB;
        let r1 = (prev as usize * 3 + tok as usize) % VOCAB;
        let mut raw = Vec::with_capacity(NGRAM_ROWS_PER_TOK * NGRAM_ROW_BYTES);
        for r in [r0, r1] {
            let off = r * NGRAM_ROW_BYTES;
            raw.extend_from_slice(&self.ple_table[off..off + NGRAM_ROW_BYTES]);
        }
        let decoded: Vec<f64> = dequantize(GgufType::Iq4Nl, &raw)
            .expect("ref dequantize iq4_nl")
            .into_iter()
            .map(|v| f64::from(v) * f64::from(NGRAM_SCALE))
            .collect();
        let keys = self.matvec("blk.1.ple_key.weight", &decoded, WIDTH, NGRAM_EMBED);
        let val = self.matvec("blk.1.ple_value.weight", &decoded, HIDDEN, NGRAM_EMBED);
        let nk = self.w("blk.1.ple_norm_key.weight");
        let nq = self.w("blk.1.ple_norm_query.weight");
        let nc = self.w("blk.1.ple_norm_conv.weight");
        let conv = self.w("blk.1.ple_conv1d.weight");
        let mut gated = vec![0.0; WIDTH];
        let mut normed = vec![0.0; WIDTH];
        for b in 0..BRANCHES {
            let (lo, hi) = (b * HIDDEN, (b + 1) * HIDDEN);
            let kn = Self::rms_zero_centered(&keys[lo..hi], &nk[lo..hi]);
            let qn = Self::rms_zero_centered(&resid[lo..hi], &nq[lo..hi]);
            let dot: f64 = kn.iter().zip(&qn).map(|(a, c)| a * c).sum();
            let d = dot / (HIDDEN as f64).sqrt();
            let shaped = d.abs().max(1e-6).sqrt().copysign(d);
            let g = Self::sigmoid(shaped);
            for (dst, &vi) in gated[lo..hi].iter_mut().zip(&val) {
                *dst = g * vi;
            }
            normed[lo..hi].copy_from_slice(&Self::rms_zero_centered(&gated[lo..hi], &nc[lo..hi]));
        }
        let taps = NGRAM_CONV_K - 1;
        let stride = taps * NGRAM_ORDER;
        for c in 0..WIDTH {
            let kw = &conv[c * NGRAM_CONV_K..(c + 1) * NGRAM_CONV_K];
            let slot = &mut ring[c * stride..(c + 1) * stride];
            let mut acc = kw[taps] * normed[c];
            for (k, &wk) in kw[..taps].iter().enumerate() {
                acc += wk * slot[k * NGRAM_ORDER];
            }
            resid[c] += gated[c] + acc * Self::sigmoid(acc);
            slot.copy_within(1..stride, 0);
            slot[stride - 1] = normed[c];
        }
    }

    fn sparse_attn_step(&self, x: &[f64], pos: usize, state: &mut RefState) -> Vec<f64> {
        let qg = self.matvec("blk.1.attn_q.weight", x, 2 * HQ * HD, HIDDEN);
        let k_proj = self.matvec("blk.1.attn_k.weight", x, HKV * HD, HIDDEN);
        let v_proj = self.matvec("blk.1.attn_v.weight", x, HKV * HD, HIDDEN);
        let qn_w = self.w("blk.1.attn_q_norm.weight");
        let kn_w = self.w("blk.1.attn_k_norm.weight");
        let mut qs = Vec::with_capacity(HQ);
        let mut gs = Vec::with_capacity(HQ);
        for h in 0..HQ {
            let off = h * 2 * HD;
            let mut qh = Self::rms_plain(&qg[off..off + HD], qn_w);
            Self::rope(&mut qh, &self.inv_freq, pos);
            qs.push(qh);
            gs.push(qg[off + HD..off + 2 * HD].to_vec());
        }
        for kh in 0..HKV {
            let off = kh * HD;
            let mut k_h = Self::rms_plain(&k_proj[off..off + HD], kn_w);
            Self::rope(&mut k_h, &self.inv_freq, pos);
            state.k_cache[pos][off..off + HD].copy_from_slice(&k_h);
            state.v_cache[pos][off..off + HD].copy_from_slice(&v_proj[off..off + HD]);
        }
        let iq_raw = self.matvec(
            "blk.1.indexer.q_proj.weight",
            x,
            IDX_HEADS * IDX_DIM,
            HIDDEN,
        );
        let ik_raw = self.matvec("blk.1.indexer.k_proj.weight", x, IDX_DIM, HIDDEN);
        let iqn_w = self.w("blk.1.indexer.q_norm.weight");
        let ikn_w = self.w("blk.1.indexer.k_norm.weight");
        state.idx_ring[pos % RATIO] = ik_raw;
        if (pos + 1).is_multiple_of(RATIO) {
            let mut pooled = vec![0.0; IDX_DIM];
            for row in state.idx_ring.iter().take(RATIO) {
                for (dst, &vd) in pooled.iter_mut().zip(row) {
                    *dst += vd / RATIO as f64;
                }
            }
            let mut kn = Self::rms_zero_centered(&pooled, ikn_w);
            Self::rope(&mut kn, &self.inv_freq, (pos / RATIO) * RATIO);
            state.idx_keys.push(Self::round_trip_int8g32(&kn));
        }
        let complete = (pos + 1) / RATIO;
        let budget_blocks = BUDGET / RATIO;
        let mut chosen: Vec<usize> = if complete <= budget_blocks {
            (0..complete).collect()
        } else {
            let mut q_idx = Vec::with_capacity(IDX_HEADS);
            for h in 0..IDX_HEADS {
                let mut qh =
                    Self::rms_zero_centered(&iq_raw[h * IDX_DIM..(h + 1) * IDX_DIM], iqn_w);
                Self::rope(&mut qh, &self.inv_freq, pos);
                q_idx.push(qh);
            }
            // CUDA qsa_score_int8g32_k sums max(q . k, 0) without 1/sqrt(idx_dim).
            let mut scored: Vec<(usize, f64)> = (0..complete)
                .map(|b| {
                    let s: f64 = q_idx
                        .iter()
                        .map(|qh| {
                            qh.iter()
                                .zip(&state.idx_keys[b])
                                .map(|(&a, &c)| a * c)
                                .sum::<f64>()
                                .max(0.0)
                        })
                        .sum();
                    (b, s)
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            assert!(
                (scored[0].1 - scored[1].1).abs() > 1e-3,
                "pos {pos}: expected distinct QSA block scores for unambiguous eviction, got {scored:?}"
            );
            *self.eviction_checks.lock().unwrap() += 1;
            let mut top: Vec<usize> = scored[..budget_blocks].iter().map(|s| s.0).collect();
            top.sort_unstable();
            top
        };
        let mut positions = Vec::new();
        for b in chosen.drain(..) {
            for r in 0..RATIO {
                positions.push(b * RATIO + r);
            }
        }
        for p in (complete * RATIO)..=pos {
            positions.push(p);
        }
        let scale = 1.0 / (HD as f64).sqrt();
        let group = HQ / HKV;
        let mut attended = vec![0.0; HQ * HD];
        for h in 0..HQ {
            let kh = h / group;
            let scores: Vec<f64> = positions
                .iter()
                .map(|&p| {
                    qs[h]
                        .iter()
                        .zip(&state.k_cache[p][kh * HD..(kh + 1) * HD])
                        .map(|(&a, &c)| a * c)
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for d in 0..HD {
                let v: f64 = positions
                    .iter()
                    .zip(&exps)
                    .map(|(&p, &e)| (e / sum_e) * state.v_cache[p][kh * HD + d])
                    .sum();
                attended[h * HD + d] = v * Self::sigmoid(gs[h][d]);
            }
        }
        self.matvec("blk.1.attn_output.weight", &attended, HIDDEN, HQ * HD)
    }

    fn step(&self, emb_row: &[f32], tok: u32, pos: usize, state: &mut RefState) -> Vec<f32> {
        let mut resid: Vec<f64> = emb_row.iter().map(|&v| f64::from(v)).collect();
        // blk.0
        let (x0, g0) = self.hyper_read(&resid, "blk.0.hc_attn", true);
        let d_out = self.delta_step(&x0, &mut state.conv_ring, &mut state.rec);
        Self::hyper_apply(&mut resid, g0.as_deref().unwrap(), &d_out);
        let (x0f, g0f) = self.hyper_read(&resid, "blk.0.hc_ffn", true);
        let m0 = self.moe_step("blk.0", &x0f);
        Self::hyper_apply(&mut resid, g0f.as_deref().unwrap(), &m0);
        // PLE n-gram block before layer 1
        self.ple_step(tok, &mut state.history, &mut resid, &mut state.ple_ring);
        // blk.1
        let (x1, g1) = self.hyper_read(&resid, "blk.1.hc_attn", true);
        let a_out = self.sparse_attn_step(&x1, pos, state);
        Self::hyper_apply(&mut resid, g1.as_deref().unwrap(), &a_out);
        let (x1f, g1f) = self.hyper_read(&resid, "blk.1.hc_ffn", true);
        let m1 = self.moe_step("blk.1", &x1f);
        Self::hyper_apply(&mut resid, g1f.as_deref().unwrap(), &m1);
        // Head
        let (xh, _) = self.hyper_read(&resid, "output_hc", false);
        self.matvec("output.weight", &xh, VOCAB, HIDDEN)
            .into_iter()
            .map(|v| v as f32)
            .collect()
    }
}

fn gated_half(stem: &str, kind: &str) -> [String; 4] {
    ["norm", "down", "up", "inject"].map(|part| format!("{stem}.hc_{kind}_{part}.weight"))
}

fn moe_names(stem: &str) -> moe::Names {
    moe::Names {
        router: format!("{stem}.ffn_gate_inp.weight"),
        rule: moe::Router::Softmax {
            shared_gate: format!("{stem}.ffn_gate_inp_shexp.weight"),
        },
        stacks: [
            format!("{stem}.ffn_gate_exps.weight"),
            format!("{stem}.ffn_up_exps.weight"),
            format!("{stem}.ffn_down_exps.weight"),
        ],
        shared: [
            format!("{stem}.ffn_gate_shexp.weight"),
            format!("{stem}.ffn_up_shexp.weight"),
            format!("{stem}.ffn_down_shexp.weight"),
        ],
    }
}

fn build_fixture(ctx: Rc<CudaContext>) -> (StepSpec, CudaWeights, SynthRef) {
    let mut b = Builder::new(ctx);
    let mut rng = 0x4a4a_1660_9911_2233_u64;
    b.q8_native("output.weight", VOCAB, HIDDEN, 10, 0.01);
    b.raw_f16("output_hc_norm.weight", WIDTH, 11, 0.25);
    b.raw_f16("output_hc_down.weight", RANK * WIDTH, 12, 0.08);
    b.raw_f16("output_hc_up.weight", WIDTH * RANK, 13, 0.25);

    // Layer 0: Gated (F16 mixer, Q80AndF16 forward) + DeltaNet (FLASH_NEXT_GGUF) + MoE
    b.add_hyper_half("blk.0.hc_attn", HyperDtype::F16, 100);
    b.add_hyper_half("blk.0.hc_ffn", HyperDtype::Q80AndF16, 110);
    b.q8_native(
        "blk.0.attn_qkv_gate.weight",
        CONV_DIM + V_DIM,
        HIDDEN,
        120,
        0.002,
    );
    b.q8_native("blk.0.ssm_beta_alpha.weight", 2 * VH, HIDDEN, 121, 0.002);
    b.q8_native("blk.0.ssm_out.weight", HIDDEN, V_DIM, 122, 0.0015);
    let conv_w: Vec<f32> = (0..CONV_DIM * CONV_K)
        .map(|_| lcg(&mut rng) * 0.2)
        .collect();
    b.raw_f32("blk.0.ssm_conv1d.weight", conv_w);
    b.raw_f32("blk.0.ssm_a", vec![-0.15, -0.25, -0.35, -0.45]);
    b.raw_f32("blk.0.ssm_dt.bias", vec![0.1, -0.05, 0.2, 0.0]);
    let ssm_norm: Vec<f32> = (0..VD).map(|_| 0.9 + 0.2 * (lcg(&mut rng) + 1.0)).collect();
    b.raw_f32("blk.0.ssm_norm.weight", ssm_norm);
    b.add_moe("blk.0", 130);

    // PLE n-gram block before layer 1
    let ple_table = encode_iq4_nl_table(VOCAB, 190);
    let ple_key: Vec<f32> = (0..WIDTH * NGRAM_EMBED)
        .map(|_| lcg(&mut rng) * 0.15)
        .collect();
    let ple_val: Vec<f32> = (0..HIDDEN * NGRAM_EMBED)
        .map(|_| lcg(&mut rng) * 0.15)
        .collect();
    let ple_nk: Vec<f32> = (0..WIDTH).map(|_| lcg(&mut rng) * 0.2).collect();
    let ple_nq: Vec<f32> = (0..WIDTH).map(|_| lcg(&mut rng) * 0.2).collect();
    let ple_nc: Vec<f32> = (0..WIDTH).map(|_| lcg(&mut rng) * 0.2).collect();
    let ple_conv: Vec<f32> = (0..WIDTH * NGRAM_CONV_K)
        .map(|_| lcg(&mut rng) * 0.2)
        .collect();
    b.raw_f32("blk.1.ple_key.weight", ple_key);
    b.raw_f32("blk.1.ple_value.weight", ple_val);
    b.raw_f32("blk.1.ple_norm_key.weight", ple_nk);
    b.raw_f32("blk.1.ple_norm_query.weight", ple_nq);
    b.raw_f32("blk.1.ple_norm_conv.weight", ple_nc);
    b.raw_f32("blk.1.ple_conv1d.weight", ple_conv);

    // Layer 1: Gated (F16 mixer, Q80AndF16 forward) + QSA sparse Int8G32 + MoE
    b.add_hyper_half("blk.1.hc_attn", HyperDtype::F16, 200);
    b.add_hyper_half("blk.1.hc_ffn", HyperDtype::Q80AndF16, 210);
    b.q8_native("blk.1.attn_q.weight", 2 * HQ * HD, HIDDEN, 220, 0.002);
    b.q8_native("blk.1.attn_k.weight", HKV * HD, HIDDEN, 221, 0.002);
    b.q8_native("blk.1.attn_v.weight", HKV * HD, HIDDEN, 222, 0.002);
    b.q8_native("blk.1.attn_output.weight", HIDDEN, HQ * HD, 223, 0.0015);
    let q_norm: Vec<f32> = (0..HD).map(|_| 0.9 + 0.2 * (lcg(&mut rng) + 1.0)).collect();
    let k_norm: Vec<f32> = (0..HD).map(|_| 0.9 + 0.2 * (lcg(&mut rng) + 1.0)).collect();
    b.raw_f32("blk.1.attn_q_norm.weight", q_norm);
    b.raw_f32("blk.1.attn_k_norm.weight", k_norm);
    b.q8_native(
        "blk.1.indexer.q_proj.weight",
        IDX_HEADS * IDX_DIM,
        HIDDEN,
        231,
        0.005,
    );
    b.q8_native("blk.1.indexer.k_proj.weight", IDX_DIM, HIDDEN, 231, 0.005);
    let iqn: Vec<f32> = (0..IDX_DIM).map(|_| lcg(&mut rng) * 0.2).collect();
    let ikn: Vec<f32> = (0..IDX_DIM).map(|_| lcg(&mut rng) * 0.2).collect();
    b.raw_f32("blk.1.indexer.q_norm.weight", iqn);
    b.raw_f32("blk.1.indexer.k_norm.weight", ikn);
    b.add_moe("blk.1", 240);

    let shape = LoopShape {
        hidden: HIDDEN,
        feed_forward: FF,
        heads_q: HQ,
        heads_kv: HKV,
        head_dim: HD,
        delta_key_heads: KH,
        delta_key_dim: KD,
        delta_value_heads: VH,
        delta_value_dim: VD,
        conv_kernel: CONV_K,
        vocab: VOCAB,
        context: CACHE_ROWS,
        eps: EPS,
    };
    let layers = vec![
        Layer {
            norms: [None, None],
            site: Site::Gated {
                halves: [gated_half("blk.0", "attn"), gated_half("blk.0", "ffn")],
            },
            mixer: Mixer::Delta {
                names: Box::new(DeltaNames::fused("blk.0")),
                slot: 0,
            },
            forward: Forward::Routed(moe_names("blk.0")),
        },
        Layer {
            norms: [None, None],
            site: Site::Gated {
                halves: [gated_half("blk.1", "attn"), gated_half("blk.1", "ffn")],
            },
            mixer: Mixer::Attend {
                scoring: Scoring::Sparse {
                    attend: Box::new(Scoring::rotary("blk.1".to_owned(), None, true)),
                    indexer: Box::new(Indexer {
                        names: IndexerNames {
                            query: "blk.1.indexer.q_proj.weight".to_owned(),
                            key: "blk.1.indexer.k_proj.weight".to_owned(),
                            q_norm: "blk.1.indexer.q_norm.weight".to_owned(),
                            k_norm: "blk.1.indexer.k_norm.weight".to_owned(),
                        },
                        geometry: IndexerGeometry {
                            heads: IDX_HEADS as u32,
                            key_heads: 1,
                            head_dim: IDX_DIM as u32,
                            ratio: RATIO as u32,
                            budget: BUDGET as u32,
                        },
                    }),
                },
                slot: 0,
            },
            forward: Forward::Routed(moe_names("blk.1")),
        },
    ];
    let inv_freq: Vec<f32> = (0..(ROT_DIMS / 2))
        .map(|i| 1.0 / FREQ_BASE.powf(2.0 * i as f32 / ROT_DIMS as f32))
        .collect();
    let idx_spec =
        QsaIndexerSpec::with_format(RATIO as u32, IDX_DIM as u32, QsaIndexFormat::Int8G32)
            .expect("indexer spec");
    let plan_spec = StepPlanSpec::from_parts(
        FAMILY,
        [1, CONV_DIM * (CONV_K - 1), VH * KD * VD, 1],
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
    .expect("layers plan")
    .with_indexer(idx_spec);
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
    let delta_dims = delta::Dims {
        key_heads: KH,
        key_dim: KD,
        value_heads: VH,
        value_dim: VD,
        conv_kernel: CONV_K,
        conv_dim: CONV_DIM,
    };
    let spec = StepSpec {
        family: FAMILY,
        shape,
        routing: Routing::PLAIN,
        layers,
        experts: Some((EXPERTS, USED)),
        gated_shared: true,
        dense_ff: FF,
        shared_ff: SHARED_FF,
        has_gate: true,
        delta_dims,
        attn_dims,
        attn_slot_dims: vec![attn_dims],
        attn_slot_window: vec![None],
        inv_freq: inv_freq.clone(),
        softcap: None,
        embed_norm_eps: None,
        mamba_dims: None,
        ungated_moe_rule: None,
        extensions: StepExtensions {
            streams: BRANCHES,
            gated_site: Some(GatedSpec {
                branches: BRANCHES,
                rank: RANK,
                head_names: [
                    "output_hc_norm.weight".to_owned(),
                    "output_hc_down.weight".to_owned(),
                    "output_hc_up.weight".to_owned(),
                ],
                dtypes: [HyperDtype::F16, HyperDtype::Q80AndF16, HyperDtype::F16],
                layer_dtypes: Vec::new(),
            }),
            gdn_form: GdnHeadsForm::AddEpsSigmoid,
            ngram: Some(LoopStepNgramSpec {
                layer: 1,
                branches: BRANCHES,
                hidden: HIDDEN,
                embed: NGRAM_EMBED,
                rows_per_token: NGRAM_ROWS_PER_TOK,
                row_dim: NGRAM_ROW_DIM,
                row_bytes: NGRAM_ROW_BYTES,
                conv_kernel: NGRAM_CONV_K,
                ngram: NGRAM_ORDER,
                scale: NGRAM_SCALE,
                key_dtype: DenseDtype::F32,
                value_dtype: DenseDtype::F32,
                names: [
                    "blk.1.ple_key.weight".to_owned(),
                    "blk.1.ple_value.weight".to_owned(),
                    "blk.1.ple_norm_key.weight".to_owned(),
                    "blk.1.ple_norm_query.weight".to_owned(),
                    "blk.1.ple_norm_conv.weight".to_owned(),
                    "blk.1.ple_conv1d.weight".to_owned(),
                ],
                source: Arc::new(SynthNgramSource {
                    table: ple_table.clone(),
                }),
            }),
            ..Default::default()
        },
        plan_spec,
    };
    let loaded = CudaWeights::from_weights(b.weights).expect("weights");
    let synth_ref = SynthRef {
        inv_freq,
        ple_table,
        tensors: b.refs,
        eviction_checks: Mutex::new(0),
    };
    (spec, loaded, synth_ref)
}

fn read_logits(step: &LoopStep<'_>) -> Vec<f32> {
    let mut bytes = vec![0u8; VOCAB * F32];
    step.logits_row()
        .read_at(step.stream(), 0, &mut bytes)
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

fn make_embed_rows(tokens: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(tokens.len() * WIDTH);
    for &tok in tokens {
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::from(tok);
        let row: Vec<f32> = (0..HIDDEN).map(|_| lcg(&mut rng) * 0.5).collect();
        for _ in 0..BRANCHES {
            out.extend_from_slice(&row);
        }
    }
    out
}

#[test]
fn loop_step_qwen4_gated_sparse_ngram_matches_host_reference() {
    if !device_present("loop_step_qwen4_gated_sparse_ngram_matches_host_reference") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let (spec, weights, synth_ref) = build_fixture(Rc::clone(&ctx));
    let mut none_store = None;
    let mut step = LoopStep::open_spec_with(
        ctx,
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
    .expect("open gated sparse ngram LoopStep");

    let tokens: Vec<u32> = (1..=10).collect();
    let embeds = make_embed_rows(&tokens);

    // 1. Fail-closed checks for unsupported operations on gated/n-gram steps.
    assert!(step.check_sessions().is_err());
    assert!(step.decode(&embeds[..WIDTH], 0).is_err());
    assert!(step.prefill(&embeds[..8 * WIDTH], 0).is_err());
    assert!(step.enable_verify_spec(1).is_err());
    let dummy_kept = crate::family::session::Kept {
        rows: 0,
        parts: Vec::new(),
    };
    assert!(step.put_back(&dummy_kept).is_err());

    // 2. Exact FP32-activation parity leg: sequential 10-token decode vs independent f64 reference
    //    (eviction at pos = 7, 8, 9).
    step.dq = true;
    step.exact_chunks = true;
    let mut ref_state = RefState::new();
    let mut ref_logits = Vec::with_capacity(tokens.len());
    let mut seq_logits = Vec::with_capacity(tokens.len());
    let mut max_vs_ref = 0.0f32;
    for (pos, &tok) in tokens.iter().enumerate() {
        let row = &embeds[pos * WIDTH..(pos + 1) * WIDTH];
        let expected = synth_ref.step(row, tok, pos, &mut ref_state);
        step.decode_with_ngram_token(row, pos, tok)
            .expect("decode_with_ngram_token");
        let got = read_logits(&step);
        let diff = max_abs_diff(&got, &expected);
        max_vs_ref = max_vs_ref.max(diff);
        assert!(
            diff <= 5e-3,
            "seq pos {pos}: max abs diff {diff} > 5e-3\n  got[..8]={:?}\n  exp[..8]={:?}",
            &got[..8],
            &expected[..8]
        );
        ref_logits.push(expected);
        seq_logits.push(got);
    }
    assert_eq!(
        *synth_ref.eviction_checks.lock().unwrap(),
        3,
        "expected QSA top-1 eviction checks at pos 7, 8, 9"
    );

    // 3. Reset zeros n-gram ring/history + KV/DeltaNet state for bit-exact re-run.
    step.reset().expect("reset");
    for (pos, &tok) in tokens.iter().enumerate() {
        let row = &embeds[pos * WIDTH..(pos + 1) * WIDTH];
        step.decode_with_ngram_token(row, pos, tok)
            .expect("decode after reset");
        let got = read_logits(&step);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq_logits[pos]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "reset did not produce bit-identical logits at pos {pos}"
        );
    }

    // 3b. reset_running zeros n-gram ring/history + GDN/QSA rings for bit-exact re-run.
    step.reset_running().expect("reset_running");
    let mut kept_at_4 = None;
    for (pos, &tok) in tokens.iter().enumerate() {
        let row = &embeds[pos * WIDTH..(pos + 1) * WIDTH];
        step.decode_with_ngram_token(row, pos, tok)
            .expect("decode after reset_running");
        let got = read_logits(&step);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq_logits[pos]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "reset_running did not produce bit-identical logits at pos {pos}"
        );
        if pos == 3 {
            let kept = step.keep(4).expect("keep at 4");
            assert_eq!(kept.bytes(), step.kept_bytes());
            kept_at_4 = Some(kept);
        }
    }

    // 3c. Fail-closed negative put_back checks followed by bit-exact keep/put_back replay.
    let kept_at_4 = kept_at_4.expect("kept_at_4 captured");
    let clone_kept = |k: &crate::family::session::Kept| crate::family::session::Kept {
        rows: k.rows,
        parts: k.parts.clone(),
    };
    let epoch_before = step.state.epoch();
    let empty_kept = crate::family::session::Kept {
        rows: 4,
        parts: Vec::new(),
    };
    assert!(step.put_back(&empty_kept).is_err());
    let mut trunc_kept = clone_kept(&kept_at_4);
    trunc_kept.parts.last_mut().expect("ng part").pop();
    assert!(step.put_back(&trunc_kept).is_err());
    let mut bad_hist = clone_kept(&kept_at_4);
    bad_hist.parts.last_mut().expect("ng part")[..4].copy_from_slice(&3u32.to_le_bytes());
    assert!(step.put_back(&bad_hist).is_err());
    let mut nan_ring = clone_kept(&kept_at_4);
    let hdr = crate::family::step::snapshot::HOST_PLE_HEADER_BYTES;
    nan_ring.parts.last_mut().expect("ng part")[hdr..hdr + 4]
        .copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(step.put_back(&nan_ring).is_err());
    let mut inf_ring = clone_kept(&kept_at_4);
    inf_ring.parts.last_mut().expect("ng part")[hdr..hdr + 4]
        .copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(step.put_back(&inf_ring).is_err());
    let mut over_rows = clone_kept(&kept_at_4);
    over_rows.rows = CACHE_ROWS + 1;
    assert!(step.put_back(&over_rows).is_err());
    assert!(step.keep(CACHE_ROWS + 1).is_err());
    assert!(step.step_state_if_hot().is_none());
    assert!(!step.ensure_async_h2d_ready().expect("async h2d check"));
    assert!(step.supports_full_snapshot());
    assert_eq!(
        step.snapshot_shape().extra_fixed,
        Some(
            step.state.raw_rings_opt().map_or(0, |b| b.bytes())
                + step.ngram.as_ref().expect("ngram").kept_bytes() as usize
        )
    );
    assert_eq!(
        step.state.epoch(),
        epoch_before,
        "rejected put_back must not advance state epoch"
    );

    if let Some(ng) = &step.ngram {
        ng.stage_tokens(&[99]);
    }
    step.put_back(&kept_at_4).expect("put_back kept_at_4");
    let mut snap_at_4 = None;
    for (pos, &tok) in tokens.iter().enumerate().skip(4) {
        let row = &embeds[pos * WIDTH..(pos + 1) * WIDTH];
        step.decode_with_ngram_token(row, pos, tok)
            .expect("decode after put_back");
        let got = read_logits(&step);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq_logits[pos]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "keep/put_back replay did not produce bit-identical logits at pos {pos}"
        );
        if pos == 4 {
            snap_at_4 = Some(step.export_snapshot(5).expect("export_snapshot at 5"));
        }
    }

    // 3d. Full StateSnapshot export/import round-trip and fail-closed PLE trailer validation.
    let snap_at_5 = snap_at_4.expect("snap_at_5 captured");
    let epoch_snap = step.state.epoch();
    let ng_tail_len = step.ngram.as_ref().expect("ngram").kept_bytes() as usize;
    let base_extra = step.state.raw_rings_opt().map_or(0, |b| b.bytes());
    let tail_off =
        snap_at_5.shape.ring.unwrap_or(0) + snap_at_5.shape.record.unwrap_or(0) + base_extra;
    let mut missing_extra = snap_at_5.clone();
    missing_extra.shape.extra_fixed = None;
    assert!(step.import_snapshot(&missing_extra, None).is_err());
    let mut short_extra = snap_at_5.clone();
    short_extra.shape.extra_fixed = Some(base_extra + ng_tail_len - 1);
    assert!(step.import_snapshot(&short_extra, None).is_err());
    let mut bad_snap_hist = snap_at_5.clone();
    let mut hist_data = (*bad_snap_hist.data).clone();
    hist_data[tail_off..tail_off + 4].copy_from_slice(&3u32.to_le_bytes());
    bad_snap_hist.data = std::rc::Rc::new(hist_data);
    assert!(step.import_snapshot(&bad_snap_hist, None).is_err());
    let mut bad_snap_nan = snap_at_5.clone();
    let mut nan_data = (*bad_snap_nan.data).clone();
    nan_data[tail_off + hdr..tail_off + hdr + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    bad_snap_nan.data = std::rc::Rc::new(nan_data);
    assert!(step.import_snapshot(&bad_snap_nan, None).is_err());
    let mut bad_snap_inf = snap_at_5.clone();
    let mut inf_data = (*bad_snap_inf.data).clone();
    inf_data[tail_off + hdr..tail_off + hdr + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    bad_snap_inf.data = std::rc::Rc::new(inf_data);
    assert!(step.import_snapshot(&bad_snap_inf, None).is_err());
    assert!(step.warm_kept_from_snapshot(&bad_snap_hist).is_err());
    assert!(step.warm_kept_from_snapshot(&bad_snap_nan).is_err());
    assert!(step.warm_kept_from_snapshot(&bad_snap_inf).is_err());
    assert_eq!(
        step.state.epoch(),
        epoch_snap,
        "rejected import_snapshot must not advance state epoch"
    );
    // Warming RAM PrefixStore from a disk snapshot splits raw_rings and n-gram PLE trailer into
    // separate Kept parts matching keep() verbatim.
    let warmed = step
        .warm_kept_from_snapshot(&snap_at_5)
        .expect("warm_kept_from_snapshot");
    let expected_parts = step.state.running().count() + 1;
    assert_eq!(warmed.parts.len(), expected_parts);
    assert_eq!(warmed.bytes(), step.kept_bytes());
    if let Some(ng) = &step.ngram {
        ng.stage_tokens(&[99]);
    }
    step.put_back(&warmed).expect("put_back warmed kept");
    for (pos, &tok) in tokens.iter().enumerate().skip(5) {
        let row = &embeds[pos * WIDTH..(pos + 1) * WIDTH];
        step.decode_with_ngram_token(row, pos, tok)
            .expect("decode after warm_kept_from_snapshot");
        let got = read_logits(&step);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq_logits[pos]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "warm_kept_from_snapshot replay did not produce bit-identical logits at pos {pos}"
        );
    }
    if let Some(ng) = &step.ngram {
        ng.stage_tokens(&[99]);
    }
    step.import_snapshot(&snap_at_5, None)
        .expect("import_snapshot at 5");
    for (pos, &tok) in tokens.iter().enumerate().skip(5) {
        let row = &embeds[pos * WIDTH..(pos + 1) * WIDTH];
        step.decode_with_ngram_token(row, pos, tok)
            .expect("decode after import_snapshot");
        let got = read_logits(&step);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            seq_logits[pos]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "import_snapshot replay did not produce bit-identical logits at pos {pos}"
        );
    }

    // 4. Chunked prefill (8 tokens) + 2 decode tokens vs sequential decode (exact FP32 route).
    step.reset().expect("reset before prefill");
    step.prefill_with_ngram_tokens(&embeds[..8 * WIDTH], &tokens[..8], 0)
        .expect("prefill 8");
    let got_p7 = read_logits(&step);
    let p7_vs_seq = max_abs_diff(&got_p7, &seq_logits[7]);
    assert!(
        p7_vs_seq <= 2e-3,
        "prefill pos 7 vs seq: {p7_vs_seq} > 2e-3"
    );
    let mut max_chunk_vs_seq = p7_vs_seq;
    for pos in 8..10 {
        let row = &embeds[pos * WIDTH..(pos + 1) * WIDTH];
        step.decode_with_ngram_token(row, pos, tokens[pos])
            .expect("decode after prefill");
        let got = read_logits(&step);
        let d_seq = max_abs_diff(&got, &seq_logits[pos]);
        max_chunk_vs_seq = max_chunk_vs_seq.max(d_seq);
        assert!(
            d_seq <= 2e-3,
            "post-prefill pos {pos} vs seq: {d_seq} > 2e-3"
        );
    }

    // 5. Default production q8_1 activation route: sequential decode vs f64 reference (rel tol)
    //    and 8+2 chunked prefill+decode vs sequential q8_1 decode.
    step.dq = false;
    step.exact_chunks = false;
    step.reset().expect("reset q8");
    let mut q8_seq_logits = Vec::with_capacity(tokens.len());
    let mut max_q8_rel = 0.0f32;
    for (pos, &tok) in tokens.iter().enumerate() {
        let row = &embeds[pos * WIDTH..(pos + 1) * WIDTH];
        step.decode_with_ngram_token(row, pos, tok)
            .expect("decode q8");
        let got = read_logits(&step);
        for (i, (&g, &e)) in got.iter().zip(&ref_logits[pos]).enumerate() {
            let scale = e.abs().max(1.0);
            let rel = (g - e).abs() / scale;
            max_q8_rel = max_q8_rel.max(rel);
            assert!(
                rel <= 8e-2,
                "q8 seq pos {pos} vocab {i}: got={g} exp={e} rel={rel:.5} > 8e-2"
            );
        }
        q8_seq_logits.push(got);
    }
    step.reset().expect("reset q8 before prefill");
    step.prefill_with_ngram_tokens(&embeds[..8 * WIDTH], &tokens[..8], 0)
        .expect("prefill 8 q8");
    let q8_p7 = read_logits(&step);
    let q8_p7_diff = max_abs_diff(&q8_p7, &q8_seq_logits[7]);
    assert!(
        q8_p7_diff <= 5e-3,
        "q8 prefill pos 7 vs q8 seq: {q8_p7_diff} > 5e-3"
    );
    let mut max_q8_chunk_vs_seq = q8_p7_diff;
    for pos in 8..10 {
        let row = &embeds[pos * WIDTH..(pos + 1) * WIDTH];
        step.decode_with_ngram_token(row, pos, tokens[pos])
            .expect("decode q8 after prefill");
        let got = read_logits(&step);
        let d = max_abs_diff(&got, &q8_seq_logits[pos]);
        max_q8_chunk_vs_seq = max_q8_chunk_vs_seq.max(d);
        assert!(d <= 5e-3, "q8 post-prefill pos {pos} vs q8 seq: {d} > 5e-3");
    }
    eprintln!(
        "QWEN4_CUDA_LOOP_STEP_PARITY_OK max_vs_ref={max_vs_ref:.6} max_chunk_vs_seq={max_chunk_vs_seq:.6} max_q8_rel={max_q8_rel:.6} max_q8_chunk_vs_seq={max_q8_chunk_vs_seq:.6} eviction_checks=3"
    );
}

#[test]
fn gated_site_rejects_non_none_norms() {
    if !device_present("gated_site_rejects_non_none_norms") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let mut b = Builder::new(ctx);
    b.raw_f32("blk.0.attn_norm.weight", vec![1.0; HIDDEN]);
    b.add_hyper_half("blk.0.hc_attn", HyperDtype::F16, 1);
    b.add_hyper_half("blk.0.hc_ffn", HyperDtype::F16, 10);
    let weights = CudaWeights::from_weights(b.weights).expect("weights");
    let map = Map {
        family: FAMILY,
        weights: &weights,
        derived: None,
    };
    let layer = Layer {
        norms: [Some("blk.0.attn_norm.weight".to_owned()), None],
        site: Site::Gated {
            halves: [gated_half("blk.0", "attn"), gated_half("blk.0", "ffn")],
        },
        mixer: Mixer::None,
        forward: Forward::None,
    };
    let delta_dims = delta::Dims {
        key_heads: 0,
        key_dim: 0,
        value_heads: 0,
        value_dim: 0,
        conv_kernel: 1,
        conv_dim: 0,
    };
    let err = layer
        .check_with_external_routed(&map, delta_dims, None, false)
        .expect_err("Site::Gated must reject non-None norms");
    assert!(
        err.describe().contains("norms: [None, None]"),
        "unexpected error: {}",
        err.describe()
    );
}
