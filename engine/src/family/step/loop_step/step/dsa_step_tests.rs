//! Synthetic 1-layer DSA CUDA GPU parity and fail-closed open-validation tests for `LoopStep`:
//! - Layer 0: `Site::Plain`, `Mixer::Attend` (`Scoring::Dsa`, `F32` KV, `ratio = 1` `F32` indexer),
//!   `Forward::Dense` (SwiGLU)
//! - Head: `output_norm.weight` + `output.weight`

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Mutex;

use half::f16;

use super::*;
use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
use crate::family::project::cuda::{CudaWeight, CudaWeights};
use crate::family::step::attend::dsa;
use crate::family::step::recipe::{Forward, Layer, Mixer, Scoring, Site};
use crate::kernels::cuda::{CudaContext, QuantTensor, device_present};
use crate::weights::GgufType;

const FAMILY: &str = "dsa_synth";
const HIDDEN: usize = 256;
const HQ: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const Q_WIDTH: usize = HQ * HD;
const KV_WIDTH: usize = HKV * HD;
const DSA_HEADS: usize = 4;
const DSA_HD: usize = 32;
const IDX_Q_WIDTH: usize = DSA_HEADS * DSA_HD;
const DSA_TOPK: usize = 4;
const FF: usize = 256;
const VOCAB: usize = 32;
const EPS: f32 = 1e-5;
const DSA_EPS: f32 = 1e-6;
const CACHE_ROWS: usize = 12;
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
                    name: "dsa_synth",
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
}

fn dsa_names() -> dsa::Names {
    dsa::Names {
        q: "blk.0.attn_q.weight".to_owned(),
        k: "blk.0.attn_k.weight".to_owned(),
        v: "blk.0.attn_v.weight".to_owned(),
        out: "blk.0.attn_output.weight".to_owned(),
        idx_k: "blk.0.indexer.attn_k.weight".to_owned(),
        idx_q_b: "blk.0.indexer.attn_q_b.weight".to_owned(),
        idx_proj: "blk.0.indexer.proj.weight".to_owned(),
        idx_q_norm_w: "blk.0.indexer.q_norm.weight".to_owned(),
        idx_q_norm_b: "blk.0.indexer.q_norm.bias".to_owned(),
        idx_k_norm_w: "blk.0.indexer.k_norm.weight".to_owned(),
        idx_k_norm_b: "blk.0.indexer.k_norm.bias".to_owned(),
    }
}

fn dsa_dims(max_ctx: usize) -> dsa::Dims {
    dsa::Dims {
        hidden: HIDDEN,
        heads: HQ,
        kv_heads: HKV,
        head_dim: HD,
        dsa_heads: DSA_HEADS,
        dsa_head_dim: DSA_HD,
        dsa_topk: DSA_TOPK,
        dsa_eps: DSA_EPS,
        max_ctx,
    }
}

fn rms_norm(x: &[f64], w: &[f64], eps: f32) -> Vec<f64> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    x.iter().zip(w).map(|(&v, &g)| v * inv * g).collect()
}

fn layer_norm(x: &[f64], w: &[f64], b: &[f64], eps: f32) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + f64::from(eps)).sqrt();
    x.iter()
        .zip(w)
        .zip(b)
        .map(|((&v, &g), &bias)| (v - mean) * inv * g + bias)
        .collect()
}

struct RefState {
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
    idx_keys: Vec<Vec<f64>>,
}

impl RefState {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            idx_keys: Vec::new(),
        }
    }
}

struct SynthRef {
    tensors: HashMap<String, Vec<f64>>,
    eviction_checks: Mutex<usize>,
}

impl SynthRef {
    fn w(&self, name: &str) -> &[f64] {
        self.tensors.get(name).expect(name)
    }

    fn matvec(&self, name: &str, x: &[f64], rows: usize, k: usize) -> Vec<f64> {
        let w = self.w(name);
        (0..rows)
            .map(|r| {
                w[r * k..(r + 1) * k]
                    .iter()
                    .zip(x)
                    .map(|(&a, &b)| a * b)
                    .sum()
            })
            .collect()
    }

    fn step(&self, embed: &[f32], pos: usize, state: &mut RefState) -> Vec<f32> {
        let mut x: Vec<f64> = embed.iter().map(|&v| f64::from(v)).collect();
        let normed = rms_norm(&x, self.w("blk.0.attn_norm.weight"), EPS);

        let q = self.matvec("blk.0.attn_q.weight", &normed, Q_WIDTH, HIDDEN);
        let k = self.matvec("blk.0.attn_k.weight", &normed, KV_WIDTH, HIDDEN);
        let v = self.matvec("blk.0.attn_v.weight", &normed, KV_WIDTH, HIDDEN);
        let w_idx = self.matvec("blk.0.indexer.proj.weight", &normed, DSA_HEADS, HIDDEN);
        let k_raw = self.matvec("blk.0.indexer.attn_k.weight", &normed, DSA_HD, HIDDEN);
        let q_in = layer_norm(
            &normed,
            self.w("blk.0.indexer.q_norm.weight"),
            self.w("blk.0.indexer.q_norm.bias"),
            DSA_EPS,
        );
        let k_idx = layer_norm(
            &k_raw,
            self.w("blk.0.indexer.k_norm.weight"),
            self.w("blk.0.indexer.k_norm.bias"),
            DSA_EPS,
        );
        let q_idx = self.matvec("blk.0.indexer.attn_q_b.weight", &q_in, IDX_Q_WIDTH, HIDDEN);

        state.keys.push(k);
        state.values.push(v);
        state.idx_keys.push(k_idx);
        let rows = pos + 1;
        let selected: Vec<usize> = if rows <= DSA_TOPK {
            (0..rows).collect()
        } else {
            *self.eviction_checks.lock().unwrap() += 1;
            let weight_scale = 1.0f64 / (IDX_Q_WIDTH as f64).sqrt();
            let mut scored: Vec<(f32, usize)> = (0..rows)
                .map(|row| {
                    let mut s = 0.0f64;
                    for h in 0..DSA_HEADS {
                        let d: f64 = (0..DSA_HD)
                            .map(|j| q_idx[h * DSA_HD + j] * state.idx_keys[row][j])
                            .sum();
                        if d > 0.0 {
                            s += (w_idx[h] * weight_scale) * d;
                        }
                    }
                    (s as f32, row)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored.truncate(DSA_TOPK);
            let mut out: Vec<usize> = scored.into_iter().map(|(_, r)| r).collect();
            out.sort_unstable();
            out
        };

        let attn_scale = 1.0f64 / (HD as f64).sqrt();
        let group = HQ / HKV;
        let mut attended = vec![0.0f64; Q_WIDTH];
        for h in 0..HQ {
            let kvh = h / group;
            let qh = &q[h * HD..(h + 1) * HD];
            let mut logits: Vec<f64> = selected
                .iter()
                .map(|&row| {
                    (0..HD)
                        .map(|j| qh[j] * state.keys[row][kvh * HD + j])
                        .sum::<f64>()
                        * attn_scale
                })
                .collect();
            let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0f64;
            for l in &mut logits {
                *l = (*l - mx).exp();
                sum += *l;
            }
            for (slot, &row) in selected.iter().enumerate() {
                let w = logits[slot] / sum;
                for j in 0..HD {
                    attended[h * HD + j] += w * state.values[row][kvh * HD + j];
                }
            }
        }
        let mix_out = self.matvec("blk.0.attn_output.weight", &attended, HIDDEN, Q_WIDTH);
        for (xi, &mi) in x.iter_mut().zip(&mix_out) {
            *xi += mi;
        }

        let ffn_normed = rms_norm(&x, self.w("blk.0.ffn_norm.weight"), EPS);
        let gate = self.matvec("blk.0.ffn_gate.weight", &ffn_normed, FF, HIDDEN);
        let up = self.matvec("blk.0.ffn_up.weight", &ffn_normed, FF, HIDDEN);
        let act: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let ffn_out = self.matvec("blk.0.ffn_down.weight", &act, HIDDEN, FF);
        for (xi, &fi) in x.iter_mut().zip(&ffn_out) {
            *xi += fi;
        }

        let out_normed = rms_norm(&x, self.w("output_norm.weight"), EPS);
        self.matvec("output.weight", &out_normed, VOCAB, HIDDEN)
            .into_iter()
            .map(|v| v as f32)
            .collect()
    }
}

fn build_spec(dims: dsa::Dims, kv_pair: Option<KvPlanePair>, with_indexer: bool) -> StepSpec {
    let shape = LoopShape {
        hidden: HIDDEN,
        feed_forward: FF,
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
    let layers = vec![Layer {
        norms: [
            Some("blk.0.attn_norm.weight".to_owned()),
            Some("blk.0.ffn_norm.weight".to_owned()),
        ],
        site: Site::Plain,
        mixer: Mixer::Attend {
            scoring: Scoring::Dsa(Box::new(dsa_names())),
            slot: 0,
        },
        forward: Forward::Dense([
            "blk.0.ffn_gate.weight".to_owned(),
            "blk.0.ffn_up.weight".to_owned(),
            "blk.0.ffn_down.weight".to_owned(),
        ]),
    }];
    let attn_dims = attend::Dims {
        heads: HQ,
        kv_heads: HKV,
        head_dim: HD,
        scale: 1.0 / (HD as f32).sqrt(),
        eps: EPS,
        rot_dims: 0,
        freq_base: 10_000.0,
        row_splits: MAX_SPLITS,
    };
    let delta_dims = delta::Dims {
        key_heads: 0,
        key_dim: 0,
        value_heads: 0,
        value_dim: 0,
        conv_kernel: 1,
        conv_dim: 0,
    };
    let mut plan_spec = StepPlanSpec::from_parts(
        FAMILY,
        [0, 0, 0, 1],
        [HQ, HKV, HD],
        false,
        (0, [0; 4], 10_000.0, 1.0, CACHE_ROWS),
    );
    if let Some(pair) = kv_pair {
        plan_spec = plan_spec.with_kv_pair(pair);
    }
    if with_indexer {
        plan_spec = plan_spec.with_indexer(dims.indexer_spec().expect("indexer spec"));
    }
    StepSpec {
        family: FAMILY,
        shape,
        routing: Routing::PLAIN,
        layers,
        experts: None,
        gated_shared: false,
        dense_ff: FF,
        shared_ff: FF,
        has_gate: false,
        delta_dims,
        attn_dims,
        attn_slot_dims: vec![attn_dims],
        attn_slot_window: vec![None],
        inv_freq: vec![1.0],
        softcap: None,
        embed_norm_eps: None,
        mamba_dims: None,
        ungated_moe_rule: None,
        extensions: StepExtensions {
            dsa_dims: Some(dims),
            ..Default::default()
        },
        plan_spec,
    }
}

fn build_weights(
    ctx: Rc<CudaContext>,
    bad_idx_k_rows: bool,
    bad_k_norm_bias: bool,
) -> (CudaWeights, SynthRef) {
    let mut b = Builder::new(ctx);
    let mut rng = 0x1234_5678_9abc_def0_u64;
    let ones_h = vec![1.0f32; HIDDEN];
    let zeros_h = vec![0.0f32; HIDDEN];
    let ones_k = vec![1.0f32; DSA_HD];
    let zeros_k = vec![0.0f32; DSA_HD];
    let norm_var = |base: &mut Vec<f32>, rng: &mut u64, amp: f32| {
        for v in base.iter_mut() {
            *v += lcg(rng) * amp;
        }
    };
    let mut an = ones_h.clone();
    let mut fn_ = ones_h.clone();
    let mut on = ones_h.clone();
    let mut qnw = ones_h.clone();
    let mut qnb = zeros_h.clone();
    let mut knw = ones_k.clone();
    let mut knb = zeros_k.clone();
    norm_var(&mut an, &mut rng, 0.15);
    norm_var(&mut fn_, &mut rng, 0.15);
    norm_var(&mut on, &mut rng, 0.15);
    norm_var(&mut qnw, &mut rng, 0.2);
    norm_var(&mut qnb, &mut rng, 0.1);
    norm_var(&mut knw, &mut rng, 0.2);
    norm_var(&mut knb, &mut rng, 0.1);

    b.raw_f32("blk.0.attn_norm.weight", an);
    b.raw_f32("blk.0.ffn_norm.weight", fn_);
    b.raw_f32("output_norm.weight", on);
    b.raw_f32("blk.0.indexer.q_norm.weight", qnw);
    b.raw_f32("blk.0.indexer.q_norm.bias", qnb);
    b.raw_f32("blk.0.indexer.k_norm.weight", knw);
    if bad_k_norm_bias {
        knb.pop();
    }
    b.raw_f32("blk.0.indexer.k_norm.bias", knb);

    b.q8_native("blk.0.attn_q.weight", Q_WIDTH, HIDDEN, 11, 0.004);
    b.q8_native("blk.0.attn_k.weight", KV_WIDTH, HIDDEN, 12, 0.004);
    b.q8_native("blk.0.attn_v.weight", KV_WIDTH, HIDDEN, 13, 0.004);
    b.q8_native("blk.0.attn_output.weight", HIDDEN, Q_WIDTH, 14, 0.004);
    b.q8_native(
        "blk.0.indexer.attn_k.weight",
        if bad_idx_k_rows { DSA_HD + 1 } else { DSA_HD },
        HIDDEN,
        15,
        0.005,
    );
    b.q8_native(
        "blk.0.indexer.attn_q_b.weight",
        IDX_Q_WIDTH,
        HIDDEN,
        16,
        0.005,
    );
    b.q8_native("blk.0.indexer.proj.weight", DSA_HEADS, HIDDEN, 17, 0.006);
    b.q8_native("blk.0.ffn_gate.weight", FF, HIDDEN, 18, 0.003);
    b.q8_native("blk.0.ffn_up.weight", FF, HIDDEN, 19, 0.003);
    b.q8_native("blk.0.ffn_down.weight", HIDDEN, FF, 20, 0.003);
    b.q8_native("output.weight", VOCAB, HIDDEN, 21, 0.004);

    let loaded = CudaWeights::from_weights(b.weights).expect("weights");
    let synth_ref = SynthRef {
        tensors: b.refs,
        eviction_checks: Mutex::new(0),
    };
    (loaded, synth_ref)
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

fn make_embed_rows(count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count * HIDDEN);
    for t in 0..count {
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64 ^ (t as u64 + 1);
        for _ in 0..HIDDEN {
            out.push(lcg(&mut rng) * 0.6);
        }
    }
    out
}

#[test]
fn loop_step_dsa_matches_host_reference() {
    if !device_present("loop_step_dsa_matches_host_reference") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let (weights, synth_ref) = build_weights(Rc::clone(&ctx), false, false);
    let spec = build_spec(
        dsa_dims(CACHE_ROWS),
        Some(KvPlanePair::uniform(KvFormat::F32, KvTransformMeta::NONE)),
        true,
    );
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
        Some(KvTransformMeta::NONE),
        (1, 0),
    )
    .expect("open DSA LoopStep");

    let count = 8usize;
    let embeds = make_embed_rows(count);

    // 1. Exact FP32 activation route: sequential 8-token decode vs f64 reference.
    step.dq = true;
    step.exact_chunks = true;
    let mut ref_state = RefState::new();
    let mut ref_logits = Vec::with_capacity(count);
    let mut seq_logits = Vec::with_capacity(count);
    let mut max_vs_ref = 0.0f32;
    for pos in 0..count {
        let row = &embeds[pos * HIDDEN..(pos + 1) * HIDDEN];
        let expected = synth_ref.step(row, pos, &mut ref_state);
        step.decode(row, pos).expect("decode exact");
        assert!(!step.replayed(), "CUDA graph capture must stay off for DSA");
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
        4,
        "expected top-4 DSA eviction checks at pos 4, 5, 6, 7"
    );

    // 2. Reset yields bit-identical logits.
    step.reset().expect("reset");
    for pos in 0..count {
        let row = &embeds[pos * HIDDEN..(pos + 1) * HIDDEN];
        step.decode(row, pos).expect("decode after reset");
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

    // 3. Chunked prefill (6 tokens) + 2 decode tokens vs sequential decode (exact route).
    step.reset().expect("reset before prefill");
    step.prefill(&embeds[..6 * HIDDEN], 0).expect("prefill 6");
    let p5_vs_seq = max_abs_diff(&read_logits(&step), &seq_logits[5]);
    assert!(
        p5_vs_seq <= 2e-3,
        "prefill pos 5 vs seq: {p5_vs_seq} > 2e-3"
    );
    let mut max_chunk_vs_seq = p5_vs_seq;
    for pos in 6..count {
        let row = &embeds[pos * HIDDEN..(pos + 1) * HIDDEN];
        step.decode(row, pos).expect("decode after prefill");
        let d_seq = max_abs_diff(&read_logits(&step), &seq_logits[pos]);
        max_chunk_vs_seq = max_chunk_vs_seq.max(d_seq);
        assert!(
            d_seq <= 2e-3,
            "post-prefill pos {pos} vs seq: {d_seq} > 2e-3"
        );
    }

    // 4. Default production q8_1 activation route vs f64 ref and 6+2 chunk parity.
    step.dq = false;
    step.exact_chunks = false;
    step.reset().expect("reset q8");
    let mut q8_seq_logits = Vec::with_capacity(count);
    let mut max_q8_rel = 0.0f32;
    for pos in 0..count {
        let row = &embeds[pos * HIDDEN..(pos + 1) * HIDDEN];
        step.decode(row, pos).expect("decode q8");
        assert!(!step.replayed(), "CUDA graph capture must stay off for DSA");
        let got = read_logits(&step);
        for (i, (&g, &e)) in got.iter().zip(&ref_logits[pos]).enumerate() {
            let rel = (g - e).abs() / e.abs().max(1.0);
            max_q8_rel = max_q8_rel.max(rel);
            assert!(
                rel <= 8e-2,
                "q8 seq pos {pos} vocab {i}: got={g} exp={e} rel={rel:.5} > 8e-2"
            );
        }
        q8_seq_logits.push(got);
    }
    step.reset().expect("reset q8 before prefill");
    step.prefill(&embeds[..6 * HIDDEN], 0)
        .expect("prefill 6 q8");
    let q8_p5_diff = max_abs_diff(&read_logits(&step), &q8_seq_logits[5]);
    assert!(
        q8_p5_diff <= 5e-3,
        "q8 prefill pos 5 vs q8 seq: {q8_p5_diff} > 5e-3"
    );
    let mut max_q8_chunk_vs_seq = q8_p5_diff;
    for pos in 6..count {
        let row = &embeds[pos * HIDDEN..(pos + 1) * HIDDEN];
        step.decode(row, pos).expect("decode q8 after prefill");
        let d = max_abs_diff(&read_logits(&step), &q8_seq_logits[pos]);
        max_q8_chunk_vs_seq = max_q8_chunk_vs_seq.max(d);
        assert!(d <= 5e-3, "q8 post-prefill pos {pos} vs q8 seq: {d} > 5e-3");
    }
    eprintln!(
        "DSA_CUDA_LOOP_STEP_PARITY_OK max_vs_ref={max_vs_ref:.6} max_chunk_vs_seq={max_chunk_vs_seq:.6} max_q8_rel={max_q8_rel:.6} max_q8_chunk_vs_seq={max_q8_chunk_vs_seq:.6} eviction_checks=4"
    );
}

#[test]
fn loop_step_dsa_open_validation_fails_closed() {
    if !device_present("loop_step_dsa_open_validation_fails_closed") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let (weights, _) = build_weights(Rc::clone(&ctx), false, false);
    let (bad_weights, _) = build_weights(Rc::clone(&ctx), true, false);
    let (bad_norm_weights, _) = build_weights(Rc::clone(&ctx), false, true);
    let f32_kv = KvPlanePair::uniform(KvFormat::F32, KvTransformMeta::NONE);

    let try_open = |w: &CudaWeights, spec: StepSpec, cache_rows: usize| {
        let mut store = None;
        LoopStep::open_spec_with(
            Rc::clone(&ctx),
            w,
            spec,
            cache_rows,
            false,
            None,
            &mut store,
            false,
            cache_rows,
            PREFILL_ROWS,
            Some(KvTransformMeta::NONE),
            (1, 0),
        )
        .err()
    };

    // 1. Scoring::Dsa layer with dsa_dims: None.
    let mut s1 = build_spec(dsa_dims(CACHE_ROWS), Some(f32_kv), true);
    s1.extensions.dsa_dims = None;
    let e1 = try_open(&weights, s1, CACHE_ROWS).expect("dsa_dims: None must fail");
    assert!(e1.describe().contains("StepExtensions::dsa_dims"), "{e1:?}");

    // 2. Non-F32 kv_pair (F16).
    let s2 = build_spec(dsa_dims(CACHE_ROWS), Some(KvPlanePair::F16), true);
    let e2 = try_open(&weights, s2, CACHE_ROWS).expect("F16 KV must fail");
    assert!(e2.describe().contains("F32 KV planes"), "{e2:?}");

    // 3. Missing spec.indexer.
    let s3 = build_spec(dsa_dims(CACHE_ROWS), Some(f32_kv), false);
    let e3 = try_open(&weights, s3, CACHE_ROWS).expect("missing indexer must fail");
    assert!(e3.describe().contains("indexer_spec()"), "{e3:?}");

    // 4. Mismatched dsa_dims.hidden != shape.hidden.
    let mut bad_dims = dsa_dims(CACHE_ROWS);
    bad_dims.hidden = HIDDEN + 32;
    let s4 = build_spec(bad_dims, Some(f32_kv), true);
    let e4 = try_open(&weights, s4, CACHE_ROWS).expect("mismatched hidden must fail");
    assert!(e4.describe().contains("do not match shape"), "{e4:?}");

    // 5. Served cache_rows (2) < dsa_topk (4).
    let s5 = build_spec(dsa_dims(CACHE_ROWS), Some(f32_kv), true);
    let e5 = try_open(&weights, s5, 2).expect("cache_rows < dsa_topk must fail");
    assert!(e5.describe().contains("outside supported range"), "{e5:?}");

    // 6. Wrong DSA dense weight shape rejected at load time (Consider #1).
    let s6 = build_spec(dsa_dims(CACHE_ROWS), Some(f32_kv), true);
    let e6 = try_open(&bad_weights, s6, CACHE_ROWS).expect("bad idx_k rows must fail");
    assert!(e6.describe().contains("weight shapes"), "{e6:?}");

    // 7. enable_verify_spec rejected on an open DSA step.
    let s7 = build_spec(dsa_dims(CACHE_ROWS), Some(f32_kv), true);
    let mut store = None;
    let mut step = LoopStep::open_spec_with(
        Rc::clone(&ctx),
        &weights,
        s7,
        CACHE_ROWS,
        false,
        None,
        &mut store,
        false,
        CACHE_ROWS,
        PREFILL_ROWS,
        Some(KvTransformMeta::NONE),
        (1, 0),
    )
    .expect("valid DSA open");
    let e7 = step
        .enable_verify_spec(1)
        .expect_err("verify_spec must fail on DSA");
    assert!(
        e7.describe()
            .contains("unsupported on DSA, static-hyper, or ungated-store steps"),
        "{e7:?}"
    );

    // 8. Per-slot visit_kv_pairs overriding F32 with F16 must fail closed (Consider #1).
    let mut s8 = build_spec(dsa_dims(CACHE_ROWS), Some(f32_kv), true);
    s8.plan_spec = s8
        .plan_spec
        .with_visit_kv_pairs(vec![KvPlanePair::F16])
        .expect("visit_kv_pairs");
    let e8 = try_open(&weights, s8, CACHE_ROWS).expect("F16 visit_kv_pairs must fail");
    assert!(e8.describe().contains("F32 KV planes"), "{e8:?}");

    // 9. Mismatched raw LayerNorm byte length rejected at load time (Nit #1).
    let s9 = build_spec(dsa_dims(CACHE_ROWS), Some(f32_kv), true);
    let e9 = try_open(&bad_norm_weights, s9, CACHE_ROWS).expect("bad k_norm bias must fail");
    assert!(e9.describe().contains("expected"), "{e9:?}");
}
