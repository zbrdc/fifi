//! Synthetic 2-layer CUDA GPU end-to-end test for `LoopStep` with:
//! - Layer 0: `Site::Mixed` (4 streams), `RuleNames::Channels` DeltaNet, `Forward::Dense(Join::Situ)`
//! - Layer 1: `Site::Mixed` (4 streams), `Scoring::Latent` (single-plane F16 MLA), `Forward::Dense(Join::Situ)`
//! - Multi-stream `hc_broadcast` input, `hc_mean` head collapse, `hc_mean_rows` compact scoring,
//!   CUDA Graph decode with `step_pos`, and pooled `LoopPart` lifecycle checks.

use std::rc::Rc;

use half::f16;

use super::*;
use crate::family::project::cuda::{CudaWeight, CudaWeights};
use crate::family::step::attend::latent::{self, LatentExtension, LatentFactors};
use crate::family::step::delta::{self, DeltaNames, RuleNames};
use crate::family::step::dormant_exec::StepPlanSpec;
use crate::family::step::ffn::Join;
use crate::family::step::recipe::{Forward, Layer, Mixer, Scoring, Site};
use crate::kernels::cuda::{CudaContext, QuantTensor, device_present};
use crate::weights::GgufType;

const FAMILY: &str = "latent_mixed_synth";
const HIDDEN: usize = 256;
const STREAMS: usize = crate::family::step::site::MIXED;
const HC_MIXES: usize = 17;
const EPS: f32 = 1e-6;
const HC_MAG: f32 = 1.0;
const HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const WIDTH: usize = HEADS * HEAD_DIM;
const CONV_K: usize = 4;
const CONV_DIM: usize = 3 * WIDTH;
const TIME_RANK: usize = 64;
const RANK: usize = 512;
const ROPE: usize = 64;
const MLA_ROW: usize = RANK + ROPE;
const Q_NOPE: usize = 128;
const Q_ROW: usize = Q_NOPE + ROPE;
const Q_LORA: usize = 256;
const FF: usize = 256;
const VOCAB: usize = 64;
const CACHE_ROWS: usize = 16;
const PREFILL_ROWS: usize = 8;

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
}

fn encode_q8_0(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<u8> {
    let bpr = cols / 32;
    let row_bytes = bpr * 34;
    let mut data = vec![0u8; rows * row_bytes];
    let mut rng = seed;
    let d = f16::from_f32(scale).to_le_bytes();
    for r in 0..rows {
        for b in 0..bpr {
            let off = r * row_bytes + b * 34;
            data[off..off + 2].copy_from_slice(&d);
            for j in 0..32 {
                let q = (lcg(&mut rng) * 40.0).round().clamp(-64.0, 63.0) as i8;
                data[off + 2 + j] = q as u8;
            }
        }
    }
    data
}

fn encode_f16(len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut data = Vec::with_capacity(len * 2);
    let mut rng = seed;
    for _ in 0..len {
        let h = f16::from_f32(lcg(&mut rng) * scale);
        data.extend_from_slice(&h.to_le_bytes());
    }
    data
}

fn encode_bf16(len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut data = Vec::with_capacity(len * 2);
    let mut rng = seed;
    for _ in 0..len {
        let h = half::bf16::from_f32(lcg(&mut rng) * scale);
        data.extend_from_slice(&h.to_le_bytes());
    }
    data
}

fn vec_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = seed;
    (0..len).map(|_| lcg(&mut rng) * scale).collect()
}

struct SynthBuilder {
    ctx: Rc<CudaContext>,
    weights: Vec<CudaWeight>,
}

impl SynthBuilder {
    fn q8_native(&mut self, name: &str, rows: usize, k: usize, seed: u64, scale: f32) {
        let bytes = encode_q8_0(rows, k, seed, scale);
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
            .expect("upload q8_0");
        self.weights.push(CudaWeight::Native {
            name: name.to_owned(),
            weight,
        });
    }

    fn raw_f32(&mut self, name: &str, vals: Vec<f32>) {
        let buffer = self.ctx.upload(&le_f32(&vals)).expect("upload f32");
        self.weights.push(CudaWeight::Raw {
            name: name.to_owned(),
            ty: GgufType::F32,
            buffer,
        });
    }

    fn raw_half(&mut self, name: &str, len: usize, seed: u64, scale: f32, use_bf16: bool) {
        let (ty, bytes) = if use_bf16 {
            (GgufType::Bf16, encode_bf16(len, seed, scale))
        } else {
            (GgufType::F16, encode_f16(len, seed, scale))
        };
        let buffer = self.ctx.upload(&bytes).expect("upload half");
        self.weights.push(CudaWeight::Raw {
            name: name.to_owned(),
            ty,
            buffer,
        });
    }

    fn mixed_site(&mut self, layer: usize, half: &str, seed: u64, use_bf16: bool) -> [String; 3] {
        let names = ["fn", "base", "scale"].map(|t| format!("blk.{layer}.hc_{half}_{t}.weight"));
        self.raw_half(&names[0], HC_MIXES * STREAMS * HIDDEN, seed, 0.02, use_bf16);
        self.raw_f32(&names[1], vec![0.0; HC_MIXES]);
        self.raw_f32(&names[2], vec![0.05; STREAMS]);
        names
    }

    fn dense_ffn(&mut self, layer: usize, seed: u64) -> [String; 3] {
        let names = ["gate", "up", "down"].map(|t| format!("blk.{layer}.ffn_{t}.weight"));
        self.q8_native(&names[0], FF, HIDDEN, seed + 1, 0.01);
        self.q8_native(&names[1], FF, HIDDEN, seed + 2, 0.01);
        self.q8_native(&names[2], HIDDEN, FF, seed + 3, 0.01);
        names
    }
}

fn build_fixture(ctx: Rc<CudaContext>) -> (StepSpec, CudaWeights) {
    build_fixture_with_half(ctx, false)
}

fn build_fixture_with_half(ctx: Rc<CudaContext>, use_bf16: bool) -> (StepSpec, CudaWeights) {
    let mut b = SynthBuilder {
        ctx: Rc::clone(&ctx),
        weights: Vec::new(),
    };
    b.raw_f32("output_norm.weight", vec![1.0; HIDDEN]);
    b.q8_native("output.weight", VOCAB, HIDDEN, 900, 0.01);

    // Layer 0: Site::Mixed + channel-decay DeltaNet + dense SiTU FFN.
    b.raw_f32("blk.0.attn_norm.weight", vec![1.0; HIDDEN]);
    b.raw_f32("blk.0.ffn_norm.weight", vec![1.0; HIDDEN]);
    let hc0_attn = b.mixed_site(0, "attn", 10, use_bf16);
    let hc0_ffn = b.mixed_site(0, "ffn", 20, use_bf16);
    b.q8_native("blk.0.attn_q.weight", WIDTH, HIDDEN, 31, 0.008);
    b.q8_native("blk.0.attn_k.weight", WIDTH, HIDDEN, 32, 0.008);
    b.q8_native("blk.0.attn_v.weight", WIDTH, HIDDEN, 33, 0.008);
    b.q8_native("blk.0.ssm_g.weight", WIDTH, HIDDEN, 34, 0.008);
    b.q8_native("blk.0.attn_output.weight", HIDDEN, WIDTH, 35, 0.008);
    b.raw_half(
        "blk.0.ssm_f_a.weight",
        TIME_RANK * HIDDEN,
        36,
        0.02,
        use_bf16,
    );
    b.raw_half(
        "blk.0.ssm_f_b.weight",
        WIDTH * TIME_RANK,
        37,
        0.02,
        use_bf16,
    );
    b.raw_half("blk.0.ssm_beta.weight", HEADS * HIDDEN, 38, 0.02, use_bf16);
    b.raw_half("blk.0.ssm_rda.weight", HEADS * HIDDEN, 39, 0.02, use_bf16);
    b.raw_f32("blk.0.ssm_a", vec![-0.5; HEADS]);
    b.raw_f32("blk.0.ssm_dt.bias", vec![0.0; WIDTH]);
    b.raw_f32("blk.0.ssm_norm.weight", vec![1.0; HEAD_DIM]);
    let ffn0 = b.dense_ffn(0, 50);

    // Layer 1: Site::Mixed + single-plane latent MLA + dense SiTU FFN.
    b.raw_f32("blk.1.attn_norm.weight", vec![1.0; HIDDEN]);
    b.raw_f32("blk.1.ffn_norm.weight", vec![1.0; HIDDEN]);
    let hc1_attn = b.mixed_site(1, "attn", 110, use_bf16);
    let hc1_ffn = b.mixed_site(1, "ffn", 120, use_bf16);
    b.q8_native("blk.1.attn_q_a.weight", Q_LORA, HIDDEN, 131, 0.01);
    b.raw_f32("blk.1.attn_q_a_norm.weight", vec![1.0; Q_LORA]);
    b.q8_native("blk.1.attn_q_b.weight", HEADS * Q_ROW, Q_LORA, 132, 0.008);
    b.q8_native("blk.1.attn_kv_a_mqa.weight", MLA_ROW, HIDDEN, 133, 0.01);
    b.raw_f32("blk.1.attn_kv_a_norm.weight", vec![1.0; RANK]);
    b.q8_native("blk.1.attn_gate.weight", WIDTH, HIDDEN, 134, 0.008);
    b.q8_native("blk.1.attn_output.weight", HIDDEN, WIDTH, 135, 0.008);
    let ffn1 = b.dense_ffn(1, 150);

    let derived = CudaWeights::from_weights(vec![CudaWeight::Raw {
        name: "blk.0.ssm_conv1d.weight".to_owned(),
        ty: GgufType::F32,
        buffer: ctx
            .upload(&le_f32(&vec_f32(CONV_DIM * CONV_K, 40, 0.05)))
            .expect("upload conv"),
    }])
    .expect("derived weights");
    let wk_b = ctx
        .upload(&le_f32(&vec_f32(HEADS * RANK * Q_NOPE, 141, 0.02)))
        .expect("wk_b");
    let wv_b = ctx
        .upload(&le_f32(&vec_f32(HEADS * RANK * HEAD_DIM, 142, 0.02)))
        .expect("wv_b");

    let layers = vec![
        Layer {
            norms: [
                Some("blk.0.attn_norm.weight".into()),
                Some("blk.0.ffn_norm.weight".into()),
            ],
            site: Site::Mixed {
                halves: [hc0_attn, hc0_ffn],
            },
            mixer: Mixer::Delta {
                slot: 0,
                names: Box::new(DeltaNames {
                    rule: RuleNames::Channels {
                        inputs: [
                            "blk.0.attn_q.weight".into(),
                            "blk.0.attn_k.weight".into(),
                            "blk.0.attn_v.weight".into(),
                            "blk.0.ssm_g.weight".into(),
                        ],
                        decay_a: "blk.0.ssm_f_a.weight".into(),
                        decay_b: "blk.0.ssm_f_b.weight".into(),
                        rank: TIME_RANK,
                        beta: "blk.0.ssm_beta.weight".into(),
                        delta: "blk.0.ssm_rda.weight".into(),
                        lower_bound: -5.0,
                        norm_eps: EPS,
                    },
                    out: "blk.0.attn_output.weight".into(),
                    conv: "blk.0.ssm_conv1d.weight".into(),
                    a: "blk.0.ssm_a".into(),
                    dt_bias: "blk.0.ssm_dt.bias".into(),
                    norm: "blk.0.ssm_norm.weight".into(),
                }),
            },
            forward: Forward::Dense(ffn0),
        },
        Layer {
            norms: [
                Some("blk.1.attn_norm.weight".into()),
                Some("blk.1.ffn_norm.weight".into()),
            ],
            site: Site::Mixed {
                halves: [hc1_attn, hc1_ffn],
            },
            mixer: Mixer::Attend {
                slot: 0,
                scoring: Scoring::Latent(Box::new(latent::Names {
                    query_low: "blk.1.attn_q_a.weight".into(),
                    query_norm: "blk.1.attn_q_a_norm.weight".into(),
                    query: "blk.1.attn_q_b.weight".into(),
                    latent: "blk.1.attn_kv_a_mqa.weight".into(),
                    latent_norm: "blk.1.attn_kv_a_norm.weight".into(),
                    gate: "blk.1.attn_gate.weight".into(),
                    out: "blk.1.attn_output.weight".into(),
                })),
            },
            forward: Forward::Dense(ffn1),
        },
    ];
    let delta_dims = delta::Dims {
        key_heads: HEADS,
        key_dim: HEAD_DIM,
        value_heads: HEADS,
        value_dim: HEAD_DIM,
        conv_kernel: CONV_K,
        conv_dim: CONV_DIM,
    };
    let attn_dims = attend::Dims {
        heads: HEADS,
        kv_heads: 1,
        head_dim: MLA_ROW,
        scale: 1.0 / ((Q_NOPE + ROPE) as f32).sqrt(),
        eps: EPS,
        rot_dims: ROPE,
        freq_base: 10_000.0,
        row_splits: 1,
    };
    let shape = LoopShape {
        hidden: HIDDEN,
        feed_forward: FF,
        vocab: VOCAB,
        context: CACHE_ROWS,
        eps: EPS,
        heads_q: HEADS,
        heads_kv: 1,
        head_dim: MLA_ROW,
        delta_key_heads: HEADS,
        delta_key_dim: HEAD_DIM,
        delta_value_heads: HEADS,
        delta_value_dim: HEAD_DIM,
        conv_kernel: CONV_K,
    };
    let plan_spec = StepPlanSpec::from_parts(
        FAMILY,
        [1, CONV_DIM * (CONV_K - 1), HEADS * HEAD_DIM * HEAD_DIM, 1],
        [HEADS, 1, MLA_ROW],
        false,
        (ROPE, [ROPE / 2, 0, 0, 0], 10_000.0, 1.0, CACHE_ROWS),
    )
    .with_single_plane_kv();
    let spec = StepSpec {
        family: FAMILY,
        shape,
        routing: Routing::PLAIN,
        layers,
        experts: None,
        gated_shared: false,
        dense_ff: FF,
        shared_ff: 0,
        has_gate: true,
        delta_dims,
        attn_dims,
        attn_slot_dims: vec![attn_dims],
        attn_slot_window: vec![None],
        inv_freq: (0..(ROPE / 2))
            .map(|i| 1.0 / 10_000.0f32.powf(2.0 * i as f32 / ROPE as f32))
            .collect(),
        softcap: None,
        embed_norm_eps: None,
        mamba_dims: None,
        ungated_moe_rule: None,
        extensions: StepExtensions {
            streams: STREAMS,
            mixed_site: Some(MixedSiteConfig {
                eps: EPS,
                magnitude: HC_MAG,
            }),
            ffn_join: Join::Situ {
                beta: 4.0,
                linear_beta: 25.0,
            },
            channel_delta: Some(crate::family::step::scratch::ChannelDeltaScratchSpec {
                time_step_rank: TIME_RANK,
                heads: HEADS,
                width: WIDTH,
            }),
            latent: Some(LatentExtension {
                dims: latent::Dims {
                    heads: HEADS,
                    head_dim: HEAD_DIM,
                    key_dim: Q_NOPE,
                    rank: RANK,
                    rot_dims: ROPE,
                    query_rank: Q_LORA,
                    scale: 1.0 / ((Q_NOPE + ROPE) as f32).sqrt(),
                    eps: EPS,
                },
                factors: vec![LatentFactors { wk_b, wv_b }],
                slot_to_factor: vec![0],
            }),
            derived_weights: Some(derived),
            ..StepExtensions::default()
        },
        plan_spec,
    };
    let loaded = CudaWeights::from_weights(b.weights).expect("weights");
    (spec, loaded)
}

fn read_logits(step: &LoopStep<'_>) -> Vec<f32> {
    let buf = step.logits_row();
    let mut bytes = vec![0u8; VOCAB * F32];
    buf.read_at(step.stream(), 0, &mut bytes)
        .expect("read logits");
    crate::family::step::tail::f32_values(&bytes)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn argmax_idx(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(idx, _)| idx as u32)
        .unwrap()
}

#[test]
fn latent_mixed_channel_delta_situ_prefill_decode_compact_and_sessions() {
    if !device_present("latent_mixed_channel_delta_situ_prefill_decode_compact_and_sessions") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let (spec, weights) = build_fixture(Rc::clone(&ctx));
    let mut store = None;
    let mut step = LoopStep::open_spec_with(
        ctx,
        &weights,
        spec,
        CACHE_ROWS,
        false,
        None,
        &mut store,
        false,
        CACHE_ROWS,
        PREFILL_ROWS,
        None,
        (0, 0),
    )
    .expect("open latent+mixed LoopStep");

    assert!(step.check_sessions().is_ok());
    assert!(!step.can_batch_window());
    assert!(matches!(
        step.enable_verify_spec(2),
        Err(EngError::BadRequest(_))
    ));
    let mut part = step.new_part(CACHE_ROWS).expect("new single-plane part");
    step.swap_part(&mut part);
    step.swap_part(&mut part);

    let embed = vec_f32(3 * HIDDEN, 777, 0.25);
    let r0 = &embed[..HIDDEN];
    let r1 = &embed[HIDDEN..2 * HIDDEN];
    let r2 = &embed[2 * HIDDEN..];

    // 1. Exact f32 route: prefill(2) vs sequential decode(0)+decode(1) must agree tightly.
    step.dq = true;
    step.exact_chunks = true;
    step.reset().expect("reset exact decode");
    step.decode(r0, 0).expect("exact decode 0");
    step.decode(r1, 1).expect("exact decode 1");
    let dec1_exact = read_logits(&step);
    step.reset().expect("reset exact prefill");
    step.prefill(&embed[..2 * HIDDEN], 0)
        .expect("exact prefill 2");
    let pre1_exact = read_logits(&step);
    let exact_diff = max_abs_diff(&pre1_exact, &dec1_exact);
    let exact_max_abs = dec1_exact.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        exact_diff < 2e-3,
        "exact prefill(2) vs decode(1) max diff {exact_diff} exceeded 2e-3 (max_abs={exact_max_abs})"
    );

    // 2. Production q8_1 + CUDA-graph + tensor-core MLA route.
    step.dq = false;
    step.exact_chunks = false;
    step.reset().expect("reset before prod decode");

    // Sequential 1-row decode (exercises hc_broadcast, channel DeltaNet, latent step_pos,
    // CUDA graph warm->recorded->replay, SiTU join, and hc_mean head).
    step.decode(r0, 0).expect("decode 0");
    let dec0 = read_logits(&step);
    step.decode(r1, 1).expect("decode 1");
    let dec1 = read_logits(&step);
    step.decode(r2, 2).expect("decode 2");
    let dec2 = read_logits(&step);
    assert!(step.replayed(), "expected CUDA graph capture on decode");
    for (i, row) in [&dec0, &dec1, &dec2].into_iter().enumerate() {
        assert!(
            row.iter().all(|v| v.is_finite()),
            "non-finite decode logits at {i}"
        );
    }

    // Multi-row prefill on the first 2 tokens vs sequential decode row 1.
    step.reset().expect("reset before prefill");
    step.prefill(&embed[..2 * HIDDEN], 0).expect("prefill 2");
    let pre1 = read_logits(&step);
    assert!(pre1.iter().all(|v| v.is_finite()));
    let diff_pre_dec = max_abs_diff(&pre1, &dec1);
    // Production n==1 dispatches to `mla_attn_decode_tc_kernel` (`mla_attn_chunk.cuh:288`,
    // FP16 tensor cores rounding Q and P to f16 on sm_80+), while n==2 (<= FEW_ROWS) runs
    // FP32 `mla_attn_kernel` (`block_ops.cu:1363`); measured diff is ~1.00% of peak logits.
    let prod_max_abs = dec1.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let peak_rel = diff_pre_dec / prod_max_abs.max(1.0);
    eprintln!(
        "LATENT_MIXED_PARITY exact_diff={exact_diff:.6} prod_abs_diff={diff_pre_dec:.6} peak_rel={peak_rel:.6} max_abs={prod_max_abs:.4}"
    );
    assert!(
        peak_rel < 2e-2,
        "prefill(2) vs decode(1) peak-scaled rel diff {peak_rel} exceeded 2e-2 (abs={diff_pre_dec}, max_abs={prod_max_abs})"
    );
    assert_eq!(
        argmax_idx(&pre1),
        argmax_idx(&dec1),
        "prefill(2) vs decode(1) argmax mismatch"
    );

    // Compact multi-row scoring (`hc_mean_rows` + batched head) matches sequential decode.
    step.reset().expect("reset before compact");
    let selected = [1u32, 2u32];
    let compact = step
        .prefill_compact_rows(&embed[..2 * HIDDEN], 0, &selected, VOCAB)
        .expect("prefill_compact_rows");
    assert_eq!(compact.len(), 2);
    for (i, (c, d)) in compact.iter().zip([&dec0, &dec1]).enumerate() {
        let max_d = d.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_z = max_d + d.iter().map(|&v| (v - max_d).exp()).sum::<f32>().ln();
        let exp_lp = f64::from(d[selected[i] as usize] - log_z);
        let exp_argmax = argmax_idx(d);
        assert!(c.entropy.is_finite(), "non-finite compact entropy at {i}");
        assert!(
            (c.selected_logprob - exp_lp).abs() < 2e-2,
            "compact row {i} selected_logprob {} vs decode {exp_lp}",
            c.selected_logprob
        );
        assert_eq!(
            c.argmax, exp_argmax,
            "compact row {i} argmax mismatch ({} vs {exp_argmax})",
            c.argmax
        );
    }
}

#[test]
fn latent_mixed_channel_delta_bf16_prefill_matches_decode() {
    if !device_present("latent_mixed_channel_delta_bf16_prefill_matches_decode") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let (spec, weights) = build_fixture_with_half(Rc::clone(&ctx), true);
    let mut store = None;
    let mut step = LoopStep::open_spec_with(
        ctx,
        &weights,
        spec,
        CACHE_ROWS,
        false,
        None,
        &mut store,
        false,
        CACHE_ROWS,
        PREFILL_ROWS,
        None,
        (0, 0),
    )
    .expect("open BF16 latent+mixed LoopStep");
    let embed = vec_f32(2 * HIDDEN, 777, 0.25);
    step.dq = true;
    step.exact_chunks = true;
    step.reset().expect("reset bf16 decode");
    step.decode(&embed[..HIDDEN], 0).expect("bf16 decode 0");
    step.decode(&embed[HIDDEN..2 * HIDDEN], 1)
        .expect("bf16 decode 1");
    let dec1 = read_logits(&step);
    step.reset().expect("reset bf16 prefill");
    step.prefill(&embed, 0).expect("bf16 prefill 2");
    let pre1 = read_logits(&step);
    assert!(pre1.iter().all(|v| v.is_finite()));
    let diff = max_abs_diff(&pre1, &dec1);
    assert!(
        diff < 2e-3,
        "BF16 exact prefill(2) vs decode(1) max diff {diff} exceeded 2e-3"
    );
}

#[test]
fn latent_mixed_forward_steer_shifts_logits_and_zero_is_bit_exact() {
    if !device_present("latent_mixed_forward_steer_shifts_logits_and_zero_is_bit_exact") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let embed = vec_f32(2 * HIDDEN, 901, 0.25);
    let steer_vec = vec_f32(HIDDEN, 902, 0.5);
    let run =
        |steer: Option<crate::family::step::recipe::ForwardSteerConfig>| -> (Vec<f32>, Vec<f32>) {
            let (mut spec, mut weights) = build_fixture_with_half(Rc::clone(&ctx), true);
            if steer.is_some() {
                let bytes: Vec<u8> = steer_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
                let buf = ctx.upload(&bytes).expect("upload steer");
                weights
                    .merge_raw(vec![crate::family::project::cuda::CudaWeight::Raw {
                        name: "blk.0.ffn_effort_steer.weight".to_owned(),
                        ty: crate::weights::GgufType::F32,
                        buffer: buf,
                    }])
                    .expect("merge steer raw");
            }
            spec.inv_freq.clear();
            spec.extensions.forward_steer = steer;
            let mut store = None;
            let mut step = LoopStep::open_spec_with(
                Rc::clone(&ctx),
                &weights,
                spec,
                CACHE_ROWS,
                false,
                None,
                &mut store,
                false,
                CACHE_ROWS,
                PREFILL_ROWS,
                None,
                (0, 0),
            )
            .expect("open steered LoopStep");
            step.dq = true;
            step.exact_chunks = true;
            step.reset().expect("reset decode");
            step.decode(&embed[..HIDDEN], 0).expect("decode 0");
            step.decode(&embed[HIDDEN..2 * HIDDEN], 1)
                .expect("decode 1");
            let dec = read_logits(&step);
            step.reset().expect("reset prefill");
            step.prefill(&embed, 0).expect("prefill 2");
            let pre = read_logits(&step);
            (dec, pre)
        };
    let (base_dec, base_pre) = run(None);
    let (zero_dec, zero_pre) = run(Some(
        crate::family::step::recipe::ForwardSteerConfig::fixed(
            vec![Some("blk.0.ffn_effort_steer.weight".to_owned()), None],
            0.0,
        ),
    ));
    for i in 0..VOCAB {
        assert_eq!(zero_dec[i].to_bits(), base_dec[i].to_bits());
        assert_eq!(zero_pre[i].to_bits(), base_pre[i].to_bits());
    }
    let (steered_dec, steered_pre) = run(Some(
        crate::family::step::recipe::ForwardSteerConfig::fixed(
            vec![Some("blk.0.ffn_effort_steer.weight".to_owned()), None],
            0.25,
        ),
    ));
    assert!(steered_dec.iter().all(|v| v.is_finite()));
    assert!(max_abs_diff(&steered_dec, &base_dec) > 1e-4);
    assert!(max_abs_diff(&steered_pre, &steered_dec) < 2e-3);
}

#[test]
fn latent_mixed_dynamic_effort_swaps_parts_and_validates() {
    use crate::family::step::recipe::{ForwardSteerConfig, validate_forward_steer_bytes};
    use crate::tokenizer::ReasoningEffort;

    let steer_bytes_ok = HIDDEN * 4;
    let cfg = ForwardSteerConfig::with_presets(
        vec![Some("blk.0.ffn_effort_steer.weight".to_owned()), None],
        0.05,
        vec![
            ("low".to_owned(), 0.3),
            ("high".to_owned(), 0.05),
            ("max".to_owned(), 0.0),
        ],
    );
    assert!(
        validate_forward_steer_bytes("test", HIDDEN, Some(&cfg), |_| Ok(steer_bytes_ok)).is_ok()
    );
    assert!(matches!(
        validate_forward_steer_bytes("test", HIDDEN, Some(&cfg), |_| Ok(steer_bytes_ok - 4)),
        Err(crate::EngError::Checkpoint(_))
    ));
    assert!(matches!(
        validate_forward_steer_bytes("test", HIDDEN, Some(&cfg), |_| Ok(steer_bytes_ok + 2)),
        Err(crate::EngError::Checkpoint(_))
    ));

    if !device_present("latent_mixed_dynamic_effort_swaps_parts_and_validates") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let embed = vec_f32(HIDDEN, 911, 0.25);
    let steer_vec = vec_f32(HIDDEN, 912, 0.5);
    let (mut spec, mut weights) = build_fixture_with_half(Rc::clone(&ctx), true);
    let bytes: Vec<u8> = steer_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    weights
        .merge_raw(vec![crate::family::project::cuda::CudaWeight::Raw {
            name: "blk.0.ffn_effort_steer.weight".to_owned(),
            ty: crate::weights::GgufType::F32,
            buffer: ctx.upload(&bytes).expect("upload steer"),
        }])
        .expect("merge steer raw");

    let mut bad_layer_spec = build_fixture_with_half(Rc::clone(&ctx), true).0;
    bad_layer_spec.layers[0].forward = crate::family::step::recipe::Forward::None;
    assert!(matches!(
        cfg.validate_for_layers("test", &bad_layer_spec.layers),
        Err(crate::EngError::BadRequest(_))
    ));

    spec.inv_freq.clear();
    spec.extensions.forward_steer = Some(cfg);
    let mut store = None;
    let mut step = LoopStep::open_spec_with(
        Rc::clone(&ctx),
        &weights,
        spec,
        CACHE_ROWS,
        false,
        None,
        &mut store,
        false,
        CACHE_ROWS,
        PREFILL_ROWS,
        None,
        (0, 0),
    )
    .expect("open dynamic steered LoopStep");
    step.dq = true;
    step.exact_chunks = true;

    let run_eff = |step: &mut LoopStep<'_>, eff: Option<ReasoningEffort>| -> Vec<f32> {
        step.set_forward_steer_effort(eff).expect("set effort");
        step.reset().expect("reset");
        step.decode(&embed, 0).expect("decode");
        read_logits(step)
    };
    assert_eq!(
        step.resolve_forward_steer_effort(None)
            .expect("resolve default"),
        Some((0.05, true))
    );
    assert_eq!(
        step.resolve_forward_steer_effort(Some(ReasoningEffort::High))
            .expect("resolve high"),
        Some((0.05, true))
    );
    assert_eq!(
        step.resolve_forward_steer_effort(Some(ReasoningEffort::Low))
            .expect("resolve low"),
        Some((0.3, false))
    );
    assert_eq!(
        step.resolve_forward_steer_effort(Some(ReasoningEffort::None))
            .expect("resolve none"),
        Some((0.0, false))
    );
    assert!(matches!(
        step.set_forward_steer_effort(Some(ReasoningEffort::Minimal)),
        Err(crate::EngError::BadRequest(_))
    ));
    let low = run_eff(&mut step, Some(ReasoningEffort::Low));
    let high = run_eff(&mut step, Some(ReasoningEffort::High));
    let max = run_eff(&mut step, Some(ReasoningEffort::Max));
    let none = run_eff(&mut step, Some(ReasoningEffort::None));
    assert!(max_abs_diff(&low, &high) > 1e-4);
    assert!(max_abs_diff(&high, &max) > 1e-4);
    for i in 0..VOCAB {
        assert_eq!(none[i].to_bits(), max[i].to_bits());
    }

    // Per-part scale preservation across swap_part and heterogeneous window refusal.
    let mut p1 = step.new_part(CACHE_ROWS).expect("p1");
    let mut p2 = step.new_part(CACHE_ROWS).expect("p2");
    let mut p3 = step.new_part(CACHE_ROWS).expect("p3");
    step.swap_part(&mut p1);
    let p1_low = run_eff(&mut step, Some(ReasoningEffort::Low));
    step.swap_part(&mut p1);
    step.swap_part(&mut p2);
    let _p2_max = run_eff(&mut step, Some(ReasoningEffort::Max));
    step.swap_part(&mut p2);
    step.swap_part(&mut p3);
    let _p3_max = run_eff(&mut step, Some(ReasoningEffort::Max));
    step.swap_part(&mut p3);
    assert!(!step.parts_share_forward_steer(&[&p1, &p2], false));
    assert!(step.parts_share_forward_steer(&[&p2, &p3], false));
    let sampler =
        crate::family::sampler::Sampler::new(crate::family::sampler::SamplingParams::greedy(), 0);
    let res = step.step_parts_drawn(
        &mut [&mut p1, &mut p2],
        &[0, 1],
        &[&sampler, &sampler],
        VOCAB,
        |_| Ok(vec![0.0; 2 * HIDDEN]),
    );
    assert!(matches!(res, Err(crate::EngError::BadRequest(_))));
    // While p1 (Low) is resident, stepping [p2, p3] (Max) must restore p1's scale even on error.
    step.swap_part(&mut p1);
    let _ = step.step_parts_drawn(
        &mut [&mut p2, &mut p3],
        &[0, 1],
        &[&sampler, &sampler],
        VOCAB,
        |_| Ok(vec![0.0; 2 * HIDDEN]),
    );
    assert_eq!(
        step.forward_steer.as_ref().unwrap().scale.to_bits(),
        0.3f32.to_bits()
    );
    step.reset().expect("reset p1");
    step.decode(&embed, 0).expect("decode p1 low");
    let p1_again = read_logits(&step);
    for i in 0..VOCAB {
        assert_eq!(p1_again[i].to_bits(), p1_low[i].to_bits());
    }
    step.swap_part(&mut p1);
}
