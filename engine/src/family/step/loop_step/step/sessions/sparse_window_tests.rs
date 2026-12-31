//! Synthetic CUDA GPU parity, `grow_part`, and snapshot round-trip tests for `Scoring::Sparse`
//! in `LoopStep` pooled sessions and `WindowWalk` (`zbrdc/fifi-internal#261`).

use std::rc::Rc;

use half::f16;

use super::super::*;
use crate::family::project::cuda::{CudaWeight, CudaWeights};
use crate::family::sampler::Sampler;
use crate::family::spec::IndexerGeometry;
use crate::family::step::delta::{DeltaNames, GdnHeadsForm};
use crate::family::step::indexer::{Indexer, IndexerNames};
use crate::family::step::layout::{QsaIndexFormat, QsaIndexerSpec};
use crate::family::step::recipe::{Forward, Layer, Mixer, Scoring, Site};
use crate::family::step::spec_host::StepModelHost;
use crate::kernels::cuda::{CudaContext, QuantTensor, device_present};
use crate::weights::GgufType;

const FAMILY: &str = "qsa_window_synth";
const HIDDEN: usize = 256;
const EPS: f32 = 1e-6;
const KH: usize = 2;
const KD: usize = 128;
const VH: usize = 4;
const VD: usize = 128;
const CONV_K: usize = 4;
const CONV_DIM: usize = (2 * KH + VH) * VD;
const V_DIM: usize = VH * VD;
const HQ: usize = 4;
/// The dense window runs the multi-row attention kernel, which takes head groups of 8 or 16.
const HQ_DENSE: usize = 8;
const HKV: usize = 1;
const HD: usize = 256;
const ROT_DIMS: usize = 32;
const FREQ_BASE: f32 = 10_000.0;
const IDX_HEADS: usize = 2;
const IDX_DIM: usize = 32;
const RATIO: usize = 4;
const BUDGET: usize = 4;
const FF: usize = 256;
const VOCAB: usize = 64;
const CACHE_ROWS: usize = 16;
const TRAINED_CEILING: usize = 32;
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
    let d_bits = f16::from_f32(scale).to_le_bytes();
    for r in 0..rows {
        for b in 0..bpr {
            let off = r * row_bytes + b * 34;
            data[off..off + 2].copy_from_slice(&d_bits);
            for j in 0..32 {
                let q = (lcg(&mut rng) * 48.0).round().clamp(-64.0, 63.0) as i8;
                data[off + 2 + j] = q as u8;
            }
        }
    }
    data
}

struct Builder {
    ctx: Rc<CudaContext>,
    weights: Vec<CudaWeight>,
}

impl Builder {
    fn new(ctx: Rc<CudaContext>) -> Self {
        Self {
            ctx,
            weights: Vec::new(),
        }
    }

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
                    name: "qsa_synth",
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
    }

    fn raw_f32(&mut self, name: &str, vals: Vec<f32>) {
        let buffer = self.ctx.upload(&le_f32(&vals)).expect("upload raw f32");
        self.weights.push(CudaWeight::Raw {
            name: name.to_owned(),
            ty: GgufType::F32,
            buffer,
        });
    }

    fn add_dense_ffn(&mut self, stem: &str, seed: u64) {
        self.q8_native(&format!("{stem}.ffn_gate.weight"), FF, HIDDEN, seed, 0.002);
        self.q8_native(
            &format!("{stem}.ffn_up.weight"),
            FF,
            HIDDEN,
            seed + 1,
            0.002,
        );
        self.q8_native(
            &format!("{stem}.ffn_down.weight"),
            HIDDEN,
            FF,
            seed + 2,
            0.002,
        );
    }
}

fn build_fixture(ctx: Rc<CudaContext>) -> (StepSpec, CudaWeights) {
    build_fixture_with(ctx, true)
}

/// `sparse` picks the attention of layer 1: the QSA indexer, or plain rotary attention with
/// `HQ_DENSE` query heads. The two variants draw one weight list and differ only in the two
/// tensors shaped by the query-head count. The batched window graph refuses a step with an
/// indexer, so a window test of the head form opens the dense one.
fn build_fixture_with(ctx: Rc<CudaContext>, sparse: bool) -> (StepSpec, CudaWeights) {
    let mut b = Builder::new(ctx);
    let heads_q = if sparse { HQ } else { HQ_DENSE };
    let mut rng = 0x2610_4b00_7711_55aa_u64;
    let norm_vec = |len: usize, r: &mut u64| -> Vec<f32> {
        (0..len).map(|_| 0.9 + 0.2 * (lcg(r) + 1.0)).collect()
    };

    b.q8_native("output.weight", VOCAB, HIDDEN, 10, 0.015);
    b.raw_f32("output_norm.weight", norm_vec(HIDDEN, &mut rng));

    // Layer 0: Plain + DeltaNet (split projections, per-head 128x128) + Dense FFN
    b.raw_f32("blk.0.attn_norm.weight", norm_vec(HIDDEN, &mut rng));
    b.raw_f32("blk.0.ffn_norm.weight", norm_vec(HIDDEN, &mut rng));
    b.q8_native("blk.0.attn_qkv.weight", CONV_DIM, HIDDEN, 120, 0.002);
    b.q8_native("blk.0.attn_gate.weight", V_DIM, HIDDEN, 121, 0.002);
    b.q8_native("blk.0.ssm_beta.weight", VH, HIDDEN, 122, 0.003);
    b.q8_native("blk.0.ssm_alpha.weight", VH, HIDDEN, 123, 0.003);
    b.q8_native("blk.0.ssm_out.weight", HIDDEN, V_DIM, 124, 0.0015);
    let conv_w: Vec<f32> = (0..CONV_DIM * CONV_K)
        .map(|_| lcg(&mut rng) * 0.2)
        .collect();
    b.raw_f32("blk.0.ssm_conv1d.weight", conv_w);
    b.raw_f32("blk.0.ssm_a", vec![-0.15, -0.25, -0.35, -0.45]);
    b.raw_f32("blk.0.ssm_dt.bias", vec![0.1, -0.05, 0.2, 0.0]);
    b.raw_f32("blk.0.ssm_norm.weight", norm_vec(VD, &mut rng));
    b.add_dense_ffn("blk.0", 130);

    // Layer 1: Plain + QSA sparse attention (Int8G32 indexer, ratio=4, budget=4, F16 KV) + Dense FFN
    b.raw_f32("blk.1.attn_norm.weight", norm_vec(HIDDEN, &mut rng));
    b.raw_f32("blk.1.ffn_norm.weight", norm_vec(HIDDEN, &mut rng));
    b.q8_native("blk.1.attn_q.weight", 2 * heads_q * HD, HIDDEN, 220, 0.002);
    b.q8_native("blk.1.attn_k.weight", HKV * HD, HIDDEN, 221, 0.002);
    b.q8_native("blk.1.attn_v.weight", HKV * HD, HIDDEN, 222, 0.002);
    b.q8_native(
        "blk.1.attn_output.weight",
        HIDDEN,
        heads_q * HD,
        223,
        0.0015,
    );
    b.raw_f32("blk.1.attn_q_norm.weight", norm_vec(HD, &mut rng));
    b.raw_f32("blk.1.attn_k_norm.weight", norm_vec(HD, &mut rng));
    if sparse {
        b.q8_native(
            "blk.1.indexer.q_proj.weight",
            IDX_HEADS * IDX_DIM,
            HIDDEN,
            231,
            0.005,
        );
        b.q8_native("blk.1.indexer.k_proj.weight", IDX_DIM, HIDDEN, 232, 0.005);
        b.raw_f32(
            "blk.1.indexer.q_norm.weight",
            (0..IDX_DIM).map(|_| lcg(&mut rng) * 0.2).collect(),
        );
        b.raw_f32(
            "blk.1.indexer.k_norm.weight",
            (0..IDX_DIM).map(|_| lcg(&mut rng) * 0.2).collect(),
        );
    }
    b.add_dense_ffn("blk.1", 240);

    let dense_names = |stem: &str| {
        [
            format!("{stem}.ffn_gate.weight"),
            format!("{stem}.ffn_up.weight"),
            format!("{stem}.ffn_down.weight"),
        ]
    };
    let attend = Scoring::rotary("blk.1".to_owned(), None, true);
    let scoring = if sparse {
        Scoring::Sparse {
            attend: Box::new(attend),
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
        }
    } else {
        attend
    };
    let layers = vec![
        Layer {
            norms: [
                Some("blk.0.attn_norm.weight".to_owned()),
                Some("blk.0.ffn_norm.weight".to_owned()),
            ],
            site: Site::Plain,
            mixer: Mixer::Delta {
                names: Box::new(DeltaNames::split("blk.0")),
                slot: 0,
            },
            forward: Forward::Dense(dense_names("blk.0")),
        },
        Layer {
            norms: [
                Some("blk.1.attn_norm.weight".to_owned()),
                Some("blk.1.ffn_norm.weight".to_owned()),
            ],
            site: Site::Plain,
            mixer: Mixer::Attend { scoring, slot: 0 },
            forward: Forward::Dense(dense_names("blk.1")),
        },
    ];
    let shape = LoopShape {
        hidden: HIDDEN,
        feed_forward: FF,
        heads_q,
        heads_kv: HKV,
        head_dim: HD,
        delta_key_heads: KH,
        delta_key_dim: KD,
        delta_value_heads: VH,
        delta_value_dim: VD,
        conv_kernel: CONV_K,
        vocab: VOCAB,
        context: TRAINED_CEILING,
        eps: EPS,
    };
    let inv_freq: Vec<f32> = (0..(ROT_DIMS / 2))
        .map(|i| 1.0 / FREQ_BASE.powf(2.0 * i as f32 / ROT_DIMS as f32))
        .collect();
    let plan_spec = StepPlanSpec::from_parts(
        FAMILY,
        [1, CONV_DIM * (CONV_K - 1), VH * KD * VD, 1],
        [heads_q, HKV, HD],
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
    let plan_spec = if sparse {
        let idx_spec =
            QsaIndexerSpec::with_format(RATIO as u32, IDX_DIM as u32, QsaIndexFormat::Int8G32)
                .expect("indexer spec");
        plan_spec.with_indexer(idx_spec)
    } else {
        plan_spec
    };
    let attn_dims = attend::Dims {
        heads: heads_q,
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
        experts: None,
        gated_shared: false,
        dense_ff: FF,
        shared_ff: 0,
        has_gate: true,
        delta_dims,
        attn_dims,
        attn_slot_dims: vec![attn_dims],
        attn_slot_window: vec![None],
        inv_freq,
        softcap: None,
        embed_norm_eps: None,
        mamba_dims: None,
        ungated_moe_rule: None,
        extensions: StepExtensions::default(),
        plan_spec,
    };
    let loaded = CudaWeights::from_weights(b.weights).expect("weights");
    (spec, loaded)
}

fn make_embed_rows(tokens: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(tokens.len() * HIDDEN);
    for &tok in tokens {
        let mut rng = 0x51a7_33c9_9e37_79b9_u64 ^ u64::from(tok);
        for _ in 0..HIDDEN {
            out.push(lcg(&mut rng) * 0.6);
        }
    }
    out
}

fn read_argmax(step: &LoopStep<'_>) -> u32 {
    let mut bytes = vec![0u8; VOCAB * F32];
    step.logits_row()
        .read_at(step.stream(), 0, &mut bytes)
        .expect("read logits");
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes(*chunk);
        assert!(v.is_finite(), "non-finite logit at token {i}: {v}");
        if v > best_val {
            best_val = v;
            best_id = i as u32;
        }
    }
    best_id
}

fn prefill_part(step: &mut LoopStep<'_>, part: &mut LoopPart, tokens: &[u32]) {
    let embeds = make_embed_rows(tokens);
    step.swap_part(part);
    step.prefill(&embeds, 0).expect("prefill sparse part");
    step.swap_part(part);
    part.fed = tokens.len();
}

/// Opens the fixture with the given head form through `StepExtensions`, the path serving takes.
/// The form changes no weight and no layout. A 'static step borrows its weights for its whole
/// life: the weights are leaked, as serving does.
fn open_form(ctx: &Rc<CudaContext>, form: GdnHeadsForm, sparse: bool) -> LoopStep<'static> {
    let (mut spec, loaded) = build_fixture_with(Rc::clone(ctx), sparse);
    spec.extensions.gdn_form = form;
    let loaded: &'static CudaWeights = Box::leak(Box::new(loaded));
    let mut none_store = None;
    LoopStep::open_spec_with(
        Rc::clone(ctx),
        loaded,
        spec,
        CACHE_ROWS,
        false,
        None,
        &mut none_store,
        false,
        TRAINED_CEILING,
        PREFILL_ROWS,
        Some(crate::family::kv_format::KvTransformMeta::NONE),
        (1, 0),
    )
    .expect("open WindowWalk LoopStep")
}

#[test]
fn add_eps_sigmoid_heads_refuse_graph_capture_and_verify_spec() {
    if !device_present("add_eps_sigmoid_heads_refuse_graph_capture_and_verify_spec") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let plain = open_form(&ctx, GdnHeadsForm::GgmlSilu, true);
    assert!(plain.host_can_graph(0));

    // The add-epsilon sigmoid scan takes the host position, so a captured graph would bake it (#345).
    let mut step = open_form(&ctx, GdnHeadsForm::AddEpsSigmoid, true);
    assert!(!step.host_can_graph(0));
    let refused = step
        .enable_verify_spec(1)
        .expect_err("verify must refuse the head form");
    assert!(
        refused.describe().contains("add-epsilon sigmoid head form"),
        "{refused:?}"
    );
}

#[test]
fn add_eps_sigmoid_heads_refuse_decode_graph_capture() {
    if !device_present("add_eps_sigmoid_heads_refuse_decode_graph_capture") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    // The whole-step and trunk decode graph of `exec_decode_step`, on a step with no gated site
    // or n-gram block (#565).
    let plain = open_form(&ctx, GdnHeadsForm::GgmlSilu, true);
    assert!(plain.can_capture_decode_graph(false, false, 0));
    let eps = open_form(&ctx, GdnHeadsForm::AddEpsSigmoid, true);
    assert!(!eps.can_capture_decode_graph(false, false, 0));
}

/// Runs a two-part window twice on a fresh step of `form` with the window graph cache enabled,
/// and returns how many window graphs it recorded: a key runs eagerly on its first pass and
/// captures on its second. The dense fixture has no indexer, which refuses that graph by itself.
/// The switch is read from the environment at open, and no test of this crate sets one, so the
/// test sets the field that the open assigns.
fn window_graphs_recorded(ctx: &Rc<CudaContext>, form: GdnHeadsForm) -> usize {
    let mut step = open_form(ctx, form, false);
    step.window_graph_enabled = true;
    let prompts: [&[u32]; 2] = [&[1, 5, 9, 13], &[2, 6, 10, 14, 18]];
    let mut parts: Vec<LoopPart> = (0..2)
        .map(|_| step.new_part(CACHE_ROWS).expect("window part"))
        .collect();
    for (part, prompt) in parts.iter_mut().zip(prompts) {
        prefill_part(&mut step, part, prompt);
    }
    let [a, b] = &mut parts[..] else {
        unreachable!()
    };
    let greedy = Sampler::greedy();
    for _ in 0..2 {
        step.step_parts_drawn(&mut [a, b], &[11, 23], &[&greedy, &greedy], VOCAB, |toks| {
            Ok(make_embed_rows(toks))
        })
        .expect("dense window step");
    }
    step.window_replays
        .recorded_count()
        .expect("window replay count")
}

#[test]
fn add_eps_sigmoid_heads_refuse_window_graph_capture() {
    if !device_present("add_eps_sigmoid_heads_refuse_window_graph_capture") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    assert_ne!(window_graphs_recorded(&ctx, GdnHeadsForm::GgmlSilu), 0);
    assert_eq!(window_graphs_recorded(&ctx, GdnHeadsForm::AddEpsSigmoid), 0);
}

/// The window's session check refuses the add-epsilon sigmoid form by name, so a site with the
/// form cannot reach the window's multi-row rule, which is not the form's scan (#624). The plain
/// form passes the same check on the same fixture.
#[test]
fn add_eps_sigmoid_heads_are_refused_as_a_pooled_window() {
    if !device_present("add_eps_sigmoid_heads_are_refused_as_a_pooled_window") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    open_form(&ctx, GdnHeadsForm::GgmlSilu, true)
        .check_sessions()
        .expect("the plain head form hosts the window");
    let refused = open_form(&ctx, GdnHeadsForm::AddEpsSigmoid, true)
        .check_sessions()
        .expect_err("the window refuses the add-epsilon sigmoid head form");
    assert!(
        refused
            .describe()
            .contains("max_seqs above 1 is unsupported on the add-epsilon sigmoid head form"),
        "{refused:?}"
    );
}

#[test]
fn loop_step_sparse_window_matches_sequential_across_grow_and_snapshot() {
    if !device_present("loop_step_sparse_window_matches_sequential_across_grow_and_snapshot") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let (spec, weights) = build_fixture(Rc::clone(&ctx));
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
        TRAINED_CEILING,
        PREFILL_ROWS,
        Some(crate::family::kv_format::KvTransformMeta::NONE),
        (1, 0),
    )
    .expect("open sparse WindowWalk LoopStep");

    step.check_sessions()
        .expect("sparse F16 LoopStep must allow pooled sessions");
    assert!(
        step.can_batch_window(),
        "sparse F16 LoopStep must allow batched WindowWalk"
    );

    // Three parts starting at distinct lengths crossing multiple ratio=4 indexer blocks.
    let prompts: [&[u32]; 3] = [
        &[1, 5, 9, 13, 17],
        &[2, 6, 10, 14, 18, 22, 26, 30, 34],
        &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51],
    ];
    let mut bat: Vec<LoopPart> = (0..3)
        .map(|_| step.new_part(CACHE_ROWS).expect("batched part"))
        .collect();
    let mut seq: Vec<LoopPart> = (0..3)
        .map(|_| step.new_part(CACHE_ROWS).expect("seq ref part"))
        .collect();
    for i in 0..3 {
        prefill_part(&mut step, &mut bat[i], prompts[i]);
        prefill_part(&mut step, &mut seq[i], prompts[i]);
    }

    // Grow parts 1 and 2 beyond initial CACHE_ROWS (16) toward TRAINED_CEILING (32).
    step.grow_part(&mut bat[1], 24).expect("grow bat[1]");
    step.grow_part(&mut seq[1], 24).expect("grow seq[1]");
    step.grow_part(&mut bat[2], TRAINED_CEILING)
        .expect("grow bat[2]");
    step.grow_part(&mut seq[2], TRAINED_CEILING)
        .expect("grow seq[2]");

    let greedy = Sampler::greedy();
    let samplers = [&greedy, &greedy, &greedy];
    let mut next_toks = [11u32, 23u32, 37u32];
    for decode_step in 0..6 {
        let mut expected = [0u32; 3];
        for i in 0..3 {
            let emb = make_embed_rows(&[next_toks[i]]);
            let pos = seq[i].fed;
            step.swap_part(&mut seq[i]);
            step.decode(&emb, pos).expect("seq decode");
            expected[i] = read_argmax(&step);
            step.swap_part(&mut seq[i]);
            seq[i].fed += 1;
        }
        let [b0, b1, b2] = &mut bat[..] else {
            unreachable!()
        };
        let drawn = step
            .step_parts_drawn(&mut [b0, b1, b2], &next_toks, &samplers, VOCAB, |toks| {
                Ok(make_embed_rows(toks))
            })
            .expect("sparse batched step_parts_drawn");
        assert_eq!(
            drawn, expected,
            "sparse WindowWalk diverged from sequential decode at step {decode_step}"
        );
        next_toks = expected;
    }

    // Snapshot export/import round-trip on grown sparse part (fed=19, crossing 4 completed blocks).
    step.swap_part(&mut bat[2]);
    let fed = bat[2].fed;
    let snap = step.export_snapshot(fed).expect("export sparse snapshot");
    step.swap_part(&mut bat[2]);
    assert!(
        snap.shape.extra_fixed.is_some_and(|n| n > 0),
        "sparse snapshot must carry QSA raw rings"
    );
    let mut restored = step.new_part(TRAINED_CEILING).expect("restored part");
    step.swap_part(&mut restored);
    step.import_snapshot(&snap, None)
        .expect("import sparse snapshot");
    step.swap_part(&mut restored);
    restored.fed = fed;

    // Step original and restored side by side across block boundary pos=19 -> 20..22.
    let mut pair_tok = next_toks[2];
    for step_idx in 0..4 {
        let drawn = step
            .step_parts_drawn(
                &mut [&mut bat[2], &mut restored],
                &[pair_tok, pair_tok],
                &[&greedy, &greedy],
                VOCAB,
                |toks| Ok(make_embed_rows(toks)),
            )
            .expect("sparse snapshot round-trip WindowWalk");
        assert_eq!(
            drawn[0], drawn[1],
            "snapshot-restored sparse part diverged at step {step_idx}"
        );
        pair_tok = drawn[0];
    }
}

#[test]
fn owned_loop_step_reclaims_device_bytes_on_drop_and_reloads_sequentially() {
    if !device_present("owned_loop_step_reclaims_device_bytes_on_drop_and_reloads_sequentially") {
        return;
    }
    let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
    let live_before = crate::kernels::cuda::live_device_bytes();

    // Cycle 1: owned LoopStep<'static> plus CudaHeadRef keep Rc<CudaWeights> alive until both drop.
    let (spec, weights) = build_fixture(Rc::clone(&ctx));
    let weights = Rc::new(weights);
    let mut none_store = None;
    let mut step: LoopStep<'static> = LoopStep::open_spec_with(
        Rc::clone(&ctx),
        Rc::clone(&weights),
        spec,
        CACHE_ROWS,
        false,
        None,
        &mut none_store,
        false,
        TRAINED_CEILING,
        PREFILL_ROWS,
        Some(crate::family::kv_format::KvTransformMeta::NONE),
        (1, 0),
    )
    .expect("open owned LoopStep cycle 1");
    assert!(
        crate::kernels::cuda::live_device_bytes() > live_before,
        "owned LoopStep must allocate live device bytes"
    );
    let emb = make_embed_rows(&[7]);
    step.decode(&emb, 0).expect("cycle 1 decode");
    let head_ref = step.head_ref();
    drop(weights);
    drop(step);
    assert_eq!(head_ref.as_weight().n_rows(), VOCAB);
    assert!(
        crate::kernels::cuda::live_device_bytes() > live_before,
        "CudaHeadRef must keep Rc<CudaWeights> alive after LoopStep drops"
    );
    drop(head_ref);
    assert_eq!(
        crate::kernels::cuda::live_device_bytes(),
        live_before,
        "dropping owned LoopStep and CudaHeadRef must reclaim all device bytes"
    );

    // Cycle 2: a second owned LoopStep<'static> opens sequentially in the same process.
    let (spec2, weights2) = build_fixture(Rc::clone(&ctx));
    let weights2 = Rc::new(weights2);
    let mut none_store2 = None;
    let mut step2: LoopStep<'static> = LoopStep::open_spec_with(
        Rc::clone(&ctx),
        weights2,
        spec2,
        CACHE_ROWS,
        false,
        None,
        &mut none_store2,
        false,
        TRAINED_CEILING,
        PREFILL_ROWS,
        Some(crate::family::kv_format::KvTransformMeta::NONE),
        (1, 0),
    )
    .expect("open owned LoopStep cycle 2");
    step2.decode(&emb, 0).expect("cycle 2 decode");
    drop(step2);
    assert_eq!(
        crate::kernels::cuda::live_device_bytes(),
        live_before,
        "second sequential owned LoopStep must reclaim all device bytes on drop"
    );
}
