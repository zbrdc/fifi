//! End-to-end Metal device tests for the `family::step` [`Device`] seam: allocation accounting,
//! state reset, shared [`Walk`] over [`Site::Plain`] + [`Forward::Dense`] (single-row `dense_gemv`
//! and multi-row `dense_gemm`), and [`Head::logits`] with softcap.

use half::{bf16, f16};

use super::attend::{self, At, AttendRows, Scoring, relative};
use super::conv;
use super::delta::{self, DeltaNames};
use super::depth::{self, BankMix, BankRead, Depth, DepthSite};
use super::ffn::{self, Join};
use super::head::{Head, HeadWeight};
use super::layout::{RecurrentKind, StepStateLayout};
use super::moe;
use super::recipe::{Forward, Layer, Mixer, Model, Repeat, Site, Walk};
use super::rows::{Metal, Out, Rows, StepIo};
use super::scratch::{Core, Count, OnMetal, Widths};
use super::state::State;
use super::walk::{self, Half};
use crate::EngError;
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::kernels::metal::{
    DenseDtype, DeviceBuffer as MetalBuffer, MetalContext, MetalFrame, MetalQuantType,
    MetalWeights, RELATIVE_HEAD_DIM, RELATIVE_PREP_TAPS, RelativeAttentionShape, RelativeKvFormat,
    RelativeLogScale, RelativePrepMath, RelativePrepShape,
};
use crate::weights::dequantize;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(buffer: &MetalBuffer, count: usize) -> Vec<f32> {
    let raw = buffer.read(0, count * 4).expect("read Metal buffer");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn bf16_matrix(rows: usize, cols: usize, seed: u32) -> (Vec<f32>, Vec<u8>) {
    let mut state = seed;
    let mut vals = Vec::with_capacity(rows * cols);
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for _ in 0..rows * cols {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let raw = ((state >> 16) as f32 / 65535.0 - 0.5) * 0.25;
        let q = bf16::from_f32(raw);
        vals.push(q.to_f32());
        bytes.extend_from_slice(&q.to_bits().to_le_bytes());
    }
    (vals, bytes)
}

fn cpu_rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = (mean_sq + eps).sqrt().recip();
    x.iter().zip(w).map(|(v, g)| v * scale * g).collect()
}

fn cpu_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            let row = &w[r * cols..(r + 1) * cols];
            row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>()
        })
        .collect()
}

fn cpu_silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

#[test]
fn metal_alloc_count_matches_live_bytes_and_state_reset_zeroes_buffers() {
    let ctx = MetalContext::new().expect("Metal device");
    let before = ctx.live_bytes();
    let widths = Widths {
        rows: 4,
        hidden: 64,
        streams: 1,
        proj: 64,
        conv: 64,
        read: 64,
        product: 0,
        vocab: 32,
        fixup: 4,
    };
    let layout = StepStateLayout::builder(16)
        .recurrent_with_kind(RecurrentKind::DeltaNet, 1, 32, 64)
        .attention_uniform(
            1,
            KvFormat::F16,
            KvRowShape {
                heads_kv: 1,
                head_dim: 8,
            },
            None,
        )
        .finalize()
        .expect("layout");

    let count = Count::default();
    let _ = Core::new(&count, widths).expect("count Core");
    let _ = State::from_layout(&count, &layout).expect("count State");

    let on_metal = OnMetal(&ctx);
    let core = Core::new(&on_metal, widths).expect("alloc Core on Metal");
    let state = State::from_layout(&on_metal, &layout).expect("alloc State on Metal");
    assert_eq!(
        (ctx.live_bytes() - before) as u64,
        count.total(),
        "OnMetal allocation bytes must match Count::total()"
    );

    // Poison every carried buffer, then reset through the shared State::reset seam.
    for buffer in state.buffers() {
        buffer
            .write(0, &vec![0x5Au8; buffer.bytes()])
            .expect("poison state buffer");
    }
    let frame = MetalFrame::new(ctx.frame());
    state.reset(&frame).expect("state reset");
    frame.drain().expect("drain reset frame");
    for buffer in state.buffers() {
        let got = buffer.read(0, buffer.bytes()).expect("read zeroed state");
        assert!(
            got.iter().all(|&b| b == 0),
            "state buffer was not zeroed by State::reset"
        );
    }
    drop((core, state));
    assert_eq!(ctx.live_bytes(), before);
}

struct MiniMetalModel {
    ctx: MetalContext,
    frame: MetalFrame,
    weights: MetalWeights,
    layers: Vec<Layer>,
    core: Core<MetalBuffer>,
    state: State<MetalBuffer>,
    gu: MetalBuffer,
    act: MetalBuffer,
    act_q8: MetalBuffer,
    hidden: usize,
    ff: usize,
    eps: f32,
    mix_delta: Vec<f32>,
}

impl Model<Metal> for MiniMetalModel {
    fn family(&self) -> &'static str {
        "metal-seam-test"
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_, Metal> {
        StepIo {
            family: self.family(),
            ctx: &self.ctx,
            stream: &self.frame,
            weights: &self.weights,
            derived: None,
            product_q8: &self.core.product_q8,
            fixup: &self.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core<MetalBuffer> {
        &self.core
    }

    fn state(&self) -> &State<MetalBuffer> {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn eps(&self) -> f32 {
        self.eps
    }

    fn relative(&self, _visit: usize, _slot: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        // Verify the mixer half ran after norm by supplying deterministic mixer output rows.
        self.core
            .mix_out
            .write(0, &f32_bytes(&self.mix_delta[..n * self.hidden]))
    }

    fn dense(&self, n: usize) -> Result<(Join, ffn::Scratch<'_, Metal>), EngError> {
        let gu_range = self.gu.range(0, n * 2 * self.ff * 4)?;
        Ok((
            Join::Swiglu,
            ffn::Scratch {
                gate: Out {
                    dst: gu_range,
                    ld: 2 * self.ff,
                    col_off: 0,
                },
                up: Out {
                    dst: gu_range,
                    ld: 2 * self.ff,
                    col_off: self.ff,
                },
                act: Rows::both(&self.act_q8, &self.act),
            },
        ))
    }
}

#[test]
fn metal_walk_plain_dense_ffn_and_head_matches_cpu_reference() {
    let hidden = 64usize;
    let ff = 96usize;
    let vocab = 32usize;
    let eps = 1e-5f32;
    let cap = 30.0f32;

    for n in [1usize, 4usize] {
        let ctx = MetalContext::new().expect("Metal device");
        let on_metal = OnMetal(&ctx);
        let widths = Widths {
            rows: n,
            hidden,
            streams: 1,
            proj: hidden,
            conv: hidden,
            read: hidden,
            product: 0,
            vocab,
            fixup: 4,
        };
        let core = Core::new(&on_metal, widths).expect("Core");
        let state = State::from_layout(&on_metal, &StepStateLayout::empty(16).expect("layout"))
            .expect("State");

        let norm0: Vec<f32> = (0..hidden).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let norm1: Vec<f32> = (0..hidden).map(|i| 1.1 - (i % 5) as f32 * 0.04).collect();
        let norm_head: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 3) as f32 * 0.07).collect();
        let (w_gate, b_gate) = bf16_matrix(ff, hidden, 101);
        let (w_up, b_up) = bf16_matrix(ff, hidden, 202);
        let (w_down, b_down) = bf16_matrix(hidden, ff, 303);
        let (w_head, b_head) = bf16_matrix(vocab, hidden, 404);

        let mut weights = MetalWeights::default();
        weights.insert_raw(
            "blk.0.attn_norm.weight",
            ctx.upload(&f32_bytes(&norm0)).unwrap(),
        );
        weights.insert_raw(
            "blk.0.ffn_norm.weight",
            ctx.upload(&f32_bytes(&norm1)).unwrap(),
        );
        weights.insert_raw(
            "output_norm.weight",
            ctx.upload(&f32_bytes(&norm_head)).unwrap(),
        );
        weights.insert_raw("output.weight", ctx.upload(&b_head).unwrap());
        weights.insert_dense(
            "blk.0.ffn_gate.weight",
            ff,
            hidden,
            DenseDtype::Bf16,
            ctx.upload(&b_gate).unwrap(),
        );
        weights.insert_dense(
            "blk.0.ffn_up.weight",
            ff,
            hidden,
            DenseDtype::Bf16,
            ctx.upload(&b_up).unwrap(),
        );
        weights.insert_dense(
            "blk.0.ffn_down.weight",
            hidden,
            ff,
            DenseDtype::Bf16,
            ctx.upload(&b_down).unwrap(),
        );

        let layer = Layer {
            norms: [
                Some("blk.0.attn_norm.weight".to_owned()),
                Some("blk.0.ffn_norm.weight".to_owned()),
            ],
            site: Site::Plain,
            mixer: Mixer::relative(0),
            forward: Forward::Dense([
                "blk.0.ffn_gate.weight".to_owned(),
                "blk.0.ffn_up.weight".to_owned(),
                "blk.0.ffn_down.weight".to_owned(),
            ]),
        };

        let resid_in: Vec<f32> = (0..n * hidden)
            .map(|i| ((i * 17) % 29) as f32 * 0.05 - 0.7)
            .collect();
        let mix_delta: Vec<f32> = (0..n * hidden)
            .map(|i| ((i * 13) % 23) as f32 * 0.03 - 0.3)
            .collect();
        core.resid[0]
            .write(0, &f32_bytes(&resid_in))
            .expect("write initial residual");

        let gu = ctx.allocate(n * 2 * ff * 4).expect("gu");
        let act = ctx.allocate(n * ff * 4).expect("act");
        let act_q8 = ctx.allocate(4).expect("act_q8");
        let frame = MetalFrame::new(ctx.frame());

        let model = MiniMetalModel {
            ctx,
            frame,
            weights,
            layers: vec![layer],
            core,
            state,
            gu,
            act,
            act_q8,
            hidden,
            ff,
            eps,
            mix_delta: mix_delta.clone(),
        };

        let io = model.io(false);
        model.layers[0]
            .check(&io.map())
            .expect("Layer::check passes with all tensors present");

        // Run the shared walk (Plain read + rms_norm, Relative mixer, Dense SwiGLU FFN via
        // dense_gemv for n=1 or dense_gemm for n=4, Plain apply + row_add).
        walk::visits(&mut Walk(&model), n, 0, |_, _| Ok(())).expect("shared walk on Metal");

        let final_plane = &model.core.resid[model.core.cur.get()];
        let last_row = final_plane
            .range((n - 1) * hidden * 4, hidden * 4)
            .expect("last row range");
        let head = Head {
            norm: Some(io.raw("output_norm.weight").expect("head norm")),
            eps,
            weight: HeadWeight::Dense {
                codes: io.raw("output.weight").expect("head weight"),
                dtype: DenseDtype::Bf16,
                rows: vocab,
                cols: hidden,
            },
            softcap: Some(cap),
            normed: model.core.normed_rows(),
            logits: &model.core.logits,
        };
        head.logits(&io, last_row).expect("head logits on Metal");
        model.frame.drain().expect("drain step frame");

        // Verify every output row and softcapped logits against CPU reference.
        let got_resid = read_f32(final_plane, n * hidden);
        let mut expected_resid = Vec::with_capacity(n * hidden);
        for t in 0..n {
            let mut sum = vec![0.0f32; hidden];
            for c in 0..hidden {
                sum[c] = resid_in[t * hidden + c] + mix_delta[t * hidden + c];
            }
            let normed = cpu_rms_norm(&sum, &norm1, eps);
            let g = cpu_matvec(&w_gate, ff, hidden, &normed);
            let u = cpu_matvec(&w_up, ff, hidden, &normed);
            let joined: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(&gv, &uv)| cpu_silu(gv) * uv)
                .collect();
            let down = cpu_matvec(&w_down, hidden, ff, &joined);
            for c in 0..hidden {
                expected_resid.push(sum[c] + down[c]);
            }
        }
        for (i, (&got, &want)) in got_resid.iter().zip(&expected_resid).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4,
                "n={n} resid[{i}]: got={got} want={want}"
            );
        }

        let got_logits = read_f32(&model.core.logits, vocab);
        let last_cpu = &expected_resid[(n - 1) * hidden..n * hidden];
        let normed_last = cpu_rms_norm(last_cpu, &norm_head, eps);
        let raw_logits = cpu_matvec(&w_head, vocab, hidden, &normed_last);
        let expected_logits: Vec<f32> = raw_logits
            .into_iter()
            .map(|v| cap * (v / cap).tanh())
            .collect();
        for (i, (&got, &want)) in got_logits.iter().zip(&expected_logits).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4,
                "n={n} logit[{i}]: got={got} want={want}"
            );
        }
    }
}

fn cpu_rms_unit(row: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let scale = (ss / row.len() as f64 + f64::from(eps)).sqrt().recip();
    row.iter().map(|&v| (f64::from(v) * scale) as f32).collect()
}

fn cpu_depth_mix(
    state: &[f32],
    first_block: usize,
    blocks: usize,
    width: usize,
    query: Option<&[f32]>,
    eps: f32,
) -> Vec<f32> {
    let Some(query) = query else {
        return state[..width].to_vec();
    };
    let current = cpu_rms_unit(&state[..width], eps);
    let mut rows: Vec<&[f32]> = (first_block..blocks)
        .rev()
        .map(|b| &state[(b + 1) * width..(b + 2) * width])
        .collect();
    rows.push(&current);
    let inv_sqrt = (width as f64).sqrt().recip();
    let scores: Vec<f64> = rows
        .iter()
        .map(|r| {
            let dot: f64 = r
                .iter()
                .zip(query)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            dot * inv_sqrt
        })
        .collect();
    let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|&s| (s - peak).exp()).collect();
    let mass: f64 = weights.iter().sum();
    let mut out = vec![0.0f64; width];
    for (w, r) in weights.iter().zip(&rows) {
        for (dst, &v) in out.iter_mut().zip(*r) {
            *dst += w * f64::from(v);
        }
    }
    out.into_iter().map(|v| (v / mass) as f32).collect()
}

struct DepthMetalModel {
    ctx: MetalContext,
    frame: MetalFrame,
    weights: MetalWeights,
    layers: Vec<Layer>,
    core: Core<MetalBuffer>,
    state: State<MetalBuffer>,
    depth_planes: [MetalBuffer; 2],
    depth_mark: MetalBuffer,
    depth_health: MetalBuffer,
    depth_input: MetalBuffer,
    bank_msg_out: MetalBuffer,
    extra_role_out: MetalBuffer,
    blocks: Vec<usize>,
    planes: Vec<usize>,
    hidden: usize,
    capacity: usize,
    eps: f32,
    use_bank_read: bool,
    mixer_branch: Vec<MetalBuffer>,
    forward_branch: Vec<MetalBuffer>,
}

impl Model<Metal> for DepthMetalModel {
    fn family(&self) -> &'static str {
        "metal-depth-test"
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_, Metal> {
        StepIo {
            family: self.family(),
            ctx: &self.ctx,
            stream: &self.frame,
            weights: &self.weights,
            derived: None,
            product_q8: &self.core.product_q8,
            fixup: &self.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core<MetalBuffer> {
        &self.core
    }

    fn state(&self) -> &State<MetalBuffer> {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn eps(&self) -> f32 {
        self.eps
    }

    fn depth_site(&self) -> Result<DepthSite<'_, Metal>, EngError> {
        Ok(DepthSite {
            depth: Depth {
                width: self.hidden,
                capacity: self.capacity,
                eps: self.eps,
                states: &self.depth_planes[0],
                bank: Some(&self.depth_planes[1]),
                mark: Some(&self.depth_mark),
                health: &self.depth_health,
            },
            blocks: &self.blocks,
            planes: &self.planes,
            input: &self.depth_input,
        })
    }

    fn depth_bank(
        &self,
        visit: usize,
        half: Half,
    ) -> Result<Option<BankRead<'_, Metal>>, EngError> {
        if !self.use_bank_read || visit != 2 || half != Half::Mixer {
            return Ok(None);
        }
        let io = self.io(false);
        Ok(Some(BankRead {
            bank: Some(BankMix {
                first_block: 0,
                blocks: 1,
                roles: vec![(
                    io.raw("bank.q")?,
                    self.bank_msg_out.range(0, self.hidden * 4)?,
                )],
            }),
            extra_roles: vec![(
                io.raw("extra.q")?,
                self.extra_role_out.range(0, self.hidden * 4)?,
            )],
        }))
    }

    fn relative(&self, visit: usize, _slot: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        let len = n * self.hidden;
        self.frame
            .borrow_mut()
            .row_add(crate::kernels::metal::RowAddCall {
                out: self.core.mix_out.range(0, len * 4)?,
                x: self.depth_input.range(0, len * 4)?,
                y: self.mixer_branch[visit].range(0, len * 4)?,
                n: len,
                flag: None,
                fused: false,
            })
    }

    fn stacked_routed(&self, visit: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        let len = n * self.hidden;
        self.frame
            .borrow_mut()
            .row_add(crate::kernels::metal::RowAddCall {
                out: self.core.forward_out.range(0, len * 4)?,
                x: self.depth_input.range(0, len * 4)?,
                y: self.forward_branch[visit].range(0, len * 4)?,
                n: len,
                flag: None,
                fused: false,
            })
    }
}

#[test]
fn metal_walk_depth_attention_with_seal_mark_rewind_and_bank_matches_cpu_reference() {
    let hidden = 64;
    let capacity = 3;
    let eps = 1e-5;

    let make_layers = || {
        vec![
            Layer {
                norms: [None, None],
                site: Site::DepthAttention {
                    queries: [None, Some("q0.f".into())],
                    seal: true,
                    repeat: Repeat::Mark,
                },
                mixer: Mixer::relative(0),
                forward: Forward::StackedRouted,
            },
            Layer {
                norms: [None, None],
                site: Site::DepthAttention {
                    queries: [Some("q1.m".into()), Some("q1.f".into())],
                    seal: false,
                    repeat: Repeat::Step,
                },
                mixer: Mixer::relative(0),
                forward: Forward::StackedRouted,
            },
            Layer {
                norms: [None, None],
                site: Site::DepthAttention {
                    queries: [Some("q2.m".into()), Some("q2.f".into())],
                    seal: true,
                    repeat: Repeat::Rewind,
                },
                mixer: Mixer::relative(0),
                forward: Forward::StackedRouted,
            },
            Layer {
                norms: [None, None],
                site: Site::DepthAttention {
                    queries: [Some("q3.m".into()), Some("q3.f".into())],
                    seal: false,
                    repeat: Repeat::Leave,
                },
                mixer: Mixer::relative(0),
                forward: Forward::StackedRouted,
            },
        ]
    };

    let sample_layers = make_layers();
    let blocks = depth::blocks(&sample_layers);
    let planes = depth::planes(&sample_layers, 2);
    assert_eq!(blocks, [0, 1, 0, 1]);
    assert_eq!(planes, [0, 0, 1, 1]);

    for &n in &[1usize, 4usize] {
        let ctx = MetalContext::new().expect("Metal context");
        let mut weights = MetalWeights::default();
        let query_names = [
            "q0.f", "q1.m", "q1.f", "q2.m", "q2.f", "q3.m", "q3.f", "bank.q", "extra.q",
        ];
        let mut queries_cpu = std::collections::HashMap::new();
        for (idx, &name) in query_names.iter().enumerate() {
            let vals: Vec<f32> = (0..hidden)
                .map(|c| (((idx * 37 + c * 11) % 23) as f32 - 11.0) * 0.03)
                .collect();
            weights.insert_raw(name, ctx.upload(&f32_bytes(&vals)).expect(name));
            queries_cpu.insert(name, vals);
        }

        let on_metal = OnMetal(&ctx);
        let widths = Widths {
            rows: n,
            hidden,
            streams: 1,
            proj: hidden,
            conv: hidden,
            read: hidden,
            product: 0,
            vocab: 32,
            fixup: 4,
        };
        let core = Core::new(&on_metal, widths).expect("core");
        let state = State::from_layout(&on_metal, &StepStateLayout::empty(16).expect("layout"))
            .expect("state");

        let stride = 1 + capacity;
        let plane_elems = n * stride * hidden;
        let mut init_plane0 = vec![0.0f32; plane_elems];
        for row in 0..n {
            for c in 0..hidden {
                init_plane0[row * stride * hidden + c] =
                    (((row * 19 + c * 7) % 29) as f32 - 14.0) * 0.05;
            }
        }
        let plane0 = ctx.upload(&f32_bytes(&init_plane0)).expect("plane0");
        let plane1 = ctx
            .upload(&f32_bytes(&vec![0.0f32; plane_elems]))
            .expect("plane1");
        let mark = ctx
            .upload(&f32_bytes(&vec![0.0f32; plane_elems]))
            .expect("mark");
        let health = ctx.upload(&f32_bytes(&[0.0f32])).expect("health");
        let depth_input = ctx.allocate(n * hidden * 4).expect("depth_input");
        let bank_msg_out = ctx.allocate(hidden * 4).expect("bank_msg_out");
        let extra_role_out = ctx.allocate(hidden * 4).expect("extra_role_out");

        let layers = make_layers();
        let mixer_branch_cpu: Vec<Vec<f32>> = (0..layers.len())
            .map(|v| {
                (0..n * hidden)
                    .map(|i| (((v * 13 + i * 5) % 19) as f32 - 9.0) * 0.02)
                    .collect()
            })
            .collect();
        let forward_branch_cpu: Vec<Vec<f32>> = (0..layers.len())
            .map(|v| {
                (0..n * hidden)
                    .map(|i| (((v * 17 + i * 3) % 17) as f32 - 8.0) * 0.02)
                    .collect()
            })
            .collect();
        let mixer_branch: Vec<MetalBuffer> = mixer_branch_cpu
            .iter()
            .map(|v| ctx.upload(&f32_bytes(v)).expect("mixer offset"))
            .collect();
        let forward_branch: Vec<MetalBuffer> = forward_branch_cpu
            .iter()
            .map(|v| ctx.upload(&f32_bytes(v)).expect("forward offset"))
            .collect();
        let frame = MetalFrame::new(ctx.frame());

        let model = DepthMetalModel {
            ctx,
            frame,
            weights,
            layers,
            core,
            state,
            depth_planes: [plane0, plane1],
            depth_mark: mark,
            depth_health: health,
            depth_input,
            bank_msg_out,
            extra_role_out,
            blocks: blocks.clone(),
            planes: planes.clone(),
            hidden,
            capacity,
            eps,
            use_bank_read: n == 1,
            mixer_branch,
            forward_branch,
        };

        let io = model.io(false);
        for layer in &model.layers {
            layer
                .check(&io.map())
                .expect("DepthAttention Layer::check passes");
        }

        walk::visits(&mut Walk(&model), n, 0, |_, _| Ok(())).expect("depth walk on Metal");
        model.frame.drain().expect("drain depth walk frame");

        // CPU reference simulation of the 4-visit walk.
        let mut cpu_planes = [init_plane0.clone(), vec![0.0f32; plane_elems]];
        let mut cpu_mark = vec![0.0f32; plane_elems];
        let mut expected_bank_msg = vec![0.0f32; hidden];
        let mut expected_extra_role = vec![0.0f32; hidden];

        for (visit, layer) in model.layers.iter().enumerate() {
            let Site::DepthAttention {
                queries,
                seal,
                repeat,
            } = &layer.site
            else {
                unreachable!()
            };
            let plane = planes[visit];
            let mut cur_blocks = blocks[visit];
            match repeat {
                Repeat::Mark => cpu_mark.copy_from_slice(&cpu_planes[plane]),
                Repeat::Rewind => cpu_planes[plane].copy_from_slice(&cpu_mark),
                Repeat::Step | Repeat::Leave => {}
            }

            if n == 1 && visit == 2 {
                expected_bank_msg = cpu_depth_mix(
                    &cpu_planes[plane ^ 1],
                    0,
                    1,
                    hidden,
                    Some(&queries_cpu["bank.q"]),
                    eps,
                );
                expected_extra_role = cpu_depth_mix(
                    &cpu_planes[plane],
                    0,
                    cur_blocks,
                    hidden,
                    Some(&queries_cpu["extra.q"]),
                    eps,
                );
            }

            // Mixer half.
            for row in 0..n {
                let st_off = row * stride * hidden;
                let q = queries[0].as_deref().map(|k| queries_cpu[k].as_slice());
                let mixed = cpu_depth_mix(
                    &cpu_planes[plane][st_off..st_off + (cur_blocks + 1) * hidden],
                    0,
                    cur_blocks,
                    hidden,
                    q,
                    eps,
                );
                let branch: Vec<f32> = mixed
                    .iter()
                    .enumerate()
                    .map(|(c, &v)| v + mixer_branch_cpu[visit][row * hidden + c])
                    .collect();
                if *seal {
                    let sealed = cpu_rms_unit(&cpu_planes[plane][st_off..st_off + hidden], eps);
                    cpu_planes[plane]
                        [st_off + (cur_blocks + 1) * hidden..st_off + (cur_blocks + 2) * hidden]
                        .copy_from_slice(&sealed);
                    cpu_planes[plane][st_off..st_off + hidden].copy_from_slice(&branch);
                } else {
                    for c in 0..hidden {
                        cpu_planes[plane][st_off + c] += branch[c];
                    }
                }
            }
            cur_blocks += usize::from(*seal);

            // Forward half.
            for row in 0..n {
                let st_off = row * stride * hidden;
                let q = queries[1].as_deref().map(|k| queries_cpu[k].as_slice());
                let mixed = cpu_depth_mix(
                    &cpu_planes[plane][st_off..st_off + (cur_blocks + 1) * hidden],
                    0,
                    cur_blocks,
                    hidden,
                    q,
                    eps,
                );
                for c in 0..hidden {
                    cpu_planes[plane][st_off + c] +=
                        mixed[c] + forward_branch_cpu[visit][row * hidden + c];
                }
            }
        }

        assert_eq!(read_f32(&model.depth_health, 1)[0].to_bits(), 0);
        for (p, want_plane) in cpu_planes.iter().enumerate() {
            let got = read_f32(&model.depth_planes[p], plane_elems);
            for (i, (&g, &w)) in got.iter().zip(want_plane).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4,
                    "n={n} plane={p} idx={i}: got={g} want={w}"
                );
            }
        }
        if n == 1 {
            let got_bank = read_f32(&model.bank_msg_out, hidden);
            let got_extra = read_f32(&model.extra_role_out, hidden);
            for (i, (&g, &w)) in got_bank.iter().zip(&expected_bank_msg).enumerate() {
                assert!((g - w).abs() <= 1e-4, "bank_msg[{i}]: got={g} want={w}");
            }
            for (i, (&g, &w)) in got_extra.iter().zip(&expected_extra_role).enumerate() {
                assert!((g - w).abs() <= 1e-4, "extra_role[{i}]: got={g} want={w}");
            }
        }
    }
}

#[test]
fn metal_step_conv_row_advances_ring_adds_state_and_refuses_mismatched_order() {
    let ctx = MetalContext::new().expect("Metal context");
    let width = 64usize;
    let taps = 4usize;

    let taps_vals: Vec<f32> = (0..width * taps)
        .map(|i| (((i * 23 + 7) % 19) as f32 - 9.0) * 0.04)
        .collect();
    let step_inputs: Vec<Vec<f32>> = (0..3)
        .map(|s| {
            (0..width)
                .map(|c| (((s * 31 + c * 13) % 29) as f32 - 14.0) * 0.05)
                .collect()
        })
        .collect();
    let init_state: Vec<f32> = (0..width).map(|c| (c as f32 - 32.0) * 0.02).collect();

    let taps_buf = ctx.upload(&f32_bytes(&taps_vals)).expect("taps");
    let hist_buf = ctx
        .upload(&f32_bytes(&vec![0.0f32; (taps - 1) * width]))
        .expect("history");
    let out_buf = ctx.allocate(width * 4).expect("out");
    let state_buf = ctx.upload(&f32_bytes(&init_state)).expect("state");
    let health_buf = ctx.upload(&f32_bytes(&[0.0f32])).expect("health");
    let frame = MetalFrame::new(ctx.frame());

    // Refusals before any dispatch: wrong ring order and Silu variant on conv::row.
    let probe_in = ctx.upload(&f32_bytes(&step_inputs[0])).expect("probe");
    assert!(matches!(
        conv::row(
            &ctx,
            &frame,
            conv::Variant::Residual,
            conv::Ring::oldest_first(
                hist_buf.range(0, (taps - 1) * width * 4).unwrap(),
                width,
                taps,
            ),
            conv::Row {
                input: probe_in.range(0, width * 4).unwrap(),
                taps: taps_buf.range(0, width * taps * 4).unwrap(),
                out: out_buf.range(0, width * 4).unwrap(),
                add: None,
                health: health_buf.range(0, 4).unwrap(),
            },
        ),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        conv::row(
            &ctx,
            &frame,
            conv::Variant::Silu,
            conv::Ring::oldest_first(
                hist_buf.range(0, (taps - 1) * width * 4).unwrap(),
                width,
                taps,
            ),
            conv::Row {
                input: probe_in.range(0, width * 4).unwrap(),
                taps: taps_buf.range(0, width * taps * 4).unwrap(),
                out: out_buf.range(0, width * 4).unwrap(),
                add: None,
                health: health_buf.range(0, 4).unwrap(),
            },
        ),
        Err(EngError::BadRequest(_))
    ));

    // Three sequential steps through conv::row into one frame: last step adds into `state_buf`.
    let in_bufs: Vec<MetalBuffer> = step_inputs
        .iter()
        .map(|row| ctx.upload(&f32_bytes(row)).expect("step input"))
        .collect();
    for (idx, in_buf) in in_bufs.iter().enumerate() {
        conv::row(
            &ctx,
            &frame,
            conv::Variant::Residual,
            conv::Ring::newest_first(
                hist_buf.range(0, (taps - 1) * width * 4).unwrap(),
                width,
                taps,
            ),
            conv::Row {
                input: in_buf.range(0, width * 4).unwrap(),
                taps: taps_buf.range(0, width * taps * 4).unwrap(),
                out: out_buf.range(0, width * 4).unwrap(),
                add: (idx == 2).then(|| state_buf.range(0, width * 4).unwrap()),
                health: health_buf.range(0, 4).unwrap(),
            },
        )
        .expect("conv::row on Metal");
    }
    frame.drain().expect("drain conv frame");

    // Reference simulation.
    let norm = (taps as f32 + 1.0).sqrt().recip();
    let mut cpu_hist = vec![vec![0.0f32; width]; taps - 1];
    let mut last_out = vec![0.0f32; width];
    let mut cpu_state = init_state.clone();
    for (idx, x) in step_inputs.iter().enumerate() {
        for c in 0..width {
            let mut acc = taps_vals[c * taps + (taps - 1)] * x[c];
            for (lag, hist_row) in cpu_hist.iter().enumerate() {
                acc += taps_vals[c * taps + (taps - 2 - lag)] * hist_row[c];
            }
            let y = (acc + x[c]) * norm;
            last_out[c] = y;
            if idx == 2 {
                cpu_state[c] += y;
            }
        }
        for lag in (1..(taps - 1)).rev() {
            cpu_hist[lag] = cpu_hist[lag - 1].clone();
        }
        cpu_hist[0] = x.clone();
    }

    assert_eq!(read_f32(&health_buf, 1)[0].to_bits(), 0);
    let got_out = read_f32(&out_buf, width);
    let got_state = read_f32(&state_buf, width);
    let got_hist = read_f32(&hist_buf, (taps - 1) * width);
    for c in 0..width {
        assert!(
            (got_out[c] - last_out[c]).abs() <= 1e-5,
            "out[{c}]: got={} want={}",
            got_out[c],
            last_out[c]
        );
        assert!(
            (got_state[c] - cpu_state[c]).abs() <= 1e-5,
            "state[{c}]: got={} want={}",
            got_state[c],
            cpu_state[c]
        );
    }
    for (lag, want_row) in cpu_hist.iter().enumerate() {
        assert_eq!(&got_hist[lag * width..(lag + 1) * width], &want_row[..]);
    }
}

struct RoutedMetalModel {
    ctx: MetalContext,
    frame: MetalFrame,
    weights: MetalWeights,
    core: Core<MetalBuffer>,
    state: State<MetalBuffer>,
    moe_scratch: moe::Scratch<MetalBuffer>,
    shared_gate_up: MetalBuffer,
    shared_act: MetalBuffer,
    shared_act_q8: MetalBuffer,
    mixer_delta: MetalBuffer,
    layers: Vec<Layer>,
    dims: moe::Dims,
    shared_inner: usize,
    eps: f32,
}

impl Model<Metal> for RoutedMetalModel {
    fn family(&self) -> &'static str {
        "metal-routed-test"
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_, Metal> {
        StepIo {
            family: self.family(),
            ctx: &self.ctx,
            stream: &self.frame,
            weights: &self.weights,
            derived: None,
            product_q8: &self.core.product_q8,
            fixup: &self.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core<MetalBuffer> {
        &self.core
    }

    fn state(&self) -> &State<MetalBuffer> {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.dims.hidden
    }

    fn eps(&self) -> f32 {
        self.eps
    }

    fn relative(&self, _visit: usize, _slot: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        let len = n * self.dims.hidden;
        self.frame
            .borrow_mut()
            .row_add(crate::kernels::metal::RowAddCall {
                out: self.core.mix_out.range(0, len * 4)?,
                x: self.core.normed.range(0, len * 4)?,
                y: self.mixer_delta.range(0, len * 4)?,
                n: len,
                flag: None,
                fused: false,
            })
    }

    fn routed(
        &self,
        n: usize,
    ) -> Result<
        (
            (moe::Dims, Join),
            &moe::Scratch<MetalBuffer>,
            ffn::Scratch<'_, Metal>,
        ),
        EngError,
    > {
        let gu = self
            .shared_gate_up
            .range(0, n * 2 * self.shared_inner * 4)?;
        let shared = ffn::Scratch {
            gate: Out {
                dst: gu,
                ld: 2 * self.shared_inner,
                col_off: 0,
            },
            up: Out {
                dst: gu,
                ld: 2 * self.shared_inner,
                col_off: self.shared_inner,
            },
            act: Rows::both(&self.shared_act_q8, &self.shared_act),
        };
        Ok(((self.dims, Join::Swiglu), &self.moe_scratch, shared))
    }
}

fn cpu_swiglu_ffn(
    x: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    inner: usize,
    hidden: usize,
) -> Vec<f32> {
    let g = cpu_matvec(gate_w, inner, hidden, x);
    let u = cpu_matvec(up_w, inner, hidden, x);
    let act: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
        .collect();
    cpu_matvec(down_w, hidden, inner, &act)
}

#[test]
fn metal_walk_routed_moe_softmax_and_sigmoid_match_cpu_reference() {
    let hidden = 32usize;
    let inner = 24usize;
    let shared_inner = 16usize;
    let experts = 6usize;
    let used = 2usize;
    let eps = 1e-5f32;

    for gated_shared in [true, false] {
        let dims = moe::Dims {
            hidden,
            inner,
            experts,
            used,
            gated_shared,
        };
        // Verify scratch accounting runs cleanly on Count.
        let count = Count::default();
        moe::Scratch::new(&count, dims, 4).expect("count moe scratch");
        assert!(count.total() > 0);

        for &n in &[1usize, 4usize] {
            let ctx = MetalContext::new().expect("Metal context");
            let mut weights = MetalWeights::default();

            let norm_m: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 5) as f32 * 0.05).collect();
            let norm_f: Vec<f32> = (0..hidden).map(|i| 1.1 - (i % 4) as f32 * 0.04).collect();
            weights.insert_raw("norm.m", ctx.upload(&f32_bytes(&norm_m)).unwrap());
            weights.insert_raw("norm.f", ctx.upload(&f32_bytes(&norm_f)).unwrap());

            // Router matrix [experts, hidden] with well-separated expert scores per token.
            let router_w: Vec<f32> = (0..experts * hidden)
                .map(|i| (((i * 29 + 7) % 31) as f32 - 15.0) * 0.05)
                .collect();
            weights.insert_raw("moe.router", ctx.upload(&f32_bytes(&router_w)).unwrap());

            let side_vals: Vec<f32> = if gated_shared {
                (0..hidden)
                    .map(|i| (((i * 13 + 3) % 19) as f32 - 9.0) * 0.04)
                    .collect()
            } else {
                (0..experts).map(|e| (e as f32 - 2.5) * 0.15).collect()
            };
            let side_name = if gated_shared {
                "moe.shared_gate"
            } else {
                "moe.bias"
            };
            weights.insert_raw(side_name, ctx.upload(&f32_bytes(&side_vals)).unwrap());

            let (gate_w, gate_bytes) = bf16_matrix(experts * inner, hidden, 101);
            let (up_w, up_bytes) = bf16_matrix(experts * inner, hidden, 202);
            let (down_w, down_bytes) = bf16_matrix(experts * hidden, inner, 303);
            weights.insert_dense(
                "moe.gate",
                experts * inner,
                hidden,
                DenseDtype::Bf16,
                ctx.upload(&gate_bytes).unwrap(),
            );
            weights.insert_dense(
                "moe.up",
                experts * inner,
                hidden,
                DenseDtype::Bf16,
                ctx.upload(&up_bytes).unwrap(),
            );
            weights.insert_dense(
                "moe.down",
                experts * hidden,
                inner,
                DenseDtype::Bf16,
                ctx.upload(&down_bytes).unwrap(),
            );

            let (sg_w, sg_bytes) = bf16_matrix(shared_inner, hidden, 404);
            let (su_w, su_bytes) = bf16_matrix(shared_inner, hidden, 505);
            let (sd_w, sd_bytes) = bf16_matrix(hidden, shared_inner, 606);
            weights.insert_dense(
                "moe.s_gate",
                shared_inner,
                hidden,
                DenseDtype::Bf16,
                ctx.upload(&sg_bytes).unwrap(),
            );
            weights.insert_dense(
                "moe.s_up",
                shared_inner,
                hidden,
                DenseDtype::Bf16,
                ctx.upload(&su_bytes).unwrap(),
            );
            weights.insert_dense(
                "moe.s_down",
                hidden,
                shared_inner,
                DenseDtype::Bf16,
                ctx.upload(&sd_bytes).unwrap(),
            );

            let layer = Layer {
                norms: [Some("norm.m".into()), Some("norm.f".into())],
                site: Site::Plain,
                mixer: Mixer::relative(0),
                forward: Forward::Routed(moe::Names {
                    router: "moe.router".into(),
                    rule: if gated_shared {
                        moe::Router::Softmax {
                            shared_gate: side_name.into(),
                        }
                    } else {
                        moe::Router::Sigmoid {
                            bias: Some(side_name.into()),
                            rule: moe::SigmoidRule::Device,
                        }
                    },
                    stacks: ["moe.gate".into(), "moe.up".into(), "moe.down".into()],
                    shared: ["moe.s_gate".into(), "moe.s_up".into(), "moe.s_down".into()],
                }),
            };

            let on_metal = OnMetal(&ctx);
            let core = Core::new(
                &on_metal,
                Widths {
                    rows: n,
                    hidden,
                    streams: 1,
                    proj: hidden,
                    conv: hidden,
                    read: hidden,
                    product: 0,
                    vocab: 16,
                    fixup: 4,
                },
            )
            .expect("core");
            let state = State::from_layout(&on_metal, &StepStateLayout::empty(8).expect("layout"))
                .expect("state");
            let moe_scratch = moe::Scratch::new(&on_metal, dims, n).expect("moe scratch");
            let shared_gate_up = ctx.allocate(n * 2 * shared_inner * 4).unwrap();
            let shared_act = ctx.allocate(n * shared_inner * 4).unwrap();
            let shared_act_q8 = ctx.allocate(super::rows::q8(shared_inner, n)).unwrap();

            let x0: Vec<f32> = (0..n * hidden)
                .map(|i| (((i * 23 + 11) % 29) as f32 - 14.0) * 0.08)
                .collect();
            let mix_delta: Vec<f32> = (0..n * hidden)
                .map(|i| (((i * 17 + 5) % 19) as f32 - 9.0) * 0.03)
                .collect();
            core.resid[0].write(0, &f32_bytes(&x0)).unwrap();
            let mixer_delta = ctx.upload(&f32_bytes(&mix_delta)).unwrap();

            let frame = MetalFrame::new(ctx.frame());
            let model = RoutedMetalModel {
                frame,
                ctx,
                weights,
                core,
                state,
                moe_scratch,
                shared_gate_up,
                shared_act,
                shared_act_q8,
                mixer_delta,
                layers: vec![layer],
                dims,
                shared_inner,
                eps,
            };
            model.layers[0]
                .check(&model.io(false).map())
                .expect("Layer::check Forward::Routed");

            walk::visits(&mut Walk(&model), n, 0, |_, _| Ok(())).expect("walk Forward::Routed");
            model.frame.drain().expect("drain routed frame");

            let status = read_f32(&model.moe_scratch.status, 1)[0].to_bits();
            assert_eq!(status, 0, "router status word must stay zero");

            let cur_plane = model.core.cur.get();
            let got = read_f32(&model.core.resid[cur_plane], n * hidden);

            // Independent CPU reference.
            for t in 0..n {
                let row0 = &x0[t * hidden..(t + 1) * hidden];
                let nm = cpu_rms_norm(row0, &norm_m, eps);
                let mix_out: Vec<f32> = nm
                    .iter()
                    .zip(&mix_delta[t * hidden..(t + 1) * hidden])
                    .map(|(a, b)| a + b)
                    .collect();
                let resid1: Vec<f32> = row0.iter().zip(&mix_out).map(|(a, b)| a + b).collect();
                let nf = cpu_rms_norm(&resid1, &norm_f, eps);

                let logits = cpu_matvec(&router_w, experts, hidden, &nf);
                let (picks, pweights, shared_scale): (Vec<usize>, Vec<f32>, f32) = if gated_shared {
                    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
                    let sum_e: f32 = exps.iter().sum();
                    let probs: Vec<f32> = exps.iter().map(|&v| v / sum_e).collect();
                    let mut order: Vec<usize> = (0..experts).collect();
                    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
                    let top = &order[..used];
                    let top_sum: f32 = top.iter().map(|&e| probs[e]).sum();
                    let w: Vec<f32> = top.iter().map(|&e| probs[e] / top_sum).collect();
                    let sg_logit: f32 = side_vals.iter().zip(&nf).map(|(a, b)| a * b).sum();
                    let sg = 1.0 / (1.0 + (-sg_logit).exp());
                    (top.to_vec(), w, sg)
                } else {
                    let sigs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                    let scores: Vec<f32> =
                        sigs.iter().zip(&side_vals).map(|(s, b)| s + b).collect();
                    let mut order: Vec<usize> = (0..experts).collect();
                    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
                    let top = &order[..used];
                    let top_sum: f32 = top.iter().map(|&e| sigs[e]).sum();
                    let w: Vec<f32> = top.iter().map(|&e| sigs[e] / top_sum).collect();
                    (top.to_vec(), w, 1.0)
                };

                let shared_out = cpu_swiglu_ffn(&nf, &sg_w, &su_w, &sd_w, shared_inner, hidden);
                let mut fwd = vec![0.0f32; hidden];
                for c in 0..hidden {
                    fwd[c] = shared_scale * shared_out[c];
                }
                for (&e, &pw) in picks.iter().zip(&pweights) {
                    let g_slice = &gate_w[e * inner * hidden..(e + 1) * inner * hidden];
                    let u_slice = &up_w[e * inner * hidden..(e + 1) * inner * hidden];
                    let d_slice = &down_w[e * hidden * inner..(e + 1) * hidden * inner];
                    let e_out = cpu_swiglu_ffn(&nf, g_slice, u_slice, d_slice, inner, hidden);
                    for c in 0..hidden {
                        fwd[c] += pw * e_out[c];
                    }
                }

                for c in 0..hidden {
                    let want = resid1[c] + fwd[c];
                    let actual = got[t * hidden + c];
                    let diff = (actual - want).abs();
                    assert!(
                        diff <= 1e-4 * want.abs().max(1.0),
                        "gated_shared={gated_shared} n={n} t={t} c={c}: got={actual} want={want} diff={diff}"
                    );
                }
            }
        }
    }
}

#[test]
fn metal_step_relative_prep_and_attend_row_matches_cpu_reference() {
    let ctx = MetalContext::new().expect("Metal context");
    let queries = 2usize;
    let kv = 1usize;
    let dims = 8usize;
    let extent = 4usize;
    let capacity = 8usize;
    let out_rows = 32usize;
    let q_ch = queries * RELATIVE_HEAD_DIM;
    let kv_ch = kv * RELATIVE_HEAD_DIM;
    let taps = RELATIVE_PREP_TAPS;
    let hist_rows = taps - 1;
    let qk_limit = 4.0f32;
    let rel_limit = 2.0f32;
    let eps = 1e-5f32;
    let log = RelativeLogScale {
        floor: 2,
        alpha: 0.15,
    };

    let q_scale: Vec<f32> = (0..q_ch).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let rel_scale: Vec<f32> = (0..queries * dims)
        .map(|i| 0.9 + (i % 5) as f32 * 0.04)
        .collect();
    let key_taps: Vec<f32> = (0..kv_ch * taps)
        .map(|i| (((i * 11 + 3) % 13) as f32 - 6.0) * 0.04)
        .collect();
    let val_taps: Vec<f32> = (0..kv_ch * taps)
        .map(|i| (((i * 17 + 5) % 15) as f32 - 7.0) * 0.04)
        .collect();
    let table: Vec<f32> = (0..dims * extent)
        .map(|i| (((i * 23 + 1) % 19) as f32 - 9.0) * 0.05)
        .collect();
    let (out_w, out_w_bytes) = bf16_matrix(out_rows, q_ch, 707);
    let out_taps: Vec<f32> = (0..out_rows * taps)
        .map(|i| (((i * 13 + 7) % 17) as f32 - 8.0) * 0.05)
        .collect();

    let q_scale_buf = ctx.upload(&f32_bytes(&q_scale)).unwrap();
    let rel_scale_buf = ctx.upload(&f32_bytes(&rel_scale)).unwrap();
    let key_taps_buf = ctx.upload(&f32_bytes(&key_taps)).unwrap();
    let val_taps_buf = ctx.upload(&f32_bytes(&val_taps)).unwrap();
    let table_buf = ctx.upload(&f32_bytes(&table)).unwrap();
    let out_w_buf = ctx.upload(&out_w_bytes).unwrap();
    let out_taps_buf = ctx.upload(&f32_bytes(&out_taps)).unwrap();

    for kv_format in [RelativeKvFormat::F32, RelativeKvFormat::F16] {
        let key_hist_buf = ctx
            .upload(&f32_bytes(&vec![0.0f32; hist_rows * kv_ch]))
            .unwrap();
        let val_hist_buf = ctx
            .upload(&f32_bytes(&vec![0.0f32; hist_rows * kv_ch]))
            .unwrap();
        let out_hist_buf = ctx
            .upload(&f32_bytes(&vec![0.0f32; hist_rows * out_rows]))
            .unwrap();
        let k_cache_buf = ctx
            .upload(&vec![0u8; capacity * kv * kv_format.head_bytes()])
            .unwrap();
        let v_cache_buf = ctx
            .upload(&vec![0u8; capacity * kv * kv_format.head_bytes()])
            .unwrap();

        let k_out_buf = ctx.allocate(kv_ch * 4).unwrap();
        let v_out_buf = ctx.allocate(kv_ch * 4).unwrap();
        let attended_buf = ctx.allocate(q_ch * 4).unwrap();
        let projected_buf = ctx.allocate(out_rows * 4).unwrap();
        let out_buf = ctx.allocate(out_rows * 4).unwrap();
        let prep_status_buf = ctx
            .upload(&f32_bytes(&vec![0.0f32; 1 + 2 * (queries + kv)]))
            .unwrap();
        let attn_status_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
        let conv_health_buf = ctx.upload(&0u32.to_le_bytes()).unwrap();

        let mut cpu_k_hist = vec![vec![0.0f32; kv_ch]; hist_rows];
        let mut cpu_v_hist = vec![vec![0.0f32; kv_ch]; hist_rows];
        let mut cpu_o_hist = vec![vec![0.0f32; out_rows]; hist_rows];
        let mut cpu_k_ring: Vec<Vec<f32>> = vec![vec![0.0f32; kv_ch]; capacity];
        let mut cpu_v_ring: Vec<Vec<f32>> = vec![vec![0.0f32; kv_ch]; capacity];
        let conv_norm = (taps as f32 + 1.0).sqrt().recip();

        for pos in 0usize..3usize {
            let q_in: Vec<f32> = (0..q_ch)
                .map(|i| (((pos * 41 + i * 13 + 3) % 29) as f32 - 14.0) * 0.06)
                .collect();
            let rel_in: Vec<f32> = (0..queries * dims)
                .map(|i| (((pos * 19 + i * 7 + 5) % 23) as f32 - 11.0) * 0.08)
                .collect();
            let raw_k: Vec<f32> = (0..kv_ch)
                .map(|i| (((pos * 31 + i * 11 + 2) % 25) as f32 - 12.0) * 0.07)
                .collect();
            let raw_v: Vec<f32> = (0..kv_ch)
                .map(|i| (((pos * 29 + i * 17 + 9) % 27) as f32 - 13.0) * 0.07)
                .collect();
            let sinks: Vec<f32> = (0..queries)
                .map(|h| -0.25 + (pos + h) as f32 * 0.15)
                .collect();
            let gates: Vec<f32> = (0..q_ch)
                .map(|i| (((pos * 17 + i * 5) % 21) as f32 - 10.0) * 0.08)
                .collect();

            let q_buf = ctx.upload(&f32_bytes(&q_in)).unwrap();
            let rel_buf = ctx.upload(&f32_bytes(&rel_in)).unwrap();
            let raw_k_buf = ctx.upload(&f32_bytes(&raw_k)).unwrap();
            let raw_v_buf = ctx.upload(&f32_bytes(&raw_v)).unwrap();
            let sinks_buf = ctx.upload(&f32_bytes(&sinks)).unwrap();
            let gates_buf = ctx.upload(&f32_bytes(&gates)).unwrap();
            let pos_buf = ctx.upload(&(pos as i32).to_le_bytes()).unwrap();

            let frame = MetalFrame::new(ctx.frame());
            let scored = relative::Scored::from_order([
                q_buf.range(0, q_ch * 4).unwrap(),
                k_out_buf.range(0, kv_ch * 4).unwrap(),
                v_out_buf.range(0, kv_ch * 4).unwrap(),
                rel_buf.range(0, queries * dims * 4).unwrap(),
                sinks_buf.range(0, queries * 4).unwrap(),
                gates_buf.range(0, q_ch * 4).unwrap(),
            ]);
            relative::prep_row(
                &ctx,
                &frame,
                relative::PrepRow {
                    shape: RelativePrepShape { queries, kv, dims },
                    math: RelativePrepMath {
                        qk_limit,
                        rel_limit,
                        eps,
                        log: Some(log),
                    },
                    rows: scored,
                    raw_k: raw_k_buf.range(0, kv_ch * 4).unwrap(),
                    raw_v: raw_v_buf.range(0, kv_ch * 4).unwrap(),
                    weights: relative::PrepWeights {
                        query_scale: q_scale_buf.range(0, q_ch * 4).unwrap(),
                        relative_scale: rel_scale_buf.range(0, queries * dims * 4).unwrap(),
                        key_taps: key_taps_buf.range(0, kv_ch * taps * 4).unwrap(),
                        value_taps: val_taps_buf.range(0, kv_ch * taps * 4).unwrap(),
                    },
                    key_history: key_hist_buf.range(0, hist_rows * kv_ch * 4).unwrap(),
                    value_history: val_hist_buf.range(0, hist_rows * kv_ch * 4).unwrap(),
                    status: prep_status_buf
                        .range(0, (1 + 2 * (queries + kv)) * 4)
                        .unwrap(),
                    pos: pos as i32,
                },
            )
            .expect("relative::prep_row on Metal");

            relative::attend_row(
                &ctx,
                &frame,
                relative::AttendRow {
                    rows: scored,
                    rings: relative::Rings {
                        shape: RelativeAttentionShape {
                            query_heads: queries,
                            kv_heads: kv,
                            relative_dims: dims,
                            relative_extent: extent,
                            capacity,
                            format: kv_format,
                        },
                        kv_format,
                        hadamard_sign_seed: None,
                        table: table_buf.range(0, dims * extent * 4).unwrap(),
                        k: k_cache_buf.range(0, k_cache_buf.bytes()).unwrap(),
                        v: v_cache_buf.range(0, v_cache_buf.bytes()).unwrap(),
                        split: None,
                    },
                    output: relative::Output {
                        weight: out_w_buf.range(0, out_w_buf.bytes()).unwrap(),
                        dtype: DenseDtype::Bf16,
                        rows: out_rows,
                        conv_taps: out_taps_buf.range(0, out_rows * taps * 4).unwrap(),
                        conv_history: out_hist_buf.range(0, hist_rows * out_rows * 4).unwrap(),
                    },
                    pos: pos_buf.range(0, 4).unwrap(),
                    status: attn_status_buf.range(0, 4).unwrap(),
                    conv_health: conv_health_buf.range(0, 4).unwrap(),
                    attended: attended_buf.range(0, q_ch * 4).unwrap(),
                    projected: projected_buf.range(0, out_rows * 4).unwrap(),
                    out: out_buf.range(0, out_rows * 4).unwrap(),
                },
            )
            .expect("relative::attend_row on Metal");
            frame.drain().expect("drain relative step frame");

            // Verify all status/health words stayed clean.
            assert!(
                read_f32(&prep_status_buf, 1 + 2 * (queries + kv))
                    .iter()
                    .all(|v| v.to_bits() == 0),
                "prep_status must stay zero"
            );
            assert_eq!(read_f32(&attn_status_buf, 1)[0].to_bits(), 0);
            assert_eq!(read_f32(&conv_health_buf, 1)[0].to_bits(), 0);

            // Independent CPU reference for this token.
            let pos_scale = if pos >= log.floor as usize {
                1.0f32 + log.alpha * (((pos + 1) as f64) / (log.floor as f64)).ln() as f32
            } else {
                1.0f32
            };
            let mut q_prepped = vec![0.0f32; q_ch];
            let mut rel_prepped = vec![0.0f32; queries * dims];
            for h in 0..queries {
                let mut sq = 0.0f32;
                for d in 0..RELATIVE_HEAD_DIM {
                    let v = q_in[h * RELATIVE_HEAD_DIM + d] * q_scale[h * RELATIVE_HEAD_DIM + d];
                    q_prepped[h * RELATIVE_HEAD_DIM + d] = v;
                    sq += v * v;
                }
                let s = (qk_limit / (sq.sqrt() + 1e-6)).min(1.0);
                for d in 0..RELATIVE_HEAD_DIM {
                    q_prepped[h * RELATIVE_HEAD_DIM + d] *= s * pos_scale;
                }
                let mut rsq = 0.0f32;
                for d in 0..dims {
                    let v = rel_in[h * dims + d] * rel_scale[h * dims + d];
                    rel_prepped[h * dims + d] = v;
                    rsq += v * v;
                }
                let rs = (rel_limit / (rsq.sqrt() + 1e-6)).min(1.0);
                for d in 0..dims {
                    rel_prepped[h * dims + d] *= rs * pos_scale;
                }
            }
            let mut k_conv = vec![0.0f32; kv_ch];
            let mut v_conv = vec![0.0f32; kv_ch];
            for c in 0..kv_ch {
                let mut kc = key_taps[c * taps + (taps - 1)] * raw_k[c];
                let mut vc = val_taps[c * taps + (taps - 1)] * raw_v[c];
                for lag in 0..hist_rows {
                    kc += key_taps[c * taps + (taps - 2 - lag)] * cpu_k_hist[lag][c];
                    vc += val_taps[c * taps + (taps - 2 - lag)] * cpu_v_hist[lag][c];
                }
                k_conv[c] = (kc + raw_k[c]) * conv_norm;
                v_conv[c] = (vc + raw_v[c]) * conv_norm;
            }
            for lag in (1..hist_rows).rev() {
                cpu_k_hist[lag] = cpu_k_hist[lag - 1].clone();
                cpu_v_hist[lag] = cpu_v_hist[lag - 1].clone();
            }
            cpu_k_hist[0] = raw_k.clone();
            cpu_v_hist[0] = raw_v.clone();

            let mut k_prepped = k_conv;
            let mut v_prepped = v_conv;
            for h in 0..kv {
                let ksq: f32 = k_prepped[h * RELATIVE_HEAD_DIM..(h + 1) * RELATIVE_HEAD_DIM]
                    .iter()
                    .map(|v| v * v)
                    .sum();
                let ks = (qk_limit / (ksq.sqrt() + 1e-6)).min(1.0);
                for d in 0..RELATIVE_HEAD_DIM {
                    k_prepped[h * RELATIVE_HEAD_DIM + d] *= ks;
                }
                let vsq: f32 = v_prepped[h * RELATIVE_HEAD_DIM..(h + 1) * RELATIVE_HEAD_DIM]
                    .iter()
                    .map(|v| v * v)
                    .sum();
                let vs = (vsq / RELATIVE_HEAD_DIM as f32 + eps).sqrt().recip();
                for d in 0..RELATIVE_HEAD_DIM {
                    v_prepped[h * RELATIVE_HEAD_DIM + d] *= vs;
                }
            }
            cpu_k_ring[pos % capacity] = k_prepped;
            cpu_v_ring[pos % capacity] = v_prepped;

            let inv_sqrt_d = (RELATIVE_HEAD_DIM as f32).sqrt().recip();
            let mut cpu_attended = vec![0.0f32; q_ch];
            for h in 0..queries {
                let kh = h / (queries / kv);
                let mut scores = Vec::with_capacity(pos + 2);
                for t in 0..=pos {
                    let mut dot = 0.0f32;
                    for d in 0..RELATIVE_HEAD_DIM {
                        dot += q_prepped[h * RELATIVE_HEAD_DIM + d]
                            * cpu_k_ring[t % capacity][kh * RELATIVE_HEAD_DIM + d];
                    }
                    let dist = pos - t;
                    let mut bias = 0.0f32;
                    if dist < extent {
                        for d in 0..dims {
                            bias += rel_prepped[h * dims + d] * table[d * extent + dist];
                        }
                    }
                    scores.push(dot * inv_sqrt_d + bias);
                }
                scores.push(sinks[h]);
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for d in 0..RELATIVE_HEAD_DIM {
                    let mut acc = 0.0f32;
                    for t in 0..=pos {
                        acc += (exps[t] / sum_e)
                            * cpu_v_ring[t % capacity][kh * RELATIVE_HEAD_DIM + d];
                    }
                    let g = 1.0 / (1.0 + (-gates[h * RELATIVE_HEAD_DIM + d]).exp());
                    cpu_attended[h * RELATIVE_HEAD_DIM + d] = acc * g;
                }
            }
            let cpu_proj = cpu_matvec(&out_w, out_rows, q_ch, &cpu_attended);
            let mut cpu_out = vec![0.0f32; out_rows];
            for c in 0..out_rows {
                let mut acc = out_taps[c * taps + (taps - 1)] * cpu_proj[c];
                for lag in 0..hist_rows {
                    acc += out_taps[c * taps + (taps - 2 - lag)] * cpu_o_hist[lag][c];
                }
                cpu_out[c] = (acc + cpu_proj[c]) * conv_norm;
            }
            for lag in (1..hist_rows).rev() {
                cpu_o_hist[lag] = cpu_o_hist[lag - 1].clone();
            }
            cpu_o_hist[0] = cpu_proj;

            let got_out = read_f32(&out_buf, out_rows);
            let tol = match kv_format {
                RelativeKvFormat::F32 => 1e-4,
                RelativeKvFormat::F16 => 2e-3,
                RelativeKvFormat::Int8 => 2e-2,
            };
            for c in 0..out_rows {
                let diff = (got_out[c] - cpu_out[c]).abs();
                assert!(
                    diff <= tol * cpu_out[c].abs().max(1.0),
                    "format={kv_format:?} pos={pos} c={c}: got={} want={} diff={diff}",
                    got_out[c],
                    cpu_out[c]
                );
            }
        }
    }
}

fn make_quant_matrix(
    quant: MetalQuantType,
    rows: usize,
    cols: usize,
    seed: u64,
) -> (Vec<f32>, Vec<u8>) {
    let row_bytes = quant.row_bytes(cols).expect("valid quant cols");
    let mut state = seed;
    let mut next_byte = || -> u8 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 24) as u8
    };
    let mut bytes = vec![0u8; rows * row_bytes];
    let n_blocks = cols / quant.block_size();
    let blk_bytes = quant.block_bytes();
    for r in 0..rows {
        for b in 0..n_blocks {
            let off = r * row_bytes + b * blk_bytes;
            let blk = &mut bytes[off..off + blk_bytes];
            for byte in blk.iter_mut() {
                *byte = next_byte();
            }
            let d = f16::from_f32((((r * 13 + b * 7 + seed as usize) % 19) as f32 - 9.0) * 0.004);
            let dmin =
                f16::from_f32((((r * 11 + b * 5 + seed as usize) % 13) as f32 + 1.0) * 0.002);
            match quant {
                MetalQuantType::Q80 | MetalQuantType::Q40 | MetalQuantType::Q50 => {
                    blk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                }
                MetalQuantType::Q4K | MetalQuantType::Q5K => {
                    blk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
                    blk[2..4].copy_from_slice(&dmin.to_bits().to_le_bytes());
                }
                MetalQuantType::Q6K => {
                    blk[208..210].copy_from_slice(&d.to_bits().to_le_bytes());
                }
                MetalQuantType::Mxfp4 => {
                    blk[0] = (120 + ((r * 13 + b * 7 + seed as usize) % 11)) as u8;
                }
            }
        }
    }
    let decoded = dequantize(quant.gguf(), &bytes).expect("dequantize test weights");
    assert_eq!(decoded.len(), rows * cols);
    (decoded, bytes)
}

struct HybridMetalModel {
    ctx: MetalContext,
    frame: MetalFrame,
    weights: MetalWeights,
    core: Core<MetalBuffer>,
    state: State<MetalBuffer>,
    moe_scratch: moe::Scratch<MetalBuffer>,
    shared_gate_up: MetalBuffer,
    shared_act: MetalBuffer,
    shared_act_q8: MetalBuffer,
    attn_query: MetalBuffer,
    attn_part: MetalBuffer,
    inv_freq: MetalBuffer,
    pos_buf: MetalBuffer,
    kv_len_buf: MetalBuffer,
    attn_status: MetalBuffer,
    layers: Vec<Layer>,
    delta_dims: delta::Dims,
    attn_dims: attend::Dims,
    moe_dims: moe::Dims,
    shared_inner: usize,
    eps: f32,
    use_chunk_for_multi: bool,
}

impl Model<Metal> for HybridMetalModel {
    fn family(&self) -> &'static str {
        "metal-hybrid-test"
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_, Metal> {
        StepIo {
            family: self.family(),
            ctx: &self.ctx,
            stream: &self.frame,
            weights: &self.weights,
            derived: None,
            product_q8: &self.core.product_q8,
            fixup: &self.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core<MetalBuffer> {
        &self.core
    }

    fn state(&self) -> &State<MetalBuffer> {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.moe_dims.hidden
    }

    fn eps(&self) -> f32 {
        self.eps
    }

    fn delta(&self) -> Result<(delta::Dims, Option<delta::ChannelRows<'_, Metal>>), EngError> {
        Ok((self.delta_dims, None))
    }

    fn attend(
        &self,
        n: usize,
        p0: usize,
    ) -> Result<(attend::Dims, AttendRows<'_, Metal>, At<'_, Metal>), EngError> {
        let rows = AttendRows {
            input: self.core.normed_rows(),
            proj: &self.core.proj,
            query: &self.attn_query,
            attended: Rows::both(&self.core.read_q8, &self.core.read),
            part: &self.attn_part,
            inv_freq: &self.inv_freq,
            indexer: None,
            out: &self.core.mix_out,
            q8: None,
        };
        let at = if self.use_chunk_for_multi && n > 1 {
            At::Chunk { p0, sm_count: 1 }
        } else {
            At::Row {
                pos: self.pos_buf.range(0, 4)?,
                kv_len: self.kv_len_buf.range(0, 4)?,
                status: self.attn_status.range(0, 4)?,
            }
        };
        Ok((self.attn_dims, rows, at))
    }

    fn routed(
        &self,
        n: usize,
    ) -> Result<
        (
            (moe::Dims, Join),
            &moe::Scratch<MetalBuffer>,
            ffn::Scratch<'_, Metal>,
        ),
        EngError,
    > {
        let ld = 2 * self.shared_inner;
        let dst = self.shared_gate_up.range(0, n * ld * 4)?;
        let shared = ffn::Scratch {
            gate: Out {
                dst,
                ld,
                col_off: 0,
            },
            up: Out {
                dst,
                ld,
                col_off: self.shared_inner,
            },
            act: Rows::both(&self.shared_act_q8, &self.shared_act),
        };
        Ok(((self.moe_dims, Join::Swiglu), &self.moe_scratch, shared))
    }
}

#[test]
fn metal_step_hybrid_deltanet_rotary_quantized_moe_decode_and_prefill_match_cpu() {
    let ctx = MetalContext::new().expect("Metal context");
    let hidden = 256usize;
    let vocab = 64usize;
    let eps = 1e-6f32;
    let max_rows = 8usize;
    let max_chunk = 4usize;

    let delta_dims = delta::Dims {
        key_heads: 1,
        key_dim: 128,
        value_heads: 2,
        value_dim: 128,
        conv_kernel: 4,
        conv_dim: (2 + 2) * 128,
    };
    let attn_dims = attend::Dims {
        heads: 4,
        kv_heads: 2,
        head_dim: 64,
        scale: (64.0f32).sqrt().recip(),
        eps,
        rot_dims: 32,
        freq_base: 10_000.0,
        row_splits: 1,
    };
    let moe_dims = moe::Dims {
        hidden,
        inner: 256,
        experts: 4,
        used: 2,
        gated_shared: true,
    };
    let shared_inner = 256usize;

    let mut weights = MetalWeights::default();

    let add_quant = |weights: &mut MetalWeights,
                     name: &str,
                     quant: MetalQuantType,
                     rows: usize,
                     cols: usize,
                     seed: u64|
     -> Vec<f32> {
        let (decoded, bytes) = make_quant_matrix(quant, rows, cols, seed);
        weights.insert_quant(name, rows, cols, quant, ctx.upload(&bytes).unwrap());
        decoded
    };
    let add_raw = |weights: &mut MetalWeights, name: &str, vals: &[f32]| {
        weights.insert_raw(name, ctx.upload(&f32_bytes(vals)).unwrap());
    };

    // Layer 0: DeltaNet + Softmax MoE.
    let norm0_m: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();
    let norm0_f: Vec<f32> = (0..hidden).map(|i| 0.85 + (i % 5) as f32 * 0.04).collect();
    add_raw(&mut weights, "blk.0.attn_norm.weight", &norm0_m);
    add_raw(&mut weights, "blk.0.post_attention_norm.weight", &norm0_f);

    let qkv_gate_w = add_quant(
        &mut weights,
        "blk.0.attn_qkv_gate.weight",
        MetalQuantType::Q4K,
        delta_dims.conv_dim + delta_dims.value_heads * delta_dims.value_dim,
        hidden,
        101,
    );
    let beta_alpha_w = add_quant(
        &mut weights,
        "blk.0.ssm_beta_alpha.weight",
        MetalQuantType::Q80,
        2 * delta_dims.value_heads,
        hidden,
        102,
    );
    let ssm_out_w = add_quant(
        &mut weights,
        "blk.0.ssm_out.weight",
        MetalQuantType::Q6K,
        hidden,
        delta_dims.value_heads * delta_dims.value_dim,
        103,
    );
    let conv_w: Vec<f32> = (0..delta_dims.conv_dim * delta_dims.conv_kernel)
        .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.04)
        .collect();
    let ssm_a = vec![-0.45f32, -0.75f32];
    let ssm_dt_bias = vec![0.15f32, -0.20f32];
    let ssm_norm_w: Vec<f32> = (0..delta_dims.value_dim)
        .map(|i| 0.95 + (i % 9) as f32 * 0.02)
        .collect();
    add_raw(&mut weights, "blk.0.ssm_conv1d.weight", &conv_w);
    add_raw(&mut weights, "blk.0.ssm_a", &ssm_a);
    add_raw(&mut weights, "blk.0.ssm_dt.bias", &ssm_dt_bias);
    add_raw(&mut weights, "blk.0.ssm_norm.weight", &ssm_norm_w);

    // Layer 1: Rotary GQA + Softmax MoE.
    let norm1_m: Vec<f32> = (0..hidden).map(|i| 0.92 + (i % 6) as f32 * 0.03).collect();
    let norm1_f: Vec<f32> = (0..hidden).map(|i| 0.88 + (i % 8) as f32 * 0.02).collect();
    add_raw(&mut weights, "blk.1.attn_norm.weight", &norm1_m);
    add_raw(&mut weights, "blk.1.post_attention_norm.weight", &norm1_f);

    let attn_q_w = add_quant(
        &mut weights,
        "blk.1.attn_q.weight",
        MetalQuantType::Q4K,
        attn_dims.heads * 2 * attn_dims.head_dim,
        hidden,
        201,
    );
    let attn_k_w = add_quant(
        &mut weights,
        "blk.1.attn_k.weight",
        MetalQuantType::Q4K,
        attn_dims.kv_heads * attn_dims.head_dim,
        hidden,
        202,
    );
    let attn_v_w = add_quant(
        &mut weights,
        "blk.1.attn_v.weight",
        MetalQuantType::Q6K,
        attn_dims.kv_heads * attn_dims.head_dim,
        hidden,
        203,
    );
    let attn_o_w = add_quant(
        &mut weights,
        "blk.1.attn_output.weight",
        MetalQuantType::Q6K,
        hidden,
        attn_dims.heads * attn_dims.head_dim,
        204,
    );
    let q_norm_w: Vec<f32> = (0..attn_dims.head_dim)
        .map(|i| 0.9 + (i % 7) as f32 * 0.03)
        .collect();
    let k_norm_w: Vec<f32> = (0..attn_dims.head_dim)
        .map(|i| 0.85 + (i % 5) as f32 * 0.04)
        .collect();
    add_raw(&mut weights, "blk.1.attn_q_norm.weight", &q_norm_w);
    add_raw(&mut weights, "blk.1.attn_k_norm.weight", &k_norm_w);

    // MoE weights for both layers (quantized experts + shared expert).
    struct CpuMoe {
        router_w: Vec<f32>,
        shared_gate_w: Vec<f32>,
        gate_w: Vec<f32>,
        up_w: Vec<f32>,
        down_w: Vec<f32>,
        sg_w: Vec<f32>,
        su_w: Vec<f32>,
        sd_w: Vec<f32>,
    }
    let mut cpu_moes = Vec::new();
    for (idx, stem) in ["blk.0", "blk.1"].into_iter().enumerate() {
        let base = 300 + (idx as u64) * 50;
        let router_w: Vec<f32> = (0..moe_dims.experts * hidden)
            .map(|i| (((i * 19 + idx * 13 + 5) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let shared_gate_w: Vec<f32> = (0..hidden)
            .map(|i| (((i * 17 + idx * 7 + 3) % 19) as f32 - 9.0) * 0.04)
            .collect();
        add_raw(
            &mut weights,
            &format!("{stem}.ffn_gate_inp.weight"),
            &router_w,
        );
        add_raw(
            &mut weights,
            &format!("{stem}.ffn_gate_inp_shexp.weight"),
            &shared_gate_w,
        );

        let gate_w = add_quant(
            &mut weights,
            &format!("{stem}.ffn_gate_exps.weight"),
            MetalQuantType::Q4K,
            moe_dims.experts * moe_dims.inner,
            hidden,
            base + 1,
        );
        let up_w = add_quant(
            &mut weights,
            &format!("{stem}.ffn_up_exps.weight"),
            MetalQuantType::Q4K,
            moe_dims.experts * moe_dims.inner,
            hidden,
            base + 2,
        );
        let down_w = add_quant(
            &mut weights,
            &format!("{stem}.ffn_down_exps.weight"),
            MetalQuantType::Q6K,
            moe_dims.experts * hidden,
            moe_dims.inner,
            base + 3,
        );
        let sg_w = add_quant(
            &mut weights,
            &format!("{stem}.ffn_gate_shexp.weight"),
            MetalQuantType::Q80,
            shared_inner,
            hidden,
            base + 4,
        );
        let su_w = add_quant(
            &mut weights,
            &format!("{stem}.ffn_up_shexp.weight"),
            MetalQuantType::Q80,
            shared_inner,
            hidden,
            base + 5,
        );
        let sd_w = add_quant(
            &mut weights,
            &format!("{stem}.ffn_down_shexp.weight"),
            MetalQuantType::Q80,
            hidden,
            shared_inner,
            base + 6,
        );
        cpu_moes.push(CpuMoe {
            router_w,
            shared_gate_w,
            gate_w,
            up_w,
            down_w,
            sg_w,
            su_w,
            sd_w,
        });
    }

    // Final norm and quantized output head.
    let output_norm_w: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 11) as f32 * 0.02).collect();
    add_raw(&mut weights, "output_norm.weight", &output_norm_w);
    let output_w = add_quant(
        &mut weights,
        "output.weight",
        MetalQuantType::Q6K,
        vocab,
        hidden,
        501,
    );

    let softmax_moe = |stem: &str| moe::Names {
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
    };
    let layers = vec![
        Layer {
            norms: [
                Some("blk.0.attn_norm.weight".into()),
                Some("blk.0.post_attention_norm.weight".into()),
            ],
            site: Site::Plain,
            mixer: Mixer::Delta {
                names: Box::new(DeltaNames::fused("blk.0")),
                slot: 0,
            },
            forward: Forward::Routed(softmax_moe("blk.0")),
        },
        Layer {
            norms: [
                Some("blk.1.attn_norm.weight".into()),
                Some("blk.1.post_attention_norm.weight".into()),
            ],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: Scoring::Rotary {
                    stem: "blk.1".into(),
                    gate: None,
                    norms: true,
                    sinks: None,
                },
                slot: 0,
            },
            forward: Forward::Routed(softmax_moe("blk.1")),
        },
    ];

    let on_metal = OnMetal(&ctx);
    let proj_w = (delta_dims.conv_dim + delta_dims.value_heads * (delta_dims.value_dim + 2)).max(
        attn_dims.heads * 2 * attn_dims.head_dim + 2 * attn_dims.kv_heads * attn_dims.head_dim,
    );
    let read_w =
        (delta_dims.value_heads * delta_dims.value_dim).max(attn_dims.heads * attn_dims.head_dim);
    let core = Core::new(
        &on_metal,
        Widths {
            rows: max_chunk,
            hidden,
            streams: 1,
            proj: proj_w,
            conv: delta_dims.conv_dim,
            read: read_w,
            product: 0,
            vocab,
            fixup: 4,
        },
    )
    .expect("hybrid Core");
    let state_layout = StepStateLayout::builder(max_rows)
        .recurrent_with_kind(
            RecurrentKind::DeltaNet,
            1,
            delta_dims.conv_dim * (delta_dims.conv_kernel - 1),
            delta_dims.value_heads * delta_dims.key_dim * delta_dims.value_dim,
        )
        .attention_uniform(
            1,
            KvFormat::F16,
            KvRowShape {
                heads_kv: attn_dims.kv_heads as u64,
                head_dim: attn_dims.head_dim as u64,
            },
            None,
        )
        .finalize()
        .expect("hybrid layout");
    let state = State::from_layout(&on_metal, &state_layout).expect("hybrid State");
    let moe_scratch = moe::Scratch::new(&on_metal, moe_dims, max_chunk).expect("moe scratch");
    let shared_gate_up = ctx.allocate(max_chunk * 2 * shared_inner * 4).unwrap();
    let shared_act = ctx.allocate(max_chunk * shared_inner * 4).unwrap();
    let shared_act_q8 = ctx
        .allocate(super::rows::q8(shared_inner, max_chunk))
        .unwrap();
    let attn_query = ctx
        .allocate(max_chunk * attn_dims.heads * attn_dims.head_dim * 4)
        .unwrap();
    let attn_part = ctx
        .allocate(attn_dims.row_part_bytes(max_chunk).unwrap())
        .unwrap();
    let inv_freq_vals: Vec<f32> = (0..attn_dims.rot_dims / 2)
        .map(|i| {
            attn_dims
                .freq_base
                .powf(-(2.0 * i as f32) / attn_dims.rot_dims as f32)
        })
        .collect();
    let inv_freq = ctx.upload(&f32_bytes(&inv_freq_vals)).unwrap();
    let pos_buf = ctx.upload(&0i32.to_le_bytes()).unwrap();
    let kv_len_buf = ctx.upload(&1i32.to_le_bytes()).unwrap();
    let attn_status = ctx.upload(&0i32.to_le_bytes()).unwrap();

    let mut model = HybridMetalModel {
        frame: MetalFrame::new(ctx.frame()),
        ctx,
        weights,
        core,
        state,
        moe_scratch,
        shared_gate_up,
        shared_act,
        shared_act_q8,
        attn_query,
        attn_part,
        inv_freq,
        pos_buf,
        kv_len_buf,
        attn_status,
        layers,
        delta_dims,
        attn_dims,
        moe_dims,
        shared_inner,
        eps,
        use_chunk_for_multi: true,
    };

    for layer in &model.layers {
        layer
            .check_with(&model.io(false).map(), Some(delta_dims), Some(attn_dims))
            .expect("Layer::check_with hybrid");
    }

    // 4 distinct input token embeddings.
    let tokens: Vec<Vec<f32>> = (0..4)
        .map(|t| {
            (0..hidden)
                .map(|i| (((t * 37 + i * 13 + 7) % 29) as f32 - 14.0) * 0.08)
                .collect()
        })
        .collect();

    let run_head = |m: &HybridMetalModel, row_idx: usize| -> Vec<f32> {
        let io = m.io(false);
        let cur = m.core.cur.get();
        let x = m.core.resid[cur]
            .range(row_idx * hidden * 4, hidden * 4)
            .unwrap();
        let head = Head {
            norm: Some(io.raw("output_norm.weight").unwrap()),
            eps,
            weight: HeadWeight::Native(io.native("output.weight").unwrap()),
            softcap: None,
            normed: m.core.normed_rows(),
            logits: &m.core.logits,
        };
        head.logits(&io, x).expect("head.logits");
        m.frame.drain().expect("drain frame");
        read_f32(&m.core.logits, vocab)
    };

    // Path A: 4 sequential single-token decode steps (At::Row).
    let mut seq_logits = Vec::with_capacity(4);
    for (p0, tok) in tokens.iter().enumerate() {
        model.pos_buf.write(0, &(p0 as i32).to_le_bytes()).unwrap();
        model
            .kv_len_buf
            .write(0, &((p0 + 1) as i32).to_le_bytes())
            .unwrap();
        model.core.resid[0].write(0, &f32_bytes(tok)).unwrap();
        walk::visits(&mut Walk(&model), 1, p0, |_, _| Ok(())).expect("decode step");
        let logits = run_head(&model, 0);
        assert_eq!(read_f32(&model.attn_status, 1)[0].to_bits(), 0);
        assert_eq!(read_f32(&model.moe_scratch.status, 1)[0].to_bits(), 0);
        seq_logits.push(logits);
    }

    // Path B: Reset state, run 3-token chunk prefill (At::Chunk), then 1-token decode at p0=3.
    model.state.reset(&model.frame).expect("reset state");
    model.frame.drain().expect("drain reset");
    let prefill_flat: Vec<f32> = tokens[0..3].iter().flatten().copied().collect();
    model.core.resid[0]
        .write(0, &f32_bytes(&prefill_flat))
        .unwrap();
    walk::visits(&mut Walk(&model), 3, 0, |_, _| Ok(())).expect("chunk prefill");
    let prefill_tok2_logits = run_head(&model, 2);

    model.pos_buf.write(0, &3i32.to_le_bytes()).unwrap();
    model.kv_len_buf.write(0, &4i32.to_le_bytes()).unwrap();
    model.core.resid[0]
        .write(0, &f32_bytes(&tokens[3]))
        .unwrap();
    walk::visits(&mut Walk(&model), 1, 3, |_, _| Ok(())).expect("decode after prefill");
    let prefill_then_decode_logits = run_head(&model, 0);
    assert_eq!(read_f32(&model.attn_status, 1)[0].to_bits(), 0);

    // Independent CPU reference over the 4 tokens.
    let mut conv_ring = vec![vec![0.0f32; delta_dims.conv_dim]; delta_dims.conv_kernel - 1];
    let mut delta_rec =
        vec![vec![0.0f32; delta_dims.key_dim * delta_dims.value_dim]; delta_dims.value_heads];
    let mut k_cache = vec![vec![0.0f32; attn_dims.kv_heads * attn_dims.head_dim]; max_rows];
    let mut v_cache = vec![vec![0.0f32; attn_dims.kv_heads * attn_dims.head_dim]; max_rows];

    let cpu_moe_step = |x: &[f32], cm: &CpuMoe| -> Vec<f32> {
        let logits = cpu_matvec(&cm.router_w, moe_dims.experts, hidden, x);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&v| v / sum_e).collect();
        let mut order: Vec<usize> = (0..moe_dims.experts).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
        let top = &order[..moe_dims.used];
        let top_sum: f32 = top.iter().map(|&e| probs[e]).sum();
        let sg_logit: f32 = cm.shared_gate_w.iter().zip(x).map(|(a, b)| a * b).sum();
        let sg = 1.0 / (1.0 + (-sg_logit).exp());
        let shared_out = cpu_swiglu_ffn(x, &cm.sg_w, &cm.su_w, &cm.sd_w, shared_inner, hidden);
        let mut out: Vec<f32> = shared_out.iter().map(|&v| sg * v).collect();
        for &e in top {
            let pw = probs[e] / top_sum;
            let g = &cm.gate_w[e * moe_dims.inner * hidden..(e + 1) * moe_dims.inner * hidden];
            let u = &cm.up_w[e * moe_dims.inner * hidden..(e + 1) * moe_dims.inner * hidden];
            let d = &cm.down_w[e * hidden * moe_dims.inner..(e + 1) * hidden * moe_dims.inner];
            let e_out = cpu_swiglu_ffn(x, g, u, d, moe_dims.inner, hidden);
            for c in 0..hidden {
                out[c] += pw * e_out[c];
            }
        }
        out
    };

    for (pos, tok) in tokens.iter().enumerate() {
        // Layer 0: DeltaNet.
        let nm0 = cpu_rms_norm(tok, &norm0_m, eps);
        let qkv_z = cpu_matvec(
            &qkv_gate_w,
            delta_dims.conv_dim + delta_dims.value_heads * delta_dims.value_dim,
            hidden,
            &nm0,
        );
        let ba = cpu_matvec(&beta_alpha_w, 2 * delta_dims.value_heads, hidden, &nm0);
        let mut conv_out = vec![0.0f32; delta_dims.conv_dim];
        for c in 0..delta_dims.conv_dim {
            let acc = conv_w[c * 4] * conv_ring[0][c]
                + conv_w[c * 4 + 1] * conv_ring[1][c]
                + conv_w[c * 4 + 2] * conv_ring[2][c]
                + conv_w[c * 4 + 3] * qkv_z[c];
            conv_out[c] = cpu_silu(acc);
        }
        conv_ring[0] = conv_ring[1].clone();
        conv_ring[1] = conv_ring[2].clone();
        conv_ring[2] = qkv_z[..delta_dims.conv_dim].to_vec();

        let q_raw = &conv_out[0..128];
        let k_raw = &conv_out[128..256];
        let q_scale = (q_raw.iter().map(|v| v * v).sum::<f32>() + 1e-6)
            .sqrt()
            .recip()
            * (128.0f32).sqrt().recip();
        let k_scale = (k_raw.iter().map(|v| v * v).sum::<f32>() + 1e-6)
            .sqrt()
            .recip();
        let q_n: Vec<f32> = q_raw.iter().map(|v| v * q_scale).collect();
        let k_n: Vec<f32> = k_raw.iter().map(|v| v * k_scale).collect();
        let mut read = vec![0.0f32; delta_dims.value_heads * delta_dims.value_dim];
        for h in 0..delta_dims.value_heads {
            let v_h = &conv_out[256 + h * 128..256 + (h + 1) * 128];
            let z_h = &qkv_z[delta_dims.conv_dim + h * 128..delta_dims.conv_dim + (h + 1) * 128];
            let beta = 1.0 / (1.0 + (-ba[h]).exp());
            let x_a = ba[delta_dims.value_heads + h] + ssm_dt_bias[h];
            let sp = if x_a > 20.0 {
                x_a
            } else {
                (1.0 + x_a.exp()).ln()
            };
            let decay = (sp * ssm_a[h]).exp();
            let rec = &mut delta_rec[h];
            for v in rec.iter_mut() {
                *v *= decay;
            }
            let mut pred = [0.0f32; 128];
            for i in 0..128 {
                let ki = k_n[i];
                for j in 0..128 {
                    pred[j] += rec[i * 128 + j] * ki;
                }
            }
            for i in 0..128 {
                let ki = k_n[i];
                for j in 0..128 {
                    rec[i * 128 + j] += ki * (v_h[j] - pred[j]) * beta;
                }
            }
            let mut o_raw = [0.0f32; 128];
            for i in 0..128 {
                let qi = q_n[i];
                for j in 0..128 {
                    o_raw[j] += rec[i * 128 + j] * qi;
                }
            }
            let o_norm = cpu_rms_norm(&o_raw, &ssm_norm_w, 1e-6);
            for j in 0..128 {
                read[h * 128 + j] = o_norm[j] * cpu_silu(z_h[j]);
            }
        }
        let mix0 = cpu_matvec(&ssm_out_w, hidden, read.len(), &read);
        let resid0: Vec<f32> = tok.iter().zip(&mix0).map(|(a, b)| a + b).collect();
        let nf0 = cpu_rms_norm(&resid0, &norm0_f, eps);
        let fwd0 = cpu_moe_step(&nf0, &cpu_moes[0]);
        let resid1: Vec<f32> = resid0.iter().zip(&fwd0).map(|(a, b)| a + b).collect();

        // Layer 1: Rotary GQA.
        let nm1 = cpu_rms_norm(&resid1, &norm1_m, eps);
        let qg = cpu_matvec(
            &attn_q_w,
            attn_dims.heads * 2 * attn_dims.head_dim,
            hidden,
            &nm1,
        );
        let k_proj = cpu_matvec(
            &attn_k_w,
            attn_dims.kv_heads * attn_dims.head_dim,
            hidden,
            &nm1,
        );
        let v_proj = cpu_matvec(
            &attn_v_w,
            attn_dims.kv_heads * attn_dims.head_dim,
            hidden,
            &nm1,
        );

        let hd = attn_dims.head_dim;
        let half_rot = attn_dims.rot_dims / 2;
        let apply_rope = |vec: &mut [f32]| {
            for j in 0..half_rot {
                let ang = pos as f32 * inv_freq_vals[j];
                let (s, c) = ang.sin_cos();
                let a = vec[j];
                let b = vec[j + half_rot];
                vec[j] = a * c - b * s;
                vec[j + half_rot] = a * s + b * c;
            }
        };

        let mut q_rot = vec![0.0f32; attn_dims.heads * hd];
        for h in 0..attn_dims.heads {
            let mut qh = cpu_rms_norm(&qg[h * 2 * hd..h * 2 * hd + hd], &q_norm_w, eps);
            apply_rope(&mut qh);
            q_rot[h * hd..(h + 1) * hd].copy_from_slice(&qh);
        }
        for kh in 0..attn_dims.kv_heads {
            let mut k_h = cpu_rms_norm(&k_proj[kh * hd..(kh + 1) * hd], &k_norm_w, eps);
            apply_rope(&mut k_h);
            for d in 0..hd {
                k_cache[pos][kh * hd + d] = f16::from_f32(k_h[d]).to_f32();
                v_cache[pos][kh * hd + d] = f16::from_f32(v_proj[kh * hd + d]).to_f32();
            }
        }
        let group = attn_dims.heads / attn_dims.kv_heads;
        let mut attended = vec![0.0f32; attn_dims.heads * hd];
        for h in 0..attn_dims.heads {
            let kh = h / group;
            let scores: Vec<f32> = (0..=pos)
                .map(|p| {
                    let dot: f32 = (0..hd)
                        .map(|d| q_rot[h * hd + d] * k_cache[p][kh * hd + d])
                        .sum();
                    dot * attn_dims.scale
                })
                .collect();
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for p in 0..=pos {
                    acc += (exps[p] / sum_e) * v_cache[p][kh * hd + d];
                }
                let g = qg[h * 2 * hd + hd + d];
                attended[h * hd + d] = acc / (1.0 + (-g).exp());
            }
        }
        let mix1 = cpu_matvec(&attn_o_w, hidden, attended.len(), &attended);
        let resid2: Vec<f32> = resid1.iter().zip(&mix1).map(|(a, b)| a + b).collect();
        let nf1 = cpu_rms_norm(&resid2, &norm1_f, eps);
        let fwd1 = cpu_moe_step(&nf1, &cpu_moes[1]);
        let resid3: Vec<f32> = resid2.iter().zip(&fwd1).map(|(a, b)| a + b).collect();

        let final_n = cpu_rms_norm(&resid3, &output_norm_w, eps);
        let want_logits = cpu_matvec(&output_w, vocab, hidden, &final_n);

        for (i, (&got, &want)) in seq_logits[pos].iter().zip(&want_logits).enumerate() {
            let diff = (got - want).abs();
            assert!(
                diff <= 2e-3 * want.abs().max(1.0),
                "seq decode pos={pos} vocab={i}: got={got} want={want} diff={diff}"
            );
        }
    }

    // Verify chunk prefill token 2 and post-prefill decode token 3 match sequential decode closely.
    for (i, (&got, &want)) in prefill_tok2_logits.iter().zip(&seq_logits[2]).enumerate() {
        let diff = (got - want).abs();
        assert!(
            diff <= 5e-4 * want.abs().max(1.0),
            "prefill tok2 vs seq decode vocab={i}: got={got} want={want} diff={diff}"
        );
    }
    for (i, (&got, &want)) in prefill_then_decode_logits
        .iter()
        .zip(&seq_logits[3])
        .enumerate()
    {
        let diff = (got - want).abs();
        assert!(
            diff <= 5e-4 * want.abs().max(1.0),
            "prefill+decode tok3 vs seq decode vocab={i}: got={got} want={want} diff={diff}"
        );
    }

    // Also keep `use_chunk_for_multi = false` exercised via At::Row multi-token call.
    model.use_chunk_for_multi = false;
    model
        .state
        .reset(&model.frame)
        .expect("reset for row multi");
    model.frame.drain().expect("drain reset 2");
    model.pos_buf.write(0, &0i32.to_le_bytes()).unwrap();
    model.kv_len_buf.write(0, &1i32.to_le_bytes()).unwrap();
    model.core.resid[0]
        .write(0, &f32_bytes(&prefill_flat))
        .unwrap();
    walk::visits(&mut Walk(&model), 3, 0, |_, _| Ok(())).expect("At::Row m=3 prefill");
    let row_multi_logits = run_head(&model, 2);
    for (i, (&got, &want)) in row_multi_logits
        .iter()
        .zip(&prefill_tok2_logits)
        .enumerate()
    {
        let diff = (got - want).abs();
        assert!(
            diff <= 1e-5,
            "At::Row m=3 vs At::Chunk m=3 vocab={i}: got={got} want={want} diff={diff}"
        );
    }
}

struct LatentMixedMetalModel {
    ctx: MetalContext,
    frame: MetalFrame,
    weights: MetalWeights,
    layers: Vec<Layer>,
    core: Core<MetalBuffer>,
    state: State<MetalBuffer>,
    delta_dims: delta::Dims,
    latent_dims: attend::latent::Dims,
    hidden: usize,
    ff: usize,
    eps: f32,
    cells: usize,
    // Mixed site scratch
    hc_input: MetalBuffer,
    hc_post: MetalBuffer,
    hc_comb: MetalBuffer,
    // Channel delta scratch
    ch_low: MetalBuffer,
    ch_decay_in: MetalBuffer,
    ch_decay: MetalBuffer,
    ch_gate_in: MetalBuffer,
    ch_beta: MetalBuffer,
    ch_delta: MetalBuffer,
    ch_strengths: MetalBuffer,
    // Latent attention scratch
    la_q_low: MetalBuffer,
    la_q_low_q8: MetalBuffer,
    la_q: MetalBuffer,
    la_kv: MetalBuffer,
    la_absorbed: MetalBuffer,
    la_part: MetalBuffer,
    la_mixed: MetalBuffer,
    la_attended: MetalBuffer,
    la_gate: MetalBuffer,
    la_gated: MetalBuffer,
    la_gated_q8: MetalBuffer,
    wk_b: MetalBuffer,
    wv_b: MetalBuffer,
    // Dense FFN (SiTU) scratch
    ffn_gate: MetalBuffer,
    ffn_up: MetalBuffer,
    ffn_act: MetalBuffer,
    ffn_act_q8: MetalBuffer,
    forward_steer: Option<super::recipe::ForwardSteerConfig>,
}

impl Model<Metal> for LatentMixedMetalModel {
    fn family(&self) -> &'static str {
        "metal-latent-mixed-test"
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_, Metal> {
        StepIo {
            family: self.family(),
            ctx: &self.ctx,
            stream: &self.frame,
            weights: &self.weights,
            derived: None,
            product_q8: &self.core.product_q8,
            fixup: &self.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core<MetalBuffer> {
        &self.core
    }

    fn state(&self) -> &State<MetalBuffer> {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.hidden
    }

    fn eps(&self) -> f32 {
        self.eps
    }

    fn forward_steer(&self, visit: usize) -> Option<(&str, f32)> {
        self.forward_steer.as_ref().and_then(|fs| fs.at(visit))
    }

    fn delta(&self) -> Result<(delta::Dims, Option<delta::ChannelRows<'_, Metal>>), EngError> {
        Ok((
            self.delta_dims,
            Some(delta::ChannelRows {
                low: &self.ch_low,
                decay_in: &self.ch_decay_in,
                decay: &self.ch_decay,
                gate_in: &self.ch_gate_in,
                beta: &self.ch_beta,
                delta: &self.ch_delta,
                strengths: &self.ch_strengths,
            }),
        ))
    }

    fn mixed_site(&self) -> Result<super::site::Mixed<'_, Metal>, EngError> {
        Ok(super::site::Mixed {
            hidden: self.hidden,
            eps: self.eps,
            magnitude: 2.0,
            input: &self.hc_input,
            post: &self.hc_post,
            comb: &self.hc_comb,
        })
    }

    fn latent(
        &self,
        slot: usize,
        _n: usize,
    ) -> Result<(attend::latent::Dims, attend::latent::LatentRows<'_, Metal>), EngError> {
        let row = self.latent_dims.rank + self.latent_dims.rot_dims;
        let cache = self
            .state
            .key_buffer(slot)?
            .range(0, self.cells * row * 2)?;
        Ok((
            self.latent_dims,
            attend::latent::LatentRows {
                input: self.core.normed_rows(),
                query_low: &self.la_q_low,
                query_low_q8: &self.la_q_low_q8,
                query: &self.la_q,
                latent: &self.la_kv,
                absorbed: &self.la_absorbed,
                part: &self.la_part,
                mixed: &self.la_mixed,
                attended: &self.la_attended,
                gate: &self.la_gate,
                gated: Rows::both(&self.la_gated_q8, &self.la_gated),
                out: &self.core.mix_out,
                key_factor: self.wk_b.range(0, self.wk_b.bytes())?,
                value_factor: self.wv_b.range(0, self.wv_b.bytes())?,
                cache,
                cells: self.cells,
                step_pos: None,
            },
        ))
    }

    fn dense(&self, n: usize) -> Result<(Join, ffn::Scratch<'_, Metal>), EngError> {
        Ok((
            Join::Situ {
                beta: 2.0,
                linear_beta: 0.0,
            },
            ffn::Scratch::packed(
                &self.ffn_gate,
                &self.ffn_up,
                (n, self.ff),
                Rows::both(&self.ffn_act_q8, &self.ffn_act),
            )?,
        ))
    }
}

fn f16_bytes_gen(len: usize, seed: u32, scale: f32) -> Vec<u8> {
    let mut state = seed;
    let mut bytes = Vec::with_capacity(len * 2);
    for _ in 0..len {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let val = ((state >> 16) as f32 / 65535.0 - 0.5) * scale;
        bytes.extend_from_slice(&f16::from_f32(val).to_bits().to_le_bytes());
    }
    bytes
}

fn f32_vec_gen(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) as f32 / 65535.0 - 0.5) * scale
        })
        .collect()
}

#[test]
fn metal_walk_mixed_site_channel_delta_and_latent_matches_decode() {
    let _ = run_metal_walk_mixed_site_channel_delta_and_latent(false, None);
}

#[test]
fn metal_walk_mixed_site_channel_delta_bf16_matches_decode() {
    let _ = run_metal_walk_mixed_site_channel_delta_and_latent(true, None);
}

#[test]
fn metal_walk_forward_steer_shifts_and_zero_matches_unsteered() {
    let base = run_metal_walk_mixed_site_channel_delta_and_latent(true, None);
    let zero = run_metal_walk_mixed_site_channel_delta_and_latent(true, Some(0.0));
    let steered = run_metal_walk_mixed_site_channel_delta_and_latent(true, Some(0.25));
    for i in 0..base.len() {
        assert_eq!(zero[i].to_bits(), base[i].to_bits());
    }
    let max_diff = base
        .iter()
        .zip(&steered)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "expected forward_steer shift, got {max_diff}"
    );
}

#[test]
fn metal_walk_dynamic_effort_presets_validate_and_match_unsteered() {
    use super::recipe::{ForwardSteerConfig, validate_forward_steer_bytes};
    use crate::tokenizer::ReasoningEffort;

    let cfg = ForwardSteerConfig::with_presets(
        vec![Some("blk.0.ffn_effort_steer.weight".to_owned()), None],
        0.05,
        vec![
            ("low".to_owned(), 0.3),
            ("high".to_owned(), 0.05),
            ("max".to_owned(), 0.0),
        ],
    );
    cfg.validate("metal-test", 2).expect("valid presets");
    assert!(validate_forward_steer_bytes("metal-test", 64, Some(&cfg), |_| Ok(256)).is_ok());
    assert!(matches!(
        validate_forward_steer_bytes("metal-test", 64, Some(&cfg), |_| Ok(254)),
        Err(EngError::Checkpoint(_))
    ));
    let low_s = cfg.resolve_effort(Some(ReasoningEffort::Low)).unwrap();
    let high_s = cfg.resolve_effort(Some(ReasoningEffort::High)).unwrap();
    let max_s = cfg.resolve_effort(Some(ReasoningEffort::Max)).unwrap();
    let none_s = cfg.resolve_effort(Some(ReasoningEffort::None)).unwrap();
    assert_eq!(none_s, 0.0);
    assert_eq!(none_s, max_s);
    assert!(matches!(
        cfg.resolve_effort(Some(ReasoningEffort::Minimal)),
        Err(EngError::BadRequest(_))
    ));

    let low = run_metal_walk_mixed_site_channel_delta_and_latent(true, Some(low_s));
    let high = run_metal_walk_mixed_site_channel_delta_and_latent(true, Some(high_s));
    let max = run_metal_walk_mixed_site_channel_delta_and_latent(true, Some(max_s));
    let none = run_metal_walk_mixed_site_channel_delta_and_latent(true, Some(none_s));
    assert_eq!(none, max);
    assert_ne!(low, high);
    assert_ne!(high, max);
}

fn run_metal_walk_mixed_site_channel_delta_and_latent(
    use_bf16: bool,
    steer_scale: Option<f32>,
) -> Vec<f32> {
    let half_bytes_gen = |len: usize, seed: u32, scale: f32| -> Vec<u8> {
        if use_bf16 {
            f32_vec_gen(len, seed, scale)
                .into_iter()
                .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
                .collect()
        } else {
            f16_bytes_gen(len, seed, scale)
        }
    };
    let half_ty = if use_bf16 {
        crate::weights::GgufType::Bf16
    } else {
        crate::weights::GgufType::F16
    };
    let ctx = MetalContext::new().expect("Metal device");
    let frame = MetalFrame::new(ctx.frame());
    let max_n = 2usize;
    let cells = 8usize;
    let hidden = 64usize;
    let ff = 64usize;
    let eps = 1.0e-5_f32;
    let norm_eps = 1.0e-5_f32;
    let time_rank = 16usize;

    let delta_dims = delta::Dims {
        key_heads: 1,
        key_dim: 128,
        value_heads: 1,
        value_dim: 128,
        conv_kernel: 4,
        conv_dim: 384,
    };
    let latent_dims = attend::latent::Dims {
        heads: 8,
        head_dim: 128,
        key_dim: 128,
        rank: 512,
        rot_dims: 64,
        query_rank: 64,
        scale: (192.0f64).sqrt().recip() as f32,
        eps,
    };
    let row = latent_dims.rank + latent_dims.rot_dims;
    let q_row = latent_dims.key_dim + latent_dims.rot_dims;
    let attn_w = latent_dims.heads * latent_dims.head_dim;

    let mut weights = MetalWeights::default();
    for layer in 0..2 {
        let n = |s: &str| format!("blk.{layer}.{s}");
        weights.insert_raw(
            n("attn_norm.weight"),
            ctx.upload(&f32_bytes(&vec![1.0f32; hidden])).unwrap(),
        );
        weights.insert_raw(
            n("ffn_norm.weight"),
            ctx.upload(&f32_bytes(&vec![1.0f32; hidden])).unwrap(),
        );
        for (idx, half_name) in ["attn", "ffn"].iter().enumerate() {
            let seed = 1000 + (layer as u32) * 100 + (idx as u32) * 10;
            weights.insert_raw_typed(
                n(&format!("hc_{half_name}_fn.weight")),
                half_ty,
                ctx.upload(&half_bytes_gen(17 * 4 * hidden, seed, 0.2))
                    .unwrap(),
            );
            weights.insert_raw(
                n(&format!("hc_{half_name}_base.weight")),
                ctx.upload(&f32_bytes(&f32_vec_gen(17, seed + 1, 0.2)))
                    .unwrap(),
            );
            weights.insert_raw(
                n(&format!("hc_{half_name}_scale.weight")),
                ctx.upload(&f32_bytes(&[0.1f32, 0.1, 0.1, 0.0])).unwrap(),
            );
        }
        for (idx, part) in ["gate", "up", "down"].iter().enumerate() {
            let (rows, cols) = if *part == "down" {
                (hidden, ff)
            } else {
                (ff, hidden)
            };
            weights.insert_dense(
                n(&format!("ffn_{part}.weight")),
                rows,
                cols,
                DenseDtype::F16,
                ctx.upload(&f16_bytes_gen(
                    rows * cols,
                    2000 + layer as u32 * 50 + idx as u32,
                    0.25,
                ))
                .unwrap(),
            );
        }
    }

    // Layer 0: RuleNames::Channels delta rule.
    for (idx, part) in ["attn_q", "attn_k", "attn_v", "ssm_g"].iter().enumerate() {
        weights.insert_dense(
            format!("blk.0.{part}.weight"),
            128,
            hidden,
            DenseDtype::F16,
            ctx.upload(&f16_bytes_gen(128 * hidden, 3000 + idx as u32, 0.25))
                .unwrap(),
        );
    }
    weights.insert_dense(
        "blk.0.attn_output.weight",
        hidden,
        128,
        DenseDtype::F16,
        ctx.upload(&f16_bytes_gen(hidden * 128, 3010, 0.25))
            .unwrap(),
    );
    let forward_steer = steer_scale.map(|scale| {
        weights.insert_raw(
            "blk.0.ffn_effort_steer.weight",
            ctx.upload(&f32_bytes(&f32_vec_gen(hidden, 3099, 0.5)))
                .unwrap(),
        );
        super::recipe::ForwardSteerConfig::fixed(
            vec![Some("blk.0.ffn_effort_steer.weight".to_owned()), None],
            scale,
        )
    });
    weights.insert_raw_typed(
        "blk.0.ssm_f_a.weight",
        half_ty,
        ctx.upload(&half_bytes_gen(time_rank * hidden, 3020, 0.25))
            .unwrap(),
    );
    weights.insert_raw_typed(
        "blk.0.ssm_f_b.weight",
        half_ty,
        ctx.upload(&half_bytes_gen(128 * time_rank, 3021, 0.25))
            .unwrap(),
    );
    weights.insert_raw_typed(
        "blk.0.ssm_beta.weight",
        half_ty,
        ctx.upload(&half_bytes_gen(hidden, 3022, 0.25)).unwrap(),
    );
    weights.insert_raw_typed(
        "blk.0.ssm_rda.weight",
        half_ty,
        ctx.upload(&half_bytes_gen(hidden, 3023, 0.25)).unwrap(),
    );
    weights.insert_raw(
        "blk.0.ssm_conv1d.weight",
        ctx.upload(&f32_bytes(&f32_vec_gen(384 * 4, 3024, 0.3)))
            .unwrap(),
    );
    weights.insert_raw("blk.0.ssm_a", ctx.upload(&f32_bytes(&[-0.5f32])).unwrap());
    weights.insert_raw(
        "blk.0.ssm_dt.bias",
        ctx.upload(&f32_bytes(&f32_vec_gen(128, 3025, 0.2)))
            .unwrap(),
    );
    weights.insert_raw(
        "blk.0.ssm_norm.weight",
        ctx.upload(&f32_bytes(&vec![1.0f32; 128])).unwrap(),
    );

    // Layer 1: Scoring::Latent absorbed MLA.
    weights.insert_dense(
        "blk.1.attn_q_a.weight",
        latent_dims.query_rank,
        hidden,
        DenseDtype::F16,
        ctx.upload(&f16_bytes_gen(latent_dims.query_rank * hidden, 4000, 0.25))
            .unwrap(),
    );
    weights.insert_raw(
        "blk.1.attn_q_a_norm.weight",
        ctx.upload(&f32_bytes(&vec![1.0f32; latent_dims.query_rank]))
            .unwrap(),
    );
    weights.insert_dense(
        "blk.1.attn_q_b.weight",
        latent_dims.heads * q_row,
        latent_dims.query_rank,
        DenseDtype::F16,
        ctx.upload(&f16_bytes_gen(
            latent_dims.heads * q_row * latent_dims.query_rank,
            4001,
            0.2,
        ))
        .unwrap(),
    );
    weights.insert_dense(
        "blk.1.attn_kv_a_mqa.weight",
        row,
        hidden,
        DenseDtype::F16,
        ctx.upload(&f16_bytes_gen(row * hidden, 4002, 0.2)).unwrap(),
    );
    weights.insert_raw(
        "blk.1.attn_kv_a_norm.weight",
        ctx.upload(&f32_bytes(&vec![1.0f32; latent_dims.rank]))
            .unwrap(),
    );
    weights.insert_dense(
        "blk.1.attn_gate.weight",
        attn_w,
        hidden,
        DenseDtype::F16,
        ctx.upload(&f16_bytes_gen(attn_w * hidden, 4003, 0.2))
            .unwrap(),
    );
    weights.insert_dense(
        "blk.1.attn_output.weight",
        hidden,
        attn_w,
        DenseDtype::F16,
        ctx.upload(&f16_bytes_gen(hidden * attn_w, 4004, 0.2))
            .unwrap(),
    );

    let site_for = |layer: usize| Site::Mixed {
        halves: ["attn", "ffn"]
            .map(|h| ["fn", "base", "scale"].map(|t| format!("blk.{layer}.hc_{h}_{t}.weight"))),
    };
    let dense_for = |layer: usize| {
        Forward::Dense(["gate", "up", "down"].map(|t| format!("blk.{layer}.ffn_{t}.weight")))
    };
    let layers = vec![
        Layer {
            norms: [
                Some("blk.0.attn_norm.weight".into()),
                Some("blk.0.ffn_norm.weight".into()),
            ],
            site: site_for(0),
            mixer: Mixer::Delta {
                slot: 0,
                names: Box::new(DeltaNames {
                    rule: delta::RuleNames::Channels {
                        inputs: ["attn_q", "attn_k", "attn_v", "ssm_g"]
                            .map(|t| format!("blk.0.{t}.weight")),
                        decay_a: "blk.0.ssm_f_a.weight".into(),
                        decay_b: "blk.0.ssm_f_b.weight".into(),
                        rank: time_rank,
                        beta: "blk.0.ssm_beta.weight".into(),
                        delta: "blk.0.ssm_rda.weight".into(),
                        lower_bound: -4.0,
                        norm_eps,
                    },
                    out: "blk.0.attn_output.weight".into(),
                    conv: "blk.0.ssm_conv1d.weight".into(),
                    a: "blk.0.ssm_a".into(),
                    dt_bias: "blk.0.ssm_dt.bias".into(),
                    norm: "blk.0.ssm_norm.weight".into(),
                }),
            },
            forward: dense_for(0),
        },
        Layer {
            norms: [
                Some("blk.1.attn_norm.weight".into()),
                Some("blk.1.ffn_norm.weight".into()),
            ],
            site: site_for(1),
            mixer: Mixer::Attend {
                slot: 0,
                scoring: Scoring::Latent(Box::new(attend::latent::Names {
                    query_low: "blk.1.attn_q_a.weight".into(),
                    query_norm: "blk.1.attn_q_a_norm.weight".into(),
                    query: "blk.1.attn_q_b.weight".into(),
                    latent: "blk.1.attn_kv_a_mqa.weight".into(),
                    latent_norm: "blk.1.attn_kv_a_norm.weight".into(),
                    gate: "blk.1.attn_gate.weight".into(),
                    out: "blk.1.attn_output.weight".into(),
                })),
            },
            forward: dense_for(1),
        },
    ];

    let core = Core::new(
        &OnMetal(&ctx),
        Widths {
            rows: max_n,
            hidden,
            streams: 4,
            proj: delta_dims.conv_dim,
            conv: delta_dims.conv_dim,
            read: 128,
            product: 0,
            vocab: 32,
            fixup: 4,
        },
    )
    .expect("Core");
    let state_layout = StepStateLayout::builder(cells)
        .recurrent_with_kind(
            RecurrentKind::DeltaNet,
            1,
            delta_dims.conv_dim * (delta_dims.conv_kernel - 1),
            delta_dims.value_heads * delta_dims.key_dim * delta_dims.value_dim,
        )
        .push_attention(super::layout::AttentionSpec::single_plane(
            KvFormat::F16,
            KvRowShape {
                heads_kv: 1,
                head_dim: row as u64,
            },
            None,
        ))
        .finalize()
        .expect("state layout");
    let state = State::from_layout(&OnMetal(&ctx), &state_layout).expect("State");

    let model = LatentMixedMetalModel {
        wk_b: ctx
            .upload(&f32_bytes(&f32_vec_gen(
                latent_dims.heads * latent_dims.rank * latent_dims.key_dim,
                5000,
                0.08,
            )))
            .unwrap(),
        wv_b: ctx
            .upload(&f32_bytes(&f32_vec_gen(
                latent_dims.heads * latent_dims.head_dim * latent_dims.rank,
                5001,
                0.08,
            )))
            .unwrap(),
        hc_input: ctx.allocate(max_n * hidden * 4).unwrap(),
        hc_post: ctx.allocate(max_n * 4 * 4).unwrap(),
        hc_comb: ctx.allocate(max_n * 16 * 4).unwrap(),
        ch_low: ctx.allocate(max_n * time_rank * 4).unwrap(),
        ch_decay_in: ctx.allocate(max_n * 128 * 4).unwrap(),
        ch_decay: ctx.allocate(max_n * 128 * 4).unwrap(),
        ch_gate_in: ctx.allocate(max_n * 128 * 4).unwrap(),
        ch_beta: ctx.allocate(max_n * 4).unwrap(),
        ch_delta: ctx.allocate(max_n * 4).unwrap(),
        ch_strengths: ctx.allocate(max_n * (128 + 1) * 4).unwrap(),
        la_q_low: ctx.allocate(max_n * latent_dims.query_rank * 4).unwrap(),
        la_q_low_q8: ctx
            .allocate(super::rows::q8(latent_dims.query_rank, max_n))
            .unwrap(),
        la_q: ctx.allocate(max_n * latent_dims.heads * q_row * 4).unwrap(),
        la_kv: ctx.allocate(max_n * row * 4).unwrap(),
        la_absorbed: ctx.allocate(max_n * latent_dims.heads * row * 4).unwrap(),
        la_part: ctx
            .allocate(attend::latent::PART_ROWS * 8 * (latent_dims.rank + 4) * 4)
            .unwrap(),
        la_mixed: ctx
            .allocate(max_n * latent_dims.heads * latent_dims.rank * 4)
            .unwrap(),
        la_attended: ctx.allocate(max_n * attn_w * 4).unwrap(),
        la_gate: ctx.allocate(max_n * attn_w * 4).unwrap(),
        la_gated: ctx.allocate(max_n * attn_w * 4).unwrap(),
        la_gated_q8: ctx.allocate(super::rows::q8(attn_w, max_n)).unwrap(),
        ffn_gate: ctx.allocate(max_n * ff * 4).unwrap(),
        ffn_up: ctx.allocate(max_n * ff * 4).unwrap(),
        ffn_act: ctx.allocate(max_n * ff * 4).unwrap(),
        ffn_act_q8: ctx.allocate(super::rows::q8(ff, max_n)).unwrap(),
        ctx,
        frame,
        weights,
        layers,
        core,
        state,
        delta_dims,
        latent_dims,
        hidden,
        ff,
        eps,
        cells,
        forward_steer,
    };

    let io = model.io(false);
    let map = io.map();
    for layer in &model.layers {
        layer
            .check_with(&map, Some(model.delta_dims), None)
            .expect("layer check_with");
    }

    let tok0 = f32_vec_gen(hidden, 6000, 0.8);
    let tok1 = f32_vec_gen(hidden, 6001, 0.8);
    let broadcast = |tok: &[f32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(4 * hidden);
        for _ in 0..4 {
            out.extend_from_slice(tok);
        }
        out
    };
    let mean_out = model.ctx.allocate(hidden * 4).unwrap();

    // 1. Run prefill(2, 0).
    model.state.reset(&model.frame).expect("reset prefill");
    model.frame.drain().expect("drain reset prefill");
    let mut prefill_in = broadcast(&tok0);
    prefill_in.extend(broadcast(&tok1));
    model.core.cur.set(0);
    model.core.resid[0]
        .write(0, &f32_bytes(&prefill_in))
        .unwrap();
    walk::visits(&mut Walk(&model), 2, 0, |_, _| Ok(())).expect("prefill(2, 0)");
    super::site::hc_mean_row(
        &model.io(false),
        1,
        hidden,
        &model.core.resid[model.core.cur.get()],
        &mean_out,
    )
    .expect("hc_mean_row prefill");
    model.frame.drain().expect("drain prefill");
    let prefill_row1 = read_f32(&mean_out, hidden);

    // 2. Run decode(1, 0) then decode(1, 1).
    model.state.reset(&model.frame).expect("reset decode");
    model.frame.drain().expect("drain reset decode");
    model.core.cur.set(0);
    model.core.resid[0]
        .write(0, &f32_bytes(&broadcast(&tok0)))
        .unwrap();
    walk::visits(&mut Walk(&model), 1, 0, |_, _| Ok(())).expect("decode(1, 0)");
    model.frame.drain().expect("drain decode 0");
    model.core.cur.set(0);
    model.core.resid[0]
        .write(0, &f32_bytes(&broadcast(&tok1)))
        .unwrap();
    walk::visits(&mut Walk(&model), 1, 1, |_, _| Ok(())).expect("decode(1, 1)");
    super::site::hc_mean_row(
        &model.io(false),
        0,
        hidden,
        &model.core.resid[model.core.cur.get()],
        &mean_out,
    )
    .expect("hc_mean_row decode");
    model.frame.drain().expect("drain decode");
    let decode_row1 = read_f32(&mean_out, hidden);

    let mut max_change = 0.0f32;
    for (i, ((&p, &d), &orig)) in prefill_row1.iter().zip(&decode_row1).zip(&tok1).enumerate() {
        assert!(
            p.is_finite() && d.is_finite(),
            "non-finite at {i}: p={p} d={d}"
        );
        assert!(
            (p - d).abs() <= 1.0e-4 * d.abs().max(1.0),
            "prefill(2) vs decode(1)+decode(1) mismatch idx={i}: prefill={p} decode={d}"
        );
        max_change = max_change.max((d - orig).abs());
    }
    assert!(
        max_change > 1.0e-3,
        "output unexpectedly identical to input embedding (max_change={max_change})"
    );
    decode_row1
}

fn read_i32(buffer: &MetalBuffer, count: usize) -> Vec<i32> {
    let raw = buffer.read(0, count * 4).expect("read i32 Metal buffer");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect()
}

fn f16_vec(values: &[f32]) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    let mut exact = Vec::with_capacity(values.len());
    for &v in values {
        let h = f16::from_f32(v);
        bytes.extend_from_slice(&h.to_bits().to_le_bytes());
        exact.push(f64::from(h.to_f32()));
    }
    (bytes, exact)
}

fn pseudo_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) as f32 / 32767.5 - 1.0) * scale
        })
        .collect()
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn centered_rms_rope_f64(
    x: &[f32],
    w: &[f32],
    eps: f32,
    rotary_dim: usize,
    inv_freq: &[f32],
    at: usize,
) -> Vec<f32> {
    let dim = x.len();
    let mean_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / dim as f64;
    let denom = (mean_sq + f64::from(eps)).sqrt();
    let normed: Vec<f64> = x
        .iter()
        .zip(w)
        .map(|(&v, &wv)| f64::from(v) * (1.0 + f64::from(wv)) / denom)
        .collect();
    let mut out: Vec<f32> = normed.iter().map(|&v| v as f32).collect();
    let half = rotary_dim / 2;
    for pair in 0..half {
        let (sn, cs) = (at as f64 * f64::from(inv_freq[pair])).sin_cos();
        let x0 = normed[pair];
        let x1 = normed[pair + half];
        out[pair] = (x0 * cs - x1 * sn) as f32;
        out[pair + half] = (x0 * sn + x1 * cs) as f32;
    }
    out
}

fn round_trip_int8g32(key: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; key.len()];
    for (g, chunk) in key.as_chunks::<32>().0.iter().enumerate() {
        let peak = chunk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let scale = f16::from_f32(if peak == 0.0 { 1.0 } else { peak / 127.0 }).to_f32();
        for lane in 0..32 {
            let q = (chunk[lane] / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            out[g * 32 + lane] = f32::from(q) * scale;
        }
    }
    out
}

fn unsigned_select_ref(scores: &[f32], take: usize) -> Vec<i32> {
    let mut ranked: Vec<(usize, f32)> = scores
        .iter()
        .copied()
        .enumerate()
        .map(|(i, s)| {
            let v = if s.is_nan() || s.is_sign_negative() {
                0.0f32
            } else {
                s
            };
            (i, v)
        })
        .collect();
    ranked.sort_by(|&(ia, a), &(ib, b)| b.to_bits().cmp(&a.to_bits()).then(ia.cmp(&ib)));
    let mut chosen: Vec<i32> = ranked
        .into_iter()
        .take(take)
        .map(|(i, _)| i as i32)
        .collect();
    chosen.sort_unstable();
    chosen
}

fn assert_f32_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = (g - w).abs();
        assert!(
            g.is_finite() && diff <= tol * w.abs().max(1.0),
            "{label}[{i}]: got={g} want={w} diff={diff}"
        );
    }
}

#[test]
fn metal_gated_site_read_and_apply_match_host_reference() {
    use super::rows::HyperDtype;
    use super::site::{Gated, GatedWeights};

    let (branches, hidden, rank, m) = (4usize, 32usize, 16usize, 2usize);
    let width = branches * hidden;
    let eps = 1e-6f32;

    let ctx = MetalContext::new().expect("Metal device");
    let frame = MetalFrame::new(ctx.frame());
    let weights_map = MetalWeights::default();
    let product_q8 = ctx.allocate(4).expect("product_q8");
    let fixup = ctx.allocate(16).expect("fixup");

    let resid_vals = pseudo_vec(m * width, 0x11a0_0001, 1.0);
    let branch_vals = pseudo_vec(m * hidden, 0x11a0_0002, 0.75);
    let (norm_b, norm_f) = f16_vec(&pseudo_vec(width, 0x11a0_0003, 0.25));
    let (down_b, down_f) = f16_vec(&pseudo_vec(rank * width, 0x11a0_0004, 0.15));
    let (up_b, up_f) = f16_vec(&pseudo_vec(width * rank, 0x11a0_0005, 0.15));
    let (inj_b, inj_f) = f16_vec(&pseudo_vec(branches * width, 0x11a0_0006, 0.15));

    let resid = ctx.upload(&f32_bytes(&resid_vals)).expect("resid");
    let branch = ctx.upload(&f32_bytes(&branch_vals)).expect("branch");
    let norm_buf = ctx.upload(&norm_b).expect("norm");
    let down_buf = ctx.upload(&down_b).expect("down");
    let up_buf = ctx.upload(&up_b).expect("up");
    let inj_buf = ctx.upload(&inj_b).expect("inject");

    let input = ctx.allocate(m * hidden * 4).expect("input");
    let gate = ctx.allocate(m * branches * 4).expect("gate");
    let normed = ctx.allocate(m * width * 4).expect("normed");
    let low = ctx.allocate(m * rank * 4).expect("low");
    let mix = ctx.allocate(m * width * 4).expect("mix");

    let gated = Gated::<Metal> {
        branches,
        hidden,
        rank,
        eps,
        input: &input,
        gate: &gate,
        normed: &normed,
        low: &low,
        mix: &mix,
    };
    let io = StepIo::<Metal> {
        family: "metal-gated-test",
        ctx: &ctx,
        stream: &frame,
        weights: &weights_map,
        derived: None,
        product_q8: &product_q8,
        fixup: &fixup,
        exact: false,
    };
    let gw = GatedWeights::<Metal> {
        dtype: HyperDtype::F16,
        norm: norm_buf.range(0, norm_b.len()).expect("norm range"),
        down: down_buf.range(0, down_b.len()).expect("down range"),
        up: up_buf.range(0, up_b.len()).expect("up range"),
        inject: Some(inj_buf.range(0, inj_b.len()).expect("inject range")),
    };
    gated.read(&io, gw, &resid, m).expect("gated read");
    gated.apply(&io, &resid, &branch, m).expect("gated apply");
    frame.drain().expect("drain gated site");

    let mut want_normed = vec![0.0f64; m * width];
    let mut want_low = vec![0.0f64; m * rank];
    let mut want_mix = vec![0.0f64; m * width];
    let mut want_input = vec![0.0f64; m * hidden];
    let mut want_gate = vec![0.0f64; m * branches];
    let mut want_resid = vec![0.0f32; m * width];
    let bf = branches as f64;
    for t in 0..m {
        for b in 0..branches {
            let off = t * width + b * hidden;
            let row = &resid_vals[off..off + hidden];
            let sum_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let denom = (sum_sq / hidden as f64 + f64::from(eps)).sqrt();
            for d in 0..hidden {
                want_normed[off + d] = f64::from(row[d]) * (1.0 + norm_f[b * hidden + d]) / denom;
            }
        }
        let n_row = &want_normed[t * width..(t + 1) * width];
        for r in 0..rank {
            let dot: f64 = down_f[r * width..(r + 1) * width]
                .iter()
                .zip(n_row)
                .map(|(w, x)| w * x)
                .sum();
            let scaled = dot / bf;
            want_low[t * rank + r] = scaled * sigmoid_f64(scaled);
        }
        for b in 0..branches {
            let dot: f64 = inj_f[b * width..(b + 1) * width]
                .iter()
                .zip(n_row)
                .map(|(w, x)| w * x)
                .sum();
            want_gate[t * branches + b] = 2.0 * sigmoid_f64(dot / bf);
        }
        let l_row = &want_low[t * rank..(t + 1) * rank];
        for d in 0..hidden {
            let mut sum = 0.0f64;
            for b in 0..branches {
                let row = b * hidden + d;
                let dot: f64 = up_f[row * rank..(row + 1) * rank]
                    .iter()
                    .zip(l_row)
                    .map(|(w, l)| w * l)
                    .sum();
                let at = t * width + row;
                want_mix[at] = dot;
                sum += sigmoid_f64(dot) * want_normed[at];
                want_resid[at] = (f64::from(resid_vals[at])
                    + want_gate[t * branches + b] * f64::from(branch_vals[t * hidden + d]))
                    as f32;
            }
            want_input[t * hidden + d] = sum / bf;
        }
    }

    let to_f32 = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
    assert_f32_close(
        "normed",
        &read_f32(&normed, m * width),
        &to_f32(want_normed),
        1e-3,
    );
    assert_f32_close("low", &read_f32(&low, m * rank), &to_f32(want_low), 1e-3);
    assert_f32_close("mix", &read_f32(&mix, m * width), &to_f32(want_mix), 1e-3);
    assert_f32_close(
        "input",
        &read_f32(&input, m * hidden),
        &to_f32(want_input),
        1e-3,
    );
    assert_f32_close(
        "gate",
        &read_f32(&gate, m * branches),
        &to_f32(want_gate),
        1e-3,
    );
    assert_f32_close("resid", &read_f32(&resid, m * width), &want_resid, 1e-3);
}

#[test]
fn metal_sparse_attend_matches_host_reference() {
    use super::attend::{Cache, Dims, IndexerCache, IndexerDims, IndexerRead};
    use super::layout::{QsaIndexFormat, QsaIndexerSpec};
    use super::rows::Device;
    use crate::kernels::metal::resident::qsa_attn::QSA_ATTN_PART_STRIDE;

    let (hq, hkv, hd, rot_dims) = (4usize, 2usize, 256usize, 64usize);
    let (idx_heads, idx_dim, ratio) = (2usize, 64usize, 4usize);
    let (cache_rows, cap_blocks, budget_blocks) = (16usize, 4usize, 2usize);
    let (eps, freq_base) = (1e-6f32, 10_000.0f32);
    let scale = (hd as f32).sqrt().recip();
    let q_rows = hq * 2 * hd;
    let kv_rows = hkv * hd;
    let idx_q_cols = idx_heads * idx_dim;
    let idx_k_cols = idx_dim;
    let ld = q_rows + 2 * kv_rows + idx_q_cols + idx_k_cols;
    let idx_col_off = ld - (idx_q_cols + idx_k_cols);
    let dims = Dims {
        heads: hq,
        kv_heads: hkv,
        head_dim: hd,
        scale,
        eps,
        rot_dims,
        freq_base,
        row_splits: 2,
    };
    let idx_dims = IndexerDims::new(
        idx_heads as u32,
        idx_dim as u32,
        ratio as u32,
        (budget_blocks * ratio) as u32,
        rot_dims as u32,
        freq_base,
        eps,
    )
    .expect("indexer dims");
    let inv_freq_vals: Vec<f32> = (0..rot_dims / 2)
        .map(|j| 1.0 / freq_base.powf((2 * j) as f32 / rot_dims as f32))
        .collect();
    let q_norm_vals = pseudo_vec(hd, 0x22b0_0001, 0.2)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect::<Vec<_>>();
    let k_norm_vals = pseudo_vec(hd, 0x22b0_0002, 0.2)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect::<Vec<_>>();
    let idx_q_norm_vals = pseudo_vec(idx_dim, 0x22b0_0003, 0.2);
    let idx_k_norm_vals = pseudo_vec(idx_dim, 0x22b0_0004, 0.2);
    let all_proj = pseudo_vec(13 * ld, 0x22b0_0005, 0.45);

    for format in [QsaIndexFormat::F32, QsaIndexFormat::Int8G32] {
        let tag = format!("{format:?}");
        let spec = QsaIndexerSpec::with_format(ratio as u32, idx_dim as u32, format).expect("spec");
        let ctx = MetalContext::new().expect("Metal device");
        let frame = MetalFrame::new(ctx.frame());
        let weights_map = MetalWeights::default();
        let product_q8 = ctx.allocate(4).expect("product_q8");
        let fixup = ctx.allocate(16).expect("fixup");
        let io = StepIo::<Metal> {
            family: "metal-sparse-test",
            ctx: &ctx,
            stream: &frame,
            weights: &weights_map,
            derived: None,
            product_q8: &product_q8,
            fixup: &fixup,
            exact: false,
        };

        let q_norm = ctx.upload(&f32_bytes(&q_norm_vals)).expect("q_norm");
        let k_norm = ctx.upload(&f32_bytes(&k_norm_vals)).expect("k_norm");
        let idx_q_norm = ctx
            .upload(&f32_bytes(&idx_q_norm_vals))
            .expect("idx_q_norm");
        let idx_k_norm = ctx
            .upload(&f32_bytes(&idx_k_norm_vals))
            .expect("idx_k_norm");
        let inv_freq = ctx.upload(&f32_bytes(&inv_freq_vals)).expect("inv_freq");
        let k_cache = ctx
            .upload(&vec![0u8; cache_rows * kv_rows * 2])
            .expect("k_cache");
        let v_cache = ctx
            .upload(&vec![0u8; cache_rows * kv_rows * 2])
            .expect("v_cache");
        let keys_buf = ctx
            .upload(&vec![
                0u8;
                spec.index_key_bytes(cache_rows).expect("key bytes")
            ])
            .expect("keys");
        let rings_buf = ctx
            .upload(&vec![0u8; spec.raw_ring_bytes().expect("ring bytes")])
            .expect("rings");

        let mut k_ref = vec![vec![0.0f64; kv_rows]; cache_rows];
        let mut v_ref = vec![vec![0.0f64; kv_rows]; cache_rows];
        let mut ring_ref = vec![0.0f32; ratio * idx_dim];
        let mut keys_ref = vec![vec![0.0f32; idx_dim]; cap_blocks];
        let group = hq / hkv;
        let half_rot = rot_dims / 2;

        for (phase, p0, n, use_row) in [
            ("chunk", 0usize, 10usize, false),
            ("row-10", 10usize, 1usize, true),
            ("row-11-ring-complete", 11usize, 1usize, true),
            ("row-12-drop-block", 12usize, 1usize, true),
        ] {
            let proj_slice = &all_proj[p0 * ld..(p0 + n) * ld];
            let proj = ctx.upload(&f32_bytes(proj_slice)).expect("proj");
            let query = ctx.allocate(n * hq * hd * 4).expect("query");
            let attended = ctx.allocate(n * hq * hd * 4).expect("attended");
            let idx_queries = ctx
                .allocate(n * idx_heads * idx_dim * 4)
                .expect("idx_queries");
            let scores = ctx.allocate(n * cap_blocks * 4).expect("scores");
            let chosen = ctx
                .upload(&vec![0u8; n * budget_blocks * 4])
                .expect("chosen");
            let part = ctx
                .allocate(n * hq * dims.row_splits * QSA_ATTN_PART_STRIDE * 4)
                .expect("part");
            let pos_buf = ctx.upload(&(p0 as i32).to_le_bytes()).expect("pos");
            let kv_len_buf = ctx
                .upload(&((p0 + 1) as i32).to_le_bytes())
                .expect("kv_len");
            let status_buf = ctx.upload(&0i32.to_le_bytes()).expect("status");

            let at = if use_row {
                At::Row {
                    pos: pos_buf.range(0, 4).expect("pos range"),
                    kv_len: kv_len_buf.range(0, 4).expect("kv_len range"),
                    status: status_buf.range(0, 4).expect("status range"),
                }
            } else {
                At::Chunk { p0, sm_count: 1 }
            };
            let read = IndexerRead::<Metal> {
                cache: IndexerCache {
                    spec,
                    keys: &keys_buf,
                    rings: &rings_buf,
                    ring_off: 0,
                },
                budget_blocks,
                q_norm: idx_q_norm.range(0, idx_dim * 4).expect("iqn"),
                k_norm: idx_k_norm.range(0, idx_dim * 4).expect("ikn"),
                queries: idx_queries
                    .range(0, n * idx_heads * idx_dim * 4)
                    .expect("iq"),
                scores: scores.range(0, n * cap_blocks * 4).expect("sc"),
                chosen: chosen.range(0, n * budget_blocks * 4).expect("ch"),
            };
            let cache = Cache::<Metal> {
                slot: 0,
                k: &k_cache,
                v: &v_cache,
                rows: cache_rows,
                window: None,
                ring: 0,
            };
            Metal::sparse_attend(
                &io,
                dims,
                idx_dims,
                read,
                cache,
                ld,
                n,
                at,
                proj.range(0, proj_slice.len() * 4).expect("proj range"),
                Some((
                    q_norm.range(0, hd * 4).expect("qn"),
                    k_norm.range(0, hd * 4).expect("kn"),
                )),
                inv_freq.range(0, inv_freq_vals.len() * 4).expect("inv"),
                query.range(0, n * hq * hd * 4).expect("q range"),
                &part,
                attended.range(0, n * hq * hd * 4).expect("att range"),
            )
            .expect("sparse_attend");
            frame.drain().expect("drain sparse_attend");
            if use_row {
                assert_eq!(read_i32(&status_buf, 1)[0], 0, "{tag} {phase} status");
            }

            let apply_rope = |vec: &mut [f32], pos: usize| {
                for j in 0..half_rot {
                    let (sn, cs) = (pos as f64 * f64::from(inv_freq_vals[j])).sin_cos();
                    let a = f64::from(vec[j]);
                    let b = f64::from(vec[j + half_rot]);
                    vec[j] = (a * cs - b * sn) as f32;
                    vec[j + half_rot] = (a * sn + b * cs) as f32;
                }
            };
            let key_col = idx_col_off + idx_q_cols;
            let last_end = p0 + n;
            for (b, key_dst) in keys_ref
                .iter_mut()
                .enumerate()
                .take(cap_blocks)
                .skip(p0 / ratio)
            {
                if (b + 1) * ratio > last_end {
                    break;
                }
                let mut pooled = vec![0.0f32; idx_dim];
                for r in 0..ratio {
                    let p = b * ratio + r;
                    for (d, slot) in pooled.iter_mut().enumerate() {
                        let raw = if p >= p0 {
                            proj_slice[(p - p0) * ld + key_col + d]
                        } else {
                            ring_ref[(p % ratio) * idx_dim + d]
                        };
                        *slot += raw / ratio as f32;
                    }
                }
                let k_normed = centered_rms_rope_f64(
                    &pooled,
                    &idx_k_norm_vals,
                    eps,
                    rot_dims,
                    &inv_freq_vals,
                    b * ratio,
                );
                *key_dst = match format {
                    QsaIndexFormat::F32 => k_normed,
                    QsaIndexFormat::Int8G32 => round_trip_int8g32(&k_normed),
                };
            }
            for t in n.saturating_sub(ratio)..n {
                let slot = (p0 + t) % ratio;
                ring_ref[slot * idx_dim..(slot + 1) * idx_dim]
                    .copy_from_slice(&proj_slice[t * ld + key_col..t * ld + key_col + idx_dim]);
            }

            let got_chosen = read_i32(&chosen, n * budget_blocks);
            let got_attended = read_f32(&attended, n * hq * hd);
            let mut want_attended = vec![0.0f32; n * hq * hd];
            for t in 0..n {
                let pos = p0 + t;
                let row = &proj_slice[t * ld..(t + 1) * ld];
                for kh in 0..hkv {
                    let mut k_h = cpu_rms_norm(
                        &row[q_rows + kh * hd..q_rows + (kh + 1) * hd],
                        &k_norm_vals,
                        eps,
                    );
                    apply_rope(&mut k_h, pos);
                    let v_h = &row[q_rows + kv_rows + kh * hd..q_rows + kv_rows + (kh + 1) * hd];
                    for d in 0..hd {
                        k_ref[pos][kh * hd + d] = f64::from(f16::from_f32(k_h[d]).to_f32());
                        v_ref[pos][kh * hd + d] = f64::from(f16::from_f32(v_h[d]).to_f32());
                    }
                }
                let blocks_done = (pos + 1) / ratio;
                let take = blocks_done.min(budget_blocks);
                let mut iq = Vec::with_capacity(idx_heads * idx_dim);
                for ih in 0..idx_heads {
                    let s = idx_col_off + ih * idx_dim;
                    iq.extend(centered_rms_rope_f64(
                        &row[s..s + idx_dim],
                        &idx_q_norm_vals,
                        eps,
                        rot_dims,
                        &inv_freq_vals,
                        pos,
                    ));
                }
                let mut row_scores = vec![0.0f32; blocks_done];
                for (b, dst) in row_scores.iter_mut().enumerate() {
                    let mut total = 0.0f64;
                    for ih in 0..idx_heads {
                        let qh = &iq[ih * idx_dim..(ih + 1) * idx_dim];
                        let dot: f64 = qh
                            .iter()
                            .zip(&keys_ref[b])
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        total += dot.max(0.0);
                    }
                    *dst = total as f32;
                }
                let want_blocks = unsigned_select_ref(&row_scores, take);
                assert_eq!(
                    &got_chosen[t * budget_blocks..t * budget_blocks + take],
                    want_blocks.as_slice(),
                    "{tag} {phase} t={t} chosen blocks"
                );
                let mut attend_rows = Vec::with_capacity(take * ratio + ratio);
                for &b in &want_blocks {
                    for r in 0..ratio {
                        attend_rows.push(b as usize * ratio + r);
                    }
                }
                for r in (blocks_done * ratio)..=pos {
                    attend_rows.push(r);
                }
                for h in 0..hq {
                    let mut q_h =
                        cpu_rms_norm(&row[h * 2 * hd..h * 2 * hd + hd], &q_norm_vals, eps);
                    apply_rope(&mut q_h, pos);
                    let kh = h / group;
                    let attn_scores: Vec<f64> = attend_rows
                        .iter()
                        .map(|&r| {
                            let dot: f64 = q_h
                                .iter()
                                .zip(&k_ref[r][kh * hd..(kh + 1) * hd])
                                .map(|(&a, &b)| f64::from(a) * b)
                                .sum();
                            dot * f64::from(scale)
                        })
                        .collect();
                    let peak = attn_scores
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = attn_scores.iter().map(|&s| (s - peak).exp()).collect();
                    let mass: f64 = weights.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (w, &r) in weights.iter().zip(&attend_rows) {
                            acc += (w / mass) * v_ref[r][kh * hd + d];
                        }
                        let gate = sigmoid_f64(f64::from(row[h * 2 * hd + hd + d]));
                        want_attended[(t * hq + h) * hd + d] = (acc * gate) as f32;
                    }
                }
            }
            assert_f32_close(
                &format!("{tag} {phase} attended"),
                &got_attended,
                &want_attended,
                2e-3,
            );
        }
    }
}

fn zero_centered_rms_f64(x: &[f32], weight: &[f32], eps: f32) -> Vec<f64> {
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let denom = (sum_sq / x.len() as f64 + f64::from(eps)).sqrt();
    x.iter()
        .zip(weight)
        .map(|(&v, &w)| f64::from(v) * (1.0 + f64::from(w)) / denom)
        .collect()
}

#[test]
fn metal_ngram_block_project_and_fold_match_host_iq4_nl_160() {
    use super::input_rows::MetalNgramBlock;
    use crate::weights::GgufType;

    let (branches, hidden, row_dim, row_bytes, rows_per_token) =
        (4usize, 32usize, 160usize, 90usize, 2usize);
    let (conv_kernel, ngram, n) = (4usize, 2usize, 3usize);
    let (eps, scale) = (1e-6f32, 0.5f32);
    let width = branches * hidden;
    let embed = rows_per_token * row_dim;
    let taps = conv_kernel - 1;
    let ring_stride = taps * ngram;
    let ring_len = width * ring_stride;
    let rows_count = n * rows_per_token;

    // Build deterministic IQ4_NL raw rows (head_dim = 160 -> 5 blocks * 18 bytes = 90 bytes/row).
    let mut state = 0x5d20_1601u32;
    let mut next_f32 = |amp: f32| -> f32 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 16) as f32 / 32767.5 - 1.0) * amp
    };
    let mut raw = Vec::with_capacity(rows_count * row_bytes);
    for _ in 0..(rows_count * row_dim / 32) {
        let d = 0.04 + next_f32(0.03).abs();
        raw.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for _ in 0..16 {
            let low = (next_f32(7.0).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            let high = (next_f32(7.0).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            raw.push(low | (high << 4));
        }
    }
    let decoded_rows: Vec<f32> = dequantize(GgufType::Iq4Nl, &raw)
        .expect("dequantize iq4_nl")
        .into_iter()
        .map(|v| v * scale)
        .collect();

    let (key_b, key_f) = f16_vec(&pseudo_vec(width * embed, 0x5d20_0002, 0.12));
    let (val_b, val_f) = f16_vec(&pseudo_vec(hidden * embed, 0x5d20_0003, 0.12));
    let norm_key = pseudo_vec(width, 0x5d20_0004, 0.25);
    let norm_query = pseudo_vec(width, 0x5d20_0005, 0.25);
    let norm_conv = pseudo_vec(width, 0x5d20_0006, 0.25);
    let conv = pseudo_vec(width * conv_kernel, 0x5d20_0007, 0.5);
    let cur_vals = pseudo_vec(n * width, 0x5d20_0008, 1.0);
    let init_ring = pseudo_vec(ring_len, 0x5d20_0009, 0.6);

    let ctx = MetalContext::new().expect("Metal device");
    let frame = MetalFrame::new(ctx.frame());
    let key_buf = ctx.upload(&key_b).expect("key");
    let val_buf = ctx.upload(&val_b).expect("value");
    let nk_buf = ctx.upload(&f32_bytes(&norm_key)).expect("norm_key");
    let nq_buf = ctx.upload(&f32_bytes(&norm_query)).expect("norm_query");
    let nc_buf = ctx.upload(&f32_bytes(&norm_conv)).expect("norm_conv");
    let conv_buf = ctx.upload(&f32_bytes(&conv)).expect("conv");
    let raw_buf = ctx.upload(&raw).expect("raw");
    let rows_buf = ctx.allocate(n * embed * 4).expect("rows");
    let keys_buf = ctx.allocate(n * width * 4).expect("keys");
    let proj_buf = ctx.allocate(n * hidden * 4).expect("projected");
    let gated_buf = ctx.allocate(width * 4).expect("gated");
    let normed_buf = ctx.allocate(width * 4).expect("normed");
    let update_buf = ctx.allocate(n * width * 4).expect("update");
    let ring_buf = ctx.upload(&f32_bytes(&init_ring)).expect("ring");
    let cur_buf = ctx.upload(&f32_bytes(&cur_vals)).expect("cur");
    let next_buf = ctx.allocate(n * width * 4).expect("next");

    let mut block = MetalNgramBlock {
        branches,
        hidden,
        embed,
        rows_per_token,
        row_dim,
        row_bytes,
        conv_kernel,
        ngram,
        eps,
        scale,
        dtype: DenseDtype::F16,
        key: key_buf.range(0, key_b.len()).expect("key range"),
        value: val_buf.range(0, val_b.len()).expect("val range"),
        norm_key: nk_buf.range(0, width * 4).expect("nk range"),
        norm_query: nq_buf.range(0, width * 4).expect("nq range"),
        norm_conv: nc_buf.range(0, width * 4).expect("nc range"),
        conv: conv_buf.range(0, conv.len() * 4).expect("conv range"),
        raw: raw_buf.range(0, raw.len()).expect("raw range"),
        rows: rows_buf.range(0, n * embed * 4).expect("rows range"),
        keys: keys_buf.range(0, n * width * 4).expect("keys range"),
        projected: proj_buf.range(0, n * hidden * 4).expect("proj range"),
        gated: gated_buf.range(0, width * 4).expect("gated range"),
        normed: normed_buf.range(0, width * 4).expect("normed range"),
        update: update_buf.range(0, n * width * 4).expect("update range"),
        ring: ring_buf.range(0, ring_len * 4).expect("ring range"),
    };
    block.check().expect("block check");
    assert_eq!(block.ring_len().expect("ring_len"), ring_len);
    assert_eq!(block.workspace_bytes(n).expect("workspace_bytes"), 8860);
    // Preflight failure on short `keys` must leave the convolution ring unchanged after drain.
    let orig_keys = block.keys;
    block.keys = keys_buf.range(0, width * 4).expect("short keys range");
    let bad_err = block
        .fold(
            &frame,
            cur_buf.range(0, n * width * 4).expect("cur range"),
            next_buf.range(0, n * width * 4).expect("next range"),
            n,
        )
        .expect_err("short keys must fail preflight");
    block.keys = orig_keys;
    assert!(
        matches!(bad_err, EngError::BadRequest(_)),
        "expected BadRequest, got {bad_err:?}"
    );
    frame.drain().expect("drain empty frame after refused fold");
    assert_f32_close(
        "ring untouched",
        &read_f32(&ring_buf, ring_len),
        &init_ring,
        0.0,
    );

    block.project(&frame, n).expect("project");
    block
        .fold(
            &frame,
            cur_buf.range(0, n * width * 4).expect("cur range"),
            next_buf.range(0, n * width * 4).expect("next range"),
            n,
        )
        .expect("fold");
    frame.drain().expect("drain ngram block");

    let mut ring_ref = init_ring;
    let mut want_next = vec![0.0f32; n * width];
    for t in 0..n {
        let x_row = &decoded_rows[t * embed..(t + 1) * embed];
        let keys_t: Vec<f32> = (0..width)
            .map(|r| {
                key_f[r * embed..(r + 1) * embed]
                    .iter()
                    .zip(x_row)
                    .map(|(&w, &x)| w * f64::from(x))
                    .sum::<f64>() as f32
            })
            .collect();
        let val_t: Vec<f32> = (0..hidden)
            .map(|r| {
                val_f[r * embed..(r + 1) * embed]
                    .iter()
                    .zip(x_row)
                    .map(|(&w, &x)| w * f64::from(x))
                    .sum::<f64>() as f32
            })
            .collect();
        let cur_t = &cur_vals[t * width..(t + 1) * width];
        let mut gated_t = vec![0.0f32; width];
        let mut normed_t = vec![0.0f32; width];
        for b in 0..branches {
            let (lo, hi) = (b * hidden, (b + 1) * hidden);
            let kn = zero_centered_rms_f64(&keys_t[lo..hi], &norm_key[lo..hi], eps);
            let qn = zero_centered_rms_f64(&cur_t[lo..hi], &norm_query[lo..hi], eps);
            let dot: f64 = kn.iter().zip(&qn).map(|(k, q)| k * q).sum();
            let d = dot / (hidden as f64).sqrt();
            let shaped = d.abs().max(1e-6).sqrt().copysign(d);
            let g = sigmoid_f64(shaped);
            let gated_slice: Vec<f32> = val_t.iter().map(|&v| (g * f64::from(v)) as f32).collect();
            gated_t[lo..hi].copy_from_slice(&gated_slice);
            let n_slice = zero_centered_rms_f64(&gated_slice, &norm_conv[lo..hi], eps);
            for (dst, val) in normed_t[lo..hi].iter_mut().zip(n_slice) {
                *dst = val as f32;
            }
        }
        for c in 0..width {
            let kernel = &conv[c * conv_kernel..(c + 1) * conv_kernel];
            let slot = &mut ring_ref[c * ring_stride..(c + 1) * ring_stride];
            let mut acc = f64::from(kernel[taps]) * f64::from(normed_t[c]);
            for (k, &w) in kernel[..taps].iter().enumerate() {
                acc += f64::from(w) * f64::from(slot[k * ngram]);
            }
            let upd = f64::from(gated_t[c]) + acc * sigmoid_f64(acc);
            want_next[t * width + c] = (f64::from(cur_t[c]) + upd) as f32;
            slot.copy_within(1..ring_stride, 0);
            slot[ring_stride - 1] = normed_t[c];
        }
    }

    assert_f32_close(
        "ngram next",
        &read_f32(&next_buf, n * width),
        &want_next,
        5e-4,
    );
    assert_f32_close(
        "ngram ring",
        &read_f32(&ring_buf, ring_len),
        &ring_ref,
        5e-4,
    );
}

#[test]
fn metal_ngram_block_fold_multi_ring_matches_independent_and_rejects_hazards() {
    use super::input_rows::MetalNgramBlock;

    let (branches, hidden, row_dim, row_bytes, rows_per_token) =
        (4usize, 32usize, 160usize, 90usize, 2usize);
    let (conv_kernel, ngram, n) = (4usize, 2usize, 3usize);
    let (eps, scale) = (1e-6f32, 0.5f32);
    let width = branches * hidden;
    let embed = rows_per_token * row_dim;
    let ring_len = width * (conv_kernel - 1) * ngram;
    let ring_bytes = ring_len * 4;
    let rows_count = n * rows_per_token;

    let mut state = 0x5d21_1601u32;
    let mut next_f32 = |amp: f32| -> f32 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 16) as f32 / 32767.5 - 1.0) * amp
    };
    let mut raw = Vec::with_capacity(rows_count * row_bytes);
    for _ in 0..(rows_count * row_dim / 32) {
        let d = 0.04 + next_f32(0.03).abs();
        raw.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for _ in 0..16 {
            let low = (next_f32(7.0).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            let high = (next_f32(7.0).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            raw.push(low | (high << 4));
        }
    }

    let (key_b, _) = f16_vec(&pseudo_vec(width * embed, 0x5d21_0002, 0.12));
    let (val_b, _) = f16_vec(&pseudo_vec(hidden * embed, 0x5d21_0003, 0.12));
    let norm_key = pseudo_vec(width, 0x5d21_0004, 0.25);
    let norm_query = pseudo_vec(width, 0x5d21_0005, 0.25);
    let norm_conv = pseudo_vec(width, 0x5d21_0006, 0.25);
    let conv = pseudo_vec(width * conv_kernel, 0x5d21_0007, 0.5);
    let cur_vals = pseudo_vec(n * width, 0x5d21_0008, 1.0);
    let init_rings = [
        pseudo_vec(ring_len, 0x5d21_0010, 0.6),
        pseudo_vec(ring_len, 0x5d21_0011, 0.6),
        pseudo_vec(ring_len, 0x5d21_0012, 0.6),
    ];

    let ctx = MetalContext::new().expect("Metal device");
    let frame = MetalFrame::new(ctx.frame());
    let key_buf = ctx.upload(&key_b).expect("key");
    let val_buf = ctx.upload(&val_b).expect("value");
    let nk_buf = ctx.upload(&f32_bytes(&norm_key)).expect("norm_key");
    let nq_buf = ctx.upload(&f32_bytes(&norm_query)).expect("norm_query");
    let nc_buf = ctx.upload(&f32_bytes(&norm_conv)).expect("norm_conv");
    let conv_buf = ctx.upload(&f32_bytes(&conv)).expect("conv");
    let raw_buf = ctx.upload(&raw).expect("raw");
    let rows_buf = ctx.allocate(n * embed * 4).expect("rows");
    let keys_buf = ctx.allocate(n * width * 4).expect("keys");
    let proj_buf = ctx.allocate(n * hidden * 4).expect("projected");
    let gated_buf = ctx.allocate(width * 4).expect("gated");
    let normed_buf = ctx.allocate(width * 4).expect("normed");
    let update_buf = ctx.allocate(n * width * 4).expect("update");
    let cur_buf = ctx.upload(&f32_bytes(&cur_vals)).expect("cur");
    let next_buf = ctx.allocate(n * width * 4).expect("next");
    let rings: Vec<_> = init_rings
        .iter()
        .map(|v| ctx.upload(&f32_bytes(v)).expect("ring"))
        .collect();
    let ref_rings: Vec<_> = init_rings
        .iter()
        .map(|v| ctx.upload(&f32_bytes(v)).expect("ref ring"))
        .collect();
    let align_buf = ctx.allocate(ring_bytes + 4).expect("align buf");

    let r0 = rings[0].range(0, ring_bytes).expect("r0");
    let r1 = rings[1].range(0, ring_bytes).expect("r1");
    let r2 = rings[2].range(0, ring_bytes).expect("r2");
    let block = MetalNgramBlock {
        branches,
        hidden,
        embed,
        rows_per_token,
        row_dim,
        row_bytes,
        conv_kernel,
        ngram,
        eps,
        scale,
        dtype: DenseDtype::F16,
        key: key_buf.range(0, key_b.len()).expect("key range"),
        value: val_buf.range(0, val_buf.bytes()).expect("val range"),
        norm_key: nk_buf.range(0, width * 4).expect("nk range"),
        norm_query: nq_buf.range(0, width * 4).expect("nq range"),
        norm_conv: nc_buf.range(0, width * 4).expect("nc range"),
        conv: conv_buf.range(0, conv.len() * 4).expect("conv range"),
        raw: raw_buf.range(0, raw.len()).expect("raw range"),
        rows: rows_buf.range(0, n * embed * 4).expect("rows range"),
        keys: keys_buf.range(0, n * width * 4).expect("keys range"),
        projected: proj_buf.range(0, n * hidden * 4).expect("proj range"),
        gated: gated_buf.range(0, width * 4).expect("gated range"),
        normed: normed_buf.range(0, width * 4).expect("normed range"),
        update: update_buf.range(0, n * width * 4).expect("update range"),
        ring: r0,
    };
    let cur_all = cur_buf.range(0, n * width * 4).expect("cur all");
    let next_all = next_buf.range(0, n * width * 4).expect("next all");
    let cur_one = cur_buf.range(0, width * 4).expect("cur one");
    let next_one = next_buf.range(0, width * 4).expect("next one");

    // Pairwise overlapping rings fail closed.
    let err = block
        .fold_multi_ring(&frame, cur_all, next_all, &[r0, r1, r0])
        .expect_err("overlapping rings must fail");
    assert!(matches!(err, EngError::BadRequest(ref msg) if msg.contains("overlap")));
    // Ring overlapping full_next fails closed.
    let err = block
        .fold_multi_ring(&frame, cur_one, r0, &[r0])
        .expect_err("ring overlapping next must fail");
    assert!(matches!(err, EngError::BadRequest(ref msg) if msg.contains("overlap")));
    // Misaligned ring offset fails closed inside validate_fold_ring.
    let bad_align = align_buf.range(2, ring_bytes).expect("misaligned range");
    let err = block
        .fold_multi_ring(&frame, cur_one, next_one, &[bad_align])
        .expect_err("misaligned ring offset must fail");
    assert!(matches!(err, EngError::BadRequest(ref msg) if msg.contains("aligned")));
    // Short cur/next buffers for 3 rings fail closed independently.
    let short_cur = cur_buf.range(0, 2 * width * 4).expect("short cur");
    let short_next = next_buf.range(0, 2 * width * 4).expect("short next");
    let err = block
        .fold_multi_ring(&frame, short_cur, next_all, &[r0, r1, r2])
        .expect_err("short cur must fail");
    assert!(matches!(err, EngError::BadRequest(_)));
    let err = block
        .fold_multi_ring(&frame, cur_all, short_next, &[r0, r1, r2])
        .expect_err("short next must fail");
    assert!(matches!(err, EngError::BadRequest(_)));
    // Rings must stay untouched after all rejected calls.
    for (idx, want) in init_rings.iter().enumerate() {
        assert_f32_close(
            &format!("unchanged ring {idx}"),
            &read_f32(&rings[idx], ring_len),
            want,
            0.0,
        );
    }

    // Batched multi-ring execution must match 3 independent single-token folds.
    block.project(&frame, n).expect("multi project");
    block
        .fold_multi_ring(&frame, cur_all, next_all, &[r0, r1, r2])
        .expect("multi fold");
    frame.drain().expect("drain multi");
    let got_next = read_f32(&next_buf, n * width);
    let mut worst_abs = 0.0f32;

    let one_raw_bytes = rows_per_token * row_bytes;
    let one_next_buf = ctx.allocate(width * 4).expect("one next");
    for (t, ref_ring_buf) in ref_rings.iter().enumerate() {
        let one_block = MetalNgramBlock {
            branches: block.branches,
            hidden: block.hidden,
            embed: block.embed,
            rows_per_token: block.rows_per_token,
            row_dim: block.row_dim,
            row_bytes: block.row_bytes,
            conv_kernel: block.conv_kernel,
            ngram: block.ngram,
            eps: block.eps,
            scale: block.scale,
            dtype: block.dtype,
            key: block.key,
            value: block.value,
            norm_key: block.norm_key,
            norm_query: block.norm_query,
            norm_conv: block.norm_conv,
            conv: block.conv,
            raw: raw_buf
                .range(t * one_raw_bytes, one_raw_bytes)
                .expect("one raw"),
            rows: block.rows,
            keys: block.keys,
            projected: block.projected,
            gated: block.gated,
            normed: block.normed,
            update: block.update,
            ring: ref_ring_buf.range(0, ring_bytes).expect("ref ring range"),
        };
        one_block.project(&frame, 1).expect("solo project");
        one_block
            .fold(
                &frame,
                cur_buf.range(t * width * 4, width * 4).expect("solo cur"),
                one_next_buf.range(0, width * 4).expect("solo next"),
                1,
            )
            .expect("solo fold");
        frame.drain().expect("drain solo");
        let want_row = read_f32(&one_next_buf, width);
        let got_row = &got_next[t * width..(t + 1) * width];
        for (&g, &w) in got_row.iter().zip(&want_row) {
            worst_abs = worst_abs.max((g - w).abs());
        }
        assert_f32_close(
            &format!("multi ring next row {t}"),
            got_row,
            &want_row,
            1e-6,
        );
        let got_ring = read_f32(&rings[t], ring_len);
        let want_ring = read_f32(ref_ring_buf, ring_len);
        for (&g, &w) in got_ring.iter().zip(&want_ring) {
            worst_abs = worst_abs.max((g - w).abs());
        }
        assert_f32_close(
            &format!("multi ring state {t}"),
            &got_ring,
            &want_ring,
            1e-6,
        );
    }
    eprintln!("METAL_NGRAM_MULTI_RING_UNIT max_abs={worst_abs:.6e}");
}
