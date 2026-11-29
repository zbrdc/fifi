//! End-to-end Metal device tests for the `family::step` [`Device`] seam: allocation accounting,
//! state reset, shared [`Walk`] over [`Site::Plain`] + [`Forward::Dense`] (single-row `dense_gemv`
//! and multi-row `dense_gemm`), and [`Head::logits`] with softcap.

use half::bf16;

use super::attend::relative;
use super::conv;
use super::depth::{self, BankMix, BankRead, Depth, DepthSite};
use super::ffn::{self, Join};
use super::head::{Head, HeadWeight};
use super::moe;
use super::recipe::{Forward, Layer, Mixer, Model, Repeat, Site, Walk};
use super::rows::{Metal, Out, Rows, StepIo};
use super::scratch::{Core, Count, OnMetal, Widths};
use super::state::{Slots, State};
use super::walk::{self, Half};
use crate::EngError;
use crate::kernels::metal::{
    DenseDtype, DeviceBuffer as MetalBuffer, MetalContext, MetalFrame, MetalWeights,
    RELATIVE_HEAD_DIM, RELATIVE_PREP_TAPS, RelativeAttentionShape, RelativeKvFormat,
    RelativeLogScale, RelativePrepMath, RelativePrepShape,
};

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
    let slots = Slots {
        delta: 1,
        ring: 32,
        record: 64,
        attend: 1,
        plane: 256,
        rows: 16,
    };

    let count = Count::default();
    let _ = Core::new(&count, widths).expect("count Core");
    let _ = State::new(&count, slots).expect("count State");

    let on_metal = OnMetal(&ctx);
    let core = Core::new(&on_metal, widths).expect("alloc Core on Metal");
    let state = State::new(&on_metal, slots).expect("alloc State on Metal");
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
        let state = State::new(
            &on_metal,
            Slots {
                delta: 0,
                ring: 0,
                record: 0,
                attend: 0,
                plane: 0,
                rows: 16,
            },
        )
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
        walk::visits(&Walk(&model), n, 0, |_, _| Ok(())).expect("shared walk on Metal");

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
        let state = State::new(
            &on_metal,
            Slots {
                delta: 0,
                ring: 0,
                record: 0,
                attend: 0,
                plane: 0,
                rows: 16,
            },
        )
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

        walk::visits(&Walk(&model), n, 0, |_, _| Ok(())).expect("depth walk on Metal");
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
                            bias: side_name.into(),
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
            let state = State::new(
                &on_metal,
                Slots {
                    delta: 0,
                    ring: 0,
                    record: 0,
                    attend: 0,
                    plane: 0,
                    rows: 8,
                },
            )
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

            walk::visits(&Walk(&model), n, 0, |_, _| Ok(())).expect("walk Forward::Routed");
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
