//! End-to-end Metal device tests for the `family::step` [`Device`] seam: allocation accounting,
//! state reset, shared [`Walk`] over [`Site::Plain`] + [`Forward::Dense`] (single-row `dense_gemv`
//! and multi-row `dense_gemm`), and [`Head::logits`] with softcap.

use half::bf16;

use super::ffn::{self, Join};
use super::head::{Head, HeadWeight};
use super::recipe::{Forward, Layer, Mixer, Model, Site, Walk};
use super::rows::{Metal, Out, Rows, StepIo};
use super::scratch::{Core, Count, OnMetal, Widths};
use super::state::{Slots, State};
use super::walk;
use crate::EngError;
use crate::kernels::metal::{
    DenseDtype, DeviceBuffer as MetalBuffer, MetalContext, MetalFrame, MetalWeights,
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
            mmq_q8: &self.core.product_q8,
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
            mixer: Mixer::Relative { slot: 0 },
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
