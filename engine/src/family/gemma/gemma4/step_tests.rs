//! The gate of the Gemma 4 step: the 31B attention geometry over small widths, checked against
//! a CPU reference of the official math (`GEMMA4_MATH.md`). The exact routes are held to the
//! reference, single rows to chunks, the quantized routes to the reference, and a snapshot to
//! the step it came from. The local ring wraps at row 65 of the 81.

use std::collections::BTreeSet;
use std::rc::Rc;

use super::FAMILY;
use super::gguf::google_31b_inventory;
use super::step::{Attention, CHUNK, Embedding, GemmaDeviceStep, GemmaStep, Geometry};
use crate::EngError;
use crate::family::project::cuda::{CudaWeight, CudaWeights};
use crate::family::step::recipe::Layer;
use crate::family::step::stepper::DeviceStep;
use crate::family::step::tail::{f32_bytes, read_logits_range};
use crate::kernels::cuda::{CudaContext, QuantTensor, device_present};
use crate::weights::GgufType;

const HIDDEN: usize = 256;
const FFN: usize = 512;
const VOCAB: usize = 256;
const WINDOW: usize = 16;
/// A local layer's ring holds `WINDOW + CHUNK - 1` = 79 cells; 128 leaves room on both sides.
const CELLS: usize = 128;
const EPS: f32 = 1e-6;
const SOFTCAP: f32 = 30.0;
/// Every matrix is Q8_0 with the block scale 1/256, which f16 holds exactly: a value is `q / 256`.
const SCALE: f32 = 1.0 / 256.0;
const GOOGLE_LAYERS: usize = 60;
const GOOGLE_CELLS: usize = 262_144;

fn local(heads: usize, kv_heads: usize, head_dim: usize, window: usize) -> Attention {
    Attention {
        heads,
        kv_heads,
        head_dim,
        window: Some(window),
        kv_source: None,
        k_eq_v: false,
    }
}

fn global(heads: usize, kv_heads: usize, head_dim: usize) -> Attention {
    Attention {
        heads,
        kv_heads,
        head_dim,
        window: None,
        kv_source: None,
        k_eq_v: true,
    }
}

fn shared_of(source: &Attention, src_layer: usize) -> Attention {
    Attention {
        kv_source: Some(src_layer),
        ..*source
    }
}

/// The 31B attention geometry (32 query heads; 16 KV heads of 256 every sixth layer is not, 4 of
/// 512 are) over widths that keep every projection on its primary kernel route.
fn geometry() -> Geometry {
    Geometry {
        hidden: HIDDEN,
        ffn: FFN,
        vocab: VOCAB,
        eps: EPS,
        logit_softcap: Some(SOFTCAP),
        ple_dim: None,
        layers: vec![local(32, 16, 256, WINDOW), global(32, 4, 512)],
    }
}

fn google_31b() -> Geometry {
    let layers = (0..GOOGLE_LAYERS)
        .map(|layer| {
            if layer % 6 == 5 {
                global(32, 4, 512)
            } else {
                local(32, 16, 256, 1024)
            }
        })
        .collect();
    Geometry {
        hidden: 5376,
        ffn: 21_504,
        vocab: 262_144,
        eps: 1e-6,
        logit_softcap: Some(30.0),
        ple_dim: None,
        layers,
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % bound
    }

    fn unit(&mut self) -> f64 {
        self.below(1 << 53) as f64 / (1u64 << 53) as f64
    }
}

/// One Q8_0 matrix: `rows` outputs by `k` inputs, each value `SCALE` times -64..=63.
#[derive(Clone)]
struct Dense {
    rows: usize,
    k: usize,
    quants: Vec<i8>,
}

impl Dense {
    fn new(rng: &mut Rng, rows: usize, k: usize) -> Self {
        let quants = (0..rows * k).map(|_| rng.below(128) as i8 - 64).collect();
        Self { rows, k, quants }
    }

    fn value(&self, row: usize, col: usize) -> f64 {
        f64::from(self.quants[row * self.k + col]) * f64::from(SCALE)
    }

    fn rows_f32(&self) -> Vec<f32> {
        (0..self.rows * self.k)
            .map(|i| self.value(i / self.k, i % self.k) as f32)
            .collect()
    }

    /// The GGUF blocks of the row-major matrix: per 32 inputs the f16 block scale, then the quants.
    fn bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.rows * self.k / 32 * 34);
        for block in self.quants.chunks(32) {
            bytes.extend_from_slice(&half::f16::from_f32(SCALE).to_le_bytes());
            bytes.extend(block.iter().map(|q| *q as u8));
        }
        bytes
    }
}

fn push_dense(
    dense: &mut Vec<(String, Dense)>,
    rng: &mut Rng,
    name: String,
    rows: usize,
    k: usize,
) {
    dense.push((name, Dense::new(rng, rows, k)));
}

/// An F32 norm or scale: `gain` times 0.5..1.5.
fn push_norm(
    raw: &mut Vec<(String, Vec<f32>)>,
    rng: &mut Rng,
    name: String,
    width: usize,
    gain: f64,
) {
    let values = (0..width)
        .map(|_| ((0.5 + rng.unit()) * gain) as f32)
        .collect();
    raw.push((name, values));
}

/// Every tensor the recipe names for `geometry()`.
#[derive(Clone)]
struct Fixture {
    dense: Vec<(String, Dense)>,
    raw: Vec<(String, Vec<f32>)>,
}

impl Fixture {
    fn new(seed: u64) -> Self {
        Self::new_for(seed, &geometry())
    }

    fn new_for(seed: u64, geom: &Geometry) -> Self {
        let mut rng = Rng::new(seed);
        let mut fixture = Self {
            dense: Vec::new(),
            raw: Vec::new(),
        };
        for (layer, attn) in geom.layers.iter().enumerate() {
            let blk = format!("blk.{layer}.");
            let (q, kv) = (attn.heads * attn.head_dim, attn.kv_heads * attn.head_dim);
            push_norm(
                &mut fixture.raw,
                &mut rng,
                blk.clone() + "attn_norm.weight",
                HIDDEN,
                1.0,
            );
            push_dense(
                &mut fixture.dense,
                &mut rng,
                blk.clone() + "attn_q.weight",
                q,
                HIDDEN,
            );
            push_norm(
                &mut fixture.raw,
                &mut rng,
                blk.clone() + "attn_q_norm.weight",
                attn.head_dim,
                0.125,
            );
            if attn.kv_source.is_none() {
                push_dense(
                    &mut fixture.dense,
                    &mut rng,
                    blk.clone() + "attn_k.weight",
                    kv,
                    HIDDEN,
                );
                push_norm(
                    &mut fixture.raw,
                    &mut rng,
                    blk.clone() + "attn_k_norm.weight",
                    attn.head_dim,
                    0.125,
                );
                if !attn.k_eq_v {
                    push_dense(
                        &mut fixture.dense,
                        &mut rng,
                        blk.clone() + "attn_v.weight",
                        kv,
                        HIDDEN,
                    );
                }
            }
            push_dense(
                &mut fixture.dense,
                &mut rng,
                blk.clone() + "attn_output.weight",
                HIDDEN,
                q,
            );
            push_norm(
                &mut fixture.raw,
                &mut rng,
                blk.clone() + "post_attention_norm.weight",
                HIDDEN,
                1.0,
            );
            push_norm(
                &mut fixture.raw,
                &mut rng,
                blk.clone() + "ffn_norm.weight",
                HIDDEN,
                1.0,
            );
            push_dense(
                &mut fixture.dense,
                &mut rng,
                blk.clone() + "ffn_gate.weight",
                FFN,
                HIDDEN,
            );
            push_dense(
                &mut fixture.dense,
                &mut rng,
                blk.clone() + "ffn_up.weight",
                FFN,
                HIDDEN,
            );
            push_dense(
                &mut fixture.dense,
                &mut rng,
                blk.clone() + "ffn_down.weight",
                HIDDEN,
                FFN,
            );
            push_norm(
                &mut fixture.raw,
                &mut rng,
                blk.clone() + "post_ffw_norm.weight",
                HIDDEN,
                1.0,
            );
            push_norm(
                &mut fixture.raw,
                &mut rng,
                blk.clone() + "layer_output_scale.weight",
                1,
                1.0,
            );
            if let Some(dim) = geom.ple_dim {
                push_dense(
                    &mut fixture.dense,
                    &mut rng,
                    blk.clone() + "inp_gate.weight",
                    dim,
                    HIDDEN,
                );
                push_dense(
                    &mut fixture.dense,
                    &mut rng,
                    blk.clone() + "proj.weight",
                    HIDDEN,
                    dim,
                );
                push_norm(
                    &mut fixture.raw,
                    &mut rng,
                    blk.clone() + "post_norm.weight",
                    HIDDEN,
                    1.0,
                );
                push_dense(
                    &mut fixture.dense,
                    &mut rng,
                    blk.clone() + "ple_token_embd.weight",
                    VOCAB,
                    dim,
                );
            }
        }
        if let Some(dim) = geom.ple_dim {
            push_dense(
                &mut fixture.dense,
                &mut rng,
                "per_layer_model_proj.weight".to_owned(),
                geom.layers.len() * dim,
                HIDDEN,
            );
            push_norm(
                &mut fixture.raw,
                &mut rng,
                "per_layer_proj_norm.weight".to_owned(),
                dim,
                1.0,
            );
        }
        push_dense(
            &mut fixture.dense,
            &mut rng,
            "token_embd.weight".to_owned(),
            VOCAB,
            HIDDEN,
        );
        push_norm(
            &mut fixture.raw,
            &mut rng,
            "output_norm.weight".to_owned(),
            HIDDEN,
            1.0,
        );
        let table = (0..256).map(|i| if i < 64 { 1.0 } else { 1e30 }).collect();
        fixture.raw.push(("rope_freqs.weight".to_owned(), table));
        fixture
    }

    fn dense(&self, name: &str) -> &Dense {
        &self
            .dense
            .iter()
            .find(|(n, _)| n == name)
            .expect("dense tensor")
            .1
    }

    fn raw(&self, name: &str) -> &[f32] {
        &self
            .raw
            .iter()
            .find(|(n, _)| n == name)
            .expect("raw tensor")
            .1
    }

    fn weights(&self, ctx: &CudaContext) -> CudaWeights {
        let mut weights: Vec<CudaWeight> = Vec::new();
        for (name, dense) in &self.dense {
            let bytes = dense.bytes();
            let mut read = |at: usize, dst: &mut [u8]| -> Result<(), EngError> {
                dst.copy_from_slice(&bytes[at..at + dst.len()]);
                Ok(())
            };
            let tensor = QuantTensor {
                name,
                ty: GgufType::Q80,
                n_rows: dense.rows,
                k: dense.k,
                source_len: bytes.len(),
            };
            let weight = ctx
                .upload_native(tensor, 1 << 20, &mut read)
                .expect("upload a Q8_0 tensor");
            weights.push(CudaWeight::Native {
                name: name.clone(),
                weight,
            });
        }
        for (name, values) in &self.raw {
            let buffer = ctx
                .upload(&f32_bytes(values))
                .expect("upload an F32 tensor");
            weights.push(CudaWeight::Raw {
                name: name.clone(),
                ty: GgufType::F32,
                buffer,
            });
        }
        CudaWeights::from_weights(weights).expect("weight map")
    }

    /// The embedding table `token_embd.weight`, which is also the model's head.
    fn table(&self) -> Table {
        Table(self.dense("token_embd.weight").rows_f32())
    }
}

struct Table(Vec<f32>);

impl Embedding for Table {
    fn vocab(&self) -> usize {
        self.0.len() / HIDDEN
    }

    fn extend_rows(&self, tokens: &[u32], rows: &mut Vec<f32>) -> Result<(), EngError> {
        for token in tokens {
            let at = *token as usize * HIDDEN;
            let row = self.0.get(at..at + HIDDEN).ok_or_else(|| {
                EngError::BadRequest(format!("token {token} is outside the table"))
            })?;
            rows.extend_from_slice(row);
        }
        Ok(())
    }
}

fn rmsnorm(x: &[f64], weight: Option<&[f32]>) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let scale = (mean + f64::from(EPS)).sqrt().recip();
    x.iter()
        .enumerate()
        .map(|(i, v)| v * scale * weight.map_or(1.0, |w| f64::from(w[i])))
        .collect()
}

fn matvec(w: &Dense, x: &[f64]) -> Vec<f64> {
    (0..w.rows)
        .map(|r| (0..w.k).map(|c| w.value(r, c) * x[c]).sum())
        .collect()
}

/// RMS-norms every head of `d` values on its own.
fn heads_norm(values: &[f64], weight: Option<&[f32]>, d: usize) -> Vec<f64> {
    values
        .chunks(d)
        .flat_map(|head| rmsnorm(head, weight))
        .collect()
}

/// The frequencies the rope table encodes: base 1e4 over a local head; base 1e6 over the first
/// 64 pairs of a global head and none after.
fn inv_freq(head_dim: usize, global: bool) -> Vec<f64> {
    (0..head_dim / 2)
        .map(|i| {
            if global && i >= 64 {
                return 0.0;
            }
            let base: f64 = if global { 1e6 } else { 1e4 };
            base.powf(-(2.0 * i as f64) / head_dim as f64)
        })
        .collect()
}

fn rope(head: &mut [f64], pos: usize, inv: &[f64]) {
    let half = head.len() / 2;
    for i in 0..half {
        let angle = pos as f64 * inv[i];
        let (x1, x2) = (head[i], head[i + half]);
        head[i] = x1 * angle.cos() - x2 * angle.sin();
        head[i + half] = x2 * angle.cos() + x1 * angle.sin();
    }
}

fn kv8(x: &[f64]) -> Vec<f64> {
    x.chunks(32).flat_map(kv8_group).collect()
}

/// One int8 group of 32: the scale is the f16 nearest `amax / 127`, each value a code times it.
fn kv8_group(group: &[f64]) -> Vec<f64> {
    let amax = group.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = f64::from(half::f16::from_f32((amax / 127.0) as f32).to_f32());
    group
        .iter()
        .map(|v| {
            if scale == 0.0 {
                0.0
            } else {
                (v / scale).round_ties_even().clamp(-128.0, 127.0) * scale
            }
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn gelu_tanh(t: f64) -> f64 {
    let inner = (2.0 / std::f64::consts::PI).sqrt() * (t + 0.044715 * t * t * t);
    0.5 * t * (1.0 + inner.tanh())
}

/// Softmax attention of every query head over the stored positions its window leaves.
fn attend(
    q: &[f64],
    keys: &[Vec<f64>],
    values: &[Vec<f64>],
    pos: usize,
    attn: &Attention,
) -> Vec<f64> {
    let d = attn.head_dim;
    let group = attn.heads / attn.kv_heads;
    let first = attn.window.map_or(0, |w| pos.saturating_sub(w - 1));
    let mut out = vec![0.0; attn.heads * d];
    for hq in 0..attn.heads {
        let hk = hq / group;
        let qh = &q[hq * d..hq * d + d];
        let scores: Vec<f64> = (first..=pos)
            .map(|p| dot(qh, &keys[p][hk * d..hk * d + d]))
            .collect();
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let total: f64 = exps.iter().sum();
        for (i, weight) in exps.iter().enumerate() {
            let value = &values[first + i][hk * d..hk * d + d];
            for j in 0..d {
                out[hq * d + j] += weight / total * value[j];
            }
        }
    }
    out
}

/// The official math on the fixture's dequantized weights, in f64, with the cache behind the
/// int8 planes.
struct Reference {
    fixture: Fixture,
    layers: Vec<Attention>,
    /// Per layer and position: the stored key and value rows of all KV heads.
    keys: Vec<Vec<Vec<f64>>>,
    values: Vec<Vec<Vec<f64>>>,
    /// Per layer: the attention rows of the last fed row, every query head back to back.
    attended: Vec<Vec<f64>>,
    fed: usize,
}

impl Reference {
    fn new(fixture: Fixture) -> Self {
        Self::new_for(fixture, &geometry())
    }

    fn new_for(fixture: Fixture, geom: &Geometry) -> Self {
        let layers = geom.layers.clone();
        let plane = |attn: &Attention| vec![vec![0.0; attn.kv_heads * attn.head_dim]; CELLS];
        Self {
            keys: layers.iter().map(plane).collect(),
            values: layers.iter().map(plane).collect(),
            attended: layers
                .iter()
                .map(|attn| vec![0.0; attn.heads * attn.head_dim])
                .collect(),
            fixture,
            layers,
            fed: 0,
        }
    }

    /// Feeds embedding rows chunk by chunk; returns the residual of every row after every layer.
    fn feed(&mut self, rows: &[f32]) -> Vec<Vec<f32>> {
        let n = rows.len() / HIDDEN;
        let embed = (HIDDEN as f64).sqrt();
        let mut traces = vec![Vec::new(); self.layers.len()];
        for t in 0..n {
            let pos = self.fed + t;
            let mut x: Vec<f64> = rows[t * HIDDEN..(t + 1) * HIDDEN]
                .iter()
                .map(|v| f64::from(*v) * embed)
                .collect();
            for (layer, trace) in traces.iter_mut().enumerate() {
                x = self.layer(layer, x, pos);
                trace.extend(x.iter().map(|v| *v as f32));
            }
        }
        self.fed += n;
        traces
    }

    fn logits(&self, residual: &[f32]) -> Vec<f32> {
        let x: Vec<f64> = residual.iter().map(|v| f64::from(*v)).collect();
        let h = rmsnorm(&x, Some(self.fixture.raw("output_norm.weight")));
        matvec(self.fixture.dense("token_embd.weight"), &h)
            .into_iter()
            .map(|l| {
                let l = l as f32;
                SOFTCAP * (l / SOFTCAP).tanh()
            })
            .collect()
    }

    fn layer(&mut self, layer: usize, x: Vec<f64>, pos: usize) -> Vec<f64> {
        let f = &self.fixture;
        let attn = &self.layers[layer];
        let blk = format!("blk.{layer}.");
        let name = |suffix: &str| format!("{blk}{suffix}");
        let d = attn.head_dim;
        let xn = rmsnorm(&x, Some(f.raw(&name("attn_norm.weight"))));
        let q = matvec(f.dense(&name("attn_q.weight")), &xn);
        let mut qh = heads_norm(&q, Some(f.raw(&name("attn_q_norm.weight"))), d);
        let inv = inv_freq(d, attn.window.is_none());
        for hq in 0..attn.heads {
            rope(&mut qh[hq * d..hq * d + d], pos, &inv);
        }
        let kv_layer = if let Some(src) = attn.kv_source {
            src
        } else {
            let k = matvec(f.dense(&name("attn_k.weight")), &xn);
            let v = match attn.window {
                Some(_) => matvec(f.dense(&name("attn_v.weight")), &xn),
                None => k.clone(),
            };
            let mut kh = heads_norm(&k, Some(f.raw(&name("attn_k_norm.weight"))), d);
            let vh = heads_norm(&v, None, d);
            for hk in 0..attn.kv_heads {
                rope(&mut kh[hk * d..hk * d + d], pos, &inv);
            }
            self.keys[layer][pos] = kv8(&kh);
            self.values[layer][pos] = kv8(&vh);
            layer
        };
        let attended = attend(&qh, &self.keys[kv_layer], &self.values[kv_layer], pos, attn);
        self.attended[layer].clone_from(&attended);
        let a = matvec(f.dense(&name("attn_output.weight")), &attended);
        let post_a = rmsnorm(&a, Some(f.raw(&name("post_attention_norm.weight"))));
        let x1: Vec<f64> = x.iter().zip(post_a).map(|(v, p)| v + p).collect();
        let x2n = rmsnorm(&x1, Some(f.raw(&name("ffn_norm.weight"))));
        let gate = matvec(f.dense(&name("ffn_gate.weight")), &x2n);
        let up = matvec(f.dense(&name("ffn_up.weight")), &x2n);
        let act: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| gelu_tanh(*g) * u)
            .collect();
        let ff = matvec(f.dense(&name("ffn_down.weight")), &act);
        let post_ff = rmsnorm(&ff, Some(f.raw(&name("post_ffw_norm.weight"))));
        let scale = f64::from(f.raw(&name("layer_output_scale.weight"))[0]);
        x1.iter()
            .zip(post_ff)
            .map(|(v, p)| (v + p) * scale)
            .collect()
    }
}

fn tokens(count: usize) -> Vec<u32> {
    let mut rng = Rng::new(99);
    (0..count).map(|_| rng.below(VOCAB as u64) as u32).collect()
}

/// A fresh device step on the fixture, on the exact routes when `exact`.
fn device(ctx: &Rc<CudaContext>, exact: bool) -> (GemmaDeviceStep<Table>, Fixture) {
    let fixture = Fixture::new(7);
    let step = GemmaStep::new(
        FAMILY,
        Rc::clone(ctx),
        fixture.weights(ctx),
        geometry(),
        CELLS,
    )
    .expect("step");
    step.set_exact(exact);
    let device = GemmaDeviceStep::new(step, fixture.table()).expect("device step");
    (device, fixture)
}

/// The reference run of `tokens` in `chunks`: its state and every layer's residual rows.
fn reference(fixture: &Fixture, tokens: &[u32], chunks: &[usize]) -> (Reference, Vec<Vec<f32>>) {
    let mut reference = Reference::new(fixture.clone());
    let table = fixture.table();
    let mut want = Vec::new();
    let mut pos = 0;
    for &n in chunks {
        let mut rows = Vec::new();
        table
            .extend_rows(&tokens[pos..pos + n], &mut rows)
            .expect("embedding rows");
        want.extend(reference.feed(&rows));
        pos += n;
    }
    (reference, want)
}

/// Feeds `tokens` in `chunks`; returns every layer's residual rows and the last row's logits.
fn feed(
    device: &mut GemmaDeviceStep<Table>,
    tokens: &[u32],
    chunks: &[usize],
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut traces = Vec::new();
    let mut pos = 0;
    for &n in chunks {
        device.step.trace_next(n);
        device
            .feed_rows(&tokens[pos..pos + n], pos)
            .expect("feed a chunk");
        traces.extend(device.step.take_trace().expect("the chunk's trace"));
        pos += n;
    }
    device
        .step
        .head_row(chunks[chunks.len() - 1] - 1)
        .expect("head");
    (traces, logits(device))
}

fn logits(device: &GemmaDeviceStep<Table>) -> Vec<f32> {
    let io = device.shortlist_io().expect("logits buffer");
    read_logits_range(io.stream, io.logits, VOCAB).expect("logits")
}

/// The residual of the last row, the tail of the top layer's trace.
fn last_residual(traces: &[Vec<f32>]) -> &[f32] {
    let top = traces.last().expect("the top layer's trace");
    &top[top.len() - HIDDEN..]
}

/// Fails when some `|actual - want|` is over `abs + rel * max|want|`; prints the largest gap.
fn close(what: &str, actual: &[f32], want: &[f32], abs: f32, rel: f32) {
    assert_eq!(actual.len(), want.len(), "{what}: length");
    let top = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let gap = |a: f32, b: f32| {
        let g = (f64::from(a) - f64::from(b)).abs();
        if g.is_nan() { f64::INFINITY } else { g }
    };
    let (worst, at) = actual
        .iter()
        .zip(want)
        .enumerate()
        .map(|(i, (a, b))| (gap(*a, *b), i))
        .fold(
            (0.0f64, 0),
            |best, here| if here.0 > best.0 { here } else { best },
        );
    let limit = f64::from(abs) + f64::from(rel) * f64::from(top);
    println!(
        "{what}: max gap {worst:e} at {at}; max |want| {:.3e}; limit {limit:e}",
        f64::from(top)
    );
    assert!(
        worst <= limit,
        "{what}: gap {worst:e} at {at} exceeds the limit {limit:e}"
    );
}

/// Prints each residual row's largest gap: row 0 attends to itself alone, so where the gaps
/// start tells a window fault from a projection fault.
fn row_profile(what: &str, actual: &[f32], want: &[f32], limit: f64) {
    let rows: Vec<String> = actual
        .chunks(HIDDEN)
        .zip(want.chunks(HIDDEN))
        .take(24)
        .enumerate()
        .map(|(r, (a, b))| {
            let gap = a
                .iter()
                .zip(b)
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
            format!("{r}:{gap:.2e}")
        })
        .collect();
    println!("{what}: gap by row (limit {limit:.2e}): {}", rows.join(" "));
}

fn close_all(what: &str, actual: &[Vec<f32>], want: &[Vec<f32>], abs: f32, rel: f32) {
    assert_eq!(actual.len(), want.len(), "{what}: trace count");
    for (i, (a, b)) in actual.iter().zip(want).enumerate() {
        let top = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let limit = f64::from(abs) + f64::from(rel) * f64::from(top);
        row_profile(&format!("{what} [{i}]"), a, b, limit);
        close(&format!("{what} [{i}]"), a, b, abs, rel);
    }
}

fn context() -> Option<Rc<CudaContext>> {
    if !device_present("the Gemma 4 step gate") {
        println!("SKIPPED gemma4 step gate: no CUDA device");
        return None;
    }
    Some(Rc::new(CudaContext::new().expect("CUDA context")))
}

#[test]
fn recipe_names_exactly_the_pinned_31b_inventory() {
    let mut inventory: BTreeSet<String> =
        google_31b_inventory().into_iter().map(|t| t.name).collect();
    // 50 local layers of 14 tensors, 10 global layers of 13, and three top-level tensors.
    assert_eq!(inventory.len(), 50 * 14 + 10 * 13 + 3);
    // The head is the tied embedding table: the file has no output tensor.
    let top: BTreeSet<String> = inventory
        .iter()
        .filter(|n| !n.starts_with("blk."))
        .cloned()
        .collect();
    let expected_top: BTreeSet<String> = [
        "output_norm.weight",
        "rope_freqs.weight",
        "token_embd.weight",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(top, expected_top);
    // The layers name neither the table (also the head) nor the final norm.
    for own in ["token_embd.weight", "output_norm.weight"] {
        assert!(inventory.remove(own), "{own}");
    }
    let named: Vec<String> = google_31b()
        .recipe()
        .iter()
        .flat_map(Layer::tensors)
        .collect();
    let unique: BTreeSet<String> = named.iter().cloned().collect();
    assert_eq!(unique, inventory);
    // The only tensor more than one layer names is the rope table every global layer reads.
    assert_eq!(named.len(), inventory.len() - 1 + GOOGLE_LAYERS / 6);
    assert_eq!(
        named.iter().filter(|n| *n == "rope_freqs.weight").count(),
        GOOGLE_LAYERS / 6
    );
}

#[test]
fn the_31b_layout_gives_each_attention_kind_its_own_geometry() {
    let geometry = google_31b();
    let recipe = geometry.recipe();
    let layout = geometry
        .layout(&recipe, GOOGLE_CELLS)
        .expect("the 31B layout");
    let attention = layout.attention();
    assert_eq!(attention.len(), GOOGLE_LAYERS);
    for (layer, visit) in attention.iter().enumerate() {
        let global_layer = layer % 6 == 5;
        assert_eq!(visit.row_shape.heads_kv, if global_layer { 4 } else { 16 });
        assert_eq!(
            visit.row_shape.head_dim,
            if global_layer { 512 } else { 256 }
        );
        let ring = visit.sliding.as_ref();
        assert_eq!(ring.is_some(), !global_layer);
        // A global layer keeps every cell of 4 heads of 512; a local layer only its ring of 16 of 256.
        let cells = ring.map_or(GOOGLE_CELLS, |r| r.ring_capacity);
        assert_eq!(
            cells,
            if global_layer {
                GOOGLE_CELLS
            } else {
                1024 + CHUNK - 1
            }
        );
        assert_eq!(visit.physical_rows, cells);
        assert_eq!(
            visit.k_payload_bytes_per_row,
            visit.row_shape.heads_kv as usize * visit.row_shape.head_dim as usize
        );
        assert_eq!(
            visit.k_scale_bytes_per_row,
            visit.row_shape.heads_kv as usize * (visit.row_shape.head_dim as usize / 32) * 2
        );
    }
    let plane_bytes =
        |layer: usize| attention[layer].k_plane_bytes + attention[layer].v_plane_bytes;
    // The ten global layers keep every cell and hold the bulk of the cache; the fifty local
    // layers keep only their rings.
    assert_eq!(plane_bytes(5), 2 * GOOGLE_CELLS * (2048 + 128));
    assert_eq!(plane_bytes(0), 2 * (1024 + CHUNK - 1) * (4096 + 256));
}

#[test]
fn the_gate_geometry_wraps_its_local_ring() {
    let geometry = geometry();
    let recipe = geometry.recipe();
    let layout = geometry.layout(&recipe, CELLS).expect("the gate layout");
    let attention = layout.attention();
    assert_eq!(attention[0].physical_rows, WINDOW + CHUNK - 1);
    assert_eq!(attention[1].physical_rows, CELLS);
}

#[test]
fn chunks_match_the_reference_on_the_exact_routes() {
    let Some(ctx) = context() else {
        return;
    };
    let chunks = [64, 16, 1];
    let tokens = tokens(81);
    let (mut device, fixture) = device(&ctx, true);
    let (reference, want) = reference(&fixture, &tokens, &chunks);
    let (traces, got) = feed(&mut device, &tokens, &chunks);
    close_all("exact residual", &traces, &want, 2e-2, 1e-3);
    let want_logits = reference.logits(last_residual(&want));
    close("exact logits", &got, &want_logits, 1e-2, 1e-3);
}

#[test]
fn single_rows_match_the_chunks_on_the_exact_routes() {
    let Some(ctx) = context() else {
        return;
    };
    let tokens = tokens(81);
    let (mut by_chunk, _) = device(&ctx, true);
    let (chunk_traces, chunk_logits) = feed(&mut by_chunk, &tokens, &[64, 16, 1]);
    let (mut by_row, _) = device(&ctx, true);
    let (row_traces, row_logits) = feed(&mut by_row, &tokens, &vec![1; 81]);
    // Chunk `c` of `n` rows, layer `l`: the single-row traces of its rows, in order.
    let mut grouped = Vec::new();
    let mut first = 0;
    for n in [64, 16, 1] {
        for layer in 0..2 {
            let mut all = Vec::new();
            for row in first..first + n {
                all.extend_from_slice(&row_traces[row * 2 + layer]);
            }
            grouped.push(all);
        }
        first += n;
    }
    close_all("single-row residual", &grouped, &chunk_traces, 1e-2, 1e-3);
    close("single-row logits", &row_logits, &chunk_logits, 1e-3, 1e-4);
}

#[test]
fn quantized_routes_track_the_reference() {
    let Some(ctx) = context() else {
        return;
    };
    let chunks = [64, 16, 1];
    let tokens = tokens(81);
    let (mut device, fixture) = device(&ctx, false);
    let (reference, want) = reference(&fixture, &tokens, &chunks);
    let (traces, got) = feed(&mut device, &tokens, &chunks);
    close_all("quantized residual", &traces, &want, 0.1, 1e-2);
    let want_logits = reference.logits(last_residual(&want));
    close("quantized logits", &got, &want_logits, 0.1, 2e-2);
}

#[test]
fn a_snapshot_restores_into_a_fresh_step() {
    let Some(ctx) = context() else {
        return;
    };
    let tokens = tokens(82);
    let (mut source, _) = device(&ctx, true);
    feed(&mut source, &tokens[..81], &[64, 16, 1]);
    let snapshot = source
        .export_snapshot(81)
        .expect("export")
        .expect("a snapshot");
    let (mut target, _) = device(&ctx, true);
    target.import_snapshot(&snapshot).expect("import");
    source
        .decode_to_logits(tokens[81], 81)
        .expect("decode on the source");
    let source_logits = logits(&source);
    target
        .decode_to_logits(tokens[81], 81)
        .expect("decode on the target");
    close(
        "restored logits",
        &logits(&target),
        &source_logits,
        1e-4,
        0.0,
    );
    // The cache must be what the snapshot carried: without it the same decode reads empty planes.
    let (mut empty, _) = device(&ctx, true);
    empty
        .decode_to_logits(tokens[81], 81)
        .expect("decode on an empty step");
    assert!(
        logits(&empty)
            .iter()
            .zip(&source_logits)
            .any(|(a, b)| (a - b).abs() > 1e-2),
        "the snapshot must carry the cache"
    );
}

/// The largest `|actual - want|`; infinite on a NaN or a length mismatch.
fn max_gap(actual: &[f32], want: &[f32]) -> f64 {
    if actual.len() != want.len() {
        return f64::INFINITY;
    }
    actual
        .iter()
        .zip(want)
        .map(|(a, b)| {
            let g = (f64::from(*a) - f64::from(*b)).abs();
            if g.is_nan() { f64::INFINITY } else { g }
        })
        .fold(0.0, f64::max)
}

/// Chunks of 1, 2, 3 and 17 rows (17 crosses the decode-append and chunk-append split). Row 0
/// attends to itself alone, so its attention rows are its value row, whatever the window: a gap
/// there is a projection, norm or RoPE fault, and a gap that appears only in later rows is a
/// mask or row-placement fault.
#[test]
fn short_chunks_match_the_reference() {
    let Some(ctx) = context() else {
        return;
    };
    let mut report = Vec::new();
    for n in [1_usize, 2, 3, 17] {
        let tokens = tokens(n);
        let (mut device, fixture) = device(&ctx, true);
        let (reference, want) = reference(&fixture, &tokens, &[n]);
        let (traces, _) = feed(&mut device, &tokens, &[n]);
        let top = reference.layers.last().expect("a top layer");
        let width = top.heads * top.head_dim;
        let rows = device
            .step
            .attended_rows(n * width)
            .expect("attention rows");
        let last = &rows[rows.len() - width..];
        let attended: Vec<f32> = reference.attended[reference.layers.len() - 1]
            .iter()
            .map(|v| *v as f32)
            .collect();
        let attention = max_gap(last, &attended);
        let residual = max_gap(&traces[0], &want[0]);
        let attended_top = attended.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let residual_top = want[0].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "chunk of {n}: status {}, top attention rows of the last row: max gap {attention:e}, \
             layer 0 residual: max gap {residual:e}",
            device.step.status_word().expect("status")
        );
        row_profile(&format!("chunk of {n}, layer 0"), &traces[0], &want[0], 0.0);
        report.push((
            format!("chunk of {n}: top attention rows of the last row"),
            attention,
            2e-2 + 2e-2 * f64::from(attended_top),
        ));
        report.push((
            format!("chunk of {n}: layer 0 residual"),
            residual,
            2e-2 + 1e-3 * f64::from(residual_top),
        ));
    }
    for (what, gap, limit) in &report {
        println!("{what}: max gap {gap:e}, limit {limit:e}");
    }
    let failed: Vec<&str> = report
        .iter()
        .filter(|(_, gap, limit)| gap > limit)
        .map(|(what, _, _)| what.as_str())
        .collect();
    assert!(failed.is_empty(), "over the limit: {failed:?}");
}

/// The Gemma step's multi-row window expression, shared by the sweep and the solo-start arm: a
/// single token through `logits`, a window through `feed_rows` with each row's head read back.
fn gemma_window_rows(
    step: &mut GemmaDeviceStep<Table>,
    tokens: &[u32],
    pos: usize,
) -> Result<Vec<Vec<f32>>, EngError> {
    if tokens.len() < 2 {
        return Ok(vec![step.logits(tokens[0], pos)?]);
    }
    step.feed_rows(tokens, pos)?;
    let io = step.shortlist_io().expect("logits buffer");
    (0..tokens.len())
        .map(|row| {
            step.step.head_row(row)?;
            read_logits_range(io.stream, io.logits, VOCAB)
        })
        .collect()
}

/// The shared window-parity sweep on this family's step (`family::step::window_parity`): the
/// same hashed stream in one-row steps and in windows, every window through the multi-row
/// chunk and each row's head. This step holds chunks to the reference within a tolerance, not
/// to the single rows' bits, so the sweep records: it prints the receipt and, with
/// `FIFI_WINDOW_PARITY_OUT` set, writes `<prefix>.gemma4.json`.
#[test]
fn the_window_parity_sweep_runs_over_the_gemma_step() {
    use crate::family::step::window_parity;

    let Some(ctx) = context() else {
        return;
    };
    let open = || Ok(device(&ctx, false).0);
    let ids = window_parity::hashed_ids(48, VOCAB, 16);
    let (report, rows) = window_parity::sweep(open, gemma_window_rows, &ids, &[1, 2, 4, 8, 9, 16])
        .expect("the sweep runs");
    assert_eq!(report.operation, "gemma4 step");
    assert!(rows.iter().all(|arm| arm.len() == 48));
    for arm in &report.arms {
        println!(
            "gemma4 window parity k={}: difference {:?}",
            arm.k, arm.difference
        );
    }
    if let Ok(prefix) = std::env::var("FIFI_WINDOW_PARITY_OUT") {
        std::fs::write(format!("{prefix}.gemma4.json"), report.to_json()).expect("the receipt");
    }
}

/// The shared solo-start arm on the Gemma step (`window_parity::arm_from`): the first
/// `FIFI_WINDOW_PARITY_SOLO_START` ids one row at a time, then windows of `FIFI_WINDOW_PARITY_SOLO_K`
/// from there, reusing `gemma_window_rows`. Writes `<prefix>.k<k>` + `.ids` for cross-family
/// `row_hash` comparison; the cross-family counterpart of the Qwen and Raon-1 solo-start arms.
#[test]
fn the_gemma_step_windows_from_a_solo_start() {
    use crate::family::step::window_parity;

    let Some(ctx) = context() else {
        return;
    };
    let k: usize = std::env::var("FIFI_WINDOW_PARITY_SOLO_K").map_or(2, |v| v.parse().unwrap());
    let start: usize =
        std::env::var("FIFI_WINDOW_PARITY_SOLO_START").map_or(8, |v| v.parse().unwrap());
    let mut step = device(&ctx, false).0;
    let mut rows_of = gemma_window_rows;
    let ids = window_parity::hashed_ids(48, VOCAB, 16);
    let rows = window_parity::arm_from(&mut step, &mut rows_of, &ids, k, start)
        .expect("the solo-start arm");
    eprintln!(
        "gemma4 window parity k={k} from {start}: {} rows",
        rows.len()
    );
    if let Ok(prefix) = std::env::var("FIFI_WINDOW_PARITY_OUT") {
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        std::fs::write(format!("{prefix}.ids"), bytes).expect("the ids");
        let bytes: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(format!("{prefix}.k{k}"), bytes).expect("the rows");
    }
}

#[test]
fn shared_kv_geometry_validates_sources_and_omits_k_v_tensors() {
    use crate::family::step::recipe::Mixer;
    let l0 = local(32, 16, 256, WINDOW);
    let g1 = global(32, 4, 512);
    let geom = Geometry {
        hidden: HIDDEN,
        ffn: FFN,
        vocab: VOCAB,
        eps: EPS,
        logit_softcap: Some(SOFTCAP),
        ple_dim: None,
        layers: vec![l0, g1, shared_of(&l0, 0), shared_of(&g1, 1)],
    };
    let recipe = geom.recipe();
    let slots: Vec<usize> = recipe
        .iter()
        .map(|l| match l.mixer {
            Mixer::Attend { slot, .. } => slot,
            _ => panic!("expected attention"),
        })
        .collect();
    assert_eq!(slots, [0, 1, 0, 1]);
    let shared_tensors = recipe[2].tensors();
    assert!(!shared_tensors.iter().any(|t| t.ends_with(".attn_k.weight")));
    assert!(
        !shared_tensors
            .iter()
            .any(|t| t.ends_with(".attn_k_norm.weight"))
    );
    assert!(!shared_tensors.iter().any(|t| t.ends_with(".attn_v.weight")));
    let shared_dense = recipe[2].dense_tensors();
    assert!(!shared_dense.iter().any(|t| t.ends_with(".attn_k.weight")));
    assert!(!shared_dense.iter().any(|t| t.ends_with(".attn_v.weight")));
    let layout = geom.layout(&recipe, CELLS).expect("shared layout");
    assert_eq!(layout.attention().len(), 2);

    // Self/forward reference, chained sharing, and mismatched KV geometry are refused.
    for bad_layers in [
        vec![shared_of(&l0, 0)],
        vec![l0, shared_of(&l0, 2), g1],
        vec![l0, shared_of(&l0, 0), shared_of(&l0, 1)],
        vec![l0, shared_of(&g1, 0)],
    ] {
        let bad = Geometry {
            layers: bad_layers,
            ..geom.clone()
        };
        assert!(bad.check(CELLS).is_err());
        assert!(bad.layout(&bad.recipe(), CELLS).is_err());
    }
}

#[test]
fn shared_kv_layers_reuse_physical_planes_and_match_reference() {
    let Some(ctx) = context() else {
        return;
    };
    let l0 = local(32, 16, 256, WINDOW);
    let g1 = global(32, 4, 512);
    let geom = Geometry {
        hidden: HIDDEN,
        ffn: FFN,
        vocab: VOCAB,
        eps: EPS,
        logit_softcap: Some(SOFTCAP),
        ple_dim: None,
        layers: vec![l0, g1, shared_of(&l0, 0), shared_of(&g1, 1)],
    };
    let phys_geom = Geometry {
        layers: vec![l0, g1],
        ..geom.clone()
    };
    let fixture = Fixture::new_for(13, &geom);
    let phys_fixture = Fixture {
        dense: fixture
            .dense
            .iter()
            .filter(|(n, _)| !n.starts_with("blk.2.") && !n.starts_with("blk.3."))
            .cloned()
            .collect(),
        raw: fixture
            .raw
            .iter()
            .filter(|(n, _)| !n.starts_with("blk.2.") && !n.starts_with("blk.3."))
            .cloned()
            .collect(),
    };
    let mut reference = Reference::new_for(fixture.clone(), &geom);
    let mut step = GemmaStep::new(FAMILY, Rc::clone(&ctx), fixture.weights(&ctx), geom, CELLS)
        .expect("shared-kv step");
    let mut phys_step = GemmaStep::new(
        FAMILY,
        Rc::clone(&ctx),
        phys_fixture.weights(&ctx),
        phys_geom,
        CELLS,
    )
    .expect("physical-only step");
    step.set_exact(true);
    phys_step.set_exact(true);
    assert_eq!(step.physical_attention_count(), 2);

    // 20-row chunk exercises `kv8_chunk` (n > MAX_DECODE_ROWS = 16); 1-row decode exercises `kv8_append`.
    let table = fixture.table();
    let ids = tokens(21);
    let mut rows = Vec::new();
    table.extend_rows(&ids[..20], &mut rows).unwrap();
    step.trace_next(20);
    step.run(&rows, 0).expect("prefill chunk");
    phys_step.run(&rows, 0).expect("phys prefill chunk");
    assert_eq!(step.status_word().unwrap(), 0);
    let dev_prefill = step.take_trace().expect("prefill traces");
    let ref_prefill = reference.feed(&rows);
    close_all("shared-kv prefill", &dev_prefill, &ref_prefill, 2e-2, 1e-3);
    assert_eq!(
        step.slot_kv_bytes(0).unwrap(),
        phys_step.slot_kv_bytes(0).unwrap()
    );
    assert_eq!(
        step.slot_kv_bytes(1).unwrap(),
        phys_step.slot_kv_bytes(1).unwrap()
    );

    let mut dec_row = Vec::new();
    table.extend_rows(&ids[20..21], &mut dec_row).unwrap();
    step.trace_next(1);
    step.run(&dec_row, 20).expect("decode step");
    phys_step.run(&dec_row, 20).expect("phys decode step");
    assert_eq!(step.status_word().unwrap(), 0);
    let dev_dec = step.take_trace().expect("decode traces");
    let ref_dec = reference.feed(&dec_row);
    close_all("shared-kv decode", &dev_dec, &ref_dec, 2e-2, 1e-3);
    assert_eq!(
        step.slot_kv_bytes(0).unwrap(),
        phys_step.slot_kv_bytes(0).unwrap()
    );
    assert_eq!(
        step.slot_kv_bytes(1).unwrap(),
        phys_step.slot_kv_bytes(1).unwrap()
    );
    step.head_row(0).expect("head");
    let want_logits = reference.logits(last_residual(&ref_dec));
    let device = GemmaDeviceStep::new(step, table).expect("device step");
    close(
        "shared-kv logits",
        &logits(&device),
        &want_logits,
        1e-2,
        1e-3,
    );
}

#[test]
fn ple_geometry_validates_dim_and_omits_postnorm_scale() {
    use crate::family::step::recipe::Site;
    let l0 = local(32, 16, 256, WINDOW);
    let g1 = Attention {
        k_eq_v: false,
        ..global(32, 4, 512)
    };
    let geom = Geometry {
        hidden: HIDDEN,
        ffn: FFN,
        vocab: VOCAB,
        eps: EPS,
        logit_softcap: Some(SOFTCAP),
        ple_dim: Some(256),
        layers: vec![l0, g1, shared_of(&l0, 0), shared_of(&g1, 1)],
    };
    geom.check(CELLS).expect("valid PLE geometry");
    let recipe = geom.recipe();
    for layer in &recipe {
        assert!(matches!(
            layer.site,
            Site::PostNorm {
                scale: None,
                eps: None,
                ..
            }
        ));
    }
    for bad_dim in [0, 16, 48, 32_800, 65_568] {
        let bad = Geometry {
            ple_dim: Some(bad_dim),
            ..geom.clone()
        };
        assert!(bad.check(CELLS).is_err(), "expected refusal for {bad_dim}");
    }
    let bad_local = Geometry {
        layers: vec![Attention { k_eq_v: true, ..l0 }],
        ..geom
    };
    assert!(
        bad_local.check(CELLS).is_err(),
        "local sliding attention must reject k_eq_v"
    );
}

fn ple_reference_feed(
    reference: &mut Reference,
    geom: &Geometry,
    token_ids: &[u32],
    rows: &[f32],
) -> Vec<Vec<f32>> {
    let ple_dim = geom.ple_dim.expect("ple_dim");
    let f = &reference.fixture;
    let n = token_ids.len();
    let hidden = geom.hidden;
    let embed_scale = (hidden as f64).sqrt();
    let ple_scale = (hidden as f64).recip().sqrt();
    let id_scale = (ple_dim as f64).sqrt();
    let combined_scale = std::f64::consts::SQRT_2.recip();
    let mut xs: Vec<Vec<f64>> = rows
        .chunks_exact(hidden)
        .map(|row| row.iter().map(|v| f64::from(*v) * embed_scale).collect())
        .collect();
    let ple_planes: Vec<Vec<f64>> = xs
        .iter()
        .map(|h1| {
            matvec(f.dense("per_layer_model_proj.weight"), h1)
                .into_iter()
                .map(|v| v * ple_scale)
                .collect()
        })
        .collect();
    let mut traces = Vec::with_capacity(geom.layers.len());
    for layer in 0..geom.layers.len() {
        let attn = &reference.layers[layer];
        let blk = format!("blk.{layer}.");
        let name = |suffix: &str| format!("{blk}{suffix}");
        let d = attn.head_dim;
        let inv = inv_freq(d, attn.window.is_none());
        let mut out_rows = Vec::with_capacity(n * hidden);
        for (t, x) in xs.iter_mut().enumerate() {
            let pos = reference.fed + t;
            let xn = rmsnorm(x, Some(f.raw(&name("attn_norm.weight"))));
            let q = matvec(f.dense(&name("attn_q.weight")), &xn);
            let mut qh = heads_norm(&q, Some(f.raw(&name("attn_q_norm.weight"))), d);
            for hq in 0..attn.heads {
                rope(&mut qh[hq * d..hq * d + d], pos, &inv);
            }
            let kv_layer = if let Some(src) = attn.kv_source {
                src
            } else {
                let k = matvec(f.dense(&name("attn_k.weight")), &xn);
                let v = if attn.k_eq_v {
                    k.clone()
                } else {
                    matvec(f.dense(&name("attn_v.weight")), &xn)
                };
                let mut kh = heads_norm(&k, Some(f.raw(&name("attn_k_norm.weight"))), d);
                let vh = heads_norm(&v, None, d);
                for hk in 0..attn.kv_heads {
                    rope(&mut kh[hk * d..hk * d + d], pos, &inv);
                }
                reference.keys[layer][pos] = kv8(&kh);
                reference.values[layer][pos] = kv8(&vh);
                layer
            };
            let attended = attend(
                &qh,
                &reference.keys[kv_layer],
                &reference.values[kv_layer],
                pos,
                attn,
            );
            let a = matvec(f.dense(&name("attn_output.weight")), &attended);
            let post_a = rmsnorm(&a, Some(f.raw(&name("post_attention_norm.weight"))));
            let x1: Vec<f64> = x.iter().zip(post_a).map(|(v, p)| v + p).collect();
            let x2n = rmsnorm(&x1, Some(f.raw(&name("ffn_norm.weight"))));
            let gate = matvec(f.dense(&name("ffn_gate.weight")), &x2n);
            let up = matvec(f.dense(&name("ffn_up.weight")), &x2n);
            let act: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| gelu_tanh(*g) * u)
                .collect();
            let ff = matvec(f.dense(&name("ffn_down.weight")), &act);
            let post_ff = rmsnorm(&ff, Some(f.raw(&name("post_ffw_norm.weight"))));
            let r2: Vec<f64> = x1.iter().zip(post_ff).map(|(v, p)| v + p).collect();
            let ple_slice = &ple_planes[t][layer * ple_dim..(layer + 1) * ple_dim];
            let ple_nrm = rmsnorm(ple_slice, Some(f.raw("per_layer_proj_norm.weight")));
            let tbl = f.dense(&name("ple_token_embd.weight"));
            let tok = token_ids[t] as usize;
            let ple_mixed: Vec<f64> = ple_nrm
                .iter()
                .enumerate()
                .map(|(c, v)| (v + tbl.value(tok, c) * id_scale) * combined_scale)
                .collect();
            let ple_gate = matvec(f.dense(&name("inp_gate.weight")), &r2);
            let gated: Vec<f64> = ple_gate
                .iter()
                .zip(&ple_mixed)
                .map(|(g, u)| gelu_tanh(*g) * u)
                .collect();
            let proj = matvec(f.dense(&name("proj.weight")), &gated);
            let post_ple = rmsnorm(&proj, Some(f.raw(&name("post_norm.weight"))));
            let scale = f64::from(f.raw(&name("layer_output_scale.weight"))[0]);
            *x = r2
                .iter()
                .zip(post_ple)
                .map(|(v, p)| (v + p) * scale)
                .collect();
            out_rows.extend(x.iter().map(|v| *v as f32));
        }
        traces.push(out_rows);
    }
    reference.fed += n;
    traces
}

#[test]
fn ple_and_shared_kv_match_reference() {
    let Some(ctx) = context() else {
        return;
    };
    let l0 = local(32, 16, 256, WINDOW);
    let g1 = Attention {
        k_eq_v: false,
        ..global(32, 4, 512)
    };
    let geom = Geometry {
        hidden: HIDDEN,
        ffn: FFN,
        vocab: VOCAB,
        eps: EPS,
        logit_softcap: Some(SOFTCAP),
        ple_dim: Some(256),
        layers: vec![l0, g1, shared_of(&l0, 0), shared_of(&g1, 1)],
    };
    let fixture = Fixture::new_for(23, &geom);
    let table = fixture.table();
    let ids = tokens(21);
    let mut prefill_rows = Vec::new();
    table.extend_rows(&ids[..20], &mut prefill_rows).unwrap();
    let mut dec_row = Vec::new();
    table.extend_rows(&ids[20..21], &mut dec_row).unwrap();

    let mut exact_step = GemmaStep::new(
        FAMILY,
        Rc::clone(&ctx),
        fixture.weights(&ctx),
        geom.clone(),
        CELLS,
    )
    .expect("exact PLE step");
    exact_step.set_exact(true);
    assert!(matches!(
        exact_step.run(&prefill_rows, 0),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        exact_step.run_tokens(&ids[..19], &prefill_rows, 0),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        exact_step.run_tokens(&[VOCAB as u32], &dec_row, 0),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        exact_step.run_tokens(&[i32::MAX as u32 + 1], &dec_row, 0),
        Err(EngError::BadRequest(_))
    ));
    assert!(matches!(
        exact_step.run_tokens(&ids[..20], &prefill_rows, CELLS),
        Err(EngError::ContextLimit(_))
    ));
    let mut reference = Reference::new_for(fixture.clone(), &geom);
    exact_step.trace_next(20);
    exact_step
        .run_tokens(&ids[..20], &prefill_rows, 0)
        .expect("exact prefill");
    assert_eq!(exact_step.status_word().unwrap(), 0);
    let dev_prefill = exact_step.take_trace().expect("prefill traces");
    let ref_prefill = ple_reference_feed(&mut reference, &geom, &ids[..20], &prefill_rows);
    close_all(
        "ple shared-kv prefill",
        &dev_prefill,
        &ref_prefill,
        2e-2,
        1e-3,
    );

    exact_step.trace_next(1);
    exact_step
        .run_tokens(&ids[20..21], &dec_row, 20)
        .expect("exact decode");
    assert_eq!(exact_step.status_word().unwrap(), 0);
    let dev_dec = exact_step.take_trace().expect("decode traces");
    let ref_dec = ple_reference_feed(&mut reference, &geom, &ids[20..21], &dec_row);
    close_all("ple shared-kv decode", &dev_dec, &ref_dec, 2e-2, 1e-3);
    exact_step.head_row(0).expect("head");
    let want_logits = reference.logits(last_residual(&ref_dec));
    let exact_dev = GemmaDeviceStep::new(exact_step, fixture.table()).expect("exact device");
    let exact_logits = logits(&exact_dev);
    close(
        "ple shared-kv exact logits",
        &exact_logits,
        &want_logits,
        2e-2,
        2e-3,
    );

    // Quantized path (fused gelu_ffn_q8) via RowsDeviceStep::feed_rows / decode_to_logits.
    let q_step = GemmaStep::new(
        FAMILY,
        Rc::clone(&ctx),
        fixture.weights(&ctx),
        geom.clone(),
        CELLS,
    )
    .expect("quantized PLE step");
    assert_eq!(q_step.kv_prefix(), 2);
    let mut q_dev = GemmaDeviceStep::new(q_step, table).expect("quantized device");
    // Prime `rows = 1` with a full chunk so the refusal check proves `run_chunk_no_logits`
    // actively clears `rows` back to 0 rather than relying on the initial default; then overwrite
    // `0..20` as one chunk so KV bytes match `full_q` chunk-for-chunk.
    crate::family::step::walk::ChunkStep::run_chunk(&mut q_dev, &ids[..1], 0).expect("prime");
    q_dev.feed_rows(&ids[..20], 0).expect("device feed_rows");
    assert!(matches!(
        crate::family::step::walk::ChunkStep::head_row(&q_dev, 0),
        Err(EngError::BadRequest(_))
    ));
    // Tracing bypasses the prefix skip and still records all 4 layers.
    let mut traced_q = GemmaStep::new(
        FAMILY,
        Rc::clone(&ctx),
        fixture.weights(&ctx),
        geom.clone(),
        CELLS,
    )
    .expect("traced quantized PLE step");
    traced_q.trace_next(20);
    traced_q
        .run_tokens_no_logits(&ids[..20], &prefill_rows, 0)
        .expect("traced no-logits prefill");
    assert_eq!(traced_q.take_trace().expect("trace").len(), 4);
    let mut full_q = GemmaStep::new(FAMILY, Rc::clone(&ctx), fixture.weights(&ctx), geom, CELLS)
        .expect("full quantized PLE step");
    full_q
        .run_tokens(&ids[..20], &prefill_rows, 0)
        .expect("full quantized prefill");
    for slot in 0..q_dev.step.physical_attention_count() {
        assert_eq!(
            q_dev.step.slot_kv_bytes(slot).unwrap(),
            full_q.slot_kv_bytes(slot).unwrap(),
            "kv_prefix skip must write bit-identical KV bytes in slot {slot}"
        );
        assert_eq!(
            traced_q.slot_kv_bytes(slot).unwrap(),
            full_q.slot_kv_bytes(slot).unwrap(),
            "traced no-logits prefill must write bit-identical KV bytes in slot {slot}"
        );
    }
    q_dev.decode_to_logits(ids[20], 20).expect("device decode");
    assert_eq!(q_dev.step.status_word().unwrap(), 0);
    close(
        "ple shared-kv quantized logits",
        &logits(&q_dev),
        &want_logits,
        0.1,
        2e-2,
    );
}

#[test]
fn attn_split_tuning_and_part_budget_scale_by_head_count() {
    use crate::capability::tuning::{
        attention_splits, attention_splits_for_heads, attention_splits_tuned_for_heads,
    };
    use crate::family::step::attend::split_partial_bytes;
    // Bolt E4B (8 q heads) and Gemma 4 31B-it (32 q heads) both target 256 blocks / 32.1 MiB on 82 SMs.
    let bolt_tuned = attention_splits_tuned_for_heads(8, 32);
    let g31b_tuned = attention_splits_tuned_for_heads(32, 32);
    assert_eq!(bolt_tuned, 32);
    assert_eq!(g31b_tuned, 8);
    assert_eq!(attention_splits(bolt_tuned, 82), 32);
    assert_eq!(attention_splits(g31b_tuned, 82), 8);
    assert_eq!(attention_splits_for_heads(8, 32, 32), 13);
    assert_eq!(
        split_partial_bytes(CHUNK, 8, bolt_tuned, 512).unwrap(),
        33_685_504
    );
    assert_eq!(
        split_partial_bytes(CHUNK, 32, g31b_tuned, 512).unwrap(),
        33_685_504
    );
    assert!(split_partial_bytes(usize::MAX, 8, 32, 512).is_err());
}

#[test]
fn wide_geometry_selects_uniform_d512_global_layers() {
    use super::step::wide_geometry_for;
    let mk_geom = |layers: Vec<Attention>| Geometry {
        hidden: 256,
        ffn: 512,
        vocab: 1024,
        eps: 1e-6,
        logit_softcap: Some(30.0),
        ple_dim: None,
        layers,
    };
    let local = Attention {
        heads: 8,
        kv_heads: 2,
        head_dim: 256,
        window: Some(512),
        kv_source: None,
        k_eq_v: false,
    };
    let bolt_global = Attention {
        heads: 8,
        kv_heads: 2,
        head_dim: 512,
        window: None,
        kv_source: None,
        k_eq_v: false,
    };
    let g31b_global = Attention {
        heads: 32,
        kv_heads: 4,
        head_dim: 512,
        window: None,
        kv_source: None,
        k_eq_v: true,
    };
    let bolt_wide =
        wide_geometry_for(FAMILY, &mk_geom(vec![local, bolt_global]), 32_767).expect("bolt wide");
    assert_eq!((bolt_wide.n_head, bolt_wide.n_kv_head), (8, 2));
    assert_eq!(bolt_wide.part_bytes().expect("bolt part bytes"), 16_842_752);

    // Gemma 4 31B-it has 32q/4kv (group 8): WideLoad::read calls part_bytes(), which errors and
    // maps to WideGate::Geometry so the step stays on split-KV decode attention.
    let g31b_wide =
        wide_geometry_for(FAMILY, &mk_geom(vec![g31b_global]), 32_767).expect("g31b wide");
    assert!(g31b_wide.part_bytes().is_err());

    assert!(wide_geometry_for(FAMILY, &mk_geom(vec![local]), 32_767).is_none());
    assert!(wide_geometry_for(FAMILY, &mk_geom(vec![bolt_global, g31b_global]), 32_767).is_none());
}

#[test]
fn wide_prefill_matches_row_attention_across_packed_shared_and_bypass_paths() {
    let Some(ctx) = context() else {
        return;
    };
    let g0 = Attention {
        k_eq_v: false,
        ..global(8, 2, 512)
    };
    let geom = Geometry {
        hidden: HIDDEN,
        ffn: FFN,
        vocab: VOCAB,
        eps: EPS,
        logit_softcap: Some(SOFTCAP),
        ple_dim: None,
        layers: vec![g0, shared_of(&g0, 0)],
    };
    let fixture = Fixture::new_for(29, &geom);
    let table = fixture.table();
    let ids = tokens(88);
    let embed_rows = |slice: &[u32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(slice.len() * HIDDEN);
        table.extend_rows(slice, &mut out).expect("embed rows");
        out
    };
    let run_seq = |wide: bool| -> Vec<f32> {
        let mut step = GemmaStep::new(
            FAMILY,
            Rc::clone(&ctx),
            fixture.weights(&ctx),
            geom.clone(),
            160,
        )
        .expect("global d512 step");
        step.set_wide_prefill(wide);
        let b0 = step.wide_prefill_launches();
        // Full 64-row chunk across physical + shared global layers (8 tiles x 2 layers = 16).
        step.run(&embed_rows(&ids[..64]), 0).expect("chunk 64");
        assert_eq!(step.wide_prefill_launches() - b0, if wide { 16 } else { 0 });
        // Non-multiple-of-8 tail at p0 > 0 (ceil(11/8) = 2 tiles x 2 layers = 4).
        let b1 = step.wide_prefill_launches();
        step.run(&embed_rows(&ids[64..75]), 64).expect("tail 11");
        assert_eq!(step.wide_prefill_launches() - b1, if wide { 4 } else { 0 });
        // Single-row decode bypasses wide prefill.
        let b2 = step.wide_prefill_launches();
        step.run(&embed_rows(&ids[75..76]), 75).expect("row 1");
        assert_eq!(step.wide_prefill_launches() - b2, 0);
        // Exact mode bypasses wide prefill even for n > 1.
        step.set_exact(true);
        let b3 = step.wide_prefill_launches();
        step.run(&embed_rows(&ids[76..88]), 76).expect("exact 12");
        assert_eq!(step.wide_prefill_launches() - b3, 0);
        step.head_row(11).expect("head");
        assert_eq!(step.status_word().expect("status"), 0);
        let dev = GemmaDeviceStep::new(step, fixture.table()).expect("device wrapper");
        logits(&dev)
    };
    let row_logits = run_seq(false);
    let wide_logits = run_seq(true);
    close(
        "wide vs row global d512 logits",
        &wide_logits,
        &row_logits,
        5e-2,
        1e-2,
    );
}

#[test]
fn decode_graph_replays_and_matches_eager_across_split_boundary() {
    let Some(ctx) = context() else {
        return;
    };
    let geom = geometry();
    let fixture = Fixture::new_for(31, &geom);
    let table = fixture.table();
    let ids = tokens(132);
    let embed_rows = |slice: &[u32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(slice.len() * HIDDEN);
        table.extend_rows(slice, &mut out).expect("embed rows");
        out
    };
    let run_mode = |graphed: bool| -> (Vec<Vec<f32>>, u64, usize) {
        let mut step = GemmaStep::new(
            FAMILY,
            Rc::clone(&ctx),
            fixture.weights(&ctx),
            geom.clone(),
            160,
        )
        .expect("step");
        if step.attn_splits() <= 1 {
            return (Vec::new(), 0, 0);
        }
        step.set_decode_graph(graphed);
        // Feed 125 rows (64 + 61) eagerly so pos=125..=127 cross into split-KV at pos=128.
        step.run(&embed_rows(&ids[..64]), 0).expect("chunk 64");
        step.run(&embed_rows(&ids[64..125]), 64).expect("chunk 61");
        let mut all = Vec::new();
        for pos in 125..132 {
            step.run(&embed_rows(&ids[pos..pos + 1]), pos)
                .expect("decode row");
            step.head_row(0).expect("head");
            assert_eq!(step.status_word().expect("status"), 0);
            all.push(
                crate::family::step::tail::read_logits_row(
                    step.stream(),
                    &step.core().logits,
                    step.vocab(),
                )
                .expect("logits"),
            );
        }
        (
            all,
            step.decode_graph_replays(),
            step.decode_graph_recorded(),
        )
    };
    let (eager, eager_replays, eager_recorded) = run_mode(false);
    let (graphed, graph_replays, graph_recorded) = run_mode(true);
    if eager.is_empty() {
        return;
    }
    assert_eq!((eager_replays, eager_recorded), (0, 0));
    // pos=125 warms (false,false), 126 captures, 127 replays; 128 warms (false,true),
    // 129 captures, 130 and 131 replay.
    assert_eq!(graph_recorded, 2);
    assert_eq!(graph_replays, 3);
    for (idx, (got, want)) in graphed.iter().zip(&eager).enumerate() {
        assert_eq!(
            max_gap(got, want),
            0.0,
            "decode graph logits drifted from eager at step {idx}"
        );
    }

    // Bypass paths (exact, trace, no-logits, n > 1) never record or replay.
    let mut bypass =
        GemmaStep::new(FAMILY, Rc::clone(&ctx), fixture.weights(&ctx), geom, 160).expect("bypass");
    bypass.set_decode_graph(true);
    bypass.run(&embed_rows(&ids[..4]), 0).expect("n>1");
    bypass.set_exact(true);
    bypass.run(&embed_rows(&ids[4..5]), 4).expect("exact");
    bypass.run(&embed_rows(&ids[5..6]), 5).expect("exact 2");
    bypass.set_exact(false);
    bypass.trace_next(1);
    bypass.run(&embed_rows(&ids[6..7]), 6).expect("trace");
    let _ = bypass.take_trace();
    bypass.trace_next(1);
    bypass.run(&embed_rows(&ids[7..8]), 7).expect("trace 2");
    let _ = bypass.take_trace();
    assert_eq!(
        (
            bypass.decode_graph_recorded(),
            bypass.decode_graph_replays()
        ),
        (0, 0)
    );
}

#[test]
fn decode_graph_replays_from_ids_and_matches_eager() {
    let Some(ctx) = context() else {
        return;
    };
    let l0 = local(32, 16, 256, WINDOW);
    let geom = Geometry {
        hidden: HIDDEN,
        ffn: FFN,
        vocab: VOCAB,
        eps: EPS,
        logit_softcap: Some(SOFTCAP),
        ple_dim: Some(256),
        layers: vec![l0, shared_of(&l0, 0)],
    };
    let fixture = Fixture::new_for(37, &geom);
    let ids = tokens(6);
    let run_mode = |graphed: bool| -> (Vec<Vec<f32>>, u64, usize) {
        let mut step = GemmaStep::new(
            FAMILY,
            Rc::clone(&ctx),
            fixture.weights(&ctx),
            geom.clone(),
            64,
        )
        .expect("ple step");
        step.set_decode_graph(graphed);
        // No-logits single-token call must bypass graph recording.
        step.run_token_ids_no_logits(&ids[..1], 0)
            .expect("no-logits");
        assert_eq!(
            (step.decode_graph_recorded(), step.decode_graph_replays()),
            (0, 0)
        );
        let mut all = Vec::new();
        for pos in 0..5 {
            step.run_token_ids(&ids[pos..pos + 1], pos)
                .expect("from_ids");
            step.head_row(0).expect("head");
            assert_eq!(step.status_word().expect("status"), 0);
            all.push(
                crate::family::step::tail::read_logits_row(
                    step.stream(),
                    &step.core().logits,
                    step.vocab(),
                )
                .expect("logits"),
            );
        }
        (
            all,
            step.decode_graph_replays(),
            step.decode_graph_recorded(),
        )
    };
    let (eager, eager_replays, eager_recorded) = run_mode(false);
    let (graphed, graph_replays, graph_recorded) = run_mode(true);
    assert_eq!((eager_replays, eager_recorded), (0, 0));
    // pos=0 warms (true,false), pos=1 captures, pos=2..=4 replay.
    assert_eq!((graph_recorded, graph_replays), (1, 3));
    for (idx, (got, want)) in graphed.iter().zip(&eager).enumerate() {
        assert_eq!(
            max_gap(got, want),
            0.0,
            "from_ids decode graph logits drifted at pos {idx}"
        );
    }
}

#[test]
fn the_decode_graph_field_precedes_every_buffer_it_bakes_in() {
    let src = include_str!("step.rs");
    let start = src
        .find("pub(crate) struct GemmaStep {")
        .expect("GemmaStep struct");
    let end = src[start..].find("\n}").expect("GemmaStep struct end");
    let body = &src[start..start + end];
    let graph_pos = body.find("decode_graph:").expect("decode_graph field");
    for field in [
        "ctx:",
        "stream:",
        "weights:",
        "core:",
        "state:",
        "params:",
        "ones:",
        "ple:",
        "attn_part:",
        "wide_prefill:",
    ] {
        let pos = body
            .find(field)
            .unwrap_or_else(|| panic!("missing {field}"));
        assert!(
            graph_pos < pos,
            "decode_graph must be declared before {field} so GraphExec drops first"
        );
    }
}
