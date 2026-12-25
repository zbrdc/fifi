//! Host reference forward pass for MiniCPM5-15B-A2.5B.
//!
//! The F32 graph in the Hugging Face modeling order (transformers 5.25.0,
//! `models/minicpm5_moe/modeling_minicpm5_moe.py`), reading tensors from the checkpoint opener.
//! Every tensor but the routed experts is dequantized whole through `read_f32`. The routed experts
//! stay in their GGUF bytes, and only the selected planes are dequantized. Thus a decode step
//! costs 16 experts per layer instead of a 2 GB layer. Every stage is emitted to a sink in
//! position-major row order, so the parity test in `tests.rs` compares against the Hugging Face
//! dumps stage by stage.
//!
//! Numeric scheme, stated exactly: dot products, the norm sums and the softmax normalizer
//! accumulate in F64 and store F32. The router logits, the RoPE angles and the sigmoid gates
//! follow the modeling code's F32 paths. Every other elementwise fold stays F32. One per-position
//! attention function serves the full forward and the incremental decode, so the two agree bit
//! for bit.
//!
//! This is an oracle, not a serving path: plain scalar loops, no tiling, no kernels. It has a K/V
//! store of its own that is not the shared step state. Production execution rides the shared step.
//! The plan is in `doc/reference/minicpm5-reuse-matrix.md`.

use crate::EngError;
use crate::family::minicpm::minicpm5::{MiniCPM5Model, MiniCPM5Spec};
use crate::weights::{GgufType, dequantize};

/// Receives every stage: its name and its values in position-major row order.
pub type Sink<'a> = &'a mut dyn FnMut(&str, &[f32]);

/// The K and V rows of one layer as the attention reads them: `k[pos * plane..]`
/// holds the position's `kv_heads * head_dim` values after RoPE.
#[derive(Debug, Clone)]
pub struct KV {
    k: Vec<f32>,
    v: Vec<f32>,
    len: usize,
    plane: usize,
}

impl KV {
    /// An empty store for one layer.
    pub fn new(spec: MiniCPM5Spec) -> Self {
        KV {
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
            plane: spec.kv_heads as usize * spec.head_dim as usize,
        }
    }

    /// Rows cached so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn key(&self, pos: usize, head: usize, head_dim: usize) -> &[f32] {
        let at = pos * self.plane + head * head_dim;
        &self.k[at..at + head_dim]
    }

    fn value(&self, pos: usize, head: usize, head_dim: usize) -> &[f32] {
        let at = pos * self.plane + head * head_dim;
        &self.v[at..at + head_dim]
    }

    fn push(&mut self, k: Vec<f32>, v: Vec<f32>) {
        self.k.extend_from_slice(&k);
        self.v.extend_from_slice(&v);
        self.len += 1;
    }
}

/// The full prompt: every layer over every position, then the head. Emits `embd`, every layer stage
/// and `final_norm` and `logits` (one row per position). The Hugging Face kept sets, one row per
/// position and one slice per layer, resolve the router's exact ties (see [`route`]). `None` keeps
/// every choice the reference makes.
pub type Routes<'a> = Option<&'a [Vec<Vec<usize>>]>;

pub fn forward(
    model: &MiniCPM5Model,
    tokens: &[u32],
    sink: Sink,
    hf_routes: Routes,
) -> Result<(), EngError> {
    let spec = model.spec();
    let hidden = spec.hidden as usize;
    let embd = model.read_f32("token_embd.weight")?;
    let rows: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| row(&embd, hidden, t as usize).to_vec())
        .collect();
    emit(sink, "embd", &rows);
    let mut kvs: Vec<KV> = (0..spec.layers).map(|_| KV::new(spec)).collect();
    let rows = layers(model, spec, &rows, &mut kvs, sink, hf_routes, 0)?;
    let norm_w = model.read_f32("output_norm.weight")?;
    let out_w = model.read_f32("output.weight")?;
    head(spec, &rows, &norm_w, &out_w, sink)
}

/// Incremental decode: one token per call, every layer in turn, keeping its own
/// K and V per layer. Each call emits the same stage names as [`forward`] for
/// the one position and returns the position's logits. Holding the embedding and
/// head matrices (about 2 GB dequantized for the published model) keeps a step
/// at one read per layer.
pub struct Decode<'m> {
    model: &'m MiniCPM5Model,
    spec: MiniCPM5Spec,
    kvs: Vec<KV>,
    embd: Vec<f32>,
    norm_w: Vec<f32>,
    out_w: Vec<f32>,
}

impl<'m> Decode<'m> {
    pub fn new(model: &'m MiniCPM5Model) -> Result<Self, EngError> {
        let spec = model.spec();
        Ok(Decode {
            model,
            spec,
            kvs: (0..spec.layers).map(|_| KV::new(spec)).collect(),
            embd: model.read_f32("token_embd.weight")?,
            norm_w: model.read_f32("output_norm.weight")?,
            out_w: model.read_f32("output.weight")?,
        })
    }

    /// Positions cached so far.
    pub fn position(&self) -> usize {
        self.kvs.first().map_or(0, KV::len)
    }

    /// Appends one token and returns its logits.
    pub fn push(
        &mut self,
        token: u32,
        sink: Sink,
        hf_routes: Routes,
    ) -> Result<Vec<f32>, EngError> {
        let spec = self.spec;
        let start = self.position();
        let rows = vec![row(&self.embd, spec.hidden as usize, token as usize).to_vec()];
        emit(sink, "embd", &rows);
        let rows = layers(
            self.model,
            spec,
            &rows,
            &mut self.kvs,
            sink,
            hf_routes,
            start,
        )?;
        let mut logits = None;
        head_capture(spec, &rows, &self.norm_w, &self.out_w, sink, &mut |l| {
            logits = Some(l.to_vec())
        })?;
        Ok(logits.expect("the head reports one position's logits"))
    }
}

/// Every layer over the given rows, each layer appending to its own K and V. The
/// rows start at the layers' current cache length, so the same function serves a
/// whole prompt and a single decode step.
fn layers(
    model: &MiniCPM5Model,
    spec: MiniCPM5Spec,
    rows: &[Vec<f32>],
    kvs: &mut [KV],
    sink: Sink,
    hf_routes: Routes,
    start: usize,
) -> Result<Vec<Vec<f32>>, EngError> {
    let mut rows = rows.to_vec();
    let end = start + rows.len();
    for (layer, kv) in (0..spec.layers).zip(kvs.iter_mut()) {
        let routes = hf_routes
            .map(|r| &r[layer])
            .filter(|r| r.len() >= end)
            .map(|r| r[start..end].as_ref());
        rows = layer_forward(model, spec, layer, &rows, kv, sink, routes)?;
    }
    Ok(rows)
}

/// One decoder layer over the given rows, appending the rows' K and V to `kv`. The layer is
/// pre-norm attention with the output gate, plain residual, pre-norm feed-forward, plain residual.
/// Emits, per layer: `attn_norm`, `q_gate` (the q and gate projections in the modeling code's
/// per-head layout, before RoPE), `k` and `v` (before RoPE), `attn_out` (after the gate,
/// before o_proj), `attn_proj`, `resid_attn`, `ffn_norm`. Then come `ffn_out` for a dense layer,
/// or `router_logits`, `topk_ids`, `topk_weights`, `experts_out`, `shexp_out` and `ffn_out` for a
/// routed layer, and `out`.
pub fn layer_forward(
    model: &MiniCPM5Model,
    spec: MiniCPM5Spec,
    layer: usize,
    input: &[Vec<f32>],
    kv: &mut KV,
    sink: Sink,
    hf_routes: Option<&[Vec<usize>]>,
) -> Result<Vec<Vec<f32>>, EngError> {
    let mut w = LayerWeights::read(model, spec, layer)?;
    let hidden = spec.hidden as usize;
    let head_dim = spec.head_dim as usize;
    let heads = spec.heads as usize;
    let kv_heads = spec.kv_heads as usize;
    let stage = |name: &str| format!("l{layer}.{name}");

    let normed = map_rows(input, |r| rms_norm(r, &w.attn_norm, spec.rms_eps));
    emit(sink, &stage("attn_norm"), &normed);

    // Projections: GGUF keeps the query and the gate as two matrices, the modeling
    // code as one `q_gate_proj` whose per-head rows are the query then the gate.
    let inv_freq = inv_freq(spec.rope_theta, head_dim);
    let mut q_gate = Vec::with_capacity(input.len());
    let mut queries = Vec::with_capacity(input.len());
    let mut gates = Vec::with_capacity(input.len());
    let mut keys = Vec::with_capacity(input.len());
    let mut values = Vec::with_capacity(input.len());
    // The rows start at the cache's current length; read it once, the loop appends.
    let base = kv.len();
    for (i, r) in normed.iter().enumerate() {
        let pos = base + i;
        let mut q = matvec(&w.q, hidden, r);
        let gate = matvec(&w.gate, hidden, r);
        let mut k = matvec(&w.k, hidden, r);
        let v = matvec(&w.v, hidden, r);
        q_gate.push(interleave(&q, &gate, head_dim));
        keys.push(k.clone());
        values.push(v.clone());
        for h in 0..heads {
            rope(&mut q[h * head_dim..(h + 1) * head_dim], pos, &inv_freq);
        }
        for h in 0..kv_heads {
            rope(&mut k[h * head_dim..(h + 1) * head_dim], pos, &inv_freq);
        }
        queries.push(q);
        gates.push(gate);
        kv.push(k, v);
    }
    emit(sink, &stage("q_gate"), &q_gate);
    emit(sink, &stage("k"), &keys);
    emit(sink, &stage("v"), &values);

    let group = heads / kv_heads;
    let mut attn_out = Vec::with_capacity(input.len());
    for (i, q) in queries.iter().enumerate() {
        let pos = kv.len() - input.len() + i;
        let mut out = vec![0f32; heads * head_dim];
        for h in 0..heads {
            let q_h = &q[h * head_dim..(h + 1) * head_dim];
            let (scores, max) = scores(q_h, kv, pos, h / group, head_dim, spec);
            let softmax = softmax(&scores, max);
            let o_h = &mut out[h * head_dim..(h + 1) * head_dim];
            weighted_values(&softmax, kv, h / group, head_dim, o_h);
            let gate_h = &gates[i][h * head_dim..(h + 1) * head_dim];
            for (o, g) in o_h.iter_mut().zip(gate_h) {
                *o *= sigmoid(*g);
            }
        }
        attn_out.push(out);
    }
    emit(sink, &stage("attn_out"), &attn_out);

    let attn_proj: Vec<Vec<f32>> = attn_out
        .iter()
        .map(|a| matvec(&w.o, heads * head_dim, a))
        .collect();
    emit(sink, &stage("attn_proj"), &attn_proj);
    let resid_attn: Vec<Vec<f32>> = input
        .iter()
        .zip(&attn_proj)
        .map(|(r, a)| add(r, a))
        .collect();
    emit(sink, &stage("resid_attn"), &resid_attn);

    let ffn_normed = map_rows(&resid_attn, |r| rms_norm(r, &w.ffn_norm, spec.rms_eps));
    emit(sink, &stage("ffn_norm"), &ffn_normed);
    let ffn_out = match &mut w.ffn {
        Ffn::Dense(dense) => {
            let out = map_rows(&ffn_normed, |r| dense_mlp(dense, r));
            emit(sink, &stage("ffn_out"), &out);
            out
        }
        Ffn::Routed(routed) => {
            let routed = &mut **routed;
            let mut logits = Vec::with_capacity(input.len());
            let mut ids = Vec::with_capacity(input.len());
            let mut weights = Vec::with_capacity(input.len());
            let mut experts_out = Vec::with_capacity(input.len());
            let mut shared_out = Vec::with_capacity(input.len());
            let mut tie_swaps = 0usize;
            for (row, r) in ffn_normed.iter().enumerate() {
                let (logit, id, weight, forced) = route(
                    spec,
                    &routed.router,
                    &routed.bias,
                    r,
                    hf_routes.map(|h| h[row].as_slice()),
                );
                tie_swaps += usize::from(forced);
                logits.push(logit);
                ids.push(id.iter().map(|&e| e as f32).collect());
                weights.push(weight.clone());
                experts_out.push(experts_mlp(spec, routed, r, &id, &weight)?);
                shared_out.push(dense_mlp(&routed.shared, r));
            }
            if tie_swaps > 0 {
                emit(sink, &stage("tie_swaps"), &[vec![tie_swaps as f32]]);
            }
            emit(sink, &stage("router_logits"), &logits);
            emit(sink, &stage("topk_ids"), &ids);
            emit(sink, &stage("topk_weights"), &weights);
            emit(sink, &stage("experts_out"), &experts_out);
            emit(sink, &stage("shexp_out"), &shared_out);
            let out: Vec<Vec<f32>> = experts_out
                .iter()
                .zip(&shared_out)
                .map(|(e, s)| add(e, s))
                .collect();
            emit(sink, &stage("ffn_out"), &out);
            out
        }
    };
    let out: Vec<Vec<f32>> = resid_attn
        .iter()
        .zip(&ffn_out)
        .map(|(r, f)| add(r, f))
        .collect();
    emit(sink, &stage("out"), &out);
    Ok(out)
}

/// The final norm and the head over the given rows. Emits `final_norm` and
/// `logits`.
pub fn head(
    spec: MiniCPM5Spec,
    rows: &[Vec<f32>],
    norm_w: &[f32],
    out_w: &[f32],
    sink: Sink,
) -> Result<(), EngError> {
    head_capture(spec, rows, norm_w, out_w, sink, &mut |_| {})
}

fn head_capture(
    spec: MiniCPM5Spec,
    rows: &[Vec<f32>],
    norm_w: &[f32],
    out_w: &[f32],
    sink: Sink,
    capture: &mut dyn FnMut(&[f32]),
) -> Result<(), EngError> {
    let hidden = spec.hidden as usize;
    let normed = map_rows(rows, |r| rms_norm(r, norm_w, spec.rms_eps));
    emit(sink, "final_norm", &normed);
    let logits: Vec<Vec<f32>> = normed
        .iter()
        .map(|r| {
            let l = matvec(out_w, hidden, r);
            capture(&l);
            l
        })
        .collect();
    emit(sink, "logits", &logits);
    Ok(())
}

/// The router: fp32 logits, sigmoid scores, the correction bias added only for the choice, the kept
/// scores normalized and scaled. The kept expert ids come back ascending, each with its weight,
/// so the expert outputs accumulate in expert order as the modeling code's `index_add_` does. The
/// kept experts of one row in ascending order with their weights. The choice score
/// `sigmoid(logit) + bias` is f32, and the published biases are about 200, where one ulp is 3e-5.
/// Two experts whose exact scores differ by less than that amount tie exactly. Which one is kept is
/// then the tie-break's decision, not the model's (the modeling code's `torch.topk` and this sort
/// differ on such rows). For an `hf` that carries the dump's kept set, and for two sets that differ
/// only within one exact-tie class, the dump's set is used. The row then counts as a forced tie.
/// Any other difference stands.
pub(super) fn route(
    spec: MiniCPM5Spec,
    router: &[f32],
    bias: &[f32],
    x: &[f32],
    hf: Option<&[usize]>,
) -> (Vec<f32>, Vec<usize>, Vec<f32>, bool) {
    let hidden = spec.hidden as usize;
    let experts = spec.experts as usize;
    let logits: Vec<f32> = (0..experts)
        .map(|e| dot(&router[e * hidden..(e + 1) * hidden], x) as f32)
        .collect();
    let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let choice: Vec<f32> = scores.iter().zip(bias).map(|(&s, &b)| s + b).collect();
    let mut order: Vec<usize> = (0..experts).collect();
    order.sort_by(|&a, &b| choice[b].total_cmp(&choice[a]).then(a.cmp(&b)));
    let mut ids: Vec<usize> = order.into_iter().take(spec.experts_used as usize).collect();
    ids.sort_unstable();
    let mut forced = false;
    if let Some(hf) = hf {
        let mut theirs = hf.to_vec();
        theirs.sort_unstable();
        if theirs != ids {
            let differing: Vec<usize> = ids
                .iter()
                .chain(&theirs)
                .filter(|e| theirs.contains(e) != ids.contains(e))
                .copied()
                .collect();
            if differing.iter().all(|&e| choice[e] == choice[differing[0]]) {
                ids = theirs;
                forced = true;
            }
        }
    }
    let sum = ids.iter().map(|&e| scores[e] as f64).sum::<f64>() as f32;
    let weights: Vec<f32> = ids
        .iter()
        .map(|&e| scores[e] / (sum + super::ROUTED_SUM_FLOOR) * spec.routed_scale)
        .collect();
    (logits, ids, weights, forced)
}

/// The routed experts of one row: each selected expert's SwiGLU output scaled by
/// its weight, accumulated in ascending expert order. A layer pass dequantizes
/// each hit expert's three planes once and reuses them for the later rows.
fn experts_mlp(
    spec: MiniCPM5Spec,
    routed: &mut Routed,
    x: &[f32],
    ids: &[usize],
    weights: &[f32],
) -> Result<Vec<f32>, EngError> {
    let hidden = spec.hidden as usize;
    let inter = spec.moe_inter as usize;
    let mut out = vec![0f32; hidden];
    for (&e, &weight) in ids.iter().zip(weights) {
        let [gate_w, up_w, down_w] = match routed.planes.entry(e) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => entry.insert([
                routed.gate.plane(e)?,
                routed.up.plane(e)?,
                routed.down.plane(e)?,
            ]),
        };
        let gate = matvec(gate_w, hidden, x);
        let up = matvec(up_w, hidden, x);
        let h: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
        let y = matvec(down_w, inter, &h);
        for (o, v) in out.iter_mut().zip(y) {
            *o += v * weight;
        }
    }
    Ok(out)
}

/// `down(silu(gate(x)) * up(x))`.
fn dense_mlp(dense: &Dense, x: &[f32]) -> Vec<f32> {
    let inputs = x.len();
    let gate = matvec(&dense.gate, inputs, x);
    let up = matvec(&dense.up, inputs, x);
    let h: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
    matvec(&dense.down, h.len(), &h)
}

/// `y[o] = sum_i w[o * inputs + i] * x[i]`: the GGUF row-major matrix, the F64
/// accumulator, the F32 store.
fn matvec(w: &[f32], inputs: usize, x: &[f32]) -> Vec<f32> {
    w.chunks_exact(inputs)
        .map(|row_| dot(row_, x) as f32)
        .collect()
}

/// Dot products accumulate in F64: the exact value is the better oracle.
fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

/// RMSNorm in F32 as the modeling code writes it: the scale from the F64 mean,
/// `x * r * w` with each product rounded to F32.
fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let r = (1.0 / (mean + f64::from(eps))).sqrt() as f32;
    x.iter().zip(w).map(|(&v, &w)| (v * r) * w).collect()
}

/// The modeling code's inverse frequencies, in its F32 arithmetic.
fn inv_freq(theta: f32, dim: usize) -> Vec<f32> {
    (0..dim / 2)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / dim as f32))
        .collect()
}

/// Rotate-half RoPE on one head: the angle is the F32 product `pos * inv`, the
/// turn is `a * c - b * s` with every product rounded to F32.
fn rope(x: &mut [f32], pos: usize, inv_freq: &[f32]) {
    let half = x.len() / 2;
    for (i, &inv) in inv_freq.iter().enumerate() {
        let angle = pos as f32 * inv;
        let c = angle.cos();
        let s = angle.sin();
        let a = x[i];
        let b = x[half + i];
        x[i] = a * c - b * s;
        x[half + i] = a * s + b * c;
    }
}

/// Attention scores of one query head against keys `0..=pos`, scaled.
fn scores(
    q: &[f32],
    kv: &KV,
    pos: usize,
    kv_head: usize,
    head_dim: usize,
    spec: MiniCPM5Spec,
) -> (Vec<f32>, f32) {
    let scaling = 1.0 / f64::from(spec.head_dim as u32).sqrt();
    let scores: Vec<f32> = (0..=pos)
        .map(|s| (dot(q, kv.key(s, kv_head, head_dim)) * scaling) as f32)
        .collect();
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (scores, max)
}

/// The softmax in F32 with an F64 normalizer.
fn softmax(scores: &[f32], max: f32) -> Vec<f32> {
    let exps: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let sum = exps.iter().map(|e| f64::from(*e)).sum::<f64>() as f32;
    exps.iter().map(|&e| e / sum).collect()
}

/// One query head's attention output before the gate.
fn weighted_values(probs: &[f32], kv: &KV, kv_head: usize, head_dim: usize, out: &mut [f32]) {
    out.fill(0f32);
    for (s, &p) in probs.iter().enumerate() {
        for (o, &v) in out.iter_mut().zip(kv.value(s, kv_head, head_dim)) {
            // F32 accumulate keeps the modeling code's product rounding: the
            // output is `probs @ values` in F32.
            *o += p * v;
        }
    }
}

/// The modeling code's per-head `q_gate_proj` row layout: `head_dim` query
/// values then `head_dim` gate values, head after head.
fn interleave(q: &[f32], gate: &[f32], head_dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; 2 * q.len()];
    for h in 0..q.len() / head_dim {
        let at = h * 2 * head_dim;
        out[at..at + head_dim].copy_from_slice(&q[h * head_dim..(h + 1) * head_dim]);
        out[at + head_dim..at + 2 * head_dim]
            .copy_from_slice(&gate[h * head_dim..(h + 1) * head_dim]);
    }
    out
}

fn row(matrix: &[f32], width: usize, index: usize) -> &[f32] {
    &matrix[index * width..(index + 1) * width]
}

fn map_rows(rows: &[Vec<f32>], f: impl Fn(&[f32]) -> Vec<f32>) -> Vec<Vec<f32>> {
    rows.iter().map(|r| f(r)).collect()
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

fn emit(sink: Sink, name: &str, rows: &[Vec<f32>]) {
    sink(name, &rows.concat());
}

/// `x * sigmoid(x)`. The sigmoid in F64, rounded once.
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + (-f64::from(x)).exp())) as f32
}

/// A routed-expert tensor kept as GGUF bytes: one plane per expert, dequantized
/// on demand through the shared dequantizer.
struct Planes {
    ty: GgufType,
    bytes: Vec<u8>,
    plane_bytes: usize,
}

impl Planes {
    fn read(model: &MiniCPM5Model, name: &str, plane_elems: usize) -> Result<Self, EngError> {
        let (ty, bytes) = model.read_raw(name)?;
        let blocks = plane_elems / ty.block_elems() as usize;
        Ok(Planes {
            ty,
            bytes,
            plane_bytes: blocks * ty.block_bytes() as usize,
        })
    }

    fn plane(&self, expert: usize) -> Result<Vec<f32>, EngError> {
        let at = expert * self.plane_bytes;
        dequantize(self.ty, &self.bytes[at..at + self.plane_bytes])
    }
}

struct Dense {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct Routed {
    router: Vec<f32>,
    bias: Vec<f32>,
    gate: Planes,
    up: Planes,
    down: Planes,
    shared: Dense,
    /// Dequantized `[gate, up, down]` planes of the experts hit so far in this
    /// layer pass.
    planes: std::collections::HashMap<usize, [Vec<f32>; 3]>,
}

enum Ffn {
    Dense(Dense),
    Routed(Box<Routed>),
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    q: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
}

impl LayerWeights {
    fn read(model: &MiniCPM5Model, spec: MiniCPM5Spec, layer: usize) -> Result<Self, EngError> {
        let hidden = spec.hidden as usize;
        let t = |name: &str| model.read_f32(&format!("blk.{layer}.{name}.weight"));
        let ffn = if layer < spec.leading_dense {
            Ffn::Dense(Dense {
                gate: t("ffn_gate")?,
                up: t("ffn_up")?,
                down: t("ffn_down")?,
            })
        } else {
            let plane = spec.moe_inter as usize * hidden;
            Ffn::Routed(Box::new(Routed {
                router: t("ffn_gate_inp")?,
                bias: model.read_f32(&format!("blk.{layer}.exp_probs_b.bias"))?,
                gate: Planes::read(model, &format!("blk.{layer}.ffn_gate_exps.weight"), plane)?,
                up: Planes::read(model, &format!("blk.{layer}.ffn_up_exps.weight"), plane)?,
                down: Planes::read(model, &format!("blk.{layer}.ffn_down_exps.weight"), plane)?,
                shared: Dense {
                    gate: t("ffn_gate_shexp")?,
                    up: t("ffn_up_shexp")?,
                    down: t("ffn_down_shexp")?,
                },
                planes: std::collections::HashMap::new(),
            }))
        };
        Ok(LayerWeights {
            attn_norm: t("attn_norm")?,
            q: t("attn_q")?,
            gate: t("attn_gate")?,
            k: t("attn_k")?,
            v: t("attn_v")?,
            o: t("attn_output")?,
            ffn_norm: t("ffn_norm")?,
            ffn,
        })
    }
}
