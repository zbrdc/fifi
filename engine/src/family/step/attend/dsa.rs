//! Indexer-scored DeepSeek-style sparse GQA attention (no RoPE, dual LayerNorm indexer).
//!
//! Projects `q`, `k`, `v`, indexer `proj`, and raw indexer `k` from the normed input row. Applies
//! LayerNorm (`dsa_eps`) to the indexer query input and key, then projects `idx_q_b`. Runs
//! [`CudaContext::dsa_attend`] (`dsa_append_score` -> signed radix `qsa_select_signed` ->
//! `dsa_gqa`) per row before projecting `out`.

use super::super::layout::{QsaIndexFormat, QsaIndexerSpec};
use super::super::rows::{Device, Map};
#[cfg(feature = "native-cuda")]
use super::super::rows::{Out, Rows, StepIo};
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::block_ops::BlockOp;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{DeviceBuffer, NativeWeight};

#[cfg(feature = "native-cuda")]
const F32: usize = size_of::<f32>();

/// Tensor names of one DSA sparse-attention layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Names {
    pub(crate) q: String,
    pub(crate) k: String,
    pub(crate) v: String,
    pub(crate) out: String,
    pub(crate) idx_k: String,
    pub(crate) idx_q_b: String,
    pub(crate) idx_proj: String,
    pub(crate) idx_q_norm_w: String,
    pub(crate) idx_q_norm_b: String,
    pub(crate) idx_k_norm_w: String,
    pub(crate) idx_k_norm_b: String,
}

impl Names {
    /// Returns every tensor name owned by this DSA layer in load order.
    pub(crate) fn tensors(&self) -> [&str; 11] {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.out,
            &self.idx_k,
            &self.idx_q_b,
            &self.idx_proj,
            &self.idx_q_norm_w,
            &self.idx_q_norm_b,
            &self.idx_k_norm_w,
            &self.idx_k_norm_b,
        ]
    }

    /// Returns the seven dense projection tensor names of this DSA layer.
    pub(crate) fn dense_tensors(&self) -> [&str; 7] {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.out,
            &self.idx_k,
            &self.idx_q_b,
            &self.idx_proj,
        ]
    }

    /// Returns the four affine LayerNorm parameter names of the DSA indexer.
    pub(crate) fn norm_tensors(&self) -> [&str; 4] {
        [
            &self.idx_q_norm_w,
            &self.idx_q_norm_b,
            &self.idx_k_norm_w,
            &self.idx_k_norm_b,
        ]
    }

    /// Resolves every dense projection and raw LayerNorm tensor of this DSA layer.
    pub(crate) fn check_on<D: Device>(&self, map: &Map<'_, D>) -> Result<(), EngError> {
        for name in self.dense_tensors() {
            map.native(name)?;
        }
        for name in self.norm_tensors() {
            map.raw(name)?;
        }
        Ok(())
    }
}

/// Geometry of one DSA sparse-attention layer.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "wired into Metal DSA step runner in Track 3 Slice 3.4B"
    )
)]
pub(crate) struct Dims {
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) dsa_heads: usize,
    pub(crate) dsa_head_dim: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) dsa_eps: f32,
    pub(crate) max_ctx: usize,
}

impl Dims {
    /// Builds the shared per-token F32 indexer descriptor for this DSA layer.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "wired into Metal DSA step runner in Track 3 Slice 3.4B"
        )
    )]
    pub(crate) fn indexer_spec(&self) -> Result<QsaIndexerSpec, EngError> {
        let idx_dim = u32::try_from(self.dsa_head_dim).map_err(|_| {
            EngError::BadRequest(format!(
                "DSA indexer head dim {} overflows u32",
                self.dsa_head_dim
            ))
        })?;
        QsaIndexerSpec::with_format(1, idx_dim, QsaIndexFormat::F32)
    }
}

/// Per-layer KV and indexer key caches (`[max_ctx, ...]`).
#[cfg(feature = "native-cuda")]
pub(crate) struct Cache<'a> {
    pub(crate) keys: &'a DeviceBuffer,
    pub(crate) values: &'a DeviceBuffer,
    pub(crate) idx_keys: &'a DeviceBuffer,
}

/// Reusable workspace for one chunk of up to `n` rows.
#[cfg(feature = "native-cuda")]
pub(crate) struct Scratch<'a> {
    pub(crate) q: &'a DeviceBuffer,
    pub(crate) k: &'a DeviceBuffer,
    pub(crate) v: &'a DeviceBuffer,
    pub(crate) q_in_norm: &'a DeviceBuffer,
    pub(crate) q_in_norm_q8: &'a DeviceBuffer,
    pub(crate) q_idx: &'a DeviceBuffer,
    pub(crate) w_idx: &'a DeviceBuffer,
    pub(crate) k_raw: &'a DeviceBuffer,
    pub(crate) k_idx: &'a DeviceBuffer,
    pub(crate) attended: &'a DeviceBuffer,
    pub(crate) attended_q8: &'a DeviceBuffer,
    pub(crate) scores: &'a DeviceBuffer,
    pub(crate) selected: &'a DeviceBuffer,
}

#[cfg(feature = "native-cuda")]
fn checked_f32_bytes(label: &str, a: usize, b: usize) -> Result<usize, EngError> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(F32))
        .ok_or_else(|| EngError::BadRequest(format!("{label}: byte count overflows")))
}

#[cfg(feature = "native-cuda")]
struct CheckedWeights<'a> {
    q: &'a NativeWeight,
    k: &'a NativeWeight,
    v: &'a NativeWeight,
    o: &'a NativeWeight,
    ik: &'a NativeWeight,
    iq: &'a NativeWeight,
    ip: &'a NativeWeight,
}

#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "called by CUDA dsa::mix and Metal DSA step runner in Track 3 Slice 3.4B"
    )
)]
pub(crate) fn check_dims(
    family: &str,
    dims: Dims,
    n: usize,
    p0: usize,
) -> Result<(usize, usize, usize), EngError> {
    let q_width = dims.heads.checked_mul(dims.head_dim);
    let kv_width = dims.kv_heads.checked_mul(dims.head_dim);
    let idx_q_width = dims.dsa_heads.checked_mul(dims.dsa_head_dim);
    let end_pos = p0.checked_add(n);
    let (Some(q_width), Some(kv_width), Some(idx_q_width), Some(end_pos)) =
        (q_width, kv_width, idx_q_width, end_pos)
    else {
        return Err(EngError::BadRequest(format!(
            "{family}: DSA dimensions or position overflow"
        )));
    };
    if n == 0
        || !(1..=65_536).contains(&dims.hidden)
        || !(1..=256).contains(&dims.heads)
        || !(1..=256).contains(&dims.kv_heads)
        || !dims.heads.is_multiple_of(dims.kv_heads)
        || !(1..=512).contains(&dims.head_dim)
        || !(1..=64).contains(&dims.dsa_heads)
        || !(1..=512).contains(&dims.dsa_head_dim)
        || !(1..=4_096).contains(&dims.dsa_topk)
        || dims.max_ctx > 1_048_576
        || dims.dsa_topk > dims.max_ctx
        || !dims.dsa_eps.is_finite()
        || dims.dsa_eps <= 0.0
        || end_pos > dims.max_ctx
    {
        return Err(EngError::BadRequest(format!(
            "{family}: invalid DSA geometry or position range ({p0}..{end_pos} / {})",
            dims.max_ctx
        )));
    }
    Ok((q_width, kv_width, idx_q_width))
}

#[cfg(feature = "native-cuda")]
fn check_dense_shapes(
    family: &str,
    w: &CheckedWeights<'_>,
    dims: Dims,
    (q_width, kv_width, idx_q_width): (usize, usize, usize),
) -> Result<(), EngError> {
    if [
        (w.q, dims.hidden, q_width),
        (w.k, dims.hidden, kv_width),
        (w.v, dims.hidden, kv_width),
        (w.iq, dims.hidden, idx_q_width),
        (w.ik, dims.hidden, dims.dsa_head_dim),
        (w.ip, dims.hidden, dims.dsa_heads),
        (w.o, q_width, dims.hidden),
    ]
    .iter()
    .any(|&(t, k, rows)| t.k() != k || t.n_rows() != rows)
    {
        return Err(EngError::BadRequest(format!(
            "{family}: DSA weight shapes do not match geometry"
        )));
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn load_checked_weights<'a>(
    io: &StepIo<'a>,
    names: &Names,
    dims: Dims,
    widths: (usize, usize, usize),
) -> Result<CheckedWeights<'a>, EngError> {
    let w = CheckedWeights {
        q: io.native(&names.q)?,
        k: io.native(&names.k)?,
        v: io.native(&names.v)?,
        o: io.native(&names.out)?,
        ik: io.native(&names.idx_k)?,
        iq: io.native(&names.idx_q_b)?,
        ip: io.native(&names.idx_proj)?,
    };
    check_dense_shapes(io.family, &w, dims, widths)?;
    Ok(w)
}

/// Validates DSA geometry, all seven dense projection shapes, and all four raw LayerNorm byte
/// lengths against `map` during model open.
#[cfg(feature = "native-cuda")]
pub(crate) fn validate_layer(
    map: &Map<'_, super::super::rows::Cuda>,
    names: &Names,
    dims: Dims,
) -> Result<(), EngError> {
    let widths = check_dims(map.family, dims, 1, 0)?;
    let w = CheckedWeights {
        q: map.native(&names.q)?,
        k: map.native(&names.k)?,
        v: map.native(&names.v)?,
        o: map.native(&names.out)?,
        ik: map.native(&names.idx_k)?,
        iq: map.native(&names.idx_q_b)?,
        ip: map.native(&names.idx_proj)?,
    };
    check_dense_shapes(map.family, &w, dims, widths)?;
    let h_one_bytes = checked_f32_bytes("dsa hidden row", 1, dims.hidden)?;
    let ik_one_bytes = checked_f32_bytes("dsa idx_k row", 1, dims.dsa_head_dim)?;
    for (name, need) in [
        (&names.idx_q_norm_w, h_one_bytes),
        (&names.idx_q_norm_b, h_one_bytes),
        (&names.idx_k_norm_w, ik_one_bytes),
        (&names.idx_k_norm_b, ik_one_bytes),
    ] {
        let raw = map.raw(name)?;
        if raw.bytes() != need {
            return Err(EngError::BadRequest(format!(
                "{}: norm tensor {name} has {} bytes, expected {need}",
                map.family,
                raw.bytes()
            )));
        }
    }
    Ok(())
}

/// Validates DSA step geometry, F32 KV contract (including per-slot overrides), indexer
/// descriptor, dormant exclusion, context limit, and every `Scoring::Dsa` layer's tensor shapes.
#[cfg(feature = "native-cuda")]
#[allow(clippy::type_complexity)]
pub(crate) fn validate_step(
    shape_dims: [usize; 4],
    layers: &[super::super::recipe::Layer],
    map: &Map<'_, super::super::rows::Cuda>,
    kv: (
        Option<crate::family::kv_format::KvPlanePair>,
        Option<&[crate::family::kv_format::KvPlanePair]>,
        crate::family::kv_format::KvTransformMeta,
        Option<QsaIndexerSpec>,
    ),
    dsa_dims: Option<Dims>,
    cache_rows: usize,
    has_dormant: bool,
) -> Result<(), EngError> {
    use super::super::recipe::{Mixer, Scoring};
    use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};

    let family = map.family;
    let [hidden, heads_q, heads_kv, head_dim] = shape_dims;
    let (kv_pair, visit_kv_pairs, kv_transform, indexer) = kv;
    let has_dsa_layer = layers.iter().any(|l| {
        matches!(
            l.mixer,
            Mixer::Attend {
                scoring: Scoring::Dsa(_),
                ..
            }
        )
    });
    if has_dsa_layer && dsa_dims.is_none() {
        return Err(EngError::BadRequest(format!(
            "{family}: Scoring::Dsa layer requires StepExtensions::dsa_dims"
        )));
    }
    let Some(d) = dsa_dims else {
        return Ok(());
    };
    if d.hidden != hidden || d.heads != heads_q || d.kv_heads != heads_kv || d.head_dim != head_dim
    {
        return Err(EngError::BadRequest(format!(
            "{family}: DSA dims ({}, {}, {}, {}) do not match shape ({hidden}, {heads_q}, {heads_kv}, {head_dim})",
            d.hidden, d.heads, d.kv_heads, d.head_dim,
        )));
    }
    let expected_kv = KvPlanePair::uniform(KvFormat::F32, KvTransformMeta::NONE);
    let visit_pairs_ok = visit_kv_pairs.is_none_or(|pairs| {
        layers.iter().all(|l| match &l.mixer {
            Mixer::Attend {
                scoring: Scoring::Dsa(_),
                slot,
            } => pairs.get(*slot).copied() == Some(expected_kv),
            _ => true,
        })
    });
    if kv_pair != Some(expected_kv) || !kv_transform.is_none() || !visit_pairs_ok {
        return Err(EngError::BadRequest(format!(
            "{family}: DSA attention requires F32 KV planes without KV transform"
        )));
    }
    if indexer != Some(d.indexer_spec()?) {
        return Err(EngError::BadRequest(format!(
            "{family}: DSA StepPlanSpec indexer does not match Dims::indexer_spec()"
        )));
    }
    if has_dormant {
        return Err(EngError::BadRequest(format!(
            "{family}: DSA attention does not support dormant KV recall"
        )));
    }
    // `cache_rows == 1` is permitted for VRAM probes; runtime `dsa::mix` enforces `dsa_topk <= max_ctx`.
    if cache_rows > 1_048_576 || (cache_rows != 1 && cache_rows < d.dsa_topk) {
        return Err(EngError::BadRequest(format!(
            "{family}: DSA cache_rows {cache_rows} outside supported range (dsa_topk={})",
            d.dsa_topk
        )));
    }
    for layer in layers {
        if let Mixer::Attend {
            scoring: Scoring::Dsa(names),
            ..
        } = &layer.mixer
        {
            validate_layer(map, names, d)?;
        }
    }
    Ok(())
}

/// Binds shared `LoopStep` state and `LoopArena` Phase `(1, 1)` scratch rows and runs [`mix`].
#[cfg(feature = "native-cuda")]
pub(crate) fn run_step(
    io: &StepIo<'_>,
    names: &Names,
    dsa_dims: Option<Dims>,
    state: &super::super::state::State,
    rows: &super::super::scratch::LoopStepScratch,
    (slot, n, p0, cache_rows): (usize, usize, usize, usize),
) -> Result<(), EngError> {
    let mut dims = dsa_dims.ok_or_else(|| {
        EngError::BadRequest(format!(
            "{}: Scoring::Dsa layer requires StepExtensions::dsa_dims",
            io.family
        ))
    })?;
    let dsa_rows = rows.dsa.as_ref().ok_or_else(|| {
        EngError::BadRequest(format!("{}: LoopStep has no DSA scratch rows", io.family))
    })?;
    dims.max_ctx = cache_rows;
    let keys = state.key_buffer(slot)?;
    let values = state.value_buffer(slot)?.ok_or_else(|| {
        EngError::BadRequest(format!(
            "{}: DSA attention slot {slot} has no value plane",
            io.family
        ))
    })?;
    let idx_keys = state.indexer_key_plane(slot)?;
    let cache = Cache {
        keys,
        values,
        idx_keys,
    };
    let sc = Scratch {
        q: &rows.q_out,
        k: &dsa_rows.k,
        v: &dsa_rows.v,
        q_in_norm: &dsa_rows.q_in_norm,
        q_in_norm_q8: &dsa_rows.q_in_norm_q8,
        q_idx: &dsa_rows.q_idx,
        w_idx: &dsa_rows.w_idx,
        k_raw: &dsa_rows.k_raw,
        k_idx: &dsa_rows.k_idx,
        attended: &rows.attn_out,
        attended_q8: &rows.q8a,
        scores: &dsa_rows.scores,
        selected: &dsa_rows.selected,
    };
    mix(
        io,
        names,
        dims,
        rows.core.normed_rows(),
        cache,
        &sc,
        n,
        p0,
        &rows.core.mix_out,
    )
}

/// Runs DSA sparse attention for `n` rows starting at cache position `p0` and writes `out`.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix(
    io: &StepIo<'_>,
    names: &Names,
    dims: Dims,
    x: Rows<'_>,
    cache: Cache<'_>,
    sc: &Scratch<'_>,
    n: usize,
    p0: usize,
    out: &DeviceBuffer,
) -> Result<(), EngError> {
    let (q_width, kv_width, idx_q_width) = check_dims(io.family, dims, n, p0)?;
    let x_f32 = x.f32.ok_or_else(|| {
        EngError::BadRequest(format!(
            "{}: DSA indexer requires f32 input rows",
            io.family
        ))
    })?;
    let w = load_checked_weights(io, names, dims, (q_width, kv_width, idx_q_width))?;
    let (q_w, k_w, v_w, o_w) = (w.q, w.k, w.v, w.o);
    let (ik_w, iq_w, ip_w) = (w.ik, w.iq, w.ip);
    let hidden_bytes = checked_f32_bytes("dsa hidden", n, dims.hidden)?;
    let h_one_bytes = checked_f32_bytes("dsa hidden row", 1, dims.hidden)?;
    let q_bytes = checked_f32_bytes("dsa q", n, q_width)?;
    let kv_bytes = checked_f32_bytes("dsa kv", n, kv_width)?;
    let iq_bytes = checked_f32_bytes("dsa idx_q", n, idx_q_width)?;
    let ik_one_bytes = checked_f32_bytes("dsa idx_k row", 1, dims.dsa_head_dim)?;
    let ik_bytes = checked_f32_bytes("dsa idx_k", n, dims.dsa_head_dim)?;
    let iw_bytes = checked_f32_bytes("dsa idx_w", n, dims.dsa_heads)?;
    let kc_bytes = checked_f32_bytes("dsa k_cache", dims.max_ctx, kv_width)?;
    let ic_bytes = checked_f32_bytes("dsa idx_cache", dims.max_ctx, dims.dsa_head_dim)?;
    let scores_bytes = checked_f32_bytes("dsa scores", 1, dims.max_ctx)?;
    let sel_bytes = dims
        .dsa_topk
        .checked_mul(size_of::<i32>())
        .ok_or_else(|| EngError::BadRequest("dsa selected: byte count overflows".into()))?;

    let exact_norm = |name: &str, need: usize| -> Result<_, EngError> {
        let raw = io.raw(name)?;
        if raw.bytes() != need {
            return Err(EngError::BadRequest(format!(
                "{}: norm tensor {name} has {} bytes, expected {need}",
                io.family,
                raw.bytes()
            )));
        }
        raw.slice(0, need)
    };
    let (qn_w, qn_b, kn_w, kn_b) = (
        exact_norm(&names.idx_q_norm_w, h_one_bytes)?,
        exact_norm(&names.idx_q_norm_b, h_one_bytes)?,
        exact_norm(&names.idx_k_norm_w, ik_one_bytes)?,
        exact_norm(&names.idx_k_norm_b, ik_one_bytes)?,
    );

    // Pre-validate q8_1 packing and every scratch/cache/output fit before any launch.
    let q_in_rows = Rows::both(sc.q_in_norm_q8, sc.q_in_norm);
    let iq_q8_bytes = if io.reads_q8(iq_w, q_in_rows, n) {
        if !dims.hidden.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "{}: DSA q8_1 idx_q input requires hidden divisible by 32",
                io.family
            )));
        }
        let b = q8_1_bytes(dims.hidden, n)
            .ok_or_else(|| EngError::BadRequest("dsa q_in q8 bytes overflow".into()))?;
        let _ = sc.q_in_norm_q8.range(0, b)?;
        Some(b)
    } else {
        None
    };
    let att_rows = Rows::both(sc.attended_q8, sc.attended);
    let o_q8_bytes = if io.reads_q8(o_w, att_rows, n) {
        if !q_width.is_multiple_of(32) {
            return Err(EngError::BadRequest(format!(
                "{}: DSA q8_1 out input requires q_width divisible by 32",
                io.family
            )));
        }
        let b = q8_1_bytes(q_width, n)
            .ok_or_else(|| EngError::BadRequest("dsa attended q8 bytes overflow".into()))?;
        let _ = sc.attended_q8.range(0, b)?;
        Some(b)
    } else {
        None
    };
    let (kc_r, vc_r, ic_r, sc_r, sel_r) = (
        cache.keys.range(0, kc_bytes)?,
        cache.values.range(0, kc_bytes)?,
        cache.idx_keys.range(0, ic_bytes)?,
        sc.scores.range(0, scores_bytes)?,
        sc.selected.range(0, sel_bytes)?,
    );
    let _ = (
        x_f32.range(0, hidden_bytes)?,
        sc.q.range(0, q_bytes)?,
        sc.k.range(0, kv_bytes)?,
        sc.v.range(0, kv_bytes)?,
        sc.q_in_norm.range(0, hidden_bytes)?,
        sc.q_idx.range(0, iq_bytes)?,
        sc.w_idx.range(0, iw_bytes)?,
        sc.k_raw.range(0, ik_bytes)?,
        sc.k_idx.range(0, ik_bytes)?,
        sc.attended.range(0, q_bytes)?,
        out.range(0, hidden_bytes)?,
    );

    io.project_into(q_w, x, n, Out::packed(sc.q, n, q_width)?)?;
    io.project_into(k_w, x, n, Out::packed(sc.k, n, kv_width)?)?;
    io.project_into(v_w, x, n, Out::packed(sc.v, n, kv_width)?)?;
    io.project_into(ip_w, x, n, Out::packed(sc.w_idx, n, dims.dsa_heads)?)?;
    io.project_into(ik_w, x, n, Out::packed(sc.k_raw, n, dims.dsa_head_dim)?)?;

    io.run(BlockOp::layer_norm_rows(
        n,
        dims.hidden,
        dims.dsa_eps,
        x_f32.range(0, hidden_bytes)?,
        qn_w,
        qn_b,
        sc.q_in_norm.range(0, hidden_bytes)?,
    )?)?;
    io.run(BlockOp::layer_norm_rows(
        n,
        dims.dsa_head_dim,
        dims.dsa_eps,
        sc.k_raw.range(0, ik_bytes)?,
        kn_w,
        kn_b,
        sc.k_idx.range(0, ik_bytes)?,
    )?)?;

    if let Some(y_bytes) = iq_q8_bytes {
        io.ctx.quantize_q8_1_rows(
            io.stream,
            QuantizeCall {
                x: sc.q_in_norm.range(0, hidden_bytes)?,
                y: sc.q_in_norm_q8.range(0, y_bytes)?,
                k: dims.hidden,
                ncols: n,
            },
        )?;
    }
    io.project_into(iq_w, q_in_rows, n, Out::packed(sc.q_idx, n, idx_q_width)?)?;

    let attn_scale = 1.0f32 / (dims.head_dim as f32).sqrt();
    let weight_scale = 1.0f32 / (idx_q_width as f32).sqrt();
    for r in 0..n {
        let pos = p0 + r;
        io.ctx.dsa_attend(
            io.stream,
            (pos, dims.max_ctx),
            (dims.heads, dims.kv_heads, dims.head_dim),
            (dims.dsa_heads, dims.dsa_head_dim, dims.dsa_topk),
            (attn_scale, weight_scale),
            (
                sc.q.range(r * q_width * F32, q_width * F32)?,
                sc.k.range(r * kv_width * F32, kv_width * F32)?,
                sc.v.range(r * kv_width * F32, kv_width * F32)?,
                sc.q_idx.range(r * idx_q_width * F32, idx_q_width * F32)?,
                sc.w_idx
                    .range(r * dims.dsa_heads * F32, dims.dsa_heads * F32)?,
                sc.k_idx.range(r * ik_one_bytes, ik_one_bytes)?,
            ),
            (
                kc_r,
                vc_r,
                ic_r,
                sc_r,
                sel_r,
                sc.attended.range(r * q_width * F32, q_width * F32)?,
            ),
        )?;
    }

    if let Some(y_bytes) = o_q8_bytes {
        io.ctx.quantize_q8_1_rows(
            io.stream,
            QuantizeCall {
                x: sc.attended.range(0, q_bytes)?,
                y: sc.attended_q8.range(0, y_bytes)?,
                k: q_width,
                ncols: n,
            },
        )?;
    }
    io.project(o_w, att_rows, out, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_format::{KvFormat, KvRowShape};
    use crate::family::step::layout::{AttentionSpec, StepStateLayout};
    use crate::family::step::recipe::{Forward, Layer, Mixer, Scoring, Site};

    fn sample_names() -> Names {
        Names {
            q: "blk.0.attn_q.weight".into(),
            k: "blk.0.attn_k.weight".into(),
            v: "blk.0.attn_v.weight".into(),
            out: "blk.0.attn_output.weight".into(),
            idx_k: "blk.0.indexer.k.weight".into(),
            idx_q_b: "blk.0.indexer.q_b.weight".into(),
            idx_proj: "blk.0.indexer.weights_proj.weight".into(),
            idx_q_norm_w: "blk.0.indexer.q_norm.weight".into(),
            idx_q_norm_b: "blk.0.indexer.q_norm.bias".into(),
            idx_k_norm_w: "blk.0.indexer.k_norm.weight".into(),
            idx_k_norm_b: "blk.0.indexer.k_norm.bias".into(),
        }
    }

    fn sample_dims() -> Dims {
        Dims {
            hidden: 4096,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            dsa_heads: 64,
            dsa_head_dim: 128,
            dsa_topk: 2048,
            dsa_eps: 1e-6,
            max_ctx: 4096,
        }
    }

    #[test]
    fn dsa_names_scoring_and_layout_contract() {
        let names = sample_names();
        let dims = sample_dims();
        assert_eq!(names.tensors().len(), 11);
        assert_eq!(names.dense_tensors().len(), 7);
        assert_eq!(names.norm_tensors().len(), 4);

        let scoring = Scoring::Dsa(Box::new(names.clone()));
        assert_eq!(scoring.tensors().len(), 11);
        assert_eq!(scoring.dense_tensors().len(), 7);
        assert!(scoring.fuses(128).is_empty());

        let indexer = dims.indexer_spec().expect("indexer spec");
        assert_eq!(indexer.ratio, 1);
        assert_eq!(indexer.idx_dim, 128);
        assert_eq!(indexer.format, QsaIndexFormat::F32);
        assert_eq!(indexer.raw_ring_bytes().expect("raw ring bytes"), 0);

        let layers = [Layer {
            norms: [
                Some("blk.0.attn_norm.weight".into()),
                Some("blk.0.ffn_norm.weight".into()),
            ],
            site: Site::Plain,
            mixer: Mixer::Attend { scoring, slot: 0 },
            forward: Forward::None,
        }];
        assert_eq!(layers[0].tensors().len(), 13);
        assert_eq!(layers[0].dense_tensors().len(), 7);

        let layout = StepStateLayout::from_step_layers(128, &layers, None, |_slot, _sc| {
            Ok(AttentionSpec::uniform(
                KvFormat::F32,
                KvRowShape {
                    heads_kv: 8,
                    head_dim: 128,
                },
                None,
            )
            .with_indexer(indexer))
        })
        .expect("DSA step state layout");
        assert_eq!(layout.attention().len(), 1);
        assert_eq!(layout.attention()[0].indexer, Some(indexer));
        assert_eq!(layout.qsa_raw_rings_bytes(), 0);
    }

    #[test]
    fn dsa_check_dims_validates_geometry_positions_and_eps() {
        let base = sample_dims();
        assert_eq!(
            check_dims("test", base, 4, 0).expect("valid dims"),
            (4096, 1024, 8192)
        );
        for bad in [
            (base, 0, 0),
            (Dims { heads: 31, ..base }, 1, 0),
            (
                Dims {
                    dsa_topk: 4097,
                    ..base
                },
                1,
                0,
            ),
            (base, 1, 4096),
            (base, 1, usize::MAX),
            (
                Dims {
                    dsa_eps: 0.0,
                    ..base
                },
                1,
                0,
            ),
            (
                Dims {
                    dsa_eps: -1e-5,
                    ..base
                },
                1,
                0,
            ),
            (
                Dims {
                    dsa_eps: f32::NAN,
                    ..base
                },
                1,
                0,
            ),
            (
                Dims {
                    dsa_eps: f32::INFINITY,
                    ..base
                },
                1,
                0,
            ),
            (Dims { hidden: 0, ..base }, 1, 0),
            (
                Dims {
                    dsa_topk: 512,
                    max_ctx: 256,
                    ..base
                },
                1,
                0,
            ),
        ] {
            assert!(check_dims("test", bad.0, bad.1, bad.2).is_err());
        }
        assert!(
            Dims {
                dsa_head_dim: 0,
                ..base
            }
            .indexer_spec()
            .is_err()
        );
        assert!(
            Dims {
                dsa_head_dim: usize::MAX,
                ..base
            }
            .indexer_spec()
            .is_err()
        );
    }

    #[test]
    fn f32_kv_pair_is_unpacked_and_admits_dsa_without_transform() {
        use crate::family::kv_format::{KvPlanePair, KvTransformMeta};

        let f32_pair = KvPlanePair::uniform(KvFormat::F32, KvTransformMeta::NONE);
        assert!(!crate::family::step::is_packed_kv_pair(f32_pair));
        assert!(
            crate::family::step::attend::admit_step_kv_transform_for_pair(
                KvTransformMeta::NONE,
                f32_pair,
                4,
                4,
                16,
                true,
                false,
                true,
            )
            .is_ok()
        );
        assert!(
            crate::family::step::resolve_step_kv_plane_pair(4, 4, 16, Some("f32"), false).is_err()
        );
    }
}
