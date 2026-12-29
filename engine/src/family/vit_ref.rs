//! Pure-Rust Vision Transformer (ViT) reference forward primitives with `f64` accumulation.
//!
//! Covers dense linear projection, `LayerNorm`, `RMSNorm`, and merge-ordered 2D spatial RoPE.
//! Also provides full and windowed attention, `GELU`-tanh and `SwiGLU`, and spatial-merge projection.
//! All inner dot products, norm reductions, and softmax sums accumulate in `f64` and return `f32`.

use crate::EngError;

fn checked_elems(rows: usize, cols: usize, label: &str) -> Result<usize, EngError> {
    rows.checked_mul(cols)
        .ok_or_else(|| EngError::BadRequest(format!("{label}: size {rows}x{cols} overflows")))
}

fn check_finite_slice(values: &[f32], label: &str) -> Result<(), EngError> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(EngError::BadRequest(format!(
            "{label}: values must be finite"
        )));
    }
    Ok(())
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += f64::from(x) * f64::from(y);
    }
    sum
}

fn gelu_tanh_f64(x: f64) -> f64 {
    let c = std::f64::consts::FRAC_2_PI.sqrt();
    let inner = c * (x + 0.044_715_f64 * x * x * x);
    0.5_f64 * x * (1.0_f64 + inner.tanh())
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0_f64 + (-x).exp())
}

/// Row-major dense linear layer `[out_dim, in_dim]` with optional bias.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LinearRef<'a> {
    pub(crate) weight: &'a [f32],
    pub(crate) bias: Option<&'a [f32]>,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
}

impl LinearRef<'_> {
    /// Validates shapes and optional bias length.
    pub(crate) fn validate(&self, label: &str) -> Result<(), EngError> {
        if self.in_dim == 0 || self.out_dim == 0 {
            return Err(EngError::BadRequest(format!(
                "{label}: linear dimensions must be positive, got {}x{}",
                self.out_dim, self.in_dim
            )));
        }
        let expected = checked_elems(self.out_dim, self.in_dim, label)?;
        if self.weight.len() != expected {
            return Err(EngError::BadRequest(format!(
                "{label}: weight length {} does not match {}x{}",
                self.weight.len(),
                self.out_dim,
                self.in_dim
            )));
        }
        if let Some(bias) = self.bias
            && bias.len() != self.out_dim
        {
            return Err(EngError::BadRequest(format!(
                "{label}: bias length {} does not match out_dim {}",
                bias.len(),
                self.out_dim
            )));
        }
        Ok(())
    }

    /// Projects `rows` input vectors of width `in_dim` into `[rows, out_dim]` using `f64` sums.
    pub(crate) fn forward_rows(
        &self,
        input: &[f32],
        rows: usize,
        label: &str,
    ) -> Result<Vec<f32>, EngError> {
        self.validate(label)?;
        let expected_in = checked_elems(rows, self.in_dim, label)?;
        if input.len() != expected_in {
            return Err(EngError::BadRequest(format!(
                "{label}: input length {} does not match {rows}x{}",
                input.len(),
                self.in_dim
            )));
        }
        let out_len = checked_elems(rows, self.out_dim, label)?;
        let mut out = vec![0.0_f32; out_len];
        for r in 0..rows {
            let x_row = &input[r * self.in_dim..(r + 1) * self.in_dim];
            let y_row = &mut out[r * self.out_dim..(r + 1) * self.out_dim];
            for (o, y_slot) in y_row.iter_mut().enumerate() {
                let w_row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                let b = self.bias.map_or(0.0_f64, |bs| f64::from(bs[o]));
                *y_slot = (dot_f64(x_row, w_row) + b) as f32;
            }
        }
        Ok(out)
    }
}

/// Normalization variant supported by [`apply_norm_rows`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NormKind {
    Layer,
    Rms,
}

/// Parameters for one normalization layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NormWeights<'a> {
    pub(crate) kind: NormKind,
    pub(crate) weight: &'a [f32],
    pub(crate) bias: Option<&'a [f32]>,
    pub(crate) eps: f64,
}

impl NormWeights<'_> {
    fn validate(&self, dim: usize, label: &str) -> Result<(), EngError> {
        if dim == 0 {
            return Err(EngError::BadRequest(format!(
                "{label}: norm dim must be positive"
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(EngError::BadRequest(format!(
                "{label}: norm eps must be finite positive, got {}",
                self.eps
            )));
        }
        if self.weight.len() != dim {
            return Err(EngError::BadRequest(format!(
                "{label}: norm weight length {} does not match dim {dim}",
                self.weight.len()
            )));
        }
        match (self.kind, self.bias) {
            (NormKind::Rms, Some(_)) => Err(EngError::BadRequest(format!(
                "{label}: RMSNorm does not accept a bias vector"
            ))),
            (NormKind::Layer, Some(bias)) if bias.len() != dim => {
                Err(EngError::BadRequest(format!(
                    "{label}: LayerNorm bias length {} does not match dim {dim}",
                    bias.len()
                )))
            }
            _ => Ok(()),
        }
    }
}

/// Normalizes `[rows, dim]` using `f64` mean/variance (`Layer`) or RMS (`Rms`) reductions.
pub(crate) fn apply_norm_rows(
    input: &[f32],
    rows: usize,
    dim: usize,
    norm: &NormWeights<'_>,
) -> Result<Vec<f32>, EngError> {
    norm.validate(dim, "vit norm")?;
    let total = checked_elems(rows, dim, "vit norm")?;
    if input.len() != total {
        return Err(EngError::BadRequest(format!(
            "vit norm: input length {} does not match {rows}x{dim}",
            input.len()
        )));
    }
    let mut out = vec![0.0_f32; total];
    let inv_d = 1.0_f64 / dim as f64;
    for r in 0..rows {
        let x_row = &input[r * dim..(r + 1) * dim];
        let y_row = &mut out[r * dim..(r + 1) * dim];
        match norm.kind {
            NormKind::Layer => {
                let mean = x_row.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_d;
                let var = x_row
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    * inv_d;
                let inv_std = 1.0_f64 / (var + norm.eps).sqrt();
                for (i, y_slot) in y_row.iter_mut().enumerate() {
                    let b = norm.bias.map_or(0.0_f64, |bs| f64::from(bs[i]));
                    *y_slot = ((f64::from(x_row[i]) - mean) * inv_std * f64::from(norm.weight[i])
                        + b) as f32;
                }
            }
            NormKind::Rms => {
                let ms = x_row
                    .iter()
                    .map(|&v| {
                        let vf = f64::from(v);
                        vf * vf
                    })
                    .sum::<f64>()
                    * inv_d;
                let inv_rms = 1.0_f64 / (ms + norm.eps).sqrt();
                for (i, y_slot) in y_row.iter_mut().enumerate() {
                    *y_slot = (f64::from(x_row[i]) * inv_rms * f64::from(norm.weight[i])) as f32;
                }
            }
        }
    }
    Ok(out)
}

/// Precomputed 2D rotary cosine and sine tables in spatial-merge token order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Rotary2DTable {
    pub(crate) tokens: usize,
    pub(crate) head_dim: usize,
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
}

/// Builds a 2D spatial RoPE table aligned to merge-grouped order `(mh, mw, sy, sx)`.
///
/// The first half of `head_dim` encodes row coordinates and the second half encodes column
/// coordinates. Repeating across `grid_t` temporal groups matches packed video inputs.
pub(crate) fn build_rotary_2d_merge_order(
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    spatial_merge_size: usize,
    head_dim: usize,
    rope_theta: f64,
) -> Result<Rotary2DTable, EngError> {
    if grid_t == 0 || grid_h == 0 || grid_w == 0 || spatial_merge_size == 0 {
        return Err(EngError::BadRequest(
            "rotary 2D grid dimensions and merge size must be positive".to_owned(),
        ));
    }
    if !grid_h.is_multiple_of(spatial_merge_size) || !grid_w.is_multiple_of(spatial_merge_size) {
        return Err(EngError::BadRequest(format!(
            "rotary 2D grid {grid_h}x{grid_w} is not divisible by merge size {spatial_merge_size}"
        )));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        return Err(EngError::BadRequest(format!(
            "rotary 2D head_dim must be a positive multiple of 4, got {head_dim}"
        )));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(EngError::BadRequest(format!(
            "rotary 2D theta must be finite positive, got {rope_theta}"
        )));
    }
    let spatial = checked_elems(grid_h, grid_w, "rotary 2D spatial")?;
    let tokens = checked_elems(grid_t, spatial, "rotary 2D tokens")?;
    let pair_count = head_dim / 2;
    let axis_pairs = pair_count / 2;
    let table_len = checked_elems(tokens, pair_count, "rotary 2D table")?;
    let mut cos = Vec::with_capacity(table_len);
    let mut sin = Vec::with_capacity(table_len);
    let inv_freq: Vec<f64> = (0..axis_pairs)
        .map(|k| rope_theta.powf(-(2.0_f64 * k as f64) / (head_dim / 2) as f64))
        .collect();
    let merged_h = grid_h / spatial_merge_size;
    let merged_w = grid_w / spatial_merge_size;
    for _ in 0..grid_t {
        push_merge_order_angles(
            &mut cos,
            &mut sin,
            merged_h,
            merged_w,
            spatial_merge_size,
            &inv_freq,
        );
    }
    Ok(Rotary2DTable {
        tokens,
        head_dim,
        cos,
        sin,
    })
}

fn push_merge_order_angles(
    cos: &mut Vec<f32>,
    sin: &mut Vec<f32>,
    merged_h: usize,
    merged_w: usize,
    merge: usize,
    inv_freq: &[f64],
) {
    for mh in 0..merged_h {
        for mw in 0..merged_w {
            for sy in 0..merge {
                for sx in 0..merge {
                    let row = (mh * merge + sy) as f64;
                    let col = (mw * merge + sx) as f64;
                    for &freq in inv_freq {
                        let angle = row * freq;
                        cos.push(angle.cos() as f32);
                        sin.push(angle.sin() as f32);
                    }
                    for &freq in inv_freq {
                        let angle = col * freq;
                        cos.push(angle.cos() as f32);
                        sin.push(angle.sin() as f32);
                    }
                }
            }
        }
    }
}

/// Applies a [`Rotary2DTable`] in place to `[tokens, heads * head_dim]` using half-split pairs.
pub(crate) fn apply_rotary_2d_inplace(
    tensor: &mut [f32],
    heads: usize,
    table: &Rotary2DTable,
) -> Result<(), EngError> {
    let row_dim = checked_elems(heads, table.head_dim, "apply rotary 2D row")?;
    let expected = checked_elems(table.tokens, row_dim, "apply rotary 2D tensor")?;
    if tensor.len() != expected {
        return Err(EngError::BadRequest(format!(
            "apply rotary 2D: tensor length {} does not match {}x{}x{}",
            tensor.len(),
            table.tokens,
            heads,
            table.head_dim
        )));
    }
    let pair_count = table.head_dim / 2;
    let axis_dim = table.head_dim / 2;
    let axis_pairs = axis_dim / 2;
    for t in 0..table.tokens {
        let c_row = &table.cos[t * pair_count..(t + 1) * pair_count];
        let s_row = &table.sin[t * pair_count..(t + 1) * pair_count];
        for h in 0..heads {
            let base = t * row_dim + h * table.head_dim;
            let vec_h = &mut tensor[base..base + table.head_dim];
            rotate_half_split(
                &mut vec_h[..axis_dim],
                &c_row[..axis_pairs],
                &s_row[..axis_pairs],
            );
            rotate_half_split(
                &mut vec_h[axis_dim..],
                &c_row[axis_pairs..],
                &s_row[axis_pairs..],
            );
        }
    }
    Ok(())
}

fn rotate_half_split(slice: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = slice.len() / 2;
    for k in 0..half {
        let x0 = f64::from(slice[k]);
        let x1 = f64::from(slice[k + half]);
        let c = f64::from(cos[k]);
        let s = f64::from(sin[k]);
        slice[k] = (x0 * c - x1 * s) as f32;
        slice[k + half] = (x0 * s + x1 * c) as f32;
    }
}

/// Self-attention coverage pattern for one ViT layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttentionSpan<'a> {
    Full,
    Windowed { segment_lens: &'a [usize] },
}

/// Projection weights and head count for one ViT self-attention sublayer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VitAttentionWeights<'a> {
    pub(crate) heads: usize,
    pub(crate) q: LinearRef<'a>,
    pub(crate) k: LinearRef<'a>,
    pub(crate) v: LinearRef<'a>,
    pub(crate) out: LinearRef<'a>,
}

fn resolve_segments(
    span: AttentionSpan<'_>,
    tokens: usize,
) -> Result<Vec<(usize, usize)>, EngError> {
    match span {
        AttentionSpan::Full => Ok(vec![(0, tokens)]),
        AttentionSpan::Windowed { segment_lens } => {
            if segment_lens.is_empty() {
                return Err(EngError::BadRequest(
                    "windowed attention requires at least one segment".to_owned(),
                ));
            }
            let mut ranges = Vec::with_capacity(segment_lens.len());
            let mut cursor = 0usize;
            for (i, &len) in segment_lens.iter().enumerate() {
                if len == 0 {
                    return Err(EngError::BadRequest(format!(
                        "windowed attention segment {i} length must be positive"
                    )));
                }
                let end = cursor.checked_add(len).ok_or_else(|| {
                    EngError::BadRequest("windowed attention segment sum overflows".to_owned())
                })?;
                ranges.push((cursor, end));
                cursor = end;
            }
            if cursor != tokens {
                return Err(EngError::BadRequest(format!(
                    "windowed attention segment sum {cursor} does not match token count {tokens}"
                )));
            }
            Ok(ranges)
        }
    }
}

fn attend_segment_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    (start, end): (usize, usize),
    head: usize,
    (row_dim, head_dim): (usize, usize),
) {
    let seg_len = end - start;
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut scores = vec![0.0_f64; seg_len];
    for t in start..end {
        let q_slice = &q[t * row_dim + head * head_dim..t * row_dim + (head + 1) * head_dim];
        let mut max_s = f64::NEG_INFINITY;
        for (offset, src) in (start..end).enumerate() {
            let k_slice =
                &k[src * row_dim + head * head_dim..src * row_dim + (head + 1) * head_dim];
            let s = dot_f64(q_slice, k_slice) * scale;
            scores[offset] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut denom = 0.0_f64;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            denom += *s;
        }
        let out_slice =
            &mut out[t * row_dim + head * head_dim..t * row_dim + (head + 1) * head_dim];
        for (d, dst) in out_slice.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for (offset, src) in (start..end).enumerate() {
                acc += scores[offset] * f64::from(v[src * row_dim + head * head_dim + d]);
            }
            *dst = (acc / denom) as f32;
        }
    }
}

/// Runs multi-head self-attention with optional 2D RoPE and full or block-diagonal window span.
pub(crate) fn vit_attention_forward(
    input: &[f32],
    tokens: usize,
    attn: &VitAttentionWeights<'_>,
    rope: Option<&Rotary2DTable>,
    span: AttentionSpan<'_>,
) -> Result<Vec<f32>, EngError> {
    if tokens == 0 || attn.heads == 0 {
        return Err(EngError::BadRequest(
            "vit attention tokens and heads must be positive".to_owned(),
        ));
    }
    let dim = attn.q.in_dim;
    if !dim.is_multiple_of(attn.heads) {
        return Err(EngError::BadRequest(format!(
            "vit attention dim {dim} is not divisible by heads {}",
            attn.heads
        )));
    }
    if attn.q.out_dim != dim
        || attn.k.in_dim != dim
        || attn.k.out_dim != dim
        || attn.v.in_dim != dim
        || attn.v.out_dim != dim
        || attn.out.in_dim != dim
        || attn.out.out_dim != dim
    {
        return Err(EngError::BadRequest(
            "vit attention projection dimensions must match hidden dim".to_owned(),
        ));
    }
    let head_dim = dim / attn.heads;
    let segments = resolve_segments(span, tokens)?;
    let mut q = attn.q.forward_rows(input, tokens, "vit attn q")?;
    let mut k = attn.k.forward_rows(input, tokens, "vit attn k")?;
    let v = attn.v.forward_rows(input, tokens, "vit attn v")?;
    if let Some(table) = rope {
        if table.tokens != tokens || table.head_dim != head_dim {
            return Err(EngError::BadRequest(format!(
                "vit attention RoPE table ({}x{}) does not match ({tokens}x{head_dim})",
                table.tokens, table.head_dim
            )));
        }
        apply_rotary_2d_inplace(&mut q, attn.heads, table)?;
        apply_rotary_2d_inplace(&mut k, attn.heads, table)?;
    }
    let mut ctx = vec![0.0_f32; checked_elems(tokens, dim, "vit attn ctx")?];
    for &seg in &segments {
        for h in 0..attn.heads {
            attend_segment_head(&q, &k, &v, &mut ctx, seg, h, (dim, head_dim));
        }
    }
    attn.out.forward_rows(&ctx, tokens, "vit attn out")
}

/// Feed-forward MLP variant for one ViT block.
#[derive(Debug, Clone, Copy)]
pub(crate) enum MlpWeights<'a> {
    Gelu {
        fc1: LinearRef<'a>,
        fc2: LinearRef<'a>,
    },
    SwiGlu {
        gate: LinearRef<'a>,
        up: LinearRef<'a>,
        down: LinearRef<'a>,
    },
}

/// Runs a `GELU`-tanh or `SwiGLU` feed-forward MLP over `[tokens, hidden]` in `f64`.
pub(crate) fn vit_mlp_forward(
    input: &[f32],
    tokens: usize,
    mlp: &MlpWeights<'_>,
) -> Result<Vec<f32>, EngError> {
    match *mlp {
        MlpWeights::Gelu { fc1, fc2 } => {
            if fc1.out_dim != fc2.in_dim {
                return Err(EngError::BadRequest(format!(
                    "vit gelu mlp inner mismatch: {} vs {}",
                    fc1.out_dim, fc2.in_dim
                )));
            }
            let mut hidden = fc1.forward_rows(input, tokens, "vit gelu fc1")?;
            for val in &mut hidden {
                *val = gelu_tanh_f64(f64::from(*val)) as f32;
            }
            fc2.forward_rows(&hidden, tokens, "vit gelu fc2")
        }
        MlpWeights::SwiGlu { gate, up, down } => {
            if gate.in_dim != up.in_dim || gate.out_dim != up.out_dim || gate.out_dim != down.in_dim
            {
                return Err(EngError::BadRequest(
                    "vit swiglu mlp projection dimensions do not match".to_owned(),
                ));
            }
            let g = gate.forward_rows(input, tokens, "vit swiglu gate")?;
            let u = up.forward_rows(input, tokens, "vit swiglu up")?;
            let fused: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| (silu_f64(f64::from(gv)) * f64::from(uv)) as f32)
                .collect();
            down.forward_rows(&fused, tokens, "vit swiglu down")
        }
    }
}

/// Weights and attention span for one pre-norm residual ViT transformer block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VitBlockWeights<'a> {
    pub(crate) norm1: NormWeights<'a>,
    pub(crate) attn: VitAttentionWeights<'a>,
    pub(crate) norm2: NormWeights<'a>,
    pub(crate) mlp: MlpWeights<'a>,
    pub(crate) span: AttentionSpan<'a>,
}

/// Runs one pre-norm residual ViT block over `[tokens, dim]`.
pub(crate) fn vit_block_forward(
    input: &[f32],
    tokens: usize,
    dim: usize,
    block: &VitBlockWeights<'_>,
    rope: Option<&Rotary2DTable>,
) -> Result<Vec<f32>, EngError> {
    let n1 = apply_norm_rows(input, tokens, dim, &block.norm1)?;
    let attn_out = vit_attention_forward(&n1, tokens, &block.attn, rope, block.span)?;
    let resid1: Vec<f32> = input
        .iter()
        .zip(attn_out.iter())
        .map(|(&a, &b)| (f64::from(a) + f64::from(b)) as f32)
        .collect();
    let n2 = apply_norm_rows(&resid1, tokens, dim, &block.norm2)?;
    let mlp_out = vit_mlp_forward(&n2, tokens, &block.mlp)?;
    Ok(resid1
        .iter()
        .zip(mlp_out.iter())
        .map(|(&a, &b)| (f64::from(a) + f64::from(b)) as f32)
        .collect())
}

/// Spatial-merge projector joining `merge_size^2` vision tokens into one text-width token.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MergeProjectorWeights<'a> {
    pub(crate) spatial_merge_size: usize,
    pub(crate) pre_norm: Option<NormWeights<'a>>,
    pub(crate) fc1: LinearRef<'a>,
    pub(crate) fc2: LinearRef<'a>,
}

/// Merges adjacent patch groups and projects `[tokens, vision_hidden]` to `[merged, text_hidden]`.
pub(crate) fn spatial_merge_project(
    input: &[f32],
    tokens: usize,
    vision_hidden: usize,
    merger: &MergeProjectorWeights<'_>,
) -> Result<Vec<f32>, EngError> {
    if merger.spatial_merge_size == 0 || tokens == 0 || vision_hidden == 0 {
        return Err(EngError::BadRequest(
            "spatial merge size, tokens, and vision_hidden must be positive".to_owned(),
        ));
    }
    let merge_area = checked_elems(
        merger.spatial_merge_size,
        merger.spatial_merge_size,
        "spatial merge area",
    )?;
    if !tokens.is_multiple_of(merge_area) {
        return Err(EngError::BadRequest(format!(
            "spatial merge token count {tokens} is not divisible by merge area {merge_area}"
        )));
    }
    let merged_dim = checked_elems(merge_area, vision_hidden, "spatial merge dim")?;
    if merger.fc1.in_dim != merged_dim || merger.fc1.out_dim != merger.fc2.in_dim {
        return Err(EngError::BadRequest(format!(
            "spatial merge MLP dims ({} -> {} -> {}) do not match merged_dim {merged_dim}",
            merger.fc1.in_dim, merger.fc1.out_dim, merger.fc2.in_dim
        )));
    }
    let normed = match &merger.pre_norm {
        Some(norm) => apply_norm_rows(input, tokens, vision_hidden, norm)?,
        None => {
            let expected = checked_elems(tokens, vision_hidden, "spatial merge input")?;
            if input.len() != expected {
                return Err(EngError::BadRequest(format!(
                    "spatial merge input length {} does not match {tokens}x{vision_hidden}",
                    input.len()
                )));
            }
            input.to_vec()
        }
    };
    let merged_tokens = tokens / merge_area;
    let mlp = MlpWeights::Gelu {
        fc1: merger.fc1,
        fc2: merger.fc2,
    };
    vit_mlp_forward(&normed, merged_tokens, &mlp)
}

/// Complete CPU reference ViT encoder weights.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VitEncoderWeights<'a> {
    pub(crate) patch_embed: LinearRef<'a>,
    pub(crate) pos_embed: Option<&'a [f32]>,
    pub(crate) pre_norm: Option<NormWeights<'a>>,
    pub(crate) blocks: &'a [VitBlockWeights<'a>],
    pub(crate) rope: Option<&'a Rotary2DTable>,
    pub(crate) merger: MergeProjectorWeights<'a>,
}

/// Encodes packed patch rows `[tokens, patch_dim]` into `[tokens / merge^2, text_hidden]`.
pub(crate) fn vit_encode_patches(
    patches: &[f32],
    tokens: usize,
    encoder: &VitEncoderWeights<'_>,
) -> Result<Vec<f32>, EngError> {
    check_finite_slice(patches, "vit patches")?;
    let vision_hidden = encoder.patch_embed.out_dim;
    let mut hidden = encoder
        .patch_embed
        .forward_rows(patches, tokens, "vit patch_embed")?;
    if let Some(pos) = encoder.pos_embed {
        if pos.len() != hidden.len() {
            return Err(EngError::BadRequest(format!(
                "vit pos_embed length {} does not match {}x{vision_hidden}",
                pos.len(),
                tokens
            )));
        }
        for (h, &p) in hidden.iter_mut().zip(pos.iter()) {
            *h = (f64::from(*h) + f64::from(p)) as f32;
        }
    }
    if let Some(pre_norm) = &encoder.pre_norm {
        hidden = apply_norm_rows(&hidden, tokens, vision_hidden, pre_norm)?;
    }
    for block in encoder.blocks {
        hidden = vit_block_forward(&hidden, tokens, vision_hidden, block, encoder.rope)?;
    }
    let out = spatial_merge_project(&hidden, tokens, vision_hidden, &encoder.merger)?;
    check_finite_slice(&out, "vit output")?;
    Ok(out)
}

/// Bilinear coordinate mapping convention for dynamic 2D position-embedding resizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PosInterpMode {
    AlignCorners,
    HalfPixel,
}

fn sample_bilinear_coord(
    idx: usize,
    dst: usize,
    src: usize,
    mode: PosInterpMode,
) -> (usize, usize, f64) {
    let pos = match mode {
        PosInterpMode::AlignCorners => {
            if src == 1 || dst == 1 {
                return (0, 0, 0.0);
            }
            (idx as f64) * ((src - 1) as f64) / ((dst - 1) as f64)
        }
        PosInterpMode::HalfPixel => {
            if src == 1 {
                return (0, 0, 0.0);
            }
            (((idx as f64 + 0.5) * src as f64) / dst as f64 - 0.5).clamp(0.0, (src - 1) as f64)
        }
    };
    let lo = (pos.floor() as usize).min(src - 1);
    let hi = (lo + 1).min(src - 1);
    (lo, hi, pos - lo as f64)
}

#[allow(clippy::too_many_arguments)]
fn push_bilinear_row(
    out: &mut Vec<f32>,
    table: &[f32],
    src_w: usize,
    hidden: usize,
    y0: usize,
    y1: usize,
    wy: f64,
    x0: usize,
    x1: usize,
    wx: f64,
) {
    let r00 = (y0 * src_w + x0) * hidden;
    let r01 = (y0 * src_w + x1) * hidden;
    let r10 = (y1 * src_w + x0) * hidden;
    let r11 = (y1 * src_w + x1) * hidden;
    for c in 0..hidden {
        let p00 = f64::from(table[r00 + c]);
        let p01 = f64::from(table[r01 + c]);
        let p10 = f64::from(table[r10 + c]);
        let p11 = f64::from(table[r11 + c]);
        let top = p00 + (p01 - p00) * wx;
        let bot = p10 + (p11 - p10) * wx;
        out.push((top + (bot - top) * wy) as f32);
    }
}

/// Resizes a row-major `[src_h, src_w, hidden]` 2D position table into merge-grouped order
/// and tiles that spatial frame `grid_t` times.
#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_pos_embed_2d(
    table: &[f32],
    src_h: usize,
    src_w: usize,
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    spatial_merge_size: usize,
    hidden: usize,
    mode: PosInterpMode,
) -> Result<Vec<f32>, EngError> {
    if src_h == 0
        || src_w == 0
        || grid_t == 0
        || grid_h == 0
        || grid_w == 0
        || spatial_merge_size == 0
        || hidden == 0
    {
        return Err(EngError::BadRequest(
            "vit pos_embed interpolation dimensions must all be positive".to_owned(),
        ));
    }
    if !grid_h.is_multiple_of(spatial_merge_size) || !grid_w.is_multiple_of(spatial_merge_size) {
        return Err(EngError::BadRequest(format!(
            "vit pos_embed grid {grid_h}x{grid_w} is not divisible by merge size {spatial_merge_size}"
        )));
    }
    let src_tokens = checked_elems(src_h, src_w, "vit pos_embed source")?;
    let expected_src = checked_elems(src_tokens, hidden, "vit pos_embed table")?;
    if table.len() != expected_src {
        return Err(EngError::BadRequest(format!(
            "vit pos_embed table length {} does not match {src_h}x{src_w}x{hidden}",
            table.len()
        )));
    }
    check_finite_slice(table, "vit pos_embed table")?;
    let dst_spatial = checked_elems(grid_h, grid_w, "vit pos_embed target spatial")?;
    let frame_len = checked_elems(dst_spatial, hidden, "vit pos_embed frame")?;
    let total_len = checked_elems(grid_t, frame_len, "vit pos_embed output")?;
    let y_coords: Vec<(usize, usize, f64)> = (0..grid_h)
        .map(|y| sample_bilinear_coord(y, grid_h, src_h, mode))
        .collect();
    let x_coords: Vec<(usize, usize, f64)> = (0..grid_w)
        .map(|x| sample_bilinear_coord(x, grid_w, src_w, mode))
        .collect();
    let merged_h = grid_h / spatial_merge_size;
    let merged_w = grid_w / spatial_merge_size;
    let mut frame = Vec::with_capacity(frame_len);
    for mh in 0..merged_h {
        for mw in 0..merged_w {
            for sy in 0..spatial_merge_size {
                let (y0, y1, wy) = y_coords[mh * spatial_merge_size + sy];
                for sx in 0..spatial_merge_size {
                    let (x0, x1, wx) = x_coords[mw * spatial_merge_size + sx];
                    push_bilinear_row(&mut frame, table, src_w, hidden, y0, y1, wy, x0, x1, wx);
                }
            }
        }
    }
    let mut out = Vec::with_capacity(total_len);
    for _ in 0..grid_t {
        out.extend_from_slice(&frame);
    }
    Ok(out)
}

/// Token permutation, inverse map, and contiguous window lengths for 2D windowed attention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WindowPartition {
    pub(crate) order: Vec<usize>,
    pub(crate) inverse: Vec<usize>,
    pub(crate) segment_lens: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn push_window_tile(
    order: &mut Vec<usize>,
    t: usize,
    merged_h: usize,
    merged_w: usize,
    merge_area: usize,
    wh0: usize,
    wh_end: usize,
    ww0: usize,
    ww_end: usize,
) -> usize {
    for mh in wh0..wh_end {
        for mw in ww0..ww_end {
            let base = ((t * merged_h + mh) * merged_w + mw) * merge_area;
            for sub in 0..merge_area {
                order.push(base + sub);
            }
        }
    }
    (wh_end - wh0) * (ww_end - ww0) * merge_area
}

/// Builds a 2D spatial window partition over merge-grouped `[grid_t, grid_h, grid_w]` tokens.
///
/// Partial edge windows remain contiguous segments without padding.
pub(crate) fn build_window_partition(
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    spatial_merge_size: usize,
    window_merged_h: usize,
    window_merged_w: usize,
) -> Result<WindowPartition, EngError> {
    if grid_t == 0
        || grid_h == 0
        || grid_w == 0
        || spatial_merge_size == 0
        || window_merged_h == 0
        || window_merged_w == 0
    {
        return Err(EngError::BadRequest(
            "vit window partition dimensions must all be positive".to_owned(),
        ));
    }
    if !grid_h.is_multiple_of(spatial_merge_size) || !grid_w.is_multiple_of(spatial_merge_size) {
        return Err(EngError::BadRequest(format!(
            "vit window partition grid {grid_h}x{grid_w} is not divisible by merge size {spatial_merge_size}"
        )));
    }
    let merged_h = grid_h / spatial_merge_size;
    let merged_w = grid_w / spatial_merge_size;
    let merge_area = checked_elems(
        spatial_merge_size,
        spatial_merge_size,
        "vit window merge area",
    )?;
    let spatial = checked_elems(grid_h, grid_w, "vit window spatial")?;
    let tokens = checked_elems(grid_t, spatial, "vit window tokens")?;
    let mut order = Vec::with_capacity(tokens);
    let mut segment_lens = Vec::new();
    for t in 0..grid_t {
        let mut wh0 = 0usize;
        while wh0 < merged_h {
            let wh_end = (wh0 + window_merged_h).min(merged_h);
            let mut ww0 = 0usize;
            while ww0 < merged_w {
                let ww_end = (ww0 + window_merged_w).min(merged_w);
                segment_lens.push(push_window_tile(
                    &mut order, t, merged_h, merged_w, merge_area, wh0, wh_end, ww0, ww_end,
                ));
                ww0 = ww_end;
            }
            wh0 = wh_end;
        }
    }
    let mut inverse = vec![0usize; tokens];
    for (win_pos, &orig) in order.iter().enumerate() {
        inverse[orig] = win_pos;
    }
    Ok(WindowPartition {
        order,
        inverse,
        segment_lens,
    })
}

fn validate_permutation(order: &[usize], label: &str) -> Result<(), EngError> {
    if order.is_empty() {
        return Err(EngError::BadRequest(format!(
            "{label}: permutation must not be empty"
        )));
    }
    let mut seen = vec![false; order.len()];
    for (pos, &idx) in order.iter().enumerate() {
        let Some(slot) = seen.get_mut(idx) else {
            return Err(EngError::BadRequest(format!(
                "{label}: permutation index {idx} at position {pos} exceeds length {}",
                order.len()
            )));
        };
        if *slot {
            return Err(EngError::BadRequest(format!(
                "{label}: duplicate permutation index {idx} at position {pos}"
            )));
        }
        *slot = true;
    }
    Ok(())
}

/// Reorders contiguous `[order.len(), row_width]` rows so output row `dst` equals input row `order[dst]`.
pub(crate) fn permute_rows(
    rows: &[f32],
    row_width: usize,
    order: &[usize],
) -> Result<Vec<f32>, EngError> {
    if row_width == 0 {
        return Err(EngError::BadRequest(
            "permute rows: row_width must be positive".to_owned(),
        ));
    }
    validate_permutation(order, "permute rows")?;
    let expected = checked_elems(order.len(), row_width, "permute rows")?;
    if rows.len() != expected {
        return Err(EngError::BadRequest(format!(
            "permute rows: length {} does not match {}x{row_width}",
            rows.len(),
            order.len()
        )));
    }
    let mut out = vec![0.0_f32; expected];
    for (dst, &src) in order.iter().enumerate() {
        out[dst * row_width..(dst + 1) * row_width]
            .copy_from_slice(&rows[src * row_width..(src + 1) * row_width]);
    }
    Ok(out)
}

/// Reorders a [`Rotary2DTable`] according to a token permutation matching [`permute_rows`].
pub(crate) fn permute_rotary_2d(
    table: &Rotary2DTable,
    order: &[usize],
) -> Result<Rotary2DTable, EngError> {
    if order.len() != table.tokens {
        return Err(EngError::BadRequest(format!(
            "permute rotary 2D: permutation length {} does not match table tokens {}",
            order.len(),
            table.tokens
        )));
    }
    let pair_count = table.head_dim / 2;
    let cos = permute_rows(&table.cos, pair_count, order)?;
    let sin = permute_rows(&table.sin, pair_count, order)?;
    Ok(Rotary2DTable {
        tokens: table.tokens,
        head_dim: table.head_dim,
        cos,
        sin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_linear(dim: usize) -> Vec<f32> {
        let mut w = vec![0.0_f32; dim * dim];
        for i in 0..dim {
            w[i * dim + i] = 1.0;
        }
        w
    }

    #[test]
    fn layer_and_rms_norm_match_closed_form_and_reject_invalid_inputs() {
        let x = [1.0_f32, 2.0, 3.0, 4.0];
        let ones = [1.0_f32; 4];
        let zeros = [0.0_f32; 4];
        let rms = apply_norm_rows(
            &x,
            1,
            4,
            &NormWeights {
                kind: NormKind::Rms,
                weight: &ones,
                bias: None,
                eps: 1e-12,
            },
        )
        .expect("rmsnorm");
        let denom_rms = 2.738_612_8_f64;
        for (i, &got) in rms.iter().enumerate() {
            let want = (f64::from(x[i]) / denom_rms) as f32;
            assert!((got - want).abs() < 1e-5, "rms[{i}]: {got} vs {want}");
        }

        let ln = apply_norm_rows(
            &x,
            1,
            4,
            &NormWeights {
                kind: NormKind::Layer,
                weight: &ones,
                bias: Some(&zeros),
                eps: 1e-12,
            },
        )
        .expect("layernorm");
        let mean_ln: f64 = ln.iter().map(|&v| f64::from(v)).sum::<f64>() / 4.0;
        assert!(mean_ln.abs() < 1e-6);

        assert!(
            apply_norm_rows(
                &x,
                1,
                4,
                &NormWeights {
                    kind: NormKind::Rms,
                    weight: &ones,
                    bias: Some(&zeros),
                    eps: 1e-6,
                }
            )
            .is_err()
        );
        assert!(
            apply_norm_rows(
                &x,
                1,
                4,
                &NormWeights {
                    kind: NormKind::Layer,
                    weight: &ones,
                    bias: None,
                    eps: 0.0,
                }
            )
            .is_err()
        );
    }

    #[test]
    fn rotary_2d_preserves_norm_keeps_origin_identity_and_uses_merge_order() {
        let table = build_rotary_2d_merge_order(1, 4, 4, 2, 8, 10_000.0).expect("rotary 2d");
        assert_eq!(table.tokens, 16);
        let pair_count = 4usize;
        // Origin token (0, 0) at index 0 has cos=1, sin=0 for every frequency pair.
        assert_eq!(&table.cos[..pair_count], &[1.0; 4]);
        assert_eq!(&table.sin[..pair_count], &[0.0; 4]);
        // In 4x4 with merge=2, token index 4 corresponds to (mh=0, mw=1, sy=0, sx=0) -> (row=0, col=2).
        let t4_cos = &table.cos[4 * pair_count..5 * pair_count];
        let t4_sin = &table.sin[4 * pair_count..5 * pair_count];
        assert_eq!(&t4_cos[..2], &[1.0, 1.0]);
        assert_eq!(&t4_sin[..2], &[0.0, 0.0]);
        assert!((t4_cos[2] - (2.0_f64).cos() as f32).abs() < 1e-6);
        assert!((t4_sin[2] - (2.0_f64).sin() as f32).abs() < 1e-6);

        let mut vecs: Vec<f32> = (0..16 * 8).map(|i| (i as f32 * 0.17).sin()).collect();
        let norms_before: Vec<f64> = vecs
            .as_chunks::<8>()
            .0
            .iter()
            .map(|r| dot_f64(r, r).sqrt())
            .collect();
        apply_rotary_2d_inplace(&mut vecs, 1, &table).expect("apply rope");
        for (i, r) in vecs.as_chunks::<8>().0.iter().enumerate() {
            let after = dot_f64(r, r).sqrt();
            assert!((after - norms_before[i]).abs() < 1e-5, "token {i}");
        }
        let table_t2 = build_rotary_2d_merge_order(2, 4, 4, 2, 8, 10_000.0).expect("rotary 2d t=2");
        assert_eq!(table_t2.tokens, 32);
        let half = 16 * pair_count;
        assert_eq!(&table_t2.cos[..half], &table.cos[..]);
        assert_eq!(&table_t2.cos[half..], &table.cos[..]);
        assert_eq!(&table_t2.sin[..half], &table.sin[..]);
        assert_eq!(&table_t2.sin[half..], &table.sin[..]);
        assert!(build_rotary_2d_merge_order(1, 3, 4, 2, 8, 10_000.0).is_err());
        assert!(build_rotary_2d_merge_order(1, 4, 4, 2, 6, 10_000.0).is_err());
    }

    #[test]
    fn windowed_attention_isolates_segments_while_full_mixes_them() {
        let eye = identity_linear(8);
        let lin = LinearRef {
            weight: &eye,
            bias: None,
            in_dim: 8,
            out_dim: 8,
        };
        let attn = VitAttentionWeights {
            heads: 2,
            q: lin,
            k: lin,
            v: lin,
            out: lin,
        };
        let rope = build_rotary_2d_merge_order(1, 2, 2, 2, 4, 10_000.0).expect("rope");
        let a: Vec<f32> = (0..32).map(|i| (i as f32) * 0.05).collect();
        let mut b = a.clone();
        b[16..].fill(3.0);

        let win_a = vit_attention_forward(
            &a,
            4,
            &attn,
            Some(&rope),
            AttentionSpan::Windowed {
                segment_lens: &[2, 2],
            },
        )
        .expect("win a");
        let win_b = vit_attention_forward(
            &b,
            4,
            &attn,
            Some(&rope),
            AttentionSpan::Windowed {
                segment_lens: &[2, 2],
            },
        )
        .expect("win b");
        assert_eq!(&win_a[..16], &win_b[..16]);
        assert_ne!(&win_a[16..], &win_b[16..]);

        let full_a =
            vit_attention_forward(&a, 4, &attn, Some(&rope), AttentionSpan::Full).expect("full a");
        let full_b =
            vit_attention_forward(&b, 4, &attn, Some(&rope), AttentionSpan::Full).expect("full b");
        assert_ne!(&full_a[..16], &full_b[..16]);

        assert!(
            vit_attention_forward(
                &a,
                4,
                &attn,
                None,
                AttentionSpan::Windowed {
                    segment_lens: &[3, 2],
                },
            )
            .is_err()
        );
    }

    #[test]
    fn gelu_and_swiglu_match_math_ledger_values() {
        let eye = [1.0_f32];
        let lin = LinearRef {
            weight: &eye,
            bias: None,
            in_dim: 1,
            out_dim: 1,
        };
        let two = [2.0_f32];
        let lin2 = LinearRef {
            weight: &two,
            bias: None,
            in_dim: 1,
            out_dim: 1,
        };
        let g =
            vit_mlp_forward(&[1.0_f32], 1, &MlpWeights::Gelu { fc1: lin, fc2: lin }).expect("gelu");
        assert!((g[0] - 0.841_192_f32).abs() < 1e-6, "gelu={}", g[0]);

        let sw = vit_mlp_forward(
            &[1.0_f32],
            1,
            &MlpWeights::SwiGlu {
                gate: lin,
                up: lin2,
                down: lin,
            },
        )
        .expect("swiglu");
        assert!((sw[0] - 1.462_117_2_f32).abs() < 1e-6, "swiglu={}", sw[0]);
    }

    #[test]
    fn spatial_merge_projects_four_vision_tokens_to_one_text_token() {
        let fc1_w = vec![0.125_f32; 4 * 16];
        let fc2_w = vec![0.25_f32; 6 * 4];
        let merger = MergeProjectorWeights {
            spatial_merge_size: 2,
            pre_norm: None,
            fc1: LinearRef {
                weight: &fc1_w,
                bias: None,
                in_dim: 16,
                out_dim: 4,
            },
            fc2: LinearRef {
                weight: &fc2_w,
                bias: None,
                in_dim: 4,
                out_dim: 6,
            },
        };
        let x = vec![1.0_f32; 4 * 4];
        let out = spatial_merge_project(&x, 4, 4, &merger).expect("merge project");
        assert_eq!(out.len(), 6);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(spatial_merge_project(&[1.0_f32; 3 * 4], 3, 4, &merger).is_err());
    }

    #[test]
    fn end_to_end_siglip_and_qwen_muse_style_encoders_are_deterministic() {
        let patch_w = vec![0.05_f32; 4 * 6];
        let pos = vec![0.01_f32; 4 * 4];
        let ones = [1.0_f32; 4];
        let zeros = [0.0_f32; 4];
        let eye4 = identity_linear(4);
        let lin4 = LinearRef {
            weight: &eye4,
            bias: None,
            in_dim: 4,
            out_dim: 4,
        };
        let fc1_m = vec![0.0625_f32; 4 * 16];
        let fc2_m = vec![0.1_f32; 8 * 4];
        let merger = MergeProjectorWeights {
            spatial_merge_size: 2,
            pre_norm: Some(NormWeights {
                kind: NormKind::Rms,
                weight: &ones,
                bias: None,
                eps: 1e-6,
            }),
            fc1: LinearRef {
                weight: &fc1_m,
                bias: None,
                in_dim: 16,
                out_dim: 4,
            },
            fc2: LinearRef {
                weight: &fc2_m,
                bias: None,
                in_dim: 4,
                out_dim: 8,
            },
        };
        let patches: Vec<f32> = (0..24).map(|i| (i as f32) * 0.1 - 0.5).collect();

        let siglip_block = VitBlockWeights {
            norm1: NormWeights {
                kind: NormKind::Layer,
                weight: &ones,
                bias: Some(&zeros),
                eps: 1e-6,
            },
            attn: VitAttentionWeights {
                heads: 1,
                q: lin4,
                k: lin4,
                v: lin4,
                out: lin4,
            },
            norm2: NormWeights {
                kind: NormKind::Layer,
                weight: &ones,
                bias: Some(&zeros),
                eps: 1e-6,
            },
            mlp: MlpWeights::Gelu {
                fc1: lin4,
                fc2: lin4,
            },
            span: AttentionSpan::Full,
        };
        let siglip = VitEncoderWeights {
            patch_embed: LinearRef {
                weight: &patch_w,
                bias: None,
                in_dim: 6,
                out_dim: 4,
            },
            pos_embed: Some(&pos),
            pre_norm: None,
            blocks: &[siglip_block],
            rope: None,
            merger,
        };
        let s1 = vit_encode_patches(&patches, 4, &siglip).expect("siglip 1");
        let s2 = vit_encode_patches(&patches, 4, &siglip).expect("siglip 2");
        assert_eq!(s1.len(), 8);
        assert_eq!(s1, s2);

        let rope = build_rotary_2d_merge_order(1, 2, 2, 2, 4, 10_000.0).expect("rope");
        let qwen_blocks = [
            VitBlockWeights {
                norm1: NormWeights {
                    kind: NormKind::Rms,
                    weight: &ones,
                    bias: None,
                    eps: 1e-6,
                },
                attn: VitAttentionWeights {
                    heads: 1,
                    q: lin4,
                    k: lin4,
                    v: lin4,
                    out: lin4,
                },
                norm2: NormWeights {
                    kind: NormKind::Rms,
                    weight: &ones,
                    bias: None,
                    eps: 1e-6,
                },
                mlp: MlpWeights::SwiGlu {
                    gate: lin4,
                    up: lin4,
                    down: lin4,
                },
                span: AttentionSpan::Windowed {
                    segment_lens: &[2, 2],
                },
            },
            VitBlockWeights {
                norm1: NormWeights {
                    kind: NormKind::Rms,
                    weight: &ones,
                    bias: None,
                    eps: 1e-6,
                },
                attn: VitAttentionWeights {
                    heads: 1,
                    q: lin4,
                    k: lin4,
                    v: lin4,
                    out: lin4,
                },
                norm2: NormWeights {
                    kind: NormKind::Rms,
                    weight: &ones,
                    bias: None,
                    eps: 1e-6,
                },
                mlp: MlpWeights::SwiGlu {
                    gate: lin4,
                    up: lin4,
                    down: lin4,
                },
                span: AttentionSpan::Full,
            },
        ];
        let qwen_like = VitEncoderWeights {
            patch_embed: LinearRef {
                weight: &patch_w,
                bias: None,
                in_dim: 6,
                out_dim: 4,
            },
            pos_embed: None,
            pre_norm: None,
            blocks: &qwen_blocks,
            rope: Some(&rope),
            merger,
        };
        let q1 = vit_encode_patches(&patches, 4, &qwen_like).expect("qwen-like");
        assert_eq!(q1.len(), 8);
        assert!(q1.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn linear_accumulates_dot_product_in_f64_without_cancellation_loss() {
        let weight = [1.0e8_f32, 1.0, -1.0e8];
        let input = [1.0_f32, 1.0, 1.0];
        let lin = LinearRef {
            weight: &weight,
            bias: None,
            in_dim: 3,
            out_dim: 1,
        };
        let out = lin.forward_rows(&input, 1, "cancel test").expect("forward");
        assert_eq!(out, vec![1.0_f32]);
    }

    #[test]
    fn interpolate_pos_embed_2d_preserves_identity_interpolates_both_modes_and_tiles_time() {
        // Row-major 2x2 table with hidden=2: (row, col) -> [col, row].
        let table = vec![0.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        for mode in [PosInterpMode::AlignCorners, PosInterpMode::HalfPixel] {
            let ident = interpolate_pos_embed_2d(&table, 2, 2, 1, 2, 2, 2, 2, mode)
                .expect("identity interpolation");
            assert_eq!(ident, table);
        }

        // Upsample 2x2 -> 4x4 with spatial_merge_size=2 and grid_t=2.
        let align =
            interpolate_pos_embed_2d(&table, 2, 2, 2, 4, 4, 2, 2, PosInterpMode::AlignCorners)
                .expect("align_corners");
        let half = interpolate_pos_embed_2d(&table, 2, 2, 2, 4, 4, 2, 2, PosInterpMode::HalfPixel)
            .expect("half_pixel");
        let frame_len = 16 * 2;
        assert_eq!(align.len(), frame_len * 2);
        assert_eq!(&align[..frame_len], &align[frame_len..]);
        assert_eq!(&half[..frame_len], &half[frame_len..]);

        // Merged tile (0,0) holds (0,0), (0,1), (1,0), (1,1).
        let expect_pair = |got: &[f32], want: [f32; 2], label: &str| {
            assert!((got[0] - want[0]).abs() < 1e-6, "{label}[0]: {}", got[0]);
            assert!((got[1] - want[1]).abs() < 1e-6, "{label}[1]: {}", got[1]);
        };
        expect_pair(&align[0..2], [0.0, 0.0], "align (0,0)");
        expect_pair(&align[2..4], [1.0 / 3.0, 0.0], "align (0,1)");
        expect_pair(&align[4..6], [0.0, 1.0 / 3.0], "align (1,0)");
        expect_pair(&align[6..8], [1.0 / 3.0, 1.0 / 3.0], "align (1,1)");
        // Merged tile (1,1) last sub-patch is (3,3).
        expect_pair(&align[frame_len - 2..frame_len], [1.0, 1.0], "align (3,3)");

        expect_pair(&half[0..2], [0.0, 0.0], "half (0,0)");
        expect_pair(&half[2..4], [0.25, 0.0], "half (0,1)");
        expect_pair(&half[4..6], [0.0, 0.25], "half (1,0)");
        expect_pair(&half[6..8], [0.25, 0.25], "half (1,1)");
        // Merged tile (0,1) holds (0,2), (0,3), (1,2), (1,3).
        expect_pair(&half[8..10], [0.75, 0.0], "half (0,2)");
        expect_pair(&half[10..12], [1.0, 0.0], "half (0,3)");
        expect_pair(&half[frame_len - 2..frame_len], [1.0, 1.0], "half (3,3)");

        assert!(
            interpolate_pos_embed_2d(&table, 0, 2, 1, 2, 2, 2, 2, PosInterpMode::AlignCorners)
                .is_err()
        );
        assert!(
            interpolate_pos_embed_2d(&table, 2, 2, 1, 3, 2, 2, 2, PosInterpMode::AlignCorners)
                .is_err()
        );
        assert!(
            interpolate_pos_embed_2d(
                &table[..6],
                2,
                2,
                1,
                2,
                2,
                2,
                2,
                PosInterpMode::AlignCorners
            )
            .is_err()
        );
        let mut nan_table = table;
        nan_table[0] = f32::NAN;
        assert!(
            interpolate_pos_embed_2d(&nan_table, 2, 2, 1, 2, 2, 2, 2, PosInterpMode::HalfPixel)
                .is_err()
        );
    }

    #[test]
    fn window_partition_groups_edge_tiles_roundtrips_rows_and_isolates_windowed_block() {
        let part = build_window_partition(1, 6, 6, 2, 2, 2).expect("3x3 merged tiles");
        assert_eq!(part.segment_lens, vec![16, 8, 8, 4]);
        assert_eq!(part.segment_lens.iter().sum::<usize>(), 36);
        assert_eq!(part.order.len(), 36);
        let rows: Vec<f32> = (0..72).map(|i| i as f32).collect();
        let win_rows = permute_rows(&rows, 2, &part.order).expect("to window order");
        let restored = permute_rows(&win_rows, 2, &part.inverse).expect("back to merge order");
        assert_eq!(restored, rows);

        let rope = build_rotary_2d_merge_order(1, 6, 6, 2, 4, 10000.0).expect("rope 6x6");
        let win_rope = permute_rotary_2d(&rope, &part.order).expect("rope to window");
        let rope_back = permute_rotary_2d(&win_rope, &part.inverse).expect("rope back");
        assert_eq!(rope_back.cos, rope.cos);
        assert_eq!(rope_back.sin, rope.sin);

        assert!(build_window_partition(1, 6, 6, 2, 0, 2).is_err());
        assert!(permute_rows(&rows[..4], 2, &[0, 0]).is_err());
        assert!(permute_rows(&rows[..4], 2, &[0, 2]).is_err());
        assert!(permute_rotary_2d(&rope, &[0, 1]).is_err());

        // Hybrid isolation check: merged 1x2 grid partitioned into two 4-token windows.
        let iso_part = build_window_partition(1, 2, 4, 2, 1, 1).expect("two windows");
        assert_eq!(iso_part.segment_lens, vec![4, 4]);
        let iso_rope = build_rotary_2d_merge_order(1, 2, 4, 2, 4, 10000.0).expect("iso rope");
        let iso_win_rope = permute_rotary_2d(&iso_rope, &iso_part.order).expect("iso win rope");
        let eye = identity_linear(4);
        let lin = LinearRef {
            weight: &eye,
            bias: None,
            in_dim: 4,
            out_dim: 4,
        };
        let ones = [1.0_f32; 4];
        let zeros = [0.0_f32; 4];
        let norm = NormWeights {
            kind: NormKind::Layer,
            weight: &ones,
            bias: Some(&zeros),
            eps: 1e-6,
        };
        let win_block = VitBlockWeights {
            norm1: norm,
            attn: VitAttentionWeights {
                heads: 1,
                q: lin,
                k: lin,
                v: lin,
                out: lin,
            },
            norm2: norm,
            mlp: MlpWeights::Gelu { fc1: lin, fc2: lin },
            span: AttentionSpan::Windowed {
                segment_lens: &iso_part.segment_lens,
            },
        };
        let full_block = VitBlockWeights {
            span: AttentionSpan::Full,
            ..win_block
        };
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1 - 1.5).collect();
        let mut x_pert = x.clone();
        x_pert[5 * 4] += 3.0;

        let run_win = |input: &[f32]| -> Vec<f32> {
            let reordered = permute_rows(input, 4, &iso_part.order).expect("reorder");
            let out = vit_block_forward(&reordered, 8, 4, &win_block, Some(&iso_win_rope))
                .expect("windowed block");
            permute_rows(&out, 4, &iso_part.inverse).expect("unreorder")
        };
        let w_base = run_win(&x);
        let w_pert = run_win(&x_pert);
        assert_eq!(&w_base[..16], &w_pert[..16]);
        assert_ne!(&w_base[16..], &w_pert[16..]);

        let f_base = vit_block_forward(&x, 8, 4, &full_block, Some(&iso_rope)).expect("full base");
        let f_pert =
            vit_block_forward(&x_pert, 8, 4, &full_block, Some(&iso_rope)).expect("full pert");
        assert_ne!(&f_base[..16], &f_pert[..16]);
    }
}
