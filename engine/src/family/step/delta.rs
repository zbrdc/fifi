//! The delta-rule mixer of a visit.
//!
//! Projections write the query, key, value, and gate inputs of every row into one strided row. A
//! short causal convolution over its first columns carries its last inputs in a ring. The delta
//! rule updates the layer's record and reads it. An output projection returns to the hidden width.
//! A layer follows one of two rules. With one decay and one write strength per head, a fused
//! projection writes the inputs and a second writes the strengths. In that rule, one row runs the
//! one-step rule, and a chunk runs the scan that walks its rows in order. With one decay per key
//! channel, the query, key, and value each have a projection. In that rule, low-rank projections
//! write the decay and the strengths, and every chunk runs the scan.

use super::conv::{self, Ring as ConvRing, StridedRows, Variant as ConvVariant};
use super::rows::{DefaultDevice, Device, Map, Out, Rows, StepIo};
use crate::EngError;

const F32: usize = size_of::<f32>();

fn floats<D: Device>(buffer: &D::Buffer, len: usize) -> Result<D::Range<'_>, EngError> {
    D::buffer_range(buffer, 0, len * F32)
}

fn f32_rows<'a, D: Device>(
    io: &StepIo<'_, D>,
    rows: Option<&'a D::Buffer>,
    what: &str,
) -> Result<&'a D::Buffer, EngError> {
    rows.ok_or_else(|| {
        EngError::BadRequest(format!(
            "{}: the delta rule needs f32 rows for {what}",
            io.family
        ))
    })
}

/// Numerical rule of a per-head gated DeltaNet layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum GdnHeadsForm {
    /// GGML key/query L2 normalization and SiLU output gate.
    #[default]
    GgmlSilu,
    /// Add-epsilon L2 normalization and sigmoid output gate (tiled key heads).
    AddEpsSigmoid,
}

impl GdnHeadsForm {
    /// Whether a captured graph may run this form. The add-epsilon sigmoid scan takes a host
    /// position that a captured graph would bake (#345, #565). The graph gates and the verify
    /// guard ask here, so the four of them cannot drift apart again (#624).
    pub(crate) fn allows_graph_capture(self) -> bool {
        self == GdnHeadsForm::GgmlSilu
    }

    /// The pooled window's `check_sessions` refuses this form by name. The window routes a DeltaNet
    /// layer to the multi-row delta rule. That rule takes neither the head form nor p0. An eager window
    /// on this form runs a rule that is not the form's scan (#624).
    pub(crate) fn refuse_window(self) -> Result<(), EngError> {
        if self.allows_graph_capture() {
            return Ok(());
        }
        Err(EngError::BadRequest(
            "engine config: max_seqs above 1 is unsupported on the add-epsilon sigmoid head form: the window runs the multi-row delta rule, which is not the form's scan"
                .into(),
        ))
    }
}

/// Geometry of a per-head gated DeltaNet recurrence launch across backends.
#[derive(Clone, Copy)]
pub(crate) struct HeadsShape {
    pub(crate) m: usize,
    pub(crate) p0: usize,
    pub(crate) context: usize,
    pub(crate) key_heads: usize,
    pub(crate) value_heads: usize,
    pub(crate) value_dim: usize,
    pub(crate) conv_ld: usize,
    pub(crate) ld: usize,
    pub(crate) z_off: usize,
    pub(crate) beta_off: usize,
    pub(crate) alpha_off: usize,
    pub(crate) form: GdnHeadsForm,
}

/// The weights and the widths of one delta-rule layer.
pub(crate) struct Delta<'a, D: Device = DefaultDevice> {
    pub(crate) rule: Rule<'a, D>,
    pub(crate) out: &'a D::Weight,
    /// The taps of every convolved column.
    pub(crate) conv: D::Range<'a>,
    /// The decay scale of every value head.
    pub(crate) a: D::Range<'a>,
    /// The decay bias: one per value head, or one per key channel under [`Rule::Channels`].
    pub(crate) dt_bias: D::Range<'a>,
    pub(crate) norm: D::Range<'a>,
    pub(crate) key_heads: usize,
    pub(crate) key_dim: usize,
    pub(crate) value_heads: usize,
    pub(crate) value_dim: usize,
    pub(crate) conv_kernel: usize,
    /// Columns of the strided row the convolution covers.
    pub(crate) conv_dim: usize,
}

impl<D: Device> Clone for Delta<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Delta<'_, D> {}

/// How a layer forms its decay and its write strength.
pub(crate) enum Rule<'a, D: Device = DefaultDevice> {
    /// One decay and one write strength per value head. The input projections write one row side by
    /// side in order. The fields are the query, key, and value inputs, the gate input, the write
    /// logit, and the decay logit of every head. A file stores them as two matrices (the first four
    /// fused, the two logits fused) or as four.
    Heads { inputs: [Option<&'a D::Weight>; 4] },
    /// One decay per key channel.
    Channels(Channels<'a, D>),
    /// Per-head Gated DeltaProduct with `householders` sequential Householder updates per token
    /// (`q`, `k`, `v`, `gate`, `alpha`, `beta` projected separately and batched across chunk rows).
    #[allow(
        dead_code,
        reason = "shared Householder DeltaProduct rule wired by Slice 2C"
    )]
    Householder(Householder<'a, D>),
}

impl<D: Device> Clone for Rule<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Rule<'_, D> {}

/// The weights of the per-channel rule. The F16 or BF16 matrices read the f32 input rows.
pub(crate) struct Channels<'a, D: Device = DefaultDevice> {
    pub(crate) q: &'a D::Weight,
    pub(crate) k: &'a D::Weight,
    pub(crate) v: &'a D::Weight,
    pub(crate) gate: &'a D::Weight,
    /// The two factors of the decay projection, `rank` wide between them.
    pub(crate) decay_a: (D::Range<'a>, super::rows::HalfDtype),
    pub(crate) decay_b: (D::Range<'a>, super::rows::HalfDtype),
    pub(crate) rank: usize,
    /// The write strength logit of every head, and what the value adds to it.
    pub(crate) beta: (D::Range<'a>, super::rows::HalfDtype),
    pub(crate) delta: (D::Range<'a>, super::rows::HalfDtype),
    /// The log of the smallest decay.
    pub(crate) lower_bound: f32,
    pub(crate) norm_eps: f32,
}

impl<D: Device> Clone for Channels<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Channels<'_, D> {}

/// The weights of the Householder Gated DeltaProduct rule.
#[allow(
    dead_code,
    reason = "shared Householder DeltaProduct weights wired by Slice 2C"
)]
pub(crate) struct Householder<'a, D: Device = DefaultDevice> {
    pub(crate) q: &'a D::Weight,
    pub(crate) k: &'a D::Weight,
    pub(crate) v: &'a D::Weight,
    pub(crate) gate: &'a D::Weight,
    pub(crate) alpha: &'a D::Weight,
    pub(crate) beta: &'a D::Weight,
    pub(crate) householders: usize,
    pub(crate) eps: f32,
    pub(crate) decay_min: Option<f32>,
}

impl<D: Device> Clone for Householder<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Householder<'_, D> {}

/// The rows the per-channel rule works in beside [`DeltaRows`].
pub(crate) struct ChannelRows<'a, D: Device = DefaultDevice> {
    /// Rows of `rank` floats.
    pub(crate) low: &'a D::Buffer,
    /// Rows of one float per channel: the decay logits, then the decay, and the gate inputs.
    pub(crate) decay_in: &'a D::Buffer,
    pub(crate) decay: &'a D::Buffer,
    pub(crate) gate_in: &'a D::Buffer,
    /// Rows of one float per head.
    pub(crate) beta: &'a D::Buffer,
    pub(crate) delta: &'a D::Buffer,
    /// The `[gate | strength]` rows the scan reads.
    pub(crate) strengths: &'a D::Buffer,
}

impl<D: Device> Clone for ChannelRows<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for ChannelRows<'_, D> {}

/// The widths of a delta-rule layer.
#[derive(Clone, Copy)]
pub(crate) struct Dims {
    pub(crate) key_heads: usize,
    pub(crate) key_dim: usize,
    pub(crate) value_heads: usize,
    pub(crate) value_dim: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) conv_dim: usize,
}

/// The tensors of one delta-rule layer by their names in the weight map.
pub(crate) struct DeltaNames {
    pub(crate) rule: RuleNames,
    pub(crate) out: String,
    pub(crate) conv: String,
    pub(crate) a: String,
    pub(crate) dt_bias: String,
    pub(crate) norm: String,
}

pub(crate) enum RuleNames {
    /// The input projections in row order, two names or four.
    Heads { inputs: Vec<String> },
    Channels {
        /// The query, key, value and gate projections.
        inputs: [String; 4],
        decay_a: String,
        decay_b: String,
        rank: usize,
        beta: String,
        delta: String,
        lower_bound: f32,
        norm_eps: f32,
    },
    #[allow(
        dead_code,
        reason = "shared Householder DeltaProduct names wired by Slice 2C"
    )]
    Householder {
        /// The query, key, value, gate, alpha and beta projections.
        inputs: [String; 6],
        householders: usize,
        eps: f32,
        decay_min: Option<f32>,
    },
}

impl DeltaNames {
    /// The names a GGUF gives the layer of block `stem` under [`RuleNames::Heads`].
    pub(crate) fn fused(stem: &str) -> Self {
        let n = |name: &str| format!("{stem}.{name}");
        Self {
            rule: RuleNames::Heads {
                inputs: vec![n("attn_qkv_gate.weight"), n("ssm_beta_alpha.weight")],
            },
            ..Self::split(stem)
        }
    }

    /// The names of a file that stores the four input projections apart.
    pub(crate) fn split(stem: &str) -> Self {
        let n = |name: &str| format!("{stem}.{name}");
        Self {
            rule: RuleNames::Heads {
                inputs: ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"]
                    .map(|name| n(&format!("{name}.weight")))
                    .to_vec(),
            },
            out: n("ssm_out.weight"),
            conv: n("ssm_conv1d.weight"),
            a: n("ssm_a"),
            dt_bias: n("ssm_dt.bias"),
            norm: n("ssm_norm.weight"),
        }
    }

    /// Every tensor the layer names.
    pub(crate) fn tensors(&self) -> Vec<&str> {
        let mut names: Vec<&str> = match &self.rule {
            RuleNames::Heads { inputs } => inputs.iter().map(String::as_str).collect(),
            RuleNames::Channels {
                inputs,
                decay_a,
                decay_b,
                beta,
                delta,
                ..
            } => inputs
                .iter()
                .chain([decay_a, decay_b, beta, delta])
                .map(String::as_str)
                .collect(),
            RuleNames::Householder { inputs, .. } => inputs.iter().map(String::as_str).collect(),
        };
        names.extend(
            [&self.out, &self.conv, &self.a, &self.dt_bias, &self.norm].map(String::as_str),
        );
        names
    }

    /// Dense 2D projection tensors the layer resolves through `map.native` (excludes raw 1D/conv
    /// tensors and channel-rule raw parameters).
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn dense_tensors(&self) -> Vec<&str> {
        let mut names: Vec<&str> = match &self.rule {
            RuleNames::Heads { inputs } => inputs.iter().map(String::as_str).collect(),
            RuleNames::Channels { inputs, .. } => inputs.iter().map(String::as_str).collect(),
            RuleNames::Householder { inputs, .. } => inputs.iter().map(String::as_str).collect(),
        };
        names.push(&self.out);
        names
    }

    /// The layer over the tensors of `map` on [`DefaultDevice`].
    pub(crate) fn resolve<'a>(
        &self,
        map: &Map<'a, DefaultDevice>,
        dims: Dims,
    ) -> Result<Delta<'a, DefaultDevice>, EngError> {
        self.resolve_on::<DefaultDevice>(map, dims)
    }

    /// The layer over the tensors of `map` on device `D`.
    pub(crate) fn resolve_on<'a, D: Device>(
        &self,
        map: &Map<'a, D>,
        dims: Dims,
    ) -> Result<Delta<'a, D>, EngError> {
        let rule = match &self.rule {
            RuleNames::Heads { inputs: names } => {
                let mut inputs = [None; 4];
                if names.len() > inputs.len() {
                    return Err(EngError::BadRequest(format!(
                        "{}: a delta layer names {} input projections",
                        map.family,
                        names.len()
                    )));
                }
                for (slot, name) in inputs.iter_mut().zip(names) {
                    *slot = Some(map.native(name)?);
                }
                let rows: usize = inputs.iter().flatten().map(|w| D::weight_rows(w)).sum();
                let want = dims.conv_dim + dims.value_heads * (dims.value_dim + 2);
                if rows != want {
                    return Err(EngError::BadRequest(format!(
                        "{}: the delta input projections write {rows} columns, the rule reads {want}",
                        map.family
                    )));
                }
                Rule::Heads { inputs }
            }
            RuleNames::Channels {
                inputs: [q, k, v, gate],
                decay_a,
                decay_b,
                rank,
                beta,
                delta,
                lower_bound,
                norm_eps,
            } => Rule::Channels(Channels {
                q: map.native(q)?,
                k: map.native(k)?,
                v: map.native(v)?,
                gate: map.native(gate)?,
                decay_a: map.raw_half(decay_a)?,
                decay_b: map.raw_half(decay_b)?,
                rank: *rank,
                beta: map.raw_half(beta)?,
                delta: map.raw_half(delta)?,
                lower_bound: *lower_bound,
                norm_eps: *norm_eps,
            }),
            RuleNames::Householder {
                inputs: [q, k, v, gate, alpha, beta],
                householders,
                eps,
                decay_min,
            } => {
                if !(1..=8).contains(householders)
                    || !(1..=128).contains(&dims.key_heads)
                    || dims.value_heads != dims.key_heads
                    || !(1..=256).contains(&dims.key_dim)
                    || !(1..=256).contains(&dims.value_dim)
                    || dims.conv_kernel != 4
                    || !eps.is_finite()
                    || *eps <= 0.0
                    || decay_min.is_some_and(|v| !v.is_finite())
                {
                    return Err(EngError::BadRequest(format!(
                        "{}: Householder DeltaProduct geometry or scalar parameter out of bounds",
                        map.family
                    )));
                }
                Rule::Householder(Householder {
                    q: map.native(q)?,
                    k: map.native(k)?,
                    v: map.native(v)?,
                    gate: map.native(gate)?,
                    alpha: map.native(alpha)?,
                    beta: map.native(beta)?,
                    householders: *householders,
                    eps: *eps,
                    decay_min: *decay_min,
                })
            }
        };
        Ok(Delta {
            rule,
            out: map.native(&self.out)?,
            conv: map.raw(&self.conv)?,
            a: map.raw(&self.a)?,
            dt_bias: map.raw(&self.dt_bias)?,
            norm: map.raw(&self.norm)?,
            key_heads: dims.key_heads,
            key_dim: dims.key_dim,
            value_heads: dims.value_heads,
            value_dim: dims.value_dim,
            conv_kernel: dims.conv_kernel,
            conv_dim: dims.conv_dim,
        })
    }
}

impl<'a, D: Device> Delta<'a, D> {
    /// The quantized projections of the layer, inputs first and the output last.
    #[cfg(test)]
    pub(crate) fn projections(&self) -> impl Iterator<Item = &'a D::Weight> {
        let (inputs, extra) = match self.rule {
            Rule::Heads { inputs } => (inputs, [None; 2]),
            Rule::Channels(c) => ([Some(c.q), Some(c.k), Some(c.v), Some(c.gate)], [None; 2]),
            Rule::Householder(h) => (
                [Some(h.q), Some(h.k), Some(h.v), Some(h.gate)],
                [Some(h.alpha), Some(h.beta)],
            ),
        };
        inputs.into_iter().chain(extra).flatten().chain([self.out])
    }

    /// Floats of the convolution ring of one visit.
    pub(crate) fn ring_floats(&self) -> usize {
        self.conv_dim * (self.conv_kernel - 1)
    }

    /// Floats of the record of one visit.
    pub(crate) fn record_floats(&self) -> usize {
        self.value_heads * self.key_dim * self.value_dim
    }
}

/// The rows a delta-rule visit works in.
pub(crate) struct DeltaRows<'a, D: Device = DefaultDevice> {
    /// The normed input rows.
    pub(crate) input: Rows<'a, D>,
    /// The strided rows the projections write.
    pub(crate) proj: &'a D::Buffer,
    pub(crate) conv_out: &'a D::Buffer,
    /// What the rule reads from the record, and its q8_1 rows.
    pub(crate) read: Rows<'a, D>,
    /// The mixer output rows, hidden wide.
    pub(crate) out: &'a D::Buffer,
    /// The rows of the per-channel rule, for a layer that follows it.
    pub(crate) channel: Option<ChannelRows<'a, D>>,
}

impl<D: Device> Clone for DeltaRows<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for DeltaRows<'_, D> {}

/// The carried state of one visit: its convolution ring and its record.
pub(crate) struct DeltaState<'a, D: Device = DefaultDevice> {
    pub(crate) ring: D::Range<'a>,
    pub(crate) record: D::Range<'a>,
    /// Rows of the context the scan may reach.
    pub(crate) context: usize,
}

/// One delta-rule visit over `n` rows whose first row sits at `p0`.
pub(crate) fn mix<D: Device>(
    io: &StepIo<'_, D>,
    layer: &Delta<'_, D>,
    rows: &DeltaRows<'_, D>,
    state: DeltaState<'_, D>,
    n: usize,
    p0: usize,
) -> Result<(), EngError> {
    mix_with_form(io, layer, rows, state, n, p0, GdnHeadsForm::GgmlSilu)
}

/// One delta-rule visit over `n` rows whose first row sits at `p0`, selecting the per-head
/// normalization and output-gate convention.
pub(crate) fn mix_with_form<D: Device>(
    io: &StepIo<'_, D>,
    layer: &Delta<'_, D>,
    rows: &DeltaRows<'_, D>,
    state: DeltaState<'_, D>,
    n: usize,
    p0: usize,
    form: GdnHeadsForm,
) -> Result<(), EngError> {
    let (vh, vd, conv_dim) = (layer.value_heads, layer.value_dim, layer.conv_dim);
    let (hidden, read_floats) = (D::weight_rows(layer.out), vh * vd);
    let read_f32 = f32_rows(io, rows.read.f32, "what it reads")?;
    if let Rule::Householder(hh) = layer.rule {
        return mix_householder(
            io,
            layer,
            hh,
            rows,
            read_f32,
            SteppedState {
                state,
                checkpoints: None,
            },
            n,
        );
    }
    // The row the convolution reads: `ld` floats apart, the projections at their columns.
    let (ld, parts) = match layer.rule {
        Rule::Heads { inputs } => (
            inputs.iter().flatten().map(|w| D::weight_rows(w)).sum(),
            inputs,
        ),
        Rule::Channels(c) => (conv_dim, [Some(c.q), Some(c.k), Some(c.v), None]),
        Rule::Householder(_) => unreachable!("handled above"),
    };
    let roles = match layer.rule {
        Rule::Heads { .. } => ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"],
        Rule::Channels(_) => ["attn_qkv", "attn_qkv", "attn_qkv", ""],
        Rule::Householder(_) => unreachable!("handled above"),
    };
    let proj = floats::<D>(rows.proj, n * ld)?;
    let mut col_off = 0;
    for (role, weight) in roles
        .into_iter()
        .zip(parts)
        .filter_map(|(r, w)| w.map(|w| (r, w)))
    {
        let out = Out {
            dst: proj,
            ld,
            col_off,
        };
        io.project_role_into(role, weight, rows.input, n, out)?;
        col_off += D::weight_rows(weight);
    }
    conv::strided_rows::<D>(
        io.ctx,
        io.stream,
        ConvVariant::Silu,
        ConvRing::<D>::oldest_first(state.ring, conv_dim, layer.conv_kernel),
        StridedRows {
            // One row hands over the convolved columns alone.
            input: floats::<D>(rows.proj, if n == 1 { conv_dim } else { n * ld })?,
            taps: D::range_slice(layer.conv, 0, conv_dim * layer.conv_kernel * F32)?,
            out: floats::<D>(rows.conv_out, n * conv_dim)?,
            rows: n,
            ld,
        },
    )?;
    let (conv, read) = (
        floats::<D>(rows.conv_out, n * conv_dim)?,
        floats::<D>(read_f32, n * read_floats)?,
    );
    let (a, norm_w) = (
        D::range_slice(layer.a, 0, vh * F32)?,
        D::range_slice(layer.norm, 0, vd * F32)?,
    );
    match layer.rule {
        Rule::Heads { .. } => {
            // The two logits follow the convolved columns and the gate input.
            let fused = conv_dim + read_floats;
            let dt_bias = D::range_slice(layer.dt_bias, 0, vh * F32)?;
            D::gdn_delta_heads(
                io,
                HeadsShape {
                    m: n,
                    p0,
                    context: state.context,
                    key_heads: layer.key_heads,
                    value_heads: vh,
                    value_dim: vd,
                    conv_ld: conv_dim,
                    ld,
                    z_off: conv_dim,
                    beta_off: fused,
                    alpha_off: fused + vh,
                    form,
                },
                conv,
                proj,
                a,
                dt_bias,
                norm_w,
                state.record,
                read,
            )?;
        }
        Rule::Channels(c) => {
            let x = f32_rows(io, rows.input.f32, "its low-rank projections")?;
            let Some(r) = rows.channel else {
                return Err(EngError::BadRequest(format!(
                    "{}: the per-channel delta rule has no rows to work in",
                    io.family
                )));
            };
            D::gdn_delta_channels(
                io,
                layer,
                c,
                rows.input,
                x,
                r,
                conv,
                a,
                norm_w,
                state.record,
                state.context,
                read,
                n,
                p0,
            )?;
        }
        Rule::Householder(_) => unreachable!("handled above"),
    }
    if io.reads_q8(layer.out, rows.read, n) {
        // Each rule keeps the quantizer its rows were first served with: the two round a tie
        // differently, and a model's bytes follow the one it reads.
        match layer.rule {
            Rule::Heads { .. } => D::quantize_q8_1_rows(io, read, rows.read.q8, read_floats, n)?,
            Rule::Channels(_) => {
                D::quantize_gated_q8(io, n, read_floats, read_f32, rows.read.q8)?;
            }
            Rule::Householder(_) => unreachable!("handled above"),
        }
    }
    io.project_role_into(
        "ssm_out",
        layer.out,
        rows.read,
        n,
        Out::packed(rows.out, n, hidden)?,
    )
}

/// Runs batched DeltaNet projections and output projection with per-slot conv and state updates.
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "shared multi-session delta mixer for unified-memory batched windows"
    )
)]
pub(crate) fn mix_multi_state<D: Device>(
    io: &StepIo<'_, D>,
    layer: &Delta<'_, D>,
    rows: &DeltaRows<'_, D>,
    states: &[DeltaState<'_, D>],
    positions: &[usize],
    form: GdnHeadsForm,
) -> Result<(), EngError> {
    if states.is_empty() || states.len() != positions.len() {
        return Err(EngError::BadRequest(format!(
            "{}: multi-state delta requires equal nonempty states and positions",
            io.family
        )));
    }
    match layer.rule {
        Rule::Heads { inputs } => {
            mix_multi_state_heads(io, layer, inputs, rows, states, positions, form)
        }
        Rule::Channels(c) => mix_multi_state_channels(io, layer, c, rows, states, positions),
        Rule::Householder(_) => Err(EngError::BadRequest(format!(
            "{}: multi-state delta does not support Rule::Householder",
            io.family
        ))),
    }
}

#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "shared multi-session delta mixer for unified-memory batched windows"
    )
)]
fn mix_multi_state_heads<D: Device>(
    io: &StepIo<'_, D>,
    layer: &Delta<'_, D>,
    inputs: [Option<&D::Weight>; 4],
    rows: &DeltaRows<'_, D>,
    states: &[DeltaState<'_, D>],
    positions: &[usize],
    form: GdnHeadsForm,
) -> Result<(), EngError> {
    let n = states.len();
    let (vh, vd, conv_dim) = (layer.value_heads, layer.value_dim, layer.conv_dim);
    let (hidden, read_floats) = (D::weight_rows(layer.out), vh * vd);
    let read_f32 = f32_rows(io, rows.read.f32, "what it reads")?;
    let ld: usize = inputs.iter().flatten().map(|w| D::weight_rows(w)).sum();
    let roles = ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"];
    let proj = floats::<D>(rows.proj, n * ld)?;
    let mut col_off = 0;
    for (role, weight) in roles
        .into_iter()
        .zip(inputs)
        .filter_map(|(r, w)| w.map(|w| (r, w)))
    {
        let out = Out {
            dst: proj,
            ld,
            col_off,
        };
        io.project_role_into(role, weight, rows.input, n, out)?;
        col_off += D::weight_rows(weight);
    }
    let taps = D::range_slice(layer.conv, 0, conv_dim * layer.conv_kernel * F32)?;
    let conv_all = floats::<D>(rows.conv_out, n * conv_dim)?;
    let read_all = floats::<D>(read_f32, n * read_floats)?;
    let (a, norm_w, dt_bias) = (
        D::range_slice(layer.a, 0, vh * F32)?,
        D::range_slice(layer.norm, 0, vd * F32)?,
        D::range_slice(layer.dt_bias, 0, vh * F32)?,
    );
    let fused = conv_dim + read_floats;
    for (r, (state, &pos)) in states.iter().zip(positions).enumerate() {
        let row_proj = D::range_slice(proj, r * ld * F32, ld * F32)?;
        let row_conv_in = D::range_slice(row_proj, 0, conv_dim * F32)?;
        let row_conv = D::range_slice(conv_all, r * conv_dim * F32, conv_dim * F32)?;
        let row_read = D::range_slice(read_all, r * read_floats * F32, read_floats * F32)?;
        conv::strided_rows::<D>(
            io.ctx,
            io.stream,
            ConvVariant::Silu,
            ConvRing::<D>::oldest_first(state.ring, conv_dim, layer.conv_kernel),
            StridedRows {
                input: row_conv_in,
                taps,
                out: row_conv,
                rows: 1,
                ld,
            },
        )?;
        D::gdn_delta_heads(
            io,
            HeadsShape {
                m: 1,
                p0: pos,
                context: state.context,
                key_heads: layer.key_heads,
                value_heads: vh,
                value_dim: vd,
                conv_ld: conv_dim,
                ld,
                z_off: conv_dim,
                beta_off: fused,
                alpha_off: fused + vh,
                form,
            },
            row_conv,
            row_proj,
            a,
            dt_bias,
            norm_w,
            state.record,
            row_read,
        )?;
    }
    if io.reads_q8(layer.out, rows.read, n) {
        D::quantize_q8_1_rows(io, read_all, rows.read.q8, read_floats, n)?;
    }
    io.project_role_into(
        "ssm_out",
        layer.out,
        rows.read,
        n,
        Out::packed(rows.out, n, hidden)?,
    )
}

#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "shared multi-session delta mixer for unified-memory batched windows"
    )
)]
fn mix_multi_state_channels<D: Device>(
    io: &StepIo<'_, D>,
    layer: &Delta<'_, D>,
    c: Channels<'_, D>,
    rows: &DeltaRows<'_, D>,
    states: &[DeltaState<'_, D>],
    positions: &[usize],
) -> Result<(), EngError> {
    let n = states.len();
    let (vh, vd, conv_dim) = (layer.value_heads, layer.value_dim, layer.conv_dim);
    let (hidden, read_floats) = (D::weight_rows(layer.out), vh * vd);
    let read_f32 = f32_rows(io, rows.read.f32, "what it reads")?;
    let x = f32_rows(io, rows.input.f32, "its low-rank projections")?;
    let Some(channel_rows) = rows.channel else {
        return Err(EngError::BadRequest(format!(
            "{}: the per-channel delta rule has no rows to work in",
            io.family
        )));
    };
    let proj = floats::<D>(rows.proj, n * conv_dim)?;
    let mut col_off = 0;
    for weight in [c.q, c.k, c.v] {
        let out = Out {
            dst: proj,
            ld: conv_dim,
            col_off,
        };
        io.project_role_into("attn_qkv", weight, rows.input, n, out)?;
        col_off += D::weight_rows(weight);
    }
    let taps = D::range_slice(layer.conv, 0, conv_dim * layer.conv_kernel * F32)?;
    let conv_all = floats::<D>(rows.conv_out, n * conv_dim)?;
    let read_all = floats::<D>(read_f32, n * read_floats)?;
    let (a, norm_w) = (
        D::range_slice(layer.a, 0, vh * F32)?,
        D::range_slice(layer.norm, 0, vd * F32)?,
    );
    for (r, state) in states.iter().enumerate() {
        conv::strided_rows::<D>(
            io.ctx,
            io.stream,
            ConvVariant::Silu,
            ConvRing::<D>::oldest_first(state.ring, conv_dim, layer.conv_kernel),
            StridedRows {
                input: D::range_slice(proj, r * conv_dim * F32, conv_dim * F32)?,
                taps,
                out: D::range_slice(conv_all, r * conv_dim * F32, conv_dim * F32)?,
                rows: 1,
                ld: conv_dim,
            },
        )?;
    }
    D::gdn_delta_channels_multi_state(
        io,
        layer,
        c,
        rows.input,
        x,
        channel_rows,
        conv_all,
        a,
        norm_w,
        states,
        positions,
        read_all,
    )?;
    if io.reads_q8(layer.out, rows.read, n) {
        D::quantize_gated_q8(io, n, read_floats, read_f32, rows.read.q8)?;
    }
    io.project_role_into(
        "ssm_out",
        layer.out,
        rows.read,
        n,
        Out::packed(rows.out, n, hidden)?,
    )
}

/** Copies the recurrent state after row `r` into that row's checkpoint. The walk is generic over its
 * device. The checkpoint store is CUDA-only, so the CUDA dispatch binds the store to this sink. The
 * walk stays free of CUDA types.
 */
type RowCheckpoints<'a, D> =
    &'a dyn Fn(usize, <D as Device>::Range<'_>, <D as Device>::Range<'_>) -> Result<(), EngError>;

/// Copies row `row`'s recurrent state into its checkpoint: the ring, then the record, at the sizes the
/// walk's layer names. Both checkpointed walks write through this one function. A walk without a store
/// passes `None` and keeps nothing.
#[cfg(feature = "native-cuda")]
fn snapshot_row(
    io: &StepIo<'_, super::rows::Cuda>,
    store: Option<&super::state::RunningCheckpoints>,
    row: usize,
    slot: usize,
    row_bytes: (usize, usize),
    ring: <super::rows::Cuda as Device>::Range<'_>,
    record: <super::rows::Cuda as Device>::Range<'_>,
) -> Result<(), EngError> {
    let Some(store) = store else {
        return Ok(());
    };
    let (ckpt_ring, ckpt_record) = store.ranges_for(row, slot, row_bytes.0, row_bytes.1)?;
    io.ctx.copy_device_pinned(io.stream, ring, ckpt_ring)?;
    io.ctx.copy_device_pinned(io.stream, record, ckpt_record)
}

/// The recurrent state of a Householder walk, with the checkpoint sink that takes each row's
/// state after that row steps. `SteppedState` borrows the state for `'s`, a lifetime of the
/// caller. It borrows the sink for `'c`, a separate lifetime. The CUDA dispatch builds the sink
/// as a closure over locals of one call statement. One shared lifetime would make that borrow
/// last as long as the caller's.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "read by the native-cuda walk only")
)]
struct SteppedState<'s, 'c, D: Device> {
    state: DeltaState<'s, D>,
    checkpoints: Option<RowCheckpoints<'c, D>>,
}

/// Batches all Householder DeltaProduct input/output projections across `n` chunk rows, then
/// steps `BlockOp::gdp_step` on-device per token with zero host round-trips or mid-layer syncs.
/// A walk that keeps per-row checkpoints carries them next to its state. The walk snapshots the
/// state after rows `0..n - 1`, so a partial acceptance rolls back on-device.
#[cfg_attr(not(feature = "native-cuda"), allow(unused_variables))]
fn mix_householder<D: Device>(
    io: &StepIo<'_, D>,
    layer: &Delta<'_, D>,
    hh: Householder<'_, D>,
    rows: &DeltaRows<'_, D>,
    read_f32: &D::Buffer,
    stepped: SteppedState<'_, '_, D>,
    n: usize,
) -> Result<(), EngError> {
    #[cfg(not(feature = "native-cuda"))]
    {
        Err(EngError::BadRequest(format!(
            "{}: the Householder DeltaProduct mixer requires native-cuda",
            io.family
        )))
    }
    #[cfg(feature = "native-cuda")]
    {
        let SteppedState { state, checkpoints } = stepped;
        let (vh, vd, qkh, kd, conv_dim) = (
            layer.value_heads,
            layer.value_dim,
            layer.key_heads,
            layer.key_dim,
            layer.conv_dim,
        );
        let (hidden, inner) = (
            D::weight_rows(layer.out),
            vh.checked_mul(vd).ok_or_else(|| {
                EngError::BadRequest(format!("{}: GDP inner dim overflows", io.family))
            })?,
        );
        let q_dim = qkh.checked_mul(kd).ok_or_else(|| {
            EngError::BadRequest(format!("{}: GDP query dim overflows", io.family))
        })?;
        let k_dim = q_dim
            .checked_mul(hh.householders)
            .ok_or_else(|| EngError::BadRequest(format!("{}: GDP key dim overflows", io.family)))?;
        let v_dim = inner.checked_mul(hh.householders).ok_or_else(|| {
            EngError::BadRequest(format!("{}: GDP value dim overflows", io.family))
        })?;
        let expected_conv = q_dim
            .checked_add(k_dim)
            .and_then(|s| s.checked_add(v_dim))
            .ok_or_else(|| {
                EngError::BadRequest(format!("{}: GDP conv dim overflows", io.family))
            })?;
        let beta_w = qkh.checked_mul(hh.householders).ok_or_else(|| {
            EngError::BadRequest(format!("{}: GDP beta dim overflows", io.family))
        })?;
        if n == 0
            || !(1..=128).contains(&qkh)
            || vh != qkh
            || !(1..=256).contains(&kd)
            || !(1..=256).contains(&vd)
            || layer.conv_kernel != 4
            || !(1..=8).contains(&hh.householders)
            || !hh.eps.is_finite()
            || hh.eps <= 0.0
            || hh.decay_min.is_some_and(|v| !v.is_finite())
            || conv_dim != expected_conv
            || D::weight_rows(hh.q) != q_dim
            || D::weight_rows(hh.k) != k_dim
            || D::weight_rows(hh.v) != v_dim
            || D::weight_rows(hh.gate) != inner
            || D::weight_rows(hh.alpha) != qkh
            || D::weight_rows(hh.beta) != beta_w
        {
            return Err(EngError::BadRequest(format!(
                "{}: Householder DeltaProduct weight shapes do not match layer geometry",
                io.family
            )));
        }
        let ld = conv_dim
            .checked_add(inner)
            .and_then(|s| s.checked_add(qkh))
            .and_then(|s| s.checked_add(beta_w))
            .ok_or_else(|| {
                EngError::BadRequest(format!("{}: GDP projection stride overflows", io.family))
            })?;
        let proj = floats::<D>(
            rows.proj,
            n.checked_mul(ld).ok_or_else(|| {
                EngError::BadRequest(format!("{}: GDP projection rows overflow", io.family))
            })?,
        )?;
        let parts = [
            ("attn_q", hh.q),
            ("attn_k", hh.k),
            ("attn_v", hh.v),
            ("attn_gate", hh.gate),
            ("ssm_alpha", hh.alpha),
            ("ssm_beta", hh.beta),
        ];
        let mut col_off = 0usize;
        for (role, weight) in parts {
            io.project_role_into(
                role,
                weight,
                rows.input,
                n,
                Out {
                    dst: proj,
                    ld,
                    col_off,
                },
            )?;
            col_off += D::weight_rows(weight);
        }
        let taps = D::range_slice(layer.conv, 0, conv_dim * layer.conv_kernel * F32)?;
        let a_w = D::range_slice(layer.a, 0, vh * F32)?;
        let dt_bias = D::range_slice(layer.dt_bias, 0, vh * F32)?;
        let norm_w = D::range_slice(layer.norm, 0, inner * F32)?;
        let ring = D::range_slice(state.ring, 0, conv_dim * 3 * F32)?;
        let record = D::range_slice(state.record, 0, inner * kd * F32)?;
        let (gate_off, alpha_off) = (conv_dim, conv_dim + inner);
        let beta_off = alpha_off + qkh;
        for r in 0..n {
            let base = r * ld;
            let raw = D::buffer_range(rows.proj, base * F32, conv_dim * F32)?;
            let gate = D::buffer_range(rows.proj, (base + gate_off) * F32, inner * F32)?;
            let alpha = D::buffer_range(rows.proj, (base + alpha_off) * F32, qkh * F32)?;
            let beta = D::buffer_range(rows.proj, (base + beta_off) * F32, beta_w * F32)?;
            let out_row = D::buffer_range(read_f32, r * inner * F32, inner * F32)?;
            let mixed_row = D::buffer_range(rows.conv_out, r * conv_dim * F32, conv_dim * F32)?;
            D::gdn_delta_householder(
                io,
                (qkh, kd, vh, vd),
                (layer.conv_kernel, hh.householders),
                (hh.eps, hh.decay_min),
                (raw, alpha, beta, gate),
                (taps, a_w, dt_bias, norm_w),
                (ring, record, out_row, mixed_row),
            )?;
            // The row stepped `ring` and `record` in place, so both buffers are the exact state
            // after row `r`. A partial acceptance restores row `k - 1`; a full one keeps the live state.
            if r + 1 < n
                && let Some(snapshot) = checkpoints
            {
                snapshot(r, state.ring, state.record)?;
            }
        }
        let read = floats::<D>(read_f32, n * inner)?;
        if io.reads_q8(layer.out, rows.read, n) {
            D::quantize_q8_1_rows(io, read, rows.read.q8, inner, n)?;
        }
        io.project_role_into(
            "ssm_out",
            layer.out,
            rows.read,
            n,
            Out::packed(rows.out, n, hidden)?,
        )
    }
}

/// CUDA-only variant of [`mix`] for multi-row speculative verify windows (`n > 1`). It batches
/// input and output projections across all `n` rows. It steps the causal convolution and delta
/// recurrence one row at a time, so each row has the bits of a one-row step. A walk that keeps
/// per-row checkpoints passes them. With checkpoints, the call snapshots `state` after rows
/// `0..n - 1`, so partial acceptance rolls back on-device with zero trunk replay. A walk without
/// checkpoints passes `None`, and nothing is kept.
#[cfg(feature = "native-cuda")]
#[allow(
    dead_code,
    reason = "default GgmlSilu wrapper retained alongside mix_checkpointed_with_form; cited in window-parity-sweep.md"
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix_checkpointed(
    io: &StepIo<'_, super::rows::Cuda>,
    layer: &Delta<'_, super::rows::Cuda>,
    rows: &DeltaRows<'_, super::rows::Cuda>,
    state: DeltaState<'_, super::rows::Cuda>,
    slot: usize,
    checkpoints: Option<&super::state::RunningCheckpoints>,
    n: usize,
    p0: usize,
) -> Result<(), EngError> {
    mix_checkpointed_with_form(
        io,
        layer,
        rows,
        state,
        slot,
        checkpoints,
        n,
        p0,
        GdnHeadsForm::GgmlSilu,
    )
}

/// [`mix_checkpointed`] with an explicit per-head normalization and output-gate convention.
#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mix_checkpointed_with_form(
    io: &StepIo<'_, super::rows::Cuda>,
    layer: &Delta<'_, super::rows::Cuda>,
    rows: &DeltaRows<'_, super::rows::Cuda>,
    state: DeltaState<'_, super::rows::Cuda>,
    slot: usize,
    checkpoints: Option<&super::state::RunningCheckpoints>,
    n: usize,
    p0: usize,
    form: GdnHeadsForm,
) -> Result<(), EngError> {
    if n <= 1 {
        return mix_with_form(io, layer, rows, state, n, p0, form);
    }
    match layer.rule {
        Rule::Heads { .. } => {}
        Rule::Householder(hh) => {
            let read_f32 = f32_rows(io, rows.read.f32, "what it reads")?;
            let Some(store) = checkpoints else {
                return mix_householder(
                    io,
                    layer,
                    hh,
                    rows,
                    read_f32,
                    SteppedState {
                        state,
                        checkpoints: None,
                    },
                    n,
                );
            };
            let row_bytes = (layer.ring_floats() * F32, layer.record_floats() * F32);
            // The sink borrows this block's `slot` and `row_bytes`. It is a temporary of this statement,
            // and `SteppedState` gives it its own lifetime, so the borrow lasts exactly this call.
            return mix_householder(
                io,
                layer,
                hh,
                rows,
                read_f32,
                SteppedState {
                    state,
                    checkpoints: Some(&|row, ring, record| {
                        snapshot_row(io, Some(store), row, slot, row_bytes, ring, record)
                    }),
                },
                n,
            );
        }
        // The channel-decay rule steps all `n` rows in one call and has no per-row writer. Allocated
        // checkpoints would stay zeroed while `handles_window_rollback()` reports true, and a partial
        // acceptance would restore zeros: refuse rather than corrupt.
        // TODO(#755): the per-row writer for the channel-decay rule; this refusal goes with it.
        Rule::Channels(_) if checkpoints.is_some() => {
            return Err(EngError::BadRequest(format!(
                "{}: per-row recurrent checkpoints are allocated, but the channel-decay rule has no checkpoint writer",
                io.family
            )));
        }
        Rule::Channels(_) => return mix_with_form(io, layer, rows, state, n, p0, form),
    }
    let (vh, vd, conv_dim) = (layer.value_heads, layer.value_dim, layer.conv_dim);
    let (hidden, read_floats) = (
        <super::rows::Cuda as Device>::weight_rows(layer.out),
        vh * vd,
    );
    let read_f32 = f32_rows(io, rows.read.f32, "what it reads")?;
    let Rule::Heads { inputs } = layer.rule else {
        unreachable!("checked above");
    };
    let ld: usize = inputs
        .iter()
        .flatten()
        .map(|w| <super::rows::Cuda as Device>::weight_rows(w))
        .sum();
    let roles = ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"];
    let proj = floats::<super::rows::Cuda>(rows.proj, n * ld)?;
    let mut col_off = 0;
    for (role, weight) in roles
        .into_iter()
        .zip(inputs)
        .filter_map(|(r, w)| w.map(|w| (r, w)))
    {
        let out = Out {
            dst: proj,
            ld,
            col_off,
        };
        io.project_role_into(role, weight, rows.input, n, out)?;
        col_off += <super::rows::Cuda as Device>::weight_rows(weight);
    }

    let taps = layer.conv.slice(0, conv_dim * layer.conv_kernel * F32)?;
    let a = layer.a.slice(0, vh * F32)?;
    let dt_bias = layer.dt_bias.slice(0, vh * F32)?;
    let norm_w = layer.norm.slice(0, vd * F32)?;
    let fused = conv_dim + read_floats;
    let ring_bytes = layer.ring_floats() * F32;
    let record_bytes = layer.record_floats() * F32;

    for r in 0..n {
        let proj_row = rows.proj.range(r * ld * F32, ld * F32)?;
        let conv_in = rows.proj.range(r * ld * F32, conv_dim * F32)?;
        let conv_out_row = rows.conv_out.range(r * conv_dim * F32, conv_dim * F32)?;
        let read_row = read_f32.range(r * read_floats * F32, read_floats * F32)?;
        conv::strided_rows::<super::rows::Cuda>(
            io.ctx,
            io.stream,
            ConvVariant::Silu,
            ConvRing::<super::rows::Cuda>::oldest_first(state.ring, conv_dim, layer.conv_kernel),
            StridedRows {
                input: conv_in,
                taps,
                out: conv_out_row,
                rows: 1,
                ld,
            },
        )?;
        <super::rows::Cuda as Device>::gdn_delta_heads(
            io,
            HeadsShape {
                m: 1,
                p0: p0 + r,
                context: state.context,
                key_heads: layer.key_heads,
                value_heads: vh,
                value_dim: vd,
                conv_ld: conv_dim,
                ld,
                z_off: conv_dim,
                beta_off: fused,
                alpha_off: fused + vh,
                form,
            },
            conv_out_row,
            proj_row,
            a,
            dt_bias,
            norm_w,
            state.record,
            read_row,
        )?;
        if r + 1 < n {
            snapshot_row(
                io,
                checkpoints,
                r,
                slot,
                (ring_bytes, record_bytes),
                state.ring,
                state.record,
            )?;
        }
    }

    let read = floats::<super::rows::Cuda>(read_f32, n * read_floats)?;
    if io.reads_q8(layer.out, rows.read, n) {
        <super::rows::Cuda as Device>::quantize_q8_1_rows(io, read, rows.read.q8, read_floats, n)?;
    }
    io.project_role_into(
        "ssm_out",
        layer.out,
        rows.read,
        n,
        Out::packed(rows.out, n, hidden)?,
    )
}

/// Returns the maximum Householder count across `RuleNames::Householder` layers, or `0`.
#[cfg_attr(
    not(any(feature = "native-cuda", test)),
    allow(
        dead_code,
        reason = "called by CUDA LoopStep scratch sizing and unit tests"
    )
)]
pub(crate) fn max_householders(layers: &[super::recipe::Layer]) -> usize {
    layers
        .iter()
        .filter_map(|layer| match &layer.mixer {
            super::recipe::Mixer::Delta { names, .. } => match &names.rule {
                RuleNames::Householder { householders, .. } => Some(*householders),
                _ => None,
            },
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

/// Conv channel count for a Householder DeltaProduct layer (`q + h*q + h*v`), or `0`.
#[cfg_attr(
    not(any(feature = "native-cuda", test)),
    allow(
        dead_code,
        reason = "called by CUDA LoopStep scratch sizing and unit tests"
    )
)]
pub(crate) fn householder_conv_dim(
    key_heads: usize,
    key_dim: usize,
    value_heads: usize,
    value_dim: usize,
    householders: usize,
) -> usize {
    if householders == 0 {
        return 0;
    }
    let q_dim = key_heads.saturating_mul(key_dim);
    let inner = value_heads.saturating_mul(value_dim);
    q_dim
        .saturating_add(q_dim.saturating_mul(householders))
        .saturating_add(inner.saturating_mul(householders))
}

/// Projection row stride for a Householder DeltaProduct layer (`conv + inner + qkh + h*qkh`), or `0`.
#[cfg_attr(
    not(any(feature = "native-cuda", test)),
    allow(
        dead_code,
        reason = "called by CUDA LoopStep scratch sizing and unit tests"
    )
)]
pub(crate) fn householder_proj_width(
    conv_dim: usize,
    key_heads: usize,
    value_heads: usize,
    value_dim: usize,
    householders: usize,
) -> usize {
    if householders == 0 {
        return 0;
    }
    let inner = value_heads.saturating_mul(value_dim);
    conv_dim
        .saturating_add(inner)
        .saturating_add(key_heads)
        .saturating_add(key_heads.saturating_mul(householders))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_plain_head_form_allows_graph_capture() {
        assert!(GdnHeadsForm::GgmlSilu.allows_graph_capture());
        assert!(
            !GdnHeadsForm::AddEpsSigmoid.allows_graph_capture(),
            "the add-epsilon sigmoid scan takes a host position a captured graph would bake"
        );
    }

    #[test]
    fn householder_dims_match_delta_product_contract() {
        assert_eq!(householder_conv_dim(24, 128, 24, 64, 0), 0);
        assert_eq!(householder_proj_width(0, 24, 24, 64, 0), 0);
        let conv = householder_conv_dim(24, 128, 24, 64, 3);
        let proj = householder_proj_width(conv, 24, 24, 64, 3);
        assert_eq!(conv, 16_896);
        assert_eq!(proj, 18_528);
    }
}
