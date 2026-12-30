//! The recipe of a model: one [`Layer`] per visit, each naming its tensors in the weight map,
//! and the one walk over them.
//!
//! A visit has two halves, a mixer and a feed-forward. Each half reads its input at the layer's
//! residual site, norms the input, runs its branch, and applies the branch at the site. A model
//! supplies the list, its widths, and the rows it works in. [`Walk`] is the walk every model runs.

use std::marker::PhantomData;
use std::ops::RangeInclusive;

use super::attend::{self, At, AttendRows};
use super::delta::{self, ChannelRows, DeltaNames, DeltaRows};
use super::depth::{BankRead, DepthSite};
use super::ffn;
use super::moe;
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use super::rows::HyperDtype;
#[cfg(feature = "native-cuda")]
use super::rows::raw;
use super::rows::{DefaultDevice, Device, Map, Norm, Rows, StepIo, q8};
use super::scratch::Core;
use super::site;
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use super::site::GatedWeights;
use super::site::MixWeights;
use super::state::State;
use super::walk::{Half, Visits};
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::resident::row_scale::RowScaleCall;
use crate::weights::query_gate::GateFuse;

/// One visit of a model.
pub(crate) struct Layer {
    /// The norm weights of the mixer half and of the feed-forward half. For `None`, the site's read
    /// writes the normed branch input itself, and the walk runs no norm for that half. A plain
    /// or routed site always takes one.
    pub(crate) norms: [Option<String>; 2],
    pub(crate) site: Site,
    pub(crate) mixer: Mixer,
    pub(crate) forward: Forward,
}

/// Optional per-visit additive bias (`x[r, d] += scale * bias[d]`) applied after `Half::Forward`.
#[derive(Clone, Debug)]
pub(crate) struct ForwardSteerConfig {
    pub(crate) tensors: Vec<Option<String>>,
    pub(crate) scale: f32,
    pub(crate) default_scale: f32,
    pub(crate) named_scales: Vec<(String, f32)>,
}

#[cfg(any(
    test,
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
impl ForwardSteerConfig {
    #[cfg(test)]
    pub(crate) fn fixed(tensors: Vec<Option<String>>, scale: f32) -> Self {
        Self {
            tensors,
            scale,
            default_scale: scale,
            named_scales: Vec::new(),
        }
    }

    pub(crate) fn with_presets(
        tensors: Vec<Option<String>>,
        default_scale: f32,
        named_scales: Vec<(String, f32)>,
    ) -> Self {
        Self {
            tensors,
            scale: default_scale,
            default_scale,
            named_scales,
        }
    }

    /// Normalizes `-0.0` to `+0.0` before comparing or hashing steering scale bits.
    pub(crate) fn normalized_scale_bits(scale: f32) -> u32 {
        if scale == 0.0 {
            0.0f32.to_bits()
        } else {
            scale.to_bits()
        }
    }

    pub(crate) fn is_default_scale(&self, scale: f32) -> bool {
        Self::normalized_scale_bits(scale) == Self::normalized_scale_bits(self.default_scale)
    }

    /// Resolves an optional per-request [`crate::tokenizer::ReasoningEffort`] to a scalar weight.
    ///
    /// `None` returns `default_scale`. `ReasoningEffort::None` resolves to `"none"` or
    /// `0.0` (unsteered base model) on absence. Any other effort must match `named_scales` verbatim.
    pub(crate) fn resolve_effort(
        &self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Result<f32, EngError> {
        let Some(effort) = effort else {
            return Ok(self.default_scale);
        };
        let wanted = effort.as_str();
        if let Some((_, scale)) = self.named_scales.iter().find(|(name, _)| name == wanted) {
            return Ok(*scale);
        }
        if effort == crate::tokenizer::ReasoningEffort::None {
            return Ok(0.0);
        }
        let allowed: Vec<&str> = self
            .named_scales
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        Err(EngError::BadRequest(format!(
            "unsupported reasoning_effort {wanted:?} for forward steering (supported: {allowed:?})"
        )))
    }

    pub(crate) fn validate(&self, family: &str, visits: usize) -> Result<(), EngError> {
        for (label, value) in [("scale", self.scale), ("default_scale", self.default_scale)] {
            if !value.is_finite() || value < 0.0 {
                return Err(EngError::BadRequest(format!(
                    "{family}: forward_steer {label} {value} must be finite and non-negative"
                )));
            }
        }
        if self.tensors.len() != visits {
            return Err(EngError::BadRequest(format!(
                "{family}: forward_steer tensors length {} does not match {visits} visits",
                self.tensors.len()
            )));
        }
        for (idx, (name, value)) in self.named_scales.iter().enumerate() {
            if name.is_empty() {
                return Err(EngError::BadRequest(format!(
                    "{family}: forward_steer named_scales[{idx}] name must be non-empty"
                )));
            }
            if !value.is_finite() || *value < 0.0 {
                return Err(EngError::BadRequest(format!(
                    "{family}: forward_steer scale {value} for effort {name:?} must be finite and non-negative"
                )));
            }
            if self.named_scales[..idx]
                .iter()
                .any(|(prev, _)| prev == name)
            {
                return Err(EngError::BadRequest(format!(
                    "{family}: duplicate forward_steer effort name {name:?}"
                )));
            }
        }
        Ok(())
    }

    /// Rejects any steering tensor attached to a visit whose feed-forward branch is [`Forward::None`].
    pub(crate) fn validate_for_layers(
        &self,
        family: &str,
        layers: &[Layer],
    ) -> Result<(), EngError> {
        for (visit, name) in self.tensors.iter().enumerate() {
            if name.is_some()
                && layers
                    .get(visit)
                    .is_some_and(|layer| matches!(layer.forward, Forward::None))
            {
                return Err(EngError::BadRequest(format!(
                    "{family}: forward_steer tensor on visit {visit} requires a feed-forward branch"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn at(&self, visit: usize) -> Option<(&str, f32)> {
        if self.scale == 0.0 {
            return None;
        }
        self.tensors
            .get(visit)
            .and_then(|name| name.as_deref())
            .map(|name| (name, self.scale))
    }
}

#[cfg(any(
    test,
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
impl ForwardSteerConfig {
    /// Reports whether `part_scales` share one normalized steering scale.
    /// With `includes_active` set to true, every part must also match `self.scale`.
    pub(crate) fn parts_share_scale(
        &self,
        part_scales: impl IntoIterator<Item = Option<f32>>,
        includes_active: bool,
    ) -> bool {
        let mut iter = part_scales.into_iter();
        let target_bits = if includes_active {
            Self::normalized_scale_bits(self.scale)
        } else {
            let Some(first) = iter.next() else {
                return true;
            };
            Self::normalized_scale_bits(first.unwrap_or(self.default_scale))
        };
        iter.all(|scale| {
            Self::normalized_scale_bits(scale.unwrap_or(self.default_scale)) == target_bits
        })
    }

    /// Returns the shared steering scale for a batched decode window, or fails closed.
    pub(crate) fn common_batch_scale(
        &self,
        family: &str,
        part_scales: impl IntoIterator<Item = Option<f32>>,
    ) -> Result<f32, EngError> {
        let mut iter = part_scales.into_iter();
        let common = iter.next().flatten().unwrap_or(self.default_scale);
        let common_bits = Self::normalized_scale_bits(common);
        if iter.any(|scale| {
            Self::normalized_scale_bits(scale.unwrap_or(self.default_scale)) != common_bits
        }) {
            return Err(EngError::BadRequest(format!(
                "{family}: batched window decode requires matching forward_steer scales across parts"
            )));
        }
        Ok(common)
    }
}

/// Validates byte size and 4-byte alignment for every steering tensor referenced by `forward_steer`.
#[cfg(any(
    test,
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
pub(crate) fn validate_forward_steer_bytes(
    family: &str,
    hidden: usize,
    forward_steer: Option<&ForwardSteerConfig>,
    mut lookup_bytes: impl FnMut(&str) -> Result<usize, EngError>,
) -> Result<(), EngError> {
    let Some(fs) = forward_steer else {
        return Ok(());
    };
    let need = hidden
        .checked_mul(4)
        .ok_or_else(|| EngError::BadRequest("forward_steer hidden bytes overflow".into()))?;
    for name in fs.tensors.iter().flatten() {
        let bytes = lookup_bytes(name)?;
        if bytes < need || !bytes.is_multiple_of(4) {
            return Err(EngError::Checkpoint(format!(
                "{family}: forward_steer tensor {name} has {bytes} bytes, expected aligned multiple of 4 and at least {need}"
            )));
        }
    }
    Ok(())
}

/// How a layer joins its branches to the residual.
pub(crate) enum Site {
    /// One stream: the branches add onto it.
    Plain,
    /// Two streams a router mixes before each branch and merges after it. `routers` names
    /// the weight and the bias of the router of each half. `fork` starts both streams from
    /// the residual.
    #[cfg(feature = "native-cuda")]
    Routed {
        routers: [[String; 2]; 2],
        fork: bool,
    },
    /// Four streams mixed by learned weights. `halves` names the mix, base and scale tensors of
    /// each half.
    Mixed { halves: [[String; 3]; 2] },
    /// A gated residual of streams. Each half norms the streams in groups and reads their mean
    /// under learned mixes into its branch input. Its branch reaches each stream under a gate the
    /// same mixes produce. `halves` names, per half, the norm weight, the mix's down and up
    /// matrices, and the gate's inject matrix. A file that stores down and inject as one tensor
    /// names that tensor twice. The site's read writes the normed branch input, so the layer's
    /// norms are `None`. The walks refuse it until a model provides its read.
    #[allow(
        dead_code,
        reason = "constructed by Recipe::layers until a model opens from a recipe"
    )]
    Gated { halves: [[String; 4]; 2] },
    /// Static multi-stream hyper-connection site (`hc_static_read` + `hyper_mix_apply`). `halves`
    /// names `[read_w, norm_w, mix_t, write_w]` for each half. `read` fuses the RMSNorm
    /// so `layer.norms` must be `[None, None]`.
    #[cfg(feature = "native-cuda")]
    #[allow(dead_code, reason = "constructed by wide-residual recipes in Slice 2C")]
    StaticHyper { halves: [Option<[String; 4]>; 2] },
    /// One stream whose branch rows are RMS-normed before they join the stream. `post` names the
    /// norm weight of each half's branch rows. `scale` names an optional layer output scale, a
    /// raw tensor of one value read by [`Model::scalar`]. `eps` names an optional RMSNorm
    /// epsilon overriding [`Model::eps`] (e.g., sandwich post-norm checkpoints with distinct
    /// pre/post epsilons). For `scale` equal to `Some`, the feed-forward half scales its summed
    /// rows and writes the other plane. For `None`, the feed-forward half adds the normed branch
    /// rows directly.
    PostNorm {
        post: [String; 2],
        scale: Option<String>,
        eps: Option<f32>,
    },
    /// Attention residuals over depth: one current row and an append-only list of sealed,
    /// RMS-normed block rows. Each half reads a softmax mix of the sealed rows and the normed
    /// current row under its learned query. A `None` query means that half reads the current row
    /// as it stands, with no mix. A first layer has no sealed rows for its attention half to mix.
    /// The forward half's branch adds onto the current row. Without `seal`, the mixer half's branch
    /// also adds onto the current row. With that flag set, the site seals (appends and norms) the
    /// current row and the branch output becomes the new current row. Thus a block starts at its
    /// first visit's attention. `repeat` places the visit in a range of layers the model visits
    /// more than once. A site with no query, no seal, and no place in a repeat is [`Site::Plain`].
    /// `Layer::check_with_external_routed` / `Layer::check_with` refuses that site.
    DepthAttention {
        queries: [Option<String>; 2],
        seal: bool,
        repeat: Repeat,
    },
}

/// Where a visit stands in a range of layers that the model visits more than once (passes over
/// the same weights). A fact of the layer list, carried by the site that needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Repeat {
    /// Any visit not at a pass boundary, inside the range or outside it.
    Step,
    /// The first visit of the first pass: the state held here is the state every pass starts
    /// from.
    Mark,
    /// The first visit of a later pass: the state goes back to the one held at the mark.
    Rewind,
    /// The first visit after the last pass.
    Leave,
}

/// One visit of a layer list walked with [`looped_visits`]: the layer it reads and the pass it is
/// in. The layers outside the looped range are pass 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Visit {
    pub layer: usize,
    pub pass: usize,
}

/// The visits of a layer list that walks `core` `passes` times: the layers before it once, `core`
/// itself `passes` times, the layers after it once. `passes = 1` is the stock list, which never
/// consults `core`. The family builds one [`Layer`] per visit, each with its own state slot, so the
/// shared walk keeps no notion of passes. Returns a `BadRequest` for zero `passes` or for `core`
/// outside `0..num_layers`.
pub(crate) fn looped_visits(
    num_layers: usize,
    core: RangeInclusive<usize>,
    passes: usize,
) -> Result<Vec<Visit>, EngError> {
    let once = |layer: usize| Visit { layer, pass: 0 };
    if passes == 1 {
        return Ok((0..num_layers).map(once).collect());
    }
    let (start, end) = (*core.start(), *core.end());
    if passes == 0 || start > end || end >= num_layers {
        return Err(EngError::BadRequest(format!(
            "a looped walk of {num_layers} layers cannot take {passes} passes over {start}..={end}"
        )));
    }
    Ok((0..start)
        .map(once)
        .chain((0..passes).flat_map(|pass| (start..=end).map(move |layer| Visit { layer, pass })))
        .chain((end + 1..num_layers).map(once))
        .collect())
}

/// The layer-visit accounting of a looped walk for the job record: visits over physical
/// layers, and the state each further pass over the core adds. A replay pass carries
/// `fixed_state_bytes` of its visits plus `attention_row_bytes` per attention visit and cached
/// position. `None` for the stock walk.
pub(crate) fn layer_visit_report(
    layers: &[Layer],
    recurrence: &crate::family::kv_disk::RecurrenceDescriptor,
    physical_layers: usize,
    cells: usize,
    attention_row_bytes: u64,
    fixed_state_bytes: impl Fn(&[Layer]) -> Option<u64>,
) -> Option<crate::sched::job::LayerVisitReport> {
    if recurrence.is_stock() {
        return None;
    }
    let core = recurrence.core.1 - recurrence.core.0 + 1;
    let (mut replay_rows, mut replay_state_bytes) = (0u64, 0u64);
    for pass in 1..recurrence.passes {
        let from = recurrence.core.0 + pass * core;
        let visits = &layers[from..from + core];
        let attend = |layer: &Layer| matches!(layer.mixer, Mixer::Attend { .. });
        replay_rows += visits.iter().filter(|layer| attend(layer)).count() as u64;
        replay_state_bytes += fixed_state_bytes(visits)?;
    }
    let replay_state_bytes = replay_state_bytes + replay_rows * cells as u64 * attention_row_bytes;
    Some(crate::sched::job::LayerVisitReport {
        passes: recurrence.passes as u8,
        core_layers: core as u16,
        physical_layers: physical_layers as u16,
        logical_visits: layers.len() as u32,
        replay_visits: ((recurrence.passes - 1) * core) as u32,
        replay_tokens: 0,
        replay_state_bytes,
    })
}

/// Numbers the state slot of every visit in `layers` within its mixer kind. The `n`th delta visit
/// takes delta slot `n`, and the `n`th attention visit takes attention slot `n`. A family
/// that walks [`looped_visits`] builds one [`Layer`] per visit from the physical layer's recipe,
/// whose slots number the physical layers. This function renumbers those slots per visit.
/// `StepStateLayout::from_step_layers` validates that assignment, and `State::from_layout`
/// allocates one slot per visit. Thus every pass over the core carries its own state while the
/// weights stay one load.
pub(crate) fn number_slots(layers: &mut [Layer]) {
    let (mut delta, mut mamba, mut attend) = (0, 0, 0);
    for layer in layers {
        match &mut layer.mixer {
            Mixer::Delta { slot, .. } => {
                *slot = delta;
                delta += 1;
            }
            Mixer::Mamba { slot, .. } => {
                *slot = mamba;
                mamba += 1;
            }
            Mixer::Attend { slot, .. } => {
                *slot = attend;
                attend += 1;
            }
            Mixer::None => {}
        }
    }
}

/// The physical attention layer behind each attention slot of a walk. [`number_slots`] numbers the
/// walk's attention visits in order. Thus slot `n` is the `n`th visit whose layer is in
/// `attention_layers`, and reads that layer's one weight upload. The `n`th entry is the index of
/// that visit's layer in `attention_layers`.
pub(crate) fn attention_slots(visits: &[Visit], attention_layers: &[usize]) -> Vec<usize> {
    visits
        .iter()
        .filter_map(|visit| {
            attention_layers
                .iter()
                .position(|&layer| layer == visit.layer)
        })
        .collect()
}

/// How an attention layer scores its queries against cached keys and values.
pub(crate) enum Scoring {
    /// Rotary (or NoPE for `rot_dims == 0`) attention over KV caches, reading block `stem`. A
    /// present `gate` names a separate output gate tensor, merged into Q per head by the loader.
    /// `None` means the checkpoint has no gate or already fuses the gate. `norms` says query
    /// and key heads carry learned per-head RMSNorm weights. `sinks` names optional per-head raw
    /// attention sink logits.
    Rotary {
        stem: String,
        gate: Option<String>,
        norms: bool,
        sinks: Option<String>,
    },
    /// Low-rank latent attention: one cached latent row per position.
    Latent(Box<attend::latent::Names>),
    /// Indexer-scored DeepSeek-style sparse attention without RoPE and with a dual LayerNorm indexer.
    #[allow(
        dead_code,
        reason = "constructed by DSA family recipes in Track 2 Slice 2.3 and Track 3 Slice 3.4B"
    )]
    Dsa(Box<attend::dsa::Names>),
    /// Relative-position attention over K/V rings with learned distance bias, sinks, output
    /// gate and K/V/output short convolutions.
    Relative,
    /// Indexer-scored sparse attention: `attend` over the positions its indexer selects.
    Sparse {
        attend: Box<Scoring>,
        indexer: Box<super::indexer::Indexer>,
    },
    /// Full attention under per-head query and key norms and a model's own rotary rule. Holds the
    /// projections and head norms of block `stem`, plus an optional divisor mask of the rotary
    /// frequencies (`rope_table`). `shared_values`: the layer has no value projection and reads its
    /// values off the raw key projection. `shared_kv`: the layer has no key/value projections
    /// or key norm and attends into an earlier layer's physical KV plane. [`Model::qknorm`] runs
    /// this mixer.
    #[cfg(feature = "native-cuda")]
    QkNorm {
        stem: String,
        rope_table: Option<String>,
        shared_values: bool,
        shared_kv: bool,
    },
}

impl Scoring {
    /// Rotary scoring without learned per-head attention sinks.
    pub(crate) fn rotary(stem: String, gate: Option<String>, norms: bool) -> Self {
        Self::Rotary {
            stem,
            gate,
            norms,
            sinks: None,
        }
    }

    /// Every tensor the scoring names, in the order a load takes them. Relative attention names
    /// none here.
    pub(crate) fn tensors(&self) -> Vec<String> {
        match self {
            Self::Rotary {
                stem,
                gate,
                norms,
                sinks,
            } => attend::tensors(stem, *norms)
                .chain(gate.iter().cloned())
                .chain(sinks.iter().cloned())
                .collect(),
            Self::Latent(latent) => latent.tensors().into_iter().map(str::to_owned).collect(),
            Self::Dsa(dsa) => dsa.tensors().into_iter().map(str::to_owned).collect(),
            Self::Relative => Vec::new(),
            Self::Sparse { attend, indexer } => attend
                .tensors()
                .into_iter()
                .chain(indexer.tensors())
                .collect(),
            #[cfg(feature = "native-cuda")]
            Self::QkNorm {
                stem,
                rope_table,
                shared_values,
                shared_kv,
                ..
            } => attend::without_shared_kv(
                attend::without_value(attend::tensors(stem, true), *shared_values),
                *shared_kv,
            )
            .chain(rope_table.iter().cloned())
            .collect(),
        }
    }

    /// Dense 2D projection tensors of the scoring (excludes 1D norm tensors).
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn dense_tensors(&self) -> Vec<String> {
        match self {
            Self::Rotary { stem, gate, .. } => attend::dense_tensors(stem)
                .chain(gate.iter().cloned())
                .collect(),
            Self::Latent(latent) => latent
                .dense_tensors()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            Self::Dsa(dsa) => dsa.dense_tensors().into_iter().map(str::to_owned).collect(),
            Self::Relative => Vec::new(),
            Self::Sparse { attend, indexer } => attend
                .dense_tensors()
                .into_iter()
                .chain(indexer.dense_tensors())
                .collect(),
            #[cfg(feature = "native-cuda")]
            Self::QkNorm {
                stem,
                shared_values,
                shared_kv,
                ..
            } => attend::without_shared_kv(
                attend::without_value(attend::dense_tensors(stem), *shared_values),
                *shared_kv,
            )
            .collect(),
        }
    }

    /// The query/gate pair a loader merges per head, with `head_dim` rows to a head: the rotary
    /// scoring's own output gate. Every other scoring fuses nothing.
    pub(crate) fn fuses(&self, head_dim: usize) -> Vec<GateFuse> {
        match self {
            Self::Rotary {
                stem,
                gate: Some(gate),
                ..
            } => vec![GateFuse {
                query: format!("{stem}.attn_q.weight"),
                gate: gate.clone(),
                head_dim,
            }],
            _ => Vec::new(),
        }
    }
}

/// The query/gate pairs a loader merges per head before it makes the layers' tensors resident,
/// with `head_dim` rows to a head. Empty for every model whose attention is not scored with a
/// gate of its own.
pub(crate) fn gate_fuses(layers: &[Layer], head_dim: usize) -> Vec<GateFuse> {
    layers
        .iter()
        .filter_map(|layer| layer.mixer.scoring())
        .flat_map(|scoring| scoring.fuses(head_dim))
        .collect()
}

/// Tensor names of one Mamba-2 state-space mixer block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MambaNames {
    pub(crate) in_proj: String,
    pub(crate) out_proj: String,
    pub(crate) conv_weight: String,
    pub(crate) conv_bias: String,
    pub(crate) dt_bias: String,
    pub(crate) a: String,
    pub(crate) d: String,
    pub(crate) norm: String,
}

impl MambaNames {
    /// Every tensor name owned by this Mamba-2 mixer in canonical load order.
    pub(crate) fn tensors(&self) -> [&str; 8] {
        [
            &self.in_proj,
            &self.out_proj,
            &self.conv_weight,
            &self.conv_bias,
            &self.dt_bias,
            &self.a,
            &self.d,
            &self.norm,
        ]
    }

    /// Dense 2D projection tensors promoted to `Q8_0` during CUDA native loads for plain-float
    /// storage (`in_proj`, `out_proj`).
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn dense_tensors(&self) -> [&str; 2] {
        [&self.in_proj, &self.out_proj]
    }
}

pub(crate) enum Mixer {
    /// The delta rule, carrying its state in slot `slot`.
    Delta { names: Box<DeltaNames>, slot: usize },
    /// Mamba-2 state-space mixer, carrying its state in slot `slot`.
    Mamba { names: Box<MambaNames>, slot: usize },
    /// Attention caching in slot `slot`, under [`Scoring`].
    Attend { scoring: Scoring, slot: usize },
    /// No mixer half on this visit (single-half feed-forward blocks such as Nemotron-H MoE layers).
    None,
}

impl Mixer {
    /// Relative attention caching in slot `slot`.
    pub(crate) const fn relative(slot: usize) -> Self {
        Self::Attend {
            scoring: Scoring::Relative,
            slot,
        }
    }

    /// The attention scoring for a [`Mixer::Attend`] mixer.
    pub(crate) fn scoring(&self) -> Option<&Scoring> {
        match self {
            Self::Attend { scoring, .. } => Some(scoring),
            Self::Delta { .. } | Self::Mamba { .. } | Self::None => None,
        }
    }
}

/// Tensor names for one latent-routed ungated ReLU² MoE layer backed by an external
/// [`crate::family::step::expert_store_ungated::UngatedExpertStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LatentUngatedNames {
    /// Optional `[shortcut_read, shortcut_norm]` captured before the mixer on `Site::StaticHyper`.
    pub(crate) shortcut: Option<[String; 2]>,
    pub(crate) router: String,
    pub(crate) bias: String,
    pub(crate) latent_down: String,
    pub(crate) routed_norm: String,
    pub(crate) latent_up: String,
    /// Names of the `[up, down]` 3D expert stacks for non-external routing.
    pub(crate) stacks: [String; 2],
    /// Optional `[shared_up, shared_down]` ungated 2-matrix shared expert.
    pub(crate) shared: Option<[String; 2]>,
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "read by CUDA LoopStep latent ungated MoE execution"
        )
    )]
    pub(crate) store_slot: usize,
}

impl LatentUngatedNames {
    /// Returns every tensor name owned by this layer in load order.
    pub(crate) fn tensors(&self) -> Vec<String> {
        let mut names = Vec::with_capacity(11);
        if let Some(sc) = &self.shortcut {
            names.extend(sc.iter().cloned());
        }
        names.push(self.router.clone());
        names.push(self.bias.clone());
        names.push(self.latent_down.clone());
        names.push(self.routed_norm.clone());
        names.push(self.latent_up.clone());
        names.extend(self.stacks.iter().cloned());
        if let Some(sh) = &self.shared {
            names.extend(sh.iter().cloned());
        }
        names
    }

    /// Returns dense 2D projection tensors eligible for Q8_0 promotion on CUDA loads.
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn dense_tensors(&self) -> Vec<String> {
        let mut names = vec![self.latent_down.clone(), self.latent_up.clone()];
        if let Some(sh) = &self.shared {
            names.extend(sh.iter().cloned());
        }
        names
    }
}

pub(crate) enum Forward {
    /// The gate, up and down matrices of a gated feed-forward.
    Dense([String; 3]),
    /// Ungated feed-forward `down(clamped_relu2(up(x), clamp))` reusing [`ffn::ungated`].
    #[allow(
        dead_code,
        reason = "constructed by NemoChonk LoopStep recipe in Slice 2.3"
    )]
    DenseUngated {
        up: String,
        down: String,
        clamp: f32,
    },
    Routed(moe::Names),
    /// Non-gated 2-matrix routed experts (`up -> activation -> down`, e.g. ReLU² MoE) with an
    /// optional router correction bias and optional 2-matrix shared expert.
    RoutedUngated {
        router: String,
        bias: Option<String>,
        stacks: [String; 2],
        shared: Option<[String; 2]>,
    },
    /// Latent-routed 2-matrix ungated ReLU² MoE (`dim -> latent -> dim` + `routed_norm` + optional
    /// pre-mixer `Site::StaticHyper` shortcut and shared expert).
    #[allow(
        dead_code,
        reason = "constructed by NemoChonk LoopStep recipe in Slice 2.3"
    )]
    RoutedUngatedLatent(Box<LatentUngatedNames>),
    /// Routed experts over fused gate-up and down GGUF stacks with per-expert scales and a
    /// host-rounded sigmoid router bias.
    StackedRouted,
    /// No feed-forward half on this visit (single-half mixer blocks such as Nemotron-H Mamba/Attn).
    None,
}

impl Forward {
    /// Returns `[shortcut_read, shortcut_norm]` for a forward half that reads pre-mixer streams.
    #[cfg_attr(
        not(feature = "native-cuda"),
        allow(
            dead_code,
            reason = "called by CUDA LoopStep static-hyper shortcut capture and unit tests"
        )
    )]
    pub(crate) fn pre_mixer_shortcut(&self) -> Option<(&str, &str)> {
        match self {
            Self::RoutedUngatedLatent(names) => names
                .shortcut
                .as_ref()
                .map(|[r, n]| (r.as_str(), n.as_str())),
            _ => None,
        }
    }
}

/// Where a half stands for a model that may look at its rows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    /// The normed input of the branch is written.
    Read,
    Branch,
    /// The residual holds the branch.
    Apply,
}

impl Layer {
    /// Whether this layer writes persistent cross-token state (KV cache, recurrent state,
    /// or depth residuals). Trailing layers returning `false` can be skipped for a chunk
    /// that emits no logits.
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn writes_persistent_state(&self) -> bool {
        if !matches!(self.site, Site::Plain | Site::PostNorm { .. })
            || !matches!(
                self.forward,
                Forward::Dense(_) | Forward::DenseUngated { .. }
            )
        {
            return true;
        }
        #[cfg(feature = "native-cuda")]
        {
            !matches!(
                &self.mixer,
                Mixer::Attend {
                    scoring: Scoring::QkNorm {
                        shared_kv: true,
                        ..
                    },
                    ..
                }
            )
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            true
        }
    }

    /// Every tensor the layer names, in the order a load takes them. Relative attention and
    /// stacked routed experts name none here.
    pub(crate) fn tensors(&self) -> Vec<String> {
        let mut names: Vec<String> = self.norms.iter().flatten().cloned().collect();
        match &self.site {
            #[cfg(feature = "native-cuda")]
            Site::Routed { routers, .. } => names.extend(routers.iter().flatten().cloned()),
            Site::Mixed { halves } => names.extend(halves.iter().flatten().cloned()),
            Site::Gated { halves } => names.extend(halves.iter().flatten().cloned()),
            #[cfg(feature = "native-cuda")]
            Site::StaticHyper { halves } => {
                names.extend(halves.iter().flatten().flatten().cloned())
            }
            Site::PostNorm { post, scale, .. } => {
                names.extend(post.iter().cloned());
                names.extend(scale.iter().cloned());
            }
            Site::DepthAttention { queries, .. } => {
                names.extend(queries.iter().flatten().cloned());
            }
            Site::Plain => {}
        }
        match &self.mixer {
            Mixer::Delta { names: delta, .. } => {
                names.extend(delta.tensors().into_iter().map(str::to_owned));
            }
            Mixer::Mamba { names: mamba, .. } => {
                names.extend(mamba.tensors().into_iter().map(str::to_owned));
            }
            Mixer::Attend { scoring, .. } => names.extend(scoring.tensors()),
            Mixer::None => {}
        }
        match &self.forward {
            Forward::Dense(dense) => names.extend(dense.iter().cloned()),
            Forward::DenseUngated { up, down, .. } => {
                names.push(up.clone());
                names.push(down.clone());
            }
            Forward::Routed(routed) => {
                names.push(routed.router.clone());
                if routed.rule.has_shared() {
                    if let Some(side) = routed.rule.side() {
                        names.push(side.to_owned());
                    }
                    names.extend(routed.stacks.iter().chain(&routed.shared).cloned());
                } else {
                    names.extend(routed.stacks.iter().cloned());
                }
            }
            Forward::RoutedUngated {
                router,
                bias,
                stacks,
                shared,
            } => {
                names.push(router.clone());
                if let Some(bias) = bias {
                    names.push(bias.clone());
                }
                names.extend(stacks.iter().cloned());
                if let Some(shared) = shared {
                    names.extend(shared.iter().cloned());
                }
            }
            Forward::RoutedUngatedLatent(latent) => names.extend(latent.tensors()),
            Forward::StackedRouted | Forward::None => {}
        }
        names
    }

    /// Dense 2D projection tensors of this layer that a CUDA native load promotes to Q8_0 for F32,
    /// F16, or BF16 file storage. Excludes 1D/raw tensors (norms, site weights, delta
    /// conv/a/dt_bias/norm, routers) and 3D routed expert stacks.
    #[cfg(any(test, feature = "native-cuda"))]
    pub(crate) fn dense_tensors(&self) -> Vec<String> {
        let mut names = match &self.mixer {
            Mixer::Delta { names: delta, .. } => delta
                .dense_tensors()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            Mixer::Mamba { names: mamba, .. } => mamba
                .dense_tensors()
                .into_iter()
                .map(str::to_owned)
                .collect(),
            Mixer::Attend { scoring, .. } => scoring.dense_tensors(),
            Mixer::None => Vec::new(),
        };
        match &self.forward {
            Forward::Dense(dense) => names.extend(dense.iter().cloned()),
            Forward::DenseUngated { up, down, .. } => {
                names.push(up.clone());
                names.push(down.clone());
            }
            Forward::Routed(routed) => names.extend(routed.shared.iter().cloned()),
            Forward::RoutedUngated { shared, .. } => {
                if let Some(shared) = shared {
                    names.extend(shared.iter().cloned());
                }
            }
            Forward::RoutedUngatedLatent(latent) => names.extend(latent.dense_tensors()),
            Forward::StackedRouted | Forward::None => {}
        }
        names
    }

    fn check_norms_and_site<D: Device>(&self, map: &Map<'_, D>) -> Result<(), EngError> {
        #[cfg(feature = "native-cuda")]
        let (site_norms, missing_norm_msg) = (
            !matches!(self.site, Site::Plain | Site::Routed { .. }),
            "a plain or routed site needs the norm of both halves",
        );
        #[cfg(not(feature = "native-cuda"))]
        let (site_norms, missing_norm_msg) = (
            !matches!(self.site, Site::Plain),
            "a plain site needs the norm of both halves",
        );
        let single_half_ok = matches!(self.site, Site::Plain)
            && ((matches!(self.mixer, Mixer::None) && self.norms[1].is_some())
                || (matches!(self.forward, Forward::None) && self.norms[0].is_some()));
        if !site_norms && !single_half_ok && self.norms.iter().any(Option::is_none) {
            return Err(EngError::BadRequest(format!(
                "{}: {missing_norm_msg}",
                map.family
            )));
        }
        for name in self.norms.iter().flatten() {
            map.raw(name)?;
        }
        let raws: Vec<&String> = match &self.site {
            Site::Plain => Vec::new(),
            #[cfg(feature = "native-cuda")]
            Site::Routed { routers, .. } => routers.iter().flatten().collect(),
            Site::Mixed { halves } => halves.iter().flatten().collect(),
            #[cfg(feature = "native-cuda")]
            Site::StaticHyper { halves } => {
                if self.norms.iter().any(Option::is_some) {
                    return Err(EngError::BadRequest(format!(
                        "{}: a static-hyper site fuses its norm and requires norms: [None, None]",
                        map.family
                    )));
                }
                if halves[0].is_some() == matches!(self.mixer, Mixer::None)
                    || halves[1].is_some() == matches!(self.forward, Forward::None)
                {
                    return Err(EngError::BadRequest(format!(
                        "{}: static-hyper halves must match active mixer and forward halves",
                        map.family
                    )));
                }
                halves.iter().flatten().flatten().collect()
            }
            Site::Gated { halves } => {
                if self.norms.iter().any(Option::is_some) {
                    return Err(EngError::BadRequest(format!(
                        "{}: a gated site fuses its norm and requires norms: [None, None]",
                        map.family
                    )));
                }
                halves.iter().flatten().collect()
            }
            Site::PostNorm { post, scale, .. } => post.iter().chain(scale.iter()).collect(),
            Site::DepthAttention {
                queries: [None, None],
                seal: false,
                repeat: Repeat::Step,
            } => {
                return Err(EngError::BadRequest(format!(
                    "{}: a depth-attention site with no query, no seal and no repeat is a plain \
                     site",
                    map.family
                )));
            }
            Site::DepthAttention { queries, .. } => queries.iter().flatten().collect(),
        };
        for name in raws {
            map.raw(name)?;
        }
        Ok(())
    }

    fn check_mamba<D: Device>(map: &Map<'_, D>, names: &MambaNames) -> Result<(), EngError> {
        map.native(&names.in_proj)?;
        map.native(&names.out_proj)?;
        for n in [
            &names.conv_weight,
            &names.conv_bias,
            &names.dt_bias,
            &names.a,
            &names.d,
            &names.norm,
        ] {
            map.raw(n)?;
        }
        Ok(())
    }

    fn check_forward<D: Device>(
        &self,
        map: &Map<'_, D>,
        external_routed: bool,
    ) -> Result<(), EngError> {
        match &self.forward {
            Forward::Dense(names) => names.iter().try_for_each(|n| map.native(n).map(drop)),
            Forward::DenseUngated { up, down, clamp } => {
                if !clamp.is_finite() {
                    return Err(EngError::BadRequest(format!(
                        "{}: ungated dense clamp must be finite",
                        map.family
                    )));
                }
                map.native(up)?;
                map.native(down).map(drop)
            }
            Forward::Routed(names) => {
                map.raw(&names.router)?;
                if names.rule.has_shared() {
                    if let Some(side) = names.rule.side() {
                        map.raw(side)?;
                    }
                    names
                        .shared
                        .iter()
                        .try_for_each(|n| map.native(n).map(drop))?;
                }
                if !external_routed {
                    names
                        .stacks
                        .iter()
                        .try_for_each(|n| map.native(n).map(drop))?;
                }
                Ok(())
            }
            Forward::RoutedUngated {
                router,
                bias,
                stacks,
                shared,
            } => {
                map.raw(router)?;
                if let Some(bias) = bias {
                    map.raw(bias)?;
                }
                if let Some(shared) = shared {
                    shared.iter().try_for_each(|n| map.native(n).map(drop))?;
                }
                if !external_routed {
                    stacks.iter().try_for_each(|n| map.native(n).map(drop))?;
                }
                Ok(())
            }
            Forward::RoutedUngatedLatent(names) => {
                if let Some(sc) = &names.shortcut {
                    sc.iter().try_for_each(|n| map.raw(n).map(drop))?;
                }
                map.raw(&names.router)?;
                map.raw(&names.bias)?;
                map.native(&names.latent_down)?;
                map.raw(&names.routed_norm)?;
                map.native(&names.latent_up)?;
                if let Some(sh) = &names.shared {
                    sh.iter().try_for_each(|n| map.native(n).map(drop))?;
                }
                if !external_routed {
                    names
                        .stacks
                        .iter()
                        .try_for_each(|n| map.native(n).map(drop))?;
                }
                Ok(())
            }
            Forward::StackedRouted | Forward::None => Ok(()),
        }
    }

    /// Resolves every tensor the layer names, stopping a load rather than a step for a missing
    /// tensor. With `external_routed = true`, skips `Forward::Routed` stack validation
    /// because an external [`crate::family::step::expert_store::CompactedExpertStore`] owns
    /// routed expert stacks.
    #[cfg(feature = "native-cuda")]
    pub(crate) fn check_with_external_routed(
        &self,
        map: &Map<'_>,
        delta: delta::Dims,
        attend: Option<attend::Dims>,
        external_routed: bool,
    ) -> Result<(), EngError> {
        self.check_norms_and_site(map)?;
        match &self.mixer {
            Mixer::Delta { names, .. } => {
                let _ = names.resolve(map, delta)?;
            }
            Mixer::Mamba { names, .. } => Self::check_mamba(map, names)?,
            Mixer::Attend { scoring, .. } => scoring.check(map, attend)?,
            Mixer::None => {}
        }
        self.check_forward(map, external_routed)
    }

    /// Resolves every tensor the layer names against a non-CUDA weight map.
    #[cfg(not(feature = "native-cuda"))]
    pub(crate) fn check<D: Device>(&self, map: &Map<'_, D>) -> Result<(), EngError> {
        self.check_with(map, None, None)
    }

    /// Resolves every tensor the layer names against a non-CUDA weight map, including delta-rule
    /// and rotary attention layers for provided widths.
    #[cfg(not(feature = "native-cuda"))]
    pub(crate) fn check_with<D: Device>(
        &self,
        map: &Map<'_, D>,
        delta: Option<delta::Dims>,
        attend: Option<attend::Dims>,
    ) -> Result<(), EngError> {
        self.check_norms_and_site(map)?;
        match &self.mixer {
            Mixer::Delta { names, .. } => {
                let Some(dims) = delta else {
                    return Err(EngError::BadRequest(format!(
                        "{}: a delta-rule layer needs the delta widths",
                        map.family
                    )));
                };
                let _ = names.resolve_on(map, dims)?;
            }
            Mixer::Mamba { names, .. } => Self::check_mamba(map, names)?,
            Mixer::Attend { scoring, .. } => scoring.check_on(map, attend)?,
            Mixer::None => {}
        }
        self.check_forward(map, false)
    }
}

/// The plane visit `visit` of `site` runs on, and the sealed rows its states hold as it starts.
fn site_at<D: Device>(site: &DepthSite<'_, D>, visit: usize) -> Result<(usize, usize), EngError> {
    site.planes
        .get(visit)
        .copied()
        .zip(site.blocks.get(visit).copied())
        .ok_or_else(|| {
            EngError::BadRequest(format!(
                "the depth site has no plane or sealed-row count for visit {visit}"
            ))
        })
}

fn unsupported<T>(family: &str, what: &str) -> Result<T, EngError> {
    Err(EngError::BadRequest(format!(
        "{family}: the recipe names {what}, which this model does not run"
    )))
}

/// What a model gives the walk beside its layers.
pub(crate) trait Model<D: Device = DefaultDevice> {
    fn family(&self) -> &'static str;
    fn layers(&self) -> &[Layer];
    /// What the projections share. `exact` puts them on the decoding routes.
    fn io(&self, exact: bool) -> StepIo<'_, D>;
    /// Whether the branches of an `n`-row chunk take the decoding routes.
    fn exact(&self, _n: usize) -> bool {
        false
    }
    fn core(&self) -> &Core<D::Buffer>;
    fn state(&self) -> &State<D::Buffer>;
    fn hidden(&self) -> usize;
    /// The eps of the norms of both halves.
    fn eps(&self) -> f32;
    /// What a chunk of `n` rows needs before its first visit.
    fn begin(&self, _n: usize) -> Result<(), EngError> {
        Ok(())
    }
    /// What visit `visit` of a chunk of `n` rows at `p0` needs before its first half (see
    /// [`Visits::enter`]). The n-gram input rows folded into the residual after `visit`, for a
    /// model that has them. The default does nothing. A model whose recipe names input rows
    /// implements this method. For input rows it cannot apply, the model refuses at its open.
    fn input_rows(&self, _visit: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
        Ok(())
    }
    fn enter(&self, _visit: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
        Ok(())
    }
    /// Optional external routed-MoE executor (e.g. `CompactedExpertStore`). Returns `Ok(true)` for
    /// external execution, or `Ok(false)` to run the default `moe::forward_on` path.
    fn forward_routed_external(
        &self,
        _visit: usize,
        _names: &moe::Names,
        _n: usize,
    ) -> Result<bool, EngError> {
        Ok(false)
    }
    /// Observes routed MoE expert picks immediately after `moe::forward_on` (default no-op).
    fn observe_routed(&self, _visit: usize, _n: usize) -> Result<(), EngError> {
        Ok(())
    }
    /// Notifies the model of trunk-graph phase retry or replay events (no-op by default).
    fn on_trunk_graph_phase(
        &self,
        _visit: usize,
        _is_post: bool,
        _event: super::walk::GraphPhaseEvent,
    ) {
    }
    /// The widths of the delta-rule layers and the rows of the per-channel rule.
    fn delta(&self) -> Result<(delta::Dims, Option<ChannelRows<'_, D>>), EngError> {
        unsupported(self.family(), "a delta-rule layer")
    }
    /// Per-head DeltaNet normalization and output-gate convention.
    fn delta_heads_form(&self) -> delta::GdnHeadsForm {
        delta::GdnHeadsForm::GgmlSilu
    }
    /// Optional on-device per-row recurrent checkpoints active during a multi-row
    /// verification walk.
    #[cfg(feature = "native-cuda")]
    fn running_checkpoints(&self) -> Option<&super::state::RunningCheckpoints> {
        None
    }
    /// Runs a Mamba-2 mixer visit (`slot`) over `n` rows starting at `p0`, writing `core.mix_out`.
    fn mamba(&self, _visit: usize, _slot: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
        unsupported(self.family(), "a Mamba-2 mixer on this device walk")
    }
    /// Whether an `n`-row chunk is a speculative verification window. In a window of a few rows,
    /// mixers serve one row at a time by the one-row rule. Thus each row keeps the bits of a
    /// one-row step.
    fn verify_window(&self, _n: usize) -> bool {
        false
    }
    /// The widths, the rows and the place of an attention visit over `n` rows at `p0`.
    fn attend(
        &self,
        _n: usize,
        _p0: usize,
    ) -> Result<(attend::Dims, AttendRows<'_, D>, At<'_, D>), EngError> {
        unsupported(self.family(), "an attention layer")
    }
    /// Per-slot attention widths, rows and place (defaults to [`Self::attend`]).
    fn attend_slot(
        &self,
        _slot: usize,
        n: usize,
        p0: usize,
    ) -> Result<(attend::Dims, AttendRows<'_, D>, At<'_, D>), EngError> {
        self.attend(n, p0)
    }
    /// Optional sliding window length for attention slot `slot` (`None` = full causal attention).
    fn attend_window(&self, _slot: usize) -> Option<usize> {
        None
    }
    /// The mixer of an attention layer scoring under per-head query and key norms
    /// ([`Scoring::QkNorm`]). Runs visit `visit` (slot `slot`) over `n` rows at `p0`, reading the
    /// rows its read left and writing `core.mix_out`.
    #[cfg(feature = "native-cuda")]
    fn qknorm(&self, _visit: usize, _slot: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
        unsupported(self.family(), "a query/key-normed attention layer")
    }
    /// The scale of the embedding rows, which the walk applies after [`Self::begin`] (1: none).
    fn embed_scale(&self) -> f32 {
        1.0
    }
    /// The one value of the raw tensor `name`.
    #[cfg(feature = "native-cuda")]
    fn scalar(&self, name: &str) -> Result<f32, EngError> {
        Err(EngError::BadRequest(format!(
            "{}: the model reads no scalar {name}",
            self.family()
        )))
    }
    /// The widths and the rows of a low-rank attention visit over `n` rows, with the cache and
    /// the factors of slot `slot`.
    fn latent(
        &self,
        _slot: usize,
        _n: usize,
    ) -> Result<(attend::latent::Dims, attend::latent::LatentRows<'_, D>), EngError> {
        unsupported(self.family(), "a low-rank attention layer")
    }
    /// The relative-attention mixer of visit `visit` (slot `slot`) over `n` rows at `p0`,
    /// reading the depth site's mixed inputs and writing `core.mix_out`.
    fn relative(&self, _visit: usize, _slot: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
        unsupported(self.family(), "a relative-attention layer")
    }
    /// Runs a DSA sparse-attention visit (`slot`) over `n` rows at `p0`, writing `core.mix_out`.
    fn dsa(
        &self,
        _visit: usize,
        _names: &attend::dsa::Names,
        _slot: usize,
        _n: usize,
        _p0: usize,
    ) -> Result<(), EngError> {
        unsupported(self.family(), "a DSA sparse-attention layer")
    }
    /// Extra bank and role mixes a depth-attention visit batches with its `half` read.
    fn depth_bank(&self, _visit: usize, _half: Half) -> Result<Option<BankRead<'_, D>>, EngError> {
        Ok(None)
    }
    /// The stacked routed feed-forward of visit `visit` over `n` rows at `p0`, reading the site's
    /// mixed input and writing `core.forward_out`.
    fn stacked_routed(&self, _visit: usize, _n: usize, _p0: usize) -> Result<(), EngError> {
        unsupported(self.family(), "a stacked routed feed-forward")
    }
    /// Non-gated 2-matrix routed experts (`up -> activation -> down`) with optional bias and
    /// optional 2-matrix shared expert, writing `core.forward_out`.
    #[allow(clippy::too_many_arguments)]
    fn routed_ungated(
        &self,
        _visit: usize,
        _router: &str,
        _bias: Option<&str>,
        _stacks: &[String; 2],
        _shared: Option<&[String; 2]>,
        _n: usize,
    ) -> Result<(), EngError> {
        unsupported(
            self.family(),
            "non-gated 2-matrix routed experts on this device walk",
        )
    }
    /// Latent-routed 2-matrix ungated ReLU² MoE (`dim -> latent -> dim`), writing
    /// `core.forward_out`.
    fn routed_ungated_latent(
        &self,
        _visit: usize,
        _names: &LatentUngatedNames,
        _n: usize,
    ) -> Result<(), EngError> {
        unsupported(
            self.family(),
            "latent-routed ungated MoE on this device walk",
        )
    }
    /// Captures a pre-mixer `Site::StaticHyper` shortcut row before the mixer mutates streams.
    #[cfg(feature = "native-cuda")]
    fn static_hyper_shortcut(
        &self,
        _read_w: &str,
        _norm_w: &str,
        _cur: &crate::kernels::cuda::DeviceBuffer,
        _n: usize,
    ) -> Result<(), EngError> {
        unsupported(self.family(), "a static-hyper pre-mixer shortcut")
    }
    /// The activation and the scratch of a dense feed-forward over `n` rows.
    fn dense(&self, _n: usize) -> Result<(ffn::Join, ffn::Scratch<'_, D>), EngError> {
        unsupported(self.family(), "a dense feed-forward")
    }
    /// Scratch buffers `(up_buf, act)` for an ungated dense feed-forward over `n` rows.
    fn dense_ungated(&self, _n: usize) -> Result<(&D::Buffer, Rows<'_, D>), EngError> {
        unsupported(self.family(), "an ungated dense feed-forward")
    }
    /// The widths, the activation, the scratch and the shared expert's scratch of a routed
    /// feed-forward over `n` rows.
    #[allow(clippy::type_complexity)]
    fn routed(
        &self,
        _n: usize,
    ) -> Result<
        (
            (moe::Dims, ffn::Join),
            &moe::Scratch<D::Buffer>,
            ffn::Scratch<'_, D>,
        ),
        EngError,
    > {
        unsupported(self.family(), "a routed feed-forward")
    }
    /// Like [`Self::routed`], with optional shared expert scratch for models without a shared
    /// expert ([`moe::Router::SoftmaxOnly`]).
    #[allow(clippy::type_complexity)]
    fn routed_opt(
        &self,
        n: usize,
    ) -> Result<
        (
            (moe::Dims, ffn::Join),
            &moe::Scratch<D::Buffer>,
            Option<ffn::Scratch<'_, D>>,
        ),
        EngError,
    > {
        let (dims, scratch, shared) = self.routed(n)?;
        Ok((dims, scratch, Some(shared)))
    }
    #[cfg(feature = "native-cuda")]
    fn routed_site(&self) -> Result<site::Routed<'_>, EngError> {
        unsupported(self.family(), "a routed residual site")
    }
    fn mixed_site(&self) -> Result<site::Mixed<'_, D>, EngError> {
        unsupported(self.family(), "a mixed residual site")
    }
    /// The gated site: how many streams a row holds, and the low rank of their mix. Also names the
    /// buffers a read leaves for the branch and for the matching apply.
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    fn gated_site(&self) -> Result<site::Gated<'_, D>, EngError> {
        unsupported(self.family(), "a gated residual site")
    }
    /// Static hyper-connection site whose `input` buffer must alias `core.normed`.
    #[cfg(feature = "native-cuda")]
    fn static_hyper_site(&self) -> Result<site::StaticHyper<'_>, EngError> {
        unsupported(self.family(), "a static-hyper residual site")
    }
    /// Weight encoding for a gated site's `half` on the device.
    /// Kernels decode stored Q8_0 `down` and `up` weights directly ([`HyperDtype::Q80AndF16`]).
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    fn gated_dtype(&self, _half: Half) -> Result<HyperDtype, EngError> {
        unsupported(self.family(), "a gated residual site")
    }
    /// Weight encoding for a gated site's `half` at logical visit `visit`.
    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    fn gated_dtype_at(&self, _visit: usize, half: Half) -> Result<HyperDtype, EngError> {
        self.gated_dtype(half)
    }
    fn depth_site(&self) -> Result<DepthSite<'_, D>, EngError> {
        unsupported(self.family(), "a depth-attention residual site")
    }
    /// Whether a depth-attention half mixes its own multi-role/banked inputs inside
    /// [`Self::relative`] or [`Self::stacked_routed`] instead of running the walk's single-row
    /// `mix_read`. Defaults to `false`.
    fn depth_custom_read(&self, _visit: usize, _half: Half, _n: usize) -> bool {
        false
    }
    /// Called after every stage of every half.
    fn tap(&self, _visit: usize, _half: Half, _stage: Stage) -> Result<(), EngError> {
        Ok(())
    }
    /// Optional per-visit `(tensor_name, scale)` added after `Half::Forward` before site apply.
    #[cfg_attr(
        not(any(
            feature = "native-cuda",
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
        )),
        allow(dead_code, reason = "consumed by CUDA and Metal branch walks")
    )]
    fn forward_steer(&self, _visit: usize) -> Option<(&str, f32)> {
        None
    }
    /// True for a plain forward half at `visit` allowed to defer its residual add into the next
    /// layer's mixer RMSNorm. Callers that trace intermediate residuals or lack a plain next mixer
    /// norm must keep `false`.
    fn can_defer_forward_delta(&self, _visit: usize) -> bool {
        false
    }
}

/// The walk of a model over its layers on the build's [`DefaultDevice`].
pub(crate) struct Walk<'m, M>(pub(crate) &'m M);

/// The walk of a model over its layers on an explicit [`Device`] `D`.
pub(crate) struct DeviceWalk<'m, M, D: Device = DefaultDevice>(&'m M, PhantomData<D>);

impl<'m, M, D: Device> DeviceWalk<'m, M, D> {
    pub(crate) fn new(model: &'m M) -> Self {
        Self(model, PhantomData)
    }
}

impl<'m, M: Model<D>, D: Device> DeviceWalk<'m, M, D> {
    fn layer(&self, visit: usize) -> Result<&'m Layer, EngError> {
        self.0.layers().get(visit).ok_or_else(|| {
            EngError::BadRequest(format!("{}: no layer for visit {visit}", self.0.family()))
        })
    }

    /// The rows the branch of `half` writes.
    fn branch_rows(&self, half: Half) -> &'m D::Buffer {
        match half {
            Half::Mixer => &self.0.core().mix_out,
            Half::Forward => &self.0.core().forward_out,
        }
    }
}

/// Returns the `(role, tensor_name)` pairs that consume `core.normed` inside `mixer`, provided
/// every consumer of `core.normed` in that mixer routes through `project_role_into`. Returns `None`
/// for mixers that read `core.normed_q8` through another path (e.g. per-channel delta, latent,
/// relative). Thus `read` never skips `q8_1` packing for them.
fn mixer_input_roles(mixer: &Mixer) -> Option<Vec<(&'static str, String)>> {
    match mixer {
        Mixer::Delta { names, .. } => match &names.rule {
            delta::RuleNames::Heads { inputs } => {
                let roles = ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"];
                if inputs.is_empty() || inputs.len() > roles.len() {
                    return None;
                }
                Some(roles.into_iter().zip(inputs.iter().cloned()).collect())
            }
            delta::RuleNames::Channels { .. } => None,
            delta::RuleNames::Householder { inputs, .. } => {
                let roles = [
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "attn_gate",
                    "ssm_alpha",
                    "ssm_beta",
                ];
                Some(roles.into_iter().zip(inputs.iter().cloned()).collect())
            }
        },
        Mixer::Attend {
            scoring: attend::Scoring::Rotary { stem, .. },
            ..
        } => Some(vec![
            ("attn_q", format!("{stem}.attn_q.weight")),
            ("attn_k", format!("{stem}.attn_k.weight")),
            ("attn_v", format!("{stem}.attn_v.weight")),
        ]),
        _ => None,
    }
}

/// True for a mixer where every input projection reading `core.normed` uses f32 rows directly
/// (either `io.exact` or `matvec_dq`). In that case, packing `core.normed_q8` in `read` is
/// dead work.
fn mixer_skips_q8<D: Device>(io: &StepIo<'_, D>, mixer: &Mixer, n: usize) -> bool {
    let Some(pairs) = mixer_input_roles(mixer) else {
        return false;
    };
    pairs
        .iter()
        .all(|(role, name)| io.native(name).is_ok_and(|w| !io.role_reads_q8(role, w, n)))
}

#[cfg(feature = "native-cuda")]
fn check_site_input(
    family: &str,
    core: &Core,
    input: &crate::kernels::cuda::DeviceBuffer,
    input_hidden: usize,
    h: usize,
    label: &str,
) -> Result<(), EngError> {
    if input_hidden != h || !std::ptr::eq(input, &core.normed) {
        return Err(EngError::BadRequest(format!(
            "{family}: {label} site input must alias core.normed with width {h} (got {input_hidden})"
        )));
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn quantize_site_if_needed<M: Model>(
    m: &M,
    io: &StepIo<'_>,
    layer: &Layer,
    half: Half,
    input: &crate::kernels::cuda::DeviceBuffer,
    n: usize,
) -> Result<(), EngError> {
    if !(half == Half::Mixer && mixer_skips_q8(&m.io(m.exact(n)), &layer.mixer, n)) {
        site::quantize_site_input(io, input, &m.core().normed_q8, m.hidden(), n)?;
    }
    Ok(())
}

#[cfg(any(test, feature = "native-cuda"))]
fn fused_down_inject_span(
    family: &str,
    name: &str,
    fused_bytes: usize,
    down_bytes: usize,
    inject_bytes: usize,
    is_q80_and_f16: bool,
) -> Result<(usize, usize), EngError> {
    if is_q80_and_f16 {
        return Err(EngError::BadRequest(format!(
            "{family}: fused Q8_0 down/inject tensor {name} must be staged as separate down and F16 inject ranges"
        )));
    }
    let total = down_bytes.checked_add(inject_bytes).ok_or_else(|| {
        EngError::BadRequest(format!(
            "{family}: fused down/inject tensor {name} byte size overflows"
        ))
    })?;
    if fused_bytes != total {
        return Err(EngError::BadRequest(format!(
            "{family}: fused down/inject tensor {name} has {fused_bytes} bytes, expected {total}"
        )));
    }
    Ok((down_bytes, inject_bytes))
}

#[cfg(feature = "native-cuda")]
fn read_gated_site<M: Model>(
    m: &M,
    io: &StepIo<'_>,
    (visit, half): (usize, Half),
    layer: &Layer,
    half_names: &[String; 4],
    cur: &crate::kernels::cuda::DeviceBuffer,
    n: usize,
) -> Result<(), EngError> {
    let gated = m.gated_site()?;
    check_site_input(
        m.family(),
        m.core(),
        gated.input,
        gated.hidden,
        m.hidden(),
        "gated",
    )?;
    let [norm, down, up, inject] = half_names;
    let dtype = m.gated_dtype_at(visit, half)?;
    let (down_range, inject_range) = if down == inject {
        let is_q80 = dtype == HyperDtype::Q80AndF16;
        if is_q80 {
            fused_down_inject_span(m.family(), down, 0, 0, 0, true)?;
        }
        let fused = io.raw(down)?;
        let cuda_dtype = match dtype {
            HyperDtype::F16 => crate::kernels::cuda::resident::hyper::HyperDtype::F16,
            HyperDtype::Bf16 => crate::kernels::cuda::resident::hyper::HyperDtype::Bf16,
            HyperDtype::Q80AndF16 => crate::kernels::cuda::resident::hyper::HyperDtype::Q80AndF16,
        };
        let need = crate::kernels::cuda::resident::hyper::read_bytes(
            crate::kernels::cuda::resident::hyper::HyperShape {
                m: 1,
                branches: gated.branches,
                hidden: gated.hidden,
                rank: gated.rank,
            },
            cuda_dtype,
        )?;
        let (down_bytes, inject_bytes) = fused_down_inject_span(
            m.family(),
            down,
            fused.bytes(),
            need.down,
            need.inject,
            is_q80,
        )?;
        (
            fused.slice(0, down_bytes)?,
            Some(fused.slice(down_bytes, inject_bytes)?),
        )
    } else {
        (io.raw(down)?, Some(io.raw(inject)?))
    };
    let weights = GatedWeights {
        dtype,
        norm: io.raw(norm)?,
        down: down_range,
        up: io.raw(up)?,
        inject: inject_range,
    };
    gated.read(io, weights, cur, n)?;
    quantize_site_if_needed(m, io, layer, half, gated.input, n)
}

#[cfg(feature = "native-cuda")]
fn active_static_hyper_half<'a>(
    family: &str,
    layer: &Layer,
    halves: &'a [Option<[String; 4]>; 2],
    half: Half,
) -> Result<Option<&'a [String; 4]>, EngError> {
    let inactive = (half == Half::Mixer && matches!(layer.mixer, Mixer::None))
        || (half == Half::Forward && matches!(layer.forward, Forward::None));
    if inactive {
        return Ok(None);
    }
    halves[half as usize].as_ref().map(Some).ok_or_else(|| {
        EngError::BadRequest(format!(
            "{family}: static-hyper site missing active half {half:?}"
        ))
    })
}

#[cfg(feature = "native-cuda")]
fn read_static_hyper_site<M: Model>(
    m: &M,
    io: &StepIo<'_>,
    layer: &Layer,
    halves: &[Option<[String; 4]>; 2],
    half: Half,
    cur: &crate::kernels::cuda::DeviceBuffer,
    n: usize,
) -> Result<(), EngError> {
    let Some(half_names) = active_static_hyper_half(m.family(), layer, halves, half)? else {
        if half == Half::Mixer
            && let Some((s_read, s_norm)) = layer.forward.pre_mixer_shortcut()
        {
            m.static_hyper_shortcut(s_read, s_norm, cur, n)?;
        }
        return Ok(());
    };
    let sh = m.static_hyper_site()?;
    check_site_input(
        m.family(),
        m.core(),
        sh.input,
        sh.hidden,
        m.hidden(),
        "static-hyper",
    )?;
    let [read_w, norm_w, _, _] = half_names;
    sh.read(io, io.raw(read_w)?, Some(io.raw(norm_w)?), cur, n)?;
    if half == Half::Mixer
        && let Some((s_read, s_norm)) = layer.forward.pre_mixer_shortcut()
    {
        m.static_hyper_shortcut(s_read, s_norm, cur, n)?;
    }
    quantize_site_if_needed(m, io, layer, half, sh.input, n)
}

#[cfg(feature = "native-cuda")]
#[allow(clippy::too_many_arguments)]
fn apply_static_hyper_site<M: Model>(
    m: &M,
    io: &StepIo<'_>,
    layer: &Layer,
    halves: &[Option<[String; 4]>; 2],
    half: Half,
    cur: usize,
    next: usize,
    branch: &crate::kernels::cuda::DeviceBuffer,
    n: usize,
) -> Result<(), EngError> {
    let Some(half_names) = active_static_hyper_half(m.family(), layer, halves, half)? else {
        return Ok(());
    };
    let core = m.core();
    let sh = m.static_hyper_site()?;
    let [_, _, mix_t, write_w] = half_names;
    sh.apply(
        io,
        io.raw(mix_t)?,
        io.raw(write_w)?,
        &core.resid[cur],
        &core.resid[next],
        branch,
        n,
    )?;
    core.cur.set(next);
    Ok(())
}

#[cfg(feature = "native-cuda")]
struct NormInput<'a> {
    x: crate::kernels::cuda::DeviceRange<'a>,
    delta: Option<crate::kernels::cuda::DeviceRange<'a>>,
}

#[cfg(feature = "native-cuda")]
fn read_plain_or_post_norm<'a>(
    core: &'a Core,
    io: &StepIo<'_>,
    layer: &Layer,
    half: Half,
    n: usize,
    h: usize,
    pending_delta: bool,
) -> Result<Option<NormInput<'a>>, EngError> {
    let cur_idx = core.cur.get();
    // A plain site adds the mixer rows at the feed-forward's apply; a post-norm
    // site added them at the mixer's. When a plain forward half deferred its residual
    // add across layers, fold it into the mixer RMSNorm (`forward_out`) here.
    let (x_buf, delta) = match half {
        Half::Mixer if pending_delta => {
            if layer.norms[0].is_some() {
                (
                    &core.resid[cur_idx],
                    Some(core.forward_out.range(0, n * h * 4)?),
                )
            } else {
                let len = n * h;
                let next = 1 - cur_idx;
                site::add(
                    io,
                    core.resid[next].range(0, len * 4)?,
                    core.resid[cur_idx].range(0, len * 4)?,
                    core.forward_out.range(0, len * 4)?,
                    len,
                )?;
                core.cur.set(next);
                (&core.resid[next], None)
            }
        }
        Half::Mixer if matches!(layer.mixer, Mixer::None) => return Ok(None),
        Half::Forward if matches!(layer.forward, Forward::None) => return Ok(None),
        Half::Mixer => (&core.resid[cur_idx], None),
        Half::Forward
            if matches!(layer.site, Site::Plain) && matches!(layer.mixer, Mixer::None) =>
        {
            (&core.resid[cur_idx], None)
        }
        Half::Forward if matches!(layer.site, Site::Plain) => (
            &core.resid[cur_idx],
            Some(core.mix_out.range(0, n * h * 4)?),
        ),
        Half::Forward => (&core.resid[cur_idx], None),
    };
    Ok(Some(NormInput {
        x: x_buf.range(0, n * h * 4)?,
        delta,
    }))
}

#[cfg(feature = "native-cuda")]
fn read_depth_attention_site<'a, M: Model>(
    m: &'a M,
    io: &StepIo<'a>,
    visit: usize,
    half: Half,
    n: usize,
    query_name: Option<&str>,
    seal: bool,
) -> Result<Option<crate::kernels::cuda::DeviceRange<'a>>, EngError> {
    if m.depth_custom_read(visit, half, n) {
        return Ok(None);
    }
    let h = m.hidden();
    let site = m.depth_site()?;
    let (plane, blocks) = site_at(&site, visit)?;
    // The forward half reads after the mixer half's seal.
    let blocks = blocks + usize::from(seal && half == Half::Forward);
    let query = match query_name {
        // A query may hold several rows (one per role of a relative mixer): the walk
        // mixes under the first, and batches any extra bank/role queries beside it.
        Some(name) => Some(io.raw(name)?.slice(0, h * 4)?),
        None => None,
    };
    let extra = m.depth_bank(visit, half)?;
    site.depth.mix_read(
        io.ctx,
        io.stream,
        (query, site.input.range(0, n * h * 4)?),
        extra,
        (plane, blocks),
        n,
    )?;
    Ok(Some(site.input.range(0, n * h * 4)?))
}

/// Computes the element width of one residual row for `Walk::begin`.
/// Multi-stream sites return `streams * hidden`.
#[cfg(any(feature = "native-cuda", test))]
fn begin_row_width(site: Option<&Site>, hidden: usize, branches: usize) -> Result<usize, EngError> {
    let streams = match site {
        Some(Site::Mixed { .. }) => site::MIXED,
        Some(Site::Gated { .. }) => branches,
        #[cfg(feature = "native-cuda")]
        Some(Site::StaticHyper { .. }) => branches,
        _ => 1,
    };
    if streams == 0 {
        return Err(EngError::BadRequest(
            "step walk: residual site stream count must be at least 1".into(),
        ));
    }
    hidden
        .checked_mul(streams)
        .ok_or_else(|| EngError::BadRequest("step walk: begin row width overflows usize".into()))
}

#[cfg(feature = "native-cuda")]
fn branch_attend<M: Model>(
    m: &M,
    io: &StepIo<'_>,
    visit: usize,
    scoring: &attend::Scoring,
    slot: usize,
    n: usize,
    p0: usize,
) -> Result<(), EngError> {
    match scoring {
        attend::Scoring::Rotary {
            stem,
            gate,
            norms,
            sinks,
        } => {
            let (dims, rows, at) = m.attend_slot(slot, n, p0)?;
            let resolved = attend::resolve(
                &io.map(),
                stem,
                dims,
                gate.is_some(),
                *norms,
                sinks.as_deref(),
            )?;
            let mut cache = m.state().cache(slot)?;
            if let Some(window) = m.attend_window(slot) {
                cache.window = Some(window);
            }
            attend::mix(io, &resolved, &rows, cache, n, at)
        }
        attend::Scoring::Latent(names) => {
            let (dims, rows) = m.latent(slot, n)?;
            attend::latent::mix(io, names, dims, &rows, n, p0)
        }
        attend::Scoring::QkNorm { .. } => m.qknorm(visit, slot, n, p0),
        attend::Scoring::Relative => m.relative(visit, slot, n, p0),
        attend::Scoring::Dsa(names) => m.dsa(visit, names, slot, n, p0),
        attend::Scoring::Sparse { attend, indexer } => {
            let attend::Scoring::Rotary {
                stem,
                gate,
                norms,
                sinks,
            } = attend.as_ref()
            else {
                return Err(EngError::BadRequest(format!(
                    "{}: visit {visit} scores by an indexer over a read the step does not run",
                    m.family()
                )));
            };
            let (dims, rows, at) = m.attend_slot(slot, n, p0)?;
            let resolved = attend::resolve(
                &io.map(),
                stem,
                dims,
                gate.is_some(),
                *norms,
                sinks.as_deref(),
            )?;
            let indexer_dims = super::indexer::IndexerDims::of(&indexer.geometry, dims)?;
            let resolved_indexer = attend::resolve_indexer_on(&io.map(), indexer, indexer_dims)?;
            let mut cache = m.state().cache(slot)?;
            if let Some(window) = m.attend_window(slot) {
                cache.window = Some(window);
            }
            let keys = m.state().indexer_cache(slot)?;
            attend::sparse_geometry_ok(dims, indexer_dims, Some(cache.rows))?;
            attend::mix_sparse(
                io,
                &resolved,
                &resolved_indexer,
                indexer_dims,
                &rows,
                cache,
                keys,
                n,
                at,
            )
        }
    }
}

#[cfg(feature = "native-cuda")]
impl<M: Model> Visits for Walk<'_, M> {
    fn input_rows(&mut self, visit: usize, n: usize, p0: usize) -> Result<(), EngError> {
        self.0.input_rows(visit, n, p0)
    }

    fn range(&self) -> std::ops::Range<usize> {
        0..self.0.layers().len()
    }

    fn begin(&mut self, n: usize) -> Result<(), EngError> {
        let (core, scale) = (self.0.core(), self.0.embed_scale());
        core.cur.set(0);
        core.pending_forward_delta.set(false);
        self.0.begin(n)?;
        if scale == 1.0 {
            return Ok(());
        }
        let io = self.0.io(false);
        let h = self.0.hidden();
        let first_site = self.0.layers().first().map(|layer| &layer.site);
        let branches = match first_site {
            Some(Site::Gated { .. }) => self.0.gated_site()?.branches,
            Some(Site::StaticHyper { .. }) => self.0.static_hyper_site()?.branches,
            _ => 1,
        };
        let width = begin_row_width(first_site, h, branches)?;
        let bytes = n
            .checked_mul(width)
            .and_then(|elems| elems.checked_mul(4))
            .ok_or_else(|| {
                EngError::BadRequest("step walk: begin row_scale byte count overflows".into())
            })?;
        io.ctx.row_scale(
            io.stream,
            RowScaleCall {
                out: core.resid[1].range(0, bytes)?,
                x: core.resid[0].range(0, bytes)?,
                scale,
                m: n,
                n: width,
            },
        )?;
        core.cur.set(1);
        Ok(())
    }

    /// The model's own entry runs first so it still sees the states a rewind replaces. For a model
    /// that reads across passes, those are the last pass's states. Then a depth site marks
    /// or rewinds.
    fn enter(&mut self, visit: usize, n: usize, p0: usize) -> Result<(), EngError> {
        self.0.enter(visit, n, p0)?;
        let Site::DepthAttention { repeat, .. } = DeviceWalk::new(self.0).layer(visit)?.site else {
            return Ok(());
        };
        let io = self.0.io(false);
        let site = self.0.depth_site()?;
        let (plane, _) = site_at(&site, visit)?;
        match repeat {
            Repeat::Mark => site.depth.mark(io.ctx, io.stream, plane, n),
            Repeat::Rewind => site.depth.rewind(io.ctx, io.stream, plane, n),
            Repeat::Step | Repeat::Leave => Ok(()),
        }
    }

    /// A plain site reads the residual, and its feed-forward read adds the mixer rows in the same
    /// call. The other sites read the input their mix writes.
    fn read(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        let (m, layer) = (self.0, DeviceWalk::new(self.0).layer(visit)?);
        let (core, io, h) = (m.core(), m.io(false), m.hidden());
        let cur_idx = core.cur.get();
        let cur = &core.resid[cur_idx];
        let pending_delta = core.pending_forward_delta.replace(false);
        let (x, delta) = match &layer.site {
            Site::Plain | Site::PostNorm { .. } => {
                let Some(input) =
                    read_plain_or_post_norm(core, &io, layer, half, n, h, pending_delta)?
                else {
                    return m.tap(visit, half, Stage::Read);
                };
                (input.x, input.delta)
            }
            Site::Routed { routers, fork } => {
                let routed = m.routed_site()?;
                if *fork && half == Half::Mixer {
                    routed.fork(&io, cur, n)?;
                }
                let [weight, bias] = &routers[half as usize];
                let tensor = |name: &str| raw(io.weights, io.family, name);
                routed.route(&io, tensor(weight)?, tensor(bias)?, n)?;
                (routed.input.range(0, n * h * 4)?, None)
            }
            Site::Mixed { halves } => {
                let mixed = m.mixed_site()?;
                let [mix, base, scale] = &halves[half as usize];
                let (mix, mix_dtype) = io.raw_half(mix)?;
                let weights = MixWeights {
                    mix,
                    mix_dtype,
                    base: io.raw(base)?,
                    scale: io.raw(scale)?,
                };
                mixed.read(&io, weights, cur, n)?;
                (mixed.input.range(0, n * h * 4)?, None)
            }
            Site::Gated { halves } => {
                read_gated_site(m, &io, (visit, half), layer, &halves[half as usize], cur, n)?;
                return m.tap(visit, half, Stage::Read);
            }
            Site::StaticHyper { halves } => {
                read_static_hyper_site(m, &io, layer, halves, half, cur, n)?;
                return m.tap(visit, half, Stage::Read);
            }
            Site::DepthAttention { queries, seal, .. } => {
                let Some(x) = read_depth_attention_site(
                    m,
                    &io,
                    visit,
                    half,
                    n,
                    queries[half as usize].as_deref(),
                    *seal,
                )?
                else {
                    return m.tap(visit, half, Stage::Read);
                };
                (x, None)
            }
        };
        if let Some(weight) = &layer.norms[half as usize] {
            let norm = Norm {
                d: h,
                eps: m.eps(),
                x,
                delta,
                weight: io.raw(weight)?.slice(0, h * 4)?,
            };
            let y = core.normed.range(0, n * h * 4)?;
            let q8_out = core.normed_q8.range(0, q8(h, n))?;
            if half == Half::Mixer && mixer_skips_q8(&m.io(m.exact(n)), &layer.mixer, n) {
                io.norm_f32(n, norm, y, q8_out)?;
            } else {
                io.norm(n, norm, y, q8_out)?;
            }
        }
        m.tap(visit, half, Stage::Read)
    }

    fn branch(&mut self, visit: usize, half: Half, n: usize, p0: usize) -> Result<(), EngError> {
        let (m, layer) = (self.0, DeviceWalk::new(self.0).layer(visit)?);
        let (core, io) = (m.core(), m.io(m.exact(n)));
        match half {
            Half::Mixer => match &layer.mixer {
                Mixer::Delta { names, slot } => {
                    let (dims, channel) = m.delta()?;
                    let resolved = names.resolve(&io.map(), dims)?;
                    let rows = DeltaRows {
                        channel,
                        ..core.delta_rows()
                    };
                    let state = m.state().delta(*slot, &resolved)?;
                    // A verify window's rows go one at a time by the one-row rule, so each keeps
                    // the bits of a one-row step, whether the walk keeps per-row checkpoints or
                    // not. A longer chunk is a prompt's: its rows take the chunk scan.
                    if n > 1 && (m.running_checkpoints().is_some() || m.verify_window(n)) {
                        delta::mix_checkpointed_with_form(
                            &io,
                            &resolved,
                            &rows,
                            state,
                            *slot,
                            m.running_checkpoints(),
                            n,
                            p0,
                            m.delta_heads_form(),
                        )?;
                    } else {
                        delta::mix_with_form(
                            &io,
                            &resolved,
                            &rows,
                            state,
                            n,
                            p0,
                            m.delta_heads_form(),
                        )?;
                    }
                }
                Mixer::Mamba { slot, .. } => m.mamba(visit, *slot, n, p0)?,
                Mixer::None => {}
                Mixer::Attend { scoring, slot } => {
                    branch_attend(m, &io, visit, scoring, *slot, n, p0)?
                }
            },
            Half::Forward => match &layer.forward {
                Forward::Dense([gate, up, down]) => {
                    let (join, scratch) = m.dense(n)?;
                    let weights = ffn::Weights::named(&io, gate, up, down)?;
                    let x = core.normed_rows();
                    ffn::gated(&io, weights, join, x, n, scratch, &core.forward_out)?;
                }
                Forward::DenseUngated { up, down, clamp } => {
                    let (up_buf, act) = m.dense_ungated(n)?;
                    let x = core.normed_rows();
                    ffn::ungated(
                        &io,
                        io.native(up)?,
                        io.native(down)?,
                        x,
                        n,
                        *clamp,
                        up_buf,
                        act,
                        &core.forward_out,
                    )?;
                }
                Forward::Routed(names) => {
                    if !m.forward_routed_external(visit, names, n)? {
                        let (dims, scratch, shared) = m.routed_opt(n)?;
                        let (x, out) = (core.normed_rows(), &core.forward_out);
                        moe::forward_on(&io, names, dims, scratch, shared, x, n, out)?;
                    }
                    m.observe_routed(visit, n)?;
                }
                Forward::RoutedUngated {
                    router,
                    bias,
                    stacks,
                    shared,
                } => {
                    m.routed_ungated(visit, router, bias.as_deref(), stacks, shared.as_ref(), n)?;
                    m.observe_routed(visit, n)?;
                }
                Forward::RoutedUngatedLatent(names) => {
                    m.routed_ungated_latent(visit, names, n)?;
                    m.observe_routed(visit, n)?;
                }
                Forward::StackedRouted => m.stacked_routed(visit, n, p0)?,
                Forward::None => {}
            },
        }
        if half == Half::Forward
            && let Some((name, scale)) = m.forward_steer(visit)
        {
            let h = m.hidden();
            let x = core.forward_out.range(0, n * h * 4)?;
            let bias = io.raw(name)?.slice(0, h * 4)?;
            super::rows::Cuda::rows_add_scaled_bias(&io, n, h, scale, x, bias)?;
        }
        m.tap(visit, half, Stage::Branch)
    }

    /// A plain site adds the feed-forward rows into the other residual plane. A routed site
    /// merges each branch into both streams and ends on their mean. A mixed site writes the
    /// other plane after each branch. A post-norm site norms each branch before it adds it, and
    /// scales the feed-forward's by the layer's output scale.
    fn apply(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        let walk = DeviceWalk::new(self.0);
        let (m, layer) = (self.0, walk.layer(visit)?);
        let (core, io, h) = (m.core(), m.io(false), m.hidden());
        let (cur, next) = (core.cur.get(), core.cur.get() ^ 1);
        let branch = walk.branch_rows(half);
        match &layer.site {
            Site::Plain if half == Half::Mixer && matches!(layer.mixer, Mixer::None) => {}
            Site::Plain if half == Half::Forward && matches!(layer.forward, Forward::None) => {}
            Site::Plain if half == Half::Mixer && matches!(layer.forward, Forward::None) => {
                let len = n * h;
                let out = core.resid[next].range(0, len * 4)?;
                let x = core.resid[cur].range(0, len * 4)?;
                site::add(&io, out, x, branch.range(0, len * 4)?, len)?;
                core.cur.set(next);
            }
            Site::Plain if half == Half::Mixer => {}
            Site::Plain if self.0.can_defer_forward_delta(visit) => {
                core.pending_forward_delta.set(true);
            }
            Site::Plain => {
                let len = n * h;
                let out = core.resid[next].range(0, len * 4)?;
                let x = core.resid[cur].range(0, len * 4)?;
                site::add(&io, out, x, branch.range(0, len * 4)?, len)?;
                core.cur.set(next);
            }
            Site::Routed { .. } => {
                let routed = m.routed_site()?;
                routed.merge(&io, branch, n)?;
                if half == Half::Forward {
                    routed.mean(&io, core.resid[cur].range(0, n * h * 4)?, n)?;
                }
            }
            Site::Mixed { .. } => {
                let mixed = m.mixed_site()?;
                mixed.apply(&io, &core.resid[cur], &core.resid[next], branch, n)?;
                core.cur.set(next);
            }
            Site::Gated { .. } => {
                let gated = m.gated_site()?;
                // The apply adds under the gate in place, so the residual stays in `cur`.
                gated.apply(&io, &core.resid[cur], branch, n)?;
            }
            Site::StaticHyper { .. }
                if (half == Half::Mixer && matches!(layer.mixer, Mixer::None))
                    || (half == Half::Forward && matches!(layer.forward, Forward::None)) => {}
            Site::StaticHyper { halves } => {
                apply_static_hyper_site(m, &io, layer, halves, half, cur, next, branch, n)?;
            }
            Site::PostNorm { post, scale, eps } => {
                let len = n * h;
                let normed = core.normed.range(0, len * 4)?;
                let norm = Norm {
                    d: h,
                    eps: eps.unwrap_or_else(|| m.eps()),
                    x: branch.range(0, len * 4)?,
                    delta: None,
                    weight: io.raw(&post[half as usize])?.slice(0, h * 4)?,
                };
                io.norm_f32(n, norm, normed, core.normed_q8.range(0, q8(h, n))?)?;
                let x = core.resid[cur].range(0, len * 4)?;
                let out = core.resid[next].range(0, len * 4)?;
                if half == Half::Forward
                    && let Some(scale) = scale
                {
                    // The branch rows are spent: they take the sum the scale reads.
                    let sum = branch.range(0, len * 4)?;
                    site::add(&io, sum, x, normed, len)?;
                    io.ctx.row_scale(
                        io.stream,
                        RowScaleCall {
                            out,
                            x: branch.range(0, len * 4)?,
                            scale: m.scalar(scale)?,
                            m: n,
                            n: h,
                        },
                    )?;
                } else {
                    site::add(&io, out, x, normed, len)?;
                }
                core.cur.set(next);
            }
            Site::DepthAttention { seal, .. } => {
                let site = m.depth_site()?;
                let at = site_at(&site, visit)?;
                let rows = branch.range(0, n * h * 4)?;
                site.depth
                    .apply(io.ctx, io.stream, half, *seal, rows, at, n)?;
            }
        }
        m.tap(visit, half, Stage::Apply)
    }

    fn graph_state(&self) -> super::walk::WalkGraphState {
        let core = self.0.core();
        super::walk::WalkGraphState {
            cur: core.cur.get(),
            pending_forward_delta: core.pending_forward_delta.get(),
        }
    }

    fn set_graph_state(&self, state: super::walk::WalkGraphState) {
        let core = self.0.core();
        core.cur.set(state.cur);
        core.pending_forward_delta.set(state.pending_forward_delta);
    }

    fn graph_mode(&self, visit: usize) -> super::walk::VisitGraphMode {
        let Ok(layer) = DeviceWalk::new(self.0).layer(visit) else {
            return super::walk::VisitGraphMode::PreForwardWithPost;
        };
        if matches!(layer.forward, Forward::Dense(_)) {
            super::walk::VisitGraphMode::WholeVisit
        } else if matches!(layer.site, Site::Plain) && self.0.can_defer_forward_delta(visit) {
            super::walk::VisitGraphMode::PreForwardOnly
        } else {
            super::walk::VisitGraphMode::PreForwardWithPost
        }
    }

    fn on_graph_phase(&self, visit: usize, is_post: bool, event: super::walk::GraphPhaseEvent) {
        self.0.on_trunk_graph_phase(visit, is_post, event);
    }
}

#[cfg(any(not(feature = "native-cuda"), feature = "native-vulkan"))]
fn device_branch_forward<M: Model<D>, D: Device>(
    m: &M,
    io: &StepIo<'_, D>,
    core: &Core<D::Buffer>,
    visit: usize,
    forward: &Forward,
    n: usize,
    p0: usize,
) -> Result<(), EngError> {
    match forward {
        Forward::Dense([gate, up, down]) => {
            let (join, scratch) = m.dense(n)?;
            let weights = ffn::Weights::named(io, gate, up, down)?;
            let x = core.normed_rows_for::<D>();
            ffn::gated(io, weights, join, x, n, scratch, &core.forward_out)?;
        }
        Forward::DenseUngated { up, down, clamp } => {
            let (up_buf, act) = m.dense_ungated(n)?;
            let x = core.normed_rows_for::<D>();
            ffn::ungated(
                io,
                io.native(up)?,
                io.native(down)?,
                x,
                n,
                *clamp,
                up_buf,
                act,
                &core.forward_out,
            )?;
        }
        Forward::Routed(names) => {
            if !m.forward_routed_external(visit, names, n)? {
                #[cfg(any(
                    feature = "native-cuda",
                    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
                ))]
                {
                    let (dims, scratch, shared) = m.routed_opt(n)?;
                    let (x, out) = (core.normed_rows_for::<D>(), &core.forward_out);
                    moe::forward_on(io, names, dims, scratch, shared, x, n, out)?;
                }
                #[cfg(not(any(
                    feature = "native-cuda",
                    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
                )))]
                return unsupported(m.family(), "routed MoE forward on this device");
            }
            m.observe_routed(visit, n)?;
        }
        Forward::RoutedUngated {
            router,
            bias,
            stacks,
            shared,
        } => {
            m.routed_ungated(visit, router, bias.as_deref(), stacks, shared.as_ref(), n)?;
            m.observe_routed(visit, n)?;
        }
        Forward::RoutedUngatedLatent(names) => {
            m.routed_ungated_latent(visit, names, n)?;
            m.observe_routed(visit, n)?;
        }
        Forward::StackedRouted => m.stacked_routed(visit, n, p0)?,
        Forward::None => {}
    }
    Ok(())
}

#[cfg(any(not(feature = "native-cuda"), feature = "native-vulkan"))]
impl<M: Model<D>, D: Device> Visits for DeviceWalk<'_, M, D> {
    fn input_rows(&mut self, visit: usize, n: usize, p0: usize) -> Result<(), EngError> {
        self.0.input_rows(visit, n, p0)
    }

    fn range(&self) -> std::ops::Range<usize> {
        0..self.0.layers().len()
    }

    fn begin(&mut self, n: usize) -> Result<(), EngError> {
        let core = self.0.core();
        core.cur.set(0);
        core.pending_forward_delta.set(false);
        self.0.begin(n)
    }

    fn enter(&mut self, visit: usize, n: usize, p0: usize) -> Result<(), EngError> {
        self.0.enter(visit, n, p0)?;
        let Site::DepthAttention { repeat, .. } = self.layer(visit)?.site else {
            return Ok(());
        };
        let io = self.0.io(false);
        let site = self.0.depth_site()?;
        let (plane, _) = site_at(&site, visit)?;
        match repeat {
            Repeat::Mark => site.depth.mark(io.ctx, io.stream, plane, n),
            Repeat::Rewind => site.depth.rewind(io.ctx, io.stream, plane, n),
            Repeat::Step | Repeat::Leave => Ok(()),
        }
    }

    fn read(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        let (m, layer) = (self.0, self.layer(visit)?);
        let (core, io, h) = (m.core(), m.io(false), m.hidden());
        let cur = &core.resid[core.cur.get()];
        let (x, delta) = match &layer.site {
            Site::Plain | Site::PostNorm { .. } => {
                let branch = match half {
                    Half::Mixer => None,
                    Half::Forward if matches!(layer.site, Site::Plain) => {
                        Some(D::buffer_range(&core.mix_out, 0, n * h * 4)?)
                    }
                    Half::Forward => None,
                };
                (D::buffer_range(cur, 0, n * h * 4)?, branch)
            }
            Site::Mixed { halves } => {
                let mixed = m.mixed_site()?;
                let [mix, base, scale] = &halves[half as usize];
                let (mix, mix_dtype) = io.raw_half(mix)?;
                let weights = MixWeights {
                    mix,
                    mix_dtype,
                    base: io.raw(base)?,
                    scale: io.raw(scale)?,
                };
                mixed.read(&io, weights, cur, n)?;
                (D::buffer_range(mixed.input, 0, n * h * 4)?, None)
            }
            Site::Gated { halves } => {
                #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
                {
                    if layer.norms[half as usize].is_some() {
                        return Err(EngError::BadRequest(format!(
                            "{}: a gated residual site carries no layer norm",
                            m.family()
                        )));
                    }
                    let gated = m.gated_site()?;
                    if gated.hidden != h || !std::ptr::eq(gated.input, &core.normed) {
                        return Err(EngError::BadRequest(format!(
                            "{}: gated site input must alias core.normed with width {h} (got {})",
                            m.family(),
                            gated.hidden
                        )));
                    }
                    let [norm, down, up, inject] = &halves[half as usize];
                    let weights = GatedWeights {
                        dtype: m.gated_dtype_at(visit, half)?,
                        norm: io.raw(norm)?,
                        down: io.raw(down)?,
                        up: io.raw(up)?,
                        inject: Some(io.raw(inject)?),
                    };
                    gated.read(&io, weights, cur, n)?;
                    return m.tap(visit, half, Stage::Read);
                }
                #[cfg(not(all(
                    feature = "native-metal",
                    target_os = "macos",
                    target_arch = "aarch64"
                )))]
                {
                    let _ = halves;
                    return unsupported(m.family(), "a gated residual site on this device");
                }
            }
            #[cfg(feature = "native-cuda")]
            Site::Routed { .. } | Site::StaticHyper { .. } => {
                return unsupported(m.family(), "a CUDA residual site on DeviceWalk");
            }
            Site::DepthAttention { queries, seal, .. } => {
                if m.depth_custom_read(visit, half, n) {
                    return m.tap(visit, half, Stage::Read);
                }
                let site = m.depth_site()?;
                let (plane, blocks) = site_at(&site, visit)?;
                // The forward half reads after the mixer half's seal.
                let blocks = blocks + usize::from(*seal && half == Half::Forward);
                let query = match &queries[half as usize] {
                    Some(name) => Some(D::range_slice(io.raw(name)?, 0, h * 4)?),
                    None => None,
                };
                let extra = m.depth_bank(visit, half)?;
                site.depth.mix_read(
                    io.ctx,
                    io.stream,
                    (query, D::buffer_range(site.input, 0, n * h * 4)?),
                    extra,
                    (plane, blocks),
                    n,
                )?;
                (D::buffer_range(site.input, 0, n * h * 4)?, None)
            }
        };
        if let Some(weight) = &layer.norms[half as usize] {
            let norm = Norm {
                d: h,
                eps: m.eps(),
                x,
                delta,
                weight: D::range_slice(io.raw(weight)?, 0, h * 4)?,
            };
            let y = D::buffer_range(&core.normed, 0, n * h * 4)?;
            let q8_out = D::buffer_range(&core.normed_q8, 0, q8(h, n))?;
            if half == Half::Mixer && mixer_skips_q8(&m.io(m.exact(n)), &layer.mixer, n) {
                io.norm_f32(n, norm, y, q8_out)?;
            } else {
                io.norm(n, norm, y, q8_out)?;
            }
        }
        m.tap(visit, half, Stage::Read)
    }

    fn branch(&mut self, visit: usize, half: Half, n: usize, p0: usize) -> Result<(), EngError> {
        let (m, layer) = (self.0, self.layer(visit)?);
        let (core, io) = (m.core(), m.io(m.exact(n)));
        match half {
            Half::Mixer => match &layer.mixer {
                Mixer::Delta { names, slot } => {
                    let (dims, channel) = m.delta()?;
                    let resolved = names.resolve_on(&io.map(), dims)?;
                    let rows = DeltaRows {
                        channel,
                        ..core.delta_rows_for::<D>()
                    };
                    let state = m.state().delta_for::<D>(*slot, &resolved)?;
                    delta::mix_with_form(
                        &io,
                        &resolved,
                        &rows,
                        state,
                        n,
                        p0,
                        m.delta_heads_form(),
                    )?;
                }
                Mixer::Mamba { slot, .. } => m.mamba(visit, *slot, n, p0)?,
                Mixer::None => {}
                Mixer::Attend { scoring, slot } => match scoring {
                    attend::Scoring::Rotary {
                        stem,
                        gate,
                        norms,
                        sinks,
                    } => {
                        let (dims, rows, at) = m.attend_slot(*slot, n, p0)?;
                        let resolved = attend::resolve_on(
                            &io.map(),
                            stem,
                            dims,
                            gate.is_some(),
                            *norms,
                            sinks.as_deref(),
                        )?;
                        let mut cache = m.state().cache_for::<D>(*slot)?;
                        if let Some(window) = m.attend_window(*slot) {
                            cache.window = Some(window);
                        }
                        attend::mix(&io, &resolved, &rows, cache, n, at)?;
                    }
                    attend::Scoring::Latent(names) => {
                        let (dims, rows) = m.latent(*slot, n)?;
                        attend::latent::mix(&io, names, dims, &rows, n, p0)?;
                    }
                    attend::Scoring::Relative => m.relative(visit, *slot, n, p0)?,
                    attend::Scoring::Dsa(names) => m.dsa(visit, names, *slot, n, p0)?,
                    attend::Scoring::Sparse { attend, indexer } => {
                        #[cfg(all(
                            feature = "native-metal",
                            target_os = "macos",
                            target_arch = "aarch64"
                        ))]
                        {
                            let attend::Scoring::Rotary {
                                stem,
                                gate,
                                norms,
                                sinks,
                            } = attend.as_ref()
                            else {
                                return Err(EngError::BadRequest(format!(
                                    "{}: visit {visit} scores by an indexer over a read the step does not run",
                                    m.family()
                                )));
                            };
                            let (dims, rows, at) = m.attend_slot(*slot, n, p0)?;
                            let resolved = attend::resolve_on(
                                &io.map(),
                                stem,
                                dims,
                                gate.is_some(),
                                *norms,
                                sinks.as_deref(),
                            )?;
                            let indexer_dims =
                                super::indexer::IndexerDims::of(&indexer.geometry, dims)?;
                            let resolved_indexer =
                                attend::resolve_indexer_on(&io.map(), indexer, indexer_dims)?;
                            let mut cache = m.state().cache_for::<D>(*slot)?;
                            if let Some(window) = m.attend_window(*slot) {
                                cache.window = Some(window);
                            }
                            let keys = m.state().indexer_cache_for::<D>(*slot)?;
                            attend::sparse_geometry_ok(dims, indexer_dims, Some(cache.rows))?;
                            attend::mix_sparse(
                                &io,
                                &resolved,
                                &resolved_indexer,
                                indexer_dims,
                                &rows,
                                cache,
                                keys,
                                n,
                                at,
                            )?;
                        }
                        #[cfg(not(all(
                            feature = "native-metal",
                            target_os = "macos",
                            target_arch = "aarch64"
                        )))]
                        {
                            let _ = (attend, indexer);
                            return Err(attend::sparse_unrun(visit));
                        }
                    }
                    #[cfg(feature = "native-cuda")]
                    attend::Scoring::QkNorm { .. } => {
                        return unsupported(m.family(), "CUDA QkNorm attention on DeviceWalk");
                    }
                },
            },
            Half::Forward => device_branch_forward(m, &io, core, visit, &layer.forward, n, p0)?,
        }
        if half == Half::Forward
            && let Some((name, scale)) = m.forward_steer(visit)
        {
            let h = m.hidden();
            let x = D::buffer_range(&core.forward_out, 0, n * h * 4)?;
            let bias = D::range_slice(io.raw(name)?, 0, h * 4)?;
            D::rows_add_scaled_bias(&io, n, h, scale, x, bias)?;
        }
        m.tap(visit, half, Stage::Branch)
    }

    fn apply(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        let (m, layer) = (self.0, self.layer(visit)?);
        let (core, io, h) = (m.core(), m.io(false), m.hidden());
        let (cur, next) = (core.cur.get(), core.cur.get() ^ 1);
        let branch = self.branch_rows(half);
        match &layer.site {
            Site::Plain if half == Half::Mixer && matches!(layer.mixer, Mixer::None) => {}
            Site::Plain if half == Half::Forward && matches!(layer.forward, Forward::None) => {}
            Site::Plain if half == Half::Mixer && matches!(layer.forward, Forward::None) => {
                let len = n * h;
                let out = D::buffer_range(&core.resid[next], 0, len * 4)?;
                let x = D::buffer_range(&core.resid[cur], 0, len * 4)?;
                site::add(&io, out, x, D::buffer_range(branch, 0, len * 4)?, len)?;
                core.cur.set(next);
            }
            Site::Plain if half == Half::Mixer => {}
            Site::Plain => {
                let len = n * h;
                let out = D::buffer_range(&core.resid[next], 0, len * 4)?;
                let x = D::buffer_range(&core.resid[cur], 0, len * 4)?;
                site::add(&io, out, x, D::buffer_range(branch, 0, len * 4)?, len)?;
                core.cur.set(next);
            }
            Site::PostNorm { post, scale, eps } => {
                if scale.is_some() {
                    return unsupported(
                        m.family(),
                        "a scaled post-norm residual site on this device",
                    );
                }
                let len = n * h;
                let normed = D::buffer_range(&core.normed, 0, len * 4)?;
                let norm = Norm {
                    d: h,
                    eps: eps.unwrap_or_else(|| m.eps()),
                    x: D::buffer_range(branch, 0, len * 4)?,
                    delta: None,
                    weight: D::range_slice(io.raw(&post[half as usize])?, 0, h * 4)?,
                };
                let q8_out = D::buffer_range(&core.normed_q8, 0, q8(h, n))?;
                io.norm_f32(n, norm, normed, q8_out)?;
                let x = D::buffer_range(&core.resid[cur], 0, len * 4)?;
                let out = D::buffer_range(&core.resid[next], 0, len * 4)?;
                site::add(&io, out, x, normed, len)?;
                core.cur.set(next);
            }
            Site::Mixed { .. } => {
                let mixed = m.mixed_site()?;
                mixed.apply(&io, &core.resid[cur], &core.resid[next], branch, n)?;
                core.cur.set(next);
            }
            Site::Gated { .. } => {
                #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
                {
                    let gated = m.gated_site()?;
                    gated.apply(&io, &core.resid[cur], branch, n)?;
                }
                #[cfg(not(all(
                    feature = "native-metal",
                    target_os = "macos",
                    target_arch = "aarch64"
                )))]
                return unsupported(m.family(), "a gated residual site on this device");
            }
            #[cfg(feature = "native-cuda")]
            Site::Routed { .. } | Site::StaticHyper { .. } => {
                return unsupported(m.family(), "a CUDA residual site on DeviceWalk");
            }
            Site::DepthAttention { seal, .. } => {
                let site = m.depth_site()?;
                let at = site_at(&site, visit)?;
                let rows = D::buffer_range(branch, 0, n * h * 4)?;
                site.depth
                    .apply(io.ctx, io.stream, half, *seal, rows, at, n)?;
            }
        }
        m.tap(visit, half, Stage::Apply)
    }

    fn graph_state(&self) -> super::walk::WalkGraphState {
        let core = self.0.core();
        super::walk::WalkGraphState {
            cur: core.cur.get(),
            pending_forward_delta: core.pending_forward_delta.get(),
        }
    }

    fn set_graph_state(&self, state: super::walk::WalkGraphState) {
        let core = self.0.core();
        core.cur.set(state.cur);
        core.pending_forward_delta.set(state.pending_forward_delta);
    }

    fn graph_mode(&self, visit: usize) -> super::walk::VisitGraphMode {
        let Ok(layer) = DeviceWalk::new(self.0).layer(visit) else {
            return super::walk::VisitGraphMode::PreForwardWithPost;
        };
        if matches!(layer.forward, Forward::Dense(_)) {
            super::walk::VisitGraphMode::WholeVisit
        } else if matches!(layer.site, Site::Plain) && self.0.can_defer_forward_delta(visit) {
            super::walk::VisitGraphMode::PreForwardOnly
        } else {
            super::walk::VisitGraphMode::PreForwardWithPost
        }
    }

    fn on_graph_phase(&self, visit: usize, is_post: bool, event: super::walk::GraphPhaseEvent) {
        self.0.on_trunk_graph_phase(visit, is_post, event);
    }
}

#[cfg(not(feature = "native-cuda"))]
impl<M: Model<DefaultDevice>> Visits for Walk<'_, M> {
    fn input_rows(&mut self, visit: usize, n: usize, p0: usize) -> Result<(), EngError> {
        DeviceWalk::<M, DefaultDevice>::new(self.0).input_rows(visit, n, p0)
    }

    fn range(&self) -> std::ops::Range<usize> {
        DeviceWalk::<M, DefaultDevice>::new(self.0).range()
    }

    fn begin(&mut self, n: usize) -> Result<(), EngError> {
        DeviceWalk::<M, DefaultDevice>::new(self.0).begin(n)
    }

    fn enter(&mut self, visit: usize, n: usize, p0: usize) -> Result<(), EngError> {
        DeviceWalk::<M, DefaultDevice>::new(self.0).enter(visit, n, p0)
    }

    fn read(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        DeviceWalk::<M, DefaultDevice>::new(self.0).read(visit, half, n)
    }

    fn branch(&mut self, visit: usize, half: Half, n: usize, p0: usize) -> Result<(), EngError> {
        DeviceWalk::<M, DefaultDevice>::new(self.0).branch(visit, half, n, p0)
    }

    fn apply(&mut self, visit: usize, half: Half, n: usize) -> Result<(), EngError> {
        DeviceWalk::<M, DefaultDevice>::new(self.0).apply(visit, half, n)
    }
}

/// Deduplicated dense 2D projection tensor names across `layers` (plus optional `head`, e.g.
/// `"output.weight"`), in load order.
#[cfg(any(test, feature = "native-cuda"))]
pub(crate) fn dense_tensors(layers: &[Layer], head: Option<&str>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut names = Vec::new();
    if let Some(head) = head
        && seen.insert(head.to_owned())
    {
        names.push(head.to_owned());
    }
    for name in layers.iter().flat_map(Layer::dense_tensors) {
        if seen.insert(name.clone()) {
            names.push(name);
        }
    }
    names
}

/// Every tensor a card holds for `layers`, in load order: the head, each block's tensors once,
/// and the final norm for non-gated sites. A block walked twice is loaded once. The embedding
/// stays on the host.
pub(crate) fn tensors(layers: &[Layer]) -> Vec<String> {
    let mut names = vec!["output.weight".to_owned()];
    let mut seen = std::collections::HashSet::new();
    for name in layers.iter().flat_map(Layer::tensors) {
        if seen.insert(name.clone()) {
            names.push(name);
        }
    }
    if !layers.iter().any(|l| matches!(l.site, Site::Gated { .. })) {
        names.push("output_norm.weight".to_owned());
    }
    names
}

/// Shortest leading layer prefix covering every layer that writes persistent cross-token state.
/// Trailing layers after this prefix can be skipped during no-logits prefill chunks without
/// affecting cached state or subsequent tokens. Models with stateful hooks (`enter`, `input_rows`,
/// `tap`) must bypass this prefix skip for hooks that must observe trailing layers (as `GemmaStep`
/// does while tracing).
#[cfg(any(test, feature = "native-cuda"))]
pub(crate) fn state_writing_prefix(layers: &[Layer]) -> usize {
    layers
        .iter()
        .rposition(Layer::writes_persistent_state)
        .map_or(0, |last| last + 1)
}

#[cfg(all(
    test,
    any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )
))]
mod dense_tensor_tests {
    use super::*;
    use crate::family::gguf_model::Inventory;
    use crate::family::spec::QWEN3_6_35B_A3B;
    use crate::family::step::trunk_recipe::{Blocks, every_nth_attends, layers};
    use std::collections::BTreeSet;

    #[test]
    fn a_gated_site_names_its_eight_tensors_and_takes_no_norms() {
        let half = |site: &str| {
            ["norm", "down", "up", "inject"].map(|part| format!("blk.0.hc_{site}_{part}.weight"))
        };
        let layer = Layer {
            norms: [None, None],
            site: Site::Gated {
                halves: [half("attn"), half("ffn")],
            },
            mixer: Mixer::relative(0),
            forward: Forward::StackedRouted,
        };
        assert_eq!(
            layer.tensors(),
            [
                "blk.0.hc_attn_norm.weight",
                "blk.0.hc_attn_down.weight",
                "blk.0.hc_attn_up.weight",
                "blk.0.hc_attn_inject.weight",
                "blk.0.hc_ffn_norm.weight",
                "blk.0.hc_ffn_down.weight",
                "blk.0.hc_ffn_up.weight",
                "blk.0.hc_ffn_inject.weight",
            ]
        );
    }

    #[test]
    fn qwen36_dense_tensors_match_specialist_inventory() {
        let spec = &QWEN3_6_35B_A3B;
        let inv = Inventory::for_spec(spec).expect("qwen36 inventory");
        let specialist_dense: BTreeSet<String> = inv
            .tensors()
            .iter()
            .filter(|t| t.is_dense_matrix() && t.name != "token_embd.weight")
            .map(|t| t.name.clone())
            .collect();

        let blocks = Blocks {
            split_delta_inputs: true,
            experts: true,
        };
        let (recipe_layers, _) = layers(&every_nth_attends(spec.layers as usize, 4), blocks);
        let shared_dense = dense_tensors(&recipe_layers, Some("output.weight"));
        let shared_set: BTreeSet<String> = shared_dense.iter().cloned().collect();

        assert_eq!(shared_set.len(), shared_dense.len(), "no duplicate names");
        assert_eq!(shared_set, specialist_dense);
        assert!(shared_set.contains("blk.0.ssm_alpha.weight"));
        assert!(shared_set.contains("blk.0.ssm_beta.weight"));
        assert!(!shared_set.contains("blk.0.ffn_gate_exps.weight"));
        assert!(!shared_set.contains("blk.0.ffn_gate_inp.weight"));
        assert!(!shared_set.contains("blk.0.ssm_conv1d.weight"));
        assert!(!shared_set.contains("blk.3.attn_q_norm.weight"));
    }

    #[test]
    fn looped_and_channel_delta_recipes_classify_only_dense_matrices() {
        let blocks = Blocks {
            split_delta_inputs: false,
            experts: false,
        };
        let mut visits = every_nth_attends(4, 4);
        visits.push(visits[0]); // revisit blk.0 to verify deduplication
        let (recipe_layers, _) = layers(&visits, blocks);
        let dense = dense_tensors(&recipe_layers, Some("output.weight"));
        let set: BTreeSet<&str> = dense.iter().map(String::as_str).collect();
        assert_eq!(set.len(), dense.len());
        assert!(set.contains("output.weight"));
        assert!(set.contains("blk.0.attn_qkv_gate.weight"));
        assert!(set.contains("blk.0.ssm_beta_alpha.weight"));
        assert!(set.contains("blk.0.ssm_out.weight"));
        assert!(set.contains("blk.0.ffn_gate.weight"));
        assert!(set.contains("blk.3.attn_q.weight"));
        assert!(!set.contains("blk.0.attn_norm.weight"));
        assert!(!set.contains("blk.0.ssm_a"));
        assert!(!set.contains("blk.3.attn_k_norm.weight"));

        // Channel-rule delta keeps beta/decay/delta raw and marks only inputs + out dense.
        let ch = Layer {
            norms: [Some("blk.0.attn_norm.weight".into()), None],
            site: Site::Plain,
            mixer: Mixer::Delta {
                slot: 0,
                names: Box::new(DeltaNames {
                    rule: delta::RuleNames::Channels {
                        inputs: [
                            "blk.0.attn_q.weight".into(),
                            "blk.0.attn_k.weight".into(),
                            "blk.0.attn_v.weight".into(),
                            "blk.0.ssm_g.weight".into(),
                        ],
                        decay_a: "blk.0.ssm_f_a.weight".into(),
                        decay_b: "blk.0.ssm_f_b.weight".into(),
                        rank: 16,
                        beta: "blk.0.ssm_beta.weight".into(),
                        delta: "blk.0.ssm_rda.weight".into(),
                        lower_bound: 0.0,
                        norm_eps: 1e-6,
                    },
                    out: "blk.0.attn_output.weight".into(),
                    conv: "blk.0.ssm_conv1d.weight".into(),
                    a: "blk.0.ssm_a".into(),
                    dt_bias: "blk.0.ssm_dt.bias".into(),
                    norm: "blk.0.ssm_norm.weight".into(),
                }),
            },
            forward: Forward::StackedRouted,
        };
        let ch_dense = ch.dense_tensors();
        assert_eq!(
            ch_dense,
            vec![
                "blk.0.attn_q.weight",
                "blk.0.attn_k.weight",
                "blk.0.attn_v.weight",
                "blk.0.ssm_g.weight",
                "blk.0.attn_output.weight",
            ]
        );
    }

    #[test]
    fn mixer_input_roles_covers_only_project_role_into_mixers() {
        use crate::family::step::delta::{DeltaNames, RuleNames};
        let split_delta = Mixer::Delta {
            names: Box::new(DeltaNames::split("blk.0")),
            slot: 0,
        };
        assert_eq!(
            mixer_input_roles(&split_delta),
            Some(vec![
                ("attn_qkv", "blk.0.attn_qkv.weight".to_owned()),
                ("attn_gate", "blk.0.attn_gate.weight".to_owned()),
                ("ssm_beta", "blk.0.ssm_beta.weight".to_owned()),
                ("ssm_alpha", "blk.0.ssm_alpha.weight".to_owned()),
            ])
        );

        let fused_delta = Mixer::Delta {
            names: Box::new(DeltaNames::fused("blk.1")),
            slot: 1,
        };
        assert_eq!(
            mixer_input_roles(&fused_delta),
            Some(vec![
                ("attn_qkv", "blk.1.attn_qkv_gate.weight".to_owned()),
                ("attn_gate", "blk.1.ssm_beta_alpha.weight".to_owned()),
            ])
        );

        let rotary = Mixer::Attend {
            scoring: attend::Scoring::Rotary {
                stem: "blk.3".to_owned(),
                gate: None,
                norms: true,
                sinks: None,
            },
            slot: 0,
        };
        assert_eq!(
            mixer_input_roles(&rotary),
            Some(vec![
                ("attn_q", "blk.3.attn_q.weight".to_owned()),
                ("attn_k", "blk.3.attn_k.weight".to_owned()),
                ("attn_v", "blk.3.attn_v.weight".to_owned()),
            ])
        );

        // Mixers whose consumers do not all route through `project_role_into` must return None
        // so `read` never skips `q8_1` packing for them.
        let channel_delta = Mixer::Delta {
            names: Box::new(DeltaNames {
                rule: RuleNames::Channels {
                    inputs: ["q", "k", "v", "g"].map(str::to_owned),
                    decay_a: "a".to_owned(),
                    decay_b: "b".to_owned(),
                    rank: 16,
                    beta: "beta".to_owned(),
                    delta: "delta".to_owned(),
                    lower_bound: -10.0,
                    norm_eps: 1e-6,
                },
                out: "o".to_owned(),
                conv: "c".to_owned(),
                a: "sa".to_owned(),
                dt_bias: "dt".to_owned(),
                norm: "n".to_owned(),
            }),
            slot: 0,
        };
        assert_eq!(mixer_input_roles(&channel_delta), None);

        let relative = Mixer::Attend {
            scoring: attend::Scoring::Relative,
            slot: 0,
        };
        assert_eq!(mixer_input_roles(&relative), None);
    }

    #[test]
    fn looped_visits_walk_the_core_passes_times_and_the_rest_once() {
        let stock = looped_visits(25, 12..=22, 1).unwrap();
        assert_eq!(
            stock,
            (0..25)
                .map(|layer| Visit { layer, pass: 0 })
                .collect::<Vec<_>>()
        );
        let twice = looped_visits(25, 12..=22, 2).unwrap();
        assert_eq!(twice.len(), 36);
        let layers: Vec<usize> = twice.iter().map(|v| v.layer).collect();
        assert_eq!(
            layers,
            (0..12)
                .chain(12..=22)
                .chain(12..=22)
                .chain(23..25)
                .collect::<Vec<_>>()
        );
        let passes: Vec<usize> = twice.iter().map(|v| v.pass).collect();
        assert_eq!(passes.iter().filter(|p| **p == 1).count(), 11);
        assert!(
            twice
                .iter()
                .all(|v| v.layer < 12 || v.layer > 22 || v.pass < 2)
        );
        assert_eq!(looped_visits(25, 12..=22, 3).unwrap().len(), 47);
    }

    #[test]
    fn attention_slots_follow_each_visits_layer_at_every_depth() {
        let mla = [3, 7, 11, 15, 19, 23, 24];
        let order = |passes| attention_slots(&looped_visits(25, 12..=22, passes).unwrap(), &mla);
        assert_eq!(order(1), (0..mla.len()).collect::<Vec<_>>());
        // The prelude's 3, 7, 11; the core's 15, 19 on both passes; the tail's 23, 24.
        assert_eq!(order(2), [0, 1, 2, 3, 4, 3, 4, 5, 6]);
    }

    #[test]
    fn looped_visits_refuse_a_range_outside_the_list_and_zero_passes() {
        // A stock walk never consults the core: a short list still loads with one pass.
        assert_eq!(looped_visits(6, 12..=22, 1).unwrap().len(), 6);
        let end = 12;
        for (num_layers, core, passes) in [
            (25, 12..=25, 2),
            (25, 13..=end, 2),
            (25, 12..=22, 0),
            (0, 0..=0, 2),
        ] {
            assert!(looped_visits(num_layers, core, passes).is_err());
        }
    }
}

#[cfg(test)]
mod gate_fuse_tests {
    use super::*;

    fn layer(scoring: Scoring) -> Layer {
        Layer {
            norms: [None, None],
            site: Site::Plain,
            mixer: Mixer::Attend { scoring, slot: 0 },
            forward: Forward::Dense([String::new(), String::new(), String::new()]),
        }
    }

    #[test]
    fn a_gate_of_its_own_is_named_by_the_recipe_and_fused_at_load() {
        let gate = "blk.3.attn_gate.weight".to_owned();
        let gated = Scoring::Rotary {
            stem: "blk.3".into(),
            gate: Some(gate.clone()),
            norms: true,
            sinks: None,
        };
        assert_eq!(gated.tensors().last(), Some(&gate));
        assert_eq!(
            gated.fuses(128),
            vec![GateFuse {
                query: "blk.3.attn_q.weight".into(),
                gate,
                head_dim: 128,
            }]
        );
        let ungated = Scoring::Rotary {
            stem: "blk.3".into(),
            gate: None,
            norms: true,
            sinks: None,
        };
        assert!(ungated.fuses(128).is_empty());
        assert_eq!(
            gate_fuses(&[layer(gated), layer(ungated)], 128)
                .iter()
                .map(|fuse| (fuse.query.as_str(), fuse.gate.as_str()))
                .collect::<Vec<_>>(),
            [("blk.3.attn_q.weight", "blk.3.attn_gate.weight")]
        );
    }

    #[test]
    fn state_writing_prefix_keeps_stateful_sites_without_cuda() {
        let plain = Layer {
            norms: [Some("a".into()), Some("b".into())],
            site: Site::Plain,
            mixer: Mixer::relative(0),
            forward: Forward::Dense(["g".into(), "u".into(), "d".into()]),
        };
        let depth = Layer {
            site: Site::DepthAttention {
                queries: [None, None],
                seal: true,
                repeat: Repeat::Step,
            },
            ..Layer {
                norms: [Some("a".into()), Some("b".into())],
                site: Site::Plain,
                mixer: Mixer::relative(0),
                forward: Forward::Dense(["g".into(), "u".into(), "d".into()]),
            }
        };
        assert_eq!(state_writing_prefix(&[]), 0);
        assert_eq!(state_writing_prefix(&[plain, depth]), 2);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn state_writing_prefix_trims_only_trailing_shared_kv_layers() {
        let qk = |shared_kv| Scoring::QkNorm {
            stem: "blk.0".into(),
            rope_table: None,
            shared_values: false,
            shared_kv,
        };
        let post_norm = |scoring| Layer {
            norms: [Some("a".into()), Some("b".into())],
            site: Site::PostNorm {
                post: ["p0".into(), "p1".into()],
                scale: None,
                eps: None,
            },
            mixer: Mixer::Attend { scoring, slot: 0 },
            forward: Forward::Dense(["g".into(), "u".into(), "d".into()]),
        };
        let depth_shared = Layer {
            site: Site::DepthAttention {
                queries: [None, None],
                seal: true,
                repeat: Repeat::Step,
            },
            ..post_norm(qk(true))
        };
        let routed_shared = Layer {
            forward: Forward::StackedRouted,
            ..post_norm(qk(true))
        };
        // Empty and all-shared return 0.
        assert_eq!(state_writing_prefix(&[]), 0);
        assert_eq!(state_writing_prefix(&[post_norm(qk(true))]), 0);
        // Trailing shared-KV tail trims cleanly, matching Bolt E4B (24 physical + 18 shared).
        let layers = [
            post_norm(qk(false)),
            post_norm(qk(false)),
            post_norm(qk(true)),
            post_norm(qk(true)),
        ];
        assert_eq!(state_writing_prefix(&layers), 2);
        // Non-trailing shared-KV, DepthAttention, or non-dense forward keeps through last writer.
        let interleaved = [
            post_norm(qk(false)),
            post_norm(qk(true)),
            post_norm(qk(false)),
            post_norm(qk(true)),
        ];
        assert_eq!(state_writing_prefix(&interleaved), 3);
        let depth = [post_norm(qk(false)), depth_shared];
        assert_eq!(state_writing_prefix(&depth), 2);
        let routed = [post_norm(qk(false)), routed_shared];
        assert_eq!(state_writing_prefix(&routed), 2);
    }

    #[test]
    fn dense_ungated_and_static_hyper_report_tensors_and_persistent_state() {
        let ungated = Layer {
            norms: [Some("n0".into()), Some("n1".into())],
            site: Site::Plain,
            mixer: Mixer::Attend {
                scoring: Scoring::Relative,
                slot: 0,
            },
            forward: Forward::DenseUngated {
                up: "up.w".into(),
                down: "dn.w".into(),
                clamp: 16.0,
            },
        };
        assert_eq!(ungated.tensors(), ["n0", "n1", "up.w", "dn.w"]);
        assert_eq!(ungated.dense_tensors(), ["up.w", "dn.w"]);
        assert!(ungated.writes_persistent_state());

        #[cfg(feature = "native-cuda")]
        {
            let sh = Layer {
                norms: [None, None],
                site: Site::StaticHyper {
                    halves: [
                        Some(["r0".into(), "n0".into(), "m0".into(), "w0".into()]),
                        Some(["r1".into(), "n1".into(), "m1".into(), "w1".into()]),
                    ],
                },
                mixer: Mixer::Attend {
                    scoring: Scoring::Relative,
                    slot: 0,
                },
                forward: Forward::DenseUngated {
                    up: "up.w".into(),
                    down: "dn.w".into(),
                    clamp: 16.0,
                },
            };
            assert_eq!(
                sh.tensors(),
                [
                    "r0", "n0", "m0", "w0", "r1", "n1", "m1", "w1", "up.w", "dn.w"
                ]
            );
            assert!(sh.writes_persistent_state());

            let sh_single = Layer {
                norms: [None, None],
                site: Site::StaticHyper {
                    halves: [
                        Some(["r0".into(), "n0".into(), "m0".into(), "w0".into()]),
                        None,
                    ],
                },
                mixer: Mixer::Attend {
                    scoring: Scoring::Relative,
                    slot: 0,
                },
                forward: Forward::None,
            };
            assert_eq!(sh_single.tensors(), ["r0", "n0", "m0", "w0"]);
        }

        let latent = Layer {
            norms: [None, None],
            site: Site::Plain,
            mixer: Mixer::None,
            forward: Forward::RoutedUngatedLatent(Box::new(LatentUngatedNames {
                shortcut: Some(["sc_r".into(), "sc_n".into()]),
                router: "gate".into(),
                bias: "bias".into(),
                latent_down: "lat_d".into(),
                routed_norm: "rn".into(),
                latent_up: "lat_u".into(),
                stacks: ["exp_up".into(), "exp_dn".into()],
                shared: Some(["sh_up".into(), "sh_dn".into()]),
                store_slot: 0,
            })),
        };
        assert_eq!(latent.forward.pre_mixer_shortcut(), Some(("sc_r", "sc_n")));
        assert_eq!(
            latent.tensors(),
            [
                "sc_r", "sc_n", "gate", "bias", "lat_d", "rn", "lat_u", "exp_up", "exp_dn",
                "sh_up", "sh_dn"
            ]
        );
        #[cfg(feature = "native-cuda")]
        assert_eq!(latent.dense_tensors(), ["lat_d", "lat_u", "sh_up", "sh_dn"]);
        assert!(latent.writes_persistent_state());
    }
}

#[cfg(test)]
mod begin_width_tests {
    use super::*;

    #[test]
    fn begin_row_width_scales_multi_stream_sites() {
        assert_eq!(begin_row_width(None, 256, 1).unwrap(), 256);
        assert_eq!(begin_row_width(Some(&Site::Plain), 256, 1).unwrap(), 256);

        let gated = Site::Gated {
            halves: Default::default(),
        };
        assert_eq!(begin_row_width(Some(&gated), 256, 4).unwrap(), 1024);
        assert!(matches!(
            begin_row_width(Some(&gated), 256, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            begin_row_width(Some(&gated), usize::MAX, 4),
            Err(EngError::BadRequest(_))
        ));

        #[cfg(feature = "native-cuda")]
        {
            let mixed = Site::Mixed {
                halves: Default::default(),
            };
            let static_hyper = Site::StaticHyper {
                halves: Default::default(),
            };
            let routed = Site::Routed {
                routers: Default::default(),
                fork: false,
            };
            assert_eq!(begin_row_width(Some(&mixed), 256, 1).unwrap(), 1024);
            assert_eq!(begin_row_width(Some(&static_hyper), 256, 8).unwrap(), 2048);
            assert_eq!(begin_row_width(Some(&routed), 256, 2).unwrap(), 256);
        }
    }

    #[test]
    fn fused_down_inject_span_checks_exact_size_and_q80_refusal() {
        assert_eq!(
            fused_down_inject_span("qwen4", "hc_down_inject", 256, 192, 64, false).unwrap(),
            (192, 64)
        );
        assert!(matches!(
            fused_down_inject_span("qwen4", "hc_down_inject", 257, 192, 64, false),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            fused_down_inject_span("qwen4", "hc_down_inject", 255, 192, 64, false),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            fused_down_inject_span("qwen4", "hc_down_inject", 0, usize::MAX, 1, false),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            fused_down_inject_span("qwen4", "hc_down_inject", 256, 192, 64, true),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn forward_steer_parts_share_scale_and_common_batch_scale() {
        let cfg = ForwardSteerConfig::with_presets(
            vec![Some("blk.0.ffn_norm.weight".into())],
            0.5,
            vec![("low".into(), 0.0), ("high".into(), 2.0)],
        );
        assert!(cfg.parts_share_scale([], false));
        assert!(cfg.parts_share_scale([], true));
        assert!(cfg.parts_share_scale([None, Some(0.5)], false));
        assert!(cfg.parts_share_scale([None, Some(0.5)], true));
        assert!(!cfg.parts_share_scale([Some(2.0), Some(2.0)], true));
        assert!(cfg.parts_share_scale([Some(2.0), Some(2.0)], false));
        assert!(!cfg.parts_share_scale([Some(0.5), Some(2.0)], false));
        assert_eq!(cfg.common_batch_scale("test", []).unwrap(), 0.5);
        assert_eq!(
            cfg.common_batch_scale("test", [None, Some(0.5)]).unwrap(),
            0.5
        );
        assert_eq!(
            cfg.common_batch_scale("test", [Some(0.0), Some(-0.0)])
                .unwrap(),
            0.0
        );
        assert!(matches!(
            cfg.common_batch_scale("test", [Some(2.0), Some(0.0)]),
            Err(EngError::BadRequest(_))
        ));
        let zero_cfg = ForwardSteerConfig::with_presets(
            vec![Some("blk.0.ffn_norm.weight".into())],
            0.0,
            vec![("low".into(), 0.0)],
        );
        assert!(zero_cfg.parts_share_scale([Some(-0.0), None], true));
    }
}
