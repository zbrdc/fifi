//! A model as a list of layer visits: the description a resident decode step runs.
//!
//! A family used to write its own stepper in code, fixing the order of the mixer, feed-forward,
//! residual form, and head per family. A [`Recipe`] puts that order in data. A model is a list of
//! [`Visit`]s. A visit names the stored layer whose weights it reads and the mixer (an attention
//! kind or the gated DeltaNet). It also names the feed-forward (dense, routed experts with an
//! optional shared expert, or none). Before the visits sit the input stages: the token embedding
//! and, for models with them, n-gram rows. After the visits sit the head and an optional
//! multi-token-prediction head. A looped model lists a stored layer more than once. The weights
//! stay shared, and each visit keeps its own state (K/V cache, DeltaNet state).
//!
//! Weights come through a [`WeightMap`]. The recipe names a [`Role`] of a stored layer, and the map
//! names the checkpoint tensor that holds it. Thus one step serves a checkpoint named in any
//! convention. A family supplies a [`FamilySpec`], its recipe (usually [`Recipe::from_spec`], then
//! its own adjustments), and a weight map. A family writes a layer kernel only for new math.
//!
//! Two seams sit in the data on purpose. `window_rows` is the number of token rows a step takes:
//! 1 for plain decoding, more for a window checking drafted tokens in one pass. Thus speculation
//! is a step that already takes rows, not a second step. The kernel of a matrix is chosen per
//! stored layer by the type of its own tensor ([`WeightMap::storage`]). Thus a checkpoint
//! quantizing layers differently (early layers at one precision, late layers at another) needs no
//! recipe change.
//!
//! This module is pure data and checks: no card types, so the rules are tested on the host.

use crate::EngError;
use crate::family::spec::{
    Act, AttentionKind, FamilySpec, HyperConnection, IndexerGeometry, Router,
};
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
use crate::family::step::{
    delta::{DeltaNames, RuleNames},
    indexer::{Indexer, IndexerNames},
    moe,
    recipe::{Forward, Layer, Mixer, Scoring, Site as StepSite},
};
use crate::weights::GgufType;

/// The form of the residual stream through the visits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Residual {
    /// One stream of `hidden` values: `x + f(norm(x))` at every sublayer.
    Plain,
    /// `branches` streams mixed and applied by hyper-connection sites around each sublayer.
    Hyper(HyperConnection),
}

/// The feed-forward of a visit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Ffn {
    None,
    Dense {
        intermediate: u32,
        act: Act,
    },
    /// Routed experts, with a shared expert of `shared_inter` values for a non-zero width.
    Moe {
        experts: u32,
        top_k: u32,
        inter: u32,
        shared_inter: u32,
        router: Router,
        act: Act,
    },
}

/// One visit of a stored layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Visit {
    /// The stored layer whose weights this visit reads.
    pub(crate) stored: u32,
    pub(crate) mixer: AttentionKind,
    pub(crate) ffn: Ffn,
}

/// What enters the first visit besides the token embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputRows {
    None,
    /// Rows hashed from the token history and folded in after `layer` (the n-gram memory and
    /// the per-layer embedding block of Flash-Next).
    Ngram {
        layer: u32,
    },
}

/// The n-gram input rows of a model, named through a map. They specify the stored layer they fold
/// in after, the six tensors of the block, and the source table for their rows. This holds what a
/// step stages to fold them in. The execution itself is shared (`family::step::input_rows`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NgramInput {
    pub(crate) layer: u32,
    /// `width x embed` and `hidden x embed`.
    pub(crate) key: String,
    pub(crate) value: String,
    /// `width` each.
    pub(crate) norm_key: String,
    pub(crate) norm_query: String,
    pub(crate) norm_conv: String,
    /// `width x conv_kernel`.
    pub(crate) conv: String,
    /// The table the hashed rows are read from.
    pub(crate) table: String,
}

/// The output head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Head {
    /// Whether the output projection is the embedding table.
    pub(crate) tied: bool,
    /// The logit soft cap, for a model that has one.
    pub(crate) softcap: Option<f32>,
}

/// A multi-token-prediction head: `layers` extra visits after the main stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MtpHead {
    pub(crate) layers: u32,
}

/// A model as data.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Recipe {
    pub(crate) hidden: u32,
    pub(crate) vocab: u32,
    pub(crate) residual: Residual,
    /// The geometry of the indexer of `Qsa` visits, as a spec value. `None` for a family reading
    /// it from its checkpoint or with no Qsa visits.
    pub(crate) indexer: Option<IndexerGeometry>,
    pub(crate) input: InputRows,
    pub(crate) visits: Vec<Visit>,
    pub(crate) head: Head,
    pub(crate) mtp: Option<MtpHead>,
    /// Token rows one step takes: 1 to decode, more to check a drafted window.
    pub(crate) window_rows: u32,
}

impl Recipe {
    /// The recipe of a family that visits each of its layers once, in order.
    pub(crate) fn from_spec(spec: &FamilySpec) -> Result<Self, EngError> {
        if spec.layers_attention.len() != spec.layers as usize {
            return Err(refuse(format!(
                "{} lists {} attention kinds for {} layers",
                spec.name,
                spec.layers_attention.len(),
                spec.layers
            )));
        }
        let ffn = match spec.feed_forward {
            Some(dense) => Ffn::Dense {
                intermediate: dense.intermediate,
                act: spec.act,
            },
            None => Ffn::Moe {
                experts: spec.experts,
                top_k: spec.top_k,
                inter: spec.moe_inter,
                shared_inter: spec.shared_inter,
                router: spec.router,
                act: spec.act,
            },
        };
        let visits = spec
            .layers_attention
            .iter()
            .enumerate()
            .map(|(layer, &mixer)| Visit {
                stored: layer as u32,
                mixer,
                // A leading layer has a dense block of its own; the rest share the family's.
                ffn: if layer < spec.leading_dense as usize {
                    Ffn::Dense {
                        intermediate: spec.leading_dense_inter,
                        act: spec.act,
                    }
                } else {
                    ffn
                },
            })
            .collect();
        let recipe = Self {
            hidden: spec.hidden,
            vocab: spec.vocab,
            residual: spec.hyper.map_or(Residual::Plain, Residual::Hyper),
            indexer: spec.indexer,
            input: InputRows::None,
            visits,
            head: Head {
                tied: false,
                softcap: None,
            },
            mtp: spec.mtp.then_some(MtpHead { layers: 1 }),
            window_rows: 1,
        };
        recipe.validate()?;
        Ok(recipe)
    }

    /// The same model visiting its stored layers in `order` (a loop lists a layer twice).
    /// Each visit keeps the mixer and feed-forward of the stored layer it names.
    pub(crate) fn visiting(self, order: &[u32]) -> Result<Self, EngError> {
        let stored = self.stored_layers();
        let mut by_layer: Vec<Option<Visit>> = vec![None; stored];
        for visit in &self.visits {
            by_layer[visit.stored as usize].get_or_insert(*visit);
        }
        let visits = order
            .iter()
            .map(|&layer| {
                by_layer
                    .get(layer as usize)
                    .copied()
                    .flatten()
                    .ok_or_else(|| {
                        refuse(format!("a visit names stored layer {layer} of {stored}"))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let recipe = Self { visits, ..self };
        recipe.validate()?;
        Ok(recipe)
    }

    /// The same model with n-gram rows folded in after `layer`.
    pub(crate) fn with_ngram_rows(self, layer: u32) -> Result<Self, EngError> {
        let recipe = Self {
            input: InputRows::Ngram { layer },
            ..self
        };
        recipe.validate()?;
        Ok(recipe)
    }

    /// The same model with a step that takes `rows` token rows.
    pub(crate) fn with_window(self, rows: u32) -> Result<Self, EngError> {
        let recipe = Self {
            window_rows: rows,
            ..self
        };
        recipe.validate()?;
        Ok(recipe)
    }

    /// Stored layers the visits read: one more than the largest index.
    pub(crate) fn stored_layers(&self) -> usize {
        self.visits
            .iter()
            .map(|visit| visit.stored as usize + 1)
            .max()
            .unwrap_or(0)
    }

    /// Visits whose mixer keeps state of its own, in visit order: what a resident step allocates
    /// a K/V cache or a DeltaNet state for. A looped layer counts once per visit.
    pub(crate) fn stateful_visits(&self) -> impl Iterator<Item = (usize, AttentionKind)> + '_ {
        self.visits
            .iter()
            .enumerate()
            .map(|(index, visit)| (index, visit.mixer))
    }

    /// Visits of each kind of mixer, for the sizing of per-kind state.
    pub(crate) fn count(&self, kind: AttentionKind) -> usize {
        self.visits
            .iter()
            .filter(|visit| visit.mixer == kind)
            .count()
    }

    /// The checks every step relies on, so a step does not repeat them.
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.window_rows == 0 {
            return Err(refuse("a step takes at least one token row".into()));
        }
        if self.visits.is_empty() || self.hidden == 0 || self.vocab == 0 {
            return Err(refuse(
                "a recipe needs visits, a width and a vocabulary".into(),
            ));
        }
        let stored = self.stored_layers();
        for (index, visit) in self.visits.iter().enumerate() {
            if let Ffn::Moe {
                experts,
                top_k,
                inter,
                ..
            } = visit.ffn
                && (top_k == 0 || top_k > experts || inter == 0)
            {
                return Err(refuse(format!(
                    "visit {index}: {top_k} picks of {experts} experts of width {inter}"
                )));
            }
            if let Ffn::Dense {
                intermediate: 0, ..
            } = visit.ffn
            {
                return Err(refuse(format!(
                    "visit {index}: a dense feed-forward of width 0"
                )));
            }
        }
        // A stored layer is one block of weights: every visit that names it must agree on its
        // mixer and feed-forward, or the weights could not serve both.
        for layer in 0..stored as u32 {
            let mut named = self.visits.iter().filter(|visit| visit.stored == layer);
            if let Some(first) = named.next()
                && let Some(other) = named.find(|visit| **visit != *first)
            {
                return Err(refuse(format!(
                    "stored layer {layer} is visited as {first:?} and as {other:?}"
                )));
            }
        }
        if let InputRows::Ngram { layer } = self.input
            && layer as usize >= self.visits.len()
        {
            return Err(refuse(format!(
                "n-gram rows enter after visit {layer} of {}",
                self.visits.len()
            )));
        }
        if let Residual::Hyper(hyper) = self.residual
            && hyper.branches < 2
        {
            return Err(refuse(format!(
                "a hyper-connected stream needs 2 or more branches, got {}",
                hyper.branches
            )));
        }
        if let Some(indexer) = &self.indexer {
            indexer.validate()?;
        }
        Ok(())
    }
}

/// The tensors of one stored layer a recipe can ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Role {
    AttnNorm,
    QProj,
    KProj,
    VProj,
    OProj,
    QNorm,
    KNorm,
    /// The gated DeltaNet projections, convolution and recurrence parameters (the decay, the
    /// write and mix rates, the time-step bias and the output norm).
    DeltaQkv,
    DeltaGate,
    DeltaOut,
    DeltaConv,
    DeltaDecay,
    DeltaAlpha,
    DeltaBeta,
    DeltaDtBias,
    DeltaNorm,
    /// The QSA indexer projection.
    IndexProj,
    FfnNorm,
    Router,
    SharedRouterGate,
    ExpertGate,
    ExpertUp,
    ExpertDown,
    SharedGate,
    SharedUp,
    SharedDown,
    DenseGate,
    DenseUp,
    DenseDown,
    /// The QSA indexer's key projection (the query projection is `IndexProj`).
    IndexKey,
    /// The norms of the indexer's queries and keys.
    IndexQNorm,
    IndexKNorm,
    /// One tensor of a hyper-connection site of the layer.
    Hyper(Site, SiteTensor),
    /// The tensors of the per-layer embedding step of the layer that carries it.
    PleKey,
    PleValue,
    PleNormKey,
    PleNormQuery,
    PleNormConv,
    PleConv,
}

/// Where a hyper-connection site sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Site {
    /// Before the token mixer of a layer.
    Mixer,
    /// Before the feed-forward of a layer.
    Ffn,
    /// The final site that feeds the head (it has no inject projection).
    Head,
}

/// The tensors of one hyper-connection site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SiteTensor {
    Norm,
    Down,
    Up,
    Inject,
}

impl SiteTensor {
    /// Whether a Q8_0 tensor of this part stays as stored on the device. A mixing matrix stays
    /// as stored because the hyper-connection kernels decode it value by value, avoiding extra
    /// rounding. The GGUF loader stages such a matrix as stored and charges its stored bytes. A
    /// vector is F16.
    pub(crate) fn q80_stays_stored(self) -> bool {
        matches!(self, Self::Down | Self::Up)
    }
}

/// The tensors outside the layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Global {
    Embedding,
    FinalNorm,
    Head,
    /// A tensor of the hyper-connection site that feeds the head.
    HeadSite(SiteTensor),
    NgramTable,
}

/// Which tensor of a checkpoint holds a role: the one place a naming convention lives.
pub(crate) trait WeightMap {
    /// The tensor of `role` in stored layer `layer`, or `None` for a checkpoint without one.
    fn layer(&self, layer: u32, role: Role) -> Option<String>;
    fn global(&self, role: Global) -> Option<String>;
    /// The stored type of the tensor of `role` in `layer`, which selects its kernel. The expert
    /// stacks of different layers may differ.
    fn storage(&self, layer: u32, role: Role) -> Option<GgufType>;
}

/// The site of each half in a plain model: the norm of the layer.
const NORMS: [Role; 2] = [Role::AttnNorm, Role::FfnNorm];
const SITES: [Site; 2] = [Site::Mixer, Site::Ffn];
const SITE_TENSORS: [SiteTensor; 4] = [
    SiteTensor::Norm,
    SiteTensor::Down,
    SiteTensor::Up,
    SiteTensor::Inject,
];
/// The tensors of an attention layer over its queries, keys and values.
const ATTENTION: [Role; 6] = [
    Role::QProj,
    Role::KProj,
    Role::VProj,
    Role::OProj,
    Role::QNorm,
    Role::KNorm,
];
const INDEXER: [Role; 4] = [
    Role::IndexProj,
    Role::IndexKey,
    Role::IndexQNorm,
    Role::IndexKNorm,
];
const DELTA: [Role; 9] = [
    Role::DeltaQkv,
    Role::DeltaGate,
    Role::DeltaOut,
    Role::DeltaConv,
    Role::DeltaDecay,
    Role::DeltaAlpha,
    Role::DeltaBeta,
    Role::DeltaDtBias,
    Role::DeltaNorm,
];
const ROUTED: [Role; 4] = [
    Role::Router,
    Role::ExpertGate,
    Role::ExpertUp,
    Role::ExpertDown,
];
const SHARED: [Role; 4] = [
    Role::SharedRouterGate,
    Role::SharedGate,
    Role::SharedUp,
    Role::SharedDown,
];
const DENSE: [Role; 3] = [Role::DenseGate, Role::DenseUp, Role::DenseDown];
const PLE: [Role; 6] = [
    Role::PleKey,
    Role::PleValue,
    Role::PleNormKey,
    Role::PleNormQuery,
    Role::PleNormConv,
    Role::PleConv,
];

impl Visit {
    /// The tensors of its stored layer that it reads under `residual`: the site of each half, its
    /// mixer, and its feed-forward. A hyper-connected model holds the norm of a half in its site. A
    /// plain model holds that norm as a tensor of the layer.
    pub(crate) fn roles(&self, residual: Residual) -> Vec<Role> {
        let mut roles = match residual {
            Residual::Hyper(_) => SITES
                .iter()
                .flat_map(|site| SITE_TENSORS.map(|part| Role::Hyper(*site, part)))
                .collect(),
            Residual::Plain => NORMS.to_vec(),
        };
        roles.extend(
            match self.mixer {
                AttentionKind::Full | AttentionKind::Sliding | AttentionKind::Qsa => &ATTENTION[..],
                AttentionKind::DeltaNet => &DELTA[..],
            }
            .iter()
            .copied(),
        );
        if self.mixer == AttentionKind::Qsa {
            roles.extend(INDEXER);
        }
        match self.ffn {
            Ffn::None => {}
            Ffn::Dense { .. } => roles.extend(DENSE),
            Ffn::Moe { shared_inter, .. } => {
                roles.extend(ROUTED);
                if shared_inter != 0 {
                    roles.extend(SHARED);
                }
            }
        }
        roles
    }
}

impl Recipe {
    /// The model reads these tensors outside the layers: the embedding, the n-gram table, and the
    /// final norm (or the site that feeds the head). It also reads the head, except where the head
    /// is the embedding.
    pub(crate) fn globals(&self) -> Vec<Global> {
        let mut globals = vec![Global::Embedding];
        if !self.head.tied {
            globals.push(Global::Head);
        }
        match self.residual {
            Residual::Hyper(_) => globals.extend([
                Global::HeadSite(SiteTensor::Norm),
                Global::HeadSite(SiteTensor::Down),
                Global::HeadSite(SiteTensor::Up),
            ]),
            Residual::Plain => globals.push(Global::FinalNorm),
        }
        if let InputRows::Ngram { .. } = self.input {
            globals.push(Global::NgramTable);
        }
        globals
    }

    /// The n-gram input rows of the model, named through `map`, holding what a step stages to fold
    /// them in. `None` for a model without them.
    pub(crate) fn input_rows(&self, map: &dyn WeightMap) -> Result<Option<NgramInput>, EngError> {
        let InputRows::Ngram { layer } = self.input else {
            return Ok(None);
        };
        let name = |role: Role| {
            map.layer(layer, role)
                .ok_or_else(|| refuse(format!("stored layer {layer} has no {role:?}")))
        };
        Ok(Some(NgramInput {
            layer,
            key: name(Role::PleKey)?,
            value: name(Role::PleValue)?,
            norm_key: name(Role::PleNormKey)?,
            norm_query: name(Role::PleNormQuery)?,
            norm_conv: name(Role::PleNormConv)?,
            conv: name(Role::PleConv)?,
            table: map
                .global(Global::NgramTable)
                .ok_or_else(|| refuse("the checkpoint has no NgramTable".to_owned()))?,
        }))
    }

    /// `Ok` for a `map` that names every tensor the model reads, so no step meets a missing tensor
    /// partway through a layer. The error names the first role the map lacks. The visits of an MTP
    /// head are not checked: no map names their tensors yet.
    pub(crate) fn check_map(&self, map: &dyn WeightMap) -> Result<(), EngError> {
        let mut wanted: Vec<(u32, Role)> = self
            .visits
            .iter()
            .flat_map(|visit| {
                visit
                    .roles(self.residual)
                    .into_iter()
                    .map(move |role| (visit.stored, role))
            })
            .collect();
        if let InputRows::Ngram { layer } = self.input {
            wanted.extend(PLE.map(|role| (layer, role)));
        }
        for (layer, role) in wanted {
            if map.layer(layer, role).is_none() {
                return Err(refuse(format!("stored layer {layer} has no {role:?}")));
            }
        }
        for global in self.globals() {
            if map.global(global).is_none() {
                return Err(refuse(format!("the checkpoint has no {global:?}")));
            }
        }
        Ok(())
    }
}

/// Shared step layers and optional n-gram input rows resolved from a [`Recipe`].
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[allow(
    dead_code,
    reason = "consumed by LoopStep and MetalStepRunner Qwen4 openers in later slices"
)]
pub(crate) struct StepPlan {
    pub(crate) layers: Vec<Layer>,
    pub(crate) input_rows: Option<NgramInput>,
}

/// The builds that compile the step's recipe.
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
impl Recipe {
    /// Returns the step's layers, one per visit, each tensor named through `map`.
    /// Refuses by stored layer and role the first tensor the map lacks.
    /// Refuses `Sliding` visits, `Qsa` visits without an indexer, n-gram input rows,
    /// visits without a feed-forward, and routers that do not renormalize or lack a shared expert.
    /// Callers that support n-gram input rows use [`Self::step_plan`].
    #[allow(
        dead_code,
        reason = "a model opens from a recipe in a later slice; its tests call it until then"
    )]
    pub(crate) fn layers(&self, map: &dyn WeightMap) -> Result<Vec<Layer>, EngError> {
        if let InputRows::Ngram { layer } = self.input {
            return Err(refuse(format!(
                "n-gram rows after stored layer {layer}: the step has no input rows yet"
            )));
        }
        self.build_layers(map)
    }

    /// Returns the step's layers and optional n-gram input rows named through `map`.
    /// Refuses by stored layer and role any missing layer or n-gram tensor.
    #[allow(
        dead_code,
        reason = "consumed by LoopStep and MetalStepRunner Qwen4 openers in later slices"
    )]
    pub(crate) fn step_plan(&self, map: &dyn WeightMap) -> Result<StepPlan, EngError> {
        let input_rows = self.input_rows(map)?;
        let layers = self.build_layers(map)?;
        Ok(StepPlan { layers, input_rows })
    }

    fn build_layers(&self, map: &dyn WeightMap) -> Result<Vec<Layer>, EngError> {
        // The rotary scoring names a block's tensors from its stem, so the map's names must be
        // that block's.
        fn rotary(map: &dyn WeightMap, stored: u32) -> Result<Scoring, EngError> {
            let name = |role: Role| {
                map.layer(stored, role)
                    .ok_or_else(|| refuse(format!("stored layer {stored} has no {role:?}")))
            };
            let stem = name(Role::QProj)?
                .strip_suffix(".attn_q.weight")
                .ok_or_else(|| {
                    refuse(format!(
                        "stored layer {stored} names its queries outside a block"
                    ))
                })?
                .to_owned();
            let scoring = Scoring::Rotary {
                stem,
                gate: None,
                norms: true,
                sinks: None,
            };
            let named = ATTENTION
                .iter()
                .map(|role| name(*role))
                .collect::<Result<Vec<_>, _>>()?;
            if scoring.tensors() != named {
                return Err(refuse(format!(
                    "stored layer {stored} names its attention outside the step's block convention"
                )));
            }
            Ok(scoring)
        }
        let (mut delta, mut attend) = (0, 0);
        self.visits
            .iter()
            .map(|visit| {
                let stored = visit.stored;
                let name = |role: Role| {
                    map.layer(stored, role)
                        .ok_or_else(|| refuse(format!("stored layer {stored} has no {role:?}")))
                };
                let (norms, site) = match self.residual {
                    Residual::Hyper(_) => {
                        let half = |site: Site| -> Result<[String; 4], EngError> {
                            Ok([
                                name(Role::Hyper(site, SiteTensor::Norm))?,
                                name(Role::Hyper(site, SiteTensor::Down))?,
                                name(Role::Hyper(site, SiteTensor::Up))?,
                                name(Role::Hyper(site, SiteTensor::Inject))?,
                            ])
                        };
                        (
                            [None, None],
                            StepSite::Gated {
                                halves: [half(Site::Mixer)?, half(Site::Ffn)?],
                            },
                        )
                    }
                    Residual::Plain => (
                        [Some(name(Role::AttnNorm)?), Some(name(Role::FfnNorm)?)],
                        StepSite::Plain,
                    ),
                };
                let mixer = match visit.mixer {
                    AttentionKind::DeltaNet => {
                        let (qkv, gate) = (name(Role::DeltaQkv)?, name(Role::DeltaGate)?);
                        let (beta, alpha) = (name(Role::DeltaBeta)?, name(Role::DeltaAlpha)?);
                        let inputs = if qkv == gate && beta == alpha {
                            vec![qkv, beta]
                        } else {
                            vec![qkv, gate, beta, alpha]
                        };
                        let slot = delta;
                        delta += 1;
                        Mixer::Delta {
                            names: Box::new(DeltaNames {
                                rule: RuleNames::Heads { inputs },
                                out: name(Role::DeltaOut)?,
                                conv: name(Role::DeltaConv)?,
                                a: name(Role::DeltaDecay)?,
                                dt_bias: name(Role::DeltaDtBias)?,
                                norm: name(Role::DeltaNorm)?,
                            }),
                            slot,
                        }
                    }
                    AttentionKind::Full => {
                        let scoring = rotary(map, stored)?;
                        let slot = attend;
                        attend += 1;
                        Mixer::Attend { scoring, slot }
                    }
                    AttentionKind::Qsa => {
                        // The sparse visit is the rotary scoring over the positions its
                        // indexer selects.
                        let geometry = self.indexer.ok_or_else(|| {
                            refuse(format!(
                                "stored layer {stored} mixes by Qsa but the recipe declares no indexer"
                            ))
                        })?;
                        let attention = rotary(map, stored)?;
                        let indexer = Indexer {
                            names: IndexerNames {
                                query: name(Role::IndexProj)?,
                                key: name(Role::IndexKey)?,
                                q_norm: name(Role::IndexQNorm)?,
                                k_norm: name(Role::IndexKNorm)?,
                            },
                            geometry,
                        };
                        let scoring = Scoring::Sparse {
                            attend: Box::new(attention),
                            indexer: Box::new(indexer),
                        };
                        let named = ATTENTION
                            .iter()
                            .chain(INDEXER.iter())
                            .map(|role| name(*role))
                            .collect::<Result<Vec<_>, _>>()?;
                        if scoring.tensors() != named {
                            return Err(refuse(format!(
                                "stored layer {stored} names its attention outside the step's block convention"
                            )));
                        }
                        let slot = attend;
                        attend += 1;
                        Mixer::Attend { scoring, slot }
                    }
                    AttentionKind::Sliding => {
                        return Err(refuse(format!(
                            "stored layer {stored} mixes by Sliding, which the step does not place from a recipe yet"
                        )));
                    }
                };
                let forward = match visit.ffn {
                    Ffn::None => {
                        return Err(refuse(format!("stored layer {stored} has no feed-forward")));
                    }
                    Ffn::Dense { .. } => Forward::Dense([
                        name(Role::DenseGate)?,
                        name(Role::DenseUp)?,
                        name(Role::DenseDown)?,
                    ]),
                    Ffn::Moe {
                        shared_inter: 0, ..
                    } => {
                        return Err(refuse(format!(
                            "stored layer {stored} routes without a shared expert, which the step does not place from a recipe yet"
                        )));
                    }
                    Ffn::Moe {
                        router: Router::SoftmaxTopK { renorm: true },
                        ..
                    } => Forward::Routed(moe::Names {
                        router: name(Role::Router)?,
                        rule: moe::Router::Softmax {
                            shared_gate: name(Role::SharedRouterGate)?,
                        },
                        stacks: [
                            name(Role::ExpertGate)?,
                            name(Role::ExpertUp)?,
                            name(Role::ExpertDown)?,
                        ],
                        shared: [
                            name(Role::SharedGate)?,
                            name(Role::SharedUp)?,
                            name(Role::SharedDown)?,
                        ],
                    }),
                    Ffn::Moe { router, .. } => {
                        return Err(refuse(format!(
                            "stored layer {stored} routes by {router:?}, which the step does not place from a recipe yet"
                        )));
                    }
                };
                Ok(Layer {
                    norms,
                    site,
                    mixer,
                    forward,
                })
            })
            .collect()
    }
}

fn refuse(detail: String) -> EngError {
    EngError::Checkpoint(format!("recipe: {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::spec::{QWEN3_6_35B_A3B, QWEN3_8_FLASH_NEXT, QWEN4_35B_A3B};

    #[test]
    fn a_family_spec_gives_one_visit_per_layer_with_its_mixer_and_experts() {
        let recipe = Recipe::from_spec(&QWEN3_6_35B_A3B).unwrap();
        assert_eq!(recipe.visits.len(), 40);
        assert_eq!(recipe.stored_layers(), 40);
        assert_eq!(recipe.count(AttentionKind::Full), 10);
        assert_eq!(recipe.count(AttentionKind::DeltaNet), 30);
        assert_eq!(recipe.residual, Residual::Plain);
        assert!(matches!(
            recipe.visits[0].ffn,
            Ffn::Moe {
                experts: 256,
                top_k: 8,
                shared_inter: 512,
                ..
            }
        ));
    }

    #[test]
    fn leading_dense_layers_get_a_dense_block_of_their_own() {
        let recipe = Recipe::from_spec(&crate::family::spec::MINICPM5_15B_A2_5B).unwrap();
        assert_eq!(recipe.visits.len(), 28);
        assert_eq!(recipe.count(AttentionKind::Full), 28);
        assert_eq!(
            recipe.visits[0].ffn,
            Ffn::Dense {
                intermediate: 8192,
                act: Act::Silu,
            }
        );
        let routed = Ffn::Moe {
            experts: 160,
            top_k: 16,
            inter: 512,
            shared_inter: 512,
            router: crate::family::spec::Router::SigmoidTopK {
                bias: true,
                scale: 3.66,
            },
            act: Act::Silu,
        };
        assert!(recipe.visits[1..].iter().all(|visit| visit.ffn == routed));
        let looped = recipe
            .visiting(&(0..28).chain(0..28).collect::<Vec<_>>())
            .unwrap();
        assert!(matches!(
            looped.visits[28].ffn,
            Ffn::Dense {
                intermediate: 8192,
                ..
            }
        ));
    }

    #[test]
    fn flash_next_is_hyper_connected_with_qsa_layers_and_an_mtp_head() {
        let recipe = Recipe::from_spec(&QWEN3_8_FLASH_NEXT)
            .unwrap()
            .with_ngram_rows(1)
            .unwrap();
        assert_eq!(recipe.visits.len(), 48);
        assert!(matches!(recipe.residual, Residual::Hyper(h) if h.branches == 4));
        assert!(recipe.count(AttentionKind::Qsa) > 0);
        assert_eq!(recipe.mtp, Some(MtpHead { layers: 1 }));
        assert_eq!(recipe.input, InputRows::Ngram { layer: 1 });
    }

    #[test]
    fn a_looped_model_visits_each_stored_layer_twice_with_state_per_visit() {
        let recipe = Recipe::from_spec(&QWEN3_6_35B_A3B).unwrap();
        let order: Vec<u32> = (0..40).chain(0..40).collect();
        let looped = recipe.visiting(&order).unwrap();
        assert_eq!(looped.visits.len(), 80);
        assert_eq!(looped.stored_layers(), 40);
        assert_eq!(looped.stateful_visits().count(), 80);
        assert_eq!(looped.count(AttentionKind::Full), 20);
    }

    #[test]
    fn a_visit_of_a_layer_that_is_not_stored_is_refused_by_name() {
        let recipe = Recipe::from_spec(&QWEN3_6_35B_A3B).unwrap();
        let error = format!("{:?}", recipe.visiting(&[0, 40]).unwrap_err());
        assert!(error.contains("stored layer 40 of 40"), "{error}");
    }

    #[test]
    fn two_visits_of_one_stored_layer_must_agree_on_what_the_layer_is() {
        let mut recipe = Recipe::from_spec(&QWEN3_6_35B_A3B).unwrap();
        recipe.visits.push(Visit {
            mixer: AttentionKind::Full,
            ..recipe.visits[0]
        });
        let error = format!("{:?}", recipe.validate().unwrap_err());
        assert!(error.contains("stored layer 0 is visited as"), "{error}");
    }

    #[test]
    fn picks_above_the_expert_count_and_a_single_branch_are_refused() {
        let mut recipe = Recipe::from_spec(&QWEN3_6_35B_A3B).unwrap();
        recipe.visits[3].ffn = Ffn::Moe {
            experts: 4,
            top_k: 8,
            inter: 512,
            shared_inter: 0,
            router: Router::SoftmaxTopK { renorm: true },
            act: Act::Silu,
        };
        assert!(recipe.validate().is_err());
        let mut hyper = Recipe::from_spec(&QWEN3_8_FLASH_NEXT).unwrap();
        hyper.residual = Residual::Hyper(HyperConnection {
            branches: 1,
            rank: 8,
        });
        assert!(hyper.validate().is_err());
    }

    #[test]
    fn a_weight_map_names_the_tensor_of_a_role() {
        struct Hf;
        impl WeightMap for Hf {
            fn layer(&self, layer: u32, role: Role) -> Option<String> {
                match role {
                    Role::QProj => Some(format!("model.layers.{layer}.self_attn.q_proj.weight")),
                    _ => None,
                }
            }
            fn global(&self, role: Global) -> Option<String> {
                (role == Global::Embedding).then(|| "model.embed_tokens.weight".to_string())
            }
            fn storage(&self, layer: u32, role: Role) -> Option<GgufType> {
                // Early layers hold their experts at one precision, late layers at another.
                (role == Role::ExpertDown).then_some(if layer < 20 {
                    GgufType::Nvfp4
                } else {
                    GgufType::Q80
                })
            }
        }
        let map: &dyn WeightMap = &Hf;
        assert_eq!(
            map.layer(3, Role::QProj).as_deref(),
            Some("model.layers.3.self_attn.q_proj.weight")
        );
        assert_eq!(map.layer(3, Role::KProj), None);
        assert!(map.global(Global::Embedding).is_some());
        assert_eq!(map.storage(3, Role::ExpertDown), Some(GgufType::Nvfp4));
        assert_eq!(map.storage(30, Role::ExpertDown), Some(GgufType::Q80));
    }

    #[test]
    fn a_window_takes_one_or_more_rows_and_never_zero() {
        let recipe = Recipe::from_spec(&QWEN3_6_35B_A3B).unwrap();
        assert_eq!(recipe.window_rows, 1);
        assert_eq!(recipe.clone().with_window(4).unwrap().window_rows, 4);
        assert!(recipe.with_window(0).is_err());
    }

    #[test]
    fn a_visit_names_its_sites_its_mixer_and_its_feed_forward() {
        let recipe = Recipe::from_spec(&QWEN4_35B_A3B)
            .unwrap()
            .with_ngram_rows(1)
            .unwrap();
        let of = |kind: AttentionKind| {
            recipe
                .visits
                .iter()
                .find(|visit| visit.mixer == kind)
                .unwrap()
                .roles(recipe.residual)
        };
        // Two hyper-connection sites of four tensors, the mixer, then the router, the experts
        // and the shared expert: four tensors each.
        let delta = of(AttentionKind::DeltaNet);
        let sparse = of(AttentionKind::Qsa);
        assert_eq!(delta.len(), 2 * 4 + 9 + 2 * 4);
        assert_eq!(sparse.len(), 2 * 4 + 6 + 4 + 2 * 4);
        assert!(
            delta[..8]
                .iter()
                .all(|role| matches!(role, Role::Hyper(_, _)))
        );
        assert!(delta[8..].contains(&Role::DeltaDecay));
        assert!(!delta.contains(&Role::QProj));
        assert!(sparse[8..].contains(&Role::IndexKey));
        assert!(!sparse.contains(&Role::DeltaQkv));
        assert_eq!(
            recipe.globals(),
            [
                Global::Embedding,
                Global::Head,
                Global::HeadSite(SiteTensor::Norm),
                Global::HeadSite(SiteTensor::Down),
                Global::HeadSite(SiteTensor::Up),
                Global::NgramTable,
            ]
        );
        // A plain model holds the norm of each half on its layer and its final norm after them.
        let plain = Recipe::from_spec(&QWEN3_6_35B_A3B).unwrap();
        let full = plain
            .visits
            .iter()
            .find(|visit| visit.mixer == AttentionKind::Full)
            .unwrap();
        assert_eq!(
            full.roles(Residual::Plain),
            [
                Role::AttnNorm,
                Role::FfnNorm,
                Role::QProj,
                Role::KProj,
                Role::VProj,
                Role::OProj,
                Role::QNorm,
                Role::KNorm,
                Role::Router,
                Role::ExpertGate,
                Role::ExpertUp,
                Role::ExpertDown,
                Role::SharedRouterGate,
                Role::SharedGate,
                Role::SharedUp,
                Role::SharedDown,
            ]
        );
        assert_eq!(
            plain.globals(),
            [Global::Embedding, Global::Head, Global::FinalNorm]
        );
    }

    #[test]
    fn a_map_that_lacks_a_tensor_is_refused_by_layer_and_role() {
        struct Empty;
        impl WeightMap for Empty {
            fn layer(&self, _: u32, _: Role) -> Option<String> {
                None
            }
            fn global(&self, _: Global) -> Option<String> {
                None
            }
            fn storage(&self, _: u32, _: Role) -> Option<GgufType> {
                None
            }
        }
        struct Layers;
        impl WeightMap for Layers {
            fn layer(&self, _: u32, _: Role) -> Option<String> {
                Some(String::from("blk"))
            }
            fn global(&self, _: Global) -> Option<String> {
                None
            }
            fn storage(&self, _: u32, _: Role) -> Option<GgufType> {
                Some(GgufType::Q80)
            }
        }
        let recipe = Recipe::from_spec(&QWEN4_35B_A3B)
            .unwrap()
            .with_ngram_rows(1)
            .unwrap();
        let error = format!("{:?}", recipe.check_map(&Empty).unwrap_err());
        assert!(
            error.contains("stored layer 0 has no Hyper(Mixer, Norm)"),
            "{error}"
        );
        let error = format!("{:?}", recipe.check_map(&Layers).unwrap_err());
        assert!(error.contains("the checkpoint has no Embedding"), "{error}");
    }

    #[cfg(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    mod step_layers {
        use super::*;
        use std::collections::BTreeSet;

        /// A map of names by layer and role.
        struct Named(Vec<(u32, Role, String)>);

        impl WeightMap for Named {
            fn layer(&self, layer: u32, role: Role) -> Option<String> {
                self.0
                    .iter()
                    .find(|(l, r, _)| *l == layer && *r == role)
                    .map(|(_, _, name)| name.clone())
            }
            fn global(&self, _: Global) -> Option<String> {
                None
            }
            fn storage(&self, _: u32, _: Role) -> Option<GgufType> {
                None
            }
        }

        /// The hyper-connection site names of a stored layer: the published file's fused
        /// layout names down and inject one matrix, the apart layout two.
        fn qwen4_site(stored: u32, apart: bool) -> Vec<(u32, Role, String)> {
            let (down, inject) = if apart {
                ("down", "inject")
            } else {
                ("down_inject", "down_inject")
            };
            let mut names = Vec::new();
            for (site, half) in [(Site::Mixer, "attn"), (Site::Ffn, "ffn")] {
                for (part, tensor) in [
                    (SiteTensor::Norm, format!("hc_{half}_norm")),
                    (SiteTensor::Down, format!("hc_{half}_{down}")),
                    (SiteTensor::Up, format!("hc_{half}_up")),
                    (SiteTensor::Inject, format!("hc_{half}_{inject}")),
                ] {
                    names.push((
                        stored,
                        Role::Hyper(site, part),
                        format!("blk.{stored}.{tensor}.weight"),
                    ));
                }
            }
            names
        }

        /// The DeltaNet tensors of a stored layer: the delta inputs fused with their gates, or
        /// apart.
        fn qwen4_delta(stored: u32, apart: bool) -> Vec<(u32, Role, String)> {
            let (qkv, gate, beta, alpha) = if apart {
                ("attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha")
            } else {
                (
                    "attn_qkv_gate",
                    "attn_qkv_gate",
                    "ssm_beta_alpha",
                    "ssm_beta_alpha",
                )
            };
            let mut names: Vec<_> = [
                (Role::DeltaQkv, qkv),
                (Role::DeltaGate, gate),
                (Role::DeltaBeta, beta),
                (Role::DeltaAlpha, alpha),
                (Role::DeltaOut, "ssm_out"),
                (Role::DeltaConv, "ssm_conv1d"),
            ]
            .map(|(role, tensor)| (stored, role, format!("blk.{stored}.{tensor}.weight")))
            .into();
            names.push((stored, Role::DeltaDecay, format!("blk.{stored}.ssm_a")));
            names.extend(
                [
                    (Role::DeltaDtBias, "ssm_dt.bias"),
                    (Role::DeltaNorm, "ssm_norm.weight"),
                ]
                .map(|(role, tensor)| (stored, role, format!("blk.{stored}.{tensor}"))),
            );
            names
        }

        /// The router, its side, the expert stacks and the shared expert of a stored layer.
        fn qwen4_moe(stored: u32) -> Vec<(u32, Role, String)> {
            [
                (Role::Router, "ffn_gate_inp"),
                (Role::SharedRouterGate, "ffn_gate_inp_shexp"),
                (Role::ExpertGate, "ffn_gate_exps"),
                (Role::ExpertUp, "ffn_up_exps"),
                (Role::ExpertDown, "ffn_down_exps"),
                (Role::SharedGate, "ffn_gate_shexp"),
                (Role::SharedUp, "ffn_up_shexp"),
                (Role::SharedDown, "ffn_down_shexp"),
            ]
            .map(|(role, tensor)| (stored, role, format!("blk.{stored}.{tensor}.weight")))
            .into()
        }

        /// The map of one stored DeltaNet layer of Qwen4 in either layout, as the published
        /// file stores it.
        fn qwen4_layer(apart: bool, stored: u32) -> Named {
            let mut names = qwen4_site(stored, apart);
            names.extend(qwen4_delta(stored, apart));
            names.extend(qwen4_moe(stored));
            Named(names)
        }

        fn qwen4(apart: bool) -> Named {
            qwen4_layer(apart, 0)
        }

        /// The Qwen4 shape with one DeltaNet visit of stored layer 0.
        fn one_delta_visit() -> Recipe {
            let mut recipe = Recipe::from_spec(&QWEN4_35B_A3B).unwrap();
            recipe.visits = vec![Visit {
                stored: 0,
                mixer: AttentionKind::DeltaNet,
                ffn: recipe.visits[0].ffn,
            }];
            recipe
        }

        #[test]
        fn a_qwen4_visit_builds_from_the_map_in_either_layout() {
            for apart in [false, true] {
                let layers = one_delta_visit().layers(&qwen4(apart)).unwrap();
                assert_eq!(layers.len(), 1);
                let layer = &layers[0];
                assert_eq!(layer.norms, [None, None]);
                let StepSite::Gated { halves } = &layer.site else {
                    panic!("a hyper-connected recipe gives a gated site");
                };
                assert_eq!(halves[0][0], "blk.0.hc_attn_norm.weight");
                assert_eq!(
                    halves[1][3],
                    if apart {
                        "blk.0.hc_ffn_inject.weight"
                    } else {
                        "blk.0.hc_ffn_down_inject.weight"
                    }
                );
                let Mixer::Delta { names, slot } = &layer.mixer else {
                    panic!("a DeltaNet visit");
                };
                let RuleNames::Heads { inputs } = &names.rule else {
                    panic!("the head rule");
                };
                assert_eq!(inputs.len(), if apart { 4 } else { 2 });
                assert_eq!(*slot, 0);
                assert_eq!(names.a, "blk.0.ssm_a");
                let Forward::Routed(names) = &layer.forward else {
                    panic!("a routed feed-forward");
                };
                assert_eq!(names.rule.side(), Some("blk.0.ffn_gate_inp_shexp.weight"));
                assert_eq!(
                    names.stacks,
                    [
                        "blk.0.ffn_gate_exps.weight",
                        "blk.0.ffn_up_exps.weight",
                        "blk.0.ffn_down_exps.weight",
                    ]
                );
                // Eight site names, the delta tensors, and the router, its side, the stacks
                // and the shared expert: eight.
                let delta_tensors = if apart { 9 } else { 7 };
                assert_eq!(layer.tensors().len(), 16 + delta_tensors);
            }
        }

        #[test]
        fn what_the_step_cannot_place_is_refused_by_name() {
            let recipe = Recipe::from_spec(&QWEN4_35B_A3B).unwrap();
            // The walk names a visit's site before it reads its mixer, so the map holds
            // layers 0 to 2 in full and layer 3, the model's first full-attention layer,
            // with the site names the published file gives it.
            let four_visits = Named(
                (0u32..4)
                    .flat_map(|stored| qwen4_layer(false, stored).0)
                    .collect(),
            );
            let error = format!("{:?}", recipe.layers(&four_visits).err().unwrap());
            assert!(error.contains("stored layer 3 has no QProj"), "{error}");
            // A Qsa visit without an indexer geometry is refused where it is placed, once
            // the walk reaches it: layers 0 to 2 in full, layer 3 with every name it has.
            let mut bare = QWEN4_35B_A3B;
            bare.indexer = None;
            let mut bare = Recipe::from_spec(&bare).unwrap();
            bare.visits.truncate(4);
            let named = Named(
                (0u32..3)
                    .flat_map(|stored| qwen4_layer(false, stored).0)
                    .chain(qwen4_sparse(3).0)
                    .collect(),
            );
            let error = format!("{:?}", bare.layers(&named).err().unwrap());
            assert!(
                error.contains("stored layer 3 mixes by Qsa but the recipe declares no indexer"),
                "{error}"
            );
            let error = format!(
                "{:?}",
                recipe
                    .clone()
                    .with_ngram_rows(1)
                    .unwrap()
                    .layers(&four_visits)
                    .err()
                    .unwrap()
            );
            assert!(
                error.contains("n-gram rows after stored layer 1"),
                "{error}"
            );
            let mut missing = qwen4(false).0;
            missing.retain(|(_, role, _)| *role != Role::Hyper(Site::Mixer, SiteTensor::Up));
            let error = format!(
                "{:?}",
                one_delta_visit().layers(&Named(missing)).err().unwrap()
            );
            assert!(
                error.contains("stored layer 0 has no Hyper(Mixer, Up)"),
                "{error}"
            );
        }

        /// A stored layer that attends: its site names, its router and experts, and the
        /// attention and indexer names the published file gives it, with no DeltaNet tensor.
        fn qwen4_sparse(stored: u32) -> Named {
            let mut map = Named(qwen4_site(stored, false));
            map.0.extend(qwen4_moe(stored));
            let names = [
                (Role::QProj, "attn_q"),
                (Role::KProj, "attn_k"),
                (Role::VProj, "attn_v"),
                (Role::OProj, "attn_output"),
                (Role::QNorm, "attn_q_norm"),
                (Role::KNorm, "attn_k_norm"),
                (Role::IndexProj, "indexer.q_proj"),
                (Role::IndexKey, "indexer.k_proj"),
                (Role::IndexQNorm, "indexer.q_norm"),
                (Role::IndexKNorm, "indexer.k_norm"),
            ];
            map.0.extend(
                names
                    .into_iter()
                    .map(|(role, tensor)| (stored, role, format!("blk.{stored}.{tensor}.weight"))),
            );
            map
        }

        #[test]
        fn a_qwen4_sparse_visit_builds_over_the_indexer() {
            let mut recipe = Recipe::from_spec(&QWEN4_35B_A3B).unwrap();
            recipe.visits.truncate(4);
            let four_visits = Named(
                (0u32..3)
                    .flat_map(|stored| qwen4_layer(false, stored).0)
                    .chain(qwen4_sparse(3).0)
                    .collect(),
            );
            let layers = recipe.layers(&four_visits).unwrap();
            assert_eq!(layers.len(), 4);
            let Mixer::Attend { scoring, slot } = &layers[3].mixer else {
                panic!("a Qsa visit attends");
            };
            assert_eq!(*slot, 0);
            let Scoring::Sparse { attend, indexer } = scoring else {
                panic!("an indexer-scored scoring");
            };
            assert!(matches!(
                **attend,
                Scoring::Rotary {
                    ref stem,
                    gate: None,
                    norms: true,
                    sinks: None,
                } if stem == "blk.3"
            ));
            assert_eq!(indexer.geometry, QWEN4_35B_A3B.indexer.unwrap());
            assert_eq!(
                indexer.tensors(),
                [
                    "blk.3.indexer.q_proj.weight",
                    "blk.3.indexer.k_proj.weight",
                    "blk.3.indexer.q_norm.weight",
                    "blk.3.indexer.k_norm.weight",
                ]
            );
            // The scoring's tensors are the attention's, then the indexer's, and the layer
            // reads them in that order.
            let scoring_tensors = scoring.tensors();
            assert_eq!(scoring_tensors.len(), ATTENTION.len() + INDEXER.len());
            assert_eq!(scoring_tensors[ATTENTION.len()..], indexer.tensors());
            let tensors = layers[3].tensors();
            assert!(
                tensors
                    .windows(scoring_tensors.len())
                    .any(|window| window == scoring_tensors),
                "the layer reads the scoring's tensors in the order a load takes them"
            );
        }

        /// The published file's tensors: shards 2 and 3 of `ggml-org/Qwen4-35B-A3B-GGUF` as
        /// the S4c package read them, every name of every layer.
        fn published() -> BTreeSet<String> {
            let fixture: serde_json::Value = serde_json::from_str(include_str!(
                "../../tests/fixtures/qwen4_35b_a3b_gguf_tensors.json"
            ))
            .expect("the fixture");
            fixture["tensors"]
                .as_array()
                .expect("tensors")
                .iter()
                .map(|tensor| tensor[0].as_str().expect("a name").to_owned())
                .collect()
        }

        /// The published layer names and the published globals.
        struct Published {
            layers: Named,
            globals: [(Global, &'static str); 6],
        }

        impl WeightMap for Published {
            fn layer(&self, layer: u32, role: Role) -> Option<String> {
                self.layers.layer(layer, role)
            }
            fn global(&self, role: Global) -> Option<String> {
                self.globals
                    .iter()
                    .find(|(wanted, _)| *wanted == role)
                    .map(|(_, name)| format!("{name}.weight"))
            }
            fn storage(&self, _: u32, _: Role) -> Option<GgufType> {
                None
            }
        }

        /// Every stored layer of Qwen4 as the published file names it, the fused layout: the
        /// DeltaNet visits as `qwen4_layer` writes them, the visits that attend as `qwen4_sparse`
        /// does, the n-gram block of stored layer 1, and the file's six globals.
        fn qwen4_whole(recipe: &Recipe) -> Published {
            let mut names: Vec<_> = recipe
                .visits
                .iter()
                .flat_map(|visit| match visit.mixer {
                    AttentionKind::DeltaNet => qwen4_layer(false, visit.stored).0,
                    AttentionKind::Qsa => qwen4_sparse(visit.stored).0,
                    other => panic!("stored layer {}: {other:?}", visit.stored),
                })
                .collect();
            names.extend(
                [
                    (Role::PleKey, "ple_key"),
                    (Role::PleValue, "ple_value"),
                    (Role::PleNormKey, "ple_norm_key"),
                    (Role::PleNormQuery, "ple_norm_query"),
                    (Role::PleNormConv, "ple_norm_conv"),
                    (Role::PleConv, "ple_conv1d"),
                ]
                .map(|(role, tensor)| (1, role, format!("blk.1.{tensor}.weight"))),
            );
            Published {
                layers: Named(names),
                globals: [
                    (Global::Embedding, "token_embd"),
                    (Global::Head, "output"),
                    (Global::HeadSite(SiteTensor::Norm), "output_hc_norm"),
                    (Global::HeadSite(SiteTensor::Down), "output_hc_down"),
                    (Global::HeadSite(SiteTensor::Up), "output_hc_up"),
                    (Global::NgramTable, "per_layer_token_embd"),
                ],
            }
        }

        /// The whole Qwen4 recipe builds over the published file: forty visits, thirty that mix
        /// by DeltaNet and ten by indexer-scored full attention, every tensor the recipe names is
        /// one the file stores, and every tensor the file stores in a layer is one the recipe
        /// reads, the n-gram block of stored layer 1 apart (the step places it in a later slice;
        /// `check_map` names it). The routing is the file's: the layers whose names include an
        /// indexer are the visits that attend.
        #[test]
        fn the_whole_qwen4_recipe_builds_over_the_published_file() {
            let recipe = Recipe::from_spec(&QWEN4_35B_A3B).unwrap();
            let map = qwen4_whole(&recipe);
            let published = published();
            let named: BTreeSet<String> = map
                .layers
                .0
                .iter()
                .map(|(_, _, name)| name.clone())
                .collect();
            assert!(
                named.is_subset(&published),
                "not in the published file: {:?}",
                named.difference(&published).collect::<Vec<_>>()
            );
            recipe
                .clone()
                .with_ngram_rows(1)
                .unwrap()
                .check_map(&map)
                .expect("the published file names every role of the recipe");
            let layers = recipe.layers(&map).unwrap();
            assert_eq!(layers.len(), 40);
            let (mut delta, mut attend) = (0, 0);
            let mut read: BTreeSet<String> = BTreeSet::new();
            for (visit, layer) in recipe.visits.iter().zip(&layers) {
                read.extend(layer.tensors());
                match &layer.mixer {
                    Mixer::Delta { slot, .. } => {
                        assert_eq!(*slot, delta, "stored layer {}", visit.stored);
                        delta += 1;
                    }
                    Mixer::Attend { slot, scoring } => {
                        assert_eq!(*slot, attend, "stored layer {}", visit.stored);
                        attend += 1;
                        let Scoring::Sparse { attend, indexer } = scoring else {
                            panic!("stored layer {} attends by the indexer", visit.stored);
                        };
                        assert!(
                            matches!(
                                &**attend,
                                Scoring::Rotary {
                                    stem,
                                    gate: None,
                                    norms: true,
                                    sinks: None,
                                } if *stem == format!("blk.{}", visit.stored)
                            ),
                            "stored layer {}",
                            visit.stored
                        );
                        assert_eq!(indexer.geometry, QWEN4_35B_A3B.indexer.unwrap());
                    }
                    other @ (Mixer::Mamba { .. } | Mixer::None) => {
                        panic!(
                            "unexpected mixer at stored layer {}: {:?}",
                            visit.stored,
                            matches!(other, Mixer::Mamba { .. })
                        );
                    }
                }
            }
            assert_eq!((delta, attend), (30, 10));
            let indexered: BTreeSet<u32> = published
                .iter()
                .filter(|name| name.ends_with(".indexer.q_proj.weight"))
                .filter_map(|name| name.split('.').nth(1).and_then(|n| n.parse().ok()))
                .collect();
            let attending: BTreeSet<u32> = recipe
                .visits
                .iter()
                .filter(|visit| matches!(visit.mixer, AttentionKind::Qsa))
                .map(|visit| visit.stored)
                .collect();
            assert_eq!(indexered, attending, "the file's routing is the recipe's");
            let stored: BTreeSet<String> = published
                .iter()
                .filter(|name| name.starts_with("blk."))
                .cloned()
                .collect();
            let ngram: BTreeSet<String> = stored
                .iter()
                .filter(|name| name.starts_with("blk.1.ple_"))
                .cloned()
                .collect();
            assert_eq!(ngram.len(), 6);
            assert_eq!(
                stored.difference(&read).cloned().collect::<BTreeSet<_>>(),
                ngram,
                "every published tensor of a layer is read, the n-gram block apart"
            );
            assert!(
                read.is_subset(&stored),
                "read but not published: {:?}",
                read.difference(&stored).collect::<Vec<_>>()
            );
        }

        /// The plan the shared step builds for a model whose visits are indexer-scored takes its
        /// indexer from those visits. Ten of Qwen4's forty layers score sparsely, so the plan
        /// carries one pooled key plane per attending visit — not one per layer, and none for the
        /// thirty DeltaNet visits — and the descriptor's geometry (ratio 4, 128-wide pooled key)
        /// is what the layout charges.
        #[cfg(feature = "native-cuda")]
        #[test]
        fn the_qwen4_recipe_sets_the_step_plan_indexer_from_its_sparse_visits() {
            use crate::family::step::dormant_exec::{StepPlanSpec, step_bytes_per_position};
            use crate::family::step::layout::QsaIndexerSpec;

            let recipe = Recipe::from_spec(&QWEN4_35B_A3B).unwrap();
            let map = qwen4_whole(&recipe);
            let layers = recipe.layers(&map).unwrap();
            assert_eq!(layers.len(), 40);
            let (delta, attend) = layers
                .iter()
                .fold((0, 0), |(d, a), layer| match layer.mixer {
                    Mixer::Delta { .. } => (d + 1, a),
                    Mixer::Attend { .. } => (d, a + 1),
                    Mixer::Mamba { .. } | Mixer::None => (d, a),
                });
            assert_eq!((delta, attend), (30, 10));

            let g = QWEN4_35B_A3B.indexer.expect("the descriptor's indexer");
            let linear = QWEN4_35B_A3B.linear.expect("DeltaNet geometry");
            let conv_dim = 2 * linear.key_heads * linear.key_head_dim
                + linear.value_heads * linear.value_head_dim;
            let record =
                (linear.value_heads * linear.key_head_dim * linear.value_head_dim) as usize;
            let plan = StepPlanSpec::with_geometry(
                "qwen4",
                delta,
                (conv_dim * (linear.conv_kernel - 1)) as usize,
                record,
                attend,
                QWEN4_35B_A3B.heads_q as usize,
                QWEN4_35B_A3B.heads_kv as usize,
                QWEN4_35B_A3B.head_dim as usize,
                false,
                (64, [11, 11, 10, 0], QWEN4_35B_A3B.rope_theta, 1.0, 262_144),
            )
            .with_layers_of(&layers)
            .expect("the recipe's sparse visits set the plan's indexer");
            assert_eq!(plan.attend_slots, 10);
            assert_eq!(plan.delta_slots, 30);
            assert_eq!(
                plan.indexer,
                Some(QsaIndexerSpec::new(g.ratio, g.head_dim).unwrap()),
                "the plan's indexer is the descriptor's geometry, derived from the visits"
            );

            // Only the ten attending visits get a pooled key plane, and each carries the geometry.
            let layout = plan
                .state_layout(8, false)
                .expect("the plan's state layout");
            assert_eq!(layout.attention().len(), 10);
            for visit in layout.attention() {
                let idx = visit
                    .indexer
                    .expect("every attention visit carries the indexer");
                assert_eq!((idx.ratio, idx.idx_dim), (g.ratio, g.head_dim));
            }
            assert!(
                layout.recurrent().slots == 30,
                "the thirty DeltaNet visits keep their recurrent state"
            );

            // The admission rate charges the pooled keys of the ten visits, and only those: the
            // same plan without the derivation differs by exactly that block-rounded cost.
            let dense = StepPlanSpec::with_geometry(
                "qwen4",
                delta,
                (conv_dim * (linear.conv_kernel - 1)) as usize,
                record,
                attend,
                QWEN4_35B_A3B.heads_q as usize,
                QWEN4_35B_A3B.heads_kv as usize,
                QWEN4_35B_A3B.head_dim as usize,
                false,
                (64, [11, 11, 10, 0], QWEN4_35B_A3B.rope_theta, 1.0, 262_144),
            );
            let pooled_per_position = u64::from(g.head_dim) * 4 / u64::from(g.ratio);
            assert_eq!(
                u64::from(attend as u32) * pooled_per_position,
                step_bytes_per_position(&plan).unwrap() - step_bytes_per_position(&dense).unwrap(),
                "ten visits, one pooled block per four positions each"
            );
        }

        /// The step's admission rate and the routed-expert context budget charge one position of
        /// Qwen4 the same bytes. Two independent codes decide what a cached position costs — the
        /// step plan the shared execution allocates against, and `KvGeometry` the Flash-Next
        /// context plan and `TierPlan` divide the card and the host with — so a change to either
        /// side that the other does not follow is a divergence, not a tuning difference.
        #[cfg(feature = "native-cuda")]
        #[test]
        fn the_step_rate_and_the_context_budget_charge_one_qwen4_position_the_same() {
            use crate::family::mem::moe_context::KvGeometry;
            use crate::family::step::dormant_exec::{StepPlanSpec, step_bytes_per_position};

            let recipe = Recipe::from_spec(&QWEN4_35B_A3B).unwrap();
            let map = qwen4_whole(&recipe);
            let layers = recipe.layers(&map).unwrap();
            let g = QWEN4_35B_A3B.indexer.expect("the descriptor's indexer");
            let linear = QWEN4_35B_A3B.linear.expect("DeltaNet geometry");
            let conv_dim = 2 * linear.key_heads * linear.key_head_dim
                + linear.value_heads * linear.value_head_dim;
            let record =
                (linear.value_heads * linear.key_head_dim * linear.value_head_dim) as usize;
            let plan = StepPlanSpec::with_geometry(
                "qwen4",
                30,
                (conv_dim * (linear.conv_kernel - 1)) as usize,
                record,
                10,
                QWEN4_35B_A3B.heads_q as usize,
                QWEN4_35B_A3B.heads_kv as usize,
                QWEN4_35B_A3B.head_dim as usize,
                false,
                (64, [11, 11, 10, 0], QWEN4_35B_A3B.rope_theta, 1.0, 262_144),
            )
            .with_layers_of(&layers)
            .expect("the recipe's sparse visits set the plan's indexer");

            let geometry = KvGeometry {
                cached_layers: 10,
                heads_kv: u64::from(QWEN4_35B_A3B.heads_kv),
                head_dim: u64::from(QWEN4_35B_A3B.head_dim),
                idx_dim: u64::from(g.head_dim),
                ratio: u64::from(g.ratio),
            };
            assert_eq!(
                step_bytes_per_position(&plan).expect("the step's rate"),
                geometry
                    .position_bytes(crate::family::mem::moe_context::KvFormat::F16)
                    .expect("the context budget's rate"),
                "one Qwen4 position costs what the step allocates and what the context plan divides"
            );
        }

        /// A plan whose visits disagree — one dense attention visit among sparse ones, or two
        /// indexer geometries — is refused by name rather than given a plausible-looking plane.
        #[cfg(feature = "native-cuda")]
        #[test]
        fn a_step_plan_refuses_visits_that_disagree_about_their_indexer() {
            use crate::family::step::dormant_exec::StepPlanSpec;

            let recipe = Recipe::from_spec(&QWEN4_35B_A3B).unwrap();
            let map = qwen4_whole(&recipe);
            let mut layers = recipe.layers(&map).unwrap();
            let sparse = layers
                .iter()
                .position(|layer| matches!(layer.mixer, Mixer::Attend { .. }))
                .expect("a sparse visit");
            let Mixer::Attend { scoring, .. } = &layers[sparse].mixer else {
                unreachable!()
            };
            let Scoring::Sparse { attend, .. } = scoring else {
                unreachable!()
            };
            let Scoring::Rotary { stem, .. } = &**attend else {
                panic!("the sparse visit attends by rotary over the blocks it selects")
            };
            let dense_scoring = Scoring::Rotary {
                stem: stem.clone(),
                gate: None,
                norms: true,
                sinks: None,
            };

            // One geometry is fine.
            assert!(
                StepPlanSpec::indexer_of_layers(&layers)
                    .expect("the recipe's visits agree")
                    .is_some()
            );

            // Two geometries are refused.
            let Mixer::Attend { scoring, .. } = &mut layers[sparse].mixer else {
                unreachable!()
            };
            let Scoring::Sparse { indexer, .. } = scoring else {
                unreachable!()
            };
            indexer.geometry.ratio += 1;
            let error = StepPlanSpec::indexer_of_layers(&layers)
                .unwrap_err()
                .describe();
            assert!(error.contains("two indexer geometries"), "{error}");
            let Mixer::Attend { scoring, .. } = &mut layers[sparse].mixer else {
                unreachable!()
            };
            let Scoring::Sparse { indexer, .. } = scoring else {
                unreachable!()
            };
            indexer.geometry.ratio -= 1;

            // A dense attention visit among sparse ones is refused: one plan, one indexer.
            let Mixer::Attend { scoring, .. } = &mut layers[sparse].mixer else {
                unreachable!()
            };
            *scoring = dense_scoring;
            let error = StepPlanSpec::indexer_of_layers(&layers)
                .unwrap_err()
                .describe();
            // The refusal names both counts, and the recipe has more than two attention visits:
            // count the sparse ones that remain rather than assuming a two-visit fixture.
            let sparse_left = layers
                .iter()
                .filter(|layer| {
                    matches!(
                        &layer.mixer,
                        Mixer::Attend { scoring, .. }
                            if matches!(scoring, Scoring::Sparse { .. })
                    )
                })
                .count();
            assert!(
                error.contains(&format!("mix {sparse_left} indexer-scored and 1 dense")),
                "{error}"
            );
        }

        #[test]
        fn step_plan_resolves_qwen4_layers_and_ngram_input_rows() {
            let recipe = Recipe::from_spec(&QWEN4_35B_A3B)
                .unwrap()
                .with_ngram_rows(1)
                .unwrap();
            let map = qwen4_whole(&recipe);
            let plan = recipe.step_plan(&map).expect("step_plan resolves qwen4");
            assert_eq!(plan.layers.len(), 40);
            let (delta, sparse) =
                plan.layers
                    .iter()
                    .fold((0, 0), |(d, s), layer| match &layer.mixer {
                        Mixer::Delta { .. } => (d + 1, s),
                        Mixer::Attend {
                            scoring: Scoring::Sparse { .. },
                            ..
                        } => (d, s + 1),
                        Mixer::Attend { .. } => panic!("unexpected non-sparse attention mixer"),
                        Mixer::Mamba { .. } => panic!("unexpected mamba mixer"),
                        Mixer::None => panic!("unexpected none mixer"),
                    });
            assert_eq!((delta, sparse), (30, 10));
            let rows = plan.input_rows.expect("layer 1 n-gram input rows");
            assert_eq!(rows.layer, 1);
            assert_eq!(rows.key, "blk.1.ple_key.weight");
            assert_eq!(rows.value, "blk.1.ple_value.weight");
            assert_eq!(rows.norm_key, "blk.1.ple_norm_key.weight");
            assert_eq!(rows.norm_query, "blk.1.ple_norm_query.weight");
            assert_eq!(rows.norm_conv, "blk.1.ple_norm_conv.weight");
            assert_eq!(rows.conv, "blk.1.ple_conv1d.weight");
            assert_eq!(rows.table, "per_layer_token_embd.weight");

            let mut missing_ple = qwen4_whole(&recipe);
            missing_ple
                .layers
                .0
                .retain(|(layer, role, _)| !(*layer == 1 && *role == Role::PleKey));
            let err = recipe
                .step_plan(&missing_ple)
                .err()
                .expect("missing PleKey must fail")
                .describe();
            assert!(err.contains("stored layer 1 has no PleKey"), "{err}");

            struct WithoutNgramTable<'a>(&'a Published);
            impl WeightMap for WithoutNgramTable<'_> {
                fn layer(&self, layer: u32, role: Role) -> Option<String> {
                    self.0.layer(layer, role)
                }
                fn global(&self, role: Global) -> Option<String> {
                    if role == Global::NgramTable {
                        None
                    } else {
                        self.0.global(role)
                    }
                }
                fn storage(&self, layer: u32, role: Role) -> Option<GgufType> {
                    self.0.storage(layer, role)
                }
            }
            let err = recipe
                .step_plan(&WithoutNgramTable(&map))
                .err()
                .expect("missing NgramTable must fail")
                .describe();
            assert!(err.contains("the checkpoint has no NgramTable"), "{err}");

            let no_ngram_recipe = Recipe::from_spec(&QWEN4_35B_A3B).unwrap();
            let no_ngram_map = qwen4_whole(&no_ngram_recipe);
            let no_ngram_plan = no_ngram_recipe
                .step_plan(&no_ngram_map)
                .expect("step_plan resolves recipe without n-gram rows");
            assert_eq!(no_ngram_plan.layers.len(), 40);
            assert!(no_ngram_plan.input_rows.is_none());
        }
    }
}
