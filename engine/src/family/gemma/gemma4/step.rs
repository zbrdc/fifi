//! The Gemma 4 step over the shared walk (`family::step`).
//!
//! Every visit reads its pre-norm, branches, and joins its branch through a post-norm: the
//! mixer's normed rows add onto the residual; the feed-forward's normed rows add and the sum
//! takes the layer's output scale ([`Site::PostNorm`]). The mixer projects q, k and v, norms
//! every head of q and k, turns q and k under the split-half Gemma RoPE, appends k and v to the
//! layer's int8 KV plane and attends ([`Model::qknorm`]). A local layer keeps a ring of its
//! window and one chunk, and attends to its window. A global layer keeps every position, takes
//! the model's `rope_freqs.weight` divisor table, and reads its values off the raw key projection
//! when `k_eq_v` is true (Gemma 4 31B-it) or its own `attn_v` tensor when `k_eq_v` is false (Bolt
//! E4B). The feed-forward joins gate and up under `gelu_tanh`, and the embedding rows take
//! `sqrt(hidden)` ([`Model::embed_scale`]).
//!
//! One row and a chunk run the same launches: the kernels read the position of row 0 from the
//! step's device words, and row `t` sits at that position `+ t`.

// The Gemma 4 model wires this step into its executor in the follow-up slice; until then only
// the synthetic gate reaches it.
#![cfg_attr(
    not(test),
    expect(dead_code, reason = "wired by the Gemma 4 model step")
)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use super::FAMILY;
use super::resident::bolt::{
    ATTN_SPLIT_MAX, ATTN_SPLIT_MIN_KEYS, ATTN_SPLITS_VAR, attn_split_wanted,
};
use super::resident::bolt_graph::{DECODE_GRAPH_VAR, decode_graph_gate};
use crate::EngError;
use crate::capability::tuning::attention_splits_or_env;
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::family::kv_ring::{KvRing, ring_cells};
use crate::family::project::cuda::CudaWeights;
use crate::family::speculate::planner::VerifyStepKind;
use crate::family::step::attend::Scoring;
#[cfg(test)]
pub(crate) use crate::family::step::device_step::Embedding;
use crate::family::step::device_step::RowsDeviceStep;
use crate::family::step::ffn;
use crate::family::step::head::{Head, HeadWeight};
use crate::family::step::layout::{AttentionSpec, KV_INT8_G32, SlidingWindow, StepStateLayout};
use crate::family::step::ple_gemma::{GemmaPle, GemmaPleConfig};
use crate::family::step::recipe::{
    Forward, Layer, Mixer, Model, Site, Stage, Walk, state_writing_prefix,
};
use crate::family::step::replay::ReplayTable;
use crate::family::step::rows::{Cuda, Norm, Out, Rows, StepIo, q8};
use crate::family::step::scratch::{Alloc, Core, OnDevice, Widths};
use crate::family::step::state::State;
use crate::family::step::tail::{f32_bytes, f32_values};
use crate::family::step::walk::{self, Half, Visits};
use crate::kernels::cuda::prefill::attn_prefill::{
    CPF_ATTN_WIDE_HEAD_DIM, WideAttention, WideCall, WideGeometry, WideLoad,
};
use crate::kernels::cuda::resident::attn_decode_gemma::{
    AttnDecodeGemmaCall, AttnDecodeGemmaSplit, admit_gemma_heads,
};
use crate::kernels::cuda::resident::embed::EmbedNativeCall;
use crate::kernels::cuda::resident::kv8_append::{
    GROUP, Kv8CodeScale, Kv8Data, Kv8Shape, MAX_DECODE_ROWS,
};
use crate::kernels::cuda::resident::rope_gemma::{RopeGemmaCall, admit_rope_head_dim};
use crate::kernels::cuda::resident::row_scale::RowScaleCall;
use crate::kernels::cuda::resident::step_params::{
    OFFSET_KV_LEN, OFFSET_POS, OFFSET_STATUS, STEP_PARAMS_BYTES, StepParams, StepStatus,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

/// The rows one chunk of the step runs: the row limit of the RoPE and the attention.
pub(crate) const CHUNK: usize = 64;

/// The attention of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Attention {
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    /// The positions a query reaches. `None`: a global layer, which keeps every position and
    /// uses `rope_freqs.weight`.
    pub(crate) window: Option<usize>,
    /// Earlier physical layer whose KV cache this layer attends into (e.g. Bolt E4B's
    /// `kv_shared_layers`), or `None` when this layer owns its own KV plane.
    pub(crate) kv_source: Option<usize>,
    /// True when global attention reads its values off the raw key projection (no `attn_v.weight`,
    /// e.g. Gemma 4 31B-it); false when physical layers carry distinct `attn_v.weight` (Bolt E4B).
    pub(crate) k_eq_v: bool,
}

impl Attention {
    /// The cache geometry of the layer: a ring of its window and one chunk, or a plane.
    pub(crate) fn ring(self) -> KvRing {
        match self.window {
            Some(window) => KvRing::sliding(window, CHUNK),
            None => KvRing::LINEAR,
        }
    }
}

/// The text geometry a [`GemmaStep`] runs.
#[derive(Clone, Debug)]
pub(crate) struct Geometry {
    pub(crate) hidden: usize,
    pub(crate) ffn: usize,
    pub(crate) vocab: usize,
    pub(crate) eps: f32,
    /// `cap * tanh(logit / cap)` on every logit.
    pub(crate) logit_softcap: Option<f32>,
    /// Per-layer input width (e.g. `256` on Bolt E4B), or `None` when layers omit PLE.
    pub(crate) ple_dim: Option<usize>,
    /// One entry per layer. Physical layers allocate attention slots in order; layers with
    /// `kv_source` set reuse their source layer's physical slot.
    pub(crate) layers: Vec<Attention>,
}

impl Geometry {
    /// Maps each layer to its physical attention KV slot (`0..physical_count`) in layer order,
    /// assigning shared-KV layers to their source layer's slot.
    fn physical_slots(&self) -> Result<(Vec<usize>, Vec<&Attention>), EngError> {
        let mut slots = Vec::with_capacity(self.layers.len());
        let mut physical = Vec::new();
        for (layer, attn) in self.layers.iter().enumerate() {
            match attn.kv_source {
                None => {
                    slots.push(physical.len());
                    physical.push(attn);
                }
                Some(src) => {
                    if src >= layer {
                        return Err(Self::refuse(&format!(
                            "layer {layer} cannot share KV with non-earlier layer {src}"
                        )));
                    }
                    let source = &self.layers[src];
                    if source.kv_source.is_some() {
                        return Err(Self::refuse(&format!(
                            "layer {layer} cannot chain shared KV through layer {src}"
                        )));
                    }
                    if source.kv_heads != attn.kv_heads
                        || source.head_dim != attn.head_dim
                        || source.window != attn.window
                    {
                        return Err(Self::refuse(&format!(
                            "layer {layer} KV geometry ({}, {}, {:?}) does not match source layer {src} ({}, {}, {:?})",
                            attn.kv_heads,
                            attn.head_dim,
                            attn.window,
                            source.kv_heads,
                            source.head_dim,
                            source.window
                        )));
                    }
                    slots.push(slots[src]);
                }
            }
        }
        Ok((slots, physical))
    }

    /// The recipe of this geometry: one visit per layer, sharing physical attention slots when
    /// `kv_source` is set. Invalid `kv_source` topologies keep sequential placeholder slots here
    /// and are rejected by `check()` and `layout_with_format()` via `physical_slots()`.
    /// When `ple_dim` is `Some`, `Site::PostNorm` sets `scale: None` so `GemmaStep::input_rows`
    /// applies `blk.{layer}.layer_output_scale.weight` after the PLE residual add; `GemmaStep::new`
    /// loads those scales and validates the PLE tensors via `GemmaPle::new`.
    pub(crate) fn recipe(&self) -> Vec<Layer> {
        let slots = self
            .physical_slots()
            .map(|(s, _)| s)
            .unwrap_or_else(|_| (0..self.layers.len()).collect());
        self.layers
            .iter()
            .enumerate()
            .map(|(layer, attn)| {
                let blk = |name: &str| format!("blk.{layer}.{name}.weight");
                let global = attn.window.is_none();
                Layer {
                    norms: [Some(blk("attn_norm")), Some(blk("ffn_norm"))],
                    site: Site::PostNorm {
                        post: [blk("post_attention_norm"), blk("post_ffw_norm")],
                        scale: self.ple_dim.is_none().then(|| blk("layer_output_scale")),
                        eps: None,
                    },
                    mixer: Mixer::Attend {
                        scoring: Scoring::QkNorm {
                            stem: format!("blk.{layer}"),
                            rope_table: global.then(|| "rope_freqs.weight".to_owned()),
                            shared_values: global && attn.k_eq_v,
                            shared_kv: attn.kv_source.is_some(),
                        },
                        slot: slots[layer],
                    },
                    forward: Forward::Dense([blk("ffn_gate"), blk("ffn_up"), blk("ffn_down")]),
                }
            })
            .collect()
    }

    /// The state layout of `recipe` over `cells` positions using the default `Int8G32` KV format.
    pub(crate) fn layout(
        &self,
        recipe: &[Layer],
        cells: usize,
    ) -> Result<StepStateLayout, EngError> {
        self.layout_with_format(recipe, cells, KV_INT8_G32)
    }

    /// The state layout of `recipe` over `cells` positions using any caller-selected [`KvFormat`]
    /// (removing Gemma-4's hardcoded `Int8G32` constraint so F16 and packed formats work via the
    /// shared `KvFormat` contract).
    #[allow(
        dead_code,
        reason = "Phase C caller migration removing hardcoded Int8G32 on Gemma-4/Bolt layout"
    )]
    pub(crate) fn layout_with_format(
        &self,
        recipe: &[Layer],
        cells: usize,
        kv_format: KvFormat,
    ) -> Result<StepStateLayout, EngError> {
        let (_, physical) = self.physical_slots()?;
        StepStateLayout::from_step_layers_shared(cells, recipe, None, |slot, _| {
            let attn = physical.get(slot).copied().ok_or_else(|| {
                Self::refuse(&format!(
                    "attention slot {slot} is outside the {} physical layers",
                    physical.len()
                ))
            })?;
            let sliding = match attn.window {
                Some(window) if attn.ring().is_ring(cells) => {
                    let ring = ring_cells(window, CHUNK)
                        .ok_or_else(|| Self::refuse("the sliding window plus a chunk overflows"))?;
                    Some(SlidingWindow::new(window, CHUNK - 1, ring)?)
                }
                _ => None,
            };
            Ok(AttentionSpec::uniform(
                kv_format,
                KvRowShape {
                    heads_kv: attn.kv_heads as u64,
                    head_dim: attn.head_dim as u64,
                },
                sliding,
            ))
        })
    }

    /// The widest attention of the geometry: its query width, its KV width, its head width and
    /// the most rows one head norm runs.
    fn widest(&self) -> (usize, usize, usize, usize) {
        self.layers
            .iter()
            .map(|attn| {
                (
                    attn.heads * attn.head_dim,
                    attn.kv_heads * attn.head_dim,
                    attn.head_dim,
                    attn.heads.max(attn.kv_heads),
                )
            })
            .fold((0, 0, 0, 0), |widest, next| {
                (
                    widest.0.max(next.0),
                    widest.1.max(next.1),
                    widest.2.max(next.2),
                    widest.3.max(next.3),
                )
            })
    }

    fn refuse(what: &str) -> EngError {
        EngError::BadRequest(format!("{FAMILY}: {what}"))
    }

    pub(super) fn check(&self, cells: usize) -> Result<(), EngError> {
        let [hidden, ffn, vocab, cells] = [self.hidden, self.ffn, self.vocab, cells];
        if self.layers.is_empty() || hidden == 0 || ffn == 0 || vocab == 0 || cells == 0 {
            return Err(Self::refuse(
                "the step needs layers, a hidden width, a feed-forward width, a vocabulary and \
                 positions",
            ));
        }
        for attn in &self.layers {
            admit_gemma_heads(attn.heads, attn.kv_heads)?;
            admit_rope_head_dim(attn.head_dim, attn.window.is_none())?;
            if attn.k_eq_v && attn.window.is_some() {
                return Err(Self::refuse("local sliding attention cannot set k_eq_v"));
            }
            if !attn.head_dim.is_multiple_of(GROUP) {
                return Err(Self::refuse(&format!(
                    "head_dim {} is not a multiple of {GROUP}",
                    attn.head_dim
                )));
            }
        }
        if let Some(dim) = self.ple_dim {
            GemmaPleConfig::canonical(self.layers.len(), hidden, dim, vocab, CHUNK, self.eps)
                .check(FAMILY)?;
        }
        self.physical_slots()?;
        Ok(())
    }
}

/// Session budget cap for captured single-token decode graphs (no upfront VRAM allocation).
const DECODE_GRAPH_BUDGET_BYTES: usize = 64 * 1024 * 1024;

type DecodeGraphTable = ReplayTable<(bool, bool), (usize, bool)>;

/// The Gemma 4 step: its weights, scratch and position-addressed cache on one CUDA stream.
pub(crate) struct GemmaStep {
    /// Captured single-token CUDA graphs keyed by `(from_ids, split_active)`. Declared first so
    /// every `GraphExec` drops before the device buffers, weights, and stream it references.
    decode_graph: Cell<Option<DecodeGraphTable>>,
    family: &'static str,
    geometry: Geometry,
    recipe: Vec<Layer>,
    /// Leading layer prefix covering every layer that writes persistent KV state.
    kv_prefix: usize,
    /// The cache geometry of every attention slot, as the KV8 kernels take it.
    rings: Vec<KvRing>,
    cells: usize,
    ctx: Rc<CudaContext>,
    stream: DeviceStream,
    weights: CudaWeights,
    core: Core,
    state: State,
    /// The step's device words: token, position, KV length, slot and status.
    params: DeviceBuffer,
    /// The layer output scales, by tensor name.
    scales: HashMap<String, f32>,
    /// The widest head width in ones: the value norm has no weight.
    ones: DeviceBuffer,
    q: DeviceBuffer,
    /// q after its head norm and the RoPE.
    qn: DeviceBuffer,
    /// The raw key projection, which a global layer also reads as its value source.
    k: DeviceBuffer,
    /// k after its head norm and the RoPE.
    kn: DeviceBuffer,
    /// The raw value projection of a local layer.
    v: DeviceBuffer,
    /// The value rows after their head norm.
    vn: DeviceBuffer,
    attended: DeviceBuffer,
    attended_q8: DeviceBuffer,
    /// The q8_1 rows of the widest head norm.
    norm_q8: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    act: DeviceBuffer,
    act_q8: DeviceBuffer,
    /// Optional per-layer input block (Bolt E4B) executed inside `Model::enter` / `input_rows`.
    ple: Option<GemmaPle>,
    /// Split-KV partial buffer sized for `CHUNK * max_heads * attn_splits * (2 + max_head_dim)`,
    /// allocated only when `cells > ATTN_SPLIT_MIN_KEYS` and splits are enabled.
    attn_part: Option<DeviceBuffer>,
    /// Active maximum split count per query head (scaled by device multiprocessor count).
    attn_splits: usize,
    /// Runtime gate for split-KV attention (defaults true when `attn_part` is allocated; disabled
    /// automatically when `exact` is true or in matched-route parity checks).
    attn_split_on: Cell<bool>,
    /// Shared head_dim=512 MMA prefill attention for global linear layers when geometry and
    /// device qualify (`FIFI_WIDE_PREFILL` controls opt-out rollback).
    wide_prefill: Option<WideAttention>,
    /// Runtime gate for single-token CUDA graph replay (`FIFI_BOLT_DECODE_GRAPH` via shared
    /// `resolve_graph_device_gate_env`: auto-enabled on `sm_86` for Bolt PLE geometry, `=1` opts
    /// in on non-PLE geometries, `=0` rolls back to eager).
    decode_graph_on: Cell<bool>,
    /// Cumulative number of replayed single-token CUDA graph launches.
    decode_graph_replays: Cell<u64>,
    /// Whether the projections take their f32 routes.
    exact: Cell<bool>,
    /// The rows of every chunk whose residual a tap records, and those residuals.
    trace: RefCell<Option<(usize, Vec<Vec<f32>>)>>,
}

/// Target split-KV blocks across query heads (matching Bolt's 8 heads x 32 splits = 256 on 82 SMs),
/// capped at [`ATTN_SPLIT_MAX`] per head so wide-head models (e.g. 32 heads) keep 32.1 MiB scratch
/// on 82 SMs (`head_dim = 512`, `CHUNK = 64`).
pub(super) const ATTN_SPLIT_TARGET_BLOCKS: usize = 256;

pub(super) fn attn_split_tuned_for_heads(max_heads: usize) -> usize {
    (ATTN_SPLIT_TARGET_BLOCKS / max_heads.max(1)).clamp(1, ATTN_SPLIT_MAX)
}

/// Returns the shared [`WideGeometry`] when all global `head_dim == 512` layers share one
/// `(heads, kv_heads)` pair, leaving [`WideLoad`] to apply device, override, and group checks
/// (for example Gemma 4 31B-it `32q/4kv` falls back cleanly to split-KV decode attention).
pub(super) fn wide_geometry_for(
    family: &str,
    geometry: &Geometry,
    cells: usize,
) -> Option<WideGeometry> {
    let mut wide_layers = geometry
        .layers
        .iter()
        .filter(|attn| attn.window.is_none() && attn.head_dim == CPF_ATTN_WIDE_HEAD_DIM);
    let first = wide_layers.next()?;
    if wide_layers.any(|attn| attn.heads != first.heads || attn.kv_heads != first.kv_heads) {
        eprintln!(
            "{family}: wide prefill attention for the global layers off (mixed global head counts)"
        );
        return None;
    }
    Some(WideGeometry::unscaled(first.heads, first.kv_heads, cells))
}

/// Byte size of the `attn_decode_gemma` split partial buffer for `(rows, max_heads, max_splits, head_dim)`.
pub(super) fn attn_part_bytes_for(
    rows: usize,
    max_heads: usize,
    max_splits: usize,
    head_dim: usize,
) -> Result<usize, EngError> {
    rows.checked_mul(max_heads)
        .and_then(|v| v.checked_mul(max_splits))
        .and_then(|v| v.checked_mul(2usize.checked_add(head_dim)?))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| Geometry::refuse("attention split partial buffer overflows"))
}

/// The step IO of `weights` over the scratch of `core`.
fn io_of<'a>(
    family: &'static str,
    ctx: &'a CudaContext,
    stream: &'a DeviceStream,
    weights: &'a CudaWeights,
    core: &'a Core,
    exact: bool,
) -> StepIo<'a, Cuda> {
    StepIo {
        family,
        ctx,
        stream,
        weights,
        derived: None,
        product_q8: &core.product_q8,
        fixup: &core.fixup,
        exact,
    }
}

/// The head-norm weight `name`: `d` values.
fn head_weight<'a>(
    io: &StepIo<'a, Cuda>,
    name: &str,
    d: usize,
) -> Result<DeviceRange<'a>, EngError> {
    io.raw(name)?.slice(0, d * 4)
}

/// The first `count` f32 values of `buffer`.
fn f32s(buffer: &DeviceBuffer, count: usize) -> Result<DeviceRange<'_>, EngError> {
    buffer.range(0, count * 4)
}

/// The first `count` q8_1 rows of `width` values of `buffer`.
fn q8s(buffer: &DeviceBuffer, width: usize, count: usize) -> Result<DeviceRange<'_>, EngError> {
    buffer.range(0, q8(width, count))
}

impl GemmaStep {
    /// Admits `geometry` over `cells` positions and allocates its scratch and cache. Every
    /// tensor the recipe names must be in `weights`.
    pub(crate) fn new(
        family: &'static str,
        ctx: Rc<CudaContext>,
        weights: CudaWeights,
        geometry: Geometry,
        cells: usize,
    ) -> Result<Self, EngError> {
        geometry.check(cells)?;
        let recipe = geometry.recipe();
        let kv_prefix = state_writing_prefix(&recipe);
        let layout = geometry.layout(&recipe, cells)?;
        let stream = ctx.stream()?;
        let a = OnDevice(&ctx);
        let (hidden, ffn) = (geometry.hidden, geometry.ffn);
        let (q_width, kv_width, head_dim, norm_rows) = geometry.widest();
        let core = Core::new(
            &a,
            Widths {
                rows: CHUNK,
                hidden,
                streams: 1,
                proj: hidden,
                conv: hidden,
                read: hidden,
                product: [hidden, ffn, q_width, geometry.ple_dim.unwrap_or(0)]
                    .into_iter()
                    .max()
                    .unwrap_or(0),
                vocab: geometry.vocab,
                fixup: ctx.gemm_q_fixup_bytes()?,
            },
        )?;
        let (_, physical) = geometry.physical_slots()?;
        let state = State::from_layout(&a, &layout)?;
        // The KV8 kernels take their plane from the ring rule; the layout sizes each physical slot.
        for (slot, visit) in layout.attention().iter().enumerate() {
            let kernel = physical
                .get(slot)
                .ok_or_else(|| {
                    Geometry::refuse(&format!(
                        "attention slot {slot} is outside the {} physical layers",
                        physical.len()
                    ))
                })?
                .ring()
                .cells(cells);
            if visit.physical_rows != kernel {
                return Err(EngError::BadRequest(format!(
                    "{FAMILY}: physical attention slot {slot} holds {} cells in the layout and \
                     {kernel} in the KV8 kernels",
                    visit.physical_rows
                )));
            }
        }
        let rings = physical.iter().map(|attn| attn.ring()).collect();
        let floats = |count: usize| a.zeroed(count * 4);
        // An allocation is zeroed; the unweighted value norm needs real ones.
        let ones = floats(head_dim)?;
        ones.write_at(&stream, 0, &f32_bytes(&vec![1.0; head_dim]))?;
        let io = io_of(family, &ctx, &stream, &weights, &core, false);
        let embed = io.native("token_embd.weight")?;
        if embed.experts().is_some() || embed.k() != hidden || embed.n_rows() != geometry.vocab {
            return Err(Geometry::refuse(&format!(
                "token_embd.weight has shape ({} x {}, experts={:?}), expected ({hidden} x {})",
                embed.k(),
                embed.n_rows(),
                embed.experts(),
                geometry.vocab
            )));
        }
        let scale_names: Vec<String> = if geometry.ple_dim.is_some() {
            (0..geometry.layers.len())
                .map(|layer| format!("blk.{layer}.layer_output_scale.weight"))
                .collect()
        } else {
            recipe
                .iter()
                .flat_map(Layer::tensors)
                .filter(|name| name.ends_with("layer_output_scale.weight"))
                .collect()
        };
        let mut scales = HashMap::new();
        for name in scale_names {
            let mut bytes = [0_u8; 4];
            let range = io.raw(&name)?;
            range
                .buffer()
                .read_at(&stream, range.offset(), &mut bytes)?;
            scales.insert(name, f32::from_le_bytes(bytes));
        }
        let ple = geometry
            .ple_dim
            .map(|dim| {
                let cfg = GemmaPleConfig::canonical(
                    geometry.layers.len(),
                    hidden,
                    dim,
                    geometry.vocab,
                    CHUNK,
                    geometry.eps,
                );
                GemmaPle::new(family, &io, cfg)
            })
            .transpose()?;
        let max_heads = geometry.layers.iter().map(|a| a.heads).max().unwrap_or(0);
        let want_split = attn_split_wanted()?;
        let (attn_part, attn_splits) = if want_split && cells > ATTN_SPLIT_MIN_KEYS {
            let tuned = attn_split_tuned_for_heads(max_heads);
            let sms = ctx.device_multiprocessors()?;
            let splits = attention_splits_or_env(ATTN_SPLITS_VAR, tuned, sms as u32)?;
            if splits > 1 {
                let bytes = attn_part_bytes_for(CHUNK, max_heads, splits, head_dim)?;
                (Some(a.zeroed(bytes)?), splits)
            } else {
                (None, 1)
            }
        } else {
            (None, 1)
        };
        let wide_prefill = match wide_geometry_for(family, &geometry, cells) {
            Some(wide_geom) => {
                let load = WideLoad::read(&ctx, family, wide_geom)?;
                if cells > 1 {
                    load.build(&ctx, wide_geom)?
                } else {
                    None
                }
            }
            None => None,
        };
        let graph_gate = decode_graph_gate(
            ctx.device_attributes()
                .map(|attrs| attrs.compute_capability)
                .map_err(|err| err.describe()),
        )?;
        let decode_graph_on = if geometry.ple_dim.is_some() {
            eprintln!(
                "{family}: decode graph: {}",
                graph_gate.describe(DECODE_GRAPH_VAR)
            );
            graph_gate.is_on()
        } else {
            let explicit = graph_gate.is_explicit_on();
            let note = if explicit {
                format!("on (explicit {DECODE_GRAPH_VAR})")
            } else if graph_gate.is_on() {
                format!(
                    "off (auto-enable scoped to Bolt PLE geometry; set {DECODE_GRAPH_VAR}=1 to opt in)"
                )
            } else {
                graph_gate.describe(DECODE_GRAPH_VAR)
            };
            eprintln!("{family}: decode graph: {note}");
            explicit
        };
        // `a` borrows `ctx` for the scratch in the literal.
        let ctx_copy = Rc::clone(&ctx);
        Ok(Self {
            decode_graph: Cell::new(Some(ReplayTable::new(DECODE_GRAPH_BUDGET_BYTES))),
            family,
            geometry,
            recipe,
            kv_prefix,
            rings,
            cells,
            ctx: ctx_copy,
            stream,
            weights,
            core,
            state,
            params: a.zeroed(STEP_PARAMS_BYTES)?,
            scales,
            ones,
            q: floats(CHUNK * q_width)?,
            qn: floats(CHUNK * q_width)?,
            k: floats(CHUNK * kv_width)?,
            kn: floats(CHUNK * kv_width)?,
            v: floats(CHUNK * kv_width)?,
            vn: floats(CHUNK * kv_width)?,
            attended: floats(CHUNK * q_width)?,
            attended_q8: a.zeroed(q8(q_width, CHUNK))?,
            norm_q8: a.zeroed(q8(head_dim, CHUNK * norm_rows))?,
            gate: floats(CHUNK * ffn)?,
            up: floats(CHUNK * ffn)?,
            act: floats(CHUNK * ffn)?,
            act_q8: a.zeroed(q8(ffn, CHUNK))?,
            ple,
            attn_split_on: Cell::new(attn_part.is_some()),
            attn_part,
            attn_splits,
            wide_prefill,
            decode_graph_on: Cell::new(decode_graph_on),
            decode_graph_replays: Cell::new(0),
            exact: Cell::new(false),
            trace: RefCell::new(None),
        })
    }

    /// Selects the f32 routes (`exact`) or the quantized routes of every projection.
    pub(crate) fn set_exact(&self, exact: bool) {
        self.exact.set(exact);
    }

    /// Records the residual rows after every layer of the next chunks of `rows` rows, until
    /// [`Self::take_trace`].
    pub(crate) fn trace_next(&self, rows: usize) {
        self.trace.replace(Some((rows, Vec::new())));
    }

    pub(crate) fn take_trace(&self) -> Option<Vec<Vec<f32>>> {
        self.trace.borrow_mut().take().map(|(_, outputs)| outputs)
    }

    /// Runs the f32 embedding rows of one chunk, whose first row sits at `pos0`, through every
    /// layer. Refuses steps with per-layer inputs, which require [`Self::run_tokens`].
    pub(crate) fn run(&mut self, rows: &[f32], pos0: usize) -> Result<(), EngError> {
        if self.ple.is_some() {
            return Err(EngError::BadRequest(format!(
                "{}: per-layer inputs require token ids via run_tokens",
                self.family
            )));
        }
        let n = self.check_chunk_bounds(rows, pos0)?;
        self.run_checked(rows, n, pos0, true)
    }

    /// Runs `tokens` and their f32 embedding rows starting at `pos0` through every layer.
    pub(crate) fn run_tokens(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos0: usize,
    ) -> Result<(), EngError> {
        self.run_tokens_mode(tokens, rows, pos0, true)
    }

    /// Runs `tokens` and their f32 embedding rows without emitting logits, skipping trailing
    /// non-state-writing layers unless tracing is armed.
    pub(crate) fn run_tokens_no_logits(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos0: usize,
    ) -> Result<(), EngError> {
        self.run_tokens_mode(tokens, rows, pos0, false)
    }

    fn run_tokens_mode(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos0: usize,
        logits: bool,
    ) -> Result<(), EngError> {
        let n = self.check_chunk_bounds(rows, pos0)?;
        if let Some(ple) = &self.ple {
            if tokens.len() != n {
                return Err(EngError::BadRequest(format!(
                    "{}: got {} token ids for {n} embedding rows",
                    self.family,
                    tokens.len()
                )));
            }
            ple.upload_tokens(&self.stream, tokens)?;
        }
        self.run_checked(rows, n, pos0, logits)
    }

    fn attn_split_active(&self, pos0: usize, n: usize) -> bool {
        !self.exact.get()
            && self.attn_split_on.get()
            && self.attn_part.is_some()
            && pos0.saturating_add(n) > ATTN_SPLIT_MIN_KEYS
    }

    fn visit_end(&self, logits: bool) -> usize {
        if logits || self.trace.borrow().is_some() {
            self.recipe.len()
        } else {
            self.kv_prefix
        }
    }

    fn check_chunk_bounds(&self, rows: &[f32], pos0: usize) -> Result<usize, EngError> {
        let hidden = self.geometry.hidden;
        if rows.is_empty() || !rows.len().is_multiple_of(hidden) || rows.len() / hidden > CHUNK {
            return Err(EngError::BadRequest(format!(
                "{}: a chunk takes 1..={CHUNK} rows of {hidden} values",
                self.family
            )));
        }
        let n = rows.len() / hidden;
        if pos0.checked_add(n).is_none_or(|end| end > self.cells) {
            return Err(EngError::ContextLimit(format!(
                "{}: {n} rows at position {pos0} exceed the {} cached positions",
                self.family, self.cells
            )));
        }
        Ok(n)
    }

    fn run_checked(
        &mut self,
        rows: &[f32],
        n: usize,
        pos0: usize,
        logits: bool,
    ) -> Result<(), EngError> {
        // The block must stay valid for `step_begin` (`kv_len == pos + 1`); the attention kernel's
        // row `t` then sees `kv_len + t` keys, its own at `pos0 + t` included.
        let params = StepParams::new(0, pos0 as i32)?;
        self.params.write_at(&self.stream, 0, &params.to_bytes())?;
        self.core.resid[0].write_at(&self.stream, 0, &f32_bytes(rows))?;
        let end = self.visit_end(logits);
        self.run_maybe_graphed(false, n, pos0, logits, || {
            let mut walk = Walk(&*self);
            walk.begin(n)?;
            walk::visits_in(&mut walk, 0..end, n, pos0, |_, _| Ok(()))?;
            Ok((self.core.cur.get(), self.core.pending_forward_delta.get()))
        })
    }

    fn run_maybe_graphed(
        &self,
        from_ids: bool,
        n: usize,
        pos0: usize,
        logits: bool,
        mut body: impl FnMut() -> Result<(usize, bool), EngError>,
    ) -> Result<(), EngError> {
        let use_graph = logits
            && n == 1
            && !self.exact.get()
            && self.trace.borrow().is_none()
            && self.decode_graph_on.get();
        if !use_graph {
            let _ = body()?;
            return Ok(());
        }
        let split_key = self.attn_split_active(pos0, 1);
        let Some(mut table) = self.decode_graph.take() else {
            let _ = body()?;
            return Ok(());
        };
        let outcome = table.run_with_kind((from_ids, split_key), &self.ctx, &self.stream, body);
        self.decode_graph.set(Some(table));
        let ((cur, pending), kind) = outcome?;
        self.core.cur.set(cur);
        self.core.pending_forward_delta.set(pending);
        if kind == VerifyStepKind::Replay {
            self.decode_graph_replays
                .set(self.decode_graph_replays.get().saturating_add(1));
        }
        Ok(())
    }

    /// Runs `tokens` directly via on-device `embed_native` into `core.resid[0]` and walks every
    /// layer starting at `pos0`. Requires a PLE step so the shared `ids` buffer is present.
    pub(crate) fn run_token_ids(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        self.run_token_ids_mode(tokens, pos0, true)
    }

    /// Runs `tokens` on device without emitting logits, skipping trailing non-state-writing
    /// layers unless tracing is armed.
    pub(crate) fn run_token_ids_no_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<(), EngError> {
        self.run_token_ids_mode(tokens, pos0, false)
    }

    fn run_token_ids_mode(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        logits: bool,
    ) -> Result<(), EngError> {
        let n = tokens.len();
        if n == 0 || n > CHUNK {
            return Err(EngError::BadRequest(format!(
                "{}: a chunk takes 1..={CHUNK} tokens",
                self.family
            )));
        }
        if pos0.checked_add(n).is_none_or(|end| end > self.cells) {
            return Err(EngError::ContextLimit(format!(
                "{}: {n} rows at position {pos0} exceed the {} cached positions",
                self.family, self.cells
            )));
        }
        let pos_i32 = i32::try_from(pos0).map_err(|_| {
            EngError::ContextLimit(format!("{}: position {pos0} overflows i32", self.family))
        })?;
        let Some(ple) = &self.ple else {
            return Err(EngError::BadRequest(format!(
                "{}: on-device token embedding requires PLE id buffer",
                self.family
            )));
        };
        ple.upload_tokens(&self.stream, tokens)?;
        let params = StepParams::new(0, pos_i32)?;
        self.params.write_at(&self.stream, 0, &params.to_bytes())?;
        let end = self.visit_end(logits);
        self.run_maybe_graphed(true, n, pos0, logits, || {
            // Run `step_begin` before `embed_native` so `step_begin_k` initializes `OFFSET_STATUS`
            // once and cannot wipe any bit flagged by the embedding gather.
            self.ctx
                .step_begin(&self.stream, self.params.range(0, STEP_PARAMS_BYTES)?)?;
            let hidden = self.geometry.hidden;
            let io = self.step_io(self.exact.get());
            let ple = self.ple.as_ref().ok_or_else(|| {
                EngError::BadRequest(format!(
                    "{}: on-device token embedding requires PLE id buffer",
                    self.family
                ))
            })?;
            io.ctx.embed_native(
                io.stream,
                EmbedNativeCall {
                    weight: io.native("token_embd.weight")?,
                    ids: ple.ids_range(n)?,
                    x: self.core.resid[0].range(0, n * hidden * 4)?,
                    status: self.params.range(OFFSET_STATUS, 4)?,
                    m: n,
                },
            )?;
            let scale = self.embed_scale();
            if scale == 1.0 {
                self.core.cur.set(0);
            } else {
                io.ctx.row_scale(
                    io.stream,
                    RowScaleCall {
                        out: self.core.resid[1].range(0, n * hidden * 4)?,
                        x: self.core.resid[0].range(0, n * hidden * 4)?,
                        scale,
                        m: n,
                        n: hidden,
                    },
                )?;
                self.core.cur.set(1);
            }
            self.core.pending_forward_delta.set(false);
            walk::visits_in(&mut Walk(&*self), 0..end, n, pos0, |_, _| Ok(()))?;
            Ok((self.core.cur.get(), self.core.pending_forward_delta.get()))
        })
    }

    /// Reads the device status word of the last chunk and returns any latched error.
    pub(crate) fn check_status(&self) -> Result<(), EngError> {
        let mut bytes = [0_u8; 4];
        self.params
            .read_at(&self.stream, OFFSET_STATUS, &mut bytes)?;
        if let Some(err) = StepStatus(i32::from_le_bytes(bytes)).error() {
            return Err(err);
        }
        Ok(())
    }

    pub(crate) fn vocab(&self) -> usize {
        self.geometry.vocab
    }

    pub(crate) fn stream(&self) -> &DeviceStream {
        &self.stream
    }

    pub(crate) fn core(&self) -> &Core {
        &self.core
    }

    /// The logits of residual row `row` of the last full chunk (row 0: the decoded token).
    /// Direct callers must only invoke this after a full chunk (`run`, `run_tokens`, or
    /// `run_token_ids`), never after `run_*_no_logits`; `RowsDeviceStep` and `IdsDeviceStep`
    /// enforce this by clearing `rows` to zero on no-logits chunks.
    pub(crate) fn head_row(&self, row: usize) -> Result<(), EngError> {
        let io = self.step_io(self.exact.get());
        let h = self.geometry.hidden;
        let resid = self.core.resid[self.core.cur.get()].range(0, (row + 1) * h * 4)?;
        // Gemma 4 ties its head: the file has no output tensor, the embedding table is the head.
        let head = Head {
            norm: Some(io.raw("output_norm.weight")?),
            eps: self.geometry.eps,
            weight: HeadWeight::Native(io.native("token_embd.weight")?),
            softcap: self.geometry.logit_softcap,
            normed: Rows::both(&self.core.normed_q8, &self.core.normed),
            logits: &self.core.logits,
        };
        head.logits(&io, resid.slice(row * h * 4, h * 4)?)
    }

    fn step_io(&self, exact: bool) -> StepIo<'_, Cuda> {
        io_of(
            self.family,
            &self.ctx,
            &self.stream,
            &self.weights,
            &self.core,
            exact,
        )
    }

    /// The mixer of layer `visit` (reading/writing physical attention slot `slot`): `n` rows whose
    /// first sits at `p0`. Shared-KV layers skip key/value projections, norms, and cache writes.
    fn attend(&self, visit: usize, slot: usize, n: usize, p0: usize) -> Result<(), EngError> {
        let io = self.step_io(self.exact.get());
        let attn = &self.geometry.layers[visit];
        let (heads, hkv, d) = (attn.heads, attn.kv_heads, attn.head_dim);
        let (q_width, kv_width) = (heads * d, hkv * d);
        let (global, k_eq_v) = (attn.window.is_none(), attn.k_eq_v);
        let shared = attn.kv_source.is_some();
        let blk = format!("blk.{visit}.");

        let x = self.core.normed_rows();
        io.mv_role("attn_q", &format!("{blk}attn_q.weight"), x, &self.q, n)?;
        if !shared {
            io.mv_role("attn_k", &format!("{blk}attn_k.weight"), x, &self.k, n)?;
            if !k_eq_v {
                io.mv_role("attn_v", &format!("{blk}attn_v.weight"), x, &self.v, n)?;
            }
        }
        io.norm_f32(
            n * heads,
            Norm {
                d,
                eps: self.geometry.eps,
                x: f32s(&self.q, n * q_width)?,
                delta: None,
                weight: head_weight(&io, &format!("{blk}attn_q_norm.weight"), d)?,
            },
            f32s(&self.qn, n * q_width)?,
            q8s(&self.norm_q8, d, n * heads)?,
        )?;
        if !shared {
            io.norm_f32(
                n * hkv,
                Norm {
                    d,
                    eps: self.geometry.eps,
                    x: f32s(&self.k, n * kv_width)?,
                    delta: None,
                    weight: head_weight(&io, &format!("{blk}attn_k_norm.weight"), d)?,
                },
                f32s(&self.kn, n * kv_width)?,
                q8s(&self.norm_q8, d, n * hkv)?,
            )?;
            // The value norm has no weight. Global `k_eq_v` layers read the raw key projection.
            io.norm_f32(
                n * hkv,
                Norm {
                    d,
                    eps: self.geometry.eps,
                    x: f32s(if k_eq_v { &self.k } else { &self.v }, n * kv_width)?,
                    delta: None,
                    weight: self.ones.range(0, d * 4)?,
                },
                f32s(&self.vn, n * kv_width)?,
                q8s(&self.norm_q8, d, n * hkv)?,
            )?;
        }

        // A shared-KV layer rotates its query only; the rope kernel requires at least one k row,
        // so it rotates one scratch row that no later launch reads.
        io.ctx.rope_gemma(
            io.stream,
            RopeGemmaCall {
                q: f32s(&self.qn, n * q_width)?,
                k: f32s(&self.kn, if shared { kv_width } else { n * kv_width })?,
                pos: self.params.range(OFFSET_POS, 4)?,
                factors: if global {
                    Some(io.raw("rope_freqs.weight")?)
                } else {
                    None
                },
                rows_q: n,
                rows_k: if shared { 1 } else { n },
                n_q_head: heads,
                n_kv_head: hkv,
                head_dim: d,
                global_mode: global,
            },
        )?;

        let spec = self.state.visit_spec(slot)?;
        let shape = Kv8Shape::of_layer(
            self.rings[slot],
            self.cells,
            n,
            hkv,
            d,
            Kv8CodeScale::StoredHalf,
        );
        let (codes, scales) = (shape.code_bytes(), shape.scale_bytes());
        let key = self.state.key_buffer(slot)?;
        let value = self
            .state
            .value_buffer(slot)?
            .ok_or_else(|| EngError::Backend {
                operation: "gemma4 step",
                message: format!("{FAMILY}: attention slot {slot} has no value plane"),
            })?;
        if !shared {
            let data = Kv8Data {
                k: f32s(&self.kn, n * kv_width)?,
                v: f32s(&self.vn, n * kv_width)?,
                k_codes: key.range(0, codes)?,
                k_scales: key.range(spec.k_scales_offset, scales)?,
                v_codes: value.range(0, codes)?,
                v_scales: value.range(spec.v_scales_offset, scales)?,
            };
            if n <= MAX_DECODE_ROWS {
                io.ctx.kv8_append(
                    io.stream,
                    shape,
                    data,
                    self.params.range(OFFSET_POS, 4)?,
                    self.params.range(OFFSET_STATUS, 4)?,
                )?;
            } else {
                io.ctx.kv8_chunk(io.stream, shape, data, p0)?;
            }
        }

        let take_wide = !self.exact.get() && n > 1 && global && d == CPF_ATTN_WIDE_HEAD_DIM;
        let used_wide = if take_wide && self.wide_prefill.is_some() {
            let wide_call = WideCall::from_ranges(
                [
                    key.range(0, codes)?,
                    key.range(spec.k_scales_offset, scales)?,
                    value.range(0, codes)?,
                    value.range(spec.v_scales_offset, scales)?,
                ],
                f32s(&self.qn, n * q_width)?,
                f32s(&self.attended, n * q_width)?,
                n,
                p0,
            )
            .with_cells(spec.physical_rows);
            WideAttention::try_attend(
                self.wide_prefill.as_ref(),
                true,
                io.ctx,
                io.stream,
                wide_call,
            )?
        } else {
            false
        };
        if !used_wide {
            let split = if self.attn_split_active(p0, n)
                && let Some(part) = &self.attn_part
            {
                let bytes = attn_part_bytes_for(n, heads, self.attn_splits, d)?;
                Some(AttnDecodeGemmaSplit {
                    part: part.range(0, bytes)?,
                    max_splits: self.attn_splits,
                    min_keys: ATTN_SPLIT_MIN_KEYS,
                })
            } else {
                None
            };
            io.ctx.attn_decode_gemma(
                io.stream,
                AttnDecodeGemmaCall {
                    out: f32s(&self.attended, n * q_width)?,
                    status: Some(self.params.range(OFFSET_STATUS, 4)?),
                    q: f32s(&self.qn, n * q_width)?,
                    k_codes: key.range(0, codes)?,
                    k_scales: key.range(spec.k_scales_offset, scales)?,
                    v_codes: value.range(0, codes)?,
                    v_scales: value.range(spec.v_scales_offset, scales)?,
                    kv_len: self.params.range(OFFSET_KV_LEN, 4)?,
                    m: n,
                    n_q_head: heads,
                    n_kv_head: hkv,
                    head_dim: d,
                    cells: spec.physical_rows,
                    window: attn.window.unwrap_or(0),
                    ring: self.rings[slot].kernel_ring(self.cells),
                    // The model scores `q . k` under no scaling.
                    scale: 1.0,
                    split,
                },
            )?;
        }

        let name = format!("{blk}attn_output.weight");
        let out = io.native(&name)?;
        let attended = Rows::both(&self.attended_q8, &self.attended);
        if io.reads_q8(out, attended, n) {
            io.quantize(
                n,
                q_width,
                &self.attended,
                None,
                Rows::q8(&self.attended_q8),
            )?;
        }
        io.project_role_into(
            "attn_output",
            out,
            attended,
            n,
            Out::packed(&self.core.mix_out, n, self.geometry.hidden)?,
        )
    }

    /// The status word the kernels of the last chunk left (0: no fault); the gate reads it.
    #[cfg(test)]
    pub(crate) fn status_word(&self) -> Result<u32, EngError> {
        let mut bytes = [0_u8; 4];
        self.params
            .read_at(&self.stream, OFFSET_STATUS, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// The `len` f32 attention rows of the last mixer call, every query head back to back.
    #[cfg(test)]
    pub(crate) fn attended_rows(&self, len: usize) -> Result<Vec<f32>, EngError> {
        let mut bytes = vec![0_u8; len * 4];
        self.attended.read_at(&self.stream, 0, &mut bytes)?;
        Ok(f32_values(&bytes))
    }

    #[cfg(test)]
    pub(crate) fn physical_attention_count(&self) -> usize {
        self.rings.len()
    }

    #[cfg(test)]
    pub(crate) fn kv_prefix(&self) -> usize {
        self.kv_prefix
    }

    #[cfg(test)]
    pub(crate) fn set_attn_split(&self, on: bool) {
        self.attn_split_on.set(on && self.attn_part.is_some());
    }

    #[cfg(test)]
    pub(crate) fn attn_splits(&self) -> usize {
        if self.attn_split_on.get() && !self.exact.get() {
            self.attn_splits
        } else {
            1
        }
    }

    #[cfg(test)]
    pub(crate) fn set_wide_prefill(&self, on: bool) {
        if let Some(wide) = &self.wide_prefill {
            wide.set_on(on);
        }
    }

    #[cfg(test)]
    pub(crate) fn wide_prefill_launches(&self) -> u64 {
        self.wide_prefill.as_ref().map_or(0, |w| w.launches())
    }

    #[cfg(test)]
    pub(crate) fn set_decode_graph(&self, on: bool) {
        self.decode_graph_on.set(on);
    }

    #[cfg(test)]
    pub(crate) fn decode_graph_replays(&self) -> u64 {
        self.decode_graph_replays.get()
    }

    #[cfg(test)]
    pub(crate) fn decode_graph_recorded(&self) -> usize {
        let table = self.decode_graph.take();
        let count = table.as_ref().map_or(0, ReplayTable::recorded_count);
        self.decode_graph.set(table);
        count
    }

    fn record_trace(&self) -> Result<(), EngError> {
        let mut trace = self.trace.borrow_mut();
        let Some((rows, outputs)) = trace.as_mut() else {
            return Ok(());
        };
        let mut bytes = vec![0_u8; *rows * self.geometry.hidden * 4];
        self.core.resid[self.core.cur.get()].read_at(&self.stream, 0, &mut bytes)?;
        outputs.push(f32_values(&bytes));
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn slot_kv_bytes(&self, slot: usize) -> Result<(Vec<u8>, Vec<u8>), EngError> {
        let key = self.state.key_buffer(slot)?;
        let value = self
            .state
            .value_buffer(slot)?
            .ok_or_else(|| EngError::Backend {
                operation: "gemma4 step",
                message: format!("{FAMILY}: attention slot {slot} has no value plane"),
            })?;
        let mut kb = vec![0_u8; key.bytes()];
        let mut vb = vec![0_u8; value.bytes()];
        key.read_at(&self.stream, 0, &mut kb)?;
        value.read_at(&self.stream, 0, &mut vb)?;
        Ok((kb, vb))
    }
}

impl Model for GemmaStep {
    fn family(&self) -> &'static str {
        self.family
    }

    fn layers(&self) -> &[Layer] {
        &self.recipe
    }

    fn io(&self, exact: bool) -> StepIo<'_, Cuda> {
        self.step_io(exact)
    }

    fn exact(&self, _n: usize) -> bool {
        self.exact.get()
    }

    fn core(&self) -> &Core {
        &self.core
    }

    fn state(&self) -> &State {
        &self.state
    }

    fn hidden(&self) -> usize {
        self.geometry.hidden
    }

    fn eps(&self) -> f32 {
        self.geometry.eps
    }

    fn begin(&self, _n: usize) -> Result<(), EngError> {
        self.ctx
            .step_begin(&self.stream, self.params.range(0, STEP_PARAMS_BYTES)?)
    }

    fn embed_scale(&self) -> f32 {
        (self.geometry.hidden as f32).sqrt()
    }

    fn scalar(&self, name: &str) -> Result<f32, EngError> {
        self.scales.get(name).copied().ok_or_else(|| {
            EngError::BadRequest(format!("{}: no layer output scale {name}", self.family))
        })
    }

    fn dense(&self, n: usize) -> Result<(ffn::Join, ffn::Scratch<'_>), EngError> {
        Ok((
            ffn::Join::GeluTanh,
            ffn::Scratch::packed(
                &self.gate,
                &self.up,
                (n, self.geometry.ffn),
                Rows::both(&self.act_q8, &self.act),
            )?,
        ))
    }

    fn qknorm(&self, visit: usize, slot: usize, n: usize, p0: usize) -> Result<(), EngError> {
        self.attend(visit, slot, n, p0)
    }

    fn enter(&self, visit: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        if visit == 0
            && let Some(ple) = &self.ple
        {
            let io = self.step_io(self.exact.get());
            ple.begin_chunk(
                &io,
                &self.core.resid[self.core.cur.get()],
                &self.core.normed_q8,
                n,
            )?;
        }
        Ok(())
    }

    fn input_rows(&self, visit: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        let Some(ple) = &self.ple else {
            return Ok(());
        };
        let io = self.step_io(self.exact.get());
        let output_scale = self.scalar(&format!("blk.{visit}.layer_output_scale.weight"))?;
        ple.apply_layer(
            &io,
            visit,
            n,
            &self.core,
            self.params.range(OFFSET_STATUS, 4)?,
            output_scale,
        )?;
        self.record_trace()
    }

    fn tap(&self, _visit: usize, half: Half, stage: Stage) -> Result<(), EngError> {
        if self.ple.is_none() && half == Half::Forward && stage == Stage::Apply {
            self.record_trace()?;
        }
        Ok(())
    }
}

/// [`DeviceStep`] over a [`GemmaStep`]: the rows of the embedding table `E` at the token ids.
pub(crate) type GemmaDeviceStep<E> = RowsDeviceStep<GemmaStep, E>;

/// What the shared device step needs from this step.
impl crate::family::step::device_step::RowsStep for GemmaStep {
    const OPERATION: &'static str = "gemma4 step";

    fn family(&self) -> &'static str {
        self.family
    }

    fn chunk_rows(&self) -> usize {
        CHUNK
    }

    fn hidden(&self) -> usize {
        self.geometry.hidden
    }

    fn vocab(&self) -> usize {
        self.geometry.vocab
    }

    fn run(&mut self, rows: &[f32], pos0: usize) -> Result<(), EngError> {
        GemmaStep::run(self, rows, pos0)
    }

    fn run_tokens(&mut self, tokens: &[u32], rows: &[f32], pos0: usize) -> Result<(), EngError> {
        GemmaStep::run_tokens(self, tokens, rows, pos0)
    }

    fn run_tokens_no_logits(
        &mut self,
        tokens: &[u32],
        rows: &[f32],
        pos0: usize,
    ) -> Result<(), EngError> {
        GemmaStep::run_tokens_no_logits(self, tokens, rows, pos0)
    }

    fn run_ids(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        GemmaStep::run_token_ids(self, tokens, pos0)
    }

    fn run_ids_no_logits(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        GemmaStep::run_token_ids_no_logits(self, tokens, pos0)
    }

    fn head_row(&self, row: usize) -> Result<(), EngError> {
        GemmaStep::head_row(self, row)
    }

    fn check_status(&self) -> Result<(), EngError> {
        GemmaStep::check_status(self)
    }

    fn ctx(&self) -> &Rc<CudaContext> {
        &self.ctx
    }

    fn stream(&self) -> &DeviceStream {
        &self.stream
    }

    fn core(&self) -> &Core {
        &self.core
    }

    fn state(&self) -> &State {
        &self.state
    }
}
