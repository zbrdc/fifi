//! The Raon-1 forward pass on one CUDA device.
//!
//! The stack is composed from the shared GGUF resident kernels (`matvec_q` and `matvec_expert`
//! over the file's own blocks, the F16 `dense_gemv`, `moe_combine`) and the row operations of
//! `kernels::cuda::resident::block_ops` (mixed residual, short convolution, delta-rule scan,
//! latent attention, SiTU, biased router). Every operation works on a chunk of token rows, so
//! prefill and decode share one path: a chunk of `n` tokens runs layer by layer, and decode is
//! the chunk of one. Quantized dense projections take up to 8 activation rows per launch and
//! larger chunks take the batched product; the routed experts run per token up to 8 rows and as
//! grouped products, one per expert stack, above that.
//!
//! The embedding table is gathered on the device when free memory admits and broadcast into the
//! four residual streams, falling back to host dequantization otherwise. The latent keys of the
//! seven attention layers are kept as f16 rows of 576 values; the delta-rule state and the
//! convolution history of the other eighteen layers are f32.

use std::cell::{Cell, RefCell};
use std::path::Path;
use std::sync::Arc;

use super::reference::{Hyper, hyper};
use super::{RAON_1_MINI_PREVIEW, Raon1Model, Raon1Spec, open_raon_1_mini_preview};
use crate::EngError;
use crate::family::kv_disk::RecurrenceDescriptor;
use crate::family::kv_format::{KvFormat, KvRowShape};
use crate::family::mem::DEVICE;
use crate::family::mem::moe_evict::{
    MemoryPressureDemand, MoeEvictConfig, MoeEvictQualificationEnvelope, MoeEvictReport,
    MoeEvictStructuralProfile,
};
use crate::family::mem::moe_heat::{MoeHeatGeometry, MoeHeatReport};
use crate::family::project::cuda::{
    BorrowedLoader, CudaWeight, CudaWeights, LoadOptions, Reserve, WeightLayout, served_admission,
};
use crate::family::scoring::CompactRow;
use crate::family::session::Kept;
use crate::family::step::attend::{Scoring, latent};
use crate::family::step::expert_store::CompactedExpertStore;
use crate::family::step::layout::{
    AttentionSpec, PositionEncoding, RecurrentKind, StepStateLayout,
};
use crate::family::step::moe_heat_gpu::{StepMoeHeat, routed_visit_map_and_expert_bytes};
use crate::family::step::progressive_kv::{self as prog_kv, StepProgressiveKvCoordinator};
use crate::family::step::recipe::{
    Forward, Layer, Mixer, Model, Site, Stage as WalkStage, Walk, attention_slots,
    layer_visit_report, looped_visits, number_slots,
};
use crate::family::step::replay::Replay;
use crate::family::step::rows::{Map, Rows, StepIo};
use crate::family::step::scratch::{self, Core, Count, OnDevice, PhasedAlloc, Widths, Zeroed};
use crate::family::step::snapshot::{SnapshotShape, StateSnapshot};
use crate::family::step::state::{AsyncSnapshotImport, AsyncStageOwner, SnapshotStage, State};
use crate::family::step::stepper::{
    ShortlistIo, WholeStackExpertResidency, check_compact_batch_tokens,
    ensure_whole_stack_experts_exclusive, score_step_multistream_head_rows,
    validate_whole_stack_host_mapped_bytes, whole_stack_routed_expert_residency,
};
use crate::family::step::tail::{Tail, f32_bytes, f32_values, read_logits_row};
use crate::family::step::walk::{self, ChunkStep, Half};
use crate::family::step::{delta, ffn, head, keep, moe, site};
use crate::kernels::cuda::resident::block_ops::{BlockOp, MLA_GROUP};
use crate::kernels::cuda::resident::embed::EmbedTable;
use crate::kernels::cuda::resident::step_params::{OFFSET_POS, STEP_PARAMS_BYTES, StepParams};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream};
use crate::sched::job::LayerVisitReport;
use crate::weights::GgufType;
use crate::weights::dequantize;

/// Token rows per chunk: the scratch is sized for this many.
pub(crate) const CHUNK: usize = 1024;

// The geometry of the checkpoint this device path serves, read from its spec (the opener pins
// the same fields against the GGUF header). The kernels of `block_ops` fix the head width, the
// latent rank and the rope width; `geometry_check` refuses a spec outside them by name.
const SPEC: Raon1Spec = RAON_1_MINI_PREVIEW;
const HIDDEN: usize = SPEC.hidden as usize;
const STREAMS: usize = SPEC.streams as usize;
const HEADS: usize = SPEC.heads as usize;
const HEAD_DIM: usize = SPEC.head_dim as usize;
const WIDTH: usize = HEADS * HEAD_DIM;
const RANK: usize = SPEC.kv_latent as usize;
const ROPE: usize = (SPEC.kv_a_width - SPEC.kv_latent) as usize;
const MLA_ROW: usize = RANK + ROPE;
const Q_NOPE: usize = SPEC.k_head as usize;
const Q_ROW: usize = Q_NOPE + ROPE;
const Q_LORA: usize = SPEC.q_lora as usize;
const EXPERTS: usize = SPEC.experts as usize;
const USED: usize = SPEC.experts_used as usize;
const MOE_INTER: usize = SPEC.moe_inter as usize;
const DENSE_INTER: usize = SPEC.dense_inter as usize;
const TIME_RANK: usize = SPEC.time_step_rank as usize;
const CONV_TAPS: usize = SPEC.conv_kernel as usize - 1;
// The row operations fix these widths: a spec outside them does not build.
const _: () = assert!(
    HEAD_DIM == 128
        && RANK == 512
        && ROPE == 64
        && Q_NOPE == 128
        && STREAMS == 4
        && HEADS.is_multiple_of(8)
);

/// The widths of a delta-rule layer.
const DELTA: delta::Dims = delta::Dims {
    key_heads: HEADS,
    key_dim: HEAD_DIM,
    value_heads: HEADS,
    value_dim: HEAD_DIM,
    conv_kernel: SPEC.conv_kernel as usize,
    conv_dim: 3 * WIDTH,
};

/// The widths of a routed block.
const MOE: moe::Dims = moe::Dims {
    hidden: HIDDEN,
    inner: MOE_INTER,
    experts: EXPERTS,
    used: USED,
    gated_shared: false,
};

/// The three convolutions of a delta-rule layer in the order of their columns, and the name
/// their joined taps take in the derived tensors.
const CONVS: [&str; 3] = ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"];
const CONV: &str = "ssm_conv1d.weight";
/// Bytes of KV cache per position: seven attention layers of 576 f16 values.
/// Token-dependent attention state of one position: every attention visit holds one F16 MLA
/// latent row, and a looped core holds one per pass.
fn kv_bytes_per_position(layers: &[Layer]) -> u64 {
    layers
        .iter()
        .filter(|layer| matches!(layer.mixer, Mixer::Attend { .. }))
        .count() as u64
        * MLA_ROW as u64
        * 2
}
/// Smallest context a start accepts.
const MIN_CONTEXT: usize = 2048;
/// The model's trained context.
const MAX_CONTEXT: usize = 262_144;
/// Opt-in NoPE MLA extended context ceiling (`FIFI_RAON_MAX_CONTEXT`, default off).
const EXTENDED_MAX_CONTEXT: usize = 524_288;

fn parse_max_context(raw: &str) -> Result<usize, EngError> {
    let val = raw.trim().parse::<usize>().map_err(|_| {
        EngError::BadRequest(format!(
            "FIFI_RAON_MAX_CONTEXT={raw:?} is not a valid integer"
        ))
    })?;
    if !(MIN_CONTEXT..=EXTENDED_MAX_CONTEXT).contains(&val) || !val.is_multiple_of(256) {
        return Err(EngError::BadRequest(format!(
            "FIFI_RAON_MAX_CONTEXT={val} must be a multiple of 256 in {MIN_CONTEXT}..={EXTENDED_MAX_CONTEXT}"
        )));
    }
    Ok(val)
}

fn planned_max_context() -> Result<usize, EngError> {
    let Some(raw) = std::env::var_os("FIFI_RAON_MAX_CONTEXT") else {
        return Ok(MAX_CONTEXT);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| EngError::BadRequest("FIFI_RAON_MAX_CONTEXT must be UTF-8".into()))?;
    parse_max_context(text)
}

use super::{LOOP_CORE, planned_loop_passes};

/// Diagnostic opt-in for unranked cold-boot expert eviction solely to fit `token_embd.weight`
/// for CUDA Graph replay (`FIFI_RAON_MOE_EVICT_COLD_BOOT_EMBED=1`, default off).
/// Disabled by default because RTX 3090 qualification proved unranked cold-boot misses (+6 ms/tok)
/// outweigh CUDA Graph savings (~1 ms/tok) before heat information is available.
const ENV_RAON_COLD_BOOT_EMBED: &str = "FIFI_RAON_MOE_EVICT_COLD_BOOT_EMBED";

fn parse_cold_boot_embed_env(raw: Option<&str>) -> Result<bool, EngError> {
    Ok(prog_kv::parse_tristate_switch(ENV_RAON_COLD_BOOT_EMBED, raw)?.unwrap_or(false))
}

fn raon_cold_boot_embed_enabled() -> Result<bool, EngError> {
    let raw = match std::env::var(ENV_RAON_COLD_BOOT_EMBED) {
        Ok(v) => Some(v),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(EngError::BadRequest(format!(
                "{ENV_RAON_COLD_BOOT_EMBED} must be valid UTF-8"
            )));
        }
    };
    parse_cold_boot_embed_env(raw.as_deref())
}

/// The recipe entry of layer `layer`.
fn layer_recipe(spec: Raon1Spec, hy: &Hyper, layer: usize) -> Layer {
    let latent = spec.mla_layers.contains(&layer);
    let ordinal = (0..layer)
        .filter(|l| spec.mla_layers.contains(l) == latent)
        .count();
    let n = |suffix: &str| format!("blk.{layer}.{suffix}");
    let three =
        |stem: &str, tail: &str| ["gate", "up", "down"].map(|t| n(&format!("{stem}{t}{tail}")));
    let site = |name: &str| ["fn", "base", "scale"].map(|t| n(&format!("hc_{name}_{t}.weight")));
    let mixer = if latent {
        Mixer::Attend {
            slot: ordinal,
            scoring: Scoring::Latent(Box::new(latent::Names {
                query_low: n("attn_q_a.weight"),
                query_norm: n("attn_q_a_norm.weight"),
                query: n("attn_q_b.weight"),
                latent: n("attn_kv_a_mqa.weight"),
                latent_norm: n("attn_kv_a_norm.weight"),
                gate: n("attn_gate.weight"),
                out: n("attn_output.weight"),
            })),
        }
    } else {
        Mixer::Delta {
            slot: ordinal,
            names: Box::new(delta::DeltaNames {
                rule: delta::RuleNames::Channels {
                    inputs: ["attn_q", "attn_k", "attn_v", "ssm_g"]
                        .map(|t| n(&format!("{t}.weight"))),
                    decay_a: n("ssm_f_a.weight"),
                    decay_b: n("ssm_f_b.weight"),
                    rank: TIME_RANK,
                    beta: n("ssm_beta.weight"),
                    delta: n("ssm_rda.weight"),
                    lower_bound: hy.gate_lower_bound,
                    norm_eps: hy.norm_eps,
                },
                out: n("attn_output.weight"),
                conv: n(CONV),
                a: n("ssm_a"),
                dt_bias: n("ssm_dt.bias"),
                norm: n("ssm_norm.weight"),
            }),
        }
    };
    let forward = if layer >= spec.leading_dense {
        Forward::Routed(moe::Names {
            router: n("ffn_gate_inp.weight"),
            rule: moe::Router::Sigmoid {
                bias: Some(n("exp_probs_b.bias")),
                rule: moe::SigmoidRule::Device,
            },
            stacks: three("ffn_", "_exps.weight"),
            shared: three("ffn_", "_shexp.weight"),
        })
    } else {
        Forward::Dense(three("ffn_", ".weight"))
    };
    Layer {
        norms: [n("attn_norm.weight"), n("ffn_norm.weight")].map(Some),
        site: Site::Mixed {
            halves: [site("attn"), site("ffn")],
        },
        mixer,
        forward,
    }
}

/// The per-layer f32 factors of the absorbed attention, dequantized once at load.
struct MlaFactors {
    wk_b: DeviceBuffer,
    wv_b: DeviceBuffer,
}

/// The scratch of one chunk, allocated once at load.
struct Scratch<B = DeviceBuffer> {
    core: Core<B>,
    moe: moe::Scratch<B>,
    /// The mean of the streams of the row the head reads.
    head: B,
    branch: B,
    post: B,
    comb: B,
    scan_decay: B,
    scan_proj: B,
    g1: B,
    g2: B,
    fa: B,
    beta: B,
    delta: B,
    qa: B,
    q8_qa: B,
    qb: B,
    kv: B,
    qeff: B,
    part: B,
    mix: B,
    mla_out: B,
    ffn_gate: B,
    ffn_up: B,
    q8_ffn: B,
    mla_gated: B,
    act_ffn: B,
}

impl Scratch {
    fn ffn_scratch<'a>(
        &'a self,
        n: usize,
        width: usize,
        act: Rows<'a>,
    ) -> Result<ffn::Scratch<'a>, EngError> {
        ffn::Scratch::packed(&self.ffn_gate, &self.ffn_up, (n, width), act)
    }

    fn cur_rows(&self) -> Rows<'_> {
        self.core.normed_rows()
    }
}

/// One pooled sequence's carried Raon-1 device state (18 DeltaNet recurrent buffers, 7 single-plane
/// F16 MLA caches, 32-byte `StepParams`, and captured single-row CUDA graphs).
pub(crate) struct Raon1Part {
    // Declaration order is drop order: recorded graphs drop before the state and params buffers
    // whose device addresses they bake in.
    decode_replay: Replay<usize>,
    tail_replay: Replay<usize>,
    tail_vocab: usize,
    /// Expert-store generation when this part's graphs were recorded.
    graph_generation: u64,
    state: State,
    params: DeviceBuffer,
    cells: usize,
    pub(crate) fed: usize,
    pub(crate) failed: bool,
}

impl Raon1Part {
    /// Materialized `(GlobalKv, SlidingWindowKv)` bytes of this part at `materialized_rows`.
    pub(crate) fn category_occupied_bytes(&self, materialized_rows: usize) -> Option<(u64, u64)> {
        Some((
            self.state.global_kv_occupied_bytes(materialized_rows)?,
            self.state.sliding_kv_occupied_bytes(materialized_rows)?,
        ))
    }

    /// Physical device category backing `(GlobalKv, SlidingWindowKv, RecurrentState)`.
    pub(crate) fn category_backed_bytes(&self) -> (u64, u64, u64) {
        self.state.category_backed_bytes()
    }

    /// Allocated MLA latent cache rows held by this sequence part.
    pub(crate) fn cells(&self) -> usize {
        self.cells
    }

    /// Logical positions consumed by this sequence part.
    pub(crate) fn fed(&self) -> usize {
        self.fed
    }

    /// Drops recorded single-token CUDA graphs owned by this inactive sequence part.
    pub(crate) fn invalidate_graphs(&mut self) {
        self.decode_replay = Replay::default();
        self.tail_replay = Replay::default();
    }
}

pub(crate) struct Raon1Device {
    /// This device's accounting publication point; see `AccountingSlot`.
    accounting: crate::family::mem::accounting_report::AccountingSlot,
    // Recorded graphs drop before any buffer or context they reference.
    decode_replay: Replay<usize>,
    tail_replay: Replay<usize>,
    tail_vocab: usize,
    /// Expert-store generation when the active part's graphs were recorded.
    active_graph_generation: u64,
    /// Monotonic generation bumped whenever `expert_store` compacts or restores any bank.
    expert_generation: u64,
    /// Boxed so the address the allocation sampler binds stays valid for this device's life.
    ctx: Box<CudaContext>,
    stream: DeviceStream,
    /// Shared lazily allocated 16 MiB double-buffered pinned host stage, copy stream, and fence.
    stage_owner: AsyncStageOwner,
    weights: CudaWeights,
    /// Whole-stack host-mapped routed expert residency recorded by [`DeviceStepper`] onto its
    /// shared ledger when neither a tiered expert store nor VMM owns the same bytes.
    whole_stack_expert_residency: Option<WholeStackExpertResidency>,
    /// Shared ledger bound by [`DeviceStepper`], read by the accounting emitter when whole-stack
    /// host-mapped experts make the ledger's non-device rows authoritative for this device.
    accounting_ledger: RefCell<Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>>>,
    model: Raon1Model,
    spec: Raon1Spec,
    hy: Hyper,
    layers: Vec<Layer>,
    /// The walk `layers` realizes, pinned for the device's lifetime (one session state).
    recurrence: RecurrenceDescriptor,
    mla: Vec<MlaFactors>,
    /// The physical MLA layer behind each of the walk's attention slots.
    mla_of_slot: Vec<usize>,
    /// The joined taps of the `[q | k | v]` convolution of every delta-rule layer, by name.
    derived: CudaWeights,
    sc: Scratch,
    /// Delta-rule rings/records and `[mla layers]` single-plane `[cells][576]` f16 latent caches.
    state: State,
    params: DeviceBuffer,
    tail: Option<Tail>,
    cells: usize,
    /// Maximum positions one sequence may grow to (equals `cells` in single-session mode).
    ceiling: usize,
    /// Upper bound on single-session ceiling when elastic MoE eviction expands the KV pool.
    trained_ceiling: usize,
    vocab: usize,
    trace: RefCell<Option<Vec<Stage>>>,
    /// Rows of the chunk being walked, for the trace.
    rows: Cell<usize>,
    /// Every product on the decoding routes over f32 rows: the reference of an accuracy run.
    exact: Cell<bool>,
    /// True only while recording or running a graph-captured 1-row step reading `StepParams`.
    step_pos: Cell<bool>,
    /// Opt-in routed-MoE working-set heat observer (`FIFI_MOE_HEAT_TELEMETRY=exact|gpu|compare`).
    moe_heat: Option<StepMoeHeat>,
    /// Opt-in physical routed-MoE expert store & cost-bounded eviction controller (`FIFI_MOE_EVICT=1`).
    expert_store: Option<CompactedExpertStore>,
    /// Net VRAM bytes reserved by cold-boot eviction to keep `token_embd.weight` resident (excluded
    /// from pooled slack restoration so idle cycles never erode startup headroom or thrash).
    cold_boot_reserved_bytes: u64,
    /// Maps layer index -> dense routed-layer index `[0..routed_layers)` for `moe_heat`/`expert_store`.
    visit_to_routed: Vec<Option<usize>>,
    /// True while inside single-token decode so `moe_heat` separates decode from prefill heat.
    moe_heat_is_decode: Cell<bool>,
    /// True when loaded for dynamic pooled multi-session serving (`initial_cells <= ceiling`).
    pooled: bool,
    /// True when hardware and actual post-weight VRAM admission qualify Raon-1 for scoped
    /// automatic `Pooled + Auto + R5` defaults without reducing the single-session ceiling.
    auto_park_qualified: bool,
}

impl Drop for Raon1Device {
    fn drop(&mut self) {
        // A cancelled or terminated device must not leave an actionable report behind.
        self.accounting.invalidate();
        // While the context is still bound, this record has the cache-adjusted pair.
        crate::family::mem::alloc_sampler::sample("raon1_shutdown");
        // Runs before the fields drop, so the sampler never keeps this context's address.
        crate::family::mem::alloc_sampler::unbind_context(&self.ctx);
    }
}

/// Session-pooling load mode requested by the Raon-1 serving entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RaonLoadMode {
    ForceSerial,
    ForcePooled,
    Auto,
}

/// One named stage of a traced feed.
pub(crate) type Stage = (String, Vec<f32>);

pub(crate) use crate::family::step::walk::HeadRows;

impl Raon1Device {
    /// This device's accounting publication point, for the owner thread to publish into.
    /// Physical device category backing `(GlobalKv, SlidingWindowKv, RecurrentState)`.
    pub(crate) fn category_backed_bytes(&self) -> (u64, u64, u64) {
        self.state.category_backed_bytes()
    }

    /// Materialized `(GlobalKv, SlidingWindowKv)` bytes at `materialized_rows`.
    pub(crate) fn category_occupied_bytes(&self, materialized_rows: usize) -> Option<(u64, u64)> {
        Some((
            self.state.global_kv_occupied_bytes(materialized_rows)?,
            self.state.sliding_kv_occupied_bytes(materialized_rows)?,
        ))
    }

    pub(crate) fn accounting_slot(&self) -> crate::family::mem::accounting_report::AccountingSlot {
        self.accounting.clone()
    }

    /// Publish what this device can prove at an owner-thread lifecycle boundary: the bytes its
    /// carried state backs, by category. Occupancy and liveness stay absent — this device does
    /// not track materialized rows, and it cannot show that every row belongs to the running
    /// execution — so the parent keeps its conservative commitment for them rather than reading
    /// an absent figure as zero.
    pub(crate) fn publish_accounting(&self) -> bool {
        use crate::family::mem::resource_ledger::ResourceCategory;
        let (global_kv, sliding_window_kv, recurrent_state) = self.state.category_backed_bytes();
        let rows = [
            (ResourceCategory::GlobalKv, global_kv),
            (ResourceCategory::SlidingWindowKv, sliding_window_kv),
            (ResourceCategory::RecurrentState, recurrent_state),
        ];
        let bound = self.accounting_ledger.borrow();
        if self.whole_stack_expert_residency.is_some() && bound.is_some() {
            return self.accounting.publish_backing_rows_with_ledger(
                self.state.backing_generation(),
                &rows,
                bound.as_deref(),
            );
        }
        drop(bound);
        self.accounting
            .publish_backing_rows(self.state.backing_generation(), &rows)
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn plan_demand_summary(
        spec: Raon1Spec,
        hy: &Hyper,
        fixup_bytes: usize,
    ) -> Result<(usize, Vec<Layer>, Vec<usize>, [u64; 3]), EngError> {
        let passes = planned_loop_passes()?;
        let visits = looped_visits(spec.layers, LOOP_CORE.0..=LOOP_CORE.1, passes)?;
        let mla_of_slot = attention_slots(&visits, spec.mla_layers);
        let mut layers: Vec<Layer> = visits
            .into_iter()
            .map(|v| layer_recipe(spec, hy, v.layer))
            .collect();
        number_slots(&mut layers);
        let kv = kv_bytes_per_position(&layers);
        let mla = (spec.mla_layers.len() * 2 * HEADS * RANK * HEAD_DIM * 4) as u64;
        let scratch_bytes = scratch::plan(|a| scratch(a, spec.vocab as usize, fixup_bytes))?;
        let work = mla + scratch_bytes + state_bytes(&layers)?;
        Ok((passes, layers, mla_of_slot, [kv, work, scratch_bytes]))
    }

    /// Opens the GGUF at `path` strictly and loads it onto the device. `context_limit` caps the
    /// positions the cache holds; `None` takes what the free device memory admits, up to the
    /// model's trained context. `announce` receives the planned context before the weights upload.
    #[cfg(test)]
    pub(crate) fn load(
        path: &Path,
        context_limit: Option<usize>,
        announce: &mut dyn FnMut(usize),
    ) -> Result<Self, EngError> {
        Self::load_with_mode(path, context_limit, RaonLoadMode::ForceSerial, announce)
    }

    /// Like [`Self::load`], reserving the planned `ceiling` cell budget while allocating only
    /// `INITIAL_CELLS` on the initial idle part so pooled sessions lease VRAM dynamically.
    #[cfg(test)]
    pub(crate) fn load_pooled(
        path: &Path,
        context_limit: Option<usize>,
        announce: &mut dyn FnMut(usize),
    ) -> Result<Self, EngError> {
        Self::load_with_mode(path, context_limit, RaonLoadMode::ForcePooled, announce)
    }

    /// Loads Raon-1 once under `mode`, evaluating hardware and post-weight VRAM headroom before
    /// sizing the initial KV state so `Auto` never reloads weights or shrinks single-session
    /// context.
    pub(crate) fn load_with_mode(
        path: &Path,
        context_limit: Option<usize>,
        mode: RaonLoadMode,
        announce: &mut dyn FnMut(usize),
    ) -> Result<Self, EngError> {
        crate::family::mem::alloc_sampler::phase("load");
        let profile_on = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
        let t_start = std::time::Instant::now();
        let t_open = std::time::Instant::now();
        let model = open_raon_1_mini_preview(path, None)?;
        let spec = model.spec();
        let hy = hyper(&model, spec)?;
        if !hy.weights_norm {
            return Err(EngError::Checkpoint(
                "raon1: the shared router normalizes the selected weights; expert_weights_norm is false in this file"
                    .into(),
            ));
        }
        let gguf_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
        let vocab = spec.vocab as usize;
        let t_ctx = std::time::Instant::now();
        let ctx = Box::new(CudaContext::with_admission(&served_admission())?);
        let binding = crate::family::mem::alloc_sampler::bind_context(&ctx);
        crate::family::mem::alloc_sampler::sample("raon1_context");
        let stream = ctx.stream()?;
        let cuda_ctx_ms = t_ctx.elapsed().as_secs_f64() * 1e3;
        let fixup = ctx.gemm_q_fixup_bytes()?;
        let (passes, layers, mla_of_slot, [kv_per_position, work_base, scratch_bytes]) =
            Self::plan_demand_summary(spec, &hy, fixup)?;
        let state_and_margin = work_base + DEVICE.raon_headroom;
        let recurrence = RecurrenceDescriptor {
            passes,
            core: LOOP_CORE,
            adapter: String::new(),
        };
        let names: Vec<String> = spec
            .inventory()
            .into_iter()
            .map(|e| e.name)
            .filter(|n| {
                n != "token_embd.weight"
                    && !n.ends_with("attn_k_b.weight")
                    && !n.ends_with("attn_v_b.weight")
                    && !CONVS.iter().any(|c| n.ends_with(&format!("{c}.weight")))
            })
            .collect();
        let dense = crate::family::step::recipe::dense_tensors(&layers, Some("output.weight"));
        let dense_refs: Vec<&str> = dense.iter().map(String::as_str).collect();
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let tensors = crate::family::project::cuda::native_load_bytes_with_dense(
            model.weights(),
            &name_refs,
            &dense_refs,
        )?;
        let evict_cfg = MoeEvictConfig::from_env()?;
        let cold_boot_embed = raon_cold_boot_embed_enabled()?;
        let target_kv = context_limit.unwrap_or(MIN_CONTEXT).max(MIN_CONTEXT) as u64;
        let free_boot = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
        let fits_boot = tensors
            .saturating_add(state_and_margin)
            .saturating_add(target_kv.saturating_mul(kv_per_position))
            <= free_boot;
        let evict_cfg = evict_cfg.resolve_for_cuda_path(
            &ctx,
            MoeEvictStructuralProfile::raon_routed_step(
                spec.layers.saturating_sub(spec.leading_dense),
                spec.experts as usize,
                spec.experts_used as usize,
                mode != RaonLoadMode::ForceSerial,
            ),
            MoeEvictQualificationEnvelope::Unqualified,
            fits_boot,
            false,
        )?;
        let (load_names, fixed, routed_bytes, host_expert_bytes) =
            crate::family::step::expert_store::plan_or_filter_routed_load(
                "raon1",
                &ctx,
                model.weights(),
                &layers,
                &name_refs,
                &dense_refs,
                &[],
                evict_cfg.enabled,
                tensors,
                state_and_margin,
                kv_per_position,
                target_kv,
                &["FIFI_HOST_EXPERT_BYTES"],
            )?;
        let free = u64::try_from(ctx.memory_info()?.free).unwrap_or(u64::MAX);
        let max_context = planned_max_context()?;
        let logical_max = context_limit.map_or(max_context, |req| req.min(max_context));
        let (prog_active, prog_trained, prog_req) =
            prog_kv::initial_budget_for_progressive_kv(context_limit, max_context)?;
        let (plan_trained, plan_requested) = if mode != RaonLoadMode::ForceSerial {
            (prog_trained, prog_req)
        } else {
            (max_context, context_limit)
        };
        let cells = crate::family::engine_announce::plan_context(
            "raon1",
            crate::family::engine_announce::ContextBudget {
                free,
                fixed,
                per_position: kv_per_position,
                trained: plan_trained,
                requested: plan_requested,
                floor: MIN_CONTEXT,
                align: 256,
            },
        )?;
        announce(cells);
        let reserve = Reserve {
            kv_cache: cells as u64 * kv_per_position,
            work: work_base + routed_bytes,
            headroom: DEVICE.raon_headroom,
        };
        let t_weights = std::time::Instant::now();
        let loader = BorrowedLoader::new(&ctx)?;
        let weights = loader.load_sliced_dense(
            model.weights(),
            &load_names,
            &dense_refs,
            &[],
            LoadOptions {
                reserve,
                drop_page_cache: None,
                layout: WeightLayout::Native,
            },
            &[],
            host_expert_bytes,
        )?;
        crate::family::mem::alloc_sampler::sample("raon1_weights");
        let mut expert_store = if evict_cfg.enabled {
            let situ_join = ffn::Join::Situ {
                beta: hy.situ_beta,
                linear_beta: hy.situ_linear_beta,
            };
            let store = CompactedExpertStore::from_gguf_with_join(
                &ctx,
                model.weights_arc(),
                Some(path),
                &layers,
                MOE,
                situ_join,
                CHUNK,
                kv_per_position,
                evict_cfg,
            )?;
            crate::family::mem::alloc_sampler::sample("raon1_expert_store");
            eprintln!(
                "raon1 cuda: moe_evict armed (source={}, policy={} [{}], async_stage={}, layers={}, decode_budget={:.0} us/tok, prefill_budget={} MiB/1K, max_pct={}%, max_layers_pct={}%)",
                evict_cfg.resolution_source(),
                evict_cfg.policy.as_str(),
                evict_cfg.policy_resolution_source(),
                evict_cfg.async_cold_staging,
                store.routed_layer_count(),
                evict_cfg.decode_reload_budget_us_per_token,
                evict_cfg.prefill_pcie_budget_bytes_per_k_tokens >> 20,
                evict_cfg.max_evict_pct,
                evict_cfg.max_evicted_layers_pct,
            );
            Some(store)
        } else {
            None
        };
        let weights_upload_ms = t_weights.elapsed().as_secs_f64() * 1e3;
        let t_mla = std::time::Instant::now();
        let mut mla = Vec::new();
        for &layer in spec.mla_layers {
            let upload = |name: &str| -> Result<DeviceBuffer, EngError> {
                ctx.upload(&f32_bytes(&model.read_f32(&format!("blk.{layer}.{name}"))?))
            };
            mla.push(MlaFactors {
                wk_b: upload("attn_k_b.weight")?,
                wv_b: upload("attn_v_b.weight")?,
            });
        }
        crate::family::mem::alloc_sampler::sample("raon1_mla_factors");
        let mut conv = Vec::new();
        for layer in (0..spec.layers).filter(|layer| !spec.mla_layers.contains(layer)) {
            let mut taps = Vec::with_capacity(3 * WIDTH * SPEC.conv_kernel as usize);
            for name in CONVS {
                taps.extend(model.read_f32(&format!("blk.{layer}.{name}.weight"))?);
            }
            conv.push(CudaWeight::Raw {
                name: format!("blk.{layer}.{CONV}"),
                ty: GgufType::F32,
                buffer: ctx.upload(&f32_bytes(&taps))?,
            });
        }
        let derived = CudaWeights::from_weights(conv)?;
        let map = Map {
            family: "raon1",
            weights: &weights,
            derived: Some(&derived),
        };
        layers.iter().try_for_each(|l| {
            l.check_with_external_routed(&map, DELTA, None, expert_store.is_some())
        })?;
        let tiered_experts = expert_store.is_some();
        ensure_whole_stack_experts_exclusive(
            "raon1",
            tiered_experts,
            weights.host_mapped_bytes() as u64,
        )?;
        let whole_stack_expert_residency = if tiered_experts {
            None
        } else {
            let residency = whole_stack_routed_expert_residency(&layers, |name| {
                let weight = weights.get(name).ok_or_else(|| {
                    EngError::Checkpoint(format!("raon1: missing routed stack {name}"))
                })?;
                Ok((
                    weight.device_bytes() as u64,
                    weight.physical_device_bytes() as u64,
                    weight.host_mapped_bytes() as u64,
                ))
            })?;
            validate_whole_stack_host_mapped_bytes(
                "raon1",
                weights.host_mapped_bytes() as u64,
                residency.host_mapped_bytes,
            )?;
            (residency.host_mapped_bytes > 0).then_some(residency)
        };
        let (visit_to_routed, routed_count, expert_bytes) =
            routed_visit_map_and_expert_bytes(&layers, EXPERTS, |name| {
                if expert_store.is_some() {
                    let t = model.weights().header().tensor(name).ok_or_else(|| {
                        EngError::Checkpoint(format!("raon1: missing routed stack {name}"))
                    })?;
                    Ok(t.byte_len())
                } else {
                    Ok(map.native(name)?.bytes() as u64)
                }
            })?;
        let moe_heat = if routed_count > 0 {
            let geom = MoeHeatGeometry::with_default_granule(
                routed_count,
                EXPERTS,
                USED,
                expert_bytes,
                kv_per_position,
            );
            StepMoeHeat::from_env_or_gpu(&ctx, "raon1", geom, expert_store.is_some())?
        } else {
            None
        };
        let mla_conv_ms = t_mla.elapsed().as_secs_f64() * 1e3;
        let t_tail = std::time::Instant::now();
        crate::family::mem::alloc_sampler::sample("raon1_scratch_before");
        let sc = scratch::alloc_phased!(&ctx, |a| scratch(a, vocab, fixup))?;
        crate::family::mem::alloc_sampler::sample_with(
            "raon1_scratch_after",
            &[("scratch_plan_bytes", scratch_bytes as i64)],
        );
        let ceiling = cells;
        let auto_park_qualified = crate::family::session_park::eval_cuda_scoped_auto_pool(
            &ctx,
            "raon1",
            ceiling,
            state_bytes(&layers)?,
            kv_per_position,
            STEP_PARAMS_BYTES as u64,
            DEVICE.raon_headroom,
            mode == RaonLoadMode::Auto,
        )?;
        let pooled = match mode {
            RaonLoadMode::ForceSerial => false,
            RaonLoadMode::ForcePooled => true,
            RaonLoadMode::Auto => auto_park_qualified,
        };
        let initial_cells = if pooled {
            crate::family::cell_pool::INITIAL_CELLS.min(ceiling)
        } else {
            ceiling
        };
        let state = State::from_layout(
            &Zeroed(OnDevice(&ctx)),
            &state_layout(&layers, initial_cells)?,
        )?;
        crate::family::mem::alloc_sampler::sample("raon1_state");
        let params = ctx.allocate(STEP_PARAMS_BYTES)?;
        params.write_at(&stream, 0, &[0u8; STEP_PARAMS_BYTES])?;
        crate::family::mem::alloc_sampler::sample("raon1_tail_before");
        let mut tail = Tail::open_chunks(
            &ctx,
            model.weights(),
            "token_embd.weight",
            (vocab, HIDDEN),
            CHUNK,
        )?;
        crate::family::mem::alloc_sampler::sample_with(
            "raon1_tail_after",
            &[("tail_resident", i64::from(tail.is_some()))],
        );
        let mut cold_boot_reserved_bytes = 0u64;
        // Unranked cold-boot eviction solely to fit `token_embd.weight` (356.8 MiB) for CUDA Graph
        // replay is disabled by default: RTX 3090 qualification proved unranked cold decode misses
        // (+6 ms/tok) outweigh CUDA Graph savings (~1 ms/tok).
        if tail.is_none()
            && !cold_boot_embed
            && expert_store.is_some()
            && model
                .weights()
                .header()
                .tensor("token_embd.weight")
                .is_some_and(|t| EmbedTable::gathers(t.ggml_type()))
        {
            eprintln!(
                "raon1 cuda: moe_evict skipped unranked cold-boot eviction for token_embd.weight (CUDA Graph unlock alone regresses decode without heat; pooled={pooled})"
            );
        }
        if tail.is_none()
            && cold_boot_embed
            && let (Some(store), Some(heat)) = (expert_store.as_mut(), moe_heat.as_ref())
            && let Some(emb_tensor) = model.weights().header().tensor("token_embd.weight")
            && EmbedTable::gathers(emb_tensor.ggml_type())
        {
            let emb_bytes = emb_tensor.byte_len();
            let free_before = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
            let need = emb_bytes
                .saturating_add(DEVICE.embedding_table_reserve)
                .saturating_add(32 << 20);
            if free_before < need {
                let deficit_bytes = need - free_before;
                let boot_demand = MemoryPressureDemand {
                    deficit_bytes,
                    slack_bytes: 0,
                    prefill_active: false,
                    prefill_chunk_tokens: CHUNK,
                    allow_cold_boot: true,
                    force_restore_all: false,
                    ..Default::default()
                };
                if let Some(plan) = heat
                    .with_epoch_tracker(|tracker| store.plan(tracker, boot_demand))
                    .filter(|p| !p.is_noop() && p.resulting_net_reclaimed_bytes >= deficit_bytes)
                {
                    let applied = heat.with_epoch_tracker(|tracker| {
                        store.apply_plan(&ctx, &stream, tracker, &plan)
                    });
                    if let Some(Ok((mig, _partial))) = applied
                        && mig.evicted_delta > 0
                    {
                        tail = Tail::open_chunks(
                            &ctx,
                            model.weights(),
                            "token_embd.weight",
                            (vocab, HIDDEN),
                            CHUNK,
                        )?;
                        if tail.is_some() {
                            let rep = store.report();
                            cold_boot_reserved_bytes = rep.net_reclaimed_bytes;
                            let free_after = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
                            eprintln!(
                                "raon1 cuda: moe_evict cold-boot unlocked resident token_embd.weight + CUDA Graph replay (evicted {}/{} across {} layers, net {:.1} MiB, free {:.1} -> {:.1} MiB)",
                                rep.evicted_experts,
                                rep.total_experts,
                                mig.layers_changed,
                                rep.net_reclaimed_bytes as f64 / (1024.0 * 1024.0),
                                free_before as f64 / (1024.0 * 1024.0),
                                free_after as f64 / (1024.0 * 1024.0),
                            );
                        } else {
                            // Uncompensated eviction: drop compacted banks and reload full stacks
                            // directly from GGUF so rollback succeeds even under tight VRAM.
                            let rb_res = heat.with_epoch_tracker(|tracker| {
                                store.restore_all_from_gguf_for_startup_rollback(
                                    &ctx, &stream, tracker,
                                )
                            });
                            if let Some(Err(err)) = rb_res {
                                return Err(err);
                            }
                            eprintln!(
                                "raon1 cuda: moe_evict cold-boot could not fit token_embd.weight (free_before={:.1} MiB, need={:.1} MiB); rolled back cleanly",
                                free_before as f64 / (1024.0 * 1024.0),
                                need as f64 / (1024.0 * 1024.0),
                            );
                        }
                    }
                }
            }
        }
        let trained_ceiling = if expert_store.is_some() || (prog_active && pooled) {
            logical_max.max(ceiling)
        } else {
            ceiling
        };
        if profile_on {
            let r = |v: f64| (v * 10.0).round() / 10.0;
            eprintln!(
                "fifi: load_profile {}",
                serde_json::json!({
                    "family": "raon1",
                    "phase": "device_load",
                    "gguf_open_ms": r(gguf_open_ms),
                    "cuda_ctx_ms": r(cuda_ctx_ms),
                    "weights_upload_ms": r(weights_upload_ms),
                    "mla_conv_ms": r(mla_conv_ms),
                    "scratch_state_embed_ms": r(t_tail.elapsed().as_secs_f64() * 1e3),
                    "total_ms": r(t_start.elapsed().as_secs_f64() * 1e3),
                })
            );
        }
        // The device owns the context from here and unbinds it in its `Drop`.
        std::mem::forget(binding);
        Ok(Self {
            accounting: crate::family::mem::accounting_report::AccountingSlot::new(),
            decode_replay: Replay::default(),
            tail_replay: Replay::default(),
            tail_vocab: 0,
            active_graph_generation: 0,
            expert_generation: 0,
            ctx,
            stream,
            stage_owner: AsyncStageOwner::new(true),
            weights,
            whole_stack_expert_residency,
            accounting_ledger: RefCell::new(None),
            model,
            spec,
            hy,
            layers,
            recurrence,
            mla,
            mla_of_slot,
            derived,
            sc,
            state,
            params,
            tail,
            cells: initial_cells,
            ceiling,
            trained_ceiling,
            vocab,
            trace: RefCell::new(None),
            rows: Cell::new(0),
            exact: Cell::new(false),
            step_pos: Cell::new(false),
            moe_heat,
            expert_store,
            cold_boot_reserved_bytes,
            visit_to_routed,
            moe_heat_is_decode: Cell::new(false),
            pooled,
            auto_park_qualified,
        })
    }

    /// True when this device was loaded for pooled multi-session serving.
    pub(crate) fn is_pooled(&self) -> bool {
        self.pooled
    }

    /// True when hardware and post-weight VRAM admission qualify Raon-1 for scoped automatic
    /// Honeycomb `Auto` + R5 semantic anchors when env vars are unset.
    pub(crate) fn auto_park_qualified(&self) -> bool {
        self.auto_park_qualified
    }

    /// Positions the active latent cache holds.
    pub(crate) fn cells(&self) -> usize {
        self.cells
    }

    /// Maximum positions one session may grow to (equals [`Self::cells`] in single-session mode).
    pub(crate) fn ceiling_cells(&self) -> usize {
        self.ceiling
    }

    /// Upper bound on single-session ceiling when elastic MoE eviction grows the KV pool.
    pub(crate) fn trained_ceiling_cells(&self) -> usize {
        self.trained_ceiling
    }

    pub(crate) fn open_progressive_kv_from_env(
        &self,
    ) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
        if !self.pooled {
            return Ok(None);
        }
        prog_kv::open_cuda_step_progressive_kv_from_env(
            "raon1",
            |cells| state_layout(&self.layers, cells),
            &self.layers,
            EXPERTS,
            |name| {
                self.model
                    .weights()
                    .header()
                    .tensor(name)
                    .map(|t| t.byte_len())
                    .ok_or_else(|| {
                        EngError::Checkpoint(format!("raon1: missing routed stack {name}"))
                    })
            },
            self.expert_store.as_ref(),
            self.trained_ceiling,
            self.free_device_bytes(),
            DEVICE.raon_headroom,
        )
    }

    pub(crate) fn set_progressive_kv_ceiling(
        &mut self,
        target_tokens: usize,
    ) -> Result<(), EngError> {
        self.ceiling = target_tokens.min(self.trained_ceiling);
        Ok(())
    }

    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    pub(crate) fn moe_heat_report(&self) -> Option<MoeHeatReport> {
        self.moe_heat.as_ref().map(StepMoeHeat::report)
    }

    pub(crate) fn moe_evict_report(&self) -> Option<MoeEvictReport> {
        self.expert_store.as_ref().map(CompactedExpertStore::report)
    }

    pub(crate) fn compacted_expert_store(&self) -> Option<&CompactedExpertStore> {
        self.expert_store.as_ref()
    }

    pub(crate) fn whole_stack_host_mapped_experts(&self) -> Option<WholeStackExpertResidency> {
        if self.expert_store.is_some() {
            return None;
        }
        self.whole_stack_expert_residency
    }

    pub(crate) fn bind_accounting_ledger(
        &self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        *self.accounting_ledger.borrow_mut() = Some(Arc::clone(ledger));
    }

    pub(crate) fn assess_reclaim_for_demand(
        &self,
        deficit_bytes: u64,
        protected_commitments: u64,
        prefill_active: bool,
    ) -> crate::family::mem::moe_evict::ReclaimDisposition {
        prog_kv::moe_assess_demand(
            self.expert_store.as_ref(),
            self.moe_heat.as_ref(),
            &self.ctx,
            Some(deficit_bytes),
            None,
            Some(protected_commitments),
            prefill_active,
            CHUNK,
        )
    }

    pub(crate) fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool {
        let usable = slack_bytes.saturating_sub(self.cold_boot_reserved_bytes);
        prog_kv::moe_would_demand(
            self.expert_store.as_ref(),
            self.moe_heat.as_ref(),
            &self.ctx,
            None,
            Some((usable, true)),
            prefill_active,
            CHUNK,
        )
    }

    pub(crate) fn total_device_bytes(&self) -> Option<u64> {
        self.ctx
            .memory_info()
            .ok()
            .and_then(|i| u64::try_from(i.total).ok())
    }

    pub(crate) fn expert_residency_vram(&self) -> (u64, u64, usize) {
        prog_kv::moe_expert_residency_snapshot(self.expert_store.as_ref())
    }

    pub(crate) fn run_expert_residency_op(
        &mut self,
        op: prog_kv::ExpertResidencyOp<'_>,
    ) -> Result<prog_kv::ExpertResidencyOpResult, (Vec<u32>, EngError)> {
        let (dec, tail, egen, agen) = (
            &mut self.decode_replay,
            &mut self.tail_replay,
            &mut self.expert_generation,
            &mut self.active_graph_generation,
        );
        prog_kv::run_cuda_expert_residency_op(
            &mut self.expert_store,
            self.moe_heat.as_ref(),
            &self.ctx,
            &self.stream,
            "raon1",
            CHUNK,
            self.cold_boot_reserved_bytes,
            true,
            op,
            || {
                *dec = Replay::default();
                *tail = Replay::default();
                *egen = egen.wrapping_add(1);
                *agen = *egen;
            },
        )
    }

    /// Disarms the cold-expert mailbox server and validates device-side tiered status after a
    /// single-token decode step has completed on the device.
    pub(crate) fn after_decode_sync(&self) -> Result<(), EngError> {
        let Some(store) = &self.expert_store else {
            return Ok(());
        };
        if store.is_mailbox_armed() {
            let sync_res = self.stream.synchronize();
            let finish_res = store.finish_decode_after_sync(&self.stream);
            sync_res?;
            return finish_res;
        }
        Ok(())
    }

    fn finish_moe_evict_mailbox_if_armed(&self) -> Result<(), EngError> {
        self.after_decode_sync()
    }

    fn finish_moe_heat_step(&self, is_prefill: bool) -> Result<(), EngError> {
        let Some(heat) = self.moe_heat.as_ref() else {
            return Ok(());
        };
        heat.on_step_end(&self.ctx, &self.stream, is_prefill)?;
        if let Some(store) = self.expert_store.as_ref()
            && store.adaptive_rebalance_enabled()
            && let Some(res) = heat.with_epoch_tracker(|tracker| {
                store.maybe_rebalance_in_place(&self.ctx, &self.stream, tracker, is_prefill, CHUNK)
            })
        {
            res?;
        }
        Ok(())
    }

    /// Starts a new sequence: clears the delta-rule state, the convolution history and the latent
    /// cache, and resets the residual cursor.
    pub(crate) fn reset(&mut self) -> Result<(), EngError> {
        self.finish_moe_evict_mailbox_if_armed()?;
        self.state.reset(&self.stream)?;
        self.sc.core.cur.set(0);
        self.stream.synchronize()
    }

    /// Starts a new sequence on the rows the latent cache holds: the delta-rule records and the
    /// convolution rings return to zeros and the latent cache stays. A step reads no cache row at
    /// or above its position, so the new sequence has the bits it has after [`Self::reset`], and a
    /// sequence that returns to a kept state finds its rows below that position.
    pub(crate) fn reset_running(&mut self) -> Result<(), EngError> {
        self.finish_moe_evict_mailbox_if_armed()?;
        keep::reset_running(&self.state, &self.stream)?;
        self.sc.core.cur.set(0);
        Ok(())
    }

    /// The bytes of one [`Kept`] of this device.
    pub(crate) fn kept_bytes(&self) -> u64 {
        keep::bytes(&self.state)
    }

    /// The delta-rule records and the convolution rings after `rows` positions, once the queued
    /// work ran.
    pub(crate) fn keep(&self, rows: usize) -> Result<Kept, EngError> {
        keep::keep(&self.state, &self.stream, rows)
    }

    /// Returns to a kept state. The copies land in the buffers the recorded steps name, so both
    /// records stay valid: the next decode step replays.
    pub(crate) fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        keep::put_back(&self.state, &self.stream, kept)?;
        self.sc.core.cur.set(0);
        Ok(())
    }

    pub(crate) fn weights_header(&self) -> &crate::weights::GgufHeader {
        self.model.weights().header()
    }
    pub(crate) fn position_encoding(&self) -> PositionEncoding {
        PositionEncoding::rotary(self.hy.rope_dim, 10_000.0, 1.0, 0, [0, 0, 0], None)
    }
    pub(crate) fn step_state(&self) -> (&State, &DeviceStream) {
        (&self.state, &self.stream)
    }
    pub(crate) fn clear_cursor(&mut self) {
        self.sc.core.cur.set(0);
    }

    /// Shape of a complete prefix snapshot (18 DeltaNet conv/record buffers + 7 single-plane F16
    /// MLA latent caches).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn snapshot_shape(&self) -> SnapshotShape {
        self.state
            .snapshot_shape()
            .with_recurrence(self.recurrence.clone())
    }

    /// Exact host byte size of a complete prefix snapshot at `fed` committed positions.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
        self.state.snapshot_bytes(fed)
    }

    fn with_snapshot_stage<T>(
        &self,
        f: impl FnOnce(&mut SnapshotStage) -> Result<T, EngError>,
    ) -> Option<Result<T, EngError>> {
        self.stage_owner.with_stage(&self.ctx, f)
    }

    /// Exact device bytes required by one pooled [`Raon1Part`] holding `cells` MLA positions
    /// (18 DeltaNet conv/record buffers + 7 single-plane F16 MLA caches + `StepParams`).
    pub(crate) fn part_bytes_at(&self, cells: usize) -> u64 {
        self.kept_bytes()
            .saturating_add(cells as u64 * kv_bytes_per_position(&self.layers))
            .saturating_add(STEP_PARAMS_BYTES as u64)
    }

    /// Current free device VRAM bytes on the loaded CUDA card, when readable.
    pub(crate) fn free_device_bytes(&self) -> Option<u64> {
        self.ctx
            .memory_info()
            .ok()
            .and_then(|info| u64::try_from(info.free).ok())
    }

    /// Synchronizes the compute stream and any in-flight async H2D copy stream before dropping an
    /// inactive [`Raon1Part`] or mutating resident device buffers.
    pub(crate) fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
        self.stage_owner.synchronize_for_reclaim(&self.stream)
    }

    /// Allocates a freshly zeroed [`Raon1Part`] holding `cells` MLA positions and all 18 DeltaNet
    /// recurrent states.
    pub(crate) fn new_part(&mut self, cells: usize) -> Result<Raon1Part, EngError> {
        let max_cells = self.trained_ceiling.max(self.ceiling);
        if cells == 0 || cells > max_cells {
            return Err(EngError::BadRequest(format!(
                "raon1: new_part cells={cells} outside 1..={max_cells}"
            )));
        }
        let state = State::from_layout(
            &Zeroed(OnDevice(&self.ctx)),
            &state_layout(&self.layers, cells)?,
        )?;
        let params = self.ctx.allocate(STEP_PARAMS_BYTES)?;
        params.write_at(&self.stream, 0, &[0u8; STEP_PARAMS_BYTES])?;
        Ok(Raon1Part {
            decode_replay: Replay::default(),
            tail_replay: Replay::default(),
            tail_vocab: 0,
            graph_generation: self.expert_generation,
            state,
            params,
            cells,
            fed: 0,
            failed: false,
        })
    }

    /// Exchanges the active sequence's carried device state and graphs with `part` (pure host
    /// handle swap; zero device work).
    pub(crate) fn swap_part(&mut self, part: &mut Raon1Part) {
        std::mem::swap(&mut self.decode_replay, &mut part.decode_replay);
        std::mem::swap(&mut self.tail_replay, &mut part.tail_replay);
        std::mem::swap(&mut self.tail_vocab, &mut part.tail_vocab);
        std::mem::swap(
            &mut self.active_graph_generation,
            &mut part.graph_generation,
        );
        std::mem::swap(&mut self.state, &mut part.state);
        std::mem::swap(&mut self.params, &mut part.params);
        std::mem::swap(&mut self.cells, &mut part.cells);
        if self.active_graph_generation != self.expert_generation {
            self.decode_replay = Replay::default();
            self.tail_replay = Replay::default();
            self.active_graph_generation = self.expert_generation;
        }
        self.sc.core.cur.set(0);
    }

    /// Reallocates an inactive [`Raon1Part`]'s 7 MLA latent planes to `new_cells` rows, preserving
    /// all 18 DeltaNet recurrent buffers and the first `part.fed` MLA positions. Destroys recorded
    /// CUDA graphs before releasing the old buffers.
    pub(crate) fn grow_part(
        &mut self,
        part: &mut Raon1Part,
        new_cells: usize,
    ) -> Result<(), EngError> {
        let max_cells = self.trained_ceiling.max(self.ceiling);
        if new_cells < part.fed || new_cells == 0 || new_cells > max_cells {
            return Err(EngError::BadRequest(format!(
                "raon1: grow_part target {new_cells} invalid for fed={} (allowed 1..={max_cells})",
                part.fed
            )));
        }
        self.stream.synchronize()?;
        let layout = state_layout(&self.layers, new_cells)?;
        let grown = part
            .state
            .grow_cuda(&self.ctx, &self.stream, &layout, part.fed)?;
        self.stream.synchronize()?;
        // Destroy recorded graphs before releasing old device buffers.
        part.decode_replay = Replay::default();
        part.tail_replay = Replay::default();
        part.graph_generation = self.expert_generation;
        part.state = grown;
        part.cells = new_cells;
        crate::family::mem::alloc_sampler::sample_with(
            "raon1_grow_part",
            &[("new_cells", new_cells as i64), ("fed", part.fed as i64)],
        );
        Ok(())
    }

    /// Contracts an inactive private linear part toward `cells` (`>= part.fed`), preserving its
    /// populated rows and recurrent state; returns the device bytes reclaimed.
    pub(crate) fn shrink_linear_part(
        &mut self,
        part: &mut Raon1Part,
        cells: usize,
    ) -> Result<u64, EngError> {
        let target = cells.max(part.fed.max(1));
        if target >= part.cells || target < part.fed || target == 0 {
            return Ok(0);
        }
        let before = part.state.category_backed_bytes();
        self.grow_part(part, target)?;
        let after = part.state.category_backed_bytes();
        Ok(before
            .0
            .saturating_add(before.1)
            .saturating_add(before.2)
            .saturating_sub(after.0.saturating_add(after.1).saturating_add(after.2)))
    }

    /// Contracts the resident private linear state toward `cells` (`>= populated`), invalidating
    /// recorded graphs before releasing the old buffers; returns the device bytes reclaimed.
    pub(crate) fn shrink_resident_linear(
        &mut self,
        cells: usize,
        populated: usize,
    ) -> Result<u64, EngError> {
        let target = cells.max(populated.max(1));
        let max_cells = self.trained_ceiling.max(self.ceiling);
        if target >= self.cells || target < populated || target == 0 || target > max_cells {
            return Ok(0);
        }
        self.stream.synchronize()?;
        let layout = state_layout(&self.layers, target)?;
        let before = self.state.category_backed_bytes();
        let shrunk = self
            .state
            .grow_cuda(&self.ctx, &self.stream, &layout, populated)?;
        self.stream.synchronize()?;
        self.decode_replay = Replay::default();
        self.tail_replay = Replay::default();
        self.active_graph_generation = self.expert_generation;
        self.state = shrunk;
        self.cells = target;
        let after = self.state.category_backed_bytes();
        Ok(before
            .0
            .saturating_add(before.1)
            .saturating_add(before.2)
            .saturating_sub(after.0.saturating_add(after.1).saturating_add(after.2)))
    }

    /// Lazily prepares the bounded 16 MiB pinned stage, dedicated copy stream, and handoff event
    /// for incremental copy-stream H2D restoration into an inactive [`Raon1Part`].
    pub(crate) fn ensure_async_h2d_ready(&self) -> Result<bool, EngError> {
        self.stage_owner.ensure_ready(&self.ctx, true)
    }

    /// Starts an incremental copy-stream H2D restore of `snap` directly into an inactive
    /// [`Raon1Part`] while active sequences continue decoding on `self.stream`.
    pub(crate) fn begin_part_h2d_restore(
        &self,
        part: &Raon1Part,
        snap: &StateSnapshot,
    ) -> Result<AsyncSnapshotImport, EngError> {
        self.stage_owner
            .begin_part_h2d_restore(&part.state, &self.stream, snap)
    }

    /// Advances an active copy-stream H2D restore on an inactive [`Raon1Part`] by at most
    /// `max_chunks` pinned chunks, fencing `self.stream` behind `copy_stream` upon completion.
    pub(crate) fn step_part_h2d_restore(
        &self,
        part: &mut Raon1Part,
        imp: &mut AsyncSnapshotImport,
        max_chunks: usize,
        blocking: bool,
    ) -> Result<bool, EngError> {
        self.stage_owner.step_part_h2d_restore(
            (&part.state, &mut part.fed, &mut part.failed),
            &self.ctx,
            &self.stream,
            imp,
            max_chunks,
            blocking,
        )
    }

    /// Cancels an active copy-stream H2D restore on an inactive [`Raon1Part`], draining pending
    /// pinned transfers, fencing `self.stream`, resetting `part.state`, and releasing the stage.
    pub(crate) fn abort_part_h2d_restore(
        &self,
        part: &mut Raon1Part,
        imp: &mut AsyncSnapshotImport,
    ) {
        self.stage_owner.abort_part_h2d_restore(
            (&part.state, &mut part.fed, &mut part.failed),
            &self.stream,
            imp,
        );
    }

    /// Exports the 18 DeltaNet recurrent buffers and first `fed` positions of all 7 MLA latent
    /// planes into a self-contained host [`StateSnapshot`], using bounded 16 MiB pinned staging
    /// when available.
    pub(crate) fn export_snapshot(&self, fed: usize) -> Result<StateSnapshot, EngError> {
        if let Some(res) = self.with_snapshot_stage(|stage| {
            self.state
                .export_cuda_snapshot_staged(&self.ctx, &self.stream, stage, fed)
        }) {
            return res;
        }
        self.state.export_cuda_snapshot(&self.stream, fed)
    }

    /// Restores a complete host [`StateSnapshot`] (both DeltaNet recurrent state and all 7 MLA
    /// latent planes) in place into `self.state`'s existing device buffers. Because device buffer
    /// addresses do not change, recorded `decode_replay` and `tail_replay` CUDA graphs remain
    /// valid and replay without re-capture.
    pub(crate) fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
        if let Some(res) = self.with_snapshot_stage(|stage| {
            self.state
                .import_cuda_snapshot_staged(&self.ctx, &self.stream, stage, snap)
        }) {
            res?;
        } else {
            self.state.import_cuda_snapshot(&self.stream, snap)?;
        }
        self.sc.core.cur.set(0);
        Ok(())
    }

    /// Reallocates `self.state`'s 7 MLA latent planes to `new_cells` rows, preserving all 18
    /// DeltaNet recurrent buffers and the first `fed` MLA positions. Destroys recorded CUDA graphs
    /// before releasing the previous device buffers so no graph can reference freed addresses.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn grow_cells(&mut self, new_cells: usize, fed: usize) -> Result<(), EngError> {
        if new_cells < fed || !(MIN_CONTEXT..=EXTENDED_MAX_CONTEXT).contains(&new_cells) {
            return Err(EngError::BadRequest(format!(
                "raon1: grow_cells target {new_cells} invalid for fed={fed} (allowed {MIN_CONTEXT}..={EXTENDED_MAX_CONTEXT})"
            )));
        }
        self.stream.synchronize()?;
        let layout = state_layout(&self.layers, new_cells)?;
        let grown = self
            .state
            .grow_cuda(&self.ctx, &self.stream, &layout, fed)?;
        self.stream.synchronize()?;
        // Invalidate recorded CUDA graphs before replacing `self.state` so old buffers are never
        // freed while referenced by an executable graph.
        self.decode_replay = Replay::default();
        self.tail_replay = Replay::default();
        self.state = grown;
        self.cells = new_cells;
        self.sc.core.cur.set(0);
        Ok(())
    }

    /// Fills every latent cache layer from row `from` on with the two bytes `word`, for the test
    /// that shows a step reads no cache row at or above its position.
    #[cfg(test)]
    pub(crate) fn fill_cache(&self, from: usize, word: [u8; 2]) -> Result<(), EngError> {
        if from >= self.cells {
            return Ok(());
        }
        let row_bytes = MLA_ROW * 2;
        let fill: Vec<u8> = word.repeat((self.cells - from) * MLA_ROW);
        for slot in 0..self.mla.len() {
            self.state
                .key_buffer(slot)?
                .write_at(&self.stream, from * row_bytes, &fill)?;
        }
        Ok(())
    }

    /// The logits row the last head evaluation left on the device, as little-endian bytes.
    #[cfg(test)]
    pub(crate) fn last_logits_bytes(&self) -> Result<Vec<u8>, EngError> {
        let mut bytes = vec![0u8; self.vocab * 4];
        self.sc.core.logits.read_at(&self.stream, 0, &mut bytes)?;
        Ok(bytes)
    }

    /// Runs the output head on `row` of the chunk just walked and returns its logits as bytes.
    #[cfg(test)]
    pub(crate) fn chunk_last_logits_bytes(&self, row: usize) -> Result<Vec<u8>, EngError> {
        self.queue_head(row)?;
        self.last_logits_bytes()
    }

    /// Records the named stages of the next feed as f32 vectors (residual, norm and gated mixer
    /// outputs per layer), for comparison with the host reference.
    #[cfg(test)]
    pub(crate) fn trace_next_feed(&self) {
        *self.trace.borrow_mut() = Some(Vec::new());
    }

    #[cfg(test)]
    pub(crate) fn take_trace(&self) -> Vec<Stage> {
        self.trace.borrow_mut().take().unwrap_or_default()
    }

    /// Feeds `tokens` at positions `pos0..`, in chunks. Returns the logits of the rows `head`
    /// names (one row of `vocab` values each).
    pub(crate) fn feed(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        head: HeadRows,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        if tokens.len() == 1 && head == HeadRows::Last {
            let res = self
                .step_decode(tokens[0], pos0)
                .and_then(|()| read_logits_row(&self.stream, &self.sc.core.logits, self.vocab));
            let post = self.after_decode_sync();
            return res.and_then(|row| post.map(|()| vec![row]));
        }
        let out = crate::family::step::walk::feed(self, tokens, pos0, head)?;
        self.finish_moe_heat_step(true)?;
        Ok(out)
    }

    pub(crate) fn compact_batch_size(&self) -> usize {
        if self.exact.get() || self.trace.borrow().is_some() {
            1
        } else {
            CHUNK
        }
    }

    pub(crate) fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>, EngError> {
        let dims = (self.vocab, sampler_vocab, CHUNK);
        let ok = check_compact_batch_tokens("raon1", (inputs, selected), (pos, self.cells), dims)?;
        if !ok || self.compact_batch_size() <= 1 {
            return Ok(None);
        }
        self.chunk(inputs, pos)?;
        let sc = [&self.sc.ffn_gate, &self.sc.ffn_up];
        let rows = score_step_multistream_head_rows(
            &self.io(),
            &self.sc.core,
            &self.sc.branch,
            (STREAMS, HIDDEN, self.hy.norm_eps),
            &sc,
            (selected, sampler_vocab),
        )?;
        self.finish_moe_heat_step(true)?;
        Ok(Some(rows))
    }

    /// Whether a greedy token can be picked on the device without returning logits to the host.
    pub(crate) fn takes_tokens(&self) -> bool {
        self.tail.is_some()
    }

    fn check_single_step(&self, token: u32, pos: usize) -> Result<(), EngError> {
        if pos >= self.cells {
            return Err(EngError::ContextLimit(format!(
                "raon1: 1 tokens at position {pos} exceed the {} cached positions",
                self.cells
            )));
        }
        if token as usize >= self.vocab {
            return Err(EngError::BadRequest(format!(
                "raon1: token {token} is outside the vocabulary of {}",
                self.vocab
            )));
        }
        Ok(())
    }

    fn run_step_graph(&self, tail: &Tail, pick_vocab: Option<usize>) -> Result<usize, EngError> {
        self.step_pos.set(true);
        let run = (|| -> Result<usize, EngError> {
            let resid = &self.sc.core.resid[0];
            tail.gather_step_streams(
                &self.ctx,
                &self.stream,
                &self.params,
                (STREAMS, HIDDEN),
                &self.sc.branch,
                resid,
            )?;
            self.rows.set(1);
            walk::visits(&mut Walk(self), 1, 0, |_, _| Ok(()))?;
            self.queue_head(0)?;
            if let Some(vocab) = pick_vocab {
                tail.pick(
                    &self.ctx,
                    &self.stream,
                    &self.sc.core.logits,
                    vocab,
                    &self.params,
                )?;
            }
            Ok(self.sc.core.cur.get())
        })();
        self.step_pos.set(false);
        run
    }

    fn run_replayed(
        &mut self,
        token: u32,
        pos: usize,
        pick_vocab: Option<usize>,
    ) -> Result<(), EngError> {
        if self.active_graph_generation != self.expert_generation {
            self.decode_replay = Replay::default();
            self.tail_replay = Replay::default();
            self.active_graph_generation = self.expert_generation;
        }
        let bytes = StepParams::new(token as i32, pos as i32)?.to_bytes();
        self.params.write_at_enqueue(&self.stream, 0, &bytes)?;
        if let Some(vocab) = pick_vocab
            && self.tail_vocab != vocab
        {
            (self.tail_replay, self.tail_vocab) = (Replay::default(), vocab);
        }
        if let Some(store) = &self.expert_store {
            store.prepare_decode_step();
        }
        let disables_graph = self
            .moe_heat
            .as_ref()
            .is_some_and(StepMoeHeat::disables_graph)
            || self
                .expert_store
                .as_ref()
                .is_some_and(CompactedExpertStore::disables_graph);
        let run_res: Result<(), EngError> = if disables_graph {
            self.decode_replay = Replay::default();
            self.tail_replay = Replay::default();
            let prev = self.moe_heat_is_decode.replace(true);
            let left = self.run_step_graph(self.tail.as_ref().expect("checked"), pick_vocab);
            self.moe_heat_is_decode.set(prev);
            left.map(|c| self.sc.core.cur.set(c))
        } else {
            let mut replay = match pick_vocab {
                Some(_) => std::mem::take(&mut self.tail_replay),
                None => std::mem::take(&mut self.decode_replay),
            };
            let was_recorded = replay.recorded();
            crate::family::mem::alloc_sampler::sample_once("raon1_graph_before");
            let prev = self.moe_heat_is_decode.replace(true);
            let left = replay.run(&self.ctx, &self.stream, || {
                self.run_step_graph(self.tail.as_ref().expect("checked"), pick_vocab)
            });
            self.moe_heat_is_decode.set(prev);
            crate::family::mem::alloc_sampler::sample_once("raon1_graph_after");
            let now_recorded = replay.recorded();
            match pick_vocab {
                Some(_) => self.tail_replay = replay,
                None => self.decode_replay = replay,
            }
            left.and_then(|c| {
                self.sc.core.cur.set(c);
                let (h, s) = (self.moe_heat.as_ref(), self.expert_store.as_ref());
                let r = (was_recorded, now_recorded);
                CompactedExpertStore::finish_graph_replay(&self.ctx, &self.stream, h, s, r)
            })
        };
        if let Err(err) = run_res {
            let _ = self.stream.synchronize();
            let _ = self.after_decode_sync();
            return Err(err);
        }
        if let Err(err) = self.finish_moe_heat_step(false) {
            let _ = self.stream.synchronize();
            let _ = self.after_decode_sync();
            return Err(err);
        }
        Ok(())
    }

    /// Runs one decode step at `pos`, leaving the logits row on the device (replaying the captured
    /// graph when the embedding table is resident and neither exact nor trace is active).
    pub(crate) fn step_decode(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
        self.check_single_step(token, pos)?;
        if self.tail.is_some() && !self.exact.get() && self.trace.borrow().is_none() {
            return self.run_replayed(token, pos, None);
        }
        let prev = self.moe_heat_is_decode.replace(true);
        let res = self.chunk(&[token], pos);
        self.moe_heat_is_decode.set(prev);
        res?;
        self.queue_head(0)?;
        self.finish_moe_heat_step(false)
    }

    /// Device buffers for logits readback and host-equal shortlist sampling.
    pub(crate) fn shortlist_io(&self) -> ShortlistIo<'_> {
        self.sc
            .core
            .shortlist_io(&self.ctx, &self.stream, self.vocab)
    }

    /// Runs one greedy decode step on the device and returns the picked token id (8-byte readback).
    pub(crate) fn decode_token(
        &mut self,
        token: u32,
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.check_single_step(token, pos)?;
        if sampler_vocab == 0 || sampler_vocab > self.vocab {
            return Err(EngError::BadRequest(format!(
                "raon1: sampler vocab {sampler_vocab} is outside 1..={}",
                self.vocab
            )));
        }
        if self.tail.is_none() || self.exact.get() || self.trace.borrow().is_some() {
            return Err(EngError::BadRequest(
                "raon1: token decode requires a resident embedding table without exact or trace"
                    .into(),
            ));
        }
        self.run_replayed(token, pos, Some(sampler_vocab))?;
        let picked = self.tail.as_ref().expect("checked").picked(&self.stream);
        let post = self.after_decode_sync();
        picked.and_then(|tok| post.map(|()| tok))
    }

    #[cfg(test)]
    pub(crate) fn decode_replayed(&self) -> bool {
        self.decode_replay.recorded()
    }

    #[cfg(test)]
    pub(crate) fn token_step_replayed(&self) -> bool {
        self.tail_replay.recorded()
    }

    fn io(&self) -> StepIo<'_> {
        Model::io(self, self.exact.get())
    }

    /// Puts every product on the decoding routes over f32 rows, or back on the served ones.
    #[cfg(test)]
    pub(crate) fn set_exact(&self, on: bool) {
        self.exact.set(on);
    }

    /// Queues the latent attention of `n` rows at `p0..` in every latent layer, over the current
    /// contents of the latent query scratch, `rounds` times: the seconds one round took.
    #[cfg(test)]
    pub(crate) fn time_scores(&self, n: usize, p0: usize, rounds: usize) -> Result<f64, EngError> {
        self.stream.synchronize()?;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            for slot in 0..self.mla.len() {
                let (dims, rows) = Model::latent(self, slot, n)?;
                latent::attend(&self.io(), dims, &rows, n, p0)?;
            }
        }
        self.stream.synchronize()?;
        Ok(start.elapsed().as_secs_f64() / rounds as f64)
    }

    fn snap(&self, name: &str, buffer: &DeviceBuffer, values: usize) -> Result<(), EngError> {
        if self.trace.borrow().is_none() {
            return Ok(());
        }
        let mut bytes = vec![0u8; values * 4];
        buffer.read_at(&self.stream, 0, &mut bytes)?;
        if let Some(trace) = self.trace.borrow_mut().as_mut() {
            trace.push((name.to_owned(), f32_values(&bytes)));
        }
        Ok(())
    }

    /// The kept experts of the `n` rows of layer `layer` join the trace, as floats.
    fn snap_ids(&self, layer: usize, n: usize) -> Result<(), EngError> {
        let mut bytes = vec![0u8; n * USED * 4];
        self.sc.moe.ids.read_at(&self.stream, 0, &mut bytes)?;
        let ids = bytes.as_chunks::<4>().0.iter();
        let ids = ids.map(|c| i32::from_le_bytes(*c) as f32).collect();
        if let Some(trace) = self.trace.borrow_mut().as_mut() {
            trace.push((format!("moe_ids-{layer}"), ids));
        }
        Ok(())
    }

    /// One embedding row, dequantized on the host from the type the file stores it in.
    fn embedding_row(&self, token: u32) -> Result<Vec<f32>, EngError> {
        let name = "token_embd.weight";
        let ty = self
            .model
            .header()
            .tensor(name)
            .ok_or_else(|| EngError::Checkpoint(format!("raon1: tensor {name} is missing")))?
            .ggml_type();
        let row_bytes = (HIDDEN as u64 / ty.block_elems() * ty.block_bytes()) as usize;
        let mut bytes = vec![0u8; row_bytes];
        self.model
            .weights()
            .read_range(name, u64::from(token) * row_bytes as u64, &mut bytes)?;
        dequantize(ty, &bytes)
    }

    fn chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        if self
            .expert_store
            .as_ref()
            .is_some_and(CompactedExpertStore::is_mailbox_armed)
        {
            self.stream.synchronize()?;
            self.after_decode_sync()?;
        }
        let n = tokens.len();
        if let Some(tail) = &self.tail {
            let resid = &self.sc.core.resid[0];
            tail.gather_chunk(
                &self.ctx,
                &self.stream,
                tokens,
                (STREAMS, HIDDEN),
                &self.sc.branch,
                resid,
            )?;
        } else {
            let mut resid = vec![0f32; n * STREAMS * HIDDEN];
            for (t, &token) in tokens.iter().enumerate() {
                let row = self.embedding_row(token)?;
                for s in 0..STREAMS {
                    let at = (t * STREAMS + s) * HIDDEN;
                    resid[at..at + HIDDEN].copy_from_slice(&row);
                }
            }
            self.sc.core.resid[0].write_at(&self.stream, 0, &f32_bytes(&resid))?;
        }
        self.rows.set(n);
        walk::visits(&mut Walk(&*self), n, pos0, |_, _| Ok(()))
    }

    fn situ_join(&self) -> ffn::Join {
        ffn::Join::Situ {
            beta: self.hy.situ_beta,
            linear_beta: self.hy.situ_linear_beta,
        }
    }

    fn queue_head(&self, row: usize) -> Result<(), EngError> {
        let sc = &self.sc;
        let resid = &sc.core.resid[sc.core.cur.get()];
        self.io().run(BlockOp::hc_mean(
            row,
            HIDDEN,
            resid.range(0, (row + 1) * STREAMS * HIDDEN * 4)?,
            sc.head.range(0, HIDDEN * 4)?,
        )?)?;
        head::Head::native_step(
            &self.io(),
            &sc.core,
            self.hy.norm_eps,
            StepIo::whole(&sc.head)?,
        )
    }

    /// The output head of row `row` of the last chunk: stream mean, norm, vocabulary matvec.
    fn logits_row(&self, row: usize) -> Result<Vec<f32>, EngError> {
        self.queue_head(row)?;
        read_logits_row(&self.stream, &self.sc.core.logits, self.vocab)
    }
}

impl Model for Raon1Device {
    fn family(&self) -> &'static str {
        "raon1"
    }

    fn layers(&self) -> &[Layer] {
        &self.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_> {
        StepIo {
            family: "raon1",
            ctx: &self.ctx,
            stream: &self.stream,
            weights: &self.weights,
            derived: Some(&self.derived),
            product_q8: &self.sc.core.product_q8,
            fixup: &self.sc.core.fixup,
            exact,
        }
    }

    fn exact(&self, _n: usize) -> bool {
        self.exact.get()
    }

    fn core(&self) -> &Core {
        &self.sc.core
    }

    fn state(&self) -> &State {
        &self.state
    }

    fn hidden(&self) -> usize {
        HIDDEN
    }

    fn eps(&self) -> f32 {
        self.hy.norm_eps
    }

    fn delta(&self) -> Result<(delta::Dims, Option<delta::ChannelRows<'_>>), EngError> {
        let sc = &self.sc;
        let rows = delta::ChannelRows {
            low: &sc.fa,
            decay_in: &sc.g1,
            decay: &sc.scan_decay,
            gate_in: &sc.g2,
            beta: &sc.beta,
            delta: &sc.delta,
            strengths: &sc.scan_proj,
        };
        Ok((DELTA, Some(rows)))
    }

    fn latent(
        &self,
        slot: usize,
        _n: usize,
    ) -> Result<(latent::Dims, latent::LatentRows<'_>), EngError> {
        let sc = &self.sc;
        // Attention slots number the walk's latent visits in order; the factors are the
        // physical layers' one upload, read through each visit's block.
        let factors = self
            .mla_of_slot
            .get(slot)
            .and_then(|&layer| self.mla.get(layer))
            .ok_or_else(|| {
                EngError::BadRequest(format!("raon1: no latent attention in slot {slot}"))
            })?;
        let layer_cache = self.cells * MLA_ROW * 2;
        let dims = latent::Dims {
            heads: HEADS,
            head_dim: HEAD_DIM,
            key_dim: Q_NOPE,
            rank: RANK,
            rot_dims: ROPE,
            query_rank: Q_LORA,
            scale: 1.0 / (self.spec.key_mla as f32).sqrt(),
            eps: self.hy.latent_eps,
        };
        let rows = latent::LatentRows {
            input: sc.cur_rows(),
            query_low: &sc.qa,
            query_low_q8: &sc.q8_qa,
            query: &sc.qb,
            latent: &sc.kv,
            absorbed: &sc.qeff,
            part: &sc.part,
            mixed: &sc.mix,
            attended: &sc.mla_out,
            gate: &sc.g2,
            gated: Rows::both(&sc.core.read_q8, &sc.mla_gated),
            out: &sc.core.mix_out,
            key_factor: StepIo::whole(&factors.wk_b)?,
            value_factor: StepIo::whole(&factors.wv_b)?,
            cache: self.state.key_buffer(slot)?.range(0, layer_cache)?,
            cells: self.cells,
            step_pos: self
                .step_pos
                .get()
                .then(|| self.params.range(OFFSET_POS, 4))
                .transpose()?,
        };
        Ok((dims, rows))
    }

    fn dense(&self, n: usize) -> Result<(ffn::Join, ffn::Scratch<'_>), EngError> {
        let sc = &self.sc;
        let act = Rows::both(&sc.q8_ffn, &sc.act_ffn);
        Ok((self.situ_join(), sc.ffn_scratch(n, DENSE_INTER, act)?))
    }

    fn routed(
        &self,
        n: usize,
    ) -> Result<((moe::Dims, ffn::Join), &moe::Scratch, ffn::Scratch<'_>), EngError> {
        let sc = &self.sc;
        let act = Rows::both(&sc.q8_ffn, &sc.act_ffn);
        let shared = sc.ffn_scratch(n, MOE_INTER, act)?;
        Ok(((MOE, self.situ_join()), &sc.moe, shared))
    }

    fn forward_routed_external(
        &self,
        visit: usize,
        names: &moe::Names,
        n: usize,
    ) -> Result<bool, EngError> {
        let Some(store) = &self.expert_store else {
            return Ok(false);
        };
        let Some(routed_idx) = self.visit_to_routed.get(visit).copied().flatten() else {
            return Ok(false);
        };
        let (dims, sc, shared) = self.routed(n)?;
        let io = self.io();
        let x = self.sc.cur_rows();
        let out = &self.sc.core.forward_out;
        let allow_mailbox = n == 1
            && self.tail.is_some()
            && self.step_pos.get()
            && self.moe_heat_is_decode.get()
            && !self.exact.get()
            && self.trace.borrow().is_none();
        store.forward_routed(
            &io,
            routed_idx,
            names,
            dims,
            sc,
            Some(shared),
            x,
            n,
            out,
            allow_mailbox,
        )?;
        Ok(true)
    }

    fn observe_routed(&self, visit: usize, n: usize) -> Result<(), EngError> {
        let Some(heat) = &self.moe_heat else {
            return Ok(());
        };
        let Some(routed_idx) = self.visit_to_routed.get(visit).copied().flatten() else {
            return Ok(());
        };
        heat.observe_ids(
            &self.ctx,
            &self.stream,
            routed_idx,
            !self.moe_heat_is_decode.get(),
            n,
            USED,
            &self.sc.moe.ids,
        )
    }

    fn mixed_site(&self) -> Result<site::Mixed<'_>, EngError> {
        Ok(site::Mixed {
            hidden: HIDDEN,
            eps: self.hy.hc_eps,
            magnitude: self.hy.hc_magnitude,
            input: &self.sc.branch,
            post: &self.sc.post,
            comb: &self.sc.comb,
        })
    }

    /// With a trace on: the normed rows after a read, the kept experts after a routed
    /// feed-forward, and the streams after an apply.
    fn tap(&self, layer: usize, half: Half, stage: WalkStage) -> Result<(), EngError> {
        if self.trace.borrow().is_none() {
            return Ok(());
        }
        let (sc, n) = (&self.sc, self.rows.get());
        let name = |mixer: &str, forward: &str| match half {
            Half::Mixer => format!("{mixer}-{layer}"),
            Half::Forward => format!("{forward}-{layer}"),
        };
        match stage {
            WalkStage::Read => {
                self.snap(&name("attn_norm", "ffn_norm"), &sc.core.normed, n * HIDDEN)
            }
            WalkStage::Branch => {
                if half == Half::Mixer
                    && matches!(self.layers[layer].mixer.scoring(), Some(Scoring::Latent(_)))
                {
                    self.snap("mla_out", &sc.mla_out, n * WIDTH)?;
                    self.snap("mla_gate", &sc.g2, n * WIDTH)?;
                }
                let routed = matches!(self.layers[layer].forward, Forward::Routed(_));
                if half == Half::Forward && routed {
                    self.snap_ids(layer, n)?;
                }
                Ok(())
            }
            WalkStage::Apply => {
                let out = &sc.core.resid[sc.core.cur.get()];
                self.snap(&name("hc_attn_out", "l_out"), out, n * STREAMS * HIDDEN)
            }
        }
    }
}

impl ChunkStep for Raon1Device {
    fn family(&self) -> &'static str {
        "raon1"
    }

    fn chunk_rows(&self) -> usize {
        CHUNK
    }

    fn cells(&self) -> usize {
        self.cells
    }

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn run_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngError> {
        self.chunk(tokens, pos0)
    }

    fn head_row(&self, row: usize) -> Result<Vec<f32>, EngError> {
        self.logits_row(row)
    }

    fn drain(&self) -> Result<(), EngError> {
        self.stream.synchronize()
    }
}

/// What the delta-rule layers carry, over a context of `cells` rows.
impl Raon1Device {
    /// The job record's layer-visit accounting of this device's walk (`None` when stock).
    pub(crate) fn layer_visit_report(&self) -> Option<LayerVisitReport> {
        layer_visit_report(
            &self.layers,
            &self.recurrence,
            self.spec.layers,
            self.cells,
            MLA_ROW as u64 * 2,
            // A further pass carries its visits' state only: the taps are one upload.
            |visits| pass_state_layout(visits, 0).and_then(carried_bytes).ok(),
        )
    }

    /// The loaded device's loop account for qualification runs: the visit report, the bytes
    /// the context reports as resident, and the visit-derived admission figures.
    #[cfg(test)]
    pub(crate) fn loop_account(&self) -> Option<serde_json::Value> {
        let report = self.layer_visit_report()?;
        let memory = self.ctx.memory_info().ok()?;
        Some(serde_json::json!({
            "passes": report.passes,
            "core_layers": report.core_layers,
            "physical_layers": report.physical_layers,
            "logical_visits": report.logical_visits,
            "replay_visits": report.replay_visits,
            "replay_state_bytes": report.replay_state_bytes,
            "cells": self.cells(),
            "resident_bytes": memory.total - memory.free,
            "device_total_bytes": memory.total,
            "state_bytes": state_bytes(&self.layers).ok()?,
            "kv_bytes_per_position": kv_bytes_per_position(&self.layers),
        }))
    }

    /// `(block, delta slot)` of every delta visit, in visit order: a looped block appears once
    /// per pass with its own slot.
    #[cfg(test)]
    pub(crate) fn delta_slots(&self) -> Vec<(usize, usize)> {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                Mixer::Delta { names, slot } => Some((block_of(&names.conv), *slot)),
                Mixer::Attend { .. } => None,
            })
            .collect()
    }
}

/// The per-visit state layout of `layers`, derived by the shared step tree from the layer
/// descriptors: one attention visit per `Attend` visit (a single F16 MLA latent plane) and one
/// recurrent slot per `Delta` visit, so every pass over the core carries its own state.
/// The block index of a `blk.{n}....` tensor name.
#[cfg(test)]
fn block_of(name: &str) -> usize {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|block| block.parse().ok())
        .unwrap_or(usize::MAX)
}

/// The device's layer list for a walk of `passes` over the looped-depth core, for the tests.
#[cfg(test)]
pub(super) fn visit_layers(passes: usize) -> Vec<Layer> {
    let hy = Hyper::default();
    let mut layers: Vec<Layer> = looped_visits(SPEC.layers, LOOP_CORE.0..=LOOP_CORE.1, passes)
        .expect("visits")
        .into_iter()
        .map(|visit| layer_recipe(SPEC, &hy, visit.layer))
        .collect();
    number_slots(&mut layers);
    layers
}

pub(super) fn state_layout(layers: &[Layer], cells: usize) -> Result<StepStateLayout, EngError> {
    StepStateLayout::from_step_layers(cells, layers, RECURRENT_GEOMETRY, raon_attention_spec)
}

/// The layout of one pass's slice of a looped walk, whose slots are numbered within the walk.
fn pass_state_layout(layers: &[Layer], cells: usize) -> Result<StepStateLayout, EngError> {
    StepStateLayout::from_step_slice(cells, layers, RECURRENT_GEOMETRY, raon_attention_spec)
}

const RECURRENT_GEOMETRY: Option<(RecurrentKind, usize, usize)> = Some((
    RecurrentKind::DeltaNet,
    3 * CONV_TAPS * WIDTH,
    HEADS * HEAD_DIM * HEAD_DIM,
));

const LATENT_ROW: KvRowShape = KvRowShape {
    heads_kv: 1,
    head_dim: MLA_ROW as u64,
};

fn raon_attention_spec(_: usize, _: &Scoring) -> Result<AttentionSpec, EngError> {
    Ok(AttentionSpec::single_plane(KvFormat::F16, LATENT_ROW, None))
}

/// The bytes of the carried state and of the joined convolution taps.
fn state_bytes(layers: &[Layer]) -> Result<u64, EngError> {
    // The joined taps are weights, uploaded once per physical delta layer and shared by every pass.
    let delta_layers = SPEC.layers - SPEC.mla_layers.len();
    let taps = delta_layers * 3 * WIDTH * SPEC.conv_kernel as usize * 4;
    Ok(carried_bytes(state_layout(layers, 0)?)? + taps as u64)
}

fn carried_bytes(layout: StepStateLayout) -> Result<u64, EngError> {
    let plan = Count::default();
    State::from_layout(&plan, &layout)?;
    Ok(plan.total())
}

/// The scratch of one chunk, declared once with explicit lifetime phases for shared `LoopArena`
/// aliasing (`0..=3` persistent, `1..=1` Delta mixer, `1..=2` Delta+MLA shared, `2..=2` MLA mixer,
/// `3..=3` FFN/MoE + post-trunk compact head). `fixup` is the bytes of the batched product's
/// fix-up words on this device.
fn scratch<A: PhasedAlloc>(a: &A, vocab: usize, fixup: usize) -> Result<Scratch<A::Buf>, EngError> {
    let (c, kv_tile) = (CHUNK, latent::UNABSORBED_TILE_KEYS * HEADS * HEAD_DIM * 2);
    let part = (latent::PART_ROWS * MLA_GROUP * (RANK + 4)).max(c * HEADS * 2);
    let core = Core::new_phased(
        a,
        Widths {
            rows: c,
            hidden: HIDDEN,
            streams: STREAMS,
            proj: 3 * WIDTH,
            conv: 3 * WIDTH,
            read: WIDTH,
            product: DENSE_INTER,
            vocab,
            fixup,
        },
        [(0, 3), (1, 1), (1, 2)],
    )?;
    Ok(Scratch {
        core,
        moe: a.in_phase(3, 3, |a| moe::Scratch::new(a, MOE, c))?,
        branch: a.phase_floats((0, 3), c * HIDDEN)?,
        post: a.phase_floats((0, 3), c * STREAMS)?,
        comb: a.phase_floats((0, 3), c * 16)?,
        scan_decay: a.phase_floats((1, 1), c * WIDTH)?,
        scan_proj: a.phase_floats((1, 1), c * (WIDTH + HEADS))?,
        g1: a.phase_floats((1, 1), c * WIDTH)?,
        g2: a.phase_floats((1, 2), c * WIDTH)?,
        fa: a.phase_floats((1, 1), c * TIME_RANK)?,
        beta: a.phase_floats((1, 1), c * HEADS)?,
        delta: a.phase_floats((1, 1), c * HEADS)?,
        qa: a.phase_floats((2, 2), c * Q_LORA)?,
        q8_qa: a.phase_q8((2, 2), Q_LORA, c)?,
        qb: a.phase_floats((2, 2), c * HEADS * Q_ROW)?,
        kv: a.phase_floats((2, 2), c * MLA_ROW)?,
        qeff: a.phase_bytes((2, 2), kv_tile)?,
        part: a.phase_floats((2, 2), part)?,
        mix: a.phase_bytes((2, 2), kv_tile)?,
        mla_out: a.phase_floats((2, 2), c * WIDTH)?,
        ffn_gate: a.phase_floats((3, 3), c * DENSE_INTER)?,
        ffn_up: a.phase_floats((3, 3), c * DENSE_INTER)?,
        q8_ffn: a.phase_q8((3, 3), DENSE_INTER, c)?,
        head: a.phase_floats((0, 3), HIDDEN)?,
        mla_gated: a.phase_floats((2, 2), c * WIDTH)?,
        act_ffn: a.phase_floats((3, 3), c * DENSE_INTER)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_max_context_pins_bounds() {
        assert_eq!(parse_max_context("2048").unwrap(), 2048);
        assert_eq!(parse_max_context("262144").unwrap(), 262_144);
        assert_eq!(parse_max_context(" 524288 ").unwrap(), 524_288);
        assert!(parse_max_context("1024").is_err());
        assert!(parse_max_context("2049").is_err());
        assert!(parse_max_context("524544").is_err());
        assert!(parse_max_context("abc").is_err());
    }

    #[test]
    fn parse_cold_boot_embed_env_defaults_off_and_fails_closed() {
        assert!(!parse_cold_boot_embed_env(None).unwrap());
        assert!(!parse_cold_boot_embed_env(Some("")).unwrap());
        assert!(!parse_cold_boot_embed_env(Some("0")).unwrap());
        assert!(!parse_cold_boot_embed_env(Some("false")).unwrap());
        assert!(parse_cold_boot_embed_env(Some("1")).unwrap());
        assert!(parse_cold_boot_embed_env(Some("true")).unwrap());
        assert!(parse_cold_boot_embed_env(Some("maybe")).is_err());
    }

    #[test]
    fn context_budget_refuses_6gb_card_cleanly_and_admits_24gb_card() {
        use crate::family::engine_announce::{ContextBudget, plan_context};

        // Q4_K_M weights (~19 GiB) + MLA factors + chunk scratch + carried state + headroom.
        let fixed_q4_km = (20_300u64) << 20;
        let budget = |free: u64, requested: Option<usize>| ContextBudget {
            free,
            fixed: fixed_q4_km,
            per_position: kv_bytes_per_position(&visit_layers(1)),
            trained: MAX_CONTEXT,
            requested,
            floor: MIN_CONTEXT,
            align: 256,
        };

        // A 6 GiB laptop card cannot hold the 20 GiB resident Q4_K_M footprint and must refuse
        // with a clean MemoryPlan error before any device allocation.
        let err = plan_context("raon1", budget(6 << 30, None)).unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        // A 24 GiB workstation card (~23.6 GiB free) admits the full 262,144-token trained context
        // (7 * 576 * 2 = 8,064 B/pos -> 1.97 GiB MLA cache, wa: 7*576*2*262144/2^30).
        let full = plan_context("raon1", budget(24_200 << 20, None)).unwrap();
        assert_eq!(full, MAX_CONTEXT);

        // Tight free VRAM above fixed + MIN_CONTEXT scales down to a 256-aligned ceiling.
        let tight_free = fixed_q4_km + (6_000 * kv_bytes_per_position(&visit_layers(1)));
        let scaled = plan_context("raon1", budget(tight_free, None)).unwrap();
        assert_eq!(scaled, 5_888);
    }

    #[test]
    fn loop_passes_serve_one_and_two_only() {
        use super::super::parse_loop_passes;
        assert_eq!(parse_loop_passes("1").unwrap(), 1);
        assert_eq!(parse_loop_passes(" 2").unwrap(), 2);
        for refused in ["", "0", "3", "two"] {
            assert!(parse_loop_passes(refused).is_err(), "{refused:?}");
        }
    }

    #[test]
    fn looped_passes_share_one_expert_entry_per_layer() {
        use crate::family::step::expert_store::routed_visit_entries;
        // The second pass reads the same expert stacks: no second upload, no second entry.
        let (stock, stock_entries) = routed_visit_entries(&visit_layers(1));
        let (looped, looped_entries) = routed_visit_entries(&visit_layers(2));
        // 25 physical layers, 11 of them in the looped core: 25 and 36 visits, 24 routed entries.
        assert_eq!(stock.len(), 25);
        assert_eq!(looped.len(), 36);
        assert_eq!(looped_entries, stock_entries);
        assert_eq!(stock_entries.len(), 24);
        assert_eq!(looped[12], looped[23]);
        assert_ne!(looped[12], looped[13]);
        assert_eq!(looped[35], stock[24]);
        let (map, routed, _) =
            routed_visit_map_and_expert_bytes(&visit_layers(2), EXPERTS, |_| Ok(1)).unwrap();
        assert_eq!(routed, stock_entries.len());
        assert_eq!(map, looped);
    }

    #[test]
    fn shared_expert_planner_models_raon1_tight_card_and_uma() {
        use crate::family::step::expert_placement::{
            DevicePlacementBudget, HostPlacementBudget, PlacementTopology, RoutedWeightRole,
            RoutedWeightSummary, plan_routed_host_spill,
        };
        const GIB: u64 = 1 << 30;
        let summary = RoutedWeightSummary::from_entries([
            (RoutedWeightRole::NonRouted, 4 * GIB),
            (RoutedWeightRole::RoutedSpillable, 5 * GIB),
            (RoutedWeightRole::RoutedSpillable, 5 * GIB),
            (RoutedWeightRole::RoutedSpillable, 5 * GIB),
        ])
        .unwrap();
        let tight = plan_routed_host_spill(
            "raon1",
            &summary,
            DevicePlacementBudget {
                free_device_bytes: 16 * GIB,
                device_reserve_bytes: 2 * GIB,
                outstanding_reservations_bytes: 0,
                temporary_staging_bytes: 0,
                topology: PlacementTopology::Discrete,
            },
            HostPlacementBudget::with_headroom(32 * GIB, GIB),
            None,
        )
        .unwrap();
        assert_eq!(tight.planned_host_bytes, 5 * GIB);
        assert_eq!(tight.resident_device_bytes, 14 * GIB);
    }

    #[test]
    fn stock_walk_layout_equals_the_physical_layer_layout() {
        // The stock walk keeps the former spec-derived layout byte for byte.
        let mla = AttentionSpec::single_plane(
            KvFormat::F16,
            KvRowShape {
                heads_kv: 1,
                head_dim: MLA_ROW as u64,
            },
            None,
        );
        let former = {
            let mut b = StepStateLayout::builder(64).recurrent(
                SPEC.layers - SPEC.mla_layers.len(),
                3 * CONV_TAPS * WIDTH,
                HEADS * HEAD_DIM * HEAD_DIM,
            );
            for _ in 0..SPEC.mla_layers.len() {
                b = b.push_attention(mla);
            }
            b.finalize().unwrap()
        };
        assert_eq!(state_layout(&visit_layers(1), 64).unwrap(), former);
        assert_eq!(
            kv_bytes_per_position(&visit_layers(1)),
            SPEC.mla_layers.len() as u64 * MLA_ROW as u64 * 2
        );
    }

    #[test]
    fn two_passes_carry_one_state_slot_per_visit_over_shared_layers() {
        let core = LOOP_CORE.1 - LOOP_CORE.0 + 1;
        let core_mla = SPEC
            .mla_layers
            .iter()
            .filter(|layer| (LOOP_CORE.0..=LOOP_CORE.1).contains(*layer))
            .count();
        let stock = state_layout(&visit_layers(1), 64).unwrap();
        let looped = state_layout(&visit_layers(2), 64).unwrap();
        assert_eq!(visit_layers(2).len(), SPEC.layers + core);
        assert_eq!(looped.attention().len(), stock.attention().len() + core_mla);
        assert_eq!(
            looped.recurrent().slots,
            stock.recurrent().slots + core - core_mla
        );
        assert_eq!(
            kv_bytes_per_position(&visit_layers(2)),
            kv_bytes_per_position(&visit_layers(1)) + core_mla as u64 * MLA_ROW as u64 * 2
        );
        // Two passes add nine Delta slots (11 core layers less its 2 attention layers): one
        // recurrent record and ring each, no second copy of the shared convolution taps
        // (wa: 9*(2621440+184320) = 25251840 B).
        let per_slot = stock.recurrent().record_slot_bytes + stock.recurrent().ring_slot_bytes;
        assert_eq!(per_slot, 2_621_440 + 184_320);
        let grown = state_bytes(&visit_layers(2)).unwrap() - state_bytes(&visit_layers(1)).unwrap();
        assert_eq!(grown, 9 * per_slot as u64);
        // Every visit owns its slot: a second pass never aliases the first pass's state.
        let slots: Vec<_> = visit_layers(2)
            .iter()
            .map(|layer| match &layer.mixer {
                Mixer::Delta { slot, .. } => (false, *slot),
                Mixer::Attend { slot, .. } => (true, *slot),
            })
            .collect();
        let mut unique = slots.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), slots.len());
    }

    #[test]
    fn the_loop_account_measures_each_pass_of_the_numbered_walk() {
        // The device's own account closure over the real visit list. The per-pass slice keeps
        // its walk-numbered slots; the device gate found `loop_account` None at two passes.
        let layers = visit_layers(2);
        let recurrence = RecurrenceDescriptor {
            passes: 2,
            core: LOOP_CORE,
            adapter: String::new(),
        };
        let core = LOOP_CORE.1 - LOOP_CORE.0 + 1;
        let core_mla = SPEC
            .mla_layers
            .iter()
            .filter(|layer| (LOOP_CORE.0..=LOOP_CORE.1).contains(*layer))
            .count();
        let cells = 4096;
        let account = |layers: &[Layer], recurrence: &RecurrenceDescriptor| {
            layer_visit_report(
                layers,
                recurrence,
                SPEC.layers,
                cells,
                MLA_ROW as u64 * 2,
                // A further pass carries its visits' state only: the taps are one upload.
                |visits| pass_state_layout(visits, 0).and_then(carried_bytes).ok(),
            )
        };
        let report = account(&layers, &recurrence).expect("the looped walk reports its account");
        assert_eq!(report.replay_visits as usize, core);
        assert_eq!(report.logical_visits as usize, layers.len());
        // One further pass carries its nine Delta records and rings (wa: 9*(2621440+184320) =
        // 25251840) and the K/V rows of its two latent-attention visits; no second taps.
        let stock = state_layout(&visit_layers(1), 0).unwrap();
        let per_slot = stock.recurrent().record_slot_bytes + stock.recurrent().ring_slot_bytes;
        assert_eq!(
            report.replay_state_bytes,
            (core - core_mla) as u64 * per_slot as u64
                + core_mla as u64 * cells as u64 * MLA_ROW as u64 * 2
        );
        assert!(account(&visit_layers(1), &RecurrenceDescriptor::stock()).is_none());
    }
}
