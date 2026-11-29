//! Floodgates self-speculative drafting for looped language models (arXiv:2611.33896).
//!
//! Looped models (such as SenseNova-Loop 9B and Inkling 2 Mini) execute a shared core block range
//! repeatedly across `full_passes` passes (`prelude + full_passes * core + coda`). Floodgates
//! accelerates lossless decoding by:
//!
//! 1. **Shallow-loop multi-token drafting**: running `shallow_passes < full_passes` passes over
//!    `[anchor, mask_token * (block_size - 1)]` (parallel mask-suffix mode) or single-token shallow
//!    early-exit (zero-adapter feasibility mode).
//! 2. **Deep prefix KV cache reuse**: mapping every shallow visit to its corresponding final-pass
//!    full-depth KV/state slot (`ShallowPassPlan::deep_prefix_slots`) so the shallow drafter reads
//!    full-depth prefix context without maintaining duplicate caches or mutating committed prefix
//!    state.
//! 3. **Optional low-rank adapters (LoRA)**: applying lightweight drafting-only adapters
//!    (`y += (alpha / rank) * B * (A * x)`) during shallow drafting while leaving full-depth
//!    verification weights untouched.
//! 4. **Elastic drafting**: dynamically choosing `shallow_passes` within `min_passes..=max_passes`
//!    from online per-position acceptance and measured step costs without retraining.

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared Floodgates drafter staged for looped-model serving integration"
    )
)]

use std::collections::HashMap;
use std::path::Path;

use super::{
    accept::Accepted,
    driver::{Drafter, Proposal, TargetConditioning},
    planner::VerifyCostModel,
    stats::SpecStats,
    window::Window,
};
use crate::{
    EngError,
    weights::{GgufLimits, GgufWeights, MetaValue, dequantize},
};

const MAX_LORA_HEADER_BYTES: u64 = 16 << 20;
const MAX_LORA_TENSOR_BYTES: u64 = 512 << 20;

fn bad(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("Floodgates: {}", detail.into()))
}

/// Structural loop geometry shared across all looped model families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoopedTopology {
    /// Physical layers run once before the loop (`0..prelude_layers`).
    pub(crate) prelude_layers: usize,
    /// First physical layer inside the repeated core, inclusive.
    pub(crate) core_start: usize,
    /// One past the last physical layer inside the repeated core, exclusive.
    pub(crate) core_end: usize,
    /// Number of passes over `core_start..core_end` in full-depth target verification.
    pub(crate) full_passes: usize,
    /// Physical layers run once after the loop (`core_end..core_end + coda_layers`).
    pub(crate) coda_layers: usize,
}

impl LoopedTopology {
    pub(crate) fn new(
        prelude_layers: usize,
        core_start: usize,
        core_end: usize,
        full_passes: usize,
        coda_layers: usize,
    ) -> Result<Self, EngError> {
        if core_start != prelude_layers || core_end <= core_start || full_passes < 2 {
            return Err(bad(format!(
                "invalid looped topology: prelude={prelude_layers} core={core_start}..{core_end} passes={full_passes}"
            )));
        }
        Ok(Self {
            prelude_layers,
            core_start,
            core_end,
            full_passes,
            coda_layers,
        })
    }

    /// Standard SenseNova-Loop 9B geometry (`prelude 0..4`, `core 4..28 x 2`, `coda 28..32` = 56 visits).
    pub(crate) fn sensenova_loop_9b() -> Self {
        Self {
            prelude_layers: 4,
            core_start: 4,
            core_end: 28,
            full_passes: 2,
            coda_layers: 4,
        }
    }

    /// Standard Inkling 2 Mini geometry (`prelude 0..6`, `core 6..18 x 3`, `coda 18..24` = 48 visits).
    pub(crate) fn inkling2_mini() -> Self {
        Self {
            prelude_layers: 6,
            core_start: 6,
            core_end: 18,
            full_passes: 3,
            coda_layers: 6,
        }
    }

    pub(crate) fn core_width(&self) -> usize {
        self.core_end - self.core_start
    }

    pub(crate) fn physical_layers(&self) -> usize {
        self.prelude_layers + self.core_width() + self.coda_layers
    }

    pub(crate) fn full_visits(&self) -> usize {
        self.prelude_layers + self.full_passes * self.core_width() + self.coda_layers
    }

    /// Builds a shallow draft schedule using `shallow_passes` (`1..full_passes`) with deep
    /// final-pass prefix KV slot reuse (Floodgates paper default).
    pub(crate) fn shallow_plan(&self, shallow_passes: usize) -> Result<ShallowPassPlan, EngError> {
        self.shallow_plan_with(shallow_passes, KvSlotAlignment::DeepFinalPass)
    }

    /// Builds a shallow draft schedule with pass-aligned core KV slots (`0..prelude + p*core`) and
    /// full-depth coda KV slots (`full_coda_start..full_visits`), matching looped architectures
    /// that keep one distinct KV slot per pass-visit and cross-pass message banks (e.g. Inkling 2).
    pub(crate) fn shallow_plan_pass_aligned(
        &self,
        shallow_passes: usize,
    ) -> Result<ShallowPassPlan, EngError> {
        self.shallow_plan_with(shallow_passes, KvSlotAlignment::PassAligned)
    }

    /// Builds a shallow draft schedule using `shallow_passes` (`1..full_passes`) and the requested
    /// [`KvSlotAlignment`].
    pub(crate) fn shallow_plan_with(
        &self,
        shallow_passes: usize,
        alignment: KvSlotAlignment,
    ) -> Result<ShallowPassPlan, EngError> {
        if shallow_passes == 0 || shallow_passes >= self.full_passes {
            return Err(bad(format!(
                "shallow_passes ({shallow_passes}) must be in 1..{}",
                self.full_passes
            )));
        }
        let core_w = self.core_width();
        let total = self.prelude_layers + shallow_passes * core_w + self.coda_layers;
        let mut visits = Vec::with_capacity(total);
        let mut deep_prefix_slots = Vec::with_capacity(total);

        // Prelude visits map 1:1 to full-depth prelude slots.
        for phys in 0..self.prelude_layers {
            visits.push(ShallowVisit {
                physical_layer: phys,
                pass: 0,
                deep_kv_slot: phys,
            });
            deep_prefix_slots.push(phys);
        }

        let pass_offset = match alignment {
            KvSlotAlignment::PassAligned => 0,
            KvSlotAlignment::DeepFinalPass => self.full_passes - shallow_passes,
        };
        for p in 0..shallow_passes {
            let deep_pass = pass_offset + p;
            for offset in 0..core_w {
                let phys = self.core_start + offset;
                let deep_slot = self.prelude_layers + deep_pass * core_w + offset;
                visits.push(ShallowVisit {
                    physical_layer: phys,
                    pass: p,
                    deep_kv_slot: deep_slot,
                });
                deep_prefix_slots.push(deep_slot);
            }
        }

        // Coda visits always map 1:1 to committed full-depth coda slots.
        let full_coda_start = self.prelude_layers + self.full_passes * core_w;
        for offset in 0..self.coda_layers {
            let phys = self.core_end + offset;
            let deep_slot = full_coda_start + offset;
            visits.push(ShallowVisit {
                physical_layer: phys,
                pass: shallow_passes,
                deep_kv_slot: deep_slot,
            });
            deep_prefix_slots.push(deep_slot);
        }

        Ok(ShallowPassPlan {
            topology: *self,
            shallow_passes,
            alignment,
            visits,
            deep_prefix_slots,
        })
    }
}

/// How shallow core passes map onto the target's per-visit committed prefix KV slots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum KvSlotAlignment {
    /// Core pass `p` reads committed pass-`p` KV slots (`prelude + p * core_w + offset`) while
    /// the coda reads the committed full-depth coda slots (`full_coda_start + offset`). Exact
    /// alignment for distinct-slot looped models with cross-pass message banks (Inkling 2).
    #[default]
    PassAligned,
    /// Core passes top-align to the final full-depth passes (`full_passes - shallow_passes + p`)
    /// so the last shallow pass conditions on the deepest prefix KV cache (Floodgates paper).
    DeepFinalPass,
}

/// One visit in a shallow Floodgates draft pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShallowVisit {
    /// Physical weight layer index (`blk.<physical_layer>`).
    pub(crate) physical_layer: usize,
    /// Shallow pass ordinal (`0..shallow_passes` for core, `0` for prelude, `shallow_passes` for coda).
    pub(crate) pass: usize,
    /// Full-depth target visit slot whose committed prefix KV/state this visit reads (`pos < prefix_len`).
    pub(crate) deep_kv_slot: usize,
}

/// Concrete shallow-loop execution plan with deep-prefix KV reuse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShallowPassPlan {
    pub(crate) topology: LoopedTopology,
    pub(crate) shallow_passes: usize,
    pub(crate) alignment: KvSlotAlignment,
    pub(crate) visits: Vec<ShallowVisit>,
    pub(crate) deep_prefix_slots: Vec<usize>,
}

impl ShallowPassPlan {
    /// Fraction of full-depth visits executed by one shallow pass (`H_shallow / 1_solo_step`).
    pub(crate) fn visit_ratio(&self) -> f64 {
        self.visits.len() as f64 / self.topology.full_visits() as f64
    }

    /// Minimum mean committed tokens `E[accepted + 1]` needed to beat `target_speedup` given
    /// verify window cost `verify_cost_steps` (in solo steps).
    pub(crate) fn break_even_tokens(&self, verify_cost_steps: f64, target_speedup: f64) -> f64 {
        target_speedup * (verify_cost_steps + self.visit_ratio())
    }
}

/// Low-rank adapter `(A, B)` for one linear projection (`delta_y = scale * B * (A * x)`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LoraMatrix {
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) rank: usize,
    pub(crate) scale: f32,
    /// Row-major `[rank, in_dim]`.
    pub(crate) a: Vec<f32>,
    /// Row-major `[out_dim, rank]`.
    pub(crate) b: Vec<f32>,
}

impl LoraMatrix {
    pub(crate) fn new(
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
        a: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<Self, EngError> {
        if in_dim == 0 || out_dim == 0 || rank == 0 || !alpha.is_finite() {
            return Err(bad("invalid LoRA dimensions or alpha"));
        }
        if a.len() != rank * in_dim || b.len() != out_dim * rank {
            return Err(bad("LoRA A/B payload length mismatch"));
        }
        Ok(Self {
            in_dim,
            out_dim,
            rank,
            scale: alpha / rank as f32,
            a,
            b,
        })
    }

    /// Accumulates `scale * B * (A * x)` into `y` without mutating base weights.
    pub(crate) fn add_into(&self, x: &[f32], y: &mut [f32]) -> Result<(), EngError> {
        if x.len() != self.in_dim || y.len() != self.out_dim {
            return Err(bad(format!(
                "LoRA apply shape mismatch: x={} (want {}), y={} (want {})",
                x.len(),
                self.in_dim,
                y.len(),
                self.out_dim
            )));
        }
        let mut mid = vec![0.0f32; self.rank];
        for (r, m) in mid.iter_mut().enumerate() {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            *m = row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>() * self.scale;
        }
        for (o, dst) in y.iter_mut().enumerate() {
            let row = &self.b[o * self.rank..(o + 1) * self.rank];
            *dst += row.iter().zip(&mid).map(|(w, v)| w * v).sum::<f32>();
        }
        Ok(())
    }
}

/// Optional drafting-only LoRA bundle keyed by base tensor name (e.g. `blk.6.attn_q.weight`).
#[derive(Clone, Debug, Default)]
pub(crate) struct FloodgatesLora {
    alpha: f32,
    adapters: HashMap<String, LoraMatrix>,
}

impl FloodgatesLora {
    pub(crate) fn empty() -> Self {
        Self {
            alpha: 1.0,
            adapters: HashMap::new(),
        }
    }

    pub(crate) fn insert(&mut self, base_tensor: impl Into<String>, matrix: LoraMatrix) {
        self.adapters.insert(base_tensor.into(), matrix);
    }

    pub(crate) fn get(&self, base_tensor: &str) -> Option<&LoraMatrix> {
        self.adapters.get(base_tensor)
    }

    pub(crate) fn len(&self) -> usize {
        self.adapters.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    /// Loads standard GGUF LoRA pairs (`<base>.lora_a` and `<base>.lora_b`) with `general.lora.alpha`.
    pub(crate) fn open_gguf(path: &Path) -> Result<Self, EngError> {
        let weights = GgufWeights::open_any_type(
            path,
            GgufLimits {
                max_header_bytes: MAX_LORA_HEADER_BYTES,
                max_tensor_bytes: MAX_LORA_TENSOR_BYTES,
            },
            None,
        )?;
        weights.require_single_file("Floodgates LoRA")?;
        let alpha = match weights.header().meta("general.lora.alpha") {
            Some(MetaValue::F32(v)) if v.is_finite() && *v > 0.0 => *v,
            None => 1.0,
            _ => return Err(bad("invalid general.lora.alpha metadata")),
        };
        let mut bases = Vec::new();
        for tensor in weights.header().tensors() {
            if let Some(base) = tensor.name().strip_suffix(".lora_a") {
                bases.push(base.to_owned());
            }
        }
        if bases.is_empty() {
            return Err(bad("LoRA GGUF contains no *.lora_a tensors"));
        }
        let mut adapters = HashMap::with_capacity(bases.len());
        for base in bases {
            let a_name = format!("{base}.lora_a");
            let b_name = format!("{base}.lora_b");
            let ta = weights
                .header()
                .tensor(&a_name)
                .ok_or_else(|| bad(format!("missing {a_name}")))?;
            let tb = weights
                .header()
                .tensor(&b_name)
                .ok_or_else(|| bad(format!("missing {b_name}")))?;
            if ta.dims().len() != 2 || tb.dims().len() != 2 {
                return Err(bad(format!("LoRA tensors for {base} must be 2D")));
            }
            let (in_dim, rank) = (ta.dims()[0] as usize, ta.dims()[1] as usize);
            let (rank_b, out_dim) = (tb.dims()[0] as usize, tb.dims()[1] as usize);
            if rank != rank_b {
                return Err(bad(format!(
                    "LoRA rank mismatch for {base}: A rank={rank}, B rank={rank_b}"
                )));
            }
            let (ty_a, raw_a) = weights.read_tensor(&a_name)?;
            let (ty_b, raw_b) = weights.read_tensor(&b_name)?;
            let a = dequantize(ty_a, &raw_a)?;
            let b = dequantize(ty_b, &raw_b)?;
            adapters.insert(base, LoraMatrix::new(in_dim, out_dim, rank, alpha, a, b)?);
        }
        Ok(Self { alpha, adapters })
    }
}

/// Configuration for [`FloodgatesDrafter`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FloodgatesConfig {
    pub(crate) topology: LoopedTopology,
    /// Minimum shallow passes (typically 1).
    pub(crate) min_passes: usize,
    /// Maximum shallow passes (`< topology.full_passes`).
    pub(crate) max_passes: usize,
    /// Number of parallel draft tokens proposed per round (`block_size - 1`).
    pub(crate) draft_tokens: usize,
    /// Optional mask token id appended for parallel mask-suffix drafting; `None` selects
    /// single-step zero-adapter shallow early-exit mode.
    pub(crate) mask_token_id: Option<u32>,
    /// Enable elastic pass-count adjustment between `min_passes..=max_passes`.
    pub(crate) elastic: bool,
    /// Prefix KV slot mapping policy for shallow core passes.
    pub(crate) kv_alignment: KvSlotAlignment,
}

impl FloodgatesConfig {
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.min_passes == 0
            || self.min_passes > self.max_passes
            || self.max_passes >= self.topology.full_passes
        {
            return Err(bad(format!(
                "pass range {}..={} invalid for full_passes={}",
                self.min_passes, self.max_passes, self.topology.full_passes
            )));
        }
        if self.draft_tokens == 0 {
            return Err(bad("draft_tokens must be positive"));
        }
        Ok(())
    }
}

/// Elastic drafting controller selecting the best shallow pass count (`min_passes..=max_passes`)
/// from online acceptance observations and step-cost ratios.
#[derive(Clone, Debug)]
pub(crate) struct ElasticPassController {
    min_passes: usize,
    max_passes: usize,
    /// Exponential moving average of `accepted + 1` tokens per round for each pass count.
    ema_tokens: Vec<f64>,
    /// Number of windows observed for each pass count.
    samples: Vec<u64>,
    /// Visit ratio (`shallow_visits / full_visits`) for each pass count.
    draft_ratios: Vec<f64>,
    active_passes: usize,
}

impl ElasticPassController {
    pub(crate) fn new(topology: LoopedTopology, min_passes: usize, max_passes: usize) -> Self {
        let span = max_passes.saturating_sub(min_passes) + 1;
        let mut draft_ratios = Vec::with_capacity(span);
        for p in min_passes..=max_passes {
            let ratio = topology
                .shallow_plan(p)
                .map(|plan| plan.visit_ratio())
                .unwrap_or(1.0);
            draft_ratios.push(ratio);
        }
        Self {
            min_passes,
            max_passes,
            ema_tokens: vec![2.0; span],
            samples: vec![0; span],
            draft_ratios,
            active_passes: min_passes,
        }
    }

    pub(crate) fn active_passes(&self) -> usize {
        self.active_passes
    }

    /// Updates the EMA for the pass count used and selects the pass count maximizing
    /// `E[tokens] / (verify_ratio + draft_ratio)`.
    pub(crate) fn observe(
        &mut self,
        passes_used: usize,
        emitted_tokens: usize,
        verify_ratio: f64,
    ) -> usize {
        if (self.min_passes..=self.max_passes).contains(&passes_used) {
            let idx = passes_used - self.min_passes;
            let obs = emitted_tokens.max(1) as f64;
            if self.samples[idx] == 0 {
                self.ema_tokens[idx] = obs;
            } else {
                const ALPHA: f64 = 0.2;
                self.ema_tokens[idx] = (1.0 - ALPHA) * self.ema_tokens[idx] + ALPHA * obs;
            }
            self.samples[idx] += 1;
        }
        // Probe any untested pass count once before locking onto the best rate.
        if let Some(unseen) = self.samples.iter().position(|&n| n == 0) {
            self.active_passes = self.min_passes + unseen;
            return self.active_passes;
        }
        let mut best_idx = 0;
        let mut best_rate = f64::NEG_INFINITY;
        for idx in 0..self.ema_tokens.len() {
            let cost = (verify_ratio + self.draft_ratios[idx]).max(1e-6);
            let rate = self.ema_tokens[idx] / cost;
            if rate > best_rate {
                best_rate = rate;
                best_idx = idx;
            }
        }
        self.active_passes = self.min_passes + best_idx;
        self.active_passes
    }
}

/// Model-side shallow-loop execution hook consumed by [`FloodgatesDrafter`].
///
/// Implementations run the model's shared layers along `plan` while reading committed prefix
/// positions `< prefix_len` from `plan.deep_prefix_slots` and never mutating committed target
/// KV/recurrent state.
pub(crate) trait ShallowLoopDraft {
    /// Runs one shallow-loop pass over `inputs` (`[anchor]` for early-exit or
    /// `[anchor, mask * k]` for parallel mask-suffix) using `plan` and optional `lora`, returning
    /// draft token ids (one per position to propose, up to `room`) and optional per-token scores.
    fn draft_shallow(
        &mut self,
        inputs: &[u32],
        prefix_len: usize,
        plan: &ShallowPassPlan,
        lora: &FloodgatesLora,
        room: usize,
    ) -> Result<Proposal, EngError>;
}

impl<S: ShallowLoopDraft + ?Sized> ShallowLoopDraft for Box<S> {
    fn draft_shallow(
        &mut self,
        inputs: &[u32],
        prefix_len: usize,
        plan: &ShallowPassPlan,
        lora: &FloodgatesLora,
        room: usize,
    ) -> Result<Proposal, EngError> {
        (**self).draft_shallow(inputs, prefix_len, plan, lora, room)
    }
}

/// Unified Floodgates self-speculative drafter implementing [`Drafter`].
pub(crate) struct FloodgatesDrafter<S> {
    source: S,
    config: FloodgatesConfig,
    lora: FloodgatesLora,
    plans: Vec<ShallowPassPlan>,
    elastic: ElasticPassController,
    last_passes: usize,
    stats: SpecStats,
    cost_model: VerifyCostModel,
}

impl<S: ShallowLoopDraft> FloodgatesDrafter<S> {
    pub(crate) fn new(
        source: S,
        config: FloodgatesConfig,
        lora: FloodgatesLora,
    ) -> Result<Self, EngError> {
        config.validate()?;
        let mut plans = Vec::with_capacity(config.max_passes - config.min_passes + 1);
        for p in config.min_passes..=config.max_passes {
            plans.push(config.topology.shallow_plan_with(p, config.kv_alignment)?);
        }
        let elastic =
            ElasticPassController::new(config.topology, config.min_passes, config.max_passes);
        let last_passes = config.min_passes;
        Ok(Self {
            source,
            config,
            lora,
            plans,
            elastic,
            last_passes,
            stats: SpecStats::default(),
            cost_model: VerifyCostModel::new(1.0, 0.0, 0.0),
        })
    }

    pub(crate) fn config(&self) -> &FloodgatesConfig {
        &self.config
    }

    pub(crate) fn lora(&self) -> &FloodgatesLora {
        &self.lora
    }

    pub(crate) fn active_passes(&self) -> usize {
        if self.config.elastic {
            self.elastic.active_passes()
        } else {
            self.config.min_passes
        }
    }

    pub(crate) fn stats(&self) -> &SpecStats {
        &self.stats
    }

    pub(crate) fn plan_for(&self, passes: usize) -> &ShallowPassPlan {
        &self.plans[passes - self.config.min_passes]
    }
}

impl<S: ShallowLoopDraft> Drafter for FloodgatesDrafter<S> {
    fn propose(&mut self, history: &[u32], room: usize) -> Result<Proposal, EngError> {
        let Some((&anchor, committed)) = history.split_last() else {
            return Ok(Proposal::default());
        };
        if room == 0 {
            return Ok(Proposal::default());
        }
        let draft_cap = room.min(self.config.draft_tokens);
        let passes = self.active_passes();
        self.last_passes = passes;
        let plan = &self.plans[passes - self.config.min_passes];
        let inputs = match self.config.mask_token_id {
            Some(mask) => {
                let mut block = Vec::with_capacity(1 + draft_cap);
                block.push(anchor);
                block.resize(1 + draft_cap, mask);
                block
            }
            None => vec![anchor],
        };
        let mut proposal =
            self.source
                .draft_shallow(&inputs, committed.len(), plan, &self.lora, draft_cap)?;
        proposal.tokens.truncate(draft_cap);
        proposal.scores.truncate(proposal.tokens.len());
        Ok(proposal)
    }

    fn propose_conditioned(
        &mut self,
        history: &[u32],
        room: usize,
        _target: Option<TargetConditioning<'_>>,
    ) -> Result<Proposal, EngError> {
        self.propose(history, room)
    }

    fn observe(&mut self, window: &Window, accepted: &Accepted) -> Result<(), EngError> {
        let rows = window.rows();
        self.stats.window(rows, accepted.tokens.len());
        if self.config.elastic {
            let solo = self.cost_model.forward_ms(1).max(1e-6);
            let verify_ratio = (self.cost_model.forward_ms(rows) / solo).max(1.0);
            self.elastic
                .observe(self.last_passes, accepted.tokens.len(), verify_ratio);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::{
        sampler::Sampler,
        session::TokenStepper,
        speculate::driver::{Speculator, WindowModel},
        step::verify::{StepVerifyBackend, StepWindowModel},
    };

    #[test]
    fn sensenova_and_inkling_topologies_map_deep_prefix_slots_to_final_loop_pass() {
        // SenseNova-Loop 9B: prelude 0..4, core 4..28 x 2 (slots 4..28 and 28..52), coda 52..56.
        let sn = LoopedTopology::sensenova_loop_9b();
        assert_eq!(sn.full_visits(), 56);
        let plan = sn.shallow_plan(1).expect("1-pass plan");
        assert_eq!(plan.visits.len(), 32);
        assert_eq!(plan.deep_prefix_slots[0..4], [0, 1, 2, 3]);
        // Shallow core reads pass-1 (final-loop) slots 28..52!
        assert_eq!(plan.deep_prefix_slots[4], 28);
        assert_eq!(plan.deep_prefix_slots[27], 51);
        assert_eq!(plan.deep_prefix_slots[28..32], [52, 53, 54, 55]);
        assert!((plan.visit_ratio() - (32.0 / 56.0)).abs() < 1e-9);

        // Inkling 2 Mini: prelude 0..6, core 6..18 x 3 (slots 6..18, 18..30, 30..42), coda 42..48.
        let ink = LoopedTopology::inkling2_mini();
        assert_eq!(ink.full_visits(), 48);
        let p1 = ink.shallow_plan(1).expect("1-pass inkling");
        assert_eq!(p1.visits.len(), 24);
        assert_eq!(p1.deep_prefix_slots[6], 30); // pass-2 final-loop slot for phys layer 6
        assert_eq!(p1.deep_prefix_slots[18], 42); // coda
        let p2 = ink.shallow_plan(2).expect("2-pass inkling");
        assert_eq!(p2.visits.len(), 36);
        assert_eq!(p2.deep_prefix_slots[6], 18); // pass-1
        assert_eq!(p2.deep_prefix_slots[18], 30); // pass-2 final-loop
        assert_eq!(p2.deep_prefix_slots[30], 42); // coda

        // Pass-aligned Inkling 2 Mini plan: Pass-0 reads 0..18, Coda reads committed 42..48.
        let p1_aligned = ink
            .shallow_plan_pass_aligned(1)
            .expect("pass-aligned 1-pass inkling");
        assert_eq!(p1_aligned.visits.len(), 24);
        assert_eq!(p1_aligned.deep_prefix_slots[0..6], [0, 1, 2, 3, 4, 5]);
        assert_eq!(p1_aligned.deep_prefix_slots[6], 6);
        assert_eq!(p1_aligned.deep_prefix_slots[17], 17);
        assert_eq!(
            p1_aligned.deep_prefix_slots[18..24],
            [42, 43, 44, 45, 46, 47]
        );
    }

    #[test]
    fn lora_matrix_matches_exact_low_rank_formula() {
        // rank=2, in=3, out=2, alpha=4 => scale=2.0
        let lora = LoraMatrix::new(
            3,
            2,
            2,
            4.0,
            vec![1.0, 2.0, 0.0, 0.0, 1.0, 1.0],
            vec![1.0, -1.0, 2.0, 0.5],
        )
        .expect("lora");
        let x = [2.0, 3.0, 4.0];
        // A*x = [8, 7], scaled by 2 => [16, 14]
        // B*(scale*A*x) = [16 - 14, 32 + 7] = [2, 39]
        let mut y = [10.0, -5.0];
        lora.add_into(&x, &mut y).expect("add");
        assert!((y[0] - 12.0).abs() < 1e-6);
        assert!((y[1] - 34.0).abs() < 1e-6);
    }

    #[test]
    fn elastic_controller_prefers_higher_pass_when_acceptance_justifies_cost() {
        let mut ctrl = ElasticPassController::new(LoopedTopology::inkling2_mini(), 1, 2);
        // 1-pass yields only 1.1 tokens/round (cost ~1.3 + 0.5 = 1.8 => 0.61 tok/step)
        // 2-pass yields 4.0 tokens/round (cost ~1.3 + 0.75 = 2.05 => 1.95 tok/step)
        for _ in 0..5 {
            ctrl.observe(1, 1, 1.3);
            ctrl.observe(2, 4, 1.3);
        }
        assert_eq!(ctrl.active_passes(), 2);
    }

    struct FakeShallow {
        seen_inputs: Vec<Vec<u32>>,
        seen_passes: Vec<usize>,
    }

    impl ShallowLoopDraft for FakeShallow {
        fn draft_shallow(
            &mut self,
            inputs: &[u32],
            _prefix_len: usize,
            plan: &ShallowPassPlan,
            _lora: &FloodgatesLora,
            room: usize,
        ) -> Result<Proposal, EngError> {
            self.seen_inputs.push(inputs.to_vec());
            self.seen_passes.push(plan.shallow_passes);
            // Propose anchor+1, anchor+2, ... up to room.
            let anchor = inputs[0];
            let count = inputs.len().saturating_sub(1).max(1).min(room);
            Ok(Proposal {
                tokens: (1..=count).map(|k| anchor + k as u32).collect(),
                scores: vec![0.9; count],
            })
        }
    }

    struct CountingTarget {
        vocab: usize,
        pos: usize,
    }

    impl StepVerifyBackend for CountingTarget {
        const OPERATION: &'static str = "floodgates-test";
        fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
            self.pos = pos + tokens.len();
            Ok(())
        }
        fn decode_row_logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngError> {
            self.pos = pos + 1;
            let mut logits = vec![-10.0f32; self.vocab];
            let next = ((token + 1) as usize).min(self.vocab - 1);
            logits[next] = 10.0;
            Ok(logits)
        }
        fn verify_rows_logits(
            &mut self,
            tokens: &[u32],
            pos: usize,
        ) -> Result<Vec<Vec<f32>>, EngError> {
            self.pos = pos + tokens.len();
            Ok(tokens
                .iter()
                .map(|&t| {
                    let mut logits = vec![-10.0f32; self.vocab];
                    let next = ((t + 1) as usize).min(self.vocab - 1);
                    logits[next] = 10.0;
                    logits
                })
                .collect())
        }
        fn reset(&mut self) -> Result<(), EngError> {
            self.pos = 0;
            Ok(())
        }
        fn reset_running(&mut self) -> Result<(), EngError> {
            self.pos = 0;
            Ok(())
        }
        fn kept_bytes(&self) -> u64 {
            0
        }
        fn keep(&self, rows: usize) -> Result<crate::family::session::Kept, EngError> {
            Ok(crate::family::session::Kept {
                rows,
                parts: Vec::new(),
            })
        }
        fn put_back(&mut self, kept: &crate::family::session::Kept) -> Result<(), EngError> {
            self.pos = kept.rows;
            Ok(())
        }
    }

    #[test]
    fn floodgates_drafter_runs_losslessly_through_shared_step_window_model() {
        let cfg = FloodgatesConfig {
            topology: LoopedTopology::inkling2_mini(),
            min_passes: 1,
            max_passes: 2,
            draft_tokens: 3,
            mask_token_id: Some(99),
            elastic: true,
            kv_alignment: KvSlotAlignment::PassAligned,
        };
        let drafter = FloodgatesDrafter::new(
            FakeShallow {
                seen_inputs: Vec::new(),
                seen_passes: Vec::new(),
            },
            cfg,
            FloodgatesLora::empty(),
        )
        .expect("floodgates");

        let mut model = StepWindowModel::over(CountingTarget { vocab: 128, pos: 0 });
        let mut spec = Speculator::new(drafter, 4);

        model.feed_rows(&[1]).expect("feed");
        let mut sampler = Sampler::greedy();
        let prop = spec.drafter.propose(&[1, 2], 4).expect("propose");
        assert_eq!(prop.tokens, [3, 4, 5]);
        assert_eq!(spec.drafter.source.seen_inputs[0], [2, 99, 99, 99]);

        let mut win_inputs = vec![2];
        win_inputs.extend_from_slice(&prop.tokens);
        model.run_window(&win_inputs).expect("verify window");
        let mut drawn = Vec::new();
        for row in 0..win_inputs.len() {
            drawn.push(model.draw(row, &mut sampler, 128).expect("draw"));
        }
        // CountingTarget predicts t+1 for every row: [3, 4, 5, 6] => all 3 drafts accepted + bonus 6!
        assert_eq!(drawn, [3, 4, 5, 6]);
        let commit = super::super::window::Commit {
            kept_rows: 4,
            discarded_rows: 0,
            committed_rows: 1 + 4,
            state_slot: 0,
        };
        model.commit_window(&commit).expect("commit");
        assert_eq!(model.fed(), 5);
    }
}
