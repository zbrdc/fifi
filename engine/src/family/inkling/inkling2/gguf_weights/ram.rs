//! File-backed expert RAM tier. Warm admitted layers once, then use the shared
//! router predictor to request the next visit's pages ahead of CUDA demand.
use std::{cell::RefCell, collections::BTreeMap, ops::Range};

use super::{GgufCuda, GgufTextWeights, MappedFile, TextSpec, bad, expert_layer_order};
use crate::{
    EngError,
    expert_tier::guess::{LayerRouter, RecallMeter, RouterGuess},
    family::{
        inkling::inkling2::cpu_forward::{route, sigmoid},
        mem::{
            HostFacts,
            resource_cost::{RamTierBudget, plan_host_ram_tier, should_issue_predictive_prefetch},
        },
    },
};

pub(super) fn requested_limit() -> Result<Option<u64>, EngError> {
    const NAME: &str = "FIFI_INKLING_CUDA_RAM_EXPERT_MIB";
    let Some(raw) = std::env::var_os(NAME) else {
        return Ok(None);
    };
    if raw == "auto" {
        return Ok(Some(u64::MAX));
    }
    raw.to_str()
        .and_then(|s| s.parse::<u64>().ok())
        .and_then(|n| n.checked_mul(1 << 20))
        .map(Some)
        .ok_or_else(|| bad(format!("{NAME} must be auto or a nonnegative MiB count")))
}

pub(super) struct Stack {
    pub(super) layer: usize,
    parts: [Range<usize>; 2],
    experts: usize,
}

impl Stack {
    fn warm(&self, mapping: &MappedFile) {
        for part in &self.parts {
            let bytes = &mapping.as_ref()[part.clone()];
            // Fault each page without a second anonymous copy. Include the last
            // byte because an unaligned tensor can end on an extra page.
            for value in bytes.iter().step_by(4096).chain(bytes.last()) {
                std::hint::black_box(*value);
            }
        }
    }

    fn bytes(&self) -> u64 {
        self.parts.iter().map(|part| part.len() as u64).sum()
    }

    pub(super) fn ranges(&self, expert: usize) -> [Range<usize>; 2] {
        self.parts.each_ref().map(|part| {
            let stride = part.len() / self.experts;
            let start = part.start + expert * stride;
            start..start + stride
        })
    }
}

struct Prediction {
    stack: Stack,
    router: RouterGuess,
    bias: Vec<f32>,
    count: usize,
}

impl Prediction {
    fn load(
        weights: &GgufTextWeights,
        stack: Stack,
        hidden: usize,
        eps: f32,
        count: usize,
    ) -> Result<Self, EngError> {
        let experts = stack.experts;
        let prefix = format!("model.llm.layers.{}", stack.layer);
        let router = RouterGuess::new(
            vec![LayerRouter {
                router: weights
                    .vec(&format!("{prefix}.mlp.gate.weight"), hidden * experts)?
                    .into_owned()
                    .into(),
                norm_weight: weights
                    .vec(&format!("{prefix}.mlp_norm.weight"), hidden)?
                    .into_owned()
                    .into(),
            }],
            hidden,
            experts,
            eps,
        )
        .map_err(|e| bad(format!("GGUF RAM router: {e:?}")))?;
        let bias = weights
            .vec(&format!("{prefix}.mlp.gate.bias"), experts)?
            .into_owned();
        Ok(Self {
            stack,
            router,
            bias,
            count,
        })
    }
}

pub(super) fn expert_stacks(
    weights: &GgufTextWeights,
    cuda: &GgufCuda,
    spec: &TextSpec,
) -> Result<Vec<Stack>, EngError> {
    let experts = spec.n_routed_experts as usize;
    let mut stacks = Vec::new();
    for layer in expert_layer_order(spec) {
        let part = |key| -> Result<_, EngError> {
            Ok(weights
                .tensor(&format!(
                    "model.llm.layers.{layer}.mlp.experts.{key}_weight"
                ))?
                .0)
        };
        let parts = [part("w13")?, part("w2")?];
        if !parts.iter().all(|t| cuda.expert_dtype(t.kind).is_some()) {
            continue;
        }
        stacks.push(Stack {
            layer,
            parts: parts.map(|t| t.bytes.clone()),
            experts,
        });
    }
    Ok(stacks)
}

const PREDICT_WARMUP_SAMPLES: u64 = 32;

#[derive(Default)]
struct Stats {
    pending: Option<(usize, Vec<u16>)>,
    meter: RecallMeter,
    advice_bytes: u64,
    throttled: u64,
    errors: u64,
}

pub(in crate::family::inkling::inkling2) struct RamExperts {
    predictive: BTreeMap<usize, Prediction>,
    stats: RefCell<Stats>,
    break_even_precision: f64,
    nvme_degraded: bool,
}

impl RamExperts {
    pub(super) fn plan(
        weights: &GgufTextWeights,
        cuda: &GgufCuda,
        spec: &TextSpec,
        eps: f32,
        requested_limit: Option<u64>,
        host_reserve: u64,
    ) -> Result<(Option<Self>, bool), EngError> {
        let limit = RamTierBudget::resolve_requested_limit(requested_limit);
        if limit == 0 {
            return Ok((None, true));
        }
        let mut stacks = expert_stacks(weights, cuda, spec)?;
        stacks.retain(|stack| cuda.streams_layer(stack.layer as u32));
        if stacks.is_empty() {
            return Ok((None, true));
        }
        let admission = match HostFacts::read("Inkling expert RAM", "Inkling") {
            Ok(snapshot) => snapshot,
            Err(e) => {
                eprintln!("Inkling expert RAM prefetch unavailable: {e:?}");
                return Ok((None, true));
            }
        };
        let estimator = cuda.resolved_cost_estimator();
        let stack_bytes: Vec<u64> = stacks.iter().map(Stack::bytes).collect();
        let total: u64 = stack_bytes.iter().sum();
        let hidden = spec.hidden_size as usize;
        let plan = plan_host_ram_tier(
            admission.payload_spare(),
            &estimator,
            &stack_bytes,
            RamTierBudget {
                limit,
                host_reserve,
                experts: spec.n_routed_experts as usize,
                hidden,
                top_k: spec.num_experts_per_tok as usize,
            },
        );
        if plan.admitted_bytes > 0
            && let Err(e) = admission.admit_payload(plan.admitted_bytes, "Inkling expert RAM")
        {
            eprintln!("Inkling expert RAM deferred by HostLedger admission: {e:?}");
            return Ok((None, true));
        }

        let cold_nvme_backing = plan.has_cold_nvme_backing(stacks.len());
        let predictive_map: BTreeMap<usize, usize> =
            plan.predictive_counts.iter().copied().collect();
        let mut predictive = BTreeMap::new();
        for (idx, stack) in stacks.into_iter().enumerate() {
            if plan.warm_indices.contains(&idx) {
                stack.warm(&weights.mapping);
            } else if let Some(&count) = predictive_map.get(&idx) {
                predictive.insert(
                    stack.layer,
                    Prediction::load(weights, stack, hidden, eps, count)?,
                );
            }
        }
        eprintln!(
            "Inkling GGUF expert RAM {}",
            plan.summary_json(total, predictive.len(), estimator.hardware())
        );
        Ok((
            (!predictive.is_empty()).then(|| Self {
                predictive,
                stats: RefCell::default(),
                break_even_precision: plan.break_even_precision,
                nvme_degraded: plan.nvme_degraded,
            }),
            cold_nvme_backing,
        ))
    }

    pub(in crate::family::inkling::inkling2) fn predict(
        &self,
        layer: usize,
        hidden: impl FnOnce() -> Vec<f32>,
        mapping: &MappedFile,
        cached: impl Fn(usize) -> bool,
    ) {
        let Some(target) = self.predictive.get(&layer) else {
            return;
        };
        let mut stats = self.stats.borrow_mut();
        stats.pending = None;
        let mut scores = vec![0.; target.bias.len()];
        if target.router.logits(0, &hidden(), &mut scores).is_err() {
            return;
        }
        scores.iter_mut().for_each(|v| *v = sigmoid(*v));
        let Ok(ids) = route(&scores, &target.bias, target.count) else {
            return;
        };
        let (hits, total) = stats.meter.counts();
        if should_issue_predictive_prefetch(
            stats.meter.samples(),
            hits,
            total,
            PREDICT_WARMUP_SAMPLES,
            self.break_even_precision,
            self.nvme_degraded,
        ) {
            for expert in ids.iter().copied().filter(|&id| !cached(id)) {
                for range in target.stack.ranges(expert) {
                    let len = range.len();
                    match mapping.prefetch(range) {
                        Ok(()) => stats.advice_bytes += len as u64,
                        Err(_) => stats.errors += 1,
                    }
                }
            }
        } else {
            stats.throttled += 1;
        }
        stats.pending = Some((layer, ids.into_iter().map(|id| id as u16).collect()));
    }

    pub(super) fn observe(&self, layer: usize, selected: &[usize]) {
        let mut stats = self.stats.borrow_mut();
        if let Some((target, predicted)) = stats.pending.take()
            && target == layer
        {
            let actual: Vec<_> = selected.iter().map(|&id| id as u16).collect();
            stats.meter.add(&predicted, &actual);
            if stats.meter.samples().is_power_of_two() {
                let (hits, total) = stats.meter.counts();
                eprintln!(
                    "Inkling GGUF RAM predictions {}",
                    serde_json::json!({
                        "visits": stats.meter.samples(), "hits": hits, "selected": total,
                        "advice_bytes": stats.advice_bytes, "throttled_predictions": stats.throttled,
                        "advice_errors": stats.errors,
                        "break_even_precision": (self.break_even_precision * 1000.0).round() / 1000.0,
                    })
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicted_expert_selects_only_its_two_gguf_ranges() {
        let stack = Stack {
            layer: 7,
            parts: [11..41, 90..105],
            experts: 3,
        };
        assert_eq!(stack.bytes(), 45);
        assert_eq!(stack.ranges(0), [11..21, 90..95]);
        assert_eq!(stack.ranges(2), [31..41, 100..105]);
    }
}
