//! The budget receipt of one request: which limits bounded the output cap, how the cap is shared
//! between reasoning and the answer, whether a larger cap would fit the context, and how the
//! request ended. Planned at admission and completed when the request's line is written
//! (`docs/plans/elastic-adaptive-execution.md`, section 7, E2). The budget fields carry the
//! continuation harness's receipt names, so the two records join without a translation.
//!
//! The plan attaches to the request's log after the prompt-length check: a refusal before it
//! carries no `fifi_budget`, and a refusal after it carries the planned part with
//! `termination: error`. The `x-fifi-budget` header carries the planned part on the chat and
//! completion responses only.

use serde::Serialize;

use super::wire::FinishReason;

/// A limit that can bound the output cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Limit {
    /// The request's `max_tokens` or `max_completion_tokens`.
    RequestCap,
    /// The server's default cap, for a request that set none.
    PolicyCap,
    /// The context limit.
    Context,
}

/// A limit and the value it offered the budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ConstrainedBy {
    pub(crate) limit: Limit,
    pub(crate) value: u32,
}

/// How a request ended. These are the classes of the continuation harness's termination
/// list that the server observes; its other classes (stagnation, stall, resource and lease
/// exhaustion) are the harness's own and never appear here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Termination {
    /// End of sequence, a stop string or a tool call.
    ModelStop,
    /// The cap that bounded the budget was reached.
    BudgetExhausted,
    /// The context limit, not the request's cap, was reached: a `length` finish under a clamped
    /// cap. The cap then equals the context's room, and the job's context limit is the entry's
    /// (`factory::start_engine` gives both one value), so the context ends the job with the cap.
    /// A cap that equals the room without a clamp ends as `budget_exhausted`.
    ContextExhausted,
    Cancelled,
    Error,
}

/// Whether a larger cap would fit the context, and the limits that prevent it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ExpansionEligibility {
    pub(crate) eligible: bool,
    pub(crate) blocked_by: Vec<Limit>,
}

/// The budget as admission planned it. Every choice of a request shares it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct BudgetPlan {
    /// The cap the request resolved to: its own field, or the server default.
    pub(crate) requested_budget: u32,
    /// The cap the jobs run with, after the context limit.
    pub(crate) effective_budget: u32,
    /// Every limit that bounded the effective cap, with the value it offered.
    pub(crate) constraining_resources: Vec<ConstrainedBy>,
    pub(crate) context_limit: u32,
    pub(crate) prompt_tokens: u32,
    /// The context limit less the prompt, at admission.
    pub(crate) available_context: u32,
    /// The tokens reasoning may use. With thinking on, the whole budget: one pool, and the
    /// answer gets what reasoning leaves. Nothing is reserved today.
    pub(crate) reasoning_capacity: u32,
    /// The tokens the answer may use.
    pub(crate) answer_capacity: u32,
    /// `shared` when thinking is on, else `answer_only`.
    pub(crate) capacity_policy: &'static str,
    pub(crate) expansion_eligibility: ExpansionEligibility,
}

/// The plan and what the request made of it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct BudgetReceipt {
    #[serde(flatten)]
    pub(crate) plan: BudgetPlan,
    /// The tokens the request generated.
    pub(crate) consumed_tokens: u32,
    /// The context limit less the prompt and the generated tokens, at the end.
    pub(crate) remaining_context: u32,
    pub(crate) termination: Termination,
    /// The finish reason the client saw, the error code, or `cancelled`.
    pub(crate) termination_detail: String,
}

impl BudgetPlan {
    /// `cap_source` names the request field that set the cap (`max_tokens`,
    /// `max_completion_tokens` or `default`); `effective` is the cap after the context clamp.
    pub(crate) fn new(
        requested: u32,
        effective: u32,
        cap_source: &str,
        context_limit: u32,
        prompt_tokens: u32,
        thinking_enabled: bool,
    ) -> Self {
        let cap = if cap_source == "default" {
            Limit::PolicyCap
        } else {
            Limit::RequestCap
        };
        let available_context = context_limit.saturating_sub(prompt_tokens);
        let clamped_by_context = effective < requested;
        let mut constraining_resources = vec![ConstrainedBy {
            limit: cap,
            value: requested,
        }];
        if available_context <= requested {
            constraining_resources.push(ConstrainedBy {
                limit: Limit::Context,
                value: available_context,
            });
        }
        let (reasoning_capacity, capacity_policy) = if thinking_enabled {
            (effective, "shared")
        } else {
            (0, "answer_only")
        };
        let mut blocked_by = Vec::new();
        if clamped_by_context || available_context <= effective {
            blocked_by.push(Limit::Context);
        }
        Self {
            requested_budget: requested,
            effective_budget: effective,
            constraining_resources,
            context_limit,
            prompt_tokens,
            available_context,
            reasoning_capacity,
            answer_capacity: effective,
            capacity_policy,
            expansion_eligibility: ExpansionEligibility {
                eligible: blocked_by.is_empty(),
                blocked_by,
            },
        }
    }

    /// The context limit set the effective cap below the requested one.
    fn clamped_by_context(&self) -> bool {
        self.effective_budget < self.requested_budget
    }

    /// The receipt when the line is written. `outcome` is the request log's (`ok`, `error`
    /// or `cancelled`).
    pub(crate) fn receipt(
        &self,
        consumed_tokens: u32,
        outcome: &str,
        error_code: Option<&str>,
        finish_reason: Option<FinishReason>,
    ) -> BudgetReceipt {
        let termination = match (outcome, finish_reason) {
            ("error", _) => Termination::Error,
            ("cancelled", _) | (_, None) => Termination::Cancelled,
            (_, Some(FinishReason::Length)) if self.clamped_by_context() => {
                Termination::ContextExhausted
            }
            (_, Some(FinishReason::Length)) => Termination::BudgetExhausted,
            (_, Some(_)) => Termination::ModelStop,
        };
        let termination_detail = error_code
            .map(str::to_owned)
            .or_else(|| finish_reason.map(|finish| finish.as_str().to_owned()))
            .unwrap_or_else(|| "cancelled".to_owned());
        BudgetReceipt {
            plan: self.clone(),
            consumed_tokens,
            remaining_context: self.available_context.saturating_sub(consumed_tokens),
            termination,
            termination_detail,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(
        requested: u32,
        effective: u32,
        cap_source: &str,
        context_limit: u32,
        prompt: u32,
    ) -> BudgetPlan {
        BudgetPlan::new(
            requested,
            effective,
            cap_source,
            context_limit,
            prompt,
            false,
        )
    }

    fn resources(plan: &BudgetPlan) -> Vec<(Limit, u32)> {
        plan.constraining_resources
            .iter()
            .map(|by| (by.limit, by.value))
            .collect()
    }

    #[test]
    fn the_context_clamp_bounds_the_cap_and_ends_the_request() {
        let plan = plan(100_000, 3, "max_completion_tokens", 24, 21);
        assert_eq!(
            resources(&plan),
            [(Limit::RequestCap, 100_000), (Limit::Context, 3)]
        );
        assert_eq!(plan.available_context, 3);
        assert_eq!(
            plan.expansion_eligibility,
            ExpansionEligibility {
                eligible: false,
                blocked_by: vec![Limit::Context],
            }
        );
        assert_eq!((plan.reasoning_capacity, plan.answer_capacity), (0, 3));
        assert_eq!(plan.capacity_policy, "answer_only");
        let receipt = plan.receipt(3, "ok", None, Some(FinishReason::Length));
        assert_eq!(receipt.termination, Termination::ContextExhausted);
        assert_eq!(receipt.termination_detail, "length");
        assert_eq!((receipt.consumed_tokens, receipt.remaining_context), (3, 0));
    }

    #[test]
    fn the_request_cap_bounds_it_and_leaves_room_to_expand() {
        let plan = plan(3, 3, "max_tokens", 4_096, 5);
        assert_eq!(resources(&plan), [(Limit::RequestCap, 3)]);
        assert_eq!(
            plan.expansion_eligibility,
            ExpansionEligibility {
                eligible: true,
                blocked_by: Vec::new(),
            }
        );
        let receipt = plan.receipt(3, "ok", None, Some(FinishReason::Length));
        assert_eq!(receipt.termination, Termination::BudgetExhausted);
        assert_eq!(receipt.remaining_context, 4_096 - 5 - 3);
    }

    #[test]
    fn the_default_cap_is_the_policy_cap_and_thinking_shares_it() {
        let plan = BudgetPlan::new(512, 512, "default", 4_096, 10, true);
        assert_eq!(resources(&plan), [(Limit::PolicyCap, 512)]);
        assert_eq!(plan.capacity_policy, "shared");
        assert_eq!((plan.reasoning_capacity, plan.answer_capacity), (512, 512));
    }

    #[test]
    fn a_cap_that_fills_the_context_is_not_eligible() {
        let plan = plan(10, 10, "max_tokens", 20, 10);
        assert_eq!(
            resources(&plan),
            [(Limit::RequestCap, 10), (Limit::Context, 10)]
        );
        assert_eq!(
            plan.expansion_eligibility,
            ExpansionEligibility {
                eligible: false,
                blocked_by: vec![Limit::Context],
            }
        );
    }

    #[test]
    fn a_model_stop_a_cancellation_and_an_error_are_named() {
        let plan = plan(50, 50, "max_tokens", 4_096, 5);
        let stop = plan.receipt(12, "ok", None, Some(FinishReason::Stop));
        assert_eq!(
            (stop.termination, stop.termination_detail.as_str()),
            (Termination::ModelStop, "stop")
        );
        let cancelled = plan.receipt(4, "cancelled", None, None);
        assert_eq!(
            (cancelled.termination, cancelled.termination_detail.as_str()),
            (Termination::Cancelled, "cancelled")
        );
        let error = plan.receipt(0, "error", Some("engine_unavailable"), None);
        assert_eq!(
            (error.termination, error.termination_detail.as_str()),
            (Termination::Error, "engine_unavailable")
        );
    }

    #[test]
    fn the_receipt_serializes_to_the_harness_names() {
        let receipt = plan(100_000, 3, "max_completion_tokens", 24, 21).receipt(
            3,
            "ok",
            None,
            Some(FinishReason::Length),
        );
        let json = serde_json::to_value(&receipt).expect("serializes");
        for name in [
            "requested_budget",
            "effective_budget",
            "constraining_resources",
            "available_context",
            "consumed_tokens",
            "remaining_context",
            "expansion_eligibility",
            "termination",
            "termination_detail",
            "context_limit",
            "prompt_tokens",
            "reasoning_capacity",
            "answer_capacity",
            "capacity_policy",
        ] {
            assert!(json.get(name).is_some(), "{name} is missing");
        }
        assert_eq!(
            json["constraining_resources"],
            serde_json::json!([
                {"limit": "request_cap", "value": 100_000},
                {"limit": "context", "value": 3}
            ])
        );
        assert_eq!(
            json["expansion_eligibility"],
            serde_json::json!({"eligible": false, "blocked_by": ["context"]})
        );
        assert_eq!(json["termination"], "context_exhausted");
    }
}
