//! The budget receipt of one request names the limits that bounded the output cap. It records how
//! the cap is shared between reasoning and the answer, whether a larger cap would fit the context,
//! and how the request ended. Admission plans the receipt. The write of the request's line
//! completes it (`docs/plans/elastic-adaptive-execution.md`, section 7, E2). The budget fields
//! carry the continuation harness's receipt names, so the two records join without a translation.
//!
//! The plan attaches to the request's log after the prompt-length check. A refusal before the check
//! carries no `fifi_budget`. A refusal after the check carries the planned part with
//! `termination: error`. The `x-fifi-budget` header carries the planned part on the chat
//! and completion responses only.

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

/// How a request ended. These are the classes of the continuation harness's termination list that
/// the server observes. Its other classes (stagnation, stall, resource and lease exhaustion) are
/// the harness's own and never appear here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Termination {
    /// End of sequence, a stop string or a tool call.
    ModelStop,
    /// The cap that bounded the budget was reached.
    BudgetExhausted,
    /// The context limit, not the request's cap, was reached: a `length` finish under a clamped
    /// cap. The cap then equals the context's room. The job's context limit is the entry's
    /// (`factory::start_engine` gives both one value). Thus the context ends the job with the cap.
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

fn is_zero(v: &u32) -> bool {
    *v == 0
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
    /// The tokens reasoning may use. With thinking on and no reservation, the whole budget.
    pub(crate) reasoning_capacity: u32,
    /// The tokens reserved for phase transition + answer generation (`0` without a reservation).
    #[serde(skip_serializing_if = "is_zero")]
    pub(crate) reserved_answer_tokens: u32,
    /// The tokens the answer may use.
    pub(crate) answer_capacity: u32,
    /// `shared` for thinking on without reservation, `reserved_answer` with a reservation,
    /// `adaptive_early` for an armed online causal intervention, else `answer_only`.
    pub(crate) capacity_policy: &'static str,
    /// Machine-readable reason an armed reasoning-policy switch fell back cleanly (omitted without
    /// a fallback).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) policy_fallback_reason: Option<&'static str>,
    pub(crate) expansion_eligibility: ExpansionEligibility,
    /// The request omitted an output cap, so the remaining context is the only limit.
    #[serde(skip)]
    context_bound_default: bool,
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
    /// `cap_source` names the request field that set the cap (`max_tokens`, `max_completion_tokens`
    /// or `default`). `effective` is the cap after the context clamp.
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
            reserved_answer_tokens: 0,
            answer_capacity: effective,
            capacity_policy,
            policy_fallback_reason: None,
            expansion_eligibility: ExpansionEligibility {
                eligible: blocked_by.is_empty(),
                blocked_by,
            },
            context_bound_default: false,
        }
    }

    /// A request that omitted an output cap: the remaining context is the only
    /// limit, so exhausting it is [`Termination::ContextExhausted`].
    pub(crate) fn new_open_ended(
        effective: u32,
        context_limit: u32,
        prompt_tokens: u32,
        thinking_enabled: bool,
    ) -> Self {
        let available_context = context_limit.saturating_sub(prompt_tokens);
        let effective = effective.min(available_context);
        let (reasoning_capacity, capacity_policy) = if thinking_enabled {
            (effective, "shared")
        } else {
            (0, "answer_only")
        };
        Self {
            requested_budget: effective,
            effective_budget: effective,
            constraining_resources: vec![ConstrainedBy {
                limit: Limit::Context,
                value: available_context,
            }],
            context_limit,
            prompt_tokens,
            available_context,
            reasoning_capacity,
            reserved_answer_tokens: 0,
            answer_capacity: effective,
            capacity_policy,
            policy_fallback_reason: None,
            expansion_eligibility: ExpansionEligibility {
                eligible: false,
                blocked_by: vec![Limit::Context],
            },
            context_bound_default: true,
        }
    }

    /// For enabled thinking, reserves `transition_tokens + answer_gen_reserve` inside
    /// `effective_budget` and `available_context`, and preserves user `effective_budget`.
    pub(crate) fn with_answer_reserve(
        mut self,
        transition_tokens: u32,
        answer_gen_reserve: u32,
        thinking_enabled: bool,
    ) -> Self {
        if !thinking_enabled || answer_gen_reserve == 0 {
            return self;
        }
        let wanted = transition_tokens.saturating_add(answer_gen_reserve);
        let max_reserve = self
            .effective_budget
            .min(self.available_context)
            .saturating_sub(1);
        let reserved = wanted.min(max_reserve);
        if reserved > transition_tokens {
            self.reserved_answer_tokens = reserved;
            self.reasoning_capacity = self.effective_budget.saturating_sub(reserved);
            self.answer_capacity = reserved.saturating_sub(transition_tokens);
            self.capacity_policy = "reserved_answer";
        } else {
            self.policy_fallback_reason = Some("insufficient_budget_or_context");
        }
        self
    }

    /// Arms causal L1 adaptive early finalization within `effective_budget` with guaranteed
    /// answer-reserve floor.
    pub(crate) fn with_adaptive_answer_reserve(
        mut self,
        transition_tokens: u32,
        answer_gen_reserve: u32,
        thinking_enabled: bool,
    ) -> Self {
        self = self.with_answer_reserve(transition_tokens, answer_gen_reserve, thinking_enabled);
        if self.reserved_answer_tokens > 0 {
            self.capacity_policy = "adaptive_early";
        }
        self
    }

    pub(crate) fn with_policy_fallback_reason(mut self, reason: &'static str) -> Self {
        if self.policy_fallback_reason.is_none() {
            self.policy_fallback_reason = Some(reason);
        }
        self
    }

    /// Opt-in experimental R2 comparator: records bounded extra answer capacity available at
    /// exhaustion (`available_context` minus `effective_budget` and `transition_tokens`).
    pub(crate) fn with_exhaust_answer_extension(
        mut self,
        transition_tokens: u32,
        extra_answer_tokens: u32,
        thinking_enabled: bool,
    ) -> Self {
        if !thinking_enabled || extra_answer_tokens == 0 || self.reserved_answer_tokens > 0 {
            return self;
        }
        let context_spare = self.available_context.saturating_sub(self.effective_budget);
        let granted = context_spare
            .saturating_sub(transition_tokens)
            .min(extra_answer_tokens);
        if granted > 0 {
            self.answer_capacity = granted;
            self.capacity_policy = "exhaust_plus_answer";
        } else {
            self.policy_fallback_reason = Some("insufficient_budget_or_context");
        }
        self
    }

    /// The context limit set the effective cap below the requested one, or was
    /// the only limit because the request omitted an output cap.
    fn clamped_by_context(&self) -> bool {
        self.context_bound_default || self.effective_budget < self.requested_budget
    }

    /// The receipt produced by the write of the line. `outcome` is the request log's (`ok`, `error`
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

/// Fail-closed parser for opt-in R2 answer-capacity env switches (`0`/unset/`false`/`off`/`no` =>
/// `0`, `1..=65_536` => `Some(n)`, invalid/non-UTF-8 => `0` with warning).
fn resolve_r2_token_cap_from_os(name: &str, raw: Option<&std::ffi::OsStr>) -> u32 {
    const MAX_R2_RESERVE: u32 = 65_536;
    let Some(raw) = raw else {
        return 0;
    };
    let Some(text) = raw.to_str() else {
        tracing::warn!(switch = name, "non-UTF-8 R2 budget switch; keeping 0 (off)");
        return 0;
    };
    let trimmed = text.trim();
    if trimmed.is_empty()
        || matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    {
        return 0;
    }
    match trimmed.parse::<u32>() {
        Ok(n) if (1..=MAX_R2_RESERVE).contains(&n) => n,
        _ => {
            tracing::warn!(
                switch = name,
                value = trimmed,
                "invalid R2 budget switch (expected 0 or 1..={MAX_R2_RESERVE}); keeping 0 (off)"
            );
            0
        }
    }
}

/// Opt-in reserved answer-generation token count (`FIFI_R2_ANSWER_RESERVE`, default `0`).
pub(crate) fn r2_answer_reserve() -> u32 {
    resolve_r2_token_cap_from_os(
        "FIFI_R2_ANSWER_RESERVE",
        std::env::var_os("FIFI_R2_ANSWER_RESERVE").as_deref(),
    )
}

/// Experimental opt-in post-exhaustion answer-extension tokens (`FIFI_R2_EXHAUST_PLUS_ANSWER`,
/// default `0`).
pub(crate) fn r2_exhaust_plus_answer() -> u32 {
    resolve_r2_token_cap_from_os(
        "FIFI_R2_EXHAUST_PLUS_ANSWER",
        std::env::var_os("FIFI_R2_EXHAUST_PLUS_ANSWER").as_deref(),
    )
}

fn resolve_r2_bool_from_os(name: &str, raw: Option<&std::ffi::OsStr>) -> bool {
    match crate::env_switch::parse_opt_utf8(name, raw) {
        Ok(None) => false,
        Ok(Some(text)) => match crate::env_switch::parse_bool_word(text, true) {
            Some(v) => v,
            None => {
                tracing::warn!(
                    switch = name,
                    value = text,
                    "invalid R2 bool switch; keeping off"
                );
                false
            }
        },
        Err(err) => {
            tracing::warn!(switch = name, error = %err, "non-UTF-8 R2 bool switch; keeping off");
            false
        }
    }
}

/// Experimental opt-in worker-side causal L1 early finalization (`FIFI_R2_ADAPTIVE_EARLY`, default off).
pub(crate) fn r2_adaptive_early() -> bool {
    resolve_r2_bool_from_os(
        "FIFI_R2_ADAPTIVE_EARLY",
        std::env::var_os("FIFI_R2_ADAPTIVE_EARLY").as_deref(),
    )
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
    fn an_omitted_cap_is_context_limited_and_ends_at_the_context() {
        let plan = BudgetPlan::new_open_ended(4, 16, 12, true);
        assert_eq!(plan.requested_budget, 4);
        assert_eq!(plan.effective_budget, 4);
        assert_eq!(resources(&plan), [(Limit::Context, 4)]);
        assert_eq!(plan.capacity_policy, "shared");
        assert_eq!((plan.reasoning_capacity, plan.answer_capacity), (4, 4));
        let receipt = plan.receipt(4, "ok", None, Some(FinishReason::Length));
        assert_eq!(receipt.termination, Termination::ContextExhausted);
        let clamped = BudgetPlan::new_open_ended(99, 16, 12, false);
        assert_eq!(clamped.requested_budget, 4);
        assert_eq!(clamped.effective_budget, 4);
        assert_eq!(
            clamped.expansion_eligibility,
            ExpansionEligibility {
                eligible: false,
                blocked_by: vec![Limit::Context],
            }
        );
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

    #[test]
    fn answer_reserve_partitions_transition_and_answer_without_exceeding_cap() {
        let reserved = BudgetPlan::new(100, 100, "max_tokens", 4_096, 10, true)
            .with_answer_reserve(2, 16, true);
        assert_eq!(reserved.capacity_policy, "reserved_answer");
        assert_eq!(reserved.reserved_answer_tokens, 18);
        assert_eq!(reserved.reasoning_capacity, 82);
        assert_eq!(reserved.answer_capacity, 16);
        assert_eq!(reserved.effective_budget, 100);

        let clamped =
            BudgetPlan::new(10, 10, "max_tokens", 4_096, 10, true).with_answer_reserve(2, 64, true);
        assert_eq!(clamped.reserved_answer_tokens, 9);
        assert_eq!(clamped.reasoning_capacity, 1);
        assert_eq!(clamped.answer_capacity, 7);

        let ignored_no_think = BudgetPlan::new(100, 100, "max_tokens", 4_096, 10, false)
            .with_answer_reserve(2, 16, false);
        assert_eq!(ignored_no_think.capacity_policy, "answer_only");
        assert_eq!(ignored_no_think.reserved_answer_tokens, 0);

        let extended = BudgetPlan::new(100, 100, "max_tokens", 4_096, 10, true)
            .with_exhaust_answer_extension(2, 256, true);
        assert_eq!(extended.capacity_policy, "exhaust_plus_answer");
        assert_eq!(extended.answer_capacity, 256);

        let tight_ctx = BudgetPlan::new(100, 100, "max_tokens", 120, 10, true)
            .with_exhaust_answer_extension(2, 256, true);
        // available_context = 110, spare above 100 = 10, minus 2 trans = 8.
        assert_eq!(tight_ctx.answer_capacity, 8);
        assert_eq!(tight_ctx.policy_fallback_reason, None);

        let no_spare_ctx = BudgetPlan::new(100, 100, "max_tokens", 110, 10, true)
            .with_exhaust_answer_extension(2, 256, true);
        assert_eq!(no_spare_ctx.capacity_policy, "shared");
        assert_eq!(
            no_spare_ctx.policy_fallback_reason,
            Some("insufficient_budget_or_context")
        );
    }

    #[test]
    fn r2_env_token_cap_fails_closed_on_invalid_or_disable_values() {
        assert_eq!(
            resolve_r2_token_cap_from_os("FIFI_R2_ANSWER_RESERVE", None),
            0
        );
        for off in ["0", "false", "OFF", "no", "", "   ", "bad", "999999"] {
            assert_eq!(
                resolve_r2_token_cap_from_os(
                    "FIFI_R2_ANSWER_RESERVE",
                    Some(std::ffi::OsStr::new(off)),
                ),
                0
            );
        }
        assert_eq!(
            resolve_r2_token_cap_from_os(
                "FIFI_R2_ANSWER_RESERVE",
                Some(std::ffi::OsStr::new(" 256 ")),
            ),
            256
        );
        assert!(!resolve_r2_bool_from_os("FIFI_R2_ADAPTIVE_EARLY", None));
        assert!(!resolve_r2_bool_from_os(
            "FIFI_R2_ADAPTIVE_EARLY",
            Some(std::ffi::OsStr::new("bogus")),
        ));
        assert!(resolve_r2_bool_from_os(
            "FIFI_R2_ADAPTIVE_EARLY",
            Some(std::ffi::OsStr::new("1")),
        ));
    }
}
