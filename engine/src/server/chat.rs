//! The chat completion handler: `POST /v1/chat/completions`.
//!
//! Request flow: the server design ("Request lifecycle").
//! The model runs on the engine thread. This module never touches model state.

use super::auth::TenantId;
use super::budget::BudgetPlan;
use super::error::ServerError;
use super::messages::bad;
use super::pieces::ReplyParser;
use super::reply::{RunningJob, collect_with_logprobs};
use super::reqlog::{PromptDigest, RequestLog, default_clock};
use super::sse::{self, SseStreamOptions};
use super::state::{AppState, EngineEntry, unix_seconds};
use super::validate::{ChatInput, parse_chat};
use super::wire::{
    ChatChoiceSpec, ChatCompletion, FinishReason, ReplyHead, Usage, format_chat_logprobs,
};
use crate::EngError;
use crate::family::executor::GenerationState;
use crate::family::sampler::{Sampler, SamplingParams};
use crate::sched::job::Job;
use crate::sched::worker::SubmitError;
use crate::tokenizer::toolcall::Start;
use crate::tokenizer::{
    IncrementalDecoder, OutputAssembler, OutputConstraintKind, PromptBoundaries, ReasoningEffort,
    ThinkingMode, ThinkingSchema, TokenizerBundle, ToolSpec, compile_output_constraint,
};
use axum::Extension;
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::HeaderValue;
use axum::response::{IntoResponse, Response};
use futures::future::try_join_all;
use std::sync::Arc;

/// The body cap of the contract: 16 MiB.
pub(crate) const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

pub(crate) struct Submitted {
    pub(crate) head: ReplyHead,
    pub(crate) running: RunningJob,
}

pub(crate) struct SubmittedBatch {
    pub(crate) head: ReplyHead,
    pub(crate) choices: Vec<RunningJob>,
    pub(crate) bundle: Arc<TokenizerBundle>,
    pub(crate) logprobs_enabled: bool,
    pub(crate) stream_include_usage: bool,
    /// The budget every choice of the request runs with (E2).
    pub(crate) budget: BudgetPlan,
    /// The rendered prompt digests that the request log carries.
    pub(crate) prompt_digests: PromptDigest,
}

pub(crate) async fn chat(
    State(state): State<Arc<AppState>>,
    tenant: Option<Extension<TenantId>>,
    body: Body,
) -> Response {
    let tenant = TenantId::from_extension(tenant);
    match reply(&state, tenant, body).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

/// Reads a request body up to the cap of the contract.
pub(super) async fn read_body(body: Body) -> Result<axum::body::Bytes, ServerError> {
    axum::body::to_bytes(body, MAX_BODY_BYTES)
        .await
        .map_err(|_| bad("the request body is larger than 16 MiB or cannot be read"))
}

/// Adds this process's execution identity digest to a completion response while the switch
/// (`FIFI_EXECUTION_FINGERPRINT`) is on. The response is unchanged while the switch is off.
pub(crate) fn with_execution_identity(response: Response) -> Response {
    match crate::family::execution_identity::process_identity() {
        Some(identity) => with_identity_digest(response, &identity.digest),
        None => response,
    }
}

fn with_identity_digest(mut response: Response, digest: &str) -> Response {
    if let Ok(value) = HeaderValue::from_str(digest) {
        response
            .headers_mut()
            .insert("x-fifi-execution-identity", value);
    }
    response
}

/// Adds the budget as admission planned it to a completion response while the same switch is on.
/// The response is unchanged while the switch is off.
pub(crate) fn with_budget(response: Response, budget: &BudgetPlan) -> Response {
    if crate::family::execution_identity::process_identity().is_none() {
        return response;
    }
    budget_header(response, budget)
}

fn budget_header(mut response: Response, budget: &BudgetPlan) -> Response {
    if let Ok(json) = serde_json::to_string(budget)
        && let Ok(value) = HeaderValue::from_str(&json)
    {
        response.headers_mut().insert("x-fifi-budget", value);
    }
    response
}

async fn reply(state: &AppState, tenant: TenantId, body: Body) -> Result<Response, ServerError> {
    let bytes = read_body(body).await?;
    let input = parse_chat(&bytes)?;
    let stream = input.stream;
    // Read before the first pass: the Raon self-correction switch resolves the serving engine.
    let correct = super::self_correct::armed(state, &input).then(|| input.clone());
    let cap_source = input.max_tokens_source;
    let cache_eligible = super::chat_cache::enabled()
        && super::chat_cache::eligible_input(&input)
        && correct.is_none();
    let mut cache_slot: Option<(Arc<EngineEntry>, [u8; 32], u64, &'static str)> = None;
    if cache_eligible
        && let Ok(entry) = state.resolve(None, input.engine.as_deref(), input.model.as_deref())
        && let Ok(sampling) = input.sampling.resolve(&entry.defaults)
        && sampling.is_greedy()
        && entry.handle.state() == crate::sched::worker::EngineState::Ready
    {
        let cache_epoch = entry.chat_cache.epoch();
        let key = super::chat_cache::key(&tenant, &bytes);
        if let Some(cached) = entry.chat_cache.lookup(&key) {
            let id = state.next_completion_id();
            let cached_digests = cached.prompt_digests.clone();
            let (body, budget, cached_usage, cached_finish) =
                cached.reissue(id.clone(), unix_seconds());
            let mut log = RequestLog::new(
                state.request_log(),
                default_clock(),
                &entry.model,
                false,
                cached_usage.prompt_tokens(),
                "POST",
                "/v1/chat/completions",
            );
            log.set_ring(state.recent_ring());
            log.set_active(state.active_board());
            if state.nvml_telemetry().is_some() {
                log.set_serving_counters(
                    state.serving_counters(),
                    Some(entry.handle.slo_inspect().config),
                );
            }
            log.set_engine(&entry.id);
            log.set_kv_transform(entry.handle.kv_transform());
            log.set_cap_source(cap_source);
            // A cache hit skips tokenization and prompt_memory lookup/update; never emit the
            // original miss's stale lcp_prev_request_tokens value.
            log.set_precomputed_digests(cached_digests.with_lcp(0));
            log.set_budget(budget.clone());
            log.set_id(&id);
            log.admit();
            log.started();
            log.batch(cached_usage.completion_tokens());
            log.done(
                cached_finish,
                &cached_usage,
                None,
                None,
                Default::default(),
                None,
            );
            let mut response =
                with_budget(with_execution_identity(Json(body).into_response()), &budget);
            response
                .headers_mut()
                .insert("x-fifi-chat-cache", HeaderValue::from_static("hit"));
            return Ok(response);
        }
        cache_slot = Some((entry, key, cache_epoch, cap_source));
    }
    let mut submitted =
        submit_many_for_tenant(state, input, "POST", "/v1/chat/completions", &tenant).await?;
    if stream {
        let keep_alive = state.keep_alive();
        return Ok(with_budget(
            with_execution_identity(sse::respond_many(
                submitted.head,
                submitted.choices,
                SseStreamOptions {
                    bundle: Some(submitted.bundle),
                    logprobs: submitted.logprobs_enabled,
                    include_usage: submitted.stream_include_usage,
                },
                keep_alive,
            )),
            &submitted.budget,
        ));
    }
    let collected = try_join_all(submitted.choices.iter_mut().map(collect_with_logprobs)).await;
    let mut results = match collected {
        Ok(done) => done,
        Err(error) => {
            let partial = submitted
                .choices
                .first()
                .map_or(Usage::new(0, 0, 0), RunningJob::partial_usage);
            return Ok(error.into_response_with_usage(&partial));
        }
    };
    if let Some(input) = correct
        && let Some((head, repaired)) =
            super::self_correct::apply(state, &tenant, &input, &results[0]).await
    {
        submitted.head = head;
        results = vec![repaired];
    }
    let prompt_tokens = results.first().map_or(0, |(_, _, u, _)| u.prompt_tokens());
    let reused_tokens = results.first().map_or(0, |(_, _, u, _)| u.reused_tokens());
    let total_completion = results.iter().fold(0u32, |acc, (_, _, u, _)| {
        acc.saturating_add(u.completion_tokens())
    });
    let usage = Usage::new(prompt_tokens, total_completion, reused_tokens);
    let cache_finish = results
        .first()
        .map_or(FinishReason::Stop, |(_, finish, _, _)| *finish);
    let eos = submitted.bundle.eos_token_ids();
    let tok = submitted.bundle.tokenizer();
    let choices = results
        .into_iter()
        .enumerate()
        .map(|(idx, (parts, finish, _, raw_lps))| ChatChoiceSpec {
            index: idx as u32,
            parts,
            finish,
            logprobs: submitted
                .logprobs_enabled
                .then(|| format_chat_logprobs(tok, eos, &raw_lps)),
        })
        .collect();
    let completion = ChatCompletion::from_choices(&submitted.head, choices, usage);
    if let Some((entry, key, cache_epoch, _)) = cache_slot
        && let Ok(body) = serde_json::to_value(&completion)
        && super::chat_cache::cacheable(&body)
    {
        let bytes = serde_json::to_vec(&body).unwrap_or_default();
        entry.chat_cache.insert_if_epoch(
            cache_epoch,
            key,
            super::chat_cache::CachedResponse {
                body: bytes.into(),
                budget: submitted.budget.clone(),
                usage,
                finish: cache_finish,
                prompt_digests: submitted.prompt_digests.clone(),
            },
        );
        return Ok(with_budget(
            with_execution_identity(Json(body).into_response()),
            &submitted.budget,
        ));
    }
    Ok(with_budget(
        with_execution_identity(Json(completion).into_response()),
        &submitted.budget,
    ))
}

/// The Anthropic and Responses routes share this path: their request became a `ChatInput` before reaching here.
pub(crate) async fn submit_for_tenant(
    state: &AppState,
    input: ChatInput,
    method: &'static str,
    endpoint: &'static str,
    tenant: &TenantId,
) -> Result<Submitted, ServerError> {
    let mut batch = submit_many_for_tenant(state, input, method, endpoint, tenant).await?;
    Ok(Submitted {
        head: batch.head,
        running: batch.choices.remove(0),
    })
}

pub(super) async fn submit_many_for_tenant(
    state: &AppState,
    input: ChatInput,
    method: &'static str,
    endpoint: &'static str,
    tenant: &TenantId,
) -> Result<SubmittedBatch, ServerError> {
    let stream = input.stream;
    let input_session = input.session.clone();
    let entry = state.resolve(
        input.session.as_deref(),
        input.engine.as_deref(),
        input.model.as_deref(),
    )?;
    if entry.handle.supports_decision() {
        return Err(bad(
            "this engine serves decision requests via POST /v1/decision only",
        ));
    }
    // A constraint this engine's executor does not enforce is refused here, before the request is
    // queued and before any stream header is written. The workers repeat the check for a job that
    // reaches them another way; both answer with the same sentence. An engine that has not reported
    // yet is not refused here: its request is queued and the load's own outcome answers it.
    if input.constraint.is_some()
        && (entry.handle.published_output_constraints() == Some(false)
            || !entry.bundle.protocol().supports_output_constraints())
    {
        let message = if entry.bundle.protocol().supports_output_constraints() {
            crate::sched::worker::UNENFORCED_CONSTRAINT
        } else {
            "constrained decoding is not qualified for this model protocol"
        };
        return Err(ServerError::Eng(EngError::BadRequest(message.to_owned())));
    }
    let sampling = input.sampling.resolve(&entry.defaults)?;
    let bundle = Arc::clone(&entry.bundle);
    let (messages, thinking) = (input.messages, input.thinking);
    let template_tools = input.tools.clone();
    let prefix_reuse = entry.prefix_reuse && entry.handle.keeps_prefix_store();
    let warm = std::sync::Arc::clone(&entry.warm);
    let tenant_scope = state.resolve_tenant_scope(tenant);
    let (prompt, boundaries, start) = tokio::task::spawn_blocking(move || {
        // Without the flag the handler marks no boundary, so the engine neither saves nor restores.
        // The derived boundary skips only the head RE-TOKENIZE: the full
        // prompt renders once and its ids prove the tip exactly through the
        // generation-prompt suffix; otherwise it encodes the already-rendered
        // head — the same cost as the three-pass path.
        // ENGINESRV_WARM_TURNS layers the per-engine warm cache on top
        // (default ON): the previous turn's head ids are reused and only
        // the appended delta is tokenized (byte-exact, counted fallbacks
        // on any doubt). ENGINESRV_WARM_TURNS=0 rolls back to this path.
        let warm_turns = prefix_reuse && warm_flag_on();
        let (prompt, boundaries, start) = if warm_turns {
            // Take the cache out for the encode so concurrent requests on
            // one engine never queue behind each other's tokenization, and
            // one poisoned lock cannot fail every later request:
            // a poison recovery keeps the DATA (the cache holds no
            // in-memory invariant, only reusable artifacts).
            let mut cache = warm
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .unwrap_or_else(crate::tokenizer::WarmTurnCache::new);
            let fallbacks_before = cache.fallbacks();
            let result = bundle.encode_prompt_warm_with_start_in_scope(
                &mut cache,
                &tenant_scope,
                &messages,
                &template_tools,
                thinking,
            );
            let fell_back = cache.fallbacks() > fallbacks_before;
            // Snapshot the cause with the counter, immediately at the call
            // site — after the cache returns to the lock, a concurrent
            // request on the same engine could re-seed it and overwrite
            // the reason before the log line runs.
            let reason = cache.last_fallback_reason();
            *warm
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cache);
            let (prompt, boundaries, start) = result?;
            if fell_back {
                eprintln!(
                    "warm tokenization: fell back to the derived path ({} ids, reason={})",
                    prompt.len(),
                    reason.unwrap_or("unknown")
                );
            }
            (prompt, boundaries, start)
        } else if prefix_reuse {
            let (prompt, boundaries, _derived, start) = bundle
                .encode_prompt_with_derived_boundary_and_start(
                    &messages,
                    &template_tools,
                    thinking,
                )?;
            (prompt, boundaries, start)
        } else {
            let (prompt, start) =
                bundle.encode_prompt_with_start(&messages, &template_tools, thinking)?;
            (prompt, PromptBoundaries::default(), start)
        };
        Ok::<_, EngError>((prompt, boundaries, start))
    })
    .await
    .map_err(|error| {
        ServerError::Eng(EngError::Backend {
            operation: "tokenize",
            message: error.to_string(),
        })
    })??;
    let thinking_enabled = match thinking.mode {
        ThinkingMode::On => true,
        ThinkingMode::Off => false,
        ThinkingMode::Default => match entry.bundle.protocol().thinking {
            ThinkingSchema::BooleanFlag { default_on }
            | ThinkingSchema::FlagAndEffort { default_on }
            | ThinkingSchema::FlagAndNamedEfforts { default_on, .. }
            | ThinkingSchema::FlagAndMediumBool { default_on } => default_on,
            ThinkingSchema::EffortSpectrum { default_off } => !default_off,
            ThinkingSchema::EffortOnly { .. } => true,
            ThinkingSchema::ModelControlled => start == Start::Reasoning,
            ThinkingSchema::Unsupported => false,
        },
    };
    let reasoning_effort = match (thinking.mode, thinking.effort) {
        (ThinkingMode::Off, None) => Some(ReasoningEffort::None),
        (_, effort) => effort,
    };
    let reply = ReplyMode::Chat {
        start,
        tools: input.tools,
    };
    let admission = Admission {
        prompt,
        boundaries,
        sampling,
        logit_bias: input.sampling.logit_bias,
        seed: input.sampling.seed,
        logprobs_top_k: input.sampling.logprobs_top_k,
        stops: input.stops,
        max_tokens: input.max_tokens,
        min_tokens: input.min_tokens,
        cap_source: input.max_tokens_source,
        stream,
        stream_include_usage: input.stream_include_usage,
        n: input.n,
        constraint: input.constraint,
        thinking_enabled,
        reasoning_effort,
        sample_trace: input.sample_trace,
        reply,
        method,
        endpoint,
        session: input_session,
    };
    admit_many_for_tenant(state, &entry, admission, tenant)
}

pub(crate) fn choice_seed(base_seed: u64, choice_idx: u32) -> u64 {
    if choice_idx == 0 {
        return base_seed;
    }
    let mut z = base_seed.wrapping_add(u64::from(choice_idx).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// How a reply reads the generated text.
pub(super) enum ReplyMode {
    /// A chat reply: think blocks and tool calls are split out of the text. `start` is where the
    /// parser begins, and `tools` are the tools the request declared.
    Chat { start: Start, tools: Vec<ToolSpec> },
    /// A raw completion: the text passes through unchanged.
    Raw,
}

/// A tokenized prompt and the request fields that admission still needs.
pub(super) struct Admission {
    pub(super) prompt: Vec<u32>,
    pub(super) boundaries: PromptBoundaries,
    pub(super) sampling: SamplingParams,
    pub(super) logit_bias: Vec<(u32, f32)>,
    pub(super) seed: Option<u64>,
    pub(super) logprobs_top_k: Option<u8>,
    pub(super) stops: Vec<String>,
    pub(super) max_tokens: u32,
    /// The minimum number of non-EOS tokens before EOS may end the reply.
    pub(super) min_tokens: u32,
    /// Which request field set `max_tokens`, for the request line.
    pub(super) cap_source: &'static str,
    pub(super) stream: bool,
    pub(super) stream_include_usage: bool,
    pub(super) n: u32,
    pub(super) constraint: Option<OutputConstraintKind>,
    pub(super) thinking_enabled: bool,
    pub(super) reasoning_effort: Option<ReasoningEffort>,
    /// Whether the request armed sampler-trace capture (`x-sample-trace`).
    pub(super) sample_trace: bool,
    pub(super) reply: ReplyMode,
    pub(super) method: &'static str,
    pub(super) endpoint: &'static str,
    /// The named session the request carried, for ring attribution.
    pub(super) session: Option<String>,
}

/// Checks the prompt against the context limit and queues `n` sibling jobs on the engine of `entry`.
pub(super) fn admit_many_for_tenant(
    state: &AppState,
    entry: &EngineEntry,
    admission: Admission,
    tenant: &TenantId,
) -> Result<SubmittedBatch, ServerError> {
    let arrived_at = std::time::Instant::now();
    let Admission {
        prompt,
        boundaries,
        sampling,
        logit_bias,
        seed,
        logprobs_top_k,
        stops,
        max_tokens: requested_tokens,
        min_tokens,
        cap_source,
        stream,
        stream_include_usage,
        n,
        constraint,
        thinking_enabled,
        reasoning_effort,
        sample_trace,
        reply,
        method,
        endpoint,
        session,
    } = admission;
    let n = n.max(1);
    let prompt_tokens = u32::try_from(prompt.len()).unwrap_or(u32::MAX);
    let mut log = RequestLog::new(
        state.request_log(),
        default_clock(),
        &entry.model,
        stream,
        prompt_tokens,
        method,
        endpoint,
    );
    log.set_ring(state.recent_ring());
    log.set_active(state.active_board());
    if state.nvml_telemetry().is_some() {
        log.set_serving_counters(
            state.serving_counters(),
            Some(entry.handle.slo_inspect().config),
        );
    }
    log.set_engine(&entry.id);
    log.set_kv_transform(entry.handle.kv_transform());
    log.set_cap_source(cap_source);
    if let Some(id) = &session {
        log.set_session(id);
    }
    // The prompt digests and the LCP with this tenant/model's previous request: the
    // server's own view of render stability, independent of the engine store.
    let lcp = state.note_prompt_for_tenant(tenant, &entry.model, &prompt);
    let prompt_digests = PromptDigest::of(&prompt, lcp);
    log.set_precomputed_digests(prompt_digests.clone());
    if prompt_tokens >= entry.context_limit {
        return Err(failed(
            &mut log,
            EngError::ContextLimit(EngError::prompt_too_long_message(
                u64::from(prompt_tokens),
                u64::from(entry.context_limit.saturating_sub(1)),
            )),
        ));
    }
    let vocab_size = entry.bundle.vocab_size();
    for &(token_id, _) in &logit_bias {
        if token_id >= vocab_size {
            return Err(failed(
                &mut log,
                EngError::BadRequest(format!(
                    "logit_bias token ID {token_id} is outside model vocabulary size {vocab_size}"
                )),
            ));
        }
    }
    let max_tokens = requested_tokens.min(entry.context_limit - prompt_tokens);
    let min_tokens = min_tokens.min(max_tokens);
    let is_chat = matches!(reply, ReplyMode::Chat { .. });
    let admission_budget = match plan_admission_budget(
        entry,
        BudgetInputs {
            requested_tokens,
            max_tokens,
            prompt_tokens,
            cap_source,
            thinking_enabled,
            is_chat,
            has_constraint: constraint.is_some(),
        },
    ) {
        Ok(b) => b,
        Err(error) => return Err(failed(&mut log, error)),
    };
    log.set_budget(admission_budget.budget.clone());
    let head = ReplyHead {
        id: state.next_completion_id(),
        created: unix_seconds(),
        model: entry.model.clone(),
        engine: entry.id.clone(),
    };
    log.set_id(&head.id);
    if sample_trace && !state.sample_trace_enabled() {
        return Err(failed(
            &mut log,
            EngError::BadRequest(
                "x-sample-trace requires the server's sample_trace setting".to_owned(),
            ),
        ));
    }
    let prompt_len = prompt.len();
    // Inkling's publisher chat template emits no separate `add_generation_prompt` suffix; every
    // message ends directly at `<|end_message|>`, so the prefix through `prompt_len - 1` is an
    // exact append-only boundary while leaving the final token to produce logits.
    let tip = boundaries.tip.or_else(|| {
        (entry.prefix_reuse
            && entry.handle.keeps_prefix_store()
            && prompt_len >= 2
            && entry.bundle.protocol().name == "inkling")
            .then_some(prompt_len - 1)
    });
    let chat_start = match &reply {
        ReplyMode::Chat { start, .. } => *start,
        ReplyMode::Raw => Start::Content,
    };

    let plan = ChoicePlan {
        state,
        entry,
        head: &head,
        tenant,
        prompt: &prompt,
        sampling,
        logit_bias: &logit_bias,
        seed,
        logprobs_top_k,
        stops: &stops,
        max_tokens,
        min_tokens,
        stream,
        constraint: constraint.as_ref(),
        thinking_enabled,
        reasoning_effort,
        sample_trace,
        reply: &reply,
        method,
        endpoint,
        arrived_at,
        prompt_tokens,
        tip,
        root_boundary: boundaries.root,
        chat_start,
        admission_budget: &admission_budget,
    };
    let mut primary_log = Some(log);
    let mut queued: Vec<(Job, RunningJob)> = Vec::with_capacity(n as usize);
    for choice_idx in 0..n {
        queued.push(build_choice_job(&plan, choice_idx, &mut primary_log)?);
    }

    let mut choices = Vec::with_capacity(queued.len());
    for (idx, (job, mut running)) in queued.into_iter().enumerate() {
        if let Err(err) = entry.handle.try_submit(job) {
            let server_err = refusal(err);
            if idx == 0 {
                running.log.fail(&server_err, 0);
            }
            drop(choices);
            return Err(server_err);
        }
        if tip.is_some() {
            running.log.set_prefix_boundary();
        }
        running.log.admit_on(&entry.handle);
        choices.push(running);
    }

    Ok(SubmittedBatch {
        head,
        choices,
        bundle: Arc::clone(&entry.bundle),
        logprobs_enabled: logprobs_top_k.is_some(),
        stream_include_usage,
        budget: admission_budget.budget,
        prompt_digests,
    })
}

struct BudgetInputs {
    requested_tokens: u32,
    max_tokens: u32,
    prompt_tokens: u32,
    cap_source: &'static str,
    thinking_enabled: bool,
    is_chat: bool,
    has_constraint: bool,
}

struct AdmissionBudget {
    budget: BudgetPlan,
    r2_trans_tokens: Vec<u32>,
    exhaust_granted: u32,
}

fn plan_admission_budget(
    entry: &EngineEntry,
    inputs: BudgetInputs,
) -> Result<AdmissionBudget, EngError> {
    let mut budget = if inputs.cap_source == "default" {
        BudgetPlan::new_open_ended(
            inputs.max_tokens,
            entry.context_limit,
            inputs.prompt_tokens,
            inputs.thinking_enabled,
        )
    } else {
        BudgetPlan::new(
            inputs.requested_tokens,
            inputs.max_tokens,
            inputs.cap_source,
            entry.context_limit,
            inputs.prompt_tokens,
            inputs.thinking_enabled,
        )
    };
    let r2_reserve = super::budget::r2_answer_reserve();
    let r2_adaptive = r2_reserve > 0 && super::budget::r2_adaptive_early();
    let r2_exhaust = if r2_reserve == 0 {
        super::budget::r2_exhaust_plus_answer()
    } else {
        0
    };
    let r2_trans_tokens =
        if inputs.is_chat && inputs.thinking_enabled && (r2_reserve > 0 || r2_exhaust > 0) {
            entry
                .bundle
                .transition_close_tokens(inputs.has_constraint)?
        } else {
            if r2_reserve > 0 || r2_exhaust > 0 {
                let reason = if !inputs.thinking_enabled {
                    "thinking_disabled"
                } else {
                    "raw_reply_mode"
                };
                budget = budget.with_policy_fallback_reason(reason);
            }
            Vec::new()
        };
    if !r2_trans_tokens.is_empty() {
        let trans_len = r2_trans_tokens.len() as u32;
        budget = if r2_adaptive {
            budget.with_adaptive_answer_reserve(trans_len, r2_reserve, inputs.thinking_enabled)
        } else if r2_reserve > 0 {
            budget.with_answer_reserve(trans_len, r2_reserve, inputs.thinking_enabled)
        } else {
            budget.with_exhaust_answer_extension(trans_len, r2_exhaust, inputs.thinking_enabled)
        };
    }
    let exhaust_granted = if budget.capacity_policy == "exhaust_plus_answer" {
        budget.answer_capacity
    } else {
        0
    };
    Ok(AdmissionBudget {
        budget,
        r2_trans_tokens,
        exhaust_granted,
    })
}

struct ChoicePlan<'a> {
    state: &'a AppState,
    entry: &'a EngineEntry,
    head: &'a ReplyHead,
    tenant: &'a TenantId,
    prompt: &'a [u32],
    sampling: SamplingParams,
    logit_bias: &'a [(u32, f32)],
    seed: Option<u64>,
    logprobs_top_k: Option<u8>,
    stops: &'a [String],
    max_tokens: u32,
    min_tokens: u32,
    stream: bool,
    constraint: Option<&'a OutputConstraintKind>,
    thinking_enabled: bool,
    reasoning_effort: Option<ReasoningEffort>,
    sample_trace: bool,
    reply: &'a ReplyMode,
    method: &'static str,
    endpoint: &'static str,
    arrived_at: std::time::Instant,
    prompt_tokens: u32,
    tip: Option<usize>,
    root_boundary: Option<usize>,
    chat_start: Start,
    admission_budget: &'a AdmissionBudget,
}

fn build_choice_job(
    plan: &ChoicePlan<'_>,
    choice_idx: u32,
    primary_log: &mut Option<RequestLog>,
) -> Result<(Job, RunningJob), ServerError> {
    let assembler = match OutputAssembler::new(plan.stops.to_vec()) {
        Ok(a) => a,
        Err(error) => return Err(fail_primary(primary_log, error)),
    };
    let (parser, decoder) = match plan.reply {
        ReplyMode::Chat { start, tools } => (
            ReplyParser::for_protocol(
                *start,
                tools,
                &plan.head.call_prefix(),
                plan.entry.bundle.protocol(),
            ),
            plan.entry.bundle.chat_decoder(*start),
        ),
        ReplyMode::Raw => (
            ReplyParser::raw(),
            IncrementalDecoder::new(plan.entry.bundle.tokenizer()),
        ),
    };
    let (sampler, trace) = build_choice_sampler(plan, choice_idx, primary_log)?;
    let mut generation = GenerationState::with_sampler(decoder, sampler)
        .with_max_tokens(plan.max_tokens)
        .with_min_tokens(plan.min_tokens);
    let ab = plan.admission_budget;
    if ab.budget.capacity_policy == "adaptive_early"
        && ab.budget.reserved_answer_tokens > 0
        && !ab.r2_trans_tokens.is_empty()
    {
        generation = generation.with_answer_phase_adaptive(
            plan.chat_start,
            plan.entry.bundle.protocol(),
            ab.r2_trans_tokens.clone(),
            ab.budget.reserved_answer_tokens,
        );
    } else if ab.budget.reserved_answer_tokens > 0 && !ab.r2_trans_tokens.is_empty() {
        generation = generation.with_answer_phase_transition(
            plan.chat_start,
            plan.entry.bundle.protocol(),
            ab.r2_trans_tokens.clone(),
            ab.budget.reserved_answer_tokens,
        );
    } else if ab.exhaust_granted > 0 && !ab.r2_trans_tokens.is_empty() {
        generation = generation.with_answer_phase_extension(
            plan.chat_start,
            plan.entry.bundle.protocol(),
            ab.r2_trans_tokens.clone(),
            ab.exhaust_granted,
        );
    }
    let (mut job, handle) = match Job::new(plan.prompt.to_vec(), generation) {
        Ok(pair) => pair,
        Err(error) => return Err(fail_primary(primary_log, error)),
    };
    // The worker reports this job's transitions under a span that carries the request
    // id the request log's row carries; nothing else about the request crosses.
    job.set_request_id(&plan.head.id);
    job = job
        .with_arrived_at(plan.arrived_at)
        .with_tenant_scope(plan.state.resolve_tenant_scope(plan.tenant))
        .with_reasoning_effort(plan.reasoning_effort);
    job = apply_job_boundaries(plan, job, primary_log)?;
    let choice_log = primary_log.take().unwrap_or_else(|| {
        RequestLog::new(
            Arc::new(std::sync::Mutex::new(std::io::sink())),
            default_clock(),
            &plan.entry.model,
            plan.stream,
            plan.prompt_tokens,
            plan.method,
            plan.endpoint,
        )
    });
    let running = RunningJob::new(
        handle,
        assembler,
        parser,
        plan.prompt_tokens,
        choice_log,
        trace,
    );
    Ok((job, running))
}

fn build_choice_sampler(
    plan: &ChoicePlan<'_>,
    choice_idx: u32,
    primary_log: &mut Option<RequestLog>,
) -> Result<(Sampler, Option<super::sampler_trace::TraceAligner>), ServerError> {
    let mut sampler = match plan.seed {
        Some(base) => Sampler::new(plan.sampling, choice_seed(base, choice_idx)),
        None => Sampler::from_entropy(plan.sampling),
    };
    if !plan.logit_bias.is_empty() {
        sampler = match sampler.with_logit_bias(plan.logit_bias.to_vec()) {
            Ok(s) => s,
            Err(error) => return Err(fail_primary(primary_log, error)),
        };
    }
    if plan.logprobs_top_k.is_some() {
        sampler = match sampler.with_logprobs(plan.logprobs_top_k) {
            Ok(s) => s,
            Err(error) => return Err(fail_primary(primary_log, error)),
        };
    }
    if let Some(c) = plan.constraint {
        let ctrl = compile_output_constraint(
            c,
            plan.entry.bundle.protocol(),
            plan.chat_start,
            plan.thinking_enabled,
            plan.entry.bundle.tokenizer(),
            plan.entry.bundle.eos_token_ids(),
        )
        .map_err(|err| EngError::BadRequest(err.0));
        let ctrl = match ctrl {
            Ok(c) => c,
            Err(error) => return Err(fail_primary(primary_log, error)),
        };
        sampler = sampler.with_lazy_grammar(ctrl);
    }
    let mut trace = None;
    if plan.sample_trace && choice_idx == 0 {
        let params = sampler.params();
        let buffer = sampler.arm_capture(super::sampler_trace::PER_REQUEST_POSITION_LIMIT);
        plan.state.register_trace(
            &plan.head.id,
            plan.tenant,
            super::sampler_trace::TraceMeta {
                model: plan.head.model.clone(),
                temperature: params.temperature(),
                top_p: params.top_p(),
                top_k: params.top_k(),
            },
            std::sync::Arc::clone(&buffer),
        );
        trace = Some(super::sampler_trace::TraceAligner::new(
            plan.entry.bundle.tokenizer(),
            buffer,
        ));
    }
    Ok((sampler, trace))
}

fn apply_job_boundaries(
    plan: &ChoicePlan<'_>,
    mut job: Job,
    primary_log: &mut Option<RequestLog>,
) -> Result<Job, ServerError> {
    if let Some(boundary) = plan.tip {
        job = match job.with_prefix_boundary(boundary) {
            Ok(j) => j,
            Err(error) => {
                let wrapped = EngError::Backend {
                    operation: "prefix_boundary",
                    message: format!("{error:?}"),
                };
                return Err(fail_primary(primary_log, wrapped));
            }
        };
        if let Some(root) = plan.root_boundary {
            job = match job.with_root_boundary(root) {
                Ok(j) => j,
                Err(error) => {
                    let wrapped = EngError::Backend {
                        operation: "root_boundary",
                        message: format!("{error:?}"),
                    };
                    return Err(fail_primary(primary_log, wrapped));
                }
            };
        }
    }
    Ok(job)
}

fn fail_primary(
    primary_log: &mut Option<RequestLog>,
    error: impl Into<ServerError>,
) -> ServerError {
    if let Some(mut l) = primary_log.take() {
        return failed(&mut l, error);
    }
    error.into()
}

fn failed(log: &mut RequestLog, error: impl Into<ServerError>) -> ServerError {
    let error = error.into();
    // No job ran, so the line cannot carry a prefix report.
    log.fail(&error, 0);
    error
}

/// `ENGINESRV_WARM_TURNS`: the repo's fail-safe default-on switch (`env_allows_default_on`). An
/// absent switch keeps the new default ON. For a set switch, only "1"/"true"/"on" (trimmed,
/// case-folded) keep it on. ANYTHING else — "0", "false", "off", "no", "0 ", empty, typos,
/// non-UTF-8 — rolls back to the derived path. A rollback can never silently fail.
const WARM_TURNS_VAR: &str = "ENGINESRV_WARM_TURNS";

/// In test builds, lets the server tests force the branch without
/// mutating the process-global env var (the crate denies unsafe env
/// mutation). 0 follows the env rule, 1 forces ON, -1 forces OFF.
/// Production builds never read it.
#[cfg(test)]
static TEST_WARM_TURNS: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(0);

/// The per-request warm flag: the fail-safe env rule, overridable in tests.
/// `run_cli`'s boot line reads the same function so the banner can never
/// drift from what the requests actually do.
pub(crate) fn warm_flag_on() -> bool {
    #[cfg(test)]
    match TEST_WARM_TURNS.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return true,
        -1 => return false,
        _ => {}
    }
    crate::env_switch::env_allows_default_on(WARM_TURNS_VAR)
}

/// Reads the warm-turn switch once and returns `(enabled, raw)` for startup logging.
pub(crate) fn warm_flag_on_with_raw() -> (bool, Result<String, std::env::VarError>) {
    let (enabled, raw) = crate::env_switch::env_allows_default_on_with_raw(WARM_TURNS_VAR);
    #[cfg(test)]
    match TEST_WARM_TURNS.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return (true, raw),
        -1 => return (false, raw),
        _ => {}
    }
    (enabled, raw)
}

pub(super) fn refusal(error: SubmitError) -> ServerError {
    match error {
        SubmitError::QueueFull => ServerError::Overloaded("the engine queue is full".to_string()),
        SubmitError::SloOverloaded(reject) => ServerError::OverloadedRetry {
            message: reject.message(),
            retry_after_secs: reject.retry_after_secs(),
        },
        SubmitError::InsufficientCapacity {
            message,
            retry_after_secs,
        } => ServerError::OverloadedRetry {
            message,
            retry_after_secs,
        },
        SubmitError::Unavailable => {
            ServerError::Overloaded("the engine is not available".to_string())
        }
        SubmitError::NativeFailed => ServerError::Eng(EngError::Backend {
            operation: "engine",
            message: "a native failure stopped the engine".to_string(),
        }),
        SubmitError::LoadFailed => ServerError::Eng(EngError::Backend {
            operation: "engine",
            message: "the engine failed to load".to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use crate::EngError;
    use crate::family::sampler::{SamplingDefaults, SamplingParams};
    use crate::sched::job::Job;
    use crate::sched::worker::{Engine, EngineState};
    use crate::server::contract::{assert_pointer, assert_schema};
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;
    use crate::tokenizer::TokenizerBundle;
    use axum::Router;
    use axum::http::StatusCode;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// The body cap of the contract, written out so that a change of the constant shows.
    const SIXTEEN_MIB: usize = 16 * 1024 * 1024;

    const COMPLETION: &str =
        "/paths/~1v1~1chat~1completions/post/responses/200/content/application~1json/schema";

    #[test]
    fn the_execution_identity_header_is_the_digest_or_nothing() {
        use axum::body::Body;
        use axum::http::HeaderValue;
        use axum::response::Response;
        let stamped = super::with_identity_digest(Response::new(Body::empty()), "abc123");
        assert_eq!(
            stamped.headers().get("x-fifi-execution-identity"),
            Some(&HeaderValue::from_static("abc123"))
        );
        let reply = super::with_execution_identity(Response::new(Body::empty()));
        match crate::family::execution_identity::process_identity() {
            Some(identity) => assert_eq!(
                reply
                    .headers()
                    .get("x-fifi-execution-identity")
                    .and_then(|value| value.to_str().ok()),
                Some(identity.digest.as_str())
            ),
            None => assert!(reply.headers().get("x-fifi-execution-identity").is_none()),
        }
    }

    #[test]
    fn the_budget_header_is_the_plan_as_json_or_nothing() {
        use crate::server::budget::BudgetPlan;
        use axum::body::Body;
        use axum::response::Response;
        let plan = BudgetPlan::new(100_000, 3, "max_completion_tokens", 24, 21, false);
        let stamped = super::budget_header(Response::new(Body::empty()), &plan);
        let value = stamped
            .headers()
            .get("x-fifi-budget")
            .expect("budget header");
        let json: serde_json::Value =
            serde_json::from_str(value.to_str().expect("ascii")).expect("json header");
        assert_eq!(json["requested_budget"], 100_000);
        assert_eq!(json["effective_budget"], 3);
        assert_eq!(
            json["constraining_resources"],
            serde_json::json!([
                {"limit": "request_cap", "value": 100_000},
                {"limit": "context", "value": 3}
            ])
        );
        assert_eq!(json["expansion_eligibility"]["eligible"], false);
        let reply = super::with_budget(Response::new(Body::empty()), &plan);
        match crate::family::execution_identity::process_identity() {
            Some(_) => assert!(reply.headers().get("x-fifi-budget").is_some()),
            None => assert!(reply.headers().get("x-fifi-budget").is_none()),
        }
    }

    fn app(engine: &Engine, context_limit: u32) -> Router {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", engine, context_limit);
        router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])))
    }

    #[tokio::test]
    async fn a_streaming_constrained_request_is_refused_before_any_stream_header() {
        let refusing = constraint_probe_engine(Vec::new());
        let router = app(&refusing, 4_096);
        let (status, body) = post(
            &router,
            &request(json!({"stream": true, "response_format": {"type": "json_object"}})),
        )
        .await;
        // A JSON refusal, not an SSE stream: nothing was written before the decision, and the
        // engine never saw the job.
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "bad_request", "{body}");
        assert_eq!(refusing.handle().state(), EngineState::Ready);
    }

    fn app_with_defaults(engine: &Engine, defaults: SamplingDefaults) -> Router {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry_with_defaults("e1", "model-a", engine, 4_096, defaults);
        router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])))
    }

    fn request(extra: Value) -> Value {
        let mut body = json!({"model": "model-a", "messages": [{"role": "user", "content": "hi"}]});
        for (key, value) in extra.as_object().expect("object").iter() {
            body[key] = value.clone();
        }
        body
    }

    async fn post(app: &Router, body: &Value) -> (StatusCode, Value) {
        let (status, _headers, bytes) =
            testkit::send(app, testkit::post_json("/v1/chat/completions", body)).await;
        // A body-less reply gives `Null`, so that a wrong status fails at its own assertion.
        let body = if bytes.is_empty() {
            Value::Null
        } else {
            testkit::json_of(&bytes)
        };
        (status, body)
    }

    fn error_code(body: &Value) -> &str {
        body["error"]["code"].as_str().expect("error code")
    }

    #[tokio::test]
    async fn non_streaming_reply_reports_usage_with_the_eos_token() {
        let engine = testkit::engine(testkit::script("Hello!"));
        let (status, body) = post(&app(&engine, 4_096), &request(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_pointer(COMPLETION, &body);
        assert_eq!(body["choices"][0]["message"]["role"], "assistant");
        assert_eq!(body["choices"][0]["message"]["content"], "Hello!");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["prompt_tokens"], 21);
        // "Hello!" is six tokens. The count includes the EOS token.
        assert_eq!(body["usage"]["completion_tokens"], 7);
        assert_eq!(body["usage"]["total_tokens"], 28);
    }

    #[tokio::test]
    async fn the_reply_names_the_model_the_engine_and_a_fresh_id() {
        let engine = testkit::engine([testkit::script("a"), testkit::script("b")].concat());
        let app = app(&engine, 4_096);
        let (_, first) = post(&app, &request(json!({}))).await;
        let (_, second) = post(&app, &request(json!({}))).await;
        assert_eq!(first["model"], "model-a");
        assert_eq!(first["engine"], "e1");
        assert_eq!(first["object"], "chat.completion");
        assert_ne!(first["id"], second["id"]);
        assert!(first["created"].as_u64().expect("created") > 1_700_000_000);
    }

    struct CacheEnabled;

    impl CacheEnabled {
        fn new() -> Self {
            super::super::chat_cache::set_test_enabled(true);
            Self
        }
    }

    impl Drop for CacheEnabled {
        fn drop(&mut self) {
            super::super::chat_cache::set_test_enabled(false);
        }
    }

    #[tokio::test]
    async fn exact_greedy_chat_reply_is_reissued_from_the_cache_with_a_fresh_id() {
        let _enabled = CacheEnabled::new();
        let engine = testkit::engine(testkit::script("Hello!"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let app = app(&engine, 4_096);
        let body = request(json!({"temperature": 0, "max_tokens": 8}));
        let (status, first_headers, first_bytes) =
            testkit::send(&app, testkit::post_json("/v1/chat/completions", &body)).await;
        assert_eq!(status, StatusCode::OK);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let (status, second_headers, second_bytes) =
            testkit::send(&app, testkit::post_json("/v1/chat/completions", &body)).await;
        assert_eq!(status, StatusCode::OK);
        let first = testkit::json_of(&first_bytes);
        let second = testkit::json_of(&second_bytes);
        assert_eq!(
            first["choices"][0]["message"],
            second["choices"][0]["message"]
        );
        assert_eq!(first["usage"], second["usage"]);
        assert_ne!(first["id"], second["id"]);
        assert!(first_headers.get("x-fifi-chat-cache").is_none());
        assert_eq!(
            second_headers
                .get("x-fifi-chat-cache")
                .and_then(|value| value.to_str().ok()),
            Some("hit")
        );
    }

    #[tokio::test]
    async fn greedy_cache_is_disabled_by_default() {
        let engine = testkit::engine([testkit::script("a"), testkit::script("b")].concat());
        let app = app(&engine, 4_096);
        let body = request(json!({"temperature": 0, "max_tokens": 8}));
        for _ in 0..2 {
            let (status, headers, _) =
                testkit::send(&app, testkit::post_json("/v1/chat/completions", &body)).await;
            assert_eq!(status, StatusCode::OK);
            assert!(headers.get("x-fifi-chat-cache").is_none());
        }
    }

    #[tokio::test]
    async fn greedy_cache_isolates_tenants_at_the_route() {
        let _enabled = CacheEnabled::new();
        let engine = testkit::engine(
            [
                testkit::script("a"),
                testkit::script("b"),
                testkit::script("c"),
            ]
            .concat(),
        );
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(
            AppState::new(testkit::API_KEY, vec![entry]).with_tenant_keys(vec![
                ("alpha".into(), "sk-alpha".into()),
                ("beta".into(), "sk-beta".into()),
            ]),
        );
        let app = router(state);
        let body = request(json!({"temperature": 0, "max_tokens": 8}));
        let mut last_header = None;
        let mut first_body = None;
        let mut last_body = None;
        for key in ["sk-alpha", "sk-beta", "sk-alpha"] {
            let req = axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(axum::http::header::AUTHORIZATION, format!("Bearer {key}"))
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(body.to_string()))
                .expect("request");
            testkit::wait_for_state(&engine.handle(), EngineState::Ready);
            let (status, headers, bytes) = testkit::send(&app, req).await;
            assert_eq!(status, StatusCode::OK);
            let reply = testkit::json_of(&bytes);
            first_body.get_or_insert_with(|| reply.clone());
            last_header = headers
                .get("x-fifi-chat-cache")
                .and_then(|value| value.to_str().ok())
                .map(str::to_string);
            if key == "sk-beta" {
                assert!(last_header.is_none(), "beta must not see alpha's entry");
                assert_ne!(
                    first_body.as_ref().map(|body| &body["choices"]),
                    Some(&reply["choices"]),
                    "beta must get its own execution"
                );
            }
            last_body = Some(reply);
        }
        assert_eq!(last_header.as_deref(), Some("hit"));
        let first = first_body.expect("alpha reply");
        let last = last_body.expect("alpha hit reply");
        assert_eq!(last["choices"], first["choices"]);
        assert_eq!(last["usage"], first["usage"]);
        assert_ne!(last["id"], first["id"]);
    }

    #[tokio::test]
    async fn replacing_the_engine_entry_drops_the_cached_reply() {
        let _enabled = CacheEnabled::new();
        let engine = testkit::engine(
            [
                testkit::script("a"),
                testkit::script("b"),
                testkit::script("c"),
            ]
            .concat(),
        );
        let body = request(json!({"temperature": 0, "max_tokens": 8}));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let first_app = app(&engine, 4_096);
        let (_, headers, _) = testkit::send(
            &first_app,
            testkit::post_json("/v1/chat/completions", &body),
        )
        .await;
        assert!(headers.get("x-fifi-chat-cache").is_none());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let (_, headers, _) = testkit::send(
            &first_app,
            testkit::post_json("/v1/chat/completions", &body),
        )
        .await;
        assert_eq!(
            headers
                .get("x-fifi-chat-cache")
                .and_then(|value| value.to_str().ok()),
            Some("hit")
        );
        let replacement = app(&engine, 4_096);
        let (status, headers, _) = testkit::send(
            &replacement,
            testkit::post_json("/v1/chat/completions", &body),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(headers.get("x-fifi-chat-cache").is_none());
    }

    #[tokio::test]
    async fn concurrent_identical_misses_both_execute_then_cache() {
        let _enabled = CacheEnabled::new();
        let (probes, entered, release) = testkit::decode_gated_probes();
        testkit::wait_for_state(&probes.engine.handle(), EngineState::Ready);
        let app = app(&probes.engine, 4_096);
        let body = request(json!({"temperature": 0, "max_tokens": 1}));
        let first = testkit::post_json("/v1/chat/completions", &body);
        let second = testkit::post_json("/v1/chat/completions", &body);
        let coordinator = async {
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
            let mut got_entered = false;
            loop {
                if !got_entered {
                    match entered.try_recv() {
                        Ok(()) => got_entered = true,
                        Err(std::sync::mpsc::TryRecvError::Empty) => {}
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            panic!("probe decode gate disconnected before entry");
                        }
                    }
                }
                if got_entered && probes.engine.handle().queued() > 0 {
                    let _ = release.send(());
                    return;
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "timed out waiting for decode entry ({got_entered}) and queued second request ({})",
                    probes.engine.handle().queued()
                );
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        };
        let (a, b, ()) = tokio::join!(
            testkit::send(&app, first),
            testkit::send(&app, second),
            coordinator
        );
        for (status, headers, _) in [a, b] {
            assert_eq!(status, StatusCode::OK);
            assert!(headers.get("x-fifi-chat-cache").is_none());
        }
        assert!(
            probes.decodes.load(std::sync::atomic::Ordering::SeqCst) >= 2,
            "both concurrent misses run on the engine"
        );
        testkit::wait_for_state(&probes.engine.handle(), EngineState::Ready);
        let (status, headers, _) =
            testkit::send(&app, testkit::post_json("/v1/chat/completions", &body)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers
                .get("x-fifi-chat-cache")
                .and_then(|value| value.to_str().ok()),
            Some("hit")
        );
    }

    #[tokio::test]
    async fn sampled_chat_requests_are_never_served_from_the_greedy_cache() {
        let _enabled = CacheEnabled::new();
        let engine = testkit::engine([testkit::script("ab"), testkit::script("cd")].concat());
        let app = app(&engine, 4_096);
        let body = request(json!({"temperature": 1.0, "max_tokens": 2}));
        for _ in 0..2 {
            let (status, headers, _) =
                testkit::send(&app, testkit::post_json("/v1/chat/completions", &body)).await;
            assert_eq!(status, StatusCode::OK);
            assert!(headers.get("x-fifi-chat-cache").is_none());
        }
    }

    #[tokio::test]
    async fn the_engine_receives_the_rendered_and_tokenized_prompt() {
        let (engine, seen) = testkit::probe_engine();
        let app = app(&engine, 4_096);
        post(&app, &request(json!({"max_tokens": 1}))).await;
        let mut expected = vec![257];
        expected.extend(testkit::ids("user\nhi"));
        expected.push(256);
        expected.extend(testkit::ids("\n"));
        expected.push(257);
        expected.extend(testkit::ids("assistant\n"));
        assert_eq!(*seen.lock().expect("prompt lock"), expected);
    }

    #[tokio::test]
    async fn a_developer_message_and_array_content_reach_the_engine_prompt() {
        let (engine, seen) = testkit::probe_engine();
        let app = app(&engine, 4_096);
        let body = json!({
            "model": "model-a",
            "messages": [
                {"role": "developer", "content": [
                    {"type": "text", "text": "Answer "},
                    {"type": "text", "text": "briefly."}
                ]},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]}
            ],
            "max_tokens": 1
        });
        let (status, reply) = post(&app, &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let mut expected = vec![257];
        expected.extend(testkit::ids("system\nAnswer briefly."));
        expected.push(256);
        expected.extend(testkit::ids("\n"));
        expected.push(257);
        expected.extend(testkit::ids("user\nhi"));
        expected.push(256);
        expected.extend(testkit::ids("\n"));
        expected.push(257);
        expected.extend(testkit::ids("assistant\n"));
        assert_eq!(*seen.lock().expect("prompt lock"), expected);
    }

    #[tokio::test]
    async fn max_tokens_ends_the_reply_with_length() {
        let engine = testkit::engine(testkit::script("abcdefgh"));
        let (status, body) = post(&app(&engine, 4_096), &request(json!({"max_tokens": 3}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["message"]["content"], "abc");
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["usage"]["completion_tokens"], 3);
    }

    #[tokio::test]
    async fn the_context_limit_caps_the_reply_with_length() {
        let engine = testkit::engine(testkit::script("abcdefgh"));
        let (status, body) = post(&app(&engine, 24), &request(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["message"]["content"], "abc");
        assert_eq!(body["choices"][0]["finish_reason"], "length");
    }

    #[tokio::test]
    async fn max_completion_tokens_above_the_context_clamps_to_it() {
        let engine = testkit::engine(testkit::script("abcdefgh"));
        let (status, body) = post(
            &app(&engine, 24),
            &request(json!({"max_completion_tokens": 100_000})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["message"]["content"], "abc");
        assert_eq!(body["choices"][0]["finish_reason"], "length");
    }

    /// A request log that keeps its lines.
    struct KeptLog(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for KeptLog {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().expect("kept log").extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// The budget receipt on the one line the request writes.
    async fn budget_of(
        log: &KeptLog,
        context_limit: u32,
        request_body: serde_json::Value,
    ) -> serde_json::Value {
        let engine = testkit::engine(testkit::script("abcdefgh"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, context_limit);
        let state = AppState::new(testkit::API_KEY, vec![entry])
            .with_request_log(KeptLog(Arc::clone(&log.0)));
        let (status, _) = post(&router(Arc::new(state)), &request(request_body)).await;
        assert_eq!(status, StatusCode::OK);
        let written = String::from_utf8(log.0.lock().expect("kept log").clone()).expect("utf8");
        let lines: Vec<serde_json::Value> = written
            .lines()
            .map(|line| serde_json::from_str(line).expect("json line"))
            .collect();
        assert_eq!(lines.len(), 1, "{lines:?}");
        lines[0]["fifi_budget"].clone()
    }

    #[tokio::test]
    async fn the_request_line_tells_the_context_clamp_from_the_requested_cap() {
        // Both end with `length`; the receipt names the limit that set the cap.
        let clamped = budget_of(
            &KeptLog(Arc::default()),
            24,
            json!({"max_completion_tokens": 100_000}),
        )
        .await;
        assert_eq!(clamped["requested_budget"], 100_000);
        assert_eq!(clamped["effective_budget"], 3);
        assert_eq!(clamped["available_context"], 3);
        assert_eq!(clamped["constraining_resources"][1]["limit"], "context");
        assert_eq!(clamped["termination"], "context_exhausted");
        assert_eq!(clamped["termination_detail"], "length");
        assert_eq!(clamped["remaining_context"], 0);
        assert_eq!(
            clamped["expansion_eligibility"],
            serde_json::json!({"eligible": false, "blocked_by": ["context"]})
        );
        assert_eq!(clamped["consumed_tokens"], 3);

        let capped = budget_of(&KeptLog(Arc::default()), 4_096, json!({"max_tokens": 3})).await;
        assert_eq!(capped["requested_budget"], 3);
        assert_eq!(capped["effective_budget"], 3);
        assert_eq!(capped["constraining_resources"][0]["limit"], "request_cap");
        assert_eq!(capped["termination"], "budget_exhausted");
        assert_eq!(capped["remaining_context"], 4_096 - 21 - 3);
        assert_eq!(capped["capacity_policy"], "answer_only");
        assert_eq!(
            capped["expansion_eligibility"],
            serde_json::json!({"eligible": true, "blocked_by": []})
        );
    }

    #[tokio::test]
    async fn an_omitted_cap_uses_the_remaining_context_not_a_fixed_default() {
        let plan = budget_of(&KeptLog(Arc::default()), 24, json!({})).await;
        assert_eq!(plan["requested_budget"], 3);
        assert_eq!(plan["effective_budget"], 3);
        assert_eq!(plan["available_context"], 3);
        assert_eq!(
            plan["constraining_resources"],
            serde_json::json!([{"limit": "context", "value": 3}])
        );
        assert_eq!(plan["termination"], "context_exhausted");
        assert_eq!(
            plan["expansion_eligibility"],
            serde_json::json!({"eligible": false, "blocked_by": ["context"]})
        );
    }

    #[tokio::test]
    async fn the_reply_and_the_stream_carry_the_planned_budget_while_the_switch_is_on() {
        let engine = testkit::engine(testkit::script("abcdefgh"));
        let app = app(&engine, 4_096);
        let (status, reply, _) = testkit::send(
            &app,
            testkit::post_json("/v1/chat/completions", &request(json!({"max_tokens": 3}))),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, stream, _) = testkit::send(
            &app,
            testkit::post_json(
                "/v1/chat/completions",
                &request(json!({"max_tokens": 3, "stream": true})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        testkit::assert_budget_header(&reply, 4_096, 21);
        testkit::assert_budget_header(&stream, 4_096, 21);
    }

    #[tokio::test]
    async fn a_stop_string_ends_the_reply_and_the_stop_text_stays_hidden() {
        let engine = testkit::engine(testkit::script("Hello END tail"));
        let (status, body) = post(&app(&engine, 4_096), &request(json!({"stop": ["END"]}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["message"]["content"], "Hello");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["completion_tokens"], 9);
    }

    const CALL: &str = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>";

    fn add_tool() -> Value {
        json!([{"type": "function", "function": {
            "name": "add",
            "parameters": {"type": "object", "properties": {
                "a": {"type": "integer"}, "b": {"type": "number"}}}}}])
    }

    #[tokio::test]
    async fn think_text_and_a_tool_call_are_split_in_a_non_streaming_reply() {
        let text = format!("<think>plan</think>Adding.{CALL}");
        let engine = testkit::engine(testkit::script(&text));
        let body = request(json!({"tools": add_tool()}));
        let (status, reply) = post(&app(&engine, 4_096), &body).await;
        assert_eq!(status, StatusCode::OK);
        assert_pointer(COMPLETION, &reply);
        let choice = &reply["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["reasoning_content"], "plan");
        assert_eq!(choice["message"]["content"], "Adding.");
        assert_eq!(
            choice["message"]["tool_calls"],
            json!([{"id": "call_0000000000000001_0", "type": "function",
                    "function": {"name": "add", "arguments": "{\"a\":1,\"b\":2}"}}])
        );
    }

    #[tokio::test]
    async fn a_reply_with_only_a_tool_call_has_null_content() {
        let engine = testkit::engine(testkit::script(CALL));
        let body = request(json!({"tools": add_tool()}));
        let (_, reply) = post(&app(&engine, 4_096), &body).await;
        assert_eq!(reply["choices"][0]["message"]["content"], Value::Null);
        assert_pointer(COMPLETION, &reply);
    }

    #[tokio::test]
    async fn a_request_without_tools_keeps_a_call_as_text() {
        let engine = testkit::engine(testkit::script(CALL));
        let (status, reply) = post(&app(&engine, 4_096), &request(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reply["choices"][0]["message"]["content"], CALL);
        assert_eq!(reply["choices"][0]["finish_reason"], "stop");
        assert!(reply["choices"][0]["message"].get("tool_calls").is_none());
    }

    #[tokio::test]
    async fn tool_choice_none_keeps_a_call_as_text() {
        let engine = testkit::engine(testkit::script(CALL));
        let body = request(json!({"tools": add_tool(), "tool_choice": "none"}));
        let (_, reply) = post(&app(&engine, 4_096), &body).await;
        assert_eq!(reply["choices"][0]["message"]["content"], CALL);
        assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn an_empty_stop_string_returns_400() {
        let engine = testkit::engine(Vec::new());
        let (status, body) = post(&app(&engine, 4_096), &request(json!({"stop": [""]}))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error_code(&body), "bad_request");
    }

    #[tokio::test]
    async fn temperature_zero_samples_the_largest_logit_every_time() {
        let (engine, _seen) = testkit::probe_engine();
        let body = request(json!({"temperature": 0, "max_tokens": 50}));
        let (_, reply) = post(&app(&engine, 4_096), &body).await;
        let text = reply["choices"][0]["message"]["content"]
            .as_str()
            .expect("content");
        assert_eq!(text.chars().count(), 50);
        assert!(
            text.chars().all(|c| c == '\u{1}'),
            "greedy must pick id 1 only"
        );
    }

    #[tokio::test]
    async fn an_omitted_temperature_takes_the_engine_default_through_the_chat_path() {
        // The model directory sets temperature 0, so a request that omits the field must reach
        // the job's sampler as greedy: the probe's two logits then always draw id 1.
        let defaults = testkit::file_defaults("{\"temperature\": 0.0}");
        assert_eq!(defaults.temperature, 0.0);
        let (engine, _seen) = testkit::probe_engine();
        let body = request(json!({"max_tokens": 200}));
        let (status, reply) = post(&app_with_defaults(&engine, defaults), &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let text = reply["choices"][0]["message"]["content"]
            .as_str()
            .expect("content");
        assert_eq!(text.chars().count(), 200);
        assert!(
            text.chars().all(|c| c == '\u{1}'),
            "the engine default temperature must reach the sampler, text was all-{:?}",
            text.chars().take(4).collect::<String>()
        );
    }

    #[tokio::test]
    async fn a_set_temperature_overrides_a_greedy_engine_default() {
        // The engine default is greedy, but the request sets temperature 2, so the sampler draws
        // both ids of the probe's two-logit row instead of always picking id 1.
        let defaults = testkit::file_defaults("{\"temperature\": 0.0}");
        let (engine, _seen) = testkit::probe_engine();
        let body = request(json!({"temperature": 2, "max_tokens": 200}));
        let (status, reply) = post(&app_with_defaults(&engine, defaults), &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let text = reply["choices"][0]["message"]["content"]
            .as_str()
            .expect("content");
        assert!(text.contains('\u{0}'), "both ids must appear, got {text:?}");
        assert!(text.contains('\u{1}'), "both ids must appear, got {text:?}");
    }

    #[tokio::test]
    async fn an_explicit_top_k_zero_overrides_the_file_default_through_the_chat_path() {
        // The file sets top_k 20; the request turns the filter off. The probe records the
        // settings the chat handler resolved, so the observed sampler must hold top_k 0 with
        // the file's temperature 1.0 and top_p 0.95.
        let defaults =
            testkit::file_defaults(r#"{"temperature": 1.0, "top_p": 0.95, "top_k": 20}"#);
        let probes = testkit::probe_engine_with_sampling();
        let body = request(json!({"top_k": 0, "max_tokens": 1}));
        let (status, reply) = post(&app_with_defaults(&probes.engine, defaults), &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let observed = *probes.sampling.lock().expect("sampling lock");
        assert_eq!(
            observed,
            Some(SamplingParams::new(1.0, 0.95, 0).expect("expected params"))
        );
    }

    #[tokio::test]
    async fn extension_sampling_fields_reach_the_shared_sampler() {
        let probes = testkit::probe_engine_with_sampling();
        let body = request(json!({
            "min_p": 0.2,
            "typical_p": 0.9,
            "repetition_penalty": 1.3,
            "max_tokens": 1
        }));
        let (status, reply) = post(&app(&probes.engine, 4_096), &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let observed = *probes.sampling.lock().expect("sampling lock");
        let expected = SamplingParams::new(0.7, 1.0, 0)
            .expect("expected params")
            .with_extensions(0.2, 0.9, 1.3)
            .expect("extensions");
        assert_eq!(observed, Some(expected));
    }

    #[tokio::test]
    async fn invalid_extension_sampling_fields_return_400() {
        let (engine, _seen) = testkit::probe_engine();
        for body in [
            json!({"min_p": -0.1}),
            json!({"min_p": 1.1}),
            json!({"typical_p": 1.5}),
            json!({"repetition_penalty": 0.0}),
            json!({"repetition_penalty": 4.5}),
        ] {
            let (status, reply) = post(&app(&engine, 4_096), &request(body.clone())).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {reply}");
        }
    }

    #[tokio::test]
    async fn temperature_two_samples_both_tokens() {
        let (engine, _seen) = testkit::probe_engine();
        let body = request(json!({"temperature": 2, "max_tokens": 200}));
        let (_, reply) = post(&app(&engine, 4_096), &body).await;
        let text = reply["choices"][0]["message"]["content"]
            .as_str()
            .expect("content");
        assert!(text.contains('\u{0}') && text.contains('\u{1}'), "{text:?}");
    }

    #[tokio::test]
    async fn thinking_on_opens_a_think_block_at_the_end_of_the_prompt() {
        let (engine, seen) = testkit::probe_engine();
        post(
            &app(&engine, 4_096),
            &request(json!({"max_tokens": 1, "x-thinking": "on"})),
        )
        .await;
        let prompt = seen.lock().expect("prompt lock").clone();
        assert!(prompt.ends_with(&testkit::ids("<think>\n")), "{prompt:?}");
    }

    #[tokio::test]
    async fn a_reply_to_a_prompt_with_an_open_think_block_starts_inside_the_reasoning() {
        let engine = testkit::engine(testkit::script("plan</think>Done."));
        let body = request(json!({"x-thinking": "on"}));
        let (status, reply) = post(&app(&engine, 4_096), &body).await;
        assert_eq!(status, StatusCode::OK);
        let message = &reply["choices"][0]["message"];
        assert_eq!(message["reasoning_content"], "plan");
        assert_eq!(message["content"], "Done.");
    }

    #[tokio::test]
    async fn a_reply_to_a_prompt_without_an_open_think_block_starts_as_content() {
        let engine = testkit::engine(testkit::script("plan</think>Done."));
        let (_, reply) = post(&app(&engine, 4_096), &request(json!({}))).await;
        let message = &reply["choices"][0]["message"];
        assert_eq!(message["content"], "plan</think>Done.");
        assert!(message.get("reasoning_content").is_none(), "{message}");
    }

    #[tokio::test]
    async fn the_last_free_position_of_the_context_holds_one_reply_token() {
        let engine = testkit::engine(testkit::script("abc"));
        let (status, reply) = post(&app(&engine, 22), &request(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reply["choices"][0]["message"]["content"], "a");
        assert_eq!(reply["choices"][0]["finish_reason"], "length");
        assert_eq!(reply["usage"]["completion_tokens"], 1);
    }

    fn reuse_app(engine: &Engine, flag: bool) -> Router {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let mut entry = testkit::entry("e1", "model-a", engine, 4_096);
        entry.prefix_reuse = flag;
        router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])))
    }

    /// The fail-safe rule (`env_allows_value`, the pure half of
    /// `env_allows_default_on`): absent keeps the new default ON; once
    /// set, only the explicit enable words keep it on, and every other
    /// value — disable words, case games, whitespace, empty — rolls back.
    #[test]
    fn only_the_enable_words_keep_warm_turns_on() {
        use crate::env_switch::env_allows_value;
        assert!(env_allows_value(None), "unset: the default is ON");
        assert!(!env_allows_value(Some("0")), "the plain rollback");
        assert!(env_allows_value(Some("1")), "explicit enable");
        assert!(env_allows_value(Some("true")), "enable word");
        assert!(env_allows_value(Some(" on ")), "trimmed, case-folded");
        assert!(!env_allows_value(Some("false")), "disable word rolls back");
        assert!(!env_allows_value(Some("off")), "disable word rolls back");
        assert!(!env_allows_value(Some("no")), "disable word rolls back");
        assert!(
            !env_allows_value(Some("0 ")),
            "whitespace does not hide the zero"
        );
        assert!(!env_allows_value(Some("x")), "typos roll back");
        assert!(!env_allows_value(Some("")), "empty set value rolls back");
        assert!(
            env_allows_value(Some("ON")),
            "folding matches the enable word"
        );
        assert!(!env_allows_value(Some("enabled")), "synonyms roll back");
    }

    /// One sequential test for both flag states (a std lock across the
    /// POST awaits trips await_holding_lock, and one test cannot race
    /// itself): phase one pins flag OFF — byte-identical ids, no cache —
    /// then phase two forces the flag ON via the test-only override and
    /// pins a seed + an actual warm reuse, both still exact.
    #[tokio::test]
    async fn flag_off_then_flag_on_is_exact_end_to_end() {
        assert!(
            std::env::var_os("ENGINESRV_WARM_TURNS").is_none(),
            "no other test may set the env flag"
        );
        // The guard is created BEFORE any override is stored, so even an
        // assert in phase one cannot leak a forced state to the rest of
        // the suite.
        struct ResetWarmFlag;
        impl Drop for ResetWarmFlag {
            fn drop(&mut self) {
                super::TEST_WARM_TURNS.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _reset_warm_flag = ResetWarmFlag;
        // Step 1: flag OFF — the rollback state, forced via the test
        // override (the default is ON).
        super::TEST_WARM_TURNS.store(-1, std::sync::atomic::Ordering::Relaxed);
        let probes = testkit::probe_engine_with_sampling();
        let bundle = testkit::bundle_with_pinned_template();
        let (state, warm_slot) = reuse_state_with_bundle(&probes.engine, Arc::clone(&bundle));
        let app = router(Arc::clone(&state));
        let body = conversation(&[
            ("system", "You are careful."),
            ("user", "hello"),
            ("assistant", "hi"),
            ("user", "and again"),
        ]);
        let (status, reply) = post(&app, &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let reference = derived_ids(&bundle, &body);
        // The probe engine records every prefilled token: the handler's
        // submitted ids must be the derived reference ids byte for byte.
        testkit::wait_until("the prompt is prefilled", || {
            !probes.prompt.lock().expect("prompt lock").is_empty()
        });
        let submitted = probes.prompt.lock().expect("prompt lock").clone();
        assert_eq!(submitted, reference, "flag-off ids must be the derived ids");
        assert!(
            warm_slot.lock().expect("warm lock").is_none(),
            "flag off must never create the warm cache"
        );

        // Step 2: flag ON (the override guard from step 1 still holds).
        super::TEST_WARM_TURNS.store(1, std::sync::atomic::Ordering::Relaxed);
        // Reuse the SAME engine and cache slot: request one seeds, the
        // appended request two is a warm reuse.
        let conversations = [
            conversation(&[("system", "You are careful."), ("user", "hello")]),
            conversation(&[
                ("system", "You are careful."),
                ("user", "hello"),
                ("assistant", "hi"),
                ("user", "and again"),
            ]),
        ];
        for (turn, body) in conversations.iter().enumerate() {
            probes.prompt.lock().expect("prompt lock").clear();
            let (status, reply) = post(&app, body).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            testkit::wait_until("the prompt is prefilled", || {
                !probes.prompt.lock().expect("prompt lock").is_empty()
            });
            let submitted = probes.prompt.lock().expect("prompt lock").clone();
            let reference = derived_ids(&bundle, body);
            assert_eq!(
                submitted, reference,
                "flag-on turn {turn} ids must stay exact"
            );
        }
        {
            let guard = warm_slot.lock().expect("warm lock");
            let cache = guard.as_ref().expect("flag on creates the cache");
            assert!(cache.reuses() >= 1, "turn two must actually reuse");
        }
    }

    /// Scope pin: the warm branch needs the engine entry's `prefix_reuse`;
    /// with the flag off, the default-ON warm rule never engages the cache
    /// (serving is verified on Qwen3.6 only — see the README scope note).
    /// No test override is written: the process-global static races the
    /// parallel e2e phases, and the default is already ON while the env
    /// stays unset.
    #[tokio::test]
    async fn warm_needs_prefix_reuse_even_when_the_flag_is_on() {
        assert!(
            std::env::var_os("ENGINESRV_WARM_TURNS").is_none(),
            "no other test may set the env flag"
        );
        let probes = testkit::probe_engine_with_sampling();
        let bundle = testkit::bundle_with_pinned_template();
        testkit::wait_for_state(&probes.engine.handle(), EngineState::Ready);
        let mut entry = testkit::entry("e1", "model-a", &probes.engine, 4_096);
        entry.prefix_reuse = false;
        entry.bundle = Arc::clone(&bundle);
        let warm = Arc::clone(&entry.warm);
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        let body = conversation(&[("user", "hello")]);
        let (status, reply) = post(&app, &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        testkit::wait_until("the prompt is prefilled", || {
            !probes.prompt.lock().expect("prompt lock").is_empty()
        });
        let reference = derived_ids(&bundle, &body);
        let submitted = probes.prompt.lock().expect("prompt lock").clone();
        assert_eq!(submitted, reference, "ids stay on the plain path");
        assert!(
            warm.lock().expect("warm lock").is_none(),
            "no prefix_reuse means no warm cache, flag or not"
        );
    }

    /// The entry's flag follows the engine: with `prefix_reuse` on in the entry, an engine that
    /// keeps no prefix store still gets the plain path, so no warm cache is seeded.
    #[tokio::test]
    async fn an_engine_without_a_prefix_store_gets_no_warm_tokenization() {
        assert!(
            std::env::var_os("ENGINESRV_WARM_TURNS").is_none(),
            "no other test may set the env flag"
        );
        let probes = testkit::probe_engine_without_prefix_store();
        let bundle = testkit::bundle_with_pinned_template();
        testkit::wait_for_state(&probes.engine.handle(), EngineState::Ready);
        let mut entry = testkit::entry("e1", "model-a", &probes.engine, 4_096);
        entry.prefix_reuse = true;
        entry.bundle = Arc::clone(&bundle);
        let warm = Arc::clone(&entry.warm);
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        let body = conversation(&[("user", "hello")]);
        let (status, reply) = post(&app, &body).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        testkit::wait_until("the prompt is prefilled", || {
            !probes.prompt.lock().expect("prompt lock").is_empty()
        });
        assert!(
            warm.lock().expect("warm lock").is_none(),
            "no prefix store means no warm cache, flag on or not"
        );
    }

    /// End-to-end with the REAL env var, in fresh child processes (the
    /// crate denies unsafe env mutation): `ENGINESRV_WARM_TURNS=0` must keep
    /// the derived path with no cache; unset must default ON and seed the
    /// cache. Both children pin id exactness against the derived reference.
    #[tokio::test]
    async fn the_real_env_rollback_and_default_run_end_to_end_in_children() {
        const CHILD: &str = "ENGINESRV_TEST_WARM_ENV_CHILD";
        let selector =
            "server::chat::tests::the_real_env_rollback_and_default_run_end_to_end_in_children";
        if std::env::var_os(CHILD).is_none() {
            for value in [Some("0"), Some("false"), Some(""), None] {
                let mut command = std::process::Command::new(std::env::current_exe().unwrap());
                command
                    .args(["--exact", selector, "--nocapture"])
                    .env(CHILD, "1");
                match value {
                    Some(v) => {
                        command.env("ENGINESRV_WARM_TURNS", v);
                    }
                    None => {
                        command.env_remove("ENGINESRV_WARM_TURNS");
                    }
                }
                let output = command.output().expect("child test run");
                let stderr = String::from_utf8_lossy(&output.stderr);
                let text = format!("{}{}", String::from_utf8_lossy(&output.stdout), stderr);
                assert!(output.status.success(), "{value:?} child failed: {text}");
                let sentinel = format!("child-warm-env:{value:?}");
                assert!(text.contains(&sentinel), "sentinel missing: {text}");
                if value.is_none() {
                    assert!(
                        stderr.contains("reason=other-conversation"),
                        "the unset child's foreign post must name its cause on stderr: {text}"
                    );
                }
            }
            return;
        }
        let mode = std::env::var_os("ENGINESRV_WARM_TURNS");
        let probes = testkit::probe_engine_with_sampling();
        let bundle = testkit::bundle_with_pinned_template();
        let (state, warm_slot) = reuse_state_with_bundle(&probes.engine, Arc::clone(&bundle));
        let app = router(state);
        let conversations = [
            conversation(&[("system", "You are careful."), ("user", "hello")]),
            conversation(&[
                ("system", "You are careful."),
                ("user", "hello"),
                ("assistant", "hi"),
                ("user", "and again"),
            ]),
        ];
        for body in &conversations {
            probes.prompt.lock().expect("prompt lock").clear();
            let (status, reply) = post(&app, body).await;
            assert_eq!(status, StatusCode::OK, "env={mode:?} {reply}");
            testkit::wait_until("the prompt is prefilled", || {
                !probes.prompt.lock().expect("prompt lock").is_empty()
            });
            let submitted = probes.prompt.lock().expect("prompt lock").clone();
            assert_eq!(submitted, derived_ids(&bundle, body), "ids stay exact");
        }
        // Any SET value in the child loop rolls back: the boot line and the
        // request path must agree that a mis-set rollback disables.
        if mode.is_some() {
            assert!(
                warm_slot.lock().expect("warm lock").is_none(),
                "a set value must keep the derived path with no cache"
            );
        } else {
            let guard = warm_slot.lock().expect("warm lock");
            let cache = guard
                .as_ref()
                .expect("unset must default ON and seed the cache");
            assert!(cache.reuses() >= 1, "the unset child must actually reuse");
        }
        // A same-key system-first foreign conversation (the replay traffic's
        // side-request shape): the warm path refuses, and the serving
        // fallback LINE carries the cause. Printed to the parent's captured
        // text below, the only place a per-process stderr line is pinnable.
        if mode.is_none() {
            let foreign = conversation(&[("system", "You are careful."), ("user", "unrelated")]);
            let (status, reply) = post(&app, &foreign).await;
            assert_eq!(status, StatusCode::OK, "env={mode:?} {reply}");
        }
        println!("child-warm-env:{mode:?}");
    }

    fn derived_ids(bundle: &Arc<TokenizerBundle>, body: &Value) -> Vec<u32> {
        let request =
            crate::server::validate::parse_chat(&serde_json::to_vec(body).unwrap()).expect("parse");
        let messages = request.messages;
        let tools: Vec<_> = request
            .tools
            .iter()
            .map(|t| crate::tokenizer::ToolSpec(t.0.clone()))
            .collect();
        bundle
            .encode_prompt_with_derived_boundary(&messages, &tools, request.thinking)
            .expect("derived")
            .0
    }

    fn reuse_state_with_bundle(
        engine: &Engine,
        bundle: Arc<TokenizerBundle>,
    ) -> (
        Arc<AppState>,
        Arc<std::sync::Mutex<Option<crate::tokenizer::WarmTurnCache>>>,
    ) {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let mut entry = testkit::entry("e1", "model-a", engine, 4_096);
        entry.prefix_reuse = true;
        entry.bundle = bundle;
        let warm = Arc::clone(&entry.warm);
        (Arc::new(AppState::new(testkit::API_KEY, vec![entry])), warm)
    }

    fn reuse_app_with_bundle(engine: &Engine, bundle: Arc<TokenizerBundle>) -> Router {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let mut entry = testkit::entry("e1", "model-a", engine, 4_096);
        entry.prefix_reuse = true;
        entry.bundle = bundle;
        router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])))
    }

    fn conversation(messages: &[(&str, &str)]) -> Value {
        let messages: Vec<Value> = messages
            .iter()
            .map(|(role, content)| json!({"role": role, "content": content}))
            .collect();
        // The probe engine never emits EOS, so an unset max_tokens decodes to the
        // context limit (~4K job events per request). Under the full parallel suite
        // the client task can fall behind draining them, the 1024-slot job event
        // channel fills, and the engine's slow-client cancel (by design: a stuck
        // client must not stall decode) aborts the job - a load-order 500 that
        // flakes the suite. A bounded decode cannot overflow the channel. Tests
        // that need another bound pass their own max_tokens, which replaces this.
        json!({"model": "model-a", "messages": messages, "max_tokens": 8})
    }

    async fn usage_of(app: &Router, conversations: &[Value]) -> Vec<(u64, u64)> {
        let mut usage = Vec::new();
        for body in conversations {
            let (status, reply) = post(app, body).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            usage.push((
                reply["usage"]["prompt_tokens"]
                    .as_u64()
                    .expect("prompt tokens"),
                reply["usage"]["reused_tokens"]
                    .as_u64()
                    .expect("reused tokens"),
            ));
        }
        usage
    }

    /// The prompt of the second request starts with the prompt of the first without its
    /// generation tail.
    fn first_and_follow_up() -> [Value; 2] {
        [
            conversation(&[("user", "hi")]),
            conversation(&[("user", "hi"), ("assistant", "a"), ("user", "more")]),
        ]
    }

    #[tokio::test]
    async fn with_the_flag_off_a_second_request_reuses_nothing() {
        let engine = testkit::engine([testkit::script("a"), testkit::script("b")].concat());
        let usage = usage_of(&reuse_app(&engine, false), &first_and_follow_up()).await;
        assert_eq!(usage, [(21, 0), (47, 0)]);
    }

    #[tokio::test]
    async fn with_the_flag_on_a_request_that_extends_the_first_reuses_its_boundary() {
        let engine = testkit::engine([testkit::script("a"), testkit::script("b")].concat());
        let usage = usage_of(&reuse_app(&engine, true), &first_and_follow_up()).await;
        // The saved key is the first prompt without its generation tail:
        // `<|im_start|>` (1 id), `user\nhi` (7 bytes), `<|im_end|>` (1 id), and `\n` (1 byte).
        let key_tokens = 1 + "user\nhi".len() + 1 + "\n".len();
        assert_eq!(key_tokens, 10, "hand count of the key");
        // The follow-up adds `<|im_start|>assistant\na<|im_end|>\n` (14 ids) and
        // `<|im_start|>user\nmore<|im_end|>\n` (12 ids) to the 10 key ids, and the generation tail
        // `<|im_start|>assistant\n` (11 ids) ends the prompt.
        assert_eq!(usage, [(21, 0), (47, 10)]);
    }

    #[tokio::test]
    async fn with_the_flag_on_an_unrelated_request_reuses_nothing() {
        let engine = testkit::engine(
            [
                testkit::script("a"),
                testkit::script("b"),
                testkit::script("c"),
            ]
            .concat(),
        );
        let a = conversation(&[("user", "hi")]);
        let b = conversation(&[("user", "yo")]);
        // B replaces the saved key of A, so the second A finds nothing to restore.
        let usage = usage_of(&reuse_app(&engine, true), &[a.clone(), b, a]).await;
        assert_eq!(usage, [(21, 0), (21, 0), (21, 0)]);
    }

    #[tokio::test]
    async fn with_the_flag_on_a_second_conversation_restores_the_shared_root() {
        // Two conversations share a system prompt of 2,100 "a" bytes. Under the fixture
        // tokenizer every ASCII byte is one id, so the first system message renders as
        // `<|im_start|>` (1 id) + "system\n" (7 ids) + 2,100 ids + `<|im_end|>` (1 id) + "\n"
        // (1 id) = 2,110 ids: the root. Every prompt adds `<|im_start|>user\nhi<|im_end|>\n`
        // (10 ids) and the generation tail `<|im_start|>assistant\n` (11 ids), so both prompts
        // hold 2,131 ids. The second conversation's user turn differs from the first, so its
        // tip key matches nothing and only the root key matches.
        let engine = testkit::engine_with_prefix_limits(
            [testkit::script("a"), testkit::script("b")].concat(),
            2,
            6,
        );
        let system = "a".repeat(2_100);
        let first = conversation(&[("system", system.as_str()), ("user", "hi")]);
        let second = conversation(&[("system", system.as_str()), ("user", "yo")]);
        let usage = usage_of(&reuse_app(&engine, true), &[first, second]).await;
        assert_eq!(usage, [(2_131, 0), (2_131, 2_110)]);
    }

    #[tokio::test]
    async fn with_the_pinned_template_a_second_conversation_restores_the_shared_root() {
        // The pinned Qwen template raises `No user query found in messages.` for every render
        // without a user turn, so a root render of the system message alone would always fail
        // and no second conversation would restore anything. The fixture tokenizer gives one id
        // per byte and one id per special marker. The first system message renders as
        // `<|im_start|>` (1) + "system\n" (7) + 2,100 "a" + `<|im_end|>` (1) + "\n" (1) = 2,110
        // ids: the root. The user turn `<|im_start|>user\nhi<|im_end|>\n` adds 10 ids. The
        // generation tail `<|im_start|>assistant\n<think>\n` adds 1 + 10 + 8 = 19 ids, so
        // both prompts hold 2,139 ids. The second user turn differs, so only the root matches.
        let engine = testkit::engine_with_prefix_limits(
            [testkit::script("a"), testkit::script("b")].concat(),
            2,
            6,
        );
        let app = reuse_app_with_bundle(&engine, testkit::bundle_with_pinned_template());
        let system = "a".repeat(2_100);
        let first = conversation(&[("system", system.as_str()), ("user", "hi")]);
        let second = conversation(&[("system", system.as_str()), ("user", "yo")]);
        let usage = usage_of(&app, &[first, second]).await;
        assert_eq!(usage, [(2_139, 0), (2_139, 2_110)]);
    }

    /// R4 integration: on a warm conversation the chat usage carries
    /// prompt_tokens_details.cached_tokens == reused while prompt_tokens
    /// keeps the whole prompt (OpenAI semantics).
    #[tokio::test]
    async fn a_warm_conversation_reports_the_cached_tokens_in_the_details() {
        let engine = testkit::engine_with_prefix_limits(
            [testkit::script("a"), testkit::script("b")].concat(),
            2,
            6,
        );
        let app = reuse_app_with_bundle(&engine, testkit::bundle_with_pinned_template());
        let system = "a".repeat(2_100);
        let first = conversation(&[("system", system.as_str()), ("user", "hi")]);
        let second = conversation(&[("system", system.as_str()), ("user", "yo")]);
        let (_, cold) = post(&app, &first).await;
        let (_, warm) = post(&app, &second).await;
        assert_eq!(warm["usage"]["prompt_tokens"], 2_139, "{warm}");
        assert_eq!(warm["usage"]["reused_tokens"], 2_110, "{warm}");
        // The details key follows the switch: present with cached_tokens
        // == reused when the split is on (the default), absent when the
        // switch forces legacy. The on bytes are pinned exactly by the
        // wire.rs child test.
        if crate::server::wire::cache_fields_on() {
            assert_eq!(
                cold["usage"]["prompt_tokens_details"]["cached_tokens"], 0,
                "{cold}"
            );
            assert_eq!(
                warm["usage"]["prompt_tokens_details"]["cached_tokens"], 2_110,
                "{warm}"
            );
        } else {
            assert!(
                cold["usage"]["prompt_tokens_details"].is_null()
                    && warm["usage"]["prompt_tokens_details"].is_null(),
                "details must stay absent when the switch forces legacy: {cold} {warm}"
            );
        }
    }

    #[tokio::test]
    async fn a_session_header_binds_and_succeeds_with_the_flag_on() {
        let engine = testkit::engine(testkit::script("a"));
        let session = request(json!({"x-session": "s1"}));
        let (status, _) = post(&reuse_app(&engine, true), &session).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn missing_bearer_returns_401() {
        let engine = testkit::engine(Vec::new());
        let body = request(json!({})).to_string().into_bytes();
        let request = testkit::post_bytes("/v1/chat/completions", None, body);
        let (status, _headers, bytes) = testkit::send(&app(&engine, 4_096), request).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_schema("Error", &testkit::json_of(&bytes));
    }

    #[tokio::test]
    async fn body_over_16_mib_returns_badrequest() {
        let engine = testkit::engine(Vec::new());
        let app = app(&engine, 4_096);
        let frame = |pad: usize| {
            format!(
                r#"{{"model":"model-a","messages":[],"pad":"{}"}}"#,
                "x".repeat(pad)
            )
            .into_bytes()
        };
        let overhead = frame(0).len();
        let at_limit = testkit::post_bytes(
            "/v1/chat/completions",
            Some(testkit::API_KEY),
            frame(SIXTEEN_MIB - overhead),
        );
        let (status, _h, bytes) = testkit::send(&app, at_limit).await;
        let message = testkit::json_of(&bytes)["error"]["message"]
            .as_str()
            .expect("message")
            .to_string();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            message.contains("messages"),
            "a body at the cap reaches validation: {message}"
        );
        let over = testkit::post_bytes(
            "/v1/chat/completions",
            Some(testkit::API_KEY),
            frame(SIXTEEN_MIB - overhead + 1),
        );
        let (status, _h, bytes) = testkit::send(&app, over).await;
        let message = testkit::json_of(&bytes)["error"]["message"]
            .as_str()
            .expect("message")
            .to_string();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(message.contains("16 MiB"), "{message}");
    }

    #[tokio::test]
    async fn max_tokens_below_1_returns_400_that_names_the_field() {
        let engine = testkit::engine(Vec::new());
        let (status, body) = post(&app(&engine, 4_096), &request(json!({"max_tokens": 0}))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            body["error"]["message"]
                .as_str()
                .expect("message")
                .contains("max_tokens")
        );
        assert_schema("Error", &body);
    }

    #[tokio::test]
    async fn routing_failures_return_the_status_of_the_design() {
        let engine = testkit::engine(Vec::new());
        // A named session binds to the routed engine on first use.
        let script_engine = testkit::engine(testkit::script("a"));
        let session_app = app(&script_engine, 4_096);
        let app = app(&engine, 4_096);
        let session = request(json!({"x-session": "s1"}));
        assert_eq!(post(&session_app, &session).await.0, StatusCode::OK);
        let model = request(json!({"model": "other"}));
        assert_eq!(post(&app, &model).await.0, StatusCode::NOT_FOUND);
        let unrouted = json!({"messages": [{"role": "user", "content": "hi"}]});
        let (status, body) = post(&app, &unrouted).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error_code(&body), "bad_request");
    }

    #[tokio::test]
    async fn x_engine_takes_precedence_over_model_on_the_chat_route() {
        let engine = testkit::engine(testkit::script("ok"));
        let body = json!({"model": "unknown", "x-engine": "e1", "messages": [{"role": "user", "content": "hi"}]});
        let (status, reply) = post(&app(&engine, 4_096), &body).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reply["engine"], "e1");
    }

    #[tokio::test]
    async fn full_queue_returns_503_overloaded() {
        let (engine, gate) = testkit::gated_engine(Vec::new());
        let handle = engine.handle();
        let mut held = Vec::new();
        for _ in 0..32 {
            let generation = testkit::generation();
            let (job, receiver) = Job::new(vec![104], generation).expect("job");
            handle.try_submit(job).expect("the queue has room");
            held.push(receiver);
        }
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        let (status, body) = post(&app, &request(json!({}))).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_code(&body), "overloaded");
        assert_schema("Error", &body);
        drop(gate);
    }

    #[tokio::test]
    async fn an_engine_that_failed_to_load_returns_500_backend_error() {
        let engine = testkit::failing_engine();
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        testkit::wait_for_state(&entry.handle, EngineState::Error);
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        let (status, body) = post(&app, &request(json!({}))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_schema("BackendError", &body);
        assert!(!body.to_string().contains("fixture load failure"), "{body}");
    }

    #[tokio::test]
    async fn a_stopped_engine_returns_503_overloaded() {
        let engine = testkit::engine(Vec::new());
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        testkit::wait_for_state(&entry.handle, EngineState::Ready);
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        engine.shutdown();
        let (status, body) = post(&app, &request(json!({}))).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_code(&body), "overloaded");
    }

    #[tokio::test]
    async fn memoryplan_and_contextlimit_return_409_with_distinct_codes() {
        let short = testkit::engine(Vec::new());
        let (status, context) = post(&app(&short, 21), &request(json!({}))).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_schema("Error", &context);
        let refusing =
            testkit::refusing_engine(EngError::MemoryPlan("no room for the session".to_string()));
        let (status, memory) = post(&app(&refusing, 4_096), &request(json!({}))).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_schema("Error", &memory);
        assert_eq!(error_code(&context), "context_limit");
        assert_eq!(error_code(&memory), "memory_plan");
        assert_eq!(memory["error"]["message"], "no room for the session");
    }

    #[tokio::test]
    async fn a_bad_request_from_a_running_job_answers_500_backend_error() {
        // The engine's own invariant failures arrive as BadRequest mid-job; the client
        // must not be told a server defect is its request, and the native text must not
        // reach it.
        let engine = testkit::refusing_engine(EngError::BadRequest(
            "the executor planned a prefill piece of 0".to_string(),
        ));
        let (status, body) = post(&app(&engine, 4_096), &request(json!({}))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error_code(&body), "backend_error");
        assert_schema("BackendError", &body);
        assert_eq!(body["error"]["message"], "Model execution failed.");
    }

    #[tokio::test]
    async fn a_failure_mid_reply_carries_the_work_the_job_had_done() {
        // A request that fails after the job started reports the work it consumed:
        // the accepted prompt and the two committed tokens, in the error body.
        let failure = EngError::Backend {
            operation: "qmm",
            message: "Metal command buffer 7 failed".to_string(),
        };
        let engine = testkit::ending_engine("ab", testkit::Ending::Error(failure));
        let (status, body) = post(&app(&engine, 4_096), &request(json!({}))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_schema("BackendError", &body);
        assert_eq!(body["usage"]["completion_tokens"], 2);
        let prompt = body["usage"]["prompt_tokens"].as_u64().expect("prompt");
        assert!(prompt > 0);
        assert_eq!(body["usage"]["total_tokens"].as_u64(), Some(prompt + 2));
    }

    #[tokio::test]
    async fn a_prefill_refusal_carries_the_prompt_and_zero_work() {
        // The refusal happens before any decode, so the usage in the error body is the
        // accepted prompt with no completion: the job had done no work to report.
        let engine = testkit::refusing_engine(EngError::MemoryPlan("no room".to_string()));
        let (status, body) = post(&app(&engine, 4_096), &request(json!({}))).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error_code(&body), "memory_plan");
        assert!(body["usage"]["prompt_tokens"].as_u64().expect("prompt") > 0);
        assert_eq!(body["usage"]["completion_tokens"], 0);
    }

    #[tokio::test]
    async fn a_prompt_over_the_limit_is_refused_with_no_prefill_on_the_engine() {
        // The rendered prompt of "hi" is 21 tokens, so an entry limit of 21 refuses it at
        // admission: the engine never sees the job.
        let (engine, seen) = testkit::probe_engine();
        let (status, body) = post(&app(&engine, 21), &request(json!({}))).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(error_code(&body), "context_limit");
        assert_schema("Error", &body);
        assert!(
            seen.lock().expect("prompt lock").is_empty(),
            "the engine prefilled a refused prompt"
        );
    }

    #[tokio::test]
    async fn a_streaming_prompt_over_the_limit_gets_the_error_response_not_a_stream() {
        // The refusal happens before the stream is built, so the client gets the same JSON error
        // as a non-streaming request, with no SSE byte and no role chunk.
        let (engine, seen) = testkit::probe_engine();
        let app = app(&engine, 21);
        let (status, headers, bytes) = testkit::send(
            &app,
            testkit::post_json("/v1/chat/completions", &request(json!({"stream": true}))),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        let content_type = headers[axum::http::header::CONTENT_TYPE]
            .to_str()
            .expect("content type");
        assert_eq!(content_type, "application/json", "not an SSE stream");
        assert_eq!(error_code(&testkit::json_of(&bytes)), "context_limit");
        assert!(
            seen.lock().expect("prompt lock").is_empty(),
            "the engine prefilled a refused prompt"
        );
    }

    #[tokio::test]
    async fn a_backend_failure_returns_500_hides_the_diagnostic_and_stops_the_engine() {
        let failure = EngError::Backend {
            operation: "qmm",
            message: "Metal command buffer 7 failed".to_string(),
        };
        let engine = testkit::refusing_engine(failure);
        let app = app(&engine, 4_096);
        let (status, body) = post(&app, &request(json!({}))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_schema("BackendError", &body);
        assert!(!body.to_string().contains("Metal"), "{body}");
        testkit::wait_for_state(&engine.handle(), EngineState::NativeFailed);
        let (status, again) = post(&app, &request(json!({}))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_schema("BackendError", &again);
    }

    #[tokio::test]
    async fn seed_penalties_logit_bias_logprobs_and_n_work_end_to_end() {
        let engine = testkit::logit_engine(258, |_pos, _hist| {
            let mut logits = vec![-20.0f32; 258];
            logits[b'a' as usize] = 3.0;
            logits[b'b' as usize] = 2.5;
            logits[b'c' as usize] = 2.0;
            logits[b'd' as usize] = 1.5;
            logits
        });
        let router = app(&engine, 4_096);

        // Deterministic seed reproducibility across repeated requests:
        let req = request(json!({
            "temperature": 0.9,
            "top_k": 4,
            "max_tokens": 5,
            "seed": 4242,
            "logprobs": true,
            "top_logprobs": 3
        }));
        let (s1, r1) = post(&router, &req).await;
        let (s2, r2) = post(&router, &req).await;
        assert_eq!(s1, StatusCode::OK, "{r1}");
        assert_eq!(s2, StatusCode::OK, "{r2}");
        assert_schema("ChatCompletion", &r1);
        assert_eq!(
            r1["choices"][0]["message"]["content"],
            r2["choices"][0]["message"]["content"]
        );
        let lps = r1["choices"][0]["logprobs"]["content"]
            .as_array()
            .expect("logprobs content");
        assert_eq!(lps.len(), 5);
        for item in lps {
            assert_eq!(item["top_logprobs"].as_array().unwrap().len(), 3);
        }

        // n: 3 produces 3 choices, choice 0 matches n=1 for same seed, completion_tokens sums all 3:
        let req_n = request(json!({
            "temperature": 0.9,
            "top_k": 4,
            "max_tokens": 5,
            "seed": 4242,
            "n": 3
        }));
        let (sn, rn) = post(&router, &req_n).await;
        assert_eq!(sn, StatusCode::OK, "{rn}");
        assert_schema("ChatCompletion", &rn);
        assert_eq!(rn["choices"].as_array().unwrap().len(), 3);
        assert_eq!(
            rn["choices"][0]["message"]["content"],
            r1["choices"][0]["message"]["content"]
        );
        assert_eq!(rn["usage"]["completion_tokens"], 15);

        // logit_bias + presence/frequency penalty:
        let bias_force = request(json!({
            "temperature": 0.0,
            "max_tokens": 1,
            "logit_bias": {"122": 30.0}
        }));
        let (sb_ok, rb_ok) = post(&router, &bias_force).await;
        assert_eq!(sb_ok, StatusCode::OK, "{rb_ok}");
        assert_eq!(rb_ok["choices"][0]["message"]["content"], "z");

        let pen_req = request(json!({
            "temperature": 0.0,
            "max_tokens": 2,
            "presence_penalty": 2.0,
            "frequency_penalty": 2.0
        }));
        let (sp, rp) = post(&router, &pen_req).await;
        assert_eq!(sp, StatusCode::OK, "{rp}");
        // 'a' (3.0) wins token 0, then drops to 3.0 - 4.0 = -1.0 so 'b' (2.5) wins token 1!
        assert_eq!(rp["choices"][0]["message"]["content"], "ab");

        // Out-of-vocab logit_bias returns 400:
        let bad_bias = request(json!({"logit_bias": {"258": 5.0}}));
        let (sb, _) = post(&router, &bad_bias).await;
        assert_eq!(sb, StatusCode::BAD_REQUEST);
    }

    /// An engine whose executor does not draw through the sampler (the `fake` family) refuses a
    /// constrained request with 400 instead of answering it with unconstrained text. The
    /// `fifisrv` reply of the fake engine is a fixed sentence, which is not JSON.
    /// One engine per request, so no request can borrow another request's executor state.
    fn constraint_probe_engine(script: Vec<Vec<u32>>) -> crate::sched::worker::Engine {
        use crate::exec_fake::FakeExecutor;
        use crate::sched::worker::spawn_engine;
        spawn_engine(16, move |_| {
            let fake = FakeExecutor::new(script, &[testkit::EOS], 32);
            Ok((fake, Default::default()))
        })
        .expect("engine")
    }

    /// While the engine loads, its executor has not reported whether it enforces output constraints.
    /// A constrained request must not be refused with `400` on that unknown: it is queued, and the
    /// load's own outcome answers it.
    #[tokio::test]
    async fn a_constrained_request_is_not_refused_with_400_while_the_engine_loads() {
        use crate::exec_fake::FakeExecutor;
        use crate::sched::worker::spawn_engine;
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let engine = spawn_engine(16, move |_| {
            let _ = release_rx.recv();
            let fake = FakeExecutor::new(vec![vec![testkit::EOS]], &[testkit::EOS], 32);
            Ok((fake, Default::default()))
        })
        .expect("engine");
        let handle = engine.handle();
        assert_eq!(handle.published_output_constraints(), None);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        let release = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            release_tx.send(()).expect("release the load");
        });
        let (status, body) = post(
            &app,
            &request(json!({"response_format": {"type": "json_object"}})),
        )
        .await;
        release.await.expect("release task");
        assert_ne!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            !body
                .to_string()
                .contains("does not enforce output constraints"),
            "{body}"
        );
    }

    #[tokio::test]
    async fn an_engine_that_does_not_enforce_constraints_refuses_the_request() {
        // Unconstrained: the engine answers.
        let answering = constraint_probe_engine(vec![vec![testkit::EOS]]);
        let (plain_status, plain) = post(&app(&answering, 4_096), &request(json!({}))).await;
        assert_eq!(plain_status, StatusCode::OK, "{plain}");

        // A constrained request is refused before the engine sees it. This executor's script is
        // empty, so an admitted job would fail with `script exhausted` and leave the state moved.
        let refusing = constraint_probe_engine(Vec::new());
        let refusing_handle = refusing.handle();
        testkit::wait_for_state(&refusing_handle, EngineState::Ready);
        assert_eq!(
            refusing_handle.published_output_constraints(),
            Some(false),
            "a loaded executor that does not enforce constraints publishes false"
        );
        let router = app(&refusing, 4_096);
        for constrained in [
            json!({"response_format": {"type": "json_object"}}),
            json!({
                "tools": [{
                    "type": "function",
                    "function": {"name": "add", "parameters": {"type": "object"}}
                }],
                "tool_choice": "required"
            }),
        ] {
            let (status, body) = post(&router, &request(constrained)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(body["error"]["code"], "bad_request", "{body}");
            assert!(
                body["error"]["message"]
                    .as_str()
                    .is_some_and(|text| text.contains("does not enforce output constraints")),
                "{body}"
            );
            // The refusal mutated nothing: no job ran, and the engine is still ready.
            assert_eq!(refusing.handle().state(), EngineState::Ready);
        }

        // `text` is not a constraint: it still answers.
        let text_engine = constraint_probe_engine(vec![vec![testkit::EOS]]);
        let (text_status, text_body) = post(
            &app(&text_engine, 4_096),
            &request(json!({"response_format": {"type": "text"}})),
        )
        .await;
        assert_eq!(text_status, StatusCode::OK, "{text_body}");
    }

    #[tokio::test]
    async fn constrained_json_schema_and_forced_tool_choice_succeed_end_to_end() {
        // Model prefers prose 'X' overwhelmingly, so only grammar masking guides exact JSON & tool calls!
        let target_json = br#"{"a":7,"b":"ok"}"#;
        let target_call = b"<tool_call>\n<function=add>\n<parameter=a>\n7\n</parameter>\n</function>\n</tool_call>";
        let engine = testkit::logit_engine(258, move |_pos, hist| {
            let mut logits = vec![-20.0f32; 258];
            logits[b'X' as usize] = 50.0; // illegal in both JSON and <tool_call>!
            let emitted: Vec<u8> = hist.iter().filter_map(|&t| u8::try_from(t).ok()).collect();
            for seq in [&target_json[..], &target_call[..]] {
                if let Some(pos) = (1..=seq.len())
                    .rev()
                    .find(|&k| emitted.ends_with(&seq[..k]))
                {
                    if let Some(&next_b) = seq.get(pos) {
                        logits[next_b as usize] = 10.0;
                    } else {
                        logits[testkit::EOS as usize] = 10.0;
                    }
                }
            }
            logits[b'{' as usize] = 5.0;
            logits[b'<' as usize] = 5.0;
            logits
        });
        let router = app(&engine, 4_096);

        let schema_req = request(json!({
            "temperature": 0.0,
            "max_tokens": 32,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "pair",
                    "schema": {
                        "type": "object",
                        "properties": { "a": { "const": 7 }, "b": { "const": "ok" } },
                        "required": ["a", "b"],
                        "additionalProperties": false
                    }
                }
            }
        }));
        let (s_json, r_json) = post(&router, &schema_req).await;
        assert_eq!(s_json, StatusCode::OK, "{r_json}");
        assert_eq!(
            r_json["choices"][0]["message"]["content"],
            r#"{"a":7,"b":"ok"}"#
        );
        assert_eq!(r_json["choices"][0]["finish_reason"], "stop");

        let tool_req = request(json!({
            "temperature": 0.0,
            "max_tokens": 96,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "add",
                    "parameters": {
                        "type": "object",
                        "properties": { "a": { "type": "integer" } },
                        "required": ["a"],
                        "additionalProperties": false
                    }
                }
            }],
            "tool_choice": {"type": "function", "function": {"name": "add"}}
        }));
        let (s_tool, r_tool) = post(&router, &tool_req).await;
        assert_eq!(s_tool, StatusCode::OK, "{r_tool}");
        assert_eq!(r_tool["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            r_tool["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "add"
        );
        assert_eq!(
            r_tool["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            r#"{"a":7}"#
        );
    }

    #[tokio::test]
    async fn bearer_api_keys_isolate_tenant_prefix_and_warm_reuse_and_share_trusted_namespace() {
        let engine = testkit::engine_with_prefix_limits(
            [
                testkit::script("a"),
                testkit::script("b"),
                testkit::script("c"),
                testkit::script("d"),
            ]
            .concat(),
            2,
            6,
        );
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let mut entry = testkit::entry("e1", "model-a", &engine, 4_096);
        entry.prefix_reuse = true;
        let state = Arc::new(
            AppState::new(testkit::API_KEY, vec![entry])
                .with_tenant_keys(vec![
                    ("alpha".into(), "sk-alpha".into()),
                    ("beta".into(), "sk-beta".into()),
                    ("gamma".into(), "sk-gamma".into()),
                ])
                .with_tenant_namespaces([("alpha", "team"), ("gamma", "team")]),
        );
        // Verify prompt_memory isolation & trusted sharing at AppState level too.
        assert_eq!(
            state.note_prompt_for_tenant(&super::TenantId::new("alpha"), "model-a", &[1, 2, 3]),
            0
        );
        assert_eq!(
            state.note_prompt_for_tenant(&super::TenantId::new("beta"), "model-a", &[1, 2, 3]),
            0
        );
        assert_eq!(
            state.note_prompt_for_tenant(&super::TenantId::new("gamma"), "model-a", &[1, 2, 3]),
            3
        );

        let app = router(state);
        async fn post_bearer(app: &Router, key: &str, body: &Value) -> (StatusCode, Value) {
            let req = axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(axum::http::header::AUTHORIZATION, format!("Bearer {key}"))
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(body.to_string()))
                .expect("request");
            let (status, _, bytes) = testkit::send(app, req).await;
            (status, testkit::json_of(&bytes))
        }

        let turn1 = conversation(&[("user", "hi")]);
        let turn2 = conversation(&[("user", "hi"), ("assistant", "a"), ("user", "more")]);

        let (s1, r1) = post_bearer(&app, "sk-alpha", &turn1).await;
        assert_eq!(s1, StatusCode::OK, "{r1}");
        assert_eq!(r1["usage"]["reused_tokens"], 0);

        // Tenant Beta sends an extending follow-up -> must NOT reuse Alpha/team prefix or warm turn.
        let (s2, r2) = post_bearer(&app, "sk-beta", &turn2).await;
        assert_eq!(s2, StatusCode::OK, "{r2}");
        assert_eq!(r2["usage"]["reused_tokens"], 0);

        // Tenant Gamma shares trusted namespace "team" with Alpha -> reuses Alpha's saved 10-token key.
        let (s3, r3) = post_bearer(&app, "sk-gamma", &turn2).await;
        assert_eq!(s3, StatusCode::OK, "{r3}");
        assert_eq!(r3["usage"]["reused_tokens"], 10);
    }

    #[tokio::test]
    async fn chat_submit_propagates_reasoning_effort_onto_job() {
        use crate::exec_fake::FakeExecutor;
        use crate::family::chat_protocols::RAON1_EFFORT_PROTOCOL;
        use crate::family::executor::{ExecutorOps, GenerationState};
        use crate::sched::worker::spawn_engine;
        use crate::tokenizer::{DecodeBatch, ReasoningEffort};
        use std::path::Path;
        use std::sync::Mutex;

        struct EffortSpyExec {
            inner: FakeExecutor,
            seen: Arc<Mutex<Vec<Option<ReasoningEffort>>>>,
        }

        impl ExecutorOps for EffortSpyExec {
            type Session = <FakeExecutor as ExecutorOps>::Session;

            fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
                self.inner.history(st)
            }

            fn reset(&mut self, st: &mut Self::Session) -> Result<(), EngError> {
                self.inner.reset(st)
            }

            fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<(), EngError> {
                self.inner.prefill(st, toks)
            }

            fn boundary(&mut self, st: &mut Self::Session) {
                self.inner.boundary(st);
            }

            fn decode(
                &mut self,
                st: &mut Self::Session,
                generation: &mut GenerationState,
            ) -> Result<DecodeBatch, EngError> {
                self.inner.decode(st, generation)
            }

            fn set_tenant_scope(&mut self, scope: Option<&str>) {
                self.inner.set_tenant_scope(scope);
            }

            fn set_reasoning_effort(
                &mut self,
                _st: &mut Self::Session,
                effort: Option<ReasoningEffort>,
            ) -> Result<(), EngError> {
                self.seen.lock().expect("seen lock").push(effort);
                Ok(())
            }
        }

        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_exec = Arc::clone(&seen);
        let engine = spawn_engine(512, move |_| {
            let inner = FakeExecutor::new(
                [
                    testkit::script("ok"),
                    testkit::script("ok"),
                    testkit::script("ok"),
                    testkit::script("ok"),
                ]
                .concat(),
                &[testkit::EOS],
                100_000,
            );
            Ok((
                EffortSpyExec {
                    inner,
                    seen: seen_exec,
                },
                Default::default(),
            ))
        })
        .expect("spawn engine");
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);

        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/server/testdata/tokenizer");
        let tmp = tempfile::tempdir().expect("tempdir");
        for name in ["tokenizer_config.json", "generation_config.json"] {
            std::fs::copy(source.join(name), tmp.path().join(name)).expect("copy fixture file");
        }
        std::fs::write(
            tmp.path().join("chat_template.jinja"),
            include_str!("../../testdata/chat_template.jinja"),
        )
        .expect("write pinned chat template");
        let mut tok: Value = serde_json::from_str(
            &std::fs::read_to_string(source.join("tokenizer.json")).expect("read fixture vocab"),
        )
        .expect("parse fixture vocab");
        let added = tok["added_tokens"]
            .as_array_mut()
            .expect("added_tokens array");
        for (offset, content) in ["<think>", "</think>", "<tool_call>", "</tool_call>"]
            .into_iter()
            .enumerate()
        {
            added.push(serde_json::json!({
                "id": 258 + offset,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
        std::fs::write(
            tmp.path().join("tokenizer.json"),
            serde_json::to_string(&tok).expect("serialize fixture vocab"),
        )
        .expect("write fixture vocab");
        let mut bundle = TokenizerBundle::load_observed_for(tmp.path(), RAON1_EFFORT_PROTOCOL)
            .expect("load raon effort test bundle");
        bundle.force_flags_off();
        let mut entry = testkit::entry("e1", "raon", &engine, 4_096);
        entry.bundle = Arc::new(bundle);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let app = router(state);

        let post = |uri: &'static str, body: Value| {
            let app = app.clone();
            async move {
                let req = axum::http::Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header(
                        axum::http::header::AUTHORIZATION,
                        format!("Bearer {}", testkit::API_KEY),
                    )
                    .header(axum::http::header::CONTENT_TYPE, "application/json")
                    .body(axum::body::Body::from(body.to_string()))
                    .expect("request");
                testkit::send(&app, req).await
            }
        };

        let (s_low, _, b_low) = post(
            "/v1/chat/completions",
            serde_json::json!({
                "model": "raon",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "reasoning_effort": "low"
            }),
        )
        .await;
        assert_eq!(s_low, StatusCode::OK, "{}", String::from_utf8_lossy(&b_low));

        let (s_off, _, b_off) = post(
            "/v1/chat/completions",
            serde_json::json!({
                "model": "raon",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "x-thinking": "off"
            }),
        )
        .await;
        assert_eq!(s_off, StatusCode::OK, "{}", String::from_utf8_lossy(&b_off));

        let (s_max, _, b_max) = post(
            "/v1/responses",
            serde_json::json!({
                "model": "raon",
                "input": "hi",
                "max_output_tokens": 8,
                "reasoning": {"effort": "max"}
            }),
        )
        .await;
        assert_eq!(s_max, StatusCode::OK, "{}", String::from_utf8_lossy(&b_max));

        let (s_anth, _, b_anth) = post(
            "/v1/messages",
            serde_json::json!({
                "model": "raon",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"}
            }),
        )
        .await;
        assert_eq!(
            s_anth,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&b_anth)
        );

        assert_eq!(
            *seen.lock().expect("seen lock"),
            vec![
                Some(ReasoningEffort::Low),
                Some(ReasoningEffort::None),
                Some(ReasoningEffort::Max),
                Some(ReasoningEffort::None),
            ]
        );
    }
}
