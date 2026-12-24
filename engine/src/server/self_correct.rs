//! Raon-scoped serving implementation of the C2 self-correction step. The step is research arm C2
//! of the collaborative-inference campaign, whose same-model correction recovered as many tasks as
//! a fresh restart at lower cost. A finished reply that failed an observable check continues the
//! same conversation on the same model with the failure named.
//!
//! Experimental: `FIFI_RAON_SELF_CORRECT` is a tri-state switch
//! (`env_override.unwrap_or(qualified_default)`) whose qualified default is off on every hardware
//! profile and execution path until production qualification. It applies to non-streaming,
//! single-choice `/v1/chat/completions` requests served by the `raon1` family. The server runs no
//! code, so a compile or syntax error is not observable here. The server sees two explicit failure
//! signals. One is a reply cut by the output cap (`finish_reason: length`). The other is a reply
//! that stopped with no content.
//!
//! Budget: the request's generation budget is cumulative over the two passes, the first pass's cap
//! plus `min(REPAIR_BUDGET, max_tokens)` for the repair. A cumulative cap equal to the request's
//! `max_tokens` would leave a cut reply nothing to repair with, since a cut means the cap was
//! spent. The response is the repair pass: its content, reasoning, tool calls, logprobs and sample
//! trace, with `usage` summed over both passes (prompt, completion and reused tokens). The first
//! pass's reasoning is neither carried into the repair turn (the Raon protocol strips reasoning
//! from history turns) nor returned. The first pass's request line keeps its own id and counts. The
//! repair request writes its own line with the cap source `self_correct`, so logs and serving
//! counters see two requests. A repair pass that is itself cut or empty is returned as it is, as in
//! the research arm. A refused, context-limited or failed repair pass leaves the first reply as it
//! is. A prompt that fails to encode leaves no request line, as for any request. The repair pass is
//! a `RunningJob` of the same request future, so a client disconnect cancels it like any job.
//!
//! Policy and mechanism stay apart. `classify` is the intervention-selection policy (which finished
//! replies count as failures and with what signal). `continue_with_signal` is the mechanism
//! (continue the conversation with an explicit signal under an explicit cap and merge the usage). A
//! future controller, such as the Adaptive Reasoning Control lane's streaming detectors, calls the
//! mechanism with its own decision. `server/chat.rs` keeps one call site and holds no policy.

use super::auth::TenantId;
use super::chat::submit_many_for_tenant;
use super::reply::collect_with_logprobs;
use super::state::AppState;
use super::validate::ChatInput;
use super::wire::{FinishReason, ReplyHead, ReplyParts, Usage};
use crate::family::sampler::TokenLogprob;
use crate::tokenizer::{PromptMessage, Role};

pub(super) const RAON_SELF_CORRECT_VAR: &str = "FIFI_RAON_SELF_CORRECT";

/// The research repair budget of arm C2 (`BUDGET3["repair"]` of the campaign harness).
pub(super) const REPAIR_BUDGET: u32 = 4096;

/// The family identifier of the scope: `protocol_for_family("raon1")`.
pub(super) const RAON_FAMILY: &str = "raon1";

/// The cap source recorded on the request line of a repair pass.
pub(super) const CAP_SOURCE: &str = "self_correct";

const REPAIR_USER: &str = "Your last reply failed an observable check:\n\n{failure}\n\nCorrect it and give the complete answer.";
const NO_ANSWER_PLACEHOLDER: &str = "(the reply carried no answer text)";

/// Tri-state parser for `FIFI_RAON_SELF_CORRECT` (`None` for an unset or unrecognized value).
pub(super) fn env_override(value: Option<&str>) -> Option<bool> {
    value.and_then(|raw| crate::env_switch::parse_bool_word(raw, true))
}

/// Off on every hardware profile and execution path until production qualification.
pub(super) fn qualified_default() -> bool {
    false
}

/// Whether the switch serves this request: the scope (Raon family, non-streaming, one choice)
/// and the override resolved against the qualified default.
pub(super) fn armed_for(family: &str, input: &ChatInput, override_value: Option<bool>) -> bool {
    family == RAON_FAMILY
        && !input.stream
        && input.n == 1
        && override_value.unwrap_or_else(qualified_default)
}

/// Test-only override of the environment: -1 unset, 0 off, 1 on (tests cannot mutate the environment
/// of a parallel test run).
#[cfg(test)]
static TEST_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Whether the switch serves this request, read from the environment.
pub(super) fn armed(state: &AppState, input: &ChatInput) -> bool {
    let Ok(entry) = state.resolve(
        input.session.as_deref(),
        input.engine.as_deref(),
        input.model.as_deref(),
    ) else {
        return false;
    };
    let override_value = match test_override() {
        Some(value) => Some(value),
        None => env_override(std::env::var(RAON_SELF_CORRECT_VAR).ok().as_deref()),
    };
    armed_for(&entry.family, input, override_value)
}

#[cfg(not(test))]
fn test_override() -> Option<bool> {
    None
}

#[cfg(test)]
fn test_override() -> Option<bool> {
    match TEST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// An observable failure of a finished first pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Failure {
    /// The output cap ended the reply before the answer was complete.
    BudgetCut,
    /// The model stopped without content and without a tool call.
    NoAnswer,
}

impl Failure {
    /// The failure text of the repair turn: the explicit signal the model is told.
    pub(super) fn signal(self) -> &'static str {
        match self {
            Self::BudgetCut => "The generation budget ran out before the answer was complete.",
            Self::NoAnswer => {
                "The reply carried no answer: the model stopped without producing content."
            }
        }
    }
}

/// The observable failure of a finished first pass that has one.
pub(super) fn classify(parts: &ReplyParts, finish: FinishReason) -> Option<Failure> {
    match finish {
        FinishReason::Length => Some(Failure::BudgetCut),
        FinishReason::Stop if parts.content.trim().is_empty() && parts.tool_calls.is_empty() => {
            Some(Failure::NoAnswer)
        }
        _ => None,
    }
}

/// The output cap of the repair pass: the research repair budget, never above the request's own cap.
pub(super) fn repair_cap(requested_max_tokens: u32) -> u32 {
    requested_max_tokens.min(REPAIR_BUDGET)
}

/// The request of a continuation: the same conversation with the first reply and the signal
/// appended, under the given cap. The first reply's reasoning is not carried (the Raon protocol
/// strips reasoning from history turns). Everything else, tools, thinking, stops, sampling and the
/// constraint, stays as the client set it.
pub(super) fn repair_input(
    input: &ChatInput,
    first: &ReplyParts,
    signal: &str,
    cap: u32,
) -> ChatInput {
    let mut repair = input.clone();
    let answer = match first.content.trim() {
        "" => NO_ANSWER_PLACEHOLDER.to_owned(),
        text => text.to_owned(),
    };
    repair.messages.push(plain_message(Role::Assistant, answer));
    repair.messages.push(plain_message(
        Role::User,
        REPAIR_USER.replace("{failure}", signal),
    ));
    repair.max_tokens = cap;
    repair.max_tokens_source = CAP_SOURCE;
    repair.stream = false;
    repair.stream_include_usage = false;
    repair.n = 1;
    repair
}

fn plain_message(role: Role, content: String) -> PromptMessage {
    PromptMessage {
        role,
        content: Some(content),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }
}

/// One collected reply: the parts, the finish, the usage and the per-token logprobs.
pub(super) type Collected = (ReplyParts, FinishReason, Usage, Vec<TokenLogprob>);

/// The mechanism: continue the finished first pass's conversation with an explicit signal under an
/// explicit cap. `None` leaves the first reply as it is. The reply stays for one of three causes. A
/// continuation request was refused or failed to encode, a turn does not fit the context, or a pass
/// failed. The refused and failed cases write their own request line. `Some` carries the head of
/// the continuation request and its reply, with the usage summed over both passes and the
/// continuation's logprobs.
pub(super) async fn continue_with_signal(
    state: &AppState,
    tenant: &TenantId,
    input: &ChatInput,
    first: &Collected,
    signal: &str,
    cap: u32,
) -> Option<(ReplyHead, Collected)> {
    let repair = repair_input(input, &first.0, signal, cap);
    let Ok(mut batch) =
        submit_many_for_tenant(state, repair, "POST", "/v1/chat/completions", tenant).await
    else {
        return None;
    };
    let Ok((parts, finish, usage, logprobs)) = collect_with_logprobs(&mut batch.choices[0]).await
    else {
        return None;
    };
    let prompt = first
        .2
        .prompt_tokens()
        .saturating_add(usage.prompt_tokens());
    let completion = first
        .2
        .completion_tokens()
        .saturating_add(usage.completion_tokens());
    let reused = first
        .2
        .reused_tokens()
        .saturating_add(usage.reused_tokens());
    Some((
        batch.head,
        (
            parts,
            finish,
            Usage::new(prompt, completion, reused),
            logprobs,
        ),
    ))
}

/// The policy and the mechanism for the server's explicit signals. A finished first pass with an
/// observable failure continues with the failure named, under the repair cap.
pub(super) async fn apply(
    state: &AppState,
    tenant: &TenantId,
    input: &ChatInput,
    first: &Collected,
) -> Option<(ReplyHead, Collected)> {
    let failure = classify(&first.0, first.1)?;
    continue_with_signal(
        state,
        tenant,
        input,
        first,
        failure.signal(),
        repair_cap(input.max_tokens),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::testkit;
    use crate::server::validate::{RequestedSampling, parse_chat};
    use crate::server::wire::ToolCall;
    use crate::tokenizer::ThinkingControl;

    fn input(stream: bool, n: u32) -> ChatInput {
        ChatInput {
            model: None,
            engine: None,
            session: None,
            messages: Vec::new(),
            tools: Vec::new(),
            thinking: ThinkingControl::default(),
            stops: Vec::new(),
            sampling: RequestedSampling::default(),
            max_tokens: 8_192,
            min_tokens: 0,
            max_tokens_source: "default",
            stream,
            stream_include_usage: false,
            n,
            constraint: None,
            sample_trace: false,
        }
    }

    fn parts(content: &str) -> ReplyParts {
        ReplyParts {
            content: content.to_owned(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn the_switch_is_tri_state_and_fails_to_the_qualified_default() {
        assert_eq!(env_override(None), None);
        assert_eq!(env_override(Some("1")), Some(true));
        assert_eq!(env_override(Some(" On")), Some(true));
        assert_eq!(env_override(Some("0")), Some(false));
        assert_eq!(env_override(Some("off")), Some(false));
        assert_eq!(env_override(Some("no")), Some(false));
        assert_eq!(env_override(Some("yes")), None);
        assert_eq!(env_override(Some("maybe")), None);
        assert_eq!(env_override(Some("")), None);
        assert!(!qualified_default());
    }

    #[test]
    fn the_scope_is_the_raon_family_on_single_non_streaming_requests() {
        assert!(armed_for("raon1", &input(false, 1), Some(true)));
        assert!(armed_for("raon1", &input(false, 1), None) == qualified_default());
        assert!(!armed_for("raon1", &input(false, 1), Some(false)));
        assert!(!armed_for("qwen3_6_35b_a3b", &input(false, 1), Some(true)));
        assert!(!armed_for("raon1", &input(true, 1), Some(true)));
        assert!(!armed_for("raon1", &input(false, 2), Some(true)));
    }

    #[test]
    fn only_a_cut_or_empty_reply_is_an_observable_failure() {
        assert_eq!(
            classify(&parts("abc"), FinishReason::Length),
            Some(Failure::BudgetCut)
        );
        assert_eq!(
            classify(&parts("  \n"), FinishReason::Stop),
            Some(Failure::NoAnswer)
        );
        assert_eq!(classify(&parts("answer"), FinishReason::Stop), None);
        let tool_call = ReplyParts {
            tool_calls: vec![ToolCall::new(
                "call_1".to_owned(),
                "f".to_owned(),
                "{}".to_owned(),
            )],
            ..parts("")
        };
        assert_eq!(classify(&tool_call, FinishReason::Stop), None);
        assert_eq!(classify(&tool_call, FinishReason::ToolCalls), None);
    }

    #[test]
    fn the_repair_pass_is_bounded_by_the_research_budget_and_the_request_cap() {
        assert_eq!(repair_cap(8_192), 4_096);
        assert_eq!(repair_cap(3), 3);
        assert_eq!(repair_cap(0), 0);
    }

    #[test]
    fn the_repair_request_continues_the_conversation_with_the_failure_named() {
        let original = input(false, 1);
        let repair = repair_input(
            &original,
            &parts("  "),
            Failure::NoAnswer.signal(),
            repair_cap(original.max_tokens),
        );
        assert_eq!(repair.messages.len(), 2);
        assert!(matches!(repair.messages[0].role, Role::Assistant));
        assert_eq!(
            repair.messages[0].content.as_deref(),
            Some(NO_ANSWER_PLACEHOLDER)
        );
        assert!(matches!(repair.messages[1].role, Role::User));
        let signal = repair.messages[1].content.as_deref().expect("user content");
        assert!(signal.starts_with("Your last reply failed an observable check:"));
        assert!(signal.contains(Failure::NoAnswer.signal()));
        assert!(!signal.contains("{failure}"));
        assert_eq!(repair.max_tokens, 4_096);
        assert_eq!(repair.max_tokens_source, CAP_SOURCE);
        assert!(!repair.stream && repair.n == 1);
        assert_eq!(repair.sample_trace, original.sample_trace);
        assert_eq!(original.messages.len(), 0);
        let cut = repair_input(
            &original,
            &parts("partial answer"),
            Failure::BudgetCut.signal(),
            repair_cap(original.max_tokens),
        );
        assert_eq!(cut.messages[0].content.as_deref(), Some("partial answer"));
        assert!(
            cut.messages[1]
                .content
                .as_deref()
                .expect("user content")
                .contains(Failure::BudgetCut.signal())
        );
    }

    /// The serving path end to end on the fake family, without the environment: the repair pass is a
    /// second request on the same conversation, and the merged usage sums both passes.
    #[tokio::test]
    async fn apply_reruns_a_cut_reply_as_a_second_request_and_merges_the_usage() {
        let (engine, seen) = testkit::probe_engine();
        testkit::wait_for_state(&engine.handle(), crate::sched::worker::EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = AppState::new(testkit::API_KEY, vec![entry]);
        let tenant = TenantId::new("alpha");
        let body =
            br#"{"model":"model-a","messages":[{"role":"user","content":"hi"}],"max_tokens":3}"#;
        let input = parse_chat(body).expect("chat input");
        let first: Collected = (
            parts("abc"),
            FinishReason::Length,
            Usage::new(9, 3, 0),
            Vec::new(),
        );
        assert!(
            apply(
                &state,
                &tenant,
                &input,
                &(
                    parts("done"),
                    FinishReason::Stop,
                    Usage::new(9, 2, 0),
                    Vec::new()
                )
            )
            .await
            .is_none(),
            "a reply without an observable failure stands"
        );
        let (_head, repaired) = apply(&state, &tenant, &input, &first)
            .await
            .expect("repair pass");
        assert_eq!(
            repaired.1,
            FinishReason::Length,
            "the repair pass has the request cap of 3"
        );
        assert_eq!(
            repaired.2.completion_tokens(),
            6,
            "3 of the first pass and 3 of the repair"
        );
        assert!(
            repaired.2.prompt_tokens() > 18,
            "the prompt tokens of both passes, the repair prompt carrying the first reply and the signal"
        );
        // The fixture's special ids (256, 257) are not bytes; they stand for line breaks here.
        let prompt: Vec<u8> = seen
            .lock()
            .expect("prompt lock")
            .iter()
            .map(|&id| u8::try_from(id).unwrap_or(b'\n'))
            .collect();
        let prompt = String::from_utf8_lossy(&prompt);
        assert!(
            prompt.contains("The generation budget ran out before the answer was complete."),
            "{prompt:?}"
        );
        assert!(
            prompt.contains("Correct it and give the complete answer."),
            "{prompt:?}"
        );
    }

    /// The mechanism takes a policy's own decision: a signal it did not derive and a cap it chose.
    #[tokio::test]
    async fn the_mechanism_continues_with_a_signal_and_a_cap_of_its_callers_choice() {
        let (engine, seen) = testkit::probe_engine();
        testkit::wait_for_state(&engine.handle(), crate::sched::worker::EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = AppState::new(testkit::API_KEY, vec![entry]);
        let tenant = TenantId::new("alpha");
        let body =
            br#"{"model":"model-a","messages":[{"role":"user","content":"hi"}],"max_tokens":3}"#;
        let input = parse_chat(body).expect("chat input");
        // A first reply the policy would not classify, continued on a detector's decision.
        let first: Collected = (
            parts("answer"),
            FinishReason::Stop,
            Usage::new(9, 3, 0),
            Vec::new(),
        );
        let (_head, continued) = continue_with_signal(
            &state,
            &tenant,
            &input,
            &first,
            "The reasoning repeated its last step.",
            2,
        )
        .await
        .expect("continuation");
        assert_eq!(
            continued.2.completion_tokens(),
            5,
            "3 of the first pass and 2 of the cap"
        );
        let prompt: Vec<u8> = seen
            .lock()
            .expect("prompt lock")
            .iter()
            .map(|&id| u8::try_from(id).unwrap_or(b'\n'))
            .collect();
        let prompt = String::from_utf8_lossy(&prompt);
        assert!(
            prompt.contains("The reasoning repeated its last step."),
            "{prompt:?}"
        );
    }

    /// A dropped request future cancels the repair job: the engine is back to ready far below the cap.
    #[tokio::test]
    async fn a_dropped_request_cancels_the_repair_job() {
        use crate::sched::worker::EngineState;
        use std::sync::atomic::Ordering;
        // The spawned request needs the runtime, so the waits yield instead of blocking the thread.
        async fn wait_for(what: &str, mut condition: impl FnMut() -> bool) {
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
            while !condition() {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "timed out waiting for {what}"
                );
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        }
        let probes = testkit::probes(std::time::Duration::from_millis(20));
        testkit::wait_for_state(&probes.engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &probes.engine, 4_096);
        let state = std::sync::Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let body =
            br#"{"model":"model-a","messages":[{"role":"user","content":"hi"}],"max_tokens":200}"#;
        let input = parse_chat(body).expect("chat input");
        let first: Collected = (
            parts("abc"),
            FinishReason::Length,
            Usage::new(9, 200, 0),
            Vec::new(),
        );
        let request = tokio::spawn({
            let state = std::sync::Arc::clone(&state);
            async move { apply(&state, &TenantId::new("alpha"), &input, &first).await }
        });
        let decodes = |limit: usize| probes.decodes.load(Ordering::SeqCst) >= limit;
        wait_for("the repair pass to decode", || decodes(2)).await;
        request.abort();
        let handle = probes.engine.handle();
        wait_for("the cancelled repair job to stop", || {
            handle.state() == EngineState::Ready
        })
        .await;
        let decodes = probes.decodes.load(Ordering::SeqCst);
        assert!(
            decodes < 200,
            "the repair ran on after the request was dropped: {decodes} decodes"
        );
        assert!(request.await.expect_err("aborted").is_cancelled());
    }

    /// The chat handler's wiring through the test override: a cut reply on the Raon family comes back
    /// as the repair pass with the usage of both passes; with the switch off the first pass stands.
    #[tokio::test]
    async fn the_chat_handler_returns_the_repair_pass_when_armed() {
        use crate::server::router::router;
        struct ResetOverride;
        impl Drop for ResetOverride {
            fn drop(&mut self) {
                TEST_OVERRIDE.store(-1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _reset = ResetOverride;
        let (engine, _seen) = testkit::probe_engine();
        testkit::wait_for_state(&engine.handle(), crate::sched::worker::EngineState::Ready);
        let mut entry = testkit::entry("e1", "model-a", &engine, 4_096);
        entry.family = RAON_FAMILY.to_owned();
        let app = router(std::sync::Arc::new(AppState::new(
            testkit::API_KEY,
            vec![entry],
        )));
        let body = serde_json::json!({
            "model": "model-a",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3
        });
        let post = |override_value: i8| {
            let app = app.clone();
            let body = body.clone();
            async move {
                TEST_OVERRIDE.store(override_value, std::sync::atomic::Ordering::Relaxed);
                let (status, _headers, bytes) =
                    testkit::send(&app, testkit::post_json("/v1/chat/completions", &body)).await;
                (status, testkit::json_of(&bytes))
            }
        };
        let (status, reply) = post(0).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(
            reply["usage"]["completion_tokens"], 3,
            "switch off: {reply}"
        );
        let (status, reply) = post(1).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["usage"]["completion_tokens"], 6, "switch on: {reply}");
        assert_eq!(reply["choices"][0]["finish_reason"], "length", "{reply}");
    }
}
