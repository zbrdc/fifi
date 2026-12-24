//! Server-sent events for a streaming chat completion.
//!
//! Format: the server design ("Streaming format"). The response headers and the role chunk go out
//! as the queue admits the job, before prefill starts. A keep-alive comment follows every quiet
//! interval, so that a long prefill does not trip a client timeout. Think text goes to
//! `reasoning_content`. A complete tool call goes out as two entries. The last chunk carries the
//! finish reason and the usage, and a successful stream ends with `[DONE]`. After the headers, an
//! error sends one `event: error` — the last usage report of the stream, with the work the job had
//! done — and closes with no `[DONE]`. A job that the engine aborted closes the stream with no
//! event, as on a disconnect.

use super::error::ServerError;
use super::pieces::Piece;
use super::reply::{RunningJob, Step};
use super::wire::{
    ChatCompletionChunk, ChatLogprobs, Completion, CompletionLogprobs, FinishReason, ReplyHead,
    Usage, format_chat_logprobs, format_completion_logprobs,
};
use crate::EngError;
use crate::family::sampler::TokenLogprob;
use crate::tokenizer::TokenizerBundle;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use futures::stream::FuturesUnordered;
use serde::Serialize;
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Role,
    Running,
    Finished,
}

/// The wire shape of a stream.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// Chat chunks: a role chunk first, then deltas.
    Chat,
    /// Text completion chunks: no role chunk, text only.
    Text,
}

type ChoiceFuture =
    Pin<Box<dyn Future<Output = (u32, Result<Step, ServerError>, RunningJob)> + Send>>;

struct ChoiceMeta {
    calls: u32,
    text_offset: usize,
}

/// The state of one stream between two events.
struct Streaming {
    head: ReplyHead,
    single: Option<RunningJob>,
    pending: FuturesUnordered<ChoiceFuture>,
    choice_count: u32,
    metas: Vec<ChoiceMeta>,
    prompt_tokens: u32,
    total_completion_tokens: u32,
    reused_tokens: u32,
    bundle: Option<Arc<TokenizerBundle>>,
    logprobs_enabled: bool,
    include_usage: bool,
    shape: Shape,
    phase: Phase,
}

pub(crate) struct SseStreamOptions {
    pub(crate) bundle: Option<Arc<TokenizerBundle>>,
    pub(crate) logprobs: bool,
    pub(crate) include_usage: bool,
}

pub(crate) fn respond_many(
    head: ReplyHead,
    choices: Vec<RunningJob>,
    opts: SseStreamOptions,
    keep_alive: Duration,
) -> Response {
    start_stream(Shape::Chat, head, choices, opts, keep_alive)
}

pub(crate) fn respond_text_many(
    head: ReplyHead,
    choices: Vec<RunningJob>,
    opts: SseStreamOptions,
    keep_alive: Duration,
) -> Response {
    start_stream(Shape::Text, head, choices, opts, keep_alive)
}

fn next_choice_fut(index: u32, mut job: RunningJob) -> ChoiceFuture {
    Box::pin(async move {
        let res = job.next().await;
        (index, res, job)
    })
}

fn start_stream(
    shape: Shape,
    head: ReplyHead,
    mut choices: Vec<RunningJob>,
    opts: SseStreamOptions,
    keep_alive: Duration,
) -> Response {
    let phase = match shape {
        Shape::Chat => Phase::Role,
        Shape::Text => Phase::Running,
    };
    let choice_count = u32::try_from(choices.len()).unwrap_or(1);
    let metas = (0..choice_count)
        .map(|_| ChoiceMeta {
            calls: 0,
            text_offset: 0,
        })
        .collect();
    let prompt_tokens = choices.first().map_or(0, RunningJob::prompt_tokens);
    let (single, pending) = if choices.len() == 1 {
        (choices.pop(), FuturesUnordered::new())
    } else {
        let queue = FuturesUnordered::new();
        for (idx, job) in choices.into_iter().enumerate() {
            queue.push(next_choice_fut(idx as u32, job));
        }
        (None, queue)
    };
    let state = Streaming {
        head,
        single,
        pending,
        choice_count,
        metas,
        prompt_tokens,
        total_completion_tokens: 0,
        reused_tokens: 0,
        bundle: opts.bundle,
        logprobs_enabled: opts.logprobs,
        include_usage: opts.include_usage,
        shape,
        phase,
    };
    let events = futures::stream::unfold(state, advance)
        .flat_map(|events| futures::stream::iter(events.into_iter().map(Ok::<Event, Infallible>)));
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(keep_alive).text("keep-alive"))
        .into_response()
}

async fn advance(mut state: Streaming) -> Option<(Vec<Event>, Streaming)> {
    let events = match state.phase {
        Phase::Finished => return None,
        Phase::Role => {
            state.phase = Phase::Running;
            (0..state.choice_count)
                .map(|i| chunk_event(&ChatCompletionChunk::role_at(&state.head, i)))
                .collect()
        }
        Phase::Running => {
            if let Some(ref mut running) = state.single {
                match running.next().await {
                    Ok(Step::Pieces(pieces)) => {
                        let raw_lps = running.take_logprobs();
                        piece_events(&mut state, 0, pieces, raw_lps)
                    }
                    Ok(Step::Done {
                        pieces,
                        finish,
                        usage,
                    }) => {
                        state.phase = Phase::Finished;
                        let raw_lps = running.take_logprobs();
                        let (mut events, rem_lps) =
                            piece_events_with_tail(&mut state, 0, pieces, raw_lps);
                        events.push(last_single_event(&state, finish, usage, rem_lps));
                        events.push(Event::default().data("[DONE]"));
                        events
                    }
                    Ok(Step::Aborted) => {
                        state.phase = Phase::Finished;
                        Vec::new()
                    }
                    Err(error) => {
                        state.phase = Phase::Finished;
                        vec![error_event(&error, Some(running.partial_usage()))]
                    }
                }
            } else {
                match state.pending.next().await {
                    Some((idx, Ok(Step::Pieces(pieces)), mut job)) => {
                        let raw_lps = job.take_logprobs();
                        let events = piece_events(&mut state, idx, pieces, raw_lps);
                        state.pending.push(next_choice_fut(idx, job));
                        events
                    }
                    Some((
                        idx,
                        Ok(Step::Done {
                            pieces,
                            finish,
                            usage,
                        }),
                        mut job,
                    )) => {
                        let raw_lps = job.take_logprobs();
                        state.total_completion_tokens = state
                            .total_completion_tokens
                            .saturating_add(usage.completion_tokens());
                        if idx == 0 {
                            state.reused_tokens = usage.reused_tokens();
                        }
                        let (mut events, rem_lps) =
                            piece_events_with_tail(&mut state, idx, pieces, raw_lps);
                        let is_last = state.pending.is_empty();
                        let total_usage = Usage::new(
                            state.prompt_tokens,
                            state.total_completion_tokens,
                            state.reused_tokens,
                        );
                        match state.shape {
                            Shape::Chat => {
                                events.push(chunk_event(&ChatCompletionChunk::last_with(
                                    &state.head,
                                    idx,
                                    finish,
                                    None,
                                    rem_lps.into_chat(),
                                )));
                                if is_last {
                                    state.phase = Phase::Finished;
                                    if state.include_usage {
                                        events.push(chunk_event(
                                            &ChatCompletionChunk::usage_chunk(
                                                &state.head,
                                                total_usage,
                                            ),
                                        ));
                                    }
                                    events.push(Event::default().data("[DONE]"));
                                }
                            }
                            Shape::Text => {
                                let final_usage =
                                    (is_last && state.include_usage).then_some(total_usage);
                                events.push(chunk_event(&Completion::last_with(
                                    &state.head,
                                    idx,
                                    finish,
                                    final_usage,
                                    rem_lps.into_text(),
                                )));
                                if is_last {
                                    state.phase = Phase::Finished;
                                    events.push(Event::default().data("[DONE]"));
                                }
                            }
                        }
                        events
                    }
                    Some((_, Ok(Step::Aborted), _)) => {
                        if state.pending.is_empty() {
                            state.phase = Phase::Finished;
                            vec![Event::default().data("[DONE]")]
                        } else {
                            Vec::new()
                        }
                    }
                    Some((_, Err(error), job)) => {
                        state.phase = Phase::Finished;
                        state.pending.clear();
                        let mut partial = job.partial_usage();
                        let agg = Usage::new(
                            state.prompt_tokens,
                            state
                                .total_completion_tokens
                                .saturating_add(partial.completion_tokens()),
                            partial.reused_tokens(),
                        );
                        let _ = &mut partial;
                        vec![error_event(&error, Some(agg))]
                    }
                    None => {
                        state.phase = Phase::Finished;
                        vec![Event::default().data("[DONE]")]
                    }
                }
            }
        }
    };
    Some((events, state))
}

enum FormattedStepLogprobs {
    None,
    Chat(ChatLogprobs),
    Text(CompletionLogprobs),
}

impl FormattedStepLogprobs {
    fn is_empty(&self) -> bool {
        match self {
            Self::None => true,
            Self::Chat(c) => c.content.is_empty(),
            Self::Text(t) => t.tokens.is_empty(),
        }
    }

    fn take(&mut self) -> Self {
        std::mem::replace(self, Self::None)
    }

    fn into_chat(self) -> Option<ChatLogprobs> {
        match self {
            Self::Chat(c) if !c.content.is_empty() => Some(c),
            _ => None,
        }
    }

    fn into_text(self) -> Option<CompletionLogprobs> {
        match self {
            Self::Text(t) if !t.tokens.is_empty() => Some(t),
            _ => None,
        }
    }
}

fn format_step_logprobs(
    state: &mut Streaming,
    choice_idx: u32,
    raw: &[TokenLogprob],
) -> FormattedStepLogprobs {
    if !state.logprobs_enabled || raw.is_empty() {
        return FormattedStepLogprobs::None;
    }
    let Some(ref bundle) = state.bundle else {
        return FormattedStepLogprobs::None;
    };
    match state.shape {
        Shape::Chat => {
            let lp = format_chat_logprobs(bundle.tokenizer(), bundle.eos_token_ids(), raw);
            if lp.content.is_empty() {
                FormattedStepLogprobs::None
            } else {
                FormattedStepLogprobs::Chat(lp)
            }
        }
        Shape::Text => {
            let meta = &mut state.metas[choice_idx as usize];
            let lp = format_completion_logprobs(
                bundle.tokenizer(),
                bundle.eos_token_ids(),
                raw,
                &mut meta.text_offset,
            );
            if lp.tokens.is_empty() {
                FormattedStepLogprobs::None
            } else {
                FormattedStepLogprobs::Text(lp)
            }
        }
    }
}

fn piece_events(
    state: &mut Streaming,
    choice_idx: u32,
    pieces: Vec<Piece>,
    raw_lps: Vec<TokenLogprob>,
) -> Vec<Event> {
    piece_events_with_tail(state, choice_idx, pieces, raw_lps).0
}

fn piece_events_with_tail(
    state: &mut Streaming,
    choice_idx: u32,
    pieces: Vec<Piece>,
    raw_lps: Vec<TokenLogprob>,
) -> (Vec<Event>, FormattedStepLogprobs) {
    let mut step_lps = format_step_logprobs(state, choice_idx, &raw_lps);
    let mut events = Vec::new();
    for piece in pieces {
        match piece {
            Piece::Content(text) => {
                let lps = step_lps.take();
                events.push(content_event(state, choice_idx, text, lps));
            }
            Piece::Reasoning(text) => {
                let lps = step_lps.take().into_chat();
                events.push(chunk_event(&ChatCompletionChunk::reasoning_with(
                    &state.head,
                    choice_idx,
                    text,
                    lps,
                )));
            }
            Piece::Call(call) => {
                let meta = &mut state.metas[choice_idx as usize];
                let call_idx = meta.calls;
                meta.calls += 1;
                let start = ChatCompletionChunk::tool_call_start_at(
                    &state.head,
                    choice_idx,
                    call_idx,
                    call.id,
                    call.name,
                );
                let lps = step_lps.take().into_chat();
                let arguments = ChatCompletionChunk::tool_call_arguments_at(
                    &state.head,
                    choice_idx,
                    call_idx,
                    call.arguments,
                    lps,
                );
                events.push(chunk_event(&start));
                events.push(chunk_event(&arguments));
            }
        }
    }
    (events, step_lps)
}

fn content_event(
    state: &Streaming,
    choice_idx: u32,
    text: String,
    lps: FormattedStepLogprobs,
) -> Event {
    match state.shape {
        Shape::Chat => chunk_event(&ChatCompletionChunk::content_with(
            &state.head,
            choice_idx,
            text,
            lps.into_chat(),
        )),
        Shape::Text => chunk_event(&Completion::chunk_with(
            &state.head,
            choice_idx,
            text,
            lps.into_text(),
        )),
    }
}

fn last_single_event(
    state: &Streaming,
    finish: FinishReason,
    usage: Usage,
    rem_lps: FormattedStepLogprobs,
) -> Event {
    let final_usage = state.include_usage.then_some(usage);
    let _ = rem_lps.is_empty();
    match state.shape {
        Shape::Chat => chunk_event(&ChatCompletionChunk::last_with(
            &state.head,
            0,
            finish,
            final_usage,
            rem_lps.into_chat(),
        )),
        Shape::Text => chunk_event(&Completion::last_with(
            &state.head,
            0,
            finish,
            final_usage,
            rem_lps.into_text(),
        )),
    }
}

fn chunk_event(chunk: &impl Serialize) -> Event {
    Event::default().json_data(chunk).unwrap_or_else(|error| {
        error_event(
            &ServerError::Eng(EngError::Backend {
                operation: "serialize",
                message: error.to_string(),
            }),
            None,
        )
    })
}

/// The data of the event is the error body, with the job's partial usage beside it for a running
/// job that failed. That usage is the stream's last usage report, because no `usage` chunk follows
/// an error.
fn error_event(error: &ServerError, usage: Option<Usage>) -> Event {
    error.log();
    let body = match usage {
        Some(usage) => error.body_with_usage(&usage),
        None => error.body(),
    };
    Event::default().event("error").data(body.to_string())
}

#[cfg(test)]
mod tests {
    use crate::EngError;
    use crate::sched::worker::{Engine, EngineState};
    use crate::server::contract::assert_schema;
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit::{self, Ending, SseEvent};
    use axum::Router;
    use axum::http::{StatusCode, header};
    use futures::StreamExt;
    use serde_json::{Value, json};
    use std::sync::Arc;
    use std::time::Duration;

    const CALL: &str = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>";

    fn app_with_keep_alive(engine: &Engine, keep_alive: Duration) -> Router {
        let entry = testkit::entry("e1", "model-a", engine, 4_096);
        let state = AppState::new(testkit::API_KEY, vec![entry]).with_keep_alive(keep_alive);
        router(Arc::new(state))
    }

    fn app(engine: &Engine) -> Router {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        app_with_keep_alive(engine, Duration::from_secs(15))
    }

    fn stream_request(extra: Value) -> Value {
        let mut body = json!({
            "model": "model-a",
            "stream": true,
            "tools": [{"type": "function", "function": {
                "name": "add",
                "parameters": {"type": "object", "properties": {
                    "a": {"type": "integer"}, "b": {"type": "number"}}}}}],
            "messages": [{"role": "user", "content": "hi"}]
        });
        for (key, value) in extra.as_object().expect("object").iter() {
            body[key] = value.clone();
        }
        body
    }

    async fn stream(app: &Router, body: &Value) -> (StatusCode, String, Vec<SseEvent>) {
        let (status, headers, bytes) =
            testkit::send(app, testkit::post_json("/v1/chat/completions", body)).await;
        let content_type = headers[header::CONTENT_TYPE]
            .to_str()
            .expect("type")
            .to_string();
        (status, content_type, testkit::sse_events(&bytes))
    }

    fn chunk(event: &SseEvent) -> Value {
        assert_eq!(event.name, None, "{event:?}");
        serde_json::from_str(&event.data).expect("chunk json")
    }

    fn deltas(events: &[SseEvent]) -> Vec<Value> {
        events
            .iter()
            .filter(|event| event.data != "[DONE]" && event.name.is_none())
            .map(|event| chunk(event)["choices"][0]["delta"].clone())
            .collect()
    }

    fn joined(deltas: &[Value], field: &str) -> String {
        deltas
            .iter()
            .filter_map(|delta| delta[field].as_str())
            .collect()
    }

    #[tokio::test]
    async fn stream_ends_with_usage_event_then_done() {
        let engine = testkit::engine(testkit::script("Hi!"));
        let (status, content_type, events) =
            stream(&app(&engine), &stream_request(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type, "text/event-stream");
        assert_eq!(events.len(), 6, "{events:?}");
        assert_eq!(events[5].data, "[DONE]");
        let texts: Vec<Value> = events[1..4]
            .iter()
            .map(|event| chunk(event)["choices"][0]["delta"]["content"].clone())
            .collect();
        assert_eq!(texts, [json!("H"), json!("i"), json!("!")]);
        let last = chunk(&events[4]);
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert_eq!(last["choices"][0]["delta"], json!({}));
        assert_eq!(last["usage"]["prompt_tokens"], 21);
        assert_eq!(last["usage"]["completion_tokens"], 4);
        assert_eq!(last["usage"]["total_tokens"], 25);
        for event in &events[..5] {
            assert_schema("ChatCompletionChunk", &chunk(event));
        }
    }

    #[tokio::test]
    async fn only_the_first_chunk_carries_the_role_and_only_the_last_carries_usage() {
        let engine = testkit::engine(testkit::script("abc"));
        let (_, _, events) = stream(&app(&engine), &stream_request(json!({}))).await;
        let chunks: Vec<Value> = events[..events.len() - 1].iter().map(chunk).collect();
        assert_eq!(
            chunks[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        for later in &chunks[1..] {
            assert!(
                later["choices"][0]["delta"].get("role").is_none(),
                "{later}"
            );
        }
        for early in &chunks[..chunks.len() - 1] {
            assert!(early.get("usage").is_none(), "{early}");
            assert!(
                early["choices"][0].get("finish_reason").is_none(),
                "{early}"
            );
        }
        assert!(
            chunks[0]["id"]
                .as_str()
                .expect("id")
                .starts_with("chatcmpl-")
        );
        assert_eq!(chunks[0]["id"], chunks[3]["id"]);
        assert_eq!(chunks[0]["model"], "model-a");
    }

    #[tokio::test]
    async fn the_usage_event_of_a_stream_reports_the_reused_tokens() {
        let engine = testkit::engine([testkit::script("a"), testkit::script("b")].concat());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let mut entry = testkit::entry("e1", "model-a", &engine, 4_096);
        entry.prefix_reuse = true;
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        let mut reused = Vec::new();
        for messages in [
            json!([{"role": "user", "content": "hi"}]),
            json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "more"},
            ]),
        ] {
            let body = stream_request(json!({"messages": messages}));
            let (_, _, events) = stream(&app, &body).await;
            let usage = chunk(&events[events.len() - 2])["usage"].clone();
            reused.push(usage["reused_tokens"].clone());
        }
        // The key of the first prompt is `<|im_start|>user\nhi<|im_end|>\n`: 10 ids.
        assert_eq!(reused, [json!(0), json!(10)]);
    }

    #[tokio::test]
    async fn a_stop_string_ends_the_stream_and_its_text_never_reaches_the_client() {
        let engine = testkit::engine(testkit::script("one END two"));
        let body = stream_request(json!({"stop": ["END"]}));
        let (_, _, events) = stream(&app(&engine), &body).await;
        let deltas = deltas(&events);
        assert_eq!(joined(&deltas, "content"), "one");
        for delta in &deltas[1..] {
            assert!(delta["content"] != "", "an empty content chunk: {delta}");
        }
        let last = chunk(&events[events.len() - 2]);
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn max_tokens_ends_the_stream_with_length() {
        let engine = testkit::engine(testkit::script("abcdef"));
        let body = stream_request(json!({"max_tokens": 2}));
        let (_, _, events) = stream(&app(&engine), &body).await;
        let last = chunk(&events[events.len() - 2]);
        assert_eq!(last["choices"][0]["finish_reason"], "length");
        assert_eq!(last["usage"]["completion_tokens"], 2);
        assert_eq!(events[events.len() - 1].data, "[DONE]");
    }

    #[tokio::test]
    async fn think_text_goes_to_reasoning_content_and_never_to_content() {
        let engine = testkit::engine(testkit::script("<think>plan</think>Done."));
        let (_, _, events) = stream(&app(&engine), &stream_request(json!({}))).await;
        let deltas = deltas(&events);
        assert_eq!(joined(&deltas, "reasoning_content"), "plan");
        assert_eq!(joined(&deltas, "content"), "Done.");
        let first_content = deltas
            .iter()
            .position(|d| d["content"] == "D")
            .expect("content");
        let last_reasoning = deltas
            .iter()
            .rposition(|delta| delta.get("reasoning_content").is_some())
            .expect("reasoning");
        assert!(last_reasoning < first_content, "reasoning must come first");
    }

    #[tokio::test]
    async fn a_complete_tool_call_streams_as_two_entries_and_finishes_with_tool_calls() {
        let text = format!("Adding.{CALL}");
        let engine = testkit::engine(testkit::script(&text));
        let (_, _, events) = stream(&app(&engine), &stream_request(json!({}))).await;
        let deltas = deltas(&events);
        assert_eq!(joined(&deltas, "content"), "Adding.");
        let calls: Vec<&Value> = deltas
            .iter()
            .filter(|delta| delta.get("tool_calls").is_some())
            .collect();
        assert_eq!(calls.len(), 2, "{deltas:?}");
        assert_eq!(
            calls[0]["tool_calls"],
            json!([{"index": 0, "id": "call_0000000000000001_0", "type": "function",
                    "function": {"name": "add", "arguments": ""}}])
        );
        assert_eq!(
            calls[1]["tool_calls"],
            json!([{"index": 0, "function": {"arguments": "{\"a\":1,\"b\":2}"}}])
        );
        let all = events
            .iter()
            .map(|event| event.data.as_str())
            .collect::<String>();
        assert!(!all.contains("tool_call>"), "markup leaked: {all}");
        let last = chunk(&events[events.len() - 2]);
        assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
        assert_schema("ChatCompletionChunk", &last);
    }

    #[tokio::test]
    async fn two_tool_calls_carry_the_indices_0_0_1_1() {
        let text = format!("{CALL}{CALL}");
        let engine = testkit::engine(testkit::script(&text));
        let (_, _, events) = stream(&app(&engine), &stream_request(json!({}))).await;
        let indices: Vec<Value> = deltas(&events)
            .iter()
            .filter_map(|delta| delta.get("tool_calls"))
            .map(|entries| entries[0]["index"].clone())
            .collect();
        assert_eq!(indices, [json!(0), json!(0), json!(1), json!(1)]);
        let last = chunk(&events[events.len() - 2]);
        assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
    }

    #[tokio::test]
    async fn text_that_a_stop_string_might_still_match_is_sent_when_the_reply_ends() {
        // "EN" is a prefix of the stop string "END", so the parser holds it back until the end.
        let engine = testkit::engine(testkit::script("one EN"));
        let body = stream_request(json!({"stop": ["END"]}));
        let (_, _, events) = stream(&app(&engine), &body).await;
        let deltas = deltas(&events);
        assert_eq!(joined(&deltas, "content"), "one EN");
        let last = chunk(&events[events.len() - 2]);
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert_eq!(events[events.len() - 1].data, "[DONE]");
    }

    #[tokio::test]
    async fn a_stream_request_to_a_stopped_engine_returns_503_json_not_a_stream() {
        let engine = testkit::engine(Vec::new());
        let app = app(&engine);
        engine.shutdown();
        let (status, headers, bytes) = testkit::send(
            &app,
            testkit::post_json("/v1/chat/completions", &stream_request(json!({}))),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(headers[header::CONTENT_TYPE], "application/json");
        let body = testkit::json_of(&bytes);
        assert_schema("Error", &body);
        assert_eq!(body["error"]["code"], "overloaded");
    }

    #[tokio::test]
    async fn a_malformed_call_streams_as_text_and_the_reason_stays_stop() {
        let broken = "<tool_call><function=add><parameter=a>1</parameter></tool_call>";
        let engine = testkit::engine(testkit::script(broken));
        let (_, _, events) = stream(&app(&engine), &stream_request(json!({}))).await;
        let deltas = deltas(&events);
        assert_eq!(joined(&deltas, "content"), broken);
        let last = chunk(&events[events.len() - 2]);
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn pre_header_error_returns_json_even_when_stream_true() {
        let engine = testkit::engine(Vec::new());
        let app = app(&engine);
        let unknown = stream_request(json!({"model": "other"}));
        let (status, headers, bytes) =
            testkit::send(&app, testkit::post_json("/v1/chat/completions", &unknown)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(headers[header::CONTENT_TYPE], "application/json");
        assert_schema("Error", &testkit::json_of(&bytes));
        let invalid = stream_request(json!({"max_tokens": 0}));
        let (status, headers, _) =
            testkit::send(&app, testkit::post_json("/v1/chat/completions", &invalid)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(headers[header::CONTENT_TYPE], "application/json");
    }

    #[tokio::test]
    async fn a_failure_during_prefill_is_an_error_event_after_the_role_chunk() {
        let engine = testkit::refusing_engine(EngError::MemoryPlan("no room".to_string()));
        let (status, content_type, events) =
            stream(&app(&engine), &stream_request(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type, "text/event-stream");
        assert_eq!(events.len(), 2, "{events:?}");
        assert_eq!(
            chunk(&events[0])["choices"][0]["delta"]["role"],
            "assistant"
        );
        assert_eq!(events[1].name.as_deref(), Some("error"));
        let body: Value = serde_json::from_str(&events[1].data).expect("error json");
        assert_schema("Error", &body);
        assert_eq!(body["error"]["code"], "memory_plan");
    }

    #[tokio::test]
    async fn a_bad_request_from_a_running_job_is_the_backend_error_event() {
        // An engine defect wearing BadRequest mid-job reaches the stream as the
        // sanitized backend row, not a client-blaming 400 with native text.
        let engine =
            testkit::refusing_engine(EngError::BadRequest("prompt span is outside".to_string()));
        let (status, content_type, events) =
            stream(&app(&engine), &stream_request(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type, "text/event-stream");
        let error = events
            .iter()
            .find(|event| event.name.as_deref() == Some("error"))
            .expect("an error event");
        let body: Value = serde_json::from_str(&error.data).expect("error json");
        assert_schema("Error", &body);
        assert_eq!(body["error"]["code"], "backend_error");
        assert_eq!(body["error"]["message"], "Model execution failed.");
    }

    #[tokio::test]
    async fn error_after_headers_emits_one_error_event_and_closes() {
        let failure = EngError::Backend {
            operation: "qmm",
            message: "Metal command buffer 7 failed".to_string(),
        };
        let engine = testkit::ending_engine("ab", Ending::Error(failure));
        let (status, _, events) = stream(&app(&engine), &stream_request(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(events.len(), 4, "{events:?}");
        assert_eq!(chunk(&events[1])["choices"][0]["delta"]["content"], "a");
        assert_eq!(chunk(&events[2])["choices"][0]["delta"]["content"], "b");
        assert_eq!(events[3].name.as_deref(), Some("error"));
        let body: Value = serde_json::from_str(&events[3].data).expect("error json");
        assert_schema("BackendError", &body);
        assert!(!events[3].data.contains("Metal"), "{:?}", events[3]);
        assert!(events.iter().all(|event| event.data != "[DONE]"));
        // The error event is the stream's last usage report: the two committed
        // tokens beside the accepted prompt. No usage chunk follows an error.
        assert_eq!(body["usage"]["completion_tokens"], 2);
        assert!(body["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
        assert!(
            events[..3]
                .iter()
                .all(|event| !event.data.contains("usage"))
        );
    }

    #[tokio::test]
    async fn a_job_that_the_engine_aborts_closes_the_stream_without_done_or_error() {
        let engine = testkit::ending_engine("ab", Ending::Cancel);
        let (status, _, events) = stream(&app(&engine), &stream_request(json!({}))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(events.len(), 3, "{events:?}");
        assert!(events.iter().all(|event| event.name.is_none()));
        assert!(events.iter().all(|event| event.data != "[DONE]"));
    }

    #[tokio::test]
    async fn the_headers_and_the_role_chunk_go_out_before_prefill_starts() {
        let (engine, gate) = testkit::gated_engine(testkit::script("ok"));
        let app = app_with_keep_alive(&engine, Duration::from_secs(15));
        let request = testkit::post_json("/v1/chat/completions", &stream_request(json!({})));
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            tower::ServiceExt::oneshot(app, request),
        )
        .await
        .expect("the headers before prefill")
        .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream"
        );
        assert_eq!(engine.handle().state(), EngineState::Loading);
        let mut frames = response.into_body().into_data_stream();
        let first = tokio::time::timeout(Duration::from_secs(5), frames.next())
            .await
            .expect("the role chunk before prefill")
            .expect("a frame")
            .expect("bytes");
        let text = String::from_utf8(first.to_vec()).expect("utf-8");
        assert!(text.starts_with("data: {"), "{text}");
        assert!(text.contains(r#""role":"assistant""#), "{text}");
        drop(gate);
        let mut rest = String::new();
        while let Some(frame) = frames.next().await {
            rest.push_str(std::str::from_utf8(&frame.expect("bytes")).expect("utf-8"));
        }
        assert!(rest.ends_with("data: [DONE]\n\n"), "{rest}");
    }

    #[tokio::test]
    async fn a_keep_alive_comment_follows_a_quiet_interval() {
        let (engine, gate) = testkit::gated_engine(testkit::script("ok"));
        let app = app_with_keep_alive(&engine, Duration::from_millis(40));
        let request = testkit::post_json("/v1/chat/completions", &stream_request(json!({})));
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            tower::ServiceExt::oneshot(app, request),
        )
        .await
        .expect("the headers before prefill")
        .expect("response");
        let mut frames = response.into_body().into_data_stream();
        let _role = frames.next().await.expect("the role chunk").expect("bytes");
        let comment = tokio::time::timeout(Duration::from_secs(5), frames.next())
            .await
            .expect("a keep-alive within five seconds")
            .expect("a frame")
            .expect("bytes");
        assert_eq!(comment.as_ref(), b": keep-alive\n\n");
        drop(gate);
    }

    struct HttpVramPart {
        cells: usize,
        fed: usize,
        used: std::sync::Arc<std::sync::atomic::AtomicU64>,
    }

    impl Drop for HttpVramPart {
        fn drop(&mut self) {
            self.used
                .fetch_sub(self.cells as u64, std::sync::atomic::Ordering::SeqCst);
        }
    }

    struct HttpVramHost {
        ceiling: usize,
        running: HttpVramPart,
        used: std::sync::Arc<std::sync::atomic::AtomicU64>,
        budget: std::sync::Arc<std::sync::atomic::AtomicU64>,
    }

    impl crate::family::session::TokenStepper for HttpVramHost {
        const OPERATION: &'static str = "http_vram_host";

        fn feed(&mut self, _token: u32) -> Result<(), EngError> {
            self.running.fed += 1;
            Ok(())
        }

        fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
            let emitted = self.running.fed;
            self.running.fed += 1;
            // 258 is the fixture tokenizer's vocabulary; a wider row samples ids it cannot decode.
            // `PartHost::sampler_vocab` below must agree: the pooled path takes its limit from there.
            let mut row = vec![0.0; 258];
            let pick = if emitted % 3 == 2 {
                testkit::EOS as usize
            } else {
                usize::from(b'k')
            };
            row[pick] = 6.0;
            Ok(row)
        }

        fn fed(&self) -> usize {
            self.running.fed
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.running.fed = 0;
            Ok(())
        }
    }

    impl crate::family::executor::ExecutorOps for HttpVramHost {
        type Session = crate::family::session::DecodeSession;

        fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
            st.history()
        }

        fn reset(&mut self, st: &mut Self::Session) -> Result<(), EngError> {
            st.reset(self)
        }

        fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<(), EngError> {
            let cells = self.running.cells;
            st.prefill(self, toks, cells)
        }

        fn decode(
            &mut self,
            st: &mut Self::Session,
            generation: &mut crate::family::executor::GenerationState,
        ) -> Result<crate::tokenizer::DecodeBatch, EngError> {
            let limits = crate::family::session::Limits {
                eos: &[testkit::EOS],
                sampler_vocab: 258,
                context_limit: self.running.cells,
            };
            st.decode(self, generation, &limits)
        }

        fn boundary(&mut self, _st: &mut Self::Session) {}
    }

    impl crate::family::pooled_sessions::PartHost for HttpVramHost {
        type Part = HttpVramPart;
        const LABEL: &'static str = "http_vram_host";

        fn check_sessions(&self) -> Result<(), EngError> {
            Ok(())
        }

        fn context_cells(&self) -> usize {
            self.running.cells
        }

        fn ceiling_cells(&self) -> usize {
            self.ceiling
        }

        fn new_part(&mut self, cells: usize) -> Result<HttpVramPart, EngError> {
            let need = cells as u64;
            let cur = self.used.load(std::sync::atomic::Ordering::SeqCst);
            let cap = self.budget.load(std::sync::atomic::Ordering::SeqCst);
            if cur.saturating_add(need) > cap {
                return Err(EngError::MemoryPlan(format!(
                    "vram short: {cur} + {need} > {cap}"
                )));
            }
            self.used
                .fetch_add(need, std::sync::atomic::Ordering::SeqCst);
            Ok(HttpVramPart {
                cells,
                fed: 0,
                used: std::sync::Arc::clone(&self.used),
            })
        }

        fn swap_part(&mut self, part: &mut HttpVramPart) {
            std::mem::swap(&mut self.running, part);
        }

        fn grow_part(&mut self, part: &mut HttpVramPart, cells: usize) -> Result<(), EngError> {
            let mut bigger = self.new_part(cells)?;
            bigger.fed = part.fed;
            *part = bigger;
            Ok(())
        }

        fn part_cells(part: &HttpVramPart) -> usize {
            part.cells
        }

        fn part_fed(part: &HttpVramPart) -> usize {
            part.fed
        }

        fn part_bytes_at(&self, cells: usize) -> u64 {
            cells as u64
        }

        fn free_device_bytes(&self) -> Option<u64> {
            let cap = self.budget.load(std::sync::atomic::Ordering::SeqCst);
            let cur = self.used.load(std::sync::atomic::Ordering::SeqCst);
            Some(cap.saturating_sub(cur))
        }

        fn eos_ids(&self) -> std::sync::Arc<[u32]> {
            std::sync::Arc::from([testkit::EOS])
        }

        fn sampler_vocab(&self) -> usize {
            258
        }

        fn embedding_rows(&self) -> usize {
            260
        }
    }

    #[tokio::test]
    async fn off_mode_insufficient_kv_capacity_with_idle_sessions_returns_503_json_not_200_sse_error()
     {
        let budget = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(32_768));
        let budget_ctl = std::sync::Arc::clone(&budget);
        let engine = crate::sched::worker::spawn_engine(512, move |_| {
            let used = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(16_384));
            let host = HttpVramHost {
                ceiling: 16_384,
                running: HttpVramPart {
                    cells: 16_384,
                    fed: 0,
                    used: std::sync::Arc::clone(&used),
                },
                used,
                budget: budget_ctl,
            };
            crate::family::pooled_sessions::PooledSessions::new(
                host,
                crate::family::session::DecodeSession::default(),
                4,
                false,
            )
        })
        .expect("spawn pooled engine");
        while engine.handle().state() != EngineState::Ready {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        let app = app(&engine);

        // 1. Leave three idle sessions occupying GPU cells in `Off` mode.
        budget.store(8_192, std::sync::atomic::Ordering::SeqCst);
        let medium = "x".repeat(900);
        let warm_req = stream_request(
            json!({"messages": [{"role": "user", "content": medium}], "max_tokens": 2}),
        );
        let (r1, r2, r3) = tokio::join!(
            stream(&app, &warm_req),
            stream(&app, &warm_req),
            stream(&app, &warm_req),
        );
        for (st, ct, evs) in [r1, r2, r3] {
            assert_eq!(st, StatusCode::OK);
            assert_eq!(ct, "text/event-stream");
            assert_eq!(evs.last().map(|e| e.data.as_str()), Some("[DONE]"));
        }

        // Tighten device VRAM so `max_session_cells = 2_048` (`3_072` B total - `1_024` B idle).
        budget.store(3_072, std::sync::atomic::Ordering::SeqCst);
        let (_, _, sync_evs) = stream(&app, &stream_request(json!({"max_tokens": 1}))).await;
        assert_eq!(sync_evs.last().map(|e| e.data.as_str()), Some("[DONE]"));

        // 2. Request requiring > 2,048 cells (`< context_limit = 16,384`) MUST be rejected with
        //    HTTP 503 JSON (`code = overloaded`) BEFORE streaming HTTP 200 SSE headers!
        let oversize_for_vram = "z".repeat(2_400);
        let req = stream_request(json!({
            "messages": [{"role": "user", "content": oversize_for_vram}],
            "max_tokens": 16
        }));
        let (status, headers, bytes) =
            testkit::send(&app, testkit::post_json("/v1/chat/completions", &req)).await;
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "insufficient KV capacity must never return HTTP 200 followed by SSE error"
        );
        assert_eq!(headers[header::CONTENT_TYPE], "application/json");
        assert!(headers.contains_key(header::RETRY_AFTER));
        let err_json = testkit::json_of(&bytes);
        assert_schema("Error", &err_json);
        assert_eq!(err_json["error"]["code"], "overloaded");

        // 3. Subsequent satisfiable streaming request reclaims remaining idle sessions on demand
        //    and streams cleanly to `[DONE]`.
        let fit_prompt = "m".repeat(1_400);
        let (ok_status, ok_ct, ok_evs) = stream(
            &app,
            &stream_request(json!({
                "messages": [{"role": "user", "content": fit_prompt}],
                "max_tokens": 2
            })),
        )
        .await;
        assert_eq!(ok_status, StatusCode::OK);
        assert_eq!(ok_ct, "text/event-stream");
        assert!(ok_evs.iter().all(|e| e.name.as_deref() != Some("error")));
        assert_eq!(ok_evs.last().map(|e| e.data.as_str()), Some("[DONE]"));
    }

    #[tokio::test]
    async fn chat_stream_honors_stream_options_n_and_logprobs() {
        let engine = testkit::logit_engine(258, |_pos, _hist| {
            let mut logits = vec![-20.0f32; 258];
            logits[b'x' as usize] = 3.0;
            logits[b'y' as usize] = 2.0;
            logits
        });
        let router = app(&engine);

        // include_usage: false omits final usage object while keeping [DONE].
        let (st, _ct, evs) = stream(
            &router,
            &stream_request(json!({
                "max_tokens": 2,
                "temperature": 0.0,
                "stream_options": {"include_usage": false}
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(evs.last().unwrap().data, "[DONE]");
        for ev in &evs[..evs.len() - 1] {
            let v = chunk(ev);
            assert_schema("ChatCompletionChunk", &v);
            assert!(v.get("usage").is_none(), "expected no usage chunk: {v}");
        }

        // n: 2 + logprobs: true + top_logprobs: 2 + include_usage: true
        let (st2, _ct2, evs2) = stream(
            &router,
            &stream_request(json!({
                "max_tokens": 2,
                "temperature": 0.8,
                "seed": 11,
                "n": 2,
                "logprobs": true,
                "top_logprobs": 2,
                "stream_options": {"include_usage": true}
            })),
        )
        .await;
        assert_eq!(st2, StatusCode::OK);
        assert_eq!(evs2.last().unwrap().data, "[DONE]");
        let mut saw_idx_0 = false;
        let mut saw_idx_1 = false;
        let mut saw_lp = false;
        for ev in &evs2[..evs2.len() - 1] {
            let v = chunk(ev);
            assert_schema("ChatCompletionChunk", &v);
            if let Some(c0) = v["choices"].as_array().and_then(|a| a.first()) {
                if c0["index"] == 0 {
                    saw_idx_0 = true;
                } else if c0["index"] == 1 {
                    saw_idx_1 = true;
                }
                if c0.get("logprobs").is_some() {
                    saw_lp = true;
                }
            }
        }
        assert!(saw_idx_0 && saw_idx_1 && saw_lp);
        let usage_chunk = chunk(&evs2[evs2.len() - 2]);
        assert_eq!(usage_chunk["usage"]["completion_tokens"], 4);
    }
}
