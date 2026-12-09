//! `POST /v1/score`: conditional token and sequence scoring.
//!
//! This is an explicit `fifi` extension, not an OpenAI-compatible endpoint. It reports raw model
//! probabilities: no temperature, top-p, min-p, grammar, or logit bias is applied, and a request
//! that sets a sampling field is refused rather than silently scored under a different
//! distribution. The prompt and continuation stay distinct: the first prompt token has no
//! preceding row, and `nll`, `perplexity`, and `entropy` cover the continuation only.
//!
//! The request runs through the same engine admission, queue, cancellation, session, and usage
//! accounting as generation. It is a serialized job on the selected engine, never a second
//! executor or scheduler.

use super::auth::TenantId;
use super::chat::{read_body, refusal};
use super::error::ServerError;
use super::messages::bad;
use super::score_wire::{ScoreInput, parse_score, score_reply};
use super::state::AppState;
use super::tokenize::{blocking, entry_of, log_served};
use super::validate::json_object;
use crate::EngError;
use crate::family::executor::GenerationState;
use crate::family::scoring::{ScoreOutput, ScoreRequest};
use crate::sched::job::{Job, JobEvent};
use crate::tokenizer::IncrementalDecoder;
use axum::Extension;
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

/// The route handler. Every failure before the score is a JSON error.
pub(crate) async fn score(
    State(state): State<Arc<AppState>>,
    tenant: Option<Extension<TenantId>>,
    body: Body,
) -> Response {
    let tenant = TenantId::from_extension(tenant);
    match reply(&state, &tenant, body).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn reply(state: &AppState, tenant: &TenantId, body: Body) -> Result<Response, ServerError> {
    let object = json_object(&read_body(body).await?)?;
    let input: ScoreInput = parse_score(&object)?;
    let ScoreInput {
        prompt: prompt_input,
        continuation: continuation_input,
        top_n,
        include_prompt_logprobs,
    } = input;
    let entry = entry_of(state, &object)?;
    let bundle = Arc::clone(&entry.bundle);
    let (prompt, continuation) = blocking(move || {
        let tokenizer = bundle.tokenizer();
        let prompt = match prompt_input {
            super::score_wire::TextOrTokens::Text(text) => tokenizer.encode(&text)?,
            super::score_wire::TextOrTokens::Tokens(tokens) => tokens,
        };
        let continuation = match continuation_input {
            None => Vec::new(),
            Some(super::score_wire::TextOrTokens::Text(text)) => tokenizer.encode(&text)?,
            Some(super::score_wire::TextOrTokens::Tokens(tokens)) => tokens,
        };
        Ok::<_, EngError>((prompt, continuation))
    })
    .await?;
    if prompt.is_empty() {
        return Err(bad("prompt must encode to at least one token"));
    }
    let total = prompt
        .len()
        .checked_add(continuation.len())
        .ok_or_else(|| bad("the prompt and continuation length overflows"))?;
    if total >= entry.context_limit as usize {
        return Err(ServerError::Eng(EngError::PromptTooLong {
            prompt_tokens: total as u64,
            limit_tokens: (entry.context_limit as u64).saturating_sub(1),
        }));
    }
    let prompt_tokens = prompt.len();
    let scored_tokens = continuation.len();
    let mut full = prompt.clone();
    full.extend_from_slice(&continuation);
    let decoder = IncrementalDecoder::new(entry.bundle.tokenizer());
    let generation = GenerationState::new(decoder)
        .with_max_tokens(u32::try_from(scored_tokens).unwrap_or(u32::MAX));
    let request = ScoreRequest {
        prompt,
        continuation,
        top_n,
        include_prompt_logprobs,
    };
    let (job, mut handle, received) = Job::new_score(full, generation, request)?;
    let job = job.with_tenant_scope(state.resolve_tenant_scope(tenant));
    if let Err(error) = entry.handle.try_submit(job) {
        return Err(refusal(error));
    }
    let output = await_score(&mut handle, received).await?;
    log_served(state, &entry, prompt_tokens + scored_tokens, "/v1/score");
    Ok(Json(score_reply(&entry.model, output)).into_response())
}

async fn await_score(
    handle: &mut crate::sched::job::JobHandle,
    received: tokio::sync::oneshot::Receiver<Result<ScoreOutput, EngError>>,
) -> Result<ScoreOutput, ServerError> {
    loop {
        match handle.events.recv().await {
            Some(JobEvent::Started | JobEvent::Batch(_)) => {}
            Some(JobEvent::Finished(_)) => break,
            Some(JobEvent::Error(error)) => return Err(error.into()),
            Some(JobEvent::Overloaded {
                message,
                retry_after_secs,
            }) => {
                return Err(ServerError::OverloadedRetry {
                    message,
                    retry_after_secs,
                });
            }
            None => {
                return Err(ServerError::Eng(EngError::Backend {
                    operation: "score",
                    message: "the engine closed the scoring job without a result".into(),
                }));
            }
        }
    }
    received
        .await
        .map_err(|_| {
            ServerError::Eng(EngError::Backend {
                operation: "score",
                message: "the engine finished the scoring job without a score".into(),
            })
        })?
        .map_err(ServerError::from)
}

#[cfg(test)]
mod tests {
    use crate::sched::worker::{Engine, EngineState};
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;
    use axum::Router;
    use axum::http::StatusCode;
    use serde_json::{Value, json};
    use std::sync::Arc;

    fn app(engine: &Engine) -> Router {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", engine, 4_096);
        router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])))
    }

    async fn post(app: &Router, body: &Value) -> (StatusCode, Value) {
        let (status, _headers, body) =
            testkit::send(app, testkit::post_json("/v1/score", body)).await;
        let body: Value = serde_json::from_slice(&body).unwrap();
        (status, body)
    }

    #[tokio::test]
    async fn scoring_the_fake_engine_is_an_explicit_capability_refusal() {
        let engine = testkit::engine(Vec::new());
        let app = app(&engine);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "prompt": "hello",
                "continuation": "world"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("does not support token scoring"),
            "{body}"
        );
    }

    #[tokio::test]
    async fn sampling_fields_are_refused_instead_of_silently_ignored() {
        let engine = testkit::engine(Vec::new());
        let app = app(&engine);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "prompt": "hello",
                "temperature": 0.5
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("raw model probabilities"),
            "{body}"
        );
    }
}
