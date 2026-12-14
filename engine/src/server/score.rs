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
    if !entry.handle.supports_score() {
        return Err(bad(
            "score: the selected engine does not support token scoring",
        ));
    }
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
    // Prime the byte decoder with the last few prompt tokens: a carry window can begin in the
    // middle of a multi-byte character, and the continuation's first token must be decoded with
    // the bytes that precede it. The primer's text is discarded; only the decoder state is kept.
    let primer: Vec<u32> = prompt.iter().rev().take(8).rev().copied().collect();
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
    let mut output = await_score(&mut handle, received).await?;
    // The executor scores without the tokenizer, so its records carry no byte lengths. Attach
    // the UTF-8 bytes each continuation token emits, in sequence: a token that completes a
    // multi-byte character carries the whole character. `bits` and `bpb` are recomputed from
    // these lengths, so the byte denominator is exact and identical for every tokenizer.
    let scored_ids: Vec<u32> = output
        .continuation
        .iter()
        .map(|record| record.token)
        .collect();
    let byte_lengths = {
        let bundle = Arc::clone(&entry.bundle);
        blocking(move || {
            let mut decoder = IncrementalDecoder::including_special_tokens(bundle.tokenizer());
            for &id in &primer {
                decoder.push(id)?;
            }
            scored_ids
                .iter()
                .map(|&id| decoder.push(id).map(|text| text.len()))
                .collect::<Result<Vec<usize>, EngError>>()
        })
        .await?
    };
    output.attach_token_bytes(byte_lengths)?;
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
    use crate::EngError;
    use crate::family::executor::SerialDecode;
    use crate::family::session::{DecodeSession, TokenStepper};
    use crate::sched::worker::{Engine, EngineState, spawn_engine};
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

    #[derive(Default)]
    struct RouteStep {
        fed: Vec<u32>,
    }

    impl TokenStepper for RouteStep {
        const OPERATION: &'static str = "test_route_score";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.fed.push(token);
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            self.fed.push(token);
            Ok(vec![1.0; 300])
        }

        fn fed(&self) -> usize {
            self.fed.len()
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.fed.clear();
            Ok(())
        }
    }

    fn scoring_app(context_limit: usize) -> Router {
        let engine = spawn_engine(512, move |_| {
            Ok((
                SerialDecode::new(RouteStep::default(), vec![], 300, context_limit),
                DecodeSession::default(),
            ))
        })
        .expect("spawn scoring engine");
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, context_limit as u32);
        router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])))
    }

    #[tokio::test]
    async fn the_engine_advertises_scoring_when_its_executor_implements_it() {
        let app = scoring_app(4_096);
        let (status, _headers, body) =
            testkit::send(&app, testkit::get("/v1/engines", Some(testkit::API_KEY))).await;
        assert_eq!(status, StatusCode::OK);
        let body: Value = serde_json::from_slice(&body).expect("engines JSON");
        assert_eq!(body["engines"][0]["capabilities"]["token_scoring"], true);
    }

    #[tokio::test]
    async fn textual_score_reports_full_vocabulary_probabilities() {
        let app = scoring_app(4_096);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "prompt": "ab",
                "continuation": "c",
                "top_n": 2
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["object"], "score");
        assert_eq!(body["prompt_tokens"], 2);
        assert_eq!(body["continuation_tokens"], 1);
        assert_eq!(body["prompt_logprobs"], json!([null, null]));
        let record = &body["continuation"][0];
        assert_eq!(record["position"], 0);
        assert_eq!(record["token"], 99);
        assert_eq!(record["argmax"], 0);
        assert_eq!(record["runner_up"], 1);
        assert_eq!(record["top_logprobs"].as_array().unwrap().len(), 2);
        let logprob = -(300.0_f64).ln();
        assert!((record["logprob"].as_f64().unwrap() - logprob).abs() < 1e-12);
        assert!((body["nll"].as_f64().unwrap() + logprob).abs() < 1e-12);
        assert!((body["mean_logprob"].as_f64().unwrap() - logprob).abs() < 1e-12);
        assert!((body["perplexity"].as_f64().unwrap() - 300.0).abs() < 1e-9);
        assert_eq!(body["usage"]["prompt_tokens"], 2);
        assert_eq!(body["usage"]["scored_tokens"], 1);
        assert_eq!(body["usage"]["total_tokens"], 3);
    }

    #[tokio::test]
    async fn a_multi_byte_character_split_across_the_boundary_counts_its_bytes_once() {
        // The prompt ends with the first byte of "é" (C3) and the continuation starts with the
        // second (A9). The handler primes the byte decoder with the prompt tail, so the
        // continuation's first token carries the whole two-byte character, not a replacement
        // character and not zero bytes.
        let app = scoring_app(4_096);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "prompt_tokens": [97, 195],
                "continuation_tokens": [169],
                "top_n": 1
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["continuation_tokens"], 1);
        assert_eq!(body["continuation"][0]["bytes"], 2, "{body}");
        assert_eq!(body["continuation_bytes"], 2, "{body}");
    }

    #[tokio::test]
    async fn text_scoring_adds_no_bos_and_leaves_every_prompt_token_unscored() {
        // The fixture tokenizer is byte-level: "ab" is ids 97 and 98, with no BOS. The prompt
        // conditions the continuation and is never scored unless prompt logprobs are requested.
        let app = scoring_app(4_096);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "prompt": "ab",
                "continuation": "c",
                "top_n": 1
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["prompt_tokens"], 2, "{body}");
        assert_eq!(body["prompt_logprobs"], json!([null, null]), "{body}");
        assert_eq!(body["continuation"][0]["token"], 99, "{body}");
        assert_eq!(body["continuation"][0]["bytes"], 1, "{body}");
    }

    #[tokio::test]
    async fn generation_and_scoring_share_the_engine_without_crossing_state() {
        let app = scoring_app(4_096);
        let score_body = json!({
            "model": "model-a",
            "prompt": "ab",
            "continuation": "c"
        });
        let generation_body = json!({
            "model": "model-a",
            "prompt": "ab",
            "max_tokens": 1,
            "temperature": 0
        });
        let (scored, generated) = tokio::join!(
            post(&app, &score_body),
            post_to(&app, "/v1/completions", &generation_body)
        );
        assert_eq!(scored.0, StatusCode::OK, "{}", scored.1);
        assert_eq!(generated.0, StatusCode::OK, "{}", generated.1);
        assert_eq!(scored.1["continuation_tokens"], 1);
        assert_eq!(generated.1["choices"][0]["finish_reason"], "length");
    }

    #[tokio::test]
    async fn an_empty_prompt_is_refused_before_the_job() {
        let app = scoring_app(4_096);
        let (status, body) = post(
            &app,
            &json!({"model": "model-a", "prompt": "", "continuation": "c"}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("at least one token"),
            "{body}"
        );
    }

    #[tokio::test]
    async fn a_context_that_does_not_fit_is_refused_before_the_job() {
        let app = scoring_app(4);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "prompt": "abc",
                "continuation": "de"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("too long"),
            "{body}"
        );
    }

    async fn post(app: &Router, body: &Value) -> (StatusCode, Value) {
        post_to(app, "/v1/score", body).await
    }

    async fn post_to(app: &Router, path: &str, body: &Value) -> (StatusCode, Value) {
        let (status, _headers, body) = testkit::send(app, testkit::post_json(path, body)).await;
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
    async fn special_tokens_in_scored_continuation_retain_their_utf8_byte_lengths() {
        // Raw documents (such as source code referencing chat markers) can contain literal
        // strings that tokenize to special token IDs (`<|im_start|>` = id 257, 12 bytes).
        // `/v1/score` must count their decoded UTF-8 bytes rather than dropping them as 0,
        // keeping `continuation_bytes`, `bpb`, and `fifieval` source-span coverage consistent
        // across tokenizers.
        let app = scoring_app(4_096);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "prompt": "a",
                "continuation": "<|im_start|>b"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["continuation_tokens"], 2, "{body}");
        assert_eq!(body["continuation"][0]["token"], 257, "{body}");
        assert_eq!(body["continuation"][0]["bytes"], 12, "{body}");
        assert_eq!(body["continuation"][1]["token"], 98, "{body}");
        assert_eq!(body["continuation"][1]["bytes"], 1, "{body}");
        assert_eq!(body["continuation_bytes"], 13, "{body}");
    }

    #[tokio::test]
    async fn special_token_in_primer_and_multibyte_boundary_stay_aligned() {
        // A special token in the prompt primer plus a multi-byte UTF-8 character ("é" = C3 A9)
        // split across the boundary followed by `<|im_end|>` (id 256, 10 bytes) must emit
        // `[2, 10, 1]` = 13 continuation bytes without shifting or dropping bytes.
        let app = scoring_app(4_096);
        let (status, body) = post(
            &app,
            &json!({
                "model": "model-a",
                "prompt_tokens": [257, 195],
                "continuation_tokens": [169, 256, 98]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["continuation_tokens"], 3, "{body}");
        assert_eq!(body["continuation"][0]["bytes"], 2, "{body}");
        assert_eq!(body["continuation"][1]["bytes"], 10, "{body}");
        assert_eq!(body["continuation"][2]["bytes"], 1, "{body}");
        assert_eq!(body["continuation_bytes"], 13, "{body}");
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
