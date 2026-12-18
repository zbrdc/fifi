//! Every generation route hands the engine the same settings for the same request fields.
//!
//! Rules: the server contract (`api/openapi.yaml`, `EngineSamplingDefaults`). An omitted
//! sampling field takes the serving engine's loaded default, `temperature` 0 selects greedy
//! decoding, and a set field keeps its value. Each route parses the fields its own way and
//! validates against the contract defaults; the chat path resolves the job's settings against
//! the engine entry, so with several engines behind one router a request takes the defaults
//! of the engine its `model` names. The `*_extension_defaults` twins run the same routes over an
//! entry loaded under `FIFI_SAMPLING_FILE_EXTENSIONS=1`, where `do_sample: false` makes the engine
//! default greedy and the file's `repetition_penalty` is the default of an omitted field. The probe
//! engine records the `SamplingParams` its executor received, so these tests see the settings the
//! sampler would use, not what a route validated.

use super::router::router;
use super::state::AppState;
use super::testkit::{self, API_KEY};
use crate::family::sampler::{
    DEFAULT_TEMPERATURE, DEFAULT_TOP_P, SamplingDefaults, SamplingParams,
};
use crate::sched::worker::EngineState;
use axum::http::StatusCode;
use serde_json::{Value, json};
use std::sync::Arc;

/// File defaults away from the contract defaults on every field, so a route that fell back to
/// the contract, or to greedy, would show it.
const FILE_DEFAULTS: &str = r#"{"temperature": 1.3, "top_p": 0.85, "top_k": 17}"#;

/// A second engine's file defaults, away from the first on every field.
const OTHER_FILE_DEFAULTS: &str = r#"{"temperature": 0.4, "top_p": 0.7, "top_k": 5}"#;

/// A file whose temperature makes the engine default greedy.
const GREEDY_FILE_DEFAULTS: &str = r#"{"temperature": 0.0, "top_p": 0.9}"#;

/// A base checkpoint's `generation_config.json` as Hugging Face publishes it. Read under the
/// extensions policy (`FIFI_SAMPLING_FILE_EXTENSIONS=1`) it makes the engine default greedy
/// through `do_sample: false` and its penalty is the default of a request that omits
/// `repetition_penalty`; read under the default policy it is three `null` members.
const HF_BASE_FILE_DEFAULTS: &str = r#"{"do_sample": false, "repetition_penalty": 1.05, "temperature": null, "top_p": null, "top_k": null}"#;

fn merged(mut body: Value, extra: &Value) -> Value {
    for (key, value) in extra.as_object().expect("object") {
        body[key] = value.clone();
    }
    body
}

fn chat_body(extra: &Value) -> Value {
    merged(
        json!({"model": "model-a", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
        extra,
    )
}

fn completions_body(extra: &Value) -> Value {
    merged(
        json!({"model": "model-a", "prompt": "hi", "max_tokens": 1}),
        extra,
    )
}

fn responses_body(extra: &Value) -> Value {
    merged(
        json!({"model": "model-a", "input": "hi", "max_output_tokens": 1}),
        extra,
    )
}

fn messages_body(extra: &Value) -> Value {
    merged(
        json!({"model": "model-a", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}),
        extra,
    )
}

/// A route body with the request's extra fields merged in.
type RouteBody = fn(&Value) -> Value;

/// Each generation route with the body that reaches one decode on the probe engine.
const ROUTES: [(&str, RouteBody); 4] = [
    ("/v1/chat/completions", chat_body),
    ("/v1/completions", completions_body),
    ("/v1/responses", responses_body),
    ("/v1/messages", messages_body),
];

async fn send(app: &axum::Router, uri: &str, body: &Value) {
    let (status, _headers, bytes) = testkit::send(app, testkit::post_json(uri, body)).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{uri}: {}",
        String::from_utf8_lossy(&bytes)
    );
}

/// Sends `body` to `uri` on a fresh probe engine whose entry carries `defaults`, and returns
/// the settings the executor saw at its one decode.
async fn observed(uri: &str, body: &Value, defaults: SamplingDefaults) -> SamplingParams {
    let probes = testkit::probe_engine_with_sampling();
    testkit::wait_for_state(&probes.engine.handle(), EngineState::Ready);
    let entry = testkit::entry_with_defaults("e1", "model-a", &probes.engine, 4_096, defaults);
    let app = router(Arc::new(AppState::new(API_KEY, vec![entry])));
    send(&app, uri, body).await;
    probes
        .sampling
        .lock()
        .expect("sampling lock")
        .expect("the probe records its first decode")
}

fn params(temperature: f64, top_p: f64, top_k: u32) -> SamplingParams {
    SamplingParams::new(temperature, top_p, top_k).expect("in bounds")
}

/// What the request sets, and the settings every route must hand the executor.
fn cases() -> Vec<(&'static str, Value, SamplingParams)> {
    vec![
        ("omitted fields", json!({}), params(1.3, 0.85, 17)),
        (
            "temperature 0",
            json!({"temperature": 0}),
            params(0.0, 0.85, 17),
        ),
        (
            "every field set",
            json!({"temperature": 0.9, "top_p": 0.5, "top_k": 3}),
            params(0.9, 0.5, 3),
        ),
    ]
}

async fn assert_route(uri: &'static str, body: RouteBody) {
    let defaults = testkit::file_defaults(FILE_DEFAULTS);
    for (label, extra, expected) in cases() {
        let seen = observed(uri, &body(&extra), defaults).await;
        assert_eq!(seen, expected, "{uri}, {label}");
    }
    // The last link of the rule: with no file defaults of its own, an entry falls back to the
    // contract values.
    let seen = observed(uri, &body(&json!({})), SamplingDefaults::CONTRACT).await;
    assert_eq!(
        seen,
        params(DEFAULT_TEMPERATURE, DEFAULT_TOP_P, 0),
        "{uri}, contract defaults"
    );
    let greedy = testkit::file_defaults(GREEDY_FILE_DEFAULTS);
    let seen = observed(uri, &body(&json!({})), greedy).await;
    assert_eq!(seen, params(0.0, 0.9, 0), "{uri}, greedy file default");
    assert!(seen.is_greedy(), "{uri}, greedy file default: {seen:?}");
    let seen = observed(uri, &body(&json!({"temperature": 0.5})), greedy).await;
    assert_eq!(
        seen,
        params(0.5, 0.9, 0),
        "{uri}, a set temperature over a greedy file default"
    );
}

#[tokio::test]
async fn chat_completions_hands_the_engine_the_resolved_settings() {
    assert_route("/v1/chat/completions", chat_body).await;
}

#[tokio::test]
async fn completions_hands_the_engine_the_resolved_settings() {
    assert_route("/v1/completions", completions_body).await;
}

#[tokio::test]
async fn responses_hands_the_engine_the_resolved_settings() {
    assert_route("/v1/responses", responses_body).await;
}

#[tokio::test]
async fn messages_hands_the_engine_the_resolved_settings() {
    assert_route("/v1/messages", messages_body).await;
}

/// The settings of an entry loaded from `HF_BASE_FILE_DEFAULTS` under the extensions policy:
/// greedy, the contract `top_p` and `top_k`, and `penalty`.
fn extended(temperature: f64, penalty: f64) -> SamplingParams {
    params(temperature, 1.0, 0)
        .with_repetition_penalty(penalty)
        .expect("in bounds")
}

/// The extensions policy through one route. The Messages body carries no `repetition_penalty`,
/// so there only the omitted case reaches the sampler.
async fn assert_route_extensions(uri: &'static str, body: RouteBody) {
    let defaults = testkit::file_defaults_with(HF_BASE_FILE_DEFAULTS, Some("1"));
    let seen = observed(uri, &body(&json!({})), defaults).await;
    assert_eq!(seen, extended(0.0, 1.05), "{uri}, omitted fields");
    assert!(seen.is_greedy(), "{uri}, do_sample false: {seen:?}");
    assert!(seen.has_penalties(), "{uri}, the file's penalty: {seen:?}");
    // A set temperature samples over the greedy default and leaves the file's penalty in place.
    let seen = observed(uri, &body(&json!({"temperature": 0.5})), defaults).await;
    assert_eq!(
        seen,
        extended(0.5, 1.05),
        "{uri}, a set temperature over the do_sample false default"
    );
    if uri != "/v1/messages" {
        let seen = observed(uri, &body(&json!({"repetition_penalty": 1.3})), defaults).await;
        assert_eq!(
            seen,
            extended(0.0, 1.3),
            "{uri}, a set repetition_penalty over the file's"
        );
        let seen = observed(uri, &body(&json!({"repetition_penalty": 1.0})), defaults).await;
        assert!(
            !seen.has_penalties(),
            "{uri}, the neutral value is a set value: {seen:?}"
        );
    }
    // The same file under the default policy is three `null` members: the contract defaults.
    let off = testkit::file_defaults(HF_BASE_FILE_DEFAULTS);
    let seen = observed(uri, &body(&json!({})), off).await;
    assert_eq!(
        seen,
        extended(DEFAULT_TEMPERATURE, 1.0),
        "{uri}, the switch off"
    );
}

#[tokio::test]
async fn chat_completions_hands_the_engine_the_extension_defaults() {
    assert_route_extensions("/v1/chat/completions", chat_body).await;
}

#[tokio::test]
async fn completions_hands_the_engine_the_extension_defaults() {
    assert_route_extensions("/v1/completions", completions_body).await;
}

#[tokio::test]
async fn responses_hands_the_engine_the_extension_defaults() {
    assert_route_extensions("/v1/responses", responses_body).await;
}

#[tokio::test]
async fn messages_hands_the_engine_the_extension_defaults() {
    assert_route_extensions("/v1/messages", messages_body).await;
}

/// Two engines with different file defaults behind one router: on every route, a request takes
/// the defaults of the engine its `model` names.
#[tokio::test]
async fn each_engine_hands_its_own_file_defaults_to_its_jobs() {
    let first = testkit::file_defaults(FILE_DEFAULTS);
    let second = testkit::file_defaults(OTHER_FILE_DEFAULTS);
    for (uri, body) in ROUTES {
        let a = testkit::probe_engine_with_sampling();
        let b = testkit::probe_engine_with_sampling();
        testkit::wait_for_state(&a.engine.handle(), EngineState::Ready);
        testkit::wait_for_state(&b.engine.handle(), EngineState::Ready);
        let entries = vec![
            testkit::entry_with_defaults("e1", "model-a", &a.engine, 4_096, first),
            testkit::entry_with_defaults("e2", "model-b", &b.engine, 4_096, second),
        ];
        let app = router(Arc::new(AppState::new(API_KEY, entries)));
        for (model, probes, expected) in [
            ("model-a", &a, params(1.3, 0.85, 17)),
            ("model-b", &b, params(0.4, 0.7, 5)),
        ] {
            let mut request = body(&json!({}));
            request["model"] = json!(model);
            send(&app, uri, &request).await;
            let seen = probes.sampling.lock().expect("sampling lock");
            assert_eq!(*seen, Some(expected), "{uri}, {model}");
        }
    }
}
