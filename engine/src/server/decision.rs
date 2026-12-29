//! `POST /v1/decision`: structured classification requests for decision engines.
//!
//! This is an explicit `fifi` extension matching the SenseNova-Decision text
//! payload and reply schema. Requests share authentication, `x-engine` and
//! `model` routing, queue admission, cancellation, tenant scoping, and request
//! logging with generation and scoring.

use super::auth::TenantId;
use super::chat::{read_body, refusal};
use super::error::ServerError;
use super::messages::{bad, optional_string};
use super::reqlog::{RequestLog, default_clock};
use super::state::AppState;
use super::tokenize::entry_of;
use super::validate::json_object;
use super::wire::{FinishReason, Usage};
use crate::EngError;
use crate::family::decision::{DecisionOutput, DecisionRequest};
use crate::family::executor::GenerationState;
use crate::sched::job::{Job, JobEvent, JobUsage};
use crate::tokenizer::IncrementalDecoder;
use axum::Extension;
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use serde_json::Value;
use std::sync::Arc;

/// Route handler for `POST /v1/decision`.
pub(crate) async fn decision(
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
    let session = optional_string(&object, "x-session", "")?;
    let entry = entry_of(state, &object)?;
    if !entry.handle.supports_decision() {
        return Err(bad(
            "decision: the selected engine does not support decision requests",
        ));
    }
    let request_id = state.next_completion_id();
    let mut log = RequestLog::new(
        state.request_log(),
        default_clock(),
        &entry.model,
        false,
        0,
        "POST",
        "/v1/decision",
    );
    log.set_id(&request_id);
    if let Some(ref session_id) = session {
        log.set_session(session_id);
    }
    log.set_engine(&entry.id);
    log.set_ring(state.recent_ring());
    log.set_active(state.active_board());
    if state.nvml_telemetry().is_some() {
        log.set_serving_counters(
            state.serving_counters(),
            Some(entry.handle.slo_inspect().config),
        );
    }
    let request = DecisionRequest {
        payload: Value::Object(object),
    };
    if let Err(error) = entry.handle.validate_decision(&request) {
        let n_questions =
            crate::sched::decision_sched::inspect_decision_payload(&request.payload).0;
        log.set_decision_meta(n_questions, 0);
        let err: ServerError = error.into();
        log.fail(&err, 0);
        return Err(err);
    }
    let decoder = IncrementalDecoder::new(entry.bundle.tokenizer());
    let generation = GenerationState::non_sampling(decoder);
    let (mut job, mut handle, received) = Job::new_decision(generation, request);
    let n_questions = job.decision_question_count();
    let queue_depth_at_admit = entry.handle.queued();
    log.set_decision_meta(n_questions, queue_depth_at_admit);
    job.set_request_id(&request_id);
    let job = job.with_tenant_scope(state.resolve_tenant_scope(tenant));
    if let Err(error) = entry.handle.try_submit(job) {
        let err = refusal(error);
        log.fail(&err, 0);
        return Err(err);
    }
    log.admit();
    let (output, finished) = match await_decision(&mut handle, received, &mut log).await {
        Ok(pair) => pair,
        Err(err) => {
            log.fail(&err, 0);
            return Err(err);
        }
    };
    let Some(output) = output else {
        let err = bad("decision: request cancelled");
        log.fail(&err, 0);
        return Err(err);
    };
    log.set_job_state(handle.take_state());
    log.set_prompt_tokens(output.input_tokens);
    let usage = Usage::new(output.input_tokens, 0, 0);
    log.done(
        FinishReason::Stop,
        &usage,
        None,
        None,
        finished.prefill_pieces,
        None,
    );
    Ok(Json(output.body).into_response())
}

async fn await_decision(
    handle: &mut crate::sched::job::JobHandle,
    received: crate::sched::job::DecisionReply,
    log: &mut RequestLog,
) -> Result<(Option<DecisionOutput>, JobUsage), ServerError> {
    let finished = loop {
        match handle.events.recv().await {
            Some(JobEvent::Started) => log.started(),
            Some(JobEvent::Batch(_)) => {}
            Some(JobEvent::Finished(usage)) => break usage,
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
                    operation: "decision",
                    message: "the engine closed the decision job without a result".into(),
                }));
            }
        }
    };
    let output = received
        .await
        .map_err(|_| {
            ServerError::Eng(EngError::Backend {
                operation: "decision",
                message: "the engine finished the decision job without a reply".into(),
            })
        })?
        .map_err(ServerError::from)?;
    Ok((output, finished))
}

#[cfg(test)]
mod tests {
    use crate::EngError;
    use crate::family::decision::{DecisionOutput, DecisionRequest, DecisionRunner};
    use crate::family::executor::{DecisionAdapter, ExecutorOps, GenerationState};
    use crate::sched::worker::{Engine, EngineState, spawn_engine};
    use crate::server::contract::{assert_pointer, assert_schema};
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;
    use crate::tokenizer::DecodeBatch;
    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, StatusCode, header};
    use serde_json::{Value, json};
    use std::sync::{Arc, Mutex, atomic::AtomicBool};

    #[derive(Clone, Default)]
    struct LogCapture(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for LogCapture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn validate_fake_decision(
        reject_vision: bool,
        request: &DecisionRequest,
    ) -> Result<(), EngError> {
        if reject_vision && request.payload.get("images").is_some() {
            return Err(EngError::BadRequest(
                "sensenova-decision: images, videos and assets need the vision path".into(),
            ));
        }
        let Some(questions) = request.payload.get("questions").and_then(Value::as_object) else {
            return Err(EngError::BadRequest(
                "sensenova-decision: questions must be a nonempty object".into(),
            ));
        };
        if questions.is_empty() {
            return Err(EngError::BadRequest(
                "sensenova-decision: questions must be a nonempty object".into(),
            ));
        }
        Ok(())
    }

    struct FakeDecisionExec {
        reject_vision: bool,
    }

    impl ExecutorOps for FakeDecisionExec {
        type Session = ();

        fn enforces_output_constraints(&self) -> bool {
            false
        }

        fn supports_decision(&self) -> bool {
            true
        }

        fn decision_validator(&self) -> Option<crate::family::decision::DecisionValidator> {
            let reject_vision = self.reject_vision;
            Some(Arc::new(move |request| {
                validate_fake_decision(reject_vision, request)
            }))
        }

        fn decision(
            &mut self,
            request: &DecisionRequest,
            cancel: &AtomicBool,
        ) -> Result<Option<DecisionOutput>, EngError> {
            if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                return Ok(None);
            }
            validate_fake_decision(self.reject_vision, request)?;
            Ok(Some(DecisionOutput {
                body: json!({
                    "model": "SenseNova-Decision",
                    "answers": {
                        "q1": {
                            "type": "choice",
                            "choice": "phishing",
                            "probabilities": {"phishing": 0.99, "benign": 0.01},
                            "confidence": 0.98
                        },
                        "q2": {"type": "noul", "noul": 0.95},
                        "q3": {
                            "type": "score",
                            "score": 1.8,
                            "legend": {"0": "low", "1": "mid", "2": "high"},
                            "probabilities": {"0": 0.05, "1": 0.1, "2": 0.85},
                            "confidence": 0.78
                        }
                    },
                    "usage": {"input_tokens": 42, "output_tokens": 0}
                }),
                input_tokens: 42,
            }))
        }

        fn history<'s>(&self, _st: &'s Self::Session) -> &'s [u32] {
            &[]
        }

        fn reset(&mut self, _st: &mut Self::Session) -> Result<(), EngError> {
            Ok(())
        }

        fn prefill(&mut self, _st: &mut Self::Session, _toks: &[u32]) -> Result<(), EngError> {
            Err(EngError::BadRequest(
                "this engine serves SenseNova-Decision requests via POST /v1/decision only".into(),
            ))
        }

        fn decode(
            &mut self,
            _st: &mut Self::Session,
            _generation: &mut GenerationState,
        ) -> Result<DecodeBatch, EngError> {
            Err(EngError::BadRequest(
                "this engine serves SenseNova-Decision requests via POST /v1/decision only".into(),
            ))
        }

        fn boundary(&mut self, _st: &mut Self::Session) {}
    }

    fn decision_engine() -> Engine {
        spawn_engine(1, |_| {
            Ok((
                FakeDecisionExec {
                    reject_vision: true,
                },
                (),
            ))
        })
        .expect("spawn decision engine")
    }

    fn app_with_log(engine: &Engine) -> (Router, LogCapture) {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let capture = LogCapture::default();
        let entry = testkit::entry("dec", "sensenova-decision-4b", engine, 32_768);
        let state = Arc::new(
            AppState::new(testkit::API_KEY, vec![entry]).with_request_log(capture.clone()),
        );
        (router(state), capture)
    }

    #[tokio::test]
    async fn decision_route_serves_and_matches_contract() {
        let engine = decision_engine();
        let (app, capture) = app_with_log(&engine);
        let payload = json!({
            "model": "sensenova-decision-4b",
            "x-engine": "dec",
            "x-session": "sess-1",
            "state": "Verify your account now",
            "questions": {
                "q1": {"type": "choice", "criteria": {"phishing": "Phish", "benign": "Safe"}},
                "q2": {"type": "noul", "instructions": "Is this urgent?"},
                "q3": {"type": "score", "criteria": ["low", "mid", "high"]}
            }
        });
        assert_schema("DecisionRequest", &payload);
        let (status, _, body) =
            testkit::send(&app, testkit::post_json("/v1/decision", &payload)).await;
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_pointer(
            "/paths/~1v1~1decision/post/responses/200/content/application~1json/schema",
            &body,
        );
        assert_eq!(body["answers"]["q1"]["choice"], "phishing");
        assert_eq!(body["usage"]["input_tokens"], 42);

        let raw = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 1, "{raw}");
        let row: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(row["endpoint"], "/v1/decision");
        assert_eq!(row["prompt_tokens"], 42);
        assert_eq!(row["n_questions"], 3);
        assert_eq!(row["queue_depth_at_admit"], 0);
        assert!(row["exec_ms"].is_number(), "{row}");
        assert!(row["decision_tokens_per_second"].is_number(), "{row}");

        let (sys_status, _, sys_body) = testkit::send(
            &app,
            Request::builder()
                .uri("/v1/system")
                .header(
                    header::AUTHORIZATION,
                    format!("Bearer {}", testkit::API_KEY),
                )
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(sys_status, StatusCode::OK);
        let sys: Value = serde_json::from_slice(&sys_body).unwrap();
        assert_schema("SystemInfo", &sys);
        assert_eq!(sys["engines"][0]["context_limit"], 32_768);
        assert_eq!(sys["engines"][0]["capabilities"]["decision"], true);
        let expected_thinking = json!({
            "supported": false,
            "toggleable": false,
            "default": "off",
            "efforts": []
        });
        assert_eq!(
            sys["engines"][0]["capabilities"]["thinking"],
            expected_thinking
        );
        assert_schema(
            "ThinkingCapability",
            &sys["engines"][0]["capabilities"]["thinking"],
        );
        assert!(sys["engines"][0].get("sampling_defaults").is_none());

        let (eng_status, _, eng_body) = testkit::send(
            &app,
            Request::builder()
                .uri("/v1/engines")
                .header(
                    header::AUTHORIZATION,
                    format!("Bearer {}", testkit::API_KEY),
                )
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(eng_status, StatusCode::OK);
        let eng: Value = serde_json::from_slice(&eng_body).unwrap();
        assert_eq!(eng["engines"][0]["capabilities"]["decision"], true);
        assert_eq!(eng["engines"][0]["context_limit"], 32_768);
    }

    #[tokio::test]
    async fn decision_route_requires_auth_and_rejects_bad_requests() {
        let engine = decision_engine();
        let (app, _) = app_with_log(&engine);

        let (status, _, _) = testkit::send(
            &app,
            Request::builder()
                .method("POST")
                .uri("/v1/decision")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"state":"hi","questions":{"q":{"type":"noul"}}}"#,
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        for bad_body in [
            json!({"state": "hi", "questions": {}}),
            json!({"state": "hi", "images": ["a.png"], "questions": {"q": {"type": "noul"}}}),
        ] {
            let (status, _, body) =
                testkit::send(&app, testkit::post_json("/v1/decision", &bad_body)).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{bad_body} -> {}",
                String::from_utf8_lossy(&body)
            );
        }

        // Generation routes refuse decision engines.
        for (path, payload) in [
            (
                "/v1/chat/completions",
                json!({"model": "sensenova-decision-4b", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/completions",
                json!({"model": "sensenova-decision-4b", "prompt": "hi"}),
            ),
            (
                "/v1/score",
                json!({"model": "sensenova-decision-4b", "prompt": "hi", "continuation": "there"}),
            ),
        ] {
            let (status, _, body) = testkit::send(&app, testkit::post_json(path, &payload)).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{path} -> {}",
                String::from_utf8_lossy(&body)
            );
        }
    }

    #[tokio::test]
    async fn decision_route_refuses_generation_engine() {
        let engine = testkit::engine(Vec::new());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("gen", "model-a", &engine, 4_096);
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        let (status, _, body) = testkit::send(
            &app,
            testkit::post_json(
                "/v1/decision",
                &json!({"model": "model-a", "state": "hi", "questions": {"q": {"type": "noul"}}}),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("does not support decision requests"),
            "{body}"
        );
    }

    #[test]
    fn decision_executor_and_adapter_honor_contract() {
        struct StubRunner {
            with_validator: bool,
        }
        impl DecisionRunner for StubRunner {
            fn decision_validator(&self) -> Option<crate::family::decision::DecisionValidator> {
                self.with_validator.then(|| {
                    Arc::new(|req: &DecisionRequest| {
                        if req.payload.get("questions").is_some() {
                            Ok(())
                        } else {
                            Err(EngError::BadRequest("missing questions".into()))
                        }
                    }) as crate::family::decision::DecisionValidator
                })
            }

            fn run_decision(
                &mut self,
                _request: &DecisionRequest,
                cancel: &AtomicBool,
            ) -> Result<Option<DecisionOutput>, EngError> {
                if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                    return Ok(None);
                }
                Ok(Some(DecisionOutput {
                    body: json!({"model": "m", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}}),
                    input_tokens: 1,
                }))
            }
        }
        let mut adapter = DecisionAdapter(StubRunner {
            with_validator: false,
        });
        assert!(adapter.supports_decision());
        assert!(adapter.decision_validator().is_none());
        let validated_adapter = DecisionAdapter(StubRunner {
            with_validator: true,
        });
        let validator = validated_adapter
            .decision_validator()
            .expect("DecisionAdapter forwards Some(validator)");
        assert!(
            validator(&DecisionRequest {
                payload: json!({"state": "hi"})
            })
            .is_err()
        );
        assert!(
            validator(&DecisionRequest {
                payload: json!({"state": "hi", "questions": {"q": {"type": "noul"}}})
            })
            .is_ok()
        );
        assert!(!adapter.supports_score());
        assert!(!adapter.enforces_output_constraints());
        assert!(adapter.resource_ledger_arc().is_none());
        assert!(adapter.check_prompt(1).is_err());
        assert!(adapter.prefill(&mut (), &[1]).is_err());
        let req = DecisionRequest {
            payload: json!({"state": "hi", "questions": {"q": {"type": "noul"}}}),
        };
        assert!(matches!(
            adapter.decision(&req, &AtomicBool::new(true)),
            Ok(None)
        ));
        assert!(matches!(
            adapter.decision(&req, &AtomicBool::new(false)),
            Ok(Some(_))
        ));
    }

    struct GateDecisionExec {
        started: std::sync::mpsc::SyncSender<()>,
        release: std::sync::mpsc::Receiver<()>,
        order: Arc<Mutex<Vec<String>>>,
        first_seen: AtomicBool,
    }

    impl ExecutorOps for GateDecisionExec {
        type Session = ();
        fn enforces_output_constraints(&self) -> bool {
            false
        }
        fn supports_decision(&self) -> bool {
            true
        }
        fn decision(
            &mut self,
            request: &DecisionRequest,
            _cancel: &AtomicBool,
        ) -> Result<Option<DecisionOutput>, EngError> {
            let tag = request
                .payload
                .get("state")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let short_tag = if tag == "blk" {
                "blocker"
            } else if tag.len() > 20 {
                "heavy"
            } else {
                "light"
            };
            self.order.lock().unwrap().push(short_tag.to_string());
            if !self
                .first_seen
                .swap(true, std::sync::atomic::Ordering::SeqCst)
            {
                let _ = self.started.send(());
                self.release
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .expect("release gate within 5s");
            }
            Ok(Some(DecisionOutput {
                body: json!({"model": "SenseNova-Decision", "answers": {}, "usage": {"input_tokens": 10, "output_tokens": 0}}),
                input_tokens: 10,
            }))
        }
        fn history<'s>(&self, _st: &'s Self::Session) -> &'s [u32] {
            &[]
        }
        fn reset(&mut self, _st: &mut Self::Session) -> Result<(), EngError> {
            Ok(())
        }
        fn prefill(&mut self, _st: &mut Self::Session, _toks: &[u32]) -> Result<(), EngError> {
            Err(EngError::BadRequest("decision only".into()))
        }
        fn decode(
            &mut self,
            _st: &mut Self::Session,
            _generation: &mut GenerationState,
        ) -> Result<DecodeBatch, EngError> {
            Err(EngError::BadRequest("decision only".into()))
        }
        fn boundary(&mut self, _st: &mut Self::Session) {}
    }

    fn submit_decision_direct(
        entry: &crate::server::state::EngineEntry,
        payload: Value,
    ) -> (
        crate::sched::job::JobHandle,
        tokio::sync::oneshot::Receiver<Result<Option<DecisionOutput>, EngError>>,
    ) {
        let decoder = crate::tokenizer::IncrementalDecoder::new(entry.bundle.tokenizer());
        let generation = GenerationState::non_sampling(decoder);
        let (job, handle, received) =
            crate::sched::job::Job::new_decision(generation, DecisionRequest { payload });
        entry.handle.try_submit(job).expect("submit decision job");
        (handle, received)
    }

    #[tokio::test]
    async fn decision_burst_scheduler_reorders_shorter_job_and_promotes_aged_job() {
        use crate::sched::decision_sched::DecisionBurstPolicy;
        use std::sync::mpsc;
        use std::time::Duration;

        // Part 1: shorter job jumps ahead of queued heavier job while aging cap is not exceeded.
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let order = Arc::new(Mutex::new(Vec::new()));
        let o2 = Arc::clone(&order);
        let engine = spawn_engine(1, move |_| {
            Ok((
                GateDecisionExec {
                    started: started_tx,
                    release: release_rx,
                    order: o2,
                    first_seen: AtomicBool::new(false),
                },
                (),
            ))
        })
        .expect("spawn gate engine");
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        engine
            .handle()
            .set_decision_burst_policy(DecisionBurstPolicy {
                enabled: true,
                max_wait: Duration::from_secs(60),
            });
        let entry = testkit::entry("dec", "sensenova-decision-4b", &engine, 32_768);

        let (_blocker_h, blocker_rx) = submit_decision_direct(
            &entry,
            json!({"model": "sensenova-decision-4b", "state": "blk", "questions": {"q": {"type": "noul"}}}),
        );
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("blocker enters executor");

        let (_heavy_h, heavy_rx) = submit_decision_direct(
            &entry,
            json!({
                "model": "sensenova-decision-4b",
                "state": "h".repeat(400),
                "questions": {"q1": {"type": "noul"}, "q2": {"type": "noul"}, "q3": {"type": "noul"}}
            }),
        );
        let (_light_h, light_rx) = submit_decision_direct(
            &entry,
            json!({
                "model": "sensenova-decision-4b",
                "state": "ok",
                "questions": {"q1": {"type": "noul"}}
            }),
        );
        release_tx.send(()).expect("release blocker");
        assert!(matches!(blocker_rx.await, Ok(Ok(Some(_)))));
        assert!(matches!(heavy_rx.await, Ok(Ok(Some(_)))));
        assert!(matches!(light_rx.await, Ok(Ok(Some(_)))));
        assert_eq!(
            *order.lock().unwrap(),
            vec![
                "blocker".to_string(),
                "light".to_string(),
                "heavy".to_string()
            ]
        );
        let snap = engine
            .handle()
            .metrics_snapshot()
            .decision
            .expect("decision snapshot");
        assert!(snap.burst_sched_enabled);
        assert_eq!(snap.requests_total, 3);
        assert_eq!(snap.succeeded_total, 3);
        assert_eq!(snap.burst_reorders_total, 1);
        assert_eq!(snap.burst_starvation_promotions_total, 0);
        assert!(snap.queue_depth_max >= 2);

        // Part 2: once the queued heavier job ages past max_wait, starvation cap overrides SJF.
        let (started_tx2, started_rx2) = mpsc::sync_channel(1);
        let (release_tx2, release_rx2) = mpsc::sync_channel(1);
        let order2 = Arc::new(Mutex::new(Vec::new()));
        let o2_b = Arc::clone(&order2);
        let engine2 = spawn_engine(1, move |_| {
            Ok((
                GateDecisionExec {
                    started: started_tx2,
                    release: release_rx2,
                    order: o2_b,
                    first_seen: AtomicBool::new(false),
                },
                (),
            ))
        })
        .expect("spawn gate engine 2");
        testkit::wait_for_state(&engine2.handle(), EngineState::Ready);
        engine2
            .handle()
            .set_decision_burst_policy(DecisionBurstPolicy {
                enabled: true,
                max_wait: Duration::from_millis(20),
            });
        let entry2 = testkit::entry("dec2", "sensenova-decision-4b", &engine2, 32_768);

        let (_blocker_h2, blocker_rx2) = submit_decision_direct(
            &entry2,
            json!({"model": "sensenova-decision-4b", "state": "blk", "questions": {"q": {"type": "noul"}}}),
        );
        started_rx2
            .recv_timeout(Duration::from_secs(5))
            .expect("blocker 2 enters executor");
        let (_heavy_h2, heavy_rx2) = submit_decision_direct(
            &entry2,
            json!({
                "model": "sensenova-decision-4b",
                "state": "h".repeat(400),
                "questions": {"q1": {"type": "noul"}, "q2": {"type": "noul"}, "q3": {"type": "noul"}}
            }),
        );
        tokio::time::sleep(Duration::from_millis(35)).await;
        let (_light_h2, light_rx2) = submit_decision_direct(
            &entry2,
            json!({
                "model": "sensenova-decision-4b",
                "state": "ok",
                "questions": {"q1": {"type": "noul"}}
            }),
        );
        release_tx2.send(()).expect("release blocker 2");
        assert!(matches!(blocker_rx2.await, Ok(Ok(Some(_)))));
        assert!(matches!(heavy_rx2.await, Ok(Ok(Some(_)))));
        assert!(matches!(light_rx2.await, Ok(Ok(Some(_)))));
        assert_eq!(
            *order2.lock().unwrap(),
            vec![
                "blocker".to_string(),
                "heavy".to_string(),
                "light".to_string()
            ]
        );
        let snap2 = engine2
            .handle()
            .metrics_snapshot()
            .decision
            .expect("decision snapshot 2");
        assert_eq!(snap2.requests_total, 3);
        assert_eq!(snap2.succeeded_total, 3);
        assert_eq!(snap2.burst_reorders_total, 0);
        assert_eq!(snap2.burst_starvation_promotions_total, 1);
    }

    #[tokio::test]
    async fn invalid_decision_payload_rejected_before_queue_admission() {
        use std::sync::mpsc;
        use std::time::Duration;

        struct ValidatedGateExec {
            started: mpsc::SyncSender<()>,
            release: mpsc::Receiver<()>,
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }

        impl ExecutorOps for ValidatedGateExec {
            type Session = ();
            fn enforces_output_constraints(&self) -> bool {
                false
            }
            fn supports_decision(&self) -> bool {
                true
            }
            fn decision_validator(&self) -> Option<crate::family::decision::DecisionValidator> {
                Some(Arc::new(|request| {
                    let valid = request
                        .payload
                        .get("questions")
                        .and_then(Value::as_object)
                        .is_some_and(|map| !map.is_empty());
                    if valid {
                        Ok(())
                    } else {
                        Err(EngError::BadRequest(
                            "questions must be a nonempty object".into(),
                        ))
                    }
                }))
            }
            fn decision(
                &mut self,
                _request: &DecisionRequest,
                _cancel: &AtomicBool,
            ) -> Result<Option<DecisionOutput>, EngError> {
                self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let _ = self.started.send(());
                self.release
                    .recv_timeout(Duration::from_secs(5))
                    .expect("release blocker within 5s");
                Ok(Some(DecisionOutput {
                    body: json!({"model": "SenseNova-Decision", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}}),
                    input_tokens: 1,
                }))
            }
            fn history<'s>(&self, _st: &'s Self::Session) -> &'s [u32] {
                &[]
            }
            fn reset(&mut self, _st: &mut Self::Session) -> Result<(), EngError> {
                Ok(())
            }
            fn prefill(&mut self, _st: &mut Self::Session, _toks: &[u32]) -> Result<(), EngError> {
                Err(EngError::BadRequest("decision only".into()))
            }
            fn decode(
                &mut self,
                _st: &mut Self::Session,
                _generation: &mut GenerationState,
            ) -> Result<DecodeBatch, EngError> {
                Err(EngError::BadRequest("decision only".into()))
            }
            fn boundary(&mut self, _st: &mut Self::Session) {}
        }

        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls_ref = Arc::clone(&calls);
        let engine = spawn_engine(1, move |_| {
            Ok((
                ValidatedGateExec {
                    started: started_tx,
                    release: release_rx,
                    calls: calls_ref,
                },
                (),
            ))
        })
        .expect("spawn validated gate engine");
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let (app, capture) = app_with_log(&engine);
        let entry = testkit::entry("dec", "sensenova-decision-4b", &engine, 32_768);

        let (_blocker_h, blocker_rx) = submit_decision_direct(
            &entry,
            json!({"model": "sensenova-decision-4b", "state": "blk", "questions": {"q": {"type": "noul"}}}),
        );
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("blocker enters executor");

        let invalid = json!({"model": "sensenova-decision-4b", "state": "x", "questions": {}});
        let (status, _, body) = tokio::time::timeout(
            Duration::from_secs(2),
            testkit::send(&app, testkit::post_json("/v1/decision", &invalid)),
        )
        .await
        .expect("invalid payload must not wait behind blocked worker");
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let err_body: Value = serde_json::from_slice(&body).expect("error JSON body");
        assert_eq!(err_body["error"]["code"], "bad_request");
        assert!(
            err_body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("questions must be a nonempty object"),
            "{err_body}"
        );
        let raw_log = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        let entry_log: Value = serde_json::from_str(
            raw_log
                .lines()
                .last()
                .expect("reqlog line for rejected request"),
        )
        .expect("reqlog JSON");
        assert_eq!(entry_log["status"], 400);
        assert_eq!(entry_log["error_code"], "bad_request");
        assert_eq!(entry_log["n_questions"], 0);
        assert_eq!(entry_log["queue_depth_at_admit"], 0);
        assert!(entry_log["exec_ms"].is_null(), "{entry_log}");
        assert_eq!(engine.handle().queued(), 0);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        release_tx.send(()).expect("release blocker");
        assert!(matches!(blocker_rx.await, Ok(Ok(Some(_)))));
        let snap = engine
            .handle()
            .metrics_snapshot()
            .decision
            .expect("decision snapshot");
        assert_eq!(snap.requests_total, 1);
        assert_eq!(snap.failed_total, 0);
    }
}
