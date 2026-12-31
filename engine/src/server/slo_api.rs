//! Authenticated runtime SLO control API (`GET /v1/slo`, `GET|PUT|PATCH /v1/engines/{id}/slo`).
//!
//! Security & operational contract:
//! - The router mounts the API behind its bearer/loopback-session authentication layer, outside
//!   `proxy_to_worker`. Thus no crafted JSON body can bypass operator RBAC, exceed the 8 KiB body
//!   cap, or hijack routing to a supervised worker. Operator RBAC holds while the key requirement
//!   is on.
//! - The API admits only requests with the primary operator API key (`TenantId::DEFAULT_NAME`).
//!   Non-default tenant keys receive `403 Forbidden`, so no tenant can alter global scheduler
//!   admission policies or read cross-tenant SLO state. With the requirement off every caller is
//!   the default tenant.
//! - All mutations validate the resulting [`SloConfig`] strictly before applying via
//!   [`EngineHandle::configure_slo`] / [`EngineHandle::update_slo`]. The update is immediate for an
//!   idle engine. For an engine with active jobs, the result is a generation-safe live snapshot
//!   reconciliation on the worker's next tick, with a non-blocking wake signal.
//! - Every response (including `400`/`401`/`403`/`404`) carries `Cache-Control: no-store` via
//!   [`ensure_no_store`] and never echoes credentials or host filesystem paths.

use std::sync::Arc;

use axum::Json;
use axum::body::{Body, to_bytes};
use axum::extract::{Extension, Path, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};

use super::auth::TenantId;
use super::engines::valid_engine_id;
use super::error::ServerError;
use super::state::{AppState, EngineEntry};
use crate::EngError;
use crate::sched::slo::{SloConfig, SloInspect, SloMode};

/// Hard cap on JSON payload size for runtime SLO control updates (8 KiB).
const MAX_SLO_BODY_BYTES: usize = 8 * 1024;

/// Full replacement payload for `PUT /v1/engines/{id}/slo`.
///
/// Uses `adaptive_chunk: Option<bool>` so an explicit `false` is never silently
/// overridden by `itl_target_ms` (which `SloConfig::validate()` rejects cleanly),
/// while omitting `adaptive_chunk` alongside `itl_target_ms` still opts in.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PutSloRequest {
    #[serde(default, deserialize_with = "deserialize_non_null")]
    mode: Option<String>,
    ttft_ms: Option<f64>,
    tpot_ms: Option<f64>,
    prefill_chunk: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_non_null")]
    adaptive_chunk: Option<bool>,
    itl_target_ms: Option<f64>,
}

impl PutSloRequest {
    fn try_to_slo_config(&self) -> Result<SloConfig, String> {
        let adaptive_chunk = self.adaptive_chunk.unwrap_or(self.itl_target_ms.is_some());
        let mode = match &self.mode {
            Some(raw) => SloMode::parse(raw)?,
            None => {
                if self.ttft_ms.is_some() || self.tpot_ms.is_some() {
                    SloMode::Enforce
                } else if adaptive_chunk {
                    SloMode::Observe
                } else {
                    SloMode::Off
                }
            }
        };
        let cfg = SloConfig {
            mode,
            ttft_slo_ms: self.ttft_ms,
            tpot_slo_ms: self.tpot_ms,
            prefill_chunk_cap: self.prefill_chunk,
            adaptive_chunk,
            itl_target_ms: self.itl_target_ms,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Partial update payload for `PATCH /v1/engines/{id}/slo`.
///
/// - Nullable threshold fields (`ttft_ms`, `tpot_ms`, `prefill_chunk`, `itl_target_ms`)
///   distinguish omitted (`None`), explicit `null` (`Some(None)`, clears field), and
///   explicit value (`Some(Some(v))`).
/// - Non-nullable fields (`mode`, `adaptive_chunk`) reject explicit `null` with `400`.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PatchSloRequest {
    #[serde(default, deserialize_with = "deserialize_non_null")]
    mode: Option<String>,
    #[serde(default, deserialize_with = "deserialize_nullable_opt")]
    ttft_ms: Option<Option<f64>>,
    #[serde(default, deserialize_with = "deserialize_nullable_opt")]
    tpot_ms: Option<Option<f64>>,
    #[serde(default, deserialize_with = "deserialize_nullable_opt")]
    prefill_chunk: Option<Option<usize>>,
    #[serde(default, deserialize_with = "deserialize_non_null")]
    adaptive_chunk: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_nullable_opt")]
    itl_target_ms: Option<Option<f64>>,
}

impl PatchSloRequest {
    fn is_empty(&self) -> bool {
        self.mode.is_none()
            && self.ttft_ms.is_none()
            && self.tpot_ms.is_none()
            && self.prefill_chunk.is_none()
            && self.adaptive_chunk.is_none()
            && self.itl_target_ms.is_none()
    }
}

fn deserialize_nullable_opt<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Some(Option::<T>::deserialize(deserializer)?))
}

fn deserialize_non_null<'de, T, D>(deserializer: D) -> Result<Option<T>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Middleware attached to the SLO router guaranteeing `Cache-Control: no-store`
/// on every response (200, 400, 401, 403, 404).
pub(crate) async fn ensure_no_store(request: Request, next: Next) -> Response {
    let mut response = next.run(request).await;
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn require_operator(tenant: Option<&TenantId>) -> Option<Response> {
    if tenant.is_some_and(|t| t.as_str() == TenantId::DEFAULT_NAME) {
        None
    } else {
        Some(
            (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "error": {
                        "message": "operator primary API key required for runtime SLO control",
                        "code": "forbidden"
                    }
                })),
            )
                .into_response(),
        )
    }
}

fn find_local_engine(state: &AppState, id: &str) -> Result<Arc<EngineEntry>, ServerError> {
    if !valid_engine_id(id) {
        return Err(EngError::BadRequest(
            "engine id must be 1 to 64 characters of letters, digits, '.', '_' or '-'".into(),
        )
        .into());
    }
    if let Some(entry) = state.entries().into_iter().find(|entry| entry.id == id) {
        return Ok(entry);
    }
    if state.workers().contains(id) {
        return Err(EngError::BadRequest(format!(
            "engine '{id}' runs as a supervised worker; runtime SLO inspection and updates are only supported on in-process engines"
        ))
        .into());
    }
    Err(ServerError::NotFound(format!("unknown engine '{id}'")))
}

fn config_json(cfg: &SloConfig) -> Value {
    json!({
        "mode": cfg.mode.as_str(),
        "ttft_ms": cfg.ttft_slo_ms,
        "tpot_ms": cfg.tpot_slo_ms,
        "prefill_chunk": cfg.prefill_chunk_cap,
        "adaptive_chunk": cfg.adaptive_chunk,
        "itl_target_ms": cfg.itl_target_ms,
    })
}

fn inspect_json(
    entry: &EngineEntry,
    inspect: SloInspect,
    applied_immediately: Option<bool>,
) -> Value {
    let s = inspect.snapshot;
    let mut obj = json!({
        "engine": entry.id,
        "model": entry.model,
        "config": config_json(&inspect.config),
        "pending_config": inspect.pending_config.as_ref().map(config_json),
        "status": {
            "mode": inspect.config.mode.as_str(),
            "enforcing_active": s.enforcing_active != 0,
            "auto_transitions": s.auto_transitions,
            "config_generation": s.config_generation,
            "rejected_ingress": s.rejected_ingress,
            "rejected_deadline": s.rejected_deadline,
            "shadow_would_reject": s.shadow_would_reject,
            "pending_prefill_tokens": s.pending_prefill_tokens,
            "in_flight_jobs": s.in_flight_jobs,
            "active_decode_sessions": s.active_decode_sessions,
            "predicted_queue_wait_ms": s.predicted_queue_wait_ms,
            "est_prefill_tok_per_s": s.est_prefill_tok_per_s,
            "est_decode_step_ms": (s.est_decode_step_ms_x10 as f64) / 10.0,
            "adaptive_chunk_tokens": s.adaptive_chunk_tokens,
            "adaptive_chunk_transitions": s.adaptive_chunk_transitions,
        }
    });
    if let Some(immediate) = applied_immediately
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("applied_immediately".to_string(), json!(immediate));
    }
    obj
}

async fn read_and_parse_body<T: for<'de> Deserialize<'de>>(body: Body) -> Result<T, ServerError> {
    let bytes = to_bytes(body, MAX_SLO_BODY_BYTES).await.map_err(|_| {
        ServerError::from(EngError::BadRequest(format!(
            "SLO request body exceeds {MAX_SLO_BODY_BYTES} byte limit"
        )))
    })?;
    serde_json::from_slice(&bytes)
        .map_err(|err| EngError::BadRequest(format!("invalid SLO JSON payload: {err}")).into())
}

fn audit_update(state: &AppState, engine_id: &str, cfg: &SloConfig, immediate: bool) {
    let timing = if immediate { "immediate" } else { "staged" };
    let ttft = cfg
        .ttft_slo_ms
        .map_or_else(|| "none".to_string(), |v| format!("{v:.1}"));
    let tpot = cfg
        .tpot_slo_ms
        .map_or_else(|| "none".to_string(), |v| format!("{v:.1}"));
    let chunk = cfg
        .prefill_chunk_cap
        .map_or_else(|| "none".to_string(), |v| v.to_string());
    let itl = cfg
        .itl_target_ms
        .map_or_else(|| "none".to_string(), |v| format!("{v:.1}"));
    state.record_event(&format!(
        "slo config updated for engine '{engine_id}': mode={} ttft_ms={ttft} tpot_ms={tpot} prefill_chunk={chunk} adaptive_chunk={} itl_target_ms={itl} ({timing})",
        cfg.mode.as_str(),
        cfg.adaptive_chunk,
    ));
}

/// `GET /v1/slo` — inspect SLO configuration and live telemetry across all local engines.
pub(crate) async fn list(
    State(state): State<Arc<AppState>>,
    tenant: Option<Extension<TenantId>>,
) -> Response {
    if let Some(resp) = require_operator(tenant.as_deref()) {
        return resp;
    }
    let engines: Vec<Value> = state
        .entries()
        .into_iter()
        .map(|entry| {
            let inspect = entry.handle.slo_inspect();
            inspect_json(&entry, inspect, None)
        })
        .collect();
    let mut body = json!({ "engines": engines });
    if let Some(nvml) = state.nvml_telemetry()
        && let Some(map) = body.as_object_mut()
    {
        map.insert("gpu_telemetry".to_string(), json!(nvml.snapshot()));
    }
    (StatusCode::OK, Json(body)).into_response()
}

/// `GET /v1/engines/{id}/slo` — inspect one engine's active/pending SLO config and live status.
pub(crate) async fn get_engine(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    tenant: Option<Extension<TenantId>>,
) -> Response {
    if let Some(resp) = require_operator(tenant.as_deref()) {
        return resp;
    }
    let entry = match find_local_engine(&state, &id) {
        Ok(entry) => entry,
        Err(err) => return err.into_response(),
    };
    let inspect = entry.handle.slo_inspect();
    (StatusCode::OK, Json(inspect_json(&entry, inspect, None))).into_response()
}

/// `PUT /v1/engines/{id}/slo` — atomically replace one engine's SLO configuration.
pub(crate) async fn put_engine(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    tenant: Option<Extension<TenantId>>,
    body: Body,
) -> Response {
    if let Some(resp) = require_operator(tenant.as_deref()) {
        return resp;
    }
    let entry = match find_local_engine(&state, &id) {
        Ok(entry) => entry,
        Err(err) => return err.into_response(),
    };
    let payload: PutSloRequest = match read_and_parse_body(body).await {
        Ok(payload) => payload,
        Err(err) => return err.into_response(),
    };
    let cfg = match payload.try_to_slo_config() {
        Ok(cfg) => cfg,
        Err(reason) => return ServerError::from(EngError::BadRequest(reason)).into_response(),
    };
    let (immediate, inspect) = entry.handle.configure_slo(cfg);
    audit_update(&state, &entry.id, &cfg, immediate);
    (
        StatusCode::OK,
        Json(inspect_json(&entry, inspect, Some(immediate))),
    )
        .into_response()
}

/// `PATCH /v1/engines/{id}/slo` — partially update one engine's SLO configuration.
pub(crate) async fn patch_engine(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    tenant: Option<Extension<TenantId>>,
    body: Body,
) -> Response {
    if let Some(resp) = require_operator(tenant.as_deref()) {
        return resp;
    }
    let entry = match find_local_engine(&state, &id) {
        Ok(entry) => entry,
        Err(err) => return err.into_response(),
    };
    let patch: PatchSloRequest = match read_and_parse_body(body).await {
        Ok(patch) => patch,
        Err(err) => return err.into_response(),
    };
    if patch.is_empty() {
        return ServerError::from(EngError::BadRequest(
            "at least one SLO field must be provided".into(),
        ))
        .into_response();
    }

    let (merged, immediate, inspect) = match entry.handle.update_slo(|mut merged| {
        if let Some(raw_mode) = &patch.mode {
            merged.mode = SloMode::parse(raw_mode)?;
        }
        if let Some(ttft) = patch.ttft_ms {
            merged.ttft_slo_ms = ttft;
        }
        if let Some(tpot) = patch.tpot_ms {
            merged.tpot_slo_ms = tpot;
        }
        if let Some(chunk) = patch.prefill_chunk {
            merged.prefill_chunk_cap = chunk;
        }
        if let Some(itl) = patch.itl_target_ms {
            merged.itl_target_ms = itl;
        }
        if let Some(adaptive) = patch.adaptive_chunk {
            merged.adaptive_chunk = adaptive;
            if !adaptive && patch.itl_target_ms.is_none() {
                merged.itl_target_ms = None;
            }
        } else if merged.mode == SloMode::Off && patch.mode.is_some() {
            // Explicit `PATCH {"mode": "off"}` without `adaptive_chunk: true`
            // cleanly disables adaptive chunking and clears any inactive target
            // so `GET -> PUT` always round-trips; explicit
            // `{"mode": "off", "adaptive_chunk": true}` is still rejected.
            merged.adaptive_chunk = false;
            if patch.itl_target_ms.is_none() {
                merged.itl_target_ms = None;
            }
        }
        Ok(merged)
    }) {
        Ok(res) => res,
        Err(reason) => return ServerError::from(EngError::BadRequest(reason)).into_response(),
    };

    audit_update(&state, &entry.id, &merged, immediate);
    (
        StatusCode::OK,
        Json(inspect_json(&entry, inspect, Some(immediate))),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::Arc;

    use axum::body::Body;
    use axum::extract::ConnectInfo;
    use axum::http::{Method, Request, StatusCode, header};
    use serde_json::{Value, json};

    use crate::sched::worker::EngineState;
    use crate::server::auth::TenantId;
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;

    fn json_req(
        method: Method,
        uri: &str,
        token: Option<&str>,
        body: Option<&Value>,
    ) -> Request<Body> {
        let mut builder = Request::builder().method(method).uri(uri);
        if let Some(token) = token {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        if let Some(payload) = body {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            builder
                .body(Body::from(payload.to_string()))
                .expect("request")
        } else {
            builder.body(Body::empty()).expect("request")
        }
    }

    fn assert_no_store(headers: &axum::http::HeaderMap) {
        assert_eq!(
            headers
                .get(header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("no-store")
        );
    }

    #[tokio::test]
    async fn slo_api_enforces_operator_auth_and_rejects_tenant_keys() {
        let engine = testkit::engine(testkit::script("ok"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(
            AppState::new(testkit::API_KEY, vec![entry])
                .with_tenant_keys(vec![("alpha".to_string(), "sk-tenant-alpha".to_string())]),
        );
        let app = router(state);

        // Unauthenticated -> 401 with Cache-Control: no-store.
        let (status, headers, _) =
            testkit::send(&app, json_req(Method::GET, "/v1/slo", None, None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_no_store(&headers);
        let (status, headers, _) = testkit::send(
            &app,
            json_req(
                Method::PUT,
                "/v1/engines/e1/slo",
                None,
                Some(&json!({"mode": "observe"})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_no_store(&headers);

        // Non-primary tenant key -> 403 Forbidden on read and mutate, even with crafted proxy keys!
        for (method, uri, body) in [
            (Method::GET, "/v1/slo", None),
            (Method::GET, "/v1/engines/e1/slo", None),
            (
                Method::PUT,
                "/v1/engines/e1/slo",
                Some(json!({"mode": "observe"})),
            ),
            (
                Method::PATCH,
                "/v1/engines/e1/slo",
                Some(json!({"mode": "observe", "x-engine": "e1", "model": "model-a"})),
            ),
        ] {
            let (status, headers, raw) = testkit::send(
                &app,
                json_req(method, uri, Some("sk-tenant-alpha"), body.as_ref()),
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "expected 403 for {uri}");
            assert_no_store(&headers);
            let text = String::from_utf8(raw.to_vec()).expect("utf8");
            assert!(!text.contains("sk-tenant-alpha"));
            assert!(!text.contains(testkit::API_KEY));
        }

        // Primary operator key succeeds -> 200 with Cache-Control: no-store.
        let (status, headers, raw) = testkit::send(
            &app,
            json_req(
                Method::GET,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                None,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_no_store(&headers);
        let doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(doc["engine"], "e1");
        assert_eq!(doc["config"]["mode"], "off");
        assert_eq!(doc["status"]["enforcing_active"], false);
    }

    #[tokio::test]
    async fn slo_api_web_session_cookie_enforces_same_origin_csrf_and_tenant_rbac() {
        let engine = testkit::engine(testkit::script("ok"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let dir = tempfile::tempdir().expect("tempdir");
        let state = Arc::new(
            AppState::new(testkit::API_KEY, vec![entry])
                .with_tenant_keys(vec![("alpha".to_string(), "sk-tenant-alpha".to_string())])
                .with_web_dir(dir.path().to_path_buf())
                .with_loopback_listener(true),
        );
        let op_cookie = state
            .web_sessions()
            .create(TenantId::default_tenant(), std::time::Instant::now())
            .expect("operator cookie");
        let tenant_cookie = state
            .web_sessions()
            .create(TenantId::new("alpha"), std::time::Instant::now())
            .expect("tenant cookie");
        let app = router(state);
        let loopback: SocketAddr = "127.0.0.1:45678".parse().expect("addr");

        let make_cookie_req = |method: Method,
                               cookie: &str,
                               origin: Option<&str>,
                               site: Option<&str>,
                               body: Value| {
            let mut b = Request::builder()
                .method(method)
                .uri("/v1/engines/e1/slo")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::COOKIE, format!("fifi_session={cookie}"))
                .header(header::CONTENT_TYPE, "application/json");
            if let Some(o) = origin {
                b = b.header(header::ORIGIN, o);
            }
            if let Some(s) = site {
                b = b.header("sec-fetch-site", s);
            }
            let mut req = b.body(Body::from(body.to_string())).expect("req");
            req.extensions_mut().insert(ConnectInfo(loopback));
            req
        };

        // Missing Origin on PUT/PATCH -> 403 CSRF block.
        let (st, hdrs, _) = testkit::send(
            &app,
            make_cookie_req(
                Method::PUT,
                &op_cookie,
                None,
                None,
                json!({"mode": "observe"}),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_no_store(&hdrs);

        // Cross-origin / cross-site PATCH -> 403 CSRF block.
        let (st, _, _) = testkit::send(
            &app,
            make_cookie_req(
                Method::PATCH,
                &op_cookie,
                Some("http://evil.example"),
                Some("cross-site"),
                json!({"mode": "observe"}),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);

        // Tenant-scoped loopback cookie with valid Origin -> 403 operator-only block.
        let (st, _, _) = testkit::send(
            &app,
            make_cookie_req(
                Method::PATCH,
                &tenant_cookie,
                Some("http://127.0.0.1:8080"),
                Some("same-origin"),
                json!({"mode": "observe"}),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::FORBIDDEN);

        // Operator loopback cookie with valid matching Origin -> 200 OK.
        let (st, hdrs, raw) = testkit::send(
            &app,
            make_cookie_req(
                Method::PATCH,
                &op_cookie,
                Some("http://127.0.0.1:8080"),
                Some("same-origin"),
                json!({"mode": "observe"}),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_no_store(&hdrs);
        let doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(doc["config"]["mode"], "observe");
    }

    #[tokio::test]
    async fn slo_api_put_patch_validation_round_trip_and_audit_event_lifecycle() {
        let engine = testkit::engine(testkit::script("ok"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let app = router(Arc::clone(&state));

        // Unknown engine -> 404 with Cache-Control: no-store.
        let (status, headers, _) = testkit::send(
            &app,
            json_req(
                Method::GET,
                "/v1/engines/missing/slo",
                Some(testkit::API_KEY),
                None,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_no_store(&headers);

        // Invalid PUT combinations & unknown fields (including x-engine/model) -> 400 + no-store.
        for bad in [
            json!({"mode": "auto"}),
            json!({"mode": "enforce"}),
            json!({"mode": null}),
            json!({"mode": "observe", "adaptive_chunk": null}),
            json!({"mode": "off", "adaptive_chunk": true}),
            json!({"mode": "observe", "adaptive_chunk": false, "itl_target_ms": 100.0}),
            json!({"mode": "observe", "ttft_ms": -5.0}),
            json!({"mode": "observe", "unknown_field": 1}),
            json!({"mode": "observe", "x-engine": "e1", "model": "model-a"}),
        ] {
            let (status, headers, _) = testkit::send(
                &app,
                json_req(
                    Method::PUT,
                    "/v1/engines/e1/slo",
                    Some(testkit::API_KEY),
                    Some(&bad),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "expected 400 for {bad}");
            assert_no_store(&headers);
        }

        // Invalid PATCH payloads: empty {}, explicit null on non-nullable fields, inert itl_target_ms.
        for bad_patch in [
            json!({}),
            json!({"mode": null}),
            json!({"adaptive_chunk": null}),
            json!({"itl_target_ms": 100.0}),
        ] {
            let (status, headers, _) = testkit::send(
                &app,
                json_req(
                    Method::PATCH,
                    "/v1/engines/e1/slo",
                    Some(testkit::API_KEY),
                    Some(&bad_patch),
                ),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "expected 400 for patch {bad_patch}"
            );
            assert_no_store(&headers);
        }

        // PUT enables Auto + Adaptive with explicit contract immediately while idle.
        let (status, _, raw) = testkit::send(
            &app,
            json_req(
                Method::PUT,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                Some(&json!({
                    "mode": "auto",
                    "ttft_ms": 2000.0,
                    "tpot_ms": 50.0,
                    "adaptive_chunk": true,
                    "itl_target_ms": 120.0
                })),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let put_doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(put_doc["applied_immediately"], true);
        assert_eq!(put_doc["config"]["mode"], "auto");
        assert_eq!(put_doc["config"]["ttft_ms"], 2000.0);
        assert_eq!(put_doc["config"]["tpot_ms"], 50.0);
        assert_eq!(put_doc["config"]["adaptive_chunk"], true);
        assert_eq!(put_doc["config"]["itl_target_ms"], 120.0);
        assert_eq!(put_doc["status"]["config_generation"], 2);
        assert_eq!(put_doc["status"]["enforcing_active"], false);

        // PATCH updates itl_target_ms and clears tpot_ms via explicit null, preserving ttft_ms!
        let (status, _, raw) = testkit::send(
            &app,
            json_req(
                Method::PATCH,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                Some(&json!({
                    "tpot_ms": null,
                    "itl_target_ms": 100.0
                })),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let patch_doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(patch_doc["config"]["mode"], "auto");
        assert_eq!(patch_doc["config"]["ttft_ms"], 2000.0);
        assert!(patch_doc["config"]["tpot_ms"].is_null());
        assert_eq!(patch_doc["config"]["itl_target_ms"], 100.0);
        assert_eq!(patch_doc["status"]["config_generation"], 3);

        // Clearing the last remaining deadline on Auto fails with 400!
        let (status, _, _) = testkit::send(
            &app,
            json_req(
                Method::PATCH,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                Some(&json!({"ttft_ms": null})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // PATCH {"mode": "off", "adaptive_chunk": true} is rejected with 400.
        let (status, _, _) = testkit::send(
            &app,
            json_req(
                Method::PATCH,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                Some(&json!({"mode": "off", "adaptive_chunk": true})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // PATCH {"mode": "off"} cleanly disables mode, adaptive_chunk, and inactive itl_target_ms.
        let (status, _, raw) = testkit::send(
            &app,
            json_req(
                Method::PATCH,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                Some(&json!({"mode": "off"})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let off_doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(off_doc["config"]["mode"], "off");
        assert_eq!(off_doc["config"]["adaptive_chunk"], false);
        assert!(off_doc["config"]["itl_target_ms"].is_null());

        // Exact GET -> PUT round-trip succeeds cleanly!
        let (status, _, get_raw) = testkit::send(
            &app,
            json_req(
                Method::GET,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                None,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let get_doc: Value = serde_json::from_slice(&get_raw).expect("json");
        let (status, _, _) = testkit::send(
            &app,
            json_req(
                Method::PUT,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                Some(&get_doc["config"]),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "GET -> PUT round-trip must succeed");

        // GET /v1/slo lists every engine.
        let (status, _, raw) = testkit::send(
            &app,
            json_req(Method::GET, "/v1/slo", Some(testkit::API_KEY), None),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let list_doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(list_doc["engines"].as_array().map(Vec::len), Some(1));

        // Audit events recorded in `/v1/logs` ring with all fields and no secrets.
        let events = state.events_snapshot();
        assert!(
            events.iter().any(|e| {
                e.line
                    .contains("slo config updated for engine 'e1': mode=auto")
                    && e.line.contains("itl_target_ms=120.0")
            }),
            "expected audit event in {events:?}"
        );
    }

    #[tokio::test]
    async fn slo_api_rejects_oversized_body_and_stages_live_updates_while_queued() {
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let engine = crate::sched::worker::spawn_engine(512, move |_| {
            let _ = release_rx.recv();
            Ok((
                crate::exec_fake::FakeExecutor::new(
                    testkit::script("ok"),
                    &[testkit::EOS],
                    100_000,
                ),
                Default::default(),
            ))
        })
        .expect("spawn gated engine");
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let app = router(state);

        // Oversized body (> 8 KiB) rejected during stream read with 400 + Cache-Control: no-store.
        let huge = "a".repeat(super::MAX_SLO_BODY_BYTES + 64);
        let req = Request::builder()
            .method(Method::PUT)
            .uri("/v1/engines/e1/slo")
            .header(
                header::AUTHORIZATION,
                format!("Bearer {}", testkit::API_KEY),
            )
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(format!(r#"{{"mode":"{huge}"}}"#)))
            .expect("req");
        let (status, headers, _) = testkit::send(&app, req).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_no_store(&headers);

        // Submit a live chat job while engine is gated in Loading (`queued > 0`).
        let app_clone = app.clone();
        let inflight = tokio::spawn(async move {
            let req = testkit::post_json(
                "/v1/chat/completions",
                &json!({"model": "model-a", "messages": [{"role": "user", "content": "hi"}]}),
            );
            testkit::send(&app_clone, req).await
        });
        while engine.handle().queued() == 0 {
            tokio::task::yield_now().await;
        }

        // PUT while job is queued stages config (`applied_immediately: false`, `pending_config` set).
        let (status, _, raw) = testkit::send(
            &app,
            json_req(
                Method::PUT,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                Some(&json!({"mode": "observe", "ttft_ms": 2000.0, "adaptive_chunk": true})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let staged: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(staged["applied_immediately"], false);
        assert_eq!(staged["config"]["mode"], "off");
        assert_eq!(staged["pending_config"]["mode"], "observe");

        // Consecutive PATCH merges onto `pending_config` (`observe -> auto`, preserving `ttft_ms`).
        let (status, _, raw) = testkit::send(
            &app,
            json_req(
                Method::PATCH,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                Some(&json!({"mode": "auto"})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let staged2: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(staged2["applied_immediately"], false);
        assert_eq!(staged2["pending_config"]["mode"], "auto");
        assert_eq!(staged2["pending_config"]["ttft_ms"], 2000.0);

        // Release worker: staged config reconciles on dequeue and job completes cleanly!
        release_tx.send(()).expect("release");
        let (chat_status, _, _) = inflight.await.expect("join");
        assert_eq!(chat_status, StatusCode::OK);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        // The worker drops the job's reserve after the response above reached the client; the
        // status is read once the tracker has released the job.
        testkit::wait_for_slo_drain(&engine.handle());

        let (status, _, raw) = testkit::send(
            &app,
            json_req(
                Method::GET,
                "/v1/engines/e1/slo",
                Some(testkit::API_KEY),
                None,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let after: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(after["config"]["mode"], "auto");
        assert_eq!(after["config"]["ttft_ms"], 2000.0);
        assert!(after["pending_config"].is_null());
        assert_eq!(after["status"]["in_flight_jobs"], 0);
        assert_eq!(after["status"]["pending_prefill_tokens"], 0);
    }
}
