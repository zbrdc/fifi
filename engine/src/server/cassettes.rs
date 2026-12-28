//! Operator-only runtime MoE cassette control API (`GET /v1/cassettes`,
//! `GET|POST /v1/engines/{id}/cassettes`, `POST /v1/engines/{id}/cassettes/select`,
//! `DELETE /v1/engines/{id}/cassettes/{cassette_id}`).
//!
//! Security and lifecycle contract:
//! - Mounted behind `require_auth` and `ensure_no_store`, outside `proxy_to_worker`, so no crafted
//!   body can bypass operator RBAC, exceed the 8 KiB body cap, or hijack routing to a worker.
//! - Default-off behind `FIFI_CASSETTES=1`. Disabled mode returns `503 Service Unavailable` on
//!   mutations (`POST`/`DELETE`) and reports `enabled: false` on `GET` with zero extra overhead.
//! - Admits only the primary operator key (`TenantId::DEFAULT_NAME`). Non-default tenant keys
//!   receive `403 Forbidden`.
//! - Never echoes host filesystem paths or bearer tokens in JSON responses or event lines.
//! - Uses each engine entry's shared [`CassetteRegistry`] as the single owner of loaded cassettes,
//!   active ID, monotonic generation counter, and base-weight snapshots.

use std::path::PathBuf;
use std::sync::Arc;

use axum::Json;
use axum::body::{Body, to_bytes};
use axum::extract::{Extension, Path as UrlPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::auth::TenantId;
use super::engines::valid_engine_id;
use super::error::ServerError;
use super::state::{AppState, EngineEntry};
use crate::EngError;
use crate::family::step::cassette::{
    CassetteBackend, CassetteBundle, CassetteEntry, CassetteSelectOp, CassetteSummary,
};
use crate::sched::worker::SubmitError;

/// Hard cap on JSON payload size for runtime cassette control requests (8 KiB).
const MAX_CASSETTE_BODY_BYTES: usize = 8 * 1024;

/// Hard cap on cassette ID length for URL and telemetry safety.
const MAX_CASSETTE_ID_LEN: usize = 64;

/// Parses `FIFI_CASSETTES` from the process environment (default off).
pub(crate) fn cassettes_enabled_from_env() -> bool {
    std::env::var("FIFI_CASSETTES").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Request body for `POST /v1/engines/{id}/cassettes`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LoadCassetteRequest {
    id: String,
    manifest_path: PathBuf,
}

/// Request body for `POST /v1/engines/{id}/cassettes/select`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SelectCassetteRequest {
    id: Option<String>,
}

/// Read-only per-engine response shape for `GET /v1/engines/{id}/cassettes`.
#[derive(Debug, Serialize)]
struct EngineCassetteList {
    engine: String,
    model: String,
    active_id: Option<String>,
    dirty: bool,
    generation: u64,
    snapshot_bytes: usize,
    cassettes: Vec<CassetteSummary>,
}

/// Checks that `id` is a safe non-empty cassette identifier (`[A-Za-z0-9_-]{1,64}`).
pub(crate) fn valid_cassette_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_CASSETTE_ID_LEN
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

pub(super) fn err_response(status: StatusCode, message: impl Into<String>) -> Response {
    let code = match status {
        StatusCode::BAD_REQUEST => "bad_request",
        StatusCode::FORBIDDEN => "forbidden",
        StatusCode::NOT_FOUND => "not_found",
        StatusCode::CONFLICT => "conflict",
        StatusCode::SERVICE_UNAVAILABLE => "service_unavailable",
        _ => "internal",
    };
    (
        status,
        Json(json!({ "error": { "message": message.into(), "code": code } })),
    )
        .into_response()
}

pub(super) fn require_operator_for(
    tenant: Option<&TenantId>,
    feature: &str,
) -> Result<(), Box<Response>> {
    if tenant.is_some_and(|t| t.as_str() == TenantId::DEFAULT_NAME) {
        Ok(())
    } else {
        Err(Box::new(err_response(
            StatusCode::FORBIDDEN,
            format!("{feature} require the primary operator API key"),
        )))
    }
}

fn require_operator(tenant: Option<&TenantId>) -> Result<(), Box<Response>> {
    require_operator_for(tenant, "cassette controls")
}

fn require_enabled(state: &AppState) -> Result<(), Box<Response>> {
    if state.cassettes_enabled() {
        Ok(())
    } else {
        Err(Box::new(err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "cassettes are disabled (set FIFI_CASSETTES=1 to enable)",
        )))
    }
}

pub(super) fn find_local_engine_for(
    state: &AppState,
    id: &str,
    feature: &str,
) -> Result<Arc<EngineEntry>, Box<Response>> {
    if !valid_engine_id(id) {
        return Err(Box::new(err_response(
            StatusCode::BAD_REQUEST,
            "engine id must be 1 to 64 characters of letters, digits, '.', '_' or '-'",
        )));
    }
    if let Some(entry) = state.entries().into_iter().find(|entry| entry.id == id) {
        return Ok(entry);
    }
    if state.workers().contains(id) {
        return Err(Box::new(err_response(
            StatusCode::BAD_REQUEST,
            format!(
                "engine '{id}' runs as a supervised worker; {feature} are only supported on in-process engines"
            ),
        )));
    }
    Err(Box::new(
        ServerError::NotFound(format!("unknown engine '{id}'")).into_response(),
    ))
}

fn find_local_engine(state: &AppState, id: &str) -> Result<Arc<EngineEntry>, Box<Response>> {
    find_local_engine_for(state, id, "runtime cassette controls")
}

async fn read_json_body<T: for<'de> Deserialize<'de>>(body: Body) -> Result<T, Box<Response>> {
    let bytes = to_bytes(body, MAX_CASSETTE_BODY_BYTES).await.map_err(|_| {
        Box::new(err_response(
            StatusCode::BAD_REQUEST,
            format!("cassette request body exceeds {MAX_CASSETTE_BODY_BYTES} byte limit"),
        ))
    })?;
    serde_json::from_slice(&bytes).map_err(|err| {
        Box::new(err_response(
            StatusCode::BAD_REQUEST,
            format!("invalid JSON body: {err}"),
        ))
    })
}

fn snapshot_engine(entry: &EngineEntry) -> Result<EngineCassetteList, Box<Response>> {
    let reg = entry.cassettes.lock().map_err(|_| {
        Box::new(err_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "cassette lock poisoned",
        ))
    })?;
    Ok(EngineCassetteList {
        engine: entry.id.clone(),
        model: entry.model.clone(),
        active_id: reg.active_id().map(str::to_owned),
        dirty: reg.is_dirty(),
        generation: reg.generation(),
        snapshot_bytes: reg.snapshot_bytes(),
        cassettes: reg.list(),
    })
}

fn map_submit_error(err: SubmitError) -> Response {
    match err {
        SubmitError::NativeFailed => err_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "engine failed natively before cassette switch ran",
        ),
        SubmitError::LoadFailed => err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine failed to load and cannot switch cassettes",
        ),
        SubmitError::Unavailable => err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine is unavailable for cassette switching",
        ),
        SubmitError::QueueFull
        | SubmitError::SloOverloaded(_)
        | SubmitError::InsufficientCapacity { .. } => err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine queue is overloaded; retry cassette switch",
        ),
    }
}

fn map_switch_error(err: EngError) -> Response {
    let message = err.describe();
    if message.contains("unknown cassette id") {
        err_response(StatusCode::NOT_FOUND, message)
    } else if message.contains("cannot overwrite active cassette")
        || message.contains("cassette is active")
    {
        err_response(StatusCode::CONFLICT, message)
    } else if message.contains("lock poisoned") {
        err_response(StatusCode::INTERNAL_SERVER_ERROR, message)
    } else {
        err_response(StatusCode::BAD_REQUEST, message)
    }
}

/// `GET /v1/cassettes`: list cassette state across all in-process engines.
pub(crate) async fn list_all(
    State(state): State<Arc<AppState>>,
    tenant: Option<Extension<TenantId>>,
) -> Response {
    if let Err(resp) = require_operator(tenant.as_deref()) {
        return *resp;
    }
    let mut engines = Vec::new();
    for entry in state.entries() {
        match snapshot_engine(&entry) {
            Ok(snap) => engines.push(snap),
            Err(resp) => return *resp,
        }
    }
    Json(json!({
        "enabled": state.cassettes_enabled(),
        "engines": engines,
    }))
    .into_response()
}

/// `GET /v1/engines/{id}/cassettes`: list loaded cassettes and active generation for one engine.
pub(crate) async fn list_engine(
    State(state): State<Arc<AppState>>,
    UrlPath(id): UrlPath<String>,
    tenant: Option<Extension<TenantId>>,
) -> Response {
    if let Err(resp) = require_operator(tenant.as_deref()) {
        return *resp;
    }
    let entry = match find_local_engine(&state, &id) {
        Ok(entry) => entry,
        Err(resp) => return *resp,
    };
    let snap = match snapshot_engine(&entry) {
        Ok(snap) => snap,
        Err(resp) => return *resp,
    };
    Json(json!({
        "enabled": state.cassettes_enabled(),
        "engine": snap.engine,
        "model": snap.model,
        "active_id": snap.active_id,
        "dirty": snap.dirty,
        "generation": snap.generation,
        "snapshot_bytes": snap.snapshot_bytes,
        "cassettes": snap.cassettes,
    }))
    .into_response()
}

/// `POST /v1/engines/{id}/cassettes`: check and register a cassette bundle from disk.
pub(crate) async fn load_engine(
    State(state): State<Arc<AppState>>,
    UrlPath(engine_id): UrlPath<String>,
    tenant: Option<Extension<TenantId>>,
    body: Body,
) -> Response {
    if let Err(resp) = require_operator(tenant.as_deref()).and_then(|()| require_enabled(&state)) {
        return *resp;
    }
    let entry = match find_local_engine(&state, &engine_id) {
        Ok(entry) => entry,
        Err(resp) => return *resp,
    };
    let req: LoadCassetteRequest = match read_json_body(body).await {
        Ok(req) => req,
        Err(resp) => return *resp,
    };
    if !valid_cassette_id(&req.id) {
        return err_response(
            StatusCode::BAD_REQUEST,
            "invalid cassette id (expected 1..=64 ASCII alphanumeric, '-', or '_')",
        );
    }
    {
        let Ok(reg) = entry.cassettes.lock() else {
            return err_response(StatusCode::INTERNAL_SERVER_ERROR, "cassette lock poisoned");
        };
        if reg.active_id() == Some(req.id.as_str()) {
            return err_response(
                StatusCode::CONFLICT,
                format!(
                    "cannot overwrite active cassette {:?}; deactivate first",
                    req.id
                ),
            );
        }
    }
    let manifest_path = req.manifest_path;
    let bundle =
        match tokio::task::spawn_blocking(move || CassetteBundle::load(&manifest_path)).await {
            Ok(Ok(b)) => b,
            Ok(Err(err)) => return err_response(StatusCode::BAD_REQUEST, err.describe()),
            Err(_) => {
                return err_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "cassette bundle loader task failed",
                );
            }
        };
    let patch_bytes = bundle.patch_bytes();
    let entry_count = bundle.manifest.entries.len();
    let generation = {
        let Ok(mut reg) = entry.cassettes.lock() else {
            return err_response(StatusCode::INTERNAL_SERVER_ERROR, "cassette lock poisoned");
        };
        if let Err(err) = reg.register(req.id.clone(), bundle) {
            return err_response(StatusCode::CONFLICT, err.describe());
        }
        reg.generation()
    };
    state.record_event(&format!(
        "cassette '{}' loaded for engine '{}' (entries={entry_count}, patch_bytes={patch_bytes})",
        req.id, entry.id,
    ));
    (
        StatusCode::CREATED,
        Json(json!({
            "engine": entry.id,
            "id": req.id,
            "entry_count": entry_count,
            "patch_bytes": patch_bytes,
            "generation": generation,
        })),
    )
        .into_response()
}

/// `POST /v1/engines/{id}/cassettes/select`: switch active cassette at a step boundary.
pub(crate) async fn select_engine(
    State(state): State<Arc<AppState>>,
    UrlPath(engine_id): UrlPath<String>,
    tenant: Option<Extension<TenantId>>,
    body: Body,
) -> Response {
    if let Err(resp) = require_operator(tenant.as_deref()).and_then(|()| require_enabled(&state)) {
        return *resp;
    }
    let entry = match find_local_engine(&state, &engine_id) {
        Ok(entry) => entry,
        Err(resp) => return *resp,
    };
    let req: SelectCassetteRequest = match read_json_body(body).await {
        Ok(req) => req,
        Err(resp) => return *resp,
    };
    if let Some(id) = req.id.as_deref()
        && !valid_cassette_id(id)
    {
        return err_response(StatusCode::BAD_REQUEST, "invalid cassette id");
    }
    let op = CassetteSelectOp {
        registry: Arc::clone(&entry.cassettes),
        target_id: req.id,
    };
    let chat_cache = Arc::clone(&entry.chat_cache);
    let rx = match entry
        .handle
        .select_cassette(op, Some(Box::new(move || chat_cache.clear())))
    {
        Ok(rx) => rx,
        Err(err) => return map_submit_error(err),
    };
    let outcome = match rx.await {
        Ok(outcome) => outcome,
        Err(_) => {
            return err_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "engine stopped before completing cassette switch",
            );
        }
    };
    let reply = match outcome.result {
        Ok(reply) => reply,
        Err(err) => {
            if outcome.invalidated {
                state.record_event(&format!(
                    "cassette switch failed after invalidation for engine '{}' (generation={})",
                    entry.id, outcome.generation_after,
                ));
            }
            return map_switch_error(err);
        }
    };
    let active_label = reply.active_id.as_deref().unwrap_or("base");
    state.record_event(&format!(
        "cassette switched for engine '{}': active={active_label} generation={}",
        entry.id, reply.generation,
    ));
    (
        StatusCode::OK,
        Json(json!({
            "engine": entry.id,
            "active_id": reply.active_id,
            "generation": reply.generation,
            "snapshot_bytes": reply.snapshot_bytes,
        })),
    )
        .into_response()
}

/// `DELETE /v1/engines/{id}/cassettes/{cassette_id}`: unload an inactive cassette.
pub(crate) async fn remove_engine(
    State(state): State<Arc<AppState>>,
    UrlPath((engine_id, cassette_id)): UrlPath<(String, String)>,
    tenant: Option<Extension<TenantId>>,
) -> Response {
    if let Err(resp) = require_operator(tenant.as_deref()).and_then(|()| require_enabled(&state)) {
        return *resp;
    }
    let entry = match find_local_engine(&state, &engine_id) {
        Ok(entry) => entry,
        Err(resp) => return *resp,
    };
    if !valid_cassette_id(&cassette_id) {
        return err_response(StatusCode::BAD_REQUEST, "invalid cassette id");
    }
    let generation = {
        let Ok(mut reg) = entry.cassettes.lock() else {
            return err_response(StatusCode::INTERNAL_SERVER_ERROR, "cassette lock poisoned");
        };
        if reg.active_id() == Some(cassette_id.as_str()) {
            return err_response(
                StatusCode::CONFLICT,
                "cassette is active; revert to base weights before deleting",
            );
        }
        let mut noop = NoopBackend;
        if let Err(err) = reg.unload(&cassette_id, &mut noop) {
            return err_response(StatusCode::NOT_FOUND, err.describe());
        }
        reg.generation()
    };
    state.record_event(&format!(
        "cassette '{cassette_id}' unloaded from engine '{}'",
        entry.id,
    ));
    Json(json!({
        "engine": entry.id,
        "deleted": cassette_id,
        "generation": generation,
    }))
    .into_response()
}

struct NoopBackend;

impl CassetteBackend for NoopBackend {
    fn read_slice(&mut self, _entry: &CassetteEntry, _out: &mut [u8]) -> Result<(), EngError> {
        Ok(())
    }

    fn write_slice(&mut self, _entry: &CassetteEntry, _data: &[u8]) -> Result<(), EngError> {
        Ok(())
    }

    fn invalidate_after_swap(&mut self) {}
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode, header};
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    use crate::exec_fake::FakeExecutor;
    use crate::family::step::cassette::{
        CASSETTE_SCHEMA_VERSION, CassetteEntry, CassetteManifest, CassetteSelectOp,
    };
    use crate::sched::worker::{EngineState, spawn_engine};
    use crate::server::budget::BudgetPlan;
    use crate::server::chat_cache::CachedResponse;
    use crate::server::reqlog::PromptDigest;
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;
    use crate::server::wire::{FinishReason, Usage};

    fn sha256_hex(bytes: &[u8]) -> String {
        let digest = Sha256::digest(bytes);
        let mut out = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(out, "{byte:02x}");
        }
        out
    }

    fn write_bundle(dir: &Path, name: &str, offset: u64, orig: &[u8], new: &[u8]) -> String {
        let mut payload = Vec::with_capacity(orig.len() + new.len());
        payload.extend_from_slice(orig);
        let new_off = payload.len() as u64;
        payload.extend_from_slice(new);
        let bin_name = format!("{name}.bin");
        let manifest_name = format!("{name}.json");
        std::fs::write(dir.join(&bin_name), &payload).expect("write payload");
        let manifest = CassetteManifest {
            schema: CASSETTE_SCHEMA_VERSION,
            kind: "test_patch".to_owned(),
            arch: "raon1".to_owned(),
            source_file_size: 64,
            expert_count: 4,
            payload_file: bin_name,
            payload_bytes: payload.len() as u64,
            entries: vec![CassetteEntry {
                layer: 1,
                slot: 0,
                tensor: "blk.1.exp_probs_b.bias".to_owned(),
                tensor_type: "F32".to_owned(),
                abs_offset: offset,
                byte_len: orig.len(),
                orig_sha256: sha256_hex(orig),
                new_sha256: sha256_hex(new),
                orig_payload_offset: 0,
                new_payload_offset: new_off,
            }],
        };
        let manifest_path = dir.join(&manifest_name);
        std::fs::write(
            &manifest_path,
            serde_json::to_vec(&manifest).expect("serialize"),
        )
        .expect("write manifest");
        manifest_path.to_string_lossy().into_owned()
    }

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

    fn spawn_cassette_engine(
        max_seqs: usize,
        buf: Option<Arc<Mutex<Vec<u8>>>>,
    ) -> crate::sched::worker::Engine {
        spawn_engine(512, move |_| {
            let mut exec = FakeExecutor::new(testkit::script("ok"), &[testkit::EOS], 100_000);
            exec.with_max_seqs(max_seqs);
            if let Some(buf) = buf {
                exec.with_cassette_buffer(buf);
            }
            Ok((exec, Default::default()))
        })
        .expect("spawn engine")
    }

    fn sample_cached_response() -> CachedResponse {
        CachedResponse {
            body: br#"{"id":"x","object":"chat.completion","created":1,"choices":[{"index":0,"message":{"role":"assistant","content":"hi"}}]}"#
                .to_vec()
                .into(),
            budget: BudgetPlan::new(32, 32, "max_tokens", 4096, 1, false),
            usage: Usage::new(1, 1, 0),
            finish: FinishReason::Stop,
            prompt_digests: PromptDigest::default(),
        }
    }

    #[tokio::test]
    async fn cassette_api_enforces_auth_rbac_and_default_off() {
        let engine = spawn_cassette_engine(1, None);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(
            AppState::new(testkit::API_KEY, vec![entry])
                .with_tenant_keys(vec![("alpha".to_string(), "sk-tenant-alpha".to_string())]),
        );
        let app = router(state);

        // Unauthenticated -> 401 + no-store.
        let (st, hdrs, _) =
            testkit::send(&app, json_req(Method::GET, "/v1/cassettes", None, None)).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);
        assert_no_store(&hdrs);

        // Non-primary tenant -> 403 + no-store.
        for (method, uri, body) in [
            (Method::GET, "/v1/cassettes", None),
            (Method::GET, "/v1/engines/e1/cassettes", None),
            (
                Method::POST,
                "/v1/engines/e1/cassettes",
                Some(json!({"id": "c1", "manifest_path": "/tmp/x.json"})),
            ),
            (
                Method::POST,
                "/v1/engines/e1/cassettes/select",
                Some(json!({"id": null})),
            ),
            (Method::DELETE, "/v1/engines/e1/cassettes/c1", None),
        ] {
            let (st, hdrs, _) = testkit::send(
                &app,
                json_req(method, uri, Some("sk-tenant-alpha"), body.as_ref()),
            )
            .await;
            assert_eq!(st, StatusCode::FORBIDDEN, "expected 403 for {uri}");
            assert_no_store(&hdrs);
        }

        // Default-off: GET returns enabled=false; mutations return 503.
        let (st, hdrs, raw) = testkit::send(
            &app,
            json_req(Method::GET, "/v1/cassettes", Some(testkit::API_KEY), None),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_no_store(&hdrs);
        let doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(doc["enabled"], false);

        for (method, uri, body) in [
            (
                Method::POST,
                "/v1/engines/e1/cassettes",
                Some(json!({"id": "c1", "manifest_path": "/tmp/x.json"})),
            ),
            (
                Method::POST,
                "/v1/engines/e1/cassettes/select",
                Some(json!({"id": null})),
            ),
            (Method::DELETE, "/v1/engines/e1/cassettes/c1", None),
        ] {
            let (st, hdrs, _) = testkit::send(
                &app,
                json_req(method, uri, Some(testkit::API_KEY), body.as_ref()),
            )
            .await;
            assert_eq!(
                st,
                StatusCode::SERVICE_UNAVAILABLE,
                "expected 503 for {uri}"
            );
            assert_no_store(&hdrs);
        }
    }

    async fn exercise_lifecycle(max_seqs: usize) {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = vec![0u8, 1, 2, 3, 4, 5, 6, 7];
        let mem = Arc::new(Mutex::new(base.clone()));
        let cuda_manifest = write_bundle(dir.path(), "cuda", 2, &[2, 3, 4, 5], &[9, 9, 9, 9]);
        let sql_manifest = write_bundle(dir.path(), "sql", 2, &[2, 3, 4, 5], &[7, 7, 7, 7]);
        let bad_manifest = write_bundle(dir.path(), "bad", 2, &[8, 8, 8, 8], &[1, 1, 1, 1]);

        let engine = spawn_cassette_engine(max_seqs, Some(Arc::clone(&mem)));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let cache = Arc::clone(&entry.chat_cache);
        let state =
            Arc::new(AppState::new(testkit::API_KEY, vec![entry]).with_cassettes_enabled(true));
        let app = router(state);

        // Missing manifest must return 400 without leaking host path.
        let missing = dir.path().join("does-not-exist.json");
        let missing_str = missing.to_string_lossy().into_owned();
        let (st, hdrs, raw) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes",
                Some(testkit::API_KEY),
                Some(&json!({"id": "miss", "manifest_path": missing_str})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_no_store(&hdrs);
        let err_text = String::from_utf8(raw.to_vec()).expect("utf8");
        assert!(
            !err_text.contains(&missing_str),
            "error leaked host path: {err_text}"
        );

        // Load cuda, sql, and bad-digest bundles.
        for (cid, path) in [
            ("cuda", &cuda_manifest),
            ("sql", &sql_manifest),
            ("bad", &bad_manifest),
        ] {
            let (st, hdrs, raw) = testkit::send(
                &app,
                json_req(
                    Method::POST,
                    "/v1/engines/e1/cassettes",
                    Some(testkit::API_KEY),
                    Some(&json!({"id": cid, "manifest_path": path})),
                ),
            )
            .await;
            assert_eq!(st, StatusCode::CREATED);
            assert_no_store(&hdrs);
            let doc: Value = serde_json::from_slice(&raw).expect("json");
            assert_eq!(doc["id"], cid);
            assert_eq!(doc["patch_bytes"], 4);
        }

        // Seed chat_cache and verify activation clears it and mutates target slice.
        cache.insert([1u8; 32], sample_cached_response());
        assert_eq!(cache.stats().3, 1);

        let (st, _, raw) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes/select",
                Some(testkit::API_KEY),
                Some(&json!({"id": "cuda"})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(doc["active_id"], "cuda");
        assert_eq!(doc["generation"], 1);
        assert_eq!(*mem.lock().expect("mem"), vec![0, 1, 9, 9, 9, 9, 6, 7]);
        assert_eq!(cache.stats().3, 0);

        // No-op re-select of already-active cassette must not clear chat_cache.
        cache.insert([2u8; 32], sample_cached_response());
        let (st, _, raw) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes/select",
                Some(testkit::API_KEY),
                Some(&json!({"id": "cuda"})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(doc["active_id"], "cuda");
        assert_eq!(doc["generation"], 1);
        assert_eq!(cache.stats().3, 1);

        // Selecting an unknown cassette returns 404 without clearing chat_cache.
        let (st, _, _) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes/select",
                Some(testkit::API_KEY),
                Some(&json!({"id": "missing"})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert_eq!(cache.stats().3, 1);

        // Active cassette cannot be deleted (409).
        let (st, _, _) = testkit::send(
            &app,
            json_req(
                Method::DELETE,
                "/v1/engines/e1/cassettes/cuda",
                Some(testkit::API_KEY),
                None,
            ),
        )
        .await;
        assert_eq!(st, StatusCode::CONFLICT);

        // Digest mismatch returns 400 and leaves active cassette intact.
        let (st, _, _) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes/select",
                Some(testkit::API_KEY),
                Some(&json!({"id": "bad"})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(*mem.lock().expect("mem"), vec![0, 1, 9, 9, 9, 9, 6, 7]);

        // Switch to sql, revert to base, verify exact base bytes, and delete all three.
        let (st, _, raw) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes/select",
                Some(testkit::API_KEY),
                Some(&json!({"id": "sql"})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(doc["active_id"], "sql");
        assert_eq!(doc["generation"], 2);
        assert_eq!(*mem.lock().expect("mem"), vec![0, 1, 7, 7, 7, 7, 6, 7]);

        let (st, _, raw) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes/select",
                Some(testkit::API_KEY),
                Some(&json!({"id": null})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let doc: Value = serde_json::from_slice(&raw).expect("json");
        assert!(doc["active_id"].is_null());
        assert_eq!(doc["generation"], 3);
        assert_eq!(doc["snapshot_bytes"], 0);
        assert_eq!(*mem.lock().expect("mem"), base);

        for cid in ["cuda", "sql", "bad"] {
            let (st, _, _) = testkit::send(
                &app,
                json_req(
                    Method::DELETE,
                    &format!("/v1/engines/e1/cassettes/{cid}"),
                    Some(testkit::API_KEY),
                    None,
                ),
            )
            .await;
            assert_eq!(st, StatusCode::OK);
        }

        let (st, _, raw) = testkit::send(
            &app,
            json_req(
                Method::GET,
                "/v1/engines/e1/cassettes",
                Some(testkit::API_KEY),
                None,
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let doc: Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(doc["enabled"], true);
        assert_eq!(doc["cassettes"].as_array().expect("array").len(), 0);
    }

    #[tokio::test]
    async fn cassette_api_lifecycle_serial_worker() {
        exercise_lifecycle(1).await;
    }

    #[tokio::test]
    async fn cassette_api_lifecycle_batch_worker() {
        exercise_lifecycle(2).await;
    }

    #[tokio::test]
    async fn cassette_api_rejects_unsupported_backend_with_400() {
        let dir = tempfile::tempdir().expect("tempdir");
        let manifest = write_bundle(dir.path(), "cuda", 0, &[0, 1, 2, 3], &[9, 9, 9, 9]);
        let engine = spawn_cassette_engine(1, None);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state =
            Arc::new(AppState::new(testkit::API_KEY, vec![entry]).with_cassettes_enabled(true));
        let app = router(state);

        let (st, _, _) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes",
                Some(testkit::API_KEY),
                Some(&json!({"id": "cuda", "manifest_path": manifest})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::CREATED);

        let (st, hdrs, raw) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes/select",
                Some(testkit::API_KEY),
                Some(&json!({"id": "cuda"})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_no_store(&hdrs);
        let text = String::from_utf8(raw.to_vec()).expect("utf8");
        assert!(text.contains("does not support runtime MoE cassettes"));
    }

    #[tokio::test]
    async fn cassette_disconnect_still_clears_chat_cache_synchronously() {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = vec![0u8, 1, 2, 3, 4, 5, 6, 7];
        let mem = Arc::new(Mutex::new(base));
        let cuda_manifest = write_bundle(dir.path(), "cuda", 2, &[2, 3, 4, 5], &[9, 9, 9, 9]);

        let engine = spawn_cassette_engine(2, Some(Arc::clone(&mem)));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let cache = Arc::clone(&entry.chat_cache);
        let reg = Arc::clone(&entry.cassettes);
        let handle = entry.handle.clone();
        let state =
            Arc::new(AppState::new(testkit::API_KEY, vec![entry]).with_cassettes_enabled(true));
        let app = router(state);

        let (st, _, _) = testkit::send(
            &app,
            json_req(
                Method::POST,
                "/v1/engines/e1/cassettes",
                Some(testkit::API_KEY),
                Some(&json!({"id": "cuda", "manifest_path": cuda_manifest})),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::CREATED);

        cache.insert([9u8; 32], sample_cached_response());
        let before_epoch = cache.epoch();
        assert_eq!(cache.stats().3, 1);

        // Simulate client disconnect by dropping the receiver immediately after enqueue.
        let cache_cb = Arc::clone(&cache);
        let rx = handle
            .select_cassette(
                CassetteSelectOp {
                    registry: Arc::clone(&reg),
                    target_id: Some("cuda".to_owned()),
                },
                Some(Box::new(move || cache_cb.clear())),
            )
            .expect("enqueue switch");
        drop(rx);

        // Follow-up FIFO no-op acts as a barrier proving the first switch and callback finished.
        let barrier = handle
            .select_cassette(
                CassetteSelectOp {
                    registry: reg,
                    target_id: Some("cuda".to_owned()),
                },
                None,
            )
            .expect("enqueue barrier")
            .await
            .expect("barrier reply");
        assert!(barrier.result.is_ok());
        assert_eq!(barrier.generation_after, 1);
        assert!(cache.epoch() > before_epoch);
        assert_eq!(cache.stats().3, 0);
        assert_eq!(*mem.lock().expect("mem"), vec![0, 1, 9, 9, 9, 9, 6, 7]);
    }
}
