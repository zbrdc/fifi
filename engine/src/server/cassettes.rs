//! Operator-only runtime MoE cassette control helpers (`GET|POST /v1/cassettes`,
//! `POST /v1/cassettes/select`, `DELETE /v1/cassettes/{id}`).
//!
//! Security and lifecycle contract:
//! - Default-off behind `FIFI_CASSETTES=1`. Disabled mode returns `503 Service Unavailable`
//!   on mutations with zero extra RAM or VRAM overhead.
//! - Admits only the primary operator key (`TenantId::DEFAULT_NAME`). Non-default tenant keys
//!   receive `403 Forbidden`.
//! - Never echoes host filesystem paths in JSON responses.
//! - Uses the shared [`CassetteRegistry`] from `crate::family::step::cassette` as the single
//!   owner of loaded cassettes, active ID, monotonic generation counter, and base snapshots.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::Json;
use axum::extract::{Extension, Path as UrlPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::auth::TenantId;
use crate::family::step::cassette::{CassetteBackend, CassetteBundle, CassetteRegistry};

/// Hard cap on cassette ID length for URL and telemetry safety.
const MAX_CASSETTE_ID_LEN: usize = 64;

/// Shared state holder for the server's single [`CassetteRegistry`] owner.
#[derive(Debug, Default)]
pub(crate) struct CassetteState {
    pub(crate) enabled: bool,
    pub(crate) registry: Mutex<CassetteRegistry>,
}

impl CassetteState {
    pub(crate) fn from_env() -> Self {
        let enabled = matches!(
            std::env::var("FIFI_CASSETTES").ok().as_deref(),
            Some("1" | "true" | "yes" | "on")
        );
        Self {
            enabled,
            registry: Mutex::new(CassetteRegistry::new()),
        }
    }
}

/// Request body for `POST /v1/cassettes`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LoadCassetteRequest {
    pub(crate) id: String,
    pub(crate) manifest_path: PathBuf,
}

/// Request body for `POST /v1/cassettes/select`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SelectCassetteRequest {
    pub(crate) id: Option<String>,
}

/// Read-only response shape for `GET /v1/cassettes`.
#[derive(Debug, Serialize)]
pub(crate) struct CassetteListResponse {
    pub(crate) enabled: bool,
    pub(crate) active_id: Option<String>,
    pub(crate) generation: u64,
    pub(crate) snapshot_bytes: usize,
    pub(crate) cassettes: Vec<crate::family::step::cassette::CassetteSummary>,
}

/// Checks that `id` is a safe non-empty cassette identifier (`[A-Za-z0-9_-]{1,64}`).
pub(crate) fn valid_cassette_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_CASSETTE_ID_LEN
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn err_response(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "error": { "message": message.into() } })),
    )
        .into_response()
}

fn require_operator(tenant: &TenantId) -> Result<(), Response> {
    if tenant.as_str() == TenantId::DEFAULT_NAME {
        Ok(())
    } else {
        Err(err_response(
            StatusCode::FORBIDDEN,
            "cassette controls require the primary operator API key",
        ))
    }
}

fn require_enabled(state: &CassetteState) -> Result<(), Response> {
    if state.enabled {
        Ok(())
    } else {
        Err(err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "cassettes are disabled (set FIFI_CASSETTES=1 to enable)",
        ))
    }
}

/// `GET /v1/cassettes`: list loaded cassettes and active generation.
pub(crate) async fn list(
    State(state): State<Arc<CassetteState>>,
    Extension(tenant): Extension<TenantId>,
) -> Response {
    if let Err(resp) = require_operator(&tenant) {
        return resp;
    }
    let Ok(reg) = state.registry.lock() else {
        return err_response(StatusCode::INTERNAL_SERVER_ERROR, "cassette lock poisoned");
    };
    Json(CassetteListResponse {
        enabled: state.enabled,
        active_id: reg.active_id().map(str::to_owned),
        generation: reg.generation(),
        snapshot_bytes: reg.snapshot_bytes(),
        cassettes: reg.list(),
    })
    .into_response()
}

/// `POST /v1/cassettes`: check and register a cassette bundle from disk.
pub(crate) async fn load(
    State(state): State<Arc<CassetteState>>,
    Extension(tenant): Extension<TenantId>,
    Json(req): Json<LoadCassetteRequest>,
) -> Response {
    if let Err(resp) = require_operator(&tenant).and_then(|()| require_enabled(&state)) {
        return resp;
    }
    if !valid_cassette_id(&req.id) {
        return err_response(
            StatusCode::BAD_REQUEST,
            "invalid cassette id (expected 1..=64 ASCII alphanumeric, '-', or '_')",
        );
    }
    let bundle = match CassetteBundle::load(&req.manifest_path) {
        Ok(b) => b,
        Err(err) => return err_response(StatusCode::BAD_REQUEST, err.describe()),
    };
    let patch_bytes = bundle.patch_bytes();
    let entry_count = bundle.manifest.entries.len();
    let Ok(mut reg) = state.registry.lock() else {
        return err_response(StatusCode::INTERNAL_SERVER_ERROR, "cassette lock poisoned");
    };
    if let Err(err) = reg.register(req.id.clone(), bundle) {
        return err_response(StatusCode::CONFLICT, err.describe());
    }
    (
        StatusCode::CREATED,
        Json(json!({
            "id": req.id,
            "entry_count": entry_count,
            "patch_bytes": patch_bytes,
            "generation": reg.generation(),
        })),
    )
        .into_response()
}

/// Switch the active cassette through `backend` at a step boundary.
pub(crate) fn select_with_backend<B: CassetteBackend>(
    state: &CassetteState,
    tenant: &TenantId,
    req: SelectCassetteRequest,
    backend: &mut B,
) -> Result<Value, Response> {
    require_operator(tenant).and_then(|()| require_enabled(state))?;
    if let Some(id) = req.id.as_deref()
        && !valid_cassette_id(id)
    {
        return Err(err_response(StatusCode::BAD_REQUEST, "invalid cassette id"));
    }
    let mut reg = state
        .registry
        .lock()
        .map_err(|_| err_response(StatusCode::INTERNAL_SERVER_ERROR, "cassette lock poisoned"))?;
    let generation = reg
        .select(req.id.as_deref(), backend)
        .map_err(|err| err_response(StatusCode::CONFLICT, err.describe()))?;
    Ok(json!({
        "active_id": reg.active_id(),
        "generation": generation,
        "snapshot_bytes": reg.snapshot_bytes(),
    }))
}

/// `DELETE /v1/cassettes/{id}`: unload an inactive cassette.
pub(crate) async fn remove(
    State(state): State<Arc<CassetteState>>,
    Extension(tenant): Extension<TenantId>,
    UrlPath(id): UrlPath<String>,
) -> Response {
    if let Err(resp) = require_operator(&tenant).and_then(|()| require_enabled(&state)) {
        return resp;
    }
    if !valid_cassette_id(&id) {
        return err_response(StatusCode::BAD_REQUEST, "invalid cassette id");
    }
    let Ok(mut reg) = state.registry.lock() else {
        return err_response(StatusCode::INTERNAL_SERVER_ERROR, "cassette lock poisoned");
    };
    if reg.active_id() == Some(id.as_str()) {
        return err_response(
            StatusCode::CONFLICT,
            "cassette is active; revert to base weights before deleting",
        );
    }
    let mut noop = NoopBackend;
    if let Err(err) = reg.unload(&id, &mut noop) {
        return err_response(StatusCode::NOT_FOUND, err.describe());
    }
    Json(json!({ "deleted": id, "generation": reg.generation() })).into_response()
}

struct NoopBackend;

impl CassetteBackend for NoopBackend {
    fn read_slice(
        &mut self,
        _entry: &crate::family::step::cassette::CassetteEntry,
        _out: &mut [u8],
    ) -> Result<(), crate::EngError> {
        Ok(())
    }

    fn write_slice(
        &mut self,
        _entry: &crate::family::step::cassette::CassetteEntry,
        _data: &[u8],
    ) -> Result<(), crate::EngError> {
        Ok(())
    }

    fn invalidate_after_swap(&mut self) {}
}
