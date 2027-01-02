//! The router: the routes of the first server and the authentication layer.
//!
//! Routes: `GET /health`, `GET /ready`, `GET /metrics`, `GET /v1/models`,
//! `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`, `POST /v1/messages`,
//! `POST /v1/messages/count_tokens`. The server extensions are `POST /v1/token/encode`,
//! `POST /v1/token/decode`, `POST /v1/apply-template`, `POST /v1/spell-check`, `POST /v1/score`,
//! `GET /v1/recent-requests` (the GUI's live speed panel) and `GET /v1/sampler-trace` (one reply's
//! armed sampler-trace packet, see `sampler_trace.rs`) and `GET /v1/route-trace` (the engine-wide
//! routing stage ring, see `route_trace.rs`). The extensions are part of the client contract. A
//! route that the contract does not define, or that this server does not ship, gives a JSON 404. A
//! method that a served path does not accept counts as an undefined route, because the contract
//! defines no 405. `HEAD` on a `GET` route stays as axum serves it.

use super::anthropic::{count_tokens, messages};
use super::auth::{
    TenantId, authenticate_bearer, authenticate_messages, is_keyless_browser_refusal,
};
use super::chat::chat;
use super::completions::completions;
use super::error::ServerError;
use super::metrics::get_metrics;
use super::responses::responses;
use super::route_trace::get_route_trace;
use super::sampler_trace::get_sampler_trace;
use super::score::score;
use super::state::AppState;
use super::tokenize::{apply_template, decode, encode, spell_check};
use super::wire::{ModelList, state_name};
use axum::Json;
use axum::Router;
use axum::extract::{Path, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use serde_json::json;
use std::sync::Arc;

/// `/health` and `/ready` are public: the contract marks them with an empty `security` array.
pub(crate) fn router(state: Arc<AppState>) -> Router {
    let bearer_routes = Router::new()
        .route("/metrics", get(get_metrics))
        .route("/v1/models", get(models))
        .route("/v1/system", get(system))
        .route("/v1/telemetry", get(telemetry))
        .route("/v1/recent-requests", get(recent_requests))
        .route("/v1/logs", get(logs))
        .route("/v1/sampler-trace", get(get_sampler_trace))
        .route("/v1/route-trace", get(get_route_trace))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/v1/score", post(score))
        .route("/v1/decision", post(super::decision::decision))
        .route("/v1/responses", post(responses))
        .route("/v1/token/encode", post(encode))
        .route("/v1/token/decode", post(decode))
        .route("/v1/apply-template", post(apply_template))
        .route("/v1/spell-check", post(spell_check))
        .route(
            "/v1/engines",
            get(super::engines::list).post(super::engines::add),
        )
        .route("/v1/engines/{id}", delete(super::engines::remove))
        .route("/v1/hf/search", get(super::hf::search))
        .route(
            "/v1/hf/cache",
            get(super::hf::cache).delete(super::hf::remove_cache),
        )
        .route("/v1/hf/tree", get(super::hf::tree))
        .route(
            "/v1/hf/downloads",
            get(super::hf::downloads).post(super::hf::start_download),
        )
        .route("/v1/hf/downloads/{id}", delete(super::hf::cancel_download))
        // The proxy runs inside the authentication layer: a request
        // the caller may not make must not reach the worker, and a
        // request whose routing names a supervised worker skips the
        // local handler instead of running beside it. Routes whose
        // bodies carry none of the routing fields pass straight
        // through.
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            super::supervisor::proxy_to_worker,
        ))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth));
    let messages_routes = Router::new()
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            super::supervisor::proxy_to_worker,
        ))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_messages_auth,
        ));
    // Runtime SLO control routes sit behind `require_auth` and `ensure_no_store`,
    // intentionally OUTSIDE `proxy_to_worker` so no body-routed request can bypass
    // operator authorization, exceed the 8 KiB body cap, or hijack to a worker.
    let slo_routes = Router::new()
        .route("/v1/slo", get(super::slo_api::list))
        .route(
            "/v1/engines/{id}/slo",
            get(super::slo_api::get_engine)
                .put(super::slo_api::put_engine)
                .patch(super::slo_api::patch_engine),
        )
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth))
        .route_layer(middleware::from_fn(super::slo_api::ensure_no_store));
    // Runtime MoE cassette routes sit behind `require_auth` and `ensure_no_store`,
    // intentionally OUTSIDE `proxy_to_worker` for operator RBAC (while the key requirement is
    // on) and body-cap enforcement.
    let cassette_routes = Router::new()
        .route("/v1/cassettes", get(super::cassettes::list_all))
        .route(
            "/v1/engines/{id}/cassettes",
            get(super::cassettes::list_engine).post(super::cassettes::load_engine),
        )
        .route(
            "/v1/engines/{id}/cassettes/select",
            post(super::cassettes::select_engine),
        )
        .route(
            "/v1/engines/{id}/cassettes/{cassette_id}",
            delete(super::cassettes::remove_engine),
        )
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth))
        .route_layer(middleware::from_fn(super::slo_api::ensure_no_store));
    // Proactive residency staging sits behind `require_auth` and `ensure_no_store`,
    // intentionally OUTSIDE `proxy_to_worker` for operator RBAC (while the key requirement is
    // on) and to keep the hint handled by the coordinator owning `ResidencyManager`.
    let residency_routes = Router::new()
        .route("/v1/engines/{id}/stage", post(super::engines::stage))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth))
        .route_layer(middleware::from_fn(super::slo_api::ensure_no_store));
    let moe_heat_routes = Router::new()
        .route(
            "/v1/engines/{id}/moe-heat",
            get(super::moe_heat::snapshot_engine),
        )
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth))
        .route_layer(middleware::from_fn(super::slo_api::ensure_no_store));
    let mut app = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .merge(bearer_routes)
        .merge(slo_routes)
        .merge(cassette_routes)
        .merge(residency_routes)
        .merge(moe_heat_routes)
        .merge(messages_routes);
    if state.web_dir().is_some() {
        // The frontend shell, like `/health`, is public: it is static
        // files with no data and no key. Only `/` and `/assets/` are
        // ever served from disk, and the API routes above keep their
        // authentication and precedence.
        app = app
            .route("/", get(web_index))
            .route("/assets/{*path}", get(web_asset));
        if state.web_sessions_enabled() {
            app = app.route(
                "/v1/web-session",
                post(create_web_session).delete(delete_web_session),
            );
        }
    }
    app.fallback(unknown_route)
        .method_not_allowed_fallback(unknown_route)
        .with_state(state)
}

/// One file of the built frontend, read from `web_dir`. The extension whitelist is what a Vite
/// build emits. Anything else is the JSON 404, so a stray file in the directory is never served by
/// accident. The canonicalized path must stay inside the canonicalized directory: `..`, absolute
/// paths, and symlink escapes all end at the 404.
fn web_file(state: &AppState, relative: &std::path::Path) -> Option<(Vec<u8>, &'static str)> {
    let content_type = match relative.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        Some("png") => "image/png",
        Some("woff2") => "font/woff2",
        _ => return None,
    };
    let root = state.web_dir()?.canonicalize().ok()?;
    let path = root.join(relative).canonicalize().ok()?;
    if !path.starts_with(&root) || !path.is_file() {
        return None;
    }
    std::fs::read(path).ok().map(|body| (body, content_type))
}

fn web_response(body: Vec<u8>, content_type: &'static str, cache: &'static str) -> Response {
    (
        [
            (axum::http::header::CONTENT_TYPE, content_type),
            (axum::http::header::CACHE_CONTROL, cache),
            (
                axum::http::header::HeaderName::from_static("x-content-type-options"),
                "nosniff",
            ),
        ],
        body,
    )
        .into_response()
}

async fn web_index(State(state): State<Arc<AppState>>) -> Response {
    match web_file(&state, std::path::Path::new("index.html")) {
        // The shell names the hashed assets, so it is revalidated every
        // load; a rebuilt frontend is never masked by a cached shell.
        Some((body, content_type)) => (
            [
                (axum::http::header::CONTENT_TYPE, content_type),
                (axum::http::header::CACHE_CONTROL, "no-cache"),
                (
                    axum::http::header::HeaderName::from_static("x-content-type-options"),
                    "nosniff",
                ),
                (
                    axum::http::header::CONTENT_SECURITY_POLICY,
                    super::web_session::WEB_CSP,
                ),
            ],
            body,
        )
            .into_response(),
        None => unknown_route().await.into_response(),
    }
}

async fn web_asset(State(state): State<Arc<AppState>>, Path(path): Path<String>) -> Response {
    let relative = std::path::Path::new("assets").join(&path);
    match web_file(&state, &relative) {
        // Vite asset names carry a content hash: cache them as such.
        Some((body, content_type)) => {
            web_response(body, content_type, "public, max-age=31536000, immutable")
        }
        None => unknown_route().await.into_response(),
    }
}

fn peer_addr(request: &Request) -> Option<std::net::SocketAddr> {
    request
        .extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|info| info.0)
}

/// A refusal that is not a `ServerError` variant, in the error shape every other route uses. A
/// client thus never has to parse an empty body to learn why it was refused.
fn json_refusal(status: StatusCode, code: &'static str, message: &str) -> Response {
    (
        status,
        [(axum::http::header::CACHE_CONTROL, "no-store")],
        Json(json!({"error": {"message": message, "code": code}})),
    )
        .into_response()
}

async fn create_web_session(State(state): State<Arc<AppState>>, request: Request) -> Response {
    use super::web_session::{is_loopback_peer, set_cookie_header, validate_same_origin};
    if !state.web_sessions_enabled() {
        return unknown_route().await.into_response();
    }
    if !is_loopback_peer(peer_addr(&request)) {
        return json_refusal(
            StatusCode::FORBIDDEN,
            "forbidden",
            "the web session is available on loopback connections only",
        );
    }
    if let Err(status) = validate_same_origin(request.method(), request.headers()) {
        return json_refusal(
            status,
            "forbidden",
            "the request must come from the same origin as the server",
        );
    }
    if request
        .headers()
        .get_all(axum::http::header::AUTHORIZATION)
        .iter()
        .count()
        > 1
    {
        return ServerError::Unauthorized.into_response();
    }
    let tenant = if state.auth_required() {
        match authenticate_bearer(request.headers(), state.keys()) {
            Ok(tenant) => tenant,
            Err(error) => return error.into_response(),
        }
    } else {
        TenantId::default_tenant()
    };
    let token = match state
        .web_sessions()
        .create(tenant, std::time::Instant::now())
    {
        Ok(token) => token,
        Err(_) => {
            return json_refusal(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
                "the web session could not be created",
            );
        }
    };
    let cookie = set_cookie_header(&token);
    let Ok(cookie_val) = axum::http::HeaderValue::from_str(&cookie) else {
        return json_refusal(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "the web session cookie could not be written",
        );
    };
    (
        StatusCode::NO_CONTENT,
        [
            (
                axum::http::header::CACHE_CONTROL,
                axum::http::HeaderValue::from_static("no-store"),
            ),
            (axum::http::header::SET_COOKIE, cookie_val),
        ],
    )
        .into_response()
}

async fn delete_web_session(State(state): State<Arc<AppState>>, request: Request) -> Response {
    use super::web_session::{
        clear_cookie_header, extract_session_cookie, is_loopback_peer, validate_same_origin,
    };
    if !state.web_sessions_enabled() {
        return unknown_route().await.into_response();
    }
    if !is_loopback_peer(peer_addr(&request)) {
        return json_refusal(
            StatusCode::FORBIDDEN,
            "forbidden",
            "the web session is available on loopback connections only",
        );
    }
    if let Err(status) = validate_same_origin(request.method(), request.headers()) {
        return json_refusal(
            status,
            "forbidden",
            "the request must come from the same origin as the server",
        );
    }
    if let Some(token) = extract_session_cookie(request.headers()) {
        state.web_sessions().revoke(token);
    }
    (
        StatusCode::NO_CONTENT,
        [
            (axum::http::header::CACHE_CONTROL, "no-store"),
            (axum::http::header::SET_COOKIE, clear_cookie_header()),
        ],
    )
        .into_response()
}

async fn require_auth(
    State(state): State<Arc<AppState>>,
    mut request: Request,
    next: Next,
) -> Response {
    if !state.auth_required() {
        // A start that requires no credential serves every request as the default tenant, except
        // one that a page on another origin made the browser send.
        if is_keyless_browser_refusal(request.headers()) {
            return ServerError::Forbidden.into_response();
        }
        request.extensions_mut().insert(TenantId::default_tenant());
        return next.run(request).await;
    }
    let auth_count = request
        .headers()
        .get_all(axum::http::header::AUTHORIZATION)
        .iter()
        .count();
    if auth_count > 1 {
        return ServerError::Unauthorized.into_response();
    }
    if auth_count == 1 {
        return match authenticate_bearer(request.headers(), state.keys()) {
            Ok(tenant) => {
                request.extensions_mut().insert(tenant);
                next.run(request).await
            }
            Err(error) => error.into_response(),
        };
    }
    if state.web_sessions_enabled()
        && super::web_session::is_loopback_peer(peer_addr(&request))
        && let Some(token) = super::web_session::extract_session_cookie(request.headers())
    {
        if let Err(status) =
            super::web_session::validate_same_origin(request.method(), request.headers())
        {
            return status.into_response();
        }
        if let Some(tenant) = state
            .web_sessions()
            .verify_and_touch(token, std::time::Instant::now())
        {
            request.extensions_mut().insert(tenant);
            return next.run(request).await;
        }
    }
    ServerError::Unauthorized.into_response()
}

/// The auth of the `/v1/messages` routes: the Anthropic `x-api-key` header or the bearer form.
/// Its failures carry the Anthropic error shape, not the chat one.
async fn require_messages_auth(
    State(state): State<Arc<AppState>>,
    mut request: Request,
    next: Next,
) -> Response {
    if !state.auth_required() {
        if is_keyless_browser_refusal(request.headers()) {
            return super::anthropic::error_response(&ServerError::Forbidden);
        }
        request.extensions_mut().insert(TenantId::default_tenant());
        return next.run(request).await;
    }
    if request
        .headers()
        .get_all(axum::http::header::AUTHORIZATION)
        .iter()
        .count()
        > 1
    {
        return super::anthropic::error_response(&ServerError::Unauthorized);
    }
    match authenticate_messages(request.headers(), state.keys()) {
        Ok(tenant) => {
            request.extensions_mut().insert(tenant);
            next.run(request).await
        }
        Err(error) => super::anthropic::error_response(&error),
    }
}

/// The liveness answer plus inference readiness: the process can be alive while the loaded models
/// cannot serve (a failed load). Ids and counts only. The route is public.
async fn health(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(json!({"status": "ok", "inference": state.inference_readiness()}))
}

/// Only this handler builds the `not_ready` body (the server design, "Error codes"). It logs each
/// new engine failure before the readiness check, so a failed engine is logged once even with
/// another engine making the answer 200.
async fn ready(State(state): State<Arc<AppState>>) -> Response {
    state.log_new_failures();
    if state.is_ready() {
        return Json(json!({"status": "ready"})).into_response();
    }
    let message = state.not_ready_message();
    let body = json!({"error": {"message": message, "code": "not_ready"}});
    (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
}

/// `GET /v1/system` (authenticated): what this build and process are, without probing devices.
/// Device facts deliberately stay in the short-lived `fifisrv doctor` process, for two reasons. A
/// CUDA query here could latch the serving backend terminal on failure. A detected device says
/// nothing about what the loaded executors use. So this reports compiled-in backends, host memory
/// and threads, and the engines' settings and previously recorded startup decisions.
async fn system(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    use crate::capability::Probe;
    let host = crate::capability::probe::probe_host();
    let backends = crate::capability::probe::CompiledBackends::of_this_build();
    let compiled = backends.compiled_names();
    let probe_json = |probe: &Probe<u64>| match probe {
        Probe::Measured(bytes) => serde_json::json!(bytes),
        Probe::Unavailable(reason) => serde_json::json!({"unavailable": reason}),
    };
    let route_trace_enabled = crate::family::route_stage::enabled(
        std::env::var(crate::family::route_stage::VAR)
            .ok()
            .as_deref(),
    );
    let mut launch_families = serde_json::Map::new();
    for (name, context_limit, kv_dtypes) in super::model_serve::runtime_launch_families() {
        launch_families.insert(
            name.to_string(),
            json!({
                "context_limit": context_limit,
                "kv_dtypes": kv_dtypes,
            }),
        );
    }
    // True only when every engine enforces a request's output constraint; a loading engine or an
    // executor that does not draw through the sampler makes the process-level answer false.
    let grammar_constrained = state.entries().iter().all(|entry| {
        entry.bundle.protocol().supports_output_constraints()
            && entry.handle.enforces_output_constraints()
    });
    let engines: Vec<serde_json::Value> = state
        .entries()
        .iter()
        .map(|entry| {
            let status = entry.handle.state();
            let metrics = entry.handle.metrics_snapshot();
            let base_settings = if status == crate::sched::worker::EngineState::Loading {
                &entry.effective
            } else {
                entry.handle.loaded_effective().unwrap_or(&entry.effective)
            };
            let settings = if status == crate::sched::worker::EngineState::Loading {
                std::borrow::Cow::Borrowed(base_settings)
            } else {
                effective_settings_with_kv(
                    base_settings,
                    entry.handle.kv_dtype(),
                    entry.handle.kv_transform(),
                )
            };
            let prefix_reuse = entry.prefix_reuse && entry.handle.keeps_prefix_store();
            let engine_route_trace = route_trace_enabled
                && crate::family::registry::supports_route_trace(&entry.family);
            let decision = entry.handle.supports_decision();
            let thinking = if decision {
                crate::tokenizer::ThinkingCapability::unsupported()
            } else {
                entry.bundle.protocol().capability()
            };
            let mut engine = serde_json::json!({
                "id": entry.id,
                "model": entry.model,
                "family": entry.family,
                "state": state_name(status),
                "queued": metrics.queued,
                "context_limit": entry.context_limit,
                "settings": settings,
                "capabilities": {
                    "prefix_reuse": prefix_reuse,
                    "prefix_reuse_reason": entry.prefix_reuse_reason,
                    "route_trace": engine_route_trace,
                    "token_scoring": entry.handle.supports_score(),
                    "decision": decision,
                    "grammar_constrained": entry.bundle.protocol().supports_output_constraints()
                        && entry.handle.enforces_output_constraints(),
                    "context_limit_override": super::model_serve::supports_runtime_context_limit(&entry.family),
                    "kv_dtypes": super::model_serve::supported_runtime_kv_dtypes(&entry.family),
                    "thinking": thinking,
                },
                "scheduler": {
                    "live": metrics.live,
                    "queued": metrics.queued,
                    "max_window": metrics.ticks.max_window,
                    "windows": metrics.ticks.windows,
                    "sessions_reused": metrics.ticks.sessions_reused,
                    "admitted": metrics.admission.admitted,
                    "deferred": metrics.admission.deferred,
                    "rejected": metrics.admission.rejected,
                    "preempted_recompute": metrics.admission.preempted_recompute,
                    "preempted_swap": metrics.admission.preempted_swap,
                },
            });
            if !decision {
                engine["sampling_defaults"] = json!({
                    "temperature": entry.defaults.temperature,
                    "top_p": entry.defaults.top_p,
                    "top_k": entry.defaults.top_k,
                    "repetition_penalty": entry.defaults.repetition_penalty,
                    // Whether the extensions policy (`FIFI_SAMPLING_FILE_EXTENSIONS`) read this
                    // engine's file: `do_sample: false` then made the default greedy and the
                    // file's `repetition_penalty` is the default of a request that omits it.
                    "sampling_file_extensions": entry.defaults_file_extensions,
                });
            }
            // Present only when the engine was named with an instance identity, like `execution`
            // below: with the switch off the row is what it was before.
            if let Some(instance) = entry.handle.instance() {
                engine["instance_id"] = json!(instance.instance_id);
            }
            // The execution owner publishes immutable snapshots; the router reads the latest and
            // never traverses mutable execution state.
            if let Some(report) = entry.handle.accounting() {
                engine["accounting"] = json!(report);
            }
            if status != crate::sched::worker::EngineState::Loading
                && let Some(plan) = entry.handle.mlx_execution()
            {
                engine["execution"] = json!(plan);
            }
            if status != crate::sched::worker::EngineState::Loading
                && let Some(placement) = entry.handle.expert_placement()
            {
                engine["expert_placement"] = json!(placement);
            }
            engine
        })
        .collect();
    let mut body = serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "backends_compiled": compiled,
        "capabilities": {
            "sample_trace": state.sample_trace_enabled(),
            "supervised_engines": state.supervised_engines(),
            "route_trace": route_trace_enabled,
            "grammar_constrained": grammar_constrained,
            "launch_families": launch_families,
        },
        "host": {
            "cpu_threads": host.cpu_threads,
            "mem_total_bytes": probe_json(&host.mem_total_bytes),
            "mem_available_bytes": probe_json(&host.mem_available_bytes),
            // Rate inputs, not rates: the monitor diffs two polls into
            // a CPU percentage and disk throughput. Null off Linux.
            "cpu_times": read_cpu_times(),
            "proc_io": read_proc_io().map(|(read_bytes, write_bytes)| {
                json!({"read_bytes": read_bytes, "write_bytes": write_bytes})
            }),
        },
        "engines": engines,
    });
    if let Some(identity) = crate::family::execution_identity::process_identity() {
        body["execution_identity"] = json!(identity);
    }
    Json(body)
}

fn effective_settings_with_kv<'a>(
    base: &'a [crate::capability::effective::EffectiveSetting],
    kv_dtype: Option<&str>,
    kv_transform: crate::family::kv_format::KvTransformMeta,
) -> std::borrow::Cow<'a, [crate::capability::effective::EffectiveSetting]> {
    use crate::capability::effective::{EffectiveSetting, Origin};
    let need_dtype = kv_dtype.is_some_and(|label| {
        base.iter()
            .find(|r| r.key == "kv_dtype")
            .is_none_or(|r| r.value != label)
    });
    let tx_tag = kv_transform.tag();
    let need_tx = (kv_dtype.is_some() || !kv_transform.is_none())
        && base
            .iter()
            .find(|r| r.key == "kv_transform")
            .is_none_or(|r| r.value != tx_tag);
    if !need_dtype && !need_tx {
        return std::borrow::Cow::Borrowed(base);
    }
    let mut rows = base.to_vec();
    if let Some(label) = kv_dtype {
        if let Some(existing) = rows.iter_mut().find(|r| r.key == "kv_dtype") {
            if existing.value != label {
                existing.value = label.to_owned();
                existing.origin = Origin::Derived;
            }
        } else {
            rows.push(EffectiveSetting {
                key: "kv_dtype",
                value: label.to_owned(),
                origin: Origin::Derived,
            });
        }
    }
    if kv_dtype.is_some() || !kv_transform.is_none() {
        if let Some(existing) = rows.iter_mut().find(|r| r.key == "kv_transform") {
            if existing.value != tx_tag {
                existing.value = tx_tag;
                existing.origin = Origin::Derived;
            }
        } else {
            rows.push(EffectiveSetting {
                key: "kv_transform",
                value: tx_tag,
                origin: Origin::Derived,
            });
        }
    }
    std::borrow::Cow::Owned(rows)
}

/// `/proc/stat`'s aggregate CPU line as cumulative jiffy counts
/// (`user nice system idle iowait irq softirq steal ...`). The monitor diffs two polls into a
/// utilisation percentage. `None` off Linux, where the figure stays absent rather than wrong.
fn read_cpu_times() -> Option<Vec<u64>> {
    parse_cpu_times(std::fs::read_to_string("/proc/stat").ok()?.lines().next()?)
}

fn parse_cpu_times(line: &str) -> Option<Vec<u64>> {
    let mut fields = line.split_whitespace();
    if fields.next()? != "cpu" {
        return None;
    }
    // Guest and guest_nice are already included in user and nice.
    let times: Vec<u64> = fields
        .take(8)
        .map(|f| f.parse().ok())
        .collect::<Option<_>>()?;
    (times.len() >= 4).then_some(times)
}

/// `/proc/self/io`'s `read_bytes` and `write_bytes`: this process's
/// block-level I/O, which is the model-streaming and download
/// traffic the monitor's disk figure wants. `None` off Linux.
fn read_proc_io() -> Option<(u64, u64)> {
    parse_proc_io(&std::fs::read_to_string("/proc/self/io").ok()?)
}

fn parse_proc_io(text: &str) -> Option<(u64, u64)> {
    let field = |name: &str| -> Option<u64> {
        text.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse().ok())
    };
    Some((field("read_bytes:")?, field("write_bytes:")?))
}

/// The monitor's server-event ring: engine lifecycle, failures and
/// download lines, oldest first, bounded by the state's ring cap.
async fn logs(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    state.log_new_failures();
    (
        [(axum::http::header::CACHE_CONTROL, "no-store")],
        Json(json!({"events": state.events_snapshot()})),
    )
}

async fn models(State(state): State<Arc<AppState>>) -> Json<ModelList> {
    Json(state.models())
}

/// The live speed panel's data: this server's recent request rows, newest first (see `reqlog` for
/// the allowlist and the endpoint filter). Dumb by agreement: no filtering, no aggregation — the
/// panel computes its own medians. GPU telemetry for the monitor. The probe runs `nvidia-smi` as a
/// subprocess. A failed driver tool thus cannot latch the serving backend the way an in-process
/// CUDA query could (the rule /v1/system states). No GPU tool, no rows — `error` says why, with
/// status 200, because the absence is data for the panel, not a request failure.
async fn telemetry(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    if let Some(cached) = state.telemetry_cached() {
        return Json(cached);
    }
    let probed = tokio::task::spawn_blocking(probe_gpus).await;
    let value = match probed {
        Ok(value) => value,
        Err(_) => json!({"gpus": [], "source": "nvidia-smi", "error": "probe task failed"}),
    };
    state.telemetry_store(value.clone());
    Json(value)
}

fn probe_gpus() -> serde_json::Value {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match output {
        Ok(out) if out.status.success() => {
            json!({"gpus": parse_gpu_csv(&String::from_utf8_lossy(&out.stdout)), "source": "nvidia-smi", "error": null})
        }
        Ok(out) => json!({
            "gpus": [],
            "source": "nvidia-smi",
            "error": format!("nvidia-smi exited {}", out.status),
        }),
        Err(error) => json!({
            "gpus": [],
            "source": "nvidia-smi",
            "error": format!("nvidia-smi unavailable: {error}"),
        }),
    }
}

/// One JSON object per GPU line of `nvidia-smi` CSV output. Memory converts MiB to bytes.
/// Unparseable fields stay null, never zero.
fn parse_gpu_csv(text: &str) -> Vec<serde_json::Value> {
    let number = |field: Option<&str>| -> Option<f64> { field?.trim().parse::<f64>().ok() };
    let mib_bytes = |field: Option<&str>| -> Option<u64> {
        number(field).map(|mib| (mib * 1024.0 * 1024.0) as u64)
    };
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let fields: Vec<&str> = line.split(',').collect();
            json!({
                "index": number(fields.first().copied()).map(|v| v as u64),
                "name": fields.get(1).map(|name| name.trim().to_string()),
                "util_percent": number(fields.get(2).copied()),
                "mem_used_bytes": mib_bytes(fields.get(3).copied()),
                "mem_total_bytes": mib_bytes(fields.get(4).copied()),
                "temp_c": number(fields.get(5).copied()),
                "power_w": number(fields.get(6).copied()),
            })
        })
        .collect()
}

async fn recent_requests(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(json!({
        "requests": state.recent_ring().rows_newest_first(),
        "active": state.active_board().rows_oldest_first(),
    }))
}

async fn unknown_route() -> ServerError {
    ServerError::NotFound("route not found".to_string())
}

#[cfg(test)]
mod tests {
    use super::router;
    use crate::sched::worker::EngineState;
    use crate::server::contract::{assert_pointer, assert_schema};
    use crate::server::state::AppState;
    use crate::server::testkit;
    use axum::http::StatusCode;
    use std::sync::{Arc, Mutex};

    fn one_engine_state() -> (Arc<AppState>, crate::sched::worker::Engine) {
        let engine = testkit::engine(Vec::new());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        (
            Arc::new(AppState::new(testkit::API_KEY, vec![entry])),
            engine,
        )
    }

    #[tokio::test]
    async fn missing_bearer_returns_401_error_json() {
        let (state, _engine) = one_engine_state();
        let (status, _headers, body) =
            testkit::send(&router(state), testkit::get("/v1/models", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let body = testkit::json_of(&body);
        assert_schema("Error", &body);
        assert_eq!(body["error"]["code"], "unauthorized");
    }

    /// A state whose start requires no credential: an empty key and `auth_required` false.
    fn keyless_state(script: Vec<Vec<u32>>) -> (Arc<AppState>, crate::sched::worker::Engine) {
        let engine = testkit::engine(script);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        (
            Arc::new(AppState::new("", vec![entry]).with_auth_required(false)),
            engine,
        )
    }

    #[tokio::test]
    async fn a_request_without_a_credential_passes_when_no_key_is_required() {
        let (state, _engine) = keyless_state(Vec::new());
        let (status, _headers, _body) =
            testkit::send(&router(state), testkit::get("/v1/models", None)).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn a_chat_request_without_a_credential_passes_when_no_key_is_required() {
        let (state, _engine) = keyless_state(testkit::script("Pong."));
        let body = br#"{"model":"model-a","messages":[{"role":"user","content":"ping"}]}"#;
        let (status, _headers, reply) = testkit::send(
            &router(state),
            testkit::post_bytes("/v1/chat/completions", None, body.to_vec()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            testkit::json_of(&reply)["choices"][0]["message"]["content"],
            "Pong."
        );
    }

    #[tokio::test]
    async fn a_messages_request_without_a_credential_passes_when_no_key_is_required() {
        let (state, _engine) = keyless_state(testkit::script("Pong."));
        let body =
            br#"{"model":"model-a","max_tokens":16,"messages":[{"role":"user","content":"ping"}]}"#;
        let (status, _headers, reply) = testkit::send(
            &router(state),
            testkit::post_bytes("/v1/messages", None, body.to_vec()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(testkit::json_of(&reply)["content"][0]["text"], "Pong.");
    }

    const CHAT_BODY: &[u8] =
        br#"{"model":"model-a","messages":[{"role":"user","content":"ping"}]}"#;

    #[tokio::test]
    async fn a_keyless_request_from_a_page_on_another_origin_is_refused() {
        use axum::http::HeaderValue;
        for site in ["cross-site", "same-site"] {
            let (state, _engine) = keyless_state(testkit::script("Pong."));
            let mut request = testkit::post_bytes("/v1/chat/completions", None, CHAT_BODY.to_vec());
            request
                .headers_mut()
                .insert("sec-fetch-site", HeaderValue::from_static(site));
            let (status, _headers, reply) = testkit::send(&router(state.clone()), request).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{site}");
            let body = testkit::json_of(&reply);
            assert_schema("Error", &body);
            assert_eq!(body["error"]["code"], "forbidden");
            assert!(state.recent_ring().rows_newest_first().is_empty());
        }
    }

    #[tokio::test]
    async fn a_keyless_cross_site_request_never_reaches_a_worker() {
        use axum::http::HeaderValue;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (state, _engine) = keyless_state(testkit::script("Pong."));
        let contacts = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback worker port");
        let addr = listener.local_addr().expect("worker address").to_string();
        let seen = Arc::clone(&contacts);
        tokio::spawn(async move {
            while let Ok((_stream, _peer)) = listener.accept().await {
                seen.fetch_add(1, Ordering::SeqCst);
            }
        });
        state
            .workers()
            .insert_for_test("w1", "model-w", &addr, "worker-key");
        let mut request = testkit::post_bytes("/v1/chat/completions", None, CHAT_BODY.to_vec());
        request
            .headers_mut()
            .insert("x-engine", HeaderValue::from_static("w1"));
        request
            .headers_mut()
            .insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        let (status, _headers, reply) = testkit::send(&router(state.clone()), request).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(testkit::json_of(&reply)["error"]["code"], "forbidden");
        assert!(state.recent_ring().rows_newest_first().is_empty());
        assert_eq!(contacts.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_keyless_cross_site_messages_request_never_reaches_a_worker() {
        use axum::http::HeaderValue;
        let (state, _engine) = keyless_state(testkit::script("Pong."));
        state
            .workers()
            .insert_for_test("w1", "model-w", "127.0.0.1:1", "worker-key");
        let body =
            br#"{"model":"model-w","max_tokens":16,"messages":[{"role":"user","content":"ping"}]}"#;
        let mut request = testkit::post_bytes("/v1/messages", None, body.to_vec());
        request
            .headers_mut()
            .insert("x-engine", HeaderValue::from_static("w1"));
        request
            .headers_mut()
            .insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        let (status, _headers, reply) = testkit::send(&router(state.clone()), request).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(
            testkit::json_of(&reply)["error"]["type"],
            "permission_error"
        );
        assert!(state.recent_ring().rows_newest_first().is_empty());
    }

    #[tokio::test]
    async fn a_keyless_read_with_a_non_loopback_host_is_refused() {
        use axum::http::HeaderValue;
        let (state, _engine) = keyless_state(Vec::new());
        let mut request = testkit::get("/v1/models", None);
        request
            .headers_mut()
            .insert("host", HeaderValue::from_static("evil.example"));
        request
            .headers_mut()
            .insert("sec-fetch-site", HeaderValue::from_static("same-origin"));
        let (status, _headers, reply) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(testkit::json_of(&reply)["error"]["code"], "forbidden");
    }

    #[tokio::test]
    async fn a_keyless_request_with_a_non_loopback_alias_is_refused() {
        use axum::http::HeaderValue;
        use axum::http::header::{HOST, ORIGIN};
        for (host, origin) in [
            ("evil.example", None),
            ("127.0.0.1:18791", Some("http://evil.example")),
        ] {
            let (state, _engine) = keyless_state(testkit::script("Pong."));
            let mut request = testkit::post_bytes("/v1/chat/completions", None, CHAT_BODY.to_vec());
            request
                .headers_mut()
                .insert("host", HeaderValue::from_static(host));
            request
                .headers_mut()
                .insert("sec-fetch-site", HeaderValue::from_static("same-origin"));
            if let Some(origin) = origin {
                request
                    .headers_mut()
                    .insert(ORIGIN, HeaderValue::from_static(origin));
            }
            let (status, _headers, reply) = testkit::send(&router(state.clone()), request).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{host} {origin:?}");
            assert_eq!(testkit::json_of(&reply)["error"]["code"], "forbidden");
            assert!(state.recent_ring().rows_newest_first().is_empty());
        }
        let (state, _engine) = keyless_state(testkit::script("Pong."));
        let mut request = testkit::post_bytes("/v1/chat/completions", None, CHAT_BODY.to_vec());
        request
            .headers_mut()
            .insert(HOST, HeaderValue::from_static("127.0.0.1:18791"));
        request
            .headers_mut()
            .insert("sec-fetch-site", HeaderValue::from_static("same-origin"));
        request
            .headers_mut()
            .insert(ORIGIN, HeaderValue::from_static("http://127.0.0.1:5173"));
        let (status, _headers, _reply) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn a_keyless_request_from_the_served_page_passes() {
        use axum::http::HeaderValue;
        for site in ["same-origin", "none"] {
            let (state, _engine) = keyless_state(testkit::script("Pong."));
            let mut request = testkit::post_bytes("/v1/chat/completions", None, CHAT_BODY.to_vec());
            request
                .headers_mut()
                .insert("sec-fetch-site", HeaderValue::from_static(site));
            let (status, _headers, reply) = testkit::send(&router(state), request).await;
            assert_eq!(status, StatusCode::OK, "{site}");
            assert_eq!(
                testkit::json_of(&reply)["choices"][0]["message"]["content"],
                "Pong."
            );
        }
    }

    #[tokio::test]
    async fn a_keyless_messages_request_from_a_page_on_another_origin_is_refused() {
        use axum::http::HeaderValue;
        let (state, _engine) = keyless_state(testkit::script("Pong."));
        let body =
            br#"{"model":"model-a","max_tokens":16,"messages":[{"role":"user","content":"ping"}]}"#;
        let mut request = testkit::post_bytes("/v1/messages", None, body.to_vec());
        request
            .headers_mut()
            .insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        let (status, _headers, reply) = testkit::send(&router(state.clone()), request).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let body = testkit::json_of(&reply);
        assert_schema("AnthropicError", &body);
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "permission_error");
        assert!(state.recent_ring().rows_newest_first().is_empty());
    }

    #[tokio::test]
    async fn a_required_key_serves_a_cross_site_request_that_carries_the_key() {
        use axum::http::HeaderValue;
        // The fetch-site rule guards the keyless branch only: a request that carries the bearer
        // has already passed a check no other page can pass.
        let engine = testkit::engine(testkit::script("Pong."));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let mut request = testkit::post_bytes(
            "/v1/chat/completions",
            Some(testkit::API_KEY),
            CHAT_BODY.to_vec(),
        );
        request
            .headers_mut()
            .insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        let (status, _headers, _reply) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn a_loopback_web_session_is_minted_without_a_credential_when_no_key_is_required() {
        use axum::extract::ConnectInfo;
        use axum::http::{HeaderValue, header};
        use std::net::{IpAddr, Ipv4Addr, SocketAddr};

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("index.html"), "<!doctype html>").expect("index");
        let engine = testkit::engine(Vec::new());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(
            AppState::new("", vec![entry])
                .with_auth_required(false)
                .with_web_dir(dir.path().to_path_buf())
                .with_loopback_listener(true),
        );
        // The loopback-peer and same-origin rules stay; only the key exchange is skipped.
        let mut create = testkit::post_bytes("/v1/web-session", None, Vec::new());
        create.extensions_mut().insert(ConnectInfo(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            51234,
        )));
        create
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        create.headers_mut().insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:18791"),
        );
        let (status, headers, _body) = testkit::send(&router(state), create).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(headers.get(header::SET_COOKIE).is_some());
    }

    #[tokio::test]
    async fn a_wrong_bearer_returns_401() {
        let (state, _engine) = one_engine_state();
        let request = testkit::get("/v1/models", Some("sk-wrong"));
        let (status, _headers, _body) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn two_authorization_headers_are_unauthorized() {
        let (state, _engine) = one_engine_state();
        let mut request = testkit::get("/v1/models", Some(testkit::API_KEY));
        request.headers_mut().append(
            axum::http::header::AUTHORIZATION,
            axum::http::HeaderValue::from_str("Bearer sk-other").expect("header value"),
        );
        let (status, _headers, body) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let body = testkit::json_of(&body);
        assert_schema("Error", &body);
        assert_eq!(body["error"]["code"], "unauthorized");
    }

    #[tokio::test]
    async fn public_routes_skip_bearer_check() {
        let (state, _engine) = one_engine_state();
        let app = router(state);
        let (health, _, health_body) = testkit::send(&app, testkit::get("/health", None)).await;
        assert_eq!(health, StatusCode::OK);
        assert_pointer(
            "/paths/~1health/get/responses/200/content/application~1json/schema",
            &testkit::json_of(&health_body),
        );
        assert_eq!(
            testkit::json_of(&health_body)["inference"],
            serde_json::json!({"ready": 1, "not_serviceable": [], "other": 0})
        );
        let (ready, _, ready_body) = testkit::send(&app, testkit::get("/ready", None)).await;
        assert_eq!(ready, StatusCode::OK);
        assert_pointer(
            "/paths/~1ready/get/responses/200/content/application~1json/schema",
            &testkit::json_of(&ready_body),
        );
    }

    #[tokio::test]
    async fn only_health_and_ready_answer_without_the_key() {
        let (state, _engine) = one_engine_state();
        let app = router(state);
        for uri in ["/health", "/ready"] {
            let (status, _headers, _body) = testkit::send(&app, testkit::get(uri, None)).await;
            assert_ne!(status, StatusCode::UNAUTHORIZED, "{uri}");
        }
        for uri in ["/metrics", "/v1/models"] {
            let (status, _headers, _body) = testkit::send(&app, testkit::get(uri, None)).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{uri}");
        }
        let chat = testkit::post_bytes("/v1/chat/completions", None, b"{}".to_vec());
        let (status, _headers, _body) = testkit::send(&app, chat).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn ready_returns_503_without_ready_engine() {
        let broken = testkit::failing_engine();
        let entry = testkit::entry("e1", "model-a", &broken, 4_096);
        testkit::wait_for_state(&entry.handle, EngineState::Error);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let (status, _headers, body) =
            testkit::send(&router(state), testkit::get("/ready", None)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let body = testkit::json_of(&body);
        assert_pointer(
            "/paths/~1ready/get/responses/503/content/application~1json/schema",
            &body,
        );
        assert_eq!(body["error"]["code"], "not_ready");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(message.contains("e1 is error"), "{message}");
        assert!(
            !message.contains("fixture load failure"),
            "the public body shows the failure text: {message}"
        );
    }

    #[tokio::test]
    async fn models_route_lists_models_with_engines() {
        let (state, _engine) = one_engine_state();
        let request = testkit::get("/v1/models", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        assert_pointer(
            "/paths/~1v1~1models/get/responses/200/content/application~1json/schema",
            &body,
        );
        assert_eq!(body["data"][0]["id"], "model-a");
        assert_eq!(body["data"][0]["engines"][0]["id"], "e1");
        assert_eq!(body["data"][0]["engines"][0]["state"], "ready");
    }

    #[tokio::test]
    async fn system_route_reports_process_facts_without_probing_devices() {
        let (state, engine) = one_engine_state();
        let app = router(state);
        let _keep = &engine;
        let (status, _h, _b) = testkit::send(&app, testkit::get("/v1/system", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _h, body) =
            testkit::send(&app, testkit::get("/v1/system", Some(testkit::API_KEY))).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            !String::from_utf8_lossy(&body).contains(testkit::API_KEY),
            "the api key must never appear"
        );
        let body = testkit::json_of(&body);
        assert_pointer(
            "/paths/~1v1~1system/get/responses/200/content/application~1json/schema",
            &body,
        );
        assert_eq!(body["version"], env!("CARGO_PKG_VERSION"));
        // The compiled-in backends this build carries (matching `CompiledBackends::compiled_names`).
        let expected = crate::capability::probe::CompiledBackends::of_this_build().compiled_names();
        assert_eq!(body["backends_compiled"], serde_json::json!(expected));
        assert!(body["host"]["cpu_threads"].as_u64().is_some_and(|n| n >= 1));
        // The rate inputs: present everywhere, populated on Linux.
        assert!(matches!(
            body["host"]["cpu_times"],
            serde_json::Value::Null | serde_json::Value::Array(_)
        ));
        assert!(body["host"]["proc_io"].is_object() || body["host"]["proc_io"].is_null());
        assert_eq!(body["engines"][0]["id"], "e1");
        assert_eq!(body["engines"][0]["family"], "fake");
        assert_eq!(body["engines"][0]["context_limit"], 4_096);
        assert_eq!(body["capabilities"]["sample_trace"], false);
        assert_eq!(body["capabilities"]["supervised_engines"], false);
        // The engine under test is the `fake` family, which scripts its tokens and therefore
        // refuses a constrained request: the capability is reported as absent, not as present.
        assert_eq!(body["capabilities"]["grammar_constrained"], false);
        assert_eq!(body["engines"][0]["capabilities"]["token_scoring"], false);
        assert_eq!(
            body["engines"][0]["capabilities"]["grammar_constrained"],
            false
        );
        assert_eq!(
            body["capabilities"]["launch_families"]["qwen3_6_35b_a3b"]["kv_dtypes"],
            serde_json::json!(["f32", "bf16", "q8"])
        );
        assert_eq!(
            body["capabilities"]["launch_families"][crate::server::config::RAON1_FAMILY]["kv_dtypes"],
            serde_json::json!([])
        );
        assert_eq!(
            body["capabilities"]["launch_families"][crate::server::config::RAON1_FAMILY]["context_limit"],
            true
        );
        assert_eq!(
            body["engines"][0]["sampling_defaults"],
            serde_json::json!({
                "temperature": 0.7,
                "top_p": 1.0,
                "top_k": 0,
                "repetition_penalty": 1.0,
                "sampling_file_extensions": false
            })
        );
        assert_eq!(body["engines"][0]["capabilities"]["prefix_reuse"], false);
        assert_eq!(
            body["engines"][0]["capabilities"]["thinking"],
            serde_json::json!({
                "supported": true,
                "toggleable": true,
                "default": "off",
                "efforts": ["none", "high"]
            })
        );
        assert_eq!(body["engines"][0]["scheduler"]["live"], 0);
        assert_eq!(body["engines"][0]["scheduler"]["admitted"], 0);
        assert!(body["engines"][0].get("expert_placement").is_none());
        // The fake engine publishes no device facts.
        let text = body.to_string();
        assert!(!text.contains("vram") && !text.contains("device"), "{text}");
    }

    #[tokio::test]
    async fn system_reports_grammar_constrained_per_engine_and_for_the_process() {
        // One executor that draws through the sampler (it enforces) beside one that scripts
        // tokens (it does not).
        let enforcing = testkit::logit_engine(258, |_pos, _hist| vec![0.0f32; 258]);
        let scripted = testkit::engine(testkit::script("ok"));
        testkit::wait_for_state(&enforcing.handle(), EngineState::Ready);
        testkit::wait_for_state(&scripted.handle(), EngineState::Ready);
        let app = router(Arc::new(AppState::new(
            testkit::API_KEY,
            vec![
                testkit::entry("e1", "model-a", &enforcing, 4_096),
                testkit::entry("e2", "model-b", &scripted, 4_096),
            ],
        )));
        let (status, _headers, body) =
            testkit::send(&app, testkit::get("/v1/system", Some(testkit::API_KEY))).await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        assert_eq!(
            body["engines"][0]["capabilities"]["grammar_constrained"],
            serde_json::json!(true)
        );
        assert_eq!(
            body["engines"][1]["capabilities"]["grammar_constrained"],
            serde_json::json!(false)
        );
        // The process is constrained only when every engine enforces.
        assert_eq!(
            body["capabilities"]["grammar_constrained"],
            serde_json::json!(false)
        );
    }

    #[tokio::test]
    async fn system_route_carries_the_execution_identity_exactly_when_the_switch_is_on() {
        let (state, engine) = one_engine_state();
        let app = router(state);
        let _keep = &engine;
        let (status, _h, body) =
            testkit::send(&app, testkit::get("/v1/system", Some(testkit::API_KEY))).await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        match crate::family::execution_identity::process_identity() {
            Some(identity) => {
                assert_eq!(body["execution_identity"]["digest"], identity.digest);
                assert_eq!(
                    body["execution_identity"]["profile_digest"],
                    identity.profile_digest
                );
                assert_eq!(
                    body["execution_identity"]["build"]["version"],
                    env!("CARGO_PKG_VERSION")
                );
            }
            None => assert!(body.get("execution_identity").is_none()),
        }
    }

    #[tokio::test]
    async fn system_route_reports_the_retained_effective_settings() {
        use crate::capability::effective::{EffectiveSetting, Origin};
        let engine = testkit::engine(Vec::new());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let rows = vec![EffectiveSetting {
            key: "context_limit",
            value: "32768".to_string(),
            origin: Origin::ConfigFile,
        }];
        let entry = testkit::entry_with_effective("e1", "model-a", &engine, 4_096, rows);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let app = router(state);
        let _keep = &engine;
        let request = testkit::get("/v1/system", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);
        // The rows carry configuration, never credentials.
        assert!(!String::from_utf8_lossy(&body).contains(testkit::API_KEY));
        let body = testkit::json_of(&body);
        assert_pointer(
            "/paths/~1v1~1system/get/responses/200/content/application~1json/schema",
            &body,
        );
        let rows = &body["engines"][0]["settings"];
        assert_eq!(rows.as_array().map(Vec::len), Some(1));
        assert_eq!(rows[0]["key"], "context_limit");
        assert_eq!(rows[0]["value"], "32768");
        assert_eq!(rows[0]["origin"], "config_file");
    }

    /// The sampling row of an engine states which policy read its `generation_config.json`: the
    /// values alone cannot say whether a greedy default came from `do_sample: false` or from a
    /// file `temperature` of 0, and a receipt has to show it.
    #[tokio::test]
    async fn system_route_states_the_sampling_file_extensions_policy_of_each_engine() {
        let engine = testkit::engine(Vec::new());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry_with_extension_defaults(
            "e1",
            "model-a",
            &engine,
            4_096,
            r#"{"do_sample": false, "repetition_penalty": 1.05, "temperature": null}"#,
        );
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let app = router(state);
        let _keep = &engine;
        let request = testkit::get("/v1/system", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        assert_pointer(
            "/paths/~1v1~1system/get/responses/200/content/application~1json/schema",
            &body,
        );
        assert_eq!(
            body["engines"][0]["sampling_defaults"],
            serde_json::json!({
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "repetition_penalty": 1.05,
                "sampling_file_extensions": true
            })
        );
    }

    #[tokio::test]
    async fn system_route_discloses_loaded_kv_dtype_and_transform_without_duplicates() {
        use crate::capability::effective::{EffectiveSetting, Origin};
        use crate::family::kv_format::KvTransformMeta;

        let engine = crate::sched::worker::spawn_engine(8, |_| {
            let mut exec = crate::exec_fake::FakeExecutor::new(vec![], &[2], 100_000);
            exec.kv_dtype = Some("int8-g32".to_owned());
            exec.kv_transform = KvTransformMeta::FWHT_Q8_D128;
            Ok((exec, Default::default()))
        })
        .expect("spawn engine");
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let initial = vec![EffectiveSetting {
            key: "context_limit",
            value: "16384".into(),
            origin: Origin::ConfigFile,
        }];
        let entry = testkit::entry_with_effective("e1", "model-a", &engine, 16_384, initial);
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        let _keep = &engine;
        let (status, _headers, body) =
            testkit::send(&app, testkit::get("/v1/system", Some(testkit::API_KEY))).await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        assert_pointer(
            "/paths/~1v1~1system/get/responses/200/content/application~1json/schema",
            &body,
        );
        let rows = body["engines"][0]["settings"].as_array().expect("settings");
        let find = |k: &str| {
            rows.iter()
                .filter(|r| r["key"] == k)
                .map(|r| r["value"].as_str().unwrap_or_default())
                .collect::<Vec<_>>()
        };
        assert_eq!(find("kv_dtype"), vec!["int8-g32"]);
        let tx = find("kv_transform");
        assert_eq!(tx.len(), 1);
        assert!(
            tx[0].starts_with("fwht128/"),
            "unexpected kv_transform: {tx:?}"
        );

        // Authoritative runtime KV metadata updates stale startup placeholders in-place without
        // duplicating rows, while leaving static rows untouched when runtime disclosure is absent.
        let preset = vec![
            EffectiveSetting {
                key: "kv_dtype",
                value: "f32 (fp16) or q8, chosen from the free card at load".into(),
                origin: Origin::Derived,
            },
            EffectiveSetting {
                key: "kv_transform",
                value: "none".into(),
                origin: Origin::Default,
            },
        ];
        let overlaid = super::effective_settings_with_kv(
            &preset,
            Some("int8-g32"),
            KvTransformMeta::FWHT_Q8_D128,
        );
        assert_eq!(overlaid.len(), 2);
        assert_eq!(overlaid[0].value, "int8-g32");
        assert!(overlaid[1].value.starts_with("fwht128/"));
        let unchanged = super::effective_settings_with_kv(&preset, None, KvTransformMeta::NONE);
        assert_eq!(unchanged.len(), 2);
        assert_eq!(unchanged[0].value, preset[0].value);
        assert_eq!(unchanged[1].value, "none");
    }

    #[tokio::test]
    async fn system_route_publishes_the_loaded_mlx_execution_plan() {
        use crate::{
            exec_fake::FakeExecutor,
            family::mlx_report::{
                MlxDeviceCeiling, MlxExecutionPlan, MlxPrefillMemory, PrefillReason,
            },
            sched::worker::spawn_engine,
        };
        let (gate, wait) = std::sync::mpsc::channel::<()>();
        let engine = spawn_engine(16, move |_| {
            wait.recv().unwrap();
            let mut fake = FakeExecutor::new(Vec::new(), &[testkit::EOS], 32);
            fake.with_mlx_plan(MlxExecutionPlan::new(
                "disk_experts",
                "file-backed fixture",
                16,
                1,
                PrefillReason::Workspace,
                Some(MlxPrefillMemory {
                    prefill_budget_bytes: 2 << 30,
                    remaining_bytes: 128 << 20,
                    device: Some(MlxDeviceCeiling {
                        metal_working_set_bytes: 4 << 30,
                        effective_device_budget_bytes: 2 << 30,
                        configured_device_ceiling_bytes: Some(2 << 30),
                    }),
                    base_charges: [("session_reserve_bytes", 1920 << 20)].into(),
                    workspace: [("expert_staging_bytes", 8 << 20)].into(),
                }),
            ));
            Ok((fake, Default::default()))
        })
        .unwrap();
        let entry = testkit::entry("e1", "model-a", &engine, 4096);
        let app = router(Arc::new(AppState::new(testkit::API_KEY, vec![entry])));
        let query = || testkit::get("/v1/system", Some(testkit::API_KEY));
        let (status, _, bytes) = testkit::send(&app, query()).await;
        assert_eq!(status, StatusCode::OK);
        let loading = testkit::json_of(&bytes);
        assert_eq!(loading["engines"][0]["state"], "loading");
        assert!(loading["engines"][0].get("execution").is_none());
        gate.send(()).unwrap();
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let (status, _, bytes) = testkit::send(&app, query()).await;
        assert_eq!(status, StatusCode::OK);
        let ready = testkit::json_of(&bytes);
        assert_pointer(
            "/paths/~1v1~1system/get/responses/200/content/application~1json/schema",
            &ready,
        );
        let report = &ready["engines"][0]["execution"];
        assert_eq!(report["backend"], "mlx");
        assert_eq!(report["prefill_rows"], 1);
        assert_eq!(report["worker_piece_rows"], 16);
        assert_eq!(report["decisions"][0]["chosen"], "disk_experts");
        assert_eq!(
            report["decisions"][1]["alternatives"][0]["reason"],
            "no supported chunk fits the workspace budget"
        );
        assert_eq!(
            report["memory"]["device"]["effective_device_budget_bytes"],
            2u64 << 30
        );
        assert_eq!(
            report["memory"]["workspace"]["expert_staging_bytes"],
            8 << 20
        );
        assert!(engine.shutdown().failure.is_none());
    }

    #[tokio::test]
    async fn models_route_reports_the_load_failure_to_an_authenticated_client() {
        let broken = testkit::failing_engine();
        let healthy = testkit::engine(Vec::new());
        let entries = vec![
            testkit::entry("e1", "model-a", &broken, 4_096),
            testkit::entry("e2", "model-b", &healthy, 4_096),
        ];
        testkit::wait_for_state(&entries[0].handle, EngineState::Error);
        testkit::wait_for_state(&entries[1].handle, EngineState::Ready);
        let state = Arc::new(AppState::new(testkit::API_KEY, entries));
        let app = router(state);

        // Unauthenticated: the failure cause is not a public surface.
        let (status, _h, body) = testkit::send(&app, testkit::get("/v1/models", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert!(!String::from_utf8_lossy(&body).contains("fixture load failure"));

        let request = testkit::get("/v1/models", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);
        let text = String::from_utf8_lossy(&body).into_owned();
        assert!(
            !text.contains(testkit::API_KEY),
            "the api key must never appear: {text}"
        );
        let body = testkit::json_of(&body);
        assert_pointer(
            "/paths/~1v1~1models/get/responses/200/content/application~1json/schema",
            &body,
        );
        let failed = &body["data"][0]["engines"][0];
        assert_eq!(failed["state"], "error");
        assert_eq!(failed["error"]["code"], "checkpoint_failure");
        assert_eq!(failed["error"]["stage"], "load");
        assert_eq!(failed["error"]["retry"], "after_correction");
        assert!(
            failed["error"]["message"]
                .as_str()
                .expect("message")
                .contains("fixture load failure")
        );
        assert!(failed["error"]["suggestion"].as_str().is_some());
        // The healthy engine's status is neither hidden nor decorated.
        let ready = &body["data"][1]["engines"][0];
        assert_eq!(ready["state"], "ready");
        assert!(ready.get("error").is_none(), "{ready}");
    }

    #[tokio::test]
    async fn telemetry_route_matches_the_contract() {
        let (state, _engine) = one_engine_state();
        // A seeded store serves the route from the cache, so the test never
        // spawns nvidia-smi: no GPU tool, no hung driver, no blocking wait.
        // The unparseable power field stays null, exercising that shape too.
        state.telemetry_store(serde_json::json!({
            "gpus": super::parse_gpu_csv("0, NVIDIA X, 5, 100, 6144, 40, [N/A]\n"),
            "source": "nvidia-smi",
            "error": null,
        }));
        let request = testkit::get("/v1/telemetry", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        assert_schema("Telemetry", &body);
        assert_eq!(body["gpus"].as_array().expect("gpu rows").len(), 1);
    }

    #[tokio::test]
    async fn recent_requests_route_lists_an_empty_ring_at_startup() {
        let (state, _engine) = one_engine_state();
        let request = testkit::get("/v1/recent-requests", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        assert_schema("RecentRequests", &body);
        assert!(body["requests"].as_array().expect("array").is_empty());
        assert!(body["active"].as_array().expect("active array").is_empty());
    }

    #[tokio::test]
    async fn logs_route_lists_the_event_ring_oldest_first() {
        let state = Arc::new(AppState::new(testkit::API_KEY, Vec::new()));
        state.record_event("engine e1 registered");
        state.record_event("engine e1 stopped");
        let app = router(state);
        let (status, _, _) = testkit::send(&app, testkit::get("/v1/logs", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let request = testkit::get("/v1/logs", Some(testkit::API_KEY));
        let (status, headers, body) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[axum::http::header::CACHE_CONTROL], "no-store");
        let body = testkit::json_of(&body);
        assert_schema("Logs", &body);
        let events = body["events"].as_array().expect("events");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["line"], "engine e1 registered");
        assert_eq!(events[1]["line"], "engine e1 stopped");
        assert!(events[0]["ts_ms"].as_u64().is_some());
    }

    #[test]
    fn cpu_times_parse_from_the_aggregate_proc_stat_line() {
        let times = super::parse_cpu_times("cpu  100 20 30 4000 50 0 0 10 55 7").expect("parse");
        assert_eq!(times, vec![100, 20, 30, 4000, 50, 0, 0, 10]);
        assert!(super::parse_cpu_times("cpu 100 1 3").is_none());
        assert!(super::parse_cpu_times("procs_running 3").is_none());
        // A non-numeric jiffy poisons the whole line, not one field.
        assert!(super::parse_cpu_times("cpu 100 x 3").is_none());
    }

    #[test]
    fn proc_io_reads_only_the_two_counter_lines() {
        let pair =
            super::parse_proc_io("rchar: 1\nread_bytes: 4096\nwchar: 2\nwrite_bytes: 8192\n")
                .expect("parse");
        assert_eq!(pair, (4096, 8192));
        assert!(super::parse_proc_io("read_bytes: 4096\n").is_none());
    }

    fn web_state() -> (
        Arc<AppState>,
        crate::sched::worker::Engine,
        std::path::PathBuf,
    ) {
        // One directory per call: the web tests run in parallel in one
        // process, and a shared fixture raced (an index read during
        // another thread's rewrite came back empty).
        let dir = tempfile::tempdir().expect("web dir").keep();
        let assets = dir.join("assets");
        std::fs::create_dir_all(&assets).expect("web dir");
        std::fs::write(dir.join("index.html"), "<html>fifi shell</html>").expect("index");
        std::fs::write(assets.join("app-abc123.js"), "console.log(1)").expect("asset");
        std::fs::write(dir.join("secret.txt"), "not for serving").expect("decoy");
        let engine = testkit::engine(Vec::new());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let state = Arc::new(
            AppState::new(
                testkit::API_KEY,
                vec![testkit::entry("e1", "model-a", &engine, 4_096)],
            )
            .with_web_dir(dir.clone()),
        );
        (state, engine, dir)
    }

    #[tokio::test]
    async fn the_web_shell_and_hashed_assets_are_served_without_a_key() {
        let (state, _engine, _dir) = web_state();
        let app = router(state);
        let (status, headers, body) = testkit::send(&app, testkit::get("/", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(String::from_utf8_lossy(&body), "<html>fifi shell</html>");
        assert_eq!(headers["cache-control"], "no-cache");
        let (status, headers, body) =
            testkit::send(&app, testkit::get("/assets/app-abc123.js", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(String::from_utf8_lossy(&body), "console.log(1)");
        assert!(
            headers["cache-control"]
                .to_str()
                .expect("header")
                .contains("immutable"),
            "{headers:?}"
        );
        // The API behind the shell still demands the key.
        let (status, _h, _b) = testkit::send(&app, testkit::get("/v1/models", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn web_serving_refuses_traversal_and_unlisted_extensions() {
        let (state, _engine, _dir) = web_state();
        let app = router(state);
        for uri in [
            "/assets/../secret.txt",
            "/assets/%2e%2e/secret.txt",
            "/assets/missing.js",
            "/secret.txt",
        ] {
            let (status, _h, body) = testkit::send(&app, testkit::get(uri, None)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
            assert_eq!(
                testkit::json_of(&body)["error"]["code"],
                "not_found",
                "{uri}"
            );
            assert!(
                !String::from_utf8_lossy(&body).contains("not for serving"),
                "{uri}"
            );
        }
    }

    #[tokio::test]
    async fn web_serving_refuses_a_symlink_out_of_the_web_dir() {
        let (state, _engine, dir) = web_state();
        let outside =
            std::env::temp_dir().join(format!("fifi-web-outside-{}.js", std::process::id()));
        std::fs::write(&outside, "secret").expect("outside file");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, dir.join("assets/linked.js")).expect("symlink");
        let app = router(state);
        let (status, _h, body) = testkit::send(&app, testkit::get("/assets/linked.js", None)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(!String::from_utf8_lossy(&body).contains("secret"));
    }

    #[tokio::test]
    async fn without_a_web_dir_the_root_stays_a_json_404() {
        let (state, _engine) = one_engine_state();
        let app = router(state);
        let (status, _h, body) = testkit::send(&app, testkit::get("/", None)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(testkit::json_of(&body)["error"]["code"], "not_found");
        // Without web_dir, /v1/web-session stays 404 too.
        let (status, _h, _b) = testkit::send(
            &app,
            testkit::post_bytes("/v1/web-session", Some(testkit::API_KEY), Vec::new()),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn loopback_web_session_cookie_lifecycle_and_security_boundaries() {
        use axum::extract::ConnectInfo;
        use axum::http::{HeaderValue, header};
        use std::net::{IpAddr, Ipv4Addr, SocketAddr};

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("index.html"), "<!doctype html>").expect("index");
        let engine = testkit::engine(Vec::new());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(
            AppState::new(testkit::API_KEY, vec![entry])
                .with_web_dir(dir.path().to_path_buf())
                .with_loopback_listener(true),
        );
        let app = router(state);

        let loopback_peer = ConnectInfo(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 51234));
        let remote_peer = ConnectInfo(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 9)),
            51234,
        ));

        // Web index carries strict CSP header.
        let (status, headers, _body) = testkit::send(&app, testkit::get("/", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            headers
                .get(header::CONTENT_SECURITY_POLICY)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| {
                    v.contains("script-src 'self'") && v.contains("frame-ancestors 'none'")
                })
        );

        // Non-loopback peer cannot mint a web session.
        let mut remote_post =
            testkit::post_bytes("/v1/web-session", Some(testkit::API_KEY), Vec::new());
        remote_post.extensions_mut().insert(remote_peer);
        remote_post
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        remote_post.headers_mut().insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:18791"),
        );
        let (status, _, _) = testkit::send(&app, remote_post).await;
        assert_eq!(status, StatusCode::FORBIDDEN);

        // Missing Origin on POST /v1/web-session is rejected.
        let mut no_origin =
            testkit::post_bytes("/v1/web-session", Some(testkit::API_KEY), Vec::new());
        no_origin.extensions_mut().insert(loopback_peer);
        no_origin
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        let (status, _, _) = testkit::send(&app, no_origin).await;
        assert_eq!(status, StatusCode::FORBIDDEN);

        // Valid loopback same-origin Bearer exchange mints HttpOnly SameSite=Strict cookie.
        let mut create = testkit::post_bytes("/v1/web-session", Some(testkit::API_KEY), Vec::new());
        create.extensions_mut().insert(loopback_peer);
        create
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        create.headers_mut().insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:18791"),
        );
        let (status, headers, _) = testkit::send(&app, create).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        let set_cookie = headers
            .get(header::SET_COOKIE)
            .and_then(|v| v.to_str().ok())
            .expect("set-cookie");
        assert!(set_cookie.contains("HttpOnly") && set_cookie.contains("SameSite=Strict"));
        let cookie_pair = set_cookie
            .split(';')
            .next()
            .expect("cookie pair")
            .to_string();

        // Cookie authenticates GET /v1/models on loopback same-origin.
        let mut get_models = testkit::get("/v1/models", None);
        get_models.extensions_mut().insert(loopback_peer);
        get_models
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        get_models
            .headers_mut()
            .insert(header::COOKIE, HeaderValue::from_str(&cookie_pair).unwrap());
        let (status, _, _) = testkit::send(&app, get_models).await;
        assert_eq!(status, StatusCode::OK);

        // Cookie is ignored on non-loopback peer.
        let mut remote_cookie = testkit::get("/v1/models", None);
        remote_cookie.extensions_mut().insert(remote_peer);
        remote_cookie
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        remote_cookie
            .headers_mut()
            .insert(header::COOKIE, HeaderValue::from_str(&cookie_pair).unwrap());
        let (status, _, _) = testkit::send(&app, remote_cookie).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        // Cross-site request with valid cookie is rejected with 403.
        let mut cross_site = testkit::get("/v1/models", None);
        cross_site.extensions_mut().insert(loopback_peer);
        cross_site
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        cross_site
            .headers_mut()
            .insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
        cross_site
            .headers_mut()
            .insert(header::COOKIE, HeaderValue::from_str(&cookie_pair).unwrap());
        let (status, _, _) = testkit::send(&app, cross_site).await;
        assert_eq!(status, StatusCode::FORBIDDEN);

        // Explicit bad Bearer header does NOT fall back to a valid cookie.
        let mut bad_bearer = testkit::get("/v1/models", Some("sk-wrong"));
        bad_bearer.extensions_mut().insert(loopback_peer);
        bad_bearer
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        bad_bearer
            .headers_mut()
            .insert(header::COOKIE, HeaderValue::from_str(&cookie_pair).unwrap());
        let (status, _, _) = testkit::send(&app, bad_bearer).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        // DELETE /v1/web-session revokes the session immediately.
        let mut logout = testkit::request("DELETE", "/v1/web-session", None);
        logout.extensions_mut().insert(loopback_peer);
        logout
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        logout.headers_mut().insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:18791"),
        );
        logout
            .headers_mut()
            .insert(header::COOKIE, HeaderValue::from_str(&cookie_pair).unwrap());
        let (status, headers, _) = testkit::send(&app, logout).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(
            headers
                .get(header::SET_COOKIE)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.contains("Max-Age=0"))
        );

        let mut after_logout = testkit::get("/v1/models", None);
        after_logout.extensions_mut().insert(loopback_peer);
        after_logout
            .headers_mut()
            .insert(header::HOST, HeaderValue::from_static("127.0.0.1:18791"));
        after_logout
            .headers_mut()
            .insert(header::COOKIE, HeaderValue::from_str(&cookie_pair).unwrap());
        let (status, _, _) = testkit::send(&app, after_logout).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn a_route_that_the_server_does_not_ship_returns_a_json_404() {
        let (state, _engine) = one_engine_state();
        let app = router(state);
        for uri in ["/v1/sessions", "/nowhere"] {
            let (status, _headers, body) =
                testkit::send(&app, testkit::get(uri, Some(testkit::API_KEY))).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
            assert_eq!(
                testkit::json_of(&body)["error"]["code"],
                "not_found",
                "{uri}"
            );
        }
    }

    #[tokio::test]
    async fn an_unknown_route_answers_404_before_it_asks_for_a_key() {
        let (state, _engine) = one_engine_state();
        let (status, _headers, _body) =
            testkit::send(&router(state), testkit::get("/nowhere", None)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn a_wrong_method_on_a_served_path_returns_the_json_404() {
        let (state, _engine) = one_engine_state();
        let app = router(state);
        for (uri, key) in [
            ("/health", None),
            ("/ready", None),
            ("/v1/models", Some(testkit::API_KEY)),
        ] {
            let (status, _headers, body) =
                testkit::send(&app, testkit::request("POST", uri, key)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
            let body = testkit::json_of(&body);
            assert_schema("Error", &body);
            assert_eq!(body["error"]["code"], "not_found", "{uri}");
        }
    }

    #[tokio::test]
    async fn ready_logs_an_engine_failure_once_even_when_another_engine_is_ready() {
        let broken = testkit::failing_engine();
        let healthy = testkit::engine(Vec::new());
        let entries = vec![
            testkit::entry("e1", "model-a", &broken, 4_096),
            testkit::entry("e2", "model-b", &healthy, 4_096),
        ];
        testkit::wait_for_state(&entries[0].handle, EngineState::Error);
        testkit::wait_for_state(&entries[1].handle, EngineState::Ready);
        let lines = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = lines.clone();
        let state = Arc::new(
            AppState::new(testkit::API_KEY, entries)
                .with_log(move |line| sink.lock().expect("log").push(line.to_string())),
        );
        let app = router(state);
        for _ in 0..2 {
            let (status, _headers, _body) = testkit::send(&app, testkit::get("/ready", None)).await;
            assert_eq!(status, StatusCode::OK);
        }
        let lines = lines.lock().expect("log");
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].starts_with("engine e1 failed: "), "{lines:?}");
        assert!(lines[0].contains("fixture load failure"), "{lines:?}");
    }

    /// Two engines carry different instance identities; the field is present exactly when
    /// `FIFI_ENGINE_IDENTITY` is on, on both engine lists.
    #[tokio::test]
    async fn engine_rows_name_distinct_instances_exactly_when_the_switch_is_on() {
        let first = testkit::engine(Vec::new());
        let second = testkit::engine(Vec::new());
        testkit::wait_for_state(&first.handle(), EngineState::Ready);
        testkit::wait_for_state(&second.handle(), EngineState::Ready);
        let entries = vec![
            testkit::entry("e1", "model-a", &first, 4_096),
            testkit::entry("e2", "model-b", &second, 4_096),
        ];
        let named: Vec<Option<String>> = entries
            .iter()
            .map(|entry| entry.handle.name_instance(&entry.id).instance_id.into())
            .collect();
        let state = Arc::new(AppState::new(testkit::API_KEY, entries));
        let on = crate::family::engine_identity::EngineIdentity::Enabled.on();
        for path in ["/v1/system", "/v1/engines"] {
            let (status, _h, body) = testkit::send(
                &router(state.clone()),
                testkit::get(path, Some(testkit::API_KEY)),
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            let body = testkit::json_of(&body);
            let rows = body["engines"].as_array().expect("engine rows").clone();
            assert_eq!(rows.len(), 2, "{path}");
            for (row, named) in rows.iter().zip(&named) {
                if on {
                    assert_eq!(row["instance_id"].as_str(), named.as_deref(), "{path}");
                } else {
                    assert!(row.get("instance_id").is_none(), "{path}: {row}");
                }
            }
            if on {
                assert_ne!(named[0], named[1], "{path}");
            }
        }
    }

    /// One named engine keeps one identity for its life and a later naming returns the first
    /// record; an engine started after the first is dropped gets a new identity.
    #[tokio::test]
    async fn a_named_engine_keeps_one_identity_and_a_later_engine_gets_another() {
        let first = testkit::engine(Vec::new());
        let named = first.handle().name_instance("e1");
        let again = first.handle().name_instance("e2");
        assert_eq!(again.instance_id, named.instance_id);
        assert_eq!(again.configured_id, "e1");
        assert_eq!(again.sequence, named.sequence);
        let on = crate::family::engine_identity::EngineIdentity::Enabled.on();
        assert_eq!(first.handle().instance().is_some(), on);
        drop(first);
        let second = testkit::engine(Vec::new());
        let later = second.handle().name_instance("e1");
        assert_ne!(later.instance_id, named.instance_id);
        assert!(later.sequence > named.sequence);
    }

    /// The on-path of the two engine lists' production callers, in a child process with the
    /// switch on so no other test's reading of it races.
    #[test]
    fn the_instance_rows_are_named_with_the_switch_on() {
        crate::family::engine_identity::run_test_with_the_switch_on(
            "server::router::tests::engine_rows_name_distinct_instances_exactly_when_the_switch_is_on",
        );
    }

    #[tokio::test]
    async fn engines_list_carries_the_refusal_of_a_failed_engine() {
        let broken = testkit::failing_engine();
        let entry = testkit::entry("e1", "model-a", &broken, 4_096);
        testkit::wait_for_state(&entry.handle, EngineState::Error);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let (status, _headers, body) = testkit::send(
            &router(state),
            testkit::get("/v1/engines", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        let engine = &body["engines"][0];
        assert_eq!(engine["state"], "error");
        assert!(engine.get("load_stage").is_none(), "{engine}");
        assert!(
            engine["error"]["message"]
                .as_str()
                .expect("message")
                .contains("fixture load failure"),
            "{engine}"
        );
    }

    /// What a ready engine serves without is on its row, in the executor's words.
    #[tokio::test]
    async fn engines_list_carries_what_a_ready_engine_serves_without() {
        let degraded = testkit::degraded_engine(
            testkit::script("a"),
            "2 projection groups run from host memory",
        );
        let entry = testkit::entry("e1", "model-a", &degraded, 4_096);
        testkit::wait_for_state(&entry.handle, EngineState::Ready);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let (status, _headers, body) = testkit::send(
            &router(state),
            testkit::get("/v1/engines", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        assert_eq!(
            body["engines"][0]["degradation"], "2 projection groups run from host memory",
            "{body}"
        );
    }

    #[tokio::test]
    async fn every_runtime_route_refuses_a_request_without_the_token() {
        let (state, _engine) = one_engine_state();
        let app = router(state);
        for (method, uri) in [
            ("GET", "/v1/engines"),
            ("POST", "/v1/engines"),
            ("DELETE", "/v1/engines/e1"),
            ("GET", "/v1/hf/search?q=a"),
            ("GET", "/v1/hf/cache"),
            ("DELETE", "/v1/hf/cache?repo=a/b"),
            ("GET", "/v1/hf/tree?repo=a/b"),
            ("GET", "/v1/hf/downloads"),
            ("POST", "/v1/hf/downloads"),
            ("DELETE", "/v1/hf/downloads/1"),
        ] {
            let request = axum::http::Request::builder()
                .method(method)
                .uri(uri)
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from("{}"))
                .expect("request");
            let (status, _headers, _body) = testkit::send(&app, request).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {uri}");
        }
    }

    #[tokio::test]
    async fn engines_list_distinguishes_runtime_added_engines() {
        let (state, _engine) = one_engine_state();
        let late = testkit::engine(Vec::new());
        state.add_engine(testkit::entry("late", "model-b", &late, 1_024), late);
        let (status, _headers, body) = testkit::send(
            &router(state),
            testkit::get("/v1/engines", Some(testkit::API_KEY)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        let engines = body["engines"].as_array().expect("engines array");
        let find = |id: &str| {
            engines
                .iter()
                .find(|entry| entry["id"] == id)
                .unwrap_or_else(|| panic!("engine {id} missing"))
        };
        assert_eq!(find("e1")["runtime_added"], false);
        assert_eq!(find("late")["runtime_added"], true);
        assert!(
            find("e1").get("degradation").is_none(),
            "an engine that serves its whole plan says nothing: {}",
            find("e1")
        );
    }

    /// A derivation that names a family and starts nothing: the answers
    /// under test come from the checks before the start.
    fn derive_family(
        args: &crate::server::model_serve::ModelServeArgs,
        family: &str,
    ) -> Result<crate::server::config::Config, crate::server::StartupError> {
        let text = serde_json::json!({
            "listen": "127.0.0.1:1",
            "api_key_env": "K",
            "engines": [{
                "id": "derived",
                "model_dir": args.model_dir,
                "tokenizer_dir": args.model_dir,
                "family": family,
            }],
        });
        Ok(serde_json::from_value(text).expect("config"))
    }

    fn derive_q36(
        args: &crate::server::model_serve::ModelServeArgs,
    ) -> Result<crate::server::config::Config, crate::server::StartupError> {
        derive_family(args, crate::family::qwen::qwen36::factory::FAMILY)
    }

    #[tokio::test]
    async fn stopping_an_engine_says_when_its_memory_stays_held() {
        let (state, _engine) = one_engine_state();
        let held = testkit::engine(Vec::new());
        let mut entry = testkit::entry("held", "model-b", &held, 1_024);
        entry.family = crate::family::qwen::qwen36::factory::FAMILY.to_string();
        state.add_engine(entry, held);
        let freed = testkit::engine(Vec::new());
        state.add_engine(testkit::entry("freed", "model-c", &freed, 1_024), freed);
        let app = router(state);

        let (_status, _headers, body) =
            testkit::send(&app, testkit::get("/v1/engines", Some(testkit::API_KEY))).await;
        let listed = testkit::json_of(&body);
        let flag = |id: &str| {
            listed["engines"]
                .as_array()
                .expect("engines")
                .iter()
                .find(|entry| entry["id"] == id)
                .map(|entry| entry["memory_held_until_restart"].clone())
        };
        assert_eq!(flag("held"), Some(serde_json::json!(true)));
        assert_eq!(flag("freed"), Some(serde_json::json!(false)));

        let request = testkit::request("DELETE", "/v1/engines/held", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        assert_eq!(body["state"], "stopped");
        assert_eq!(body["memory_released"], false);
        assert_eq!(body["memory_held_until_restart"], true);
        assert_eq!(
            body["note"],
            "stopped; card memory returns when the server process restarts"
        );

        let request = testkit::request("DELETE", "/v1/engines/freed", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);
        let body = testkit::json_of(&body);
        assert_eq!(body["memory_released"], true);
        assert!(body.get("note").is_none(), "{body}");
        assert!(body.get("memory_held_until_restart").is_none(), "{body}");
    }

    #[tokio::test]
    async fn a_serve_after_a_stop_of_a_held_family_is_refused_up_front() {
        let (state, _engine) = one_engine_state();
        let state = Arc::new(
            Arc::try_unwrap(state)
                .ok()
                .expect("sole owner")
                .with_derive(derive_q36),
        );
        let held = testkit::engine(Vec::new());
        let mut entry = testkit::entry("first", "model-b", &held, 1_024);
        entry.family = crate::family::qwen::qwen36::factory::FAMILY.to_string();
        state.add_engine(entry, held);
        let app = router(Arc::clone(&state));

        // Running: one engine of the family per process.
        let (status, _headers, body) = testkit::send(
            &app,
            post_engines(r#"{"model_dir":"/nowhere/model","id":"second"}"#),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let message = testkit::json_of(&body)["error"]["message"]
            .as_str()
            .expect("message")
            .to_string();
        assert!(
            message.contains("engine first already serves it"),
            "{message}"
        );

        let request = testkit::request("DELETE", "/v1/engines/first", Some(testkit::API_KEY));
        let (status, _headers, _body) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);

        // Stopped: the memory is still held, so a serve is refused with the way out.
        let (status, _headers, body) = testkit::send(
            &app,
            post_engines(r#"{"model_dir":"/nowhere/model","id":"third"}"#),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let message = testkit::json_of(&body)["error"]["message"]
            .as_str()
            .expect("message")
            .to_string();
        assert!(
            message.contains("restart the server to free card memory"),
            "{message}"
        );
        assert!(!state.engine_exists("third"));
    }

    #[tokio::test]
    async fn an_engine_id_must_be_one_plain_token_and_the_runtime_set_is_capped() {
        let (state, _engine) = one_engine_state();
        let app = router(Arc::clone(&state));
        for id in ["", "a b", "x/y", "..", ".hidden", &"x".repeat(65), "a\nb"] {
            let body = serde_json::json!({"model_dir": "/m", "id": id}).to_string();
            let (status, _headers, answer) = testkit::send(&app, post_engines(&body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{id:?}");
            let message = testkit::json_of(&answer)["error"]["message"]
                .as_str()
                .expect("message")
                .to_string();
            assert!(message.contains("id must be"), "{id:?}: {message}");
        }
        for index in 0..crate::server::state::MAX_RUNTIME_ENGINES {
            let late = testkit::engine(Vec::new());
            let id = format!("late{index}");
            assert!(
                state
                    .add_engine(testkit::entry(&id, "model-x", &late, 1_024), late)
                    .is_some()
            );
        }
        let (status, _headers, answer) = testkit::send(
            &app,
            post_engines(r#"{"model_dir":"/m","id":"one-too-many"}"#),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let message = testkit::json_of(&answer)["error"]["message"]
            .as_str()
            .expect("message")
            .to_string();
        assert!(
            message.contains("already running; stop one first"),
            "{message}"
        );
        let extra = testkit::engine(Vec::new());
        assert!(
            state
                .add_engine(testkit::entry("over", "model-x", &extra, 1_024), extra)
                .is_none()
        );
    }

    #[tokio::test]
    async fn a_second_stop_during_shutdown_says_so_and_unknown_ids_are_generic() {
        let (state, _engine) = one_engine_state();
        let late = testkit::engine(Vec::new());
        state.add_engine(testkit::entry("busy", "model-b", &late, 1_024), late);
        state.mark_stopping_for_test("busy");
        let app = router(state);
        let request = testkit::request("DELETE", "/v1/engines/busy", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            testkit::json_of(&body)["error"]["message"]
                .as_str()
                .expect("message")
                .contains("is shutting down")
        );
        for id in ["nope", "has%20space"] {
            let request = testkit::request(
                "DELETE",
                &format!("/v1/engines/{id}"),
                Some(testkit::API_KEY),
            );
            let (status, _headers, body) = testkit::send(&app, request).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{id}");
            assert_eq!(
                testkit::json_of(&body)["error"]["message"],
                "no such engine",
                "{id}"
            );
        }
    }

    #[tokio::test]
    async fn deleting_a_boot_engine_is_refused_but_known() {
        let (state, _engine) = one_engine_state();
        let request = testkit::request("DELETE", "/v1/engines/e1", Some(testkit::API_KEY));
        let (status, _headers, body) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let body = testkit::json_of(&body);
        assert_eq!(body["error"]["code"], "bad_request");
        assert!(
            body["error"]["message"]
                .as_str()
                .expect("message")
                .contains("started by the configuration")
        );
    }

    #[tokio::test]
    async fn deleting_an_unknown_engine_is_404() {
        let (state, _engine) = one_engine_state();
        let request = testkit::request("DELETE", "/v1/engines/nope", Some(testkit::API_KEY));
        let (status, _headers, _body) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    fn post_engines(body: &str) -> axum::http::Request<axum::body::Body> {
        axum::http::Request::builder()
            .method("POST")
            .uri("/v1/engines")
            .header(
                axum::http::header::AUTHORIZATION,
                format!("Bearer {}", testkit::API_KEY),
            )
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .expect("request")
    }

    #[tokio::test]
    async fn adding_an_engine_requires_a_model_dir() {
        let (state, _engine) = one_engine_state();
        let (status, _headers, body) =
            testkit::send(&router(state), post_engines(r#"{"model_dir":"  "}"#)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let body = testkit::json_of(&body);
        assert_eq!(body["error"]["code"], "bad_request");
        assert_eq!(body["error"]["message"], "model_dir is required");
    }

    /// The supervised add as one piece: the handler's derivation and the
    /// real spawn. The in-process path takes the engine out of the derived
    /// configuration; the worker's configuration must still carry it.
    #[tokio::test]
    async fn a_supervised_add_hands_the_worker_its_engine() {
        if !crate::test_support::enter_without_host_ledger(
            "server::router::tests::a_supervised_add_hands_the_worker_its_engine",
        ) {
            return;
        }
        let scratch = std::env::temp_dir();
        let tag = format!("fifi-supervised-add-{}", std::process::id());
        let model_dir = scratch.join(&tag);
        std::fs::create_dir_all(&model_dir).expect("model directory");
        // Nothing listens there: the front keeps the worker `starting`.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .expect("a free port")
            .local_addr()
            .expect("address")
            .port();
        let script = scratch.join(format!("{tag}.sh"));
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\n\
                 echo \"fifisrv listening on 127.0.0.1:{port}\"\n\
                 exec sleep 60\n"
            ),
        )
        .expect("the stand-in worker");
        assert!(
            std::process::Command::new("chmod")
                .arg("+x")
                .arg(&script)
                .status()
                .expect("chmod")
                .success()
        );
        let engine = testkit::engine(testkit::script("unused"));
        let entry = testkit::entry("boot", "fake-model", &engine, 128);
        let family = crate::family::qwen::flash_next::factory::FAMILY;
        let state = Arc::new(
            AppState::new(testkit::API_KEY, vec![entry]).with_worker_binary(script.clone()),
        );
        state.set_supervised_engines(true);
        let body = serde_json::json!({ "id": "flash", "family": family, "model_dir": model_dir });
        let (status, _headers, bytes) =
            testkit::send(&router(Arc::clone(&state)), post_engines(&body.to_string())).await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(testkit::json_of(&bytes)["supervised"], true);

        let config_path = scratch.join(format!("fifi-worker-{}-flash.json", std::process::id()));
        let written = crate::server::config::Config::from_file(&config_path)
            .expect("the worker's configuration file");
        let engine = &written.engines[0];
        assert_eq!(engine.family, family);
        assert!(
            engine.model_dir.ends_with(&tag),
            "{}",
            engine.model_dir.display()
        );

        let request = testkit::request("DELETE", "/v1/engines/flash", Some(testkit::API_KEY));
        let (status, _headers, _body) = testkit::send(&router(state), request).await;
        assert_eq!(status, StatusCode::OK);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while config_path.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "the configuration file outlived the worker"
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        let _ = std::fs::remove_file(&script);
        let _ = std::fs::remove_dir(&model_dir);
    }

    #[tokio::test]
    async fn adding_an_engine_from_a_missing_directory_carries_the_cli_error_without_the_path() {
        let (state, _engine) = one_engine_state();
        let (status, _headers, body) = testkit::send(
            &router(state),
            post_engines(r#"{"model_dir":"no-such-dir-anywhere/models"}"#),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let body = testkit::json_of(&body);
        assert_eq!(body["error"]["code"], "bad_request");
        let message = body["error"]["message"].as_str().expect("message");
        assert!(!message.contains("no-such-dir-anywhere"), "{message}");
        assert!(message.contains("<model_dir>"), "{message}");
    }
}

#[cfg(test)]
mod telemetry_tests {
    use super::parse_gpu_csv;

    #[test]
    fn gpu_csv_rows_parse_with_mib_converted_to_bytes() {
        let rows = parse_gpu_csv(
            "0, NVIDIA GeForce RTX 3090, 39, 1009, 24576, 55, 114.05\n1, Fake GPU, 0, 0, 8192, 30, 12.5\n",
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["name"], "NVIDIA GeForce RTX 3090");
        assert_eq!(rows[0]["util_percent"], 39.0);
        assert_eq!(rows[0]["mem_total_bytes"], 24576_u64 * 1024 * 1024);
        assert_eq!(rows[1]["temp_c"], 30.0);
    }

    #[test]
    fn gpu_csv_unparseable_fields_stay_null() {
        let rows = parse_gpu_csv("0, GPU, N/A, N/A, N/A, N/A, N/A\n\n");
        assert_eq!(rows.len(), 1);
        assert!(rows[0]["util_percent"].is_null());
        assert!(rows[0]["mem_used_bytes"].is_null());
    }
}
