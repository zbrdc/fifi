//! Operator-only per-`(layer, expert)` MoE routing-heat snapshot API (`GET /v1/engines/{id}/moe-heat`).
//!
//! Mounted behind `require_auth` and `ensure_no_store` outside `proxy_to_worker`, and decoupled
//! from `FIFI_CASSETTES`. High-cardinality histograms never enter Prometheus `/metrics`.

use std::sync::Arc;

use axum::Json;
use axum::extract::{Extension, Path as UrlPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use super::auth::TenantId;
use super::cassettes::{err_response, find_local_engine_for, require_operator_for};
use super::state::AppState;
use crate::sched::worker::SubmitError;

fn map_submit_error(err: SubmitError) -> Response {
    match err {
        SubmitError::NativeFailed => err_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "engine failed natively before reading routing heat",
        ),
        SubmitError::LoadFailed => err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine failed to load and cannot report routing heat",
        ),
        SubmitError::Unavailable => err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine is unavailable for routing-heat snapshots",
        ),
        SubmitError::QueueFull
        | SubmitError::SloOverloaded(_)
        | SubmitError::InsufficientCapacity { .. } => err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine queue is overloaded; retry routing-heat snapshot",
        ),
    }
}

/// `GET /v1/engines/{id}/moe-heat`: export cumulative per-`(layer, expert)` routing counts.
pub(crate) async fn snapshot_engine(
    State(state): State<Arc<AppState>>,
    UrlPath(engine_id): UrlPath<String>,
    tenant: Option<Extension<TenantId>>,
) -> Response {
    if let Err(resp) = require_operator_for(tenant.as_deref(), "routing-heat snapshots") {
        return *resp;
    }
    let entry = match find_local_engine_for(&state, &engine_id, "routing-heat snapshots") {
        Ok(entry) => entry,
        Err(resp) => return *resp,
    };
    let rx = match entry.handle.moe_heat_snapshot() {
        Ok(rx) => rx,
        Err(err) => return map_submit_error(err),
    };
    let snapshot = match rx.await {
        Ok(Some(snapshot)) => snapshot,
        Ok(None) => {
            return err_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "routing-heat telemetry is inactive on this engine (set FIFI_MOE_HEAT_TELEMETRY=exact|gpu|compare on a routed MoE model)",
            );
        }
        Err(_) => {
            return err_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "engine stopped before returning routing-heat snapshot",
            );
        }
    };
    Json(json!({
        "engine": entry.id,
        "model": entry.model,
        "layers": snapshot.layers,
        "experts_per_layer": snapshot.experts_per_layer,
        "layer_map": snapshot.layer_map,
        "decode_counts": snapshot.decode_counts,
        "prefill_counts": snapshot.prefill_counts,
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::body::{Body, to_bytes};
    use axum::http::{Method, Request, StatusCode, header};
    use serde_json::Value;
    use tower::ServiceExt as _;

    use crate::exec_fake::FakeExecutor;
    use crate::family::mem::moe_heat::MoeHeatCountsSnapshot;
    use crate::sched::worker::{EngineState, spawn_engine};
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;

    fn get_req(uri: &str, token: Option<&str>) -> Request<Body> {
        let mut builder = Request::builder().method(Method::GET).uri(uri);
        if let Some(token) = token {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        builder.body(Body::empty()).expect("request")
    }

    fn assert_no_store(headers: &axum::http::HeaderMap) {
        assert_eq!(
            headers
                .get(header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("no-store")
        );
    }

    fn spawn_heat_engine(
        max_seqs: usize,
        snapshot: Option<MoeHeatCountsSnapshot>,
    ) -> crate::sched::worker::Engine {
        spawn_engine(512, move |_| {
            let mut exec = FakeExecutor::new(testkit::script("ok"), &[testkit::EOS], 100_000);
            exec.with_max_seqs(max_seqs);
            if let Some(snap) = snapshot {
                exec.with_moe_heat_counts(snap);
            }
            Ok((exec, Default::default()))
        })
        .expect("spawn engine")
    }

    fn sample_snapshot() -> MoeHeatCountsSnapshot {
        MoeHeatCountsSnapshot::from_slices(
            vec![1, 3],
            4,
            &[10, 2, 0, 5, 1, 8, 3, 0],
            &[4, 1, 0, 2, 0, 3, 1, 0],
        )
        .expect("sample snapshot")
    }

    #[tokio::test]
    async fn moe_heat_route_enforces_auth_rbac_and_inactive_503() {
        let engine = spawn_heat_engine(1, None);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(
            AppState::new(testkit::API_KEY, vec![entry])
                .with_tenant_keys(vec![("alpha".to_string(), "sk-tenant-alpha".to_string())]),
        );
        let app = router(state);

        // Unauthenticated -> 401 + no-store.
        let resp = app
            .clone()
            .oneshot(get_req("/v1/engines/e1/moe-heat", None))
            .await
            .expect("response");
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert_no_store(resp.headers());

        // Non-default tenant key -> 403 + no-store.
        let resp = app
            .clone()
            .oneshot(get_req("/v1/engines/e1/moe-heat", Some("sk-tenant-alpha")))
            .await
            .expect("response");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert_no_store(resp.headers());

        // Unknown engine -> 404 + no-store.
        let resp = app
            .clone()
            .oneshot(get_req(
                "/v1/engines/missing/moe-heat",
                Some(testkit::API_KEY),
            ))
            .await
            .expect("response");
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        assert_no_store(resp.headers());

        // Inactive telemetry -> 503 + no-store (even with FIFI_CASSETTES disabled).
        let resp = app
            .oneshot(get_req("/v1/engines/e1/moe-heat", Some(testkit::API_KEY)))
            .await
            .expect("response");
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_no_store(resp.headers());

        engine.shutdown();
    }

    #[tokio::test]
    async fn moe_heat_route_returns_snapshot_on_serial_and_batch_workers() {
        for max_seqs in [1usize, 2usize] {
            let expected = sample_snapshot();
            let engine = spawn_heat_engine(max_seqs, Some(expected.clone()));
            testkit::wait_for_state(&engine.handle(), EngineState::Ready);
            let entry = testkit::entry("e1", "model-a", &engine, 4_096);
            let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
            assert!(!state.cassettes_enabled());
            let app = router(state);

            let resp = app
                .oneshot(get_req("/v1/engines/e1/moe-heat", Some(testkit::API_KEY)))
                .await
                .expect("response");
            assert_eq!(resp.status(), StatusCode::OK, "max_seqs={max_seqs}");
            assert_no_store(resp.headers());

            let raw = to_bytes(resp.into_body(), 16 * 1024).await.expect("body");
            let body: Value = serde_json::from_slice(&raw).expect("json");
            assert_eq!(body["engine"], "e1");
            assert_eq!(body["model"], "model-a");
            assert_eq!(body["layers"], 2);
            assert_eq!(body["experts_per_layer"], 4);
            assert_eq!(body["layer_map"], serde_json::json!([1, 3]));
            assert_eq!(
                body["decode_counts"],
                serde_json::json!(expected.decode_counts)
            );
            assert_eq!(
                body["prefill_counts"],
                serde_json::json!(expected.prefill_counts)
            );

            engine.shutdown();
        }
    }
}
