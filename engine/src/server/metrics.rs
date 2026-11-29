//! Prometheus text-format metrics exposition (`GET /metrics`).
//!
//! Renders per-engine scheduler counters, live/queued job gauges, and
//! admission/preemption totals in Prometheus exposition format 0.0.4.
//! The route sits behind the router's bearer authentication layer and never
//! includes credentials or request content.

use std::fmt::Write as _;
use std::sync::Arc;

use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};

use super::state::AppState;
use super::wire::state_name;
use crate::sched::worker::{EngineMetricsSnapshot, EngineState};

/// Content type for Prometheus text exposition format 0.0.4.
pub(crate) const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

struct EngineRow {
    id: String,
    model: String,
    snapshot: EngineMetricsSnapshot,
}

/// Escapes a Prometheus label value according to the text exposition specification.
fn escape_label(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

fn labels(engine: &str, model: &str) -> String {
    format!(
        "engine=\"{}\",model=\"{}\"",
        escape_label(engine),
        escape_label(model)
    )
}

fn write_family(
    out: &mut String,
    name: &str,
    help: &str,
    kind: &str,
    rows: &[EngineRow],
    value: impl Fn(&EngineMetricsSnapshot) -> u64,
) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
    for row in rows {
        let _ = writeln!(
            out,
            "{name}{{{}}} {}",
            labels(&row.id, &row.model),
            value(&row.snapshot)
        );
    }
}

/// Renders the current process metrics in Prometheus text exposition format.
pub(crate) fn render_metrics(state: &AppState) -> String {
    let rows: Vec<EngineRow> = state
        .entries()
        .into_iter()
        .map(|entry| EngineRow {
            id: entry.id.clone(),
            model: entry.model.clone(),
            snapshot: entry.handle.metrics_snapshot(),
        })
        .collect();

    let mut out = String::with_capacity(2048);

    let _ = writeln!(
        out,
        "# HELP fifi_engine_ready Whether an engine is currently able to serve requests (1=ready or busy, 0=otherwise)."
    );
    let _ = writeln!(out, "# TYPE fifi_engine_ready gauge");
    for row in &rows {
        let ready = u64::from(matches!(
            row.snapshot.state,
            EngineState::Ready | EngineState::Busy
        ));
        let _ = writeln!(
            out,
            "fifi_engine_ready{{{},state=\"{}\"}} {ready}",
            labels(&row.id, &row.model),
            state_name(row.snapshot.state)
        );
    }

    write_family(
        &mut out,
        "fifi_engine_live_jobs",
        "Currently active jobs executing on the engine worker.",
        "gauge",
        &rows,
        |s| s.live as u64,
    );
    write_family(
        &mut out,
        "fifi_engine_queued_jobs",
        "Jobs waiting in the engine submission queue or deferred on capacity.",
        "gauge",
        &rows,
        |s| s.queued as u64,
    );
    write_family(
        &mut out,
        "fifi_sched_ticks_total",
        "Batch scheduler ticks that reached the decode phase.",
        "counter",
        &rows,
        |s| s.ticks.ticks,
    );
    write_family(
        &mut out,
        "fifi_sched_windows_total",
        "Decode windows submitted to the executor.",
        "counter",
        &rows,
        |s| s.ticks.windows,
    );
    write_family(
        &mut out,
        "fifi_sched_decode_rows_total",
        "Total decode rows executed across all windows.",
        "counter",
        &rows,
        |s| s.ticks.decode_rows,
    );
    write_family(
        &mut out,
        "fifi_sched_prefill_rows_total",
        "Total prompt prefill rows fed by the scheduler.",
        "counter",
        &rows,
        |s| s.ticks.prefill_rows,
    );
    write_family(
        &mut out,
        "fifi_sched_max_window",
        "Widest decode window observed since engine startup.",
        "gauge",
        &rows,
        |s| s.ticks.max_window,
    );
    write_family(
        &mut out,
        "fifi_sched_executor_ns_total",
        "Cumulative nanoseconds spent inside executor calls.",
        "counter",
        &rows,
        |s| s.ticks.executor_ns,
    );
    write_family(
        &mut out,
        "fifi_sched_host_ns_total",
        "Cumulative nanoseconds spent on host scheduler bookkeeping.",
        "counter",
        &rows,
        |s| s.ticks.host_ns,
    );
    write_family(
        &mut out,
        "fifi_sched_sessions_created_total",
        "Executor sessions allocated for the batch worker pool.",
        "counter",
        &rows,
        |s| s.ticks.sessions_created,
    );
    write_family(
        &mut out,
        "fifi_sched_sessions_reused_total",
        "Jobs served by a reused pooled executor session.",
        "counter",
        &rows,
        |s| s.ticks.sessions_reused,
    );
    write_family(
        &mut out,
        "fifi_sched_sessions_trimmed_total",
        "Pooled executor sessions released after idling.",
        "counter",
        &rows,
        |s| s.ticks.sessions_trimmed,
    );
    write_family(
        &mut out,
        "fifi_sched_sessions_dropped_total",
        "Finished executor sessions dropped immediately without pooling.",
        "counter",
        &rows,
        |s| s.ticks.sessions_dropped,
    );
    write_family(
        &mut out,
        "fifi_sched_admitted_total",
        "Jobs admitted onto the engine worker.",
        "counter",
        &rows,
        |s| s.admission.admitted,
    );
    write_family(
        &mut out,
        "fifi_sched_deferred_total",
        "Jobs deferred pending KV or session capacity.",
        "counter",
        &rows,
        |s| s.admission.deferred,
    );
    write_family(
        &mut out,
        "fifi_sched_rejected_total",
        "Jobs rejected on admission or capacity limits.",
        "counter",
        &rows,
        |s| s.admission.rejected,
    );
    write_family(
        &mut out,
        "fifi_sched_preempted_recompute_total",
        "Sequences preempted with recompute recovery.",
        "counter",
        &rows,
        |s| s.admission.preempted_recompute,
    );
    write_family(
        &mut out,
        "fifi_sched_preempted_swap_total",
        "Sequences preempted with host swap recovery.",
        "counter",
        &rows,
        |s| s.admission.preempted_swap,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_mode",
        "SLO controller mode (0=off, 1=observe, 2=enforce, 3=auto).",
        "gauge",
        &rows,
        |s| s.slo.mode,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_enforcing_active",
        "Whether SLO HTTP 503 admission enforcement is currently active (1=enforcing, 0=observing/off).",
        "gauge",
        &rows,
        |s| s.slo.enforcing_active,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_auto_transitions_total",
        "Total Observing<->Enforcing transitions in dynamic auto SLO mode.",
        "counter",
        &rows,
        |s| s.slo.auto_transitions,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_config_generation",
        "Monotonic SLO configuration generation counter.",
        "gauge",
        &rows,
        |s| s.slo.config_generation,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_rejected_ingress_total",
        "Jobs rejected at ingress by opt-in SLO admission control.",
        "counter",
        &rows,
        |s| s.slo.rejected_ingress,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_rejected_deadline_total",
        "Jobs expired at queue head before GPU admission by SLO deadline control.",
        "counter",
        &rows,
        |s| s.slo.rejected_deadline,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_shadow_would_reject_total",
        "Jobs that would have been rejected under observe-only SLO tracking.",
        "counter",
        &rows,
        |s| s.slo.shadow_would_reject,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_pending_prefill_tokens",
        "Reserved prompt tokens currently awaiting prefill across queued and live jobs.",
        "gauge",
        &rows,
        |s| s.slo.pending_prefill_tokens,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_active_decode_sessions",
        "Tracked in-flight sessions currently in the decode phase.",
        "gauge",
        &rows,
        |s| s.slo.active_decode_sessions,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_predicted_queue_wait_ms",
        "Predicted slot-availability queue wait (ms) for a new arrival.",
        "gauge",
        &rows,
        |s| s.slo.predicted_queue_wait_ms,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_est_prefill_tok_per_s",
        "EWMA prefill throughput estimate (tokens/s) used by SLO admission.",
        "gauge",
        &rows,
        |s| s.slo.est_prefill_tok_per_s,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_adaptive_chunk_tokens",
        "Active adaptive prefill chunk cap in tokens (0 when normal/unchunked).",
        "gauge",
        &rows,
        |s| s.slo.adaptive_chunk_tokens,
    );
    write_family(
        &mut out,
        "fifi_sched_slo_adaptive_chunk_transitions_total",
        "Total adaptive prefill chunk policy transitions and retunes.",
        "counter",
        &rows,
        |s| s.slo.adaptive_chunk_transitions,
    );

    out
}

/// `GET /metrics` — authenticated Prometheus metrics scrape endpoint.
pub(crate) async fn get_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = render_metrics(&state);
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, PROMETHEUS_CONTENT_TYPE),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched::worker::EngineState;
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit;
    use axum::http::{StatusCode, header};
    use serde_json::json;

    #[test]
    fn label_escaping_handles_quotes_backslashes_and_newlines() {
        assert_eq!(escape_label("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    }

    #[tokio::test]
    async fn metrics_route_requires_auth_and_renders_prometheus_counters() {
        let engine = testkit::engine(testkit::script("ok"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let app = router(state);

        // Unauthenticated scrape is rejected.
        let (status, _headers, _body) = testkit::send(&app, testkit::get("/metrics", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        // Run one completion so admitted counter advances.
        let req = testkit::post_json(
            "/v1/chat/completions",
            &json!({"model": "model-a", "messages": [{"role": "user", "content": "hi"}]}),
        );
        let (status, _h, _b) = testkit::send(&app, req).await;
        assert_eq!(status, StatusCode::OK);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);

        // Authenticated scrape succeeds with Prometheus 0.0.4 text format.
        let (status, headers, body) =
            testkit::send(&app, testkit::get("/metrics", Some(testkit::API_KEY))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some(PROMETHEUS_CONTENT_TYPE)
        );
        assert_eq!(
            headers
                .get(header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("no-store")
        );
        let text = String::from_utf8(body.to_vec()).expect("utf8 metrics");
        assert!(
            !text.contains(testkit::API_KEY),
            "metrics must never expose credentials"
        );
        for expected in [
            "# TYPE fifi_engine_ready gauge",
            "fifi_engine_ready{engine=\"e1\",model=\"model-a\",state=\"ready\"} 1",
            "fifi_engine_live_jobs{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_engine_queued_jobs{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_ticks_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_windows_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_decode_rows_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_prefill_rows_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_max_window{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_executor_ns_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_host_ns_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_sessions_created_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_sessions_reused_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_sessions_trimmed_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_sessions_dropped_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_admitted_total{engine=\"e1\",model=\"model-a\"} 1",
            "fifi_sched_deferred_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_rejected_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_preempted_recompute_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_preempted_swap_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_slo_mode{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_slo_enforcing_active{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_slo_auto_transitions_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_slo_config_generation{engine=\"e1\",model=\"model-a\"} 1",
            "fifi_sched_slo_shadow_would_reject_total{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_slo_active_decode_sessions{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_slo_predicted_queue_wait_ms{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_slo_adaptive_chunk_tokens{engine=\"e1\",model=\"model-a\"} 0",
            "fifi_sched_slo_adaptive_chunk_transitions_total{engine=\"e1\",model=\"model-a\"} 0",
        ] {
            assert!(text.contains(expected), "missing `{expected}` in:\n{text}");
        }
    }
}
