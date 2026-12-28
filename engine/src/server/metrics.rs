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
use crate::capability::nvml::{GpuIdentity, NvmlTelemetrySnapshot};
use crate::sched::worker::{EngineMetricsSnapshot, EngineState};

/// Content type for Prometheus text exposition format 0.0.4.
pub(crate) const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

struct EngineRow {
    id: String,
    model: String,
    snapshot: EngineMetricsSnapshot,
    kv_transform: crate::family::kv_format::KvTransformMeta,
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
            kv_transform: entry.handle.kv_transform(),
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
    if rows.iter().any(|row| {
        row.snapshot.ticks.coalesced_followers > 0
            || row.snapshot.ticks.coalesced_leader_fallbacks > 0
    }) {
        write_family(
            &mut out,
            "fifi_sched_coalesced_followers_total",
            "Follower jobs that restored a prefix checkpointed by an in-flight cold leader.",
            "counter",
            &rows,
            |s| s.ticks.coalesced_followers,
        );
        write_family(
            &mut out,
            "fifi_sched_coalesced_tokens_saved_total",
            "Prompt tokens restored by in-flight coalesced followers instead of redundantly prefilled.",
            "counter",
            &rows,
            |s| s.ticks.coalesced_tokens_saved,
        );
        write_family(
            &mut out,
            "fifi_sched_coalesced_leader_fallbacks_total",
            "Coalesced followers released early because their leader cancelled, failed, retried, or skipped saving.",
            "counter",
            &rows,
            |s| s.ticks.coalesced_leader_fallbacks,
        );
    }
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

    render_dormant_metrics(&mut out, &rows);
    render_moe_heat_metrics(&mut out, &rows);
    render_moe_evict_metrics(&mut out, &rows);
    if rows.iter().any(|r| {
        r.snapshot
            .session_park
            .is_some_and(|sp| sp.armed || sp.any_nonzero())
    }) {
        render_session_park_metrics(&mut out, &rows);
    }
    render_kv_transform_metrics(&mut out, &rows);
    render_resource_ledger_metrics(&mut out, &rows);
    write_decision_metrics(&mut out, &rows);

    if let Some(nvml) = state.nvml_telemetry() {
        render_nvml_metrics(&mut out, &nvml.snapshot());
    }

    out
}

fn write_decision_metrics(out: &mut String, rows: &[EngineRow]) {
    let armed: Vec<&EngineRow> = rows
        .iter()
        .filter(|r| r.snapshot.decision.is_some())
        .collect();
    if armed.is_empty() {
        return;
    }
    let emit =
        |out: &mut String,
         name: &str,
         help: &str,
         kind: &str,
         value: fn(&crate::sched::decision_sched::DecisionMetricsSnapshot) -> u64| {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} {kind}");
            for row in &armed {
                let d = row.snapshot.decision.as_ref().expect("filtered");
                let _ = writeln!(
                    out,
                    "{name}{{{}}} {}",
                    labels(&row.id, &row.model),
                    value(d)
                );
            }
        };
    emit(
        out,
        "fifi_decision_requests_total",
        "Total decision jobs processed by the engine worker.",
        "counter",
        |d| d.requests_total,
    );
    emit(
        out,
        "fifi_decision_succeeded_total",
        "Decision jobs that completed successfully.",
        "counter",
        |d| d.succeeded_total,
    );
    emit(
        out,
        "fifi_decision_failed_total",
        "Decision jobs that failed with an error.",
        "counter",
        |d| d.failed_total,
    );
    emit(
        out,
        "fifi_decision_cancelled_total",
        "Decision jobs cancelled before or during execution.",
        "counter",
        |d| d.cancelled_total,
    );
    emit(
        out,
        "fifi_decision_questions_total",
        "Total questions across completed decision jobs.",
        "counter",
        |d| d.questions_total,
    );
    emit(
        out,
        "fifi_decision_prompt_tokens_total",
        "Total prompt tokens processed across succeeded decision jobs.",
        "counter",
        |d| d.prompt_tokens_total,
    );
    emit(
        out,
        "fifi_decision_exec_ns_total",
        "Cumulative decision executor runtime in nanoseconds.",
        "counter",
        |d| d.exec_ns_total,
    );
    emit(
        out,
        "fifi_decision_queue_wait_ns_total",
        "Cumulative decision queue wait time in nanoseconds.",
        "counter",
        |d| d.queue_wait_ns_total,
    );
    emit(
        out,
        "fifi_decision_max_exec_ns",
        "Maximum single-job decision executor runtime in nanoseconds.",
        "gauge",
        |d| d.max_exec_ns,
    );
    emit(
        out,
        "fifi_decision_max_queue_wait_ns",
        "Maximum single-job decision queue wait time in nanoseconds.",
        "gauge",
        |d| d.max_queue_wait_ns,
    );
    emit(
        out,
        "fifi_decision_queue_depth_max",
        "High-water mark of engine queue depth observed when submitting a decision job.",
        "gauge",
        |d| d.queue_depth_max,
    );
    emit(
        out,
        "fifi_decision_burst_reorders_total",
        "Decision jobs selected ahead of the FIFO head by burst scheduling.",
        "counter",
        |d| d.burst_reorders_total,
    );
    emit(
        out,
        "fifi_decision_burst_starvation_promotions_total",
        "Aged decision jobs promoted ahead of shorter jobs at the starvation cap.",
        "counter",
        |d| d.burst_starvation_promotions_total,
    );
    emit(
        out,
        "fifi_decision_burst_sched_enabled",
        "Whether FIFI_DECISION_BURST_SCHED is enabled on this engine (1=on, 0=off).",
        "gauge",
        |d| u64::from(d.burst_sched_enabled),
    );
}

fn write_dormant_family(
    out: &mut String,
    name: &str,
    help: &str,
    kind: &str,
    rows: &[&EngineRow],
    value: impl Fn(&crate::sched::job::DormantReport) -> u64,
) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
    for row in rows {
        if let Some(d) = row.snapshot.dormant.as_ref() {
            let _ = writeln!(
                out,
                "{name}{{{},mode=\"{}\"}} {}",
                labels(&row.id, &row.model),
                escape_label(d.mode),
                value(d)
            );
        }
    }
}

fn render_dormant_metrics(out: &mut String, rows: &[EngineRow]) {
    let armed: Vec<&EngineRow> = rows
        .iter()
        .filter(|r| r.snapshot.dormant.is_some())
        .collect();
    if armed.is_empty() {
        return;
    }
    write_dormant_family(
        out,
        "fifi_dormant_hot_kv_bytes",
        "Current hot resident KV bytes tracked across active sessions.",
        "gauge",
        &armed,
        |d| d.hot_kv_bytes,
    );
    write_dormant_family(
        out,
        "fifi_dormant_dense_kv_bytes",
        "Full dense KV plane byte budget for one ceiling-sized session.",
        "gauge",
        &armed,
        |d| d.dense_kv_bytes,
    );
    write_dormant_family(
        out,
        "fifi_dormant_peak_park_bytes",
        "Peak host RAM ParkStore bytes occupied across all layers.",
        "gauge",
        &armed,
        |d| d.peak_park_bytes,
    );
    write_dormant_family(
        out,
        "fifi_dormant_nvme_write_bytes_total",
        "Cumulative KV block bytes spilled to local NVMe.",
        "counter",
        &armed,
        |d| d.nvme_write_bytes,
    );
    write_dormant_family(
        out,
        "fifi_dormant_nvme_read_bytes_total",
        "Cumulative KV block bytes recalled from local NVMe.",
        "counter",
        &armed,
        |d| d.nvme_read_bytes,
    );
    write_dormant_family(
        out,
        "fifi_dormant_blocks_demoted_total",
        "Cumulative KV blocks demoted from hot VRAM to lower tiers.",
        "counter",
        &armed,
        |d| d.blocks_demoted,
    );
    write_dormant_family(
        out,
        "fifi_dormant_blocks_promoted_total",
        "Cumulative KV blocks recalled back into hot VRAM.",
        "counter",
        &armed,
        |d| d.blocks_promoted,
    );
    write_dormant_family(
        out,
        "fifi_dormant_fault_visits_total",
        "Attention visits that required recalling one or more capped KV blocks.",
        "counter",
        &armed,
        |d| d.fault_visits,
    );
    write_dormant_family(
        out,
        "fifi_dormant_zero_fault_visits_total",
        "Attention visits satisfied with zero capped KV block recalls.",
        "counter",
        &armed,
        |d| d.zero_fault_visits,
    );
    write_dormant_family(
        out,
        "fifi_dormant_recall_us_p50",
        "Median KV block recall latency in microseconds over the recent window.",
        "gauge",
        &armed,
        |d| d.recall_us_p50,
    );
    write_dormant_family(
        out,
        "fifi_dormant_recall_us_p95",
        "95th-percentile KV block recall latency in microseconds over the recent window.",
        "gauge",
        &armed,
        |d| d.recall_us_p95,
    );
    write_dormant_family(
        out,
        "fifi_dormant_recall_us_p99",
        "99th-percentile KV block recall latency in microseconds over the recent window.",
        "gauge",
        &armed,
        |d| d.recall_us_p99,
    );
    let peer_armed: Vec<&EngineRow> = armed
        .iter()
        .copied()
        .filter(|r| r.snapshot.dormant.is_some_and(|d| d.peer.is_active()))
        .collect();
    if !peer_armed.is_empty() {
        write_dormant_family(
            out,
            "fifi_dormant_peer_blocks_parked_total",
            "Cumulative KV blocks parked onto secondary peer GPU VRAM.",
            "counter",
            &peer_armed,
            |d| d.peer.blocks_parked,
        );
        write_dormant_family(
            out,
            "fifi_dormant_peer_blocks_recalled_total",
            "Cumulative KV blocks recalled from secondary peer GPU VRAM.",
            "counter",
            &peer_armed,
            |d| d.peer.blocks_recalled,
        );
        write_dormant_family(
            out,
            "fifi_dormant_peer_blocks_spilled_total",
            "Cumulative KV blocks spilled from peer GPU VRAM to host RAM.",
            "counter",
            &peer_armed,
            |d| d.peer.blocks_spilled,
        );
        write_dormant_family(
            out,
            "fifi_dormant_peer_bytes_h2p_total",
            "Cumulative KV bytes copied from primary GPU to peer GPU.",
            "counter",
            &peer_armed,
            |d| d.peer.bytes_h2p,
        );
        write_dormant_family(
            out,
            "fifi_dormant_peer_bytes_p2h_total",
            "Cumulative KV bytes recalled from peer GPU to primary GPU.",
            "counter",
            &peer_armed,
            |d| d.peer.bytes_p2h,
        );
        write_dormant_family(
            out,
            "fifi_dormant_peer_bytes_spilled_total",
            "Cumulative KV bytes spilled from peer GPU to host RAM.",
            "counter",
            &peer_armed,
            |d| d.peer.bytes_spilled,
        );
    }
}

fn render_moe_heat_metrics(out: &mut String, rows: &[EngineRow]) {
    let armed: Vec<&EngineRow> = rows
        .iter()
        .filter(|r| r.snapshot.moe_heat.is_some())
        .collect();
    if armed.is_empty() {
        return;
    }
    let write_u64 =
        |out: &mut String,
         name: &str,
         help: &str,
         kind: &str,
         value: fn(&crate::family::mem::moe_heat::MoeHeatReport) -> u64| {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} {kind}");
            for r in &armed {
                let h = r.snapshot.moe_heat.as_ref().expect("filtered");
                let id = escape_label(&r.id);
                let model = escape_label(&r.model);
                let _ = writeln!(
                    out,
                    "{name}{{engine=\"{id}\",model=\"{model}\"}} {}",
                    value(h)
                );
            }
        };
    let write_pct =
        |out: &mut String,
         name: &str,
         help: &str,
         bps: fn(&crate::family::mem::moe_heat::MoeHeatReport) -> u64| {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} gauge");
            for r in &armed {
                let h = r.snapshot.moe_heat.as_ref().expect("filtered");
                let id = escape_label(&r.id);
                let model = escape_label(&r.model);
                let _ = writeln!(
                    out,
                    "{name}{{engine=\"{id}\",model=\"{model}\"}} {:.2}",
                    bps(h) as f64 / 100.0
                );
            }
        };
    let write_frac_u64 =
        |out: &mut String,
         name: &str,
         help: &str,
         kind: &str,
         value: fn(&crate::family::mem::moe_heat::MoeShadowFractionReport) -> u64| {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} {kind}");
            for r in &armed {
                let h = r.snapshot.moe_heat.as_ref().expect("filtered");
                let id = escape_label(&r.id);
                let model = escape_label(&r.model);
                for f in &h.fractions {
                    let _ = writeln!(
                        out,
                        "{name}{{engine=\"{id}\",model=\"{model}\",evict_pct=\"{}\"}} {}",
                        f.evict_pct,
                        value(f)
                    );
                }
            }
        };

    write_u64(
        out,
        "fifi_moe_heat_decode_tokens_total",
        "Total generated decode tokens observed by routed-MoE heat telemetry.",
        "counter",
        |h| h.decode_tokens,
    );
    write_u64(
        out,
        "fifi_moe_heat_prefill_tokens_total",
        "Total prompt prefill tokens observed by routed-MoE heat telemetry.",
        "counter",
        |h| h.prefill_tokens,
    );
    write_u64(
        out,
        "fifi_moe_heat_decode_lookups_total",
        "Total routed expert lookups across all layers during decode.",
        "counter",
        |h| h.decode_lookups,
    );
    write_u64(
        out,
        "fifi_moe_heat_prefill_lookups_total",
        "Total routed expert lookups across all layers during prefill.",
        "counter",
        |h| h.prefill_lookups,
    );
    write_u64(
        out,
        "fifi_moe_heat_expert_bytes",
        "Device weight bytes per single routed expert (gate + up + down).",
        "gauge",
        |h| h.expert_bytes,
    );
    write_u64(
        out,
        "fifi_moe_heat_staging_reserve_bytes",
        "Staging and metadata reserve bytes deducted from gross evicted expert bytes.",
        "gauge",
        |h| h.staging_reserve_bytes,
    );
    write_u64(
        out,
        "fifi_moe_heat_kv_bytes_per_cell",
        "Device KV cache bytes per cell for net extra KV cell calculations.",
        "gauge",
        |h| h.kv_bytes_per_cell,
    );
    write_pct(
        out,
        "fifi_moe_heat_unique_decode_experts_pct",
        "Percent of total routed experts touched during decode.",
        |h| h.unique_decode_experts_bps,
    );
    write_pct(
        out,
        "fifi_moe_heat_unique_prefill_experts_pct",
        "Percent of total routed experts touched during prefill.",
        |h| h.unique_prefill_experts_bps,
    );
    write_pct(
        out,
        "fifi_moe_heat_unique_total_experts_pct",
        "Percent of total routed experts touched across decode or prefill.",
        |h| h.unique_total_experts_bps,
    );
    write_frac_u64(
        out,
        "fifi_moe_heat_gross_evicted_bytes",
        "Gross VRAM weight bytes evicted at evict_pct before staging reserve deduction.",
        "gauge",
        |f| f.gross_evicted_bytes,
    );
    write_frac_u64(
        out,
        "fifi_moe_heat_net_reclaimable_bytes",
        "Net VRAM bytes reclaimable at evict_pct after staging reserve deduction.",
        "gauge",
        |f| f.net_reclaimable_bytes,
    );
    write_frac_u64(
        out,
        "fifi_moe_heat_net_extra_kv_cells",
        "Net additional granule-aligned GPU KV cells gained at evict_pct.",
        "gauge",
        |f| f.net_extra_kv_cells,
    );
    let shadow_armed: Vec<&EngineRow> = armed
        .iter()
        .copied()
        .filter(|r| r.snapshot.moe_heat.as_ref().is_some_and(|h| h.has_shadow))
        .collect();
    if !shadow_armed.is_empty() {
        let write_shadow_u64 =
            |out: &mut String,
             name: &str,
             help: &str,
             kind: &str,
             value: fn(&crate::family::mem::moe_heat::MoeShadowFractionReport) -> u64| {
                let _ = writeln!(out, "# HELP {name} {help}");
                let _ = writeln!(out, "# TYPE {name} {kind}");
                for r in &shadow_armed {
                    let h = r.snapshot.moe_heat.as_ref().expect("filtered");
                    let id = escape_label(&r.id);
                    let model = escape_label(&r.model);
                    for f in &h.fractions {
                        let _ = writeln!(
                            out,
                            "{name}{{engine=\"{id}\",model=\"{model}\",evict_pct=\"{}\"}} {}",
                            f.evict_pct,
                            value(f)
                        );
                    }
                }
            };
        let write_shadow_f64 =
            |out: &mut String,
             name: &str,
             help: &str,
             value: fn(&crate::family::mem::moe_heat::MoeShadowFractionReport) -> f64| {
                let _ = writeln!(out, "# HELP {name} {help}");
                let _ = writeln!(out, "# TYPE {name} gauge");
                for r in &shadow_armed {
                    let h = r.snapshot.moe_heat.as_ref().expect("filtered");
                    let id = escape_label(&r.id);
                    let model = escape_label(&r.model);
                    for f in &h.fractions {
                        let _ = writeln!(
                            out,
                            "{name}{{engine=\"{id}\",model=\"{model}\",evict_pct=\"{}\"}} {:.4}",
                            f.evict_pct,
                            value(f)
                        );
                    }
                }
            };
        write_shadow_u64(
            out,
            "fifi_moe_heat_decode_misses_total",
            "Cumulative batch-deduplicated demand-reload misses during decode at evict_pct.",
            "counter",
            |f| f.decode_misses,
        );
        write_shadow_u64(
            out,
            "fifi_moe_heat_prefill_misses_total",
            "Cumulative batch-deduplicated demand-reload misses during prefill at evict_pct.",
            "counter",
            |f| f.prefill_misses,
        );
        write_shadow_u64(
            out,
            "fifi_moe_heat_decode_miss_bytes_total",
            "Cumulative PCIe expert weight bytes required for decode reloads at evict_pct.",
            "counter",
            |f| f.decode_miss_bytes,
        );
        write_shadow_f64(
            out,
            "fifi_moe_heat_decode_hit_rate_pct",
            "Decode-hot expert retention rate (percent of decode lookups hitting shadow VRAM).",
            |f| f.decode_hit_rate_bps as f64 / 100.0,
        );
        write_shadow_f64(
            out,
            "fifi_moe_heat_decode_misses_per_token",
            "Mean demand-reloaded cold-expert misses per generated decode token at evict_pct.",
            |f| f.decode_misses_per_k_tokens as f64 / 1_000.0,
        );
        write_shadow_f64(
            out,
            "fifi_moe_heat_est_reload_ms_per_token",
            "Projected PCIe expert reload milliseconds per generated token at evict_pct.",
            |f| f.est_decode_reload_us_per_token as f64 / 1_000.0,
        );
    }

    let gpu_armed: Vec<&EngineRow> = armed
        .iter()
        .copied()
        .filter(|r| {
            r.snapshot
                .moe_heat
                .as_ref()
                .is_some_and(|h| h.gpu_stats.is_some())
        })
        .collect();
    if !gpu_armed.is_empty() {
        let write_gpu_u64 =
            |out: &mut String,
             name: &str,
             help: &str,
             kind: &str,
             value: fn(&crate::family::mem::moe_heat::MoeHeatGpuStats) -> u64| {
                let _ = writeln!(out, "# HELP {name} {help}");
                let _ = writeln!(out, "# TYPE {name} {kind}");
                for r in &gpu_armed {
                    let g = r
                        .snapshot
                        .moe_heat
                        .as_ref()
                        .and_then(|h| h.gpu_stats.as_ref())
                        .expect("filtered");
                    let id = escape_label(&r.id);
                    let model = escape_label(&r.model);
                    let _ = writeln!(
                        out,
                        "{name}{{engine=\"{id}\",model=\"{model}\"}} {}",
                        value(g)
                    );
                }
            };
        write_gpu_u64(
            out,
            "fifi_moe_heat_gpu_device_bytes",
            "Device VRAM bytes allocated for monotonic GPU expert hit counters.",
            "gauge",
            |g| g.device_bytes,
        );
        write_gpu_u64(
            out,
            "fifi_moe_heat_gpu_pinned_bytes",
            "Double-buffered pinned host bytes allocated for async epoch snapshots.",
            "gauge",
            |g| g.pinned_bytes,
        );
        write_gpu_u64(
            out,
            "fifi_moe_heat_gpu_epochs_enqueued_total",
            "Total stream-ordered GPU counter epoch snapshots enqueued.",
            "counter",
            |g| g.epochs_enqueued,
        );
        write_gpu_u64(
            out,
            "fifi_moe_heat_gpu_epochs_completed_total",
            "Total GPU counter epoch snapshots harvested asynchronously.",
            "counter",
            |g| g.epochs_completed,
        );
        write_gpu_u64(
            out,
            "fifi_moe_heat_gpu_epochs_skipped_busy_total",
            "Epoch boundaries skipped without blocking because both pinned slots were busy.",
            "counter",
            |g| g.epochs_skipped_busy,
        );
        write_gpu_u64(
            out,
            "fifi_moe_heat_gpu_handoff_us_avg",
            "Average host-side epoch harvest and EMA update duration in microseconds.",
            "gauge",
            |g| g.handoff_us_avg,
        );
        write_gpu_u64(
            out,
            "fifi_moe_heat_gpu_handoff_us_max",
            "Maximum host-side epoch harvest and EMA update duration in microseconds.",
            "gauge",
            |g| g.handoff_us_max,
        );
        write_gpu_u64(
            out,
            "fifi_moe_heat_gpu_graph_captures_total",
            "Decode CUDA Graph captures recorded while GPU counter observer was active.",
            "counter",
            |g| g.graph_captures,
        );
        write_gpu_u64(
            out,
            "fifi_moe_heat_gpu_graph_replays_total",
            "Decode CUDA Graph replays executed while GPU counter observer was active.",
            "counter",
            |g| g.graph_replays,
        );
    }

    let cmp_armed: Vec<&EngineRow> = armed
        .iter()
        .copied()
        .filter(|r| {
            r.snapshot
                .moe_heat
                .as_ref()
                .is_some_and(|h| h.epoch_comparison.is_some())
        })
        .collect();
    if !cmp_armed.is_empty() {
        let write_cmp_u64 =
            |out: &mut String,
             name: &str,
             help: &str,
             kind: &str,
             value: fn(&crate::family::mem::moe_heat::MoeEpochComparisonTier) -> u64| {
                let _ = writeln!(out, "# HELP {name} {help}");
                let _ = writeln!(out, "# TYPE {name} {kind}");
                for r in &cmp_armed {
                    let tiers = r
                        .snapshot
                        .moe_heat
                        .as_ref()
                        .and_then(|h| h.epoch_comparison.as_ref())
                        .expect("filtered");
                    let id = escape_label(&r.id);
                    let model = escape_label(&r.model);
                    for t in tiers {
                        let _ = writeln!(
                            out,
                            "{name}{{engine=\"{id}\",model=\"{model}\",evict_pct=\"{}\"}} {}",
                            t.evict_pct,
                            value(t)
                        );
                    }
                }
            };
        let write_cmp_i64 =
            |out: &mut String,
             name: &str,
             help: &str,
             value: fn(&crate::family::mem::moe_heat::MoeEpochComparisonTier) -> i64| {
                let _ = writeln!(out, "# HELP {name} {help}");
                let _ = writeln!(out, "# TYPE {name} gauge");
                for r in &cmp_armed {
                    let tiers = r
                        .snapshot
                        .moe_heat
                        .as_ref()
                        .and_then(|h| h.epoch_comparison.as_ref())
                        .expect("filtered");
                    let id = escape_label(&r.id);
                    let model = escape_label(&r.model);
                    for t in tiers {
                        let _ = writeln!(
                            out,
                            "{name}{{engine=\"{id}\",model=\"{model}\",evict_pct=\"{}\"}} {}",
                            t.evict_pct,
                            value(t)
                        );
                    }
                }
            };
        let write_cmp_f64 =
            |out: &mut String,
             name: &str,
             help: &str,
             value: fn(&crate::family::mem::moe_heat::MoeEpochComparisonTier) -> f64| {
                let _ = writeln!(out, "# HELP {name} {help}");
                let _ = writeln!(out, "# TYPE {name} gauge");
                for r in &cmp_armed {
                    let tiers = r
                        .snapshot
                        .moe_heat
                        .as_ref()
                        .and_then(|h| h.epoch_comparison.as_ref())
                        .expect("filtered");
                    let id = escape_label(&r.id);
                    let model = escape_label(&r.model);
                    for t in tiers {
                        let _ = writeln!(
                            out,
                            "{name}{{engine=\"{id}\",model=\"{model}\",evict_pct=\"{}\"}} {:.4}",
                            t.evict_pct,
                            value(t)
                        );
                    }
                }
            };
        write_cmp_f64(
            out,
            "fifi_moe_heat_epoch_cold_overlap_pct",
            "Percent of exact-observer cold experts also evicted by epoch controller at evict_pct.",
            |t| t.cold_overlap_bps as f64 / 100.0,
        );
        write_cmp_u64(
            out,
            "fifi_moe_heat_epoch_false_cold_lookups_total",
            "Decode lookups hitting an expert evicted by epoch controller while exact kept it resident.",
            "counter",
            |t| t.false_cold_decode_lookups,
        );
        write_cmp_f64(
            out,
            "fifi_moe_heat_epoch_false_cold_rate_pct",
            "Percent of decode lookups that were false-cold under epoch controller vs exact observer.",
            |t| t.false_cold_rate_bps as f64 / 100.0,
        );
        write_cmp_u64(
            out,
            "fifi_moe_heat_epoch_decode_misses_total",
            "Cumulative decode misses under epoch-driven shadow eviction at evict_pct.",
            "counter",
            |t| t.epoch_decode_misses,
        );
        write_cmp_u64(
            out,
            "fifi_moe_heat_epoch_prefill_misses_total",
            "Cumulative prefill misses under epoch-driven shadow eviction at evict_pct.",
            "counter",
            |t| t.epoch_prefill_misses,
        );
        write_cmp_f64(
            out,
            "fifi_moe_heat_epoch_decode_hit_rate_pct",
            "Decode hit rate under epoch-driven shadow eviction at evict_pct.",
            |t| t.epoch_decode_hit_rate_bps as f64 / 100.0,
        );
        write_cmp_f64(
            out,
            "fifi_moe_heat_epoch_est_reload_ms_per_token",
            "Projected decode reload milliseconds per token under epoch-driven shadow eviction.",
            |t| t.epoch_est_decode_reload_us_per_token as f64 / 1_000.0,
        );
        write_cmp_i64(
            out,
            "fifi_moe_heat_epoch_extra_decode_pcie_bytes",
            "Signed extra decode PCIe bytes caused by epoch vs exact eviction disagreements.",
            |t| t.extra_decode_pcie_bytes,
        );
        write_cmp_i64(
            out,
            "fifi_moe_heat_epoch_extra_prefill_pcie_bytes",
            "Signed extra prefill PCIe bytes caused by epoch vs exact eviction disagreements.",
            |t| t.extra_prefill_pcie_bytes,
        );
    }
}

fn render_moe_evict_metrics(out: &mut String, rows: &[EngineRow]) {
    let active: Vec<&EngineRow> = rows
        .iter()
        .filter(|r| r.snapshot.moe_evict.is_some())
        .collect();
    if active.is_empty() {
        return;
    }

    let write_u64 =
        |out: &mut String,
         name: &str,
         help: &str,
         kind: &str,
         value: fn(&crate::family::mem::moe_evict::MoeEvictReport) -> u64| {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} {kind}");
            for r in &active {
                let e = r.snapshot.moe_evict.as_ref().expect("filtered");
                let _ = writeln!(
                    out,
                    "{name}{{engine=\"{}\",model=\"{}\"}} {}",
                    escape_label(&r.id),
                    escape_label(&r.model),
                    value(e)
                );
            }
        };
    let write_f64 =
        |out: &mut String,
         name: &str,
         help: &str,
         value: fn(&crate::family::mem::moe_evict::MoeEvictReport) -> f64| {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} gauge");
            for r in &active {
                let e = r.snapshot.moe_evict.as_ref().expect("filtered");
                let _ = writeln!(
                    out,
                    "{name}{{engine=\"{}\",model=\"{}\"}} {:.4}",
                    escape_label(&r.id),
                    escape_label(&r.model),
                    value(e)
                );
            }
        };

    write_u64(
        out,
        "fifi_moe_evict_enabled",
        "Whether physical cost-bounded MoE expert eviction is armed (1) or off (0).",
        "gauge",
        |e| u64::from(e.enabled),
    );
    write_u64(
        out,
        "fifi_moe_evict_total_experts",
        "Total physical routed experts managed by the eviction store.",
        "gauge",
        |e| e.total_experts,
    );
    write_u64(
        out,
        "fifi_moe_evict_evicted_experts",
        "Number of routed experts currently physically evicted from VRAM.",
        "gauge",
        |e| e.evicted_experts,
    );
    write_u64(
        out,
        "fifi_moe_evict_gross_evicted_bytes",
        "Gross VRAM bytes of currently evicted routed experts.",
        "gauge",
        |e| e.gross_evicted_bytes,
    );
    write_u64(
        out,
        "fifi_moe_evict_net_reclaimed_bytes",
        "Net VRAM bytes reclaimed after deducting staging reserve.",
        "gauge",
        |e| e.net_reclaimed_bytes,
    );
    write_u64(
        out,
        "fifi_moe_evict_net_extra_kv_cells",
        "Additional KV cells unlocked by current physical expert eviction.",
        "gauge",
        |e| e.net_extra_kv_cells,
    );
    write_f64(
        out,
        "fifi_moe_evict_projected_decode_reload_us_per_tok",
        "Projected cumulative decode cold-reload latency in microseconds per token.",
        |e| e.projected_decode_reload_us_per_tok,
    );
    write_u64(
        out,
        "fifi_moe_evict_projected_prefill_bytes_per_k_tok",
        "Projected cumulative prefill PCIe reload bytes per 1,000 prefill tokens.",
        "gauge",
        |e| e.projected_prefill_bytes_per_k_tok,
    );
    write_f64(
        out,
        "fifi_moe_evict_observed_pcie_gb_s",
        "Effective H2D expert transfer bandwidth in GB/s (calibrated EWMA once measured, active prior beforehand).",
        |e| e.observed_pcie_gb_s,
    );
    write_f64(
        out,
        "fifi_moe_evict_prior_pcie_gb_s",
        "Uncalibrated H2D expert transfer bandwidth prior in GB/s from hardware class or PCIe topology.",
        |e| e.prior_pcie_gb_s,
    );
    write_u64(
        out,
        "fifi_moe_evict_pcie_link_available",
        "Whether the physical PCIe link can be identified and read (1) or is unavailable (0).",
        "gauge",
        |e| u64::from(e.pcie_link.is_some()),
    );
    write_u64(
        out,
        "fifi_moe_evict_bandwidth_calibrated",
        "1 when effective expert transfer bandwidth reflects measured DMA timings; 0 when prior-only.",
        "gauge",
        |e| u64::from(e.bandwidth_is_measured),
    );
    write_u64(
        out,
        "fifi_moe_evict_bandwidth_samples",
        "Measured physical H2D transfer timing samples backing the current bandwidth calibration.",
        "gauge",
        |e| e.bandwidth_samples,
    );
    write_u64(
        out,
        "fifi_moe_evict_evictions_committed_total",
        "Total expert eviction transitions physically committed to device banks.",
        "counter",
        |e| e.evictions_committed_total,
    );
    write_u64(
        out,
        "fifi_moe_evict_restorations_committed_total",
        "Total expert restoration transitions physically committed back to device banks.",
        "counter",
        |e| e.restorations_committed_total,
    );
    write_u64(
        out,
        "fifi_moe_evict_swaps_committed_total",
        "Total zero-net-VRAM in-place expert slot swaps committed inside compacted banks.",
        "counter",
        |e| e.swaps_committed_total,
    );
    write_u64(
        out,
        "fifi_moe_evict_swap_bytes_total",
        "Total expert weight bytes promoted via zero-net-VRAM in-place slot swaps.",
        "counter",
        |e| e.swap_bytes_total,
    );
    write_u64(
        out,
        "fifi_moe_evict_physical_reloads_total",
        "Total physical cold-expert PCIe reload transfers executed.",
        "counter",
        |e| e.physical_reloads_total,
    );
    write_u64(
        out,
        "fifi_moe_evict_physical_reload_bytes_total",
        "Total bytes transferred over PCIe for cold-expert staging and restoration.",
        "counter",
        |e| e.physical_reload_bytes_total,
    );
    write_u64(
        out,
        "fifi_moe_evict_physical_reload_us_total",
        "Cumulative microseconds spent in physical cold-expert reloads.",
        "counter",
        |e| e.physical_reload_us_total,
    );
    write_u64(
        out,
        "fifi_moe_evict_graph_invalidations_total",
        "Total CUDA Graph invalidations triggered by physical bank migrations.",
        "counter",
        |e| e.graph_invalidations_total,
    );
    write_u64(
        out,
        "fifi_moe_evict_mailbox_decode_misses_total",
        "Total single-token decode cold-expert layers served through the device mailbox.",
        "counter",
        |e| e.mailbox_decode_misses_total,
    );
    write_u64(
        out,
        "fifi_moe_evict_observed_backing_is_nvme",
        "1 when host cold-expert reads recently exhibited physical NVMe latency; 0 when warm page-cache/RAM speed.",
        "gauge",
        |e| u64::from(e.observed_backing_is_nvme),
    );
    write_u64(
        out,
        "fifi_moe_evict_observed_active_sessions",
        "Active concurrent session count observed by adaptive MoE rebalance planning.",
        "gauge",
        |e| e.observed_active_sessions as u64,
    );
}

fn render_session_park_metrics(out: &mut String, rows: &[EngineRow]) {
    let active_rows: Vec<&EngineRow> = rows
        .iter()
        .filter(|r| {
            r.snapshot
                .session_park
                .is_some_and(|sp| sp.armed || sp.any_nonzero())
        })
        .collect();
    if active_rows.is_empty() {
        return;
    }

    fn write_sp_scalar<T: std::fmt::Display>(
        out: &mut String,
        name: &str,
        help: &str,
        kind: &str,
        rows: &[&EngineRow],
        value: impl Fn(&crate::family::session_park::SessionParkSnapshot) -> T,
    ) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} {kind}");
        for row in rows {
            if let Some(sp) = &row.snapshot.session_park {
                let _ = writeln!(
                    out,
                    "{name}{{{}}} {}",
                    labels(&row.id, &row.model),
                    value(sp)
                );
            }
        }
    }

    fn write_sp_labeled<const N: usize, T: std::fmt::Display>(
        out: &mut String,
        name: &str,
        help: &str,
        kind: &str,
        label_key: &str,
        rows: &[&EngineRow],
        series: impl Fn(&crate::family::session_park::SessionParkSnapshot) -> [(&'static str, T); N],
    ) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} {kind}");
        for row in rows {
            if let Some(sp) = &row.snapshot.session_park {
                let base = labels(&row.id, &row.model);
                for (lval, val) in series(sp) {
                    let _ = writeln!(out, "{name}{{{base},{label_key}=\"{lval}\"}} {val}");
                }
            }
        }
    }

    write_sp_labeled(
        out,
        "fifi_honeycomb_parked_sessions_total",
        "Idle sessions parked with physical GPU state reclamation, by park reason.",
        "counter",
        "reason",
        &active_rows,
        |sp| {
            [
                ("idle_turn_end", sp.park_idle_turn_end),
                ("cancelled", sp.park_cancelled),
                ("memory_pressure", sp.park_memory_pressure),
                ("seed_idle", sp.park_seed_idle),
            ]
        },
    );
    write_sp_labeled(
        out,
        "fifi_honeycomb_parked_blocks",
        "Currently parked 128-token KV blocks resident in each storage tier.",
        "gauge",
        "tier",
        &active_rows,
        |sp| {
            [
                ("peer", sp.parked_blocks_peer),
                ("host_ram", sp.parked_blocks_host_ram),
                ("nvme", sp.parked_blocks_nvme),
            ]
        },
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_reclaimed_vram_bytes_total",
        "Cumulative device KV and GDN buffer bytes reclaimed by session parking.",
        "counter",
        &active_rows,
        |sp| sp.reclaimed_vram_bytes_total,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_reclaimed_cells_total",
        "Cumulative CellPool cells released by idle-session parking.",
        "counter",
        &active_rows,
        |sp| sp.reclaimed_cells_total,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_reclaim_duration_seconds_sum",
        "Cumulative wall time spent syncing and reclaiming parked session resources in seconds.",
        "counter",
        &active_rows,
        |sp| format!("{:.9}", (sp.reclaim_duration_ns_total as f64) / 1.0e9),
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_reclaim_count_total",
        "Total idle-session resource reclamation operations completed.",
        "counter",
        &active_rows,
        |sp| sp.reclaim_count_total,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_peak_allocated_cells",
        "High-water mark of simultaneously leased GPU CellPool cells.",
        "gauge",
        &active_rows,
        |sp| sp.peak_allocated_cells,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_live_allocated_cells",
        "Currently leased GPU CellPool cells across active sessions.",
        "gauge",
        &active_rows,
        |sp| sp.live_allocated_cells,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_alloc_deferrals_total",
        "Total session admission or growth refusals caused by exhausted CellPool or VRAM capacity.",
        "counter",
        &active_rows,
        |sp| sp.alloc_deferrals_total,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_block_dedup_reused_total",
        "Cumulative 128-token KV blocks skipped during parking because identical content-addressed blocks already existed.",
        "counter",
        &active_rows,
        |sp| sp.block_dedup_reused_total,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_block_writes_total",
        "Cumulative new 128-token KV blocks written to host/tier storage during parking.",
        "counter",
        &active_rows,
        |sp| sp.block_writes_total,
    );
    write_sp_labeled(
        out,
        "fifi_honeycomb_restore_count_total",
        "Cumulative 128-token KV block restorations by source tier.",
        "counter",
        "tier",
        &active_rows,
        |sp| {
            [
                ("peer", sp.restore_count_peer),
                ("host_ram", sp.restore_count_host_ram),
                ("nvme", sp.restore_count_nvme),
            ]
        },
    );
    write_sp_labeled(
        out,
        "fifi_honeycomb_restore_duration_seconds_sum",
        "Cumulative block restoration duration by source tier in seconds.",
        "counter",
        "tier",
        &active_rows,
        |sp| {
            [
                (
                    "peer",
                    format!("{:.9}", (sp.restore_duration_ns_peer as f64) / 1.0e9),
                ),
                (
                    "host_ram",
                    format!("{:.9}", (sp.restore_duration_ns_host_ram as f64) / 1.0e9),
                ),
                (
                    "nvme",
                    format!("{:.9}", (sp.restore_duration_ns_nvme as f64) / 1.0e9),
                ),
            ]
        },
    );
    write_sp_scalar(
        out,
        "fifi_gdn_anchors_live",
        "Currently retained semantic GDN anchors in Host RAM.",
        "gauge",
        &active_rows,
        |sp| sp.gdn_anchors_live,
    );
    write_sp_scalar(
        out,
        "fifi_gdn_anchors_bytes",
        "Total Host RAM bytes held by retained semantic GDN recurrent/conv state and tail rows.",
        "gauge",
        &active_rows,
        |sp| sp.gdn_anchors_bytes,
    );
    write_sp_labeled(
        out,
        "fifi_gdn_anchor_hits_total",
        "Total semantic GDN anchor restoration hits by anchor kind.",
        "counter",
        "kind",
        &active_rows,
        |sp| {
            [
                ("root", sp.anchor_hits_root),
                ("turn_pre_think", sp.anchor_hits_turn_pre_think),
                ("post_decode", sp.anchor_hits_post_decode),
                ("fork", sp.anchor_hits_fork),
            ]
        },
    );
    write_sp_scalar(
        out,
        "fifi_gdn_anchors_evicted_total",
        "Cumulative semantic GDN anchors retired or evicted under anchor count/byte budgets.",
        "counter",
        &active_rows,
        |sp| sp.gdn_anchors_evicted_total,
    );
    write_sp_labeled(
        out,
        "fifi_honeycomb_arbitrage_shadow_total",
        "Shadow-mode KV-vs-expert arbitrage recommendations recorded before warm-idle pressure eviction.",
        "counter",
        "decision",
        &active_rows,
        |sp| {
            [
                ("park_kv", sp.arbitrage_shadow_park_kv),
                ("evict_expert", sp.arbitrage_shadow_evict_expert),
                ("tie", sp.arbitrage_shadow_tie),
            ]
        },
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_shared_disk_quota_bytes",
        "Total physical disk quota shared between standard KV disk persistence and Honeycomb NVMe spill.",
        "gauge",
        &active_rows,
        |sp| sp.shared_disk.total_quota_bytes,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_shared_disk_kv_used_bytes",
        "Current standard KV disk bytes accounted under the shared --kv-cache physical storage budget.",
        "gauge",
        &active_rows,
        |sp| sp.shared_disk.kv_disk_used_bytes,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_shared_disk_honeycomb_used_bytes",
        "Current Honeycomb NVMe spill bytes accounted under the shared --kv-cache physical storage budget.",
        "gauge",
        &active_rows,
        |sp| sp.shared_disk.honeycomb_used_bytes,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_nvme_physical_bytes",
        "Physical Honeycomb NVMe slab high-water allocation in bytes (including reusable free slots prior to truncation).",
        "gauge",
        &active_rows,
        |sp| sp.nvme_physical_bytes,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_shared_disk_kv_in_flight_bytes",
        "In-flight reserved write credits held by active standard KV disk writes.",
        "gauge",
        &active_rows,
        |sp| sp.shared_disk.kv_disk_in_flight_bytes,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_shared_disk_honeycomb_in_flight_bytes",
        "In-flight reserved write credits held by active Honeycomb NVMe spill writes.",
        "gauge",
        &active_rows,
        |sp| sp.shared_disk.honeycomb_in_flight_bytes,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_shared_disk_kv_active_readers",
        "Active reader eviction fences currently pinning standard KV disk entries.",
        "gauge",
        &active_rows,
        |sp| sp.shared_disk.kv_disk_active_readers,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_shared_disk_honeycomb_active_readers",
        "Active reader eviction fences currently pinning Honeycomb NVMe spill blocks.",
        "gauge",
        &active_rows,
        |sp| sp.shared_disk.honeycomb_active_readers,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_shared_disk_contention_total",
        "Cumulative storage-pressure eviction events across tiers sharing the --kv-cache physical disk budget.",
        "counter",
        &active_rows,
        |sp| sp.shared_disk.contention_events,
    );
    write_sp_scalar(
        out,
        "fifi_honeycomb_shared_disk_autowire_failures_total",
        "Cumulative failures to auto-wire the shared Honeycomb NVMe budget; each failure falls back to unpartitioned quotas.",
        "counter",
        &active_rows,
        |sp| sp.shared_disk_autowire_failures,
    );
}

fn render_kv_transform_metrics(out: &mut String, rows: &[EngineRow]) {
    let active: Vec<&EngineRow> = rows.iter().filter(|r| !r.kv_transform.is_none()).collect();
    if active.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "# HELP fifi_engine_kv_transform_info Active non-identity KV transformation contract reported by this engine (1)."
    );
    let _ = writeln!(out, "# TYPE fifi_engine_kv_transform_info gauge");
    for row in active {
        let tx = row.kv_transform;
        let sign = match tx.sign {
            crate::family::kv_format::KvSignPolicy::None => "none",
            crate::family::kv_format::KvSignPolicy::SplitMix64LayerV1 { .. } => "sm64v1",
        };
        let sink = match tx.sink {
            crate::family::kv_format::KvSinkPolicy::None => "none".to_owned(),
            crate::family::kv_format::KvSinkPolicy::PreserveInt8 { tokens } => {
                format!("int8:{tokens}")
            }
            crate::family::kv_format::KvSinkPolicy::PreserveF16 { tokens } => {
                format!("f16:{tokens}")
            }
        };
        let _ = writeln!(
            out,
            "fifi_engine_kv_transform_info{{{},basis=\"{}\",sign=\"{}\",sink=\"{}\",repr=\"{}\"}} 1",
            labels(&row.id, &row.model),
            escape_label(tx.basis.label()),
            escape_label(sign),
            escape_label(&sink),
            escape_label(tx.repr.tag()),
        );
    }
}

fn render_resource_ledger_metrics(out: &mut String, rows: &[EngineRow]) {
    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, ResourceCategory, ResourceLedgerSnapshot, ResourceMetrics,
    };

    let active_rows: Vec<&EngineRow> = rows
        .iter()
        .filter(|r| r.snapshot.resource_ledger.is_some())
        .collect();
    if active_rows.is_empty() {
        return;
    }

    let _ = writeln!(
        out,
        "# HELP fifi_resource_ledger_pool_capacity_bytes Total physical memory pool capacity in bytes (single-pool on unified memory)."
    );
    let _ = writeln!(out, "# TYPE fifi_resource_ledger_pool_capacity_bytes gauge");
    for row in &active_rows {
        let snap = row.snapshot.resource_ledger.as_ref().expect("filtered");
        let _ = writeln!(
            out,
            "fifi_resource_ledger_pool_capacity_bytes{{{},topology=\"{}\"}} {}",
            labels(&row.id, &row.model),
            snap.topology.as_str(),
            snap.topology.total_physical_capacity_bytes()
        );
    }

    let _ = writeln!(
        out,
        "# HELP fifi_resource_ledger_accelerator_budget_bytes Effective accelerator-addressable budget in bytes before static reserves."
    );
    let _ = writeln!(
        out,
        "# TYPE fifi_resource_ledger_accelerator_budget_bytes gauge"
    );
    for row in &active_rows {
        let snap = row.snapshot.resource_ledger.as_ref().expect("filtered");
        let _ = writeln!(
            out,
            "fifi_resource_ledger_accelerator_budget_bytes{{{},topology=\"{}\"}} {}",
            labels(&row.id, &row.model),
            snap.topology.as_str(),
            snap.topology.accelerator_budget_bytes()
        );
    }

    fn write_scope_metric(
        out: &mut String,
        name: &str,
        help: &str,
        rows: &[&EngineRow],
        value: fn(&ResourceMetrics) -> u64,
    ) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} gauge");
        for row in rows {
            let snap: &ResourceLedgerSnapshot =
                row.snapshot.resource_ledger.as_ref().expect("filtered");
            let base = labels(&row.id, &row.model);
            let _ = writeln!(
                out,
                "{name}{{{base},scope=\"effective_physical\"}} {}",
                value(&snap.effective_physical)
            );
            for dom in PhysicalMemoryDomain::ALL {
                let dm = snap.domain(dom);
                if !dm.is_zero() {
                    let _ = writeln!(
                        out,
                        "{name}{{{base},scope=\"{}\"}} {}",
                        dom.as_str(),
                        value(&dm)
                    );
                }
            }
        }
    }

    write_scope_metric(
        out,
        "fifi_resource_ledger_logical_bytes",
        "Logical resource capacity exposed to the workload in bytes.",
        &active_rows,
        |m| m.logical_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_backed_bytes",
        "Actual physical memory allocated or mapped in bytes.",
        &active_rows,
        |m| m.backed_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_occupied_bytes",
        "Physical storage containing valid, useful workload data in bytes.",
        &active_rows,
        |m| m.occupied_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_live_bytes",
        "Memory actively required by currently executing operations in bytes.",
        &active_rows,
        |m| m.live_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_peak_live_bytes",
        "High-water mark of simultaneous execution memory demand in bytes.",
        &active_rows,
        |m| m.peak_live_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_outstanding_credits",
        "Guaranteed future physical allocations promised via reservation credits in bytes.",
        &active_rows,
        |m| m.outstanding_credits,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_shared_bytes",
        "Physical storage referenced by multiple logical consumers (CoW KV, shared weights) in bytes.",
        &active_rows,
        |m| m.shared_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_reclaimable_bytes",
        "Backed physical capacity safely releasable without aborting live work in bytes.",
        &active_rows,
        |m| m.reclaimable_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_static_reserve_bytes",
        "Capacity withheld by admission policy (OS floor, VRAM headroom, static reserve) in bytes.",
        &active_rows,
        |m| m.static_reserve_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_transient_peak_bytes",
        "Additional temporary memory required during state or resize transitions in bytes.",
        &active_rows,
        |m| m.transient_peak_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_external_usage_bytes",
        "Driver context and unrelated process consumption on the physical pool in bytes.",
        &active_rows,
        |m| m.external_usage_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_pinned_bytes",
        "Explicitly pinned non-reclaimable host memory tracked in bytes.",
        &active_rows,
        |m| m.pinned_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_reserved_va_bytes",
        "Granularity-aligned virtual address space reserved without physical backing in bytes.",
        &active_rows,
        |m| m.reserved_va_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_quarantined_bytes",
        "Physical memory held under owner-independent fail-closed quarantine awaiting confirmed release in bytes.",
        &active_rows,
        |m| m.quarantined_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_sidecar_bytes",
        "Quantization scales, block exponents, and sparse-index sidecar metadata inside occupied storage in bytes.",
        &active_rows,
        |m| m.sidecar_bytes,
    );
    write_scope_metric(
        out,
        "fifi_resource_ledger_padding_bytes",
        "Alignment and granularity padding bytes beyond useful workload data.",
        &active_rows,
        |m| m.padding_bytes,
    );

    let has_categories = active_rows.iter().any(|row| {
        let snap = row.snapshot.resource_ledger.as_ref().expect("filtered");
        PhysicalMemoryDomain::ALL.iter().any(|&dom| {
            ResourceCategory::ALL
                .iter()
                .any(|&cat| !snap.category(dom, cat).is_zero())
        })
    });
    if has_categories {
        fn write_cat_metric(
            out: &mut String,
            name: &str,
            help: &str,
            rows: &[&EngineRow],
            value: fn(&ResourceMetrics) -> u64,
        ) {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} gauge");
            for row in rows {
                let snap = row.snapshot.resource_ledger.as_ref().expect("filtered");
                let base = labels(&row.id, &row.model);
                for dom in PhysicalMemoryDomain::ALL {
                    for cat in ResourceCategory::ALL {
                        let m = snap.category(dom, cat);
                        if !m.is_zero() {
                            let _ = writeln!(
                                out,
                                "{name}{{{base},domain=\"{}\",category=\"{}\"}} {}",
                                dom.as_str(),
                                cat.as_str(),
                                value(&m)
                            );
                        }
                    }
                }
            }
        }

        write_cat_metric(
            out,
            "fifi_resource_ledger_category_logical_bytes",
            "Per-category logical capacity exposed to the workload in bytes.",
            &active_rows,
            |m| m.logical_bytes,
        );
        write_cat_metric(
            out,
            "fifi_resource_ledger_category_backed_bytes",
            "Per-category actual physical allocation in bytes.",
            &active_rows,
            |m| m.backed_bytes,
        );
        write_cat_metric(
            out,
            "fifi_resource_ledger_category_occupied_bytes",
            "Per-category physical storage containing valid data in bytes.",
            &active_rows,
            |m| m.occupied_bytes,
        );
        write_cat_metric(
            out,
            "fifi_resource_ledger_category_reclaimable_bytes",
            "Per-category safely releasable physical backing in bytes.",
            &active_rows,
            |m| m.reclaimable_bytes,
        );
        write_cat_metric(
            out,
            "fifi_resource_ledger_category_reserved_va_bytes",
            "Per-category virtual address reservation in bytes.",
            &active_rows,
            |m| m.reserved_va_bytes,
        );
        write_cat_metric(
            out,
            "fifi_resource_ledger_category_quarantined_bytes",
            "Per-category quarantined physical backing awaiting confirmed release in bytes.",
            &active_rows,
            |m| m.quarantined_bytes,
        );
    }
}

fn gpu_labels(id: &GpuIdentity) -> String {
    format!(
        "gpu_uuid=\"{}\",gpu_index=\"{}\",gpu_name=\"{}\",pci_bus_id=\"{}\"",
        escape_label(&id.uuid),
        id.index,
        escape_label(&id.name),
        escape_label(&id.pci_bus_id),
    )
}

fn write_opt_gpu_f64(
    out: &mut String,
    name: &str,
    help: &str,
    kind: &str,
    snap: &NvmlTelemetrySnapshot,
    value: impl Fn(&crate::capability::nvml::GpuSnapshot) -> Option<f64>,
) {
    let items: Vec<(&GpuIdentity, f64)> = snap
        .gpus
        .iter()
        .filter_map(|g| value(g).filter(|v| v.is_finite()).map(|v| (&g.identity, v)))
        .collect();
    if items.is_empty() {
        return;
    }
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
    for (id, v) in items {
        let _ = writeln!(out, "{name}{{{}}} {v:.6}", gpu_labels(id));
    }
}

fn write_opt_gpu_u64(
    out: &mut String,
    name: &str,
    help: &str,
    kind: &str,
    snap: &NvmlTelemetrySnapshot,
    value: impl Fn(&crate::capability::nvml::GpuSnapshot) -> Option<u64>,
) {
    let items: Vec<(&GpuIdentity, u64)> = snap
        .gpus
        .iter()
        .filter_map(|g| value(g).map(|v| (&g.identity, v)))
        .collect();
    if items.is_empty() {
        return;
    }
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
    for (id, v) in items {
        let _ = writeln!(out, "{name}{{{}}} {v}", gpu_labels(id));
    }
}

fn write_scalar_u64(out: &mut String, name: &str, help: &str, kind: &str, value: u64) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {value}");
}

fn write_scalar_f64(out: &mut String, name: &str, help: &str, kind: &str, value: f64) {
    if !value.is_finite() {
        return;
    }
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {value:.6}");
}

fn render_nvml_metrics(out: &mut String, snap: &NvmlTelemetrySnapshot) {
    write_scalar_u64(
        out,
        "fifi_nvml_telemetry_available",
        "Whether read-only native NVML GPU telemetry is active (1=available, 0=unavailable).",
        "gauge",
        u64::from(snap.available),
    );
    write_scalar_u64(
        out,
        "fifi_nvml_samples_total",
        "Total background NVML telemetry samples collected since startup.",
        "counter",
        snap.samples_total,
    );

    if !snap.gpus.is_empty() {
        write_opt_gpu_f64(
            out,
            "fifi_gpu_power_watts",
            "Current GPU board power draw in watts (NVML).",
            "gauge",
            snap,
            |g| g.power_watts,
        );
        write_opt_gpu_f64(
            out,
            "fifi_gpu_power_limit_watts",
            "Current enforced GPU power limit in watts (NVML).",
            "gauge",
            snap,
            |g| g.power_limit_watts,
        );

        let energy_gpus: Vec<_> = snap
            .gpus
            .iter()
            .filter(|g| g.energy_source != crate::capability::nvml::EnergySource::Unavailable)
            .collect();
        if !energy_gpus.is_empty() {
            let _ = writeln!(
                out,
                "# HELP fifi_gpu_energy_joules_total Cumulative GPU energy consumed since NVML telemetry startup in joules."
            );
            let _ = writeln!(out, "# TYPE fifi_gpu_energy_joules_total counter");
            for g in &energy_gpus {
                let _ = writeln!(
                    out,
                    "fifi_gpu_energy_joules_total{{{},energy_source=\"{}\"}} {:.6}",
                    gpu_labels(&g.identity),
                    g.energy_source.as_str(),
                    g.energy_joules_total,
                );
            }
            write_opt_gpu_f64(
                out,
                "fifi_gpu_active_energy_joules_total",
                "Cumulative GPU energy consumed during active serving ticks in joules.",
                "counter",
                snap,
                |g| {
                    (g.energy_source != crate::capability::nvml::EnergySource::Unavailable)
                        .then_some(g.active_energy_joules_total)
                },
            );
            write_opt_gpu_f64(
                out,
                "fifi_gpu_idle_energy_joules_total",
                "Cumulative GPU energy consumed during idle standby ticks in joules.",
                "counter",
                snap,
                |g| {
                    (g.energy_source != crate::capability::nvml::EnergySource::Unavailable)
                        .then_some(g.idle_energy_joules_total)
                },
            );
        }
        write_opt_gpu_u64(
            out,
            "fifi_gpu_temperature_celsius",
            "Current GPU die temperature in degrees Celsius (NVML).",
            "gauge",
            snap,
            |g| g.temperature_celsius.map(u64::from),
        );
        write_opt_gpu_f64(
            out,
            "fifi_gpu_utilization_ratio",
            "Current GPU compute utilization ratio in [0, 1] (NVML).",
            "gauge",
            snap,
            |g| g.gpu_utilization_pct.map(|p| f64::from(p) / 100.0),
        );
        write_opt_gpu_f64(
            out,
            "fifi_gpu_memory_utilization_ratio",
            "Current GPU memory controller utilization ratio in [0, 1] (NVML).",
            "gauge",
            snap,
            |g| g.memory_utilization_pct.map(|p| f64::from(p) / 100.0),
        );
        write_opt_gpu_u64(
            out,
            "fifi_gpu_clock_graphics_mhz",
            "Current GPU graphics clock in MHz (NVML).",
            "gauge",
            snap,
            |g| g.clock_graphics_mhz.map(u64::from),
        );
        write_opt_gpu_u64(
            out,
            "fifi_gpu_clock_memory_mhz",
            "Current GPU memory clock in MHz (NVML).",
            "gauge",
            snap,
            |g| g.clock_memory_mhz.map(u64::from),
        );
        write_opt_gpu_u64(
            out,
            "fifi_gpu_memory_used_bytes",
            "Current GPU memory used in bytes (NVML).",
            "gauge",
            snap,
            |g| g.memory_used_bytes,
        );
        write_opt_gpu_u64(
            out,
            "fifi_gpu_memory_total_bytes",
            "Total physical GPU memory in bytes (NVML).",
            "gauge",
            snap,
            |g| g.memory_total_bytes,
        );
        write_opt_gpu_u64(
            out,
            "fifi_gpu_throttle_reasons_mask",
            "Raw NVML clock throttle reason bitmask.",
            "gauge",
            snap,
            |g| g.throttle.as_ref().map(|t| t.raw_mask),
        );
        write_opt_gpu_u64(
            out,
            "fifi_gpu_power_thermal_throttled",
            "Whether GPU clocks are currently throttled by power cap or thermal limits (1=yes, 0=no).",
            "gauge",
            snap,
            |g| {
                g.throttle
                    .as_ref()
                    .map(|t| u64::from(t.power_or_thermal_throttled))
            },
        );
    }

    let eff = &snap.serving_efficiency;
    let tok = &eff.tokens;
    write_scalar_u64(
        out,
        "fifi_serving_completed_requests_total",
        "Total completed inference requests across served routes.",
        "counter",
        tok.completed_requests,
    );
    write_scalar_u64(
        out,
        "fifi_serving_prompt_tokens_total",
        "Total prompt tokens across completed inference requests (including prefix reuse).",
        "counter",
        tok.prompt_tokens,
    );
    write_scalar_u64(
        out,
        "fifi_serving_prefill_tokens_total",
        "Total freshly prefilled prompt tokens (prompt_tokens - reused_tokens) across completed requests.",
        "counter",
        tok.prefill_tokens,
    );
    write_scalar_u64(
        out,
        "fifi_serving_decode_tokens_total",
        "Total generated decode tokens across completed inference requests.",
        "counter",
        tok.decode_tokens,
    );
    write_scalar_u64(
        out,
        "fifi_serving_timely_decode_tokens_total",
        "Total generated decode tokens on completed requests that met an explicit SLO contract.",
        "counter",
        tok.timely_decode_tokens,
    );
    write_scalar_f64(
        out,
        "fifi_serving_prefill_seconds_total",
        "Cumulative request prefill time in seconds across completed requests.",
        "counter",
        (tok.prefill_time_us as f64) / 1_000_000.0,
    );
    write_scalar_f64(
        out,
        "fifi_serving_decode_seconds_total",
        "Cumulative request decode time in seconds across completed requests.",
        "counter",
        (tok.decode_time_us as f64) / 1_000_000.0,
    );

    if let Some(v) = eff.joules_per_completed_request {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_joules_per_completed_request",
            "Request-level cumulative GPU joules per completed request (includes prefill, decode, and idle).",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.joules_per_total_token {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_joules_per_total_token",
            "Request-level cumulative GPU joules per total processed token (prefill + decode).",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.total_tokens_per_joule {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_total_tokens_per_joule",
            "Request-level total processed tokens (prefill + decode) per GPU joule.",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.joules_per_decode_token_request_level {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_joules_per_decode_token_request_level",
            "Request-level cumulative GPU joules divided by generated decode tokens (includes prefill energy).",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.decode_tokens_per_joule_request_level {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_decode_tokens_per_joule_request_level",
            "Request-level generated decode tokens per total GPU joule (includes prefill energy).",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.joules_per_prefill_token_phase_est {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_joules_per_prefill_token_phase_est",
            "Phase-attributed estimate of active GPU joules per freshly prefilled token (time-share weighted).",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.prefill_tokens_per_joule_phase_est {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_prefill_tokens_per_joule_phase_est",
            "Phase-attributed estimate of freshly prefilled tokens per active GPU joule (time-share weighted).",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.joules_per_decode_token_phase_est {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_joules_per_decode_token_phase_est",
            "Phase-attributed estimate of active GPU joules per decode token (time-share weighted).",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.decode_tokens_per_joule_phase_est {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_decode_tokens_per_joule_phase_est",
            "Phase-attributed estimate of decode tokens per active GPU joule (time-share weighted).",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.timely_decode_tokens_per_joule {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_timely_decode_tokens_per_joule",
            "SLO-timely generated decode tokens per total GPU joule.",
            "gauge",
            v,
        );
    }
    if let Some(v) = eff.joules_per_timely_decode_token {
        write_scalar_f64(
            out,
            "fifi_serving_gpu_joules_per_timely_decode_token",
            "Total GPU joules per SLO-timely generated decode token.",
            "gauge",
            v,
        );
    }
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
        // Default-off: no NVML GPU or dormant metrics emitted when disabled.
        assert!(!text.contains("fifi_nvml_telemetry_available"));
        assert!(!text.contains("fifi_gpu_power_watts"));
        assert!(!text.contains("fifi_dormant_"));
    }

    #[test]
    fn dormant_metrics_render_only_when_armed_and_peer_family_only_when_attached() {
        use crate::sched::job::{DormantReport, PeerTierReport};
        use crate::sched::worker::EngineMetricsSnapshot;

        let base_snap = EngineMetricsSnapshot {
            state: EngineState::Ready,
            live: 0,
            queued: 0,
            ticks: Default::default(),
            admission: Default::default(),
            slo: Default::default(),
            dormant: None,
            moe_heat: None,
            moe_evict: None,
            session_park: None,
            resource_ledger: None,
            decision: None,
        };
        let mut out = String::new();
        render_dormant_metrics(
            &mut out,
            &[EngineRow {
                id: "e1".to_string(),
                model: "model-a".to_string(),
                snapshot: base_snap,
                kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
            }],
        );
        assert!(out.is_empty(), "unarmed engine emits no dormant metrics");

        let exact_no_peer = DormantReport {
            mode: "exact",
            compacted: false,
            hot_kv_bytes: 64_000,
            dense_kv_bytes: 128_000,
            peak_park_bytes: 32_000,
            nvme_write_bytes: 8_192,
            nvme_read_bytes: 4_096,
            blocks_demoted: 12,
            blocks_promoted: 7,
            fault_visits: 3,
            zero_fault_visits: 9,
            recall_us_p50: 125,
            recall_us_p95: 450,
            recall_us_p99: 910,
            recall_us_mean: 200,
            prefill_select_us: 0,
            prefill_waves_us: 0,
            peer: PeerTierReport::default(),
        };
        let mut snap_exact = base_snap;
        snap_exact.dormant = Some(exact_no_peer);
        out.clear();
        render_dormant_metrics(
            &mut out,
            &[EngineRow {
                id: "e1".to_string(),
                model: "model-a".to_string(),
                snapshot: snap_exact,
                kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
            }],
        );
        for expected in [
            "fifi_dormant_hot_kv_bytes{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 64000",
            "fifi_dormant_dense_kv_bytes{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 128000",
            "fifi_dormant_peak_park_bytes{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 32000",
            "fifi_dormant_nvme_write_bytes_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 8192",
            "fifi_dormant_nvme_read_bytes_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 4096",
            "fifi_dormant_blocks_demoted_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 12",
            "fifi_dormant_blocks_promoted_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 7",
            "fifi_dormant_recall_us_p95{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 450",
        ] {
            assert!(out.contains(expected), "missing `{expected}` in:\n{out}");
        }
        assert!(
            !out.contains("fifi_dormant_peer_"),
            "peer family must stay hidden when peer is inactive:\n{out}"
        );

        let mut with_peer = exact_no_peer;
        with_peer.peer = PeerTierReport {
            blocks_parked: 5,
            blocks_recalled: 2,
            blocks_spilled: 1,
            bytes_h2p: 40_960,
            bytes_p2h: 16_384,
            bytes_spilled: 8_192,
        };
        let mut snap_peer = base_snap;
        snap_peer.dormant = Some(with_peer);
        out.clear();
        render_dormant_metrics(
            &mut out,
            &[EngineRow {
                id: "e1".to_string(),
                model: "model-a".to_string(),
                snapshot: snap_peer,
                kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
            }],
        );
        for expected in [
            "fifi_dormant_peer_blocks_parked_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 5",
            "fifi_dormant_peer_blocks_recalled_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 2",
            "fifi_dormant_peer_blocks_spilled_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 1",
            "fifi_dormant_peer_bytes_h2p_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 40960",
            "fifi_dormant_peer_bytes_p2h_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 16384",
            "fifi_dormant_peer_bytes_spilled_total{engine=\"e1\",model=\"model-a\",mode=\"exact\"} 8192",
        ] {
            assert!(out.contains(expected), "missing `{expected}` in:\n{out}");
        }
    }

    #[tokio::test]
    async fn nvml_metrics_render_when_attached_and_slo_list_exposes_gpu_telemetry() {
        use crate::capability::nvml::{DEFAULT_SAMPLE_INTERVAL, NvmlSampler};

        let engine = testkit::engine(testkit::script("hello"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let sampler = NvmlSampler::unavailable(
            "test-unavailable".to_string(),
            DEFAULT_SAMPLE_INTERVAL,
            state.serving_counters(),
        );
        state.attach_nvml_telemetry(sampler);
        let app = router(state);

        // Complete one request so serving counters increment via reqlog.
        let req = testkit::post_json(
            "/v1/chat/completions",
            &json!({"model": "model-a", "messages": [{"role": "user", "content": "hi"}]}),
        );
        let (st, _, _) = testkit::send(&app, req).await;
        assert_eq!(st, StatusCode::OK);

        let (st, _, body) =
            testkit::send(&app, testkit::get("/metrics", Some(testkit::API_KEY))).await;
        assert_eq!(st, StatusCode::OK);
        let text = String::from_utf8(body.to_vec()).expect("utf8");
        assert!(text.contains("fifi_nvml_telemetry_available 0"));
        assert!(text.contains("fifi_serving_completed_requests_total 1"));
        assert!(text.contains("fifi_serving_decode_tokens_total "));

        let (st, _, raw) =
            testkit::send(&app, testkit::get("/v1/slo", Some(testkit::API_KEY))).await;
        assert_eq!(st, StatusCode::OK);
        let doc: serde_json::Value = serde_json::from_slice(&raw).expect("json");
        assert_eq!(doc["gpu_telemetry"]["available"], false);
        assert_eq!(
            doc["gpu_telemetry"]["unavailable_reason"],
            "test-unavailable"
        );
        assert_eq!(
            doc["gpu_telemetry"]["serving_efficiency"]["tokens"]["completed_requests"],
            1
        );
    }

    #[tokio::test]
    async fn nvml_metrics_render_per_gpu_uuid_labels_and_efficiency_families() {
        use crate::capability::nvml::{
            EnergySource, GpuIdentity, GpuSnapshot, NvmlSampler, decode_throttle_reasons,
        };

        let engine = testkit::engine(testkit::script("hello world"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let gpu = GpuSnapshot {
            identity: GpuIdentity {
                index: 0,
                uuid: "GPU-1234-abcd".to_string(),
                name: "NVIDIA GeForce RTX 3090".to_string(),
                pci_bus_id: "00000000:01:00.0".to_string(),
            },
            power_watts: Some(305.5),
            power_limit_watts: Some(325.0),
            energy_joules_total: 250.0,
            active_energy_joules_total: 200.0,
            idle_energy_joules_total: 50.0,
            energy_source: EnergySource::HardwareCounter,
            temperature_celsius: Some(67),
            gpu_utilization_pct: Some(98),
            memory_utilization_pct: Some(85),
            clock_graphics_mhz: Some(1710),
            clock_memory_mhz: Some(9751),
            memory_used_bytes: Some(21_000_000_000),
            memory_total_bytes: Some(25_769_803_776),
            throttle: Some(decode_throttle_reasons(0x004)),
        };
        state.attach_nvml_telemetry(NvmlSampler::from_static_snapshot_for_test(
            vec![gpu],
            12,
            state.serving_counters(),
        ));
        let app = router(state);

        let req = testkit::post_json(
            "/v1/chat/completions",
            &json!({"model": "model-a", "messages": [{"role": "user", "content": "hi"}]}),
        );
        let (st, _, _) = testkit::send(&app, req).await;
        assert_eq!(st, StatusCode::OK);

        let (st, _, body) =
            testkit::send(&app, testkit::get("/metrics", Some(testkit::API_KEY))).await;
        assert_eq!(st, StatusCode::OK);
        let text = String::from_utf8(body.to_vec()).expect("utf8");
        let lbl = "gpu_uuid=\"GPU-1234-abcd\",gpu_index=\"0\",gpu_name=\"NVIDIA GeForce RTX 3090\",pci_bus_id=\"00000000:01:00.0\"";
        for expected in [
            "fifi_nvml_telemetry_available 1",
            "fifi_nvml_samples_total 12",
            &format!("fifi_gpu_power_watts{{{lbl}}} 305.500000"),
            &format!("fifi_gpu_power_limit_watts{{{lbl}}} 325.000000"),
            &format!(
                "fifi_gpu_energy_joules_total{{{lbl},energy_source=\"hardware_counter\"}} 250.000000"
            ),
            &format!("fifi_gpu_active_energy_joules_total{{{lbl}}} 200.000000"),
            &format!("fifi_gpu_idle_energy_joules_total{{{lbl}}} 50.000000"),
            &format!("fifi_gpu_temperature_celsius{{{lbl}}} 67"),
            &format!("fifi_gpu_utilization_ratio{{{lbl}}} 0.980000"),
            &format!("fifi_gpu_clock_graphics_mhz{{{lbl}}} 1710"),
            &format!("fifi_gpu_clock_memory_mhz{{{lbl}}} 9751"),
            &format!("fifi_gpu_memory_used_bytes{{{lbl}}} 21000000000"),
            &format!("fifi_gpu_throttle_reasons_mask{{{lbl}}} 4"),
            &format!("fifi_gpu_power_thermal_throttled{{{lbl}}} 1"),
            "fifi_serving_completed_requests_total 1",
            "fifi_serving_gpu_joules_per_completed_request 250.000000",
            "fifi_serving_gpu_joules_per_decode_token_request_level ",
        ] {
            assert!(text.contains(expected), "missing `{expected}` in:\n{text}");
        }
    }

    #[tokio::test]
    async fn nvml_metrics_omit_unavailable_energy_source_and_idle_zero_token_ratios() {
        use crate::capability::nvml::{EnergySource, GpuIdentity, GpuSnapshot, NvmlSampler};

        let engine = testkit::engine(testkit::script("ok"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "model-a", &engine, 4_096);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let gpu_no_energy = GpuSnapshot {
            identity: GpuIdentity {
                index: 0,
                uuid: "GPU-no-energy".to_string(),
                name: "Test GPU".to_string(),
                pci_bus_id: "00000000:01:00.0".to_string(),
            },
            power_watts: None,
            power_limit_watts: None,
            energy_joules_total: 0.0,
            active_energy_joules_total: 0.0,
            idle_energy_joules_total: 0.0,
            energy_source: EnergySource::Unavailable,
            temperature_celsius: Some(42),
            gpu_utilization_pct: Some(0),
            memory_utilization_pct: Some(0),
            clock_graphics_mhz: None,
            clock_memory_mhz: None,
            memory_used_bytes: None,
            memory_total_bytes: None,
            throttle: None,
        };
        state.attach_nvml_telemetry(NvmlSampler::from_static_snapshot_for_test(
            vec![gpu_no_energy],
            2,
            state.serving_counters(),
        ));
        let app = router(state);

        let (st, _, body) =
            testkit::send(&app, testkit::get("/metrics", Some(testkit::API_KEY))).await;
        assert_eq!(st, StatusCode::OK);
        let text = String::from_utf8(body.to_vec()).expect("utf8");
        assert!(text.contains("fifi_gpu_temperature_celsius{"));
        assert!(!text.contains("fifi_gpu_energy_joules_total"));
        assert!(!text.contains("fifi_gpu_active_energy_joules_total"));
        assert!(!text.contains("fifi_gpu_idle_energy_joules_total"));
        assert!(!text.contains("fifi_serving_gpu_total_tokens_per_joule"));
        assert!(!text.contains("fifi_serving_gpu_decode_tokens_per_joule_request_level"));
        assert!(!text.contains("fifi_honeycomb_"));
        assert!(!text.contains("fifi_gdn_anchor"));
    }

    #[test]
    fn session_park_metrics_render_when_armed_and_omit_when_absent() {
        let mut row = EngineRow {
            id: "e1".into(),
            model: "qwen36".into(),
            snapshot: crate::sched::worker::EngineMetricsSnapshot {
                state: EngineState::Ready,
                live: 0,
                queued: 0,
                ticks: Default::default(),
                admission: Default::default(),
                slo: Default::default(),
                dormant: None,
                moe_heat: None,
                moe_evict: None,
                session_park: None,
                resource_ledger: None,
                decision: None,
            },
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
        };
        let mut out = String::new();
        render_session_park_metrics(&mut out, std::slice::from_ref(&row));
        assert!(out.is_empty());

        let tel = crate::family::session_park::SessionParkTelemetry::default();
        tel.set_armed(true);
        tel.record_park(
            crate::family::session_park::ParkReason::IdleTurnEnd,
            4096,
            128,
        );
        tel.record_reclaim_duration(2_500_000);
        tel.set_allocated_cells(256);
        tel.set_allocated_cells(64);
        tel.record_anchor_hit(crate::family::session_park::AnchorKind::TurnPreThink);
        tel.record_arbitrage_shadow(crate::family::session_park::ArbitrageShadowDecision::ParkKv);
        tel.inc_shared_disk_autowire_failures(1);
        tel.set_anchor_gauges(3, 12_288);
        tel.set_storage_gauges(0, 1, 512, 4096, 0);
        row.snapshot.session_park = Some(tel.snapshot());

        render_session_park_metrics(&mut out, &[row]);
        for expected in [
            "fifi_honeycomb_parked_sessions_total{engine=\"e1\",model=\"qwen36\",reason=\"idle_turn_end\"} 1",
            "fifi_honeycomb_reclaimed_vram_bytes_total{engine=\"e1\",model=\"qwen36\"} 4096",
            "fifi_honeycomb_reclaimed_cells_total{engine=\"e1\",model=\"qwen36\"} 128",
            "fifi_honeycomb_reclaim_duration_seconds_sum{engine=\"e1\",model=\"qwen36\"} 0.002500000",
            "fifi_honeycomb_reclaim_count_total{engine=\"e1\",model=\"qwen36\"} 1",
            "fifi_honeycomb_peak_allocated_cells{engine=\"e1\",model=\"qwen36\"} 256",
            "fifi_honeycomb_live_allocated_cells{engine=\"e1\",model=\"qwen36\"} 64",
            "fifi_honeycomb_alloc_deferrals_total{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_gdn_anchors_live{engine=\"e1\",model=\"qwen36\"} 3",
            "fifi_gdn_anchors_bytes{engine=\"e1\",model=\"qwen36\"} 12288",
            "fifi_gdn_anchor_hits_total{engine=\"e1\",model=\"qwen36\",kind=\"turn_pre_think\"} 1",
            "fifi_honeycomb_arbitrage_shadow_total{engine=\"e1\",model=\"qwen36\",decision=\"park_kv\"} 1",
            "fifi_honeycomb_shared_disk_quota_bytes{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_honeycomb_shared_disk_kv_used_bytes{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_honeycomb_shared_disk_honeycomb_used_bytes{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_honeycomb_nvme_physical_bytes{engine=\"e1\",model=\"qwen36\"} 4096",
            "fifi_honeycomb_shared_disk_kv_in_flight_bytes{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_honeycomb_shared_disk_honeycomb_in_flight_bytes{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_honeycomb_shared_disk_kv_active_readers{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_honeycomb_shared_disk_honeycomb_active_readers{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_honeycomb_shared_disk_contention_total{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_honeycomb_shared_disk_autowire_failures_total{engine=\"e1\",model=\"qwen36\"} 1",
        ] {
            assert!(out.contains(expected), "missing `{expected}` in:\n{out}");
        }
    }

    #[test]
    fn moe_heat_metrics_render_only_when_armed_with_evict_pct_labels() {
        use crate::family::mem::moe_heat::{MoeHeatConfig, MoeHeatGeometry, MoeHeatTracker};
        use crate::sched::worker::EngineMetricsSnapshot;

        let mut row = EngineRow {
            id: "e1".into(),
            model: "qwen36".into(),
            snapshot: EngineMetricsSnapshot {
                state: EngineState::Ready,
                live: 0,
                queued: 0,
                ticks: Default::default(),
                admission: Default::default(),
                slo: Default::default(),
                dormant: None,
                moe_heat: None,
                moe_evict: None,
                session_park: None,
                resource_ledger: None,
                decision: None,
            },
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
        };
        let mut out = String::new();
        render_moe_heat_metrics(&mut out, std::slice::from_ref(&row));
        assert!(out.is_empty(), "unarmed engine emits no moe_heat metrics");

        let geom = MoeHeatGeometry::with_default_granule(2, 20, 2, 1_000_000, 10_000);
        let cfg = MoeHeatConfig {
            staging_reserve_bytes: 0,
            ..MoeHeatConfig::default()
        };
        let mut tracker = MoeHeatTracker::new(geom, cfg).expect("tracker");
        tracker.observe_layer(0, false, 1, &[0, 19]);
        tracker.observe_layer(1, false, 1, &[0, 19]);
        row.snapshot.moe_heat = Some(tracker.report());

        render_moe_heat_metrics(&mut out, &[row]);
        for expected in [
            "fifi_moe_heat_decode_tokens_total{engine=\"e1\",model=\"qwen36\"} 1",
            "fifi_moe_heat_unique_decode_experts_pct{engine=\"e1\",model=\"qwen36\"} 10.00",
            "fifi_moe_heat_gross_evicted_bytes{engine=\"e1\",model=\"qwen36\",evict_pct=\"5\"} 2000000",
            "fifi_moe_heat_net_reclaimable_bytes{engine=\"e1\",model=\"qwen36\",evict_pct=\"5\"} 2000000",
            "fifi_moe_heat_decode_misses_total{engine=\"e1\",model=\"qwen36\",evict_pct=\"20\"} 2",
            "fifi_moe_heat_decode_hit_rate_pct{engine=\"e1\",model=\"qwen36\",evict_pct=\"20\"} 50.0000",
            "fifi_moe_heat_decode_misses_per_token{engine=\"e1\",model=\"qwen36\",evict_pct=\"20\"} 2.0000",
            "fifi_moe_heat_est_reload_ms_per_token{engine=\"e1\",model=\"qwen36\",evict_pct=\"20\"} 0.1250",
        ] {
            assert!(out.contains(expected), "missing `{expected}` in:\n{out}");
        }
        assert!(!out.contains("fifi_moe_heat_gpu_"));
        assert!(!out.contains("fifi_moe_heat_epoch_"));
    }

    #[test]
    fn moe_heat_gpu_and_compare_metrics_render_distinct_families() {
        use crate::family::mem::moe_heat::{
            MoeHeatConfig, MoeHeatEpochTracker, MoeHeatGeometry, MoeHeatGpuStats, MoeHeatMode,
            MoeHeatTracker,
        };
        use crate::sched::worker::EngineMetricsSnapshot;

        let geom = MoeHeatGeometry::with_default_granule(1, 20, 2, 1_000_000, 10_000);
        let gpu_cfg = MoeHeatConfig {
            mode: MoeHeatMode::Gpu,
            staging_reserve_bytes: 0,
            ..MoeHeatConfig::default()
        };
        let mut epoch = MoeHeatEpochTracker::new(geom, gpu_cfg).expect("epoch");
        let mut dec = vec![0u32; 20];
        dec[0] = 4;
        dec[1] = 4;
        epoch.ingest_epoch_deltas(&dec, &[0u32; 20]);
        let gpu_row = EngineRow {
            id: "e1".into(),
            model: "qwen36".into(),
            snapshot: EngineMetricsSnapshot {
                state: EngineState::Ready,
                live: 0,
                queued: 0,
                ticks: Default::default(),
                admission: Default::default(),
                slo: Default::default(),
                dormant: None,
                moe_heat: Some(epoch.report(Some(MoeHeatGpuStats {
                    device_bytes: 160,
                    pinned_bytes: 320,
                    epochs_enqueued: 3,
                    epochs_completed: 2,
                    epochs_skipped_busy: 0,
                    handoff_us_avg: 12,
                    handoff_us_max: 19,
                    graph_captures: 1,
                    graph_replays: 42,
                }))),
                moe_evict: None,
                session_park: None,
                resource_ledger: None,
                decision: None,
            },
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
        };
        let mut out_gpu = String::new();
        render_moe_heat_metrics(&mut out_gpu, &[gpu_row]);
        assert!(
            out_gpu.contains("fifi_moe_heat_gpu_device_bytes{engine=\"e1\",model=\"qwen36\"} 160")
        );
        assert!(
            out_gpu.contains(
                "fifi_moe_heat_gpu_graph_replays_total{engine=\"e1\",model=\"qwen36\"} 42"
            )
        );
        assert!(
            !out_gpu.contains("fifi_moe_heat_decode_misses_total"),
            "gpu mode must not emit synthetic shadow miss metrics"
        );

        let cmp_cfg = MoeHeatConfig {
            mode: MoeHeatMode::Compare,
            epoch_steps: 2,
            staging_reserve_bytes: 0,
            ..MoeHeatConfig::default()
        };
        let mut cmp = MoeHeatTracker::new(geom, cmp_cfg).expect("compare");
        cmp.observe_layer(0, false, 1, &[0, 19]);
        cmp.on_step_end(false);
        let cmp_row = EngineRow {
            id: "e1".into(),
            model: "qwen36".into(),
            snapshot: EngineMetricsSnapshot {
                state: EngineState::Ready,
                live: 0,
                queued: 0,
                ticks: Default::default(),
                admission: Default::default(),
                slo: Default::default(),
                dormant: None,
                moe_heat: Some(cmp.report()),
                moe_evict: None,
                session_park: None,
                resource_ledger: None,
                decision: None,
            },
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
        };
        let mut out_cmp = String::new();
        render_moe_heat_metrics(&mut out_cmp, &[cmp_row]);
        for expected in [
            "fifi_moe_heat_epoch_cold_overlap_pct{engine=\"e1\",model=\"qwen36\",evict_pct=\"20\"}",
            "fifi_moe_heat_epoch_false_cold_lookups_total{engine=\"e1\",model=\"qwen36\",evict_pct=\"20\"}",
            "fifi_moe_heat_epoch_false_cold_rate_pct{engine=\"e1\",model=\"qwen36\",evict_pct=\"20\"}",
            "fifi_moe_heat_epoch_extra_decode_pcie_bytes{engine=\"e1\",model=\"qwen36\",evict_pct=\"20\"}",
        ] {
            assert!(
                out_cmp.contains(expected),
                "missing `{expected}` in:\n{out_cmp}"
            );
        }
    }

    #[test]
    fn moe_evict_metrics_render_only_when_armed() {
        use crate::family::mem::moe_evict::MoeEvictReport;
        let mut row = EngineRow {
            id: "e1".into(),
            model: "qwen36".into(),
            snapshot: EngineMetricsSnapshot {
                state: EngineState::Ready,
                live: 0,
                queued: 0,
                ticks: Default::default(),
                admission: Default::default(),
                slo: Default::default(),
                dormant: None,
                moe_heat: None,
                moe_evict: None,
                session_park: None,
                resource_ledger: None,
                decision: None,
            },
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
        };
        let mut out = String::new();
        render_moe_evict_metrics(&mut out, std::slice::from_ref(&row));
        assert!(out.is_empty(), "unarmed engine emits no moe_evict metrics");

        row.snapshot.moe_evict = Some(MoeEvictReport {
            enabled: true,
            total_experts: 10240,
            evicted_experts: 512,
            gross_evicted_bytes: 905_969_664,
            net_reclaimed_bytes: 838_860_800,
            net_extra_kv_cells: 77_056,
            projected_decode_reload_us_per_tok: 14.5,
            projected_prefill_bytes_per_k_tok: 128_000_000,
            observed_pcie_gb_s: 15.25,
            prior_pcie_gb_s: 22.4,
            calibrated_pcie_gb_s: Some(15.25),
            bandwidth_is_measured: true,
            bandwidth_samples: 12,
            evictions_committed_total: 512,
            restorations_committed_total: 0,
            swaps_committed_total: 7,
            swap_bytes_total: 12_386_304,
            physical_reloads_total: 12,
            physical_reload_bytes_total: 21_233_664,
            physical_reload_us_total: 1_450,
            graph_invalidations_total: 1,
            mailbox_decode_misses_total: 3,
            observed_backing_is_nvme: true,
            observed_active_sessions: 8,
            ..Default::default()
        });
        render_moe_evict_metrics(&mut out, std::slice::from_ref(&row));
        for expected in [
            "fifi_moe_evict_enabled{engine=\"e1\",model=\"qwen36\"} 1",
            "fifi_moe_evict_evicted_experts{engine=\"e1\",model=\"qwen36\"} 512",
            "fifi_moe_evict_net_extra_kv_cells{engine=\"e1\",model=\"qwen36\"} 77056",
            "fifi_moe_evict_projected_decode_reload_us_per_tok{engine=\"e1\",model=\"qwen36\"} 14.5000",
            "fifi_moe_evict_observed_pcie_gb_s{engine=\"e1\",model=\"qwen36\"} 15.2500",
            "fifi_moe_evict_prior_pcie_gb_s{engine=\"e1\",model=\"qwen36\"} 22.4000",
            "fifi_moe_evict_pcie_link_available{engine=\"e1\",model=\"qwen36\"} 0",
            "fifi_moe_evict_bandwidth_calibrated{engine=\"e1\",model=\"qwen36\"} 1",
            "fifi_moe_evict_bandwidth_samples{engine=\"e1\",model=\"qwen36\"} 12",
            "fifi_moe_evict_swaps_committed_total{engine=\"e1\",model=\"qwen36\"} 7",
            "fifi_moe_evict_swap_bytes_total{engine=\"e1\",model=\"qwen36\"} 12386304",
            "fifi_moe_evict_graph_invalidations_total{engine=\"e1\",model=\"qwen36\"} 1",
            "fifi_moe_evict_mailbox_decode_misses_total{engine=\"e1\",model=\"qwen36\"} 3",
            "fifi_moe_evict_observed_backing_is_nvme{engine=\"e1\",model=\"qwen36\"} 1",
            "fifi_moe_evict_observed_active_sessions{engine=\"e1\",model=\"qwen36\"} 8",
        ] {
            assert!(out.contains(expected), "missing `{expected}` in:\n{out}");
        }

        row.snapshot.moe_evict.as_mut().unwrap().pcie_link =
            Some(crate::family::mem::resource_cost::PcieLinkState {
                generation: 3,
                width: 4,
            });
        out.clear();
        render_moe_evict_metrics(&mut out, std::slice::from_ref(&row));
        assert!(
            out.contains("fifi_moe_evict_pcie_link_available{engine=\"e1\",model=\"qwen36\"} 1")
        );
    }

    #[test]
    fn kv_transform_metrics_render_only_when_active() {
        let mut row = EngineRow {
            id: "e1".into(),
            model: "qwen36".into(),
            snapshot: EngineMetricsSnapshot {
                state: EngineState::Ready,
                live: 0,
                queued: 0,
                ticks: Default::default(),
                admission: Default::default(),
                slo: Default::default(),
                dormant: None,
                moe_heat: None,
                moe_evict: None,
                session_park: None,
                resource_ledger: None,
                decision: None,
            },
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
        };
        let mut out = String::new();
        render_kv_transform_metrics(&mut out, std::slice::from_ref(&row));
        assert!(out.is_empty(), "identity KV transform emits no metric");

        row.kv_transform = crate::family::kv_format::KvTransformMeta::FWHT_Q8_D256;
        render_kv_transform_metrics(&mut out, &[row]);
        assert!(
            out.contains(
                "fifi_engine_kv_transform_info{engine=\"e1\",model=\"qwen36\",basis=\"fwht256\",sign=\"sm64v1\",sink=\"none\",repr=\"native\"} 1"
            ),
            "expected KV transform gauge in:\n{out}"
        );
    }

    #[test]
    fn decision_metrics_render_only_for_decision_engines() {
        let mut row = EngineRow {
            id: "d1".into(),
            model: "sensenova".into(),
            snapshot: EngineMetricsSnapshot {
                state: EngineState::Ready,
                live: 0,
                queued: 0,
                ticks: Default::default(),
                admission: Default::default(),
                slo: Default::default(),
                dormant: None,
                moe_heat: None,
                moe_evict: None,
                session_park: None,
                resource_ledger: None,
                decision: None,
            },
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
        };
        let mut out = String::new();
        write_decision_metrics(&mut out, std::slice::from_ref(&row));
        assert!(
            out.is_empty(),
            "non-decision engines emit no decision series"
        );

        row.snapshot.decision = Some(crate::sched::decision_sched::DecisionMetricsSnapshot {
            requests_total: 10,
            succeeded_total: 7,
            failed_total: 2,
            cancelled_total: 1,
            questions_total: 19,
            prompt_tokens_total: 4096,
            exec_ns_total: 5_000_000,
            queue_wait_ns_total: 1_500_000,
            max_exec_ns: 900_000,
            max_queue_wait_ns: 600_000,
            queue_depth_max: 4,
            burst_reorders_total: 3,
            burst_starvation_promotions_total: 1,
            burst_sched_enabled: true,
        });
        write_decision_metrics(&mut out, &[row]);
        for expected in [
            "fifi_decision_requests_total{engine=\"d1\",model=\"sensenova\"} 10",
            "fifi_decision_succeeded_total{engine=\"d1\",model=\"sensenova\"} 7",
            "fifi_decision_failed_total{engine=\"d1\",model=\"sensenova\"} 2",
            "fifi_decision_cancelled_total{engine=\"d1\",model=\"sensenova\"} 1",
            "fifi_decision_questions_total{engine=\"d1\",model=\"sensenova\"} 19",
            "fifi_decision_prompt_tokens_total{engine=\"d1\",model=\"sensenova\"} 4096",
            "fifi_decision_exec_ns_total{engine=\"d1\",model=\"sensenova\"} 5000000",
            "fifi_decision_queue_wait_ns_total{engine=\"d1\",model=\"sensenova\"} 1500000",
            "fifi_decision_max_exec_ns{engine=\"d1\",model=\"sensenova\"} 900000",
            "fifi_decision_max_queue_wait_ns{engine=\"d1\",model=\"sensenova\"} 600000",
            "fifi_decision_queue_depth_max{engine=\"d1\",model=\"sensenova\"} 4",
            "fifi_decision_burst_reorders_total{engine=\"d1\",model=\"sensenova\"} 3",
            "fifi_decision_burst_starvation_promotions_total{engine=\"d1\",model=\"sensenova\"} 1",
            "fifi_decision_burst_sched_enabled{engine=\"d1\",model=\"sensenova\"} 1",
        ] {
            assert!(out.contains(expected), "missing `{expected}` in:\n{out}");
        }
    }

    #[tokio::test]
    async fn resource_ledger_metrics_render_all_twelve_quantities_over_http_without_unified_double_count()
     {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceMetrics,
        };

        let engine = testkit::engine(testkit::script("ok"));
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let entry = testkit::entry("e1", "mellum-mlx", &engine, 32_768);
        let state = Arc::new(AppState::new(testkit::API_KEY, vec![entry]));
        let app = router(state);

        // Unattached engine emits no resource_ledger metrics by default.
        let (st, _, body0) =
            testkit::send(&app, testkit::get("/metrics", Some(testkit::API_KEY))).await;
        assert_eq!(st, StatusCode::OK);
        let text0 = String::from_utf8(body0.to_vec()).expect("utf8");
        assert!(!text0.contains("fifi_resource_ledger_"));

        // Attach a unified-memory ledger with mirrored host+device DenseWeights to verify HTTP
        // exposition and single-pool anti-double-counting across all 12 metrics.
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let ledger = Arc::new(ResourceLedger::unified(36 * gib, Some(28 * gib)));
        let weights = ResourceMetrics {
            logical_bytes: 12 * gib,
            backed_bytes: 12 * gib,
            occupied_bytes: 12 * gib,
            live_bytes: 12 * gib,
            peak_live_bytes: 12 * gib,
            shared_bytes: 12 * gib,
            ..ResourceMetrics::default()
        };
        ledger.set_category_for_test(
            PhysicalMemoryDomain::HostRam,
            ResourceCategory::DenseWeights,
            weights,
        );
        ledger.set_category_for_test(
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::DenseWeights,
            weights,
        );
        ledger.set_category_for_test(
            PhysicalMemoryDomain::UnifiedMemory,
            ResourceCategory::GlobalKv,
            ResourceMetrics {
                logical_bytes: 8 * gib,
                backed_bytes: 2 * gib,
                occupied_bytes: 512 * mib,
                live_bytes: 512 * mib,
                peak_live_bytes: gib,
                outstanding_credits: 128 * mib,
                shared_bytes: 256 * mib,
                reclaimable_bytes: 384 * mib,
                transient_peak_bytes: 64 * mib,
                pinned_bytes: 128 * mib,
                reserved_va_bytes: 4 * gib,
                quarantined_bytes: 64 * mib,
                sidecar_bytes: 32 * mib,
                padding_bytes: 16 * mib,
                ..ResourceMetrics::default()
            },
        );
        ledger.set_domain_overhead(PhysicalMemoryDomain::UnifiedMemory, 6 * gib, 2 * gib);
        engine.handle().attach_resource_ledger(ledger);

        let (st, _, body) =
            testkit::send(&app, testkit::get("/metrics", Some(testkit::API_KEY))).await;
        assert_eq!(st, StatusCode::OK);
        let text = String::from_utf8(body.to_vec()).expect("utf8");

        let base = "engine=\"e1\",model=\"mellum-mlx\"";
        for expected in [
            &format!(
                "fifi_resource_ledger_pool_capacity_bytes{{{base},topology=\"unified\"}} {}",
                36 * gib
            ),
            &format!(
                "fifi_resource_ledger_accelerator_budget_bytes{{{base},topology=\"unified\"}} {}",
                28 * gib
            ),
            &format!(
                "fifi_resource_ledger_logical_bytes{{{base},scope=\"effective_physical\"}} {}",
                20 * gib
            ),
            &format!(
                "fifi_resource_ledger_backed_bytes{{{base},scope=\"effective_physical\"}} {}",
                14 * gib
            ),
            &format!(
                "fifi_resource_ledger_occupied_bytes{{{base},scope=\"effective_physical\"}} {}",
                12 * gib + 512 * mib
            ),
            &format!(
                "fifi_resource_ledger_live_bytes{{{base},scope=\"effective_physical\"}} {}",
                12 * gib + 512 * mib
            ),
            &format!(
                "fifi_resource_ledger_peak_live_bytes{{{base},scope=\"effective_physical\"}} {}",
                13 * gib
            ),
            &format!(
                "fifi_resource_ledger_outstanding_credits{{{base},scope=\"effective_physical\"}} {}",
                128 * mib
            ),
            &format!(
                "fifi_resource_ledger_shared_bytes{{{base},scope=\"effective_physical\"}} {}",
                12 * gib + 256 * mib
            ),
            &format!(
                "fifi_resource_ledger_reclaimable_bytes{{{base},scope=\"effective_physical\"}} {}",
                384 * mib
            ),
            &format!(
                "fifi_resource_ledger_static_reserve_bytes{{{base},scope=\"effective_physical\"}} {}",
                6 * gib
            ),
            &format!(
                "fifi_resource_ledger_transient_peak_bytes{{{base},scope=\"effective_physical\"}} {}",
                64 * mib
            ),
            &format!(
                "fifi_resource_ledger_external_usage_bytes{{{base},scope=\"effective_physical\"}} {}",
                2 * gib
            ),
            &format!(
                "fifi_resource_ledger_pinned_bytes{{{base},scope=\"effective_physical\"}} {}",
                128 * mib
            ),
            &format!(
                "fifi_resource_ledger_reserved_va_bytes{{{base},scope=\"effective_physical\"}} {}",
                4 * gib
            ),
            &format!(
                "fifi_resource_ledger_quarantined_bytes{{{base},scope=\"effective_physical\"}} {}",
                64 * mib
            ),
            &format!(
                "fifi_resource_ledger_sidecar_bytes{{{base},scope=\"effective_physical\"}} {}",
                32 * mib
            ),
            &format!(
                "fifi_resource_ledger_padding_bytes{{{base},scope=\"effective_physical\"}} {}",
                16 * mib
            ),
            &format!(
                "fifi_resource_ledger_category_backed_bytes{{{base},domain=\"unified_memory\",category=\"global_kv\"}} {}",
                2 * gib
            ),
            &format!(
                "fifi_resource_ledger_category_quarantined_bytes{{{base},domain=\"unified_memory\",category=\"global_kv\"}} {}",
                64 * mib
            ),
        ] {
            assert!(text.contains(expected), "missing `{expected}` in:\n{text}");
        }
    }
}
