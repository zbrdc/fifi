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

use super::nvml::{GpuIdentity, NvmlTelemetrySnapshot};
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

    render_dormant_metrics(&mut out, &rows);
    render_moe_heat_metrics(&mut out, &rows);
    if rows.iter().any(|r| {
        r.snapshot
            .session_park
            .is_some_and(|sp| sp.armed || sp.any_nonzero())
    }) {
        render_session_park_metrics(&mut out, &rows);
    }

    if let Some(nvml) = state.nvml_telemetry() {
        render_nvml_metrics(&mut out, &nvml.snapshot());
    }

    out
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
    let write_u64 = |out: &mut String,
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
            let _ = writeln!(out, "{name}{{engine=\"{id}\",model=\"{model}\"}} {}", value(h));
        }
    };
    let write_pct = |out: &mut String,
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
    let write_frac_f64 =
        |out: &mut String,
         name: &str,
         help: &str,
         value: fn(&crate::family::mem::moe_heat::MoeShadowFractionReport) -> f64| {
            let _ = writeln!(out, "# HELP {name} {help}");
            let _ = writeln!(out, "# TYPE {name} gauge");
            for r in &armed {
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
    write_frac_u64(
        out,
        "fifi_moe_heat_decode_misses_total",
        "Cumulative batch-deduplicated demand-reload misses during decode at evict_pct.",
        "counter",
        |f| f.decode_misses,
    );
    write_frac_u64(
        out,
        "fifi_moe_heat_prefill_misses_total",
        "Cumulative batch-deduplicated demand-reload misses during prefill at evict_pct.",
        "counter",
        |f| f.prefill_misses,
    );
    write_frac_u64(
        out,
        "fifi_moe_heat_decode_miss_bytes_total",
        "Cumulative PCIe expert weight bytes required for decode reloads at evict_pct.",
        "counter",
        |f| f.decode_miss_bytes,
    );
    write_frac_f64(
        out,
        "fifi_moe_heat_decode_hit_rate_pct",
        "Decode-hot expert retention rate (percent of decode lookups hitting shadow VRAM).",
        |f| f.decode_hit_rate_bps as f64 / 100.0,
    );
    write_frac_f64(
        out,
        "fifi_moe_heat_decode_misses_per_token",
        "Mean demand-reloaded cold-expert misses per generated decode token at evict_pct.",
        |f| f.decode_misses_per_k_tokens as f64 / 1_000.0,
    );
    write_frac_f64(
        out,
        "fifi_moe_heat_est_reload_ms_per_token",
        "Projected PCIe expert reload milliseconds per generated token at evict_pct.",
        |f| f.est_decode_reload_us_per_token as f64 / 1_000.0,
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
    value: impl Fn(&super::nvml::GpuSnapshot) -> Option<f64>,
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
    value: impl Fn(&super::nvml::GpuSnapshot) -> Option<u64>,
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
            .filter(|g| g.energy_source != super::nvml::EnergySource::Unavailable)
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
                    (g.energy_source != super::nvml::EnergySource::Unavailable)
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
                    (g.energy_source != super::nvml::EnergySource::Unavailable)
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
            session_park: None,
        };
        let mut out = String::new();
        render_dormant_metrics(
            &mut out,
            &[EngineRow {
                id: "e1".to_string(),
                model: "model-a".to_string(),
                snapshot: base_snap,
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
        use crate::server::nvml::{DEFAULT_SAMPLE_INTERVAL, NvmlSampler};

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
        use crate::server::nvml::{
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
        use crate::server::nvml::{EnergySource, GpuIdentity, GpuSnapshot, NvmlSampler};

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
                session_park: None,
            },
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
        tel.set_anchor_gauges(3, 12_288);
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
                session_park: None,
            },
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
    }
}
