/**
 * Owns the metrics pipeline in the running page: the authenticated
 * `/metrics` poll, parsing, the bounded store, the status bar, and the
 * measurements of each stage. The shell creates one, applies the saved
 * settings, and tells it when the credentials or the server changed.
 *
 * Three things keep the bar honest between scrapes:
 * - any interruption (a failed fetch, a hidden tab, switching the bar
 *   off) calls `discontinue()` and abandons the request in flight, so
 *   the next scrape starts a new baseline instead of being differenced
 *   against a value from before the gap, and a late answer cannot
 *   present itself as an observation after it;
 * - a once-a-second pass re-reads freshness, so a figure that has aged
 *   past the staleness limit turns into "—" without waiting for a
 *   scrape that may never come;
 * - a terminal outcome (a refused key, a server without the route) is
 *   retried only for the reason that could fix it.
 */

import { getMetricsText } from "../api.js";
import { Diagnostics, type MetricsDiagnostics, type MetricsState } from "./diagnostics.js";
import { parseExposition } from "./parse.js";
import type { MetricsEvent } from "./observer.js";
import { MetricsPoller, type FailureKind, type ScrapeText } from "./poller.js";
import { buildStatusModel, rangeOf, type RangeId, type StatusInput } from "./status-model.js";
import { StatusBar } from "./statusbar.js";
import { SeriesStore } from "./store.js";

export interface MetricsControllerOptions {
  /** The `#status-bar` element. */
  host: HTMLElement;
  enabled: boolean;
  range: RangeId;
  intervalSec: number;
  /** Screen-reader announcement for a state change. */
  announce: (text: string) => void;
  openMonitor: () => void;
  onRangeChange: (range: RangeId) => void;
  /** Called when the diagnostics panel changes the poll interval. */
  onIntervalChange: (sec: number) => void;
  fetchText?: (signal: AbortSignal) => Promise<ScrapeText>;
  now?: () => number;
}

/** Why a stopped poll is being started again. A new key cannot add a
 *  route, and a new server build cannot fix a refused key. */
export type RetryReason = "credentials" | "server" | "explicit";

/** Families the status bar and the Monitor's metrics tab read. History is
 *  retained for these only. */
const WATCHED = [
  "fifi_serving_decode_tokens_total",
  "fifi_serving_prefill_tokens_total",
  "fifi_engine_live_jobs",
  "fifi_engine_queued_jobs",
  "fifi_sched_admitted_total",
  "fifi_sched_rejected_total",
  "fifi_sched_deferred_total",
  "fifi_gpu_power_watts",
  // The engine groups of the metrics tab.
  "fifi_sched_max_window",
  "fifi_sched_preempted_recompute_total",
  "fifi_sched_preempted_swap_total",
  "fifi_honeycomb_shared_disk_kv_used_bytes",
  "fifi_honeycomb_live_allocated_cells",
  "fifi_honeycomb_block_writes_total",
  "fifi_honeycomb_block_dedup_reused_total",
  "fifi_dormant_hot_kv_bytes",
  "fifi_dormant_dense_kv_bytes",
  "fifi_dormant_recall_us_p50",
  "fifi_dormant_recall_us_p95",
  "fifi_dormant_recall_us_p99",
  "fifi_dormant_blocks_promoted_total",
  "fifi_dormant_blocks_demoted_total",
  "fifi_dormant_nvme_read_bytes_total",
  "fifi_moe_heat_unique_decode_experts_pct",
  "fifi_moe_heat_unique_prefill_experts_pct",
  "fifi_moe_heat_expert_bytes",
  "fifi_moe_heat_gpu_graph_captures_total",
  "fifi_moe_heat_gpu_graph_replays_total",
  "fifi_moe_evict_total_experts",
  "fifi_moe_evict_graph_invalidations_total",
  "fifi_gpu_utilization_ratio",
  "fifi_gpu_memory_used_bytes",
  "fifi_gpu_temperature_celsius",
  "fifi_gpu_clock_graphics_mhz",
  "fifi_gpu_power_limit_watts",
  "fifi_gpu_energy_joules_total",
  "fifi_decision_requests_total",
  "fifi_decision_succeeded_total",
  "fifi_decision_failed_total",
  "fifi_decision_cancelled_total",
  "fifi_decision_questions_total",
  "fifi_decision_prompt_tokens_total",
  "fifi_decision_max_exec_ns",
  "fifi_decision_max_queue_wait_ns",
  "fifi_decision_queue_depth_max",
  "fifi_decision_burst_reorders_total",
  "fifi_decision_burst_starvation_promotions_total",
  "fifi_decision_burst_sched_enabled",
];

/** One hour of samples at the shortest interval, plus a small margin. */
const CAPACITY = 732;
/** Room for the watched families over a few engines and GPUs; the store
 *  drops series beyond this and says so rather than showing a partial total. */
const MAX_SERIES = 512;
const TTL_MS = 3_660_000;
/** A scrape larger than this is refused while it is being read. */
const MAX_SCRAPE_BYTES = 4 * 1024 * 1024;
/** How often freshness is re-read while the bar is visible. */
const FRESHNESS_MS = 1000;
/** A series absent for longer than this is treated as gone: at least a
 *  minute, and three staleness limits. */
const MIN_GONE_MS = 60_000;

type RenderKind = "scrape" | "event" | "tick";

declare global {
  interface Window {
    /** Read-only diagnostics for the browser tests and for support. */
    __fifiMetricsDiagnostics?: () => MetricsDiagnostics;
    /** Optional bystander that is told what the pipeline is doing. */
    __fifiMetricsObserver?: (event: MetricsEvent) => void;
  }
}

function readHeapBytes(): number | null {
  const memory = (performance as { memory?: { usedJSHeapSize?: number } }).memory;
  return typeof memory?.usedJSHeapSize === "number" ? memory.usedJSHeapSize : null;
}

export class MetricsController {
  private readonly store = new SeriesStore({ capacity: CAPACITY, ttlMs: TTL_MS, maxSeries: MAX_SERIES });
  private readonly diag = new Diagnostics();
  private readonly bar: StatusBar;
  private readonly host: HTMLElement;
  private readonly poller: MetricsPoller;
  private readonly announce: (text: string) => void;
  private readonly now: () => number;
  private enabled: boolean;
  private range: RangeId;
  private intervalMs: number;
  private state: MetricsState = "off";
  private stateDetail: string | null = null;
  private terminal: FailureKind | null = null;
  private lastFailure: string | null = null;
  /** Set when the tab is hidden; cleared by the next successful scrape. */
  private paused = false;
  private announced: string | null = null;
  private readonly listeners = new Set<() => void>();
  private freshTimer: number | null = null;

  constructor(options: MetricsControllerOptions) {
    for (const family of WATCHED) this.store.watch(family);
    this.enabled = options.enabled;
    this.range = options.range;
    this.intervalMs = Math.max(1, options.intervalSec) * 1000;
    this.announce = options.announce;
    this.now = options.now ?? Date.now;
    this.host = options.host;
    this.bar = new StatusBar(options.host, {
      onOpenMonitor: options.openMonitor,
      onRange: (range) => {
        this.range = range;
        options.onRangeChange(range);
        this.render(this.now(), "event");
      },
      onInterval: (sec) => {
        this.setIntervalSec(sec);
        options.onIntervalChange(sec);
      },
      onRetry: () => this.retry("explicit"),
      onDiagnosticsOpen: () => {
        // The panel's first paint should already carry the figures.
        if (this.bar.isDiagnosticsOpen()) this.bar.updateDiagnostics(this.diagnostics());
      },
    });
    const fetchText = options.fetchText ?? ((signal: AbortSignal) => getMetricsText(signal, MAX_SCRAPE_BYTES));
    this.poller = new MetricsPoller(
      {
        fetchText,
        now: this.now,
        setTimer: (fn, ms, purpose) => {
          // The times around the native call: a timer cannot run before the first.
          const armedAt = performance.now();
          const timer = window.setTimeout(() => {
            this.observe({ type: "timerFired", purpose, timer });
            fn();
          }, ms);
          const installedAt = performance.now();
          this.observe({ type: "timer", purpose, timer, delay: ms, armedAt, installedAt, run: fn });
          return timer;
        },
        clearTimer: (id, purpose) => {
          window.clearTimeout(id);
          this.observe({ type: "timerCleared", purpose, timer: id });
        },
        isHidden: () => document.hidden,
        onStart: (info) => this.observe({ type: "request", index: info.index, reason: info.reason }),
        onScrape: (text, at, fetchMs) => this.onScrape(text, at, fetchMs),
        onFailure: (kind, message) => this.onFailure(kind, message),
        onSettled: (info) => {
          this.diag.finished++;
          // The count changes after the outcome has rendered, so an open panel is
          // refreshed here; a terminal or abandoned request repaints nothing else.
          if (this.bar.isDiagnosticsOpen()) this.bar.updateDiagnostics(this.diagnostics());
          this.observe({
            type: "settled",
            index: info.index,
            reason: info.reason,
            outcome: info.outcome,
            state: this.state,
            detail: this.stateDetail,
            scrapes: this.diag.scrapes,
            failures: this.diag.failures,
            finished: this.diag.finished,
          });
        },
      },
      { intervalMs: this.intervalMs, maxChars: MAX_SCRAPE_BYTES }
    );
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        // The tab is not observing any more; say so rather than let the
        // next scrape bridge the silence, and do not let a scrape that
        // was already on its way land as an observation after it.
        this.store.discontinue(this.now());
        this.poller.invalidate();
        // What is on screen was true of the last scrape, so it is
        // repainted now rather than left to look live, and the bar says
        // that observation is interrupted until a scrape succeeds.
        this.paused = true;
        this.render(this.now(), "event");
      } else {
        this.observe({ type: "return" });
        // The figures on screen are older than they look until the next
        // scrape lands: repaint before fetching.
        if (this.enabled) this.render(this.now(), "event");
        // Coming back is not a reason to retry a refused key or a
        // server without the route; only what could fix those does.
        if (this.enabled && this.terminal === null) void this.poller.pollNow("return");
      }
      this.syncFreshTimer();
    });
    window.__fifiMetricsDiagnostics = () => this.diagnostics();
  }

  /** Applies the initial enabled state and starts polling when on. */
  start(): void {
    this.applyEnabled();
  }

  setEnabled(on: boolean): void {
    if (on === this.enabled) return;
    this.enabled = on;
    this.applyEnabled();
  }

  setRange(range: RangeId): void {
    if (range === this.range) return;
    this.range = range;
    this.render(this.now(), "event");
  }

  setIntervalSec(sec: number): void {
    const ms = Math.max(1, sec) * 1000;
    if (ms === this.intervalMs) return;
    this.intervalMs = ms;
    this.poller.setIntervalMs(ms);
    // An open diagnostics panel shows the interval that is now in force.
    if (this.bar.isDiagnosticsOpen()) this.bar.updateDiagnostics(this.diagnostics());
  }

  /** Polls again after something changed that could fix a stopped poll.
   *  Does nothing unless a refused key or a missing route had stopped it. */
  retry(reason: RetryReason): void {
    if (!this.enabled || this.terminal === null) return;
    if (this.terminal === "unsupported" && reason === "credentials") return;
    if (this.terminal === "unauthorized" && reason === "server") return;
    this.terminal = null;
    this.stateDetail = null;
    this.poller.start();
  }

  diagnostics(): MetricsDiagnostics {
    const stats = this.store.stats();
    return this.diag.snapshot({
      state: this.state,
      intervalMs: this.intervalMs,
      retainedSeries: stats.series,
      retainedSamples: stats.samples,
      storeBytes: stats.bytes,
      goneSeries: stats.gone,
      droppedSeries: stats.dropped,
      heapBytes: readHeapBytes(),
      statusBarNodes: this.bar.nodeCount(),
    });
  }

  private applyEnabled(): void {
    this.host.hidden = !this.enabled;
    if (!this.enabled) {
      this.poller.stop();
      this.store.discontinue(this.now());
      this.state = "off";
      this.stateDetail = null;
      this.bar.closeDiagnostics(false);
      this.syncFreshTimer();
      return;
    }
    // Turning the bar on is an explicit request to try again. Nothing is
    // current after the interruption, so the bar reads "—" until the
    // first scrape lands rather than showing what it showed before.
    this.terminal = null;
    this.lastFailure = null;
    this.state = "starting";
    this.render(this.now(), "event");
    this.poller.start();
    this.syncFreshTimer();
  }

  /**
   * Reports what the pipeline is doing to an observer installed on the page, if
   * there is one. An observer is a bystander: its errors are not allowed to
   * reach the pipeline.
   */
  private observe(event: MetricsEvent): void {
    try {
      const observer = window.__fifiMetricsObserver;
      if (typeof observer === "function") observer(event);
    } catch {
      // Nothing to do: the bar is not affected by its observer.
    }
  }

  private syncFreshTimer(): void {
    const wanted = this.enabled && !document.hidden;
    if (wanted && this.freshTimer === null) {
      this.freshTimer = window.setInterval(() => this.render(this.now(), "tick"), FRESHNESS_MS);
    } else if (!wanted && this.freshTimer !== null) {
      window.clearInterval(this.freshTimer);
      this.freshTimer = null;
    }
  }

  private staleAfterMs(): number {
    return Math.max(15_000, 3 * this.intervalMs);
  }

  private onScrape(text: string, at: number, fetchMs: number): void {
    const t0 = performance.now();
    const parsed = parseExposition(text);
    const t1 = performance.now();
    const staleAfterMs = this.staleAfterMs();
    this.store.ingest(parsed, at, {
      staleAfterMs,
      maxPairMs: staleAfterMs,
      goneAfterMs: Math.max(MIN_GONE_MS, 3 * staleAfterMs),
    });
    const t2 = performance.now();
    this.diag.fetch.push(fetchMs);
    this.diag.parse.push(t1 - t0);
    this.diag.ingest.push(t2 - t1);
    this.diag.scrapes++;
    this.diag.lastScrapeAt = at;
    this.diag.lastSuccessAt = at;
    this.diag.scrapeChars = parsed.chars;
    this.diag.scrapeSamples = parsed.samples.length;
    this.diag.malformed = parsed.malformed;
    this.diag.duplicates = parsed.duplicates;
    this.terminal = null;
    this.lastFailure = null;
    this.paused = false;
    this.render(at, "scrape");
  }

  private onFailure(kind: FailureKind, message: string): void {
    const at = this.now();
    this.diag.failures++;
    this.diag.lastScrapeAt = at;
    this.store.discontinue(at);
    if (kind === "unauthorized" || kind === "unsupported") {
      this.terminal = kind;
      this.stateDetail = null;
    } else if (kind === "timeout") {
      this.lastFailure = "timed out";
    } else if (kind === "network") {
      this.lastFailure = "server unreachable";
    } else if (kind === "oversized") {
      this.lastFailure = "scrape larger than the limit";
    } else {
      this.lastFailure = message;
    }
    this.render(at, "event");
  }

  private currentState(at: number): MetricsState {
    if (!this.enabled) return "off";
    if (this.terminal === "unauthorized") return "unauthorized";
    if (this.terminal === "unsupported") return "unsupported";
    // The tab was hidden: observation stopped, and has not resumed
    // until a scrape succeeds.
    if (this.paused) return "interrupted";
    const success = this.diag.lastSuccessAt;
    if (success === null) return this.lastFailure === null ? "starting" : "unavailable";
    // A failure ended the current readings; the next success restores them.
    if (this.lastFailure !== null) return "interrupted";
    return at - success > this.staleAfterMs() ? "stale" : "live";
  }

  /** The readings a second view draws from: the same store, range and
   *  state the status bar is showing. */
  readInput(): StatusInput {
    const at = this.now();
    const state = this.currentState(at);
    return {
      store: this.store,
      nowMs: at,
      range: rangeOf(this.range).id,
      staleAfterMs: this.staleAfterMs(),
      state,
      stateDetail: this.detailFor(state),
      lastSuccessAt: this.diag.lastSuccessAt,
    };
  }

  /** Called after every repaint, so a second view follows the same readings. */
  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private detailFor(state: MetricsState): string | null {
    return state === "interrupted" && this.lastFailure === null
      ? "tab was hidden"
      : state === "unavailable" || state === "live" || state === "stale" || state === "interrupted"
        ? this.lastFailure
        : null;
  }

  private render(at: number, kind: RenderKind): void {
    const t0 = performance.now();
    const state = this.currentState(at);
    const detail = this.detailFor(state);
    const model = buildStatusModel({
      store: this.store,
      nowMs: at,
      range: rangeOf(this.range).id,
      staleAfterMs: this.staleAfterMs(),
      state,
      stateDetail: detail,
      lastSuccessAt: this.diag.lastSuccessAt,
    });
    const changed = state !== this.state || detail !== this.stateDetail;
    // The state is recorded before any snapshot is taken, so an open
    // diagnostics panel describes the state the bar is now in.
    this.state = state;
    this.stateDetail = detail;
    this.bar.update(model);
    this.observe({ type: "state", state, detail });
    // The panel's figures only move with a scrape; a freshness pass
    // leaves them alone unless the state itself changed.
    if ((kind !== "tick" || changed) && this.bar.isDiagnosticsOpen()) this.bar.updateDiagnostics(this.diagnostics());
    const cost = performance.now() - t0;
    if (kind === "tick") this.diag.tick.push(cost);
    else this.diag.render.push(cost);
    if (state !== this.announced) {
      this.announced = state;
      if (state !== "live" && state !== "starting" && state !== "off") this.announce("Metrics: " + model.stateText);
    }
    for (const listener of this.listeners) listener();
  }
}
