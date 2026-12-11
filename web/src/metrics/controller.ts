/**
 * Owns the metrics pipeline in the running page: the authenticated
 * `/metrics` poll, parsing, the bounded store, the status bar, and the
 * measurements of each stage. The shell creates one, applies the saved
 * settings, and asks it to retry after the API key changes.
 */

import { getMetricsText } from "../api.js";
import { Diagnostics, type MetricsDiagnostics, type MetricsState } from "./diagnostics.js";
import { parseExposition } from "./parse.js";
import { MetricsPoller, type FailureKind, type ScrapeText } from "./poller.js";
import { buildStatusModel, rangeOf, type RangeId } from "./status-model.js";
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

/** Families the status bar reads. History is retained for these only. */
const WATCHED = [
  "fifi_serving_decode_tokens_total",
  "fifi_serving_prefill_tokens_total",
  "fifi_engine_live_jobs",
  "fifi_engine_queued_jobs",
  "fifi_sched_admitted_total",
  "fifi_sched_rejected_total",
  "fifi_sched_deferred_total",
  "fifi_gpu_power_watts",
];

/** One hour of samples at the shortest interval, plus a small margin. */
const CAPACITY = 732;
const MAX_SERIES = 256;
const TTL_MS = 3_660_000;
/** A scrape larger than this is refused before parsing. */
const MAX_SCRAPE_CHARS = 4 * 1024 * 1024;

declare global {
  interface Window {
    /** Read-only diagnostics for the browser tests and for support. */
    __fifiMetricsDiagnostics?: () => MetricsDiagnostics;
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
  private announced: string | null = null;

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
        this.render(this.now());
      },
      onInterval: (sec) => {
        this.setIntervalSec(sec);
        options.onIntervalChange(sec);
      },
    });
    const fetchText = options.fetchText ?? ((signal: AbortSignal) => getMetricsText(signal));
    this.poller = new MetricsPoller(
      {
        fetchText,
        now: this.now,
        setTimer: (fn, ms) => window.setTimeout(fn, ms),
        clearTimer: (id) => window.clearTimeout(id),
        isHidden: () => document.hidden,
        onScrape: (text, at, fetchMs) => this.onScrape(text, at, fetchMs),
        onFailure: (kind, message) => this.onFailure(kind, message),
      },
      { intervalMs: this.intervalMs, maxChars: MAX_SCRAPE_CHARS }
    );
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && this.enabled) void this.poller.pollNow();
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
    this.render(this.now());
  }

  setIntervalSec(sec: number): void {
    const ms = Math.max(1, sec) * 1000;
    if (ms === this.intervalMs) return;
    this.intervalMs = ms;
    this.poller.setIntervalMs(ms);
  }

  /** Polls again after the API key or session changed. Does nothing
   *  unless a refused key or a missing route had stopped the poll. */
  retry(): void {
    if (!this.enabled || this.terminal === null) return;
    this.terminal = null;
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
      heapBytes: readHeapBytes(),
      statusBarNodes: this.bar.nodeCount(),
    });
  }

  private applyEnabled(): void {
    this.host.hidden = !this.enabled;
    if (!this.enabled) {
      this.poller.stop();
      this.state = "off";
      this.stateDetail = null;
      this.bar.closeDiagnostics();
      return;
    }
    this.state = "starting";
    this.poller.start();
  }

  private staleAfterMs(): number {
    return Math.max(15_000, 3 * this.intervalMs);
  }

  private onScrape(text: string, at: number, fetchMs: number): void {
    const t0 = performance.now();
    const parsed = parseExposition(text);
    const t1 = performance.now();
    this.store.ingest(parsed, at, this.staleAfterMs());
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
    this.render(at);
  }

  private onFailure(kind: FailureKind, message: string): void {
    this.diag.failures++;
    this.diag.lastScrapeAt = this.now();
    if (kind === "unauthorized" || kind === "unsupported") {
      this.terminal = kind;
      this.stateDetail = null;
    } else {
      this.lastFailure = kind === "timeout" ? "timed out" : kind === "network" ? "server unreachable" : message;
    }
    this.render(this.now());
  }

  private currentState(at: number): MetricsState {
    if (!this.enabled) return "off";
    if (this.terminal === "unauthorized") return "unauthorized";
    if (this.terminal === "unsupported") return "unsupported";
    const success = this.diag.lastSuccessAt;
    if (success === null) return this.lastFailure === null ? "starting" : "unavailable";
    return at - success > this.staleAfterMs() ? "stale" : "live";
  }

  private render(at: number): void {
    const state = this.currentState(at);
    const detail = state === "unavailable" || state === "live" || state === "stale" ? this.lastFailure : null;
    const model = buildStatusModel({
      store: this.store,
      nowMs: at,
      range: rangeOf(this.range).id,
      staleAfterMs: this.staleAfterMs(),
      state,
      stateDetail: detail,
      lastSuccessAt: this.diag.lastSuccessAt,
    });
    const t0 = performance.now();
    this.bar.update(model);
    this.diag.render.push(performance.now() - t0);
    this.state = state;
    this.stateDetail = detail;
    if (this.bar.isDiagnosticsOpen()) this.bar.updateDiagnostics(this.diagnostics());
    if (state !== this.announced) {
      this.announced = state;
      if (state !== "live" && state !== "starting" && state !== "off") this.announce("Metrics: " + model.stateText);
    }
  }
}
