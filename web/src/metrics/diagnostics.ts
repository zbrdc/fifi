/**
 * Bounded rolling statistics for the metrics pipeline's own cost. The
 * status bar's diagnostics panel and the browser tests read these, so
 * the overhead of polling, parsing, and rendering is measured rather
 * than assumed.
 *
 * Pure and DOM-free.
 */

export interface StageStats {
  /** Most recent duration in milliseconds. */
  last: number;
  median: number;
  max: number;
  /** Durations recorded since the page loaded. */
  count: number;
}

/** Fixed-size ring of recent durations. */
export class RollingStats {
  private readonly ring: Float64Array;
  private head = 0;
  private size = 0;
  private count = 0;
  private max = 0;

  constructor(capacity = 64) {
    this.ring = new Float64Array(Math.max(1, capacity));
  }

  push(value: number): void {
    const v = Number.isFinite(value) && value >= 0 ? value : 0;
    this.ring[this.head] = v;
    this.head = (this.head + 1) % this.ring.length;
    if (this.size < this.ring.length) this.size++;
    this.count++;
    if (v > this.max) this.max = v;
  }

  snapshot(): StageStats {
    // While the ring is filling, the populated slots start at zero; once
    // it is full, the oldest sample sits at the write position.
    const length = this.ring.length;
    const oldest = this.size < length ? 0 : this.head;
    const recent: number[] = [];
    for (let i = 0; i < this.size; i++) recent.push(this.ring[(oldest + i) % length]!);
    recent.sort((a, b) => a - b);
    const last = this.size === 0 ? 0 : this.ring[(this.head + length - 1) % length]!;
    const middle = Math.floor(recent.length / 2);
    const median =
      recent.length === 0
        ? 0
        : recent.length % 2 === 1
          ? recent[middle]!
          : (recent[middle - 1]! + recent[middle]!) / 2;
    return { last, median, max: this.max, count: this.count };
  }
}

export type MetricsState =
  | "off"
  | "starting"
  | "live"
  /** A scrape failed since the last success: nothing is current. */
  | "interrupted"
  | "stale"
  | "unavailable"
  | "unauthorized"
  | "unsupported";

export interface MetricsDiagnostics {
  state: MetricsState;
  /** Poll interval in milliseconds. */
  intervalMs: number;
  fetch: StageStats;
  parse: StageStats;
  ingest: StageStats;
  /** Building the view model and updating the bar after a scrape or a
   *  state change. */
  render: StageStats;
  /** The once-a-second pass that re-checks freshness without a scrape. */
  tick: StageStats;
  /** Successful scrapes since the page loaded. */
  scrapes: number;
  /** Failed scrape attempts since the page loaded. */
  failures: number;
  /** Scrape requests whose processing has finished since the page loaded, whatever the outcome: ingested, failed, or abandoned. */
  finished: number;
  lastScrapeAt: number | null;
  lastSuccessAt: number | null;
  /** Length in UTF-16 code units of the newest scrape. */
  scrapeChars: number;
  scrapeSamples: number;
  malformed: number;
  duplicates: number;
  retainedSeries: number;
  retainedSamples: number;
  /** Bytes held by the store's rings and per-series overhead. */
  storeBytes: number;
  /** Retained series that are gone. */
  goneSeries: number;
  /** Series remembered as having left, within the time-to-live. */
  droppedSeries: number;
  /** JS heap in use by the whole page, read from `performance.memory`
   *  where the browser exposes it (Chromium); null elsewhere. It is not
   *  the metrics pipeline's own memory. */
  heapBytes: number | null;
  /** Elements in the status bar, or null when it is not mounted. */
  statusBarNodes: number | null;
}

export class Diagnostics {
  readonly fetch = new RollingStats();
  readonly parse = new RollingStats();
  readonly ingest = new RollingStats();
  readonly render = new RollingStats();
  readonly tick = new RollingStats();
  scrapes = 0;
  failures = 0;
  finished = 0;
  lastScrapeAt: number | null = null;
  lastSuccessAt: number | null = null;
  scrapeChars = 0;
  scrapeSamples = 0;
  malformed = 0;
  duplicates = 0;

  snapshot(input: {
    state: MetricsState;
    intervalMs: number;
    retainedSeries: number;
    retainedSamples: number;
    storeBytes: number;
    goneSeries: number;
    droppedSeries: number;
    heapBytes: number | null;
    statusBarNodes: number | null;
  }): MetricsDiagnostics {
    return {
      state: input.state,
      intervalMs: input.intervalMs,
      fetch: this.fetch.snapshot(),
      parse: this.parse.snapshot(),
      ingest: this.ingest.snapshot(),
      render: this.render.snapshot(),
      tick: this.tick.snapshot(),
      scrapes: this.scrapes,
      failures: this.failures,
      finished: this.finished,
      lastScrapeAt: this.lastScrapeAt,
      lastSuccessAt: this.lastSuccessAt,
      scrapeChars: this.scrapeChars,
      scrapeSamples: this.scrapeSamples,
      malformed: this.malformed,
      duplicates: this.duplicates,
      retainedSeries: input.retainedSeries,
      retainedSamples: input.retainedSamples,
      storeBytes: input.storeBytes,
      goneSeries: input.goneSeries,
      droppedSeries: input.droppedSeries,
      heapBytes: input.heapBytes,
      statusBarNodes: input.statusBarNodes,
    };
  }
}
