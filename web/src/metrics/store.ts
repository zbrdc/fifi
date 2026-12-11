/**
 * Bounded history for the metric families the UI watches.
 *
 * Only watched families are retained, one fixed-capacity ring per series
 * (name plus sorted labels). A scrape that does not carry a retained
 * series appends a gap marker (NaN) at the scrape time, so a missing
 * metric reads as a hole and never as zero. Every bound is explicit:
 * ring capacity, a time-to-live for unseen series, and a hard cap on the
 * number of retained series.
 *
 * Pure and DOM-free; Node tests drive it with synthetic scrapes.
 */

import { seriesKey, type MetricType, type ParsedScrape, type Sample, type SampleSuffix } from "./parse.js";

export interface StoreOptions {
  /** Samples retained per series, gaps included. */
  capacity: number;
  /** A series unseen for this long is dropped. */
  ttlMs: number;
  /** Hard cap on retained series; the least recently seen is dropped first. */
  maxSeries: number;
}

export interface SeriesView {
  key: string;
  family: string;
  name: string;
  labels: ReadonlyArray<readonly [string, string]>;
  type: MetricType;
  suffix: SampleSuffix;
  /** Time of the newest present sample, or null when none was ever seen. */
  lastAt: number | null;
  /** Value at `lastAt`, or null. */
  lastValue: number | null;
  /** True when the newest scrape carried only a sample older than the
   *  staleness limit, so `lastValue` is not a current reading. */
  stale: boolean;
  /** Oldest-first copies of the ring within [fromMs, toMs]. NaN marks a gap. */
  window(fromMs: number, toMs: number): { times: number[]; values: number[] };
}

export interface IngestReport {
  at: number;
  /** Samples of watched families appended to history. */
  appended: number;
  /** Gap markers appended for retained series the scrape did not carry. */
  gaps: number;
  /** Series dropped by the time-to-live or the series cap. */
  evicted: number;
  /** Samples whose time was not newer than the newest ring entry. */
  outOfOrder: number;
  /** Samples dropped because their own timestamp was older than the
   *  staleness limit. */
  staleSkipped: number;
  /** Samples whose timestamp lay in the future and was clamped to the
   *  scrape time. */
  futureClamped: number;
  /** Series retained after this scrape. */
  retained: number;
}

export interface StoreStats {
  series: number;
  samples: number;
  /** Bytes held by the rings plus a fixed estimate per series for its
   *  key and labels. */
  bytes: number;
  capacity: number;
  maxSeries: number;
  watched: number;
}

interface SeriesRecord {
  key: string;
  family: string;
  name: string;
  labels: ReadonlyArray<readonly [string, string]>;
  type: MetricType;
  suffix: SampleSuffix;
  times: Float64Array;
  values: Float64Array;
  head: number;
  size: number;
  lastAt: number | null;
  lastValue: number | null;
  lastRingAt: number;
  stale: boolean;
}

const SERIES_OVERHEAD_BYTES = 256;

function append(rec: SeriesRecord, at: number, value: number): void {
  const cap = rec.times.length;
  if (rec.size < cap) {
    const index = (rec.head + rec.size) % cap;
    rec.times[index] = at;
    rec.values[index] = value;
    rec.size++;
  } else {
    rec.times[rec.head] = at;
    rec.values[rec.head] = value;
    rec.head = (rec.head + 1) % cap;
  }
  rec.lastRingAt = at;
}

function readWindow(rec: SeriesRecord, fromMs: number, toMs: number): { times: number[]; values: number[] } {
  const times: number[] = [];
  const values: number[] = [];
  const cap = rec.times.length;
  for (let i = 0; i < rec.size; i++) {
    const index = (rec.head + i) % cap;
    const t = rec.times[index]!;
    if (t < fromMs || t > toMs) continue;
    times.push(t);
    values.push(rec.values[index]!);
  }
  return { times, values };
}

function toView(rec: SeriesRecord): SeriesView {
  return {
    key: rec.key,
    family: rec.family,
    name: rec.name,
    labels: rec.labels,
    type: rec.type,
    suffix: rec.suffix,
    lastAt: rec.lastAt,
    lastValue: rec.lastValue,
    stale: rec.stale,
    window: (fromMs, toMs) => readWindow(rec, fromMs, toMs),
  };
}

export class SeriesStore {
  private readonly records = new Map<string, SeriesRecord>();
  private readonly watched = new Set<string>();
  private readonly capacity: number;
  private readonly ttlMs: number;
  private readonly maxSeries: number;
  private lastIngestAt: number | null = null;

  constructor(options: StoreOptions) {
    this.capacity = Math.max(2, Math.floor(options.capacity));
    this.ttlMs = Math.max(1, options.ttlMs);
    this.maxSeries = Math.max(1, Math.floor(options.maxSeries));
  }

  /** Retain history for one family name (the base name of a histogram). */
  watch(family: string): void {
    this.watched.add(family);
  }

  isWatched(family: string): boolean {
    return this.watched.has(family);
  }

  /** Retained series of one family, ordered by key so reads are stable. */
  list(family: string): SeriesView[] {
    const out: SeriesView[] = [];
    for (const rec of this.records.values()) {
      if (rec.family === family) out.push(toView(rec));
    }
    out.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
    return out;
  }

  /** Time of the newest scrape applied, or null before the first one. */
  lastAt(): number | null {
    return this.lastIngestAt;
  }

  stats(): StoreStats {
    let samples = 0;
    let bytes = 0;
    for (const rec of this.records.values()) {
      samples += rec.size;
      bytes += rec.times.byteLength + rec.values.byteLength + SERIES_OVERHEAD_BYTES;
    }
    return {
      series: this.records.size,
      samples,
      bytes,
      capacity: this.capacity,
      maxSeries: this.maxSeries,
      watched: this.watched.size,
    };
  }

  ingest(scrape: ParsedScrape, atMs: number, staleAfterMs: number): IngestReport {
    const report: IngestReport = {
      at: atMs,
      appended: 0,
      gaps: 0,
      evicted: 0,
      outOfOrder: 0,
      staleSkipped: 0,
      futureClamped: 0,
      retained: 0,
    };
    const seen = new Set<string>();
    for (const sample of scrape.samples) {
      if (!this.watched.has(sample.family)) continue;
      this.ingestSample(sample, scrape.families.get(sample.family)?.type, atMs, staleAfterMs, seen, report);
    }
    this.markGaps(seen, atMs, report);
    this.evict(atMs, report);
    report.retained = this.records.size;
    this.lastIngestAt = atMs;
    return report;
  }

  private ingestSample(
    sample: Sample,
    declared: MetricType | undefined,
    atMs: number,
    staleAfterMs: number,
    seen: Set<string>,
    report: IngestReport
  ): void {
    const key = seriesKey(sample.name, sample.labels);
    let rec = this.records.get(key);
    if (rec === undefined) {
      if (this.records.size >= this.maxSeries) {
        this.dropOldest();
        report.evicted++;
      }
      rec = {
        key,
        family: sample.family,
        name: sample.name,
        labels: sample.labels,
        type: declared ?? "untyped",
        suffix: sample.suffix,
        times: new Float64Array(this.capacity),
        values: new Float64Array(this.capacity),
        head: 0,
        size: 0,
        lastAt: null,
        lastValue: null,
        lastRingAt: Number.NEGATIVE_INFINITY,
        stale: false,
      };
      this.records.set(key, rec);
    } else if (declared !== undefined) {
      rec.type = declared;
    }
    let at = sample.timestampMs ?? atMs;
    if (at > atMs) {
      at = atMs;
      report.futureClamped++;
    }
    if (sample.timestampMs !== null && atMs - sample.timestampMs > staleAfterMs) {
      // An old explicit timestamp is not a current reading: record that
      // the series is stale and let the gap pass mark the scrape.
      rec.stale = true;
      report.staleSkipped++;
      return;
    }
    if (at <= rec.lastRingAt) {
      report.outOfOrder++;
      return;
    }
    append(rec, at, sample.value);
    rec.lastAt = at;
    rec.lastValue = sample.value;
    rec.stale = false;
    seen.add(key);
    report.appended++;
  }

  private markGaps(seen: Set<string>, atMs: number, report: IngestReport): void {
    for (const rec of this.records.values()) {
      if (seen.has(rec.key)) continue;
      if (rec.lastAt !== null && atMs - rec.lastAt > this.ttlMs) continue;
      if (rec.lastRingAt >= atMs) continue;
      append(rec, atMs, Number.NaN);
      report.gaps++;
    }
  }

  private evict(atMs: number, report: IngestReport): void {
    for (const rec of Array.from(this.records.values())) {
      if (rec.lastAt === null || atMs - rec.lastAt > this.ttlMs) {
        this.records.delete(rec.key);
        report.evicted++;
      }
    }
    while (this.records.size > this.maxSeries) {
      this.dropOldest();
      report.evicted++;
    }
  }

  private dropOldest(): void {
    let oldest: SeriesRecord | null = null;
    for (const rec of this.records.values()) {
      if (oldest === null || (rec.lastAt ?? Number.NEGATIVE_INFINITY) < (oldest.lastAt ?? Number.NEGATIVE_INFINITY)) {
        oldest = rec;
      }
    }
    if (oldest !== null) this.records.delete(oldest.key);
  }
}
