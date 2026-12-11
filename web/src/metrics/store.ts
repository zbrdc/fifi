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
 * Three states are kept apart for every series, because an old figure
 * must never be presented as a current one:
 * - current: the newest scrape carried a usable sample;
 * - absent: the newest scrape did not (a gap marker was appended);
 * - gone: the series has been absent for longer than `goneAfterMs`. It is
 *   no longer expected in a sum, and the family remembers that it left.
 *
 * The series cap never drops a series quietly: a family that lost one
 * to the cap is remembered as over capacity, and its sums stay unknown
 * because the UI can no longer tell which series are missing.
 *
 * Two samples form a rate pair only when they are adjacent in the ring
 * and no further apart than `maxPairMs`. A longer silence, or an explicit
 * `discontinue()`, puts a marker between them, so the next sample starts
 * a new baseline instead of being differenced against an old value. An
 * interruption that falls on the last sample's own time has no room for
 * a marker; it is remembered, and the next sample breaks the pair.
 *
 * A series is dropped once it has not been carried by a scrape for the
 * time-to-live, whether or not its samples were usable. One that never
 * had a usable sample is then remembered as dropped coverage, so its
 * family does not quietly forget it.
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

export interface IngestLimits {
  /** A sample with an explicit timestamp older than this is not a current reading. */
  staleAfterMs: number;
  /** Two samples further apart than this do not form a rate pair. Defaults to `staleAfterMs`. */
  maxPairMs?: number;
  /** A series absent for longer than this is treated as gone. Defaults to one minute. */
  goneAfterMs?: number;
}

export interface SeriesView {
  key: string;
  family: string;
  name: string;
  labels: ReadonlyArray<readonly [string, string]>;
  type: MetricType;
  suffix: SampleSuffix;
  /** Time of the oldest present sample, or null when none was ever seen. */
  firstAt: number | null;
  /** Time of the newest present sample, or null when none was ever seen. */
  lastAt: number | null;
  /** Value at `lastAt`, or null. */
  lastValue: number | null;
  /** True when the newest scrape carried a usable sample for the series. */
  current: boolean;
  /** True when the newest present sample carried an explicit timestamp
   *  older than the staleness limit, so `lastValue` is not a current
   *  reading. */
  stale: boolean;
  /** Scrape time at which the series was first judged gone, or null. */
  goneAt: number | null;
  /** The intervals, oldest first, in which the series was gone. */
  goneSpans: readonly GoneSpan[];
  /** Oldest-first copies of the ring within [fromMs, toMs]. NaN marks a gap. */
  window(fromMs: number, toMs: number): { times: number[]; values: number[] };
}

/** An interval in which a series had been judged gone and had not yet
 *  been carried again. */
export interface GoneSpan {
  /** Scrape time at which the series was judged gone. */
  from: number;
  /** Scrape time at which the server carried it again, or null while it
   *  is still gone. */
  to: number | null;
}

export interface IngestReport {
  at: number;
  /** Samples of watched families appended to history. */
  appended: number;
  /** Gap markers appended for retained series the scrape did not carry. */
  gaps: number;
  /** Markers inserted because two samples were further apart than the pair limit. */
  discontinuities: number;
  /** Series newly judged gone at this scrape. */
  gone: number;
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
  /** Retained series that are gone. */
  gone: number;
  /** Series remembered as having left, within the time-to-live. */
  dropped: number;
  /** Families that lost a series to the series cap. */
  overflowed: number;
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
  firstAt: number | null;
  lastAt: number | null;
  lastValue: number | null;
  lastRingAt: number;
  /** Scrape time of the last scrape that carried the series, whether
   *  or not its sample was usable. */
  lastSeenAt: number;
  /** An interruption that could not be marked in place; the next
   *  sample breaks the pair. */
  pendingBreak: boolean;
  current: boolean;
  stale: boolean;
  goneAt: number | null;
  goneSpans: GoneSpan[];
}

interface DroppedRecord {
  /** When the fact first saw the series, so a trend can still tell
   *  which times the owner was known at. */
  firstAt: number;
  family: string;
  at: number;
  labels: ReadonlyArray<readonly [string, string]>;
  key: string;
  goneSpans: GoneSpan[];
}

const SERIES_OVERHEAD_BYTES = 256;
/** Forget the intervals of absence that have fallen out of the history
 *  the store keeps. A count cap would drop an interval a trend can still
 *  show; a series cannot be judged gone more than once per gone limit,
 *  so the count within the time-to-live is bounded by itself. */
function pruneSpans(spans: GoneSpan[], cutoff: number): void {
  while (spans.length > 0) {
    const oldest = spans[0]!;
    if (oldest.to === null || oldest.to >= cutoff) break;
    spans.shift();
  }
}
const DEFAULT_GONE_AFTER_MS = 60_000;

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

function lastRingValue(rec: SeriesRecord): number {
  if (rec.size === 0) return Number.NaN;
  return rec.values[(rec.head + rec.size - 1) % rec.times.length]!;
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
    firstAt: rec.firstAt,
    lastAt: rec.lastAt,
    lastValue: rec.lastValue,
    current: rec.current,
    stale: rec.stale,
    goneAt: rec.goneAt,
    goneSpans: rec.goneSpans.map((span) => ({ ...span })),
    window: (fromMs, toMs) => readWindow(rec, fromMs, toMs),
  };
}

export class SeriesStore {
  private readonly records = new Map<string, SeriesRecord>();
  private readonly dropped = new Map<string, DroppedRecord>();
  private readonly overflowed = new Set<string>();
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

  /** How many series of one family were judged gone at or after `sinceMs`
   *  and have not come back. */
  droppedSince(family: string, sinceMs: number): number {
    let count = 0;
    for (const entry of this.dropped.values()) {
      if (entry.family === family && entry.at >= sinceMs) count++;
    }
    return count;
  }

  /** When each of those series was judged gone, when it was first
   *  seen, and its labels, so a fact can say which engines or GPUs
   *  stopped reporting and since when it has known them. */
  droppedLabels(
    family: string,
    sinceMs: number
  ): ReadonlyArray<{ at: number; firstAt: number; key: string; labels: ReadonlyArray<readonly [string, string]> }> {
    const out: { at: number; firstAt: number; key: string; labels: ReadonlyArray<readonly [string, string]> }[] = [];
    for (const entry of this.dropped.values()) {
      if (entry.family === family && entry.at >= sinceMs) {
        out.push({ at: entry.at, firstAt: entry.firstAt, key: entry.key, labels: entry.labels });
      }
    }
    return out;
  }

  /** True once the series cap has dropped a series of this family. The
   *  store can no longer tell which series are missing, so the family's
   *  sums must not be presented as totals. */
  hasOverflowed(family: string): boolean {
    return this.overflowed.has(family);
  }

  stats(): StoreStats {
    let samples = 0;
    let bytes = 0;
    let gone = 0;
    for (const rec of this.records.values()) {
      samples += rec.size;
      bytes += rec.times.byteLength + rec.values.byteLength + SERIES_OVERHEAD_BYTES;
      if (rec.goneAt !== null) gone++;
    }
    return {
      series: this.records.size,
      samples,
      bytes,
      capacity: this.capacity,
      maxSeries: this.maxSeries,
      watched: this.watched.size,
      gone,
      dropped: this.dropped.size,
      overflowed: this.overflowed.size,
    };
  }

  ingest(scrape: ParsedScrape, atMs: number, limits: IngestLimits): IngestReport {
    const report: IngestReport = {
      at: atMs,
      appended: 0,
      gaps: 0,
      discontinuities: 0,
      gone: 0,
      evicted: 0,
      outOfOrder: 0,
      staleSkipped: 0,
      futureClamped: 0,
      retained: 0,
    };
    const staleAfterMs = limits.staleAfterMs;
    const maxPairMs = limits.maxPairMs ?? limits.staleAfterMs;
    const goneAfterMs = limits.goneAfterMs ?? DEFAULT_GONE_AFTER_MS;
    const seen = new Set<string>();
    // Series the scrape carried, whether or not their sample was usable.
    const carried = new Set<string>();
    for (const sample of scrape.samples) {
      if (!this.watched.has(sample.family)) continue;
      this.ingestSample(sample, scrape.families.get(sample.family)?.type, atMs, staleAfterMs, maxPairMs, seen, carried, report);
    }
    this.markGaps(seen, carried, atMs, goneAfterMs, report);
    this.evict(atMs, report);
    // Intervals of absence are kept for as long as the history they
    // belong to.
    const cutoff = atMs - this.ttlMs;
    for (const rec of this.records.values()) pruneSpans(rec.goneSpans, cutoff);
    for (const entry of this.dropped.values()) pruneSpans(entry.goneSpans, cutoff);
    report.retained = this.records.size;
    this.lastIngestAt = atMs;
    return report;
  }

  /** Records that observation stopped at `atMs`: no value counts as
   *  current, and the next sample of every series starts a new baseline.
   *  Returns the number of series that received a marker. */
  discontinue(atMs: number): number {
    let marked = 0;
    for (const rec of this.records.values()) {
      if (rec.size > 0 && rec.lastRingAt < atMs) {
        append(rec, atMs, Number.NaN);
        marked++;
      } else if (rec.size > 0 && !Number.isNaN(lastRingValue(rec))) {
        // No room for a marker at the interruption; the next sample
        // breaks the pair instead.
        rec.pendingBreak = true;
      }
      rec.current = false;
    }
    return marked;
  }

  private ingestSample(
    sample: Sample,
    declared: MetricType | undefined,
    atMs: number,
    staleAfterMs: number,
    maxPairMs: number,
    seen: Set<string>,
    carried: Set<string>,
    report: IngestReport
  ): void {
    const key = seriesKey(sample.name, sample.labels);
    let rec = this.records.get(key);
    if (rec === undefined) {
      // A series that had been dropped and is seen again is still known
      // from when it was first seen, and from the intervals it was gone.
      const remembered = this.dropped.get(key);
      if (this.records.size >= this.maxSeries) {
        const dropped = this.dropOldest();
        if (dropped !== null) {
          this.overflowed.add(dropped.family);
          report.evicted++;
        }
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
        // The series counts as known from the scrape that first carried
        // it, even when that sample turns out to be too old to use.
        firstAt: remembered?.firstAt ?? atMs,
        lastAt: null,
        lastValue: null,
        lastRingAt: Number.NEGATIVE_INFINITY,
        lastSeenAt: atMs,
        pendingBreak: false,
        current: false,
        stale: false,
        goneAt: null,
        goneSpans: remembered ? remembered.goneSpans.map((span) => ({ ...span })) : [],
      };
      this.records.set(key, rec);
    } else if (declared !== undefined) {
      rec.type = declared;
    }
    carried.add(key);
    let at = sample.timestampMs ?? atMs;
    if (at > atMs) {
      at = atMs;
      report.futureClamped++;
    }
    if (sample.timestampMs !== null && atMs - sample.timestampMs > staleAfterMs) {
      // An old explicit timestamp is not a current reading. The series
      // exists, so it stays in the store and the gap pass marks it absent.
      // If it had been judged gone, the server is publishing it again:
      // it is known once more, without a current reading. The markers of
      // its absence keep the holes in its trend.
      this.markPresent(rec, atMs);
      rec.lastSeenAt = atMs;
      rec.current = false;
      rec.stale = true;
      report.staleSkipped++;
      return;
    }
    if (at <= rec.lastRingAt) {
      this.markPresent(rec, atMs);
      rec.lastSeenAt = atMs;
      report.outOfOrder++;
      return;
    }
    if (rec.pendingBreak) {
      // The interruption fell on the last sample's own time, or before
      // it: break the pair here, at the new sample.
      if (rec.size > 0 && !Number.isNaN(lastRingValue(rec))) append(rec, at, Number.NaN);
      rec.pendingBreak = false;
    }
    if (rec.size > 0 && at - rec.lastRingAt > maxPairMs && !Number.isNaN(lastRingValue(rec))) {
      // The silence since the previous sample was not observed: break the
      // pair rather than difference across it.
      append(rec, rec.lastRingAt + maxPairMs, Number.NaN);
      report.discontinuities++;
    }
    append(rec, at, sample.value);
    rec.lastSeenAt = atMs;
    rec.lastAt = at;
    rec.lastValue = sample.value;
    rec.current = true;
    rec.stale = false;
    this.markPresent(rec, atMs);
    seen.add(key);
    report.appended++;
  }

  /** A series the server publishes again is no longer gone. The
   *  intervals it was gone for are kept, so a trend can still tell
   *  which times had no reading from it. */
  private markPresent(rec: SeriesRecord, atMs: number): void {
    for (const span of rec.goneSpans) {
      if (span.to === null) span.to = atMs;
    }
    rec.goneAt = null;
    this.dropped.delete(rec.key);
  }

  /** Remember a series that has left, or is about to be evicted. */
  private remember(rec: SeriesRecord, atMs: number): void {
    this.dropped.set(rec.key, {
      key: rec.key,
      family: rec.family,
      at: atMs,
      firstAt: rec.firstAt ?? atMs,
      labels: rec.labels,
      goneSpans: rec.goneSpans.map((span) => ({ ...span })),
    });
  }

  private markGaps(seen: Set<string>, carried: Set<string>, atMs: number, goneAfterMs: number, report: IngestReport): void {
    for (const rec of this.records.values()) {
      if (seen.has(rec.key)) continue;
      // A series the scrape carried with a sample too old to use is not
      // absent: it is known, and its family stays unknown.
      const published = carried.has(rec.key);
      // Absence is measured from the last scrape that carried the series,
      // not from its last usable sample, so a series that had been
      // publishing stale timestamps is not gone the moment it is left out.
      // A series past its time-to-live is about to be evicted, so it gets
      // no marker; it is still judged gone first, so that leaving is
      // remembered rather than forgotten.
      const overTtl = atMs - rec.lastSeenAt > this.ttlMs;
      if (!overTtl && rec.size > 0 && rec.lastRingAt < atMs) {
        append(rec, atMs, Number.NaN);
        report.gaps++;
      }
      rec.current = false;
      // A series that never had a usable sample is judged gone the same
      // way, from the last scrape that carried it.
      if (!published && rec.goneAt === null && atMs - rec.lastSeenAt > goneAfterMs) {
        rec.goneAt = atMs;
        rec.goneSpans.push({ from: atMs, to: null });
        this.remember(rec, atMs);
        report.gone++;
      }
    }
  }

  private evict(atMs: number, report: IngestReport): void {
    for (const rec of Array.from(this.records.values())) {
      if (atMs - rec.lastSeenAt > this.ttlMs) {
        this.records.delete(rec.key);
        // A series that never had a usable sample was not judged gone
        // while it was carried; remember it as dropped coverage now.
        if (rec.lastAt === null && !this.dropped.has(rec.key)) {
          this.remember(rec, atMs);
        }
        report.evicted++;
      }
    }
    while (this.records.size > this.maxSeries) {
      const dropped = this.dropOldest();
      if (dropped === null) break;
      this.overflowed.add(dropped.family);
      report.evicted++;
    }
    // The memory of a dropped series is kept for its own time-to-live
    // after it was judged gone, however long its samples lasted.
    for (const [key, entry] of Array.from(this.dropped)) {
      if (atMs - entry.at > this.ttlMs) this.dropped.delete(key);
    }
    while (this.dropped.size > this.maxSeries) {
      let oldestKey: string | null = null;
      for (const [key, entry] of this.dropped) {
        if (oldestKey === null || entry.at < this.dropped.get(oldestKey)!.at) oldestKey = key;
      }
      if (oldestKey === null) break;
      // The family can no longer say which owners it has seen, so it is
      // treated as having lost coverage, as when a series is evicted for
      // room.
      this.overflowed.add(this.dropped.get(oldestKey)!.family);
      this.dropped.delete(oldestKey);
    }
  }

  private dropOldest(): SeriesRecord | null {
    let oldest: SeriesRecord | null = null;
    for (const rec of this.records.values()) {
      if (oldest === null || rec.lastSeenAt < oldest.lastSeenAt) {
        oldest = rec;
      }
    }
    if (oldest !== null) this.records.delete(oldest.key);
    return oldest;
  }
}
