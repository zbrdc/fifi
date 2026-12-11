/**
 * Read-time derivations over the bounded store: latest gauges, counter
 * rates, rate and gauge series for sparklines, and histogram quantiles.
 *
 * Rules every reading follows:
 * - A rate uses only adjacent present samples. A gap (missing metric)
 *   or a first sighting yields a baseline, never an assumed zero, so a
 *   rate is never computed across time the UI did not observe.
 * - A counter that decreases is treated as a reset: that interval's
 *   increase is the new value, and the reset is reported.
 * - Sums across engines are taken over per-series readings. A series
 *   that is present in the window but cannot yield a reading makes the
 *   sum null with a reason, instead of silently under-reporting.
 * - Histogram buckets are additive, so bucket deltas are summed across
 *   engines before a quantile is taken. Quantiles are never averaged.
 *
 * Pure and DOM-free.
 */

import { labelValue, type SampleSuffix } from "./parse.js";
import type { SeriesView, SeriesStore } from "./store.js";

export type Reduce = "sum" | "max" | "min" | "mean";

export interface QueryOptions {
  /** Exact label values a series must carry. */
  match?: Readonly<Record<string, string>>;
  /** Labels that take no part in matching, such as a mutable state label. */
  ignore?: readonly string[];
  /** Restrict to one histogram suffix; omit to accept any. */
  suffix?: SampleSuffix | "any";
}

export interface ReadContext {
  nowMs: number;
  staleAfterMs: number;
}

export interface LatestReading {
  value: number | null;
  /** Series that contributed a current sample. */
  series: number;
  /** Selected series without a current sample. */
  absent: number;
  /** Newest contributing sample time. */
  at: number | null;
}

export type RateReason = "absent" | "not_counter" | "insufficient" | "incomplete" | null;

export interface RateReading {
  perSecond: number | null;
  /** Total increase across the window, or null. */
  total: number | null;
  /** Selected series. */
  series: number;
  /** Series with a usable reading. */
  contributing: number;
  resets: number;
  /** Longest observed span among contributing series. */
  spanMs: number;
  reason: RateReason;
}

export interface Points {
  times: number[];
  values: (number | null)[];
}

export interface Delta {
  total: number;
  pairs: number;
  resets: number;
  spanMs: number;
  /** Present samples with no preceding adjacent sample. */
  baselines: number;
  present: number;
}

export type QuantileReason = RateReason | "not_histogram" | "no_observations";

export interface QuantileReading {
  value: number | null;
  buckets: number;
  observations: number;
  resets: number;
  reason: QuantileReason;
}

export interface MeanReading {
  mean: number | null;
  observations: number;
  resets: number;
  reason: QuantileReason;
}

export interface SeriesReading {
  key: string;
  labels: ReadonlyArray<readonly [string, string]>;
  value: number;
  at: number;
  stale: boolean;
}

function matches(view: SeriesView, opts: QueryOptions): boolean {
  if (opts.suffix !== undefined && opts.suffix !== "any" && view.suffix !== opts.suffix) return false;
  if (opts.match === undefined) return true;
  for (const [name, value] of Object.entries(opts.match)) {
    if (opts.ignore !== undefined && opts.ignore.includes(name)) continue;
    if (labelValue(view.labels, name) !== value) return false;
  }
  return true;
}

/** Retained series of one family that satisfy the query, ordered by key. */
export function selectSeries(store: SeriesStore, family: string, opts: QueryOptions = {}): SeriesView[] {
  return store.list(family).filter((view) => matches(view, opts));
}

/** Prometheus convention: a declared counter, or an untyped `_total`. */
export function isCounter(view: SeriesView): boolean {
  return view.type === "counter" || (view.type === "untyped" && view.name.endsWith("_total"));
}

function isCurrent(view: SeriesView, ctx: ReadContext): boolean {
  return (
    view.lastAt !== null &&
    view.lastValue !== null &&
    !view.stale &&
    ctx.nowMs - view.lastAt <= ctx.staleAfterMs &&
    Number.isFinite(view.lastValue)
  );
}

/** Sum of the current value of every selected series that has one. A
 *  series without a current sample is counted in `absent` and adds
 *  nothing, so the reading never shows a stale figure as current. */
export function latestSum(store: SeriesStore, family: string, opts: QueryOptions, ctx: ReadContext): LatestReading {
  const selected = selectSeries(store, family, opts);
  let value = 0;
  let series = 0;
  let at: number | null = null;
  for (const view of selected) {
    if (!isCurrent(view, ctx)) continue;
    value += view.lastValue!;
    series++;
    at = at === null ? view.lastAt : Math.max(at, view.lastAt!);
  }
  return { value: series === 0 ? null : value, series, absent: selected.length - series, at };
}

/** One reading per selected series, never aggregated. Use this for a
 *  summary's `quantile` series, which must not be summed or averaged. */
export function latestEach(store: SeriesStore, family: string, opts: QueryOptions, ctx: ReadContext): SeriesReading[] {
  const out: SeriesReading[] = [];
  for (const view of selectSeries(store, family, opts)) {
    if (!isCurrent(view, ctx)) continue;
    out.push({
      key: view.key,
      labels: view.labels,
      value: view.lastValue!,
      at: view.lastAt!,
      stale: ctx.nowMs - view.lastAt! > ctx.staleAfterMs,
    });
  }
  return out;
}

/** Increase of one counter series across adjacent present samples in the
 *  window. A decrease is a reset: that interval counts as the new value. */
export function seriesDelta(view: SeriesView, fromMs: number, toMs: number): Delta {
  const { times, values } = view.window(fromMs, toMs);
  const delta: Delta = { total: 0, pairs: 0, resets: 0, spanMs: 0, baselines: 0, present: 0 };
  let prev: number | null = null;
  let prevAt = 0;
  let firstAt = Number.NaN;
  let lastAt = Number.NaN;
  for (let i = 0; i < times.length; i++) {
    const value = values[i]!;
    const at = times[i]!;
    if (!Number.isFinite(value)) {
      prev = null;
      continue;
    }
    delta.present++;
    if (prev === null) {
      delta.baselines++;
    } else {
      if (value >= prev) {
        delta.total += value - prev;
      } else {
        delta.total += value;
        delta.resets++;
      }
      delta.pairs++;
      if (Number.isNaN(firstAt)) firstAt = prevAt;
      lastAt = at;
    }
    prev = value;
    prevAt = at;
  }
  delta.spanMs = delta.pairs > 0 ? lastAt - firstAt : 0;
  return delta;
}

function emptyRate(series: number, reason: RateReason): RateReading {
  return { perSecond: null, total: null, series, contributing: 0, resets: 0, spanMs: 0, reason };
}

/** Per-second increase of a counter family over [fromMs, toMs], summed
 *  across the selected series. Null with a reason when the sum cannot
 *  be trusted. */
export function counterRate(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number
): RateReading {
  const selected = selectSeries(store, family, opts);
  if (selected.length === 0) return emptyRate(0, "absent");
  if (!selected.every(isCounter)) return emptyRate(selected.length, "not_counter");
  let total = 0;
  let spanMs = 0;
  let contributing = 0;
  let resets = 0;
  let incomplete = false;
  for (const view of selected) {
    const delta = seriesDelta(view, fromMs, toMs);
    if (delta.present === 0) continue;
    if (delta.pairs === 0) {
      incomplete = true;
      continue;
    }
    total += delta.total;
    spanMs = Math.max(spanMs, delta.spanMs);
    contributing++;
    resets += delta.resets;
  }
  if (incomplete) return { ...emptyRate(selected.length, "incomplete"), resets };
  if (contributing === 0) return emptyRate(selected.length, "insufficient");
  return {
    perSecond: total / (spanMs / 1000),
    total,
    series: selected.length,
    contributing,
    resets,
    spanMs,
    reason: null,
  };
}

/** Mean of the non-null values in each equal-size bucket; null when a
 *  bucket holds none. */
export function downsample(values: ReadonlyArray<number | null>, maxPoints: number): (number | null)[] {
  if (maxPoints < 1 || values.length <= maxPoints) return values.slice();
  const size = Math.ceil(values.length / maxPoints);
  const out: (number | null)[] = [];
  for (let start = 0; start < values.length; start += size) {
    let sum = 0;
    let count = 0;
    for (let i = start; i < Math.min(start + size, values.length); i++) {
      const value = values[i]!;
      if (value === null || !Number.isFinite(value)) continue;
      sum += value;
      count++;
    }
    out.push(count === 0 ? null : sum / count);
  }
  return out;
}

/** Per-interval rates for a sparkline, summed across the selected
 *  series at each sample time. A time is null when a series that was
 *  already observed in the window has no reading there: it is missing
 *  at that scrape, or it has just come back and needs one sample to
 *  re-establish a baseline. Buckets longer than the series are averaged. */
export function ratePoints(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number,
  maxPoints: number
): Points {
  const acc = new Map<number, { sum: number; n: number; bad: number }>();
  for (const view of selectSeries(store, family, opts)) {
    const { times, values } = view.window(fromMs, toMs);
    let prev: number | null = null;
    let prevAt = 0;
    let afterGap = false;
    let observed = false;
    for (let i = 0; i < times.length; i++) {
      const value = values[i]!;
      const at = times[i]!;
      if (!Number.isFinite(value)) {
        if (observed) {
          const hole = acc.get(at) ?? { sum: 0, n: 0, bad: 0 };
          hole.bad++;
          acc.set(at, hole);
        }
        prev = null;
        afterGap = true;
        continue;
      }
      observed = true;
      const entry = acc.get(at) ?? { sum: 0, n: 0, bad: 0 };
      if (prev === null) {
        if (afterGap) entry.bad++;
        afterGap = false;
      } else {
        const increase = value >= prev ? value - prev : value;
        entry.sum += increase / ((at - prevAt) / 1000);
        entry.n++;
      }
      acc.set(at, entry);
      prev = value;
      prevAt = at;
    }
  }
  const times = Array.from(acc.keys()).sort((a, b) => a - b);
  const values = times.map((at) => {
    const entry = acc.get(at)!;
    return entry.bad > 0 || entry.n === 0 ? null : entry.sum;
  });
  return { times, values: downsample(values, maxPoints) };
}

function reduceValues(values: readonly number[], reduce: Reduce): number {
  if (reduce === "sum") return values.reduce((a, b) => a + b, 0);
  if (reduce === "max") return Math.max(...values);
  if (reduce === "min") return Math.min(...values);
  return values.reduce((a, b) => a + b, 0) / values.length;
}

/** Gauge values over the window, reduced across the selected series at
 *  each sample time. A time at which no selected series was present is
 *  null; a time at which only some were present reduces the present
 *  ones. Buckets longer than the series are averaged. */
export function gaugePoints(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number,
  maxPoints: number,
  reduce: Reduce = "sum"
): Points {
  const acc = new Map<number, number[]>();
  for (const view of selectSeries(store, family, opts)) {
    const { times, values } = view.window(fromMs, toMs);
    for (let i = 0; i < times.length; i++) {
      const value = values[i]!;
      if (!Number.isFinite(value)) continue;
      const bucket = acc.get(times[i]!);
      if (bucket === undefined) acc.set(times[i]!, [value]);
      else bucket.push(value);
    }
  }
  const times = Array.from(acc.keys()).sort((a, b) => a - b);
  const values = times.map((at) => reduceValues(acc.get(at)!, reduce));
  return { times, values: downsample(values, maxPoints) };
}

export interface Bucket {
  /** Upper bound; Infinity for the `+Inf` bucket. */
  le: number;
  /** Cumulative count, or the window's increase for a rate quantile. */
  count: number;
}

/** Prometheus `histogram_quantile` semantics over cumulative buckets:
 *  linear interpolation inside the bucket that holds the rank, the
 *  upper bound of the first bucket when the rank falls there, and the
 *  lower bound of the last bucket when it falls in the last one. NaN
 *  when fewer than two buckets exist or nothing was observed. */
export function quantileFromBuckets(q: number, buckets: readonly Bucket[]): number {
  if (buckets.length < 2) return Number.NaN;
  const observations = buckets[buckets.length - 1]!.count;
  if (!(observations > 0)) return Number.NaN;
  const rank = q * observations;
  let index = 0;
  while (index < buckets.length - 1 && buckets[index]!.count < rank) index++;
  if (index === buckets.length - 1) return buckets[buckets.length - 2]!.le;
  const upper = buckets[index]!;
  if (index === 0 && upper.le <= 0) return upper.le;
  const lowerLe = index > 0 ? buckets[index - 1]!.le : 0;
  const lowerCount = index > 0 ? buckets[index - 1]!.count : 0;
  return lowerLe + (upper.le - lowerLe) * ((rank - lowerCount) / (upper.count - lowerCount));
}

function bucketIncreases(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number
): { buckets: Bucket[]; resets: number; incomplete: boolean; found: boolean; notHistogram: boolean } {
  const selected = selectSeries(store, family, { ...opts, suffix: "bucket" });
  const acc = new Map<number, number>();
  let resets = 0;
  let incomplete = false;
  for (const view of selected) {
    if (view.type !== "histogram") return { buckets: [], resets, incomplete, found: true, notHistogram: true };
    const le = Number(labelValue(view.labels, "le"));
    if (Number.isNaN(le)) continue;
    const delta = seriesDelta(view, fromMs, toMs);
    if (delta.present === 0) continue;
    if (delta.pairs === 0) {
      incomplete = true;
      continue;
    }
    acc.set(le, (acc.get(le) ?? 0) + delta.total);
    resets += delta.resets;
  }
  let running = 0;
  const buckets = Array.from(acc.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([le, count]) => {
      // Cumulative counts never decrease; clamp a malformed scrape.
      running = Math.max(running, count);
      return { le, count: running };
    });
  return { buckets, resets, incomplete, found: selected.length > 0, notHistogram: false };
}

/** Quantile over the window's bucket increases, summed across engines
 *  before interpolation. Null with a reason when it cannot be trusted. */
export function histogramQuantile(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  q: number,
  fromMs: number,
  toMs: number
): QuantileReading {
  const result = bucketIncreases(store, family, opts, fromMs, toMs);
  const empty: QuantileReading = { value: null, buckets: 0, observations: 0, resets: result.resets, reason: null };
  if (!result.found) return { ...empty, reason: "absent" };
  if (result.notHistogram) return { ...empty, reason: "not_histogram" };
  if (result.incomplete) return { ...empty, buckets: result.buckets.length, reason: "incomplete" };
  if (result.buckets.length === 0) return { ...empty, reason: "insufficient" };
  const observations = result.buckets[result.buckets.length - 1]!.count;
  const value = quantileFromBuckets(q, result.buckets);
  if (!Number.isFinite(value)) return { ...empty, buckets: result.buckets.length, observations, reason: "no_observations" };
  return { value, buckets: result.buckets.length, observations, resets: result.resets, reason: null };
}

function suffixTotal(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  suffix: Exclude<SampleSuffix, null>,
  fromMs: number,
  toMs: number
): { total: number; resets: number; found: boolean; incomplete: boolean; notHistogram: boolean } {
  const selected = selectSeries(store, family, { ...opts, suffix });
  let total = 0;
  let resets = 0;
  let incomplete = false;
  for (const view of selected) {
    if (view.type !== "histogram") return { total, resets, incomplete, found: true, notHistogram: true };
    const delta = seriesDelta(view, fromMs, toMs);
    if (delta.present === 0) continue;
    if (delta.pairs === 0) {
      incomplete = true;
      continue;
    }
    total += delta.total;
    resets += delta.resets;
  }
  return { total, resets, found: selected.length > 0, incomplete, notHistogram: false };
}

/** Mean observation value over the window: increase of `_sum` divided
 *  by increase of `_count`. */
export function histogramMean(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number
): MeanReading {
  const sum = suffixTotal(store, family, opts, "sum", fromMs, toMs);
  const count = suffixTotal(store, family, opts, "count", fromMs, toMs);
  const empty: MeanReading = { mean: null, observations: 0, resets: sum.resets + count.resets, reason: null };
  if (!sum.found || !count.found) return { ...empty, reason: "absent" };
  if (sum.notHistogram || count.notHistogram) return { ...empty, reason: "not_histogram" };
  if (sum.incomplete || count.incomplete) return { ...empty, reason: "incomplete" };
  if (count.total <= 0) return { ...empty, observations: count.total, reason: "no_observations" };
  return { mean: sum.total / count.total, observations: count.total, resets: empty.resets, reason: null };
}
