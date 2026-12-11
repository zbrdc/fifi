/**
 * Read-time derivations over the bounded store: latest gauges, counter
 * rates, rate and gauge series for sparklines, and histogram quantiles.
 *
 * Rules every reading follows:
 * - A rate uses only adjacent present samples. A gap (missing metric)
 *   or a first sighting yields a baseline, never an assumed zero, so a
 *   rate is never computed across time the UI did not observe.
 * - A counter that decreases is treated as a reset: that interval's
 *   increase is the new value, the assumption Prometheus `increase()`
 *   makes, and the reset is reported.
 * - Each series' rate is its own increase divided by the time its pairs
 *   actually cover. An engine seen for ten seconds of a ten-minute
 *   window is never divided by another engine's span.
 * - A sum or a rate over several series is reported only when every
 *   series still expected has a current reading. A series that is
 *   missing, stale, or waiting for a baseline makes the whole reading
 *   null with a reason, instead of silently under-reporting a total.
 * - Histogram buckets are additive, so bucket deltas are summed across
 *   engines before a quantile is taken. Quantiles are never averaged.
 *   Every bucket of every engine must be current, report the same
 *   bounds, and have been observed at the same scrapes; `_sum` and
 *   `_count` must cover the same engines at the same scrapes.
 * - A family that lost a series to the store's series cap has no
 *   trustworthy total: its readings are null with the reason.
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
  /** Sum over the expected series, or null when any of them has no
   *  current sample. */
  value: number | null;
  /** Series that contributed a current sample. */
  series: number;
  /** Expected series without a current sample. */
  absent: number;
  /** Newest contributing sample time. */
  at: number | null;
  /** Series of this family that were judged gone in the last hour. */
  dropped: number;
  /** The family lost a series to the series cap, so the sum is unknown. */
  overflow: boolean;
}

export type RateReason = "absent" | "not_counter" | "insufficient" | "incomplete" | "overflow" | null;

export interface RateReading {
  perSecond: number | null;
  /** Total increase across the window, or null. */
  total: number | null;
  /** Selected series. */
  series: number;
  /** Series with a usable current reading. */
  contributing: number;
  resets: number;
  /** Shortest time covered by a contributing series' pairs. */
  coveredMs: number;
  /** Series of this family that were judged gone in the last hour. */
  dropped: number;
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
  /** Time the pairs cover: the sum of their spans. */
  coveredMs: number;
  /** Time of the later sample of the last pair, or null. */
  lastPairAt: number | null;
  /** Present samples with no preceding adjacent sample. */
  baselines: number;
  present: number;
}

export type QuantileReason = RateReason | "not_histogram" | "no_observations" | "no_inf_bucket" | "mismatched";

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

/** Window over which a series that left is still reported as dropped. */
/** How long a series that dropped out is remembered as having been
 *  part of a total. */
export const DROPPED_WINDOW_MS = 3_600_000;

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

/** The newest scrape carried a usable sample, and it is not older than
 *  the staleness limit. */
export function isCurrent(view: SeriesView, ctx: ReadContext): boolean {
  return (
    view.current &&
    view.lastAt !== null &&
    view.lastValue !== null &&
    Number.isFinite(view.lastValue) &&
    ctx.nowMs - view.lastAt <= ctx.staleAfterMs
  );
}

/** The series existed at `at` and was not within an interval in which
 *  it had been judged gone. */
function isExpected(view: SeriesView, at: number): boolean {
  if (view.firstAt === null || view.firstAt > at) return false;
  if (view.goneAt !== null && at >= view.goneAt) return false;
  for (const span of view.goneSpans) {
    if (at >= span.from && (span.to === null || at < span.to)) return false;
  }
  return true;
}

function droppedOf(store: SeriesStore, family: string, ctx: ReadContext): number {
  return store.droppedSince(family, ctx.nowMs - DROPPED_WINDOW_MS);
}

/** Sum of the current value of every expected series. Null unless all of
 *  them have a current sample: a partial total would read as the total. */
export function latestSum(store: SeriesStore, family: string, opts: QueryOptions, ctx: ReadContext): LatestReading {
  const selected = selectSeries(store, family, opts);
  let value = 0;
  let series = 0;
  let absent = 0;
  let at: number | null = null;
  for (const view of selected) {
    if (!isExpected(view, ctx.nowMs)) continue;
    if (!isCurrent(view, ctx)) {
      absent++;
      continue;
    }
    value += view.lastValue!;
    series++;
    at = at === null ? view.lastAt : Math.max(at, view.lastAt!);
  }
  const complete = series > 0 && absent === 0;
  const overflow = store.hasOverflowed(family);
  return { value: complete && !overflow ? value : null, series, absent, at, dropped: droppedOf(store, family, ctx), overflow };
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
  const delta: Delta = { total: 0, pairs: 0, resets: 0, coveredMs: 0, lastPairAt: null, baselines: 0, present: 0 };
  let prev: number | null = null;
  let prevAt = 0;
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
      delta.coveredMs += at - prevAt;
      delta.lastPairAt = at;
    }
    prev = value;
    prevAt = at;
  }
  return delta;
}

function emptyRate(series: number, reason: RateReason, dropped: number): RateReading {
  return { perSecond: null, total: null, series, contributing: 0, resets: 0, coveredMs: 0, dropped, reason };
}

/** Per-second increase of a counter family over [fromMs, toMs], summed
 *  across the expected series. Each series is divided by the time its
 *  own pairs cover. Null with a reason unless every expected series has
 *  a current reading: a pair that ends at the series' newest sample,
 *  which is itself current. */
export function counterRate(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number,
  ctx: ReadContext
): RateReading {
  const selected = selectSeries(store, family, opts);
  const dropped = droppedOf(store, family, ctx);
  // Losing track of series is said before anything else: a family with
  // no series left has still lost coverage.
  if (store.hasOverflowed(family)) return emptyRate(selected.length, "overflow", dropped);
  if (selected.length === 0) return emptyRate(0, "absent", dropped);
  if (!selected.every(isCounter)) return emptyRate(selected.length, "not_counter", dropped);
  const expected = selected.filter((view) => isExpected(view, toMs));
  if (expected.length === 0) return emptyRate(selected.length, "absent", dropped);
  let perSecond = 0;
  let total = 0;
  let contributing = 0;
  let resets = 0;
  let coveredMs = Number.POSITIVE_INFINITY;
  let waiting = 0;
  let missing = 0;
  for (const view of expected) {
    const delta = seriesDelta(view, fromMs, toMs);
    resets += delta.resets;
    if (delta.pairs > 0 && delta.lastPairAt === view.lastAt && isCurrent(view, ctx)) {
      perSecond += delta.total / (delta.coveredMs / 1000);
      total += delta.total;
      contributing++;
      coveredMs = Math.min(coveredMs, delta.coveredMs);
    } else if (isCurrent(view, ctx)) {
      waiting++;
    } else {
      missing++;
    }
  }
  if (missing > 0) return { ...emptyRate(selected.length, "incomplete", dropped), contributing, resets };
  if (waiting > 0) return { ...emptyRate(selected.length, "insufficient", dropped), contributing, resets };
  return {
    perSecond,
    total,
    series: selected.length,
    contributing,
    resets,
    coveredMs,
    dropped,
    reason: null,
  };
}

/** Mean of the values in each equal-size bucket. A bucket that holds a
 *  hole is null: a gap is never averaged away. */
/** Owners a total must cover at each plotted time. Without such a rule
 *  a plotted total is simply the sum over the series expected at the
 *  time. */
export interface CoverageRule {
  /** Label that identifies an owner, such as an engine. */
  label: string;
  /** Other families of the same fact: an owner they expect at a time
   *  must be covered by this family at that time. */
  alsoKnown: readonly string[];
}

/**
 * Whether every owner known at `at` has a reading of its own in the
 * selected series at `at`. An owner is known at `at` when a family of
 * the fact had seen it by then and still remembers it: in this family
 * or another, still retained or only remembered as dropped. A time that
 * fails the check has no total, so a trend never shows a partial one.
 */
function coversOwners(
  selected: readonly SeriesView[],
  owners: ReadonlyMap<string, string>,
  others: readonly SeriesView[],
  dropped: readonly DroppedOwner[],
  rule: CoverageRule,
  at: number,
  covered: (view: SeriesView) => boolean
): boolean {
  const required = new Set<string>();
  for (const view of selected) {
    const owner = owners.get(view.key);
    if (owner === undefined || isExpected(view, at)) continue;
    if (view.firstAt !== null && view.firstAt <= at) required.add(owner);
  }
  for (const view of others) {
    const value = labelValue(view.labels, rule.label);
    if (value !== undefined && view.firstAt !== null && view.firstAt <= at) required.add(namedOwner(value));
  }
  for (const entry of dropped) {
    if (entry.firstAt <= at) required.add(entry.owner);
  }
  if (required.size === 0) return true;
  for (const view of selected) {
    const owner = owners.get(view.key);
    if (owner !== undefined && required.has(owner) && isExpected(view, at) && covered(view)) required.delete(owner);
  }
  return required.size === 0;
}

interface DroppedOwner {
  firstAt: number;
  owner: string;
}

/** Whether the family, or a family its totals are checked against, has
 *  lost track of the series it has seen. */
function lostCoverage(store: SeriesStore, family: string, rule: CoverageRule | undefined): boolean {
  return store.hasOverflowed(family) || (rule !== undefined && rule.alsoKnown.some((other) => store.hasOverflowed(other)));
}

/** An owner named by the rule's label. */
function namedOwner(value: string): string {
  return "n\u0000" + value;
}

/** A series without the label is its own owner. The two kinds of name
 *  start with different letters before a separator, so a label value
 *  spelled like a series key is still a different owner. */
function seriesOwner(key: string): string {
  return "s\u0000" + key;
}

function ownerMap(selected: readonly SeriesView[], rule: CoverageRule | undefined): Map<string, string> {
  const owners = new Map<string, string>();
  if (rule === undefined) return owners;
  for (const view of selected) {
    const value = labelValue(view.labels, rule.label);
    owners.set(view.key, value === undefined ? seriesOwner(view.key) : namedOwner(value));
  }
  return owners;
}

function otherViews(store: SeriesStore, rule: CoverageRule | undefined): SeriesView[] {
  if (rule === undefined) return [];
  return rule.alsoKnown.flatMap((family) => store.list(family));
}

/** Owners that are only remembered as dropped, across the fact's families. */
function droppedOwners(store: SeriesStore, family: string, rule: CoverageRule | undefined): DroppedOwner[] {
  if (rule === undefined) return [];
  const out: DroppedOwner[] = [];
  for (const name of [family, ...rule.alsoKnown]) {
    for (const entry of store.droppedLabels(name, Number.NEGATIVE_INFINITY)) {
      const value = labelValue(entry.labels, rule.label);
      // An unlabelled series of another family cannot be matched here;
      // one of this family is its own owner, as a retained view is.
      if (value !== undefined) out.push({ firstAt: entry.firstAt, owner: namedOwner(value) });
      else if (name === family) out.push({ firstAt: entry.firstAt, owner: seriesOwner(entry.key) });
    }
  }
  return out;
}

/** Buckets points into at most `maxPoints` equal spans of
 *  [fromMs, toMs]. A span with a hole, or with no reading at all, stays
 *  a hole, so a silence keeps its width on the trend. */
export function downsample(points: Points, fromMs: number, toMs: number, maxPoints: number): Points {
  const { times, values } = points;
  if (maxPoints < 1 || times.length <= maxPoints) return { times: times.slice(), values: values.slice() };
  const span = Math.max(1, (toMs - fromMs) / maxPoints);
  const sums = new Array<number>(maxPoints).fill(0);
  const counts = new Array<number>(maxPoints).fill(0);
  const holes = new Array<boolean>(maxPoints).fill(false);
  for (let i = 0; i < times.length; i++) {
    const value = values[i]!;
    const bucket = Math.min(maxPoints - 1, Math.max(0, Math.floor((times[i]! - fromMs) / span)));
    if (value === null || !Number.isFinite(value)) {
      holes[bucket] = true;
      continue;
    }
    sums[bucket] = sums[bucket]! + value;
    counts[bucket] = counts[bucket]! + 1;
  }
  const outTimes: number[] = [];
  const outValues: (number | null)[] = [];
  for (let b = 0; b < maxPoints; b++) {
    outTimes.push(fromMs + (b + 0.5) * span);
    outValues.push(holes[b] || counts[b] === 0 ? null : sums[b]! / counts[b]!);
  }
  return { times: outTimes, values: outValues };
}

/** Per-interval rates for a sparkline, summed across the expected
 *  series at each sample time. Every ring time in the window is on the
 *  timeline, so a scrape at which nothing could be measured is a hole
 *  rather than a join between the readings on either side. A time is
 *  null when a series expected there has no pair ending at it: it is
 *  missing at that scrape, or it has just come back and needs one
 *  sample to re-establish a baseline. Buckets longer than the series
 *  keep their holes. */
export function ratePoints(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number,
  maxPoints: number,
  coverage?: CoverageRule
): Points {
  const selected = selectSeries(store, family, opts);
  if (lostCoverage(store, family, coverage)) return { times: [], values: [] };
  const owners = ownerMap(selected, coverage);
  const others = otherViews(store, coverage);
  const dropped = droppedOwners(store, family, coverage);
  const allTimes = new Set<number>();
  const pairRates = new Map<string, Map<number, number>>();
  for (const view of selected) {
    const rates = new Map<number, number>();
    const { times, values } = view.window(fromMs, toMs);
    let prev: number | null = null;
    let prevAt = 0;
    for (let i = 0; i < times.length; i++) {
      const at = times[i]!;
      const value = values[i]!;
      allTimes.add(at);
      if (!Number.isFinite(value)) {
        prev = null;
        continue;
      }
      if (prev !== null) {
        const increase = value >= prev ? value - prev : value;
        rates.set(at, increase / ((at - prevAt) / 1000));
      }
      prev = value;
      prevAt = at;
    }
    pairRates.set(view.key, rates);
  }
  const times = Array.from(allTimes).sort((a, b) => a - b);
  const values = times.map((at) => {
    let sum = 0;
    let any = false;
    for (const view of selected) {
      if (!isExpected(view, at)) continue;
      const rate = pairRates.get(view.key)!.get(at);
      if (rate === undefined) return null;
      sum += rate;
      any = true;
    }
    if (!any) return null;
    if (coverage !== undefined && !coversOwners(selected, owners, others, dropped, coverage, at, (view) => pairRates.get(view.key)!.has(at))) {
      return null;
    }
    return sum;
  });
  return downsample({ times, values }, fromMs, toMs, maxPoints);
}

function reduceValues(values: readonly number[], reduce: Reduce): number {
  if (reduce === "sum") return values.reduce((a, b) => a + b, 0);
  if (reduce === "max") return Math.max(...values);
  if (reduce === "min") return Math.min(...values);
  return values.reduce((a, b) => a + b, 0) / values.length;
}

/** Gauge values over the window, reduced across the expected series at
 *  each sample time. A time is null when a series expected there has no
 *  sample, and when none was expected at all. Buckets longer than the
 *  series keep their holes. */
export function gaugePoints(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number,
  maxPoints: number,
  reduce: Reduce = "sum",
  coverage?: CoverageRule
): Points {
  const selected = selectSeries(store, family, opts);
  if (lostCoverage(store, family, coverage)) return { times: [], values: [] };
  const owners = ownerMap(selected, coverage);
  const others = otherViews(store, coverage);
  const dropped = droppedOwners(store, family, coverage);
  const allTimes = new Set<number>();
  const present = new Map<string, Map<number, number>>();
  // Timestamps at which a gap marker shares its time with the sample
  // that follows it: the reading is kept, and the line breaks before it.
  const gapBefore = new Map<string, Set<number>>();
  for (const view of selected) {
    const { times, values } = view.window(fromMs, toMs);
    const samples = new Map<number, number>();
    const gaps = new Set<number>();
    for (let i = 0; i < times.length; i++) {
      const at = times[i]!;
      allTimes.add(at);
      if (Number.isFinite(values[i]!)) {
        samples.set(at, values[i]!);
      } else if (i + 1 < times.length && times[i + 1] === at && Number.isFinite(values[i + 1]!)) {
        gaps.add(at);
      }
    }
    present.set(view.key, samples);
    gapBefore.set(view.key, gaps);
  }
  const times = Array.from(allTimes).sort((a, b) => a - b);
  const outTimes: number[] = [];
  const outValues: (number | null)[] = [];
  for (const at of times) {
    const bucket: number[] = [];
    let broken = false;
    for (const view of selected) {
      if (!isExpected(view, at)) continue;
      const value = present.get(view.key)!.get(at);
      if (value === undefined) break;
      if (gapBefore.get(view.key)!.has(at)) broken = true;
      bucket.push(value);
    }
    const whole =
      bucket.length > 0 &&
      bucket.length === selected.filter((view) => isExpected(view, at)).length &&
      (coverage === undefined ||
        coversOwners(selected, owners, others, dropped, coverage, at, (view) => present.get(view.key)!.has(at)));
    if (broken && whole) {
      outTimes.push(at);
      outValues.push(null);
    }
    outTimes.push(at);
    outValues.push(bucket.length === 0 || !whole ? null : reduceValues(bucket, reduce));
  }
  return downsample({ times: outTimes, values: outValues }, fromMs, toMs, maxPoints);
}

export interface Bucket {
  /** Upper bound; Infinity for the `+Inf` bucket. */
  le: number;
  /** Cumulative count, or the window's increase for a rate quantile. */
  count: number;
}

/** An `le` label. Prometheus writes the overflow bucket as `+Inf`, which
 *  `Number()` does not parse. */
function parseBound(raw: string | undefined): number {
  if (raw === undefined) return Number.NaN;
  const text = raw.trim();
  if (text === "+Inf" || text === "Inf" || text === "+Infinity" || text === "Infinity") return Number.POSITIVE_INFINITY;
  if (text === "-Inf" || text === "-Infinity") return Number.NEGATIVE_INFINITY;
  return Number(text);
}

/** Prometheus `histogram_quantile` semantics over cumulative buckets:
 *  linear interpolation inside the bucket that holds the rank, the
 *  upper bound of the first bucket when the rank falls there, and the
 *  lower bound of the last bucket when it falls in the last one. NaN
 *  when fewer than two buckets exist, the last one is not `+Inf`, or
 *  nothing was observed. */
export function quantileFromBuckets(q: number, buckets: readonly Bucket[]): number {
  if (buckets.length < 2) return Number.NaN;
  const last = buckets[buckets.length - 1]!;
  if (last.le !== Number.POSITIVE_INFINITY) return Number.NaN;
  const observations = last.count;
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

interface BucketResult {
  buckets: Bucket[];
  resets: number;
  incomplete: boolean;
  mismatched: boolean;
  overflow: boolean;
  found: boolean;
  notHistogram: boolean;
}

/** Identity of the series that owns a bucket or a `_sum` / `_count`
 *  pair: every label except the ones that distinguish its samples. */
function ownerKey(labels: ReadonlyArray<readonly [string, string]>, without: readonly string[]): string {
  return labels
    .filter(([name]) => !without.includes(name))
    .map(([name, value]) => name + "=" + value)
    .join(",");
}

/** A series can stand for the window only when it is a current
 *  reading and its pairs reach its newest sample. */
function coversWindow(view: SeriesView, delta: Delta, ctx: ReadContext): boolean {
  return isCurrent(view, ctx) && delta.pairs > 0 && delta.lastPairAt === view.lastAt;
}

/** The scrapes in the window at which the series had a usable sample. */
function observedTimes(view: SeriesView, fromMs: number, toMs: number): number[] {
  const { times, values } = view.window(fromMs, toMs);
  const out: number[] = [];
  for (let i = 0; i < times.length; i++) {
    if (Number.isFinite(values[i]!)) out.push(times[i]!);
  }
  return out;
}

function sameTimes(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function sameMembers(a: Set<number>, b: Set<number>): boolean {
  if (a.size !== b.size) return false;
  for (const value of a) if (!b.has(value)) return false;
  return true;
}

function bucketIncreases(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number,
  ctx: ReadContext
): BucketResult {
  const selected = selectSeries(store, family, { ...opts, suffix: "bucket" });
  const none: BucketResult = {
    buckets: [],
    resets: 0,
    incomplete: false,
    mismatched: false,
    overflow: false,
    found: selected.length > 0,
    notHistogram: false,
  };
  if (store.hasOverflowed(family)) return { ...none, overflow: true };
  const acc = new Map<number, number>();
  const owners = new Map<string, Set<number>>();
  let resets = 0;
  let incomplete = false;
  let mismatched = false;
  let intervals: number[] | null = null;
  for (const view of selected) {
    if (view.type !== "histogram") return { ...none, notHistogram: true };
    if (!isExpected(view, toMs)) continue;
    const le = parseBound(labelValue(view.labels, "le"));
    if (Number.isNaN(le)) continue;
    const delta = seriesDelta(view, fromMs, toMs);
    resets += delta.resets;
    if (!coversWindow(view, delta, ctx)) {
      incomplete = true;
      continue;
    }
    // A bucket that was missing at one scrape and back at the next
    // covers less time than its neighbours; the two cannot be added.
    const observed = observedTimes(view, fromMs, toMs);
    if (intervals === null) intervals = observed;
    else if (!sameTimes(intervals, observed)) mismatched = true;
    const owner = ownerKey(view.labels, ["le"]);
    let bounds = owners.get(owner);
    if (bounds === undefined) {
      bounds = new Set<number>();
      owners.set(owner, bounds);
    }
    bounds.add(le);
    acc.set(le, (acc.get(le) ?? 0) + delta.total);
  }
  // Cumulative counts only add up when every engine reports the same
  // bounds; otherwise the buckets describe different populations.
  let reference: Set<number> | null = null;
  for (const bounds of owners.values()) {
    if (reference === null) reference = bounds;
    else if (!sameMembers(reference, bounds)) mismatched = true;
  }
  let running = 0;
  const buckets = Array.from(acc.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([le, count]) => {
      // Cumulative counts never decrease; clamp a malformed scrape.
      running = Math.max(running, count);
      return { le, count: running };
    });
  return { ...none, buckets, resets, incomplete, mismatched };
}

/** Quantile over the window's bucket increases, summed across engines
 *  before interpolation. Null with a reason when it cannot be trusted. */
export function histogramQuantile(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  q: number,
  fromMs: number,
  toMs: number,
  ctx: ReadContext
): QuantileReading {
  const result = bucketIncreases(store, family, opts, fromMs, toMs, ctx);
  const empty: QuantileReading = { value: null, buckets: 0, observations: 0, resets: result.resets, reason: null };
  if (!result.found) return { ...empty, reason: "absent" };
  if (result.notHistogram) return { ...empty, reason: "not_histogram" };
  if (result.overflow) return { ...empty, reason: "overflow" };
  if (result.incomplete) return { ...empty, buckets: result.buckets.length, reason: "incomplete" };
  if (result.mismatched) return { ...empty, buckets: result.buckets.length, reason: "mismatched" };
  if (result.buckets.length === 0) return { ...empty, reason: "insufficient" };
  const last = result.buckets[result.buckets.length - 1]!;
  if (last.le !== Number.POSITIVE_INFINITY) return { ...empty, buckets: result.buckets.length, reason: "no_inf_bucket" };
  const observations = last.count;
  const value = quantileFromBuckets(q, result.buckets);
  if (!Number.isFinite(value)) return { ...empty, buckets: result.buckets.length, observations, reason: "no_observations" };
  return { value, buckets: result.buckets.length, observations, resets: result.resets, reason: null };
}

interface SuffixResult {
  total: number;
  resets: number;
  owners: Set<string>;
  /** The scrapes at which each contributing series was observed. */
  observed: number[][];
  found: boolean;
  incomplete: boolean;
  notHistogram: boolean;
  overflow: boolean;
}

function suffixTotal(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  suffix: Exclude<SampleSuffix, null>,
  fromMs: number,
  toMs: number,
  ctx: ReadContext
): SuffixResult {
  const selected = selectSeries(store, family, { ...opts, suffix });
  const none: SuffixResult = {
    total: 0,
    resets: 0,
    owners: new Set<string>(),
    observed: [],
    found: selected.length > 0,
    incomplete: false,
    notHistogram: false,
    overflow: false,
  };
  if (store.hasOverflowed(family)) return { ...none, overflow: true };
  let total = 0;
  let resets = 0;
  let incomplete = false;
  const owners = new Set<string>();
  const observed: number[][] = [];
  for (const view of selected) {
    if (view.type !== "histogram") return { ...none, notHistogram: true };
    if (!isExpected(view, toMs)) continue;
    const delta = seriesDelta(view, fromMs, toMs);
    resets += delta.resets;
    if (!coversWindow(view, delta, ctx)) {
      incomplete = true;
      continue;
    }
    owners.add(ownerKey(view.labels, []));
    observed.push(observedTimes(view, fromMs, toMs));
    total += delta.total;
  }
  return { ...none, total, resets, owners, observed, incomplete };
}

/** Mean observation value over the window: increase of `_sum` divided
 *  by increase of `_count`. */
export function histogramMean(
  store: SeriesStore,
  family: string,
  opts: QueryOptions,
  fromMs: number,
  toMs: number,
  ctx: ReadContext
): MeanReading {
  const sum = suffixTotal(store, family, opts, "sum", fromMs, toMs, ctx);
  const count = suffixTotal(store, family, opts, "count", fromMs, toMs, ctx);
  const empty: MeanReading = { mean: null, observations: 0, resets: sum.resets + count.resets, reason: null };
  if (!sum.found || !count.found) return { ...empty, reason: "absent" };
  if (sum.notHistogram || count.notHistogram) return { ...empty, reason: "not_histogram" };
  if (sum.overflow || count.overflow) return { ...empty, reason: "overflow" };
  if (sum.incomplete || count.incomplete) return { ...empty, reason: "incomplete" };
  // A mean over `_sum` divided by a `_count` from different engines is
  // not a mean of anything.
  if (sum.owners.size !== count.owners.size || Array.from(sum.owners).some((owner) => !count.owners.has(owner))) {
    return { ...empty, reason: "mismatched" };
  }
  // The same engines, but observed at different scrapes, are still
  // different populations.
  const observed = [...sum.observed, ...count.observed];
  const reference = observed[0];
  if (reference !== undefined && observed.some((times) => !sameTimes(reference, times))) {
    return { ...empty, reason: "mismatched" };
  }
  if (count.total <= 0) return { ...empty, observations: count.total, reason: "no_observations" };
  return { mean: sum.total / count.total, observations: count.total, resets: empty.resets, reason: null };
}
