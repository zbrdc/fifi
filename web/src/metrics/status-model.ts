/**
 * The status bar's view model: which facts to show, their current
 * values, and their trends over the selected range. Every figure comes
 * from the store through the query layer; this module only chooses
 * families, formats numbers, and words the state. A family the server
 * does not publish omits its fact, so the bar never shows a zero for
 * something that was not measured.
 *
 * A fact whose series are not all current reads "—" with the reason in
 * its detail, never a partial total. When other series have dropped
 * out, what remains is labelled in the value itself as the total over
 * the engines (or GPUs) still reporting: without authoritative
 * membership the bar cannot tell an engine that left from one whose
 * metric went missing, so it does not call the figure a total of all of
 * them. Each total is checked on its own, against every engine the
 * fact has seen, so an engine that still reports one queue family
 * cannot mask its absence from the other. When polling has stopped for
 * good (a refused key, a server without the route) every fact reads "—"
 * too, so an old figure cannot sit in the bar looking live.
 *
 * Pure and DOM-free.
 */

import { formatBytes, formatTokens } from "../format.js";
import type { MetricsState } from "./diagnostics.js";
import { labelValue } from "./parse.js";
import {
  counterRate,
  DROPPED_WINDOW_MS,
  gaugePoints,
  isCurrent,
  latestEach,
  latestSum,
  ratePoints,
  type RateReason,
  type ReadContext,
  type Reduce,
} from "./query.js";
import { valueRange } from "./sparkline.js";
import type { SeriesStore } from "./store.js";

export type RangeId = "2m" | "10m" | "1h";

export interface RangeOption {
  id: RangeId;
  label: string;
  ms: number;
}

export const RANGES: readonly RangeOption[] = [
  { id: "2m", label: "2 min", ms: 120_000 },
  { id: "10m", label: "10 min", ms: 600_000 },
  { id: "1h", label: "1 hour", ms: 3_600_000 },
];

export const DEFAULT_RANGE: RangeId = "10m";

/** The range for a stored id, falling back to the default. */
export function rangeOf(id: unknown): RangeOption {
  return RANGES.find((option) => option.id === id) ?? RANGES.find((option) => option.id === DEFAULT_RANGE)!;
}

export type FactTone = "normal" | "warn";

export interface StatusFact {
  id: string;
  label: string;
  value: string;
  /** Scope, window, and any caveat, shown as a tooltip and in the
   *  accessible name. */
  detail: string;
  tone: FactTone;
  trend: (number | null)[];
  /** Sample time of each trend point. */
  trendTimes: number[];
  /** The window the trend covers; its points are placed by time across
   *  it, so a silence is as wide as it was long. */
  trendFrom: number;
  trendTo: number;
  /** Accessible description of the trend. */
  trendLabel: string;
}

export interface StatusModel {
  state: MetricsState;
  stateText: string;
  facts: StatusFact[];
  range: RangeId;
  rangeLabel: string;
}

export interface StatusInput {
  store: SeriesStore;
  nowMs: number;
  range: RangeId;
  staleAfterMs: number;
  state: MetricsState;
  /** Why the state is what it is; shown in parentheses. */
  stateDetail: string | null;
  lastSuccessAt: number | null;
}

/** Sparkline points per fact; longer windows are bucketed to this. */
const MAX_POINTS = 120;

/** States in which polling has stopped until something changes, so no
 *  reading in the store can be presented as current. */
const TERMINAL_STATES: readonly MetricsState[] = ["unauthorized", "unsupported"];

const OVER_CAPACITY = "history is over capacity";

export function formatAge(ms: number): string {
  if (ms < 60_000) return Math.max(0, Math.round(ms / 1000)) + " s";
  if (ms < 3_600_000) return Math.round(ms / 60_000) + " min";
  return (ms / 3_600_000).toFixed(1) + " h";
}

function reasonText(reason: RateReason): string | null {
  switch (reason) {
    case "insufficient":
      return "waiting for a second sample";
    case "incomplete":
      return "a series has no current reading";
    case "overflow":
      return OVER_CAPACITY;
    case "not_counter":
      return "not a counter";
    case "absent":
      return "not reported";
    case null:
      return null;
  }
}

function formatRate(perSecond: number, unit: string): string {
  if (perSecond >= 1000) return formatTokens(Math.round(perSecond)) + " " + unit;
  if (perSecond >= 100) return Math.round(perSecond) + " " + unit;
  return perSecond.toFixed(1) + " " + unit;
}

function trendLabel(
  label: string,
  unit: string,
  range: RangeOption,
  trend: readonly (number | null)[],
  emptyNote: string | null = null,
  scope: Scope | null = null
): string {
  // A trend of a population that is not whole says so, as the figure
  // does. A population that cannot be told is not counted: when the
  // history is over capacity, the owners still in the store are not all
  // of them.
  const coverage = scope !== null && isPartial(scope) && emptyNote !== OVER_CAPACITY
    ? " (" + scope.reporting + " of " + scope.known + " " + scope.unit + " reporting)"
    : "";
  const span = valueRange(trend);
  if (span === null) {
    // Times with no total at all are not the same as no times: the
    // series were sampled, but no time had a complete total.
    const empty = emptyNote ?? (trend.length > 0 ? "no complete samples" : "no samples yet");
    return label + " trend over the last " + range.label + ": " + empty + coverage;
  }
  if (unit === "ns") {
    return (
      label +
      " trend over the last " +
      range.label +
      ": " +
      formatDurationNs(span.min) +
      " to " +
      formatDurationNs(span.max) +
      coverage
    );
  }
  if (unit === "toggle") {
    const flag = (v: number) => (v >= 1 ? "on" : "off");
    return label + " trend over the last " + range.label + ": " + flag(span.min) + " to " + flag(span.max) + coverage;
  }
  const fmt = (v: number) => (v >= 1000 ? formatTokens(Math.round(v)) : v.toFixed(1));
  return (
    label +
    " trend over the last " +
    range.label +
    ": " +
    fmt(span.min) +
    " to " +
    fmt(span.max) +
    " " +
    unit +
    coverage
  );
}

function joinDetail(parts: ReadonlyArray<string | null>): string {
  return parts.filter((part): part is string => part !== null && part !== "").join(" · ");
}

function droppedText(dropped: number): string | null {
  return dropped > 0 ? dropped + " series dropped out in the last hour" : null;
}

function resetsText(resets: number): string | null {
  return resets > 0 ? resets + " counter reset" + (resets === 1 ? "" : "s") + " in window" : null;
}

function seriesText(count: number): string {
  return count === 1 ? "1 series" : count + " series";
}

/** Who a total covers, and who is reporting right now. */
interface Scope {
  known: number;
  reporting: number;
  unit: string;
}

/**
 * Counts the engines (or GPUs) behind one family by their label,
 * falling back to series when the label is absent. Series that dropped
 * out count as known, and so do the engines the other families of the
 * same fact have seen: a total that leaves them out is not a total of
 * what the bar has seen.
 */
function scopeOf(
  store: SeriesStore,
  family: string,
  alsoKnown: readonly string[],
  label: string,
  ctx: ReadContext
): Scope {
  const named = new Set<string>();
  const reporting = new Set<string>();
  // A series without the label is its own unit, counted once whether it
  // is still retained or only remembered as dropped.
  const bare = new Set<string>();
  let bareReporting = 0;
  const since = ctx.nowMs - DROPPED_WINDOW_MS;
  for (const view of store.list(family)) {
    const name = labelValue(view.labels, label);
    if (name === undefined) {
      bare.add(view.key);
      if (isCurrent(view, ctx)) bareReporting++;
      continue;
    }
    named.add(name);
    if (isCurrent(view, ctx)) reporting.add(name);
  }
  for (const entry of store.droppedLabels(family, since)) {
    const name = labelValue(entry.labels, label);
    if (name === undefined) bare.add(entry.key);
    else named.add(name);
  }
  for (const other of alsoKnown) {
    for (const view of store.list(other)) {
      const name = labelValue(view.labels, label);
      if (name !== undefined) named.add(name);
    }
    for (const entry of store.droppedLabels(other, since)) {
      const name = labelValue(entry.labels, label);
      if (name !== undefined) named.add(name);
    }
  }
  const unit = named.size === 0 ? "series" : label === "gpu_uuid" ? "GPUs" : label + "s";
  return { known: named.size + bare.size, reporting: reporting.size + bareReporting, unit };
}

function isPartial(scope: Scope): boolean {
  return scope.reporting < scope.known;
}

/** The visible qualifier for a total that does not cover everything
 *  the fact has seen. It labels a figure that is shown; a part that
 *  reads "—" carries no figure to qualify. */
function scopeSuffix(scope: Scope, part?: string): string {
  if (!isPartial(scope)) return "";
  return " (" + (part === undefined ? "" : part + ": ") + scope.reporting + " of " + scope.known + " " + scope.unit + " reporting)";
}

function scopeDetail(scope: Scope, all: string): string {
  if (isPartial(scope)) {
    return scope.reporting + " of " + scope.known + " " + scope.unit + " still reporting";
  }
  return scope.unit === "series" ? seriesText(scope.known) : all;
}

function allEngines(scope: Scope): string {
  return scope.known === 1 ? "1 engine" : "all " + scope.known + " engines";
}

function allGpus(scope: Scope): string {
  return scope.known === 1 ? "1 GPU" : scope.known + " GPUs";
}

/** A family the server publishes, or published until the series cap
 *  took its last series: that one still has a fact, reading "—". */
function published(store: SeriesStore, family: string): boolean {
  return store.list(family).length > 0 || store.hasOverflowed(family);
}

function rateFact(
  input: StatusInput,
  range: RangeOption,
  spec: { id: string; label: string; family: string; unit: string; note: string }
): StatusFact | null {
  const { store } = input;
  if (!published(store, spec.family)) return null;
  const to = input.nowMs;
  const from = to - range.ms;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const reading = counterRate(store, spec.family, {}, from, to, ctx);
  const scope = scopeOf(store, spec.family, [], "engine", ctx);
  const points = ratePoints(store, spec.family, {}, from, to, MAX_POINTS, { label: "engine", alsoKnown: [] });
  const trend = points.values;
  const available = reading.perSecond !== null;
  const partial = isPartial(scope);
  return {
    id: spec.id,
    label: spec.label,
    value: available ? formatRate(reading.perSecond!, spec.unit) + scopeSuffix(scope) : "—",
    // With the history over capacity nothing about the population or
    // the counts can be said, so the tooltip says only that.
    detail:
      reading.reason === "overflow"
        ? OVER_CAPACITY
        : joinDetail([
            range.label + " average",
            spec.note,
            scopeDetail(scope, seriesText(reading.series)),
            available && reading.coveredMs < range.ms - 1000
              ? "observed " + formatAge(reading.coveredMs) + " of " + range.label
              : null,
            resetsText(reading.resets),
            droppedText(reading.dropped),
            reasonText(reading.reason),
          ]),
    tone: available && !partial ? "normal" : "warn",
    trend,
    trendTimes: points.times,
    trendFrom: from,
    trendTo: to,
    trendLabel: trendLabel(
      spec.label,
      spec.unit,
      range,
      trend,
      reading.reason === "overflow" ? OVER_CAPACITY : null,
      scope
    ),
  };
}

function queueFact(input: StatusInput, range: RangeOption): StatusFact | null {
  const { store } = input;
  const liveFamily = "fifi_engine_live_jobs";
  const queuedFamily = "fifi_engine_queued_jobs";
  const hasLive = published(store, liveFamily);
  const hasQueued = published(store, queuedFamily);
  if (!hasLive && !hasQueued) return null;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const live = latestSum(store, liveFamily, {}, ctx);
  const queued = latestSum(store, queuedFamily, {}, ctx);
  const to = input.nowMs;
  const from = to - range.ms;
  const trendFamily = hasQueued ? queuedFamily : liveFamily;
  // Either family having lost coverage makes both totals unknown: each
  // is checked against the engines the other has seen.
  const overCapacity = store.hasOverflowed(liveFamily) || store.hasOverflowed(queuedFamily);
  // The trend is held to the same rule as the figure, at every time:
  // a time at which an engine the other family knows has no reading
  // here has no total, so the trend never shows a partial one.
  const alsoKnown = trendFamily === queuedFamily ? (hasLive ? [liveFamily] : []) : hasQueued ? [queuedFamily] : [];
  const points = gaugePoints(store, trendFamily, {}, from, to, MAX_POINTS, "sum", {
    label: "engine",
    alsoKnown,
  });
  // Each total is checked on its own, against every engine either
  // family has seen: an engine that still reports live jobs but has
  // stopped reporting queued ones is missing from the queued total.
  const liveScope = scopeOf(store, liveFamily, hasQueued ? [queuedFamily] : [], "engine", ctx);
  const queuedScope = scopeOf(store, queuedFamily, hasLive ? [liveFamily] : [], "engine", ctx);
  // With one family published there is nothing to compare, so its scope
  // is the fact's scope.
  const sameScope =
    !hasLive ||
    !hasQueued ||
    (liveScope.known === queuedScope.known &&
      liveScope.reporting === queuedScope.reporting &&
      liveScope.unit === queuedScope.unit);
  const absent = live.absent + queued.absent;
  const parts: string[] = [];
  let anyShown = false;
  if (hasLive) {
    const shown = !overCapacity && live.value !== null;
    anyShown = anyShown || shown;
    parts.push((shown ? String(live.value) : "—") + " live" + (shown && !sameScope ? scopeSuffix(liveScope, "live") : ""));
  }
  if (hasQueued) {
    const shown = !overCapacity && queued.value !== null;
    anyShown = anyShown || shown;
    parts.push(
      (shown ? String(queued.value) : "—") + " queued" + (shown && !sameScope ? scopeSuffix(queuedScope, "queued") : "")
    );
  }
  // A family the server does not publish is not part of the fact, so it
  // cannot make the family that is published look degraded.
  const partial = (hasLive && isPartial(liveScope)) || (hasQueued && isPartial(queuedScope));
  const complete = absent === 0 && !overCapacity && !partial;
  const shared = hasLive ? liveScope : queuedScope;
  const trendScope = hasQueued ? queuedScope : liveScope;
  const value = parts.join(" · ") + (sameScope && anyShown ? scopeSuffix(shared) : "");
  return {
    id: "queue",
    label: "Queue",
    value,
    // With the history over capacity nothing about the population or
    // the counts can be said, so the tooltip says only that.
    detail: overCapacity
      ? OVER_CAPACITY
      : joinDetail([
          sameScope
            ? scopeDetail(hasLive ? liveScope : queuedScope, allEngines(hasLive ? liveScope : queuedScope))
            : joinDetail([
                hasLive ? "live: " + scopeDetail(liveScope, allEngines(liveScope)) : null,
                hasQueued ? "queued: " + scopeDetail(queuedScope, allEngines(queuedScope)) : null,
              ]),
          absent > 0 ? absent + " series without a current sample" : null,
          droppedText(live.dropped + queued.dropped),
        ]),
    tone: complete ? "normal" : "warn",
    trend: points.values,
    trendTimes: points.times,
    trendFrom: from,
    trendTo: to,
    trendLabel: trendLabel(
      hasQueued ? "Queued jobs" : "Live jobs",
      "jobs",
      range,
      points.values,
      overCapacity ? OVER_CAPACITY : null,
      trendScope
    ),
  };
}

function admissionFact(input: StatusInput, range: RangeOption): StatusFact | null {
  const { store } = input;
  const family = "fifi_sched_admitted_total";
  if (!published(store, family)) return null;
  const to = input.nowMs;
  const from = to - range.ms;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const admitted = counterRate(store, family, {}, from, to, ctx);
  // Each family is checked against the engines the other admission
  // families have seen, so an engine that reports admissions but has
  // never reported rejections is named in the rejection figure.
  const families = [family, "fifi_sched_rejected_total", "fifi_sched_deferred_total"].filter((name) =>
    published(store, name)
  );
  const scope = scopeOf(store, family, families.filter((name) => name !== family), "engine", ctx);
  const points = ratePoints(store, family, {}, from, to, MAX_POINTS, {
    label: "engine",
    alsoKnown: families.filter((name) => name !== family),
  });
  // Each figure is checked against the engines the other families have
  // seen, so one family having lost coverage makes them all unknown.
  const lost = families.some((name) => store.hasOverflowed(name));
  // A family the server does not publish is left out rather than shown as zero.
  let partPartial = false;
  let partUnknown = false;
  const part = (name: string, label: string): string | null => {
    if (!published(store, name)) return null;
    const reading = counterRate(store, name, {}, from, to, ctx);
    const partScope = scopeOf(store, name, families.filter((other) => other !== name), "engine", ctx);
    partPartial = partPartial || isPartial(partScope);
    // A published part with no rate of its own is not a reason to look
    // unconcerned.
    partUnknown = partUnknown || reading.perSecond === null;
    return (
      label +
      " " +
      (reading.perSecond === null
        ? "—"
        : formatRate(reading.perSecond, "/s") + scopeSuffix(partScope, label))
    );
  };
  // The parts are built first: whether one of them is partial decides
  // the tone.
  const parts = [part("fifi_sched_rejected_total", "rejected"), part("fifi_sched_deferred_total", "deferred")];
  const rejected = counterRate(store, "fifi_sched_rejected_total", {}, from, to, ctx);
  const available = admitted.perSecond !== null && !lost;
  const partial = isPartial(scope) || partPartial || partUnknown;
  return {
    id: "admission",
    label: "Admission",
    value: available ? formatRate(admitted.perSecond!, "/s") + scopeSuffix(scope, "admitted") : "—",
    // With the history over capacity nothing about the population or
    // the counts can be said, so the tooltip says only that.
    detail: lost
      ? OVER_CAPACITY
      : joinDetail([
          range.label + " average",
          scopeDetail(scope, "all engines"),
          parts[0] ?? null,
          parts[1] ?? null,
          available && admitted.coveredMs < range.ms - 1000
            ? "observed " + formatAge(admitted.coveredMs) + " of " + range.label
            : null,
          resetsText(admitted.resets),
          droppedText(admitted.dropped),
          reasonText(admitted.reason),
        ]),
    tone: (rejected.perSecond ?? 0) > 0 || !available || partial ? "warn" : "normal",
    trend: points.values,
    trendTimes: points.times,
    trendFrom: from,
    trendTo: to,
    trendLabel: trendLabel(
      "Admissions",
      "per second",
      range,
      points.values,
      admitted.reason === "overflow" || lost ? OVER_CAPACITY : null,
      scope
    ),
  };
}

function powerFact(input: StatusInput, range: RangeOption): StatusFact | null {
  const { store } = input;
  const family = "fifi_gpu_power_watts";
  if (!published(store, family)) return null;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const power = latestSum(store, family, {}, ctx);
  const to = input.nowMs;
  const from = to - range.ms;
  // The server identifies a GPU by `gpu_uuid`; a series without it is
  // checked on its own.
  const points = gaugePoints(store, family, {}, from, to, MAX_POINTS, "sum", { label: "gpu_uuid", alsoKnown: [] });
  const scope = scopeOf(store, family, [], "gpu_uuid", ctx);
  const complete = power.absent === 0 && !power.overflow && !isPartial(scope);
  return {
    id: "power",
    label: "GPU power",
    value: power.overflow || power.value === null ? "—" : Math.round(power.value) + " W" + scopeSuffix(scope),
    detail: power.overflow
      ? OVER_CAPACITY
      : joinDetail([
          scopeDetail(scope, allGpus(scope)),
          power.absent > 0 ? power.absent + " series without a current sample" : null,
          droppedText(power.dropped),
        ]),
    tone: complete ? "normal" : "warn",
    trend: points.values,
    trendTimes: points.times,
    trendFrom: from,
    trendTo: to,
    trendLabel: trendLabel("GPU power", "W", range, points.values, power.overflow ? OVER_CAPACITY : null, scope),
  };
}

/** How a gauge fact writes its latest reading. */
type GaugeUnit = "count" | "bytes" | "ratio" | "percent" | "ns" | "us" | "mhz" | "celsius" | "watts" | "toggle";

function formatDurationNs(value: number): string {
  if (value >= 999_950_000) return (value / 1_000_000_000).toFixed(1) + " s";
  if (value >= 999_950) return (value / 1_000_000).toFixed(1) + " ms";
  if (value >= 999.5) return (value / 1000).toFixed(1) + " µs";
  return Math.round(value) + " ns";
}

function formatGauge(value: number, unit: GaugeUnit): string {
  switch (unit) {
    case "bytes":
      return formatBytes(value);
    case "ratio":
      return Math.round(value * 100) + "%";
    case "percent":
      return Math.round(value) + "%";
    case "ns":
      return formatDurationNs(value);
    case "us":
      return value >= 1000 ? (value / 1000).toFixed(1) + " ms" : Math.round(value) + " µs";
    case "mhz":
      return Math.round(value) + " MHz";
    case "celsius":
      return Math.round(value) + " °C";
    case "watts":
      return Math.round(value) + " W";
    case "toggle":
      return value >= 1 ? "on" : "off";
    case "count":
      return String(Math.round(value));
  }
}

/** The latest reading of a family reduced over its series. The sum
 *  reading carries the bookkeeping (absent series, overflow, dropped);
 *  a max or mean is taken over the series that reading covers. */
function latestReduced(
  store: SeriesStore,
  family: string,
  ctx: ReadContext,
  reduce: Reduce
): { value: number | null; series: number; absent: number; dropped: number; overflow: boolean } {
  const sum = latestSum(store, family, {}, ctx);
  if (sum.overflow || sum.value === null) {
    return { value: null, series: sum.series, absent: sum.absent, dropped: sum.dropped, overflow: sum.overflow };
  }
  if (reduce === "sum") {
    return { value: sum.value, series: sum.series, absent: sum.absent, dropped: sum.dropped, overflow: false };
  }
  const values = latestEach(store, family, {}, ctx).map((reading) => reading.value);
  if (values.length === 0) {
    return { value: null, series: sum.series, absent: sum.absent, dropped: sum.dropped, overflow: false };
  }
  const total = values.reduce((acc, value) => acc + value, 0);
  const value = reduce === "max" ? Math.max(...values) : reduce === "min" ? Math.min(...values) : total / values.length;
  return { value, series: sum.series, absent: sum.absent, dropped: sum.dropped, overflow: false };
}

/** A gauge family: its latest reading over its series, and its trend. */
function gaugeFact(
  input: StatusInput,
  range: RangeOption,
  spec: {
    id: string;
    label: string;
    family: string;
    unit: GaugeUnit;
    reduce?: Reduce;
    scopeLabel?: string;
    note?: string;
  }
): StatusFact | null {
  const { store } = input;
  if (!published(store, spec.family)) return null;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const scopeLabel = spec.scopeLabel ?? "engine";
  const reduce = spec.reduce ?? "sum";
  const to = input.nowMs;
  const from = to - range.ms;
  const reading = latestReduced(store, spec.family, ctx, reduce);
  const points = gaugePoints(store, spec.family, {}, from, to, MAX_POINTS, reduce, { label: scopeLabel, alsoKnown: [] });
  const scope = scopeOf(store, spec.family, [], scopeLabel, ctx);
  const available = reading.value !== null;
  return {
    id: spec.id,
    label: spec.label,
    value: available ? formatGauge(reading.value!, spec.unit) + scopeSuffix(scope) : "—",
    detail: reading.overflow
      ? OVER_CAPACITY
      : joinDetail([
          spec.note ?? null,
          scopeDetail(scope, seriesText(reading.series)),
          reading.absent > 0 ? reading.absent + " series without a current sample" : null,
          droppedText(reading.dropped),
        ]),
    tone: available && reading.absent === 0 && !isPartial(scope) ? "normal" : "warn",
    trend: points.values,
    trendTimes: points.times,
    trendFrom: from,
    trendTo: to,
    trendLabel: trendLabel(spec.label, spec.unit, range, points.values, reading.overflow ? OVER_CAPACITY : null, scope),
  };
}

/** One titled block of facts on the Monitor's metrics tab. */
export interface EngineGroup {
  id: string;
  title: string;
  facts: StatusFact[];
}

/**
 * The engine's own machinery as facts: scheduler pressure, KV residency,
 * MoE expert residency, the GPU beyond power, dormant KV recall,
 * and decision engine.
 * A family the server does not publish omits its fact, so a build
 * without a feature shows no row for it rather than a zero.
 */
export function buildEngineGroups(input: StatusInput): EngineGroup[] {
  const range = rangeOf(input.range);
  const terminal = TERMINAL_STATES.includes(input.state);
  const group = (id: string, title: string, facts: Array<StatusFact | null>): EngineGroup => {
    const present = facts.filter((fact): fact is StatusFact => fact !== null);
    return { id, title, facts: terminal ? present.map(stopped) : present };
  };
  const rate = (id: string, label: string, family: string, unit: string, note: string): StatusFact | null =>
    rateFact(input, range, { id, label, family, unit, note });
  return [
    group("scheduler", "Scheduler", [
      gaugeFact(input, range, {
        id: "max-window",
        label: "Max window",
        family: "fifi_sched_max_window",
        unit: "count",
        reduce: "max",
        note: "largest window over the engines",
      }),
      rate("deferred", "Deferred", "fifi_sched_deferred_total", "/s", "requests deferred by admission"),
      rate("rejected", "Rejected", "fifi_sched_rejected_total", "/s", "requests refused by admission"),
      rate(
        "preempted-recompute",
        "Preempted (recompute)",
        "fifi_sched_preempted_recompute_total",
        "/s",
        "sessions preempted and recomputed"
      ),
      rate("preempted-swap", "Preempted (swap)", "fifi_sched_preempted_swap_total", "/s", "sessions swapped out"),
    ]),
    group("kv", "Prefix & KV residency", [
      gaugeFact(input, range, {
        id: "shared-disk-kv",
        label: "Shared-disk KV",
        family: "fifi_honeycomb_shared_disk_kv_used_bytes",
        unit: "bytes",
      }),
      gaugeFact(input, range, {
        id: "dormant-hot-kv",
        label: "Hot KV",
        family: "fifi_dormant_hot_kv_bytes",
        unit: "bytes",
      }),
      gaugeFact(input, range, {
        id: "dormant-dense-kv",
        label: "Dense KV budget",
        family: "fifi_dormant_dense_kv_bytes",
        unit: "bytes",
        note: "byte budget for one ceiling-sized session, not what is resident",
      }),
      gaugeFact(input, range, {
        id: "honeycomb-cells",
        label: "Live cells",
        family: "fifi_honeycomb_live_allocated_cells",
        unit: "count",
      }),
      rate("block-writes", "Block writes", "fifi_honeycomb_block_writes_total", "/s", "blocks written to backing"),
      rate(
        "block-dedup",
        "Blocks reused",
        "fifi_honeycomb_block_dedup_reused_total",
        "/s",
        "blocks served by deduplication instead of a write"
      ),
    ]),
    group("moe", "MoE experts", [
      gaugeFact(input, range, {
        id: "decode-experts",
        label: "Unique decode experts",
        family: "fifi_moe_heat_unique_decode_experts_pct",
        unit: "percent",
        reduce: "mean",
      }),
      gaugeFact(input, range, {
        id: "prefill-experts",
        label: "Unique prefill experts",
        family: "fifi_moe_heat_unique_prefill_experts_pct",
        unit: "percent",
        reduce: "mean",
      }),
      gaugeFact(input, range, {
        id: "expert-bytes",
        label: "Expert bytes",
        family: "fifi_moe_heat_expert_bytes",
        unit: "bytes",
        // Bytes of one routed expert, so engines are not added together.
        reduce: "max",
        note: "device weight bytes of one routed expert; the largest engine",
      }),
      gaugeFact(input, range, {
        id: "evicted-experts",
        label: "Evicted experts",
        family: "fifi_moe_evict_total_experts",
        unit: "count",
      }),
      rate("graph-captures", "Graph captures", "fifi_moe_heat_gpu_graph_captures_total", "/s", "graphs captured"),
      rate("graph-replays", "Graph replays", "fifi_moe_heat_gpu_graph_replays_total", "/s", "graphs replayed"),
      rate(
        "graph-invalidations",
        "Graph invalidations",
        "fifi_moe_evict_graph_invalidations_total",
        "/s",
        "graphs invalidated by eviction"
      ),
    ]),
    group("gpu", "GPU", [
      gaugeFact(input, range, {
        id: "gpu-util",
        label: "Utilisation",
        family: "fifi_gpu_utilization_ratio",
        unit: "ratio",
        reduce: "mean",
        scopeLabel: "gpu_uuid",
      }),
      gaugeFact(input, range, {
        id: "gpu-memory",
        label: "Memory used",
        family: "fifi_gpu_memory_used_bytes",
        unit: "bytes",
        scopeLabel: "gpu_uuid",
      }),
      gaugeFact(input, range, {
        id: "gpu-temp",
        label: "Temperature",
        family: "fifi_gpu_temperature_celsius",
        unit: "celsius",
        reduce: "max",
        scopeLabel: "gpu_uuid",
      }),
      gaugeFact(input, range, {
        id: "gpu-clock",
        label: "Graphics clock",
        family: "fifi_gpu_clock_graphics_mhz",
        unit: "mhz",
        reduce: "mean",
        scopeLabel: "gpu_uuid",
      }),
      gaugeFact(input, range, {
        id: "gpu-power-limit",
        label: "Power limit",
        family: "fifi_gpu_power_limit_watts",
        unit: "watts",
        scopeLabel: "gpu_uuid",
      }),
      rate("gpu-energy", "Energy", "fifi_gpu_energy_joules_total", "W", "board energy drawn per second"),
    ]),
    group("dormant", "Dormant KV recall", [
      gaugeFact(input, range, {
        id: "recall-p50",
        label: "Recall p50",
        family: "fifi_dormant_recall_us_p50",
        unit: "us",
        reduce: "max",
      }),
      gaugeFact(input, range, {
        id: "recall-p95",
        label: "Recall p95",
        family: "fifi_dormant_recall_us_p95",
        unit: "us",
        reduce: "max",
      }),
      gaugeFact(input, range, {
        id: "recall-p99",
        label: "Recall p99",
        family: "fifi_dormant_recall_us_p99",
        unit: "us",
        reduce: "max",
      }),
      rate("promoted", "Blocks promoted", "fifi_dormant_blocks_promoted_total", "/s", "blocks recalled to hot"),
      rate("demoted", "Blocks demoted", "fifi_dormant_blocks_demoted_total", "/s", "blocks parked"),
      rate("nvme-read", "NVMe read", "fifi_dormant_nvme_read_bytes_total", "B/s", "bytes read from backing"),
    ]),
    group("decision", "Decision engine", [
      rate("decision-requests", "Requests", "fifi_decision_requests_total", "/s", "decision requests finished"),
      rate("decision-succeeded", "Succeeded", "fifi_decision_succeeded_total", "/s", "decision requests completed successfully"),
      rate("decision-failed", "Failed", "fifi_decision_failed_total", "/s", "decision requests failed"),
      rate("decision-cancelled", "Cancelled", "fifi_decision_cancelled_total", "/s", "decision requests cancelled"),
      rate("decision-questions", "Questions", "fifi_decision_questions_total", "q/s", "decision questions evaluated"),
      rate("decision-prompt-tokens", "Prompt tokens", "fifi_decision_prompt_tokens_total", "tok/s", "decision prompt tokens across succeeded jobs"),
      gaugeFact(input, range, {
        id: "decision-max-exec",
        label: "Max exec",
        family: "fifi_decision_max_exec_ns",
        unit: "ns",
        reduce: "max",
        note: "longest completed decision execution since start",
      }),
      gaugeFact(input, range, {
        id: "decision-max-wait",
        label: "Max queue wait",
        family: "fifi_decision_max_queue_wait_ns",
        unit: "ns",
        reduce: "max",
        note: "longest decision queue wait since start",
      }),
      gaugeFact(input, range, {
        id: "decision-queue-depth-max",
        label: "Peak queue depth",
        family: "fifi_decision_queue_depth_max",
        unit: "count",
        reduce: "max",
        note: "highest observed decision queue depth since start",
      }),
      rate("decision-burst-reorders", "Burst reorders", "fifi_decision_burst_reorders_total", "/s", "decision jobs selected ahead of the FIFO head"),
      rate("decision-burst-promotions", "Starvation promotions", "fifi_decision_burst_starvation_promotions_total", "/s", "waiting requests promoted past burst aging cap"),
      gaugeFact(input, range, {
        id: "decision-burst-sched",
        label: "Burst scheduler",
        family: "fifi_decision_burst_sched_enabled",
        unit: "toggle",
        reduce: "max",
        note: "on when FIFI_DECISION_BURST_SCHED is active on any engine",
      }),
    ]),
  ];
}

function stateText(input: StatusInput): string {
  const age = input.lastSuccessAt === null ? null : input.nowMs - input.lastSuccessAt;
  const detail = input.stateDetail === null || input.stateDetail === "" ? "" : " (" + input.stateDetail + ")";
  const lastSample = age === null || age <= 0 ? "" : " · last sample " + formatAge(age) + " ago";
  switch (input.state) {
    case "off":
      return "Status bar off";
    case "starting":
      return "Metrics starting…";
    case "live":
      return "Live · " + (age === null ? "just now" : formatAge(age) + " ago");
    case "interrupted":
      // The last scrape failed, or the tab was hidden, so nothing in
      // the bar is current any more.
      return "Interrupted" + (lastSample === "" ? "" : " ·" + lastSample.slice(2)) + detail;
    case "stale":
      return "Stale · last sample " + (age === null ? "unknown" : formatAge(age) + " ago");
    case "unavailable":
      return "Metrics unavailable" + detail;
    case "unauthorized":
      return "Metrics need the API key" + lastSample;
    case "unsupported":
      return "This server does not publish /metrics" + lastSample;
  }
}

function stopped(fact: StatusFact): StatusFact {
  return {
    ...fact,
    value: "—",
    // A fact whose history is over capacity still says so: that is a
    // reason there is no figure, and the bar already shows that polling
    // stopped.
    detail: fact.detail === OVER_CAPACITY ? OVER_CAPACITY : "no current reading · polling stopped",
    tone: "warn",
    trend: [],
    trendTimes: [],
    trendLabel: fact.label + " trend: no current samples",
  };
}

/** Builds the model the status bar renders. */
export function buildStatusModel(input: StatusInput): StatusModel {
  const range = rangeOf(input.range);
  const facts = [
    // The server's token counters are updated once per completed
    // request, so these are rates of finished work: a generation that is
    // still running is not in them yet.
    rateFact(input, range, {
      id: "decode",
      label: "Completed decode",
      family: "fifi_serving_decode_tokens_total",
      unit: "tok/s",
      note: "counted when a request finishes",
    }),
    rateFact(input, range, {
      id: "prefill",
      label: "Completed prefill",
      family: "fifi_serving_prefill_tokens_total",
      unit: "tok/s",
      note: "counted when a request finishes",
    }),
    queueFact(input, range),
    admissionFact(input, range),
    powerFact(input, range),
  ].filter((fact): fact is StatusFact => fact !== null);
  const terminal = TERMINAL_STATES.includes(input.state);
  return {
    state: input.state,
    stateText: stateText(input),
    facts: terminal ? facts.map(stopped) : facts,
    range: range.id,
    rangeLabel: range.label,
  };
}
