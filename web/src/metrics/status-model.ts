/**
 * The status bar's view model: which facts to show, their current
 * values, and their trends over the selected range. Every figure comes
 * from the store through the query layer; this module only chooses
 * families, formats numbers, and words the state. A family the server
 * does not publish omits its fact, so the bar never shows a zero for
 * something that was not measured.
 *
 * A fact whose series are not all current reads "—" with the reason in
 * its detail, never a partial total. When polling has stopped for good
 * (a refused key, a server without the route) every fact reads "—" too,
 * so an old figure cannot sit in the bar looking live.
 *
 * Pure and DOM-free.
 */

import { formatTokens } from "../format.js";
import type { MetricsState } from "./diagnostics.js";
import { counterRate, gaugePoints, latestSum, ratePoints, type RateReason, type ReadContext } from "./query.js";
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

function trendLabel(label: string, unit: string, range: RangeOption, trend: readonly (number | null)[]): string {
  const span = valueRange(trend);
  if (span === null) return label + " trend over the last " + range.label + ": no samples yet";
  const fmt = (v: number) => (v >= 1000 ? formatTokens(Math.round(v)) : v.toFixed(1));
  return label + " trend over the last " + range.label + ": " + fmt(span.min) + " to " + fmt(span.max) + " " + unit;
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

function rateFact(
  input: StatusInput,
  range: RangeOption,
  spec: { id: string; label: string; family: string; unit: string }
): StatusFact | null {
  const { store } = input;
  if (store.list(spec.family).length === 0) return null;
  const to = input.nowMs;
  const from = to - range.ms;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const reading = counterRate(store, spec.family, {}, from, to, ctx);
  const trend = ratePoints(store, spec.family, {}, from, to, MAX_POINTS).values;
  const available = reading.perSecond !== null;
  return {
    id: spec.id,
    label: spec.label,
    value: available ? formatRate(reading.perSecond!, spec.unit) : "—",
    detail: joinDetail([
      range.label + " average",
      seriesText(reading.series),
      available && reading.coveredMs < range.ms - 1000
        ? "observed " + formatAge(reading.coveredMs) + " of " + range.label
        : null,
      resetsText(reading.resets),
      droppedText(reading.dropped),
      reasonText(reading.reason),
    ]),
    tone: available ? "normal" : "warn",
    trend,
    trendLabel: trendLabel(spec.label, spec.unit, range, trend),
  };
}

function queueFact(input: StatusInput, range: RangeOption): StatusFact | null {
  const { store } = input;
  const liveFamily = "fifi_engine_live_jobs";
  const queuedFamily = "fifi_engine_queued_jobs";
  const hasLive = store.list(liveFamily).length > 0;
  const hasQueued = store.list(queuedFamily).length > 0;
  if (!hasLive && !hasQueued) return null;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const live = latestSum(store, liveFamily, {}, ctx);
  const queued = latestSum(store, queuedFamily, {}, ctx);
  const to = input.nowMs;
  const from = to - range.ms;
  const trendFamily = hasQueued ? queuedFamily : liveFamily;
  const trend = gaugePoints(store, trendFamily, {}, from, to, MAX_POINTS, "sum").values;
  const engines = Math.max(live.series + live.absent, queued.series + queued.absent);
  const absent = live.absent + queued.absent;
  const parts: string[] = [];
  if (hasLive) parts.push((live.value === null ? "—" : String(live.value)) + " live");
  if (hasQueued) parts.push((queued.value === null ? "—" : String(queued.value)) + " queued");
  return {
    id: "queue",
    label: "Queue",
    value: parts.join(" · "),
    detail: joinDetail([
      "all engines",
      engines === 1 ? "1 engine" : engines + " engines",
      absent > 0 ? absent + " series without a current sample" : null,
      droppedText(live.dropped + queued.dropped),
    ]),
    tone: absent > 0 ? "warn" : "normal",
    trend,
    trendLabel: trendLabel(hasQueued ? "Queued jobs" : "Live jobs", "jobs", range, trend),
  };
}

function admissionFact(input: StatusInput, range: RangeOption): StatusFact | null {
  const { store } = input;
  const family = "fifi_sched_admitted_total";
  if (store.list(family).length === 0) return null;
  const to = input.nowMs;
  const from = to - range.ms;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const admitted = counterRate(store, family, {}, from, to, ctx);
  const trend = ratePoints(store, family, {}, from, to, MAX_POINTS).values;
  // A family the server does not publish is left out rather than shown as zero.
  const part = (name: string, label: string): string | null => {
    if (store.list(name).length === 0) return null;
    const reading = counterRate(store, name, {}, from, to, ctx);
    return label + " " + (reading.perSecond === null ? "—" : formatRate(reading.perSecond, "/s"));
  };
  const rejected = counterRate(store, "fifi_sched_rejected_total", {}, from, to, ctx);
  const available = admitted.perSecond !== null;
  return {
    id: "admission",
    label: "Admission",
    value: available ? formatRate(admitted.perSecond!, "/s") : "—",
    detail: joinDetail([
      range.label + " average",
      "all engines",
      part("fifi_sched_rejected_total", "rejected"),
      part("fifi_sched_deferred_total", "deferred"),
      available && admitted.coveredMs < range.ms - 1000
        ? "observed " + formatAge(admitted.coveredMs) + " of " + range.label
        : null,
      resetsText(admitted.resets),
      droppedText(admitted.dropped),
      reasonText(admitted.reason),
    ]),
    tone: (rejected.perSecond ?? 0) > 0 || !available ? "warn" : "normal",
    trend,
    trendLabel: trendLabel("Admissions", "per second", range, trend),
  };
}

function powerFact(input: StatusInput, range: RangeOption): StatusFact | null {
  const { store } = input;
  const family = "fifi_gpu_power_watts";
  if (store.list(family).length === 0) return null;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const power = latestSum(store, family, {}, ctx);
  const to = input.nowMs;
  const from = to - range.ms;
  const trend = gaugePoints(store, family, {}, from, to, MAX_POINTS, "sum").values;
  const expected = power.series + power.absent;
  return {
    id: "power",
    label: "GPU power",
    value: power.value === null ? "—" : Math.round(power.value) + " W",
    detail: joinDetail([
      expected === 1 ? "1 GPU" : expected + " GPUs",
      power.absent > 0 ? power.absent + " series without a current sample" : null,
      droppedText(power.dropped),
    ]),
    tone: power.absent > 0 ? "warn" : "normal",
    trend,
    trendLabel: trendLabel("GPU power", "W", range, trend),
  };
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
    detail: "no current reading · polling stopped",
    tone: "warn",
    trend: [],
    trendLabel: fact.label + " trend: no current samples",
  };
}

/** Builds the model the status bar renders. */
export function buildStatusModel(input: StatusInput): StatusModel {
  const range = rangeOf(input.range);
  const facts = [
    rateFact(input, range, { id: "decode", label: "Decode", family: "fifi_serving_decode_tokens_total", unit: "tok/s" }),
    rateFact(input, range, { id: "prefill", label: "Prefill", family: "fifi_serving_prefill_tokens_total", unit: "tok/s" }),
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
