/**
 * The status bar's view model: which facts to show, their current
 * values, and their trends over the selected range. Every figure comes
 * from the store through the query layer; this module only chooses
 * families, formats numbers, and words the state. A family the server
 * does not publish omits its fact, so the bar never shows a zero for
 * something that was not measured.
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
      return "a series has no reading yet";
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

function rateFact(
  input: StatusInput,
  range: RangeOption,
  spec: { id: string; label: string; family: string; unit: string }
): StatusFact | null {
  const { store } = input;
  if (store.list(spec.family).length === 0) return null;
  const to = input.nowMs;
  const from = to - range.ms;
  const reading = counterRate(store, spec.family, {}, from, to);
  const trend = ratePoints(store, spec.family, {}, from, to, MAX_POINTS).values;
  const scope = reading.series === 1 ? "1 series" : reading.series + " series";
  return {
    id: spec.id,
    label: spec.label,
    value: reading.perSecond === null ? "—" : formatRate(reading.perSecond, spec.unit),
    detail: joinDetail([
      range.label + " average",
      scope,
      reading.resets > 0 ? reading.resets + " counter reset" + (reading.resets === 1 ? "" : "s") + " in window" : null,
      reasonText(reading.reason),
    ]),
    tone: reading.perSecond === null ? "warn" : "normal",
    trend,
    trendLabel: trendLabel(spec.label, spec.unit, range, trend),
  };
}

function queueFact(input: StatusInput, range: RangeOption): StatusFact | null {
  const { store } = input;
  const liveFamily = "fifi_engine_live_jobs";
  const queuedFamily = "fifi_engine_queued_jobs";
  const retained = store.list(liveFamily).length + store.list(queuedFamily).length;
  if (retained === 0) return null;
  const ctx: ReadContext = { nowMs: input.nowMs, staleAfterMs: input.staleAfterMs };
  const live = latestSum(store, liveFamily, {}, ctx);
  const queued = latestSum(store, queuedFamily, {}, ctx);
  const to = input.nowMs;
  const from = to - range.ms;
  const trendFamily = store.list(queuedFamily).length > 0 ? queuedFamily : liveFamily;
  const trend = gaugePoints(store, trendFamily, {}, from, to, MAX_POINTS, "sum").values;
  const engines = Math.max(live.series, queued.series);
  const absent = live.absent + queued.absent;
  return {
    id: "queue",
    label: "Queue",
    value: (live.value === null ? "—" : String(live.value)) + " live · " + (queued.value === null ? "—" : String(queued.value)) + " queued",
    detail: joinDetail([
      "all engines",
      engines === 1 ? "1 engine" : engines + " engines",
      absent > 0 ? absent + " series without a current sample" : null,
    ]),
    tone: "normal",
    trend,
    trendLabel: trendLabel("Queued jobs", "jobs", range, trend),
  };
}

function admissionFact(input: StatusInput, range: RangeOption): StatusFact | null {
  const { store } = input;
  const family = "fifi_sched_admitted_total";
  if (store.list(family).length === 0) return null;
  const to = input.nowMs;
  const from = to - range.ms;
  const admitted = counterRate(store, family, {}, from, to);
  const rejected = counterRate(store, "fifi_sched_rejected_total", {}, from, to);
  const deferred = counterRate(store, "fifi_sched_deferred_total", {}, from, to);
  const trend = ratePoints(store, family, {}, from, to, MAX_POINTS).values;
  const part = (reading: typeof admitted) =>
    reading.perSecond === null ? "—" : formatRate(reading.perSecond, "/s");
  const rejectedRate = rejected.perSecond ?? 0;
  return {
    id: "admission",
    label: "Admission",
    value: admitted.perSecond === null ? "—" : formatRate(admitted.perSecond, "/s"),
    detail: joinDetail([
      range.label + " average",
      "all engines",
      "rejected " + part(rejected),
      "deferred " + part(deferred),
      admitted.resets > 0 ? admitted.resets + " counter reset" + (admitted.resets === 1 ? "" : "s") + " in window" : null,
      reasonText(admitted.reason),
    ]),
    tone: rejectedRate > 0 || admitted.perSecond === null ? "warn" : "normal",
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
  return {
    id: "power",
    label: "GPU power",
    value: power.value === null ? "—" : Math.round(power.value) + " W",
    detail: joinDetail([
      power.series === 1 ? "1 GPU" : power.series + " GPUs",
      power.absent > 0 ? power.absent + " series without a current sample" : null,
    ]),
    tone: "normal",
    trend,
    trendLabel: trendLabel("GPU power", "W", range, trend),
  };
}

function stateText(input: StatusInput): string {
  const age = input.lastSuccessAt === null ? null : input.nowMs - input.lastSuccessAt;
  const detail = input.stateDetail === null || input.stateDetail === "" ? "" : " (" + input.stateDetail + ")";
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
      return "Metrics need the API key";
    case "unsupported":
      return "This server does not publish /metrics";
  }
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
  return {
    state: input.state,
    stateText: stateText(input),
    facts,
    range: range.id,
    rangeLabel: range.label,
  };
}
