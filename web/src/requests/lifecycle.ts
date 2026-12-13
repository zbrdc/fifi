/**
 * What is known about one request's life, as the server reports it.
 *
 * The server measures four things per finished request: the queue wait
 * (submit to engine start), the prefill (engine start to first batch),
 * the time to first token (admission to first batch, which spans the
 * two before it and is therefore shown as a figure, not as a third
 * segment), and the decode rate (tokens after the first batch over the
 * time from the first batch to the last). It does not report how long
 * the decode took, how long the prompt took to process, or how long the
 * completion took. Those are holes here, and stay holes: no duration is
 * derived from a rate or from a token count.
 *
 * DOM-free.
 */

import type { ActiveRequest, RecentRequest } from "../api.js";
import type { BoardEntry } from "./board.js";

export type PhaseId = "queue" | "prefill" | "decode" | "completion";

export interface PhaseView {
  id: PhaseId;
  label: string;
  /** Milliseconds the server reports for the phase; null when it reports none. */
  ms: number | null;
  /** What the figure is: the server's own measurement, or nothing. */
  measured: boolean;
  /** Where the figure comes from, or why there is none. */
  note: string;
}

export interface LifecycleView {
  state: "active" | "finished" | "lost";
  /** The server's phase for an in-flight request; null otherwise. */
  phase: ActiveRequest["phase"] | null;
  phases: PhaseView[];
  /** Admission to first batch, as the server reports it. */
  ttftMs: number | null;
  /** Tokens per second over the batches after the first, as the server reports it. */
  decodeRate: number | null;
  /** How long the request has been in flight, from the server's start time and this device's clock. */
  elapsedMs: number | null;
  /** Why the time elapsed is not known, when it is not. */
  elapsedNote: string | null;
  outcome: RecentRequest["outcome"] | null;
  errorCode: string | null;
  status: number | null;
  finishReason: string | null;
  model: string | null;
  engine: string | null;
  session: string | null;
  startedAtMs: number | null;
  stream: boolean | null;
  promptTokens: number | null;
  reusedTokens: number | null;
  completionTokens: number | null;
}

const EMPTY: Omit<LifecycleView, "state" | "phases"> = {
  phase: null,
  ttftMs: null,
  decodeRate: null,
  elapsedMs: null,
  elapsedNote: null,
  outcome: null,
  errorCode: null,
  status: null,
  finishReason: null,
  model: null,
  engine: null,
  session: null,
  startedAtMs: null,
  stream: null,
  promptTokens: null,
  reusedTokens: null,
  completionTokens: null,
};

function finite(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function holes(reason: string): PhaseView[] {
  return [
    { id: "queue", label: "Queue wait", ms: null, measured: false, note: reason },
    { id: "prefill", label: "Prefill", ms: null, measured: false, note: reason },
    { id: "decode", label: "Decode", ms: null, measured: false, note: reason },
    { id: "completion", label: "Completion", ms: null, measured: false, note: reason },
  ];
}

function finishedPhases(row: RecentRequest): PhaseView[] {
  const queue = finite(row.queue_wait_ms);
  const prefill = finite(row.prefill_ms);
  const rate = finite(row.decode_tokens_per_second);
  return [
    {
      id: "queue",
      label: "Queue wait",
      ms: queue,
      measured: queue !== null,
      note: queue !== null ? "submit to engine start" : "not reported: the server recorded no engine start",
    },
    {
      id: "prefill",
      label: "Prefill",
      ms: prefill,
      measured: prefill !== null,
      note: prefill !== null ? "engine start to first batch" : "not reported: the server recorded no first batch",
    },
    {
      id: "decode",
      label: "Decode",
      ms: null,
      measured: false,
      note:
        rate !== null
          ? `the server reports ${rate.toFixed(1)} tok/s for the tokens after the first batch, not how long the decode took; the request produced ${row.completion_tokens} output tokens in all`
          : "not reported: the server recorded no decode batches with a measurable span",
    },
    {
      id: "completion",
      label: "Completion",
      ms: null,
      measured: false,
      note: "not measured: from the last batch to the finished response",
    },
  ];
}

/** The lifecycle of one retained request, as this page can know it at `nowMs`. */
/** What is known about a finished request, as the server's finished row reports it. */
export function finishedView(row: RecentRequest): LifecycleView {
  return {
    ...EMPTY,
    state: "finished",
    phases: finishedPhases(row),
    ttftMs: finite(row.time_to_first_token_ms),
    decodeRate: finite(row.decode_tokens_per_second),
    outcome: row.outcome,
    errorCode: row.error_code,
    status: row.status,
    finishReason: row.finish_reason ?? null,
    model: row.model,
    engine: row.engine ?? null,
    session: row.session ?? null,
    startedAtMs: finite(row.started_at_ms),
    stream: row.stream,
    promptTokens: row.prompt_tokens,
    reusedTokens: row.reused_tokens,
    completionTokens: row.completion_tokens,
  };
}

/** What is known about a request that was in flight when this page last saw it and that this
 *  page does not follow: the facts of the row it last saw, and a hole for everything else.
 *  The request may still be running, or may have ended since: nothing here says which. */
export function lastSeenView(row: ActiveRequest): LifecycleView {
  return {
    ...EMPTY,
    state: "lost",
    phase: row.phase,
    phases: holes("this page saw the request in flight and does not follow it, so no phase duration is known"),
    model: row.model,
    engine: row.engine ?? null,
    session: row.session ?? null,
    startedAtMs: finite(row.started_at_ms),
    promptTokens: row.prompt_tokens,
    completionTokens: row.completion_tokens,
  };
}

/** The lifecycle of one retained request, as this page can know it at `nowMs`. */
export function lifecycleOf(entry: BoardEntry, nowMs: number): LifecycleView {
  const row = entry.recent;
  if (entry.state === "finished" && row !== null) return finishedView(row);
  const active = entry.active;
  if (entry.state === "active" && active !== null) {
    const started = finite(active.started_at_ms);
    // The time elapsed is the time at the check that carried this row, not the time of this
    // render: the row says nothing about what the request did after the server sent it.
    const elapsed = started === null ? null : entry.lastSeenMs - started;
    // The two clocks are not the same clock. When this device's is behind the server's start
    // time, the difference says nothing about the time elapsed: it is a hole, not a zero.
    const elapsedKnown = elapsed !== null && elapsed >= 0;
    return {
      ...EMPTY,
      state: "active",
      phase: active.phase,
      phases: holes("in flight: the server publishes the current phase, not when each phase began"),
      elapsedMs: elapsedKnown ? elapsed : null,
      elapsedNote: elapsedKnown
        ? null
        : started === null
          ? "The server gave no start time, so the time elapsed is not known."
          : "This device's clock is behind the server's start time, so the time elapsed is not known.",
      model: active.model,
      engine: active.engine ?? null,
      session: active.session ?? null,
      startedAtMs: finite(active.started_at_ms),
      promptTokens: active.prompt_tokens,
      completionTokens: active.completion_tokens,
    };
  }
  return {
    ...EMPTY,
    state: "lost",
    phases: holes("the server's last answer did not show this request, and this page kept no finished row for it"),
  };
}

/** A duration for a reader: "—" when there is none, never a zero that was not measured. */
export function formatMs(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms)) return "—";
  if (Math.abs(ms) < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export function formatRate(rate: number | null): string {
  return rate === null || !Number.isFinite(rate) ? "—" : `${rate.toFixed(1)} tok/s`;
}

/** One line naming the request, for a picker. */
export function requestLabel(view: LifecycleView): string {
  const what = view.model ?? "request";
  if (view.state === "active") return `${what} · ${view.phase ?? "in flight"}`;
  if (view.state === "lost") return `${what} · no longer visible to this page`;
  const result = view.outcome === null ? "finished" : view.outcome === "ok" ? "done" : view.outcome;
  return `${what} · ${result}`;
}

export interface CompareRow {
  label: string;
  a: string;
  b: string;
  /** The difference (the second minus the first), or null when either side is not reported. */
  delta: string | null;
}

function signed(value: number, format: (n: number) => string): string {
  return (value > 0 ? "+" : "") + format(value);
}

function compareRow(
  label: string,
  a: number | null,
  b: number | null,
  format: (n: number) => string
): CompareRow {
  const both = a !== null && b !== null;
  return {
    label,
    a: a === null ? "—" : format(a),
    b: b === null ? "—" : format(b),
    delta: both ? signed(b - a, format) : null,
  };
}

/** The two requests side by side. A difference is shown only where both sides are reported. */
export function compareRequests(a: LifecycleView, b: LifecycleView): CompareRow[] {
  const text = (value: string | null): string => value ?? "—";
  const count = (n: number): string => Math.round(n).toLocaleString();
  const result = (view: LifecycleView): string =>
    view.state === "active"
      ? `in flight · ${view.phase ?? "—"}`
      : view.state === "lost"
        ? "not visible"
        : view.outcome === null
          ? "—"
          : view.outcome + (view.errorCode !== null ? ` · ${view.errorCode}` : "");
  return [
    { label: "Model", a: text(a.model), b: text(b.model), delta: null },
    { label: "Engine", a: text(a.engine), b: text(b.engine), delta: null },
    { label: "Result", a: result(a), b: result(b), delta: null },
    compareRow("Prompt tokens", a.promptTokens, b.promptTokens, count),
    compareRow("Reused tokens", a.reusedTokens, b.reusedTokens, count),
    compareRow("Output tokens", a.completionTokens, b.completionTokens, count),
    compareRow("Queue wait", a.phases[0]?.ms ?? null, b.phases[0]?.ms ?? null, formatMs),
    compareRow("Prefill", a.phases[1]?.ms ?? null, b.phases[1]?.ms ?? null, formatMs),
    compareRow("First token", a.ttftMs, b.ttftMs, formatMs),
    compareRow("Decode rate", a.decodeRate, b.decodeRate, formatRate),
  ];
}
