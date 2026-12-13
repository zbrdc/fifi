import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import type { ActiveRequest, RecentRequest } from "../api.js";
import type { BoardEntry } from "./board.js";
import {
  compareRequests,
  finishedView,
  formatMs,
  formatRate,
  lastSeenView,
  lifecycleOf,
  requestLabel,
  type LifecycleView,
} from "./lifecycle.js";

const row: RecentRequest = {
  request_id: "r1",
  model: "fake",
  engine: "e1",
  session: "web-test",
  started_at_ms: 1_000,
  stream: true,
  status: 200,
  outcome: "ok",
  error_code: null,
  finish_reason: "stop",
  prompt_tokens: 100,
  completion_tokens: 20,
  reused_tokens: 10,
  queue_wait_ms: 3,
  prefill_ms: 40,
  time_to_first_token_ms: 120,
  decode_tokens_per_second: 55.5,
};

const inFlight: ActiveRequest = {
  request_id: "r2",
  model: "fake",
  engine: "e1",
  session: null,
  phase: "prefill",
  prompt_tokens: 50,
  completion_tokens: 0,
  started_at_ms: 1_000,
};

const finished = (recent: RecentRequest | null): BoardEntry => ({
  key: "r1",
  state: recent === null ? "lost" : "finished",
  active: null,
  recent,
  activeIdentity: null,
  startMs: recent?.started_at_ms ?? 1_000,
  firstSeenMs: 0,
  lastSeenMs: 0,
  finishedAtMs: recent === null ? null : 0,
  mayBeKey: null,
});

const running = (active: ActiveRequest | null, lastSeenMs = 0): BoardEntry => ({
  key: "r2",
  state: active === null ? "lost" : "active",
  active,
  recent: null,
  activeIdentity: active === null ? null : "1000|m|e1|",
  startMs: active?.started_at_ms ?? 1_000,
  firstSeenMs: 0,
  lastSeenMs,
  finishedAtMs: null,
  mayBeKey: null,
});

test("a finished request shows the durations the server measured and holes for the rest", () => {
  const view = lifecycleOf(finished(row), 5_000);
  strictEqual(view.state, "finished");
  strictEqual(view.phase, null);
  strictEqual(view.elapsedMs, null);
  deepStrictEqual(
    view.phases.map((phase) => [phase.id, phase.ms, phase.measured]),
    [
      ["queue", 3, true],
      ["prefill", 40, true],
      ["decode", null, false],
      ["completion", null, false],
    ]
  );
  // The decode is a rate the server reports, never a duration this page works out.
  ok(view.phases[2]?.note.includes("55.5 tok/s"));
  ok(view.phases[2]?.note.includes("not how long"));
  strictEqual(view.ttftMs, 120);
  strictEqual(view.decodeRate, 55.5);
  strictEqual(view.outcome, "ok");
  strictEqual(view.model, "fake");
  strictEqual(view.engine, "e1");
  strictEqual(view.session, "web-test");
  strictEqual(view.promptTokens, 100);
  strictEqual(view.reusedTokens, 10);
  strictEqual(view.completionTokens, 20);
  strictEqual(view.startedAtMs, 1_000);
});

test("timings the server did not report stay holes, never zeros", () => {
  const view = lifecycleOf(
    finished({
      ...row,
      queue_wait_ms: null,
      prefill_ms: null,
      time_to_first_token_ms: null,
      decode_tokens_per_second: null,
    }),
    5_000
  );
  for (const phase of view.phases) {
    strictEqual(phase.ms, null);
    strictEqual(phase.measured, false);
    strictEqual(formatMs(phase.ms), "—");
  }
  strictEqual(view.ttftMs, null);
  strictEqual(view.decodeRate, null);
  strictEqual(formatRate(view.decodeRate), "—");
  ok(view.phases[0]?.note.startsWith("not reported"));
  // A row from a build that sends no optional field at all reads the same way.
  const older = lifecycleOf(finished({ ...row, queue_wait_ms: undefined, prefill_ms: undefined }), 5_000);
  strictEqual(older.phases[0]?.ms, null);
  strictEqual(older.phases[1]?.ms, null);
});

test("an in-flight request shows its phase and elapsed time, and no phase durations", () => {
  const view = lifecycleOf(running(inFlight, 4_000), 4_000);
  strictEqual(view.state, "active");
  strictEqual(view.phase, "prefill");
  strictEqual(view.elapsedMs, 3_000);
  // The time elapsed is the time at the check that carried the row: a render minutes later
  // does not add minutes to it.
  strictEqual(lifecycleOf(running(inFlight, 4_000), 304_000).elapsedMs, 3_000);
  for (const phase of view.phases) strictEqual(phase.ms, null);
  strictEqual(view.ttftMs, null);
  strictEqual(view.outcome, null);
  strictEqual(view.promptTokens, 50);
  strictEqual(view.completionTokens, 0);
  strictEqual(requestLabel(view), "fake · prefill");
  // A clock behind the server's start time gives a hole, not a negative time and not a zero.
  const behind = lifecycleOf(running(inFlight, 500), 500);
  strictEqual(behind.elapsedMs, null);
  strictEqual(behind.elapsedNote, "This device's clock is behind the server's start time, so the time elapsed is not known.");
});

test("a request the server no longer shows is a hole, not a guess", () => {
  for (const entry of [finished(null), running(null)]) {
    const view = lifecycleOf(entry, 5_000);
    strictEqual(view.state, "lost");
    strictEqual(view.model, null);
    for (const phase of view.phases) {
      strictEqual(phase.ms, null);
      ok(phase.note.startsWith("the server's last answer did not show"));
    }
  }
});

test("durations are formatted for a reader, and a missing one is an em dash", () => {
  strictEqual(formatMs(null), "—");
  strictEqual(formatMs(0), "0 ms");
  strictEqual(formatMs(3), "3 ms");
  strictEqual(formatMs(999.4), "999 ms");
  strictEqual(formatMs(1_500), "1.50 s");
  strictEqual(formatRate(55.5), "55.5 tok/s");
  strictEqual(formatRate(null), "—");
});

test("a comparison shows a difference only where both sides are reported", () => {
  const a = lifecycleOf(finished(row), 5_000);
  const b = lifecycleOf(
    finished({ ...row, request_id: "r3", queue_wait_ms: 5, prefill_ms: null, decode_tokens_per_second: 50 }),
    5_000
  );
  const rows = compareRequests(a, b);
  const byLabel = new Map(rows.map((entry) => [entry.label, entry]));
  strictEqual(byLabel.get("Queue wait")?.delta, "+2 ms");
  strictEqual(byLabel.get("Prefill")?.b, "—");
  strictEqual(byLabel.get("Prefill")?.delta, null);
  strictEqual(byLabel.get("First token")?.delta, "0 ms");
  strictEqual(byLabel.get("Decode rate")?.delta, "-5.5 tok/s");
  strictEqual(byLabel.get("Output tokens")?.delta, "0");
  strictEqual(byLabel.get("Model")?.delta, null);
  strictEqual(byLabel.get("Result")?.a, "ok");
  // An in-flight request has nothing to compare in the timing rows.
  const live = lifecycleOf(running(inFlight), 5_000);
  const mixed = compareRequests(a, live);
  strictEqual(mixed.find((entry) => entry.label === "Queue wait")?.delta, null);
  strictEqual(mixed.find((entry) => entry.label === "Result")?.b, "in flight · prefill");
});

test("a request is named by what it is and how it ended", () => {
  const ok = lifecycleOf(finished(row), 5_000);
  strictEqual(requestLabel(ok), "fake · done");
  const failed = lifecycleOf(finished({ ...row, outcome: "error", error_code: "engine_error" }), 5_000);
  strictEqual(requestLabel(failed), "fake · error");
  const stopped = lifecycleOf(finished({ ...row, outcome: "cancelled" }), 5_000);
  strictEqual(requestLabel(stopped), "fake · cancelled");
  const lost: LifecycleView = lifecycleOf(finished(null), 5_000);
  strictEqual(requestLabel(lost), "request · no longer visible to this page");
});

test("a finished row's view is the same whether it comes from the board or on its own", () => {
  const entry = { state: "finished", recent: row, active: null } as unknown as BoardEntry;
  deepStrictEqual(finishedView(row), lifecycleOf(entry, 5_000));
});

test("a row this page saw in flight and does not follow shows what it last saw, and nothing more", () => {
  const view = lastSeenView(inFlight);
  strictEqual(view.state, "lost");
  strictEqual(view.phase, inFlight.phase);
  strictEqual(view.model, inFlight.model);
  strictEqual(view.engine, inFlight.engine);
  strictEqual(view.startedAtMs, inFlight.started_at_ms);
  strictEqual(view.promptTokens, inFlight.prompt_tokens);
  strictEqual(view.completionTokens, inFlight.completion_tokens);
  // How it went on is not known: no duration, no outcome, no elapsed time.
  for (const phase of view.phases) {
    strictEqual(phase.ms, null);
    strictEqual(phase.measured, false);
  }
  strictEqual(view.elapsedMs, null);
  strictEqual(view.outcome, null);
  strictEqual(view.status, null);
  strictEqual(view.ttftMs, null);
  strictEqual(view.decodeRate, null);
});
