import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import {
  applyProbe,
  engineErrorLines,
  engineStageLine,
  liveSpeeds,
  mlxExecutionLine,
  pollPlan,
  prefixHitRate,
  refreshRecentRows,
  requestTotals,
  schedulerLines,
  settingsLines,
  sparkArea,
  sparkPath,
  systemEngineFor,
} from "./panel.js";
import type { Engine, RecentRequest, SystemInfo } from "./api.js";

function row(tokens: number): RecentRequest {
  return {
    model: "m",
    stream: false,
    status: 200,
    outcome: "ok",
    error_code: null,
    prompt_tokens: 10,
    completion_tokens: tokens,
    reused_tokens: 0,
    time_to_first_token_ms: 100,
    decode_tokens_per_second: tokens,
  };
}

const answers: (signal: AbortSignal) => Promise<{ requests: RecentRequest[] }> = (
  signal: AbortSignal
) => {
  ok(signal.aborted === false, "the fetch sees a live signal first");
  return Promise.resolve({ requests: [row(2)] });
};

const rejects = () => Promise.reject(new TypeError("offline"));

const frozenClock = () => 12345;

test("an engine that fails or is not ready does not freeze the panel: the ring row is still fetched", async () => {
  const next = await refreshRecentRows(4000, { fetch: answers, now: frozenClock });
  strictEqual(next.recentError, null, "the recent route is engine-independent");
  ok(
    next.recent !== null && next.recent.length === 1 && next.recent[0]!.decode_tokens_per_second === 2,
    "the freshest ring row landed"
  );
  strictEqual(next.checkedAt, 12345, "the check is stamped from the injected clock");
});

test("an offline server turns the card unavailable, not stale-but-alive", async () => {
  const next = await refreshRecentRows(4000, { fetch: rejects, now: frozenClock });
  strictEqual(next.recent, null, "no last-good rows are re-shown as current");
  strictEqual(next.recentError, "network");
});

test("recovery: when the route answers again the rows return", async () => {
  const offline = await refreshRecentRows(4000, { fetch: rejects, now: frozenClock });
  strictEqual(offline.recent, null);
  const back = await refreshRecentRows(4000, { fetch: answers, now: frozenClock });
  strictEqual(back.recentError, null);
  ok(back.recent !== null && back.recent[0]!.decode_tokens_per_second === 2);
});

test("active rows: empty on older builds, carried when present, null when unreachable", async () => {
  const older = await refreshRecentRows(4000, { fetch: answers, now: frozenClock });
  deepStrictEqual(older.active, [], "a build without the field reports none, not null");
  const carries = await refreshRecentRows(4000, {
    fetch: (signal: AbortSignal) => {
      ok(signal.aborted === false, "the fetch sees a live signal first");
      return Promise.resolve({
        requests: [row(2)],
        active: [
          {
            request_id: "chatcmpl-1",
            model: "m",
            engine: "e1",
            phase: "decode" as const,
            prompt_tokens: 10,
            completion_tokens: 3,
            started_at_ms: 12345,
          },
        ],
      });
    },
    now: frozenClock,
  });
  ok(carries.active?.[0]?.phase === "decode", "the in-flight row rides along");
  const offline = await refreshRecentRows(4000, { fetch: rejects, now: frozenClock });
  strictEqual(offline.active, null, "unreachable is null, like recent");
});

test("a hung route is cut by the abort and reported as unreachable", async () => {
  // No real timer: the test aborts the injected signal itself, which is
  // the only thing that can end the hung fetch.
  const ctrl = new AbortController();
  const hung = (signal: AbortSignal) =>
    new Promise<{ requests: RecentRequest[] }>((_resolve, reject) => {
      signal.addEventListener("abort", () =>
        reject(new DOMException("The operation was aborted.", "AbortError"))
      );
    });
  const pending = refreshRecentRows(50, {
    fetch: hung,
    now: frozenClock,
    timeout: () => ctrl.signal,
  });
  ctrl.abort();
  const next = await pending;
  strictEqual(next.recent, null);
  strictEqual(next.recentError, "network");
});

test("live per-request speeds come from consecutive active snapshots", () => {
  const previous = {
    "c1": { tokens: 100, at: 10_000 },
    "c2": { tokens: 50, at: 10_000 },
  };
  const rows = [
    { request_id: "c1", model: "m", phase: "decode" as const, prompt_tokens: 10, completion_tokens: 160, started_at_ms: 0 },
    { request_id: "c2", model: "m", phase: "decode" as const, prompt_tokens: 10, completion_tokens: 50, started_at_ms: 0 },
    { request_id: "c3", model: "m", phase: "queued" as const, prompt_tokens: 10, completion_tokens: 0, started_at_ms: 20_000 },
  ];
  const live = liveSpeeds(previous, rows, 15_000);
  strictEqual(live.speeds["c1"], 12, "100 tokens over 5 s");
  strictEqual(live.speeds["c2"], 0, "no new tokens: a measured zero, not unknown");
  strictEqual(live.speeds["c3"], undefined, "first sighting: speed arrives next poll");
  strictEqual(live.totalPerSecond, 12);
  deepStrictEqual(live.next["c1"], { tokens: 160, at: 15_000 });
  deepStrictEqual(liveSpeeds({}, rows, 15_000).speeds, {});
});

test("a failed probe fully replaces the panel: no last-good ok survives a fresh timestamp", () => {
  const wasHealthy = applyProbe({
    healthOk: true,
    readyOk: true,
    notReadyCode: null,
    models: null,
    modelsError: null,
    system: null,
    systemError: null,
    recent: [row(1)],
    recentError: null,
    active: [],
    rowsCheckedAt: 1_000,
  });
  ok(wasHealthy.healthOk && wasHealthy.readyOk && wasHealthy.recent !== null);
  const now = applyProbe({
    healthOk: false,
    readyOk: false,
    notReadyCode: null,
    models: null,
    modelsError: null,
    system: null,
    systemError: null,
    recent: null,
    recentError: null,
    active: null,
    rowsCheckedAt: 0,
  });
  strictEqual(now.rowsCheckedAt, 0, "no rows were fetched, so there is no time for them");
  strictEqual(now.healthOk, false, "health is down, not the last good value");
  strictEqual(now.readyOk, false, "readiness is down, not the last good value");
  strictEqual(now.recent, null, "the ring card goes unavailable");
  strictEqual(now.recentError, null);
  ok(now.checkedAt >= wasHealthy.checkedAt, "the timestamp still advances");
  // The full-replacement invariant in one sweep of every display field: nothing that
  // reads as "ok" outlives the probe that found otherwise.
  const okish = [now.healthOk, now.readyOk, now.models, now.recent].every(
    (field) => field === false || field === null
  );
  ok(okish, "no field keeps a stale ok alongside a fresh time");
});

test("the poll refreshes the monitor whenever the view is visible — including offline (the round-1 regression)", () => {
  // An earlier version gated the refresh on the last known server state
  // (serverReady), so the visible-offline row below refreshed nothing and
  // the panel froze on its last good values. Pin every row.
  const table: Array<{
    monitorVisible: boolean;
    lastKnownServerReady: boolean;
    refreshMonitor: boolean;
  }> = [
    { monitorVisible: true, lastKnownServerReady: true, refreshMonitor: true },
    { monitorVisible: true, lastKnownServerReady: false, refreshMonitor: true },
    { monitorVisible: false, lastKnownServerReady: true, refreshMonitor: false },
    { monitorVisible: false, lastKnownServerReady: false, refreshMonitor: false },
  ];
  for (const row of table) {
    strictEqual(
      pollPlan(row).refreshMonitor,
      row.refreshMonitor,
      `visible=${row.monitorVisible} ready=${row.lastKnownServerReady}`
    );
  }
});

function failedEngine(): Engine {
  return {
    id: "e1",
    model: "m",
    state: "error",
    error: {
      code: "checkpoint_failure",
      stage: "load",
      message: "engine load failed: fixture load failure",
      retry: "after_correction",
      suggestion: "verify the model files",
    },
  };
}

test("engine error lines carry the backend structure verbatim", () => {
  const lines = engineErrorLines(failedEngine());
  strictEqual(lines.length, 3);
  const joined = lines.join("\n");
  ok(joined.includes("checkpoint_failure"), joined);
  ok(joined.includes("stage load"), joined);
  ok(joined.includes("fixture load failure"), joined);
  ok(joined.includes("fix the cause"), joined);
  ok(lines.includes("verify the model files"));
});

test("healthy engines and unknown retry render honestly", () => {
  strictEqual(engineErrorLines({ id: "e", model: "m", state: "ready" }).length, 0);
  const backend: Engine = {
    id: "e",
    model: "m",
    state: "native-failed",
    error: { code: "backend_error", stage: "cuda initialize", message: "x", retry: "unknown" },
  };
  const lines = engineErrorLines(backend);
  strictEqual(lines.length, 2);
  ok(lines.some((line) => line.includes("not known to help")));
});

test("loading engines show the loader's own stage, others show none", () => {
  strictEqual(
    engineStageLine({ id: "e", model: "m", state: "loading", load_stage: "loading weights" }),
    "loading: loading weights"
  );
  // A loading engine before its first stage note has no line — the
  // state chip already says loading; no invented stage.
  strictEqual(engineStageLine({ id: "e", model: "m", state: "loading" }), null);
  // A stage left over on a non-loading engine must never render.
  strictEqual(
    engineStageLine({ id: "e", model: "m", state: "ready", load_stage: "ready" }),
    null
  );
});

test("settings lines carry the resolver's facts verbatim", () => {
  const system: SystemInfo = {
    version: "0.1.0",
    backends_compiled: ["cuda"],
    host: {
      cpu_threads: 24,
      mem_total_bytes: 1,
      mem_available_bytes: { unavailable: "why" },
    },
    engines: [
      {
        id: "q36",
        model: "m",
        state: "ready",
        context_limit: 32768,
        settings: [
          { key: "kv_dtype", value: "q8", origin: "config_file" },
          { key: "context_limit", value: "32768", origin: "default" },
        ],
      },
    ],
  };
  strictEqual(systemEngineFor(null, "q36"), null);
  strictEqual(systemEngineFor(system, "other"), null);
  const engine = systemEngineFor(system, "q36");
  if (engine === null) throw new Error("q36 must be in the system view");
  deepStrictEqual(settingsLines(engine), [
    "kv_dtype: q8 (config_file)",
    "context_limit: 32768 (default)",
  ]);
  // Engines of families that compose no rows show an empty list, not
  // an invented one.
  const shallow: SystemInfo = {
    ...system,
    engines: [{ id: "f", model: "m", state: "ready", context_limit: 1, settings: [] }],
  };
  const flint = systemEngineFor(shallow, "f");
  if (flint === null) throw new Error("f must be in the system view");
  deepStrictEqual(settingsLines(flint), []);
});

test("request totals count outcomes and reuse share", () => {
  const totals = requestTotals([
    { ...row(4), prompt_tokens: 100, completion_tokens: 4, reused_tokens: 25 },
    { ...row(2), outcome: "error", prompt_tokens: 10, completion_tokens: 0, reused_tokens: 0 },
    { ...row(0), outcome: "cancelled", prompt_tokens: 10, completion_tokens: 0, reused_tokens: 0 },
  ]);
  strictEqual(totals.total, 3);
  strictEqual(totals.ok, 1);
  strictEqual(totals.errors, 1);
  strictEqual(totals.cancelled, 1);
  strictEqual(totals.reuseShare, 25 / 120);
  strictEqual(requestTotals([]).reuseShare, null);
});

test("prefix hit rate needs at least one lookup", () => {
  strictEqual(prefixHitRate({ prefix_hits: 3, prefix_misses: 1 }), 0.75);
  strictEqual(prefixHitRate({ prefix_hits: 0, prefix_misses: 0 }), null);
});

test("spark paths need two points and stay in the viewBox", () => {
  strictEqual(sparkPath([]), "");
  strictEqual(sparkPath([5]), "");
  strictEqual(sparkPath([0, 10]), "M0.00,30.00L100.00,4.00");
  ok(sparkArea([0, 10]).endsWith("L100,32L0,32Z"));
  strictEqual(sparkPath([null, 5]), "M0.00,30.00L100.00,4.00", "nulls count as zero");
});

test("mlxExecutionLine and schedulerLines format unified engine facts without conflating live vs cumulative", () => {
  const base = {
    id: "e1",
    model: "m",
    state: "ready" as const,
    context_limit: 32768,
    settings: [],
  };
  strictEqual(mlxExecutionLine(base), null);
  strictEqual(
    mlxExecutionLine({
      ...base,
      execution: { backend: "mlx", configured_prefill_rows: 512, prefill_rows: 256, worker_piece_rows: 128 },
    }),
    "MLX · prefill rows 256/512 · piece 128"
  );
  deepStrictEqual(schedulerLines(base), []);
  deepStrictEqual(
    schedulerLines({
      ...base,
      scheduler: {
        live: 2,
        queued: 1,
        max_window: 4,
        windows: 100,
        sessions_reused: 12,
        admitted: 20,
        deferred: 3,
        rejected: 0,
        preempted_recompute: 1,
        preempted_swap: 0,
      },
    }),
    [
      "Scheduler now: 2 live · 1 queued · max window 4",
      "Since start: 20 admitted · 100 windows · 12 pooled sessions reused",
      "Capacity events (since start): 3 deferred · 1 preempted (recompute)",
    ]
  );
});

test("a row keeps the time of the fetch that carried it, not the time the probe ended", () => {
  const data = applyProbe({
    healthOk: true,
    readyOk: true,
    notReadyCode: null,
    models: null,
    modelsError: null,
    system: null,
    systemError: null,
    recent: [row(1)],
    recentError: null,
    active: [],
    rowsCheckedAt: 1_000,
  });
  strictEqual(data.rowsCheckedAt, 1_000, "the row's time is the one the sweep gave it");
  ok(data.checkedAt >= 1_000, "the probe's own time is separate and not earlier");
});
