/**
 * In-repo browser tests for the web GUI, with zero added dependencies:
 * Node's built-in WebSocket drives the system Chromium over CDP, and
 * the API is stubbed at the Fetch layer, so no engine build is needed.
 * Run with `npm run test:browser` (builds first). Requires `chromium`
 * on PATH; exits 2 with a clear message when it is absent.
 */
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import net from "node:net";
import { join } from "node:path";
import { stopChild } from "./cleanup.mjs";

const PORT = 4319;
const BASE = `http://127.0.0.1:${PORT}`;
const failures = [];
const requests = new Set();
// Every request the page and its other targets make, as the browser reports it, with the code
// that started it and the kind of target it came from: the run audits them at the end to prove
// that nothing leaves the page's own origin.
const egress = [];
const targetTypes = new Map();
const targetIds = new Map();
const monitored = new Set();
const monitorErrors = [];
// Every target the browser attached during the run, by id, with whether its watch was completed.
const seenTargets = new Map();
// The targets whose watch is still being set up.
const attaching = new Set();
const OWN_ORIGIN = new URL(BASE).origin;
// The origin a request went to when it is not the page's own; null when it is the page's own
// or the page's own data (data:, blob:, about:).
const foreignOrigin = (url) => {
  if (url.startsWith("data:") || url.startsWith("blob:") || url.startsWith("about:")) return null;
  try {
    const origin = new URL(url).origin;
    return origin === OWN_ORIGIN ? null : origin;
  } catch {
    return url.split(":")[0] + ":";
  }
};
// The code that started a request, as far as the browser names it: the named functions on
// the initiator's stack, innermost first, or the kind of initiator when there is no stack.
// The list is long enough to reach the caller past this run's own fetch wrappers.
const triedBy = (entry) => {
  const frames = (entry.initiator?.stack?.callFrames ?? []).filter((frame) => frame.functionName !== "");
  if (frames.length === 0) return entry.initiator?.type ?? "unknown";
  return frames
    .slice(0, 8)
    .map((frame) => `${frame.functionName} (${frame.url === "" ? "evaluated script" : frame.url}:${frame.lineNumber + 1})`)
    .join(" <- ");
};
const describeEntry = (entry) => ({ origin: foreignOrigin(entry.url), by: triedBy(entry), target: entry.target });
const check = (name, ok, detail = "") => {
  console.log((ok ? "PASS " : "FAIL ") + name + (detail ? " :: " + detail : ""));
  if (!ok) failures.push(name);
};
// A check whose precondition this run could not establish is not a pass and not a product
// failure either: it is unsettled, and a run with an unsettled check does not pass.
const unsettled = [];
const unsettle = (name, detail = "") => {
  console.log("UNSETTLED " + name + (detail ? " :: " + detail : ""));
  unsettled.push(name);
};
// Waits for a condition without failing the run when it does not come: the caller decides
// whether that leaves a check unsettled.
const settles = async (fn, timeout) => {
  const deadline = Date.now() + timeout;
  for (;;) {
    if (await fn()) return true;
    if (Date.now() > deadline) return false;
    await sleep(100);
  }
};
// Monitor says on its refresh button whether a refresh is running. After Monitor is paused, a
// refresh that was already running runs to its end: this waits until the button says that none
// is running, and has said so for a moment, so that nothing Monitor asks for later can be
// taken for one of the board's sweeps.
const settleMonitor = async () => {
  const deadline = Date.now() + 30000;
  let quietSince = 0;
  while (Date.now() < deadline) {
    const idle = await evaluate("document.querySelector('.monitor-refresh')?.getAttribute('data-refreshing') === 'false'");
    if (idle) {
      if (quietSince === 0) quietSince = Date.now();
      if (Date.now() - quietSince >= 300) return true;
    } else {
      quietSince = 0;
    }
    await sleep(100);
  }
  return false;
};

if (spawnSync("chromium", ["--version"], { stdio: "ignore" }).status !== 0) {
  console.error("test:browser needs `chromium` on PATH (no browser dependency is added by design).");
  process.exit(2);
}

const now = Date.now();
const ENGINE_E1 = { id: "e1", model: "fake", family: "qwen3_6_35b_a3b", state: "ready", queued: 1, context_limit: 4096,
        settings: [{ key: "kv_dtype", value: "q8", origin: "config_file" }],
        sampling_defaults: { temperature: 0.6, top_p: 0.95, top_k: 20 },
        capabilities: { prefix_reuse: true, route_trace: false, context_limit_override: true, kv_dtypes: ["f32", "bf16", "q8"] },
        scheduler: { live: 1, queued: 1, max_window: 4, windows: 42, sessions_reused: 6, admitted: 9, deferred: 0, rejected: 0, preempted_recompute: 0, preempted_swap: 0 },
        expert_placement: { mode: "disk_streamed", vram_bytes: 1024, ram_bytes: 0,
          disk_bytes: 8 * 1024 ** 3, slots_per_layer: 8 } };
const ENGINE_E2 = { ...ENGINE_E1, id: "e2", model: "fake2", queued: 0, scheduler: { ...ENGINE_E1.scheduler, live: 0, queued: 0 } };
// An engine whose id holds a quote: whatever the server accepts as an id must not break the page.
const QUOTED_ENGINE = { ...ENGINE_E1, id: 'e"3', model: "fake-quoted" };
const systemEngines = () => [...(secondEngine ? [ENGINE_E1, ENGINE_E2] : [ENGINE_E1]), ...(quotedEngine ? [QUOTED_ENGINE] : [])];
// The second the chat reply's head was created, as the server reports it.
const createdSecond = Math.floor(now / 1000) * 1000;
let liveStartedAt = now;
const ACTIVE = {
  request_id: "r-live", model: "fake", engine: "e1", session: "web-live", phase: "decode",
  prompt_tokens: 50, completion_tokens: 7, started_at_ms: now,
};
const ROW = {
  // Started before the reply's second, so that the ring holds a request older than the reply.
  model: "fake", engine: "e1", session: "web-test", started_at_ms: createdSecond - 7000, stream: true,
  status: 200, outcome: "ok", error_code: null, finish_reason: "stop",
  prompt_tokens: 100, completion_tokens: 20, reused_tokens: 10,
  queue_wait_ms: 3, prefill_ms: 40, time_to_first_token_ms: 120, decode_tokens_per_second: 55.5,
  prefill_bank_passes: 4, prefill_bank_misses: 2, prefill_bank_upload_bytes: 1024,
};
// A second finished row, served only from the inspector section on. It carries a server id and
// was cancelled before its first batch, so it has no prefill, no first token and no decode
// rate: the inspector must leave those as holes and must not compare what one side lacks.
const ROW2 = {
  request_id: "r-done", model: "fake", engine: "e1", session: "web-done", started_at_ms: now - 5000, stream: true,
  status: 499, outcome: "cancelled", error_code: null, finish_reason: null,
  prompt_tokens: 80, completion_tokens: 0, reused_tokens: 0,
  queue_wait_ms: 1, prefill_ms: null, time_to_first_token_ms: null, decode_tokens_per_second: null,
};
// The request behind the second chat reply, whose stream the test feeds by hand so that a
// sweep can be answered while the reply is still streaming.
const CHAT2_ID = "r-chat2";
const STREAM_START = createdSecond - 2000;
const CHAT2_ROW = {
  request_id: CHAT2_ID, model: "fake", engine: "e1", session: "web-chat2", started_at_ms: STREAM_START, stream: true,
  status: 200, outcome: "ok", error_code: null, finish_reason: "stop",
  prompt_tokens: 10, completion_tokens: 5, reused_tokens: 0,
  queue_wait_ms: 2, prefill_ms: 30, time_to_first_token_ms: 90, decode_tokens_per_second: 25,
};
// A third finished row, served only while the picker check is running.
const THIRD_ROW = { ...ROW2, request_id: "r-third", session: "web-third", started_at_ms: createdSecond - 9000 };
// More finished rows than the board's capacity, for the check that prunes it.
const FLOOD_ROWS = Array.from({ length: 300 }, (_, i) => ({ ...ROW2, request_id: "r-flood-" + i, session: "web-flood-" + i, started_at_ms: now - 1000 - i }));
// An in-flight request whose server start time is ahead of this device's clock.
const AHEAD_ACTIVE = {
  request_id: "r-ahead", model: "fake", engine: "e1", session: "web-ahead", phase: "prefill",
  prompt_tokens: 5, completion_tokens: 0, started_at_ms: now + 600_000,
};
let chatRow = 0;
let extraRow = false;
let thirdRow = false;
let aheadRow = false;
let quotedEngine = false;
// While noFinished is set, the server's ring holds no finished row at all.
let noFinished = false;
// While flood is set, the server's ring holds more finished rows than the board retains.
let flood = false;
// Finished rows newer than every row the board holds, for the check that rows arriving above
// the row the reader is on leave it in view.
const NEWER_ROWS = Array.from({ length: 60 }, (_, i) => ({ ...ROW2, request_id: "r-new-" + i, session: "web-new-" + i, started_at_ms: now + 1 + i }));
let newerRows = false;
// A second batch, newer than the first, for the check that pushes the oldest rows out.
const NEWER_ROWS_2 = Array.from({ length: 60 }, (_, i) => ({ ...ROW2, request_id: "r-new2-" + i, session: "web-new2-" + i, started_at_ms: now + 100 + i }));
let newerRows2 = false;
// While tagBoard is set, every answer to recent-requests carries a mark of its own, so that a
// check can count the answers the page has parsed instead of the requests it has seen.
let tagBoard = false;
let boardTags = 0;
// While parkAll is set, every recent-requests request is parked here until the test answers
// it, so that a request can stay in flight across a choice or a recovery.
let parkAll = false;
const parked = [];
// The shell's own probes (health, ready, models, system): how many were asked for, how many
// answered, and, while parkShell is set, the ones held.
let shellStarted = 0;
let shellFinished = 0;
let parkShell = false;
// While parkProtected is set, only the probes the server protects (models, system, telemetry) are
// held, each with the answer the server would have given when it was asked for; health and
// readiness are answered at once. A refresh can then be under way with its protected probes
// asked for while a session was open.
let parkProtected = false;
const parkedShell = [];
// While sweepBody is set, every recent-requests request is answered with it, whoever asked.
let sweepBody = null;
// The sweep taken for a step is the one parked with the body that step serves. A sweep parked
// before that body was assigned carries an older body: it is released at once, in the order it
// was asked for, so that it cannot be taken for the step's own sweep or sit past the board's
// own deadline. A sweep held for close to that deadline is unsettled, not asserted.
const takeParkedSweep = async (label) => {
  const deadline = Date.now() + 20000;
  for (;;) {
    for (const stale of parkedTagged.filter((parked) => parked.body !== sweepBody)) {
      parkedTagged.splice(parkedTagged.indexOf(stale), 1);
      if (Date.now() - stale.at > 3000) unsettle(label, `a sweep with an older body was parked for ${Date.now() - stale.at} ms`);
      stale.release();
    }
    const index = parkedTagged.findIndex((parked) => parked.body === sweepBody);
    if (index !== -1) {
      const parked = parkedTagged.splice(index, 1)[0];
      if (Date.now() - parked.at > 3000) unsettle(label, `the sweep was parked for ${Date.now() - parked.at} ms`);
      parked.release();
      await waitFor(() => evaluate(`(window.__parsedAt[${JSON.stringify(parked.tag)}] ?? 0) > 0`), `the board has taken ${label} in`, 10000);
      // The answer was parsed, and the board takes it in only if its own deadline had not passed
      // by then: the whole request, from the page's fetch to the parse, must have fitted.
      const took = await evaluate(`window.__requestTook[${JSON.stringify(parked.tag)}] ?? -1`);
      if (took < 0 || took > 3000) unsettle(label, `the sweep took ${took} ms from the request to the parse, too near the board's deadline to say it was taken in`);
      await sleep(150);
      return parked.tag;
    }
    if (Date.now() > deadline) throw new Error(`timeout waiting for: the board asks for ${label}`);
    await sleep(50);
  }
};

// While holdSession is set, the key form's exchange is parked until the test answers it.
let holdSession = false;
let heldSession = null;
// While sessionUnsupported is set, the key form's exchange is answered with 404: the server
// does not exchange keys for a session.
let sessionUnsupported = false;
// Requests the page cancelled, by network id (Fetch's networkId and Network's requestId).
const cancelled = new Set();
let requestsRefuse = false;
// While sessionModel is set, the server keeps a session of its own, as the engine does: it sets
// the HttpOnly session cookie when a key is exchanged for a session and clears it when the
// session is deleted. What the page asks with the session (/v1/models, /v1/system,
// /v1/telemetry and the like) is then answered only while the cookie the server set is sent, or
// while a bearer key the server accepts is sent. Health and readiness are still answered.
let sessionModel = false;
let sessionCookie = null;
let sessionSerial = 0;
const SESSION_COOKIE = "fifi_session";
const acceptedKeys = new Set(["harness-key", "harness,key"]);
// What the engine asks of a request (engine/src/server/router.rs: require_auth,
// create_web_session and delete_web_session; engine/src/server/web_session.rs:
// is_loopback_peer, extract_session_cookie and validate_same_origin;
// engine/src/server/auth.rs: authenticate_bearer). A request is given as the pairs of its
// headers, its method and the address of the peer it comes from. The browser reports the
// headers of a request as one value for each name; a value is kept whole even when it holds
// a comma, because the engine authenticates the complete value after "Bearer " and its
// configured key may contain a comma. Separate Authorization headers on the wire are given
// directly to the raw-pair cases below.
const headerValues = (headers, name) => headers.filter(([given]) => given.toLowerCase() === name).map(([, value]) => value);

const isLoopbackAuthority = (authority) => {
  let host = authority;
  if (authority.startsWith("[")) {
    const end = authority.indexOf("]");
    if (end < 0) return false;
    const suffix = authority.slice(end + 1);
    if (suffix !== "" && !suffix.startsWith(":")) return false;
    host = authority.slice(1, end);
  } else {
    const colon = authority.indexOf(":");
    if (colon >= 0) host = authority.slice(0, colon);
  }
  return host.toLowerCase() === "localhost" || host === "127.0.0.1" || host === "::1";
};

const isLoopbackPeer = (peer) => peer === "::1" || /^127\.\d+\.\d+\.\d+$/.test(peer);

const sessionCookieOf = (headers) => {
  for (const raw of headerValues(headers, "cookie")) {
    for (const part of raw.split(";")) {
      const trimmed = part.trim();
      const equals = trimmed.indexOf("=");
      if (equals < 0) continue;
      if (trimmed.slice(0, equals).trim() === SESSION_COOKIE) return trimmed.slice(equals + 1).trim();
    }
  }
  return null;
};

/** 403 when the browser's metadata does not say that the request comes from the page of this
 *  server, null when it does. A request that changes something must carry the Origin. */
const crossOriginRefusal = (method, headers) => {
  const site = headerValues(headers, "sec-fetch-site")[0];
  if (site !== undefined && !["same-origin", "none"].includes(site.toLowerCase())) return 403;
  const hostHeader = headerValues(headers, "host")[0];
  const host = hostHeader !== undefined && hostHeader.trim() !== "" && isLoopbackAuthority(hostHeader.trim()) ? hostHeader.trim() : null;
  const originHeader = headerValues(headers, "origin")[0];
  const origin = originHeader === undefined ? null : originHeader.trim();
  const mutating = !["GET", "HEAD", "OPTIONS"].includes(method.toUpperCase());
  if (mutating && origin === null) return 403;
  if (origin !== null) {
    if (host === null) return 403;
    const authority = origin.startsWith("http://") ? origin.slice("http://".length) : origin.startsWith("https://") ? origin.slice("https://".length) : null;
    if (authority === null || authority.includes("/") || !isLoopbackAuthority(authority) || authority.toLowerCase() !== host.toLowerCase()) return 403;
  }
  return null;
};

/** The token of a bearer Authorization value; null when the value is not one. */
const bearerToken = (value) => {
  const space = value.indexOf(" ");
  if (space < 0 || value.slice(0, space).toLowerCase() !== "bearer") return null;
  return value.slice(space + 1);
};

/** What the engine answers to a request of a route that needs authentication: null when it
 *  is served, or the status of the refusal. An Authorization header is answered as the bearer
 *  key it carries, whatever cookie comes with it, and however many of them there are; without
 *  one, a session cookie the server knows is served for a loopback peer whose request comes
 *  from the page of this server. */
const authRefusal = (method, headers, peer, server) => {
  const authorization = headerValues(headers, "authorization");
  if (authorization.length > 1) return 401;
  if (authorization.length === 1) return server.keys.has(bearerToken(authorization[0])) ? null : 401;
  if (server.sessionsEnabled && isLoopbackPeer(peer)) {
    const token = sessionCookieOf(headers);
    if (token !== null) {
      const refusal = crossOriginRefusal(method, headers);
      if (refusal !== null) return refusal;
      if (token === server.sessionCookie) return null;
    }
  }
  return 401;
};

/** What the engine answers to a request of the session's own route: null when it is served.
 *  Both of its methods are for a loopback peer whose request comes from the page of this
 *  server; the one that creates a session needs the bearer key of the tenant. */
const sessionRefusal = (method, headers, peer, server) => {
  if (!server.sessionsEnabled) return 404;
  if (!isLoopbackPeer(peer)) return 403;
  const refusal = crossOriginRefusal(method, headers);
  if (refusal !== null) return refusal;
  if (method.toUpperCase() !== "POST") return null;
  const authorization = headerValues(headers, "authorization");
  if (authorization.length > 1) return 401;
  return authorization.length === 1 && server.keys.has(bearerToken(authorization[0])) ? null : 401;
};
let refusedPolls = 0;
let pollsAtFirstRefusal = 0;
let recentPoll = 0;
// When the last recent-requests request was intercepted, and the model probe of one Monitor
// refresh, which is held so that the refresh ends well after its rows were fetched.
let holdLogs = false;
const heldLogs = [];
let rowsWhileLogsHeld = false;
/** A row of the dated refresh has been asked for, whether its log probe is held yet or not. */
let markedRowSeen = false;
/** How many log probes Monitor has asked for: one in each of its refreshes. */
let logsSeen = 0;
// Answers the test releases by hand, so that one board sweep is taken at a time.
let parkTag = null;
let parkCount = 0;
const parkedTagged = [];
// One refresh is dated on purpose: its in-flight row carries a token count that no other
// refresh reports, and its answer is marked.
let datedTokens = 0;
let serverVersion = "test";
let secondEngine = false;
let systemCalls = 0;
let sample = 0;
let logPoll = 0;
let metricsPoll = 0;
let metricsRefuse = false;
let metricsDropEngine = false;
let metricsFail = false;
let metricsHold = false;
let metricsRequests = 0;
// While metricsHold is set, a /metrics answer is parked here until the test releases it, so a
// scrape can stay in flight while the tab is hidden or while the bar is inspected. A timer
// would race the poller's own four-second request timeout. The page numbers its /metrics
// fetches and sends the number with the request, so a parked reply knows which fetch it is the
// answer to: a check releases the fetch it means even if another reply was parked in the
// meantime, and an interception that arrives late for a fetch an earlier step abandoned is not
// mistaken for the one a step is waiting for.
const heldReplies = [];
// Every /metrics request the harness intercepts, with the number of the page fetch it is for.
const interceptions = [];
// Interceptions, and parked replies, for fetches the page started at or after this one.
const interceptionsSince = (fetchIndex) => interceptions.filter((i) => i.pageRequest !== null && Number(i.pageRequest) >= fetchIndex).length;
const parkedSince = (fetchIndex) => heldReplies.filter((r) => r.pageRequest !== null && Number(r.pageRequest) >= fetchIndex).length;
// Resolved when a reply is parked, so a check can react to the interception itself.
let onParked = null;
// A parked reply can carry a mark, so the scrape it produces can be told apart from any other.
let markParkedReply = false;
const releaseHeld = () => {
  for (const reply of heldReplies.splice(0)) reply.release();
};
// The parked reply to the fetch with this number. Any other one that was parked meanwhile is
// answered at once, so that it cannot keep the poller waiting.
const takeParked = (pageRequest) => {
  const parked = heldReplies.splice(0);
  const reply = parked.find((r) => r.pageRequest === pageRequest);
  if (reply === undefined) throw new Error("no parked reply for fetch " + pageRequest + " (parked: " + parked.map((r) => r.pageRequest).join(", ") + ")");
  for (const other of parked) if (other !== reply) other.release();
  return reply;
};
// The default stub is two engines and the eight families the bar reads.
// FIFI_BROWSER_TEST_ENGINES and FIFI_BROWSER_TEST_FILLER scale it to a
// realistic scrape for overhead measurements; the checks are unchanged.
let tick = 0;
const ENGINE_COUNT = Math.max(2, Number(process.env.FIFI_BROWSER_TEST_ENGINES ?? 2));
const FILLER_FAMILIES = Math.max(0, Number(process.env.FIFI_BROWSER_TEST_FILLER ?? 0));
const engineIds = Array.from({ length: ENGINE_COUNT }, (_, i) => "e" + (i + 1));
const engineSeries = (name, type, value, skip = () => false) =>
  family(
    name,
    type,
    engineIds
      .filter((engine) => !skip(engine))
      .map((engine) => sampleLine(name, value(engine), { engine, model: "fake" }))
  );
const filler = Array.from({ length: FILLER_FAMILIES }, (_, i) =>
  engineSeries("fifi_bench_family_" + i + "_total", "counter", () => tick * (i + 1))
);
// A Prometheus scrape whose decode counter drops once (a reset) and
// whose queue and power figures come from two engines and two GPUs.
const metricsText = (marked = false) => {
  metricsPoll += 1;
  tick = metricsPoll;
  const decode = tick < 3 ? tick * 100 : 50 + (tick - 3) * 100;
  return [
    ...filler,
    "# HELP fifi_serving_decode_tokens_total Total generated decode tokens.",
    "# TYPE fifi_serving_decode_tokens_total counter",
    `fifi_serving_decode_tokens_total ${decode}`,
    "# HELP fifi_serving_prefill_tokens_total Total freshly prefilled prompt tokens.",
    "# TYPE fifi_serving_prefill_tokens_total counter",
    `fifi_serving_prefill_tokens_total ${tick * 1000}`,
    engineSeries(
      "fifi_engine_live_jobs",
      "gauge",
      (engine) => (engine === "e1" ? 1 : engine === engineIds[engineIds.length - 1] ? 2 : 0),
      // On request, one engine stops reporting live jobs.
      (engine) => metricsDropEngine && engine === engineIds[engineIds.length - 1]
    ),
    engineSeries("fifi_engine_queued_jobs", "gauge", (engine) => (engine === "e1" ? 1 : 0)),
    engineSeries("fifi_sched_admitted_total", "counter", () => tick * 5),
    engineSeries("fifi_sched_rejected_total", "counter", () => (tick >= 2 ? 2 : 0)),
    "# HELP fifi_gpu_power_watts Current GPU board power draw in watts.",
    "# TYPE fifi_gpu_power_watts gauge",
    // A marked scrape reports 212 W in total, so the bar can show which answer it ingested.
    `fifi_gpu_power_watts{gpu_uuid="GPU-1234-abcd",gpu_index="0",gpu_name="Test GPU",pci_bus_id="00000000:01:00.0"} ${marked ? "111.5" : "120.5"}`,
    `fifi_gpu_power_watts{gpu_uuid="GPU-5678-efgh",gpu_index="1",gpu_name="Test GPU 2",pci_bus_id="00000000:02:00.0"} ${marked ? "100.5" : "79.5"}`,
    "",
  ].join("\n");
};
const stub = (url) => {
  if (url.endsWith("/health") || url.endsWith("/ready")) return { body: { status: "ok" } };
  if (url.includes("/v1/models")) {
    // Monitor draws its engine controls from the models list, so the second engine is there too.
    const models = [{ id: "fake", object: "model", created: 1700000000, owned_by: "fifi", engines: [{ id: "e1", state: "ready", cache: { kv_bytes: 1024, prefix_hits: 3, prefix_misses: 1 } }] }];
    if (secondEngine) models.push({ ...models[0], id: "fake2", engines: models[0].engines.map((e) => ({ ...e, id: "e2" })) });
    if (quotedEngine) models[0].engines.push({ id: 'e"3', state: "ready", cache: { kv_bytes: 1024, prefix_hits: 3, prefix_misses: 1 } });
    return { body: { object: "list", data: models } };
  }
  if (url.includes("/v1/system")) {
    sample += 1;
    systemCalls += 1;
    return { body: { version: serverVersion, backends_compiled: [],
      capabilities: {
        sample_trace: false, supervised_engines: false, route_trace: false, grammar_constrained: false,
        launch_families: { qwen3_6_35b_a3b: { context_limit: true, kv_dtypes: ["f32", "bf16", "q8"] } },
      },
      host: {
        cpu_threads: 8, mem_total_bytes: 8589934592, mem_available_bytes: 4294967296,
        cpu_times: [sample * 25, 0, 0, sample * 75],
        proc_io: { read_bytes: sample * 10000, write_bytes: 0 },
      }, engines: systemEngines() } };
  }
  if (url.includes("/v1/logs")) {
    logPoll += 1;
    return { body: { events: Array.from({ length: 30 + logPoll }, (_, i) => ({
      ts_ms: now + i, line: i === 0 ? "engine e1 registered" : "Download finished " + i,
    })) } };
  }
  if (url.includes("/v1/telemetry")) return { body: { gpus: [{ index: 0, name: "Test GPU", util_percent: 42, mem_used_bytes: 1073741824, mem_total_bytes: 8589934592, temp_c: 50, power_w: 100 }], source: "nvidia-smi", error: null } };
  if (url.includes("/v1/recent-requests")) return { body: { requests: [ROW], active: [ACTIVE] } };
  if (url.includes("/v1/engines")) return { body: { engines: [
    { id: "e1", model: "fake", model_dir: "/models/fake", state: "ready", context_limit: 4096, runtime_added: false, memory_held_until_restart: false },
    ...(quotedEngine ? [{ ...QUOTED_ENGINE, model_dir: "/models/fake-quoted" }] : []),
  ] } };
  if (url.includes("/v1/hf/cache")) return { body: { hub_dir: "/demo/cache", free_bytes: 50 * 2 ** 30, models: [
    {
      repo: "org/cached-model", bytes: 4 * 2 ** 30,
      refs: [{ name: "main", commit: "b".repeat(40) }],
      snapshots: [{ commit: "b".repeat(40), path: "/demo/cache/models--org--cached-model/snapshots/" + "b".repeat(40), gguf: ["m.gguf"], complete: true, servable: true, families: ["qwen3_6_35b_a3b"] }],
    },
  ] } };
  if (url.includes("/v1/hf/downloads")) return { body: { downloads: [
    { id: 1, repo: "org/finished", revision: "main", state: "done" },
    { id: 2, repo: "org/active", revision: "main", state: "downloading" },
  ] } };
  if (url.includes("/v1/hf/search")) return { body: { results: URL.parse(url)?.searchParams.get("gguf") === "true"
    ? [
      { id: "org/model-gguf", likes: 8, downloads: 12, gated: true, pipeline_tag: "text-generation", tags: ["gguf", "qwen3"] },
      { id: "org/open-gguf", likes: 4, downloads: 9, gated: false, tags: ["gguf"] },
    ] : [] } };
  if (url.includes("/v1/hf/tree")) return { body: {
    revision: "main", commit: "a".repeat(40), total_bytes: 10 * 2 ** 30,
    files: [{ path: "model-Q4_K_M.gguf", size: 4 * 2 ** 30 }, { path: "model-Q8_0.gguf", size: 6 * 2 ** 30 }],
  } };
  return null;
};
const SSE = [
  'data: {"id":"r-chat","created":' + Math.floor(now / 1000) + ',"choices":[{"delta":{"content":"```ts\\nconst x"}}]}\n\n',
  'data: {"choices":[{"delta":{"content":" = \\"hi\\";\\n```\\nDone."}}]}\n\n',
  'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n',
  "data: [DONE]\n\n",
].join("");

function sampleLine(name, value, labels = {}) {
  const entries = Object.entries(labels);
  const labelText = entries.length === 0 ? "" : "{" + entries.map(([key, v]) => key + '="' + v + '"').join(",") + "}";
  return name + labelText + " " + value;
}

function family(name, type, lines) {
  return ["# HELP " + name + " " + name + " help text", "# TYPE " + name + " " + type, ...lines].join("\n");
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// What the last idle check saw, reported if a wait for it times out.
let lastIdle = "";
async function waitFor(fn, label, timeout = 15000) {
  const start = Date.now();
  for (;;) {
    const v = await fn();
    if (v) return v;
    if (Date.now() - start > timeout) throw new Error("timeout waiting for " + label + (lastIdle === "" ? "" : " :: " + lastIdle));
    await sleep(150);
  }
}

// Spawn Vite directly so the process we stop actually owns the listening port.
// A stale preview server or browser on these ports would answer in place of this run's own.
for (const port of [PORT, 9339]) {
  const inUse = await new Promise((resolve) => {
    const probe = net.createServer();
    probe.once("error", (err) => resolve(err.code === "EADDRINUSE"));
    probe.listen(port, "127.0.0.1", () => probe.close(() => resolve(false)));
  });
  if (inUse) {
    console.error(`test:browser needs port ${port} to be free`);
    process.exit(2);
  }
}
// Everything that can fail before the children start is done first, and the handlers that
// stop them are installed before they are started: a setup failure leaves nothing running.
// The endpoint the egress audit's own probes go to: a second origin that answers, so a probe is
// a completed request rather than one left pending. Port 0 lets the system pick a free port.
const probeServer = net.createServer((socket) => {
  socket.on("error", () => { /* the probe may be abandoned */ });
  socket.on("data", () => socket.end("HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"));
});
await new Promise((resolve, reject) => {
  probeServer.once("error", reject);
  probeServer.listen(0, "127.0.0.1", resolve);
});
const PROBE_ORIGIN = `http://127.0.0.1:${probeServer.address().port}`;
const profile = mkdtempSync(join(tmpdir(), "fifi-browser-test-"));
let vite = null;
let chrome = null;
let ws;
// Whatever ends the run, the preview server and the browser are stopped and the profile is
// removed: an error thrown from an event handler does not reach a try/finally.
// The cleanup runs once, however many callers ask for it, and every caller is given the same
// promise: a second bail that arrived while the first was still stopping the children must
// not end the process under it.
let cleanup = null;
const teardown = () => {
  cleanup ??= (async () => {
    try { ws?.close(); } catch { /* already closed */ }
    try { probeServer?.close(); } catch { /* already closed */ }
    const stopped = await Promise.allSettled([
      chrome === null ? null : stopChild(chrome, { processGroup: true }),
      vite === null ? null : stopChild(vite),
    ]);
    const left = stopped.filter((r) => r.status === "rejected").map((r) => String(r.reason));
    try { rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); } catch (err) { left.push(String(err)); }
    if (left.length > 0) {
      console.error("test:browser could not clean up: " + left.join("; "));
      process.exitCode = 1;
    }
  })();
  return cleanup;
};
const bail = (what, err) => {
  console.error(`test:browser ${what}${err ? ": " + (err.stack ?? err) : ""}`);
  teardown().finally(() => process.exit(1));
};
process.on("uncaughtException", (err) => bail("stopped on an uncaught error", err));
process.on("unhandledRejection", (err) => bail("stopped on an unhandled rejection", err));
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => bail("stopped on " + signal, null));

vite = spawn(process.execPath, [join(process.cwd(), "node_modules", "vite", "bin", "vite.js"),
  "preview", "--port", String(PORT), "--strictPort", "--host", "127.0.0.1"], { stdio: "ignore" });
chrome = spawn("chromium", ["--headless=new", "--disable-gpu", "--no-sandbox", "--remote-debugging-port=9339", `--user-data-dir=${profile}`, "about:blank"],
  { stdio: "ignore", detached: process.platform !== "win32" });
// A browser that dies at startup leaves no port to wait for: the run says how it died
// instead of timing out on a port that will never open.
let chromeExit = null;
chrome.on("exit", (code, signal) => { chromeExit = { code, signal }; });

let nextId = 0; const pending = new Map(); let sessionId = null; let mainTargetId = null;
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++nextId;
  // A command that is never answered must not hold the run for ever: the browser may have gone.
  const timer = setTimeout(() => {
    if (pending.delete(id)) reject(new Error("no answer to " + method));
  }, 120000);
  pending.set(id, {
    resolve: (value) => { clearTimeout(timer); resolve(value); },
    reject: (err) => { clearTimeout(timer); reject(err); },
  });
  ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
});
// A command for another target's session (`send` is for the page's own session).
const sendTo = (to, method, params = {}) => new Promise((resolve, reject) => {
  const id = ++nextId;
  const timer = setTimeout(() => {
    if (pending.delete(id)) reject(new Error("no answer to " + method));
  }, 120000);
  pending.set(id, {
    resolve: (value) => { clearTimeout(timer); resolve(value); },
    reject: (err) => { clearTimeout(timer); reject(err); },
  });
  ws.send(JSON.stringify({ id, method, params, ...(to === null ? {} : { sessionId: to }) }));
});
const evaluate = async (expression) => {
  const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) {
    const d = r.exceptionDetails;
    throw new Error("evaluate failed: " + (d.exception?.description ?? d.text) + " :: " + expression.slice(0, 160));
  }
  return r.result?.value;
};

try {
  await waitFor(async () => {
    try { return (await fetch(BASE + "/")).ok; } catch { return false; }
  }, "vite preview");
  const version = await waitFor(async () => {
    if (chromeExit) {
      const how = chromeExit.signal ? "signal " + chromeExit.signal : "code " + chromeExit.code;
      throw new Error("chromium exited (" + how + ") before its debugging port opened" +
        (process.env.TMPDIR ? " with TMPDIR=" + process.env.TMPDIR : "") +
        "; a browser that dies this early is usually the temp directory it was given, not the page");
    }
    try { return await (await fetch("http://127.0.0.1:9339/json/version")).json(); } catch { return null; }
  }, "chromium CDP");
  ws = new WebSocket(version.webSocketDebuggerUrl);
  // The connection can fail or close before it opens, or right after: the run must end and
  // stop the preview server, not wait for ever.
  const connectionOpened = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("the browser connection did not open")), 30000);
    const settle = (fn, value) => { clearTimeout(timer); fn(value); };
    ws.addEventListener("open", () => settle(resolve, undefined), { once: true });
    ws.addEventListener("error", () => settle(reject, new Error("the browser connection failed")), { once: true });
    ws.addEventListener("close", () => settle(reject, new Error("the browser connection closed before it opened")), { once: true });
  });
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message));
      else resolve(msg.result);
    }
    if (msg.method === "Network.loadingFailed") cancelled.add(msg.params.requestId);
    if (msg.method === "Network.requestWillBeSent") egress.push({ url: msg.params.request.url, initiator: msg.params.initiator, target: targetTypes.get(msg.sessionId) ?? "unknown" });
    if (msg.method === "Network.webSocketCreated") egress.push({ url: msg.params.url, initiator: null, target: targetTypes.get(msg.sessionId) ?? "unknown" });
    if (msg.method === "Target.attachedToTarget") {
      const { sessionId: other, targetInfo } = msg.params;
      targetTypes.set(other, targetInfo.type);
      targetIds.set(other, targetInfo.targetId);
      // The page's own target is already watched. Every other target is held until its network
      // events are on and it has the same attachment for targets of its own, so nothing it
      // does can happen unobserved.
      if (targetInfo.targetId !== mainTargetId) {
        const seen = { type: targetInfo.type, watched: false };
        seenTargets.set(targetInfo.targetId, seen);
        const chain = sendTo(other, "Network.enable")
          .then(() => sendTo(other, "Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }))
          .then(() => sendTo(other, "Runtime.runIfWaitingForDebugger"))
          .then(() => { monitored.add(other); seen.watched = true; })
          .catch((err) => { monitorErrors.push(`${targetInfo.type} ${targetInfo.targetId}: ${String(err)}`); });
        attaching.add(chain);
        void chain.finally(() => { attaching.delete(chain); });
      }
    }
    if (msg.method === "Target.detachedFromTarget") {
      targetTypes.delete(msg.params.sessionId);
      targetIds.delete(msg.params.sessionId);
      monitored.delete(msg.params.sessionId);
    }
    if (msg.method === "Fetch.requestPaused" && (msg.sessionId === sessionId || msg.params)) {
      const { requestId, request } = msg.params;
      requests.add(request.url);
      const path = new URL(request.url).pathname;
      // The request as the engine's server is given it: the pairs of its headers, each
      // browser-reported value kept as one header (a comma belongs to a bearer key, not to a
      // second header), the Host it is asked for when the browser does not report it, and
      // the loopback address the browser is connected from.
      const pairs = [];
      for (const [name, value] of Object.entries(request.headers ?? {})) {
        pairs.push([name, String(value)]);
      }
      if (headerValues(pairs, "host").length === 0) pairs.push(["Host", new URL(request.url).host]);
      const server = { sessionsEnabled: sessionModel, keys: acceptedKeys, sessionCookie };
      const sessionRoute = path === "/v1/web-session";
      const needsAuth = path === "/metrics" || (path.startsWith("/v1/") && !sessionRoute);
      // What the server answers a request with, as it stands when the request is asked for.
      // Everything under /v1/ but the session's own route needs authentication, and /metrics;
      // /health and /ready are public.
      const refusal = !sessionModel ? null
        : sessionRoute ? sessionRefusal(request.method, pairs, "127.0.0.1", server)
        : needsAuth ? authRefusal(request.method, pairs, "127.0.0.1", server)
        : null;
      const allowed = refusal === null;
      const shellProbe = (path === "/health" || path === "/ready" || path.startsWith("/v1/")) && path !== "/v1/recent-requests" && path !== "/v1/chat/completions" && path !== "/v1/web-session" && path !== "/metrics";
      if (shellProbe) shellStarted += 1;
      const respond = (status, type, body, extraHeaders = []) => {
        if (shellProbe) shellFinished += 1;
        ws.send(JSON.stringify({
          id: ++nextId + 100000, method: "Fetch.fulfillRequest", sessionId,
          params: { requestId, responseCode: status, responseHeaders: [{ name: "Content-Type", value: type }, ...extraHeaders], body: Buffer.from(body).toString("base64") },
        }));
      };
      if (new URL(request.url).pathname === "/v1/logs") logsSeen += 1;
      const refuse = () => (refusal === 403
        ? respond(403, "application/json", JSON.stringify({ error: { message: "forbidden", code: "forbidden" } }))
        : respond(401, "application/json", JSON.stringify({ error: { message: "unauthorized", code: "unauthorized" } })));
      if (sessionRoute) {
        if (request.method === "POST" && sessionUnsupported) respond(404, "application/json", JSON.stringify({ error: { message: "not found", code: "not_found" } }));
        else if (request.method === "POST" && holdSession && heldSession === null) heldSession = respond;
        else if (!sessionModel) respond(204, "application/json", "");
        else if (refusal !== null) refuse();
        else if (request.method === "POST") {
          sessionCookie = `s${++sessionSerial}`;
          respond(204, "application/json", "", [{ name: "Set-Cookie", value: `${SESSION_COOKIE}=${sessionCookie}; Path=/; HttpOnly; SameSite=Strict` }]);
        } else if (request.method === "DELETE") {
          // The engine revokes the session whose cookie the request carries; a delete without
          // that cookie leaves the stored session alone, though the browser is still told to
          // clear its cookie.
          if (sessionCookieOf(pairs) === sessionCookie) sessionCookie = null;
          respond(204, "application/json", "", [{ name: "Set-Cookie", value: `${SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0` }]);
        } else respond(405, "application/json", JSON.stringify({ error: { message: "method not allowed", code: "method_not_allowed" } }));
      } else if (shellProbe && (parkShell || (parkProtected && path.startsWith("/v1/")))) {
        // What the server would answer now is what is held: a probe asked for while the session
        // was open is answered as open when it is let go, one asked for after it ended as ended.
        parkedShell.push(() => (allowed
          ? respond(200, "application/json", JSON.stringify(stub(request.url).body))
          : refuse()));
      } else if (shellProbe && !allowed) {
        refuse();
      } else if (!allowed) {
        // What needs authentication and is not one of the shell's probes -- the chat, the
        // request board, the metrics -- is refused as well.
        refuse();
      } else if (request.url.includes("/v1/chat/completions")) {
        respond(200, "text/event-stream", SSE);
      } else if (new URL(request.url).pathname === "/metrics") {
        metricsRequests += 1;
        const reply = (marked = false) => {
          if (metricsRefuse) respond(401, "application/json", JSON.stringify({ error: { message: "unauthorized", code: "unauthorized" } }));
          else if (metricsFail) respond(503, "application/json", JSON.stringify({ error: { message: "metrics unavailable", code: "backend_error" } }));
          else respond(200, "text/plain; version=0.0.4", metricsText(marked));
        };
        // On request, the answer is held so a scrape can be in flight
        // while the tab is hidden or while the bar is inspected.
        // The page numbers its /metrics fetches and sends the number with the request: this
        // interception is for that fetch, and was made now.
        const tag = Object.entries(request.headers ?? {}).find(([name]) => name.toLowerCase() === 'x-fifi-test-request');
        const pageRequest = tag === undefined ? null : tag[1];
        const interceptedAt = Date.now();
        interceptions.push({ ordinal: metricsRequests, pageRequest, interceptedAt });
        if (metricsHold) {
          heldReplies.push({ ordinal: metricsRequests, pageRequest, interceptedAt, release: () => reply(markParkedReply) });
          onParked?.();
        } else reply();
      } else if (new URL(request.url).pathname === "/v1/recent-requests") {
        recentPoll += 1;
        // The refresh whose record is dated on purpose. Its row counts only if the refresh's
        // own log probe was held when the row was asked for: that is what makes the held probe
        // and the row two parts of one refresh, since Monitor cannot start another refresh
        // while one is running and nothing else asks for rows while the panel is closed.
        if (datedTokens > 0) markedRowSeen = true;
        if (datedTokens > 0 && heldLogs.length > 0) rowsWhileLogsHeld = true;
        const mark = datedTokens > 0 ? [{ name: "X-Fifi-Test-Mark", value: String(datedTokens) }] : [];
        if (parkTag !== null && sweepBody !== null) {
          const tag = `${parkTag}-${(parkCount += 1)}`;
          // The body is the one the sweep was parked with, whatever the test serves afterwards.
          const parkedBody = sweepBody;
          parkedTagged.push({ tag, body: parkedBody, at: Date.now(), release: () => respond(200, "application/json", JSON.stringify(parkedBody), [{ name: "X-Fifi-Test-Mark", value: tag }]) });
        } else if (requestsRefuse) {
          refusedPolls += 1;
          if (refusedPolls === 1) pollsAtFirstRefusal = recentPoll;
          respond(401, "application/json", JSON.stringify({ error: { message: "unauthorized", code: "unauthorized" } }));
        } else if (parkAll) {
          parked.push({ respond, networkId: msg.params.networkId, at: Date.now() });
        } else if (sweepBody !== null) {
          respond(200, "application/json", JSON.stringify(sweepBody), mark);
        } else {
          const requests = noFinished ? [] : flood ? [ROW, ROW2, ...FLOOD_ROWS] : chatRow === 6 ? [ROW, CHAT2_ROW] : extraRow ? [ROW, ROW2] : [ROW];
          const rows = noFinished ? [] : thirdRow ? [...requests, THIRD_ROW] : requests;
          const active = [{ ...ACTIVE, started_at_ms: liveStartedAt }];
          if (datedTokens > 0) active[0].completion_tokens = datedTokens;
          if (aheadRow) active.push(AHEAD_ACTIVE);
          const marks = tagBoard ? [{ name: "X-Fifi-Test-Mark", value: "board-" + (boardTags += 1) }] : mark;
          respond(200, "application/json", JSON.stringify({ requests: [...rows, ...(newerRows ? NEWER_ROWS : []), ...(newerRows2 ? NEWER_ROWS_2 : [])], active }), marks);
        }
      } else if (new URL(request.url).pathname === "/v1/logs" && holdLogs) {
        // Only Monitor asks for the log, and it asks for it in the same refresh as the rows:
        // holding this request holds that refresh, with its rows already fetched.
        heldLogs.push(() => respond(200, "application/json", JSON.stringify(stub(request.url).body)));
        // The probes of one refresh are asked for together and intercepted in either order:
        // when the dated refresh's row was asked for first, its log is held now, and that
        // holds the refresh the row belongs to.
        if (datedTokens > 0 && markedRowSeen) rowsWhileLogsHeld = true;
      } else {
        const hit = stub(request.url);
        if (hit) respond(200, "application/json", JSON.stringify(hit.body));
        else ws.send(JSON.stringify({ id: ++nextId + 100000, method: "Fetch.continueRequest", sessionId, params: { requestId } }));
      }
    }
  });
  // A closed connection answers nothing: every command still waiting is refused, so the run
  // ends and stops the preview server instead of waiting for ever.
  ws.addEventListener("close", () => {
    for (const { reject } of pending.values()) reject(new Error("the browser connection closed"));
    pending.clear();
  });
  await connectionOpened;
  const target = await send("Target.createTarget", { url: "about:blank" });
  const attached = await send("Target.attachToTarget", { targetId: target.targetId, flatten: true });
  sessionId = attached.sessionId;
  mainTargetId = target.targetId;
  targetTypes.set(sessionId, "page");
  targetIds.set(sessionId, target.targetId);
  monitored.add(sessionId);
  // Every other target the browser opens (a worker, a service worker, a popup, an
  // out-of-process frame) is attached as well, and a new one is held until it is watched.
  await sendTo(null, "Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true });
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Network.enable");
  await send("Fetch.enable", { patterns: [{ urlPattern: BASE + "/v1/*" }, { urlPattern: BASE + "/health" }, { urlPattern: BASE + "/ready" }, { urlPattern: BASE + "/metrics" }] });
  await send("Page.addScriptToEvaluateOnNewDocument", {
    // The saved status-bar choice survives a reload, as it does in a real browser.
    source: "(() => { const prev = JSON.parse(localStorage.getItem('fifi-settings') || '{}'); localStorage.setItem('fifi-settings', JSON.stringify({theme:'system', model:'fake', inspectorOpen:false, statusBar: prev.statusBar === true, drawer:{temperature:null,topP:null,topK:null,maxTokens:null,thinking:'default',systemMessage:'',recordTrace:false}})); })();",
  });
  await send("Page.addScriptToEvaluateOnNewDocument", {
    // Test-only: while window.__fakeChat is set, the chat stream is a body the test feeds by
    // hand; every recent-requests answer that has been read is counted; one recent-requests
    // request can be held by the page and answered late by hand with a refusal, ignoring its
    // cancellation so that the answer really reaches the page; and the lists are driven the
    // way a reader drives them, by pressing the button and then the row.
    source: `(() => {
      // While this is set a probe's deadline does not run: the harness holds one probe on
      // purpose, and a slow machine must not turn that hold into a timeout of the product's.
      const realTimeout = AbortSignal.timeout.bind(AbortSignal);
      window.__holdProbeDeadlines = false;
      AbortSignal.timeout = (ms) => (window.__holdProbeDeadlines ? new AbortController().signal : realTimeout(ms));
      const real = window.fetch;
      window.__fakeChat = false;
      window.__chatStream = null;
      window.__chatStreams = [];
      window.__delayChatAbort = false;
      window.__finishChatAbort = null;
      window.__chatUnauthorizedHeld = 0;
      window.__chatUnauthorizedPending = [];
      window.__chatGen = 0;
      window.__boardReads = 0;
      window.__marks = [];
      window.__parsedAt = {};
      window.__requestTook = {};
      window.__lateRefusal = false;
      window.__late = null;
      window.__lateAt = null;
      window.__lateSignal = null;
      window.__replacementAt = null;
      window.fetch = function (input, init) {
        const startedAt = Date.now();
        const url = typeof input === "string" ? input : (input && input.url) || "";
        if (url.includes("/v1/chat/completions") && window.__chatUnauthorizedHeld > 0) {
          window.__chatUnauthorizedHeld -= 1;
          return new Promise((resolve) => {
            window.__chatUnauthorizedPending.push(() => resolve(new Response(
              JSON.stringify({ error: { message: "unauthorized", code: "unauthorized" } }),
              { status: 401, headers: { "Content-Type": "application/json" } }
            )));
          });
        }
        if (window.__fakeChat && url.includes("/v1/chat/completions")) {
          window.__lastChatBody = JSON.parse(init.body);
          let own = null;
          const stream = new ReadableStream({ start(controller) { own = controller; window.__chatStream = controller; window.__chatStreams.push(controller); window.__chatGen += 1; } });
          // A real fetch ends its body with an AbortError when the request is aborted. So does
          // this one, and the controller says so, so that a check can tell an abort from a
          // stream it closed itself.
          const signal = init && init.signal;
          if (signal) {
            signal.addEventListener("abort", () => {
              own.aborted = true;
              const error = new DOMException("The operation was aborted.", "AbortError");
              if (window.__delayChatAbort) {
                window.__delayChatAbort = false;
                window.__finishChatAbort = () => {
                  try { own.error(error); } catch { /* already ended */ }
                };
                return;
              }
              try { own.error(error); } catch { /* already ended */ }
            });
          }
          return Promise.resolve(new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } }));
        }
        if (url.includes("/v1/recent-requests")) {
          if (window.__late !== null) {
            // The request that follows the held one: when the page made it.
            if (window.__replacementAt === null) window.__replacementAt = performance.now();
          } else if (window.__lateRefusal) {
            window.__lateAt = performance.now();
            window.__lateSignal = (init && init.signal) || null;
            window.__late = new Promise((resolve) => { window.__lateResolve = resolve; });
            return window.__late;
          }
        }
        const result = real.call(this, input, init);
        if (url.includes("/v1/recent-requests")) {
          result.then((res) => {
            const mark = res.headers.get("x-fifi-test-mark");
            if (mark) {
              window.__marks.push(mark);
              // When the product has parsed this answer: what it does with the answer, and the
              // time it reads for a row, follow in the same task.
              const realJson = res.json.bind(res);
              res.json = () => realJson().then((body) => { window.__parsedAt[mark] = Date.now(); window.__requestTook[mark] = Date.now() - startedAt; return body; });
            }
            // A board read is the page's own reading of a recent-requests answer, marked or
            // not: a copy the harness reads on the side is not a read by the page, and a sweep
            // the page took in must not be missed because the answer carried no mark.
            for (const name of ["json", "text", "arrayBuffer", "blob"]) {
              const realRead = res[name].bind(res);
              res[name] = () => realRead().then((body) => { window.__boardReads += 1; return body; });
            }
          }, () => {});
        }
        return result;
      };
      window.__pick = (id, wanted) => {
        const b = document.querySelector('#' + id);
        if (!b || b.disabled) return false;
        if (b.getAttribute('aria-expanded') !== 'true') b.click();
        const o = [...document.querySelectorAll('#' + id + '-list [role="option"]')].find((x) => x.dataset.value === wanted);
        if (!o) return false;
        o.click();
        return true;
      };
      window.__rows = (id) => [...document.querySelectorAll('#' + id + '-list [role="option"]')].map((o) => o.dataset.value);
      window.__chosen = (id) => document.querySelector('#' + id).dataset.value;
      // What a list covers and whether its first and last rows can be pressed for, by the
      // page's own hit test against the pane that clips it.
      window.__listState = (id) => {
        const list = document.querySelector('#' + id + '-list');
        if (!list) return null;
        const paneBox = list.closest('.inspector-pane').getBoundingClientRect();
        const rows = [...list.querySelectorAll('[role="option"]')];
        const box = list.getBoundingClientRect();
        const hit = (row) => { const r = row.getBoundingClientRect(); return r.top >= paneBox.top && r.bottom <= paneBox.bottom && document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)?.closest('[role="option"]') === row; };
        list.scrollTop = 0;
        const first = hit(rows[0]);
        list.scrollTop = list.scrollHeight;
        const last = hit(rows[rows.length - 1]);
        list.scrollTop = 0;
        return { open: document.querySelector('#' + id).getAttribute('aria-expanded') === 'true', rows: rows.length, up: list.classList.contains('drop-up'), inside: box.top >= paneBox.top - 1 && box.bottom <= paneBox.bottom + 1, first, last, scrollTop: list.scrollTop, paneTop: Math.round(paneBox.top), listTop: Math.round(box.top) };
      };
    })();`,
  });
  // Test-only probe, injected before the application loads:
  // - it records what the pipeline reports about itself (why a request was started, which
  //   timer is a request's deadline and when a timer has run or been cleared, the state the
  //   bar is put in, and how every request ended), and holds a request's deadline while the
  //   test controls deadlines;
  // - it wraps fetch to keep one record per /metrics request: the poller request it belongs
  //   to, its full URL, outcome, status, start and end time, whether it was the first after
  //   the tab's return, and what the page showed when it was made and when the response
  //   arrived (before the application can read it).
  await send("Page.addScriptToEvaluateOnNewDocument", {
    source: `(() => {
      const realFetch = window.fetch;
      // Deadlines are held by default, so that no check can race them; one check turns the
      // control off to see the real deadline run.
      const probe = (window.__metricsProbe = {
        controlDeadlines: true,
        returnPending: false,
        requests: [],
        fetches: [],
        settled: [],
        states: [],
        returns: [],
        domEvents: [],
        schedule: new Set(),
        held: new Map(),
        unclaimedDeadline: null,
        captured: null,
        live: null,
      });
      const isMetrics = (url) => {
        try { return new URL(url, location.href).pathname === '/metrics'; } catch { return false; }
      };
      const snapshot = () => {
        const bar = document.querySelector('#status-bar');
        const values = [...document.querySelectorAll('.status-fact-value')].map((n) => n.textContent);
        const diag = typeof window.__fifiMetricsDiagnostics === 'function' ? window.__fifiMetricsDiagnostics() : null;
        const label = document.querySelector('#status-bar .status-state');
        return {
          state: bar === null ? null : bar.dataset.state,
          label: label === null ? null : label.textContent,
          noFigure: values.length === 5 && values.every((v) => v.includes('—') && !/\\d/.test(v)),
          scrapes: diag === null ? null : diag.scrapes,
          finished: diag === null ? null : diag.finished,
        };
      };
      window.__fifiMetricsObserver = (event) => {
        if (event.type === 'timer') {
          if (event.purpose === 'schedule') { probe.schedule.add(event.timer); return; }
          // A request's deadline. While the test controls deadlines it is held instead of run.
          // The delay it was set for and the times around installing it are the pipeline's.
          let entry = null;
          if (probe.controlDeadlines) {
            entry = { timer: event.timer, fired: false, cancelled: false, fallback: 0 };
            clearTimeout(event.timer);
            entry.fallback = setTimeout(() => { entry.fired = true; event.run(); }, 600000);
            probe.held.set(event.timer, entry);
          }
          // It belongs to the request being started, whichever of the two is reported first.
          const request = probe.requests.length > 0 ? probe.requests[probe.requests.length - 1] : null;
          if (request !== null && request.fetch === null && request.deadlineArmedAt === null) {
            request.deadline = entry;
            request.deadlineTimer = event.timer;
            request.deadlineDelay = event.delay;
            request.deadlineArmedAt = event.armedAt;
            request.deadlineInstalledAt = event.installedAt;
            probe.unclaimedDeadline = null;
          } else {
            probe.unclaimedDeadline = { timer: event.timer, entry, delay: event.delay, armedAt: event.armedAt, installedAt: event.installedAt };
          }
          return;
        }
        if (event.type === 'timerFired') {
          if (event.purpose === 'schedule') { probe.schedule.delete(event.timer); return; }
          // A deadline that ran: it belongs to the request it was set for.
          const request = probe.requests.find((r) => r.deadlineTimer === event.timer);
          if (request !== undefined) {
            request.deadlineFired = true;
            request.deadlineFiredAt = performance.now();
          }
          return;
        }
        if (event.type === 'timerCleared') {
          if (event.purpose === 'schedule') {
            probe.schedule.delete(event.timer);
          } else {
            const entry = probe.held.get(event.timer);
            if (entry !== undefined) {
              entry.cancelled = true;
              clearTimeout(entry.fallback);
              probe.held.delete(event.timer);
            }
            if (probe.unclaimedDeadline !== null && probe.unclaimedDeadline.timer === event.timer) probe.unclaimedDeadline = null;
          }
          return;
        }
        if (event.type === 'request') {
          const request = { index: event.index, reason: event.reason, fetch: null, deadline: null, deadlineTimer: null, deadlineFired: false, deadlineFiredAt: null, deadlineDelay: null, deadlineArmedAt: null, deadlineInstalledAt: null };
          if (probe.unclaimedDeadline !== null) {
            request.deadline = probe.unclaimedDeadline.entry;
            request.deadlineTimer = probe.unclaimedDeadline.timer;
            request.deadlineDelay = probe.unclaimedDeadline.delay;
            request.deadlineArmedAt = probe.unclaimedDeadline.armedAt;
            request.deadlineInstalledAt = probe.unclaimedDeadline.installedAt;
            probe.unclaimedDeadline = null;
          }
          probe.requests.push(request);
          return;
        }
        if (event.type === 'return') {
          // The handler has run for a tab that came back: how many requests there had been.
          probe.returns.push({ requests: probe.requests.length, fetches: probe.fetches.length });
          return;
        }
        if (event.type === 'state') {
          // Every state the bar is put in, with what it shows at that instant.
          probe.states.push({ state: event.state, detail: event.detail, dom: snapshot() });
          return;
        }
        if (event.type === 'settled') {
          probe.settled.push({
            index: event.index,
            reason: event.reason,
            outcome: event.outcome,
            state: event.state,
            detail: event.detail,
            scrapes: event.scrapes,
            failures: event.failures,
            finished: event.finished,
            fetches: probe.fetches.length,
            requests: probe.requests.length,
            pending: probe.fetches.filter((f) => f.outcome === 'pending').length,
          });
          // The bar's next live state is captured from the pipeline's own report of the
          // request that ended in it, at the instant it ends.
          if (probe.live !== null && event.outcome === 'ingested' && event.state === 'live') {
            // What the bar shows at the instant the request is reported as ended, and the
            // last state it was put in before that.
            const shown = snapshot();
            const power = document.querySelector('#status-bar .status-fact[data-fact="power"] .status-fact-value');
            const capture = {
              index: event.index,
              outcome: event.outcome,
              state: event.state,
              fetches: probe.fetches.length,
              stateIndex: probe.states.length - 1,
              lastRender: probe.states[probe.states.length - 1],
              dom: { state: shown.state, label: shown.label, noFigure: shown.noFigure, power: power === null ? null : power.textContent },
              scrapes: event.scrapes,
              failures: event.failures,
              finished: event.finished,
            };
            const notify = probe.live;
            probe.live = null;
            notify(capture);
          }
        }
      };
      // Every change to the bar's own state, its label and its figures, with what the change
      // replaced, so that a state shown and taken back within one task is not lost. This is
      // read from the page itself and does not depend on what the pipeline reports.
      new MutationObserver((records) => {
        const bar = document.querySelector('#status-bar');
        const states = [];
        const figures = [];
        const labels = [];
        // A change is classified by the element it happened in: a node that was replaced is
        // detached by the time this runs, and its own parent is gone.
        const push = (el, text) => {
          if (el === null || typeof el.closest !== 'function') return;
          if (el.closest('.status-fact-value') !== null || el.querySelector('.status-fact-value') !== null) figures.push(text);
          else if (el.closest('.status-state') !== null || el.querySelector('.status-state') !== null) labels.push(text);
        };
        for (const record of records) {
          const el = record.target.nodeType === 1 ? record.target : record.target.parentElement;
          if (bar === null || el === null || !bar.contains(el)) continue;
          if (record.type === 'attributes') {
            if (record.attributeName === 'data-state') states.push(record.oldValue);
          } else if (record.type === 'characterData') {
            push(record.target.parentElement, record.oldValue);
          } else {
            for (const node of record.removedNodes) push(record.target, node.textContent);
            for (const node of record.addedNodes) push(record.target, node.textContent);
          }
        }
        if (states.length === 0 && figures.length === 0 && labels.length === 0) return;
        if (bar !== null) states.push(bar.dataset.state);
        for (const node of document.querySelectorAll('#status-bar .status-fact-value')) figures.push(node.textContent);
        for (const node of document.querySelectorAll('#status-bar .status-state')) labels.push(node.textContent);
        probe.domEvents.push({ states, figures, labels, dom: snapshot() });
      }).observe(document, { subtree: true, attributes: true, attributeOldValue: true, childList: true, characterData: true, characterDataOldValue: true });
      window.fetch = function (input, init) {
        const startedAt = Date.now();
        const url = typeof input === 'string' ? input : input instanceof URL ? input.href : String(input && input.url);
        if (!isMetrics(url)) return realFetch.call(this, input, init);
        const request = probe.requests.length > 0 ? probe.requests[probe.requests.length - 1] : null;
        const index = probe.fetches.length;
        // The counts at the moment this fetch is made, kept with it: nothing can change them
        // before the page is asked again.
        const startCounts = {
          fetches: probe.fetches.length + 1,
          requests: probe.requests.length,
          pending: probe.fetches.filter((f) => f.outcome === 'pending').length + 1,
          returns: probe.returns.length,
          returnRequests: probe.returns.length > 0 ? probe.returns[probe.returns.length - 1].requests : null,
        };
        const record = {
          url: new URL(url, location.href).href,
          startCounts,
          // The poller request this fetch is the one fetch of, or null when it is none.
          request: request !== null && request.fetch === null ? request.index : null,
          outcome: 'pending',
          status: null,
          startedAt: performance.now(),
          endedAt: null,
          startedAtEpoch: Date.now(),
          endedAtEpoch: null,
          afterReturn: probe.returnPending === true,
          deadline: request === null ? null : request.deadline,
          deadlineTimer: request === null ? null : request.deadlineTimer,
          deadlineDelay: request === null ? null : request.deadlineDelay,
          deadlineArmedAt: request === null ? null : request.deadlineArmedAt,
          deadlineInstalledAt: request === null ? null : request.deadlineInstalledAt,
          atStart: snapshot(),
          atResponse: null,
        };
        if (request !== null && request.fetch === null) request.fetch = probe.fetches.length;
        // Only the first fetch after the return is the return's scrape.
        if (record.afterReturn) probe.returnPending = false;
        probe.fetches.push(record);
        // The request carries its number, so that whoever answers it can tell which fetch it is for.
        const headers = new Headers(init === undefined || init === null ? undefined : init.headers);
        headers.set('x-fifi-test-request', String(index));
        return realFetch.call(this, input, Object.assign({}, init, { headers })).then(
          (res) => {
            record.outcome = 'fulfilled';
            record.status = res.status;
            record.endedAt = performance.now();
            record.endedAtEpoch = Date.now();
            record.atResponse = snapshot();
            return res;
          },
          (err) => {
            record.outcome = 'rejected';
            record.error = err && err.name;
            record.endedAt = performance.now();
            record.endedAtEpoch = Date.now();
            throw err;
          }
        );
      };
    })();`,
  });
  await send("Page.addScriptToEvaluateOnNewDocument", {
    // What the page itself has asked for and has not yet had: a request counts from the fetch
    // until its answer has arrived, and again while its body is being read. Every refresh of
    // the inspector redraws its engine line and its body; that is what counts a refresh here,
    // from the page's own side.
    source: `(() => {
      window.__fetchStarted = 0;
      window.__fetchPending = 0;
      const tracked = window.fetch;
      window.fetch = function (input, init) {
        window.__fetchStarted += 1;
        window.__fetchPending += 1;
        return tracked.call(this, input, init).then((res) => {
          window.__fetchPending -= 1;
          for (const name of ["json", "text"]) {
            const real = res[name].bind(res);
            res[name] = () => { window.__fetchPending += 1; return real().finally(() => { window.__fetchPending -= 1; }); };
          }
          // A body read as a stream (the status bar's metrics text is one) is pending from the
          // reader it is read with until that reader is done, cancelled or released.
          const body = res.body;
          if (body !== null && typeof body.getReader === "function") {
            const realGetReader = body.getReader.bind(body);
            body.getReader = (...args) => {
              const reader = realGetReader(...args);
              const realRead = reader.read.bind(reader);
              const realCancel = reader.cancel.bind(reader);
              const realRelease = reader.releaseLock.bind(reader);
              let open = true;
              window.__fetchPending += 1;
              const settle = () => { if (open) { open = false; window.__fetchPending -= 1; } };
              reader.read = (...readArgs) => realRead(...readArgs).then((chunk) => { if (chunk.done) settle(); return chunk; }, (err) => { settle(); throw err; });
              reader.cancel = (...cancelArgs) => { settle(); return realCancel(...cancelArgs); };
              reader.releaseLock = (...releaseArgs) => { settle(); return realRelease(...releaseArgs); };
              return reader;
            };
          }
          return res;
        }, (err) => { window.__fetchPending -= 1; throw err; });
      };
      window.__inspectorRefreshes = 0;
      const watch = () => {
        const panel = document.querySelector('.inspector');
        if (panel === null) { setTimeout(watch, 50); return; }
        new MutationObserver((records) => {
          for (const record of records) {
            if (record.type !== 'childList') continue;
            const target = record.target;
            if (target instanceof Element && (target.classList.contains('inspector-line') || target.classList.contains('inspector-body'))) window.__inspectorRefreshes += 1;
          }
        }).observe(panel, { childList: true, subtree: true });
      };
      watch();
    })();`,
  });
  await send("Page.navigate", { url: BASE + "/" });
  await waitFor(() => evaluate("!!document.querySelector('#composer-input')"), "composer");

  // Telemetry strip, model context option, inline param bar, and dockable inspector.
  await waitFor(() => evaluate("document.querySelector('#model-picker').value === 'fake' && !document.querySelector('#model-picker').disabled"), "chat model ready");
  check("model picker includes context limit", await evaluate("document.querySelector('#model-picker option')?.textContent.includes('4,096 ctx') || document.querySelector('#model-picker option')?.textContent.includes('4.1k ctx')"));
  check("telemetry strip shows GPU-wide VRAM and prefix hit rate", await evaluate(`(() => {
    const strip = document.querySelector('#telemetry-strip');
    return strip && !strip.hidden && strip.textContent.includes('GPU VRAM 1.0 GiB / 8.0 GiB') && strip.textContent.includes('Prefix 75%');
  })()`));
  check("inline param bar shows authoritative model default temperature and cycles thinking", await evaluate(`(() => {
    const chips = [...document.querySelectorAll('.param-chip')];
    const hasTemp = chips.some(c => c.textContent === 'Temp: default (0.6)');
    const think = chips.find(c => c.textContent === 'Thinking: default');
    if (!hasTemp || !think) return false;
    think.click();
    return [...document.querySelectorAll('.param-chip')].some(c => c.textContent === 'Thinking: on');
  })()`));
  check("shell inspector opens from the toolbar, gates sample trace off, and closes", await evaluate(`(() => {
    const btn = document.querySelector('#drawer-button');
    btn.click();
    const opened = document.querySelector('#app').classList.contains('inspector-open') && document.querySelector('.inspector').classList.contains('open');
    const sampling = !document.querySelector('#inspector-pane-sampling').hidden && document.querySelector('#inspector-pane-request').hidden;
    const traceDisabled = document.querySelector('#drawer-record-trace')?.disabled === true;
    btn.click();
    const closed = !document.querySelector('#app').classList.contains('inspector-open') && !document.querySelector('.inspector').classList.contains('open');
    return opened && sampling && traceDisabled && closed;
  })()`));
  check("opening the panel moves the focus into it with the default settings", await evaluate(`(() => {
    const btn = document.querySelector('#drawer-button');
    btn.click();
    const inside = document.querySelector('.inspector').contains(document.activeElement);
    btn.click();
    return inside;
  })()`));
  await evaluate("(() => { const i = document.querySelector('#composer-input'); i.focus(); i.value = 'hello'; i.dispatchEvent(new Event('input', {bubbles: true})); return true; })()");
  await waitFor(() => evaluate("!document.querySelector('#send-button').disabled"), "chat send ready");
  await evaluate("document.querySelector('#send-button').click(); true");
  await waitFor(() => evaluate("!!document.querySelector('.code-block')"), "code box");
  check("streaming code box renders", true);
  check("syntax highlight spans", await evaluate("document.querySelectorAll('.code-block .tok-keyword').length >= 1"));
  check("code copy button", await evaluate("!!document.querySelector('.code-block .code-copy')"));
  check("message copy action", await evaluate("[...document.querySelectorAll('.msg-copy')].some(b => b.textContent === 'Copy')"));
  check("regenerate action", await evaluate("[...document.querySelectorAll('.msg-copy')].some(b => b.textContent === 'Regenerate')"));

  // A reply's request is not looked up. The server's request log does not say which reply a
  // request belongs to, and the server numbers its requests from one each time it starts, so
  // no sweep this page can make says which request a reply's id names now.
  const inspectButtons = "[...document.querySelectorAll('.msg-copy')].filter((b) => b.textContent === 'Inspect request')";
  const clickInspect = (which) => `(() => {
    const all = ${inspectButtons};
    const index = ${which} < 0 ? all.length + ${which} : ${which};
    if (index < 0) throw new Error('no Inspect request button: ' + [...document.querySelectorAll('.msg-copy')].map((b) => b.textContent).join('|'));
    all[index].click();
  })();`;
  const requestState = `({ value: window.__chosen('inspector-request'), pane: document.querySelector('#inspector-pane-request').textContent, phases: document.querySelector('#inspector-pane-request .lifecycle-phases') !== null })`;
  const replyNote = "The server's request log does not say which reply a request belongs to";
  const unresolved = (r) => r.value === '' && !r.phases && r.pane.includes(replyNote);
  const sendMessage = async (text) => {
    await evaluate(`(() => { const i = document.querySelector('#composer-input'); i.focus(); i.value = ${JSON.stringify(text)}; i.dispatchEvent(new Event('input', {bubbles: true})); return true; })()`);
    await waitFor(() => evaluate("!document.querySelector('#send-button').disabled"), "chat send ready");
    await evaluate("document.querySelector('#send-button').click(); true");
  };
  const chunk = (obj) => "data: " + JSON.stringify(obj) + "\n\n";
  const feed = (text) => evaluate(`(() => { window.__chatStream.enqueue(new TextEncoder().encode(${JSON.stringify(text)})); return true; })()`);
  const closeStream = () => evaluate("(() => { window.__chatStream.close(); window.__chatStream = null; return true; })()");
  // One stream of the run by its order of creation, for the checks that keep two open at once.
  const feedStream = (index, text) => evaluate(`(() => { window.__chatStreams[${index}].enqueue(new TextEncoder().encode(${JSON.stringify(text)})); return true; })()`);
  const closeStreamAt = (index) => evaluate(`(() => { window.__chatStreams[${index}].close(); return true; })()`);
  const shownText = "[...document.querySelectorAll('.msg-assistant .msg-text')].map((host) => host.textContent).join('')";
  const openChat = (title) => evaluate(`(() => { const b = [...document.querySelectorAll('.chat-open')].find((x) => x.textContent.startsWith(${JSON.stringify(title)})); if (b === undefined) return false; b.click(); return true; })()`);
  const streamReply = async (text, id) => {
    // The controller of the previous reply is gone before this one is asked for, and the wait
    // is on a new stream, so the reply is never fed into a closed stream.
    await evaluate("window.__fakeChat = true; window.__chatStream = null; true");
    const streamsBefore = await evaluate("window.__chatGen");
    await sendMessage(text);
    await waitFor(() => evaluate(`window.__chatGen > ${streamsBefore} && window.__chatStream !== null`), "the reply's stream is open", 10000);
    await feed(chunk({ id, created: createdSecond / 1000, choices: [{ delta: { content: text } }] }));
    await feed(chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } }) + "data: [DONE]\n\n");
    await closeStream();
    // The box is empty once a reply is under way, so the send button stays disabled: what
    // tells the stream has ended is the button going back from Stop to Send.
    await waitFor(() => evaluate("document.querySelector('#send-button').getAttribute('aria-label') === 'Send'"), "the reply has ended", 10000);
    await evaluate("window.__fakeChat = false; true");
  };

  const firstReply = await evaluate(`(() => { ${clickInspect(0)} return ${requestState}; })()`);
  check("a reply's request is not looked up: nothing is selected, and the panel says why",
    unresolved(firstReply) && firstReply.pane.includes('Choose a request to see its lifecycle'));

  // The server's ring lists a request under the second reply's id; the reply is still not
  // resolved to it.
  await streamReply("Second reply.", CHAT2_ID);
  chatRow = 6;
  await waitFor(() => evaluate(`window.__rows('inspector-request').includes('${CHAT2_ID}')`), "the board lists a request under the reply's id", 20000);
  const secondReply = await evaluate(`(() => { ${clickInspect(-1)} return ${requestState}; })()`);
  check("a reply whose id the server's ring lists a request under is not resolved to it", unresolved(secondReply));

  // A restarted server hands out the same id again, and a reply's creation time is in whole
  // seconds: two replies can share both. Nothing is recorded about either that the other
  // could take for its own.
  await streamReply("Third reply, same id and second.", CHAT2_ID);
  const earlierReply = await evaluate(`(() => { ${clickInspect(-2)} return ${requestState}; })()`);
  const laterReply = await evaluate(`(() => { ${clickInspect(-1)} return ${requestState}; })()`);
  check("two replies with the same server id and creation second are both left unresolved", unresolved(earlierReply) && unresolved(laterReply));

  chatRow = 0;
  // Start the rest of the run from a clean board: the server's active row gets another start
  // time, which the board treats as a restart and drops everything it retained for it.
  liveStartedAt = now + 1;
  const keptReplyRows = await waitFor(
    () => evaluate(`!window.__rows('inspector-request').includes('${CHAT2_ID}')`),
    "the board drops what the reply section retained", 20000
  ).then(() => false, () => true);
  liveStartedAt = now;
  const pollsAfterReply = recentPoll;
  await waitFor(() => recentPoll >= pollsAfterReply + 2, "two sweeps after the restart", 20000);
  check("a server row that returns with another start time drops what the board retained for it", !keptReplyRows);
  chatRow = 0;
  await evaluate("document.querySelector('.inspector-head .btn-icon').click(); true");

  // Status bar: off until it is turned on; then facts from /metrics, the
  // range selector, diagnostics, the coverage rules, and the saved toggle.
  check("the status bar is off until it is turned on", await evaluate(
    "document.querySelector('#status-bar').hidden === true && document.querySelector('#status-bar-toggle').getAttribute('aria-pressed') === 'false' && JSON.parse(localStorage.getItem('fifi-settings')).statusBar !== true"
  ));
  await evaluate(`document.querySelector('#status-bar-toggle').click(); true`);
  check("the sidebar toggle turns the status bar on and saves the choice", await evaluate(
    "document.querySelector('#status-bar').hidden === false && document.querySelector('#status-bar-toggle').getAttribute('aria-pressed') === 'true' && JSON.parse(localStorage.getItem('fifi-settings')).statusBar === true"
  ));
  await waitFor(() => evaluate("document.querySelectorAll('.status-fact').length === 5"), "status bar facts");
  check("status bar shows decode, prefill, queue, admission and power", await evaluate(`(() => {
    const ids = [...document.querySelectorAll('.status-fact')].map(b => b.dataset.fact);
    return ['decode', 'prefill', 'queue', 'admission', 'power'].every(id => ids.includes(id));
  })()`));
  check("queue fact sums both engines", await evaluate(
    "document.querySelector('.status-fact[data-fact=\"queue\"] .status-fact-value').textContent === '3 live · 1 queued'"
  ));
  check("power fact sums both GPUs", await evaluate(
    "document.querySelector('.status-fact[data-fact=\"power\"] .status-fact-value').textContent === '200 W'"
  ));
  check("status bar is a labelled region and every fact has an accessible name", await evaluate(`(() => {
    const bar = document.querySelector('#status-bar');
    if (bar.getAttribute('role') !== 'region' || !bar.getAttribute('aria-label')) return false;
    const facts = [...bar.querySelectorAll('.status-fact')];
    return facts.length === 5 && facts.every(b => (b.getAttribute('aria-label') || '').includes('Open Monitor') && b.title.length > 0);
  })()`));
  check("range selector is a labelled group with one pressed option", await evaluate(`(() => {
    const group = document.querySelector('.status-range');
    const buttons = [...group.querySelectorAll('button')];
    return group.getAttribute('role') === 'group' && group.getAttribute('aria-label') === 'Trend range'
      && buttons.length === 3 && buttons.filter(b => b.getAttribute('aria-pressed') === 'true').length === 1;
  })()`));
  await waitFor(() => evaluate("document.querySelector('.status-fact[data-fact=\"decode\"] .status-fact-value').textContent !== '—'"), "decode rate");
  check("decode rate renders once two scrapes exist", await evaluate(
    "document.querySelector('.status-fact[data-fact=\"decode\"] .status-fact-value').textContent.endsWith('tok/s')"
  ));
  await evaluate(`document.querySelector('.status-range button[data-range="2m"]').click(); true`);
  check("range selector marks the chosen range and saves it", await evaluate(`(() => {
    const pressed = document.querySelector('.status-range button[data-range="2m"]').getAttribute('aria-pressed') === 'true';
    return pressed && JSON.parse(localStorage.getItem('fifi-settings')).statusRange === '2m';
  })()`));
  await evaluate(`document.querySelector('.status-range button[data-range="10m"]').click(); true`);

  check("the diagnostics panel is filled as it opens", await evaluate(`(() => {
    document.querySelector('.status-diag-toggle').click();
    return !document.querySelector('#status-diag').hidden && document.querySelector('#status-diag').textContent.includes('Retained history');
  })()`));
  check("diagnostics panel reports the pipeline's own cost", await evaluate(`(() => {
    const text = document.querySelector('#status-diag').textContent;
    return ['State', 'Poll interval', 'Scrapes', 'Fetch', 'Parse', 'Store update', 'View model + render', 'Freshness tick', 'Retained history', 'Page JS heap', 'Status bar DOM']
      .every(label => text.includes(label))
      && document.querySelector('.status-diag-toggle').getAttribute('aria-expanded') === 'true';
  })()`));
  const diag = JSON.parse(await evaluate("JSON.stringify(window.__fifiMetricsDiagnostics())"));
  check("diagnostics snapshot is bounded and numeric",
    diag.retainedSeries > 0 && diag.retainedSeries <= 256 && diag.storeBytes > 0 && diag.scrapes >= 1
      && diag.statusBarNodes > 0 && diag.intervalMs === 5000 && diag.state === "live"
      && diag.tick.count > 0 && diag.goneSeries === 0 && diag.droppedSeries === 0,
    JSON.stringify(diag));
  await evaluate(`(() => {
    const toggle = document.querySelector('.status-diag-toggle');
    toggle.focus();
    toggle.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    return true;
  })()`);
  check("Escape closes the diagnostics panel", await evaluate(
    "document.querySelector('#status-diag').hidden && document.querySelector('.status-diag-toggle').getAttribute('aria-expanded') === 'false'"
  ));

  await waitFor(() => evaluate("document.querySelector('.status-fact[data-fact=\"decode\"]').title.includes('counter reset')"), "counter reset noted", 30000);
  check("a counter reset is reported in the decode fact", await evaluate(
    "document.querySelector('.status-fact[data-fact=\"decode\"] .status-fact-value').textContent.endsWith('tok/s')"
  ));

  // Coverage: one engine stops reporting live jobs.
  metricsDropEngine = true;
  await waitFor(() => evaluate("document.querySelector('.status-fact[data-fact=\"queue\"] .status-fact-value').textContent === '— live · 1 queued'"), "queue unknown while an engine is missing", 20000);
  check("a missing engine makes the total unknown, not partial", await evaluate(`(() => {
    const fact = document.querySelector('.status-fact[data-fact="queue"]');
    return fact.dataset.tone === 'warn' && fact.title.includes('1 series without a current sample');
  })()`));
  metricsDropEngine = false;
  await waitFor(() => evaluate("document.querySelector('.status-fact[data-fact=\"queue\"] .status-fact-value').textContent === '3 live · 1 queued'"), "queue total restored", 20000);
  check("the total returns once every engine reports again", true);

  // Interruption: switching the bar off and on must not show old figures.
  await evaluate(`document.querySelector('#status-bar-toggle').click(); true`);
  check("sidebar toggle hides the status bar and saves the choice", await evaluate(
    "document.querySelector('#status-bar').hidden === true && JSON.parse(localStorage.getItem('fifi-settings')).statusBar === false"
  ));
  // The first scrape after the bar is switched on is held, so that the look at the bar cannot
  // race a scrape that has already answered.
  metricsHold = true;
  await evaluate(`document.querySelector('#status-bar-toggle').click(); true`);
  check("switching the bar on shows no figure from before the interruption", await evaluate(`(() => {
    const values = [...document.querySelectorAll('.status-fact-value')].map(n => n.textContent);
    // The queue fact reads "— live · — queued"; no value carries a number.
    return values.length === 5 && values.every(v => v.includes('—') && !/\\d/.test(v));
  })()`));
  metricsHold = false;
  for (const held of heldReplies.splice(0)) held.release();
  await waitFor(() => evaluate("document.querySelector('.status-fact[data-fact=\"decode\"] .status-fact-value').textContent.endsWith('tok/s')"), "decode rate after the interruption", 30000);
  check("rates resume from a new baseline", true);

  // A refused key stops the poll for good: no figure stays, and nothing
  // retries on a timer.
  metricsRefuse = true;
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'unauthorized'"), "metrics unauthorized", 20000);
  check("a refused key is reported without stale figures", await evaluate(`(() => {
    const values = [...document.querySelectorAll('.status-fact-value')].map(n => n.textContent);
    const retry = document.querySelector('.status-retry');
    return document.querySelector('.status-state').textContent.startsWith('Metrics need the API key')
      && values.length === 5 && values.every(v => v.includes('—') && !/\\d/.test(v))
      && [...document.querySelectorAll('.status-fact')].every(b => b.title.includes('polling stopped'))
      && retry !== null && retry.hidden === false;
  })()`));
  // Counted at the request, not at the scrape: a retry that was refused again would leave
  // the scrape count alone and would still be a retry. The page's own count of the fetches it
  // started is read together with the state, so a retry that has not reached the harness yet
  // counts too; the harness's own count of the interceptions for fetches started since then
  // is the independent cross-check.
  const fetchesAtRefusal = await evaluate("window.__metricsProbe.fetches.length");
  await sleep(12000);
  const stopped = JSON.parse(await evaluate(`(() => { const p = window.__metricsProbe; return JSON.stringify({ fetches: p.fetches.length, state: document.querySelector('#status-bar').dataset.state }); })()`));
  // A second round trip, so a retry intercepted while that was read is counted as well.
  await evaluate("true");
  check("a stopped poll is not retried on a timer",
    stopped.state === 'unauthorized' && stopped.fetches === fetchesAtRefusal
      && interceptionsSince(fetchesAtRefusal) === 0);
  metricsRefuse = false;
  await evaluate(`document.querySelector('.status-retry').click(); true`);
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "metrics recovered by Retry", 20000);
  check("Retry starts the poll again and hides itself", await evaluate("document.querySelector('.status-retry').hidden === true"));

  // The server counts tokens when a request finishes, so the facts say so.
  check("token facts are labelled as completed-request rates", await evaluate(`(() => {
    const decode = document.querySelector('.status-fact[data-fact="decode"]');
    const prefill = document.querySelector('.status-fact[data-fact="prefill"]');
    return decode.querySelector('.status-fact-label').textContent === 'Completed decode'
      && prefill.querySelector('.status-fact-label').textContent === 'Completed prefill'
      && decode.title.includes('counted when a request finishes')
      && prefill.title.includes('counted when a request finishes');
  })()`));

  // A failed scrape ends the current readings at once.
  metricsFail = true;
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'interrupted'"), "metrics interrupted", 20000);
  check("a failed scrape is reported as interrupted, with no figure left", await evaluate(`(() => {
    const values = [...document.querySelectorAll('.status-fact-value')].map(n => n.textContent);
    return document.querySelector('.status-state').textContent.startsWith('Interrupted')
      && values.length === 5 && values.every(v => v.includes('—') && !/\\d/.test(v));
  })()`));
  metricsFail = false;
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "metrics recovered after a failure", 20000);
  check("the bar recovers by itself after a transient failure", true);

  // A scrape that was already on its way when the tab is hidden is abandoned, so it is not
  // ingested as an observation after the interruption.
  const hide = `(() => { Object.defineProperty(document, 'hidden', { get: () => true, configurable: true }); document.dispatchEvent(new Event('visibilitychange')); return true; })()`;
  // The flag marks the first fetch after the return; the fetch itself clears it, and
  // endReturn clears it when a step that returned is over.
  const show = `(() => { Object.defineProperty(document, 'hidden', { get: () => false, configurable: true }); window.__metricsProbe.returnPending = true; document.dispatchEvent(new Event('visibilitychange')); return true; })()`;
  const endReturn = `(() => { window.__metricsProbe.returnPending = false; return true; })()`;
  const probeCounts = `(() => { const p = window.__metricsProbe; const d = window.__fifiMetricsDiagnostics(); return JSON.stringify({ fetches: p.fetches.length, requests: p.requests.length, pending: p.fetches.filter((f) => f.outcome === 'pending').length, scrapes: d.scrapes, failures: d.failures, finished: d.finished, scheduled: p.schedule.size > 0, states: p.states.length, returns: p.returns.length, returnRequests: p.returns.length > 0 ? p.returns[p.returns.length - 1].requests : null, domEvents: p.domEvents.length }); })()`;
  // Nothing in flight: every request the poller has started has made its one fetch and has
  // been fully processed, and for two consecutive looks nothing has started or reached the
  // harness. The page's fetch count and the harness's interception count are not required
  // to be equal: a request abandoned before the harness saw it never arrives.
  let idleSeen = { fetches: -1, finished: -1, intercepted: -1, held: -1 };
  const idle = async () => {
    const counts = JSON.parse(await evaluate(probeCounts));
    const settled = counts.fetches === counts.finished && counts.requests === counts.fetches && counts.pending === 0
      && counts.fetches === idleSeen.fetches && counts.finished === idleSeen.finished
      && metricsRequests === idleSeen.intercepted && heldReplies.length === idleSeen.held;
    idleSeen = { fetches: counts.fetches, finished: counts.finished, intercepted: metricsRequests, held: heldReplies.length };
    lastIdle = JSON.stringify(counts) + " intercepted=" + metricsRequests;
    return settled;
  };
  await waitFor(idle, "no scrape in flight", 20000);
  // The hold is armed before the request to park is chosen, so that the parked request is known
  // to have been held from its start: a poll that started between an idle look and the hold
  // would have been answered normally and could never be the parked request. The count of
  // fetches is read after the hold is armed. A request that was already in flight then is
  // answered at once whenever its reply is parked, so that it settles and the poll this step
  // parks can start.
  metricsHold = true;
  const fetchesBeforePark = JSON.parse(await evaluate(probeCounts)).fetches;
  await waitFor(() => {
    for (const older of heldReplies.filter((r) => r.pageRequest !== null && Number(r.pageRequest) < fetchesBeforePark)) {
      older.release();
      heldReplies.splice(heldReplies.indexOf(older), 1);
    }
    return heldReplies.some((r) => r.pageRequest === String(fetchesBeforePark));
  }, "a scrape in flight", 20000);
  const parkedAtHide = parkedSince(fetchesBeforePark);
  const beforeHide = JSON.parse(await evaluate(probeCounts));
  const hiddenRequest = beforeHide.requests - 1;
  // The request is looked at and the tab is hidden in one page evaluation, so that it cannot
  // end in between.
  const atHide = JSON.parse(await evaluate(`(() => {
    const p = window.__metricsProbe;
    const record = p.fetches[${beforeHide.fetches - 1}];
    const before = { fetches: p.fetches.length, requests: p.requests.length, pending: record === undefined ? null : record.outcome === 'pending', request: record === undefined ? null : record.request, deadlineHeld: record !== undefined && record.deadline !== null, deadlineFired: record === undefined || record.deadline === null ? null : record.deadline.fired };
    ${hide};
    return JSON.stringify(before);
  })()`));
  metricsHold = false;
  // Released while the tab is still hidden. An implementation that abandons the request has
  // nothing left to read; one that lets the answer through must drop it.
  takeParked(String(beforeHide.fetches - 1)).release();
  await waitFor(() => evaluate(`window.__metricsProbe.settled.some((e) => e.index === ${hiddenRequest})`), "the parked scrape has been fully processed", 20000);
  const afterHide = JSON.parse(await evaluate(`(() => { const p = window.__metricsProbe; const d = window.__fifiMetricsDiagnostics(); const record = p.fetches[${beforeHide.fetches - 1}]; const settled = p.settled.find((e) => e.index === ${hiddenRequest}); return JSON.stringify({ fetches: p.fetches.length, requests: p.requests.length, pending: p.fetches.filter((f) => f.outcome === 'pending').length, outcome: record === undefined ? null : record.outcome, deadlineHeld: record !== undefined && record.deadline !== null, deadlineFired: record === undefined || record.deadline === null ? null : record.deadline.fired, settledOutcome: settled.outcome, settledState: settled.state, scrapes: d.scrapes, failures: d.failures, finished: d.finished, scheduled: p.schedule.size > 0 }); })()`));
  check("the parked scrape is the only request in flight, with its deadline held, when the tab is hidden",
    beforeHide.pending === 1 && beforeHide.fetches === beforeHide.finished + 1 && beforeHide.requests === beforeHide.fetches
      && beforeHide.fetches === fetchesBeforePark + 1 && interceptionsSince(fetchesBeforePark) === 1 && parkedAtHide === 1
      && atHide.fetches === beforeHide.fetches && atHide.requests === beforeHide.requests
      && atHide.pending === true && atHide.request === hiddenRequest
      && atHide.deadlineHeld === true && atHide.deadlineFired === false);
  check("a scrape in flight when the tab is hidden is abandoned, not ingested",
    afterHide.fetches === beforeHide.fetches && afterHide.requests === beforeHide.requests && afterHide.pending === 0
      && afterHide.outcome !== 'pending' && afterHide.outcome !== null
      && afterHide.settledOutcome === 'dropped' && afterHide.settledState === 'interrupted'
      && afterHide.scrapes === beforeHide.scrapes && afterHide.failures === beforeHide.failures
      && afterHide.finished === beforeHide.finished + 1
      && afterHide.deadlineHeld === true && afterHide.deadlineFired === false && afterHide.scheduled === false);
  // A hidden tab starts no scrape of its own and has no poll scheduled, so the request that
  // follows its return is the one the return asks for.
  await sleep(6500);
  check("a hidden tab starts no scrape on its own and schedules no poll", await evaluate(
    `(() => { const p = window.__metricsProbe; const d = window.__fifiMetricsDiagnostics(); return p.fetches.length === ${afterHide.fetches} && p.requests.length === ${afterHide.requests} && d.finished === ${afterHide.finished} && document.querySelector('#status-bar').dataset.state === 'interrupted' && p.schedule.size === 0; })()`
  ));
  await evaluate(show);
  await waitFor(() => evaluate(`window.__fifiMetricsDiagnostics().scrapes > ${beforeHide.scrapes}`), "scrape after returning to the tab", 20000);
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "live after returning", 20000);
  check("returning to the tab scrapes again", true);
  await evaluate(endReturn);

  // Hiding repaints at once: the readings on screen are not left to look live.
  const interruptedWithNoFigure = `(() => {
    const values = [...document.querySelectorAll('.status-fact-value')].map((n) => n.textContent);
    return document.querySelector('#status-bar').dataset.state === 'interrupted'
      && values.length === 5 && values.every((v) => v.includes('—') && !/\\d/.test(v));
  })()`;
  await evaluate(hide);
  check("hiding the tab ends the current readings at once", await evaluate(interruptedWithNoFigure));

  // Returning starts a scrape. The step starts from a genuinely hidden tab with no poll
  // scheduled, so the request that follows is the one the return asks for: the pipeline
  // reports that request's reason. The harness parks its answer, the bar is inspected while
  // the request is pending, and the page records what it showed when the request was made
  // and when the response arrived (before the application can read it). The probe holds this
  // request's deadline, and the checks assert that it was held, never fired, and cancelled
  // by the poller. The parked reply is then released with a mark of its own, and the
  // pipeline's own report of the request's end is read: it must be this request that made
  // the bar live again. Nothing is retried: a request the harness never saw is a failure.
  await evaluate(hide);
  await waitFor(idle, "no scrape in flight", 20000);
  const beforeReturn = JSON.parse(await evaluate(probeCounts));
  const fetchesBeforeReturn = beforeReturn.fetches;
  const returnRequest = beforeReturn.requests;
  const returnTag = String(fetchesBeforeReturn);
  check("no poll is scheduled while the tab is hidden", beforeReturn.scheduled === false);
  await evaluate(`(() => { const p = window.__metricsProbe; p.captured = null; p.live = (capture) => { p.captured = capture; }; return true; })()`);
  metricsHold = true;
  markParkedReply = true;
  await evaluate(show);
  // The answer to the return's fetch is held; a request the harness never sees is a failure.
  await waitFor(() => heldReplies.some((r) => r.pageRequest === returnTag), "the return scrape is held", 20000);
  await sleep(300);
  const held = JSON.parse(await evaluate(`(() => {
    const p = window.__metricsProbe;
    const record = p.fetches[${fetchesBeforeReturn}];
    const values = [...document.querySelectorAll('.status-fact-value')].map((n) => n.textContent);
    const d = window.__fifiMetricsDiagnostics();
    return JSON.stringify({
      fetches: p.fetches.length,
      requests: p.requests.length,
      made: record !== undefined,
      sameOrigin: record !== undefined && record.url === new URL('/metrics', location.href).href,
      request: record === undefined ? null : record.request,
      reason: record === undefined || record.request === null ? null : p.requests[record.request].reason,
      afterReturn: record === undefined ? null : record.afterReturn,
      pending: record === undefined ? null : record.outcome === 'pending',
      deadlineHeld: record !== undefined && record.deadline !== null,
      deadlineFired: record === undefined || record.deadline === null ? null : record.deadline.fired,
      state: document.querySelector('#status-bar').dataset.state,
      noFigure: values.length === 5 && values.every((v) => v.includes('—') && !/\\d/.test(v)),
      // Every state the bar has been put in since the return, with what it showed.
      statesSince: p.states.length - ${beforeReturn.states},
      statesOk: p.states.slice(${beforeReturn.states}).every((s) => s.state === 'interrupted' && s.dom.state === 'interrupted' && s.dom.noFigure === true && typeof s.dom.label === 'string' && s.dom.label.startsWith('Interrupted')),
      // The same for what changed in the page itself, and for the handler that ran on return.
      domOk: p.domEvents.slice(${beforeReturn.domEvents}).every((e) => e.states.every((s) => s === 'interrupted') && e.figures.every((t) => typeof t === 'string' && t.includes('—') && !/\\d/.test(t)) && e.labels.every((t) => typeof t === 'string' && t.startsWith('Interrupted'))),
      returns: p.returns.length - ${beforeReturn.returns},
      returnRequests: p.returns.length > ${beforeReturn.returns} ? p.returns[p.returns.length - 1].requests : null,
      scrapes: d.scrapes,
      finished: d.finished,
    });
  })()`));
  const parkedAtReturn = parkedSince(fetchesBeforeReturn);
  const interceptedAtReturn = interceptionsSince(fetchesBeforeReturn);
  // The request is the first one started after the handler ran for the tab's return; how the
  // handler got it started is its own business.
  const heldOk = interceptedAtReturn === 1 && parkedAtReturn === 1
    && held.returns === 1 && held.returnRequests === beforeReturn.requests && held.domOk === true
    && held.made && held.fetches === fetchesBeforeReturn + 1 && held.requests === returnRequest + 1
    && held.sameOrigin === true && held.request === returnRequest
    && held.afterReturn === true && held.pending === true
    && held.deadlineHeld === true && held.deadlineFired === false;
  check("returning to the tab requests a scrape that is still held", heldOk,
    !held.made ? "no /metrics request was made after the tab returned" : JSON.stringify(held));
  check("no figure is shown while the return scrape is held",
    held.state === 'interrupted' && held.noFigure && held.statesOk === true && held.statesSince >= 1
      && held.domOk === true
      && held.scrapes === beforeReturn.scrapes && held.finished === beforeReturn.finished,
    JSON.stringify(held));
  const endAttempt = async () => {
    metricsHold = false;
    markParkedReply = false;
    releaseHeld();
    await evaluate(endReturn);
  };
  if (!heldOk) {
    await endAttempt();
  } else {
    // Every change to the bar in the page since the return, up to the moment the reply is released.
    const holdDom = JSON.parse(await evaluate(`(() => { const p = window.__metricsProbe; return JSON.stringify(p.domEvents.slice(${beforeReturn.domEvents}).every((e) => e.states.every((s) => s === 'interrupted') && e.figures.every((t) => typeof t === 'string' && t.includes('—') && !/\\d/.test(t)) && e.labels.every((t) => typeof t === 'string' && t.startsWith('Interrupted')))); })()`));
    const parkedReply = takeParked(returnTag);
    metricsHold = false;
    parkedReply.release();
    markParkedReply = false;
    await waitFor(() => evaluate("window.__metricsProbe.captured !== null"), "the bar becomes live again", 20000);
    const landed = JSON.parse(await evaluate(`(() => {
      const p = window.__metricsProbe;
      const record = p.fetches[${fetchesBeforeReturn}];
      const settled = p.settled.find((e) => e.index === ${returnRequest});
      return JSON.stringify({
        captured: p.captured,
        outcome: record.outcome,
        status: record.status,
        atStart: record.atStart,
        atResponse: record.atResponse,
        deadlineFired: record.deadline === null ? null : record.deadline.fired,
        deadlineCancelled: record.deadline === null ? null : record.deadline.cancelled,
        settledOutcome: settled === undefined ? null : settled.outcome,
        settledState: settled === undefined ? null : settled.state,
        // Every state from the return up to the one that made the bar live again, and that one.
        holdStatesOk: p.states.slice(${beforeReturn.states}, p.captured.stateIndex).every((s) => s.state === 'interrupted' && s.dom.state === 'interrupted' && s.dom.noFigure === true && typeof s.dom.label === 'string' && s.dom.label.startsWith('Interrupted')),
        finalRender: p.states[p.captured.stateIndex],
        finalIndex: p.captured.stateIndex,
      });
    })()`));
    check("the page showed nothing from before the interruption while the answer was held",
      landed.atStart.state === 'interrupted' && landed.atStart.noFigure
        && landed.atStart.scrapes === beforeReturn.scrapes
        && landed.atResponse.state === 'interrupted' && landed.atResponse.noFigure
        && landed.atResponse.scrapes === beforeReturn.scrapes
        && landed.atResponse.finished === beforeReturn.finished
        && landed.holdStatesOk === true && landed.finalIndex > beforeReturn.states && holdDom === true
        && landed.finalRender.state === 'live' && landed.finalRender.dom.state === 'live'
        && typeof landed.finalRender.dom.label === 'string' && landed.finalRender.dom.label.startsWith('Live'),
      JSON.stringify(landed));
    check("the released scrape is the one that makes the bar live again",
      landed.captured.index === returnRequest && landed.captured.outcome === 'ingested'
        && landed.captured.state === 'live' && landed.captured.dom.power === '212 W'
        && landed.captured.dom.state === 'live' && landed.captured.dom.noFigure === false
        && typeof landed.captured.dom.label === 'string' && landed.captured.dom.label.startsWith('Live')
        && landed.captured.fetches === fetchesBeforeReturn + 1
        && landed.captured.scrapes === beforeReturn.scrapes + 1
        && landed.captured.finished === beforeReturn.finished + 1
        && landed.outcome === 'fulfilled' && landed.status === 200
        && landed.settledOutcome === 'ingested' && landed.settledState === 'live'
        && landed.deadlineFired === false && landed.deadlineCancelled === true);
    await evaluate(endReturn);
  }

  // The real deadline still exists: with the control off for one request, a return scrape
  // whose answer is held past four seconds ends as a timeout. The tab is hidden first, with
  // no poll scheduled, so the return's request is the next one and nothing else can start.
  // What is read is the pipeline's own report of that request's end.
  //
  // Nothing here is asserted from a round trip made after the request was made: how many
  // replies are parked is taken when the selected reply is intercepted, and the page's counts
  // are the ones the fetch kept at the moment it was made and the ones the pipeline reported
  // when the request ended. The one thing the harness must do in time is hold the answer. If
  // the request reached its real deadline before the browser delivered the request to the
  // harness, the scenario was not set up: that is not a result, and it is set up again. Any
  // other ending before the answer is held is a failure.
  const readDeadline = (before) => `(() => { const p = window.__metricsProbe; const record = p.fetches[${before.fetches}]; const settled = p.settled.find((e) => e.index === ${before.requests}); const request = record === undefined || record.request === null ? null : p.requests[record.request]; return JSON.stringify({ found: record !== undefined && settled !== undefined, startCounts: record === undefined ? null : record.startCounts, startedAtEpoch: record === undefined ? null : record.startedAtEpoch, endedAtEpoch: record === undefined ? null : record.endedAtEpoch, fired: request === null ? null : request.deadlineFired, firedBeforeEnd: request === null || request.deadlineFiredAt === null || record.endedAt === null ? null : request.deadlineFiredAt <= record.endedAt, fetches: settled === undefined ? null : settled.fetches, requests: settled === undefined ? null : settled.requests, pending: settled === undefined ? null : settled.pending, outcome: record === undefined ? null : record.outcome, elapsed: record === undefined || record.endedAt === null || record.deadlineArmedAt === null ? null : record.endedAt - record.deadlineArmedAt, delay: record === undefined ? null : record.deadlineDelay, installMs: record === undefined || record.deadlineInstalledAt === null || record.deadlineArmedAt === null ? null : record.deadlineInstalledAt - record.deadlineArmedAt, deadlineHeld: record !== undefined && record.deadline !== null, request: record === undefined ? null : record.request, reason: record === undefined || record.request === null ? null : p.requests[record.request].reason, settledOutcome: settled === undefined ? null : settled.outcome, settledState: settled === undefined ? null : settled.state, settledDetail: settled === undefined ? null : settled.detail, scrapes: settled === undefined ? null : settled.scrapes, failures: settled === undefined ? null : settled.failures, finished: settled === undefined ? null : settled.finished }); })()`;
  const controlDeadlines = (on) => evaluate(`(() => { window.__metricsProbe.controlDeadlines = ${on}; return true; })()`);
  // The request reached its real deadline with nothing else the matter: what the pipeline
  // reported, and the counts its fetch kept at the moment it was made.
  const cleanTimeout = (after, before) => after.found && after.settledOutcome === 'failed' && after.settledDetail === 'timed out' && after.outcome === 'rejected'
    && after.delay === 4000 && after.fired === true && after.firedBeforeEnd === true && after.elapsed !== null && after.elapsed >= 3900
    && after.startCounts !== null && after.startCounts.fetches === before.fetches + 1 && after.startCounts.requests === before.requests + 1
    && after.startCounts.returns === before.returns + 1 && after.startCounts.returnRequests === before.requests;
  const inconclusive = [];
  let deadline = null;
  for (let attempt = 1; deadline === null; attempt++) {
    if (attempt > 3) throw new Error("the deadline scenario was not set up in three attempts: " + JSON.stringify(inconclusive));
    await evaluate(hide);
    await waitFor(idle, "no scrape in flight", 20000);
    const before = JSON.parse(await evaluate(probeCounts));
    const selected = String(before.fetches);
    await controlDeadlines(false);
    metricsHold = true;
    let parkedAtIntercept = -1;
    let interceptionsAtIntercept = -1;
    const deadlineParked = new Promise((resolve) => {
      onParked = () => {
        // Once, and only for the reply to the fetch this attempt means: the reply to a later
        // request is not its reply. It stays installed until the attempt is classified, so
        // that an interception which arrives after the wait below is recorded as well.
        if (parkedAtIntercept !== -1 || heldReplies.find((r) => r.pageRequest === selected) === undefined) return;
        parkedAtIntercept = parkedSince(before.fetches);
        interceptionsAtIntercept = interceptionsSince(before.fetches);
        resolve();
      };
    });
    await evaluate(show);
    const deadlineParkTimedOut = await Promise.race([deadlineParked.then(() => false), sleep(10000).then(() => true)]);
    // The request is given the time to reach its end. Whether the harness held its answer is
    // read from what the page and the harness recorded, not from when this was reached.
    const ended = await waitFor(() => evaluate(`(() => { const p = window.__metricsProbe; return p.fetches[${before.fetches}] === undefined || p.settled.some((e) => e.index === ${before.requests}); })()`), "the request reaches its end", 20000).then(() => true, () => false);
    const after = JSON.parse(await evaluate(readDeadline(before)));
    // The reply to this fetch, intercepted after the fetch was made and before it ended: the
    // harness held the answer while the request was in flight.
    const heldReply = heldReplies.find((r) => r.pageRequest === selected);
    const held = heldReply !== undefined && after.startedAtEpoch !== null && after.endedAtEpoch !== null
      && heldReply.interceptedAt >= after.startedAtEpoch && heldReply.interceptedAt < after.endedAtEpoch;
    onParked = null;
    if (!held) {
      // The harness did not hold this request's answer while the request was in flight. If the
      // request had reached its real deadline by then, or has not reached its end at all, the
      // attempt was not set up and is repeated; any other ending is a failure.
      if (!ended || (after.found && cleanTimeout(after, before))) {
        inconclusive.push({ parkTimedOut: deadlineParkTimedOut, ended, after });
        metricsHold = false;
        releaseHeld();
        await controlDeadlines(true);
        await evaluate(endReturn);
        continue;
      }
      throw new Error("the return's request ended before the harness could hold its answer: " + JSON.stringify(after));
    }
    metricsHold = false;
    const reply = takeParked(selected);
    reply.release();
    deadline = { before, selected, parkedAtIntercept, interceptionsAtIntercept, held, reply, after };
  }
  // The reply released is the one to the selected fetch, it was the only reply parked when it
  // was intercepted, and it was intercepted while that fetch was in flight. The page's counts
  // are the ones the fetch kept at the moment it was made: exactly one request and one fetch
  // since the baseline, the first after the handler ran for the return, and that fetch pending.
  // The delay of its deadline is the pipeline's own, its timer must have run before the request
  // was abandoned, and the time is counted from before the timer was installed, so a slow
  // machine can only make it longer. The unit suite pins the four seconds exactly on a
  // controlled clock.
  const { before: beforeDeadline, selected: deadlineSelected, reply: deadlineReply, parkedAtIntercept, interceptionsAtIntercept, held: deadlineHeld, after: afterTimeout } = deadline;
  check("a held answer runs into the poller's four-second deadline",
    beforeDeadline.scheduled === false && deadlineHeld === true && deadlineReply.pageRequest === deadlineSelected
      && parkedAtIntercept === 1 && interceptionsAtIntercept === 1
      && afterTimeout.found === true && afterTimeout.startCounts !== null
      && afterTimeout.startCounts.fetches === beforeDeadline.fetches + 1 && afterTimeout.startCounts.requests === beforeDeadline.requests + 1 && afterTimeout.startCounts.pending === 1
      && afterTimeout.startCounts.returns === beforeDeadline.returns + 1 && afterTimeout.startCounts.returnRequests === beforeDeadline.requests
      && afterTimeout.fetches === beforeDeadline.fetches + 1
      && afterTimeout.requests === beforeDeadline.requests + 1 && afterTimeout.pending === 0
      && afterTimeout.request === beforeDeadline.requests
      && afterTimeout.outcome === 'rejected' && afterTimeout.deadlineHeld === false
      && afterTimeout.delay === 4000 && afterTimeout.fired === true && afterTimeout.firedBeforeEnd === true
      && afterTimeout.elapsed !== null && afterTimeout.elapsed >= 3900
      && afterTimeout.settledOutcome === 'failed' && afterTimeout.settledState === 'interrupted'
      && afterTimeout.settledDetail === 'timed out'
      && afterTimeout.scrapes === beforeDeadline.scrapes && afterTimeout.failures === beforeDeadline.failures + 1
      && afterTimeout.finished === beforeDeadline.finished + 1,
    JSON.stringify({ afterTimeout, held: deadlineHeld, parkedAtIntercept, interceptionsAtIntercept, pageRequest: deadlineReply.pageRequest, selected: deadlineSelected, beforeDeadline, inconclusive: inconclusive.length }));
  await evaluate("(() => { window.__metricsProbe.controlDeadlines = true; return true; })()");
  await evaluate(endReturn);
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "the bar recovers after the timeout", 20000);

  // The diagnostics panel shows the finished-request count as it changes, including the
  // completions that repaint nothing: a refused key and an abandoned request.
  const panelCounts = `(() => { const row = [...document.querySelectorAll('#status-diag dt')].find((n) => n.textContent === 'Requests finished'); const d = window.__fifiMetricsDiagnostics(); return JSON.stringify({ shown: row === undefined ? null : row.nextElementSibling.textContent, finished: d.finished, state: document.querySelector('#status-bar').dataset.state }); })()`;
  await evaluate(`document.querySelector('.status-diag-toggle').click(); true`);
  let panel = JSON.parse(await evaluate(panelCounts));
  check("the diagnostics panel opens with the finished-request count", panel.shown === String(panel.finished));
  await waitFor(() => evaluate(`window.__fifiMetricsDiagnostics().finished > ${panel.finished}`), "a scrape completes with the panel open", 20000);
  panel = JSON.parse(await evaluate(panelCounts));
  check("the panel's finished-request count follows a completed scrape", panel.shown === String(panel.finished));

  // A refused key. The tab is hidden first, so that the next request is the one the return
  // asks for after refusal has been armed, and the panel is read when that request ends.
  await evaluate(hide);
  await waitFor(idle, "no scrape in flight", 20000);
  const beforeRefusal = JSON.parse(await evaluate(probeCounts));
  const panelBeforeRefusal = JSON.parse(await evaluate(panelCounts));
  metricsRefuse = true;
  await evaluate(show);
  await waitFor(() => evaluate(`window.__metricsProbe.settled.some((e) => e.index === ${beforeRefusal.requests})`), "the refused scrape ends with the panel open", 20000);
  const refusal = JSON.parse(await evaluate(`(() => { const p = window.__metricsProbe; const settled = p.settled.find((e) => e.index === ${beforeRefusal.requests}); const row = [...document.querySelectorAll('#status-diag dt')].find((n) => n.textContent === 'Requests finished'); return JSON.stringify({ fetches: p.fetches.length, requests: p.requests.length, settledOutcome: settled.outcome, settledState: settled.state, finished: settled.finished, shown: row === undefined ? null : row.nextElementSibling.textContent }); })()`));
  check("the panel's finished-request count follows a refused key",
    panelBeforeRefusal.shown === String(panelBeforeRefusal.finished)
      && panelBeforeRefusal.finished === beforeRefusal.finished && beforeRefusal.scheduled === false
      && refusal.fetches === beforeRefusal.fetches + 1 && refusal.requests === beforeRefusal.requests + 1
      && refusal.settledOutcome === 'failed' && refusal.settledState === 'unauthorized'
      && refusal.finished === beforeRefusal.finished + 1 && refusal.shown === String(refusal.finished));
  metricsRefuse = false;
  await evaluate(`document.querySelector('.status-retry').click(); true`);
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "metrics recovered by Retry with the panel open", 20000);

  // An abandoned request. The tab is hidden first, so that the request which follows is the
  // one the return asks for and nothing else can start before it is parked; it is then looked
  // at and the tab is hidden again in one page evaluation.
  await evaluate(hide);
  await waitFor(idle, "no scrape in flight", 20000);
  const beforeAbandon = JSON.parse(await evaluate(probeCounts));
  const abandonTag = String(beforeAbandon.fetches);
  metricsHold = true;
  await evaluate(show);
  await waitFor(() => heldReplies.some((r) => r.pageRequest === abandonTag), "a scrape in flight with the panel open", 20000);
  const parkedAtAbandon = parkedSince(beforeAbandon.fetches);
  const abandonedRequest = beforeAbandon.requests;
  const atAbandon = JSON.parse(await evaluate(`(() => {
    const p = window.__metricsProbe;
    const record = p.fetches[${beforeAbandon.fetches}];
    const row = [...document.querySelectorAll('#status-diag dt')].find((n) => n.textContent === 'Requests finished');
    const before = { fetches: p.fetches.length, requests: p.requests.length, pending: record === undefined ? null : record.outcome === 'pending', request: record === undefined ? null : record.request, deadlineHeld: record !== undefined && record.deadline !== null, deadlineFired: record === undefined || record.deadline === null ? null : record.deadline.fired, shown: row === undefined ? null : row.nextElementSibling.textContent, finished: window.__fifiMetricsDiagnostics().finished };
    ${hide};
    return JSON.stringify(before);
  })()`));
  metricsHold = false;
  takeParked(abandonTag).release();
  await waitFor(() => evaluate(`window.__metricsProbe.settled.some((e) => e.index === ${abandonedRequest})`), "the abandoned request ends with the panel open", 20000);
  const afterAbandon = JSON.parse(await evaluate(`(() => { const p = window.__metricsProbe; const record = p.fetches[${beforeAbandon.fetches}]; const settled = p.settled.find((e) => e.index === ${abandonedRequest}); const row = [...document.querySelectorAll('#status-diag dt')].find((n) => n.textContent === 'Requests finished'); return JSON.stringify({ fetches: p.fetches.length, requests: p.requests.length, ended: record !== undefined && record.outcome !== 'pending', settledOutcome: settled.outcome, settledState: settled.state, finished: settled.finished, shown: row === undefined ? null : row.nextElementSibling.textContent }); })()`));
  check("the scrape to be abandoned is in flight with its deadline held when the tab is hidden",
    atAbandon.fetches === beforeAbandon.fetches + 1 && atAbandon.requests === beforeAbandon.requests + 1
      && atAbandon.pending === true && atAbandon.request === abandonedRequest
      && atAbandon.deadlineHeld === true && atAbandon.deadlineFired === false
      && interceptionsSince(beforeAbandon.fetches) === 1 && parkedAtAbandon === 1
      && beforeAbandon.scheduled === false
      && atAbandon.shown === String(atAbandon.finished) && atAbandon.finished === beforeAbandon.finished);
  check("the panel's finished-request count follows an abandoned request",
    afterAbandon.ended === true && afterAbandon.fetches === atAbandon.fetches && afterAbandon.requests === atAbandon.requests
      && afterAbandon.settledOutcome === 'dropped' && afterAbandon.settledState === 'interrupted'
      && afterAbandon.finished === atAbandon.finished + 1 && afterAbandon.shown === String(afterAbandon.finished));
  await evaluate(show);
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "live again with the panel open", 20000);
  await evaluate(endReturn);
  await evaluate(`document.querySelector('.status-diag-toggle').click(); true`);
  check("the diagnostics panel closes", await evaluate("document.querySelector('#status-diag').hidden === true"));

  // Returning to the tab is not a reason to retry a refused key.
  metricsRefuse = true;
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'unauthorized'"), "metrics unauthorized again", 20000);
  const fetchesAtStop = await evaluate("window.__metricsProbe.fetches.length");
  for (let i = 0; i < 2; i++) {
    await evaluate(hide);
    await sleep(300);
    await evaluate(show);
    await sleep(300);
    await evaluate(endReturn);
  }
  await sleep(12000);
  check("returning to the tab does not retry a refused key",
    interceptionsSince(fetchesAtStop) === 0 && (await evaluate("document.querySelector('#status-bar').dataset.state === 'unauthorized'")));
  metricsRefuse = false;
  await evaluate(`document.querySelector('.status-retry').click(); true`);
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "metrics recovered by Retry again", 20000);

  // Large paste becomes a chip, not textarea text.
  await evaluate(`(() => { const input = document.querySelector('#composer-input'); const text = Array.from({length: 40}, (_, i) => 'line ' + i).join('\\n'); const e = new ClipboardEvent('paste', {bubbles: true, cancelable: true}); Object.defineProperty(e, 'clipboardData', {value: {getData: (t) => t === 'text' ? text : '', files: []}}); input.dispatchEvent(e); return true; })()`);
  check("large paste chip", await evaluate("document.querySelectorAll('.paste-chip').length === 1"));
  check("textarea not flooded", await evaluate("document.querySelector('#composer-input').value === ''"));

  // Monitor: 4-col KPI grid, active lanes, structured engines, tabbed Requests & Rates, Events, MoE routing.
  // From here the server has a second engine, so that the engine selection is seen to move.
  const systemAtFlag = systemCalls;
  secondEngine = true;
  await evaluate("location.hash = '#monitor'; true");
  await waitFor(() => evaluate("!!document.querySelector('.monitor-kpi-grid')"), "monitor KPI grid");
  check("KPI grid shows in-flight count, waiting, and GPU load", await evaluate(`(() => {
    const hero = document.querySelector(".monitor-kpi-grid").textContent;
    return hero.includes("in flight") && hero.includes("waiting") && hero.includes("GPU load");
  })()`));
  const liveLane = await waitFor(async () => {
    const t = await evaluate(`(() => {
      const row = [...document.querySelectorAll("#view-monitor tr")].find(tr => tr.textContent.includes("web-live"));
      return row ? row.textContent : null;
    })()`);
    return t && t.includes("decode") ? t : null;
  }, "active board lane");
  check("active board lane shows phase, session and context use", liveLane.includes("decode") && liveLane.includes("web-live") && liveLane.includes("%"));

  const overviewText = await evaluate("document.querySelector('#view-monitor').textContent");
  check("GPU card renders on Overview", overviewText.includes("Test GPU"));
  check("engine expert placement renders reported tiers",
    overviewText.includes("Disk streaming · VRAM bank 1 KiB · Pinned RAM store 0 B · Disk backing 8.0 GiB · 8 slots/layer"));
  check("engine scheduler separates live depth from cumulative counters",
    overviewText.includes("Scheduler now")
    && overviewText.includes("1 live · 1 queued · max window 4")
    && overviewText.includes("Since start")
    && overviewText.includes("9 admitted · 42 windows · 6 pooled sessions reused"));
  await waitFor(() => evaluate("[...document.querySelectorAll('.engine-select')].some(b => b.textContent === 'e2')"), "second engine", 20000);
  // Monitor draws its controls from its own sweep; the shell's snapshot of the server is a
  // separate probe, so wait until it has answered three times with the second engine.
  await waitFor(() => systemCalls >= systemAtFlag + 3, "shell snapshot with the second engine", 20000);
  await sleep(1000);
  const enginePick = await evaluate(`(() => {
    const button = [...document.querySelectorAll('.engine-select')].find(b => b.textContent === 'e2');
    if (button === undefined) return null;
    // A reader's click leaves the focus on the control; a scripted click does not.
    button.focus();
    button.click();
    return {
      line: document.querySelector('.inspector-line').textContent,
      pressed: [...document.querySelectorAll('.engine-select')].map(b => b.getAttribute('aria-pressed')).join(','),
      kept: document.activeElement?.dataset?.keepFocus ?? null,
    };
  })()`);
  check("Monitor selects an engine in the shell inspector at once", enginePick !== null
    && enginePick.line.includes('Engine: e2') && enginePick.line.includes('fake2')
    && enginePick.pressed === 'false,true' && enginePick.kept === 'engine-select:e2');

  await evaluate(`(() => {
    const details = document.querySelector("details.engine-settings");
    if (details) details.open = true;
    document.querySelector(".monitor-refresh").click();
    return true;
  })()`);
  await waitFor(() => evaluate("document.querySelector('.monitor-kpi-grid')?.textContent.includes('25%')"), "second host sample");
  check("monitor preserves expanded engine settings across refresh", await evaluate(
    "document.querySelector('details.engine-settings')?.open === true"
  ));
  check("host CPU and process disk rates render after the next sample", await evaluate(`(() => {
    const hero = document.querySelector(".monitor-kpi-grid").textContent;
    return hero.includes("Host CPU") && hero.includes("25%") && hero.includes("Process disk ↓ ") && hero.includes("/s · ↑ 0 B/s");
  })()`));

  // Switch to Monitor -> Requests & Rates tab
  await evaluate(`document.querySelector('.monitor-tab[data-tab="requests"]').click(); true`);
  await waitFor(() => evaluate("!!document.querySelector('.spark-grid') && !!document.querySelector('.req-inspect')"), "requests tab");
  check("labeled sparklines render for decode, prefill, and TTFT", await evaluate(`(() => {
    const t = document.querySelector('.spark-grid').textContent;
    return t.includes('Decode median') && t.includes('Prefill median') && t.includes('First token (TTFT)');
  })()`));
  await evaluate(`document.querySelector('button[data-rate-group="session"]').click(); true`);
  check("rates switcher shows session group", await evaluate("document.querySelector('#view-monitor').textContent.includes('Session · web-test')"));
  check("recent requests table shows prompt, output, and prefill inline", await evaluate(`(() => {
    const row = document.querySelector('.req-inspect')?.closest('tr')?.textContent ?? '';
    return row.includes('100 (10 reused)') && row.includes('40 ms');
  })()`));
  // The request is inspected in the shell's inspector, which every view shares.
  extraRow = true;
  await evaluate("document.querySelector('.req-inspect').click(); true");
  await waitFor(() => evaluate("document.querySelector('#app').classList.contains('inspector-open') && !document.querySelector('#inspector-pane-request').hidden && document.querySelector('#inspector-pane-request .lifecycle-phases') !== null"), "shell inspector request tab");
  check("shell inspector shows the request selected in Monitor", await evaluate(`(() => {
    const pane = document.querySelector('#inspector-pane-request').textContent;
    return pane.includes('Prompt tokens') && pane.includes('100 (10 reused)') && pane.includes('3 ms') && pane.includes('40 ms') && pane.includes('55.5 tok/s');
  })()`));
  check("shell inspector marks the phases the server does not measure and keeps the expert-bank activity", await evaluate(`(() => {
    const pane = document.querySelector('#inspector-pane-request');
    const missing = [...pane.querySelectorAll('.basis-missing')].map((n) => n.textContent);
    const segs = [...pane.querySelectorAll('.lifecycle-seg')].map((n) => n.className);
    return missing.length === 2 && missing.every((t) => t === 'not reported')
      && segs.length === 2 && segs.every((c) => !c.includes('decode') && !c.includes('completion'))
      && pane.textContent.includes('4 admit passes · 2 experts moved · 1 KiB queued for copy');
  })()`));
  check("Monitor no longer owns a request dialog", await evaluate("document.querySelector('#monitor-request-detail') === null"));
  const compared = await evaluate(`(() => {
    const pick = (id, wanted) => window.__pick(id, wanted);
    // The row without a server id is the one option that is neither the in-flight request nor
    // one of the two identified rows (the chat reply's and the cancelled one).
    const others = window.__rows('inspector-request')
      .filter((v) => v !== '' && v !== 'r-live' && v !== 'r-done' && v !== 'r-chat');
    const pickedRequest = others.length === 1 && pick('inspector-request', others[0]);
    const pickedCompare = pick('inspector-compare', 'r-done');
    const table = document.querySelector('.compare-table');
    if (others.length !== 1 || !pickedRequest || !pickedCompare || !table) return { ok: false, why: 'setup', others, pickedRequest, pickedCompare, table: table !== null, requestOptions: window.__rows('inspector-request'), compareOptions: window.__rows('inspector-compare') };
    const rows = [...table.querySelectorAll('tbody tr')].map((tr) => [...tr.children].map((c) => c.textContent).join('|'));
    const ok = rows.includes('Prompt tokens|100|80|-20') && rows.includes('Queue wait|3 ms|1 ms|-2 ms')
      && rows.includes('Prefill|40 ms|—|—') && rows.includes('First token|120 ms|—|—') && rows.includes('Decode rate|55.5 tok/s|—|—');
    return { ok, why: 'rows', rows };
  })()`);
  check("the inspector compares two retained requests and leaves a difference blank where one side is not measured", compared.ok, JSON.stringify(compared));
  check("a request is never compared with itself", await evaluate(`(() => {
    const picked = window.__pick('inspector-request', 'r-done');
    return picked && window.__chosen('inspector-compare') === '' && document.querySelector('.compare-table') === null;
  })()`));
  check("no comparison chosen is not reported as a comparison whose request is missing", await evaluate(`(() => {
    return window.__chosen('inspector-compare') === '' && document.querySelector('.compare-table') === null
      && document.querySelector('.inspector-compare').textContent === ''
      && !document.querySelector('#inspector-pane-request').textContent.includes('no longer in the board');
  })()`));
  check("a request with only one half of the time to the first batch does not claim that time", await evaluate(`(() => {
    if (window.__chosen('inspector-request') !== 'r-done') return false;
    const pane = document.querySelector('#inspector-pane-request');
    const notes = [...pane.querySelectorAll('.inspector-note')].map((n) => n.textContent).join(' ');
    return pane.querySelector('.lifecycle-bar') !== null && !pane.textContent.includes('Measured to the first batch')
      && notes.includes('Queue wait 1 ms') && notes.includes('not reported, so the time to the first batch is not known');
  })()`));

  // Two requests compared, and both then pruned by the board's capacity: the pane says that
  // a request of the comparison is missing, and choosing None clears that.
  const comparedAgain = await evaluate(`(() => {
    const pick = (id, wanted) => window.__pick(id, wanted);
    const others = window.__rows('inspector-request')
      .filter((v) => v !== '' && v !== 'r-live' && v !== 'r-done');
    const pickedRequest = others.length === 1 && pick('inspector-request', others[0]);
    const pickedCompare = pick('inspector-compare', 'r-done');
    return { pickedRequest, pickedCompare, table: document.querySelector('.compare-table') !== null, others };
  })()`);
  flood = true;
  const missing = await waitFor(() => evaluate("document.querySelector('.inspector-compare').textContent.includes('no longer in the board')"), "the comparison's request is reported missing", 20000).then(() => true, () => false);
  flood = false;
  const cleared = await evaluate(`(() => {
    const picked = window.__pick('inspector-compare', '');
    const host = document.querySelector('.inspector-compare');
    return { picked, value: window.__chosen('inspector-compare'), missing: host.textContent.includes('no longer in the board'), table: document.querySelector('.compare-table') !== null };
  })()`);
  check("a comparison whose requests have both left the board is reported missing, and choosing None clears that",
    comparedAgain.pickedRequest && comparedAgain.pickedCompare && comparedAgain.table && missing && cleared.picked && cleared.value === '' && !cleared.missing && !cleared.table,
    JSON.stringify({ comparedAgain, missing, cleared }));
  // A restart empties the board: what the flood left in it is gone before the next checks.
  liveStartedAt = now + 1;
  const pollsAfterFlood = recentPoll;
  await waitFor(() => recentPoll >= pollsAfterFlood + 2, "sweeps after the flood", 20000);
  liveStartedAt = now;
  const pollsAfterFloodBack = recentPoll;
  await waitFor(() => recentPoll >= pollsAfterFloodBack + 2, "sweeps after the rows went back", 20000);

  // The tab list is driven with the arrow keys: Tab reaches the active tab, the arrows the other.
  const tabKeys = await evaluate(`(() => {
    const request = document.querySelector('#inspector-tab-request');
    const sampling = document.querySelector('#inspector-tab-sampling');
    const state = () => ({
      request: request.getAttribute('aria-selected'), sampling: sampling.getAttribute('aria-selected'),
      focus: document.activeElement === sampling ? 'sampling' : document.activeElement === request ? 'request' : document.activeElement?.id ?? document.activeElement?.tagName,
      samplingHidden: document.querySelector('#inspector-pane-sampling').hidden,
      requestHidden: document.querySelector('#inspector-pane-request').hidden,
    });
    request.focus();
    request.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
    const afterRight = state();
    sampling.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
    return { afterRight, afterLeft: state() };
  })()`);
  const right = tabKeys.afterRight, left = tabKeys.afterLeft;
  check("the arrow keys switch the inspector's tabs", right.request === 'false' && right.sampling === 'true' && right.focus === 'sampling'
    && right.samplingHidden === false && right.requestHidden === true
    && left.request === 'true' && left.sampling === 'false' && left.focus === 'request' && left.requestHidden === false);

  // On a narrow window the panel is a sheet over the content with a backdrop, and the focus
  // stays inside the controls that are visible.
  await send("Emulation.setDeviceMetricsOverride", { width: 900, height: 800, deviceScaleFactor: 1, mobile: false });
  await waitFor(() => evaluate(`window.matchMedia('(max-width: 1179px)').matches && document.querySelector('.inspector-backdrop').classList.contains('open')`), "narrow sheet", 10000);
  check("the narrow sheet traps the focus among its visible controls", await evaluate(`(() => {
    const panel = document.querySelector('#inspector-tab-request').closest('aside');
    const visible = [...panel.querySelectorAll('input, select, textarea, button')].filter(el => !el.disabled && !el.hidden && el.getClientRects().length > 0);
    const first = visible[0];
    const last = visible[visible.length - 1];
    const lastInRequestPane = last.closest('#inspector-pane-request') !== null;
    last.focus();
    const ev = new KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true });
    last.dispatchEvent(ev);
    return lastInRequestPane && ev.defaultPrevented && document.activeElement === first;
  })()`));

  // Opening the sheet moves the focus into it at once, while it is still sliding in.
  await evaluate("document.querySelector('.inspector-head .btn-icon').click(); true");
  await sleep(500);
  check("opening the narrow sheet moves the focus into it at once", await evaluate(`(() => {
    document.querySelector('#drawer-button').click();
    return document.querySelector('.inspector').contains(document.activeElement);
  })()`));
  await evaluate("document.querySelector('#inspector-tab-request').click(); true");
  await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });
  await waitFor(() => evaluate(`!window.matchMedia('(max-width: 1179px)').matches && !document.querySelector('.inspector-backdrop').classList.contains('open')`), "wide again", 10000);

  // The lists are drawn by the page, so the page knows when one is open. A list the reader
  // leaves open follows the board's sweeps while it is open: rows the server adds are there,
  // rows that left are gone, and it is neither closed nor disabled under their hand.
  const picker = "#inspector-compare";
  const pickerId = "inspector-compare";
  const hasThird = `window.__rows('${pickerId}').includes('r-third')`;
  const noThird = `!window.__rows('${pickerId}').includes('r-third')`;
  const isOpen = `document.querySelector('${picker}').getAttribute('aria-expanded') === 'true'`;
  // A real press at the middle of an element: the page gets the pointer events and the click.
  const pressAt = async (element, block = 'center') => {
    await evaluate(`(${element}).scrollIntoView({ block: '${block}' }); true`);
    const r = JSON.parse(await evaluate(`(() => { const el = ${element}; const r = el.getBoundingClientRect(); const x = r.left + r.width / 2; const y = r.top + r.height / 2; return JSON.stringify({ x, y, hit: (() => { const at = document.elementFromPoint(x, y); return at !== null && (at === el || el.contains(at)); })() }); })()`));
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: r.x, y: r.y });
    await send("Input.dispatchMouseEvent", { type: "mousePressed", x: r.x, y: r.y, button: "left", buttons: 1, clickCount: 1 });
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: r.x, y: r.y, button: "left", buttons: 0, clickCount: 1 });
    await sleep(400);
    return r.hit;
  };
  const press = (selector) => pressAt(`document.querySelector('${selector}')`);
  const key = async (name, code, virtualKey, modifiers = 0) => {
    await send("Input.dispatchKeyEvent", { type: "keyDown", key: name, code, windowsVirtualKeyCode: virtualKey, modifiers });
    await send("Input.dispatchKeyEvent", { type: "keyUp", key: name, code, windowsVirtualKeyCode: virtualKey, modifiers });
    await sleep(200);
  };
  const pollsBeforePicker = recentPoll;
  // The server's active row gets another start time: the board treats that as a restart and
  // drops the third row.
  const restart = async (timeout = 20000) => {
    liveStartedAt = now + 1;
    const dropped = await waitFor(() => evaluate(noThird), "the list drops the row", timeout).then(() => true, () => false);
    liveStartedAt = now;
    const from = recentPoll;
    await waitFor(() => recentPoll >= from + 2, "sweeps after the restart", 20000);
    return dropped;
  };
  const settle = async () => {
    const from = recentPoll;
    await waitFor(() => recentPoll >= from + 2, "sweeps after the restart", 20000);
  };
  // The row is in the list, and then the server stops reporting it, so that the list is opened
  // with the row absent.
  thirdRow = true;
  await waitFor(() => evaluate(hasThird), "the row is in the list", 20000);
  thirdRow = false;
  const absentFirst = await restart();
  const hit = await press(picker);
  const opened = await evaluate(isOpen);
  thirdRow = true;
  const addedWhileOpen = await waitFor(() => evaluate(hasThird), "the row the server adds is in the open list", 20000).then(() => true, () => false);
  await waitFor(() => recentPoll >= pollsBeforePicker + 4, "sweeps while the list is open", 30000);
  // While it is open, the row the server no longer reports goes from under the reader at the
  // next sweep: the list is not a snapshot taken when it was opened.
  thirdRow = false;
  const removedWhileOpen = await restart();
  const openAfterRemoval = await evaluate(isOpen);
  const focusAfterRemoval = await evaluate(`document.activeElement === document.querySelector('${picker}')`);
  check("a list that is open follows the board: it gains the rows the server adds and gives up the rows that left, without closing or losing the focus",
    absentFirst && hit && opened && addedWhileOpen && removedWhileOpen && openAfterRemoval && focusAfterRemoval,
    `absent=${absentFirst} hit=${hit} opened=${opened} added=${addedWhileOpen} removed=${removedWhileOpen} open=${openAfterRemoval} focus=${focusAfterRemoval}`);

  // Escape closes an open list, and only the list: the panel stays open and the focus stays on
  // the button, so that the next press opens it again.
  await key("Escape", "Escape", 27);
  const closedByEscape = !(await evaluate(isOpen));
  const panelOpen = await evaluate("document.querySelector('#app').classList.contains('inspector-open')");
  const focusKeptByEscape = await evaluate(`document.activeElement === document.querySelector('${picker}')`);
  check("Escape closes an open list and leaves the panel open with the focus on the button", closedByEscape && panelOpen && focusKeptByEscape,
    `closed=${closedByEscape} panel=${panelOpen} focus=${focusKeptByEscape}`);

  // The keyboard: F4 and Alt+Down open, Alt+Up closes, the arrows move the highlight and Enter
  // chooses the highlighted row.
  thirdRow = true;
  await waitFor(() => evaluate(hasThird), "the row is back in the list", 20000);
  const chosenBeforeKeys = await evaluate(`window.__chosen('${pickerId}')`);
  await evaluate(`document.querySelector('${picker}').focus(); true`);
  await key("F4", "F4", 115);
  const openedByF4 = await evaluate(isOpen);
  const activeBefore = await evaluate(`document.querySelector('${picker}').getAttribute('aria-activedescendant')`);
  await key("ArrowDown", "ArrowDown", 40);
  const activeAfter = await evaluate(`document.querySelector('${picker}').getAttribute('aria-activedescendant')`);
  const highlighted = await evaluate(`(() => { const a = document.querySelector('${picker}').getAttribute('aria-activedescendant'); const el = a === null ? null : document.getElementById(a); return el !== null && el.getAttribute('data-active') === 'true' && el.getAttribute('role') === 'option'; })()`);
  await key("ArrowUp", "ArrowUp", 38, 1);
  const closedByAltUp = !(await evaluate(isOpen));
  await key("ArrowDown", "ArrowDown", 40, 1);
  const openedByAltDown = await evaluate(isOpen);
  await key("ArrowDown", "ArrowDown", 40);
  await key("Enter", "Enter", 13);
  const chosenByEnter = (await evaluate(`window.__chosen('${pickerId}')`)) !== chosenBeforeKeys;
  const closedByEnter = !(await evaluate(isOpen));
  check("F4, Alt+Down and Alt+Up open and close a list, the arrows move the highlight and Enter chooses it",
    openedByF4 && activeAfter !== null && activeAfter !== activeBefore && highlighted && closedByAltUp && openedByAltDown && chosenByEnter && closedByEnter,
    `f4=${openedByF4} moved=${activeAfter !== activeBefore} highlighted=${highlighted} altUp=${closedByAltUp} altDown=${openedByAltDown} enter=${chosenByEnter} closed=${closedByEnter}`);
  await evaluate(`window.__pick('${pickerId}', ${JSON.stringify(chosenBeforeKeys)}); true`);

  // A row chosen with the pointer: a real press on the row chooses it and closes the list.
  const openedForRow = (await press(picker)) && (await evaluate(isOpen));
  const rowValue = await evaluate(`window.__rows('${pickerId}').find((v) => v !== '') ?? null`);
  const rowHit = rowValue === null ? false : await pressAt(`[...document.querySelectorAll('#${pickerId}-list [role="option"]')].find((x) => x.dataset.value === ${JSON.stringify(rowValue)})`);
  const chosenByRow = rowValue !== null && (await evaluate(`window.__chosen('${pickerId}')`)) === rowValue;
  const closedByRow = !(await evaluate(isOpen));
  check("a row pressed with the pointer is chosen and closes the list", openedForRow && rowHit && chosenByRow && closedByRow,
    `opened=${openedForRow} hit=${rowHit} chosen=${chosenByRow} closed=${closedByRow} row=${rowValue}`);
  await evaluate(`window.__pick('${pickerId}', ''); true`);

  // A press elsewhere closes an open list without choosing anything.
  const chosenBeforeOutside = await evaluate(`window.__chosen('${pickerId}')`);
  const openedBeforeOutside = (await press(picker)) && (await evaluate(isOpen));
  await press('#inspector-tab-request');
  const closedByOutside = !(await evaluate(isOpen));
  const unchangedByOutside = (await evaluate(`window.__chosen('${pickerId}')`)) === chosenBeforeOutside;
  check("a press elsewhere closes an open list without choosing anything", openedBeforeOutside && closedByOutside && unchangedByOutside,
    `opened=${openedBeforeOutside} closed=${closedByOutside} unchanged=${unchangedByOutside}`);

  // A press that reaches the page from outside the list closes it even when it does not move
  // the focus: a press on a scrollbar is one.
  const openedBeforePointerOnly = (await press(picker)) && (await evaluate(isOpen));
  await evaluate(`(() => { document.querySelector('.inspector-note').dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })); return true; })()`);
  const closedByPointerOnly = !(await evaluate(isOpen));
  const focusAfterPointerOnly = await evaluate(`document.activeElement === document.querySelector('${picker}')`);
  check("a press that reaches the page from outside the list closes it even when the focus does not move",
    openedBeforePointerOnly && closedByPointerOnly && focusAfterPointerOnly,
    `opened=${openedBeforePointerOnly} closed=${closedByPointerOnly} focus=${focusAfterPointerOnly}`);

  // On a short window a list that would run past the bottom opens upward instead, so that
  // every row can be reached.
  const sizeBefore = JSON.parse(await evaluate("JSON.stringify({ width: window.innerWidth, height: window.innerHeight })"));
  await send("Emulation.setDeviceMetricsOverride", { width: sizeBefore.width, height: 420, deviceScaleFactor: 1, mobile: false });
  await sleep(300);
  const openedShort = (await pressAt(`document.querySelector('${picker}')`, 'end')) && (await evaluate(isOpen));
  const shortState = await evaluate(`(() => {
    const list = document.querySelector('#${pickerId}-list');
    const rows = [...list.querySelectorAll('[role="option"]')];
    const hit = (row) => { const r = row.getBoundingClientRect(); return r.top >= 0 && r.bottom <= window.innerHeight && document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)?.closest('[role="option"]') === row; };
    const fits = list.scrollHeight <= list.clientHeight + 1;
    let reachable;
    if (fits) reachable = rows.every(hit);
    else {
      list.scrollTop = list.scrollHeight;
      const last = hit(rows[rows.length - 1]);
      list.scrollTop = 0;
      reachable = hit(rows[0]) && last;
    }
    return { up: list.classList.contains('drop-up'), rows: rows.length, fits, reachable, scrollTop: list.scrollTop };
  })()`);
  await key("Escape", "Escape", 27);
  await send("Emulation.setDeviceMetricsOverride", { width: sizeBefore.width, height: sizeBefore.height, deviceScaleFactor: 1, mobile: false });
  await sleep(300);
  check("on a short window a list that would run past the bottom opens upward, with every row reachable",
    openedShort && shortState.up && shortState.rows >= 2 && shortState.reachable && shortState.scrollTop === 0, JSON.stringify(shortState));

  // A sweep that leaves nothing to compare with does not close a list the reader has open, nor
  // disable the control under their hand: it is disabled once the list is closed.
  thirdRow = true;
  await waitFor(() => evaluate(hasThird), "the row is back in the list", 20000);
  const hitUsable = await press(picker);
  const openedUsable = await evaluate(isOpen);
  noFinished = true;
  liveStartedAt = now + 1;
  const onlyActive = await waitFor(() => evaluate("window.__rows('inspector-request').length === 2"), "the board holds only the in-flight request", 20000).then(() => true, () => false);
  const usableState = await evaluate(`(() => { const s = document.querySelector('${picker}'); return { disabled: s.disabled, hasThird: ${hasThird}, open: s.getAttribute('aria-expanded') === 'true', focus: document.activeElement === s, rows: window.__rows('${pickerId}').length }; })()`);
  const keptUsable = !usableState.disabled && usableState.open && usableState.focus && !usableState.hasThird && usableState.rows === 1;
  await key("Escape", "Escape", 27);
  const disabledAfterClose = await waitFor(() => evaluate(`document.querySelector('${picker}').disabled`), "the control is disabled once the list is closed", 20000).then(() => true, () => false);
  noFinished = false;
  liveStartedAt = now;
  thirdRow = false;
  await settle();
  check("a sweep that leaves nothing to compare with does not close or disable a list the reader has open",
    onlyActive && hitUsable && openedUsable && keptUsable && disabledAfterClose,
    `onlyActive=${onlyActive} usable=${keptUsable} disabledAfterClose=${disabledAfterClose} hit=${hitUsable} opened=${openedUsable} state=${JSON.stringify(usableState)}`);

  // A long list in a short window, with its button at the bottom of the pane: the list is fitted
  // to what the pane shows, not to the window, so that no row ends up behind the inspector's
  // header. A request is chosen first, so that the pane has a body to scroll.
  const sizeBeforeLong = JSON.parse(await evaluate("JSON.stringify({ width: window.innerWidth, height: window.innerHeight })"));
  const paneOf = "document.querySelector('#inspector-compare').closest('.inspector-pane')";
  // How far the button stands under the top of the pane's own visible part.
  const under = `(() => { const pane = ${paneOf}; const p = pane.getBoundingClientRect(); const b = document.querySelector('#inspector-compare').getBoundingClientRect(); return b.top - (p.top + pane.clientTop); })()`;
  const panelIsOpen = () => evaluate("document.querySelector('#app').classList.contains('inspector-open') && !document.querySelector('#inspector-pane-request').hidden");
  const ensureOpen = async () => {
    if (!(await panelIsOpen())) {
      await evaluate("document.querySelector('.req-inspect').click(); true");
      await waitFor(panelIsOpen, "the inspector is open on the Request tab", 5000);
    }
    await evaluate("window.__pick('inspector-request', 'r-live')");
    await waitFor(() => evaluate("window.__chosen('inspector-request') === 'r-live' && document.querySelector('#inspector-pane-request').textContent.includes('In flight in decode')"), "a request is chosen, so that the pane has a body to scroll", 20000);
  };
  // A press on a control where it stands, without scrolling it into place first.
  const pressNow = async (selector) => {
    const r = JSON.parse(await evaluate(`(() => { const el = document.querySelector(${JSON.stringify(selector)}); const r = el.getBoundingClientRect(); const x = r.left + r.width / 2; const y = r.top + r.height / 2; return JSON.stringify({ x, y, hit: (() => { const at = document.elementFromPoint(x, y); return at !== null && (at === el || el.contains(at)); })() }); })()`));
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: r.x, y: r.y });
    await send("Input.dispatchMouseEvent", { type: "mousePressed", x: r.x, y: r.y, button: "left", buttons: 1, clickCount: 1 });
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: r.x, y: r.y, button: "left", buttons: 0, clickCount: 1 });
    await sleep(400);
    return r.hit;
  };
  // A list that gains rows while it is open is fitted again. With its button partway down the
  // pane a short list opens downward; once it no longer fits below, it opens upward. The board
  // keeps the finished rows it has seen, so a short list takes a new run of the server.
  await send("Emulation.setDeviceMetricsOverride", { width: 780, height: 900, deviceScaleFactor: 1, mobile: false });
  await sleep(400);
  liveStartedAt = now + 1;
  const fromShort = recentPoll;
  await waitFor(() => recentPoll >= fromShort + 2, "sweeps of the new run", 20000);
  liveStartedAt = now;
  const fromShortAgain = recentPoll;
  await waitFor(() => recentPoll >= fromShortAgain + 2, "sweeps after the rows went back", 20000);
  await ensureOpen();
  await waitFor(() => evaluate("window.__rows('inspector-compare').length <= 4 && !document.querySelector('#inspector-compare').disabled"), "the comparison list is short and can be used", 20000);
  // How far down the pane the button stands is measured with nothing scrolled. The window is
  // then made tall enough for the button to have 400 px of room below it, and the list is opened
  // and closed once to see how much room the short list needs.
  await evaluate(`${paneOf}.scrollTop = 0; true`);
  await sleep(200);
  const underTop = await evaluate(under);
  const paneTopShort = await evaluate(`(() => { const pane = ${paneOf}; const p = pane.getBoundingClientRect(); return p.top + pane.clientTop; })()`);
  await send("Emulation.setDeviceMetricsOverride", { width: 780, height: Math.ceil(paneTopShort + underTop + 44 + 400), deviceScaleFactor: 1, mobile: false });
  await sleep(500);
  await pressNow('#inspector-compare');
  const wantedShort = await evaluate(`document.querySelector('#inspector-compare-list').getBoundingClientRect().height`);
  await key("Escape", "Escape", 27);
  // The window is then made as tall as gives the button 60 px more room below it than the short
  // list needs, and more room above it than below.
  await send("Emulation.setDeviceMetricsOverride", { width: 780, height: Math.ceil(paneTopShort + underTop + 44 + wantedShort + 60), deviceScaleFactor: 1, mobile: false });
  await sleep(500);
  const shortRoom = JSON.parse(await evaluate(`JSON.stringify((() => { const pane = ${paneOf}; return { height: pane.clientHeight, scrollTop: pane.scrollTop }; })())`));
  const shortPlaced = underTop - 8 > shortRoom.height - underTop - 44 && shortRoom.height - underTop - 44 >= wantedShort && shortRoom.height - underTop - 44 < 240;
  if (!shortPlaced) {
    // Nothing that follows is asserted when the room the check needs was not established.
    unsettle("a list that gains rows while it is open", JSON.stringify({ underTop, wantedShort, shortRoom }));
    flood = true;
  } else {
    // The short list is opened and read before the flood is let in: rows that arrive while it
    // is being read would make the check fail on a correct run.
    const shortOpened = await pressNow('#inspector-compare');
    const fewRowsState = await evaluate("window.__listState('inspector-compare')");
    flood = true;
    // The rows are waited for by hand, so that a run that does not get them says what it saw.
    let seen = null;
    for (let i = 0; i < 100; i += 1) {
    seen = JSON.parse(await evaluate(`JSON.stringify({ rows: window.__rows('inspector-compare').length, open: document.querySelector('#inspector-compare').getAttribute('aria-expanded') })`));
      if (seen.rows > 100 && seen.open) break;
      if (i === 99) {
        // A list that was open and did not gain its rows is a product failure. A list that
        // never opened is a setup this run could not establish.
        if (shortOpened && fewRowsState.open) throw new Error("the open comparison list gains its rows :: " + JSON.stringify({ underTop, wantedShort, shortRoom, fewRowsState, seen }));
        unsettle("a list that gains rows while it is open", JSON.stringify({ underTop, wantedShort, shortRoom, fewRowsState, seen }));
        break;
      }
      await sleep(200);
    }
    if (shortOpened && fewRowsState.open && seen !== null && seen.rows > 100 && seen.open) {
      const manyRowsState = await evaluate("window.__listState('inspector-compare')");
      await key("Escape", "Escape", 27);
      check("a list that gains rows while it is open is fitted again, so that it opens upward once it no longer fits below",
        shortOpened && fewRowsState.open && !fewRowsState.up && fewRowsState.rows <= 4
        && manyRowsState.open && manyRowsState.up && manyRowsState.rows > 100 && manyRowsState.inside && manyRowsState.first && manyRowsState.last,
        JSON.stringify({ underTop, wantedShort, shortRoom, fewRowsState, manyRowsState }));
    } else {
      await key("Escape", "Escape", 27);
    }
  }
  await waitFor(() => evaluate("window.__rows('inspector-compare').length > 100"), "the comparison list is long", 20000);
  // From here the answers to recent-requests are the board's alone: Monitor is not showing, and
  // nothing is counted as a board sweep unless the page has parsed it.
  await evaluate(`document.querySelector('.nav a[data-view="chat"]').click(); true`);
  await waitFor(() => evaluate("!document.querySelector('#view-chat').hidden && document.querySelector('#view-monitor').hidden"), "chat view", 10000);
  const monitorQuiet = await settleMonitor();
  const highlightOf = async (id) => JSON.parse(await evaluate(`JSON.stringify((() => {
    const button = document.querySelector('#${id}');
    const list = document.querySelector('#${id}-list');
    const active = button.getAttribute('aria-activedescendant');
    const row = active === null ? null : document.getElementById(active);
    const open = button.getAttribute('aria-expanded') === 'true';
    if (!list || !row || !open) return { value: row === null ? null : row.dataset.value, visible: false, scrollTop: -1, rowBottom: -1, listHeight: 0 };
    const box = list.getBoundingClientRect();
    const r = row.getBoundingClientRect();
    return { value: row.dataset.value, visible: r.top >= box.top - 1 && r.bottom <= box.bottom + 1, scrollTop: list.scrollTop, rowBottom: list.scrollTop + (r.bottom - box.top), listHeight: box.height };
  })())`));
  const openRequestList = async () => {
    await ensureOpen();
    await waitFor(() => evaluate("window.__rows('inspector-request').length >= 3"), "the request list has rows", 20000);
    // The button is brought into the part of the pane that is shown, and it is waited for until
    // a press at its middle reaches it.
    await evaluate("document.querySelector('#inspector-request').scrollIntoView({ block: 'center' }); true");
    await waitFor(() => evaluate("(() => { const el = document.querySelector('#inspector-request'); const b = el.getBoundingClientRect(); const at = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2); return at !== null && (at === el || el.contains(at)); })()"), "the request button can be pressed", 10000);
    const alreadyOpen = await evaluate("document.querySelector('#inspector-request').getAttribute('aria-expanded') === 'true'");
    const hit = alreadyOpen ? true : await pressNow('#inspector-request');
    // Whether the press reached the button is told by the list's own state: the harness's hit
    // flag is strict about the element at the middle, which is the button's own text.
    const opened = await evaluate("document.querySelector('#inspector-request').getAttribute('aria-expanded') === 'true'");
    return { hit, alreadyOpen, opened };
  };
  const wheelUp = async (pixels) => {
    const at = JSON.parse(await evaluate(`JSON.stringify((() => { const r = document.querySelector('#inspector-request-list').getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })())`));
    await send("Input.dispatchMouseEvent", { type: "mouseWheel", x: at.x, y: at.y, deltaX: 0, deltaY: -pixels });
    await sleep(400);
  };
  // A row the reader is on stays in view when newer rows arrive above it: the list scrolls to
  // it, so that Enter still chooses a row the reader can see.
  {
    const { hit, alreadyOpen, opened: openedForHighlight } = await openRequestList();
    await key("Home", "Home", 36);
    await key("ArrowDown", "ArrowDown", 40);
    const beforeHighlight = await highlightOf('inspector-request');
    newerRows = true;
    // The board keeps its newest rows, so with a full board the count of rows does not change:
    // the new rows are known by their names.
    const gained = await settles(() => evaluate("window.__rows('inspector-request').some((value) => value.startsWith('r-new-'))"), 20000);
    const afterHighlight = await highlightOf('inspector-request');
    if (!openedForHighlight || beforeHighlight.value === null || beforeHighlight.value === '' || !beforeHighlight.visible || !gained) {
      await key("Escape", "Escape", 27);
      newerRows = false;
      unsettle("the highlighted row stays in view when newer rows arrive above it", JSON.stringify({ openedForHighlight, hit, alreadyOpen, beforeHighlight, gained }));
    } else {
      check("the row the reader is on stays in view when newer rows arrive above it",
        afterHighlight.value === beforeHighlight.value && afterHighlight.visible && afterHighlight.scrollTop > beforeHighlight.scrollTop,
        JSON.stringify({ beforeHighlight, afterHighlight }));
      // A reader who scrolls the list away from that row keeps the place they scrolled to. The
      // sweeps are the board's own: each answer is marked, and the page says when it parsed it.
      tagBoard = true;
      await wheelUp(600);
      const scrolled = await highlightOf('inspector-request');
      const ingested = () => evaluate("Object.keys(window.__parsedAt).filter((key) => key.startsWith('board-')).length");
      const takenIn = await ingested();
      const afterSweeps = [];
      for (let i = 1; i <= 2; i += 1) {
        await waitFor(async () => (await ingested()) >= takenIn + i, `board sweep ${i} taken in`, 20000);
        await sleep(200);
        afterSweeps.push(await highlightOf('inspector-request'));
      }
      if (!monitorQuiet || scrolled.visible || scrolled.scrollTop >= afterHighlight.scrollTop) {
        unsettle("a list the reader scrolled keeps its place through an unchanged refresh", JSON.stringify({ monitorQuiet, scrolled, afterHighlight }));
      } else {
        check("a list the reader scrolled away from the highlighted row keeps its place through two unchanged board sweeps",
          afterSweeps.length === 2 && afterSweeps.every((now) => now.value === beforeHighlight.value && !now.visible && now.scrollTop === scrolled.scrollTop),
          JSON.stringify({ scrolled, afterSweeps }));
      }
      // The row the reader is on is scrolled out of sight, and then leaves the board (newer
      // rows push the oldest out): the highlight moves to the row that takes its place, and
      // the list stays where the reader scrolled it.
      await key("End", "End", 35);
      await sleep(200);
      const atEnd = await highlightOf('inspector-request');
      await wheelUp(600);
      const away = await highlightOf('inspector-request');
      newerRows2 = true;
      const gone = await settles(() => evaluate(`!window.__rows('inspector-request').includes(${JSON.stringify(atEnd.value)})`), 20000);
      const afterGone = await highlightOf('inspector-request');
      await key("Escape", "Escape", 27);
      newerRows = false;
      newerRows2 = false;
      tagBoard = false;
      if (!gone || away.visible || atEnd.value === null || away.value !== atEnd.value) {
        unsettle("the list stays where the reader scrolled it when the highlighted row leaves", JSON.stringify({ atEnd, away, gone, afterGone }));
      } else {
        check("when the highlighted row leaves the board while scrolled out of sight, the list stays where the reader scrolled it",
          afterGone.value !== atEnd.value && afterGone.value !== null && afterGone.scrollTop === away.scrollTop,
          JSON.stringify({ atEnd, away, afterGone }));
      }
    }
  }
  // The room a list has can shrink under the row the reader is on: a shorter window leaves the
  // row shown. Nothing refreshes the inspector while the window changes: the tab is hidden, so
  // neither the board nor the shell's periodic refresh runs, and the board's answers are held.
  {
    const { opened } = await openRequestList();
    await waitFor(() => evaluate("window.__rows('inspector-request').length > 100"), "the request list is long", 20000);
    await key("End", "End", 35);
    // The shell's own refresh must be over before the window changes, and nothing may refresh
    // the inspector while it does: a refresh that came to its end after the resize would fit
    // the list again. The tab is hidden first, so that nothing new is started. Then the page's
    // own requests are waited for; what follows the last answer (the snapshot, and the
    // inspector's refresh) runs in the turns after it. From then on every answer is held,
    // whatever its path, and the page's own count of inspector refreshes is read on both sides.
    await evaluate(`(() => { Object.defineProperty(document, 'hidden', { get: () => true, configurable: true }); document.dispatchEvent(new Event('visibilitychange')); return true; })()`);
    await waitFor(() => evaluate("window.__fetchPending === 0"), "the page's own requests have settled", 10000);
    await evaluate("new Promise((done) => setTimeout(() => setTimeout(done, 0), 0))");
    await waitFor(() => evaluate("window.__fetchPending === 0"), "the page's own requests have settled", 10000);
    parkAll = true;
    parkShell = true;
    const pollsAtHide = recentPoll;
    const shellAtHide = shellStarted;
    const fetchesAtHide = await evaluate("window.__fetchStarted");
    const refreshesAtHide = await evaluate("window.__inspectorRefreshes");
    await sleep(1500);
    const beforeResize = await highlightOf('inspector-request');
    const height = await evaluate("window.innerHeight");
    await send("Emulation.setDeviceMetricsOverride", { width: 780, height: Math.max(500, height - 150), deviceScaleFactor: 1, mobile: false });
    const fitted = await settles(() => evaluate(`document.querySelector('#inspector-request-list').getBoundingClientRect().height < ${beforeResize.listHeight} - 1`), 5000);
    const afterResize = await highlightOf('inspector-request');
    const pollsDuring = recentPoll - pollsAtHide;
    const shellDuring = shellStarted - shellAtHide;
    const fetchesDuring = (await evaluate("window.__fetchStarted")) - fetchesAtHide;
    const refreshesDuring = (await evaluate("window.__inspectorRefreshes")) - refreshesAtHide;
    const pendingAtEnd = await evaluate("window.__fetchPending");
    for (const held of parked.splice(0)) held.respond(200, "application/json", JSON.stringify({ requests: [ROW, ROW2, ...FLOOD_ROWS], active: [{ ...ACTIVE, started_at_ms: liveStartedAt }] }));
    for (const held of parkedShell.splice(0)) held();
    parkAll = false;
    parkShell = false;
    await evaluate(`(() => { Object.defineProperty(document, 'hidden', { get: () => false, configurable: true }); document.dispatchEvent(new Event('visibilitychange')); return true; })()`);
    if (await evaluate("document.querySelector('#inspector-request').getAttribute('aria-expanded') === 'true'")) await key("Escape", "Escape", 27);
    await evaluate(`${paneOf}.scrollTop = 0; true`);
    // The row stood below the part of the list that is left, unless the list scrolled.
    const wouldHide = beforeResize.rowBottom > afterResize.listHeight + 1;
    if (!opened || !beforeResize.visible || !fitted || pollsDuring !== 0 || shellDuring !== 0 || fetchesDuring !== 0 || refreshesDuring !== 0 || pendingAtEnd !== 0 || !wouldHide || afterResize.listHeight >= beforeResize.listHeight - 1) {
      unsettle("a shorter window leaves the highlighted row shown", JSON.stringify({ opened, beforeResize, afterResize, fitted, pollsDuring, shellDuring, fetchesDuring, refreshesDuring, refreshesAtHide, pendingAtEnd, shell: [shellStarted, shellFinished], wouldHide, height }));
    } else {
      check("a shorter window leaves the highlighted row in view, with nothing refreshed to put it back",
        afterResize.value === beforeResize.value && afterResize.visible && afterResize.scrollTop > beforeResize.scrollTop,
        JSON.stringify({ beforeResize, afterResize, height, refreshesAtHide, refreshesDuring, fetchesDuring }));
    }
  }
  // Moving the pointer onto a row that is cut off by the edge of the list does not scroll the
  // list: the row under the pointer stays the row under the pointer, and a press chooses it.
  {
    // The rows the list is to hold while the pointer is used: a sweep that carries them is
    // taken in first, every answer after it is held until the press is over, and a sweep that
    // is taken in meanwhile makes the scenario unsettled rather than a failure.
    const SETTLED = { requests: [ROW, ROW2, ...FLOOD_ROWS], active: [{ ...ACTIVE, started_at_ms: liveStartedAt }] };
    sweepBody = SETTLED;
    parkTag = "pointer";
    await takeParkedSweep("the settled rows before the pointer check");
    sweepBody = null;
    parkTag = null;
    parkAll = true;
    const readsAtStart = await evaluate("window.__boardReads");
    const { opened } = await openRequestList();
    await waitFor(() => evaluate("window.__rows('inspector-request').length > 100"), "the request list is long", 20000);
    const chosenBefore = await evaluate("window.__chosen('inspector-request')");
    // A row is placed so that only its top twelve pixels stand above the bottom edge of the
    // list: the rest of it is cut off.
    const target = JSON.parse(await evaluate(`JSON.stringify((() => {
      const list = document.querySelector('#inspector-request-list');
      const rows = [...list.querySelectorAll('[role="option"]')];
      const row = rows[Math.min(40, rows.length - 1)];
      const box = list.getBoundingClientRect();
      list.scrollTop += (row.getBoundingClientRect().top - box.top) - (box.height - 12);
      const r = row.getBoundingClientRect();
      return { value: row.dataset.value, x: r.left + r.width / 2, y: r.top + 4, scrollTop: list.scrollTop, cut: r.bottom > box.bottom + 1 };
    })())`));
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: target.x, y: target.y });
    await sleep(300);
    const moved = JSON.parse(await evaluate(`JSON.stringify((() => {
      const list = document.querySelector('#inspector-request-list');
      const under = document.elementFromPoint(${target.x}, ${target.y});
      const row = under === null ? null : under.closest('[role="option"]');
      return { scrollTop: list.scrollTop, under: row === null ? null : row.dataset.value };
    })())`));
    await send("Input.dispatchMouseEvent", { type: "mousePressed", x: target.x, y: target.y, button: "left", buttons: 1, clickCount: 1 });
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: target.x, y: target.y, button: "left", buttons: 0, clickCount: 1 });
    await sleep(300);
    const chosenAfter = await evaluate("window.__chosen('inspector-request')");
    const readsAtEnd = await evaluate("window.__boardReads");
    for (const held of parked.splice(0)) held.respond(200, "application/json", JSON.stringify(SETTLED));
    parkAll = false;
    await evaluate(`window.__pick('inspector-request', ${JSON.stringify(chosenBefore)}); true`);
    if (!opened || !target.cut || readsAtEnd !== readsAtStart) {
      unsettle("moving the pointer onto a row cut off by the edge of the list does not scroll the list", JSON.stringify({ opened, target, moved, chosenAfter, readsAtStart, readsAtEnd }));
    } else {
      check("moving the pointer onto a row cut off by the edge of the list does not scroll the list, and a press chooses that row",
        moved.scrollTop === target.scrollTop && moved.under === target.value && chosenAfter === target.value,
        JSON.stringify({ target, moved, chosenAfter }));
    }
  }
  await evaluate(`document.querySelector('.nav a[data-view="monitor"]').click(); true`);
  await waitFor(() => evaluate("!document.querySelector('#view-monitor').hidden"), "monitor view", 10000);
  // An open list is fitted again when the page around it changes its shape with nothing
  // scrolled: the request chosen above it is dropped when the board empties itself, the body
  // under it collapses, and the comparison button moves up.
  await send("Emulation.setDeviceMetricsOverride", { width: 780, height: 420, deviceScaleFactor: 1, mobile: false });
  await sleep(400);
  await ensureOpen();
  // The board keeps its newest rows, so with the flood on the finished request to choose is one
  // of the flood's, not the row that started the list.
  const finishedKey = await evaluate("window.__rows('inspector-request').find((v) => v.startsWith('r-flood-')) ?? 'r-done'");
  await evaluate(`window.__pick('inspector-request', ${JSON.stringify(finishedKey)})`);
  await waitFor(() => evaluate(`window.__chosen('inspector-request') === ${JSON.stringify(finishedKey)} && !!document.querySelector('#inspector-pane-request .outcome-badge')`), "a finished request is chosen", 20000);
  const openedBody = (await pressAt("document.querySelector('#inspector-compare')", 'end')) && (await evaluate("document.querySelector('#inspector-compare').getAttribute('aria-expanded') === 'true'"));
  const beforeCollapse = await evaluate("window.__listState('inspector-compare')");
  liveStartedAt = now + 1;
  await waitFor(() => evaluate("window.__chosen('inspector-request') === '' && document.querySelector('#inspector-pane-request').textContent.includes('Choose a request to see its lifecycle')"), "the board emptied itself and the body collapsed", 20000);
  await sleep(300);
  const afterCollapse = await evaluate("window.__listState('inspector-compare')");
  if (await evaluate("document.querySelector('#inspector-compare').getAttribute('aria-expanded') === 'true'")) await key("Escape", "Escape", 27);
  liveStartedAt = now;
  const fromCollapse = recentPoll;
  await waitFor(() => recentPoll >= fromCollapse + 2, "sweeps after the collapse", 20000);
  check("an open list is fitted again when the body above it changes its height with nothing scrolled",
    openedBody && beforeCollapse.open && beforeCollapse.up && beforeCollapse.inside
    && (!afterCollapse.open || (afterCollapse.inside && afterCollapse.first && afterCollapse.last)),
    JSON.stringify({ beforeCollapse, afterCollapse }));

  // The window is short, so that the pane is short enough for its button to travel from the
  // bottom of the pane to its top. The list is opened with the button at the bottom, where it
  // opens upward; the pane is then scrolled toward its end with the wheel over the pane's own
  // edge (where the list does not cover it), until the button is near the top of the pane, where
  // the list must open downward; and then the button is scrolled out of sight. Every state is
  // read through the page's own hit test.
  const scrollCheck = async () => {
    const opened = (await pressAt("document.querySelector('#inspector-compare')", 'end')) && (await evaluate("document.querySelector('#inspector-compare').getAttribute('aria-expanded') === 'true'"));
    const atBottom = await evaluate("window.__listState('inspector-compare')");
    const edge = JSON.parse(await evaluate(`(() => { const pane = ${paneOf}; const b = pane.getBoundingClientRect(); return JSON.stringify({ x: Math.round(b.left + pane.clientLeft + 3), y: Math.round(b.top + b.height / 2) }); })()`));
    // A wheel turn is waited out before the next one, so that the pane is never scrolled by
    // more than one turn at a time: a turn is over when the pane has stood still for a while.
    const wheel = async (deltaY) => {
      await send("Input.dispatchMouseEvent", { type: "mouseWheel", x: edge.x, y: edge.y, deltaX: 0, deltaY });
      await sleep(120);
      let last = await evaluate(`${paneOf}.scrollTop`);
      let still = 0;
      for (let i = 0; i < 80 && still < 3; i += 1) {
        await sleep(50);
        const now = await evaluate(`${paneOf}.scrollTop`);
        still = now === last ? still + 1 : 0;
        last = now;
      }
    };
    let near = false;
    for (let i = 0; i < 200 && !near; i += 1) {
      const d = await evaluate(under);
      if (d >= 0 && d < 60) { near = true; break; }
      if (d < 0) break;
      await wheel(20);
    }
    // The pane is then set where the button stands 20 px under its top: a scroll like any other.
    await evaluate(`(() => { const pane = ${paneOf}; const p = pane.getBoundingClientRect(); const b = document.querySelector('#inspector-compare').getBoundingClientRect(); const d = b.top - (p.top + pane.clientTop) - 20; if (d > 15 || d < -15) pane.scrollTop += d; return true; })()`);
    await sleep(300);
    const d = await evaluate(under);
    near = d >= 0 && d < 40 && (await evaluate("document.querySelector('#inspector-compare').getAttribute('aria-expanded') === 'true'"));
    const atTop = await evaluate("window.__listState('inspector-compare')");
    let closed = false;
    for (let i = 0; i < 12 && !closed; i += 1) {
      closed = await evaluate("document.querySelector('#inspector-compare').getAttribute('aria-expanded') === 'false'");
      if (closed) break;
      // Back toward the start of the pane, where there is a long way to go: the button passes
      // the bottom of the pane and leaves it.
      await wheel(-200);
    }
    // Escape only when a list is still open: with none open it would close the panel.
    if (!(await evaluate("document.querySelector('#inspector-compare').getAttribute('aria-expanded') === 'false'"))) await key("Escape", "Escape", 27);
    return { opened, atBottom, near, atTop, closed, edge };
  };
  await send("Emulation.setDeviceMetricsOverride", { width: 780, height: 220, deviceScaleFactor: 1, mobile: false });
  await sleep(600);
  await waitFor(() => evaluate("window.matchMedia('(max-width: 1179px)').matches"), "the panel is the narrow sheet", 5000);
  await ensureOpen();
  const sheetScroll = await scrollCheck();
  await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 220, deviceScaleFactor: 1, mobile: false });
  await sleep(600);
  const dockedState = JSON.parse(await evaluate(`JSON.stringify((() => { const pane = ${paneOf}; const b = pane.getBoundingClientRect(); return { left: Math.round(b.left), width: Math.round(b.width), innerWidth: window.innerWidth, innerHeight: window.innerHeight, narrow: window.matchMedia('(max-width: 1179px)').matches }; })())`));
  let dockedScroll = { dockedState };
  if (dockedState.left > 500 && !dockedState.narrow) {
    await ensureOpen();
    dockedScroll = await scrollCheck();
  }
  flood = false;
  await send("Emulation.setDeviceMetricsOverride", { width: sizeBeforeLong.width, height: sizeBeforeLong.height, deviceScaleFactor: 1, mobile: false });
  await sleep(300);
  // The flood is cleared the way the comparison section clears it: a new run.
  liveStartedAt = now + 1;
  const fromFlood = recentPoll;
  await waitFor(() => recentPoll >= fromFlood + 2, "sweeps after the flood", 20000);
  liveStartedAt = now;
  const fromAfterFlood = recentPoll;
  await waitFor(() => recentPoll >= fromAfterFlood + 2, "sweeps after the rows went back", 20000);
  const reachable = (state) => state !== null && state.open && state.rows > 100 && state.inside && state.first && state.last && state.scrollTop === 0;
  for (const [label, result] of [["the narrow sheet", sheetScroll], ["the docked panel", dockedScroll]]) {
    if (result === null || !result.opened || !result.near) {
      unsettle(`the long list's placement in ${label}`, JSON.stringify(result));
      continue;
    }
    check(`in ${label}, a long list is fitted to what the pane shows, and fitted again when the pane is scrolled under it`,
      reachable(result.atBottom) && result.atBottom.up && reachable(result.atTop) && !result.atTop.up, JSON.stringify(result));
    check(`in ${label}, a list closes when its button is scrolled out of sight, where no row could be reached`,
      result.closed, JSON.stringify(result));
  }

  // A request the board holds is chosen from the list above, and follows the board's sweeps.
  const pickOption = (id, value) => evaluate(`window.__pick(${JSON.stringify(id)}, ${JSON.stringify(value)})`);
  const listed = (value) => evaluate(`window.__rows('inspector-request').includes(${JSON.stringify(value)})`);
  await evaluate(`document.querySelector('.monitor-tab[data-tab="overview"]').click(); true`);
  await waitFor(() => evaluate("!!document.querySelector('.req-inspect[data-request=\"r-live\"]')"), "active request row");
  await pickOption("inspector-request", "r-live");
  await waitFor(() => evaluate("document.querySelector('#inspector-pane-request').textContent.includes('In flight in decode')"), "in-flight request in the inspector");
  check("an in-flight request shows its phase and no phase duration", await evaluate(`(() => {
    const pane = document.querySelector('#inspector-pane-request');
    return pane.querySelectorAll('.lifecycle-seg').length === 1 && pane.querySelectorAll('.basis-measured').length === 0
      && pane.querySelectorAll('.basis-missing').length === 4;
  })()`));

  // The row Monitor shows for that request is not the board's entry by its id: an id and a
  // start time do not say that two rows are the same request. It is shown as Monitor received
  // it, with nothing selected. The click and the look at what it did are one evaluation, so
  // that no sweep can land in between.
  const liveRecord = await evaluate(`(() => {
    document.querySelector('.req-inspect[data-request="r-live"]').click();
    const pane = document.querySelector('#inspector-pane-request');
    return { value: window.__chosen('inspector-request'), pane: pane.textContent, segs: pane.querySelectorAll('.lifecycle-seg').length, missing: pane.querySelectorAll('.basis-missing').length };
  })()`);
  check("an in-flight row clicked in Monitor is shown as Monitor received it, with nothing selected",
    liveRecord.value === '' && liveRecord.segs === 0 && liveRecord.missing === 4
    && liveRecord.pane.includes('This is the row Monitor showed at') && liveRecord.pane.includes('when the request was in flight')
    && liveRecord.pane.includes('last seen: decode') && liveRecord.pane.includes('Output tokens so far')
    && !liveRecord.pane.includes('does not hold the same row'),
    JSON.stringify(liveRecord));

  // A row Monitor received is dated by the fetch that carried it, not by the end of the refresh
  // it came in: a slow probe beside it must not date the row. The panel is closed, so Monitor is
  // the only one asking for rows. One refresh is held: its own log probe is held for four
  // seconds, with that probe's deadline held so that a slow machine cannot turn the hold into a
  // timeout of the product's; and its in-flight row carries a token count that no other refresh
  // reports, so that the row drawn from that refresh, and only that row, is the one clicked.
  // The row counts only if it was asked for while that refresh's log probe was held. The page
  // records when the product has parsed the answer (the time it reads for the row follows in
  // the same task) and when that row is first drawn.
  await evaluate("document.querySelector('.inspector-head .btn-icon').click(); true");
  await sleep(1500);
  await evaluate(`(() => {
    window.__drawnAt = 0;
    new MutationObserver(() => {
      if (window.__drawnAt !== 0) return;
      const row = document.querySelector('.req-inspect[data-request="r-live"]')?.closest('tr');
      if (row && row.textContent.includes('4321')) window.__drawnAt = Date.now();
    }).observe(document.body, { childList: true, subtree: true, characterData: true });
    return true;
  })()`);
  await evaluate(`(() => {
    // Every clock read the page makes from here is kept: the time the product reads for the
    // row is one of them. The check looks at the reads made between parsing the answer and
    // drawing the row, instead of assuming how far apart two reads can be.
    window.__nowReads = [];
    if (!window.__realNow) {
      window.__realNow = Date.now.bind(Date);
      Date.now = () => { const value = window.__realNow(); window.__nowReads.push(value); return value; };
    }
    // A tick every few milliseconds says whether the page was left to run while the refresh is
    // held: a gap of more than two seconds between two ticks means the browser was descheduled
    // for long enough to move the product's clock read past the release of the slow probe, and
    // the order of that read can no longer be established.
    window.__ticks = [];
    if (window.__tickTimer) clearInterval(window.__tickTimer);
    window.__tickTimer = setInterval(() => window.__ticks.push(performance.timeOrigin + performance.now()), 5);
    return true;
  })()`);
  // No refresh may be running when the scenario starts: the row that is marked and the log
  // probe that is held must be those of the one refresh that follows.
  const settledForHeld = await settleMonitor();
  datedTokens = 4321;
  holdLogs = true;
  rowsWhileLogsHeld = false;
  markedRowSeen = false;
  await evaluate("window.__holdProbeDeadlines = true; document.querySelector('.monitor-refresh').click(); true");
  // The row and the log probe of one refresh are intercepted in either order.
  const heldBoth = settledForHeld && await settles(() => heldLogs.length > 0 && rowsWhileLogsHeld, 20000);
  const restoreHeld = async () => {
    datedTokens = 0;
    holdLogs = false;
    for (const release of heldLogs.splice(0)) release();
    await evaluate("window.__holdProbeDeadlines = false; true");
  };
  if (!heldBoth) {
    await restoreHeld();
    await evaluate("clearInterval(window.__tickTimer); true");
    unsettle("the held refresh's row time", "the refresh's log probe and its row did not come in one refresh");
  } else {
    await sleep(4000);
    const releasedAt = Date.now();
    await restoreHeld();
    const readDrawn = () => evaluate(`(() => {
      const row = document.querySelector('.req-inspect[data-request="r-live"]')?.closest('tr');
      if (!row || !row.textContent.includes('4321')) return null;
      row.querySelector('.req-inspect').click();
      return JSON.stringify({ pane: document.querySelector('#inspector-pane-request').textContent, parsedAt: window.__parsedAt['4321'] ?? 0, drawnAt: window.__drawnAt, reads: window.__nowReads, ticks: window.__ticks });
    })()`);
    const came = await settles(readDrawn, 20000);
    const drawn = came ? await readDrawn() : null;
    await evaluate("clearInterval(window.__tickTimer); true");
    if (drawn === null) {
      unsettle("the held refresh's row time", "Monitor did not draw the row of the held refresh");
    } else {
      const dated = JSON.parse(drawn);
      // The record's time is a clock read the product made right after the answer was parsed,
      // whatever the browser did in between: any read from the parse up to a second and a half
      // later is its time. A record dated once the slow probe beside the row had been released
      // is dated by the end of the refresh, and none of these reads is its time.
      const early = dated.reads.filter((read) => read >= dated.parsedAt && read <= Math.min(releasedAt, dated.parsedAt + 1500));
      const late = dated.reads.filter((read) => read > dated.parsedAt + 1500 && read <= releasedAt);
      const timesOf = (reads) => evaluate(`JSON.stringify([...new Set(${JSON.stringify(reads)}.map((read) => new Date(read).toLocaleTimeString()))])`).then(JSON.parse);
      const earlyTimes = await timesOf(early);
      const lateTimes = await timesOf(late);
      const shown = (time) => dated.pane.includes('This is the row Monitor showed at ' + time);
      // The longest the page went without a tick between the parse and the release.
      let gap = 0;
      let previous = dated.parsedAt;
      for (const tick of dated.ticks.filter((value) => value >= dated.parsedAt && value <= releasedAt)) {
        gap = Math.max(gap, tick - previous);
        previous = tick;
      }
      gap = Math.max(gap, releasedAt - previous);
      const stalled = gap > 2000;
      const detail = `expected one of ${earlyTimes.join(" / ")} :: ${JSON.stringify({ parsedAt: dated.parsedAt, drawnAt: dated.drawnAt, releasedAt, early: early.length, late: late.length, gap })}`;
      // The hold must have separated the parse from the release, and the marked row must have
      // been drawn after that hold, or the run is unsettled: a row drawn before the hold was
      // released is not the row of the refresh whose log probe was held.
      if (!(dated.parsedAt > 0 && releasedAt >= dated.parsedAt + 3000 && dated.drawnAt >= dated.parsedAt + 3000) || early.length === 0) {
        unsettle("the held refresh's row time", JSON.stringify({ parsedAt: dated.parsedAt, drawnAt: dated.drawnAt, releasedAt, early: early.length }));
      } else if (earlyTimes.some(shown)) {
        // The row's time is shown to the second: it is one of the reads made right after the
        // answer was parsed, and none of the reads made after the slow probe was released.
        check("a row Monitor received is dated by the fetch that carried it, not by the end of a slow refresh", true, detail);
      } else if (stalled || lateTimes.some(shown)) {
        // The page was descheduled while the refresh was held, or the time shown is a read
        // made later than the product's own read is expected: the browser may have been
        // descheduled before the product read its clock, and the order is not established.
        unsettle("the held refresh's row time", (stalled ? `the page went ${Math.round(gap)} ms without a tick while the refresh was held :: ` : "the time shown is a read made more than a second and a half after the answer was parsed :: ") + detail);
      } else {
        check("a row Monitor received is dated by the fetch that carried it, not by the end of a slow refresh", false, detail);
      }
    }
  }

  // A request whose server start time is ahead of this device's clock: elapsed is unknown.
  aheadRow = true;
  await waitFor(() => evaluate("!!document.querySelector('.req-inspect[data-request=\"r-ahead\"]')"), "the row whose start is ahead of this clock", 20000);
  await waitFor(() => listed("r-ahead"), "the board holds the row whose start is ahead", 20000);
  await pickOption("inspector-request", "r-ahead");
  await waitFor(() => evaluate("document.querySelector('#inspector-pane-request').textContent.includes(\"This device's clock is behind the server's start time\")"), "the clock-ahead note", 20000);
  check("a request that started ahead of this device's clock shows no elapsed time rather than none", await evaluate(`(() => {
    const pane = document.querySelector('#inspector-pane-request');
    return window.__chosen('inspector-request') === 'r-ahead' && pane.textContent.includes('Elapsed')
      && !pane.textContent.includes('0 ms') && !pane.textContent.includes('600000') && !pane.textContent.includes('600,000');
  })()`));
  aheadRow = false;

  // An engine id can hold anything the server accepts, a quote included.
  const quoted = `[...document.querySelectorAll('.engine-id')].find((b) => b.textContent === 'e"3')`;
  quotedEngine = true;
  await waitFor(() => evaluate(`!!(${quoted})`), "the engine row whose id holds a quote", 20000);
  // A real press focuses the control before it activates it; a programmatic click does not.
  await evaluate(`(() => { const b = ${quoted}; b.focus(); b.click(); return true; })()`);
  await waitFor(() => evaluate(`${quoted}?.getAttribute('aria-pressed') === 'true'`), "the quoted engine is chosen", 20000);
  await sleep(300);
  const focusKept = await evaluate(`document.activeElement === ${quoted}`);
  quotedEngine = false;
  const rowGone = await waitFor(() => evaluate(`!(${quoted})`), "the quoted engine row goes away", 20000).then(() => true, () => false);
  check("an engine id that holds a quote can be chosen, keeps the focus and does not break the next refresh", focusKept && rowGone, `focus=${focusKept} gone=${rowGone}`);
  await evaluate(`[...document.querySelectorAll('.engine-id')].find((b) => b.textContent === 'e1').click(); true`);

  // A finished row Monitor shows that the board does not hold is shown as Monitor received
  // it, with nothing selected; when a sweep brings the same recorded row, that row is
  // selected: the same row, not something inferred from its id.
  await evaluate("document.querySelector('.inspector-head .btn-icon').click(); true");
  await sleep(400);
  // The finished rows are on the Requests & Rates tab.
  await evaluate(`document.querySelector('.monitor-tab[data-tab="requests"]').click(); true`);
  const FRESH = { ...ROW2, request_id: "r-fresh", session: "web-fresh", started_at_ms: now - 3000 };
  sweepBody = { requests: [ROW, ROW2, FRESH], active: [{ ...ACTIVE, started_at_ms: liveStartedAt }] };
  const pollsBeforeFresh = recentPoll;
  await waitFor(() => recentPoll >= pollsBeforeFresh + 1, "Monitor has refreshed", 20000);
  await sleep(400);
  await waitFor(() => evaluate("!!document.querySelector('.req-inspect[data-request=\"r-fresh\"]')"), "Monitor shows the new row", 20000);
  const freshRecord = await evaluate(`(() => {
    document.querySelector('.req-inspect[data-request="r-fresh"]').click();
    const pane = document.querySelector('#inspector-pane-request');
    return { value: window.__chosen('inspector-request'), pane: pane.textContent, phases: pane.querySelector('.lifecycle-phases') !== null };
  })()`);
  check("a finished row Monitor shows that the board does not hold is shown as Monitor received it, with nothing selected",
    freshRecord.value === '' && freshRecord.phases && freshRecord.pane.includes('This is the row Monitor showed at')
    && freshRecord.pane.includes('as Monitor received it') && freshRecord.pane.includes('web-fresh'),
    JSON.stringify(freshRecord));
  const freshSelected = await waitFor(() => evaluate("window.__chosen('inspector-request') === 'r-fresh'"), "the same recorded row is selected", 20000).then(() => true, () => false);
  check("the same recorded row is selected once the board's answer carries it", freshSelected && await evaluate(`(() => {
    const pane = document.querySelector('#inspector-pane-request').textContent;
    return pane.includes('web-fresh') && !pane.includes('This is the row Monitor showed');
  })()`));

  // A row the board held when the page last read it, clicked after its retention has run out,
  // is shown as Monitor received it: the board no longer holds it. The board is stopped when
  // it is clicked, so no sweep can bring it back.
  await waitFor(() => evaluate("window.__rows('inspector-request').includes('r-done')"), "the board holds the row Monitor shows", 20000);
  requestsRefuse = true;
  await waitFor(() => evaluate("document.querySelector('.inspector-status')?.dataset.state === 'error'"), "the board stops", 20000);
  requestsRefuse = false;
  await waitFor(() => evaluate("!!document.querySelector('.req-inspect[data-request=\"r-done\"]')"), "Monitor shows the row", 20000);
  const aged = await evaluate(`(() => {
    const real = Date.now.bind(Date);
    Date.now = () => real() + 62 * 60 * 1000;
    document.querySelector('.req-inspect[data-request="r-done"]').click();
    Date.now = real;
    const pane = document.querySelector('#inspector-pane-request');
    return { value: window.__chosen('inspector-request'), pane: pane.textContent, phases: pane.querySelector('.lifecycle-phases') !== null };
  })()`);
  await sleep(1500);
  const agedLater = await evaluate(`(() => { const pane = document.querySelector('#inspector-pane-request'); return { value: window.__chosen('inspector-request'), pane: pane.textContent }; })()`);
  check("a row clicked after its retention has run out is shown as Monitor received it, and stays so while the board is stopped",
    aged.value === '' && aged.phases && aged.pane.includes('This is the row Monitor showed at') && aged.pane.includes('as Monitor received it') && aged.pane.includes('web-done')
    && agedLater.value === '' && agedLater.pane.includes('as Monitor received it'),
    JSON.stringify({ aged: { value: aged.value, phases: aged.phases, pane: aged.pane.slice(0, 240) }, agedLater: { value: agedLater.value, pane: agedLater.pane.slice(0, 240) } }));
  // The board is started again the way a changed server build starts it.
  serverVersion = "test-2";
  await waitFor(() => evaluate("document.querySelector('.inspector-status')?.dataset.state === 'ok'"), "the board starts again", 20000);
  serverVersion = "test";
  await waitFor(() => evaluate("window.__rows('inspector-request').includes('r-done')"), "the board holds the row again", 20000);
  // The refusals this check caused are not the ones the later checks count.
  refusedPolls = 0;
  pollsAtFirstRefusal = -1;

  // The server restarted and its clock moved back: the row Monitor shows under an id the
  // board retains has the same id and the same start time as the board's row, and is another
  // request. The board does not hold the same recorded row, so the row Monitor shows is shown
  // as Monitor received it; and the board takes a finished row that differs under a retained
  // id for a new run, after which nothing from before it stays shown.
  await evaluate("document.querySelector('.inspector-head .btn-icon').click(); true");
  await sleep(400);
  const CHANGED = { ...ROW2, completion_tokens: 4, outcome: "ok", status: 200, finish_reason: "stop", decode_tokens_per_second: 12 };
  sweepBody = { requests: [ROW, CHANGED], active: [{ ...ACTIVE, started_at_ms: liveStartedAt }] };
  const pollsBeforeChanged = recentPoll;
  await waitFor(() => recentPoll >= pollsBeforeChanged + 1, "Monitor has refreshed", 20000);
  await sleep(400);
  // The row is clicked only once Monitor has drawn the changed row: a row still drawn from the
  // previous refresh is not the row this check means.
  await waitFor(() => evaluate(`(() => { const r = document.querySelector('.req-inspect[data-request="r-done"]')?.closest('tr'); return !!r && r.textContent.includes('12.0 tok/s'); })()`), "Monitor shows the changed row", 20000);
  const changedRecord = await evaluate(`(() => {
    document.querySelector('.req-inspect[data-request="r-done"]').click();
    const pane = document.querySelector('#inspector-pane-request');
    return { value: window.__chosen('inspector-request'), pane: pane.textContent, phases: pane.querySelector('.lifecycle-phases') !== null };
  })()`);
  check("a row under an id and start time the board retains, with other recorded fields, is not taken for the board's request",
    changedRecord.value === '' && changedRecord.phases && changedRecord.pane.includes('This is the row Monitor showed at')
    && changedRecord.pane.includes('web-done') && changedRecord.pane.includes('12.0 tok/s') && !changedRecord.pane.includes('not in the board'),
    JSON.stringify(changedRecord));
  const afterNewRun = await waitFor(() => evaluate("!document.querySelector('#inspector-pane-request').textContent.includes('This is the row Monitor showed')"), "the record from before the new run is gone", 20000).then(() => true, () => false);
  check("a finished row that differs under a retained id starts a new run, and nothing from before it stays shown",
    afterNewRun && await evaluate("window.__chosen('inspector-request') === '' && document.querySelector('#inspector-pane-request').textContent.includes('Choose a request to see its lifecycle')"));
  sweepBody = null;
  const pollsAfterChanged = recentPoll;
  await waitFor(() => recentPoll >= pollsAfterChanged + 2, "sweeps after the rows went back", 20000);
  await evaluate(`document.querySelector('.monitor-tab[data-tab="overview"]').click(); true`);
  await pickOption("inspector-request", "r-live");
  await waitFor(() => evaluate("window.__chosen('inspector-request') === 'r-live' && document.querySelector('#inspector-pane-request').textContent.includes('In flight in decode')"), "the in-flight request is chosen from the list", 20000);
  // The server pushes a request's finished row before it takes the request out of the in-flight
  // list, and reads the two lists one after the other: a sweep can carry the same request as in
  // flight and finished, and the next sweep can carry both again. That is one request finishing,
  // not a new run. Monitor is paused and a refresh that was already running has finished, so
  // that every answer from here is the board's. Each answer is parked and released by hand, and
  // the page says when the board has parsed it: that is one board sweep taken in.
  await evaluate(`document.querySelector('.monitor-pause').click(); true`);
  await waitFor(() => evaluate("document.querySelector('.monitor-pause').getAttribute('aria-pressed') === 'true'"), "Monitor is paused", 5000);
  const settledOverlap = await settleMonitor();
  const logsAtOverlap = logsSeen;
  if (!settledOverlap) unsettle("the sweeps taken by hand", "Monitor did not say that it had finished refreshing");
  parkTag = "overlap";
  parkCount = 0;
  parkedTagged.length = 0;
  const takeSweep = async (label) => takeParkedSweep(label);
  const chosen = () => evaluate(`(() => ({ chosen: window.__chosen('inspector-request'), rows: window.__rows('inspector-request'), finished: !!document.querySelector('#inspector-pane-request .outcome-badge'), pane: document.querySelector('#inspector-pane-request').textContent, labels: [...document.querySelectorAll('#inspector-request-list [role="option"]')].map((el) => el.textContent) }))()`);
  const liveActive = { ...ACTIVE, started_at_ms: liveStartedAt };
  // The finished row of the request the board has been following: one record with its in-flight
  // row, so the two agree in every field they both carry.
  const liveFinished = { ...ROW, request_id: "r-live", model: ACTIVE.model, engine: ACTIVE.engine, session: ACTIVE.session, prompt_tokens: ACTIVE.prompt_tokens, completion_tokens: ACTIVE.completion_tokens, started_at_ms: liveStartedAt };
  sweepBody = { requests: [ROW, liveFinished], active: [liveActive] };
  await takeSweep("the first overlapping sweep");
  await waitFor(() => evaluate("window.__chosen('inspector-request') === 'r-live' && !!document.querySelector('#inspector-pane-request .outcome-badge')"), "the chosen request is shown as finished", 10000);
  await takeSweep("the second overlapping sweep");
  await takeSweep("the third overlapping sweep");
  const overlap = await chosen();
  check("two sweeps that each carry a request as in flight and finished are one request, not a new run",
    overlap.chosen === 'r-live' && overlap.rows.includes('r-live') && overlap.finished
    && !overlap.pane.includes('Choose a request to see its lifecycle') && !overlap.pane.includes('In flight in decode'), JSON.stringify(overlap));
  // The overlap is over, and the finished row has left the server's ring while the in-flight
  // row is still listed: the page sees the request's own in-flight row with no finished row
  // beside it. That is ambiguous, and no number of sweeps makes it certain, so nothing is
  // cleared and nothing is merged: the finished row stands, and the in-flight row is shown as
  // a request of its own that may be the finished one.
  sweepBody = { requests: [ROW], active: [liveActive] };
  await takeSweep("the sweep that carries the in-flight row alone");
  const apart = await chosen();
  const apartKey = apart.rows.find((key) => key !== 'r-live' && key.startsWith('~r-live#')) ?? '';
  // The label is read from the option that carries the key kept apart, not from any option.
  const labelOf = (key) => evaluate(`(() => { const option = [...document.querySelectorAll('#inspector-request-list [role="option"]')].find((node) => node.dataset.value === ${JSON.stringify(key)}); return option === undefined ? null : { text: option.textContent, hasNote: option.querySelector('.picker-option-note') !== null }; })()`);
  const apartLabel = apartKey === '' ? null : await labelOf(apartKey);
  check("an in-flight row that can be the retained request's own row is kept apart from it, and nothing is cleared",
    apart.chosen === 'r-live' && apart.finished && apart.rows.includes('r-live') && apartKey !== ''
    && apartLabel !== null && apartLabel.hasNote && apartLabel.text.includes('may be the request finished under r-live'),
    JSON.stringify({ ...apart, apartLabel }));
  if (apartKey !== '') {
    await evaluate(`window.__pick('inspector-request', ${JSON.stringify(apartKey)}); true`);
    const apartPane = await evaluate("document.querySelector('#inspector-pane-request').textContent");
    check("a row kept apart says why it stands apart from the finished row",
      apartPane.includes('The server still lists this row as in flight') && apartPane.includes('keeps them apart'),
      JSON.stringify(apartPane.slice(0, 240)));
    await evaluate(`window.__pick('inspector-request', 'r-live'); true`);
  } else {
    unsettle("a row kept apart says why it stands apart from the finished row", "no row was kept apart");
  }
  // The writer is delayed across further sweeps: the row stays apart, under the same key, for
  // as long as the server lists it, and the board is never emptied.
  await takeSweep("the second sweep of a row that stays");
  await takeSweep("the third sweep of a row that stays");
  const stays = await chosen();
  const staysLabel = apartKey === '' ? null : await labelOf(apartKey);
  check("a row that can be the retained request's own row stays apart for as many sweeps as the server lists it",
    apartKey !== '' && stays.chosen === 'r-live' && stays.finished && stays.rows.includes(apartKey) && stays.rows.includes('r-live')
    && staysLabel !== null && staysLabel.hasNote && staysLabel.text.includes('may be the request finished under r-live'),
    JSON.stringify({ apartKey, stays, staysLabel }));
  // The server takes the row out: the row kept apart is lost, and the finished row stands.
  sweepBody = { requests: [ROW], active: [] };
  await takeSweep("the sweep in which the row is gone");
  const stood = await chosen();
  const stoodLabel = apartKey === '' ? null : await labelOf(apartKey);
  check("a request whose in-flight row was listed after its finished row stands as finished once the row is gone",
    stood.chosen === 'r-live' && stood.finished && stood.rows.includes('r-live')
    && (apartKey === '' || (stood.rows.includes(apartKey) && stoodLabel !== null && !stoodLabel.hasNote && !stoodLabel.text.includes('may be the request finished under r-live'))),
    JSON.stringify({ apartKey, stood, stoodLabel }));
  // A row that differs from the retained finished row in a recorded field cannot be that
  // request's own row: the board empties itself at once.
  sweepBody = { requests: [ROW], active: [{ ...liveActive, completion_tokens: liveActive.completion_tokens + 1 }] };
  await takeSweep("the sweep that carries a row of another run");
  const restarted = await chosen();
  check("an in-flight row that differs from the retained finished row in a recorded field is a new run at once",
    restarted.chosen === '' && restarted.rows.includes('r-live'), JSON.stringify(restarted));
  // A long model name does not hide why a row stands apart: the note is a line of its own in
  // the row, and it is shown in full.
  const LONG_MODEL = "a-model-name-long-enough-to-fill-a-narrow-row-of-the-list-and-more-0123456789";
  const longFinished = { ...liveFinished, model: LONG_MODEL };
  const longActive = { ...liveActive, model: LONG_MODEL };
  sweepBody = { requests: [ROW, longFinished], active: [longActive] };
  await takeSweep("the overlapping sweep of the long-named request");
  sweepBody = { requests: [ROW], active: [longActive] };
  await takeSweep("the sweep that carries the long-named row alone");
  const longKey = (await chosen()).rows.find((key) => key !== 'r-live' && key.startsWith('~r-live#')) ?? '';
  await evaluate("document.querySelector('#inspector-request').click(); true");
  await sleep(300);
  const longNote = longKey === '' ? null : JSON.parse(await evaluate(`JSON.stringify((() => {
    const option = [...document.querySelectorAll('#inspector-request-list [role="option"]')].find((node) => node.dataset.value === ${JSON.stringify(longKey)});
    const note = option === undefined ? null : option.querySelector('.picker-option-note');
    if (note === null) return { shown: false, text: null };
    const box = option.getBoundingClientRect();
    const r = note.getBoundingClientRect();
    const style = getComputedStyle(note);
    return { shown: r.height > 0 && r.top >= box.top - 1 && r.bottom <= box.bottom + 1 && note.scrollWidth <= note.clientWidth + 1 && note.scrollHeight <= note.clientHeight + 1 && style.whiteSpace !== 'nowrap' && style.display !== 'none', text: note.textContent };
  })())`));
  await key("Escape", "Escape", 27);
  if (longKey === '' || longNote === null) {
    // No row was kept apart, or the list has no row for it: the setup could not be established.
    unsettle("a long model name does not hide why a row stands apart", JSON.stringify({ longKey, longNote }));
  } else {
    // The row is there and its note is missing or cut off: that is a failure of the product.
    check("a long model name does not hide why a row stands apart: the note is a line of its own and is shown in full",
      longNote.shown && longNote.text !== null && longNote.text.includes('may be the request finished under r-live'),
      JSON.stringify({ longKey, longNote }));
  }
  // Monitor asked for nothing while those sweeps were taken by hand.
  if (logsSeen !== logsAtOverlap) unsettle("the sweeps taken by hand", "Monitor refreshed while the sweeps were taken by hand");
  // Nothing is left parked: an answer the board asked for after the last sweep taken by hand is
  // released with the body it was parked with, and the board goes back to the server's own rows.
  parkTag = null;
  sweepBody = null;
  for (const pending of parkedTagged.splice(0)) pending.release();
  // The board sweeps the server's own rows again before the section is left: the last sweep taken
  // by hand carried no cancelled row, and the checks that follow expect the board to hold it.
  await waitFor(() => listed("r-done"), "the board has swept the server's own rows again", 20000);
  await pickOption("inspector-request", "r-live");
  await waitFor(() => evaluate("window.__chosen('inspector-request') === 'r-live' && document.querySelector('#inspector-pane-request').textContent.includes('In flight in decode')"), "the in-flight request is chosen from the list", 20000);
  await evaluate(`document.querySelector('.monitor-pause').click(); true`);
  await waitFor(() => evaluate("document.querySelector('.monitor-pause').getAttribute('aria-pressed') === 'false'"), "Monitor is resumed", 5000);

  // An open list is fitted to the room it has once the body above it has been rebuilt. The
  // chosen request is in flight and its comparison list is open; the next sweep carries that
  // request as finished, so the body is rebuilt at another height and the comparison button
  // moves down with the list it carries. No sweep, scroll or resize follows to fit the list
  // again, so a list fitted to the room it had before the body was rebuilt is left where the
  // button was. The window is made a little shorter than the pane's content, so that the pane
  // already scrolls a little and its scrollbar is already there: the button's move is then a
  // change of the page's shape with nothing scrolled and nothing resized. Monitor is
  // paused and a refresh that was already running has finished, so that the sweeps released by
  // hand are the board's own.
  await evaluate(`document.querySelector('.monitor-pause').click(); true`);
  await waitFor(() => evaluate("document.querySelector('.monitor-pause').getAttribute('aria-pressed') === 'true'"), "Monitor is paused", 5000);
  const settledFit = await settleMonitor();
  const logsAtFit = logsSeen;
  if (!settledFit) unsettle("the sweeps taken by hand", "Monitor did not say that it had finished refreshing");
  parkTag = "fit";
  parkCount = 0;
  parkedTagged.length = 0;
  const takeFit = async (label) => takeParkedSweep(label);
  // The board is emptied and filled again with the rows this check serves: the in-flight request
  // and one finished row, so that the comparison list has two rows.
  liveStartedAt = now + 1;
  sweepBody = { requests: [ROW], active: [{ ...ACTIVE, started_at_ms: liveStartedAt }] };
  await takeFit("the sweep that empties the board");
  liveStartedAt = now;
  sweepBody = { requests: [ROW], active: [{ ...ACTIVE, started_at_ms: liveStartedAt }] };
  await takeFit("the sweep that fills it again");
  await waitFor(() => evaluate("window.__rows('inspector-request').includes('r-live') && !window.__rows('inspector-request').includes('r-done')"), "the board holds the in-flight request and one finished row", 10000);
  await pickOption("inspector-request", "r-live");
  await waitFor(() => evaluate("window.__chosen('inspector-request') === 'r-live' && document.querySelector('#inspector-pane-request').textContent.includes('In flight in decode')"), "the in-flight request is chosen", 20000);
  const underNow = async () => JSON.parse(await evaluate(`(() => {
    const pane = document.querySelector('#inspector-compare').closest('.inspector-pane');
    pane.scrollTop = 0;
    const p = pane.getBoundingClientRect();
    const b = document.querySelector('#inspector-compare').getBoundingClientRect();
    return JSON.stringify({ under: Math.round(b.top - p.top), height: Math.round(b.height), paneTop: Math.round(p.top), content: Math.round(pane.scrollHeight), client: Math.round(pane.clientHeight), paneW: pane.clientWidth, paneH: pane.clientHeight, rootW: document.querySelector('#inspector-compare').parentElement.offsetWidth, rootH: document.querySelector('#inspector-compare').parentElement.offsetHeight });
  })()`));
  // How far the finished body moves the button depends on the font. The finished row beside the
  // request has the same fields, so it is chosen first to measure that. A spacer under the list
  // then gives the pane the room for the button to move and still be in sight: a list whose
  // button leaves the pane is closed, not fitted.
  const fitRowKey = await evaluate("window.__rows('inspector-request').find((key) => key !== '' && key !== 'r-live')");
  await pickOption("inspector-request", fitRowKey);
  await waitFor(() => evaluate(`window.__chosen('inspector-request') === ${JSON.stringify(fitRowKey)} && document.querySelector('#inspector-pane-request .outcome-badge') !== null`), "the finished request is chosen", 20000);
  const finishedBody = await underNow();
  await pickOption("inspector-request", "r-live");
  await waitFor(() => evaluate("window.__chosen('inspector-request') === 'r-live' && document.querySelector('#inspector-pane-request').textContent.includes('In flight in decode')"), "the in-flight request is chosen", 20000);
  const unspaced = await underNow();
  const spacer = Math.max(0, (finishedBody.under - unspaced.under) - (unspaced.content - 20 - unspaced.under - unspaced.height - 8));
  await evaluate(`(() => {
    const el = document.createElement('div');
    el.id = 'fit-spacer';
    el.style.cssText = 'flex: none; height: ${spacer}px';
    document.querySelector('#inspector-pane-request').append(el);
    return true;
  })()`);
  const activeBody = await underNow();
  const listHeight = JSON.parse(await evaluate(`(async () => {
    const button = document.querySelector('#inspector-compare');
    const pane = button.closest('.inspector-pane');
    // The list can only be opened where its button is in sight: the pane is brought to it for
    // the measure and brought back afterwards.
    pane.scrollTop = pane.scrollHeight;
    await new Promise((resolve) => requestAnimationFrame(() => resolve()));
    button.click();
    await new Promise((resolve) => requestAnimationFrame(() => resolve()));
    const height = Math.round(document.querySelector('#inspector-compare-list').scrollHeight);
    if (button.getAttribute('aria-expanded') === 'true') button.click();
    pane.scrollTop = 0;
    return JSON.stringify(height);
  })()`));
  let windowHeight = activeBody.paneTop + activeBody.content - 20;
  await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: windowHeight, deviceScaleFactor: 1, mobile: false });
  await sleep(400);
  let beforeHere = await underNow();
  for (let round = 0; round < 3 && Math.abs(beforeHere.content - beforeHere.client - 20) > 2; round += 1) {
    windowHeight += beforeHere.content - beforeHere.client - 20;
    await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: windowHeight, deviceScaleFactor: 1, mobile: false });
    await sleep(400);
    beforeHere = await underNow();
  }
  // The room a list opened under the compare button has within the part of the pane that shows.
  const room = beforeHere.client - (beforeHere.under + beforeHere.height) - 8;
  const pressHere = async (selector) => {
    const r = JSON.parse(await evaluate(`(() => { const el = document.querySelector(${JSON.stringify(selector)}); const r = el.getBoundingClientRect(); const x = r.left + r.width / 2; const y = r.top + r.height / 2; return JSON.stringify({ x, y, hit: (() => { const at = document.elementFromPoint(x, y); return at !== null && (at === el || el.contains(at)); })() }); })()`));
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: r.x, y: r.y });
    await send("Input.dispatchMouseEvent", { type: "mousePressed", x: r.x, y: r.y, button: "left", buttons: 1, clickCount: 1 });
    await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: r.x, y: r.y, button: "left", buttons: 0, clickCount: 1 });
    await sleep(200);
    return r.hit;
  };
  const hitHere = await pressHere("#inspector-compare");
  const openedHere = await evaluate("window.__listState('inspector-compare')");
  // The sweep that finishes the chosen request is released by hand. The list is read by the
  // page itself, in the task in which the board's sweep first draws the request as finished:
  // a refresh that comes later cannot fit the list again before the reading is taken.
  await evaluate(`(() => {
    window.__fitCapture = null;
    window.__fitObserver = new MutationObserver(() => {
      if (window.__fitCapture !== null) return;
      if (!document.querySelector('#inspector-pane-request .outcome-badge')) return;
      const button = document.querySelector('#inspector-compare');
      const pane = button.closest('.inspector-pane');
      const root = button.parentElement;
      const b = button.getBoundingClientRect();
      window.__fitCapture = JSON.stringify({ state: window.__listState('inspector-compare'), scrollTop: pane.scrollTop, under: Math.round(b.top - pane.getBoundingClientRect().top), paneW: pane.clientWidth, paneH: pane.clientHeight, rootW: root.offsetWidth, rootH: root.offsetHeight });
      window.__fitObserver.disconnect();
    });
    window.__fitObserver.observe(document.querySelector('#inspector-pane-request'), { childList: true, subtree: true });
    return true;
  })()`);
  const fitActive = { ...ACTIVE, started_at_ms: liveStartedAt };
  const fitFinished = { ...ROW, request_id: "r-live", model: ACTIVE.model, engine: ACTIVE.engine, session: ACTIVE.session, prompt_tokens: ACTIVE.prompt_tokens, completion_tokens: ACTIVE.completion_tokens, started_at_ms: liveStartedAt };
  sweepBody = { requests: [ROW, fitFinished], active: [fitActive] };
  await takeFit("the sweep that finishes the chosen request");
  const captured = await settles(() => evaluate("window.__fitCapture"), 10000);
  const movedList = captured ? JSON.parse(await evaluate("window.__fitCapture")) : null;
  if (await evaluate("document.querySelector('#inspector-compare').getAttribute('aria-expanded') === 'true'")) {
    await evaluate("document.querySelector('#inspector-compare').click(); true");
  }
  await evaluate("document.querySelector('#fit-spacer').remove(); true");
  await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });
  await sleep(300);
  // The server's own in-flight row carries another start time than the finished row the board
  // holds for that id, so the board empties itself as for any new run.
  liveStartedAt = now + 1;
  parkTag = null;
  sweepBody = null;
  for (const pending of parkedTagged.splice(0)) pending.release();
  // The board goes back to the server's own rows: the chosen request is in flight again under the
  // finished row it holds, which is a new run, and the cancelled row comes back with it.
  await waitFor(() => evaluate("window.__chosen('inspector-request') === '' && window.__rows('inspector-request').includes('r-done')"), "the board holds the server's own rows again", 30000);
  await pickOption("inspector-request", "r-live");
  await waitFor(() => evaluate("window.__chosen('inspector-request') === 'r-live' && document.querySelector('#inspector-pane-request').textContent.includes('In flight in decode')"), "the in-flight request is chosen again", 20000);
  // Monitor asked for nothing while those sweeps were taken by hand: compared while it is
  // still paused, because resuming it starts a refresh of its own.
  if (logsSeen !== logsAtFit) unsettle("the sweeps taken by hand", "Monitor refreshed while the sweeps were taken by hand");
  await evaluate(`document.querySelector('.monitor-pause').click(); true`);
  await waitFor(() => evaluate("document.querySelector('.monitor-pause').getAttribute('aria-pressed') === 'false'"), "Monitor is resumed", 5000);
  // The run is unsettled, not failed, unless the room was established, the list really opened
  // under its button, the pane really did not scroll, the button is still in sight after its
  // move (a list whose button is out of sight is closed), the button's move would really have
  // carried a list left where it was past the bottom of the part of the pane that shows, and
  // nothing the list is fitted to changed its size across the sweep.
  const grew = movedList ? movedList.under - beforeHere.under : 0;
  const wouldCross = grew + 2 + listHeight > room + 8;
  const inSight = !!movedList && movedList.under + beforeHere.height <= movedList.paneH;
  const range = beforeHere.content - beforeHere.client;
  const sameSize = !!movedList && movedList.paneW === beforeHere.paneW && movedList.paneH === beforeHere.paneH
    && movedList.rootW === beforeHere.rootW && movedList.rootH === beforeHere.rootH;
  if (!hitHere || !openedHere.open || openedHere.up || !openedHere.inside || room < listHeight
    || Math.abs(range - 20) > 2 || !sameSize || movedList.scrollTop !== 0 || !inSight || !wouldCross) {
    unsettle("the comparison list before the body is rebuilt",
      JSON.stringify({ grew, hitHere, openedHere, beforeHere, activeBody, finishedBody, spacer, listHeight, room, range, sameSize, inSight, movedList }));
  } else {
    check("an open list is fitted again when a sweep rebuilds the body above it at another height, with nothing scrolled",
      movedList.state.open && movedList.state.inside && movedList.state.first && movedList.state.last,
      JSON.stringify({ grew, listHeight, room, openedHere, movedList }));
  }

  // A refused key is a terminal failure of the board: named, not retried in a loop, history kept.
  // Monitor fetches the same endpoint on its own refresh, so the two checks below leave it:
  // from here the count is the board's alone.
  await evaluate(`document.querySelector('.nav a[data-view="chat"]').click(); true`);
  await waitFor(() => evaluate("!document.querySelector('#view-chat').hidden && document.querySelector('#view-monitor').hidden"), "chat view");
  await sleep(1500);
  requestsRefuse = true;
  await waitFor(() => evaluate("document.querySelector('.inspector-status')?.dataset.state === 'error'"), "board failure");
  await sleep(7000);
  const refused = JSON.parse(await evaluate(`JSON.stringify((() => {
    const status = document.querySelector('.inspector-status').textContent;
    const retained = window.__rows('inspector-request').length - 1;
    // The request that was in flight when the sweep failed is no longer drawn as in flight.
    // What is retained is what the last sweep showed: the in-flight request, the row without
    // a server id and the cancelled row.
    const pane = document.querySelector('#inspector-pane-request').textContent;
    return { status, retained, rows: window.__rows('inspector-request'), chosen: window.__chosen('inspector-request'), pane };
  })())`));
  check("a refused key stops the board with a named failure and is not retried",
    refusedPolls === 1 && recentPoll === pollsAtFirstRefusal
    && refused.status.includes('the API key was refused') && refused.status.includes(refused.retained + ' retained requests are history') && refused.retained === 3
    && refused.pane.includes('not visible') && !refused.pane.includes('In flight in'),
    JSON.stringify({ refusedPolls, recentPoll, pollsAtFirstRefusal, ...refused, pane: refused.pane.slice(0, 900) }));

  // With the board stopped, a reply's request is not looked up either, and nothing is asked
  // for on its behalf.
  const chosenWhileStopped = await evaluate(`(() => { ${clickInspect(0)} return ${requestState}; })()`);
  check("a reply chosen while the board is stopped is not waited for", unresolved(chosenWhileStopped) && recentPoll === pollsAtFirstRefusal);

  // Reopening the panel and going back to the Request tab is not a reason to retry it either.
  await evaluate("document.querySelector('.inspector-head .btn-icon').click(); true");
  await sleep(300);
  await evaluate("document.querySelector('#drawer-button').click(); true");
  await evaluate("document.querySelector('#inspector-tab-request').click(); true");
  await sleep(6500);
  check("reopening the Request tab does not retry a refused key", refusedPolls === 1 && recentPoll === pollsAtFirstRefusal
    && await evaluate("document.querySelector('.inspector-status').dataset.state === 'error'"));

  // A different server build is one of the two things that start a terminal board again. With
  // the refusal lifted, nothing polls the board while the Request tab is not showing, and a
  // reply being streamed does not make it poll either.
  requestsRefuse = false;
  serverVersion = "test-2";
  await waitFor(() => evaluate("document.querySelector('.inspector-status')?.dataset.state === 'ok'"), "board restarted", 20000);
  // Any request that was already on its way is waited out first; the count must then stay
  // put for a while.
  const quietPolls = async () => {
    let quiet = 0;
    for (let i = 0; i < 120 && quiet < 4; i += 1) {
      const seen = recentPoll;
      await sleep(500);
      quiet = recentPoll === seen ? quiet + 1 : 0;
    }
    return recentPoll;
  };
  // On the Sampling tab.
  await evaluate("document.querySelector('#inspector-tab-sampling').click(); true");
  const pollsOnSampling = await quietPolls();
  await streamReply("A reply streamed while the Sampling tab is showing.", "r-chat4");
  check("a reply streamed while the Sampling tab is showing does not poll the request board", recentPoll === pollsOnSampling, `before=${pollsOnSampling} after=${recentPoll}`);
  // Closed: the panel is closed first, what was in flight is waited out, and the count and
  // the status text are read as the baseline only then.
  await evaluate("document.querySelector('.inspector-head .btn-icon').click(); true");
  const pollsAtClose = await quietPolls();
  const statusAtClose = await evaluate("document.querySelector('.inspector-status').textContent");
  await streamReply("A reply streamed while the inspector is closed.", "r-chat5");
  await sleep(7500);
  check("the board is not polled while the inspector is closed, and a reply streamed then does not poll it either", recentPoll === pollsAtClose && await evaluate(`(() => {
    return !document.querySelector('#app').classList.contains('inspector-open')
      && document.querySelector('.inspector-status').textContent === ${JSON.stringify(statusAtClose)};
  })()`), `atClose=${pollsAtClose} after=${recentPoll}`);

  // A recovery must not be lost behind an answer to a request that was sent before it: that
  // request is abandoned, and a refusal that reaches it late does not stop the board. A key the
  // server accepts is such a recovery, and it takes effect at once, while the board's request
  // is still in flight.
  await evaluate("document.querySelector('#drawer-button').click(); true");
  await evaluate("document.querySelector('#inspector-tab-request').click(); true");
  // The board's next request is held by the page and ignores its cancellation, so that the late
  // answer can really reach the page; the test refuses it once the replacement has begun.
  await evaluate("window.__lateRefusal = true; true");
  await waitFor(() => evaluate("window.__late !== null"), "the board's request is held", 20000);
  const pollsWhenHeld = recentPoll;
  holdSession = true;
  await evaluate(`(() => {
    document.querySelector('#auth-trigger').click();
    const input = document.querySelector('#auth-bar-input');
    input.value = 'harness-key';
    document.querySelector('#auth-bar').requestSubmit();
    return true;
  })()`);
  await waitFor(() => heldSession !== null, "the key is sent", 10000);
  heldSession(204, "application/json", "");
  heldSession = null;
  holdSession = false;
  const askedAgain = await waitFor(() => recentPoll >= pollsWhenHeld + 1, "the board has asked again", 15000).then(() => true, () => false);
  const ordering = JSON.parse(await evaluate("JSON.stringify({ heldAt: window.__lateAt, replacementAt: window.__replacementAt, signalled: window.__lateSignal === null ? null : window.__lateSignal.aborted })"));
  // The refusal reaches the page only now, after the replacement began.
  await evaluate(`(() => {
    window.__lateResolve(new Response(JSON.stringify({ error: { message: "unauthorized", code: "unauthorized" } }), { status: 401, headers: { "Content-Type": "application/json" } }));
    window.__lateRefused = true;
    return true;
  })()`);
  await sleep(7000);
  const afterRecovery = await evaluate(`(() => { const s = document.querySelector('.inspector-status'); return { state: s?.dataset.state ?? null, text: s?.textContent ?? '' }; })()`);
  const recovered = recentPoll > pollsWhenHeld + 1 && afterRecovery.state === 'ok';
  // The replacement began while the held request was still inside its own four-second
  // deadline: that is what makes the refusal an answer to an abandoned request rather than to
  // the current one. A run too slow to establish that ordering does not pass; it is unsettled.
  const replacementAfter = ordering.replacementAt === null || ordering.heldAt === null ? null : Math.round(ordering.replacementAt - ordering.heldAt);
  const established = replacementAfter !== null && replacementAfter < 3500;
  const recoveryDetail = `askedAgain=${askedAgain} replacementAfter=${replacementAfter}ms signalled=${ordering.signalled} refused=${await evaluate("window.__lateRefused === true")} recovered=${recovered} state=${afterRecovery.state}`;
  // A board that did not ask again within the wait did not recover at all: that is a failure
  // of the product, not a run that was too slow to establish the ordering.
  if (!askedAgain) check("a recovery is not lost behind a refusal that reaches a request sent before it", false, recoveryDetail);
  else if (!established) unsettle("a recovery is not lost behind a refusal that reaches a request sent before it", recoveryDetail);
  else check("a recovery is not lost behind a refusal that reaches a request sent before it", ordering.signalled === true && recovered, recoveryDetail);
  await evaluate(`document.querySelector('.nav a[data-view="monitor"]').click(); true`);
  await waitFor(() => evaluate("!document.querySelector('#view-monitor').hidden"), "monitor view again");

  // Switch to Monitor -> Events tab
  await evaluate(`document.querySelector('.monitor-tab[data-tab="events"]').click(); true`);
  await waitFor(() => evaluate("document.querySelector('.log-tail')?.scrollTop > 0"), "event tail follows newest");
  check("event tail starts at the bottom", await evaluate(`(() => {
    const tail = document.querySelector(".log-tail");
    return tail.scrollTop + tail.clientHeight >= tail.scrollHeight - 4;
  })()`));
  const eventCount = await evaluate(`(() => {
    const tail = document.querySelector(".log-tail");
    tail.scrollTop = 40;
    tail.focus({ preventScroll: true });
    document.querySelector(".monitor-refresh").click();
    return tail.childElementCount;
  })()`);
  await waitFor(() => evaluate(`document.querySelector(".log-tail")?.childElementCount > ${eventCount}`), "new events after refresh");
  const tailCheck = await evaluate(`(() => {
    const tail = document.querySelector(".log-tail");
    return {
      ok: tail.scrollTop === 40 && document.activeElement === tail,
      scrollTop: tail.scrollTop,
      scrollHeight: tail.scrollHeight,
      clientHeight: tail.clientHeight,
      active: document.activeElement ? document.activeElement.tagName + "." + document.activeElement.className : "null",
    };
  })()`);
  check("event tail preserves reading position and keyboard focus", tailCheck.ok, JSON.stringify(tailCheck));
  await evaluate(`document.querySelector('button[data-log-filter="downloads"]').click(); true`);
  check("event category filter narrows to download lines", await evaluate(`(() => {
    const lines = [...document.querySelectorAll(".log-tail .log-line")].map(el => el.textContent);
    return lines.length > 0 && lines.every(l => l.includes("Download"));
  })()`));

  // #internals redirects to Monitor's MoE routing tab and defaults to live mode.
  await evaluate('location.hash = "#internals"; true');
  await waitFor(() => evaluate("document.querySelector('.monitor-tab[data-tab=\"routing\"]')?.getAttribute('aria-selected') === 'true'"), "internals redirect");
  check("#internals opens Monitor MoE routing in live mode with opt-in sample button", await evaluate(`(() => {
    const pane = document.querySelector('.monitor-routing-pane');
    return !!pane && pane.textContent.includes('Load recorded sample');
  })()`));

  // Models: top capacity + engines + downloads band, Discover tab with sort/presets/single-quant download, Installed & Local tab.
  await evaluate('location.hash = "#models"; true');
  await waitFor(() => evaluate('!document.querySelector("#view-models").hidden'), "Models view");
  await waitFor(() => evaluate('document.querySelector(".models-capacity").innerText.includes("7.0 GiB") && document.querySelector(".models-capacity").innerText.includes("50.0 GiB")'), "server capacity with free SSD");
  check("top status band shows capacity with real free SSD and running engines", await evaluate(`(() => {
    const headings = [...document.querySelectorAll(".models-top-band h2")];
    return ["Server capacity", "Running engines"].every(label =>
      headings.some(heading => heading.textContent === label && heading.getClientRects().length > 0));
  })()`));
  await waitFor(() => evaluate(`!!document.querySelector('#view-models button[aria-label="Show engine e1 in the inspector"]')`), "engine row");
  check("Models selects an engine in the shell inspector", await evaluate(`(() => {
    document.querySelector('#view-models button[aria-label="Show engine e1 in the inspector"]').click();
    const line = document.querySelector('.inspector-line').textContent;
    const opened = document.querySelector('#app').classList.contains('inspector-open') && !document.querySelector('#inspector-pane-request').hidden;
    document.querySelector('.inspector-head .btn-icon').click();
    return opened && line.includes('Engine: e1') && !line.includes('Engine: e2') && line.includes('fake') && line.includes('ready');
  })()`));
  await waitFor(() => evaluate('!document.querySelector("#models-downloads").hidden && document.querySelector("#models-downloads").textContent.includes("1 active")'), "inline downloads section");
  check("inline downloads clear finished entries and keep active entries", await evaluate(`(() => {
    const section = document.querySelector("#models-downloads");
    if (section.hidden || !section.textContent.includes("org/finished")) return false;
    [...section.querySelectorAll("button")].find(button => button.textContent === "Clear finished").click();
    return !section.textContent.includes("org/finished") && section.textContent.includes("org/active");
  })()`));
  await evaluate(`(() => {
    const form = document.querySelector('#view-models form.models-search');
    form.querySelector("input").value = "test";
    form.requestSubmit();
    return true;
  })()`);
  await waitFor(() => evaluate('document.querySelector("#view-models").textContent.includes("No models match your search.")'), "empty search");
  await evaluate(`(() => {
    const form = document.querySelector('#view-models form.models-search');
    form.querySelector("select").value = "gguf";
    form.requestSubmit();
    return true;
  })()`);
  await waitFor(() => evaluate('document.querySelector("#view-models").textContent.includes("Access required")'), "gated result");
  check("filtered search shows gated repository without a Download button", await evaluate(`(() => {
    const result = document.querySelector('#view-models a[href="https://huggingface.co/org/model-gguf"]');
    return !!result && !result.closest("article").querySelector("button");
  })()`));
  check("download is available before opening comparison", await evaluate(`(() => {
    const download = document.querySelector('#view-models button[aria-label="Download full revision for org/open-gguf"]');
    const details = document.getElementById("models-fit-1");
    return download?.getClientRects().length > 0 && details?.hidden;
  })()`));
  await evaluate(`document.querySelector('button[aria-controls="models-fit-1"]').click(); true`);
  await waitFor(() => evaluate('document.querySelector("#view-models").textContent.includes("Recommended starting point")'), "quant recommendation");
  check("model fit contrasts recommended GGUF with direct single-quant download", await evaluate(`(() => {
    const view = document.querySelector("#view-models");
    const hasQuantBtn = !!document.querySelector('button[aria-label="Download model-Q4_K_M for org/open-gguf"]');
    return hasQuantBtn
      && view.textContent.includes("VRAM only")
      && view.textContent.includes("VRAM → RAM → SSD streaming candidate")
      && view.textContent.includes("Download full revision · 10.0 GiB")
      && [...view.querySelectorAll("a")].some(link => link.href.endsWith("/model-Q4_K_M.gguf"));
  })()`));
  await evaluate(`document.querySelector('button[data-models-tab="local"]').click(); true`);
  check("Installed & Local tab exposes local path serve form, cache filter, and Remove action", await evaluate(`(() => {
    const removeBtn = document.querySelector('button[aria-label="Remove org/cached-model from local cache"]');
    return !!document.querySelector('.models-local-serve')
      && !!document.querySelector('.models-cache-toolbar')
      && !!removeBtn && !removeBtn.disabled;
  })()`));
  // Contrast of the bar's text against its background, in both themes. The
  // system preference is emulated, so the result does not depend on the host
  // (headless Chromium here reports dark).
  const contrast = `(() => {
    const parse = (value) => (value.match(/[\\d.]+/g) || []).slice(0, 3).map(Number);
    const lum = (rgb) => {
      const [r, g, b] = rgb.map(v => { const c = v / 255; return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const bgOf = (el) => {
      for (let node = el; node; node = node.parentElement) {
        const color = getComputedStyle(node).backgroundColor;
        if (color && color !== 'transparent' && !color.startsWith('rgba(0, 0, 0, 0)')) return parse(color);
      }
      return [255, 255, 255];
    };
    const ratio = (el) => {
      const a = lum(parse(getComputedStyle(el).color));
      const b = lum(bgOf(el));
      const [hi, lo] = a > b ? [a, b] : [b, a];
      return (hi + 0.05) / (lo + 0.05);
    };
    const row = (selector) => {
      const el = document.querySelector(selector);
      return { ratio: ratio(el), color: getComputedStyle(el).color, bar: getComputedStyle(document.querySelector('#status-bar')).backgroundColor };
    };
    return JSON.stringify({
      value: row('.status-fact-value'),
      label: row('.status-fact-label'),
      state: row('.status-state'),
      range: row('.status-range button'),
    });
  })()`;
  const scheme = async (value) => {
    await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value }] });
    await waitFor(() => evaluate(`!document.documentElement.dataset.theme && window.matchMedia('(prefers-color-scheme: ${value})').matches`), `${value} colour scheme`, 10000);
    return JSON.parse(await evaluate(contrast));
  };
  const light = await scheme("light");
  check("status bar text meets 4.5:1 contrast in the light theme", Object.values(light).every(v => v.ratio >= 4.5), JSON.stringify(light));
  const dark = await scheme("dark");
  check("status bar text meets 4.5:1 contrast in the dark theme", Object.values(dark).every(v => v.ratio >= 4.5), JSON.stringify(dark));
  check("the two themes really differed", light.value.color !== dark.value.color && light.value.bar !== dark.value.bar);

  // Explicit rollback: ?statusbar=0 hides the bar although the saved
  // setting is still "on".
  check("the status bar is still on before the rollback check", await evaluate(
    "document.querySelector('#status-bar').hidden === false && JSON.parse(localStorage.getItem('fifi-settings')).statusBar === true"
  ));
  await send("Page.navigate", { url: BASE + "/?statusbar=0" });
  // The bar's own controls exist once the app has started, so the wait
  // cannot pass on the static page before the script has run.
  await waitFor(() => evaluate("!!document.querySelector('#status-bar .status-controls') && document.querySelector('#status-bar').hidden === true"), "status bar hidden by URL", 20000);
  check("?statusbar=0 hides the status bar although the setting is on", await evaluate(
    "document.querySelector('#status-bar').hidden === true && JSON.parse(localStorage.getItem('fifi-settings')).statusBar === true && document.querySelector('#status-bar-toggle').getAttribute('aria-pressed') === 'false'"
  ));
  // A key whose keeping the page could not confirm: the page says what it knows, and no
  // more. The slot is written and cannot be read back, so whether the tab's storage holds
  // the key is not known to the page; and the server does not exchange keys for a session
  // (404), so nothing has tried the key.
  sessionUnsupported = true;
  await evaluate(`(() => {
    const original = Storage.prototype.getItem;
    window.__keyGetItem = original;
    Storage.prototype.getItem = function (name) {
      if (window.__keyReadBackFails === true && name === "fifi.api-key") throw new Error("read-back refused");
      return original.call(this, name);
    };
    window.__keyReadBackFails = true;
    const bar = document.querySelector('#auth-bar');
    if (bar.hidden) document.querySelector('#auth-trigger').click();
    const input = document.querySelector('#auth-bar-input');
    input.value = 'harness-key';
    bar.requestSubmit();
    return true;
  })()`);
  const unconfirmed = await waitFor(() => evaluate(`(() => {
    const text = document.querySelector('#auth-bar-reason').textContent;
    return text.includes('cannot say yet whether the key works') ? text : '';
  })()`), "the auth bar's notice for a key that was not exchanged", 10000).then((text) => text, () => "");
  check("a key the page could not confirm in storage, on a server that does not exchange keys, is not said to work or to be replaced",
    unconfirmed !== "" && !unconfirmed.includes("The key works") && !unconfirmed.includes("would use the earlier key") && !unconfirmed.includes("would not replace"), unconfirmed);
  // The server does exchange it for a session (204): the session is set, and that the
  // browser removed the key the tab keeps could not be confirmed.
  sessionUnsupported = false;
  await evaluate(`(() => {
    const input = document.querySelector('#auth-bar-input');
    input.value = 'harness-key';
    document.querySelector('#auth-bar').requestSubmit();
    return true;
  })()`);
  const sessionNotice = await waitFor(() => evaluate(`(() => {
    const text = document.querySelector('#auth-bar-reason').textContent;
    return text.includes('The session is set') ? text : '';
  })()`), "the auth bar's notice for a session", 10000).then((text) => text, () => "");
  check("a session set with a key removal that could not be confirmed is said to be set, and that the removal could not be confirmed",
    sessionNotice.includes("The session is set") && sessionNotice.includes("Key removed from this page.") && sessionNotice.includes("could not be confirmed")
      && !sessionNotice.includes("would not remove") && sessionNotice.includes("Close the tab to be sure it is gone"), sessionNotice);
  // The auth bar's own Forget control says the same of a removal it could not confirm. What it
  // said of the session that was set is over once the bar handles a removal of its own: the
  // bar then says what the Forget did and nothing else, and that is what is waited for, so
  // that the notice of the session is not taken for the notice of the Forget.
  await evaluate("document.querySelector('#auth-bar-forget').click(); true");
  const forgetNotice = await waitFor(() => evaluate(`(() => {
    const text = document.querySelector('#auth-bar-reason').textContent;
    return text.includes('Key removed from this page.') && !text.includes('The session is set') ? text : '';
  })()`), "the auth bar's notice for a forgotten key", 10000).then((text) => text, () => "");
  check("a key forgotten in the auth bar with a removal that could not be confirmed is said to be removed from the page, and no more",
    forgetNotice.includes("could not be confirmed") && !forgetNotice.includes("would not remove") && forgetNotice.includes("Close the tab to be sure it is gone"), forgetNotice);
  // The About panel says the same of its own field, and its standing note follows what is
  // known: a save that could not be confirmed, and a removal that could not be confirmed.
  await evaluate("window.location.hash = '#about'; true");
  await waitFor(() => evaluate("document.querySelector('#view-about').hidden === false && document.querySelector('#about-api-key') !== null"), "the About panel", 10000);
  const aboutReasons = JSON.parse(await evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const reason = row.parentElement.querySelector('.notice');
    const input = document.querySelector('#about-api-key');
    input.value = 'harness-key';
    row.querySelector('.btn-primary').click();
    const set = reason.textContent;
    const noteAfterSet = row.nextElementSibling.textContent;
    const buttons = row.querySelectorAll('button');
    buttons[buttons.length - 1].click();
    const removed = reason.textContent;
    const noteAfterRemoved = row.nextElementSibling.textContent;
    return JSON.stringify({ set, removed, noteAfterSet, noteAfterRemoved });
  })()`));
  check("the About panel says that a key it could not confirm in storage is set for this page, and that its removal could not be confirmed, and its note claims no more",
    aboutReasons.set.includes("Key set for this page.") && aboutReasons.set.includes("could not be confirmed") && !aboutReasons.set.includes("this page only")
      && aboutReasons.removed.includes("Key removed from this page.") && aboutReasons.removed.includes("could not be confirmed") && !aboutReasons.removed.includes("would not remove")
      && !aboutReasons.noteAfterSet.includes("a reload keeps it") && aboutReasons.noteAfterSet.includes("cannot say whether the browser keeps a key")
      && !aboutReasons.noteAfterRemoved.includes("a reload keeps it") && aboutReasons.noteAfterRemoved.includes("cannot say whether the browser keeps a key"),
    JSON.stringify(aboutReasons));
  // The notice of a Save and the standing note are told by one read: when a later read fails,
  // both say that the keeping of the key could not be confirmed, and when reads work again,
  // both say what the tab's storage holds.
  const laterRead = JSON.parse(await evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const reason = row.parentElement.querySelector('.notice');
    const input = document.querySelector('#about-api-key');
    const note = () => row.nextElementSibling.textContent;
    // The override of the slot's read stays in place; only what it does is changed.
    window.__keyReadBackFails = false;
    input.value = 'harness-key';
    row.querySelector('.btn-primary').click();
    const confirmedNotice = reason.textContent;
    const confirmedNote = note();
    window.__keyReadBackFails = true;
    window.dispatchEvent(new Event('focus'));
    const failedNotice = reason.textContent;
    const failedNote = note();
    window.__keyReadBackFails = false;
    window.dispatchEvent(new Event('focus'));
    const againNotice = reason.textContent;
    const againNote = note();
    return JSON.stringify({ confirmedNotice, confirmedNote, failedNotice, failedNote, againNotice, againNote });
  })()`));
  check("the About panel's save notice and its note follow one fresh read: a later read that fails makes both say that the key's keeping could not be confirmed",
    laterRead.confirmedNotice.includes("Key set for this tab.") && laterRead.confirmedNote.includes("holds a key")
      && laterRead.failedNotice.includes("Key set for this page.") && laterRead.failedNotice.includes("could not be confirmed") && !laterRead.failedNotice.includes("Key set for this tab.")
      && laterRead.failedNote.includes("cannot say whether the browser keeps a key")
      && laterRead.againNotice.includes("Key set for this tab.") && laterRead.againNote.includes("holds a key"),
    JSON.stringify(laterRead));
  // A key removed outside the page's own controls is not described as kept once the About
  // panel is shown again.
  const outsideBefore = await evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    sessionStorage.removeItem('fifi.api-key');
    const before = row.nextElementSibling.textContent;
    window.location.hash = '#chat';
    return before;
  })()`);
  await waitFor(() => evaluate("document.querySelector('#view-chat').hidden === false"), "the chat view", 10000);
  await evaluate("window.location.hash = '#about'; true");
  await waitFor(() => evaluate("document.querySelector('#view-about').hidden === false"), "the About panel again", 10000);
  const outsideAfter = JSON.parse(await evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    return JSON.stringify({ note: row.nextElementSibling.textContent, notice: row.parentElement.querySelector('.notice').textContent });
  })()`));
  check("a key removed outside the page's controls is not described as kept once the About panel is shown again",
    outsideAfter.note === "No key is kept for this tab's session." && outsideAfter.notice.includes("keeps no key for this tab"),
    JSON.stringify({ outsideBefore, outsideAfter }));
  // Back to what the page had: the slot is read back again, the bar is closed, and the chat
  // is shown. With the slot readable again, the About note says what the tab's storage holds.
  const confirmed = JSON.parse(await evaluate(`(() => {
    window.__keyReadBackFails = false;
    Storage.prototype.getItem = window.__keyGetItem;
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const input = document.querySelector('#about-api-key');
    const note = () => row.nextElementSibling.textContent;
    input.value = 'harness-key';
    row.querySelector('.btn-primary').click();
    const kept = note();
    const buttons = row.querySelectorAll('button');
    buttons[buttons.length - 1].click();
    const none = note();
    window.location.hash = '';
    document.querySelector('#auth-bar-close').click();
    return JSON.stringify({ kept, none });
  })()`));
  check("with the tab's storage readable, the About note says that it holds a key and then that it holds none",
    confirmed.kept.includes("holds a key") && confirmed.kept.includes("only if that storage still holds it then and can be read then") && confirmed.none === "No key is kept for this tab's session.", JSON.stringify(confirmed));
  await waitFor(() => evaluate("document.querySelector('#view-chat').hidden === false && document.querySelector('#auth-bar').hidden === true"), "the chat view with the auth bar closed", 10000);

  // The notice of a Save is about the key that was saved: when another party puts a different
  // key in the tab's storage, the key saved here is not described as kept. The replacement is
  // made in this very document, which raises no event, so the notice is right only because the
  // page reads the storage again while the panel is on screen.
  await evaluate("window.location.hash = '#about'; true");
  await waitFor(() => evaluate("document.querySelector('#view-about').hidden === false && document.querySelector('#about-api-key') !== null"), "the About panel for a replaced key", 10000);
  const replaced = JSON.parse(await evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const reason = row.parentElement.querySelector('.notice');
    const input = document.querySelector('#about-api-key');
    input.value = 'harness-key';
    row.querySelector('.btn-primary').click();
    const saved = reason.textContent;
    sessionStorage.setItem('fifi.api-key', 'another-key');
    return JSON.stringify({ saved });
  })()`));
  const replacedLater = await waitFor(() => evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const text = row.parentElement.querySelector('.notice').textContent;
    return text.includes('keeps another key') ? JSON.stringify({ notice: text, note: row.nextElementSibling.textContent }) : '';
  })()`), "the About notice for a replaced key", 3000).then((text) => text, () => "");
  const replacedAfter = replacedLater === "" ? { notice: "", note: "" } : JSON.parse(replacedLater);
  check("a key another party put in the tab's storage is not described as the one that was saved",
    replaced.saved.includes("Key set for this tab.") && replacedAfter.notice.includes("keeps another key for this tab, not the one set here")
      && !replacedAfter.notice.includes("Key set for this tab.") && replacedAfter.note.includes("holds a key"),
    JSON.stringify({ replaced, replacedAfter }));
  // The slot is emptied by another party, again in this very document: what the notice says of
  // a reload is that the tab will have no key of its own to send, not that it will be asked for
  // one — the server decides that when it answers.
  await evaluate("sessionStorage.removeItem('fifi.api-key'); true");
  const emptied = await waitFor(() => evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const text = row.parentElement.querySelector('.notice').textContent;
    return text.includes('keeps no key for this tab') ? JSON.stringify({ notice: text, note: row.nextElementSibling.textContent }) : '';
  })()`), "the About notice for an emptied slot", 3000).then((text) => text, () => "");
  const emptiedAfter = emptied === "" ? { notice: "", note: "" } : JSON.parse(emptied);
  check("a slot another party emptied is not said to make a reload ask for a key",
    emptiedAfter.notice.includes("a reload has no key of its own to send") && !emptiedAfter.notice.includes("asks for")
      && emptiedAfter.note === "No key is kept for this tab's session.",
    JSON.stringify(emptiedAfter));
  // A change made by another document of this tab — a same-origin frame — is told by the
  // browser: the notice follows it at once, without waiting for the page's own reading.
  await evaluate(`(() => {
    const frame = document.createElement('iframe');
    frame.id = 'key-frame';
    frame.srcdoc = '<script>sessionStorage.setItem("fifi.api-key", "harness-key")</script>';
    document.body.append(frame);
    return true;
  })()`);
  const framed = await waitFor(() => evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const text = row.parentElement.querySelector('.notice').textContent;
    return text.includes('Key set for this tab.') ? text : '';
  })()`), "the About notice for the key a frame put back", 500).then((text) => text, () => "");
  check("a key another document of the tab put back is told of by the browser, and the About notice follows it at once", framed !== "", framed);
  await evaluate("document.querySelector('#key-frame')?.remove(); true");
  // The same with the event the browser sends, sent here by hand: the notice follows the slot
  // as the event arrives, before any reading of the page's own.
  const evented = JSON.parse(await evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const reason = row.parentElement.querySelector('.notice');
    sessionStorage.setItem('fifi.api-key', 'another-key');
    const before = reason.textContent;
    window.dispatchEvent(new StorageEvent('storage', { key: 'fifi.api-key', newValue: 'another-key', storageArea: sessionStorage }));
    return JSON.stringify({ before, after: reason.textContent });
  })()`));
  check("the browser's storage event makes the About notice follow the slot as it arrives",
    !evented.before.includes("keeps another key") && evented.after.includes("keeps another key for this tab"), JSON.stringify(evented));

  // The auth bar's notice of a key it could not confirm is read again like the About panel's,
  // and is over when the key is changed from the About panel's field.
  const refuseReads = `(() => {
    const original = Storage.prototype.getItem;
    window.__keyGetItem = original;
    Storage.prototype.getItem = function (name) {
      if (window.__keyReadBackFails === true && name === "fifi.api-key") throw new Error("read-back refused");
      return original.call(this, name);
    };
    window.__keyReadBackFails = true;
    return true;
  })()`;
  const saveInAbout = (key) => evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const input = document.querySelector('#about-api-key');
    input.value = '${key}';
    row.querySelector('.btn-primary').click();
    return true;
  })()`);
  await evaluate(refuseReads);
  await saveInAbout("harness-key");
  await evaluate("document.querySelector('#auth-bar-forget').click(); true");
  const barUnconfirmed = await waitFor(() => evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    const text = document.querySelector('#auth-bar-reason').textContent;
    return !bar.hidden && text.includes('Key removed from this page.') ? text : '';
  })()`), "the auth bar's unconfirmed removal", 10000).then((text) => text, () => "");
  // The slot is readable again, and nothing else is done: the bar reads it again within the
  // second and closes, for the removal is confirmed.
  await evaluate("window.__keyReadBackFails = false; true");
  const barClosed = await waitFor(() => evaluate("document.querySelector('#auth-bar').hidden === true ? 'closed' : ''"), "the auth bar to close once the removal is confirmed", 3000).then((text) => text, () => "");
  check("the auth bar's notice of a removal it could not confirm is read again, and the bar closes once the storage is known to hold no key",
    barUnconfirmed.includes("could not be confirmed") && barClosed === "closed", JSON.stringify({ barUnconfirmed, barClosed }));
  await evaluate("window.__keyReadBackFails = true; true");
  await saveInAbout("harness-key");
  await evaluate("document.querySelector('#auth-bar-forget').click(); true");
  const barAgain = await waitFor(() => evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    const text = document.querySelector('#auth-bar-reason').textContent;
    return !bar.hidden && text.includes('could not be confirmed') ? text : '';
  })()`), "the auth bar's unconfirmed removal again", 10000).then((text) => text, () => "");
  const afterAbout = JSON.parse(await evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const reason = row.parentElement.querySelector('.notice');
    const input = document.querySelector('#about-api-key');
    input.value = 'other-key';
    row.querySelector('.btn-primary').click();
    return JSON.stringify({ barHidden: document.querySelector('#auth-bar').hidden, about: reason.textContent });
  })()`));
  check("a key saved in the About panel ends what the auth bar was saying of the key it handled",
    barAgain !== "" && afterAbout.barHidden === true && afterAbout.about.includes("Key set for this page."), JSON.stringify({ barAgain, afterAbout }));
  // The bar is saying that a key was set for this page although the server did not exchange it
  // for a session — a Save whose keeping the page could not confirm, and that a later read
  // confirms. Forgetting the key from the bar itself ends that: the bar closes, and no later
  // read says that a key is set for this page any more.
  sessionUnsupported = true;
  await evaluate(`(() => {
    const input = document.querySelector('#auth-bar-input');
    input.value = 'harness-key';
    document.querySelector('#auth-bar').requestSubmit();
    return true;
  })()`);
  const setOpen = await waitFor(() => evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    const text = document.querySelector('#auth-bar-reason').textContent;
    return !bar.hidden && text.includes('cannot say yet whether the key works') ? text : '';
  })()`), "the auth bar's notice of a key that was not exchanged", 10000).then((text) => text, () => "");
  await evaluate("window.__keyReadBackFails = false; true");
  const setConfirmed = await waitFor(() => evaluate(`(() => {
    const text = document.querySelector('#auth-bar-reason').textContent;
    return text.includes('Key set for this tab.') ? text : '';
  })()`), "the auth bar's notice of the key the storage holds", 3000).then((text) => text, () => "");
  // While the bar says the same thing, a read that finds the same state does not rewrite it.
  const noticeBefore = JSON.parse(await evaluate(`(() => {
    const reason = document.querySelector('#auth-bar-reason');
    window.__authReasonNode = reason.firstChild;
    return JSON.stringify({ text: reason.textContent, hasNode: reason.firstChild !== null });
  })()`));
  await sleep(3200);
  const noticeAfter = JSON.parse(await evaluate(`(() => {
    const reason = document.querySelector('#auth-bar-reason');
    return JSON.stringify({ text: reason.textContent, sameNode: reason.firstChild === window.__authReasonNode });
  })()`));
  check("the auth bar's notice is not rewritten while what it says does not change",
    noticeBefore.hasNode && noticeAfter.sameNode && noticeAfter.text === noticeBefore.text && noticeBefore.text.includes("Key set for this tab."),
    JSON.stringify({ noticeBefore, noticeAfter }));
  await evaluate("document.querySelector('#auth-bar-forget').click(); true");
  const afterForget = await waitFor(() => evaluate("document.querySelector('#auth-bar').hidden ? 'closed' : ''"), "the auth bar to close after its own Forget", 3000).then((text) => text, () => "");
  await sleep(1500);
  const stillClosed = JSON.parse(await evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    return JSON.stringify({ hidden: bar.hidden, text: document.querySelector('#auth-bar-reason').textContent });
  })()`));
  check("a key forgotten in the auth bar while it was saying that a key was set ends what it was saying",
    setOpen !== "" && setConfirmed !== "" && afterForget === "closed" && stillClosed.hidden === true && stillClosed.text === setConfirmed,
    JSON.stringify({ setOpen, setConfirmed, afterForget, stillClosed }));
  // The storage is read again once a second while a notice about the key is on screen and the
  // tab is in front: not while the tab is hidden, and at once when it comes back.
  await evaluate(`(() => {
    const current = Storage.prototype.getItem;
    window.__keyReads = 0;
    Storage.prototype.getItem = function (name) {
      if (name === "fifi.api-key") window.__keyReads += 1;
      return current.call(this, name);
    };
    return true;
  })()`);
  const reads = () => evaluate("window.__keyReads");
  const setHidden = (hidden) => evaluate(`(() => {
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => ${hidden} });
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => '${hidden ? "hidden" : "visible"}' });
    document.dispatchEvent(new Event('visibilitychange'));
    return true;
  })()`);
  const inFront = await reads();
  await sleep(3200);
  const whileInFront = (await reads()) - inFront;
  // The last change of the key was made in the bar, so what the About panel shows of the slot
  // is its note under the key field.
  const aboutNote = () => evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    return row.parentElement.querySelector('.sub')?.textContent ?? '';
  })()`);
  const noteAtHidden = await aboutNote();
  await setHidden(true);
  const atHidden = await reads();
  // A change another document of the tab makes while the tab is hidden is not read for, either
  // when the browser tells of it or when the window is focused.
  await evaluate(`(() => {
    sessionStorage.setItem('fifi.api-key', 'another-key');
    window.dispatchEvent(new StorageEvent('storage', { key: 'fifi.api-key', newValue: 'another-key', storageArea: sessionStorage }));
    window.dispatchEvent(new Event('focus'));
    return true;
  })()`);
  await sleep(3200);
  const whileHidden = (await reads()) - atHidden;
  const noteWhileHidden = await aboutNote();
  await setHidden(false);
  const onReturn = (await reads()) - atHidden;
  const noteOnReturn = await waitFor(() => aboutNote().then((text) => (text !== noteAtHidden && text.includes("holds a key now") ? text : "")), "the About panel's note to follow the slot when the tab comes back", 3000).then((text) => text, () => "");
  await sleep(3200);
  const resumed = (await reads()) - atHidden - onReturn;
  await evaluate("delete document.hidden; delete document.visibilityState; true");
  check("the storage is read again once a second while a notice about the key is on screen and the tab is in front, not while the tab is hidden, not even when the browser tells of a change or the window is focused, and at once when it comes back, when the notice says what the slot holds",
    whileInFront >= 2 && whileHidden === 0 && onReturn >= 1 && resumed >= 2 && noteWhileHidden === noteAtHidden && noteOnReturn !== "", JSON.stringify({ whileInFront, whileHidden, onReturn, resumed, noteAtHidden, noteWhileHidden, noteOnReturn }));
  sessionUnsupported = false;
  // From here on the server keeps a session of its own: it sets the HttpOnly session cookie
  // when a key is exchanged for a session, and clears it when the session is deleted. What the
  // page asks with the session is answered only while the server knows that session.
  sessionModel = true;
  const barReason = () => evaluate("document.querySelector('#auth-bar-reason').textContent");
  const barSays = (wanted, label, timeout = 5000) => waitFor(() => evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    const text = document.querySelector('#auth-bar-reason').textContent;
    return !bar.hidden && ${wanted} ? text : '';
  })()`), label, timeout).then((text) => text, () => "");
  const submitKey = (key) => evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    if (bar.hidden) document.querySelector('#auth-trigger').click();
    const input = document.querySelector('#auth-bar-input');
    input.value = ${JSON.stringify(key)};
    bar.requestSubmit();
    return true;
  })()`);
  const setSession = async () => {
    await submitKey('harness-key');
    return waitFor(() => evaluate("document.querySelector('#auth-bar').hidden === true && document.querySelector('#auth-trigger').textContent.includes('Session') ? 'set' : ''"), "a session to be set", 10000).then((text) => text, () => "");
  };
  const openByHand = () => waitFor(() => evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    if (bar.hidden) document.querySelector('#auth-trigger').click();
    const text = document.querySelector('#auth-bar-reason').textContent;
    return !bar.hidden && text === 'Authenticated via loopback HttpOnly session cookie.' ? text : '';
  })()`), "the auth bar opened by hand to say that the session is active", 3000).then((text) => text, () => "");
  // The page's own requests have settled: nothing the page asked for is still under way.
  const requestsSettled = async (label) => {
    if (!(await waitFor(() => evaluate("window.__fetchPending === 0"), label, 5000).then(() => true, () => false))) throw new Error(label);
  };
  const KEY_ASKED = "text === 'Enter your bearer API key to start a loopback web session.'";
  // A session is set, and the bar is opened by hand: it says that the session is active. The
  // bar's own Forget ends the session and removes the key: the bar then says what is the case
  // now, and does not keep saying that the session is active. The server, which ended the
  // session, then answers that a key is required for what the page asks.
  const sessionSet = await setSession();
  const saysActive = await openByHand();
  await evaluate("document.querySelector('#auth-bar-forget').click(); true");
  const afterForgetByHand = await barSays(KEY_ASKED, "the auth bar to say that a key is asked for");
  await evaluate("document.querySelector('#auth-bar-close').click(); true");
  const refusedAfterForget = await barSays("text === 'API key required'", "the auth bar to say that a key is required once the session is ended", 10000);
  check("a bar opened by hand while a session was active does not keep saying so after the bar's own Forget, and the server, which ended the session, then answers that a key is required",
    sessionSet === "set" && saysActive !== "" && afterForgetByHand !== "" && refusedAfterForget !== "", JSON.stringify({ sessionSet, saysActive, afterForgetByHand, refusedAfterForget }));
  // The session is set again, and the bar is opened by hand: it says that the session is
  // active. The session then ends at the server without the page being told: the cookie the
  // browser holds is no longer one the server knows, the server answers that a key is required
  // for what the page asks with it, and the bar does not keep saying that the session is active.
  const sessionAgain = await setSession();
  const saysActiveAgain = await openByHand();
  await requestsSettled("the page's own requests to settle before the session ends at the server");
  sessionCookie = null;
  await evaluate("document.dispatchEvent(new Event('visibilitychange')); true");
  const afterRefusal = await barSays("text === 'API key required'", "the auth bar to say that a key is required", 10000);
  check("a bar opened by hand while a session was active does not keep saying so once the server, which no longer knows the session, answers that a key is required",
    sessionAgain === "set" && saysActiveAgain !== "" && afterRefusal !== "", JSON.stringify({ sessionAgain, saysActiveAgain, afterRefusal }));
  await evaluate("document.querySelector('#auth-bar-close').click(); true");
  // The bar is opened by hand while a session is active, and a key is submitted that the
  // server rejects: the bar says so, and is no longer saying that the session is active. The
  // session then ends at the server, and the bar's own Forget is used: neither replaces what
  // the bar says of the key it was asked about.
  const sessionThird = await setSession();
  const saysActiveThird = await openByHand();
  await submitKey('rejected-key');
  const REJECTED = "text === 'The server rejected the API key. Check the key and try again.'";
  const rejected = await barSays(REJECTED, "the auth bar to say that the server rejected the key");
  await requestsSettled("the page's own requests to settle before the session ends at the server");
  sessionCookie = null;
  await evaluate("document.dispatchEvent(new Event('visibilitychange')); true");
  await sleep(1500);
  const afterRefusalOfRejected = await barReason();
  await evaluate("document.querySelector('#auth-bar-forget').click(); true");
  await sleep(1500);
  const afterForgetOfRejected = await barReason();
  check("a key the server rejected is told of in the bar, and the bar is not taken to be saying that the session is active any more: a later refusal by the server, and the bar's own Forget, leave what it says of that key as it is",
    sessionThird === "set" && saysActiveThird !== "" && rejected !== "" && afterRefusalOfRejected === rejected && afterForgetOfRejected === rejected,
    JSON.stringify({ sessionThird, saysActiveThird, rejected, afterRefusalOfRejected, afterForgetOfRejected }));
  await evaluate("document.querySelector('#auth-bar-close').click(); true");
  // The same again, with the bar's own Forget used while the session is still active and its
  // button is shown: the session ends, and what the bar says of the key it was asked about
  // stays.
  const sessionThirdB = await setSession();
  const saysActiveThirdB = await openByHand();
  await submitKey('rejected-key');
  const rejectedB = await barSays(REJECTED, "the auth bar to say that the server rejected the key");
  const forgetShown = await evaluate("document.querySelector('#auth-bar-forget').hidden === false ? 'shown' : ''");
  await evaluate("document.querySelector('#auth-bar-forget').click(); true");
  await requestsSettled("the page's own requests to settle after the bar's own Forget");
  const afterForgetWhileActive = await barReason();
  check("a key the server rejected is told of in the bar, and the bar's own Forget, used while the session is still active, leaves what it says of that key as it is",
    sessionThirdB === "set" && saysActiveThirdB !== "" && rejectedB !== "" && forgetShown === "shown" && afterForgetWhileActive === rejectedB,
    JSON.stringify({ sessionThirdB, saysActiveThirdB, rejectedB, forgetShown, afterForgetWhileActive }));
  await evaluate("document.querySelector('#auth-bar-close').click(); true");
  // A session is set again, and the removal of the key from the tab's storage cannot be
  // confirmed: the bar stays open, saying that the session is set and what is known of the key.
  // The session then ends at the server: the notice of the key stays, and stops saying that the
  // session is set.
  const sessionFourth = await setSession();
  await evaluate("window.__keyReadBackFails = true; true");
  await submitKey('harness-key');
  const removalOpen = await barSays("text.startsWith('The session is set. Key removed from this page.') && text.includes('could not be confirmed')", "the auth bar to say that the session is set and that the removal could not be confirmed", 10000);
  await requestsSettled("the page's own requests to settle before the session ends at the server");
  sessionCookie = null;
  await evaluate("document.dispatchEvent(new Event('visibilitychange')); true");
  const removalEnded = await barSays("text.startsWith('The session is no longer set: the server asks for a key. Key removed from this page.') && text.includes('could not be confirmed')", "the auth bar to stop saying that the session is set", 10000);
  // While the removal is confirmed, what the server answers is held, so that nothing but the
  // fresh read of the storage closes the bar: a refresh that came back in between could
  // open it again to ask for a key, which is what follows.
  parkProtected = true;
  await evaluate("window.__keyReadBackFails = false; true");
  const removalClosed = await waitFor(() => evaluate("document.querySelector('#auth-bar').hidden === true ? 'closed' : ''"), "the auth bar to close once the removal is confirmed", 5000).then((text) => text, () => "");
  parkProtected = false;
  for (const held of parkedShell.splice(0)) held();
  const removalAsks = await barSays("text === 'API key required'", "the auth bar to ask for a key once the removal is confirmed and the server asks for one", 10000);
  check("a notice that a key was removed, which could not be confirmed in the tab's storage, keeps its notice when the session ends at the server, and stops saying that the session is set",
    sessionFourth === "set" && removalOpen !== "" && removalEnded !== "" && removalClosed === "closed" && removalAsks === "API key required", JSON.stringify({ sessionFourth, removalOpen, removalEnded, removalClosed, removalAsks }));
  // A snapshot opened the bar to ask for a key after the session ended. A key saved in the
  // About panel while the next probe is held must not leave that old refusal on the bar as
  // what the new key is answered with.
  await evaluate("window.location.hash = '#about'; true");
  await waitFor(() => evaluate("document.querySelector('#view-about').hidden === false && document.querySelector('#about-api-key') !== null"), "the About panel before changing a refused key", 10000);
  parkProtected = true;
  await saveInAbout("harness-key");
  await evaluate("document.dispatchEvent(new Event('visibilitychange')); true");
  await waitFor(() => parkedShell.length >= 3, "the probes asked for after the About key save to be held", 5000);
  const aboutKeyHeld = JSON.parse(await evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    return JSON.stringify({
      barHidden: bar.hidden,
      reason: document.querySelector('#auth-bar-reason').textContent,
      trigger: document.querySelector('#auth-trigger').textContent,
      picker: [...document.querySelector('#model-picker').options].map((option) => option.textContent),
    });
  })()`));
  parkProtected = false;
  for (const held of parkedShell.splice(0)) held();
  const aboutKeySnapshot = await waitFor(() => evaluate(`(() => {
    const options = [...document.querySelector('#model-picker').options].map((option) => option.textContent);
    const strip = document.querySelector('#telemetry-strip');
    return options.includes('fake · 4.1k ctx') && !strip.hidden && strip.textContent.includes('GPU VRAM') ? 'snapshot' : '';
  })()`), "the model and telemetry of the snapshot after the About key is answered", 10000).then((text) => text, () => "");
  const aboutKeyReady = await waitFor(() => evaluate("document.querySelector('#status-label').textContent === 'Ready' ? 'ready' : ''"), "the snapshot after the About key is answered", 10000).then((text) => text, () => "");
  await evaluate("window.location.hash = ''; true");
  await waitFor(() => evaluate("document.querySelector('#view-chat').hidden === false"), "the chat view after the About key change", 10000);
  check("a snapshot-opened request for a key is not left on the bar after a key is saved in the About panel while the new probe is held",
    removalAsks === "API key required" && aboutKeyHeld.barHidden === true && !aboutKeyHeld.picker.some((text) => text.includes("fake")) && aboutKeySnapshot === "snapshot" && aboutKeyReady === "ready",
    JSON.stringify({ removalAsks, aboutKeyHeld, aboutKeySnapshot, aboutKeyReady }));

  // A refresh is under way, and the answers of the probes it asked for with the session open
  // are held, when the bar's own Forget ends the session. What that refresh found is of the
  // state that is over: it is let go, and the page does not say again that the session is
  // active while the refresh that follows is held in its turn. (Health and readiness are
  // answered at once here; the three protected probes are the ones held.)
  const sessionFifth = await setSession();
  const saysActiveFifth = await openByHand();
  await requestsSettled("the page's own requests to settle before the refresh that is held");
  parkProtected = true;
  await evaluate("document.dispatchEvent(new Event('visibilitychange')); true");
  await waitFor(() => parkedShell.length >= 3, "the refresh's three protected probes to be held", 5000);
  await evaluate("document.querySelector('#auth-bar-forget').click(); true");
  const afterForgetFifth = await barSays(KEY_ASKED, "the auth bar to say that a key is asked for after the Forget");
  // The three probes the refresh asked for with the session open are let go. The refresh that
  // follows is held in its turn.
  const letGo = parkedShell.length;
  for (const held of parkedShell.splice(0)) held();
  await waitFor(() => parkedShell.length >= 3, "the refresh that follows to be held", 5000);
  const between = JSON.parse(await evaluate(`(() => {
    const trigger = document.querySelector('#auth-trigger');
    const forget = document.querySelector('#auth-bar-forget');
    return JSON.stringify({ trigger: trigger.textContent, forgetHidden: forget.hidden, text: document.querySelector('#auth-bar-reason').textContent });
  })()`));
  parkProtected = false;
  await evaluate("document.querySelector('#auth-bar-close').click(); true");
  for (const held of parkedShell.splice(0)) held();
  const refusedFifth = await barSays("text === 'API key required'", "the auth bar to say that a key is required after the refresh that follows", 10000);
  check("a refresh that was under way when the bar's own Forget ended the session is not taken for the state of the page now: the page does not say again that the session is active, and the server's refusal is what it shows",
    sessionFifth === "set" && saysActiveFifth !== "" && afterForgetFifth !== "" && letGo === 3 && between.trigger === "API key" && between.forgetHidden === true && between.text === afterForgetFifth && refusedFifth === "API key required",
    JSON.stringify({ sessionFifth, saysActiveFifth, afterForgetFifth, letGo, between, refusedFifth }));
  // A reply is under way when the bar's own Forget ends the session, and the refresh that
  // follows is held. The reply then ends: what the page was told before the Forget is not
  // taken for the state of the page now, and the page does not say again that the session is
  // active while the refresh that follows is held.
  const sessionSixth = await setSession();
  await evaluate("window.__fakeChat = true; window.__chatStream = null; true");
  const speedBefore = await evaluate("window.__chatGen");
  await sendMessage("A reply before the Forget.");
  await waitFor(() => evaluate(`window.__chatGen > ${speedBefore} && window.__chatStream !== null`), "the reply that sets the last speed to be open", 10000);
  await feed(chunk({ id: "r-sixth-speed", created: Math.floor(Date.now() / 1000), choices: [{ index: 0, delta: { content: "Before." } }] }));
  await feed(chunk({ id: "r-sixth-speed", created: Math.floor(Date.now() / 1000), choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 10, completion_tokens: 10, total_tokens: 20 } }) + "data: [DONE]\n\n");
  await closeStream();
  await waitFor(() => evaluate("document.querySelector('#send-button').getAttribute('aria-label') === 'Send'"), "the reply that sets the last speed to have ended", 10000);
  const speedShown = await waitFor(() => evaluate(`(() => {
    const strip = document.querySelector('#telemetry-strip');
    return !strip.hidden && strip.textContent.includes('Last ') && strip.textContent.includes('tok/s') ? strip.textContent : '';
  })()`), "the last reply's speed on the telemetry strip", 10000).then((text) => text, () => "");
  const streamsBefore = await evaluate("window.__chatGen");
  await sendMessage("A reply that is under way.");
  await waitFor(() => evaluate(`window.__chatGen > ${streamsBefore} && window.__chatStream !== null`), "the reply's stream to be open", 10000);
  const saysActiveSixth = await openByHand();
  parkProtected = true;
  await evaluate("document.querySelector('#auth-bar-forget').click(); true");
  const afterForgetSixth = await barSays(KEY_ASKED, "the auth bar to say that a key is asked for after the Forget");
  await waitFor(() => parkedShell.length >= 3, "the refresh that follows to be held", 5000);
  await feed(chunk({ id: "r-sixth", created: Math.floor(Date.now() / 1000), choices: [{ index: 0, delta: { content: "Done." } }] }));
  await feed(chunk({ id: "r-sixth", created: Math.floor(Date.now() / 1000), choices: [{ index: 0, delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } }) + "data: [DONE]\n\n");
  await closeStream();
  await waitFor(() => evaluate("document.querySelector('#send-button').getAttribute('aria-label') === 'Send'"), "the reply to have ended", 10000);
  await evaluate("window.__fakeChat = false; true");
  await sleep(300);
  const betweenSixth = JSON.parse(await evaluate(`(() => {
    const trigger = document.querySelector('#auth-trigger');
    const forget = document.querySelector('#auth-bar-forget');
    // What the rest of the page shows while the refresh that follows is held: nothing of what
    // was answered for the session that is over.
    const picker = document.querySelector('#model-picker');
    const strip = document.querySelector('#telemetry-strip');
    const serverCard = [...document.querySelectorAll('#view-about .card')].find((card) => card.querySelector('h3')?.textContent === 'Server');
    return JSON.stringify({
      trigger: trigger.textContent, forgetHidden: forget.hidden, text: document.querySelector('#auth-bar-reason').textContent,
      pill: document.querySelector('#status-label').textContent,
      picker: [...picker.options].map((option) => option.textContent), pickerDisabled: picker.disabled,
      strip: strip.textContent, stripHidden: strip.hidden,
      version: document.querySelector('#server-version-link').textContent,
      about: serverCard ? serverCard.querySelector('h3 + div').textContent : null,
    });
  })()`));
  parkProtected = false;
  await evaluate("document.querySelector('#auth-bar-close').click(); true");
  for (const held of parkedShell.splice(0)) held();
  const refusedSixth = await barSays("text === 'API key required'", "the auth bar to say that a key is required after the refresh that follows", 10000);
  check("a reply that ends between the bar's own Forget and the answer of the refresh that follows is not taken for the state of the page now: the page does not say again that the session is active, and shows nothing that was answered for it -- not the models, the telemetry, the reply speed or the pill -- and the server's refusal is what it shows",
    sessionSixth === "set" && saysActiveSixth !== "" && afterForgetSixth !== "" && betweenSixth.trigger === "API key" && betweenSixth.forgetHidden === true && betweenSixth.text === afterForgetSixth && refusedSixth === "API key required" &&
    betweenSixth.pill === "API key needed" && betweenSixth.picker.length === 1 && betweenSixth.picker[0] === "API key needed" && betweenSixth.pickerDisabled === true &&
    speedShown !== "" && betweenSixth.strip === "" && betweenSixth.stripHidden === true && betweenSixth.version === "About" && (betweenSixth.about === null || betweenSixth.about === "No model list yet."),
    JSON.stringify({ sessionSixth, saysActiveSixth, afterForgetSixth, betweenSixth, speedShown, refusedSixth }));
  const sessionSixthAfter = await setSession();
  const sessionSixthAfterSnapshot = await waitFor(() => evaluate(`(() => {
    const options = [...document.querySelector('#model-picker').options].map((option) => option.textContent);
    const strip = document.querySelector('#telemetry-strip');
    return options.includes('fake · 4.1k ctx') && !strip.hidden && strip.textContent.includes('GPU VRAM') ? 'snapshot' : '';
  })()`), "the model and telemetry of the snapshot after the next session", 10000).then((text) => text, () => "");
  const sessionSixthAfterStrip = await evaluate(`(() => {
    const strip = document.querySelector('#telemetry-strip');
    return JSON.stringify({ text: strip.textContent, hidden: strip.hidden });
  })()`);
  const sessionSixthAfterText = JSON.parse(sessionSixthAfterStrip);
  check("a reply speed from a forgotten credential is not shown again when the next session's snapshot answers",
    sessionSixthAfter === "set" && sessionSixthAfterSnapshot === "snapshot" && !sessionSixthAfterText.text.includes("tok/s"),
    JSON.stringify({ sessionSixthAfter, sessionSixthAfterSnapshot, sessionSixthAfterStrip }));
  // What the server asks of a request, as the engine asks it: a bearer key it does not accept
  // is not helped by a session cookie, more than one Authorization header is refused, and
  // what needs authentication is not answered without it -- the chat, the request board and
  // the metrics included.
  const ask = (url, init = "{}") => evaluate(`(async () => { const res = await fetch(${JSON.stringify(url)}, ${init}); return res.status; })()`);
  const sessionSeventh = await setSession();
  const withSession = {
    cookie: await ask("/v1/models"),
    bearer: await ask("/v1/models", "{ headers: { Authorization: 'Bearer harness-key' } }"),
    wrongBearer: await ask("/v1/models", "{ headers: { Authorization: 'Bearer wrong-key' } }"),
    twoHeaders: await ask("/v1/models", "{ headers: [['Authorization', 'Bearer harness-key'], ['Authorization', 'Bearer harness-key']] }"),
    commaBearer: await ask("/v1/models", "{ headers: { Authorization: 'Bearer harness,key' } }"),
    emptyHeader: await ask("/v1/models", "{ headers: { Authorization: '' } }"),
  };
  sessionCookie = null;
  const withoutSession = {
    models: await ask("/v1/models"),
    chat: await ask("/v1/chat/completions", "{ method: 'POST' }"),
    rows: await ask("/v1/recent-requests"),
    metrics: await ask("/metrics"),
    health: await ask("/health"),
    ready: await ask("/ready"),
  };
  check("the server asks of every request what the engine asks: a bearer key it does not accept is not helped by a session cookie, an Authorization header that is there but empty is not taken for none, a key containing a comma sent as one header is accepted, and the chat, the request board and the metrics are not answered without a session or a key",
    sessionSeventh === "set" && withSession.cookie === 200 && withSession.bearer === 200 && withSession.wrongBearer === 401 && withSession.twoHeaders === 401 && withSession.commaBearer === 200 && withSession.emptyHeader === 401 &&
    withoutSession.models === 401 && withoutSession.chat === 401 && withoutSession.rows === 401 && withoutSession.metrics === 401 && withoutSession.health === 200 && withoutSession.ready === 200,
    JSON.stringify({ sessionSeventh, withSession, withoutSession }));
  // The same decisions for what the browser cannot send: two Authorization headers on the
  // wire, a cross-site Sec-Fetch-Site, an Origin of another site, none on a request that
  // changes something, a Host that is not loopback, and a peer that is not loopback. Each is
  // given to the server's own decisions as the pairs of its headers.
  const known = { sessionsEnabled: true, keys: new Set(["harness-key", "harness,key"]), sessionCookie: "s-known" };
  const HOST = ["Host", new URL(BASE).host];
  const COOKIE = ["Cookie", `${SESSION_COOKIE}=s-known`];
  const ORIGIN = ["Origin", OWN_ORIGIN];
  const SITE = (value) => ["Sec-Fetch-Site", value];
  const AUTH = (value) => ["Authorization", value];
  const protectedCases = [
    ["no credentials", "GET", [HOST], "127.0.0.1", 401],
    ["the session cookie", "GET", [HOST, COOKIE, SITE("same-origin")], "127.0.0.1", 200],
    ["the session cookie, no fetch metadata", "GET", [HOST, COOKIE], "127.0.0.1", 200],
    ["the session cookie, Sec-Fetch-Site none", "GET", [HOST, COOKIE, SITE("none")], "127.0.0.1", 200],
    ["the session cookie, Sec-Fetch-Site cross-site", "GET", [HOST, COOKIE, SITE("cross-site")], "127.0.0.1", 403],
    ["the session cookie, Sec-Fetch-Site same-site", "GET", [HOST, COOKIE, SITE("same-site")], "127.0.0.1", 403],
    ["the session cookie from another address", "GET", [HOST, COOKIE, SITE("same-origin")], "10.0.0.5", 401],
    ["a cookie the server does not know", "GET", [HOST, ["Cookie", `${SESSION_COOKIE}=s-other`], SITE("same-origin")], "127.0.0.1", 401],
    ["the session cookie and the page's Origin", "GET", [HOST, COOKIE, ORIGIN, SITE("same-origin")], "127.0.0.1", 200],
    ["the session cookie and an Origin of another port", "GET", [HOST, COOKIE, ["Origin", "http://127.0.0.1:1"], SITE("same-origin")], "127.0.0.1", 403],
    ["the session cookie and an Origin of another site", "GET", [HOST, COOKIE, ["Origin", "http://example.com"], SITE("same-origin")], "127.0.0.1", 403],
    ["the session cookie and an Origin that is not a site", "GET", [HOST, COOKIE, ["Origin", "null"], SITE("same-origin")], "127.0.0.1", 403],
    ["the session cookie and an Origin with a path", "GET", [HOST, COOKIE, ["Origin", `${OWN_ORIGIN}/page`], SITE("same-origin")], "127.0.0.1", 403],
    ["the session cookie and an Origin the Host does not answer for", "GET", [["Host", "example.com"], COOKIE, ["Origin", "http://example.com"], SITE("same-origin")], "127.0.0.1", 403],
    ["the session cookie and no Host", "GET", [COOKIE, ORIGIN, SITE("same-origin")], "127.0.0.1", 403],
    ["the session cookie, a change and no Origin", "POST", [HOST, COOKIE, SITE("same-origin")], "127.0.0.1", 403],
    ["the session cookie, a change and the page's Origin", "POST", [HOST, COOKIE, ORIGIN, SITE("same-origin")], "127.0.0.1", 200],
    ["the accepted key", "GET", [HOST, AUTH("Bearer harness-key")], "127.0.0.1", 200],
    ["the accepted key, lower case", "GET", [HOST, AUTH("bearer harness-key")], "127.0.0.1", 200],
    ["the accepted key with a comma, one header", "GET", [HOST, AUTH("Bearer harness,key")], "127.0.0.1", 200],
    ["the accepted key and a cross-site fetch", "GET", [HOST, AUTH("Bearer harness-key"), SITE("cross-site")], "127.0.0.1", 200],
    ["a key the server does not accept and the session cookie", "GET", [HOST, COOKIE, AUTH("Bearer wrong-key")], "127.0.0.1", 401],
    ["an empty Authorization and the session cookie", "GET", [HOST, COOKIE, AUTH("")], "127.0.0.1", 401],
    ["another scheme and the session cookie", "GET", [HOST, COOKIE, AUTH("Basic aGFybmVzcw==")], "127.0.0.1", 401],
    ["two Authorization headers, both accepted", "GET", [HOST, AUTH("Bearer harness-key"), AUTH("Bearer harness-key")], "127.0.0.1", 401],
    ["two Authorization headers, one accepted", "GET", [HOST, AUTH("Bearer harness-key"), AUTH("Bearer wrong-key")], "127.0.0.1", 401],
    ["two Authorization headers and the session cookie", "GET", [HOST, COOKIE, AUTH("Bearer harness-key"), AUTH("Bearer harness-key")], "127.0.0.1", 401],
  ];
  const sessionCases = [
    ["a session asked for as the page does", "POST", [HOST, ORIGIN, SITE("same-origin"), AUTH("Bearer harness-key")], "127.0.0.1", 204],
    ["a session asked for with a key containing a comma", "POST", [HOST, ORIGIN, SITE("same-origin"), AUTH("Bearer harness,key")], "127.0.0.1", 204],
    ["a session asked for without an Origin", "POST", [HOST, SITE("same-origin"), AUTH("Bearer harness-key")], "127.0.0.1", 403],
    ["a session asked for from another site", "POST", [HOST, ORIGIN, SITE("cross-site"), AUTH("Bearer harness-key")], "127.0.0.1", 403],
    ["a session asked for with an Origin of another port", "POST", [HOST, ["Origin", "http://127.0.0.1:1"], SITE("same-origin"), AUTH("Bearer harness-key")], "127.0.0.1", 403],
    ["a session asked for from another address", "POST", [HOST, ORIGIN, SITE("same-origin"), AUTH("Bearer harness-key")], "10.0.0.5", 403],
    ["a session asked for without a key", "POST", [HOST, ORIGIN, SITE("same-origin")], "127.0.0.1", 401],
    ["a session asked for with a key the server does not accept", "POST", [HOST, ORIGIN, SITE("same-origin"), AUTH("Bearer wrong-key")], "127.0.0.1", 401],
    ["a session asked for with an empty Authorization", "POST", [HOST, ORIGIN, SITE("same-origin"), AUTH("")], "127.0.0.1", 401],
    ["a session asked for with two Authorization headers", "POST", [HOST, ORIGIN, SITE("same-origin"), AUTH("Bearer harness-key"), AUTH("Bearer harness-key")], "127.0.0.1", 401],
    ["a session ended as the page does", "DELETE", [HOST, ORIGIN, SITE("same-origin"), COOKIE], "127.0.0.1", 204],
    ["a session ended without an Origin", "DELETE", [HOST, SITE("same-origin"), COOKIE], "127.0.0.1", 403],
    ["a session ended from another site", "DELETE", [HOST, ORIGIN, SITE("cross-site"), COOKIE], "127.0.0.1", 403],
    ["a session ended from another address", "DELETE", [HOST, ORIGIN, SITE("same-origin"), COOKIE], "10.0.0.5", 403],
  ];
  const wrong = [
    ...protectedCases.map(([label, method, headers, peer, expected]) => [label, authRefusal(method, headers, peer, known) ?? 200, expected]),
    ...sessionCases.map(([label, method, headers, peer, expected]) => [label, sessionRefusal(method, headers, peer, known) ?? 204, expected]),
    ["a session asked for by a server that has none", sessionRefusal("POST", [HOST, ORIGIN, SITE("same-origin"), AUTH("Bearer harness-key")], "127.0.0.1", { ...known, sessionsEnabled: false }) ?? 204, 404],
    ["a session ended by a server that has none", sessionRefusal("DELETE", [HOST, ORIGIN, SITE("same-origin"), COOKIE], "127.0.0.1", { ...known, sessionsEnabled: false }) ?? 204, 404],
  ].filter(([, got, expected]) => got !== expected);
  check("the server decides a request as the engine does by its headers and its peer, for what the browser cannot send: two Authorization headers on the wire, an empty one, a single header carrying a key with a comma, a cross-site Sec-Fetch-Site, an Origin of another site, none on a request that changes something, a Host that is not loopback, and a peer that is not loopback",
    wrong.length === 0, JSON.stringify(wrong));
  sessionModel = false;
  await evaluate("document.querySelector('#auth-bar-close').click(); true");
  // Back to what the page had: the slot is read back again, emptied, and the chat is shown.
  await evaluate(`(() => {
    window.__keyReadBackFails = false;
    Storage.prototype.getItem = window.__keyGetItem;
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const buttons = row.querySelectorAll('button');
    buttons[buttons.length - 1].click();
    window.location.hash = '';
    return true;
  })()`);
  await waitFor(() => evaluate("document.querySelector('#view-chat').hidden === false && document.querySelector('#auth-bar').hidden === true"), "the chat view after the key checks", 10000);

  // A refusal belongs to the credential generation its reply started under, and a second
  // reply's refusal closes over a form already being typed in without resetting it. A reply
  // that began before a key change refuses the old credential: its late refusal neither
  // reopens the bar nor overwrites what the reader has typed there.
  const REJECT_MSG = "The server rejected the API key. Enter the correct key, then send again.";
  await evaluate("window.location.hash = '#about'; true");
  await waitFor(() => evaluate("document.querySelector('#view-about').hidden === false"), "the About panel for the refusal checks", 10000);
  await saveInAbout("old-key");
  await waitFor(() => evaluate(`sessionStorage.getItem('fifi.api-key') === 'old-key'`), "the first key for the refusal checks to be stored", 5000);
  await evaluate("window.location.hash = ''; true");
  await waitFor(() => evaluate("document.querySelector('#view-chat').hidden === false && document.querySelector('#auth-bar').hidden === true"), "the chat view after saving the first key", 10000);
  await evaluate("window.__chatUnauthorizedHeld = 1; window.__chatUnauthorizedPending = []; true");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Refused first concurrent chat.");
  await waitFor(() => evaluate("window.__chatUnauthorizedPending.length === 1"), "the first held refusal", 5000);
  await evaluate("window.__chatUnauthorizedHeld = 1; true");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Refused second concurrent chat.");
  await waitFor(() => evaluate("window.__chatUnauthorizedPending.length === 2"), "the second held refusal", 5000);
  await evaluate("window.__chatUnauthorizedPending.shift()(); true");
  const refusalShown = await waitFor(() => evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    return !bar.hidden && document.querySelector('#auth-bar-reason').textContent === ${JSON.stringify(REJECT_MSG)};
  })()`), "the first refusal to open the auth bar", 5000).then(() => true, () => false);
  const refusalTyped = await evaluate(`(() => {
    const input = document.querySelector('#auth-bar-input');
    input.focus();
    input.value = 'replacement-key-typing';
    input.setSelectionRange(5, 5);
    return document.activeElement === input ? input.value : '';
  })()`);
  await evaluate("window.__chatUnauthorizedPending.shift()(); true");
  await waitFor(() => evaluate("document.querySelectorAll('.chat-item.is-generating').length === 0"), "both refused replies to end", 5000);
  const afterSecondRefusal = JSON.parse(await evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    const input = document.querySelector('#auth-bar-input');
    return JSON.stringify({ hidden: bar.hidden, reason: document.querySelector('#auth-bar-reason').textContent, value: input.value, start: input.selectionStart, end: input.selectionEnd, focused: document.activeElement === input });
  })()`));
  await evaluate("document.querySelector('#auth-bar-close').click(); true");
  await waitFor(() => evaluate("document.querySelector('#auth-bar').hidden === true"), "the auth bar to close before the late refusal", 3000);
  await evaluate("window.__chatUnauthorizedHeld = 1; true");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Held refusal across a key change.");
  await waitFor(() => evaluate("window.__chatUnauthorizedPending.length === 1"), "the held refusal under the old key", 5000);
  await evaluate("window.location.hash = '#about'; true");
  await waitFor(() => evaluate("document.querySelector('#view-about').hidden === false"), "the About panel for the key change", 5000);
  await saveInAbout("new-key");
  await waitFor(() => evaluate(`sessionStorage.getItem('fifi.api-key') === 'new-key'`), "the replacement key to be stored", 5000);
  await evaluate("window.location.hash = ''; true");
  await waitFor(() => evaluate("document.querySelector('#view-chat').hidden === false"), "the chat view after the key change", 5000);
  const lateForm = await evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    if (bar.hidden) document.querySelector('#auth-trigger').click();
    const input = document.querySelector('#auth-bar-input');
    input.focus();
    input.value = 'late-typed-key';
    input.setSelectionRange(4, 4);
    return JSON.stringify({ hidden: bar.hidden, reason: document.querySelector('#auth-bar-reason').textContent, value: input.value, focused: document.activeElement === input });
  })()`).then((text) => JSON.parse(text));
  await evaluate("window.__chatUnauthorizedPending.shift()(); true");
  await waitFor(() => evaluate("document.querySelectorAll('.chat-item.is-generating').length === 0"), "the old-credential reply to end", 5000);
  const afterLateRefusal = JSON.parse(await evaluate(`(() => {
    const bar = document.querySelector('#auth-bar');
    const input = document.querySelector('#auth-bar-input');
    return JSON.stringify({ hidden: bar.hidden, reason: document.querySelector('#auth-bar-reason').textContent, value: input.value, start: input.selectionStart, end: input.selectionEnd, focused: document.activeElement === input });
  })()`));
  await evaluate("document.querySelector('#auth-bar-close').click(); true");
  await evaluate("window.location.hash = '#about'; true");
  await waitFor(() => evaluate("document.querySelector('#view-about').hidden === false"), "the About panel for the cleanup", 5000);
  await evaluate(`(() => {
    const row = document.querySelector('#about-api-key').closest('.key-row');
    const buttons = row.querySelectorAll('button');
    buttons[buttons.length - 1].click();
    window.location.hash = '';
    return true;
  })()`);
  await waitFor(() => evaluate("document.querySelector('#view-chat').hidden === false && document.querySelector('#auth-bar').hidden === true"), "the chat view after restoring the no-key state", 10000);
  const refusalChecksOk = refusalShown && refusalTyped === "replacement-key-typing"
    && afterSecondRefusal.hidden === false && afterSecondRefusal.reason === REJECT_MSG
    && afterSecondRefusal.value === "replacement-key-typing" && afterSecondRefusal.start === 5 && afterSecondRefusal.end === 5 && afterSecondRefusal.focused === true
    && lateForm.hidden === false && lateForm.reason.length > 0 && lateForm.reason !== REJECT_MSG
    && lateForm.value === "late-typed-key" && lateForm.focused === true
    && afterLateRefusal.hidden === false && afterLateRefusal.reason === lateForm.reason
    && afterLateRefusal.value === "late-typed-key" && afterLateRefusal.start === 4 && afterLateRefusal.end === 4 && afterLateRefusal.focused === true;
  check("two refusals of one credential open the bar once and preserve the key and focus in the open form, and a late refusal from a reply that began before a key change does not reopen or overwrite the form",
    refusalChecksOk,
    refusalChecksOk ? "" : JSON.stringify({ refusalShown, refusalTyped, afterSecondRefusal, lateForm, afterLateRefusal }));

  // Two chats answer at once. The second starts while the first is still answering, a chat that
  // is left keeps streaming and shows what it has streamed when the view returns to it, a stop
  // ends only the chat it is pressed in and keeps that reply's text, and a chat that is deleted
  // stops generating without being written back.
  await evaluate("window.__fakeChat = true; window.__chatStream = null; true");
  const twoChatsBefore = await evaluate("window.__chatStreams.length");
  const startReply = async (index, text) => {
    await feedStream(index, chunk({ choices: [{ delta: { role: "assistant", content: "" } }] }));
    await feedStream(index, chunk({ choices: [{ delta: { content: text } }] }));
  };
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("First concurrent chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${twoChatsBefore + 1} && window.__chatStream !== null`), "the first chat's stream is open", 10000);
  await startReply(twoChatsBefore, "One. ");
  await waitFor(() => evaluate(`${shownText}.includes("One. ")`), "the first reply's text", 5000);
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Second concurrent chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${twoChatsBefore + 2} && window.__chatStream !== null`), "the second chat's stream is open while the first is still open", 10000);
  await startReply(twoChatsBefore + 1, "Two. ");
  await waitFor(() => evaluate(`${shownText}.includes("Two. ")`), "the second reply's text", 5000);
  const bothMarked = await waitFor(() => evaluate("document.querySelectorAll('.chat-item.is-generating').length === 2"), "both chats marked as generating", 5000).then(() => true, () => false);
  check("two chats answer at once: the second starts while the first is still answering, and both are marked as generating", bothMarked);
  // The button that opens a chat clips what does not fit, so a mark placed after the title is
  // out of sight whenever the title is too long for the row. With the button narrowed to less
  // than a short title takes, the mark has to be inside what the button shows.
  const markShown = await evaluate(`(() => {
    const open = document.querySelector('.chat-item.is-generating .chat-open');
    const mark = open.querySelector('.chat-generating');
    if (mark === null) return false;
    const saved = open.style.maxWidth;
    open.style.maxWidth = '60px';
    const o = open.getBoundingClientRect(), m = mark.getBoundingClientRect();
    const shown = m.width > 0 && m.height > 0 && m.left >= o.left && m.right <= o.right && m.top >= o.top && m.bottom <= o.bottom;
    open.style.maxWidth = saved;
    return shown;
  })()`);
  check("a generating chat's mark is inside what its button shows, however long the title is", markShown);
  await openChat("First concurrent chat.");
  await waitFor(() => evaluate(`${shownText}.includes("One. ")`), "the first reply when the view returns to it", 5000);
  await feedStream(twoChatsBefore, chunk({ choices: [{ delta: { content: "Three. " } }] }));
  await waitFor(() => evaluate(`${shownText}.includes("One. Three. ")`), "the first reply going on", 5000);
  check("a chat that is left keeps streaming, and shows what it has streamed when the view returns to it", true);
  await feedStream(twoChatsBefore + 1, chunk({ choices: [{ delta: { content: "Four. " } }] }));
  await openChat("Second concurrent chat.");
  await waitFor(() => evaluate(`${shownText}.includes("Two. Four. ")`), "the second reply with what it streamed off screen", 5000);
  check("a chat streams on while it is off screen", true);
  await evaluate("document.querySelector('#send-button').click(); true");
  // Nothing ends this stream but the stop: it has to be the stop that aborts it.
  const secondAborted = await waitFor(
    () => evaluate(`window.__chatStreams[${twoChatsBefore + 1}].aborted === true && document.querySelector('#send-button').getAttribute('aria-label') === 'Send'`),
    "the second chat's generation to be aborted by the stop", 5000).then(() => true, () => false);
  const secondKept = await evaluate(`${shownText}.includes("Two. Four. ")`);
  await openChat("First concurrent chat.");
  await waitFor(() => evaluate("document.querySelector('#send-button').getAttribute('aria-label') === 'Stop'"), "the first chat still answering", 5000);
  await feedStream(twoChatsBefore, chunk({ choices: [{ delta: { content: "Five. " } }] }));
  await waitFor(() => evaluate(`${shownText}.includes("One. Three. Five. ")`), "the first reply going on after the second was stopped", 5000);
  await feedStream(twoChatsBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 3, total_tokens: 13 } }) + "data: [DONE]\n\n");
  await closeStreamAt(twoChatsBefore);
  await waitFor(() => evaluate("document.querySelector('#send-button').getAttribute('aria-label') === 'Send'"), "the first reply to finish", 5000);
  const firstNotAborted = await evaluate(`window.__chatStreams[${twoChatsBefore}].aborted !== true`);
  const firstWentOn = await evaluate(`${shownText}.includes("One. Three. Five. ")`);
  check("a stop aborts only the generation of the chat it is pressed in, and keeps that reply's text",
    secondAborted && secondKept && firstNotAborted && firstWentOn,
    secondAborted && secondKept && firstNotAborted && firstWentOn ? "" : JSON.stringify({ secondAborted, secondKept, firstNotAborted, firstWentOn, button: await evaluate("document.querySelector('#send-button').getAttribute('aria-label')"), secondStream: await evaluate(`(() => { const c = window.__chatStreams[${twoChatsBefore + 1}]; return { aborted: c.aborted === true, closed: (() => { try { c.enqueue(new TextEncoder().encode('x')); return false; } catch { return true; } })() }; })()`), text: await evaluate(shownText) }));
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Third concurrent chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${twoChatsBefore + 3}`), "the third chat's stream is open", 10000);
  await startReply(twoChatsBefore + 2, "Six. ");
  await waitFor(() => evaluate(`${shownText}.includes("Six. ")`), "the third reply's text", 5000);
  // A fourth chat is generating at the same time, out of sight: deleting the third must leave
  // that generation alone.
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Fourth concurrent chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${twoChatsBefore + 4}`), "the fourth chat's stream is open", 10000);
  await startReply(twoChatsBefore + 3, "Eleven. ");
  await openChat("Third concurrent chat.");
  const thirdDeleted = await evaluate(`(() => { const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Third concurrent chat.")); if (item === undefined) return false; item.querySelector('.chat-delete').click(); return true; })()`);
  // The delete itself has to abort the generation; nothing ends this stream for it. The fourth
  // chat's mark is the one left in the list.
  const thirdAborted = await waitFor(
    () => evaluate(`window.__chatStreams[${twoChatsBefore + 2}].aborted === true && ![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Third concurrent chat.")) && document.querySelectorAll('.chat-item.is-generating').length === 1 && [...document.querySelectorAll('.chat-item.is-generating .chat-open')].every((b) => b.textContent.startsWith("Fourth concurrent chat."))`),
    "the deleted chat's generation to be aborted", 5000).then(() => true, () => false);
  await sleep(400);
  const stayedDeleted = await evaluate(`![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Third concurrent chat.")) && ![...document.querySelectorAll('.notice-banner')].some((b) => b.textContent.includes("Could not save"))`);
  const fourthNotAborted = await evaluate(`window.__chatStreams[${twoChatsBefore + 3}].aborted !== true`);
  await openChat("Fourth concurrent chat.");
  await feedStream(twoChatsBefore + 3, chunk({ choices: [{ delta: { content: "Twelve. " } }] }));
  const fourthWentOn = await waitFor(() => evaluate(`${shownText}.includes("Eleven. Twelve. ")`), "the fourth reply going on after the third was deleted", 5000).then(() => true, () => false);
  await feedStream(twoChatsBefore + 3, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } }) + "data: [DONE]\n\n");
  await closeStreamAt(twoChatsBefore + 3);
  await waitFor(() => evaluate("document.getElementById('send-button').getAttribute('aria-label') === 'Send'"), "the fourth reply to finish", 5000);
  const deletedOk = thirdDeleted && thirdAborted && stayedDeleted && fourthNotAborted && fourthWentOn;
  check("a chat that is deleted stops generating and is not written back, and another chat that was generating at the same time goes on",
    deletedOk, deletedOk ? "" : JSON.stringify({ thirdDeleted, thirdAborted, stayedDeleted, fourthNotAborted, fourthWentOn }));

  // Storage races. The page's reads and writes of its chat store are wrapped, so that a save
  // can be made slow, made to fail, or rolled back after its request succeeded, and a read can
  // be answered late. What the page does with a record is then checked against what the store
  // holds at each moment.
  await evaluate(`(() => {
    if (window.__storeHooked) return true;
    window.__storeHooked = true;
    window.__ioDelay = { get: 0, getAll: 0, put: 0, delete: 0 };
    // A kind of call whose end is held until this check releases it, by id or all of that kind.
    window.__holdIo = { get: false, getAll: false, put: false, delete: false };
    window.__held = [];
    window.__ioSeq = 0;
    window.__ioLog = null;
    window.__failPuts = false;
    window.__failAllPuts = false;
    window.__failDeletes = false;
    window.__failDeleteAfterStream = false;
    window.__deleteFailure = null;
    window.__failReads = false;
    window.__failHeldReads = false;
    window.__abortPuts = false;
    window.__heldCompletions = 0;
    const countHeld = () => { window.__heldCompletions = window.__held.filter((h) => h.state === "held").length; };
    // A transaction whose end is held back: its work is done in the store, but what the page
    // learns from it comes later, as a save or a read that has not returned yet. It is
    // answered after a delay, or not until it is released, so that a check can be sure that it
    // is still waiting at a moment the check chooses. Each held end is recorded by the id of
    // the call that made it, so that a check can tell its own read from another one.
    const hold = (tx, name, id, mode, delay) => {
      let complete = null;
      let abort = null;
      Object.defineProperty(tx, "oncomplete", { configurable: true, get: () => complete, set: (fn) => { complete = fn; } });
      Object.defineProperty(tx, "onabort", { configurable: true, get: () => abort, set: (fn) => { abort = fn; } });
      // ready is the store's own end of the transaction: the work is done and the result
      // exists. Nothing is told to the page before that, so a release asked for earlier waits
      // for the store rather than answering with a result that is not there yet.
      const entry = { id, name, state: "held", ready: false, released: false, fire: null };
      entry.fire = () => {
        if (entry.state !== "held" || !entry.ready) return;
        entry.state = "fired";
        countHeld();
        // A held read can be told to fail when it is answered: the page learns only then that
        // the read it had been waiting for did not come back.
        if (name !== "put" && window.__failHeldReads) {
          if (abort) abort.call(tx);
          return;
        }
        if (complete) complete.call(tx);
      };
      window.__held.push(entry);
      countHeld();
      tx.addEventListener("complete", () => {
        entry.ready = true;
        if (mode === "timed") setTimeout(entry.fire, delay);
        else if (entry.released) entry.fire();
      });
    };
    window.__releaseIo = (name, id) => {
      for (const entry of window.__held) {
        if (entry.name !== name || entry.state !== "held" || (id !== undefined && entry.id !== id)) continue;
        entry.released = true;
        entry.fire();
      }
      return true;
    };
    const originalDelete = IDBObjectStore.prototype.delete;
    IDBObjectStore.prototype.delete = function (...args) {
      const id = ++window.__ioSeq;
      if (window.__failDeletes) {
        window.__failDeletes = false;
        const real = originalDelete.apply(this, args);
        if (window.__failDeleteAfterStream) {
          window.__failDeleteAfterStream = false;
          const started = document.getElementById("live-region")?.textContent ?? "";
          window.__deleteFailure = { pending: true, startedText: started, observedFinishedWhilePending: false, aborted: false };
          let spins = 0;
          // The delete transaction is active now. Let the delayed aborted stream finish while
          // it stays pending, observe the page announce the stream's Stopped transition, and
          // only then abort the transaction so the delete really rolls back.
          const trigger = window.__finishChatAbort;
          window.__finishChatAbort = null;
          if (typeof trigger === "function") trigger();
          const failAfterStream = () => {
            const now = document.getElementById("live-region")?.textContent ?? "";
            if (now !== "Stopped" && spins++ < 100000) {
              queueMicrotask(failAfterStream);
              return;
            }
            window.__deleteFailure.observedFinishedWhilePending =
              started !== "Stopped" && now === "Stopped" && window.__deleteFailure.pending;
            window.__deleteFailure.pending = false;
            try {
              real.transaction.abort();
              window.__deleteFailure.aborted = true;
            } catch {
              window.__deleteFailure.aborted = false;
            }
          };
          queueMicrotask(failAfterStream);
        } else {
          // Abort the transaction in a microtask, so the page learns of the failed delete only
          // after other work from this turn (such as an aborted stream ending) can run, while the
          // delete is rolled back rather than committed.
          queueMicrotask(() => {
            try {
              real.transaction.abort();
            } catch {
              // The transaction already ended; the failure below is not cleared by this.
            }
          });
        }
        return real;
      }
      const real = originalDelete.apply(this, args);
      const mode = window.__holdIo.delete ? "release" : window.__ioDelay.delete > 0 ? "timed" : null;
      if (mode !== null) hold(real.transaction, "delete", id, mode, window.__ioDelay.delete);
      return real;
    };
    for (const name of ["get", "getAll", "put"]) {
      const original = IDBObjectStore.prototype[name];
      IDBObjectStore.prototype[name] = function (...args) {
        const id = ++window.__ioSeq;
        const putRecord = name === "put" && args[0] !== null && typeof args[0] === "object"
          ? args[0]
          : null;
        const log = (event) => {
          if (window.__ioLog === null) return;
          const entry = { id, name, event };
          if (putRecord !== null) {
            entry.recordId = putRecord.id;
            entry.recordTitle = putRecord.title;
            entry.replyText = (Array.isArray(putRecord.messages) ? putRecord.messages : [])
              .filter((m) => m && m.role === "assistant")
              .map((m) => m.content ?? "")
              .join("");
          }
          window.__ioLog.push(entry);
        };
        log("call");
        if (name === "put" && (window.__failPuts || window.__failAllPuts)) {
          window.__failPuts = false;
          throw new DOMException("simulated save failure", "UnknownError");
        }
        if (name !== "put" && window.__failReads) {
          throw new DOMException("simulated read failure", "UnknownError");
        }
        const real = original.apply(this, args);
        // "committed" is the store's own end of the transaction, which a held end does not delay.
        if (window.__ioLog !== null) real.transaction.addEventListener("complete", () => log("committed"));
        if (name === "put" && window.__abortPuts) {
          // The request succeeds, and the transaction is then rolled back: nothing is stored.
          window.__abortPuts = false;
          real.addEventListener("success", () => { real.transaction.abort(); });
        }
        const mode = window.__holdIo[name] ? "release" : window.__ioDelay[name] > 0 ? "timed" : null;
        if (mode !== null) hold(real.transaction, name, id, mode, window.__ioDelay[name]);
        return real;
      };
    }
    return true;
  })()`);

  // An accepted turn is on screen and its chat is marked as generating before the save has
  // returned, and a stop ends the generation while that save is still waiting.
  await evaluate("window.__ioDelay.put = 1500; true");
  const heldBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Held chat.");
  const heldShown = await waitFor(() => evaluate(`document.querySelector('#chat-column').textContent.includes("Held chat.") && document.querySelectorAll('.chat-item.is-generating').length === 1`), "the held turn on screen and its chat marked", 5000).then(() => true, () => false);
  await evaluate("document.querySelector('#send-button').click(); true");
  const heldStopped = await waitFor(() => evaluate("document.querySelectorAll('.chat-item.is-generating').length === 0 && document.getElementById('send-button').getAttribute('aria-label') === 'Send'"), "the stop to end the generation while the save is waiting", 5000).then(() => true, () => false);
  const heldNoStream = await evaluate(`window.__chatStreams.length === ${heldBefore} && document.querySelector('#chat-column').textContent.includes("Held chat.")`);
  await evaluate("window.__ioDelay.put = 0; true");
  // The save returns later on: nothing starts then either.
  const heldReturned = await waitFor(() => evaluate("window.__heldCompletions === 0"), "the held save to return", 5000).then(() => true, () => false);
  await sleep(300);
  const heldNoStreamAfter = await evaluate(`window.__chatStreams.length === ${heldBefore} && document.querySelectorAll('.chat-item.is-generating').length === 0 && document.querySelector('#chat-column').textContent.includes("Held chat.")`);
  const heldSaveOk = heldShown && heldStopped && heldNoStream && heldReturned && heldNoStreamAfter;
  check("an accepted turn is on screen and its chat is marked as generating before its save returns, and a stop ends the generation, before and after that save returns", heldSaveOk,
    heldSaveOk ? "" : JSON.stringify({ heldShown, heldStopped, heldNoStream, heldReturned, heldNoStreamAfter }));

  // A reply whose final save fails is still in the list, and is shown when its chat is reopened.
  const unsavedBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Unsaved reply chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${unsavedBefore + 1}`), "the unsaved reply's stream is open", 10000);
  await startReply(unsavedBefore, "Seven. ");
  await waitFor(() => evaluate(`${shownText}.includes("Seven. ")`), "the unsaved reply's text", 5000);
  await evaluate("document.querySelector('#new-chat').click(); true");
  await evaluate("window.__failPuts = true; true");
  await feedStream(unsavedBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(unsavedBefore);
  const saveFailed = await waitFor(() => evaluate(`[...document.querySelectorAll('.notice-banner')].some((b) => b.textContent.includes("Could not save this chat"))`), "the failed save to be reported", 5000).then(() => true, () => false);
  const unsavedInList = await evaluate(`[...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Unsaved reply chat."))`);
  await openChat("Unsaved reply chat.");
  const unsavedKept = await waitFor(() => evaluate(`${shownText}.includes("Seven. ")`), "the reply after a failed save", 5000).then(() => true, () => false);
  check("a reply whose final save failed is still in the list and is shown when its chat is reopened", saveFailed && unsavedInList && unsavedKept,
    saveFailed && unsavedInList && unsavedKept ? "" : JSON.stringify({ saveFailed, unsavedInList, unsavedKept }));

  // A reply whose final save is rolled back after its request succeeded is still there when its
  // chat is reopened: a save counts only once its transaction has committed.
  const rolledBackBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Rolled back chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${rolledBackBefore + 1}`), "the rolled-back reply's stream is open", 10000);
  await startReply(rolledBackBefore, "Thirteen. ");
  await waitFor(() => evaluate(`${shownText}.includes("Thirteen. ")`), "the rolled-back reply's text", 5000);
  await evaluate("document.querySelector('#new-chat').click(); true");
  await evaluate("window.__abortPuts = true; true");
  await feedStream(rolledBackBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(rolledBackBefore);
  const rollbackReported = await waitFor(() => evaluate(`[...document.querySelectorAll('.notice-banner')].some((b) => b.textContent.includes("Could not save this chat"))`), "the rolled-back save to be reported", 5000).then(() => true, () => false);
  await openChat("Rolled back chat.");
  const rollbackKept = await waitFor(() => evaluate(`${shownText}.includes("Thirteen. ")`), "the reply after a rolled-back save", 5000).then(() => true, () => false);
  check("a reply whose final save was rolled back after its request succeeded is still shown when its chat is reopened", rollbackReported && rollbackKept,
    rollbackReported && rollbackKept ? "" : JSON.stringify({ rollbackReported, rollbackKept }));

  // Reopening a chat while its reply is being saved shows the whole reply: the read takes its
  // copy before the reply has ended and is answered after the save has started.
  const racingBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Racing chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${racingBefore + 1}`), "the racing reply's stream is open", 10000);
  await startReply(racingBefore, "Eight. ");
  await waitFor(() => evaluate(`${shownText}.includes("Eight. ")`), "the racing reply's text", 5000);
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sleep(300);
  await evaluate("window.__holdIo.get = true; true");
  await openChat("Racing chat.");
  const readId = await waitFor(() => evaluate("window.__held.find((h) => h.name === 'get' && h.state === 'held')?.id ?? null"), "the read of the reopened chat to be held", 5000).then((v) => v, () => -1);
  // Nothing but this check releases that read, so it is still waiting when the reply ends.
  await feedStream(racingBefore, chunk({ choices: [{ delta: { content: "Nine. " } }] }));
  await feedStream(racingBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } }) + "data: [DONE]\n\n");
  await closeStreamAt(racingBefore);
  const replyEnded = await waitFor(() => evaluate("document.querySelectorAll('.chat-item.is-generating').length === 0"), "the racing reply to end", 5000).then(() => true, () => false);
  const readHeldAtEnd = await evaluate(`(() => { const read = window.__held.find((h) => h.id === ${readId}); return read !== undefined && read.state === "held" && read.ready && !document.querySelector('#chat-column').textContent.includes('Eight.'); })()`);
  await evaluate("window.__holdIo.get = false; window.__releaseIo('get'); true");
  const racingShown = await waitFor(() => evaluate(`${shownText}.includes("Eight. Nine. ")`), "the whole reply after a read that raced its save", 8000).then(() => true, () => false);
  const racingOk = readId > 0 && replyEnded && readHeldAtEnd && racingShown;
  check("reopening a chat while its reply is being saved shows the whole reply: that read had taken its copy, and was released only after the reply ended", racingOk,
    racingOk ? "" : JSON.stringify({ readId, replyEnded, readHeldAtEnd, racingShown }));

  // Renaming a chat through a row that was drawn before its reply ended keeps the reply.
  const renamedBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Renamed chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${renamedBefore + 1}`), "the renamed chat's stream is open", 10000);
  await startReply(renamedBefore, "Ten. ");
  await waitFor(() => evaluate(`${shownText}.includes("Ten. ")`), "the renamed chat's reply", 5000);
  await evaluate("window.__ioDelay.getAll = 600; true");
  await feedStream(renamedBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(renamedBefore);
  await waitFor(() => evaluate("document.getElementById('send-button').getAttribute('aria-label') === 'Send'"), "the renamed chat's reply to finish", 5000);
  const renamed = await evaluate(`(() => {
    const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Renamed chat."));
    const button = item?.querySelector('.chat-action');
    if (button === undefined) return false;
    button.click();
    const editor = document.querySelector('.chat-rename');
    if (editor === null) return false;
    editor.value = "Renamed after the reply";
    editor.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    return true;
  })()`);
  await evaluate("window.__ioDelay.getAll = 0; true");
  const titleShown = await waitFor(() => evaluate(`[...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Renamed after the reply"))`), "the new title in the list", 5000).then(() => true, () => false);
  await openChat("Renamed after the reply");
  const replyKept = await waitFor(() => evaluate(`${shownText}.includes("Ten. ")`), "the reply after the rename", 5000).then(() => true, () => false);
  check("renaming a chat through a row drawn before its reply ended keeps the reply", renamed && titleShown && replyKept,
    renamed && titleShown && replyKept ? "" : JSON.stringify({ renamed, titleShown, replyKept }));

  // A list read that held a generating chat must keep a rename completed after the reply has
  // finished and the page has let the chat go: when that older read returns while the rename's
  // own refresh is still waiting, the row and its export action show the new title.
  await evaluate("document.querySelector('#new-chat').click(); true");
  const renameLateBefore = await evaluate("window.__chatStreams.length");
  await sendMessage("Rename list chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${renameLateBefore + 1}`), "the rename-list chat's first stream is open", 10000);
  await startReply(renameLateBefore, "Twenty-one. ");
  await waitFor(() => evaluate(`${shownText}.includes("Twenty-one. ")`), "the rename-list chat's first reply", 5000);
  await evaluate("window.__ioLog = []; true");
  await feedStream(renameLateBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } }) + "data: [DONE]\n\n");
  await closeStreamAt(renameLateBefore);
  const renameFirstSaved = await waitFor(() => evaluate(`document.querySelectorAll('.chat-item.is-generating').length === 0 && [...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Rename list chat.")) && (() => { const log = window.__ioLog ?? []; const put = log.find((e) => e.name === "put" && e.event === "call" && e.recordTitle === "Rename list chat." && (e.replyText ?? "").includes("Twenty-one. ")); return put !== undefined && log.some((e) => e.id === put.id && e.event === "committed"); })()`), "the rename-list first reply to end, save and draw its row", 8000).then(() => true, () => false);
  // Start the held list read while a second generation is running: the row drawn above stays on
  // screen, and this read keeps the generating chat in its copy.
  const renameSecondBefore = await evaluate("window.__chatStreams.length");
  await evaluate("window.__ioLog = []; const ids = window.__held.filter((h) => h.name === 'getAll').map((h) => h.id); window.__renameReadsBefore = Math.max(0, ...ids); window.__holdIo.getAll = true; true");
  await sendMessage("Second turn for rename.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${renameSecondBefore + 1}`), "the rename-list chat's second stream is open", 10000);
  const renameReadId = await waitFor(() => evaluate(`(() => { const read = window.__held.find((h) => h.name === "getAll" && h.id > window.__renameReadsBefore && h.state === "held" && h.ready === true); return read?.id ?? null; })()`), "the list read that held the generating chat to take its copy", 5000).then((v) => v, () => -1);
  await startReply(renameSecondBefore, "Twenty-two. ");
  await waitFor(() => evaluate(`${shownText}.includes("Twenty-two. ")`), "the rename-list chat's second reply", 5000);
  await evaluate("window.__ioLog = []; true");
  await feedStream(renameSecondBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } }) + "data: [DONE]\n\n");
  await closeStreamAt(renameSecondBefore);
  const renameReplyEnded = await waitFor(() => evaluate(`document.querySelectorAll('.chat-item.is-generating').length === 0 && (() => { const log = window.__ioLog ?? []; const put = log.find((e) => e.name === "put" && e.event === "call" && e.recordTitle === "Rename list chat." && (e.replyText ?? "").includes("Twenty-two. ")); return put !== undefined && log.some((e) => e.id === put.id && e.event === "committed"); })()`), "the rename-list reply to end and save", 8000).then(() => true, () => false);
  await evaluate("document.querySelector('#new-chat').click(); true");
  const renameStarted = await evaluate(`(() => {
    const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Rename list chat."));
    const button = item?.querySelector('.chat-action');
    if (button === undefined) return false;
    window.__renameOldItem = item;
    window.__renameRefreshBase = Math.max(0, ...window.__held.filter((h) => h.name === 'getAll').map((h) => h.id));
    button.click();
    const editor = document.querySelector('.chat-rename');
    if (editor === null) return false;
    editor.value = "Renamed late list";
    editor.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    return window.__renameOldItem !== null;
  })()`);
  const renameCommitted = await waitFor(() => evaluate(`(() => { const log = window.__ioLog ?? []; const put = log.find((e) => e.name === "put" && e.event === "call" && e.recordTitle === "Renamed late list"); return put !== undefined && log.some((e) => e.id === put.id && e.event === "committed"); })()`), "the rename's write to commit", 5000).then(() => true, () => false);
  const renameRefreshHeld = await waitFor(() => evaluate(`window.__held.some((h) => h.name === "getAll" && h.id > window.__renameRefreshBase && h.state === "held")`), "the rename's own list refresh to be held", 5000).then(() => true, () => false);
  const renameOlderStillHeld = await evaluate(`window.__held.find((h) => h.id === ${renameReadId})?.state === "held"`);
  await evaluate(`window.__releaseIo("getAll", ${renameReadId}); true`);
  const renameOlderDrawn = await waitFor(() => evaluate(`window.__renameOldItem !== null && !window.__renameOldItem.isConnected && document.querySelectorAll('.chat-open').length > 0`), "the older list read to be drawn while the rename refresh waits", 5000).then(() => true, () => false);
  const renameTitleCurrent = await evaluate(`[...document.querySelectorAll('.chat-item')].some((li) => {
    const open = li.querySelector('.chat-open');
    const exp = li.querySelector('.chat-action[aria-label^="Export chat: "]');
    return open?.textContent.startsWith("Renamed late list") === true
      && exp?.getAttribute('aria-label') === "Export chat: Renamed late list";
  })`);
  await evaluate("window.__holdIo.getAll = false; window.__releaseIo('getAll'); true");
  const renameReadsAnswered = await waitFor(() => evaluate("window.__heldCompletions === 0"), "the remaining list reads to be answered", 8000).then(() => true, () => false);
  const renameLateOk = renameFirstSaved && renameReadId > 0 && renameReplyEnded && renameStarted && renameCommitted && renameRefreshHeld && renameOlderStillHeld && renameOlderDrawn && renameTitleCurrent && renameReadsAnswered;
  check("a list read that held a generating chat keeps a rename completed after the reply was saved and released, when the older read returns before the rename refresh",
    renameLateOk,
    renameLateOk ? "" : JSON.stringify({ renameFirstSaved, renameReadId, renameReplyEnded, renameStarted, renameCommitted, renameRefreshHeld, renameOlderStillHeld, renameOlderDrawn, renameTitleCurrent, renameReadsAnswered }));

  // A list read that took its copy before a chat was deleted is answered while the delete's own
  // list read is still held. It is the one that is drawn, and it does not bring the chat back.
  const staleBefore = await evaluate("window.__chatStreams.length");
  await evaluate("window.__holdIo.getAll = true; true");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Listed chat.");
  const staleReadId = await waitFor(() => evaluate("[...window.__held].reverse().find((h) => h.name === 'getAll' && h.state === 'held')?.id ?? null"), "the list read of the send to be held", 5000).then((v) => v, () => -1);
  const staleCopyTaken = await waitFor(() => evaluate(`window.__held.find((h) => h.id === ${staleReadId})?.ready === true`), "the earlier list read to take its copy", 5000).then(() => true, () => false);
  const staleDeleted = await evaluate(`(() => { const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Racing chat.")); if (item === undefined) return false; item.querySelector('.chat-delete').click(); return true; })()`);
  const deleteReadHeld = await waitFor(() => evaluate(`window.__held.some((h) => h.name === "getAll" && h.state === "held" && h.id > ${staleReadId})`), "the delete's own list read to be held", 5000).then(() => true, () => false);
  await evaluate(`window.__releaseIo("getAll", ${staleReadId}); true`);
  const drawnWithout = await waitFor(() => evaluate(`window.__held.find((h) => h.id === ${staleReadId})?.state === "fired" && window.__held.some((h) => h.name === "getAll" && h.state === "held") && ![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Racing chat."))`), "the earlier list read to be drawn without the deleted chat", 5000).then(() => true, () => false);
  await evaluate("window.__holdIo.getAll = false; window.__releaseIo('getAll'); true");
  const staleAnswered = await waitFor(() => evaluate("window.__heldCompletions === 0"), "the delete's list read to be answered", 8000).then(() => true, () => false);
  await sleep(300);
  const notRestored = await evaluate(`![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Racing chat."))`);
  await feedStream(staleBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(staleBefore);
  await waitFor(() => evaluate("document.querySelectorAll('.chat-item.is-generating').length === 0"), "the listed chat's reply to end", 5000).then(() => true, () => false);
  const staleOk = staleReadId > 0 && staleCopyTaken && staleDeleted && deleteReadHeld && drawnWithout && staleAnswered && notRestored;
  check("a list read that took its copy before a chat was deleted is drawn when it is answered, and does not bring the chat back", staleOk,
    staleOk ? "" : JSON.stringify({ staleReadId, staleCopyTaken, staleDeleted, deleteReadHeld, drawnWithout, staleAnswered, notRestored }));

  // A list read that took its copy before a chat's first save is answered after the reply has
  // ended and the page has let the chat go, while the list read that the end of the reply
  // started is still held. It is the one that is drawn, and the chat is in it.
  await evaluate("window.__holdIo.getAll = true; window.__holdIo.put = true; window.__ioLog = []; true");
  const lateBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Late list chat.");
  const lateReadId = await waitFor(() => evaluate(`(() => { const log = window.__ioLog ?? []; const firstPut = log.find((e) => e.name === "put" && e.event === "call"); if (firstPut === undefined) return null; const reads = log.filter((e) => e.name === "getAll" && e.id < firstPut.id); const read = reads.at(-1); return read !== undefined && window.__held.find((h) => h.id === read.id)?.state === "held" ? read.id : null; })()`), "the list read that was made before the first save to be held", 5000).then((v) => v, () => -1);
  // The read has taken its copy while the chat's first save is still held: the copy cannot
  // have the chat. The save is then released, and the generation starts.
  const lateCopyTaken = await waitFor(() => evaluate(`window.__held.find((h) => h.id === ${lateReadId})?.ready === true && window.__held.some((h) => h.name === "put" && h.state === "held")`), "the list read to take its copy while the first save is held", 5000).then(() => true, () => false);
  await evaluate("window.__releaseIo('put'); true");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${lateBefore + 1}`), "the late chat's stream is open", 10000);
  await startReply(lateBefore, "Fifteen. ");
  await feedStream(lateBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(lateBefore);
  // The list cannot be redrawn while its reads are held, so the end of the reply is read from
  // the reply's own busy state.
  await waitFor(() => evaluate("document.getElementById('send-button').getAttribute('aria-label') === 'Send'"), "the late chat's reply to end", 5000);
  const saveCommitted = await waitFor(() => evaluate(`(() => { const log = window.__ioLog ?? []; const lastPut = log.filter((e) => e.name === "put" && e.event === "call").at(-1); return lastPut !== undefined && log.some((e) => e.id === lastPut.id && e.event === "committed"); })()`), "the reply's save to commit", 5000).then(() => true, () => false);
  await sleep(100);
  await evaluate("window.__releaseIo('put'); true");
  await sleep(100);
  const endReadHeld = await evaluate(`window.__held.some((h) => h.name === "getAll" && h.state === "held" && h.id > ${lateReadId})`);
  await evaluate(`window.__releaseIo("getAll", ${lateReadId}); true`);
  const drawnWith = await waitFor(() => evaluate(`window.__held.find((h) => h.id === ${lateReadId})?.state === "fired" && window.__held.some((h) => h.name === "getAll" && h.state === "held") && [...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Late list chat."))`), "the earlier list read to be drawn with the chat", 5000).then(() => true, () => false);
  await evaluate("window.__holdIo.getAll = false; window.__holdIo.put = false; window.__releaseIo('getAll'); window.__ioLog = null; true");
  const lateAnswered = await waitFor(() => evaluate("window.__heldCompletions === 0"), "the later list read to be answered", 8000).then(() => true, () => false);
  await sleep(300);
  const lateShown = await evaluate(`[...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Late list chat."))`);
  const lateOk = lateReadId > 0 && lateCopyTaken && saveCommitted && endReadHeld && drawnWith && lateAnswered && lateShown;
  check("a list read that took its copy before a chat's first save is drawn after the page has let the chat go, and still has the chat", lateOk,
    lateOk ? "" : JSON.stringify({ lateReadId, lateCopyTaken, saveCommitted, endReadHeld, drawnWith, lateAnswered, lateShown }));

  // A list read started before a chat exists is answered after that chat has been created,
  // saved and released, while later list reads are still held: its answer keeps the chat.
  const beforeReadStart = await evaluate("window.__chatStreams.length");
  await evaluate("window.__holdIo.getAll = true; window.__ioLog = []; true");
  const oldListTriggered = await evaluate(`(() => { const input = document.querySelector('.chat-search'); if (input === null) return false; input.value = 'zz'; input.dispatchEvent(new Event('input', { bubbles: true })); return true; })()`);
  const oldListId = await waitFor(() => evaluate("window.__held.find((h) => h.name === 'getAll' && h.state === 'held')?.id ?? null"), "the list read started before the new chat", 5000).then((v) => v, () => -1);
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Before-read chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${beforeReadStart + 1}`), "the before-read chat's stream is open", 10000);
  await startReply(beforeReadStart, "Twenty-one. ");
  await waitFor(() => evaluate(`${shownText}.includes("Twenty-one. ")`), "the before-read chat's reply to start", 5000);
  await evaluate("window.__ioLog = []; true");
  await feedStream(beforeReadStart, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(beforeReadStart);
  await waitFor(() => evaluate("document.getElementById('send-button').getAttribute('aria-label') === 'Send'"), "the before-read chat's reply to end", 5000);
  const beforeReadSaved = await waitFor(() => evaluate(`(() => { const log = window.__ioLog ?? []; const put = log.filter((e) => e.name === "put" && e.event === "call").at(-1); return put !== undefined && log.some((e) => e.id === put.id && e.event === "committed"); })()`), "the before-read chat's save to commit", 5000).then(() => true, () => false);
  const oldListStillHeld = await evaluate(`window.__held.find((h) => h.id === ${oldListId})?.state === "held"`);
  const searchCleared = await evaluate(`(() => { const input = document.querySelector('.chat-search'); if (input === null) return false; input.value = ''; input.dispatchEvent(new Event('input', { bubbles: true })); return true; })()`);
  await evaluate(`window.__releaseIo("getAll", ${oldListId}); true`);
  const oldListDrewChat = await waitFor(() => evaluate(`window.__held.find((h) => h.id === ${oldListId})?.state === "fired" && [...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Before-read chat."))`), "the earlier list read to keep the chat saved while it waited", 5000).then(() => true, () => false);
  await evaluate("window.__holdIo.getAll = false; window.__releaseIo('getAll'); window.__ioLog = null; true");
  await waitFor(() => evaluate("window.__heldCompletions === 0"), "the list reads after the earlier one to be answered", 8000).then(() => true, () => false);
  const beforeReadOk = oldListTriggered && oldListId > 0 && beforeReadSaved && oldListStillHeld && searchCleared && oldListDrewChat;
  check("a list read started before a chat existed keeps that chat when answered after it was saved and released", beforeReadOk,
    beforeReadOk ? "" : JSON.stringify({ oldListTriggered, oldListId, beforeReadSaved, oldListStillHeld, searchCleared, oldListDrewChat }));

  // A list read that is held while the page holds a chat, and is then told that it failed
  // after the chat's save has landed and the page has let the chat go, does not offer the
  // chat: what the list offers when the stored chats cannot be read is what can be opened.
  const releasedBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Listed then saved.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${releasedBefore + 1}`), "the released chat's stream is open", 10000);
  await startReply(releasedBefore, "Sixteen. ");
  await waitFor(() => evaluate(`${shownText}.includes("Sixteen. ")`), "the released chat's reply", 5000);
  await evaluate("window.__holdIo.getAll = true; window.__ioLog = []; true");
  const searchTriggered = await evaluate(`(() => { const input = document.querySelector('.chat-search'); if (input === null) return false; input.value = ''; input.dispatchEvent(new Event('input', { bubbles: true })); return true; })()`);
  const releasedReadId = await waitFor(() => evaluate("window.__held.find((h) => h.name === 'getAll' && h.state === 'held')?.id ?? null"), "the list read to be held while the page holds the chat", 5000).then((v) => v, () => -1);
  await feedStream(releasedBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(releasedBefore);
  await waitFor(() => evaluate("document.getElementById('send-button').getAttribute('aria-label') === 'Send'"), "the released chat's reply to end", 5000);
  const releasedSaveCommitted = await waitFor(() => evaluate(`(() => { const log = window.__ioLog ?? []; const lastPut = log.filter((e) => e.name === "put" && e.event === "call").at(-1); return lastPut !== undefined && log.some((e) => e.id === lastPut.id && e.event === "committed"); })()`), "the released chat's save to commit", 5000).then(() => true, () => false);
  await sleep(100);
  const stillHeld = await evaluate(`window.__held.find((h) => h.id === ${releasedReadId})?.state === "held"`);
  await evaluate("window.__failHeldReads = true; window.__releaseIo('getAll'); true");
  const notAdvertised = await waitFor(() => evaluate(`window.__heldCompletions === 0 && ![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Listed then saved.")) && [...document.querySelectorAll('.chat-empty')].some((li) => li.textContent.includes("could not be read"))`), "the list to stop offering the chat", 5000).then(() => true, () => false);
  await evaluate("window.__holdIo.getAll = false; window.__failHeldReads = false; window.__ioLog = null; true");
  const releasedOk = searchTriggered && releasedReadId > 0 && releasedSaveCommitted && stillHeld && notAdvertised;
  check("a list read that fails after the page has let a chat go does not offer that chat", releasedOk,
    releasedOk ? "" : JSON.stringify({ searchTriggered, releasedReadId, releasedSaveCommitted, stillHeld, notAdvertised }));

  // A chat whose saves failed is still listed and can be reopened when the stored chats cannot
  // be read: the page holds the record, and does not need storage to show it.
  const unreadableBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await evaluate("window.__failAllPuts = true; true");
  await sendMessage("Unreadable chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${unreadableBefore + 1}`), "the unreadable chat's stream is open", 10000);
  await startReply(unreadableBefore, "Fourteen. ");
  await waitFor(() => evaluate(`${shownText}.includes("Fourteen. ")`), "the unreadable chat's reply", 5000);
  await evaluate("document.querySelector('#new-chat').click(); true");
  await evaluate("window.__failReads = true; true");
  await feedStream(unreadableBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(unreadableBefore);
  const listedWithoutStorage = await waitFor(() => evaluate(`[...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Unreadable chat."))`), "the chat to be listed from memory", 5000).then(() => true, () => false);
  await openChat("Unreadable chat.");
  const reopenedWithoutStorage = await waitFor(() => evaluate(`${shownText}.includes("Fourteen. ")`), "the reply with the stored copy unreadable", 5000).then(() => true, () => false);
  await evaluate("window.__failReads = false; window.__failAllPuts = false; true");
  const unreadableOk = listedWithoutStorage && reopenedWithoutStorage;
  check("a chat whose saves failed is still listed and can be reopened when the stored chats cannot be read", unreadableOk,
    unreadableOk ? "" : JSON.stringify({ listedWithoutStorage, reopenedWithoutStorage }));

  // A chat whose deletion is waiting for a save leaves the list at once: its row is gone in the
  // task the delete was pressed in, while the list read that follows is still held.
  const waitingBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Waiting chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${waitingBefore + 1}`), "the waiting chat's stream is open", 10000);
  await startReply(waitingBefore, "Seventeen. ");
  await waitFor(() => evaluate(`${shownText}.includes("Seventeen. ")`), "the waiting chat's reply", 5000);
  await evaluate("window.__ioDelay.put = 1500; true");
  await feedStream(waitingBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(waitingBefore);
  await waitFor(() => evaluate("document.getElementById('send-button').getAttribute('aria-label') === 'Send'"), "the waiting chat's reply to end", 5000);
  await evaluate("window.__holdIo.getAll = true; true");
  const waitingClicked = await evaluate(`(() => {
    const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Waiting chat."));
    if (item === undefined) return null;
    item.querySelector('.chat-delete').click();
    return { rowAfterClick: [...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Waiting chat.")) };
  })()`);
  // The list read that follows starts a microtask after the click; while it is held, and the
  // save the delete waits for is still held, the row is still not there.
  const goneWhileHeld = await waitFor(() => evaluate(`window.__held.some((h) => h.name === "getAll" && h.state === "held") && window.__held.some((h) => h.name === "put" && h.state === "held") && ![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Waiting chat."))`), "the row to be gone while the list read and the save are held", 3000).then(() => true, () => false);
  await evaluate("window.__holdIo.getAll = false; window.__ioDelay.put = 0; window.__releaseIo('getAll'); true");
  const waitingEnded = await waitFor(() => evaluate("window.__heldCompletions === 0"), "the waiting delete to end", 8000).then(() => true, () => false);
  await sleep(300);
  const stillGone = await evaluate(`![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Waiting chat."))`);
  const waitingOk = waitingClicked !== null && !waitingClicked.rowAfterClick && goneWhileHeld && waitingEnded && stillGone;
  check("a chat whose deletion is waiting for a save leaves the list at once, while the list read that follows is held", waitingOk,
    waitingOk ? "" : JSON.stringify({ waitingClicked, goneWhileHeld, waitingEnded, stillGone }));

  // A delete that fails puts the chat back at once, while the list read that follows is held.
  const keptBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Kept chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${keptBefore + 1}`), "the kept chat's stream is open", 10000);
  await startReply(keptBefore, "Eighteen. ");
  await feedStream(keptBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(keptBefore);
  await waitFor(() => evaluate("document.getElementById('send-button').getAttribute('aria-label') === 'Send'"), "the kept chat's reply to end", 5000);
  await sleep(300);
  await evaluate("window.__holdIo.getAll = true; window.__failDeletes = true; true");
  const keptClicked = await evaluate(`(() => {
    const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Kept chat."));
    if (item === undefined) return null;
    item.querySelector('.chat-delete').click();
    return { rowAfterClick: [...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Kept chat.")) };
  })()`);
  const deleteFailed = await waitFor(() => evaluate(`[...document.querySelectorAll('.notice-banner')].some((b) => b.textContent.includes("Could not delete this chat"))`), "the failed delete to be reported", 5000).then(() => true, () => false);
  const backWhileHeld = await evaluate(`[...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Kept chat.")) && window.__held.some((h) => h.name === "getAll" && h.state === "held")`);
  await evaluate("window.__holdIo.getAll = false; window.__releaseIo('getAll'); true");
  await waitFor(() => evaluate("window.__heldCompletions === 0"), "the list read to be answered", 8000).then(() => true, () => false);
  await sleep(300);
  const keptListed = await evaluate(`[...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Kept chat."))`);
  await openChat("Kept chat.");
  const keptReply = await waitFor(() => evaluate(`${shownText}.includes("Eighteen. ")`), "the kept chat's reply", 5000).then(() => true, () => false);
  const keptOk = keptClicked !== null && !keptClicked.rowAfterClick && deleteFailed && backWhileHeld && keptListed && keptReply;
  check("a delete that fails puts the chat back in the list at once, while the list read that follows is held", keptOk,
    keptOk ? "" : JSON.stringify({ keptClicked, deleteFailed, backWhileHeld, keptListed, keptReply }));

  // A delete that fails after its chat's streaming reply was aborted keeps the reply: the
  // aborted stream finishes while the chat is marked for deletion and the delete is still
  // pending; then the delete fails, and the page must restore and save the interrupted record
  // rather than the older stored one. Reopening then reads that saved reply only after the
  // open's read is answered.
  const noticesCleared = await evaluate(`(() => { document.querySelectorAll('.notice-dismiss').forEach((b) => b.click()); return ![...document.querySelectorAll('.notice-banner')].some((b) => b.textContent.includes("Could not delete this chat")); })()`);
  await evaluate("window.__ioLog = []; true");
  const streamDeleteBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Streaming delete chat.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${streamDeleteBefore + 1}`), "the streaming-delete chat's stream is open", 10000);
  await startReply(streamDeleteBefore, "Twenty. ");
  await waitFor(() => evaluate(`${shownText}.includes("Twenty. ")`), "the streaming-delete chat's reply to start", 5000);
  const streamAnswering = await waitFor(() => evaluate("document.getElementById('live-region').textContent === 'Answering'"), "the streaming-delete reply to be announced", 5000).then(() => true, () => false);
  const streamChatId = await waitFor(() => evaluate(`(() => { const log = window.__ioLog ?? []; const put = log.find((e) => e.name === "put" && e.event === "call" && e.recordTitle === "Streaming delete chat."); return put?.recordId ?? null; })()`), "the streaming-delete chat's first save to be made", 5000).then((v) => v, () => null);
  await evaluate("window.__ioLog = []; window.__failDeletes = true; window.__failDeleteAfterStream = true; window.__delayChatAbort = true; window.__finishChatAbort = null; true");
  const streamDeleteClicked = await evaluate(`(() => {
    const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Streaming delete chat."));
    if (item === undefined) return false;
    item.querySelector('.chat-delete').click();
    return true;
  })()`);
  const streamDeleteFailed = await waitFor(() => evaluate(`(() => {
    const f = window.__deleteFailure;
    return f !== null && f.pending === false && f.startedText === "Answering" && f.observedFinishedWhilePending === true && f.aborted === true
      && [...document.querySelectorAll('.notice-banner')].some((b) => b.textContent.includes("Could not delete this chat"));
  })()`), "the streaming delete to fail after the stream finished while the delete was pending", 5000).then(() => true, () => false);
  const streamRestored = await waitFor(() => evaluate(`[...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Streaming delete chat."))`), "the streaming-delete chat's row to return", 5000).then(() => true, () => false);
  const streamReplySaved = await waitFor(() => evaluate(`(() => {
    const log = window.__ioLog ?? [];
    const put = log.find((e) => e.name === "put" && e.event === "call" && e.recordId === ${JSON.stringify(streamChatId)} && e.recordTitle === "Streaming delete chat." && (e.replyText ?? "").includes("Twenty. "));
    return put !== undefined && log.some((e) => e.id === put.id && e.event === "committed");
  })()`), "the interrupted reply's save for this chat to commit after the failed delete", 8000).then(() => true, () => false);
  await evaluate("window.__ioLog = null; true");
  await evaluate("document.querySelector('#new-chat').click(); true");
  const streamReopenEmpty = await evaluate(`!document.querySelector('#chat-column').textContent.includes("Twenty. ")`);
  await evaluate("window.__holdIo.get = true; true");
  const streamReopenClicked = await openChat("Streaming delete chat.");
  const streamOpenReadId = await waitFor(() => evaluate("window.__held.find((h) => h.name === 'get' && h.state === 'held')?.id ?? null"), "the reopened chat's stored read to be held", 5000).then((v) => v, () => -1);
  const streamOpenReadHeldEmpty = await evaluate(`window.__held.find((h) => h.id === ${streamOpenReadId})?.state === "held" && !document.querySelector('#chat-column').textContent.includes("Twenty. ")`);
  await evaluate(`window.__holdIo.get = false; window.__releaseIo("get", ${streamOpenReadId}); true`);
  const streamReadAnswered = await waitFor(() => evaluate(`window.__held.find((h) => h.id === ${streamOpenReadId})?.state === "fired" && window.__heldCompletions === 0`), "the reopened chat's stored read to be answered", 8000).then(() => true, () => false);
  const streamReplyKept = await waitFor(() => evaluate(`${shownText}.includes("Twenty. ")`), "the interrupted stored reply after its read completed", 5000).then(() => true, () => false);
  const streamDeleteOk = noticesCleared && streamAnswering && streamChatId !== null && streamDeleteClicked && streamDeleteFailed && streamRestored && streamReplySaved && streamReopenEmpty && streamReopenClicked && streamOpenReadId > 0 && streamOpenReadHeldEmpty && streamReadAnswered && streamReplyKept;
  check("a delete that fails after aborting a streaming reply keeps and saves the interrupted reply, and reopening reads that saved reply after its read completes", streamDeleteOk,
    streamDeleteOk ? "" : JSON.stringify({ noticesCleared, streamAnswering, streamChatId, streamDeleteClicked, streamDeleteFailed, streamRestored, streamReplySaved, streamReopenEmpty, streamReopenClicked, streamOpenReadId, streamOpenReadHeldEmpty, streamReadAnswered, streamReplyKept }));

  // A chat that is opened while its read is held, and deleted from its row meanwhile, is not
  // shown when the read is answered: the delete waits for that read, and its own end is held
  // here so that what the view shows can be read while the delete is still waiting.
  const openedBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Opened while deleted.");
  await waitFor(() => evaluate(`window.__chatStreams.length === ${openedBefore + 1}`), "the opened chat's stream is open", 10000);
  await startReply(openedBefore, "Nineteen. ");
  await feedStream(openedBefore, chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 } }) + "data: [DONE]\n\n");
  await closeStreamAt(openedBefore);
  await waitFor(() => evaluate("document.getElementById('send-button').getAttribute('aria-label') === 'Send'"), "the opened chat's reply to end", 5000);
  await sleep(300);
  await evaluate("document.querySelector('#new-chat').click(); true");
  await evaluate("window.__holdIo.get = true; true");
  const openClicked = await evaluate(`(() => { const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Opened while deleted.")); if (item === undefined) return false; item.querySelector('.chat-open').click(); return true; })()`);
  const openReadId = await waitFor(() => evaluate("window.__held.find((h) => h.name === 'get' && h.state === 'held')?.id ?? null"), "the open's read to be held", 5000).then((v) => v, () => -1);
  await evaluate("window.__holdIo.delete = true; true");
  const deletedMeanwhile = await evaluate(`(() => {
    const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Opened while deleted."));
    if (item === undefined) return false;
    item.querySelector('.chat-delete').click();
    return ![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Opened while deleted."));
  })()`);
  await evaluate(`window.__releaseIo("get", ${openReadId}); true`);
  const readAnswered = await waitFor(() => evaluate(`window.__held.find((h) => h.id === ${openReadId})?.state === "fired" && window.__held.some((h) => h.name === "delete" && h.state === "held")`), "the read to be answered while the delete is waiting", 5000).then(() => true, () => false);
  const notShown = await evaluate(`!document.querySelector('#chat-column').textContent.includes("Nineteen. ")`);
  await evaluate("window.__holdIo.get = false; window.__holdIo.delete = false; window.__releaseIo('delete'); true");
  const openedDeleted = await waitFor(() => evaluate("window.__heldCompletions === 0"), "the delete to end", 8000).then(() => true, () => false);
  await sleep(300);
  const openedGone = await evaluate(`![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Opened while deleted."))`);
  const openedOk = openClicked && openReadId > 0 && deletedMeanwhile && readAnswered && notShown && openedDeleted && openedGone;
  check("a chat that is opened while its read is held and deleted meanwhile is not shown when the read is answered", openedOk,
    openedOk ? "" : JSON.stringify({ openClicked, openReadId, deletedMeanwhile, readAnswered, notShown, openedDeleted, openedGone }));

  // A send pressed in a chat whose deletion is waiting for a save starts nothing: the chat is
  // still on screen while the delete waits, and takes no new turn.
  await evaluate("window.__ioDelay.put = 1500; true");
  const deletingBefore = await evaluate("window.__chatStreams.length");
  await evaluate("document.querySelector('#new-chat').click(); true");
  await sendMessage("Deleting chat.");
  const deleteClicked = await waitFor(() => evaluate(`(() => { const item = [...document.querySelectorAll('.chat-item')].find((li) => li.querySelector('.chat-open')?.textContent.startsWith("Deleting chat.")); if (item === undefined) return false; item.querySelector('.chat-delete').click(); return true; })()`), "the deleting chat's row", 5000).then(() => true, () => false);
  const sentDuringDelete = await evaluate(`(() => { const i = document.querySelector('#composer-input'); i.focus(); i.value = "Sent while deleting."; i.dispatchEvent(new Event('input', { bubbles: true })); const b = document.querySelector('#send-button'); if (b.disabled) return false; b.click(); return true; })()`);
  await evaluate("window.__ioDelay.put = 0; true");
  const deleteEnded = await waitFor(() => evaluate(`![...document.querySelectorAll('.chat-open')].some((b) => b.textContent.startsWith("Deleting chat.")) && window.__heldCompletions === 0`), "the delete to end", 8000).then(() => true, () => false);
  await sleep(400);
  const nothingStarted = await evaluate(`window.__chatStreams.length === ${deletingBefore} && document.querySelectorAll('.chat-item.is-generating').length === 0 && !document.querySelector('#chat-column').textContent.includes("Sent while deleting.")`);
  const deletingOk = deleteClicked && sentDuringDelete && deleteEnded && nothingStarted;
  check("a send pressed in a chat whose deletion is waiting for a save starts no generation, and the chat is gone when the delete ends", deletingOk,
    deletingOk ? "" : JSON.stringify({ deleteClicked, sentDuringDelete, deleteEnded, nothingStarted }));

  // A long reply is rendered block by block while it streams, and no frame adds more than a
  // few elements: every element of every node added to the chat column since the account of
  // the frame before is counted against the frame in which it is read, after that frame's
  // animation callbacks and after layout, so a reply whose elements were rebuilt in a frame
  // would count every block already written; text rewritten in place is not counted. What the
  // frame shows is read at that moment, and compared with what the stream had been given by
  // then. The full render the page does once the reply has ended is not part of this.
  await evaluate("window.__fakeChat = true; window.__chatStream = null; true");
  const longStreamsBefore = await evaluate("window.__chatGen");
  await sendMessage("A long reply.");
  await waitFor(() => evaluate(`window.__chatGen > ${longStreamsBefore} && window.__chatStream !== null`), "the long reply's stream is open", 10000);
  const liveHost = "[...document.querySelectorAll('.msg-assistant')].at(-1)?.querySelector('.msg-text') ?? null";
  const BLOCKS = 240;
  const sentence = "The quick brown fox jumps over the lazy dog and keeps running through the field.";
  const watched = await evaluate(`(() => {
    const root = [...document.querySelectorAll('.msg-assistant')].at(-1);
    const column = document.querySelector('#chat-column');
    if (root === undefined || column === null) return false;
    // The whole column is observed, so that a reply whose root or text host were replaced
    // counts every element of the replacement.
    const stats = { frames: 0, worst: 0, added: 0, pending: 0, running: true, replaced: false, samples: [], fed: 0, carried: 0, atPaint: 0, opened: 0, twice: 0 };
    // The elements a node brings into the column, as its subtree stands when the record is
    // delivered: what the task that added it left for the frame to paint.
    const count = (node) => (node.nodeType === 1 ? 1 + node.querySelectorAll("*").length : 0);
    const observe = (records) => {
      for (const record of records) {
        for (const node of record.addedNodes) stats.pending += count(node);
        for (const node of record.removedNodes) if (node === root || node.contains(root)) stats.replaced = true;
      }
    };
    const observer = new MutationObserver(observe);
    observer.observe(column, { childList: true, subtree: true });
    // What the stream has been given, counted as the page's stream receives it, so that a
    // frame can be compared with what had been streamed when it was read.
    const stream = window.__chatStream;
    const enqueue = stream.enqueue.bind(stream);
    const decoder = new TextDecoder();
    stream.enqueue = (piece) => {
      stats.fed += (typeof piece === "string" ? piece : decoder.decode(piece)).split(${JSON.stringify(sentence)}).length - 1;
      return enqueue(piece);
    };
    let last = null;
    let frame = null;
    // A frame's account is everything added to the column since the account of the frame
    // before it was taken: from the first animation callback of the frame, whatever ran before
    // it, up to the reading of the frame after its animation callbacks and after layout, in a
    // resize observer of this watch that has been given a size to react to in every frame.
    // (It is called after the page's own observers, which were created first.) What is added
    // after that reading and before the next frame's first animation callback is counted
    // apart: the frame it was painted in is not known, so a run with any of it does not make
    // the claim.
    const settle = (f) => {
      const fresh = f.added - f.settled;
      if (fresh <= 0) return;
      if (f.settled === 0) stats.frames += 1;
      stats.added += fresh;
      stats.worst = Math.max(stats.worst, f.added);
      f.settled = f.added;
    };
    const begin = (ts) => {
      if (frame !== null && frame.ts === ts) return;
      if (frame !== null) {
        settle(frame);
        if (frame.read) stats.carried += stats.pending;
      }
      frame = { ts, added: stats.pending, settled: 0, text: "", read: false };
      stats.pending = 0;
    };
    const capture = (ts) => {
      if (frame === null || frame.ts !== ts) begin(ts);
      observe(observer.takeRecords());
      frame.added += stats.pending;
      stats.pending = 0;
    };
    const original = window.requestAnimationFrame;
    window.requestAnimationFrame = (callback) => original((ts) => {
      if (stats.running) begin(ts);
      callback(ts);
      queueMicrotask(() => { if (stats.running) capture(ts); });
    });
    // An element of this watch, out of the way and outside the column, whose width is changed
    // in every frame so that the observer below is called in that frame.
    const probe = document.createElement("div");
    probe.style.cssText = "position:fixed;left:-20px;top:-20px;width:1px;height:1px;pointer-events:none";
    document.body.appendChild(probe);
    // Every frame this watch opens is recorded by its own timestamp, with the number of times
    // the observer below was called while that frame was the one being rendered. A frame is
    // covered only when its own count is not zero: deliveries made more than once in one frame
    // do not stand for a frame in which the observer was not called.
    const openedFrames = new Map();
    let frameTs = 0;
    const open = (ts) => {
      frameTs = ts;
      openedFrames.set(ts, 0);
      probe.style.width = openedFrames.size % 2 === 0 ? "1px" : "2px";
    };
    const atPaint = typeof ResizeObserver === "function"
      ? new ResizeObserver(() => {
          if (!stats.running || frame === null || frame.ts !== frameTs) return;
          const seen = openedFrames.get(frameTs);
          if (seen !== undefined) openedFrames.set(frameTs, seen + 1);
          capture(frameTs);
          if (frame.read) return;
          // The reading of the frame: what it shows, and its account, as they stand after
          // layout and before the paint.
          frame.read = true;
          const host = ${liveHost};
          frame.text = host === null ? "" : host.textContent;
          settle(frame);
          if (frame.text !== last) {
            const blocks = frame.text.length / ${JSON.stringify(sentence)}.length;
            stats.samples.push({ blocks, exact: Number.isInteger(blocks) && frame.text === ${JSON.stringify(sentence)}.repeat(blocks), fed: stats.fed });
            last = frame.text;
          }
        })
      : null;
    if (atPaint !== null) atPaint.observe(probe);
    const tick = (ts) => {
      if (!stats.running) return;
      original(tick);
      begin(ts);
      open(ts);
      capture(ts);
    };
    original(tick);
    window.__frameNodes = stats;
    // What was added after the last reading is counted apart, like what is added between a
    // reading and the next frame's first animation callback; the frame in progress is settled.
    window.__frameWatch = () => {
      stats.running = false;
      stats.opened = openedFrames.size;
      stats.atPaint = [...openedFrames.values()].filter((seen) => seen > 0).length;
      stats.twice = [...openedFrames.values()].filter((seen) => seen > 1).length;
      window.requestAnimationFrame = original;
      delete stream.enqueue;
      observe(observer.takeRecords());
      if (frame !== null) {
        if (frame.read) stats.carried += stats.pending;
        else frame.added += stats.pending;
        stats.pending = 0;
        settle(frame);
      }
      observer.disconnect();
      if (atPaint !== null) atPaint.disconnect();
      probe.remove();
    };
    return true;
  })()`);
  check("the long reply is on the page before it is measured", watched);
  const showsBlock = (n) => evaluate(`(() => { const host = ${liveHost}; return host !== null && host.childElementCount === ${n} && host.textContent === ${JSON.stringify(sentence)}.repeat(${n}); })()`);
  let shownEverywhere = watched;
  for (let i = 1; i <= BLOCKS && shownEverywhere; i++) {
    await feed(chunk({ choices: [{ delta: { content: sentence + "\n\n" } }] }));
    // The frame the block is rendered in comes first; a slower machine is waited for.
    await evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => done(true))))");
    shownEverywhere = (await showsBlock(i)) || await waitFor(() => showsBlock(i), `block ${i} of the long reply`, 5000).then(() => true, () => false);
  }
  const streamed = JSON.parse(await evaluate(`(() => {
    window.__frameWatch();
    const host = ${liveHost};
    const root = [...document.querySelectorAll('.msg-assistant')].at(-1);
    const stats = window.__frameNodes;
    return JSON.stringify({ frames: stats.frames, worst: stats.worst, added: stats.added, replaced: stats.replaced, carried: stats.carried, fed: stats.fed, atPaint: stats.atPaint, opened: stats.opened, twice: stats.twice, connected: root !== undefined && root.isConnected, samples: stats.samples, blocks: host === null ? 0 : host.childElementCount, text: host === null ? "" : host.textContent });
  })()`));
  await feed(chunk({ choices: [], usage: { prompt_tokens: 10, completion_tokens: BLOCKS, total_tokens: 10 + BLOCKS } }) + "data: [DONE]\n\n");
  await closeStream();
  await waitFor(() => evaluate("document.querySelector('#send-button').getAttribute('aria-label') === 'Send'"), "the long reply has ended", 10000);
  await evaluate("window.__fakeChat = false; true");
  const settled = JSON.parse(await evaluate(`(() => { const host = ${liveHost}; return JSON.stringify({ blocks: host === null ? 0 : host.childElementCount, text: host === null ? "" : host.textContent, elements: host === null ? 0 : host.querySelectorAll('*').length }); })()`));
  const whole = sentence.repeat(BLOCKS);
  const exact = streamed.samples.every((sample) => sample.exact);
  const neverFewer = streamed.samples.every((sample, index) => index === 0 || sample.blocks >= streamed.samples[index - 1].blocks);
  const neverEarly = streamed.samples.every((sample) => sample.blocks <= sample.fed);
  const budgetOk = shownEverywhere && !streamed.replaced && streamed.connected && streamed.worst <= 12 && streamed.worst < streamed.blocks / 4 && streamed.frames >= BLOCKS / 2;
  const textOk = shownEverywhere && exact && neverFewer && neverEarly && streamed.fed === BLOCKS && streamed.samples.at(-1)?.blocks === BLOCKS && streamed.blocks === BLOCKS && streamed.text === whole && settled.blocks === BLOCKS && settled.text === whole;
  if (streamed.atPaint !== streamed.opened) {
    // The claim is about frames read after layout, in the check's own resize observer. A frame
    // that was read only after its animation callbacks is not the same evidence, so the run
    // does not make the claim. Each opened frame is counted once, however many deliveries it
    // had.
    const coverage = `${streamed.atPaint} of ${streamed.opened} frames were read in the resize observer, so what the other frames showed after layout is not established`;
    unsettle("a streamed reply is rendered block by block: no sampled frame adds more than a few elements", coverage);
    unsettle("every frame sampled while a reply streams shows exactly the text of whole blocks streamed, and never fewer than the frame before", coverage);
  } else if (streamed.carried > 0) {
    // Elements added after a frame was read and before the next frame's first animation
    // callback are not known to have been painted in either, so which frame added them is not
    // established and the budget is not claimed. What the frames showed is read after layout
    // in each of them, and is claimed.
    const carried = `${streamed.carried} elements were added between a frame's reading and the next frame's first animation callback, so the frame they were painted in is not established`;
    unsettle("a streamed reply is rendered block by block: no sampled frame adds more than a few elements", carried);
    check("every frame sampled while a reply streams shows exactly the text of whole blocks streamed, and never fewer than the frame before", textOk,
      shownEverywhere ? `${streamed.samples.length} frames compared; each of the ${streamed.opened} frames was read in the resize observer${streamed.twice > 0 ? `, ${streamed.twice} of them more than once` : ""}` : "a block did not show the text streamed so far");
  } else {
    check("a streamed reply is rendered block by block: no sampled frame adds more than a few elements", budgetOk,
      `largest frame added ${streamed.worst} elements over ${streamed.frames} frames; the reply has ${streamed.blocks} blocks${streamed.replaced ? "; its root was replaced while it streamed" : ""}`);
    check("every frame sampled while a reply streams shows exactly the text of whole blocks streamed, and never fewer than the frame before", textOk,
      shownEverywhere ? `${streamed.samples.length} frames compared; each of the ${streamed.opened} frames was read in the resize observer${streamed.twice > 0 ? `, ${streamed.twice} of them more than once` : ""}` : "a block did not show the text streamed so far");
  }

  check("fork is opt-in", await evaluate("!!document.querySelector('.msg-assistant') && !document.querySelector('.msg-fork')"));
  await send("Page.navigate", { url: BASE + "/?chattools=1&statusbar=0" });
  await waitFor(() => evaluate("location.search.includes('chattools=1') && !!document.querySelector('#model-picker')?.value"), "chat tools ready");
  await streamReply("Branch source.", "r-source");
  await streamReply("Only in original.", "r-original");
  const originalSession = await evaluate("window.__lastChatBody['x-session']");
  check("fork opens just the selected prefix, without a draft or generation", await evaluate(`(() => {
    const input = document.querySelector('#composer-input');
    input.value = 'Unsent original';
    const paste = new ClipboardEvent('paste', { bubbles: true, cancelable: true });
    Object.defineProperty(paste, 'clipboardData', { value: { files: [], getData: () => 'p'.repeat(4050) } });
    input.dispatchEvent(paste);
    const file = new File([], 'held.txt');
    file.text = () => new Promise(resolve => { window.releaseFile = resolve; });
    const drop = new Event('drop', { bubbles: true });
    drop.dataTransfer = { files: [file] };
    input.dispatchEvent(drop);
    const put = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function (record) {
      if (!record.title.startsWith('Fork:')) return put.call(this, record);
      IDBObjectStore.prototype.put = put;
      throw new Error('fork storage refused');
    };
    document.querySelector('.msg-fork').click();
    window.releaseFile('held content');
    return window.__chatGen === 2 && !input.value && !document.querySelector('.paste-chip')
      && document.querySelectorAll('.msg').length === 2 && ${shownText} === 'Branch source.';
  })()`));
  await waitFor(() => evaluate("[...document.querySelectorAll('.notice-banner')].some(n => n.textContent.includes('fork storage refused'))"), "fork save failure visible");
  await streamReply("Fork only.", "r-fork");
  check("new session sends only the prefix and follow-up", await evaluate(`(() => {
    const body = window.__lastChatBody;
    return body['x-session']?.startsWith('web-') && body['x-session'] !== ${JSON.stringify(originalSession)}
      && body.messages.filter(m => m.role !== 'system').map(m => m.content).join('|') === 'Branch source.|Branch source.|Fork only.';
  })()`));
  await openChat("Branch source.");
  await waitFor(() => evaluate(`${shownText}.includes('Only in original.')`), "original turns preserved");
  check("original alone keeps its draft, paste and delayed file", await evaluate(`
    document.querySelector('#composer-input').value === 'Unsent original'
    && document.querySelectorAll('.paste-chip').length === 2
    && document.querySelector('.paste-tray').textContent.includes('held.txt')
    && !${shownText}.includes('Fork only.')`));
  await openChat("Fork: Branch source.");
  await waitFor(() => evaluate(`${shownText}.includes('Fork only.')`), "fork saved independently on next turn");
  check("sent draft cleared", await evaluate("!document.querySelector('#composer-input').value && !document.querySelector('.paste-chip')"));

  // The sidebar reads the current list, not a new copy of IndexedDB for each key.
  await send("Emulation.setDeviceMetricsOverride", { width: 390, height: 790, deviceScaleFactor: 1, mobile: true });
  await evaluate(`(() => {
    const getAll = IDBObjectStore.prototype.getAll;
    window.searchReads = 0;
    IDBObjectStore.prototype.getAll = function (...args) { window.searchReads++; return getAll.apply(this, args); };
    document.querySelector('#sidebar-toggle').click();
    const search = document.querySelector('.chat-search');
    search.focus();
    for (const text of ['only in', 'ONLY IN ORIGINAL']) {
      search.value = text;
      search.dispatchEvent(new Event('input', { bubbles: true }));
    }
    return true;
  })()`);
  check("message search shows one excerpt and does not reread storage on input", await evaluate(`
    document.querySelectorAll('.chat-excerpt').length === 1 &&
    document.querySelector('.chat-excerpt').textContent.includes('Only in original.') && !window.searchReads`));
  await key("Enter", "Enter", 13);
  await waitFor(() => evaluate("!!document.querySelector('.msg-user.msg-match')"), "first matching message");
  check("Enter opens the hit on mobile with a draft intact and accessible match controls", await evaluate(`
    !document.body.classList.contains('sidebar-open') && document.activeElement.closest('.chat-find') !== null
    && document.querySelector('.msg-match .bubble').textContent === 'Only in original.'
    && document.querySelector('#composer-input').value === 'Unsent original'
    && document.querySelector('.chat-find').scrollWidth <= document.querySelector('.chat-find').clientWidth`));
  check("previous wraps and next returns to the first match", await evaluate(`(() => {
    const [previous, next] = document.querySelectorAll('.chat-find button');
    previous.click();
    const last = !!document.querySelector('.msg-assistant.msg-match');
    next.click();
    return last && !!document.querySelector('.msg-user.msg-match') && document.querySelectorAll('.msg-match').length === 1;
  })()`));
  await key("Escape", "Escape", 27);
  check("Escape dismisses matches and returns to the composer", await evaluate(`
    !document.querySelector('.msg-match, .chat-find') && document.activeElement.id === 'composer-input'`));

  // The user moved from the composer to the same chat's search controls during a file read.
  const generations = await evaluate(`(() => {
    window.__fakeChat = true;
    const file = new File([], 'late.txt');
    file.text = () => new Promise(resolve => { window.finishRead = resolve; });
    const drop = new Event('drop', { bubbles: true });
    drop.dataTransfer = { files: [file] };
    document.querySelector('#composer-input').dispatchEvent(drop);
    document.querySelector('.chat-open').click();
    return window.__chatGen;
  })()`);
  await waitFor(() => evaluate("!!document.activeElement.closest('.chat-find')"), "search controls regain focus");
  await evaluate("window.finishRead('do not submit'); true");
  await waitFor(() => evaluate("document.querySelector('.paste-tray').textContent.includes('late.txt')"), "file read finished");
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r" });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
  check("finishing a file read never redirects Enter from search to Send", await evaluate(`
    window.__chatGen === ${generations} && !!document.querySelector('.msg-assistant.msg-match')
    && document.querySelector('#composer-input').value === 'Unsent original'`));
  await evaluate("window.__fakeChat = false; true");
  await key("Escape", "Escape", 27);

  await evaluate(`(() => {
    const search = document.querySelector('.chat-search');
    search.value = 'fork only';
    search.dispatchEvent(new Event('input'));
    document.querySelector('.chat-open').click();
    return true;
  })()`);
  await waitFor(() => evaluate("!!document.querySelector('.msg-user.msg-match')"), "fork message matched");
  await evaluate("document.querySelector('.msg-match [aria-label^=Edit]').click(); true");
  await waitFor(() => evaluate("document.querySelector('.chat-empty')?.textContent === 'No chats match the search.'"), "edited turns leave the search results");
  check("an edit removes stale matches without losing the new draft", await evaluate(`
    !document.querySelector('.msg-match, .chat-find, .chat-excerpt') && !window.searchReads && document.querySelector('#composer-input').value === 'Fork only.'`));

  await evaluate(`(() => {
    const getAll = IDBObjectStore.prototype.getAll;
    IDBObjectStore.prototype.getAll = function () {
      IDBObjectStore.prototype.getAll = getAll;
      throw new Error('temporary outage');
    };
    document.querySelector('#new-chat').click();
    return true;
  })()`);
  await waitFor(() => evaluate("document.querySelector('.chat-empty')?.textContent.startsWith('Saved chats could not be read')"), "temporary listing failure");
  await evaluate(`(() => {
    const search = document.querySelector('.chat-search');
    search.focus();
    search.value = 'Only in original';
    search.dispatchEvent(new Event('input'));
    return true;
  })()`);
  await waitFor(() => evaluate("!!document.querySelector('.chat-excerpt')"), "search recovers after the transient read failure", 3000);
  const listReadsBefore = await evaluate("window.searchReads");
  await evaluate("window.lastHit = document.querySelector('.chat-excerpt'); document.dispatchEvent(new Event('visibilitychange')); true");
  await waitFor(() => evaluate("!window.lastHit.isConnected && !!document.querySelector('.chat-excerpt')"), "returning to the page refreshes chats");
  check("a returning tab reads its chat list once", await evaluate(`window.searchReads === ${listReadsBefore + 1}`));

  // A pending open can change the visible chat while the native picker is open.
  await evaluate(`(() => {
    const picker = document.querySelector('.composer input[type=file]');
    picker.click = () => {};
    document.querySelector('.attach-btn').click();
    window.finishPick = () => {
      const data = new DataTransfer();
      data.items.add(new File(['private'], 'picked.txt'));
      picker.files = data.files;
      picker.dispatchEvent(new Event('change'));
    };
    document.querySelector('.chat-open').click();
    return true;
  })()`);
  await waitFor(() => evaluate("!!document.querySelector('.msg-user.msg-match')"), "chat switched during selection");
  await evaluate("window.finishPick(); document.querySelector('#new-chat').click(); true");
  await waitFor(() => evaluate("document.querySelector('.paste-tray').textContent.includes('picked.txt')"), "file returns to the initially empty draft", 3000);
  check("file selection belongs to the draft that opened the picker", await evaluate(`
    document.querySelectorAll('.paste-chip').length === 1 && !document.querySelector('#composer-input').value`));

  // The page's egress, audited from the first request of the run until the page is navigated
  // away and the browser has gone quiet: every request the page and its other targets made went
  // to the origin it was loaded from. Observation ends before the audit's own probes are made.
  // The browser's own list of targets, which does not depend on any debugging session.
  const openOthers = async () => {
    const { targetInfos } = await sendTo(null, "Target.getTargets");
    return targetInfos.filter((info) => info.targetId !== mainTargetId);
  };
  await send("Page.navigate", { url: "about:blank" });
  await waitFor(() => evaluate("location.href === 'about:blank' && document.readyState === 'complete'"), "the page navigated away", 20000);
  // A target that outlives the page could still make a request, so the others are closed and
  // the audit waits until the browser's own list holds none of them.
  for (const info of await openOthers()) {
    await sendTo(null, "Target.closeTarget", { targetId: info.targetId }).catch((err) => { monitorErrors.push(`closing ${info.type} ${info.targetId}: ${String(err)}`); });
  }
  let othersLeft = await openOthers();
  for (let waited = 0; waited <= 10000 && othersLeft.length > 0; waited += 100) {
    await sleep(100);
    othersLeft = await openOthers();
  }
  check("every other target ended before the audit", othersLeft.length === 0, othersLeft.length === 0 ? "" : `${othersLeft.length} still open`);
  // A target is held until its watch is complete, so a chain still being set up belongs to a
  // target that has not run yet. All of them are waited for before the audit's boundary is taken.
  for (let waited = 0; waited <= 10000 && attaching.size > 0; waited += 100) await sleep(100);
  const quietBy = Date.now() + 5000;
  let seen = egress.length;
  let quietSince = Date.now();
  while (Date.now() - quietSince < 300 && Date.now() < quietBy) {
    await sleep(50);
    if (egress.length !== seen) { seen = egress.length; quietSince = Date.now(); }
  }
  check("the browser went quiet once the page was navigated away and the other targets had ended", Date.now() - quietSince >= 300,
    Date.now() - quietSince >= 300 ? "" : "requests kept arriving for five seconds");
  const mark = egress.length;
  // Every target attached before the mark was watched from its start: its network events were
  // on, it had the same attachment for targets of its own and it was resumed, all three
  // completed before it ran, and none of that is still pending.
  const unwatched = [...seenTargets.values()].filter((seen) => !seen.watched);
  const othersAtMark = await openOthers();
  check("every target the browser opened was watched from its start",
    monitorErrors.length === 0 && attaching.size === 0 && unwatched.length === 0 && othersAtMark.length === 0,
    monitorErrors.length > 0 ? monitorErrors.join("; ") : unwatched.length > 0 ? `${unwatched.length} of ${seenTargets.size} targets were not watched` : "");
  const foreign = egress.slice(0, mark).filter((entry) => foreignOrigin(entry.url) !== null);
  check("the page and its workers made no request to another origin during the whole run", foreign.length === 0,
    foreign.length === 0
      ? `${mark} requests audited`
      : JSON.stringify(foreign.slice(0, 5).map(describeEntry)));

  // The audit is proved by requests that do leave: one from the page and one from a worker, to
  // an endpoint this run owns. Both have to be reported with that origin, the code that made
  // them and the kind of target they came from.
  const probePage = `${PROBE_ORIGIN}/egress-probe`;
  const probeWorker = `${PROBE_ORIGIN}/worker-probe`;
  const workerSource = "self.workerProbe = function workerProbe() { return fetch(" + JSON.stringify(probeWorker) + ", { mode: 'no-cors' }); }; self.onmessage = () => { self.workerProbe().catch(() => {}); };";
  await evaluate(`(() => {
    window.__egressProbe = function egressProbe() { return fetch(${JSON.stringify(probePage)}, { mode: "no-cors" }); };
    const source = ${JSON.stringify(workerSource)};
    window.__probeWorker = new Worker(URL.createObjectURL(new Blob([source], { type: "text/javascript" })));
    return true;
  })()`);
  const workerAttached = await waitFor(() => [...targetTypes.values()].includes("worker"), "the probe's worker target", 10000).then(() => true, () => false);
  await evaluate(`(async () => {
    try { await window.__egressProbe(); } catch { /* the endpoint answered */ }
    window.__probeWorker.postMessage("go");
    return true;
  })()`);
  const isProbe = (entry) => entry.url === probePage || entry.url === probeWorker;
  const probes = await waitFor(
    () => { const found = egress.slice(mark).filter(isProbe); return found.length >= 2 ? found : null; },
    "both probes recorded",
    10000
  ).then((found) => found, () => egress.slice(mark).filter(isProbe));
  const fromPage = probes.find((entry) => entry.url === probePage);
  const fromWorker = probes.find((entry) => entry.url === probeWorker);
  check("a request to another origin is recorded with that origin, the code that made it and the target it came from",
    monitorErrors.length === 0 && workerAttached && fromPage !== undefined && fromWorker !== undefined
      && foreignOrigin(fromPage.url) === PROBE_ORIGIN && triedBy(fromPage).includes("egressProbe") && fromPage.target === "page"
      && foreignOrigin(fromWorker.url) === PROBE_ORIGIN && triedBy(fromWorker).includes("workerProbe") && fromWorker.target === "worker",
    JSON.stringify(probes.map(describeEntry)));
} catch (err) {
  check("browser run completed", false, String(err).slice(0, 300));
  if (sessionId !== null) {
    try {
      console.log("Requests:", [...requests]);
      console.log("Page head:", await evaluate("document.body.innerText.slice(0, 1600)"));
      console.log("Page:", await evaluate("document.body.innerText.slice(-800)"));
    } catch { /* the browser may have already exited */ }
  }
} finally {
  await teardown();
}
console.log(failures.length > 0 ? "FAILURES: " + failures.join(", ")
  : unsettled.length > 0 ? "UNSETTLED: " + unsettled.join(", ")
  : "ALL BROWSER CHECKS PASSED");
process.exit(failures.length === 0 && unsettled.length === 0 && process.exitCode !== 1 ? 0 : 1);
