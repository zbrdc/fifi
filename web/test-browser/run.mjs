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
import { join } from "node:path";
import { stopChild } from "./cleanup.mjs";

const PORT = 4319;
const BASE = `http://127.0.0.1:${PORT}`;
const failures = [];
const requests = new Set();
const check = (name, ok, detail = "") => {
  console.log((ok ? "PASS " : "FAIL ") + name + (detail ? " :: " + detail : ""));
  if (!ok) failures.push(name);
};

if (spawnSync("chromium", ["--version"], { stdio: "ignore" }).status !== 0) {
  console.error("test:browser needs `chromium` on PATH (no browser dependency is added by design).");
  process.exit(2);
}

const now = Date.now();
const ACTIVE = {
  request_id: "r-live", model: "fake", engine: "e1", session: "web-live", phase: "decode",
  prompt_tokens: 50, completion_tokens: 7, started_at_ms: now,
};
const ROW = {
  model: "fake", engine: "e1", session: "web-test", started_at_ms: now, stream: true,
  status: 200, outcome: "ok", error_code: null, finish_reason: "stop",
  prompt_tokens: 100, completion_tokens: 20, reused_tokens: 10,
  queue_wait_ms: 3, prefill_ms: 40, time_to_first_token_ms: 120, decode_tokens_per_second: 55.5,
  prefill_bank_passes: 4, prefill_bank_misses: 2, prefill_bank_upload_bytes: 1024,
};
let sample = 0;
let logPoll = 0;
let metricsPoll = 0;
let metricsRefuse = false;
let metricsDropEngine = false;
let metricsFail = false;
let metricsHold = false;
let metricsRequests = 0;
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
const metricsText = () => {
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
    'fifi_gpu_power_watts{gpu_uuid="GPU-1234-abcd",gpu_index="0",gpu_name="Test GPU",pci_bus_id="00000000:01:00.0"} 120.5',
    'fifi_gpu_power_watts{gpu_uuid="GPU-5678-efgh",gpu_index="1",gpu_name="Test GPU 2",pci_bus_id="00000000:02:00.0"} 79.5',
    "",
  ].join("\n");
};
const stub = (url) => {
  if (url.endsWith("/health") || url.endsWith("/ready")) return { body: { status: "ok" } };
  if (url.includes("/v1/models")) return { body: { object: "list", data: [{ id: "fake", object: "model", created: 1700000000, owned_by: "fifi", engines: [{ id: "e1", state: "ready", cache: { kv_bytes: 1024, prefix_hits: 3, prefix_misses: 1 } }] }] } };
  if (url.includes("/v1/system")) {
    sample += 1;
    return { body: { version: "test", backends_compiled: [],
      capabilities: {
        sample_trace: false, supervised_engines: false, route_trace: false, grammar_constrained: false,
        launch_families: { qwen3_6_35b_a3b: { context_limit: true, kv_dtypes: ["f32", "bf16", "q8"] } },
      },
      host: {
        cpu_threads: 8, mem_total_bytes: 8589934592, mem_available_bytes: 4294967296,
        cpu_times: [sample * 25, 0, 0, sample * 75],
        proc_io: { read_bytes: sample * 10000, write_bytes: 0 },
      }, engines: [{ id: "e1", model: "fake", family: "qwen3_6_35b_a3b", state: "ready", queued: 1, context_limit: 4096,
        settings: [{ key: "kv_dtype", value: "q8", origin: "config_file" }],
        sampling_defaults: { temperature: 0.6, top_p: 0.95, top_k: 20 },
        capabilities: { prefix_reuse: true, route_trace: false, context_limit_override: true, kv_dtypes: ["f32", "bf16", "q8"] },
        scheduler: { live: 1, queued: 1, max_window: 4, windows: 42, sessions_reused: 6, admitted: 9, deferred: 0, rejected: 0, preempted_recompute: 0, preempted_swap: 0 },
        expert_placement: { mode: "disk_streamed", vram_bytes: 1024, ram_bytes: 0,
          disk_bytes: 8 * 1024 ** 3, slots_per_layer: 8 } }] } };
  }
  if (url.includes("/v1/logs")) {
    logPoll += 1;
    return { body: { events: Array.from({ length: 30 + logPoll }, (_, i) => ({
      ts_ms: now + i, line: i === 0 ? "engine e1 registered" : "Download finished " + i,
    })) } };
  }
  if (url.includes("/v1/telemetry")) return { body: { gpus: [{ index: 0, name: "Test GPU", util_percent: 42, mem_used_bytes: 1073741824, mem_total_bytes: 8589934592, temp_c: 50, power_w: 100 }], source: "nvidia-smi", error: null } };
  if (url.includes("/v1/recent-requests")) return { body: { requests: [ROW], active: [ACTIVE] } };
  if (url.includes("/v1/engines")) return { body: { engines: [] } };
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
  'data: {"choices":[{"delta":{"content":"```ts\\nconst x"}}]}\n\n',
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
async function waitFor(fn, label, timeout = 15000) {
  const start = Date.now();
  for (;;) {
    const v = await fn();
    if (v) return v;
    if (Date.now() - start > timeout) throw new Error("timeout waiting for " + label);
    await sleep(150);
  }
}

// Spawn Vite directly so the process we stop actually owns the listening port.
const vite = spawn(process.execPath, [join(process.cwd(), "node_modules", "vite", "bin", "vite.js"),
  "preview", "--port", String(PORT), "--strictPort", "--host", "127.0.0.1"], { stdio: "ignore" });
const profile = mkdtempSync(join(tmpdir(), "fifi-browser-test-"));
const chrome = spawn("chromium", ["--headless=new", "--disable-gpu", "--no-sandbox", "--remote-debugging-port=9339", `--user-data-dir=${profile}`, "about:blank"],
  { stdio: "ignore", detached: process.platform !== "win32" });

let ws; let nextId = 0; const pending = new Map(); let sessionId = null;
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++nextId;
  pending.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
});
const evaluate = async (expression) => {
  const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error("evaluate failed: " + JSON.stringify(r.exceptionDetails).slice(0, 300));
  return r.result?.value;
};

try {
  await waitFor(async () => {
    try { return (await fetch(BASE + "/")).ok; } catch { return false; }
  }, "vite preview");
  const version = await waitFor(async () => {
    try { return await (await fetch("http://127.0.0.1:9339/json/version")).json(); } catch { return null; }
  }, "chromium CDP");
  ws = new WebSocket(version.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r, { once: true }));
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message));
      else resolve(msg.result);
    }
    if (msg.method === "Fetch.requestPaused" && (msg.sessionId === sessionId || msg.params)) {
      const { requestId, request } = msg.params;
      requests.add(request.url);
      const respond = (status, type, body) => ws.send(JSON.stringify({
        id: ++nextId + 100000, method: "Fetch.fulfillRequest", sessionId,
        params: { requestId, responseCode: status, responseHeaders: [{ name: "Content-Type", value: type }], body: Buffer.from(body).toString("base64") },
      }));
      if (request.url.includes("/v1/chat/completions")) {
        respond(200, "text/event-stream", SSE);
      } else if (request.url.endsWith("/metrics")) {
        metricsRequests += 1;
        const reply = () => {
          if (metricsRefuse) respond(401, "application/json", JSON.stringify({ error: { message: "unauthorized", code: "unauthorized" } }));
          else if (metricsFail) respond(503, "application/json", JSON.stringify({ error: { message: "metrics unavailable", code: "backend_error" } }));
          else respond(200, "text/plain; version=0.0.4", metricsText());
        };
        // On request, the answer is held so a scrape can be in flight
        // while the tab is hidden.
        if (metricsHold) setTimeout(reply, 2500);
        else reply();
      } else {
        const hit = stub(request.url);
        if (hit) respond(200, "application/json", JSON.stringify(hit.body));
        else ws.send(JSON.stringify({ id: ++nextId + 100000, method: "Fetch.continueRequest", sessionId, params: { requestId } }));
      }
    }
  });
  const target = await send("Target.createTarget", { url: "about:blank" });
  const attached = await send("Target.attachToTarget", { targetId: target.targetId, flatten: true });
  sessionId = attached.sessionId;
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Fetch.enable", { patterns: [{ urlPattern: BASE + "/v1/*" }, { urlPattern: BASE + "/health" }, { urlPattern: BASE + "/ready" }, { urlPattern: BASE + "/metrics" }] });
  await send("Page.addScriptToEvaluateOnNewDocument", {
    // The saved status-bar choice survives a reload, as it does in a real browser.
    source: "(() => { const prev = JSON.parse(localStorage.getItem('fifi-settings') || '{}'); localStorage.setItem('fifi-settings', JSON.stringify({theme:'system', model:'fake', inspectorOpen:false, statusBar: prev.statusBar === true, drawer:{temperature:null,topP:null,topK:null,maxTokens:2048,thinking:'default',systemMessage:'',recordTrace:false}})); })();",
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
  check("inspector gates sample trace off when server capability is false", await evaluate(`(() => {
    const btn = document.querySelector('#drawer-button');
    btn.click();
    const opened = document.querySelector('#view-chat').classList.contains('inspector-open');
    const traceDisabled = document.querySelector('#drawer-record-trace')?.disabled === true;
    btn.click();
    const closed = !document.querySelector('#view-chat').classList.contains('inspector-open');
    return opened && traceDisabled && closed;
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
  await evaluate(`document.querySelector('#status-bar-toggle').click(); true`);
  check("switching the bar on shows no figure from before the interruption", await evaluate(`(() => {
    const values = [...document.querySelectorAll('.status-fact-value')].map(n => n.textContent);
    // The queue fact reads "— live · — queued"; no value carries a number.
    return values.length === 5 && values.every(v => v.includes('—') && !/\\d/.test(v));
  })()`));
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
  const scrapesAtStop = JSON.parse(await evaluate("JSON.stringify(window.__fifiMetricsDiagnostics())")).scrapes;
  await sleep(12000);
  check("a stopped poll is not retried on a timer", await evaluate(
    `window.__fifiMetricsDiagnostics().scrapes === ${scrapesAtStop} && document.querySelector('#status-bar').dataset.state === 'unauthorized'`
  ));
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

  // A scrape that was already on its way when the tab was hidden is not
  // ingested as an observation after the interruption.
  const hide = `(() => { Object.defineProperty(document, 'hidden', { get: () => true, configurable: true }); document.dispatchEvent(new Event('visibilitychange')); return true; })()`;
  const show = `(() => { Object.defineProperty(document, 'hidden', { get: () => false, configurable: true }); document.dispatchEvent(new Event('visibilitychange')); return true; })()`;
  const scrapesBeforeHide = JSON.parse(await evaluate("JSON.stringify(window.__fifiMetricsDiagnostics())")).scrapes;
  const requestsBeforeHide = metricsRequests;
  metricsHold = true;
  await waitFor(() => metricsRequests > requestsBeforeHide, "a scrape in flight");
  await evaluate(hide);
  metricsHold = false;
  await sleep(3500);
  check("a scrape in flight when the tab is hidden is dropped", await evaluate(
    `window.__fifiMetricsDiagnostics().scrapes === ${scrapesBeforeHide}`
  ));
  await evaluate(show);
  await waitFor(() => evaluate(`window.__fifiMetricsDiagnostics().scrapes > ${scrapesBeforeHide}`), "scrape after returning to the tab", 20000);
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "live after returning", 20000);
  check("returning to the tab scrapes again", true);

  // Hiding the tab repaints at once, and so does returning to it: what
  // was true of the last scrape is not shown as live in between. Rates
  // need two scrapes after an interruption, so wait until every figure
  // has something current before hiding the tab.
  await waitFor(() => evaluate(`(() => {
    const values = [...document.querySelectorAll('.status-fact-value')].map((n) => n.textContent);
    return values.length === 5 && values.every((v) => /\\d/.test(v));
  })()`), "every figure current", 30000);
  const interruptedWithNoFigure = `(() => {
    const values = [...document.querySelectorAll('.status-fact-value')].map((n) => n.textContent);
    return document.querySelector('#status-bar').dataset.state === 'interrupted'
      && values.length === 5 && values.every((v) => v.includes('—') && !/\\d/.test(v));
  })()`;
  await evaluate(hide);
  check("hiding the tab ends the current readings at once", await evaluate(interruptedWithNoFigure));
  metricsHold = true;
  await evaluate(show);
  await sleep(500);
  check("returning to the tab shows no figure until the next scrape lands", await evaluate(interruptedWithNoFigure));
  metricsHold = false;
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "live after the held scrape", 20000);

  // Returning to the tab is not a reason to retry a refused key.
  metricsRefuse = true;
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'unauthorized'"), "metrics unauthorized again", 20000);
  const requestsAtStop = metricsRequests;
  for (let i = 0; i < 2; i++) {
    await evaluate(hide);
    await sleep(300);
    await evaluate(show);
    await sleep(300);
  }
  await sleep(12000);
  check("returning to the tab does not retry a refused key",
    metricsRequests === requestsAtStop && (await evaluate("document.querySelector('#status-bar').dataset.state === 'unauthorized'")));
  metricsRefuse = false;
  await evaluate(`document.querySelector('.status-retry').click(); true`);
  await waitFor(() => evaluate("document.querySelector('#status-bar').dataset.state === 'live'"), "metrics recovered by Retry again", 20000);

  // Large paste becomes a chip, not textarea text.
  await evaluate(`(() => { const input = document.querySelector('#composer-input'); const text = Array.from({length: 40}, (_, i) => 'line ' + i).join('\\n'); const e = new ClipboardEvent('paste', {bubbles: true, cancelable: true}); Object.defineProperty(e, 'clipboardData', {value: {getData: (t) => t === 'text' ? text : '', files: []}}); input.dispatchEvent(e); return true; })()`);
  check("large paste chip", await evaluate("document.querySelectorAll('.paste-chip').length === 1"));
  check("textarea not flooded", await evaluate("document.querySelector('#composer-input').value === ''"));

  // Monitor: 4-col KPI grid, active lanes, structured engines, tabbed Requests & Rates, Events, MoE routing.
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
  await evaluate("document.querySelector('.req-inspect').click(); true");
  await waitFor(() => evaluate("document.querySelector('#monitor-request-detail').open"), "detail drawer");
  check("request detail drawer shows request facts", await evaluate("document.querySelector('#monitor-request-detail').textContent.includes('Prompt tokens')"));
  check("request detail shows measured prefill expert activity", await evaluate(
    "document.querySelector('#monitor-request-detail').textContent.includes('4 admit passes · 2 experts moved · 1 KiB queued for copy')"
  ));
  await evaluate("document.querySelector('#monitor-request-detail button').click(); true");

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
} catch (err) {
  check("browser run completed", false, String(err).slice(0, 300));
  if (sessionId !== null) {
    try {
      console.log("Requests:", [...requests]);
      console.log("Page:", await evaluate("document.body.innerText.slice(-800)"));
    } catch { /* the browser may have already exited */ }
  }
} finally {
  try { ws?.close(); } catch {}
  await Promise.all([stopChild(chrome, { processGroup: true }), stopChild(vite)]);
  rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
}
console.log(failures.length === 0 ? "ALL BROWSER CHECKS PASSED" : "FAILURES: " + failures.join(", "));
process.exit(failures.length === 0 ? 0 : 1);
