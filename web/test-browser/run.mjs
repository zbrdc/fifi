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
  await send("Fetch.enable", { patterns: [{ urlPattern: BASE + "/v1/*" }, { urlPattern: BASE + "/health" }, { urlPattern: BASE + "/ready" }] });
  await send("Page.addScriptToEvaluateOnNewDocument", {
    source: "localStorage.setItem('fifi-settings', JSON.stringify({theme:'system', model:'fake', inspectorOpen:false, drawer:{temperature:null,topP:null,topK:null,maxTokens:2048,thinking:'default',systemMessage:'',recordTrace:false}}));",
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
