// Pure view model for fifi.queue-blockers.v1. The browser renders only textContent.

export interface BlockerSource { available: boolean; captured_at: number | null; observation_age_sec: number | null; stale: boolean; uncertainty: string; provenance: string; }
export interface Attempt { attempt: number; state: string; local_job_id: string | null; reason_code: string; heartbeat_at: number | null; updated_at: number | null; }
export interface ChainNode { entity_key: string; blocker_class: string; target_key: string | null; edge_type: string | null; confidence: string; uncertainty: string; }
export interface Chain { head: string; nodes: ChainNode[]; cycle: boolean; cycle_verified: boolean; cycle_class: string | null; uncertainty: string; truncated: boolean; resolved: boolean; resolved_at: number | null; owner_action: string; next_wake_condition: string; }
export interface BlockerEntity {
  entity_key: string; durable_job_id: string | null; attempts: Attempt[]; coordinator_job_id: string | null;
  issue_id: number | null; lane: string | null; gate_stage: string | null; decision_id: string | null;
  reservation: { lane: string; generation: string; job: string | null; progress_at: number | null } | null;
  cache: { requested: string | null; effective: string | null; fallback_reason: string | null; uncertainty: string };
  observed_at: number; uncertainty: string; resolved: boolean; resolved_at: number | null;
  lifecycle: { state: string; blocker_class: string; blocker_summary: string; blocker_evidence: string };
  blocker: { class: string; target_key: string | null; edge_type: string | null; confidence: string };
  wake: { next_wake_condition: string; owner_action: string };
}
export interface BlockerPayload {
  schema: string; captured_at: number; sources: Record<string, BlockerSource>; entities: BlockerEntity[]; chains: Chain[];
  summary: { entities: number; durable_jobs: number; direct_coordinator_jobs: number; coordinator_jobs: number; attempts: number };
  capacity: { storage_by_device: Record<string, Record<string, unknown>>; slots: Record<string, number | null>; locks: Record<string, string> };
  advisor: { available: boolean; health: Record<string, unknown> | null; scheduling_mode: string | null; fallback_reason: string | null; decision_id: string | null; uncertainty: string };
  limits: { max_depth: number; max_nodes: number; max_chains: number; truncated: boolean };
}
export interface EntityView { key: string; title: string; href: string; badge: string; badgeClass: string; meta: Array<[string, string]>; }
export interface ViewModel { summary: string; banner: string; truncated: boolean; entities: EntityView[]; chains: string[]; sources: string[]; capacity: string[]; }

const ADVISOR_STALE_SEC = 300;
const TEXT_LIMIT = 200;

function obj(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : null;
}
function num(value: unknown): number | null { return typeof value === "number" && Number.isFinite(value) ? value : null; }
function bounded(value: unknown, limit = TEXT_LIMIT): string {
  return value === null || value === undefined ? "" : String(value).slice(0, limit);
}

// The backend emits issue_id, not a URL; link only to the existing bug-worker page.
export function safeIssueHref(issueId: unknown): string {
  return typeof issueId === "number" && Number.isSafeInteger(issueId) && issueId > 0 ? "/issue-fix.html" : "";
}

export function formatAge(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "unknown";
  const age = Math.round(seconds);
  const [unit, step] = age < 60 ? ["s", 1] : age < 3600 ? ["m", 60] : age < 86400 ? ["h", 3600] : ["d", 86400];
  return `${Math.floor(age / step)}${unit} ago`;
}

function advisorProblem(advisor: unknown): string | null {
  const a = obj(advisor);
  if (!a || a.available !== true) return "unavailable";
  if (a.uncertainty !== "none") return bounded(a.uncertainty, 40) || "unknown";
  const health = obj(a.health);
  if (!health || health.observed !== true) return "unobserved";
  const age = num(health.observation_age_sec), err = bounded(health.last_error_class, 40);
  const detail = [err ? `error=${err}` : "", age !== null ? `aged ${Math.round(age)}s` : ""].filter(Boolean).join(", ");
  if (health.degraded === true || age === null || age > ADVISOR_STALE_SEC) return `degraded${detail ? ` (${detail})` : ""}`;
  return health.degraded === false ? null : "unknown";
}

export function degradedSources(payload: BlockerPayload): string[] {
  const sources = obj(payload.sources);
  const empty = !sources || Object.keys(sources).length === 0;
  const bad = empty ? ["sources"] : Object.keys(sources).sort().filter((name) => {
    const entry = obj(sources[name]);
    return !entry || entry.stale === true || entry.available !== true || entry.uncertainty !== "none";
  });
  if (advisorProblem(payload.advisor)) bad.push("advisor");
  return bad;
}

export function bannerText(payload: BlockerPayload): string {
  const parts = degradedSources(payload).map((name) => {
    if (name === "sources") return "sources: missing_source";
    if (name === "advisor") return `advisor: ${advisorProblem(payload.advisor)}`;
    const entry = obj(obj(payload.sources)?.[name]);
    const age = num(entry?.observation_age_sec);
    return `${name}: ${bounded(entry?.uncertainty, 40) || "missing"}${age !== null ? ` (aged ${Math.round(age)}s)` : ""}`;
  });
  return parts.length ? `Degraded view — ${parts.join(", ")}` : "";
}

function degradedDetail(payload: BlockerPayload, name: string): string {
  if (name === "sources") return "sources (unknown): missing_source · age unknown";
  if (name === "advisor") return `advisor (advisor_health): ${advisorProblem(payload.advisor)}`;
  const entry = obj(obj(payload.sources)?.[name]);
  return `${name} (${bounded(entry?.provenance, 80) || "unknown"}): ${bounded(entry?.uncertainty, 40) || "missing"} · ${formatAge(num(entry?.observation_age_sec))}`;
}

function pair(label: string, values: unknown): string {
  const map = obj(values);
  const entries = map ? Object.entries(map).map(([k, v]) => `${bounded(k, 40)}: ${bounded(v ?? "unknown", 40)}`) : [];
  return `${label} — ${entries.length ? entries.join(" · ") : "unknown"}`;
}

function advisorLines(advisor: unknown): string[] {
  const a = obj(advisor), health = obj(a?.health);
  const err = bounded(health?.last_error_class, 40), abstentions = num(health?.abstentions);
  const head = [`status: ${advisorProblem(a) ?? "healthy"}`, `available: ${a?.available === true ? "yes" : "no"}`,
    `uncertainty: ${bounded(a?.uncertainty, 40) || "unknown"}`,
    `degraded: ${health?.degraded === true ? "yes" : health?.degraded === false ? "no" : "unknown"}`,
    `observation age: ${formatAge(num(health?.observation_age_sec))}`,
    err ? `last error: ${err}` : "", abstentions !== null ? `abstentions: ${abstentions}` : ""].filter(Boolean);
  return [`advisor — ${head.join(" · ")}`,
    `scheduling — mode: ${bounded(a?.scheduling_mode, 64) || "unknown"} · fallback: ${bounded(a?.fallback_reason, 160) || "none"} · decision: ${bounded(a?.decision_id, 64) || "unknown"}`];
}

export function capacityLines(payload: BlockerPayload): string[] {
  const cap = obj(payload.capacity), lines = advisorLines(payload.advisor);
  lines.push(pair("slots", cap?.slots), pair("locks", cap?.locks));
  for (const [device, view] of Object.entries(obj(cap?.storage_by_device) || {})) {
    const row = obj(view);
    lines.push(`${bounded(device, 40)} — pressure: ${bounded(row?.pressure, 40) || "unknown"} · accounting: ${row?.accounting_complete === true ? "complete" : row?.accounting_complete === false ? "incomplete" : "unknown"}`);
  }
  return lines;
}

export function describeEntity(entity: BlockerEntity): EntityView {
  const key = entity.entity_key || "unknown";
  const issue = entity.issue_id === null ? "" : ` #${entity.issue_id}`;
  const cls = entity.blocker?.class || "unknown";
  const badge = entity.resolved ? "resolved" : cls === "unknown" ? "unknown blocker" : cls;
  const badgeClass = entity.resolved ? "ok" : cls === "unknown" || entity.uncertainty !== "none" ? "warn" : "blocked";
  const meta: Array<[string, string]> = [["key", key], ["state", entity.lifecycle?.state || "unknown"],
    ["blocker", entity.lifecycle?.blocker_summary || cls], ["progress", entity.lifecycle?.blocker_evidence || "unknown"],
    ["wake", entity.wake?.next_wake_condition || "unknown"], ["owner action", entity.wake?.owner_action || "none"],
    ["cache", entity.cache?.effective || "unknown"]];
  if (entity.durable_job_id) meta.push(["durable", `${entity.durable_job_id} · ${entity.attempts.length} attempt(s)`]);
  for (const a of entity.attempts || []) meta.push([`attempt ${a.attempt}`, `${a.local_job_id || "?"} · ${a.state}`]);
  if (entity.coordinator_job_id) meta.push(["coordinator", entity.coordinator_job_id]);
  if (entity.reservation) meta.push(["reservation", `${entity.reservation.lane}:${entity.reservation.generation}`]);
  if (entity.gate_stage) meta.push(["stage", entity.gate_stage]);
  if (entity.decision_id) meta.push(["decision", entity.decision_id]);
  return { key, title: `${entity.lane ? `lane:${entity.lane}` : key}${issue}`,
    href: safeIssueHref(entity.issue_id), badge, badgeClass, meta };
}

export function formatChain(chain: Chain): string {
  const text = (Array.isArray(chain.nodes) ? chain.nodes : [])
    .map((n) => bounded(n?.entity_key, 80)).join(" -> ") || "empty";
  const tag = chain.resolved ? "resolved" : chain.cycle ? bounded(chain.cycle_class, 40) || "suspected cycle"
    : chain.truncated ? "truncated" : "";
  return [`${text}${tag ? ` [${tag}]` : ""}`, `uncertainty: ${bounded(chain.uncertainty, 40) || "unknown"}`,
    `wake: ${bounded(chain.next_wake_condition, 120) || "unknown"}`,
    `owner action: ${bounded(chain.owner_action, 120) || "none"}`].filter(Boolean).join(" · ");
}

export function buildViewModel(payload: BlockerPayload, cap = 50): ViewModel {
  const entities = (Array.isArray(payload.entities) ? payload.entities : []).slice(0, cap);
  const chains = (Array.isArray(payload.chains) ? payload.chains : []).slice(0, 50);
  const s = payload.summary;
  const count = s ? `${s.durable_jobs} durable jobs · ${s.direct_coordinator_jobs} direct jobs · ${s.attempts} attempts`
    : `${entities.length} entities`;
  const bad = degradedSources(payload);
  return {
    summary: `${count} · ${bad.length} degraded source(s)`,
    banner: bannerText(payload),
    truncated: Boolean(payload.limits?.truncated) || (payload.entities?.length ?? 0) > cap
      || (payload.chains?.length ?? 0) > 50,
    entities: entities.map(describeEntity),
    chains: chains.map(formatChain),
    sources: bad.map((name) => degradedDetail(payload, name)),
    capacity: capacityLines(payload),
  };
}

export function createLoadGuard(): (run: () => Promise<void>) => Promise<void> {
  let busy = false;
  return async (run: () => Promise<void>): Promise<void> => {
    if (busy) return;
    busy = true;
    try { await run(); } finally { busy = false; }
  };
}

export function parseSseFrame(frame: string): { id: number | null; event: string; data: string } | null {
  let id: number | null = null;
  let event = "message";
  const data: string[] = [];
  for (const line of frame.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("id:") && /^[0-9]+$/.test(line.slice(3).trim())) id = Number(line.slice(3).trim());
    else if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).trim());
  }
  return data.length ? { id, event, data: data.join("\n") } : null;
}

const POLL_MS = 10000;
const TOKEN_KEY = "fifi-queue.token";
export interface Dom {
  status: HTMLElement; banner: HTMLElement; summary: HTMLElement; truncated: HTMLElement;
  entities: HTMLElement; chains: HTMLElement; sources: HTMLElement; capacity: HTMLElement;
}
export interface BlockerRuntime {
  fetch: (input: string, init?: RequestInit) => Promise<Response>;
  setTimeout: (fn: () => void, ms: number) => unknown;
  setInterval: (fn: () => void, ms: number) => unknown;
  hidden: () => boolean;
}
export interface BlockerController { start(): void; submit(): void; onVisible(): void; poll(): void; }

function el<K extends keyof HTMLElementTagNameMap>(id: string): HTMLElementTagNameMap[K] {
  const found = document.getElementById(id);
  if (!found) throw new Error(`missing element #${id}`);
  return found as HTMLElementTagNameMap[K];
}
function node<K extends keyof HTMLElementTagNameMap>(tag: K, text: string, cls = ""): HTMLElementTagNameMap[K] {
  const created = document.createElement(tag);
  created.textContent = text;
  if (cls) created.className = cls;
  return created;
}
function storedToken(): string {
  try { return localStorage.getItem(TOKEN_KEY) ?? ""; } catch { return ""; }
}
function saveToken(token: string): void {
  try { localStorage.setItem(TOKEN_KEY, token); } catch { /* Keep token in this page view only. */ }
}

export function render(view: ViewModel, d: Dom): void {
  d.summary.hidden = false;
  d.summary.textContent = view.summary;
  d.banner.hidden = view.banner === "";
  d.banner.textContent = view.banner;
  d.truncated.hidden = !view.truncated;
  d.entities.replaceChildren();
  for (const item of view.entities) {
    const card = node("article", "", "card");
    const head = node("div", "", "head");
    const title = node(item.href ? "a" : "span", item.title, "title");
    if (item.href) (title as HTMLAnchorElement).href = item.href;
    head.append(title, node("span", item.badge, `badge ${item.badgeClass}`));
    const meta = node("dl", "", "meta");
    for (const [label, value] of item.meta) meta.append(node("dt", label), node("dd", value));
    card.append(head, meta);
    d.entities.append(card);
  }
  d.chains.replaceChildren();
  for (const line of view.chains) d.chains.append(node("li", line, "nodes"));
  d.sources.replaceChildren();
  for (const line of view.sources) d.sources.append(node("li", line, "degraded"));
  d.capacity.replaceChildren();
  for (const line of view.capacity) d.capacity.append(node("div", line, "card"));
  d.status.textContent = `loaded ${new Date().toLocaleTimeString()}`;
}

export function createBlockersController(d: Dom, tokenInput: HTMLInputElement,
  baseInput: HTMLInputElement, rt: BlockerRuntime): BlockerController {
  const guard = createLoadGuard();
  let epoch = 0, lastEventId = 0, backoffMs = 1000, degraded = false;
  let sseAbort: AbortController | null = null;
  const auth = (): Record<string, string> => ({ Authorization: `Bearer ${tokenInput.value.trim()}` });
  const base = (): string => baseInput.value.trim().replace(/\/+$/, "");
  const degrade = (message: string, focusToken: boolean): void => {
    degraded = true;
    d.status.textContent = message;
    d.banner.hidden = false; d.banner.textContent = `Degraded view — ${message}`;
    if (focusToken) tokenInput.focus();
  };
  const load = (focusToken: boolean): Promise<void> => guard(async () => {
    const token = tokenInput.value.trim();
    if (!token) { degrade("Unavailable: no bearer token", focusToken); return; }
    saveToken(token);
    try {
      const resp = await rt.fetch(`${base()}/v1/queue/blockers`, { headers: auth() });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      degraded = false;
      render(buildViewModel((await resp.json()) as BlockerPayload), d);
    } catch (error) { degrade(`blockers request failed: ${String(error)}`, false); }
  });
  const connectSse = async (myEpoch: number): Promise<void> => {
    sseAbort?.abort();
    if (!tokenInput.value.trim()) return;
    const ctrl = new AbortController();
    sseAbort = ctrl;
    try {
      const headers = auth();
      if (lastEventId > 0) headers["Last-Event-ID"] = String(lastEventId);
      const resp = await rt.fetch(`${base()}/v1/queue/events`, { headers, signal: ctrl.signal });
      if (!resp.ok || !resp.body) throw new Error(`SSE HTTP ${resp.status}`);
      if (myEpoch !== epoch) return;
      backoffMs = 1000;
      if (!degraded) d.status.textContent = "Live";
      const reader = resp.body.getReader(), decoder = new TextDecoder();
      let buf = "";
      while (!ctrl.signal.aborted && myEpoch === epoch) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() ?? "";
        for (const frame of parts.map(parseSseFrame)) {
          if (!frame) continue;
          if (frame.id !== null) lastEventId = frame.id;
          if (frame.event === "blockers.invalidate") void load(false);
        }
      }
      if (!ctrl.signal.aborted && myEpoch === epoch) throw new Error("stream closed");
    } catch {
      if (ctrl.signal.aborted || myEpoch !== epoch) return;
      lastEventId = 0;
      if (!degraded) d.status.textContent = "Polling (event stream closed)";
      void load(false);
      const wait = backoffMs;
      backoffMs = Math.min(15000, backoffMs * 2);
      rt.setTimeout(() => { if (myEpoch === epoch) void connectSse(myEpoch); }, wait);
    }
  };
  const poll = (): void => { if (!rt.hidden()) void load(false); };
  return {
    start(): void { rt.setInterval(poll, POLL_MS); void load(false); void connectSse(epoch); },
    submit(): void { epoch += 1; sseAbort?.abort(); lastEventId = 0; backoffMs = 1000; void load(true); void connectSse(epoch); },
    onVisible: poll, poll,
  };
}

export function startBlockersPage(): void {
  const form = el("controls") as HTMLFormElement, tokenInput = el("api-token") as HTMLInputElement;
  const baseInput = el("api-base") as HTMLInputElement;
  const d: Dom = { status: el("status"), banner: el("banner"), summary: el("summary"),
    truncated: el("truncated"), entities: el("entities"), chains: el("chains"),
    sources: el("sources"), capacity: el("capacity") };
  tokenInput.value = storedToken();
  const rt: BlockerRuntime = { fetch, setTimeout,
    setInterval: (fn, ms) => window.setInterval(fn, ms), hidden: () => document.hidden };
  const ctrl = createBlockersController(d, tokenInput, baseInput, rt);
  form.addEventListener("submit", (event) => { event.preventDefault(); ctrl.submit(); });
  document.addEventListener("visibilitychange", ctrl.onVisible);
  ctrl.start();
}

if (typeof document !== "undefined" && document.getElementById("controls")) {
  startBlockersPage();
}
