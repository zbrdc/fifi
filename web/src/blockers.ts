// Pure view model for fifi.queue-blockers.v1. The browser renders only textContent.

export interface BlockerSource { available: boolean; captured_at: number | null; observation_age_sec: number | null; stale: boolean; uncertainty: string; provenance: string; }
export interface Attempt { attempt: number; state: string; local_job_id: string | null; reason_code: string; heartbeat_at: number | null; updated_at: number | null; }
export interface ChainNode { entity_key: string; blocker_class: string; target_key: string | null; edge_type: string | null; confidence: string; uncertainty: string; }
export interface Chain { head: string; nodes: ChainNode[]; cycle: boolean; cycle_verified: boolean; cycle_class: string | null; uncertainty: string; truncated: boolean; resolved: boolean; resolved_at: number | null; owner_action: string; next_wake_condition: string; }
export interface BlockerEntity {
  entity_key: string; durable_job_id: string | null; attempts: Attempt[]; coordinator_job_id: string | null;
  issue_id: number | null; lane: string | null; gate_stage: string | null; decision_id: string | null; url?: string | null;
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

export function safeHref(url: string): string {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? url : "#";
  } catch {
    return "#";
  }
}

export function formatAge(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "unknown";
  const age = Math.round(seconds);
  const [unit, step] = age < 60 ? ["s", 1] : age < 3600 ? ["m", 60] : age < 86400 ? ["h", 3600] : ["d", 86400];
  return `${Math.floor(age / step)}${unit} ago`;
}

export function degradedSources(sources: Record<string, BlockerSource>): string[] {
  return Object.keys(sources || {}).sort().filter((name) => !sources[name] || sources[name].stale
    || !sources[name].available || sources[name].uncertainty !== "none");
}

export function bannerText(payload: BlockerPayload): string {
  const parts = degradedSources(payload.sources).map((name) => {
    const entry = payload.sources[name];
    const age = typeof entry?.observation_age_sec === "number" ? ` (aged ${Math.round(entry.observation_age_sec)}s)` : "";
    return `${name}: ${entry?.uncertainty || "missing"}${age}`;
  });
  return parts.length ? `Degraded view — ${parts.join(", ")}` : "";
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
    href: safeHref(entity.url || ""), badge, badgeClass, meta };
}

export function formatChain(chain: Chain): string {
  const text = (chain.nodes || []).map((n) => n.entity_key).join(" -> ") || "empty";
  const suffix = chain.resolved ? " [resolved]" : chain.cycle ? ` [${chain.cycle_class || "suspected cycle"}]`
    : chain.truncated ? " [truncated]" : "";
  return `${text}${suffix}`;
}

export function buildViewModel(payload: BlockerPayload, cap = 50): ViewModel {
  const entities = (Array.isArray(payload.entities) ? payload.entities : []).slice(0, cap);
  const chains = (Array.isArray(payload.chains) ? payload.chains : []).slice(0, 50);
  const s = payload.summary;
  const count = s ? `${s.durable_jobs} durable jobs · ${s.direct_coordinator_jobs} direct jobs · ${s.attempts} attempts`
    : `${entities.length} entities`;
  const bad = degradedSources(payload.sources || {});
  return {
    summary: `${count} · ${bad.length} degraded source(s)`,
    banner: bannerText(payload),
    truncated: Boolean(payload.limits?.truncated) || (payload.entities?.length ?? 0) > cap
      || (payload.chains?.length ?? 0) > 50,
    entities: entities.map(describeEntity),
    chains: chains.map(formatChain),
    sources: bad.map((name) => {
      const entry = payload.sources[name];
      return `${name} (${entry?.provenance || "unknown"}): ${entry?.uncertainty || "missing"} · ${formatAge(entry?.observation_age_sec)}`;
    }),
    capacity: Object.entries(payload.capacity?.storage_by_device || {}).map(([device, view]) =>
      `${device}: ${String(view.pressure ?? "unknown")}`),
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
interface Dom {
  status: HTMLElement; banner: HTMLElement; summary: HTMLElement; truncated: HTMLElement;
  entities: HTMLElement; chains: HTMLElement; sources: HTMLElement; capacity: HTMLElement;
}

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

function render(view: ViewModel, d: Dom): void {
  d.summary.hidden = false;
  d.summary.textContent = view.summary;
  d.banner.hidden = view.banner === "";
  d.banner.textContent = view.banner;
  d.truncated.hidden = !view.truncated;
  d.entities.replaceChildren();
  for (const item of view.entities) {
    const card = node("article", "", "card");
    const head = node("div", "", "head");
    const link = node("a", item.title);
    link.href = item.href;
    head.append(link, node("span", item.badge, `badge ${item.badgeClass}`));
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

export function startBlockersPage(): void {
  const form = el("controls") as HTMLFormElement, tokenInput = el("api-token") as HTMLInputElement;
  const baseInput = el("api-base") as HTMLInputElement;
  const d: Dom = { status: el("status"), banner: el("banner"), summary: el("summary"),
    truncated: el("truncated"), entities: el("entities"), chains: el("chains"),
    sources: el("sources"), capacity: el("capacity") };
  tokenInput.value = storedToken();
  const guard = createLoadGuard();
  let epoch = 0, lastEventId = 0, backoffMs = 1000;
  let sseAbort: AbortController | null = null;
  const auth = (): Record<string, string> => ({ Authorization: `Bearer ${tokenInput.value.trim()}` });
  const base = (): string => baseInput.value.trim().replace(/\/+$/, "");
  const degrade = (message: string, focusToken: boolean): void => {
    d.status.textContent = message;
    d.banner.hidden = false;
    d.banner.textContent = `Degraded view — ${message}`;
    if (focusToken) tokenInput.focus();
  };

  const load = (focusToken: boolean): Promise<void> => guard(async () => {
    const token = tokenInput.value.trim();
    if (!token) { degrade("Unavailable: no bearer token", focusToken); return; }
    saveToken(token);
    try {
      const resp = await fetch(`${base()}/v1/queue/blockers`, { headers: auth() });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      render(buildViewModel((await resp.json()) as BlockerPayload), d);
    } catch (error) {
      degrade(`blockers request failed: ${String(error)}`, false);
    }
  });

  const connectSse = async (myEpoch: number): Promise<void> => {
    sseAbort?.abort();
    const ctrl = new AbortController();
    sseAbort = ctrl;
    try {
      const headers = auth();
      if (lastEventId > 0) headers["Last-Event-ID"] = String(lastEventId);
      const resp = await fetch(`${base()}/v1/queue/events`, { headers, signal: ctrl.signal });
      if (!resp.ok || !resp.body) throw new Error(`SSE HTTP ${resp.status}`);
      if (myEpoch !== epoch) return;
      backoffMs = 1000;
      d.status.textContent = "Live";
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
      d.status.textContent = "Polling (event stream closed)";
      void load(false);
      const wait = backoffMs;
      backoffMs = Math.min(15000, backoffMs * 2);
      setTimeout(() => { if (myEpoch === epoch) void connectSse(myEpoch); }, wait);
    }
  };

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    epoch += 1;
    sseAbort?.abort();
    lastEventId = 0;
    backoffMs = 1000;
    void load(true);
    void connectSse(epoch);
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) void load(false); });
  window.setInterval(() => { if (!document.hidden) void load(false); }, POLL_MS);
  void load(false);
  void connectSse(epoch);
}

if (typeof document !== "undefined" && document.getElementById("controls")) {
  startBlockersPage();
}
