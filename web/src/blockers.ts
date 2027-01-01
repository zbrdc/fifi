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
