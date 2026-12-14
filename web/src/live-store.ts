/**
 * Shared server-health and telemetry poll store.
 *
 * DOM-free so Node tests exercise every state transition directly.
 * Every sweep replaces the snapshot as one unit so an unreachable server
 * never keeps stale "ready" or GPU figures beside a current timestamp.
 */

import {
  ApiError,
  getHealth,
  getReady,
  getSystem,
  getTelemetry,
  listModels,
  type Model,
  type SystemInfo,
  type TelemetryInfo,
} from "./api.js";
import { formatBytes, formatTokens } from "./format.js";
import { prefixHitRate } from "./panel.js";

export interface LiveSnapshot {
  healthOk: boolean;
  readyOk: boolean;
  notReadyCode: string | null;
  unauthorized: boolean;
  models: Model[] | null;
  modelsError: string | null;
  system: SystemInfo | null;
  systemError: string | null;
  telemetry: TelemetryInfo | null;
  telemetryError: string | null;
  checkedAt: number;
}

export const EMPTY_SNAPSHOT: LiveSnapshot = {
  healthOk: false,
  readyOk: false,
  notReadyCode: null,
  unauthorized: false,
  models: null,
  modelsError: null,
  system: null,
  systemError: null,
  telemetry: null,
  telemetryError: null,
  checkedAt: 0,
};

export interface LiveDeps {
  getHealth?: (signal: AbortSignal) => Promise<unknown>;
  getReady?: (signal: AbortSignal) => Promise<unknown>;
  listModels?: (signal: AbortSignal) => Promise<{ data: Model[] }>;
  getSystem?: (signal: AbortSignal) => Promise<SystemInfo>;
  getTelemetry?: (signal: AbortSignal) => Promise<TelemetryInfo>;
  now?: () => number;
  timeout?: (ms: number) => AbortSignal;
}

export type LiveListener = (snapshot: LiveSnapshot) => void;

function errorCodeOf(err: unknown): string {
  return err instanceof ApiError ? err.code : "network";
}

export class LiveStore {
  private state: LiveSnapshot = { ...EMPTY_SNAPSHOT };
  private readonly listeners = new Set<LiveListener>();
  private inFlight = false;
  private queued = false;
  /** How many times the page's credentials have changed: a probe that was under way then
   *  found a state that is over. */
  private epoch = 0;
  /** Whether the snapshot last published still speaks for what the page asks the server with.
   *  False from `invalidate` until the probe made in its place has been published. */
  private stale = false;
  private readonly deps: Required<LiveDeps>;

  constructor(deps: LiveDeps = {}) {
    this.deps = {
      getHealth: deps.getHealth ?? ((s) => getHealth(s)),
      getReady: deps.getReady ?? ((s) => getReady(s)),
      listModels: deps.listModels ?? ((s) => listModels(s)),
      getSystem: deps.getSystem ?? ((s) => getSystem(s)),
      getTelemetry: deps.getTelemetry ?? ((s) => getTelemetry(s)),
      now: deps.now ?? Date.now,
      timeout: deps.timeout ?? AbortSignal.timeout,
    };
  }

  snapshot(): LiveSnapshot {
    return this.state;
  }

  subscribe(listener: LiveListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** Run one full probe. Concurrent callers coalesce; if `force` is true
   * while a probe is already running, one follow-up sweep runs right after
   * (e.g., right after saving an API key). A probe that was under way when
   * `invalidate` was called is not published: it is of a state that is over. */
  async refresh(force = false): Promise<LiveSnapshot> {
    if (this.inFlight) {
      if (force) this.queued = true;
      return this.state;
    }
    const epoch = this.epoch;
    this.inFlight = true;
    try {
      const probed = await this.probe();
      if (epoch === this.epoch) {
        this.state = probed;
        this.stale = false;
        for (const listener of this.listeners) listener(this.state);
      }
      return this.state;
    } finally {
      this.inFlight = false;
      if (this.queued) {
        this.queued = false;
        void this.refresh(false);
      }
    }
  }

  /** The page's credentials — the API key or the session — have changed. What a probe that is
   *  under way found is of a state that is over: it is not published, and one new probe is
   *  made in its place. What was published before is of that state too: it stays what the page
   *  was last told, and is no longer current. */
  invalidate(): void {
    this.epoch += 1;
    this.stale = true;
    if (this.inFlight) this.queued = true;
  }

  /** Whether the snapshot last published is of what the page asks the server with now. A
   *  snapshot of a state that is over says nothing of the session: it is not taken for it. */
  isCurrent(): boolean {
    return !this.stale;
  }

  private async probe(): Promise<LiveSnapshot> {
    const t = () => this.deps.timeout(4000);
    let healthOk = false;
    try {
      await this.deps.getHealth(t());
      healthOk = true;
    } catch {
      healthOk = false;
    }
    if (!healthOk) {
      return { ...EMPTY_SNAPSHOT, checkedAt: this.deps.now() };
    }

    let readyOk = false;
    let notReadyCode: string | null = null;
    try {
      await this.deps.getReady(t());
      readyOk = true;
    } catch (err) {
      notReadyCode = err instanceof ApiError && err.code === "not_ready" ? "not_ready" : null;
    }

    const [modelsRes, systemRes, telemetryRes] = await Promise.all([
      this.deps.listModels(t()).then(
        (res) => ({ value: res.data, error: null as string | null }),
        (err: unknown) => ({ value: null as Model[] | null, error: errorCodeOf(err) })
      ),
      this.deps.getSystem(t()).then(
        (res) => ({ value: res, error: null as string | null }),
        (err: unknown) => ({ value: null as SystemInfo | null, error: errorCodeOf(err) })
      ),
      this.deps.getTelemetry(t()).then(
        (res) => ({ value: res, error: null as string | null }),
        (err: unknown) => ({ value: null as TelemetryInfo | null, error: errorCodeOf(err) })
      ),
    ]);

    const unauthorized =
      modelsRes.error === "unauthorized" ||
      systemRes.error === "unauthorized" ||
      telemetryRes.error === "unauthorized";

    return {
      healthOk: true,
      readyOk,
      notReadyCode,
      unauthorized,
      models: modelsRes.value,
      modelsError: modelsRes.error,
      system: systemRes.value,
      systemError: systemRes.error,
      telemetry: telemetryRes.value,
      telemetryError: telemetryRes.error,
      checkedAt: this.deps.now(),
    };
  }
}

export interface StripFact {
  label: string;
  title: string;
}

/** Label for one model option in the toolbar picker: carries the serving
 * engine's reported context limit when known. */
export function formatModelOption(modelId: string, system: SystemInfo | null): string {
  const engine = system?.engines.find((e) => e.model === modelId && e.context_limit > 0);
  if (engine === undefined) return modelId;
  return `${modelId} · ${formatTokens(engine.context_limit)} ctx`;
}

/** Strictly honest telemetry items for the persistent toolbar strip:
 * - GPU VRAM is explicitly labeled as GPU-wide (all processes), never as fifi's own allocation.
 * - Prefix cache hit % appears ONLY when the active model's engine reports at least one lookup.
 * - Speed distinguishes live in-flight throughput from the last finished reply's throughput. */
export function telemetryStripFacts(
  snapshot: LiveSnapshot,
  activeModelId: string,
  speed?: { kind: "live" | "last"; tokPerSec: number } | null
): StripFact[] {
  if (!snapshot.healthOk || snapshot.unauthorized) return [];
  const items: StripFact[] = [];

  if (speed !== undefined && speed !== null && Number.isFinite(speed.tokPerSec) && speed.tokPerSec > 0) {
    items.push({
      label: `${speed.kind === "live" ? "Live" : "Last"} ${speed.tokPerSec.toFixed(1)} tok/s`,
      title:
        speed.kind === "live"
          ? "Measured decode throughput across in-flight requests"
          : "Decode throughput of the last completed reply",
    });
  }

  const gpus = (snapshot.telemetry?.gpus ?? []).filter(
    (g) => g.mem_used_bytes !== null && g.mem_total_bytes !== null && g.mem_total_bytes > 0
  );
  if (gpus.length > 0) {
    const used = gpus.reduce((s, g) => s + (g.mem_used_bytes ?? 0), 0);
    const total = gpus.reduce((s, g) => s + (g.mem_total_bytes ?? 0), 0);
    items.push({
      label: `GPU VRAM ${formatBytes(used)} / ${formatBytes(total)}`,
      title: "GPU-wide VRAM usage reported by nvidia-smi across all processes",
    });
  }

  const activeModel = snapshot.models?.find((m) => m.id === activeModelId) ?? snapshot.models?.[0];
  let hits = 0;
  let misses = 0;
  for (const engine of activeModel?.engines ?? []) {
    if (engine.cache !== undefined) {
      hits += engine.cache.prefix_hits;
      misses += engine.cache.prefix_misses;
    }
  }
  const hitRate = prefixHitRate({ prefix_hits: hits, prefix_misses: misses });
  if (hitRate !== null) {
    items.push({
      label: `Prefix ${Math.round(hitRate * 100)}%`,
      title: `Prefix cache lookups for ${activeModel?.id ?? "model"}: ${hits} hits, ${misses} misses`,
    });
  }

  return items;
}
