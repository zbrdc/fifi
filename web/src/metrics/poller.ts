/**
 * Scheduling for the `/metrics` poll: one request at a time, a pause
 * while the tab is hidden, and bounded backoff after a failure.
 * Terminal outcomes (the key was refused, the route does not exist)
 * stop the timer until the caller starts the poller again.
 *
 * Pure and DOM-free: timers, the clock, and the fetch are injected.
 */

export type FailureKind = "unauthorized" | "unsupported" | "network" | "timeout" | "http" | "oversized";

export interface ScrapeText {
  text: string;
}

export interface PollerDeps {
  fetchText: (signal: AbortSignal) => Promise<ScrapeText>;
  now: () => number;
  setTimer: (fn: () => void, ms: number) => number;
  clearTimer: (id: number) => void;
  isHidden: () => boolean;
  onScrape: (text: string, fetchedAt: number, fetchMs: number) => void;
  onFailure: (kind: FailureKind, message: string) => void;
  timeout?: (ms: number) => AbortSignal;
}

export interface PollerOptions {
  intervalMs: number;
  /** A scrape larger than this is refused before parsing. */
  maxChars: number;
  /** Request timeout in milliseconds. */
  requestTimeoutMs?: number;
}

const MAX_BACKOFF_MS = 60_000;

export class MetricsPoller {
  private readonly deps: PollerDeps;
  private intervalMs: number;
  private readonly maxChars: number;
  private readonly requestTimeoutMs: number;
  private timer: number | null = null;
  private running = false;
  private inFlight = false;
  private consecutiveFailures = 0;

  constructor(deps: PollerDeps, options: PollerOptions) {
    this.deps = deps;
    this.intervalMs = Math.max(1000, options.intervalMs);
    this.maxChars = options.maxChars;
    this.requestTimeoutMs = options.requestTimeoutMs ?? 4000;
  }

  getIntervalMs(): number {
    return this.intervalMs;
  }

  setIntervalMs(ms: number): void {
    this.intervalMs = Math.max(1000, ms);
    if (this.running) this.schedule(this.intervalMs);
  }

  /** Begin polling; the first scrape runs immediately. */
  start(): void {
    if (this.running) return;
    this.running = true;
    this.consecutiveFailures = 0;
    void this.pollNow();
  }

  stop(): void {
    this.running = false;
    this.clear();
  }

  /** Scrape once now, whether or not the poller is running. */
  async pollNow(): Promise<void> {
    if (this.inFlight) return;
    this.clear();
    this.inFlight = true;
    const started = this.deps.now();
    try {
      const timeout = this.deps.timeout ?? AbortSignal.timeout;
      const scrape = await this.deps.fetchText(timeout(this.requestTimeoutMs));
      if (scrape.text.length > this.maxChars) {
        this.fail("oversized", "scrape larger than " + this.maxChars + " characters");
        return;
      }
      this.consecutiveFailures = 0;
      this.deps.onScrape(scrape.text, this.deps.now(), this.deps.now() - started);
    } catch (err) {
      this.fail(classify(err), err instanceof Error ? err.message : String(err));
    } finally {
      this.inFlight = false;
      if (this.running) this.schedule(this.nextDelayMs());
    }
  }

  private fail(kind: FailureKind, message: string): void {
    this.consecutiveFailures++;
    if (kind === "unauthorized" || kind === "unsupported") this.running = false;
    this.deps.onFailure(kind, message);
  }

  private nextDelayMs(): number {
    if (this.consecutiveFailures === 0) return this.intervalMs;
    return Math.min(this.intervalMs * 2 ** this.consecutiveFailures, MAX_BACKOFF_MS);
  }

  private schedule(ms: number): void {
    this.clear();
    this.timer = this.deps.setTimer(() => {
      this.timer = null;
      if (this.deps.isHidden()) {
        // Stay idle while the tab is hidden; the visibility handler
        // asks for a scrape when it comes back.
        if (this.running) this.schedule(this.intervalMs);
        return;
      }
      void this.pollNow();
    }, ms);
  }

  private clear(): void {
    if (this.timer !== null) {
      this.deps.clearTimer(this.timer);
      this.timer = null;
    }
  }
}

/** Maps a fetch failure to a poller outcome. The error class is the
 *  API client's, so it is matched by name, status, and code rather than
 *  by importing it here. */
function classify(err: unknown): FailureKind {
  // AbortSignal.timeout rejects with a TimeoutError, not an AbortError.
  if (err instanceof Error && (err.name === "AbortError" || err.name === "TimeoutError")) return "timeout";
  const { code, status } = err as { code?: unknown; status?: unknown };
  if (code === "metrics_too_large") return "oversized";
  if (status === 401 || status === 403 || code === "unauthorized") return "unauthorized";
  // A missing route is decided by the status: a plain 404 from a proxy or
  // a static file server carries no contract code in its body.
  if (status === 404 || status === 405 || code === "not_found") return "unsupported";
  if (code === "network") return "network";
  return "http";
}
