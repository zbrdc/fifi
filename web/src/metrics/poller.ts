/**
 * Scheduling for the `/metrics` poll: one request at a time, a pause
 * while the tab is hidden, and bounded backoff after a failure.
 * Terminal outcomes (the key was refused, the route does not exist)
 * stop the timer until the caller starts the poller again.
 *
 * Every interruption (stop, or `invalidate` when the tab is hidden)
 * abandons the request that is in flight: its answer described a
 * moment before the interruption and must not be ingested as an
 * observation after it.
 *
 * Pure and DOM-free: timers, the clock, and the fetch are injected.
 */

export type FailureKind = "unauthorized" | "unsupported" | "network" | "timeout" | "http" | "oversized";

export interface ScrapeText {
  text: string;
}

/** Why a request was started. */
export type PollReason = "start" | "schedule" | "return" | "manual";

/** How a request ended: ingested, failed, or dropped because an interruption abandoned it. */
export type PollOutcome = "ingested" | "failed" | "dropped";

/** What a timer the poller sets is for. */
export type TimerPurpose = "deadline" | "schedule";

export interface RequestInfo {
  /** Counts requests from zero, in the order they were started. */
  index: number;
  reason: PollReason;
}

export interface SettledInfo extends RequestInfo {
  outcome: PollOutcome;
}

export interface PollerDeps {
  fetchText: (signal: AbortSignal) => Promise<ScrapeText>;
  now: () => number;
  setTimer: (fn: () => void, ms: number, purpose: TimerPurpose) => number;
  clearTimer: (id: number, purpose: TimerPurpose) => void;
  isHidden: () => boolean;
  onScrape: (text: string, fetchedAt: number, fetchMs: number) => void;
  onFailure: (kind: FailureKind, message: string) => void;
  /** Called when a request starts, once its deadline has been set. An error it throws is reported as a failed request through `onFailure`. */
  onStart?: (info: RequestInfo) => void;
  /**
   * Called once a request's processing has finished, whatever its outcome: ingested, failed, or dropped because an interruption abandoned it. A call that started no request does not report.
   * An error it throws rejects the promise returned by `pollNow`; the poller is still left idle and, when it is running, scheduled.
   */
  onSettled?: (info: SettledInfo) => void;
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
  private inFlightAbort: AbortController | null = null;
  /** Bumped by every interruption, so a late answer can tell that it
   *  belongs to a request that has been abandoned. */
  private generation = 0;
  private consecutiveFailures = 0;
  private requestCount = 0;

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

  /** Begin polling; the first scrape runs immediately, unless the tab
   *  is hidden, in which case nothing is scraped until it comes back. */
  start(): void {
    if (this.running) return;
    this.running = true;
    this.consecutiveFailures = 0;
    if (this.deps.isHidden()) {
      this.schedule(this.intervalMs);
      return;
    }
    void this.pollNow("start");
  }

  stop(): void {
    this.running = false;
    this.invalidate();
  }

  /**
   * Abandons the request in flight and clears the schedule without
   * stopping the poller: the caller decides when it resumes. A
   * response that arrives after this is dropped.
   */
  invalidate(): void {
    this.generation++;
    this.inFlightAbort?.abort();
    this.inFlightAbort = null;
    this.inFlight = false;
    this.clear();
  }

  /** Scrape once now, whether or not the poller is running. `reason` says why. */
  async pollNow(reason: PollReason = "manual"): Promise<void> {
    if (this.inFlight) return;
    this.clear();
    const index = this.requestCount++;
    this.inFlight = true;
    const generation = this.generation;
    const started = this.deps.now();
    const controller = new AbortController();
    this.inFlightAbort = controller;
    let timedOut = false;
    let outcome: PollOutcome = "dropped";
    let reporting = false;
    const timeoutId = this.deps.setTimer(() => {
      timedOut = true;
      controller.abort();
    }, this.requestTimeoutMs, "deadline");
    try {
      this.deps.onStart?.({ index, reason });
      const scrape = await this.deps.fetchText(controller.signal);
      if (generation !== this.generation) return;
      if (timedOut) {
        // The answer ignored its deadline; it is still a timeout.
        outcome = "failed";
        reporting = true;
        this.fail("timeout", "request timed out");
        return;
      }
      if (scrape.text.length > this.maxChars) {
        outcome = "failed";
        reporting = true;
        this.fail("oversized", "scrape larger than " + this.maxChars + " characters");
        return;
      }
      this.consecutiveFailures = 0;
      this.deps.onScrape(scrape.text, this.deps.now(), this.deps.now() - started);
      outcome = "ingested";
    } catch (err) {
      // The failure callback itself threw: the failure has been reported once, and
      // reporting it again would count it twice.
      if (reporting) throw err;
      if (generation !== this.generation) return;
      // The outcome is settled before the callback runs, so that a callback
      // which throws is not reported as an abandoned request.
      outcome = "failed";
      this.fail(timedOut ? "timeout" : classify(err), timedOut ? "request timed out" : err instanceof Error ? err.message : String(err));
    } finally {
      this.deps.clearTimer(timeoutId, "deadline");
      try {
        this.deps.onSettled?.({ index, reason, outcome });
      } finally {
        // The poller's own bookkeeping is done whatever the observer did: it
        // must not be left busy, or without its next poll, by a throw.
        if (generation === this.generation) {
          this.inFlight = false;
          this.inFlightAbort = null;
          if (this.running) this.schedule(this.nextDelayMs());
        }
      }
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
      void this.pollNow("schedule");
    }, ms, "schedule");
  }

  private clear(): void {
    if (this.timer !== null) {
      this.deps.clearTimer(this.timer, "schedule");
      this.timer = null;
    }
  }
}

/** Maps a fetch failure to a poller outcome. The error class is the
 *  API client's, so it is matched by name, status, and code rather than
 *  by importing it here. */
function classify(err: unknown): FailureKind {
  // An abort that reaches here is the request timeout; an abandoned
  // request is dropped before it is classified.
  if (err instanceof Error && (err.name === "AbortError" || err.name === "TimeoutError")) return "timeout";
  // Anything that is not an object carries neither a code nor a status.
  const { code, status } = (typeof err === "object" && err !== null ? err : {}) as { code?: unknown; status?: unknown };
  if (code === "metrics_too_large") return "oversized";
  if (status === 401 || status === 403 || code === "unauthorized") return "unauthorized";
  // A missing route is decided by the status: a plain 404 from a proxy or
  // a static file server carries no contract code in its body.
  if (status === 404 || status === 405 || code === "not_found") return "unsupported";
  if (code === "network") return "network";
  return "http";
}
