/**
 * The shell's request board: every request the server has shown this
 * page, in flight or finished, kept for a bounded time so a request can
 * be inspected, followed from in flight to its finished row, and
 * compared with another one.
 *
 * DOM-free. The rules that matter:
 * - a sweep replaces the live rows as one unit; a failed sweep shows no
 *   live row at all, because a dead engine must never leave a last-good
 *   row beside a current timestamp;
 * - a finished row the server no longer sends stays in the board as
 *   history until it ages out or the capacity is reached; nothing is
 *   invented for it;
 * - retention is the same as the metrics store's: one hour plus a small
 *   margin, and a fixed capacity. A request that has aged out is simply
 *   no longer retained.
 */

import type { ActiveRequest, RecentRequest, RecentRequestBody } from "../api.js";

/** One hour plus a small margin, as the metrics store keeps. */
export const BOARD_TTL_MS = 3_660_000;
/** The most requests the board retains. */
export const BOARD_CAPACITY = 256;

export type BoardState = "active" | "finished" | "lost";

export interface BoardEntry {
  key: string;
  state: BoardState;
  /** The in-flight row, while the request is in flight. */
  active: ActiveRequest | null;
  /** The finished row, once the server has written the log line. */
  recent: RecentRequest | null;
  /** When this page first saw the request. */
  firstSeenMs: number;
  /** When this page last saw a row for it. */
  lastSeenMs: number;
  /** When the finished row was first seen; null while in flight or lost. */
  finishedAtMs: number | null;
}

export interface BoardSnapshot {
  /** Every retained request, newest start first. */
  entries: readonly BoardEntry[];
  /** Keys of the in-flight rows the last successful sweep carried, in the server's order. */
  activeKeys: readonly string[];
  /** Keys of the finished rows the last successful sweep carried, newest first. */
  recentKeys: readonly string[];
  checkedAt: number;
  /** Why the last sweep failed; null after a successful one. */
  error: string | null;
  /** Retained requests dropped by age or capacity since the board was created. */
  dropped: number;
}

export type BoardListener = (snapshot: BoardSnapshot) => void;

/** Parses a sweep. Null for anything that is not a body with a `requests` array. */
export function parseBoardText(text: string): RecentRequestBody | null {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof value !== "object" || value === null) return null;
  const requests = (value as { requests?: unknown }).requests;
  if (!Array.isArray(requests)) return null;
  const active = (value as { active?: unknown }).active;
  return {
    requests: requests as RecentRequest[],
    active: Array.isArray(active) ? (active as ActiveRequest[]) : undefined,
  };
}

function idOf(row: RecentRequest | ActiveRequest): string | null {
  const id = (row as { request_id?: unknown }).request_id;
  return typeof id === "string" && id !== "" ? id : null;
}

function startedOf(row: RecentRequest | ActiveRequest): number | null {
  const started = row.started_at_ms;
  return typeof started === "number" && Number.isFinite(started) ? started : null;
}

/** What says that an in-flight row and a finished row are the same request when neither
 * carries an id: when it started, and what it was for. Token counts are not part of it:
 * they keep growing while the request is in flight. */
function identityOf(row: RecentRequest | ActiveRequest): string {
  return [startedOf(row) ?? "?", row.model, row.engine ?? "", row.session ?? ""].join("|");
}

/** A key for a finished row this page cannot tie to anything else: its identity, its counts,
 * and its position among identical rows in the same sweep. */
function signatureOf(row: RecentRequest): string {
  return [identityOf(row), row.prompt_tokens, row.completion_tokens, row.status ?? ""].join("|");
}

function startOf(entry: BoardEntry): number {
  const row = entry.recent ?? entry.active;
  return (row === null ? null : startedOf(row)) ?? entry.firstSeenMs;
}

export class RequestBoard {
  private readonly entries = new Map<string, BoardEntry>();
  private activeKeys: string[] = [];
  private recentKeys: string[] = [];
  private checkedAt = 0;
  private error: string | null = null;
  private dropped = 0;
  private readonly ttlMs: number;
  private readonly capacity: number;
  private readonly listeners = new Set<BoardListener>();

  constructor(options: { ttlMs?: number; capacity?: number } = {}) {
    this.ttlMs = options.ttlMs ?? BOARD_TTL_MS;
    this.capacity = Math.max(1, options.capacity ?? BOARD_CAPACITY);
  }

  /** Replaces the live rows with one sweep taken at `at`. */
  ingest(body: RecentRequestBody, at: number): void {
    const seen = new Set<string>();
    const activeKeys: string[] = [];
    const recentKeys: string[] = [];
    const occurrences = new Map<string, number>();
    const nextOccurrence = (signature: string): number => {
      const count = occurrences.get(signature) ?? 0;
      occurrences.set(signature, count + 1);
      return count;
    };

    // In-flight rows first, so a finished row that follows can be matched to one.
    for (const row of body.active ?? []) {
      const id = idOf(row);
      // The server never publishes an in-flight row without an id; such a row could not be
      // followed, so it is not shown.
      if (id === null) continue;
      const before = this.entries.get(id);
      this.entries.set(id, {
        key: id,
        state: "active",
        active: row,
        recent: before?.recent ?? null,
        firstSeenMs: before?.firstSeenMs ?? at,
        lastSeenMs: at,
        finishedAtMs: before?.finishedAtMs ?? null,
      });
      seen.add(id);
      activeKeys.push(id);
    }

    for (const row of body.requests) {
      let key = idOf(row);
      if (key === null) {
        // Older builds send no id on the ring. A finished row is matched to the in-flight
        // row it must have come from (same start, model, engine and session) when this page
        // saw one and no finished row has claimed it yet; otherwise it gets a key of its own.
        const identity = identityOf(row);
        const match = [...this.entries.values()].find(
          (entry) =>
            !seen.has(entry.key) &&
            entry.active !== null &&
            identityOf(entry.active) === identity
        );
        const signature = signatureOf(row);
        key = match !== undefined ? match.key : `r:${signature}#${nextOccurrence(signature)}`;
      }
      const before = this.entries.get(key);
      this.entries.set(key, {
        key,
        state: "finished",
        active: null,
        recent: row,
        firstSeenMs: before?.firstSeenMs ?? at,
        lastSeenMs: at,
        finishedAtMs: before?.finishedAtMs ?? at,
      });
      seen.add(key);
      recentKeys.push(key);
    }

    // A request that was in flight and is in neither list has left the server's view: it
    // finished between sweeps and its row is already gone, or it was cancelled before a row
    // was written. Nothing is known about how it ended.
    for (const entry of [...this.entries.values()]) {
      if (seen.has(entry.key) || entry.state !== "active") continue;
      this.entries.set(entry.key, { ...entry, state: "lost", active: null });
    }

    this.prune(at);
    this.activeKeys = activeKeys;
    this.recentKeys = recentKeys;
    this.checkedAt = at;
    this.error = null;
    this.emit();
  }

  /** A sweep that failed: no live row is shown, and the retained history stays as history.
   *  A request that was in flight is no longer shown as in flight: the last answer did not
   *  show it, so this page no longer knows that it is running. */
  fail(at: number, error: string): void {
    for (const entry of [...this.entries.values()]) {
      if (entry.state === "active") this.entries.set(entry.key, { ...entry, state: "lost", active: null });
    }
    this.activeKeys = [];
    this.recentKeys = [];
    this.checkedAt = at;
    this.error = error;
    this.emit();
  }

  get(key: string): BoardEntry | null {
    return this.entries.get(key) ?? null;
  }

  /** The key of the retained entry that is the same finished request as `row`, or null.
   *  A row with a server id resolves by it. A row without one (an older build) resolves by
   *  its whole recorded content, compared as the server sent it, which does not change once
   *  the line is written; when several retained rows are identical the one first seen is
   *  returned. */
  resolve(row: RecentRequest): string | null {
    const id = idOf(row);
    if (id !== null) return this.entries.has(id) ? id : null;
    const content = JSON.stringify(row);
    for (const entry of this.entries.values()) {
      if (entry.recent !== null && idOf(entry.recent) === null && JSON.stringify(entry.recent) === content) {
        return entry.key;
      }
    }
    return null;
  }

  snapshot(): BoardSnapshot {
    const entries = [...this.entries.values()].sort(
      (a, b) => startOf(b) - startOf(a) || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0)
    );
    return {
      entries,
      activeKeys: [...this.activeKeys],
      recentKeys: [...this.recentKeys],
      checkedAt: this.checkedAt,
      error: this.error,
      dropped: this.dropped,
    };
  }

  subscribe(listener: BoardListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private prune(at: number): void {
    const cutoff = at - this.ttlMs;
    for (const entry of [...this.entries.values()]) {
      if (entry.lastSeenMs < cutoff) {
        this.entries.delete(entry.key);
        this.dropped++;
      }
    }
    if (this.entries.size <= this.capacity) return;
    const byAge = [...this.entries.values()].sort((a, b) => a.lastSeenMs - b.lastSeenMs);
    for (const entry of byAge.slice(0, this.entries.size - this.capacity)) {
      this.entries.delete(entry.key);
      this.dropped++;
    }
  }

  private emit(): void {
    const snapshot = this.snapshot();
    for (const listener of [...this.listeners]) listener(snapshot);
  }
}
