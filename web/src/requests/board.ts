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
 *   no longer retained;
 * - the server numbers its requests from one when it starts, so an id
 *   can name a different request after a restart. A row whose id is
 *   already retained with another start time starts a new generation:
 *   nothing from the previous run is kept. So does a finished row
 *   under a retained id that differs in any recorded field from the
 *   one retained, because a finished row is written once and does not
 *   change while the server runs;
 * - an id and a start time do not say that two rows are the same
 *   request: the server's clock can move back across a restart. What
 *   the board can say is that a row is the same recorded row as one it
 *   holds, compared field by field, and that is all `resolve` says.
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
  /** What says that a finished row without an id is this request: the identity of the in-flight
   *  row this page saw. Kept after that row is gone, so the match survives the sweeps in between. */
  activeIdentity: string | null;
  /** The server's start time for the request, kept from the first row seen for it. It is not
   *  lost when the live row is: a request that left the server's view and comes back under the
   *  same id with another start time is another request. */
  startMs: number | null;
  /** When this page first saw the request. */
  firstSeenMs: number;
  /** When this page last saw a row for it. */
  lastSeenMs: number;
  /** When the finished row was first seen; null while in flight or lost. */
  finishedAtMs: number | null;
  /** The key of a retained finished row that this in-flight row may be the in-flight row of,
   *  or null. The server writes the finished line and takes the in-flight row out in two steps
   *  under two locks; a writer delayed between them leaves that request's own row listed after
   *  its finished line left the ring. Nothing in the rows tells that from a request of another
   *  run whose id, start time and recorded fields all coincide, and no number of sweeps makes
   *  it certain: the row is kept apart from the finished row, and neither is taken for the
   *  other. */
  mayBeKey: string | null;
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
  /** How many times the board has been emptied because the server's ids started again. A
   *  selection made before the change no longer names anything in the board. */
  generation: number;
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
 * they keep growing while the request is in flight.
 *
 * The fields are encoded as a JSON array, so that no two different requests can read as the
 * same one: a model that contains a separator must not read as another model followed by
 * another engine. */
function identityOf(row: RecentRequest | ActiveRequest): string {
  return JSON.stringify([startedOf(row) ?? null, row.model, row.engine ?? null, row.session ?? null]);
}

/** A key for a finished row this page cannot tie to anything else: its identity, its counts,
 * and its position among identical rows in the same sweep. */
function signatureOf(row: RecentRequest): string {
  return JSON.stringify([identityOf(row), row.prompt_tokens, row.completion_tokens, row.status ?? null]);
}

/** A row as a string, with its fields in a fixed order, so that two rows are compared field by
 *  field and not by the order the server happened to send the fields in. */
function canonical(value: unknown): string {
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  if (typeof value === "object" && value !== null) {
    const record = value as Record<string, unknown>;
    return "{" + Object.keys(record).sort().map((key) => JSON.stringify(key) + ":" + canonical(record[key])).join(",") + "}";
  }
  return JSON.stringify(value) ?? "null";
}

/** The same recorded row, compared as the server sent it. */
function sameRow(a: RecentRequest | ActiveRequest, b: RecentRequest | ActiveRequest): boolean {
  return canonical(a) === canonical(b);
}

/** Whether an in-flight row can be the in-flight row of a finished row: every field the two rows
 *  both carry is equal. The server's in-flight row and its finished row come from one request
 *  record, so the row that is still listed when the line is written carries the finished row's
 *  model, engine, session, token counts and start time. */
function lingers(row: ActiveRequest, recent: RecentRequest): boolean {
  return (
    row.model === recent.model &&
    (row.engine ?? null) === (recent.engine ?? null) &&
    (row.session ?? null) === (recent.session ?? null) &&
    row.prompt_tokens === recent.prompt_tokens &&
    row.completion_tokens === recent.completion_tokens &&
    row.started_at_ms === (recent.started_at_ms ?? null)
  );
}

function startOf(entry: BoardEntry): number {
  return entry.startMs ?? entry.firstSeenMs;
}

export class RequestBoard {
  private readonly entries = new Map<string, BoardEntry>();
  private activeKeys: string[] = [];
  /** Ids under which a sweep carried an in-flight row that could be the in-flight row of the
   *  finished request retained under that id, with the key that row is kept under, apart from
   *  the finished row. */
  private ambiguous = new Map<string, string>();
  private recentKeys: string[] = [];
  private checkedAt = 0;
  private error: string | null = null;
  private dropped = 0;
  private generation = 0;
  private synthetic = 0;
  private readonly ttlMs: number;
  private readonly capacity: number;
  private readonly listeners = new Set<BoardListener>();

  constructor(options: { ttlMs?: number; capacity?: number } = {}) {
    this.ttlMs = options.ttlMs ?? BOARD_TTL_MS;
    this.capacity = Math.max(1, options.capacity ?? BOARD_CAPACITY);
  }

  /** Replaces the live rows with one sweep taken at `at`. */
  ingest(body: RecentRequestBody, at: number): void {
    // The server numbers its requests from one when it starts. A row whose id is already
    // retained with another start time is a different request: the server was restarted, and
    // nothing retained from its previous run may be merged with, or shown beside, the new one.
    const judged = this.judge(body);
    if (judged.restart) this.reset();
    const ambiguous = judged.restart ? new Set<string>() : judged.ambiguous;
    const seen = new Set<string>();
    const seenActive = new Set<string>();
    const keptApart = new Set<string>();
    const activeKeys: string[] = [];
    const recentKeys: string[] = [];

    // In-flight rows first, so a finished row that follows can be matched to one.
    for (const row of body.active ?? []) {
      const id = idOf(row);
      // The server never publishes an in-flight row without an id; such a row could not be
      // followed, so it is not shown.
      if (id === null) continue;
      if (ambiguous.has(id)) {
        // The row could be the in-flight row of the finished request retained under the id. It
        // is kept apart from that row, under a key of its own, and stays under that key for as
        // long as the server lists it.
        const mapped = this.ambiguous.get(id);
        const kept = mapped === undefined ? undefined : this.entries.get(mapped);
        // The row kept apart under this id can stand for this row when it is in flight or lost
        // and holds the same request (the same identity and start time): it then stays under
        // its key for as long as the server lists the row. A row kept apart that has finished,
        // or that holds another request, stays as it is, and this row gets a key of its own.
        const stands = kept !== undefined && kept.recent === null && kept.activeIdentity !== null
          && kept.activeIdentity === identityOf(row)
          && (startedOf(row) === null || kept.startMs === null || startedOf(row) === kept.startMs);
        const apart = stands && mapped !== undefined ? mapped : `~${id}#${(this.synthetic += 1)}`;
        if (!stands) this.ambiguous.set(id, apart);
        const held = this.entries.get(apart);
        this.entries.set(apart, {
          key: apart,
          state: "active",
          active: row,
          recent: null,
          activeIdentity: identityOf(row),
          startMs: startedOf(row) ?? held?.startMs ?? null,
          firstSeenMs: held?.firstSeenMs ?? at,
          lastSeenMs: at,
          finishedAtMs: null,
          mayBeKey: id,
        });
        seen.add(apart);
        seenActive.add(apart);
        activeKeys.push(apart);
        continue;
      }
      // The row is shown under its id. If a row was kept apart under this id, it is this same
      // row that moves here when the two are the same recorded row; otherwise the row kept
      // apart is another row, and is left to be lost like any request the server no longer
      // lists.
      const before = this.entries.get(id);
      const apart = this.ambiguous.get(id);
      const held = apart === undefined ? undefined : this.entries.get(apart);
      // Nothing is retained under the id, and the row kept apart under it is this same request,
      // listed again after a sweep that did not carry it or that failed: the row keeps the key
      // it was shown under, so that a reader who chose it does not lose it. Its finished row
      // joins it under that key. Any other row kept apart under the id is left to be lost like
      // any request the server no longer lists.
      if (before === undefined && apart !== undefined && held !== undefined && (held.state === "active" || held.state === "lost") && held.recent === null
        && held.activeIdentity !== null && held.activeIdentity === identityOf(row)
        && (startedOf(row) === null || held.startMs === null || startedOf(row) === held.startMs)) {
        this.entries.set(apart, {
          ...held,
          state: "active",
          active: row,
          activeIdentity: identityOf(row),
          startMs: startedOf(row) ?? held.startMs,
          lastSeenMs: at,
          mayBeKey: null,
        });
        seen.add(apart);
        seenActive.add(apart);
        activeKeys.push(apart);
        keptApart.add(id);
        continue;
      }
      // The row kept apart has finished under its key, and the sweep carries that finished row
      // again with the in-flight row of the same request: one request finishing, under its key.
      if (before === undefined && apart !== undefined && held !== undefined && held.state === "finished" && held.recent !== null
        && body.requests.some((finished) => sameRow(finished, held.recent as RecentRequest))) {
        seen.add(apart);
        keptApart.add(id);
        continue;
      }
      if (apart !== undefined) {
        this.ambiguous.delete(id);
        if (held !== undefined && held.active !== null && sameRow(held.active, row)) this.entries.delete(apart);
      }
      this.entries.set(id, {
        key: id,
        state: "active",
        active: row,
        recent: before?.recent ?? null,
        activeIdentity: identityOf(row),
        startMs: startedOf(row) ?? before?.startMs ?? null,
        firstSeenMs: before?.firstSeenMs ?? at,
        lastSeenMs: at,
        finishedAtMs: before?.finishedAtMs ?? null,
        mayBeKey: null,
      });
      seen.add(id);
      seenActive.add(id);
      activeKeys.push(id);
    }

    for (const row of body.requests) {
      const key = this.keyForFinished(row, seen, seenActive);
      const before = this.entries.get(key);
      const previous = before?.recent ?? null;
      // A finished row the server sends again unchanged is the same row: the object is kept, so
      // that what is drawn from it can tell an unchanged sweep from a changed one.
      const unchanged = previous !== null && sameRow(previous, row);
      this.entries.set(key, {
        key,
        state: "finished",
        active: null,
        recent: unchanged ? previous : row,
        activeIdentity: before?.activeIdentity ?? null,
        startMs: before?.startMs ?? startedOf(row),
        firstSeenMs: before?.firstSeenMs ?? at,
        lastSeenMs: at,
        finishedAtMs: before?.finishedAtMs ?? at,
        mayBeKey: null,
      });
      seen.add(key);
      recentKeys.push(key);
    }

    // A request that was in flight and is in neither list has left the server's view: it
    // finished between sweeps and its row is already gone, or it was cancelled before a row
    // was written. Nothing is known about how it ended.
    for (const entry of [...this.entries.values()]) {
      if (seen.has(entry.key) || entry.state !== "active") continue;
      // A row kept apart is no longer listed by the server: what it may have been is no
      // longer a question the page answers about a row in flight.
      this.entries.set(entry.key, { ...entry, state: "lost", active: null, mayBeKey: null });
    }
    // An id is no longer kept apart once the row kept apart under it is no longer retained.
    for (const id of [...this.ambiguous.keys()]) {
      if (ambiguous.has(id) || keptApart.has(id)) continue;
      const apart = this.ambiguous.get(id);
      // The mapping outlives the finished row it was made for while the row kept apart is
      // retained, in flight, finished or lost, and through a sweep that failed: a row the server
      // sends again under that id is that entry's own row unless it is another run, and is
      // judged against it.
      if (apart !== undefined && this.entries.has(apart)) continue;
      this.ambiguous.delete(id);
    }

    this.prune(at);
    // What is published is what is retained: a row the capacity dropped is in neither list.
    const finishedKeys = new Set(recentKeys);
    this.activeKeys = activeKeys.filter((key) => !finishedKeys.has(key) && this.entries.has(key));
    this.recentKeys = recentKeys.filter((key) => this.entries.has(key));
    this.checkedAt = at;
    this.error = null;
    this.emit();
  }

  /** A sweep that failed: no live row is shown, and the retained history stays as history.
   *  A request that was in flight is no longer shown as in flight: the last answer did not
   *  show it, so this page no longer knows that it is running. What is retained still ages out. */
  fail(at: number, error: string): void {
    for (const entry of [...this.entries.values()]) {
      if (entry.state === "active") this.entries.set(entry.key, { ...entry, state: "lost", active: null, mayBeKey: null });
    }
    this.prune(at);
    this.activeKeys = [];
    this.recentKeys = [];
    this.checkedAt = at;
    this.error = error;
    this.emit();
  }

  /** Ages out what is retained at `at`, without a sweep and without telling anyone: the
   *  caller is about to read the board, and no poll is running to do it. */
  expire(at: number): void {
    this.prune(at);
  }

  get(key: string): BoardEntry | null {
    return this.entries.get(key) ?? null;
  }

  /** The key of the retained entry that holds the same finished row as `row`, or null. The
   *  whole recorded row is compared, as the server sent it, and nothing less: an id and a
   *  start time are not identity, because the server hands ids out again when it restarts and
   *  its clock can move back. When several retained rows are identical the one first seen is
   *  returned. Only an entry that is finished can answer: an entry that is in flight now shows
   *  the in-flight row, which is not the finished row a reader clicked. */
  resolve(row: RecentRequest): string | null {
    for (const entry of this.entries.values()) {
      if (entry.state === "finished" && entry.recent !== null && sameRow(entry.recent, row)) return entry.key;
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
      generation: this.generation,
    };
  }

  subscribe(listener: BoardListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  /** The entries retained for an id that is kept apart from a finished row under it: the one
   *  the id is mapped to, and any other that is still retained under a key of that id. */
  private apartEntries(id: string): BoardEntry[] {
    const found: BoardEntry[] = [];
    const mapped = this.ambiguous.get(id);
    if (mapped !== undefined) {
      const entry = this.entries.get(mapped);
      if (entry !== undefined) found.push(entry);
    }
    const prefix = `~${id}#`;
    for (const [key, entry] of this.entries) if (key !== mapped && key.startsWith(prefix)) found.push(entry);
    return found;
  }

  /** The key a finished row belongs under. */
  private keyForFinished(row: RecentRequest, seen: Set<string>, seenActive: Set<string>): string {
    const id = idOf(row);
    if (id !== null) {
      const aparts = this.apartEntries(id);
      const isRequest = (entry: BoardEntry): boolean =>
        entry.recent === null && entry.activeIdentity !== null && entry.activeIdentity === identityOf(row)
        && (startedOf(row) === null || entry.startMs === null || startedOf(row) === entry.startMs);
      // A finished row already retained as a row kept apart for this id is that entry's own
      // row. An entry still in flight for the same request, under the id or kept apart, is that
      // request finishing: it is taken into the finished entry rather than kept beside it.
      const same = aparts.find((entry) => entry.recent !== null && sameRow(entry.recent, row));
      if (same !== undefined) {
        for (const entry of [this.entries.get(id), ...aparts]) {
          if (entry !== undefined && entry.key !== same.key && isRequest(entry)) this.entries.delete(entry.key);
        }
        return same.key;
      }
      // A row that was kept apart from a finished row under this id keeps the key it was shown
      // under: the finished row of that request joins it here, under that key.
      const apart = this.ambiguous.get(id);
      const held = apart === undefined ? undefined : this.entries.get(apart);
      if (apart !== undefined && held !== undefined && isRequest(held)) return apart;
      return id;
    }
    // Older builds send no id on the ring. The row is matched to the request this page saw in
    // flight (same start, model, engine and session; token counts are not part of it because
    // they keep growing in flight) when no finished row has claimed that request yet. The
    // identity is kept after the in-flight row is gone, so the match survives the sweeps
    // between the two, and a failed one.
    const identity = identityOf(row);
    // A finished row that is already retained as the same recorded row is that request. This is
    // checked first, so that a row the server sends again cannot be taken for the request of
    // another row still in flight that happens to have the same identity.
    const same = [...this.entries.values()].find(
      // A key seen as in flight in this sweep is the request's own: the sweep carries the
      // in-flight row and the finished row of one request, and the finished row is the one the
      // entry already holds.
      (entry) => (!seen.has(entry.key) || seenActive.has(entry.key)) && entry.recent !== null && idOf(entry.recent) === null && sameRow(entry.recent, row)
    );
    if (same !== undefined) return same.key;
    // Otherwise the row is matched to the request this page saw in flight (same start, model,
    // engine and session; token counts are not part of it because they keep growing in flight)
    // when no finished row has claimed that request yet. The identity is kept after the
    // in-flight row is gone, so the match survives the sweeps between the two, and a failed one.
    const fromActive = [...this.entries.values()].find(
      (entry) =>
        entry.recent === null &&
        entry.activeIdentity === identity &&
        (!seen.has(entry.key) || seenActive.has(entry.key))
    );
    if (fromActive !== undefined) return fromActive.key;
    this.synthetic += 1;
    return `r:${signatureOf(row)}#${this.synthetic}`;
  }

  /** Judges a sweep against what is retained: whether it carries a row under an id that is
   *  already retained for another request, and which ids it leaves in doubt.
   *
   *  A row with another start time is another request: the server was restarted, and nothing
   *  retained from its previous run may be merged with, or shown beside, the new one. So is a
   *  finished row that differs from the retained one in any recorded field, since a finished
   *  row is written once and does not change while the server runs.
   *
   *  One sweep can carry a request as in flight and finished at once: the server pushes the
   *  finished row before it takes the request out of the in-flight list, and reads the two
   *  lists one after the other. An in-flight row that comes with a finished row under its id is
   *  that overlap, not another run, and the rules for the finished row decide.
   *
   *  An in-flight row alone under an id whose finished row this page retains is ambiguous. The
   *  server pushes the finished line and takes the in-flight row out in two steps under two
   *  locks (engine/src/server/reqlog.rs, `write`); a writer delayed between them leaves the
   *  row in the in-flight list while other completions push its finished line out of the ring.
   *  The page then sees that request's own in-flight row, with no finished row beside it. It
   *  can also be a request of another run whose id, start time and recorded fields all
   *  coincide, and nothing in the rows, and no number of sweeps, tells the two apart: the
   *  server sets no bound on the pause between its two steps. A row that differs from the
   *  retained finished row in a recorded field cannot be that request's, and is another run at
   *  once. A row that matches it is kept apart: it is shown as a request of its own, beside
   *  the finished row that stays retained, and the board is not emptied. */
  private judge(body: RecentRequestBody): { restart: boolean; ambiguous: Set<string> } {
    const differs = (row: RecentRequest | ActiveRequest, entry: BoardEntry): boolean => {
      const now = startedOf(row);
      return now !== null && entry.startMs !== null && entry.startMs !== now;
    };
    const ambiguous = new Set<string>();
    const finishedIds = new Set<string>();
    for (const row of body.requests) {
      const id = idOf(row);
      if (id !== null) finishedIds.add(id);
    }
    for (const row of body.active ?? []) {
      const id = idOf(row);
      if (id === null) continue;
      const entry = this.entries.get(id);
      if (entry === undefined) {
        // The id is retained only as rows kept apart from a finished row that is gone. Each is
        // judged as an entry under the id would be: a row with another start time is another
        // run of the server, and a row that can be the in-flight row of a finished row kept
        // apart is kept apart from it.
        for (const apart of this.apartEntries(id)) {
          if (differs(row, apart)) return { restart: true, ambiguous };
          if (apart.recent === null) continue;
          // A row that differs in a recorded field from the retained finished row is another run
          // at once, whatever else the sweep carries: a copy of the retained row that comes with
          // it, under its id or without one, does not say that the two rows are one request.
          if (!lingers(row, apart.recent)) return { restart: true, ambiguous };
          // A finished row under the id: the finished row decides.
          if (finishedIds.has(id)) continue;
          // The retained finished row itself, carried again, comes with the in-flight row it can
          // be the in-flight row of: that is the overlap, and the rules for the finished row decide.
          if (body.requests.some((finished) => sameRow(finished, apart.recent as RecentRequest))) continue;
          ambiguous.add(id);
        }
        continue;
      }
      if (differs(row, entry)) return { restart: true, ambiguous };
      if (entry.recent === null) continue;
      // A row that differs in a recorded field from the retained finished row is another run at
      // once, whatever else the sweep carries: a copy of the retained row that comes with it,
      // under its id or without one, does not say that the two rows are one request.
      if (!lingers(row, entry.recent)) return { restart: true, ambiguous };
      // A finished row under the id: the finished row decides.
      if (finishedIds.has(id)) continue;
      // The retained finished row itself, carried again, comes with the in-flight row it can be
      // the in-flight row of: that is the overlap, and the rules for the finished row decide.
      if (body.requests.some((finished) => sameRow(finished, entry.recent as RecentRequest))) continue;
      ambiguous.add(id);
    }
    for (const row of body.requests) {
      const id = idOf(row);
      const entry = id === null ? undefined : this.entries.get(id);
      if (entry === undefined) {
        for (const apart of id === null ? [] : this.apartEntries(id)) {
          if (differs(row, apart)) return { restart: true, ambiguous };
          if (apart.recent !== null && !sameRow(apart.recent, row)) return { restart: true, ambiguous };
        }
        continue;
      }
      if (differs(row, entry)) return { restart: true, ambiguous };
      if (entry.recent !== null && !sameRow(entry.recent, row)) return { restart: true, ambiguous };
    }
    return { restart: false, ambiguous };
  }

  /** Empties the board: nothing retained from the server's previous run is kept. */
  private reset(): void {
    this.entries.clear();
    this.ambiguous.clear();
    this.activeKeys = [];
    this.recentKeys = [];
    this.generation += 1;
  }

  private prune(at: number): void {
    const cutoff = at - this.ttlMs;
    for (const entry of [...this.entries.values()]) {
      if (entry.lastSeenMs < cutoff) {
        this.entries.delete(entry.key);
        this.dropped++;
      }
    }
    if (this.entries.size > this.capacity) {
    // What the current sweep carried is kept in preference to history, and a request that is
    // in flight in preference to one that has finished; the oldest goes first within each.
    const rank = (entry: BoardEntry): number[] => [
      entry.lastSeenMs === at ? 1 : 0,
      entry.state === "active" ? 1 : 0,
      entry.lastSeenMs,
      startOf(entry),
    ];
    const byRank = [...this.entries.values()].sort((a, b) => {
      const ra = rank(a);
      const rb = rank(b);
      for (let i = 0; i < ra.length; i++) {
        const d = ra[i]! - rb[i]!;
        if (d !== 0) return d;
      }
      return a.key < b.key ? -1 : a.key > b.key ? 1 : 0;
    });
    for (const entry of byRank.slice(0, this.entries.size - this.capacity)) {
      this.entries.delete(entry.key);
      this.dropped++;
    }
    }
    // What is published is what is retained, whatever took a request out.
    this.activeKeys = this.activeKeys.filter((key) => this.entries.has(key));
    this.recentKeys = this.recentKeys.filter((key) => this.entries.has(key));
    // A row kept apart names the finished row it may be. Once no finished row is retained under
    // that id, nothing is kept for the row to be: the row no longer names it.
    for (const entry of [...this.entries.values()]) {
      if (entry.mayBeKey === null) continue;
      const named = this.entries.get(entry.mayBeKey)
        ?? this.apartEntries(entry.mayBeKey).find((other) => other.recent !== null);
      if (named === undefined || named.recent === null) this.entries.set(entry.key, { ...entry, mayBeKey: null });
    }
  }

  private emit(): void {
    const snapshot = this.snapshot();
    for (const listener of [...this.listeners]) listener(snapshot);
  }
}
