import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import type { ActiveRequest, RecentRequest } from "../api.js";
import { BOARD_CAPACITY, BOARD_TTL_MS, RequestBoard, parseBoardText, type BoardSnapshot } from "./board.js";

const active = (id: string, over: Partial<ActiveRequest> = {}): ActiveRequest => ({
  request_id: id,
  model: "m",
  engine: "e1",
  session: null,
  phase: "decode",
  prompt_tokens: 10,
  completion_tokens: 3,
  started_at_ms: 1000,
  ...over,
});

const recent = (id: string | null, over: Partial<RecentRequest> = {}): RecentRequest => ({
  ...(id === null ? {} : { request_id: id }),
  model: "m",
  engine: "e1",
  session: null,
  started_at_ms: 1000,
  stream: true,
  status: 200,
  outcome: "ok",
  error_code: null,
  finish_reason: "stop",
  prompt_tokens: 10,
  completion_tokens: 5,
  reused_tokens: 0,
  time_to_first_token_ms: 50,
  decode_tokens_per_second: 20,
  ...over,
});

test("a request is followed from in flight to its finished row by its id", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [active("r1")] }, 100);
  const inFlight = board.get("r1");
  ok(inFlight !== null);
  strictEqual(inFlight?.state, "active");
  strictEqual(inFlight?.active?.phase, "decode");
  strictEqual(inFlight?.recent, null);
  strictEqual(inFlight?.finishedAtMs, null);
  board.ingest({ requests: [recent("r1")], active: [] }, 200);
  const finished = board.get("r1");
  ok(finished !== null);
  strictEqual(finished?.state, "finished");
  strictEqual(finished?.active, null);
  strictEqual(finished?.recent?.completion_tokens, 5);
  strictEqual(finished?.firstSeenMs, 100);
  strictEqual(finished?.lastSeenMs, 200);
  strictEqual(finished?.finishedAtMs, 200);
  deepStrictEqual(board.snapshot().recentKeys, ["r1"]);
  deepStrictEqual(board.snapshot().activeKeys, []);
});

test("a request that leaves both lists is lost, not finished", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [active("r1")] }, 100);
  board.ingest({ requests: [], active: [] }, 200);
  const entry = board.get("r1");
  ok(entry !== null);
  strictEqual(entry?.state, "lost");
  strictEqual(entry?.active, null);
  strictEqual(entry?.recent, null);
  strictEqual(entry?.finishedAtMs, null);
});

test("a failed sweep shows no live row and keeps the history", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [recent("r1")], active: [active("r2")] }, 100);
  board.fail(200, "network");
  const snapshot = board.snapshot();
  deepStrictEqual(snapshot.activeKeys, []);
  deepStrictEqual(snapshot.recentKeys, []);
  strictEqual(snapshot.error, "network");
  strictEqual(snapshot.checkedAt, 200);
  strictEqual(snapshot.entries.length, 2);
  // The request that was in flight is not still drawn as in flight.
  strictEqual(board.get("r2")?.state, "lost");
  strictEqual(board.get("r2")?.active, null);
  strictEqual(board.get("r1")?.state, "finished");
  // A sweep that works again replaces the live rows as one unit.
  board.ingest({ requests: [recent("r1")], active: [] }, 300);
  const next = board.snapshot();
  strictEqual(next.error, null);
  deepStrictEqual(next.recentKeys, ["r1"]);
  deepStrictEqual(next.activeKeys, []);
  strictEqual(next.entries.length, 2);
});

test("a finished row the server stops sending stays as history until it ages out", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [recent("r1")], active: [] }, 1_000);
  board.ingest({ requests: [], active: [] }, 2_000);
  strictEqual(board.get("r1")?.state, "finished");
  board.ingest({ requests: [], active: [] }, 1_000 + BOARD_TTL_MS);
  ok(board.get("r1") !== null);
  board.ingest({ requests: [], active: [] }, 1_001 + BOARD_TTL_MS);
  strictEqual(board.get("r1"), null);
  strictEqual(board.snapshot().dropped, 1);
});

test("capacity drops the least recently seen requests", () => {
  const board = new RequestBoard({ capacity: 2 });
  board.ingest({ requests: [recent("r1")], active: [] }, 100);
  board.ingest({ requests: [recent("r2")], active: [] }, 200);
  board.ingest({ requests: [recent("r3")], active: [] }, 300);
  strictEqual(board.get("r1"), null);
  ok(board.get("r2") !== null);
  ok(board.get("r3") !== null);
  strictEqual(board.snapshot().dropped, 1);
  // An in-flight request is seen in every sweep, so it is never the one dropped.
  board.ingest({ requests: [], active: [active("r4", { started_at_ms: 50 })] }, 400);
  board.ingest({ requests: [recent("r5", { started_at_ms: 60 })], active: [active("r4", { started_at_ms: 50 })] }, 500);
  ok(board.get("r4") !== null);
  strictEqual(board.get("r2"), null);
  strictEqual(board.snapshot().dropped, 3);
});

test("a finished row without an id joins the in-flight row it came from", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [active("r1")] }, 100);
  board.ingest({ requests: [recent(null)], active: [] }, 200);
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.get("r1")?.state, "finished");
  strictEqual(board.get("r1")?.recent?.completion_tokens, 5);
});

test("identical rows without an id get keys of their own", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [recent(null), recent(null)], active: [] }, 100);
  const keys = board.snapshot().entries.map((entry) => entry.key);
  strictEqual(new Set(keys).size, 2);
  // The same rows in the next sweep keep their keys.
  board.ingest({ requests: [recent(null), recent(null)], active: [] }, 200);
  deepStrictEqual(board.snapshot().entries.map((entry) => entry.key), keys);
  strictEqual(board.snapshot().dropped, 0);
});

test("an in-flight row without an id is not shown", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [{ ...active("x"), request_id: "" } as ActiveRequest] }, 100);
  strictEqual(board.snapshot().entries.length, 0);
  deepStrictEqual(board.snapshot().activeKeys, []);
});

test("entries are ordered by the newest start", () => {
  const board = new RequestBoard();
  board.ingest(
    {
      requests: [
        recent("r1", { started_at_ms: 100 }),
        recent("r2", { started_at_ms: 300 }),
        recent("r3", { started_at_ms: 200 }),
      ],
      active: [],
    },
    1_000
  );
  deepStrictEqual(board.snapshot().entries.map((entry) => entry.key), ["r2", "r3", "r1"]);
});

test("listeners hear every sweep", () => {
  const board = new RequestBoard();
  const seen: BoardSnapshot[] = [];
  const off = board.subscribe((snapshot) => seen.push(snapshot));
  board.ingest({ requests: [], active: [] }, 100);
  board.fail(200, "timeout");
  off();
  board.ingest({ requests: [], active: [] }, 300);
  strictEqual(seen.length, 2);
  strictEqual(seen[1]?.error, "timeout");
});

test("a row resolves only to the retained entry that holds the same recorded row", () => {
  const board = new RequestBoard();
  const row = recent("r1");
  strictEqual(board.resolve(row), null);
  board.ingest({ requests: [row], active: [] }, 100);
  strictEqual(board.resolve(row), "r1");
  strictEqual(board.resolve(recent("r2")), null);
  // The same id and the same start time with one recorded field apart is not the same row:
  // the server hands ids out again when it restarts, and its clock can move back.
  strictEqual(board.resolve(recent("r1", { completion_tokens: 6 })), null);
  // The same recorded row, with its fields arriving in another order, is the same row.
  const reordered = Object.fromEntries(Object.entries(row).reverse()) as RecentRequest;
  strictEqual(board.resolve(reordered), "r1");
});

test("a row without an id resolves by its recorded content, and never to a row with an id", () => {
  const board = new RequestBoard();
  const row = recent(null);
  const withId = recent("r1", { started_at_ms: 2000 });
  board.ingest({ requests: [row, withId], active: [] }, 100);
  const key = board.resolve(row);
  ok(key !== null);
  strictEqual(board.get(key ?? "")?.recent, row);
  // One recorded field apart is another request.
  strictEqual(board.resolve({ ...row, completion_tokens: 6 }), null);
  // The same request without its id is still not the request that has one.
  strictEqual(board.resolve({ ...withId, request_id: undefined }), null);
});

test("identical rows without an id resolve to the one first seen", () => {
  const board = new RequestBoard();
  const row = recent(null);
  board.ingest({ requests: [row, { ...row }], active: [] }, 100);
  // Both rows started at the same instant, so the snapshot orders them by key: the first
  // occurrence, which is the one first seen, comes first.
  const keys = board.snapshot().entries.map((entry) => entry.key);
  strictEqual(keys.length, 2);
  ok(keys[0]?.endsWith("#1"));
  strictEqual(board.resolve(row), keys[0]);
  strictEqual(board.resolve({ ...row }), keys[0]);
});

test("a sweep is parsed only when it is a body with a requests array", () => {
  deepStrictEqual(parseBoardText('{"requests":[],"active":[]}'), { requests: [], active: [] });
  deepStrictEqual(parseBoardText('{"requests":[]}'), { requests: [], active: undefined });
  strictEqual(parseBoardText('{"active":[]}'), null);
  strictEqual(parseBoardText("not json"), null);
  strictEqual(parseBoardText("null"), null);
  strictEqual(parseBoardText('{"requests":{}}'), null);
});

test("a finished row without an id keeps its entry across the sweeps that follow", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [active("r1")] }, 100);
  const row = recent(null);
  board.ingest({ requests: [row], active: [] }, 200);
  board.ingest({ requests: [{ ...row }], active: [] }, 300);
  const snapshot = board.snapshot();
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.key, "r1");
  strictEqual(snapshot.entries[0]?.state, "finished");
  // The unchanged row is the same object, so a view drawn from it can tell.
  strictEqual(board.get("r1")?.recent, row);
});

test("a failed sweep between the in-flight row and the finished row does not split the request", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [active("r1")] }, 100);
  board.fail(150, "network");
  board.ingest({ requests: [recent(null)], active: [] }, 200);
  const snapshot = board.snapshot();
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.key, "r1");
  strictEqual(snapshot.entries[0]?.state, "finished");
});

test("a finished row without an id that was never seen in flight keeps its key across a failed sweep", () => {
  const board = new RequestBoard();
  const row = recent(null);
  board.ingest({ requests: [row], active: [] }, 100);
  const key = board.snapshot().entries[0]?.key ?? "";
  board.fail(150, "network");
  board.ingest({ requests: [{ ...row }], active: [] }, 200);
  deepStrictEqual(board.snapshot().entries.map((entry) => entry.key), [key]);
});

test("a finished row without an id joins the in-flight row of the same sweep", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [recent(null)], active: [active("r1")] }, 100);
  const snapshot = board.snapshot();
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.key, "r1");
  strictEqual(snapshot.entries[0]?.state, "finished");
  deepStrictEqual(snapshot.activeKeys, []);
  deepStrictEqual(snapshot.recentKeys, ["r1"]);
});

test("at capacity the current sweep is kept in preference to history", () => {
  const board = new RequestBoard({ capacity: 2 });
  board.ingest({ requests: [recent("old1"), recent("old2")], active: [] }, 100);
  board.ingest({ requests: [recent("new1")], active: [active("live1")] }, 200);
  const snapshot = board.snapshot();
  deepStrictEqual(snapshot.entries.map((entry) => entry.key).sort(), ["live1", "new1"]);
  deepStrictEqual(snapshot.activeKeys, ["live1"]);
  deepStrictEqual(snapshot.recentKeys, ["new1"]);
  strictEqual(snapshot.dropped, 2);
});

test("a sweep with more live rows than the capacity keeps the in-flight ones and lists only what it retained", () => {
  const board = new RequestBoard({ capacity: 2 });
  board.ingest({ requests: [recent("f1"), recent("f2")], active: [active("a1"), active("a2")] }, 100);
  const snapshot = board.snapshot();
  strictEqual(snapshot.entries.length, 2);
  deepStrictEqual(snapshot.activeKeys, ["a1", "a2"]);
  deepStrictEqual(snapshot.recentKeys, []);
  for (const key of [...snapshot.activeKeys, ...snapshot.recentKeys]) ok(board.get(key) !== null);
});

test("a failed sweep ages out what it retains", () => {
  const board = new RequestBoard({ ttlMs: 50 });
  board.ingest({ requests: [recent("r1")], active: [] }, 100);
  board.fail(200, "network");
  strictEqual(board.snapshot().entries.length, 0);
  strictEqual(board.snapshot().dropped, 1);
});

test("expire ages out what is retained without a sweep", () => {
  const board = new RequestBoard({ ttlMs: 50 });
  board.ingest({ requests: [recent("r1")], active: [] }, 100);
  board.expire(140);
  strictEqual(board.snapshot().entries.length, 1);
  board.expire(151);
  strictEqual(board.snapshot().entries.length, 0);
});

test("an id that comes back with another start time is a new server run", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [recent("r1", { started_at_ms: 1000 })], active: [] }, 100);
  strictEqual(board.snapshot().generation, 0);
  board.ingest({ requests: [recent("r1", { started_at_ms: 5000 })], active: [] }, 200);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, 1);
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.recent?.started_at_ms, 5000);
});

test("a finished row that differs in a recorded field under a retained id is a new server run", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [recent("r1"), recent("r2", { started_at_ms: 900 })], active: [] }, 100);
  // The same id and the same start time, as if the clock had moved back across a restart,
  // but the server wrote another row: a finished row does not change while the server runs.
  board.ingest({ requests: [recent("r1", { completion_tokens: 9 })], active: [] }, 200);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, 1);
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.recent?.completion_tokens, 9);
});

test("an id that comes back with the same start time is the same request", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [recent("r1")], active: [] }, 100);
  board.ingest({ requests: [recent("r1")], active: [] }, 200);
  strictEqual(board.snapshot().generation, 0);
  strictEqual(board.snapshot().entries.length, 1);
});

test("an in-flight row that reuses a finished id with another start time starts a new run", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [recent("r1", { started_at_ms: 1000 })], active: [] }, 100);
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 9000 })] }, 200);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, 1);
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.state, "active");
});

test("an id that comes back with another start time after the request was lost is a new server run", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000 })] }, 100);
  // The request leaves the server's view: nothing is known about how it ended.
  board.ingest({ requests: [], active: [] }, 200);
  strictEqual(board.get("r1")?.state, "lost");
  const before = board.snapshot().generation;
  // The server was restarted and hands out the same id again.
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 9000 })] }, 300);
  ok(board.snapshot().generation > before);
  strictEqual(board.get("r1")?.state, "active");
  strictEqual(board.get("r1")?.startMs, 9000);
});

test("an id that comes back with another start time after a failed sweep is a new server run", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000 })] }, 100);
  board.fail(200, "network");
  strictEqual(board.get("r1")?.state, "lost");
  const before = board.snapshot().generation;
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 9000 })] }, 300);
  ok(board.snapshot().generation > before);
  strictEqual(board.get("r1")?.startMs, 9000);
});

test("a lost request that comes back with the same start time is the same request", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000 })] }, 100);
  board.fail(200, "network");
  const before = board.snapshot().generation;
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000 })] }, 300);
  strictEqual(board.snapshot().generation, before);
  strictEqual(board.get("r1")?.state, "active");
});

test("a finished row without an id that is sent again does not take a second in-flight request", () => {
  const board = new RequestBoard();
  // Two requests in flight that nothing tells apart: same start, model, engine and session.
  board.ingest({ requests: [], active: [active("r1"), active("r2")] }, 100);
  const row = recent(null);
  board.ingest({ requests: [row], active: [active("r2")] }, 200);
  strictEqual(board.get("r1")?.state, "finished");
  strictEqual(board.get("r2")?.state, "active");
  // The same finished row again: it is the first request's, not the second's.
  board.ingest({ requests: [row], active: [active("r2")] }, 300);
  strictEqual(board.get("r1")?.state, "finished");
  strictEqual(board.get("r2")?.state, "active");
  strictEqual(board.snapshot().entries.length, 2);
});

test("expiry takes a request out of the published lists", () => {
  const board = new RequestBoard({ ttlMs: 1000 });
  board.ingest({ requests: [recent("r1")], active: [active("r2", { started_at_ms: 2000 })] }, 100);
  strictEqual(board.snapshot().activeKeys.length, 1);
  strictEqual(board.snapshot().recentKeys.length, 1);
  board.expire(5000);
  const snapshot = board.snapshot();
  strictEqual(snapshot.entries.length, 0);
  deepStrictEqual([...snapshot.activeKeys], []);
  deepStrictEqual([...snapshot.recentKeys], []);
});

test("an in-flight row that reuses a finished id with the same start time is a new server run", () => {
  // The server restarted and its clock moved back far enough for the new run's first request
  // to carry the same id and start time as a finished row the board retained. A request that
  // has a finished row is not in flight again under its id, so this is another run whatever
  // the clock says.
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  board.ingest({ requests: [finished], active: [] }, 100);
  strictEqual(board.resolve(finished), "r1");
  const generation = board.snapshot().generation;
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000 })] }, 200);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation + 1, "a new run: nothing from the previous one is kept");
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.state, "active");
  strictEqual(snapshot.entries[0]?.recent, null, "the retained finished row is not carried into the in-flight one");
  strictEqual(board.resolve(finished), null, "the finished row a reader clicked does not resolve to the in-flight row");
});

test("a request the server lists as in flight and finished in one sweep is its finished row", () => {
  // A request that finishes while the server is building the two lists is in both. That is
  // one request, not a restart.
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  const generation = board.snapshot().generation;
  board.ingest({ requests: [finished], active: [active("r1", { started_at_ms: 1000 })] }, 100);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation);
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.state, "finished");
  strictEqual(board.resolve(finished), "r1");
});

test("a finished row resolves only while its entry is the finished one", () => {
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  board.ingest({ requests: [finished], active: [] }, 100);
  // The same sweep again, unchanged: still the same row.
  board.ingest({ requests: [finished], active: [] }, 200);
  strictEqual(board.resolve(finished), "r1");
  // A row that differs in one recorded field is not the retained row.
  strictEqual(board.resolve(recent("r1", { started_at_ms: 1000, completion_tokens: 6 })), null);
});

test("sweeps that each carry a request as in flight and finished are one request, not a new run", () => {
  // The server pushes the finished row before it takes the request out of the in-flight list,
  // and reads the two lists one after the other: a sweep can carry both, and so can the next.
  // The in-flight row listed beside the finished row is the same record, and carries the
  // finished row's token counts.
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  const generation = board.snapshot().generation;
  board.ingest({ requests: [finished], active: [inFlight] }, 100);
  board.ingest({ requests: [finished], active: [inFlight] }, 200);
  board.ingest({ requests: [finished], active: [inFlight] }, 300);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation, "nothing here is a restart");
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.state, "finished");
  strictEqual(snapshot.entries[0]?.active, null, "the finished row is what is shown");
  deepStrictEqual(snapshot.activeKeys, [], "the request is not published as in flight");
  strictEqual(board.resolve(finished), "r1");
  // Once the in-flight row is gone, the finished row alone is the same row.
  board.ingest({ requests: [finished], active: [] }, 400);
  strictEqual(board.snapshot().generation, generation);
  strictEqual(board.resolve(finished), "r1");
});

test("a request first seen in flight alone and then in both lists stays one request", () => {
  // The first sweep caught the request in flight; the next ones catch the overlap while the
  // server has pushed the finished row and has not yet taken the request out of the in-flight
  // list. The entry goes from active to finished under one generation.
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000 });
  const generation = board.snapshot().generation;
  board.ingest({ requests: [], active: [inFlight] }, 100);
  strictEqual(board.snapshot().entries[0]?.state, "active");
  board.ingest({ requests: [finished], active: [inFlight] }, 200);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation, "finishing is not a restart");
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.state, "finished");
  deepStrictEqual(snapshot.activeKeys, []);
  strictEqual(board.resolve(finished), "r1");
});

test("an overlap whose finished row differs from the retained one is a new server run", () => {
  const board = new RequestBoard();
  board.ingest({ requests: [recent("r1", { started_at_ms: 1000 })], active: [] }, 100);
  const generation = board.snapshot().generation;
  board.ingest({ requests: [recent("r1", { started_at_ms: 1000, completion_tokens: 6 })], active: [active("r1", { started_at_ms: 1000 })] }, 200);
  strictEqual(board.snapshot().generation, generation + 1);
});

test("an in-flight row that matches the retained finished row is kept apart from it", () => {
  // The server wrote the request's line and has not yet taken the row out of its in-flight
  // list, and other completions have pushed the line out of the ring: the page sees the
  // request's own in-flight row with no finished row beside it. It may also be a request of
  // another run that coincides in every recorded field. Nothing in the rows tells the two
  // apart and the server sets no bound on its pause, so nothing is cleared and nothing is
  // merged: the finished row stays, and the in-flight row is shown as a request of its own
  // that may be the finished one.
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  const generation = board.snapshot().generation;
  board.ingest({ requests: [], active: [inFlight] }, 200);
  let snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation, "the board is not emptied");
  strictEqual(snapshot.entries.length, 2);
  const kept = board.get("r1");
  strictEqual(kept?.state, "finished");
  strictEqual(kept?.active, null);
  strictEqual(kept?.mayBeKey, null);
  strictEqual(board.resolve(finished), "r1");
  const apart = snapshot.entries.find((entry) => entry.key !== "r1");
  strictEqual(apart?.state, "active");
  strictEqual(apart?.mayBeKey, "r1", "the row says which finished row it may be");
  deepStrictEqual(apart?.active, inFlight);
  strictEqual(apart?.recent, null, "the retained finished row is not carried into the in-flight one");
  deepStrictEqual(snapshot.activeKeys, [apart?.key]);
  // The writer is delayed across further sweeps: the row stays apart for as long as the
  // server lists it.
  board.ingest({ requests: [], active: [inFlight] }, 300);
  board.ingest({ requests: [], active: [inFlight] }, 400);
  snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation);
  strictEqual(snapshot.entries.length, 2);
  strictEqual(board.get(apart?.key ?? "")?.state, "active");
  strictEqual(board.get(apart?.key ?? "")?.firstSeenMs, 200, "the row kept apart is the same request as before");
  strictEqual(board.get("r1")?.state, "finished");
  strictEqual(board.resolve(finished), "r1");
});

test("a row kept apart that the server stops listing is lost, and the finished row stays", () => {
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  const generation = board.snapshot().generation;
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries.find((entry) => entry.key !== "r1")?.key ?? "";
  // The server took the row out; its finished line has left the ring.
  board.ingest({ requests: [], active: [] }, 300);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation);
  strictEqual(snapshot.entries.length, 2);
  strictEqual(board.get(apart)?.state, "lost");
  strictEqual(board.get(apart)?.active, null);
  strictEqual(board.get(apart)?.mayBeKey, null, "a row the server no longer lists says nothing about a finished row");
  strictEqual(board.get("r1")?.state, "finished");
  strictEqual(board.resolve(finished), "r1");
  deepStrictEqual(snapshot.activeKeys, []);
  // A row that comes back is kept apart again, and nothing is cleared.
  board.ingest({ requests: [], active: [inFlight] }, 400);
  strictEqual(board.snapshot().generation, generation);
  strictEqual(board.get("r1")?.state, "finished");
  strictEqual(board.snapshot().entries.filter((entry) => entry.state === "active").length, 1);
});

test("a row kept apart keeps its key when the finished row it may be is no longer retained", () => {
  const board = new RequestBoard({ capacity: 1 });
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries[0]?.key ?? "";
  strictEqual(board.snapshot().entries.length, 1, "the finished row is dropped for room");
  strictEqual(board.get(apart)?.mayBeKey, null, "the row no longer names a finished row the board does not keep");
  const generation = board.snapshot().generation;
  // The server still lists the row, with more tokens: it stays under the key it was shown under.
  const grown = active("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [], active: [grown] }, 300);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation);
  strictEqual(snapshot.entries.length, 1, "the same row is not kept twice");
  strictEqual(snapshot.entries[0]?.key, apart);
  strictEqual(snapshot.entries[0]?.state, "active");
  deepStrictEqual(snapshot.activeKeys, [apart]);
  // Its finished row joins it under that key.
  const finishedRow = recent("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [finishedRow], active: [] }, 400);
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.get(apart)?.state, "finished");
  strictEqual(board.resolve(finishedRow), apart);
});

test("a row kept apart stops naming a finished row that has aged out", () => {
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries.find((entry) => entry.key !== "r1")?.key ?? "";
  strictEqual(board.get(apart)?.mayBeKey, "r1");
  board.expire(200 + BOARD_TTL_MS - 1);
  strictEqual(board.get("r1"), null, "the finished row has aged out");
  strictEqual(board.get(apart)?.state, "active");
  strictEqual(board.get(apart)?.mayBeKey, null);
});

test("an id-less finished row that comes with its in-flight row in consecutive sweeps stays one request", () => {
  const board = new RequestBoard();
  const finished = recent(null, { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [], active: [inFlight] }, 100);
  const generation = board.snapshot().generation;
  for (const at of [200, 300, 400]) board.ingest({ requests: [finished], active: [inFlight] }, at);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation);
  strictEqual(snapshot.entries.length, 1, "one request, not a second entry for the same row");
  strictEqual(snapshot.entries[0]?.key, "r1");
  strictEqual(snapshot.entries[0]?.state, "finished");
  deepStrictEqual(snapshot.activeKeys, []);
  strictEqual(board.resolve(finished), "r1");
});

test("an in-flight row that comes with the retained finished row, which carries no id, is one request finishing", () => {
  const board = new RequestBoard();
  const finished = recent(null, { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [], active: [inFlight] }, 100);
  const generation = board.snapshot().generation;
  board.ingest({ requests: [finished], active: [inFlight] }, 200);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation);
  strictEqual(snapshot.entries.length, 1, "one request, not a row kept apart");
  strictEqual(snapshot.entries[0]?.key, "r1");
  strictEqual(snapshot.entries[0]?.state, "finished");
  deepStrictEqual(snapshot.activeKeys, []);
  // The finished line leaves the ring while the row is still listed: now the row is kept apart.
  board.ingest({ requests: [], active: [inFlight] }, 300);
  strictEqual(board.snapshot().generation, generation);
  strictEqual(board.snapshot().entries.length, 2);
  strictEqual(board.get("r1")?.state, "finished");
  strictEqual(board.snapshot().entries.find((entry) => entry.key !== "r1")?.mayBeKey, "r1");
});

test("a copy of the retained finished row does not make a different in-flight row the same request", () => {
  // The page saw id 1 in flight and retained its finished row, which carries no id. After a
  // restart the new id 1 has the same start time and another model, and another request sends a
  // finished row without an id that is the retained row field for field. The copy does not say
  // that the in-flight row is the retained row's: a row that differs from it in a recorded field
  // is another run at once, and the new request is shown as in flight.
  const board = new RequestBoard();
  const finished = recent(null, { started_at_ms: 1000 });
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000, completion_tokens: 5 })] }, 100);
  board.ingest({ requests: [finished], active: [] }, 200);
  const generation = board.snapshot().generation;
  strictEqual(board.get("r1")?.state, "finished");
  board.ingest({ requests: [finished], active: [active("r1", { started_at_ms: 1000, completion_tokens: 5, model: "other" })] }, 300);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation + 1, "the differing in-flight row is another run");
  strictEqual(board.get("r1")?.state, "active");
  strictEqual(board.get("r1")?.active?.model, "other");
  strictEqual(snapshot.entries.length, 2, "nothing of the previous run is kept, and the row the sweep carried is retained");
  ok(board.resolve(finished) !== null);
});

test("an in-flight row that differs from the retained finished row in a recorded field is a new run at once", () => {
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  board.ingest({ requests: [finished], active: [] }, 100);
  const generation = board.snapshot().generation;
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000, completion_tokens: 3 })] }, 200);
  strictEqual(board.snapshot().generation, generation + 1);
  const sessionBoard = new RequestBoard();
  sessionBoard.ingest({ requests: [recent("r1", { started_at_ms: 1000, session: "a" })], active: [] }, 100);
  sessionBoard.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000, completion_tokens: 5, session: "b" })] }, 200);
  strictEqual(sessionBoard.snapshot().generation, 1);
});

test("a row kept apart that has finished stays one entry when the server sends its finished row again", () => {
  const board = new RequestBoard({ capacity: 1 });
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries[0]?.key ?? "";
  const finishedRow = recent("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [finishedRow], active: [] }, 300);
  strictEqual(board.get(apart)?.state, "finished");
  const generation = board.snapshot().generation;
  board.ingest({ requests: [finishedRow], active: [] }, 400);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation);
  strictEqual(snapshot.entries.length, 1, "the same finished row is not kept twice");
  strictEqual(snapshot.entries[0]?.key, apart);
  strictEqual(board.resolve(finishedRow), apart);
  // The finished row comes again with the in-flight row of the same request: one request.
  const grown = active("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [finishedRow], active: [grown] }, 500);
  strictEqual(board.snapshot().generation, generation);
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.get(apart)?.state, "finished");
  deepStrictEqual(board.snapshot().activeKeys, []);
});

test("a row under an id retained only as a row kept apart, with another start time, is a new run", () => {
  const board = new RequestBoard({ capacity: 1 });
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const generation = board.snapshot().generation;
  const other = active("r1", { started_at_ms: 2000, completion_tokens: 0 });
  board.ingest({ requests: [], active: [other] }, 300);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation + 1, "the board empties itself");
  strictEqual(snapshot.entries.length, 1);
  strictEqual(snapshot.entries[0]?.key, "r1");
  strictEqual(snapshot.entries[0]?.startMs, 2000);
});

test("a finished row under an id retained only as a row kept apart, with other fields, is a new run", () => {
  const board = new RequestBoard({ capacity: 1 });
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries[0]?.key ?? "";
  const finishedRow = recent("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [finishedRow], active: [] }, 300);
  strictEqual(board.get(apart)?.state, "finished");
  const generation = board.snapshot().generation;
  const other = recent("r1", { started_at_ms: 1000, completion_tokens: 3 });
  board.ingest({ requests: [other], active: [] }, 400);
  strictEqual(board.snapshot().generation, generation + 1, "the board empties itself");
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.snapshot().entries[0]?.key, "r1");
});

test("a row kept apart keeps its key through a failed sweep, and its finished row joins it", () => {
  const board = new RequestBoard({ capacity: 1 });
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries[0]?.key ?? "";
  board.fail(250, "network");
  strictEqual(board.get(apart)?.state, "lost");
  const generation = board.snapshot().generation;
  // The server lists the row again, and then its finished row comes: one entry, under its key.
  board.ingest({ requests: [], active: [inFlight] }, 300);
  strictEqual(board.snapshot().generation, generation);
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.get(apart)?.state, "active");
  deepStrictEqual(board.snapshot().activeKeys, [apart]);
  const finishedRow = recent("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [finishedRow], active: [] }, 400);
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.get(apart)?.state, "finished");
  strictEqual(board.resolve(finishedRow), apart);
});

test("an id retained as a row kept apart that comes back with another start time after a failed sweep is a new run", () => {
  const board = new RequestBoard({ capacity: 1 });
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  board.fail(250, "network");
  const generation = board.snapshot().generation;
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 2000 })] }, 300);
  strictEqual(board.snapshot().generation, generation + 1, "the board empties itself");
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.snapshot().entries[0]?.key, "r1");
  strictEqual(board.snapshot().entries[0]?.startMs, 2000);
});

test("a row kept apart that disappears and comes back keeps its key, and a later run is still judged", () => {
  const board = new RequestBoard({ capacity: 1 });
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries[0]?.key ?? "";
  board.ingest({ requests: [], active: [] }, 300);
  strictEqual(board.get(apart)?.state, "lost");
  const generation = board.snapshot().generation;
  board.ingest({ requests: [], active: [inFlight] }, 400);
  strictEqual(board.snapshot().generation, generation);
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.get(apart)?.state, "active");
  deepStrictEqual(board.snapshot().activeKeys, [apart]);
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 2000 })] }, 500);
  strictEqual(board.snapshot().generation, generation + 1, "the board empties itself");
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.snapshot().entries[0]?.key, "r1");
});

test("a finished row kept apart is judged as the finished row of its id", () => {
  const board = new RequestBoard({ capacity: 1 });
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries[0]?.key ?? "";
  const finishedRow = recent("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [finishedRow], active: [] }, 300);
  strictEqual(board.get(apart)?.state, "finished");
  const generation = board.snapshot().generation;
  // An in-flight row under the id that differs from the finished row kept apart is another run.
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000, completion_tokens: 4 })] }, 400);
  strictEqual(board.snapshot().generation, generation + 1, "the board empties itself");
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.snapshot().entries[0]?.key, "r1");
});

test("an in-flight row that can be the finished row kept apart is kept apart from it, and a later differing finished row is a new run", () => {
  const board = new RequestBoard({ capacity: 2 });
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries.find((entry) => entry.key !== "r1")?.key ?? "";
  board.expire(200 + BOARD_TTL_MS - 1);
  strictEqual(board.get("r1"), null, "the finished row under the id has aged out");
  const finishedRow = recent("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [finishedRow], active: [] }, 300);
  strictEqual(board.get(apart)?.state, "finished");
  const generation = board.snapshot().generation;
  // The in-flight row of that request is still listed: it is kept apart, and says which id it
  // may be the finished request of.
  const lingering = active("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [], active: [lingering] }, 400);
  const snapshot = board.snapshot();
  strictEqual(snapshot.generation, generation);
  strictEqual(snapshot.entries.length, 2);
  strictEqual(board.get(apart)?.state, "finished");
  const kept = snapshot.entries.find((entry) => entry.key !== apart);
  strictEqual(kept?.state, "active");
  strictEqual(kept?.mayBeKey, "r1");
  // The same row listed again, sweep after sweep: it stays under the same key, apart from the
  // finished row, and keeps saying which id it may be.
  const key = kept?.key ?? "";
  for (const at of [450, 460, 470]) {
    board.ingest({ requests: [], active: [lingering] }, at);
    const again = board.snapshot();
    strictEqual(again.generation, generation);
    strictEqual(again.entries.length, 2, "no entry is added beside the row kept apart");
    strictEqual(board.get(key)?.state, "active");
    strictEqual(board.get(key)?.mayBeKey, "r1");
    strictEqual(board.get(apart)?.state, "finished");
  }
  // The finished row of that request comes again with that row: one request, the finished entry.
  board.ingest({ requests: [finishedRow], active: [lingering] }, 500);
  strictEqual(board.snapshot().generation, generation);
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.get(apart)?.state, "finished");
  // A finished row under the id that differs from the one kept apart is another run.
  board.ingest({ requests: [recent("r1", { started_at_ms: 1000, completion_tokens: 3 })], active: [] }, 600);
  strictEqual(board.snapshot().generation, generation + 1, "the board empties itself");
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.snapshot().entries[0]?.key, "r1");
});

test("at the production capacity, a finished row kept apart is judged as the finished row of its id", () => {
  const board = new RequestBoard();
  const finished = recent("r1", { started_at_ms: 1000 });
  const inFlight = active("r1", { started_at_ms: 1000, completion_tokens: 5 });
  board.ingest({ requests: [finished], active: [] }, 100);
  board.ingest({ requests: [], active: [inFlight] }, 200);
  const apart = board.snapshot().entries.find((entry) => entry.key !== "r1")?.key ?? "";
  strictEqual(board.snapshot().entries.length, 2);
  // The sweep that still lists the row kept apart, with a full board of newer rows, pushes the
  // finished row under the id out and nothing else.
  const flood = Array.from({ length: BOARD_CAPACITY }, (_, i) => active(`f${i}`, { started_at_ms: 500, completion_tokens: 1 }));
  board.ingest({ requests: [], active: [inFlight, ...flood] }, 300);
  strictEqual(board.get("r1"), null, "the finished row under the id has gone");
  strictEqual(board.get(apart)?.state, "active", "the row kept apart is still listed");
  strictEqual(board.snapshot().entries.length, BOARD_CAPACITY);
  const finishedRow = recent("r1", { started_at_ms: 1000, completion_tokens: 9 });
  board.ingest({ requests: [finishedRow], active: [] }, 400);
  strictEqual(board.get(apart)?.state, "finished");
  const generation = board.snapshot().generation;
  board.ingest({ requests: [], active: [active("r1", { started_at_ms: 1000, completion_tokens: 4 })] }, 500);
  strictEqual(board.snapshot().generation, generation + 1, "the board empties itself");
  strictEqual(board.snapshot().entries.length, 1);
  strictEqual(board.snapshot().entries[0]?.key, "r1");
});

test("a finished row without an id is not the request of an in-flight row whose fields only look the same", () => {
  // Model "a|b" with engine "c" and model "a" with engine "b|c" are two requests: no encoding
  // of the fields may read one as the other.
  const board = new RequestBoard();
  board.ingest({ requests: [], active: [active("r1", { model: "a|b", engine: "c" })] }, 100);
  board.ingest({ requests: [recent(null, { model: "a", engine: "b|c" })] }, 200);
  const after = board.snapshot();
  const gone = board.get("r1");
  ok(gone !== null);
  strictEqual(gone?.state, "lost", "the request that left both lists is lost, not finished");
  strictEqual(gone?.recent, null, "another request's finished row is not this request's");
  strictEqual(after.entries.length, 2, "the finished row of another request is kept apart from the one that was in flight");
  strictEqual(after.recentKeys.length, 1);
  const kept = board.get(after.recentKeys[0]!);
  strictEqual(kept?.state, "finished");
  strictEqual(kept?.recent?.model, "a");
  strictEqual(kept?.recent?.engine, "b|c");
});

test("a copy of the retained finished row under its id does not make a different in-flight row the same request", () => {
  // The sweep carries the retained finished row again, under its id, beside an in-flight row
  // under that id that differs from it in a recorded field: the server has started again.
  for (const [label, over] of [
    ["another model", { model: "other" }],
    ["another token count", { completion_tokens: 4 }],
  ] as const) {
    const board = new RequestBoard();
    board.ingest({ requests: [recent("r1")], active: [] }, 100);
    const before = board.snapshot().generation;
    board.ingest({ requests: [recent("r1")], active: [active("r1", over)] }, 200);
    const after = board.snapshot();
    ok(after.generation > before, `${label}: the board starts a new generation at once`);
    strictEqual(after.entries.length, 1, `${label}: nothing of the run before is retained`);
    strictEqual(after.entries[0]?.key, "r1");
    strictEqual(after.entries[0]?.state, "finished", `${label}: the sweep's finished row is what is shown`);
  }
});
