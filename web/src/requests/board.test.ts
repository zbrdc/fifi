import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import type { ActiveRequest, RecentRequest } from "../api.js";
import { BOARD_TTL_MS, RequestBoard, parseBoardText, type BoardSnapshot } from "./board.js";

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

test("a row resolves to its retained entry by id, and only while it is retained", () => {
  const board = new RequestBoard();
  const row = recent("r1");
  strictEqual(board.resolve(row), null);
  board.ingest({ requests: [row], active: [] }, 100);
  strictEqual(board.resolve(row), "r1");
  strictEqual(board.resolve(recent("r2")), null);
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
  ok(keys[0]?.endsWith("#0"));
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
