import { test } from "node:test";
import { deepStrictEqual, strictEqual } from "node:assert";
import { SelectionStore, type Selection } from "./selection.js";

test("engine and request selection are independent", () => {
  const store = new SelectionStore();
  store.selectEngine("e1");
  store.selectRequest("r1");
  deepStrictEqual(store.snapshot(), { engineId: "e1", requestKey: "r1", compareKey: null });
  store.selectEngine("e2");
  deepStrictEqual(store.snapshot(), { engineId: "e2", requestKey: "r1", compareKey: null });
  store.selectRequest(null);
  deepStrictEqual(store.snapshot(), { engineId: "e2", requestKey: null, compareKey: null });
});

test("a request is never compared with itself", () => {
  const store = new SelectionStore();
  store.selectRequest("r1");
  store.selectCompare("r1");
  strictEqual(store.snapshot().compareKey, null);
  store.selectCompare("r2");
  strictEqual(store.snapshot().compareKey, "r2");
  // Showing the request that was the comparison drops the comparison.
  store.selectRequest("r2");
  deepStrictEqual(store.snapshot(), { engineId: null, requestKey: "r2", compareKey: null });
  store.selectCompare("r2");
  strictEqual(store.snapshot().compareKey, null);
});

test("an empty name is no selection, and only real changes are announced", () => {
  const seen: Selection[] = [];
  const store = new SelectionStore();
  const off = store.subscribe((selection) => seen.push(selection));
  store.selectEngine("");
  store.selectEngine("e1");
  store.selectEngine("e1");
  store.selectRequest("r1");
  strictEqual(seen.length, 2);
  // A listener gets a copy: what it does to it does not reach the store.
  seen[0]!.engineId = "changed";
  strictEqual(store.snapshot().engineId, "e1");
  off();
  store.clear();
  strictEqual(seen.length, 2);
  deepStrictEqual(store.snapshot(), { engineId: null, requestKey: null, compareKey: null });
});

test("clearing an empty selection is silent", () => {
  const store = new SelectionStore();
  let calls = 0;
  store.subscribe(() => calls++);
  store.clear();
  strictEqual(calls, 0);
  store.selectCompare("r1");
  strictEqual(calls, 1);
  store.clear();
  strictEqual(calls, 2);
});
