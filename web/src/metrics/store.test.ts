import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import { parseExposition } from "./parse.js";
import { SeriesStore } from "./store.js";
import { family, sampleLine, scrape } from "./test-support.js";

function store(overrides: Partial<{ capacity: number; ttlMs: number; maxSeries: number }> = {}): SeriesStore {
  return new SeriesStore({ capacity: 8, ttlMs: 60_000, maxSeries: 4, ...overrides });
}

function ingest(s: SeriesStore, text: string, at: number, staleAfter = 30_000) {
  return s.ingest(parseExposition(text), at, staleAfter);
}

test("retains watched families only", () => {
  const s = store();
  s.watch("a");
  const report = ingest(s, scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" })]), family("b", "gauge", ["b 2"])), 1000);
  deepStrictEqual(s.list("a").map((view) => view.key), ['a{e="1"}']);
  strictEqual(s.list("b").length, 0);
  strictEqual(report.appended, 1);
  strictEqual(report.retained, 1);
  strictEqual(s.lastAt(), 1000);
});

test("the ring keeps the newest samples", () => {
  const s = store({ capacity: 3 });
  s.watch("a");
  for (let t = 1; t <= 5; t++) ingest(s, scrape(family("a", "counter", ["a " + t])), t * 1000);
  const view = s.list("a")[0]!;
  deepStrictEqual(view.window(0, 10_000).times, [3000, 4000, 5000]);
  deepStrictEqual(view.window(0, 10_000).values, [3, 4, 5]);
  strictEqual(view.lastAt, 5000);
  strictEqual(view.lastValue, 5);
  strictEqual(s.stats().samples, 3);
});

test("a series missing from a scrape gets a gap, not a zero", () => {
  const s = store();
  s.watch("a");
  ingest(s, scrape(family("a", "gauge", ["a 1"])), 1000);
  const report = ingest(s, scrape(family("a", "gauge", ["a 2"]), family("b", "gauge", ["b 1"])), 2000);
  const view = s.list("a")[0]!;
  deepStrictEqual(view.window(0, 5000).values, [1, Number.NaN]);
  strictEqual(report.gaps, 1);
  strictEqual(view.lastAt, 1000);
  strictEqual(view.lastValue, 1);
});

test("a series unseen past the time-to-live is dropped", () => {
  const s = store({ ttlMs: 5000 });
  s.watch("a");
  ingest(s, scrape(family("a", "gauge", ["a 1"])), 0);
  const gap = ingest(s, scrape(family("b", "gauge", ["b 1"])), 4000);
  strictEqual(gap.gaps, 1);
  strictEqual(gap.evicted, 0);
  const late = ingest(s, scrape(family("b", "gauge", ["b 1"])), 6000);
  strictEqual(late.evicted, 1);
  strictEqual(late.gaps, 0);
  strictEqual(s.list("a").length, 0);
});

test("the series cap drops the least recently seen series", () => {
  const s = store({ maxSeries: 2 });
  s.watch("a");
  ingest(s, scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" }), sampleLine("a", 2, { e: "2" })])), 1000);
  const report = ingest(
    s,
    scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" }), sampleLine("a", 2, { e: "2" }), sampleLine("a", 3, { e: "3" })])),
    2000
  );
  deepStrictEqual(s.list("a").map((view) => view.key), ['a{e="2"}', 'a{e="3"}']);
  strictEqual(report.evicted, 1);
  strictEqual(report.retained, 2);
});

test("an old explicit timestamp is stale, not a current reading", () => {
  const s = store();
  s.watch("a");
  const report = ingest(s, "a 5 0\n", 100_000, 30_000);
  strictEqual(report.staleSkipped, 1);
  strictEqual(report.appended, 0);
  strictEqual(report.gaps, 1);
  const view = s.list("a")[0]!;
  strictEqual(view.stale, true);
  strictEqual(view.lastAt, null);
  strictEqual(view.lastValue, null);
  ingest(s, "a 6 100000\n", 100_000, 30_000);
  strictEqual(view.stale, false);
  strictEqual(view.lastValue, 6);
});

test("samples that are not newer than the ring are skipped", () => {
  const s = store();
  s.watch("a");
  ingest(s, "a 1 5000\n", 5000);
  const late = ingest(s, "a 2 4000\n", 6000);
  strictEqual(late.outOfOrder, 1);
  strictEqual(late.appended, 0);
  strictEqual(s.list("a")[0]!.lastValue, 1);
  const same = ingest(s, "a 3 5000\n", 5000);
  strictEqual(same.outOfOrder, 1);
});

test("a future timestamp is clamped to the scrape time", () => {
  const s = store();
  s.watch("a");
  const report = ingest(s, "a 1 9000000\n", 1000);
  strictEqual(report.futureClamped, 1);
  strictEqual(report.appended, 1);
  strictEqual(s.list("a")[0]!.lastAt, 1000);
});

test("a later scrape can declare the type of an untyped family", () => {
  const s = store();
  s.watch("a");
  ingest(s, "a 1\n", 1000);
  strictEqual(s.list("a")[0]!.type, "untyped");
  ingest(s, scrape(family("a", "counter", ["a 2"])), 2000);
  strictEqual(s.list("a")[0]!.type, "counter");
});

test("stats account for ring bytes and per-series overhead", () => {
  const s = store({ capacity: 8 });
  s.watch("a");
  ingest(s, scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" }), sampleLine("a", 2, { e: "2" })])), 1000);
  const stats = s.stats();
  strictEqual(stats.series, 2);
  strictEqual(stats.samples, 2);
  strictEqual(stats.bytes, 2 * (2 * 8 * 8 + 256));
  strictEqual(stats.capacity, 8);
  strictEqual(stats.maxSeries, 4);
  strictEqual(stats.watched, 1);
  ok(s.isWatched("a"));
});
