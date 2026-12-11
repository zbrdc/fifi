import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import { parseExposition } from "./parse.js";
import { SeriesStore, type IngestLimits } from "./store.js";
import { family, sampleLine, scrape } from "./test-support.js";

function store(overrides: Partial<{ capacity: number; ttlMs: number; maxSeries: number }> = {}): SeriesStore {
  return new SeriesStore({ capacity: 8, ttlMs: 60_000, maxSeries: 4, ...overrides });
}

const LIMITS: IngestLimits = { staleAfterMs: 30_000 };

function ingest(s: SeriesStore, text: string, at: number, limits: IngestLimits = LIMITS) {
  return s.ingest(parseExposition(text), at, limits);
}

function viewOf(s: SeriesStore, key: string) {
  const view = s.list("a").find((candidate) => candidate.key === key);
  if (view === undefined) throw new Error("no series " + key);
  return view;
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
  strictEqual(view.firstAt, 1000);
  strictEqual(view.lastAt, 5000);
  strictEqual(view.lastValue, 5);
  strictEqual(view.current, true);
  strictEqual(s.stats().samples, 3);
});

test("a series missing from a scrape gets a gap, not a zero", () => {
  const s = store();
  s.watch("a");
  ingest(s, scrape(family("a", "gauge", ["a 1"])), 1000);
  const report = ingest(s, scrape(family("b", "gauge", ["b 1"])), 2000);
  const view = s.list("a")[0]!;
  deepStrictEqual(view.window(0, 5000).values, [1, Number.NaN]);
  strictEqual(report.gaps, 1);
  strictEqual(view.lastAt, 1000);
  strictEqual(view.lastValue, 1);
  // The value is kept for the record, but it is no longer a current reading.
  strictEqual(view.current, false);
  strictEqual(view.stale, false);
  strictEqual(view.goneAt, null);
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
  // The family remembers that it lost a series, so its totals stop
  // being presented as totals.
  strictEqual(s.hasOverflowed("a"), true);
  strictEqual(s.hasOverflowed("b"), false);
  strictEqual(s.stats().overflowed, 1);
});

test("an old explicit timestamp is stale, not a current reading", () => {
  const s = store();
  s.watch("a");
  const report = ingest(s, "a 5 0\n", 100_000, { staleAfterMs: 30_000 });
  strictEqual(report.staleSkipped, 1);
  strictEqual(report.appended, 0);
  strictEqual(report.gaps, 0);
  // The series exists and stays, so a sum over its family knows that one
  // of its series has no current reading.
  strictEqual(s.list("a").length, 1);
  const stale = s.list("a")[0]!;
  strictEqual(stale.firstAt, 100_000);
  strictEqual(stale.stale, true);
  strictEqual(stale.current, false);
  strictEqual(stale.lastAt, null);
  strictEqual(stale.lastValue, null);
  ingest(s, "a 6 100000\n", 100_000, { staleAfterMs: 30_000 });
  const fresh = s.list("a")[0]!;
  strictEqual(fresh.stale, false);
  strictEqual(fresh.current, true);
  strictEqual(fresh.firstAt, 100_000);
  strictEqual(fresh.lastValue, 6);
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
  strictEqual(stats.gone, 0);
  strictEqual(stats.dropped, 0);
  ok(s.isWatched("a"));
});

test("a series absent past the gone limit is gone, is remembered, and can come back", () => {
  const s = store({ ttlMs: 3_600_000 });
  s.watch("a");
  const both = (second: number) =>
    scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" }), sampleLine("a", second, { e: "2" })]));
  const first = scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" })]));
  ingest(s, both(2), 0);
  const soon = ingest(s, first, 30_000);
  strictEqual(soon.gone, 0);
  strictEqual(viewOf(s, 'a{e="2"}').goneAt, null);
  strictEqual(viewOf(s, 'a{e="2"}').current, false);
  const later = ingest(s, first, 61_000);
  strictEqual(later.gone, 1);
  strictEqual(viewOf(s, 'a{e="2"}').goneAt, 61_000);
  strictEqual(s.droppedSince("a", 0), 1);
  strictEqual(s.stats().gone, 1);
  strictEqual(s.stats().dropped, 1);
  // The samples are kept until the time-to-live, so a trend can still
  // show where the series stopped.
  deepStrictEqual(viewOf(s, 'a{e="2"}').window(0, 61_000).values, [2, Number.NaN, Number.NaN]);
  ingest(s, both(5), 66_000);
  strictEqual(viewOf(s, 'a{e="2"}').goneAt, null);
  strictEqual(viewOf(s, 'a{e="2"}').current, true);
  strictEqual(s.droppedSince("a", 0), 0);
  strictEqual(s.droppedSince("b", 0), 0);
});

test("a series evicted while absent is still remembered as dropped", () => {
  const s = store({ ttlMs: 5000 });
  s.watch("a");
  ingest(s, scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" }), sampleLine("a", 2, { e: "2" })])), 0);
  const report = ingest(s, scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" })])), 6000, {
    staleAfterMs: 30_000,
    goneAfterMs: 1000,
  });
  strictEqual(report.gone, 1);
  strictEqual(report.evicted, 1);
  strictEqual(report.gaps, 0);
  deepStrictEqual(s.list("a").map((view) => view.key), ['a{e="1"}']);
  strictEqual(s.droppedSince("a", 0), 1);
  // The memory of it expires with the time-to-live.
  ingest(s, scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" })])), 12_000, {
    staleAfterMs: 30_000,
    goneAfterMs: 1000,
  });
  strictEqual(s.droppedSince("a", 0), 0);
});

test("an interruption at the last sample's own time still breaks the pair", () => {
  const s = store();
  s.watch("a");
  ingest(s, "a 1\n", 0);
  ingest(s, "a 5\n", 10_000);
  // The tab is hidden in the same millisecond as the last sample, so
  // there is no room for a marker between them.
  strictEqual(s.discontinue(10_000), 0);
  ingest(s, "a 9\n", 20_000);
  const window = s.list("a")[0]!.window(0, 20_000);
  deepStrictEqual(window.values, [1, 5, Number.NaN, 9]);
  deepStrictEqual(window.times, [0, 10_000, 20_000, 20_000]);
  // An interruption dated before the last sample is handled the same way.
  const t = store();
  t.watch("a");
  ingest(t, "a 1\n", 0);
  ingest(t, "a 5\n", 10_000);
  t.discontinue(5000);
  ingest(t, "a 9\n", 20_000);
  deepStrictEqual(t.list("a")[0]!.window(0, 20_000).values, [1, 5, Number.NaN, 9]);
});

test("a series seen only with stale samples expires and is remembered as dropped", () => {
  const s = store({ ttlMs: 5000 });
  s.watch("a");
  // Every sample carries a timestamp far older than the scrape.
  ingest(s, "a 5 0\n", 100_000, { staleAfterMs: 30_000 });
  ingest(s, "a 6 0\n", 102_000, { staleAfterMs: 30_000 });
  strictEqual(s.list("a").length, 1);
  strictEqual(s.droppedSince("a", 0), 0);
  // The next scrape does not carry it: it is dropped, and remembered
  // rather than forgotten.
  const report = ingest(s, "b 1\n", 108_000, { staleAfterMs: 30_000 });
  strictEqual(report.evicted, 1);
  strictEqual(s.list("a").length, 0);
  strictEqual(s.droppedSince("a", 0), 1);
  // The memory of it expires in turn.
  ingest(s, "b 1\n", 120_000, { staleAfterMs: 30_000 });
  strictEqual(s.droppedSince("a", 0), 0);
});

test("a series that was fresh and then keeps publishing stale timestamps stays known", () => {
  const s = store({ ttlMs: 3_600_000 });
  s.watch("a");
  ingest(s, scrape(family("a", "gauge", ["a 1"])), 0);
  ingest(s, scrape(family("a", "gauge", ["a 2"])), 10_000);
  // From here the server keeps publishing the series with a timestamp
  // far older than the scrape that carried it.
  for (const at of [40_000, 50_000, 80_000, 200_000]) {
    ingest(s, scrape(family("a", "gauge", ["a 3 0"])), at);
  }
  const view = viewOf(s, "a");
  strictEqual(view.current, false);
  strictEqual(view.stale, true);
  strictEqual(view.goneAt, null);
  strictEqual(s.droppedSince("a", 0), 0);
  // The first scrape that leaves it out does not make it gone: it was
  // carried by the scrape before.
  ingest(s, scrape(family("b", "gauge", ["b 1"])), 210_000);
  strictEqual(viewOf(s, "a").goneAt, null);
  // Once it has been absent for longer than the limit, it is gone.
  ingest(s, scrape(family("b", "gauge", ["b 1"])), 270_000);
  strictEqual(viewOf(s, "a").goneAt, 270_000);
});

test("a series judged gone that is published again with stale timestamps is known without a current reading", () => {
  const s = store({ ttlMs: 3_600_000 });
  s.watch("a");
  ingest(s, "a 1\n", 0);
  ingest(s, "b 1\n", 70_000);
  strictEqual(viewOf(s, "a").goneAt, 70_000);
  strictEqual(s.droppedSince("a", 0), 1);
  // The server publishes it again, with a timestamp too old to use.
  ingest(s, "a 2 0\n", 80_000);
  const view = viewOf(s, "a");
  strictEqual(view.goneAt, null);
  strictEqual(view.current, false);
  strictEqual(view.stale, true);
  strictEqual(s.droppedSince("a", 0), 0);
  // The times at which it was missing still have no reading.
  deepStrictEqual(view.window(0, 80_000).values, [1, Number.NaN, Number.NaN]);
});

test("a series that returns after being evicted is known from when it was first seen", () => {
  const limits = { staleAfterMs: 30_000, goneAfterMs: 1000 };
  const s = store({ ttlMs: 5_000 });
  s.watch("a");
  ingest(s, "a 1\n", 0);
  ingest(s, "b 1\n", 6_000, limits);
  strictEqual(s.droppedSince("a", 0), 1);
  // It is seen again, with a usable sample.
  ingest(s, "a 2\n", 20_000);
  strictEqual(viewOf(s, "a").firstAt, 0);
  strictEqual(s.droppedSince("a", 0), 0);
  // The same holds for a return with a timestamp too old to use.
  const t = store({ ttlMs: 5_000 });
  t.watch("a");
  ingest(t, "a 1\n", 0);
  ingest(t, "b 1\n", 6_000, limits);
  // (A short staleness limit, so that the returning sample counts as too
  // old, and a return while the memory of the series still lasts.)
  ingest(t, "a 2 0\n", 10_000, { staleAfterMs: 1_000 });
  strictEqual(viewOf(t, "a").firstAt, 0);
  strictEqual(viewOf(t, "a").current, false);
});

test("a series published again after being gone keeps the interval it was gone for", () => {
  const s = store({ ttlMs: 3_600_000 });
  s.watch("a");
  ingest(s, "a 1\n", 0);
  ingest(s, "b 1\n", 70_000);
  strictEqual(viewOf(s, "a").goneAt, 70_000);
  deepStrictEqual(viewOf(s, "a").goneSpans, [{ from: 70_000, to: null }]);
  ingest(s, "a 2 0\n", 80_000);
  strictEqual(viewOf(s, "a").goneAt, null);
  deepStrictEqual(viewOf(s, "a").goneSpans, [{ from: 70_000, to: 80_000 }]);
});

test("a dropped record the cap discards makes its family's coverage unknown", () => {
  const s = store({ ttlMs: 5_000, maxSeries: 2 });
  s.watch("a");
  const limits = { staleAfterMs: 30_000, goneAfterMs: 1_000 };
  const two = () => family("a", "gauge", [sampleLine("a", 1, { e: "x1" }), sampleLine("a", 2, { e: "x2" })]);
  ingest(s, scrape(two()), 0);
  // Both are judged gone, then evicted; two records are remembered.
  ingest(s, "b 1\n", 4_000, limits);
  ingest(s, "b 1\n", 6_000, limits);
  strictEqual(s.droppedSince("a", 0), 2);
  strictEqual(s.hasOverflowed("a"), false);
  // A third series is judged gone. The memory of one of the first two no
  // longer fits, and the family can no longer say what it covers.
  ingest(s, scrape(family("a", "gauge", [sampleLine("a", 3, { e: "y1" })])), 6_000, limits);
  ingest(s, "b 1\n", 8_000, limits);
  strictEqual(s.hasOverflowed("a"), true);
});

test("a series seen only with stale samples is judged gone once it stops being published", () => {
  const s = store({ ttlMs: 3_600_000 });
  s.watch("a");
  // Every sample carries a timestamp far older than the scrape.
  ingest(s, "a 5 0\n", 100_000);
  strictEqual(viewOf(s, "a").goneAt, null);
  // It is left out for longer than the gone limit.
  ingest(s, "b 1\n", 170_000);
  strictEqual(viewOf(s, "a").goneAt, 170_000);
  // It is remembered as dropped from when it stopped appearing, not
  // from when its record would have been evicted.
  deepStrictEqual(s.droppedLabels("a", 0).map((entry) => entry.at), [170_000]);
});

test("a series seen only with stale samples stays known while it is published", () => {
  const s = store({ ttlMs: 3_600_000 });
  s.watch("a");
  // Published with stale timestamps for far longer than the gone limit.
  for (const at of [100_000, 140_000, 180_000, 220_000]) ingest(s, "a 5 0\n", at);
  const view = viewOf(s, "a");
  strictEqual(view.current, false);
  strictEqual(view.stale, true);
  strictEqual(view.goneAt, null);
  strictEqual(s.droppedSince("a", 0), 0);
  // Left out for longer than the limit: gone, and remembered as dropped.
  ingest(s, "b 1\n", 290_000);
  strictEqual(viewOf(s, "a").goneAt, 290_000);
  strictEqual(s.droppedSince("a", 0), 1);
  // Published again, still stale: known again, without a current reading.
  ingest(s, "a 6 0\n", 300_000);
  const back = viewOf(s, "a");
  strictEqual(back.goneAt, null);
  strictEqual(back.current, false);
  strictEqual(back.stale, true);
  strictEqual(s.droppedSince("a", 0), 0);
});

test("two samples further apart than the pair limit do not form a pair", () => {
  const s = store();
  s.watch("a");
  ingest(s, "a 1\n", 0);
  const report = ingest(s, "a 5\n", 40_000, { staleAfterMs: 30_000, maxPairMs: 30_000 });
  strictEqual(report.discontinuities, 1);
  deepStrictEqual(s.list("a")[0]!.window(0, 40_000).times, [0, 30_000, 40_000]);
  deepStrictEqual(s.list("a")[0]!.window(0, 40_000).values, [1, Number.NaN, 5]);
  // A silence within the limit keeps the pair.
  const t = store();
  t.watch("a");
  ingest(t, "a 1\n", 0);
  strictEqual(ingest(t, "a 5\n", 20_000, { staleAfterMs: 30_000, maxPairMs: 30_000 }).discontinuities, 0);
});

test("discontinue marks every series absent and breaks the next pair", () => {
  const s = store();
  s.watch("a");
  ingest(s, scrape(family("a", "gauge", [sampleLine("a", 1, { e: "1" }), sampleLine("a", 2, { e: "2" })])), 0);
  strictEqual(s.discontinue(10_000), 2);
  strictEqual(s.list("a").every((view) => !view.current), true);
  strictEqual(s.discontinue(10_000), 0);
  ingest(s, scrape(family("a", "gauge", [sampleLine("a", 3, { e: "1" }), sampleLine("a", 4, { e: "2" })])), 20_000);
  deepStrictEqual(viewOf(s, 'a{e="1"}').window(0, 20_000).values, [1, Number.NaN, 3]);
  strictEqual(viewOf(s, 'a{e="1"}').current, true);
});
