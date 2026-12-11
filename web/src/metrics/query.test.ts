import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import { parseExposition } from "./parse.js";
import {
  counterRate,
  downsample,
  gaugePoints,
  histogramMean,
  histogramQuantile,
  latestEach,
  latestSum,
  quantileFromBuckets,
  ratePoints,
  seriesDelta,
  type ReadContext,
} from "./query.js";
import { SeriesStore } from "./store.js";
import { family, sampleLine, scrape } from "./test-support.js";

const CTX: ReadContext = { nowMs: 10_000, staleAfterMs: 30_000 };

/** A read context whose clock is at the end of the window. */
const at = (nowMs: number): ReadContext => ({ nowMs, staleAfterMs: 30_000 });

function store(overrides: Partial<{ ttlMs: number; maxSeries: number }> = {}): SeriesStore {
  const s = new SeriesStore({ capacity: 64, ttlMs: 3_600_000, maxSeries: 64, ...overrides });
  for (const name of ["c", "g", "h", "p", "s", "u", "u_total"]) s.watch(name);
  return s;
}

function feed(s: SeriesStore, text: string, at: number): void {
  s.ingest(parseExposition(text), at, { staleAfterMs: 30_000 });
}

function perEngine(name: string, type: string, values: Record<string, number>): string {
  return family(
    name,
    type,
    Object.entries(values).map(([e, value]) => sampleLine(name, value, { e }))
  );
}

test("a gauge total has no value at times when an owner known from another family is uncovered", () => {
  const s = store();
  // The second engine reports the other family from the start and this
  // one only later.
  feed(s, scrape(perEngine("g", "gauge", { "1": 2 }), perEngine("p", "gauge", { "1": 5, "2": 1 })), 0);
  feed(s, scrape(perEngine("g", "gauge", { "1": 2, "2": 3 }), perEngine("p", "gauge", { "1": 5, "2": 1 })), 10_000);
  const rule = { label: "e", alsoKnown: ["p"] };
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 10_000, 8, "sum", rule), { times: [0, 10_000], values: [null, 5] });
  // Without the rule the first total is the one engine's alone.
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 10_000, 8, "sum"), { times: [0, 10_000], values: [2, 5] });
});

test("a gauge total has no value while a series it had seen is gone", () => {
  const s = store();
  feed(s, scrape(perEngine("g", "gauge", { "1": 2, "2": 3 })), 10_000);
  feed(s, scrape(perEngine("g", "gauge", { "1": 2 })), 15_000);
  feed(s, scrape(perEngine("g", "gauge", { "1": 2 })), 80_000);
  // The second series is judged gone at 80 s; the total over the
  // remaining series alone is not plotted there. (The store's gap
  // marker at 45 s is a time without a reading.)
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 80_000, 8, "sum", { label: "e", alsoKnown: [] }), {
    times: [10_000, 15_000, 45_000, 80_000],
    values: [5, null, null, null],
  });
  // Without a rule the figure at 80 s is the remaining series' alone.
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 80_000, 8, "sum").values, [5, null, null, 2]);
});

test("a series without the owner label is its own owner", () => {
  const s = store();
  feed(s, scrape(family("g", "gauge", ["g 5"])), 10_000);
  feed(s, scrape(family("p", "gauge", ["p 1"])), 15_000);
  feed(s, scrape(family("p", "gauge", ["p 1"])), 80_000);
  // The unlabelled series is judged gone at 80 s; its own value alone
  // is not a total there.
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 80_000, 8, "sum", { label: "e", alsoKnown: [] }).values, [5, null, null]);
});

test("an owner remembered only as dropped still has to be covered", () => {
  const s = store({ ttlMs: 60_000 });
  // The second engine reports the other family early and then stops; its
  // record is evicted and only the memory of it remains.
  feed(s, scrape(perEngine("g", "gauge", { "1": 2 }), perEngine("p", "gauge", { "1": 5, "2": 1 })), 0);
  feed(s, scrape(perEngine("g", "gauge", { "1": 2 }), perEngine("p", "gauge", { "1": 5, "2": 1 })), 10_000);
  feed(s, scrape(perEngine("g", "gauge", { "1": 2 }), perEngine("p", "gauge", { "1": 5 })), 80_000);
  feed(s, scrape(perEngine("g", "gauge", { "1": 2 }), perEngine("p", "gauge", { "1": 5 })), 110_000);
  strictEqual(s.droppedSince("p", 0), 1);
  const rule = { label: "e", alsoKnown: ["p"] };
  // The engine was seen from the start and is still remembered, so no
  // time has a total.
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 110_000, 8, "sum", rule).values, [null, null, null, null, null]);
});

test("an evicted series without the owner label still has to be covered", () => {
  const s = store({ ttlMs: 60_000 });
  const two = (second: number) => family("g", "gauge", [sampleLine("g", 2, { k: "1" }), sampleLine("g", second, { k: "2" })]);
  const one = () => family("g", "gauge", [sampleLine("g", 2, { k: "1" })]);
  feed(s, scrape(two(3)), 10_000);
  feed(s, scrape(one()), 15_000);
  feed(s, scrape(one()), 80_000);
  feed(s, scrape(one()), 110_000);
  strictEqual(s.droppedSince("g", 0), 1);
  // The second series is evicted by now and only remembered; the first
  // one's value alone is not a total at any time.
  const values = gaugePoints(s, "g", {}, 0, 110_000, 8, "sum", { label: "e", alsoKnown: [] }).values;
  ok(values.length >= 3);
  ok(values.every((value) => value === null));
});

test("a series published again after being gone does not change the points of its absence", () => {
  const s = store();
  // Two series of one owner; the second keeps reporting while the first
  // is gone, so the owner is covered all the same.
  const a = (value: number, timestampMs?: number) => sampleLine("g", value, { e: "1", m: "a" }, timestampMs);
  const b = (value: number) => sampleLine("g", value, { e: "1", m: "b" });
  const rule = { label: "e", alsoKnown: [] };
  feed(s, scrape(family("g", "gauge", [a(1), b(2)])), 10_000);
  feed(s, scrape(family("g", "gauge", [b(2)])), 15_000);
  feed(s, scrape(family("g", "gauge", [b(2)])), 80_000);
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 80_000, 8, "sum", rule).values, [3, null, null, 2]);
  // The first series is published again with a timestamp too old to use.
  feed(s, scrape(family("g", "gauge", [a(9, 0), b(2)])), 90_000);
  // The time at which it was gone keeps its total; the time of its
  // return has none, because it has no current reading.
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 90_000, 8, "sum", rule).values, [3, null, null, 2, null]);
});

test("many absences do not change an earlier point of an absence", () => {
  const s = store();
  // Two series of one owner; the second keeps reporting while the first
  // is gone, so the owner is covered all the same.
  const a = (value: number) => sampleLine("g", value, { e: "1", m: "a" });
  const b = (value: number) => sampleLine("g", value, { e: "1", m: "b" });
  const feedAt = (at: number, withA: boolean) =>
    s.ingest(parseExposition(scrape(family("g", "gauge", withA ? [a(1), b(2)] : [b(2)]))), at, {
      staleAfterMs: 30_000,
      goneAfterMs: 1_000,
    });
  for (let cycle = 0; cycle < 10; cycle++) {
    feedAt(cycle * 4_000, true);
    feedAt(cycle * 4_000 + 2_000, false);
  }
  feedAt(40_000, true);
  // Ten absences later, the point of the first one is still the total it
  // was: 3 jobs when both reported, 2 when only the second did.
  const expected = Array.from({ length: 21 }, (_, i) => (i % 2 === 0 ? 3 : 2));
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 40_000, 64, "sum", { label: "e", alsoKnown: [] }).values, expected);
});

test("a bare series key does not stand for a named owner", () => {
  const s = store();
  // The unlabelled series has the key `g`; the labelled one has an owner
  // spelled the same way.
  const bare = (value: number) => "g " + value;
  const named = (value: number) => sampleLine("g", value, { e: "g" });
  feed(s, scrape(family("g", "gauge", [bare(1), named(2)])), 10_000);
  feed(s, scrape(family("g", "gauge", [named(2)])), 15_000);
  feed(s, scrape(family("g", "gauge", [named(2)])), 80_000);
  // The unlabelled series is gone at 80 s, and the labelled one does not
  // cover it.
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 80_000, 8, "sum", { label: "e", alsoKnown: [] }).values, [3, null, null, null]);
});

test("an over-capacity counter says so even when no series is left", () => {
  const s = store({ maxSeries: 1 });
  feed(s, scrape(perEngine("c", "counter", { "1": 0, "2": 0 })), 1000);
  // The next series takes the only place, so the counter family has no
  // series left and has lost track of what it held.
  feed(s, "p 1\n", 2000);
  strictEqual(s.list("c").length, 0);
  const reading = counterRate(s, "c", {}, 0, 2000, at(2000));
  strictEqual(reading.perSecond, null);
  strictEqual(reading.reason, "overflow");
});

test("a rate total has no value at times when an owner known from another family is uncovered", () => {
  const s = store();
  // Only the first engine reports this counter; the other family shows
  // that the second engine exists.
  feed(s, scrape(perEngine("c", "counter", { "1": 0 }), perEngine("p", "counter", { "1": 0, "2": 0 })), 0);
  feed(s, scrape(perEngine("c", "counter", { "1": 10 }), perEngine("p", "counter", { "1": 0, "2": 0 })), 10_000);
  const rule = { label: "e", alsoKnown: ["p"] };
  deepStrictEqual(ratePoints(s, "c", {}, 0, 10_000, 8, rule), { times: [0, 10_000], values: [null, null] });
  deepStrictEqual(ratePoints(s, "c", {}, 0, 10_000, 8), { times: [0, 10_000], values: [null, 1] });
});

test("latestSum adds current series and is unknown when one is absent", () => {
  const s = store();
  feed(s, scrape(perEngine("g", "gauge", { "1": 2, "2": 3 })), 9000);
  deepStrictEqual(latestSum(s, "g", {}, CTX), { value: 5, series: 2, absent: 0, at: 9000, dropped: 0, overflow: false });
  deepStrictEqual(latestSum(s, "g", { match: { e: "2" } }, CTX), {
    value: 3,
    series: 1,
    absent: 0,
    at: 9000,
    dropped: 0,
    overflow: false,
  });
  // e2 stops reporting; the all-engine total is unknown, not 4.
  feed(s, scrape(perEngine("g", "gauge", { "1": 4 })), 39_000);
  deepStrictEqual(latestSum(s, "g", {}, { nowMs: 40_000, staleAfterMs: 30_000 }), {
    value: null,
    series: 1,
    absent: 1,
    at: 39_000,
    dropped: 0,
    overflow: false,
  });
  // Past the gone limit e2 leaves the sum, and the reading says one left.
  feed(s, scrape(perEngine("g", "gauge", { "1": 5 })), 70_000);
  deepStrictEqual(latestSum(s, "g", {}, { nowMs: 70_000, staleAfterMs: 30_000 }), {
    value: 5,
    series: 1,
    absent: 0,
    at: 70_000,
    dropped: 1,
    overflow: false,
  });
});

test("latestSum leaves out samples older than the staleness limit", () => {
  const s = store();
  feed(s, scrape(perEngine("g", "gauge", { "1": 2, "2": 4 })), 1000);
  strictEqual(latestSum(s, "g", {}, { nowMs: 40_000, staleAfterMs: 30_000 }).value, null);
  strictEqual(latestSum(s, "g", {}, { nowMs: 40_000, staleAfterMs: 60_000 }).value, 6);
});

test("a mutable state label can be ignored when matching", () => {
  const s = store();
  feed(s, scrape(family("g", "gauge", [sampleLine("g", 1, { e: "1", state: "ready" }), sampleLine("g", 0, { e: "1", state: "busy" })])), 9000);
  strictEqual(latestSum(s, "g", { match: { e: "1" }, ignore: ["state"] }, CTX).value, 1);
  strictEqual(latestSum(s, "g", { match: { e: "1" } }, CTX).value, 1);
  strictEqual(latestSum(s, "g", { match: { e: "1", state: "busy" } }, CTX).value, 0);
});

test("seriesDelta treats a decrease as a reset and a gap as a break", () => {
  const s = store();
  for (const [at, value] of [[0, 100], [5000, 150], [10_000, 40], [15_000, 90]] as const) {
    feed(s, scrape(family("c", "counter", ["c " + value])), at);
  }
  const reset = seriesDelta(s.list("c")[0]!, 0, 20_000);
  strictEqual(reset.total, 140);
  strictEqual(reset.resets, 1);
  strictEqual(reset.pairs, 3);
  strictEqual(reset.coveredMs, 15_000);
  strictEqual(reset.lastPairAt, 15_000);
  strictEqual(reset.baselines, 1);

  // The counter is missing at 5 s, so the sample at 10 s is a new baseline.
  const gapped = store();
  feed(gapped, scrape(family("c", "counter", ["c 100"])), 0);
  feed(gapped, scrape(family("g", "gauge", ["g 1"])), 5000);
  feed(gapped, scrape(family("c", "counter", ["c 200"])), 10_000);
  const broken = seriesDelta(gapped.list("c")[0]!, 0, 20_000);
  strictEqual(broken.total, 0);
  strictEqual(broken.pairs, 0);
  strictEqual(broken.coveredMs, 0);
  strictEqual(broken.lastPairAt, null);
  strictEqual(broken.baselines, 2);
  strictEqual(broken.present, 2);
});

test("counterRate sums per-engine rates and reports resets", () => {
  const s = store();
  for (const at of [0, 10_000]) {
    feed(s, scrape(perEngine("c", "counter", at === 0 ? { "1": 0, "2": 0 } : { "1": 10, "2": 30 })), at);
  }
  const reading = counterRate(s, "c", {}, 0, 10_000, CTX);
  strictEqual(reading.perSecond, 4);
  strictEqual(reading.total, 40);
  strictEqual(reading.series, 2);
  strictEqual(reading.contributing, 2);
  strictEqual(reading.resets, 0);
  strictEqual(reading.coveredMs, 10_000);
  strictEqual(reading.dropped, 0);
  strictEqual(reading.reason, null);
  strictEqual(counterRate(s, "c", { match: { e: "1" } }, 0, 10_000, CTX).perSecond, 1);
});

test("counterRate is null when a series has no current reading", () => {
  const s = store();
  feed(s, scrape(perEngine("c", "counter", { "1": 0, "2": 0 })), 0);
  feed(s, scrape(perEngine("c", "counter", { "1": 10 })), 10_000);
  const reading = counterRate(s, "c", {}, 0, 10_000, CTX);
  strictEqual(reading.perSecond, null);
  strictEqual(reading.reason, "incomplete");
  strictEqual(reading.contributing, 1);
});

test("counterRate is incomplete while a series is absent and resumes when it is gone", () => {
  const s = store();
  feed(s, scrape(perEngine("c", "counter", { "1": 0, "2": 5 })), 0);
  feed(s, scrape(perEngine("c", "counter", { "1": 0 })), 5000);
  feed(s, scrape(perEngine("c", "counter", { "1": 10 })), 10_000);
  // e2 has no sample in the window and none at the latest scrape.
  const reading = counterRate(s, "c", {}, 5000, 10_000, CTX);
  strictEqual(reading.perSecond, null);
  strictEqual(reading.reason, "incomplete");
  strictEqual(reading.series, 2);
  strictEqual(reading.contributing, 1);
  // Past the gone limit e2 no longer blocks the sum, and the drop is named.
  feed(s, scrape(perEngine("c", "counter", { "1": 10 })), 60_000);
  feed(s, scrape(perEngine("c", "counter", { "1": 20 })), 70_000);
  const after = counterRate(s, "c", {}, 60_000, 70_000, { nowMs: 70_000, staleAfterMs: 30_000 });
  strictEqual(after.perSecond, 1);
  strictEqual(after.reason, null);
  strictEqual(after.dropped, 1);
});

test("counterRate refuses gauges and names absent families", () => {
  const s = store();
  feed(s, scrape(family("g", "gauge", ["g 1"]), family("u_total", "untyped", ["u_total 1"])), 0);
  strictEqual(counterRate(s, "g", {}, 0, 10_000, CTX).reason, "not_counter");
  // An untyped `_total` name is a counter by convention; one sample is not a rate.
  strictEqual(counterRate(s, "u_total", {}, 0, 10_000, CTX).reason, "insufficient");
  strictEqual(counterRate(s, "missing", {}, 0, 10_000, CTX).reason, "absent");
});

test("counterRate waits for a second sample", () => {
  const s = store();
  feed(s, scrape(perEngine("c", "counter", { "1": 0 })), 9000);
  const reading = counterRate(s, "c", {}, 0, 10_000, CTX);
  strictEqual(reading.perSecond, null);
  strictEqual(reading.reason, "insufficient");
});

test("counterRate counts a reset and keeps the rate", () => {
  const s = store();
  for (const [at, value] of [[0, 100], [5000, 150], [10_000, 40], [15_000, 90]] as const) {
    feed(s, scrape(family("c", "counter", ["c " + value])), at);
  }
  const reading = counterRate(s, "c", {}, 0, 15_000, { nowMs: 15_000, staleAfterMs: 30_000 });
  ok(reading.perSecond !== null && Math.abs(reading.perSecond - 140 / 15) < 1e-9);
  strictEqual(reading.resets, 1);
});

test("counterRate divides each series by the time its own pairs cover", () => {
  const s = store();
  feed(s, scrape(perEngine("c", "counter", { "1": 0 })), 0);
  feed(s, scrape(perEngine("c", "counter", { "1": 5, "2": 0 })), 5000);
  feed(s, scrape(perEngine("c", "counter", { "1": 10, "2": 10 })), 10_000);
  const reading = counterRate(s, "c", {}, 0, 10_000, CTX);
  // e1: 10 over 10 s; e2 joined at 5 s: 10 over 5 s. Dividing the 20
  // total by e1's 10 s span would have read 2.
  strictEqual(reading.perSecond, 3);
  strictEqual(reading.coveredMs, 5000);
  strictEqual(reading.reason, null);
});

test("ratePoints gives per-interval rates and holes at gaps", () => {
  const s = store();
  feed(s, scrape(perEngine("c", "counter", { "1": 0, "2": 0 })), 0);
  feed(s, scrape(perEngine("c", "counter", { "1": 10, "2": 30 })), 10_000);
  feed(s, scrape(perEngine("c", "counter", { "1": 20 })), 20_000);
  feed(s, scrape(perEngine("c", "counter", { "1": 30, "2": 60 })), 30_000);
  const points = ratePoints(s, "c", {}, 0, 30_000, 100);
  // The first sample is a baseline, so there is no rate at 0. The second
  // engine is missing at 20 s and needs a sample at 30 s to re-establish
  // a baseline, so both times are holes.
  deepStrictEqual(points.times, [0, 10_000, 20_000, 30_000]);
  deepStrictEqual(points.values, [null, 4, null, null]);
});

test("a rate trend does not bridge an interruption", () => {
  const one = (value: number) => scrape(family("c", "counter", ["c " + value]));
  const s = store();
  feed(s, one(0), 0);
  feed(s, one(10), 10_000);
  // The scrape at 20 s did not carry the counter; the sample at 30 s is
  // a new baseline.
  feed(s, scrape(family("u", "gauge", ["u 1"])), 20_000);
  feed(s, one(30), 30_000);
  deepStrictEqual(ratePoints(s, "c", {}, 0, 30_000, 100), {
    times: [0, 10_000, 20_000, 30_000],
    values: [null, 1, null, null],
  });
  // The same hole appears when polling itself was interrupted.
  const t = store();
  feed(t, one(0), 0);
  feed(t, one(10), 10_000);
  t.discontinue(20_000);
  feed(t, one(30), 30_000);
  deepStrictEqual(ratePoints(t, "c", {}, 0, 30_000, 100).values, [null, 1, null, null]);
});

test("a series seen only with stale samples still blocks the total", () => {
  const s = store();
  // The second engine's only sample carries a timestamp far older than
  // the scrape that carried it.
  feed(s, scrape(perEngine("g", "gauge", { "1": 2 }), sampleLine("g", 3, { e: "2" }, 0)), 100_000);
  const sum = latestSum(s, "g", {}, { nowMs: 100_000, staleAfterMs: 30_000 });
  strictEqual(sum.value, null);
  strictEqual(sum.series, 1);
  strictEqual(sum.absent, 1);
});

test("a family that outgrew the series cap has no total", () => {
  const s = new SeriesStore({ capacity: 64, ttlMs: 3_600_000, maxSeries: 2 });
  s.watch("g");
  s.watch("c");
  feed(s, scrape(perEngine("g", "gauge", { "1": 1, "2": 2 })), 0);
  feed(s, scrape(perEngine("g", "gauge", { "1": 1, "2": 2, "3": 3 })), 10_000);
  strictEqual(s.hasOverflowed("g"), true);
  strictEqual(s.hasOverflowed("c"), false);
  const sum = latestSum(s, "g", {}, CTX);
  strictEqual(sum.value, null);
  strictEqual(sum.overflow, true);
  strictEqual(counterRate(s, "g", {}, 0, 10_000, CTX).reason, "overflow");
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 10_000, 100, "sum"), { times: [], values: [] });
  deepStrictEqual(ratePoints(s, "g", {}, 0, 10_000, 100), { times: [], values: [] });
  // A family that fits is unaffected.
  feed(s, scrape(perEngine("c", "counter", { "1": 0 })), 0);
  feed(s, scrape(perEngine("c", "counter", { "1": 10 })), 10_000);
  const rate = counterRate(s, "c", {}, 0, 10_000, CTX);
  strictEqual(rate.perSecond, 1);
  strictEqual(rate.reason, null);
});

test("gaugePoints reduces across series and leaves incomplete times null", () => {
  const s = store();
  feed(s, scrape(perEngine("g", "gauge", { "1": 2, "2": 5 })), 0);
  feed(s, scrape(perEngine("g", "gauge", { "1": 3 })), 10_000);
  // At 10 s the second engine is missing: 3 alone is not the total.
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 10_000, 100, "sum").values, [7, null]);
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 10_000, 100, "max").values, [5, null]);
  deepStrictEqual(gaugePoints(s, "g", { match: { e: "2" } }, 0, 10_000, 100).values, [5, null]);
});

test("a gauge trend breaks at an interruption that shares the returning sample's time", () => {
  const s = store();
  feed(s, scrape(family("g", "gauge", ["g 1"])), 0);
  feed(s, scrape(family("g", "gauge", ["g 5"])), 10_000);
  // The interruption falls on the last sample's own time, so its marker
  // is placed at the returning sample: the reading stays, and the line
  // breaks before it.
  s.discontinue(10_000);
  feed(s, scrape(family("g", "gauge", ["g 9"])), 20_000);
  deepStrictEqual(gaugePoints(s, "g", {}, 0, 20_000, 100, "sum"), {
    times: [0, 10_000, 20_000, 20_000],
    values: [1, 5, null, 9],
  });
});

test("downsample buckets by time and keeps a hole a hole", () => {
  const points = (times: number[], values: (number | null)[]) => ({ times, values });
  // Two spans of 5 s.
  deepStrictEqual(downsample(points([0, 1000, 5000, 6000], [1, 2, 3, 4]), 0, 10_000, 2), {
    times: [2500, 7500],
    values: [1.5, 3.5],
  });
  deepStrictEqual(downsample(points([0, 1000, 5000, 6000], [1, null, null, 4]), 0, 10_000, 2).values, [null, null]);
  // A span with no reading at all is a hole, so a silence keeps its width.
  deepStrictEqual(
    downsample(points([0, 1000, 9000, 9500, 9600, 9700], [1, 2, 3, 4, 5, 6]), 0, 10_000, 4).values,
    [1.5, null, null, 4.5]
  );
  deepStrictEqual(downsample(points([0, 1000, 5000, 6000], [null, null, null, null]), 0, 10_000, 2).values, [null, null]);
  // Fewer points than spans: nothing is bucketed.
  deepStrictEqual(downsample(points([0, 1000], [1, 2]), 0, 10_000, 5), { times: [0, 1000], values: [1, 2] });
});

test("quantileFromBuckets follows Prometheus interpolation", () => {
  const buckets = [
    { le: 1, count: 10 },
    { le: 2, count: 20 },
    { le: Number.POSITIVE_INFINITY, count: 30 },
  ];
  strictEqual(quantileFromBuckets(0.5, buckets), 1.5);
  strictEqual(quantileFromBuckets(0.2, buckets), 0.6);
  strictEqual(quantileFromBuckets(0.9, buckets), 2);
  ok(Number.isNaN(quantileFromBuckets(0.5, [{ le: 1, count: 1 }])));
  ok(Number.isNaN(quantileFromBuckets(0.5, [{ le: 1, count: 0 }, { le: 2, count: 0 }, { le: Number.POSITIVE_INFINITY, count: 0 }])));
  // Without the +Inf bucket the total is unknown.
  ok(Number.isNaN(quantileFromBuckets(0.5, [{ le: 1, count: 10 }, { le: 2, count: 20 }])));
  strictEqual(
    quantileFromBuckets(0.4, [
      { le: -1, count: 5 },
      { le: 0, count: 10 },
      { le: Number.POSITIVE_INFINITY, count: 10 },
    ]),
    -1
  );
});

function histogramText(at: number, engine: string, buckets: number[]): string {
  const bounds = ["1", "2", "+Inf"];
  return family(
    "h",
    "histogram",
    [
      ...bounds.map((le, i) => sampleLine("h_bucket", at === 0 ? 0 : buckets[i]!, { engine, le })),
      sampleLine("h_sum", at === 0 ? 0 : buckets[2]!, { engine }),
      sampleLine("h_count", at === 0 ? 0 : buckets[2]!, { engine }),
    ]
  );
}

test("histogramQuantile sums bucket increases across engines before interpolating", () => {
  const s = store();
  feed(s, scrape(histogramText(0, "1", [0, 0, 0]), histogramText(0, "2", [0, 0, 0])), 0);
  feed(s, scrape(histogramText(10_000, "1", [10, 20, 30]), histogramText(10_000, "2", [5, 5, 5])), 10_000);
  const median = histogramQuantile(s, "h", {}, 0.5, 0, 10_000, at(10_000));
  strictEqual(median.value, 1.25);
  strictEqual(median.observations, 35);
  strictEqual(median.buckets, 3);
  strictEqual(median.reason, null);
  const one = histogramQuantile(s, "h", { match: { engine: "1" } }, 0.5, 0, 10_000, at(10_000));
  strictEqual(one.value, 1.5);
  const mean = histogramMean(s, "h", {}, 0, 10_000, at(10_000));
  strictEqual(mean.mean, 1);
  strictEqual(mean.observations, 35);
});

test("histogram readings refuse incomplete windows and non-histograms", () => {
  const s = store();
  feed(s, scrape(histogramText(0, "1", [0, 0, 0])), 0);
  strictEqual(histogramQuantile(s, "h", {}, 0.5, 0, 10_000, at(10_000)).reason, "incomplete");
  feed(s, scrape(histogramText(10_000, "1", [10, 20, 30])), 10_000);
  feed(s, scrape(family("s", "summary", [sampleLine("s_bucket", 1, { le: "1" })])), 10_000);
  strictEqual(histogramQuantile(s, "s", {}, 0.5, 0, 10_000, at(10_000)).reason, "not_histogram");
  strictEqual(histogramQuantile(s, "missing", {}, 0.5, 0, 10_000, at(10_000)).reason, "absent");
});

test("a histogram without a +Inf bucket has no quantile", () => {
  const s = store();
  const text = (at: number, values: number[]) =>
    family(
      "h",
      "histogram",
      ["1", "2"].map((le, i) => sampleLine("h_bucket", at === 0 ? 0 : values[i]!, { le }))
    );
  feed(s, scrape(text(0, [0, 0])), 0);
  feed(s, scrape(text(10_000, [10, 20])), 10_000);
  const reading = histogramQuantile(s, "h", {}, 0.5, 0, 10_000, at(10_000));
  strictEqual(reading.value, null);
  strictEqual(reading.reason, "no_inf_bucket");
  strictEqual(reading.buckets, 2);
});

test("a quantile needs every bucket current and the same bounds from every engine", () => {
  // A bucket that is missing from the newest scrape is not in the window,
  // even though its own last pair would otherwise reach the window end.
  const t = store();
  const three = (at: number, values: number[]) =>
    family(
      "h",
      "histogram",
      ["1", "2", "+Inf"].map((le, i) => sampleLine("h_bucket", at === 0 ? 0 : values[i]!, { engine: "1", le }))
    );
  const withoutTwo = (at: number, values: number[]) =>
    family(
      "h",
      "histogram",
      ["1", "+Inf"].map((le, i) => sampleLine("h_bucket", at === 0 ? 0 : values[i]!, { engine: "1", le }))
    );
  feed(t, scrape(three(0, [0, 0, 0])), 0);
  feed(t, scrape(withoutTwo(10_000, [10, 30])), 10_000);
  strictEqual(histogramQuantile(t, "h", {}, 0.5, 0, 10_000, at(10_000)).reason, "incomplete");

  // Engines that report different bounds describe different populations.
  const u = store();
  const engine1 = (at: number, values: number[]) =>
    family(
      "h",
      "histogram",
      ["1", "2", "+Inf"].map((le, i) => sampleLine("h_bucket", at === 0 ? 0 : values[i]!, { engine: "1", le }))
    );
  const engine2 = (at: number, values: number[]) =>
    family(
      "h",
      "histogram",
      ["1", "+Inf"].map((le, i) => sampleLine("h_bucket", at === 0 ? 0 : values[i]!, { engine: "2", le }))
    );
  feed(u, scrape(engine1(0, [0, 0, 0]), engine2(0, [0, 0])), 0);
  feed(u, scrape(engine1(10_000, [10, 20, 30]), engine2(10_000, [5, 5])), 10_000);
  strictEqual(histogramQuantile(u, "h", {}, 0.5, 0, 10_000, at(10_000)).reason, "mismatched");
});

test("a histogram mean needs _sum and _count from the same engines", () => {
  const lines = (at: number, value: number, withSecondCount: boolean) =>
    family("h", "histogram", [
      sampleLine("h_sum", at === 0 ? 0 : value, { engine: "1" }),
      sampleLine("h_count", at === 0 ? 0 : value, { engine: "1" }),
      sampleLine("h_sum", at === 0 ? 0 : value, { engine: "2" }),
      ...(withSecondCount ? [sampleLine("h_count", at === 0 ? 0 : value, { engine: "2" })] : []),
    ]);
  const matched = store();
  feed(matched, scrape(lines(0, 0, true)), 0);
  feed(matched, scrape(lines(10_000, 10, true)), 10_000);
  strictEqual(histogramMean(matched, "h", {}, 0, 10_000, at(10_000)).mean, 1);
  // Engine 2 reports a sum but never a count: the ratio would be a mean
  // of nothing.
  const s = store();
  feed(s, scrape(lines(0, 0, false)), 0);
  feed(s, scrape(lines(10_000, 10, false)), 10_000);
  strictEqual(histogramMean(s, "h", {}, 0, 10_000, at(10_000)).reason, "mismatched");
});

test("a component that returns after a gap does not join the others", () => {
  // The le=2 bucket is missing from the scrape at 10 s and back for
  // 15 s and 20 s. Its pairs reach its newest sample, but they cover
  // less time than the buckets beside it.
  const withoutTwo = (sum: number, count: number | null) =>
    family("h", "histogram", [
      sampleLine("h_bucket", 6, { engine: "1", le: "1" }),
      sampleLine("h_bucket", 9, { engine: "1", le: "+Inf" }),
      sampleLine("h_sum", sum, { engine: "1" }),
      ...(count === null ? [] : [sampleLine("h_count", count, { engine: "1" })]),
    ]);
  const s = store();
  feed(s, scrape(histogramText(0, "1", [0, 0, 0])), 0);
  feed(s, scrape(histogramText(5000, "1", [4, 8, 12])), 5000);
  feed(s, scrape(withoutTwo(9, 9)), 10_000);
  feed(s, scrape(histogramText(15_000, "1", [8, 16, 24])), 15_000);
  feed(s, scrape(histogramText(20_000, "1", [10, 20, 30])), 20_000);
  strictEqual(histogramQuantile(s, "h", {}, 0.5, 0, 20_000, at(20_000)).reason, "mismatched");

  // The same for a mean whose _count was missing at that scrape.
  const m = store();
  feed(m, scrape(histogramText(0, "1", [0, 0, 0])), 0);
  feed(m, scrape(histogramText(5000, "1", [4, 8, 12])), 5000);
  feed(m, scrape(withoutTwo(9, null)), 10_000);
  feed(m, scrape(histogramText(15_000, "1", [8, 16, 24])), 15_000);
  feed(m, scrape(histogramText(20_000, "1", [10, 20, 30])), 20_000);
  strictEqual(histogramMean(m, "h", {}, 0, 20_000, at(20_000)).reason, "mismatched");
});

test("a histogram reading goes stale with time", () => {
  const s = store();
  feed(s, scrape(histogramText(0, "1", [0, 0, 0])), 0);
  feed(s, scrape(histogramText(10_000, "1", [10, 20, 30])), 10_000);
  strictEqual(histogramQuantile(s, "h", {}, 0.5, 0, 10_000, at(10_000)).reason, null);
  // No scrape since: past the staleness limit the reading is not usable.
  strictEqual(histogramQuantile(s, "h", {}, 0.5, 0, 10_000, at(50_000)).reason, "incomplete");
  strictEqual(histogramMean(s, "h", {}, 0, 10_000, at(50_000)).reason, "incomplete");
});

test("histogramQuantile survives a counter reset inside the window", () => {
  const s = store();
  feed(s, scrape(histogramText(0, "1", [0, 0, 0])), 0);
  feed(s, scrape(histogramText(5000, "1", [4, 8, 12])), 5000);
  feed(s, scrape(histogramText(10_000, "1", [1, 2, 3])), 10_000);
  const reading = histogramQuantile(s, "h", {}, 0.5, 0, 10_000, at(10_000));
  strictEqual(reading.observations, 15);
  strictEqual(reading.resets, 3);
  strictEqual(reading.value, 1.5);
});

test("latestEach returns summary quantiles one by one", () => {
  const s = store();
  feed(
    s,
    scrape(
      family("s", "summary", [
        sampleLine("s", 0.5, { quantile: "0.5" }),
        sampleLine("s", 0.9, { quantile: "0.9" }),
        sampleLine("s_sum", 12),
        sampleLine("s_count", 20),
      ])
    ),
    9000
  );
  const readings = latestEach(s, "s", {}, CTX);
  strictEqual(readings.length, 4);
  strictEqual(readings.find((reading) => reading.key === 's{quantile="0.5"}')?.value, 0.5);
  strictEqual(readings.find((reading) => reading.key === 's{quantile="0.9"}')?.value, 0.9);
  strictEqual(readings[0]!.stale, false);
  strictEqual(latestEach(s, "s", { match: { quantile: "0.9" } }, CTX).length, 1);
});
