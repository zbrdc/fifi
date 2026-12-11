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

function store(): SeriesStore {
  const s = new SeriesStore({ capacity: 64, ttlMs: 3_600_000, maxSeries: 64 });
  for (const name of ["c", "g", "h", "s", "u", "u_total"]) s.watch(name);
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

test("latestSum adds current series and is unknown when one is absent", () => {
  const s = store();
  feed(s, scrape(perEngine("g", "gauge", { "1": 2, "2": 3 })), 9000);
  deepStrictEqual(latestSum(s, "g", {}, CTX), { value: 5, series: 2, absent: 0, at: 9000, dropped: 0 });
  deepStrictEqual(latestSum(s, "g", { match: { e: "2" } }, CTX), { value: 3, series: 1, absent: 0, at: 9000, dropped: 0 });
  // e2 stops reporting; the all-engine total is unknown, not 4.
  feed(s, scrape(perEngine("g", "gauge", { "1": 4 })), 39_000);
  deepStrictEqual(latestSum(s, "g", {}, { nowMs: 40_000, staleAfterMs: 30_000 }), {
    value: null,
    series: 1,
    absent: 1,
    at: 39_000,
    dropped: 0,
  });
  // Past the gone limit e2 leaves the sum, and the reading says one left.
  feed(s, scrape(perEngine("g", "gauge", { "1": 5 })), 70_000);
  deepStrictEqual(latestSum(s, "g", {}, { nowMs: 70_000, staleAfterMs: 30_000 }), {
    value: 5,
    series: 1,
    absent: 0,
    at: 70_000,
    dropped: 1,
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
  deepStrictEqual(points.times, [10_000, 20_000, 30_000]);
  // The second engine is missing at 20 s and needs a sample at 30 s to
  // re-establish a baseline, so both times are holes.
  deepStrictEqual(points.values, [4, null, null]);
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

test("downsample averages equal buckets and keeps a hole a hole", () => {
  deepStrictEqual(downsample([1, 2, 3, 4], 2), [1.5, 3.5]);
  deepStrictEqual(downsample([1, null, null, 4], 2), [null, null]);
  deepStrictEqual(downsample([null, null, null, null], 2), [null, null]);
  deepStrictEqual(downsample([1, 2], 5), [1, 2]);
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
  const median = histogramQuantile(s, "h", {}, 0.5, 0, 10_000);
  strictEqual(median.value, 1.25);
  strictEqual(median.observations, 35);
  strictEqual(median.buckets, 3);
  strictEqual(median.reason, null);
  const one = histogramQuantile(s, "h", { match: { engine: "1" } }, 0.5, 0, 10_000);
  strictEqual(one.value, 1.5);
  const mean = histogramMean(s, "h", {}, 0, 10_000);
  strictEqual(mean.mean, 1);
  strictEqual(mean.observations, 35);
});

test("histogram readings refuse incomplete windows and non-histograms", () => {
  const s = store();
  feed(s, scrape(histogramText(0, "1", [0, 0, 0])), 0);
  strictEqual(histogramQuantile(s, "h", {}, 0.5, 0, 10_000).reason, "incomplete");
  feed(s, scrape(histogramText(10_000, "1", [10, 20, 30])), 10_000);
  feed(s, scrape(family("s", "summary", [sampleLine("s_bucket", 1, { le: "1" })])), 10_000);
  strictEqual(histogramQuantile(s, "s", {}, 0.5, 0, 10_000).reason, "not_histogram");
  strictEqual(histogramQuantile(s, "missing", {}, 0.5, 0, 10_000).reason, "absent");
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
  const reading = histogramQuantile(s, "h", {}, 0.5, 0, 10_000);
  strictEqual(reading.value, null);
  strictEqual(reading.reason, "no_inf_bucket");
  strictEqual(reading.buckets, 2);
});

test("histogramQuantile survives a counter reset inside the window", () => {
  const s = store();
  feed(s, scrape(histogramText(0, "1", [0, 0, 0])), 0);
  feed(s, scrape(histogramText(5000, "1", [4, 8, 12])), 5000);
  feed(s, scrape(histogramText(10_000, "1", [1, 2, 3])), 10_000);
  const reading = histogramQuantile(s, "h", {}, 0.5, 0, 10_000);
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
