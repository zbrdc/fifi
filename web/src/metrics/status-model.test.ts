import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import { parseExposition } from "./parse.js";
import { gapSparkArea, gapSparkPath, valueRange } from "./sparkline.js";
import { buildStatusModel, DEFAULT_RANGE, formatAge, RANGES, rangeOf, type StatusInput } from "./status-model.js";
import { SeriesStore } from "./store.js";
import { family, sampleLine, scrape } from "./test-support.js";

const WATCHED = [
  "fifi_serving_decode_tokens_total",
  "fifi_serving_prefill_tokens_total",
  "fifi_engine_live_jobs",
  "fifi_engine_queued_jobs",
  "fifi_sched_admitted_total",
  "fifi_sched_rejected_total",
  "fifi_sched_deferred_total",
  "fifi_gpu_power_watts",
];

function watchedStore(): SeriesStore {
  const s = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 256 });
  for (const name of WATCHED) s.watch(name);
  return s;
}

function feed(s: SeriesStore, text: string, at: number): void {
  s.ingest(parseExposition(text), at, { staleAfterMs: 30_000 });
}

function input(s: SeriesStore, nowMs: number, overrides: Partial<StatusInput> = {}): StatusInput {
  return {
    store: s,
    nowMs,
    range: "10m",
    staleAfterMs: 30_000,
    state: "live",
    stateDetail: null,
    lastSuccessAt: nowMs,
    ...overrides,
  };
}

function counter(name: string, value: number): string {
  return family(name, "counter", [name + " " + value]);
}

function perEngine(name: string, type: string, values: Record<string, number>): string {
  return family(
    name,
    type,
    Object.entries(values).map(([engine, value]) => sampleLine(name, value, { engine, model: "m" }))
  );
}

test("a family the server does not publish omits its fact", () => {
  const s = watchedStore();
  feed(s, scrape(counter("fifi_serving_decode_tokens_total", 0)), 0);
  feed(s, scrape(counter("fifi_serving_decode_tokens_total", 100)), 10_000);
  const model = buildStatusModel(input(s, 10_000));
  deepStrictEqual(model.facts.map((fact) => fact.id), ["decode"]);
  strictEqual(model.facts[0]!.value, "10.0 tok/s");
  strictEqual(model.facts[0]!.tone, "normal");
  // The server counts tokens when a request finishes, so the fact says
  // so rather than claiming live throughput.
  strictEqual(model.facts[0]!.label, "Completed decode");
  strictEqual(
    model.facts[0]!.detail,
    "10 min average · counted when a request finishes · 1 series · observed 10 s of 10 min"
  );
  strictEqual(model.facts[0]!.trendLabel, "Completed decode trend over the last 10 min: 10.0 to 10.0 tok/s");
});

test("a long generation is not in the rate until it completes", () => {
  const s = watchedStore();
  // Two requests of 1,000 tokens each finish 30 s apart; the tokens of
  // the third, still running, have not been counted.
  for (const [at, value] of [[0, 0], [10_000, 1000], [20_000, 1000], [30_000, 2000], [40_000, 2000]] as const) {
    feed(s, scrape(counter("fifi_serving_decode_tokens_total", value)), at);
  }
  const fact = buildStatusModel(input(s, 40_000)).facts.find((f) => f.id === "decode")!;
  // The last 10 s saw no completion, so the rate over that interval is 0.
  strictEqual(fact.value, "50.0 tok/s");
  deepStrictEqual(fact.trend, [null, 100, 0, 100, 0]);
  deepStrictEqual(fact.trendTimes, [0, 10_000, 20_000, 30_000, 40_000]);
  strictEqual(fact.trendFrom, 40_000 - 600_000);
  strictEqual(fact.trendTo, 40_000);
  strictEqual(fact.trendLabel, "Completed decode trend over the last 10 min: 0.0 to 100.0 tok/s");
});

test("a counter reset keeps the rate and is reported", () => {
  const s = watchedStore();
  for (const [at, value] of [[0, 100], [5000, 150], [10_000, 40], [15_000, 90]] as const) {
    feed(s, scrape(counter("fifi_serving_decode_tokens_total", value)), at);
  }
  const fact = buildStatusModel(input(s, 15_000)).facts[0]!;
  strictEqual(fact.value, "9.3 tok/s");
  strictEqual(
    fact.detail,
    "10 min average · counted when a request finishes · 1 series · observed 15 s of 10 min · 1 counter reset in window"
  );
  strictEqual(fact.tone, "normal");
});

test("the range selects the window the rate averages over", () => {
  const s = watchedStore();
  // 1 tok/s for nine minutes, then 10 tok/s for the last minute.
  let value = 0;
  for (let at = 0; at <= 600_000; at += 10_000) {
    if (at > 0) value += at <= 540_000 ? 10 : 100;
    feed(s, scrape(counter("fifi_serving_decode_tokens_total", value)), at);
  }
  strictEqual(buildStatusModel(input(s, 600_000, { range: "2m" })).facts[0]!.value, "5.5 tok/s");
  const ten = buildStatusModel(input(s, 600_000, { range: "10m" })).facts[0]!;
  strictEqual(ten.value, "1.9 tok/s");
  strictEqual(ten.detail, "10 min average · counted when a request finishes · 1 series");
  const hour = buildStatusModel(input(s, 600_000, { range: "1h" })).facts[0]!;
  strictEqual(hour.value, "1.9 tok/s");
  strictEqual(hour.detail, "1 hour average · counted when a request finishes · 1 series · observed 10 min of 1 hour");
});

test("a rate waits for a second sample", () => {
  const s = watchedStore();
  feed(s, scrape(counter("fifi_serving_decode_tokens_total", 5)), 10_000);
  const fact = buildStatusModel(input(s, 10_000)).facts[0]!;
  strictEqual(fact.value, "—");
  strictEqual(fact.detail, "10 min average · counted when a request finishes · 1 series · waiting for a second sample");
  strictEqual(fact.tone, "warn");
});

test("state text names the state and the age", () => {
  const s = watchedStore();
  strictEqual(buildStatusModel(input(s, 10_000, { lastSuccessAt: 7000 })).stateText, "Live · 3 s ago");
  strictEqual(
    buildStatusModel(input(s, 200_000, { state: "stale", lastSuccessAt: 80_000 })).stateText,
    "Stale · last sample 2 min ago"
  );
  strictEqual(
    buildStatusModel(input(s, 10_000, { state: "unavailable", stateDetail: "server unreachable", lastSuccessAt: null })).stateText,
    "Metrics unavailable (server unreachable)"
  );
  strictEqual(buildStatusModel(input(s, 10_000, { state: "unauthorized" })).stateText, "Metrics need the API key");
  strictEqual(
    buildStatusModel(input(s, 10_000, { state: "unsupported" })).stateText,
    "This server does not publish /metrics"
  );
  // A failed scrape ends the current readings at once; it does not wait
  // for the last success to age out.
  strictEqual(
    buildStatusModel(input(s, 50_000, { state: "interrupted", stateDetail: "server unreachable", lastSuccessAt: 10_000 }))
      .stateText,
    "Interrupted · last sample 40 s ago (server unreachable)"
  );
  strictEqual(
    buildStatusModel(input(s, 130_000, { state: "unauthorized", lastSuccessAt: 10_000 })).stateText,
    "Metrics need the API key · last sample 2 min ago"
  );
});

test("the queue fact is unknown, not partial, when a series has no current sample", () => {
  const s = watchedStore();
  feed(
    s,
    scrape(
      perEngine("fifi_engine_live_jobs", "gauge", { e1: 1, e2: 2 }),
      perEngine("fifi_engine_queued_jobs", "gauge", { e1: 3, e2: 0 })
    ),
    10_000
  );
  const fresh = buildStatusModel(input(s, 10_000)).facts.find((fact) => fact.id === "queue")!;
  strictEqual(fresh.value, "3 live · 3 queued");
  strictEqual(fresh.detail, "all 2 engines");
  strictEqual(fresh.tone, "normal");
  feed(
    s,
    scrape(perEngine("fifi_engine_live_jobs", "gauge", { e1: 1 }), perEngine("fifi_engine_queued_jobs", "gauge", { e1: 1 })),
    15_000
  );
  // e1 is still current 25 s after its last sample; e2 was missing from
  // that scrape, so the total is unknown.
  const later = buildStatusModel(input(s, 40_000)).facts.find((fact) => fact.id === "queue")!;
  strictEqual(later.value, "— live · — queued");
  strictEqual(later.detail, "1 of 2 engines still reporting · 2 series without a current sample");
  strictEqual(later.tone, "warn");
});

test("an engine missing from one queue family is not masked by the other", () => {
  const s = watchedStore();
  const both = (queued: Record<string, number>) =>
    scrape(perEngine("fifi_engine_live_jobs", "gauge", { e1: 1, e2: 2 }), perEngine("fifi_engine_queued_jobs", "gauge", queued));
  const queue = (nowMs: number) => buildStatusModel(input(s, nowMs)).facts.find((f) => f.id === "queue")!;
  // e2's queued series has never been seen, although the live family
  // shows that the engine exists.
  feed(s, both({ e1: 1 }), 0);
  const first = queue(0);
  strictEqual(first.value, "3 live · 1 queued (queued: 1 of 2 engines reporting)");
  strictEqual(first.detail, "live: all 2 engines · queued: 1 of 2 engines still reporting");
  strictEqual(first.tone, "warn");
  // Its one point covers one engine of two, so the trend has no value
  // there: a partial total is never plotted.
  deepStrictEqual(first.trend, [null]);
  strictEqual(first.trendLabel, "Queued jobs trend over the last 10 min: no samples yet (1 of 2 engines reporting)");
  // It reports, and the total is whole.
  feed(s, both({ e1: 1, e2: 1 }), 10_000);
  const whole = queue(10_000);
  strictEqual(whole.value, "3 live · 2 queued");
  strictEqual(whole.detail, "all 2 engines");
  strictEqual(whole.tone, "normal");
  // The earlier partial point stays out now that the total is whole,
  // so it cannot be taken for a total it was not.
  deepStrictEqual(whole.trend, [null, 2]);
  strictEqual(whole.trendLabel, "Queued jobs trend over the last 10 min: 2.0 to 2.0 jobs");
  // e2 stops reporting queued jobs but keeps reporting live jobs.
  feed(s, both({ e1: 1 }), 15_000);
  const during = queue(15_000);
  // Nothing is shown for the queued total, so there is no figure to
  // qualify; the tooltip says which engine is missing.
  strictEqual(during.value, "3 live · — queued");
  strictEqual(during.detail, "live: all 2 engines · queued: 1 of 2 engines still reporting · 1 series without a current sample");
  strictEqual(during.tone, "warn");
  // Once the queued series is judged gone, the queued total is still
  // not called a total of all engines.
  feed(s, both({ e1: 1 }), 80_000);
  const after = queue(80_000);
  strictEqual(after.value, "3 live · 1 queued (queued: 1 of 2 engines reporting)");
  strictEqual(after.detail, "live: all 2 engines · queued: 1 of 2 engines still reporting · 1 series dropped out in the last hour");
  strictEqual(after.tone, "warn");
  // Neither the time at which the series went missing nor the time at
  // which it was judged gone has a total.
  deepStrictEqual(after.trend, [null, 2, null, null, null]);
});

test("a series seen only with stale samples keeps the total unknown", () => {
  const s = watchedStore();
  const queued = family("fifi_engine_queued_jobs", "gauge", [
    sampleLine("fifi_engine_queued_jobs", 0, { engine: "e1", model: "m" }),
    // e2's only sample carries a timestamp far older than the scrape
    // that carried it.
    sampleLine("fifi_engine_queued_jobs", 1, { engine: "e2", model: "m" }, 0),
  ]);
  feed(s, scrape(perEngine("fifi_engine_live_jobs", "gauge", { e1: 1 }), queued), 100_000);
  const fact = buildStatusModel(input(s, 100_000)).facts.find((f) => f.id === "queue")!;
  // The live total is a figure, and e2 is known through the queued
  // family to exist without ever reporting live jobs, so the figure
  // says who it covers.
  strictEqual(fact.value, "1 live · — queued (1 of 2 engines reporting)");
  strictEqual(fact.detail, "1 of 2 engines still reporting · 1 series without a current sample");
  strictEqual(fact.tone, "warn");
});

test("a family that outgrew the series cap has no total", () => {
  const s = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 2 });
  for (const name of WATCHED) s.watch(name);
  const three = (name: string, type: string) =>
    family(
      name,
      type,
      ["e1", "e2", "e3"].map((engine) => sampleLine(name, 1, { engine, model: "m" }))
    );
  feed(s, scrape(three("fifi_engine_live_jobs", "gauge"), three("fifi_engine_queued_jobs", "gauge")), 10_000);
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "queue")!;
  strictEqual(fact.value, "— live · — queued");
  ok(fact.detail.includes("history is over capacity"));
  strictEqual(fact.tone, "warn");
  deepStrictEqual(fact.trend, []);
});

test("a series that is gone is named and no longer blocks the sum", () => {
  const s = watchedStore();
  feed(
    s,
    scrape(
      perEngine("fifi_engine_live_jobs", "gauge", { e1: 1, e2: 2 }),
      perEngine("fifi_engine_queued_jobs", "gauge", { e1: 0, e2: 1 })
    ),
    10_000
  );
  feed(
    s,
    scrape(perEngine("fifi_engine_live_jobs", "gauge", { e1: 1 }), perEngine("fifi_engine_queued_jobs", "gauge", { e1: 0 })),
    15_000
  );
  const during = buildStatusModel(input(s, 15_000)).facts.find((fact) => fact.id === "queue")!;
  strictEqual(during.value, "— live · — queued");
  strictEqual(during.tone, "warn");
  feed(
    s,
    scrape(perEngine("fifi_engine_live_jobs", "gauge", { e1: 1 }), perEngine("fifi_engine_queued_jobs", "gauge", { e1: 0 })),
    80_000
  );
  const after = buildStatusModel(input(s, 80_000)).facts.find((fact) => fact.id === "queue")!;
  // The bar cannot tell an engine that left from one whose metric went
  // missing, so the figure is labelled as what it is: the total over
  // the engines still reporting.
  strictEqual(after.value, "1 live · 0 queued (1 of 2 engines reporting)");
  strictEqual(after.detail, "1 of 2 engines still reporting · 2 series dropped out in the last hour");
  strictEqual(after.tone, "warn");
  // The trend keeps no value for the times at which the engine was
  // missing, only for the time at which every engine reported.
  deepStrictEqual(after.trend, [1, null, null, null]);
});

test("incomplete admission coverage warns even when nothing is rejected", () => {
  const s = watchedStore();
  // Both engines report admissions and nothing is ever rejected; only
  // e1 reports rejections at all.
  const feedBoth = (at: number) =>
    feed(
      s,
      scrape(
        perEngine("fifi_sched_admitted_total", "counter", { e1: 0, e2: 0 }),
        perEngine("fifi_sched_rejected_total", "counter", { e1: 0 })
      ),
      at
    );
  feedBoth(0);
  feedBoth(10_000);
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "admission")!;
  strictEqual(fact.value, "0.0 /s");
  strictEqual(
    fact.detail,
    "10 min average · all engines · rejected 0.0 /s (rejected: 1 of 2 engines reporting) · observed 10 s of 10 min"
  );
  // A zero rate is not a warning by itself; the incomplete figure is.
  strictEqual(fact.tone, "warn");
});

test("the admitted trend has no value at times an engine known from rejections did not report", () => {
  const s = watchedStore();
  const feedBoth = (at: number, admitted: number) =>
    feed(
      s,
      scrape(
        perEngine("fifi_sched_admitted_total", "counter", { e1: admitted }),
        perEngine("fifi_sched_rejected_total", "counter", { e1: 0, e2: 0 })
      ),
      at
    );
  feedBoth(0, 0);
  feedBoth(10_000, 10);
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "admission")!;
  ok(fact.value.startsWith("1.0 /s"));
  ok(fact.detail.includes("1 of 2 engines"));
  // The rejected family shows that e2 exists; without an admission
  // reading from it there is no total to plot.
  deepStrictEqual(fact.trend, [null, null]);
});

test("an admission family that not every engine reports is qualified", () => {
  const s = watchedStore();
  // Both engines report admissions; only e1 has ever reported rejections.
  const feedBoth = (at: number, admitted: number, rejected: number) =>
    feed(
      s,
      scrape(
        perEngine("fifi_sched_admitted_total", "counter", { e1: admitted, e2: admitted }),
        perEngine("fifi_sched_rejected_total", "counter", { e1: rejected })
      ),
      at
    );
  feedBoth(0, 0, 0);
  feedBoth(10_000, 10, 2);
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "admission")!;
  strictEqual(fact.value, "2.0 /s");
  strictEqual(
    fact.detail,
    "10 min average · all engines · rejected 0.2 /s (rejected: 1 of 2 engines reporting) · observed 10 s of 10 min"
  );
  strictEqual(fact.tone, "warn");
});

test("a queue family the server does not publish does not degrade the other", () => {
  const s = watchedStore();
  feed(s, scrape(perEngine("fifi_engine_live_jobs", "gauge", { e1: 1, e2: 2 })), 10_000);
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "queue")!;
  strictEqual(fact.value, "3 live");
  strictEqual(fact.detail, "all 2 engines");
  strictEqual(fact.tone, "normal");
  strictEqual(fact.trendLabel, "Live jobs trend over the last 10 min: 3.0 to 3.0 jobs");
});

test("admission turns warn when requests are rejected", () => {
  const s = watchedStore();
  feed(s, scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: 0 }), perEngine("fifi_sched_rejected_total", "counter", { e1: 0 })), 0);
  feed(s, scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: 10 }), perEngine("fifi_sched_rejected_total", "counter", { e1: 2 })), 10_000);
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "admission")!;
  strictEqual(fact.value, "1.0 /s");
  // The server does not publish a deferred counter, so none is shown.
  strictEqual(fact.detail, "10 min average · all engines · rejected 0.2 /s · observed 10 s of 10 min");
  strictEqual(fact.tone, "warn");
});

test("the power fact sums the GPUs that report", () => {
  const s = watchedStore();
  feed(
    s,
    scrape(family("fifi_gpu_power_watts", "gauge", [sampleLine("fifi_gpu_power_watts", 100, { gpu: "0" }), sampleLine("fifi_gpu_power_watts", 50, { gpu: "1" })])),
    10_000
  );
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "power")!;
  strictEqual(fact.value, "150 W");
  strictEqual(fact.detail, "2 GPUs");
});

test("polling that has stopped shows no figure", () => {
  const s = watchedStore();
  feed(s, scrape(counter("fifi_serving_decode_tokens_total", 0), family("fifi_gpu_power_watts", "gauge", ["fifi_gpu_power_watts 100"])), 0);
  feed(s, scrape(counter("fifi_serving_decode_tokens_total", 100), family("fifi_gpu_power_watts", "gauge", ["fifi_gpu_power_watts 100"])), 10_000);
  const model = buildStatusModel(input(s, 10_000, { state: "unauthorized" }));
  deepStrictEqual(model.facts.map((fact) => fact.id), ["decode", "power"]);
  for (const fact of model.facts) {
    strictEqual(fact.value, "—");
    strictEqual(fact.detail, "no current reading · polling stopped");
    strictEqual(fact.tone, "warn");
    deepStrictEqual(fact.trend, []);
  }
  strictEqual(model.stateText, "Metrics need the API key");
});

test("sparkline paths break at gaps", () => {
  const line = gapSparkPath([1, null, 2, 3]);
  strictEqual(line.split("M").length - 1, 2);
  ok(line.startsWith("M0.00,"));
  strictEqual(gapSparkArea([1, null, 2, 3]).split("Z").length - 1, 2);
  strictEqual(gapSparkPath([1]), "");
  // With a window, points are placed by time: the second reading is
  // three quarters of the way across a 40 s window.
  const timed = gapSparkPath([1, 2], undefined, { times: [10_000, 30_000], from: 0, to: 40_000 });
  strictEqual(timed, "M25.00,17.00L75.00,4.00");
  // Without one they are spaced evenly.
  strictEqual(gapSparkPath([1, 2]), "M0.00,17.00L100.00,4.00");
  strictEqual(gapSparkArea([null, null]), "");
  deepStrictEqual(valueRange([1, null, 5]), { min: 1, max: 5 });
  strictEqual(valueRange([null, Number.NaN]), null);
});

test("ranges and ages are formatted", () => {
  strictEqual(RANGES.length, 3);
  strictEqual(rangeOf("1h").ms, 3_600_000);
  strictEqual(rangeOf("nope").id, DEFAULT_RANGE);
  strictEqual(formatAge(3000), "3 s");
  strictEqual(formatAge(120_000), "2 min");
  strictEqual(formatAge(5_400_000), "1.5 h");
});
