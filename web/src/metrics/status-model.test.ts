import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import { formatBytes } from "../format.js";
import { parseExposition } from "./parse.js";
import { gapSparkArea, gapSparkPath, valueRange } from "./sparkline.js";
import { buildEngineGroups, buildStatusModel, DEFAULT_RANGE, formatAge, RANGES, rangeOf, type StatusInput } from "./status-model.js";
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

// The labels the server puts on a GPU sample.
function gpu(uuid: string, index: number, watts: number): string {
  return sampleLine("fifi_gpu_power_watts", watts, {
    gpu_uuid: uuid,
    gpu_index: String(index),
    gpu_name: "NVIDIA GeForce RTX 3090",
    pci_bus_id: "00000000:0" + (index + 1) + ":00.0",
  });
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
  strictEqual(first.trendLabel, "Queued jobs trend over the last 10 min: no complete samples (1 of 2 engines reporting)");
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
  // The series still in the store are not counted as the population,
  // nor as all the series that dropped out.
  strictEqual(fact.detail, "history is over capacity");
  strictEqual(fact.tone, "warn");
  deepStrictEqual(fact.trend, []);
  // The count of retained series without a current sample is not given
  // either: it is not a count of all that are missing.
  feed(s, scrape(perEngine("fifi_engine_live_jobs", "gauge", { e1: 1 }), perEngine("fifi_engine_queued_jobs", "gauge", { e1: 1 })), 20_000);
  feed(s, scrape(perEngine("fifi_engine_live_jobs", "gauge", { e1: 1 })), 30_000);
  const later = buildStatusModel(input(s, 30_000)).facts.find((f) => f.id === "queue")!;
  strictEqual(later.value, "— live · — queued");
  strictEqual(later.detail, "history is over capacity");
});

test("a power family over the series cap counts no population", () => {
  const s = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 1 });
  for (const name of WATCHED) s.watch(name);
  feed(s, scrape(family("fifi_gpu_power_watts", "gauge", [gpu("GPU-1234-abcd", 0, 100), gpu("GPU-5678-efgh", 1, 50)])), 10_000);
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "power")!;
  strictEqual(fact.value, "—");
  // The GPU still in the store is not counted as the population, nor
  // as all the series that dropped out.
  strictEqual(fact.detail, "history is over capacity");
  strictEqual(fact.tone, "warn");
  strictEqual(fact.trendLabel, "GPU power trend over the last 10 min: history is over capacity");
  // Nor is the count of retained series without a current sample.
  feed(s, scrape(family("fifi_gpu_power_watts", "gauge", [])), 20_000);
  const later = buildStatusModel(input(s, 20_000)).facts.find((f) => f.id === "power")!;
  strictEqual(later.detail, "history is over capacity");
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
    scrape(family("fifi_gpu_power_watts", "gauge", [gpu("GPU-1234-abcd", 0, 100), gpu("GPU-5678-efgh", 1, 50)])),
    10_000
  );
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "power")!;
  strictEqual(fact.value, "150 W");
  strictEqual(fact.detail, "2 GPUs");
});

test("a GPU whose series is gone is named, and its trend has no total for those times", () => {
  const s = watchedStore();
  const both = () => family("fifi_gpu_power_watts", "gauge", [gpu("GPU-1234-abcd", 0, 100), gpu("GPU-5678-efgh", 1, 50)]);
  const one = () => family("fifi_gpu_power_watts", "gauge", [gpu("GPU-1234-abcd", 0, 100)]);
  feed(s, scrape(both()), 10_000);
  feed(s, scrape(one()), 15_000);
  feed(s, scrape(one()), 80_000);
  const fact = buildStatusModel(input(s, 80_000)).facts.find((f) => f.id === "power")!;
  strictEqual(fact.value, "100 W (1 of 2 GPUs reporting)");
  strictEqual(fact.detail, "1 of 2 GPUs still reporting · 1 series dropped out in the last hour");
  strictEqual(fact.tone, "warn");
  // Only the time at which both GPUs reported has a total.
  deepStrictEqual(fact.trend, [150, null, null, null]);
});

test("a gone series without the owner label is counted once", () => {
  const s = watchedStore();
  // Neither series carries the `gpu_uuid` label, so each is its own unit.
  const bare = (index: number, watts: number) => sampleLine("fifi_gpu_power_watts", watts, { gpu_index: String(index) });
  const both = () => family("fifi_gpu_power_watts", "gauge", [bare(0, 100), bare(1, 50)]);
  const one = () => family("fifi_gpu_power_watts", "gauge", [bare(0, 100)]);
  feed(s, scrape(both()), 10_000);
  feed(s, scrape(one()), 15_000);
  feed(s, scrape(one()), 80_000);
  const fact = buildStatusModel(input(s, 80_000)).facts.find((f) => f.id === "power")!;
  // The series is still retained and also remembered as dropped; it is
  // one series, not two.
  strictEqual(fact.value, "100 W (1 of 2 series reporting)");
  strictEqual(fact.detail, "1 of 2 series still reporting · 1 series dropped out in the last hour");
  strictEqual(fact.tone, "warn");
});

test("an engine known only from the other family keeps the total out after that family goes away", () => {
  const s = watchedStore();
  const both = (live: Record<string, number>, queued: Record<string, number>) =>
    scrape(perEngine("fifi_engine_live_jobs", "gauge", live), perEngine("fifi_engine_queued_jobs", "gauge", queued));
  const queue = (nowMs: number) => buildStatusModel(input(s, nowMs)).facts.find((f) => f.id === "queue")!;
  feed(s, both({ e1: 1, e2: 2 }, { e1: 1 }), 0);
  feed(s, both({ e1: 1, e2: 2 }, { e1: 1 }), 10_000);
  // e2 stops reporting altogether and is judged gone.
  feed(s, both({ e1: 1 }, { e1: 1 }), 15_000);
  feed(s, both({ e1: 1 }, { e1: 1 }), 80_000);
  const fact = queue(80_000);
  strictEqual(fact.value, "1 live · 1 queued (1 of 2 engines reporting)");
  strictEqual(fact.detail, "1 of 2 engines still reporting · 1 series dropped out in the last hour");
  // e2 is still known through the live family, so no time has a total.
  deepStrictEqual(fact.trend, [null, null, null, null, null]);
});

test("an engine remembered only as dropped still keeps the total out", () => {
  const s = new SeriesStore({ capacity: 732, ttlMs: 60_000, maxSeries: 256 });
  for (const name of WATCHED) s.watch(name);
  const both = (live: Record<string, number>, queued: Record<string, number>) =>
    scrape(perEngine("fifi_engine_live_jobs", "gauge", live), perEngine("fifi_engine_queued_jobs", "gauge", queued));
  feed(s, both({ e1: 1, e2: 2 }, { e1: 1 }), 0);
  feed(s, both({ e1: 1, e2: 2 }, { e1: 1 }), 10_000);
  feed(s, both({ e1: 1 }, { e1: 1 }), 15_000);
  // By now e2's records have been evicted; only the memory of them is
  // left, and it says that the engine was seen from the start.
  feed(s, both({ e1: 1 }, { e1: 1 }), 80_000);
  feed(s, both({ e1: 1 }, { e1: 1 }), 110_000);
  strictEqual(s.droppedSince("fifi_engine_live_jobs", 0), 1);
  strictEqual(s.droppedSince("fifi_engine_queued_jobs", 0), 0);
  const fact = buildStatusModel(input(s, 110_000)).facts.find((f) => f.id === "queue")!;
  strictEqual(fact.value, "1 live · 1 queued (1 of 2 engines reporting)");
  ok(fact.trend.length >= 5);
  ok(fact.trend.every((value) => value === null));
});

test("an admission part with no rate of its own warns: first sample", () => {
  const s = watchedStore();
  feed(s, scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: 0 })), 0);
  // The second scrape carries rejections for the first time.
  feed(
    s,
    scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: 10 }), perEngine("fifi_sched_rejected_total", "counter", { e1: 0 })),
    10_000
  );
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "admission")!;
  strictEqual(fact.value, "1.0 /s");
  ok(fact.detail.includes("rejected —"));
  strictEqual(fact.tone, "warn");
});

test("an admission part with no rate of its own warns: interruption", () => {
  const s = watchedStore();
  const feedBoth = (at: number, admitted: number, rejected: number) =>
    feed(
      s,
      scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: admitted }), perEngine("fifi_sched_rejected_total", "counter", { e1: rejected })),
      at
    );
  feedBoth(0, 0, 0);
  s.discontinue(5_000);
  feed(s, scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: 10 })), 10_000);
  feedBoth(20_000, 20, 5);
  const fact = buildStatusModel(input(s, 20_000)).facts.find((f) => f.id === "admission")!;
  strictEqual(fact.value, "1.0 /s");
  ok(fact.detail.includes("rejected —"));
  strictEqual(fact.tone, "warn");
});

test("an admission family over the series cap makes the fact's totals unknown", () => {
  const s = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 3 });
  for (const name of WATCHED) s.watch(name);
  const rejected = (engines: string[]) =>
    family(
      "fifi_sched_rejected_total",
      "counter",
      engines.map((engine) => sampleLine("fifi_sched_rejected_total", 0, { engine, model: "m" }))
    );
  // The second engine's rejections stop and a third engine's start, so
  // the rejected family is the one that outgrows the cap.
  feed(s, scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: 0 }), rejected(["e1", "e2"])), 0);
  feed(s, scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: 10 }), rejected(["e1", "e3"])), 10_000);
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "admission")!;
  // The rejected family has lost track of the series it held, so the
  // engines it has seen can no longer be told, and the admitted figure,
  // which is checked against them, is unknown too.
  strictEqual(fact.value, "—");
  strictEqual(fact.detail, "history is over capacity");
  strictEqual(fact.tone, "warn");
});

test("a queue family that lost coverage makes the other family's total unknown", () => {
  const s = new SeriesStore({ capacity: 732, ttlMs: 20_000, maxSeries: 2 });
  for (const name of WATCHED) s.watch(name);
  const limits = { staleAfterMs: 30_000, goneAfterMs: 500 };
  const feedAt = (text: string, at: number) => s.ingest(parseExposition(text), at, limits);
  const live = (values: Record<string, number>) => perEngine("fifi_engine_live_jobs", "gauge", values);
  const queued = (values: Record<string, number>) => perEngine("fifi_engine_queued_jobs", "gauge", values);
  const none = family("fifi_engine_live_jobs", "gauge", []);
  // Two engines report live jobs, stop, and are evicted.
  feedAt(scrape(live({ b1: 1, b2: 2 })), 0);
  feedAt(scrape(none), 1_500);
  feedAt(scrape(none), 20_500);
  // A third reports live jobs once, and the queued family starts.
  feedAt(scrape(live({ b3: 1 }), queued({ a1: 1 })), 20_501);
  // The third is judged gone: the memory of dropped series outgrows its
  // cap, and the live family loses track of what it has seen.
  feedAt(scrape(queued({ a1: 1 })), 21_002);
  strictEqual(s.hasOverflowed("fifi_engine_live_jobs"), true);
  strictEqual(s.hasOverflowed("fifi_engine_queued_jobs"), false);
  // At the moment a dropped record is discarded, the count of dropped
  // series is no longer a count of all that dropped out, and is not
  // given.
  const atLoss = buildStatusModel(input(s, 21_002)).facts.find((f) => f.id === "queue")!;
  strictEqual(atLoss.detail, "history is over capacity");
  feedAt(scrape(queued({ a1: 1 })), 45_000);
  const fact = buildStatusModel(input(s, 45_000)).facts.find((f) => f.id === "queue")!;
  // The queued total is checked against the engines the live family has
  // seen, so it cannot be shown as a whole total, and the engines still
  // in the store are not counted as the population.
  strictEqual(fact.value, "— live · — queued");
  strictEqual(fact.detail, "history is over capacity");
  strictEqual(fact.tone, "warn");
  deepStrictEqual(fact.trend, []);
  strictEqual(fact.trendLabel, "Queued jobs trend over the last 10 min: history is over capacity");
});

test("an admission family that lost coverage makes the fact's totals unknown", () => {
  const s = new SeriesStore({ capacity: 732, ttlMs: 20_000, maxSeries: 2 });
  for (const name of WATCHED) s.watch(name);
  const limits = { staleAfterMs: 30_000, goneAfterMs: 500 };
  const feedAt = (text: string, at: number) => s.ingest(parseExposition(text), at, limits);
  const rejected = (values: Record<string, number>) => perEngine("fifi_sched_rejected_total", "counter", values);
  const admitted = (value: number) => perEngine("fifi_sched_admitted_total", "counter", { a1: value });
  const none = family("fifi_sched_rejected_total", "counter", []);
  // Two engines report rejections, stop, and are evicted; a third
  // reports once, and the memory of dropped series outgrows its cap.
  feedAt(scrape(rejected({ r1: 0, r2: 0 })), 0);
  feedAt(scrape(none), 1_500);
  feedAt(scrape(none), 20_500);
  feedAt(scrape(admitted(0), rejected({ r3: 0 })), 20_501);
  feedAt(scrape(admitted(10)), 21_002);
  strictEqual(s.hasOverflowed("fifi_sched_rejected_total"), true);
  strictEqual(s.hasOverflowed("fifi_sched_admitted_total"), false);
  const fact = buildStatusModel(input(s, 21_002)).facts.find((f) => f.id === "admission")!;
  // The admitted figure is checked against the engines the rejected
  // family has seen, so neither figure can be shown, and the engines
  // still in the store are not counted as the population.
  strictEqual(fact.value, "—");
  strictEqual(fact.detail, "history is over capacity");
  strictEqual(fact.tone, "warn");
  deepStrictEqual(fact.trend, []);
  strictEqual(fact.trendLabel, "Admissions trend over the last 10 min: history is over capacity");
});

test("a series seen only with stale samples is gone once it stops being published", () => {
  const s = watchedStore();
  const live = (values: Record<string, number>) => perEngine("fifi_engine_live_jobs", "gauge", values);
  const queued = (text: string) => family("fifi_engine_queued_jobs", "gauge", [text]);
  const queue = (nowMs: number) => buildStatusModel(input(s, nowMs)).facts.find((f) => f.id === "queue")!;
  // e2's only queued sample carries a timestamp far older than the scrape.
  feed(s, scrape(live({ e1: 1 }), queued(sampleLine("fifi_engine_queued_jobs", 1, { engine: "e1", model: "m" })), queued(sampleLine("fifi_engine_queued_jobs", 1, { engine: "e2", model: "m" }, 0))), 100_000);
  strictEqual(queue(100_000).value, "1 live · — queued (1 of 2 engines reporting)");
  // It is left out for longer than the gone limit.
  feed(s, scrape(live({ e1: 1 }), queued(sampleLine("fifi_engine_queued_jobs", 1, { engine: "e1", model: "m" }))), 170_000);
  const fact = queue(170_000);
  // It no longer blocks the queued total, and it is reported as dropped
  // from when it stopped appearing.
  strictEqual(fact.value, "1 live · 1 queued (1 of 2 engines reporting)");
  strictEqual(fact.detail, "1 of 2 engines still reporting · 1 series dropped out in the last hour");
  deepStrictEqual(s.droppedLabels("fifi_engine_queued_jobs", 0).map((entry) => entry.at), [170_000]);
});

test("an over-capacity fact still says so when polling has stopped", () => {
  const three = (name: string) =>
    family(
      name,
      "gauge",
      ["e1", "e2", "e3"].map((engine) => sampleLine(name, 1, { engine, model: "m" }))
    );
  for (const state of ["unauthorized", "unsupported"] as const) {
    const s = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 2 });
    for (const name of WATCHED) s.watch(name);
    feed(s, scrape(three("fifi_engine_live_jobs"), three("fifi_engine_queued_jobs")), 10_000);
    const model = buildStatusModel(input(s, 10_000, { state }));
    const fact = model.facts.find((f) => f.id === "queue")!;
    strictEqual(fact.value, "—");
    strictEqual(fact.detail, "history is over capacity");
    strictEqual(fact.tone, "warn");
  }
});

test("a sample whose timestamp cannot be read is not a current reading", () => {
  const s = watchedStore();
  const first = gpu("GPU-1234-abcd", 0, 100);
  const second = gpu("GPU-5678-efgh", 1, 50);
  const power = (nowMs: number) => buildStatusModel(input(s, nowMs)).facts.find((f) => f.id === "power")!;
  feed(s, scrape(family("fifi_gpu_power_watts", "gauge", [first, second])), 10_000);
  ok(power(10_000).value.includes("150"));
  // The second GPU's line now ends in a timestamp that cannot be read,
  // so it is not a sample: the GPU has no current reading, and the total
  // of both is not shown as if it still had one.
  feed(s, scrape(family("fifi_gpu_power_watts", "gauge", [first, second + " NaN"])), 20_000);
  const fact = power(20_000);
  ok(!fact.value.includes("150"));
  ok(fact.detail.includes("1 series without a current sample"));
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

test("engine groups: a family the server does not publish leaves no row", () => {
  const s = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 256 });
  s.watch("fifi_gpu_temperature_celsius");
  feed(
    s,
    scrape(
      family("fifi_gpu_temperature_celsius", "gauge", [
        sampleLine("fifi_gpu_temperature_celsius", 61, { gpu_uuid: "GPU-1234-abcd" }),
        sampleLine("fifi_gpu_temperature_celsius", 71, { gpu_uuid: "GPU-5678-efgh" }),
      ])
    ),
    1000
  );
  const groups = buildEngineGroups(input(s, 1000));
  const gpu = groups.find((group) => group.id === "gpu");
  // The hottest GPU, not the sum of both.
  strictEqual(gpu?.facts.find((fact) => fact.id === "gpu-temp")?.value, "71 °C");
  strictEqual(gpu?.facts.some((fact) => fact.id === "gpu-clock"), false);
  strictEqual(groups.find((group) => group.id === "moe")?.facts.length, 0);
});

test("engine groups: a stopped poll shows no figure", () => {
  const s = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 256 });
  s.watch("fifi_moe_heat_expert_bytes");
  feed(
    s,
    scrape(
      family("fifi_moe_heat_expert_bytes", "gauge", [
        sampleLine("fifi_moe_heat_expert_bytes", 8 * 2 ** 30, { engine: "e1" }),
      ])
    ),
    1000
  );
  const fact = buildEngineGroups(input(s, 1000, { state: "unauthorized" }))
    .find((group) => group.id === "moe")
    ?.facts.find((entry) => entry.id === "expert-bytes");
  strictEqual(fact?.value, "—");
});

test("engine groups: expert bytes is one expert's size, not the sum over engines", () => {
  const s = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 256 });
  s.watch("fifi_moe_heat_expert_bytes");
  feed(
    s,
    scrape(
      family("fifi_moe_heat_expert_bytes", "gauge", [
        sampleLine("fifi_moe_heat_expert_bytes", 2 * 2 ** 30, { engine: "e1" }),
        sampleLine("fifi_moe_heat_expert_bytes", 8 * 2 ** 30, { engine: "e2" }),
      ])
    ),
    1000
  );
  const fact = buildEngineGroups(input(s, 1000))
    .find((group) => group.id === "moe")
    ?.facts.find((entry) => entry.id === "expert-bytes");
  strictEqual(fact?.value, formatBytes(8 * 2 ** 30));
});

test("engine groups: decision metrics omit when absent and format rates, durations, and toggle when present", () => {
  const emptyStore = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 256 });
  emptyStore.watch("fifi_decision_requests_total");
  strictEqual(buildEngineGroups(input(emptyStore, 1000)).find((group) => group.id === "decision")?.facts.length, 0);

  const decisionFamilies = [
    "fifi_decision_requests_total",
    "fifi_decision_succeeded_total",
    "fifi_decision_failed_total",
    "fifi_decision_cancelled_total",
    "fifi_decision_questions_total",
    "fifi_decision_prompt_tokens_total",
    "fifi_decision_max_exec_ns",
    "fifi_decision_max_queue_wait_ns",
    "fifi_decision_queue_depth_max",
    "fifi_decision_burst_reorders_total",
    "fifi_decision_burst_starvation_promotions_total",
    "fifi_decision_burst_sched_enabled",
  ];
  const s = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 256 });
  for (const name of decisionFamilies) s.watch(name);

  feed(
    s,
    scrape(
      perEngine("fifi_decision_requests_total", "counter", { d1: 10 }),
      perEngine("fifi_decision_succeeded_total", "counter", { d1: 7 }),
      perEngine("fifi_decision_failed_total", "counter", { d1: 2 }),
      perEngine("fifi_decision_cancelled_total", "counter", { d1: 1 }),
      perEngine("fifi_decision_questions_total", "counter", { d1: 20 }),
      perEngine("fifi_decision_prompt_tokens_total", "counter", { d1: 4000 }),
      perEngine("fifi_decision_burst_reorders_total", "counter", { d1: 3 }),
      perEngine("fifi_decision_burst_starvation_promotions_total", "counter", { d1: 1 }),
      perEngine("fifi_decision_max_exec_ns", "gauge", { d1: 500, d2: 2_500_000_000 }),
      perEngine("fifi_decision_max_queue_wait_ns", "gauge", { d1: 1500, d2: 4_500_000 }),
      perEngine("fifi_decision_queue_depth_max", "gauge", { d1: 2, d2: 5 }),
      perEngine("fifi_decision_burst_sched_enabled", "gauge", { d1: 0, d2: 1 })
    ),
    0
  );
  feed(
    s,
    scrape(
      perEngine("fifi_decision_requests_total", "counter", { d1: 20 }),
      perEngine("fifi_decision_succeeded_total", "counter", { d1: 15 }),
      perEngine("fifi_decision_failed_total", "counter", { d1: 3 }),
      perEngine("fifi_decision_cancelled_total", "counter", { d1: 2 }),
      perEngine("fifi_decision_questions_total", "counter", { d1: 50 }),
      perEngine("fifi_decision_prompt_tokens_total", "counter", { d1: 6000 }),
      perEngine("fifi_decision_burst_reorders_total", "counter", { d1: 8 }),
      perEngine("fifi_decision_burst_starvation_promotions_total", "counter", { d1: 3 }),
      perEngine("fifi_decision_max_exec_ns", "gauge", { d1: 500, d2: 2_500_000_000 }),
      perEngine("fifi_decision_max_queue_wait_ns", "gauge", { d1: 1500, d2: 4_500_000 }),
      perEngine("fifi_decision_queue_depth_max", "gauge", { d1: 2, d2: 5 }),
      perEngine("fifi_decision_burst_sched_enabled", "gauge", { d1: 0, d2: 1 })
    ),
    10_000
  );

  const decision = buildEngineGroups(input(s, 10_000)).find((group) => group.id === "decision")!;
  strictEqual(decision.title, "Decision engine");
  strictEqual(decision.facts.length, 12);
  const byId = new Map(decision.facts.map((entry) => [entry.id, entry.value]));
  strictEqual(byId.get("decision-requests"), "1.0 /s");
  strictEqual(byId.get("decision-succeeded"), "0.8 /s");
  strictEqual(byId.get("decision-failed"), "0.1 /s");
  strictEqual(byId.get("decision-cancelled"), "0.1 /s");
  strictEqual(byId.get("decision-questions"), "3.0 q/s");
  strictEqual(byId.get("decision-prompt-tokens"), "200 tok/s");
  strictEqual(byId.get("decision-burst-reorders"), "0.5 /s");
  strictEqual(byId.get("decision-burst-promotions"), "0.2 /s");
  strictEqual(byId.get("decision-max-exec"), "2.5 s");
  strictEqual(byId.get("decision-max-wait"), "4.5 ms");
  strictEqual(byId.get("decision-queue-depth-max"), "5");
  strictEqual(byId.get("decision-burst-sched"), "on");

  // Exercise sub-millisecond ns and µs formatting and off toggle.
  const subMs = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 256 });
  for (const name of ["fifi_decision_max_exec_ns", "fifi_decision_max_queue_wait_ns", "fifi_decision_burst_sched_enabled"]) {
    subMs.watch(name);
  }
  feed(
    subMs,
    scrape(
      perEngine("fifi_decision_max_exec_ns", "gauge", { d1: 850 }),
      perEngine("fifi_decision_max_queue_wait_ns", "gauge", { d1: 2500 }),
      perEngine("fifi_decision_burst_sched_enabled", "gauge", { d1: 0 })
    ),
    1000
  );
  const subFacts = new Map(
    buildEngineGroups(input(subMs, 1000))
      .find((group) => group.id === "decision")!
      .facts.map((entry) => [entry.id, entry.value])
  );
  strictEqual(subFacts.get("decision-max-exec"), "850 ns");
  strictEqual(subFacts.get("decision-max-wait"), "2.5 µs");
  strictEqual(subFacts.get("decision-burst-sched"), "off");

  // Exercise ns boundary rounding rollover and trendLabel formatting.
  const bounds = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 256 });
  for (const name of ["fifi_decision_max_exec_ns", "fifi_decision_max_queue_wait_ns", "fifi_decision_burst_sched_enabled"]) {
    bounds.watch(name);
  }
  const readBounds = (at: number) =>
    new Map(
      buildEngineGroups(input(bounds, at))
        .find((group) => group.id === "decision")!
        .facts.map((entry) => [entry.id, entry])
    );
  feed(
    bounds,
    scrape(
      perEngine("fifi_decision_max_exec_ns", "gauge", { d1: 0 }),
      perEngine("fifi_decision_max_queue_wait_ns", "gauge", { d1: 999 }),
      perEngine("fifi_decision_burst_sched_enabled", "gauge", { d1: 0 })
    ),
    1000
  );
  let boundFacts = readBounds(1000);
  strictEqual(boundFacts.get("decision-max-exec")?.value, "0 ns");
  strictEqual(boundFacts.get("decision-max-wait")?.value, "999 ns");
  feed(
    bounds,
    scrape(
      perEngine("fifi_decision_max_exec_ns", "gauge", { d1: 999_999 }),
      perEngine("fifi_decision_max_queue_wait_ns", "gauge", { d1: 999_999_999 }),
      perEngine("fifi_decision_burst_sched_enabled", "gauge", { d1: 1 })
    ),
    2000
  );
  boundFacts = readBounds(2000);
  strictEqual(boundFacts.get("decision-max-exec")?.value, "1.0 ms");
  strictEqual(boundFacts.get("decision-max-wait")?.value, "1.0 s");

  const trends = new SeriesStore({ capacity: 732, ttlMs: 3_600_000, maxSeries: 256 });
  trends.watch("fifi_decision_max_exec_ns");
  trends.watch("fifi_decision_burst_sched_enabled");
  feed(
    trends,
    scrape(
      perEngine("fifi_decision_max_exec_ns", "gauge", { d1: 2_500 }),
      perEngine("fifi_decision_burst_sched_enabled", "gauge", { d1: 0 })
    ),
    0
  );
  feed(
    trends,
    scrape(
      perEngine("fifi_decision_max_exec_ns", "gauge", { d1: 2_500_000_000 }),
      perEngine("fifi_decision_burst_sched_enabled", "gauge", { d1: 1 })
    ),
    10_000
  );
  const trendFacts = new Map(
    buildEngineGroups(input(trends, 10_000))
      .find((group) => group.id === "decision")!
      .facts.map((entry) => [entry.id, entry.trendLabel])
  );
  strictEqual(trendFacts.get("decision-max-exec"), "Max exec trend over the last 10 min: 2.5 µs to 2.5 s");
  strictEqual(trendFacts.get("decision-burst-sched"), "Burst scheduler trend over the last 10 min: off to on");

  // Stopped polling blanks every value.
  const stoppedDecision = buildEngineGroups(input(s, 10_000, { state: "unauthorized" }))
    .find((group) => group.id === "decision")!;
  for (const entry of stoppedDecision.facts) strictEqual(entry.value, "—");
});
