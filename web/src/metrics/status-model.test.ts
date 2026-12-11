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
  s.ingest(parseExposition(text), at, 30_000);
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
  strictEqual(model.facts[0]!.detail, "10 min average · 1 series");
  strictEqual(model.facts[0]!.tone, "normal");
  strictEqual(model.facts[0]!.trendLabel, "Decode trend over the last 10 min: 10.0 to 10.0 tok/s");
});

test("a counter reset keeps the rate and is reported", () => {
  const s = watchedStore();
  for (const [at, value] of [[0, 100], [5000, 150], [10_000, 40], [15_000, 90]] as const) {
    feed(s, scrape(counter("fifi_serving_decode_tokens_total", value)), at);
  }
  const fact = buildStatusModel(input(s, 15_000)).facts[0]!;
  strictEqual(fact.value, "9.3 tok/s");
  strictEqual(fact.detail, "10 min average · 1 series · 1 counter reset in window");
  strictEqual(fact.tone, "normal");
});

test("the range selects the window the rate covers", () => {
  const s = watchedStore();
  feed(s, scrape(counter("fifi_serving_decode_tokens_total", 0)), 0);
  feed(s, scrape(counter("fifi_serving_decode_tokens_total", 600)), 60_000);
  feed(s, scrape(counter("fifi_serving_decode_tokens_total", 600)), 600_000);
  strictEqual(buildStatusModel(input(s, 600_000, { range: "2m" })).facts[0]!.value, "—");
  strictEqual(
    buildStatusModel(input(s, 600_000, { range: "2m" })).facts[0]!.detail,
    "10 min average · 1 series · waiting for a second sample".replace("10 min", "2 min")
  );
  strictEqual(buildStatusModel(input(s, 600_000, { range: "10m" })).facts[0]!.value, "1.0 tok/s");
  strictEqual(buildStatusModel(input(s, 600_000, { range: "1h" })).facts[0]!.value, "1.0 tok/s");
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
});

test("the queue fact sums engines and names series without a current sample", () => {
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
  strictEqual(fresh.detail, "all engines · 2 engines");
  feed(
    s,
    scrape(perEngine("fifi_engine_live_jobs", "gauge", { e1: 1 }), perEngine("fifi_engine_queued_jobs", "gauge", { e1: 1 })),
    15_000
  );
  const later = buildStatusModel(input(s, 70_000)).facts.find((fact) => fact.id === "queue")!;
  strictEqual(later.value, "1 live · 1 queued");
  strictEqual(later.detail, "all engines · 1 engine · 2 series without a current sample");
});

test("admission turns warn when requests are rejected", () => {
  const s = watchedStore();
  feed(s, scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: 0 }), perEngine("fifi_sched_rejected_total", "counter", { e1: 0 })), 0);
  feed(s, scrape(perEngine("fifi_sched_admitted_total", "counter", { e1: 10 }), perEngine("fifi_sched_rejected_total", "counter", { e1: 2 })), 10_000);
  const fact = buildStatusModel(input(s, 10_000)).facts.find((f) => f.id === "admission")!;
  strictEqual(fact.value, "1.0 /s");
  strictEqual(fact.detail, "10 min average · all engines · rejected 0.2 /s · deferred —");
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

test("sparkline paths break at gaps", () => {
  const line = gapSparkPath([1, null, 2, 3]);
  strictEqual(line.split("M").length - 1, 2);
  ok(line.startsWith("M0.00,"));
  strictEqual(gapSparkArea([1, null, 2, 3]).split("Z").length - 1, 2);
  strictEqual(gapSparkPath([1]), "");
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
