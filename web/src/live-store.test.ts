import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import { ApiError, type Model, type SystemInfo, type TelemetryInfo } from "./api.js";
import {
  EMPTY_SNAPSHOT,
  LiveStore,
  formatModelOption,
  telemetryStripFacts,
  type LiveSnapshot,
} from "./live-store.js";

const sampleSystem: SystemInfo = {
  version: "0.2.0",
  backends_compiled: ["cuda"],
  host: { cpu_threads: 16, mem_total_bytes: 32e9, mem_available_bytes: 16e9 },
  engines: [
    { id: "e1", model: "qwen36", state: "ready", context_limit: 180224, settings: [] },
  ],
};

const sampleModels: Model[] = [
  {
    id: "qwen36",
    object: "model",
    created: 1700000000,
    owned_by: "fifi",
    engines: [
      { id: "e1", model: "qwen36", state: "ready", cache: { kv_bytes: 1024, prefix_hits: 3, prefix_misses: 1 } },
    ],
  },
];

const sampleTelemetry: TelemetryInfo = {
  gpus: [
    {
      index: 0,
      name: "RTX 3090",
      util_percent: 40,
      mem_used_bytes: 2 * 1024 ** 3,
      mem_total_bytes: 24 * 1024 ** 3,
      temp_c: 52,
      power_w: 110,
    },
  ],
  source: "nvidia-smi",
  error: null,
};

test("LiveStore replaces the snapshot completely on offline transitions", async () => {
  let online = true;
  let clock = 1000;
  const store = new LiveStore({
    getHealth: async () => {
      if (!online) throw new ApiError("down", "network", 0);
      return { status: "ok" };
    },
    getReady: async () => ({ status: "ready" }),
    listModels: async () => ({ data: sampleModels }),
    getSystem: async () => sampleSystem,
    getTelemetry: async () => sampleTelemetry,
    now: () => (clock += 500),
  });

  const up = await store.refresh();
  strictEqual(up.healthOk, true);
  strictEqual(up.readyOk, true);
  strictEqual(up.unauthorized, false);
  strictEqual(up.models?.length, 1);

  online = false;
  const down = await store.refresh();
  strictEqual(down.healthOk, false);
  strictEqual(down.readyOk, false);
  strictEqual(down.models, null);
  strictEqual(down.system, null);
  strictEqual(down.telemetry, null);
  ok(down.checkedAt > up.checkedAt);
});

test("LiveStore flags unauthorized without hiding health/readiness", async () => {
  const unauth = async () => {
    throw new ApiError("Unauthorized", "unauthorized", 401);
  };
  const store = new LiveStore({
    getHealth: async () => ({ status: "ok" }),
    getReady: async () => ({ status: "ready" }),
    listModels: unauth,
    getSystem: unauth,
    getTelemetry: unauth,
    now: () => 2000,
  });

  const snap = await store.refresh();
  strictEqual(snap.healthOk, true);
  strictEqual(snap.readyOk, true);
  strictEqual(snap.unauthorized, true);
  strictEqual(snap.modelsError, "unauthorized");
});

test("LiveStore does not publish a probe that was under way when the page's credentials changed, and makes one new probe", async () => {
  let probes = 0;
  let release: (() => void) | undefined;
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  const store = new LiveStore({
    getHealth: async () => {
      probes += 1;
      if (probes === 1) await held;
      return { status: "ok" };
    },
    getReady: async () => ({ status: "ready" }),
    listModels: async () => ({ data: sampleModels }),
    getSystem: async () => sampleSystem,
    getTelemetry: async () => sampleTelemetry,
    now: () => 3000,
  });
  const seen: LiveSnapshot[] = [];
  store.subscribe((snap) => seen.push(snap));

  // The first probe is under way, and held there.
  const first = store.refresh();
  strictEqual(probes, 1);
  // The page's credentials change while it is under way.
  store.invalidate();
  release?.();
  await first;
  strictEqual(seen.length, 0);
  strictEqual(store.snapshot().models, null);

  // One new probe is made in its place, and what it finds is published.
  const deadline = Date.now() + 5000;
  while (seen.length === 0 && Date.now() < deadline) {
    await new Promise<void>((resolve) => setTimeout(resolve, 5));
  }
  strictEqual(probes, 2);
  strictEqual(seen.length, 1);
  deepStrictEqual(seen.at(0)?.models, sampleModels);

  // With no probe under way, a change is followed by the next probe as it always was.
  store.invalidate();
  const again = await store.refresh();
  strictEqual(probes, 3);
  strictEqual(seen.length, 2);
  strictEqual(again.models?.length, 1);
});

test("LiveStore holds a snapshot published before the page's credentials changed for no longer current", async () => {
  let probes = 0;
  let release: (() => void) | undefined;
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  const store = new LiveStore({
    getHealth: async () => {
      probes += 1;
      if (probes === 3) await held;
      return { status: "ok" };
    },
    getReady: async () => ({ status: "ready" }),
    listModels: async () => ({ data: sampleModels }),
    getSystem: async () => sampleSystem,
    getTelemetry: async () => sampleTelemetry,
    now: () => 4000,
  });

  // What the page was told while its credentials stood is current.
  const first = await store.refresh();
  strictEqual(probes, 1);
  strictEqual(store.isCurrent(), true);

  // The credentials change with nothing under way: what the page was told is of a state that
  // is over, and is not current until the next probe has been published.
  store.invalidate();
  strictEqual(store.isCurrent(), false);
  strictEqual(store.snapshot(), first);
  const second = await store.refresh();
  strictEqual(probes, 2);
  strictEqual(store.isCurrent(), true);
  strictEqual(store.snapshot(), second);

  // The credentials change again while a probe is under way: that probe is not published, and
  // what was published before it is not current until its replacement has been published.
  const third = store.refresh();
  store.invalidate();
  strictEqual(store.isCurrent(), false);
  release?.();
  await third;
  strictEqual(store.isCurrent(), false);
  strictEqual(store.snapshot(), second);
  const deadline = Date.now() + 5000;
  while (!store.isCurrent() && Date.now() < deadline) {
    await new Promise<void>((resolve) => setTimeout(resolve, 5));
  }
  strictEqual(probes, 4);
  strictEqual(store.isCurrent(), true);
  strictEqual(store.snapshot().models?.length, 1);
});

test("formatModelOption appends context limit only when positive", () => {
  strictEqual(formatModelOption("qwen36", sampleSystem), "qwen36 · 180k ctx");
  strictEqual(formatModelOption("other", sampleSystem), "other");
  strictEqual(formatModelOption("qwen36", null), "qwen36");
});

test("telemetryStripFacts labels GPU-wide VRAM honestly and hides prefix % without lookups", () => {
  const snap = {
    ...EMPTY_SNAPSHOT,
    healthOk: true,
    readyOk: true,
    models: sampleModels,
    system: sampleSystem,
    telemetry: sampleTelemetry,
    checkedAt: 1,
  };
  const facts = telemetryStripFacts(snap, "qwen36", { kind: "last", tokPerSec: 84.34 });
  deepStrictEqual(
    facts.map((f) => f.label),
    ["Last 84.3 tok/s", "GPU VRAM 2.0 GiB / 24.0 GiB", "Prefix 75%"]
  );
  ok(facts[1]!.title.includes("all processes"));

  const noLookups = {
    ...snap,
    models: [
      {
        ...sampleModels[0]!,
        engines: [{ id: "e1", model: "qwen36", state: "ready" as const, cache: { kv_bytes: 0, prefix_hits: 0, prefix_misses: 0 } }],
      },
    ],
  };
  deepStrictEqual(
    telemetryStripFacts(noLookups, "qwen36", { kind: "live", tokPerSec: 120.0 }).map((f) => f.label),
    ["Live 120.0 tok/s", "GPU VRAM 2.0 GiB / 24.0 GiB"]
  );

  deepStrictEqual(telemetryStripFacts({ ...snap, unauthorized: true }, "qwen36"), []);
});
