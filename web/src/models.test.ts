import { test } from "node:test";
import { deepStrictEqual, strictEqual } from "node:assert";
import { readFileSync } from "node:fs";
import {
  buildServeRequest,
  engineDetailLine,
  filterCachedModels,
  launchCapabilitiesFor,
  removeCacheQuestion,
  statusOf,
  stopQuestion,
  stoppedLine,
  snapshotStatus,
} from "./models.js";
import { removeHubCache, searchHubModels, startHubDownload, type HubDownloadJob } from "./api.js";
import { assessFit, companionPrefixes, companionTokens, ggufVariants } from "./model-fit.js";

test("GGUF size counts only the complete shard set for each quant", () => {
  const variants = ggufVariants([
    { path: "Q4/model-Q4_K_M-00001-of-00002.gguf", size: 12 },
    { path: "Q4/model-Q4_K_M-00002-of-00002.gguf", size: 8 },
    { path: "model-Q6_K.gguf", size: 27 },
    { path: "model-Q8_0-00001-of-00003.gguf", size: 13 },
    { path: "mmproj-F16.gguf", size: 2 },
  ]);
  strictEqual(variants.map(({ bytes }) => bytes).join(","), "20,27");
  strictEqual(variants[0]?.files.length, 2);
});

test("fit prefers the fastest tier with headroom without adding VRAM to RAM", () => {
  const hardware = { vram: 24, ram: 32, ssd: 64 };
  strictEqual(assessFit(20, hardware), "gpu");
  strictEqual(assessFit(27, hardware), "ram");
  strictEqual(assessFit(35, hardware), "ssd");
  strictEqual(assessFit(65, hardware), "too-large");
  strictEqual(assessFit(35, { ...hardware, ssd: undefined }), "disk-unknown");
  strictEqual(assessFit(20, { ...hardware, vram: undefined }), "unknown");
  strictEqual(assessFit(20, { ...hardware, ssd: 19 }), "too-large");
  strictEqual(assessFit(0, hardware), "unknown");
});

test("fit variants leave out every companion file the server leaves out", () => {
  const variants = ggufVariants([
    { path: "model-Q4_K_M.gguf", size: 1 },
    { path: "mmproj-F16.gguf", size: 2 },
    { path: "MTP-Q8_0.gguf", size: 1 },
    { path: "dflash/model-Q4_K_M.gguf", size: 3 },
    { path: "engram/model-Q8_0.gguf", size: 5 },
    { path: "Engram/model-Q8_0.gguf", size: 5 },
    { path: "model-Q4_K_M-ngram.gguf", size: 6 },
    { path: "model-Q4_K_M_ngram.gguf", size: 6 },
    { path: "model-Q4_K_M-imatrix.gguf", size: 4 },
    { path: "Qwen-IQ2_S-mtp.gguf", size: 2 },
  ]);
  deepStrictEqual(variants.map(({ files }) => files), [
    ["model-Q4_K_M.gguf"],
    ["Qwen-IQ2_S-mtp.gguf"],
    ["model-Q4_K_M-imatrix.gguf"],
  ]);
});

test("the fit panel's companion rule is a copy of the server's rule", () => {
  const source = readFileSync(new URL("../../engine/src/server/fetch_name.rs", import.meta.url), "utf8");
  // Only the server's own rule counts: an unrelated `starts_with` elsewhere in the file is no divergence.
  const start = source.indexOf("fn is_auxiliary(");
  const end = source.indexOf("\n}\n", start);
  const rule = start < 0 || end < 0 ? "" : source.slice(start, end);
  const serverPrefixes = [...rule.matchAll(/part\.starts_with\("([a-z]+)"\)/g)].map(([, prefix]) => prefix);
  const tokenLine = /let is_companion_token = \|token: &str\| matches!\(token, ([^)]*)\);/.exec(rule)?.[1] ?? "";
  const serverTokens = [...tokenLine.matchAll(/"([a-z]+)"/g)].map(([, token]) => token);
  const align = "companionPrefixes and companionTokens in model-fit.ts must list the server's rule in its order";
  deepStrictEqual(companionPrefixes, serverPrefixes, align);
  deepStrictEqual(companionTokens, serverTokens, align);
});

function job(overrides: Partial<HubDownloadJob>): HubDownloadJob {
  return { id: 1, repo: "org/name", revision: "main", state: "downloading", ...overrides };
}

test("download status lines carry the counters the GUI polls", () => {
  strictEqual(statusOf(job({ files_done: 0, files_total: 2, bytes: 0, bytes_total: 10 })), "0/2 files, 0 B of 10 B");
  strictEqual(statusOf(job({ state: "done" })), "done");
  strictEqual(statusOf(job({ state: "cancelled" })), "cancelled");
  strictEqual(
    statusOf(job({ state: "failed", detail: "hub returned 429" })),
    "hub returned 429",
  );
  strictEqual(
    statusOf(job({
      state: "downloading",
      files_done: 3, files_total: 10,
      bytes: 2 * 1024 ** 3, bytes_total: 5 * 1024 ** 3,
    })),
    "3/10 files, 2.0 GiB of 5.0 GiB",
  );
  strictEqual(
    statusOf(job({
      state: "downloading",
      files_done: 1, files_total: 2,
      bytes: 1024, bytes_total: 4096,
      current_file: "model-00001-of-00002.gguf",
    })),
    "1/2 files, 1 KiB of 4 KiB — model-00001-of-00002.gguf",
  );
});

test("hub search builds the hub's own filter and sort query", async () => {
  const original = globalThis.fetch;
  let target = "";
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    target = String(input);
    return new Response(JSON.stringify({ results: [] }), { status: 200 });
  }) as typeof fetch;
  try {
    await searchHubModels("qwen 36", { gguf: true, exl3: false });
    strictEqual(target, "/v1/hf/search?q=qwen+36&gguf=true");
    await searchHubModels("gpt2", {});
    strictEqual(target, "/v1/hf/search?q=gpt2");
    await searchHubModels("", { gguf: true, sort: "downloads" });
    strictEqual(target, "/v1/hf/search?gguf=true&sort=downloads");
  } finally {
    globalThis.fetch = original;
  }
});

test("a download starts as a POST with repo or selective quant files", async () => {
  const original = globalThis.fetch;
  let method = "";
  let body = "";
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    method = (init?.method ?? "GET").toUpperCase();
    body = String(init?.body ?? "");
    return new Response(
      JSON.stringify({ id: 7, repo: "org/name", revision: "main" }),
      { status: 202 },
    );
  }) as typeof fetch;
  try {
    const started = await startHubDownload("org/name");
    strictEqual(method, "POST");
    strictEqual(body, JSON.stringify({ repo: "org/name" }));
    strictEqual(started.id, 7);

    await startHubDownload("org/name", undefined, ["model-Q4_K_M.gguf"]);
    strictEqual(body, JSON.stringify({ repo: "org/name", files: ["model-Q4_K_M.gguf"] }));
  } finally {
    globalThis.fetch = original;
  }
});

test("an unavailable download size does not display a zero-byte total", () => {
  strictEqual(statusOf(job({ bytes: 1024 })), "1 KiB received");
  strictEqual(statusOf(job({ current_file: "config.json" })), "Preparing download — config.json");
});

test("a stop says when the card memory stays held until the server restarts", () => {
  strictEqual(stoppedLine("e1", { memory_released: true }), "Engine e1 stopped.");
  strictEqual(
    stoppedLine("q36", {
      memory_released: false,
      note: "stopped; card memory returns when the server process restarts",
    }),
    "Engine q36 stopped; card memory returns when the server process restarts",
  );
  strictEqual(stopQuestion("e1", false), "Stop engine e1? Running jobs on it are cancelled.");
  strictEqual(stopQuestion("q36", true).includes("not returned until the server process restarts"), true);
});

test("the page offers Serve only for a complete snapshot of a known family", () => {
  strictEqual(
    snapshotStatus({ complete: true, servable: true, families: ["qwen3_6_35b_a3b"] }),
    "serves as qwen3_6_35b_a3b",
  );
  strictEqual(
    snapshotStatus({ complete: false, servable: false, families: [] }).startsWith("incomplete"),
    true,
  );
  strictEqual(
    snapshotStatus({ complete: true, servable: false, families: [] }),
    "no family of this build recognises it",
  );
});

test("buildServeRequest omits blank options and passes valid context_limit and kv_dtype", () => {
  deepStrictEqual(buildServeRequest("/cache/snap"), { model_dir: "/cache/snap" });
  deepStrictEqual(
    buildServeRequest("/cache/snap", { contextLimit: "65536", kvDtype: "q8" }),
    { model_dir: "/cache/snap", context_limit: 65536, kv_dtype: "q8" },
  );
  deepStrictEqual(
    buildServeRequest("/cache/snap", { contextLimit: "-5", kvDtype: "" }),
    { model_dir: "/cache/snap" },
  );
});

test("engineDetailLine distinguishes supervised workers from in-process runtime engines", () => {
  strictEqual(
    engineDetailLine({
      id: "w1",
      model: "flash",
      model_dir: "/m",
      state: "ready",
      context_limit: 32768,
      runtime_added: true,
      memory_held_until_restart: false,
      supervised: true,
    }),
    "w1 · 33k token context · Supervised worker (frees memory on stop)",
  );
  strictEqual(
    engineDetailLine({
      id: "e1",
      model: "q36",
      model_dir: "/m",
      state: "loading",
      runtime_added: false,
      memory_held_until_restart: true,
    }),
    "e1 · context pending · Server config",
  );
});

test("launchCapabilitiesFor returns only server-advertised options per family", () => {
  const families = {
    qwen3_6_35b_a3b: { context_limit: true, kv_dtypes: ["f32", "bf16", "q8"] },
    raon_1: { context_limit: true, kv_dtypes: [] },
  };
  deepStrictEqual(launchCapabilitiesFor(["qwen3_6_35b_a3b"], families), {
    contextLimit: true,
    kvDtypes: ["f32", "bf16", "q8"],
  });
  deepStrictEqual(launchCapabilitiesFor(["raon_1"], families), {
    contextLimit: true,
    kvDtypes: [],
  });
  deepStrictEqual(launchCapabilitiesFor(["unknown_family"], families), {
    contextLimit: false,
    kvDtypes: [],
  });
  deepStrictEqual(launchCapabilitiesFor(["qwen3_6_35b_a3b"], undefined), {
    contextLimit: false,
    kvDtypes: [],
  });
});

test("buildServeRequest includes optional family and trims model_dir", () => {
  deepStrictEqual(
    buildServeRequest(" /models/qwen3.6 ", { family: "qwen3_6_35b_a3b", kvDtype: "q8" }),
    { model_dir: "/models/qwen3.6", family: "qwen3_6_35b_a3b", kv_dtype: "q8" },
  );
});

test("filterCachedModels filters by servability and repo substring", () => {
  const models = [
    {
      repo: "unsloth/Qwen3.6-GGUF",
      bytes: 100,
      refs: [],
      snapshots: [{ commit: "a", path: "/a", gguf: ["m.gguf"], complete: true, servable: true, families: ["qwen3_6_35b_a3b"] }],
    },
    {
      repo: "org/incomplete-repo",
      bytes: 50,
      refs: [],
      snapshots: [{ commit: "b", path: "/b", gguf: [], complete: false, servable: false, families: [] }],
    },
  ];
  strictEqual(filterCachedModels(models, "all", "").length, 2);
  strictEqual(filterCachedModels(models, "servable", "").map((m) => m.repo).join(","), "unsloth/Qwen3.6-GGUF");
  strictEqual(filterCachedModels(models, "other", "").map((m) => m.repo).join(","), "org/incomplete-repo");
  strictEqual(filterCachedModels(models, "all", "qwen").map((m) => m.repo).join(","), "unsloth/Qwen3.6-GGUF");
});

test("removeHubCache sends DELETE /v1/hf/cache and removeCacheQuestion names size", async () => {
  strictEqual(
    removeCacheQuestion("org/model", 2 * 1024 ** 3),
    "Remove org/model from the local cache? This deletes 2.0 GiB from disk.",
  );
  const original = globalThis.fetch;
  let method = "";
  let target = "";
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    method = (init?.method ?? "GET").toUpperCase();
    target = String(input);
    return new Response(
      JSON.stringify({ repo: "org/model", removed: true, freed_bytes: 1024 }),
      { status: 200 },
    );
  }) as typeof fetch;
  try {
    const res = await removeHubCache("org/model");
    strictEqual(method, "DELETE");
    strictEqual(target, "/v1/hf/cache?repo=org%2Fmodel");
    strictEqual(res.removed, true);
    strictEqual(res.freed_bytes, 1024);
  } finally {
    globalThis.fetch = original;
  }
});
