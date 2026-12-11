import { test } from "node:test";
import { ok, rejects, strictEqual } from "node:assert";
import { ApiError, getMetricsText, MetricsTooLargeError } from "./api.js";
import { saveApiKey } from "./store.js";

type Fetch = typeof globalThis.fetch;

function withFetch(
  handler: (url: string, init: RequestInit | undefined) => Promise<Response>,
  run: () => Promise<void>
): Promise<void> {
  const original = globalThis.fetch;
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => handler(String(input), init)) as Fetch;
  return run().finally(() => {
    globalThis.fetch = original;
  });
}

test("the scrape is sent to /metrics with the bearer key", async () => {
  let target = "";
  let authorization: string | null = null;
  saveApiKey("secret-key");
  await withFetch(
    async (url, init) => {
      target = url;
      authorization = new Headers(init?.headers).get("Authorization");
      return new Response("fifi_a 1\n", { status: 200 });
    },
    async () => {
      strictEqual((await getMetricsText()).text, "fifi_a 1\n");
    }
  );
  saveApiKey("");
  strictEqual(target, "/metrics");
  strictEqual(authorization, "Bearer secret-key");
});

test("the body is decoded across chunk boundaries", async () => {
  const text = '# HELP fifi_gpu_power_watts power "drawn"\nfifi_gpu_power_watts{gpu="0",name="GeForce RTX é"} 120.5\n';
  const encoder = new TextEncoder();
  const bytes = encoder.encode(text);
  // Split inside the two-byte character.
  const split = encoder.encode(text.slice(0, text.indexOf("é"))).length + 1;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(bytes.slice(0, split));
      controller.enqueue(bytes.slice(split));
      controller.close();
    },
  });
  await withFetch(
    async () => new Response(body, { status: 200 }),
    async () => {
      strictEqual((await getMetricsText()).text, text);
    }
  );
});

test("a body over the limit is cancelled while it is being read", async () => {
  let cancelled = false;
  let produced = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      produced++;
      // Never ends: only the limit stops the read.
      controller.enqueue(new Uint8Array(1024).fill(65));
    },
    cancel() {
      cancelled = true;
    },
  });
  await withFetch(
    async () => new Response(body, { status: 200 }),
    async () => {
      await rejects(
        getMetricsText(undefined, 4096),
        (err: unknown) => err instanceof MetricsTooLargeError && err.limitBytes === 4096
      );
    }
  );
  strictEqual(cancelled, true);
  ok(produced <= 12, "read " + produced + " chunks of 1024 bytes for a 4096 byte limit");
});

test("a declared length over the limit is refused before the body is read", async () => {
  let cancelled = false;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode("fifi_a 1\n"));
      controller.close();
    },
    cancel() {
      cancelled = true;
    },
  });
  await withFetch(
    async () => new Response(body, { status: 200, headers: { "content-length": "100000" } }),
    async () => {
      await rejects(getMetricsText(undefined, 10), MetricsTooLargeError);
    }
  );
  strictEqual(cancelled, true);
});

test("an error body is bounded like a scrape", async () => {
  let cancelled = false;
  let produced = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      produced++;
      // Never ends: only the limit stops the read.
      controller.enqueue(new Uint8Array(16 * 1024).fill(65));
    },
    cancel() {
      cancelled = true;
    },
  });
  await withFetch(
    async () => new Response(body, { status: 500 }),
    async () => {
      await rejects(
        getMetricsText(),
        (err: unknown) => err instanceof ApiError && err.status === 500 && err.code === "backend_error"
      );
    }
  );
  strictEqual(cancelled, true);
  ok(produced <= 8, "read " + produced + " chunks of 16 KiB for a 64 KiB error limit");
});

test("the status decides what an error means when its body cannot be read", async () => {
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      controller.enqueue(new Uint8Array(16 * 1024).fill(65));
    },
    cancel() {},
  });
  await withFetch(
    async () => new Response(body, { status: 401 }),
    async () => {
      await rejects(
        getMetricsText(),
        (err: unknown) => err instanceof ApiError && err.code === "unauthorized" && err.status === 401
      );
    }
  );
});

test("a small error body still supplies its wording", async () => {
  await withFetch(
    async () =>
      new Response(JSON.stringify({ error: { message: "no such route", code: "not_found" } }), { status: 404 }),
    async () => {
      await rejects(
        getMetricsText(),
        (err: unknown) =>
          err instanceof ApiError && err.code === "not_found" && err.message === "no such route" && err.status === 404
      );
    }
  );
});

test("a refused key and an unreachable server keep the API client's error classes", async () => {
  await withFetch(
    async () =>
      new Response(JSON.stringify({ error: { message: "nope", code: "unauthorized" } }), {
        status: 401,
        headers: { "content-type": "application/json" },
      }),
    async () => {
      await rejects(
        getMetricsText(),
        (err: unknown) => err instanceof ApiError && err.code === "unauthorized" && err.status === 401
      );
    }
  );
  await withFetch(
    async () => {
      throw new TypeError("fetch failed");
    },
    async () => {
      await rejects(getMetricsText(), (err: unknown) => err instanceof ApiError && err.code === "network");
    }
  );
});
