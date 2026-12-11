import { test } from "node:test";
import { deepStrictEqual, strictEqual } from "node:assert";
import { MetricsPoller, type FailureKind, type ScrapeText } from "./poller.js";

interface Timer {
  at: number;
  fn: () => void;
}

class FakeClock {
  now = 0;
  private nextId = 1;
  private readonly timers = new Map<number, Timer>();

  readonly setTimer = (fn: () => void, ms: number): number => {
    const id = this.nextId++;
    this.timers.set(id, { at: this.now + ms, fn });
    return id;
  };

  readonly clearTimer = (id: number): void => {
    this.timers.delete(id);
  };

  /** Runs every timer due within `ms`, in time order. */
  advance(ms: number): void {
    const target = this.now + ms;
    for (;;) {
      let due: { id: number; timer: Timer } | null = null;
      for (const [id, timer] of this.timers) {
        if (timer.at <= target && (due === null || timer.at < due.timer.at)) due = { id, timer };
      }
      if (due === null) break;
      this.timers.delete(due.id);
      this.now = due.timer.at;
      due.timer.fn();
    }
    this.now = target;
  }

  /** When the next timer runs, or null when none is scheduled. */
  nextDue(): number | null {
    let next: number | null = null;
    for (const timer of this.timers.values()) {
      if (next === null || timer.at < next) next = timer.at;
    }
    return next;
  }
}

interface Harness {
  poller: MetricsPoller;
  clock: FakeClock;
  scrapes: Array<{ text: string; at: number; fetchMs: number }>;
  failures: FailureKind[];
  calls: number;
  hidden: boolean;
}

function harness(
  fetchText: (signal: AbortSignal) => Promise<ScrapeText> = () => Promise.resolve({ text: "m 1\n" }),
  intervalMs = 5000,
  maxChars = 1_000_000
): Harness {
  const clock = new FakeClock();
  const scrapes: Harness["scrapes"] = [];
  const failures: FailureKind[] = [];
  const h: Harness = { clock, scrapes, failures, calls: 0, hidden: false, poller: null as unknown as MetricsPoller };
  h.poller = new MetricsPoller(
    {
      fetchText: (signal) => {
        h.calls++;
        return fetchText(signal);
      },
      now: () => clock.now,
      setTimer: clock.setTimer,
      clearTimer: clock.clearTimer,
      isHidden: () => h.hidden,
      onScrape: (text, at, fetchMs) => scrapes.push({ text, at, fetchMs }),
      onFailure: (kind) => failures.push(kind),
    },
    { intervalMs, maxChars }
  );
  return h;
}

/** Lets an already-resolved fetch finish its continuation. */
async function flush(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
}

test("start scrapes at once and schedules the next scrape at the interval", async () => {
  const h = harness();
  h.poller.start();
  await flush();
  strictEqual(h.scrapes.length, 1);
  strictEqual(h.scrapes[0]!.at, 0);
  strictEqual(h.clock.nextDue(), 5000);
  h.clock.advance(5000);
  await flush();
  strictEqual(h.scrapes.length, 2);
  strictEqual(h.scrapes[1]!.at, 5000);
  strictEqual(h.clock.nextDue(), 10_000);
});

test("starting in a hidden tab scrapes nothing until the tab comes back", async () => {
  const h = harness();
  h.hidden = true;
  h.poller.start();
  await flush();
  strictEqual(h.calls, 0);
  // The schedule is kept, and each tick finds the tab still hidden.
  strictEqual(h.clock.nextDue(), 5000);
  h.clock.advance(5000);
  await flush();
  strictEqual(h.calls, 0);
  h.hidden = false;
  await h.poller.pollNow();
  strictEqual(h.calls, 1);
  strictEqual(h.scrapes.length, 1);
});

test("only one request runs at a time", async () => {
  let release: (value: ScrapeText) => void = () => {};
  const pending = new Promise<ScrapeText>((resolve) => {
    release = resolve;
  });
  const h = harness(() => pending);
  const first = h.poller.pollNow();
  const second = h.poller.pollNow();
  strictEqual(h.calls, 1);
  release({ text: "m 1\n" });
  await first;
  await second;
  strictEqual(h.scrapes.length, 1);
});

test("a hidden tab skips the scrape and keeps the schedule", async () => {
  const h = harness();
  h.poller.start();
  await flush();
  h.hidden = true;
  h.clock.advance(5000);
  await flush();
  strictEqual(h.scrapes.length, 1);
  strictEqual(h.clock.nextDue(), 10_000);
  h.hidden = false;
  h.clock.advance(5000);
  await flush();
  strictEqual(h.scrapes.length, 2);
});

test("a response that arrives after stop is dropped", async () => {
  let release: (value: ScrapeText) => void = () => {};
  let pending = new Promise<ScrapeText>((resolve) => {
    release = resolve;
  });
  let signal: AbortSignal | null = null;
  const h = harness((s) => {
    signal = s;
    return pending;
  });
  h.poller.start();
  strictEqual(h.calls, 1);
  h.poller.stop();
  strictEqual(signal!.aborted, true);
  release({ text: "m 1\n" });
  await pending;
  await flush();
  strictEqual(h.scrapes.length, 0);
  deepStrictEqual(h.failures, []);
  strictEqual(h.clock.nextDue(), null);
  // The abandoned request does not hold up the next one.
  pending = Promise.resolve({ text: "m 2\n" });
  await h.poller.pollNow();
  strictEqual(h.calls, 2);
  strictEqual(h.scrapes.length, 1);
});

test("invalidating drops the answer in flight and clears the schedule", async () => {
  let release: (value: ScrapeText) => void = () => {};
  let pending = new Promise<ScrapeText>((resolve) => {
    release = resolve;
  });
  const h = harness(() => pending);
  h.poller.start();
  strictEqual(h.calls, 1);
  // The tab was hidden: the poller is still running, but this scrape
  // belongs to before the interruption.
  h.poller.invalidate();
  release({ text: "m 1\n" });
  await pending;
  await flush();
  strictEqual(h.scrapes.length, 0);
  strictEqual(h.clock.nextDue(), null);
  pending = Promise.resolve({ text: "m 2\n" });
  await h.poller.pollNow();
  strictEqual(h.scrapes.length, 1);
  strictEqual(h.scrapes[0]!.text, "m 2\n");
});

test("the request is abandoned at its deadline", async () => {
  const h = harness(
    (signal) =>
      new Promise<ScrapeText>((_, reject) => {
        signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      })
  );
  const running = h.poller.pollNow();
  h.clock.advance(4000);
  await running;
  deepStrictEqual(h.failures, ["timeout"]);
  strictEqual(h.scrapes.length, 0);
});

test("an answer that ignores its deadline is still a timeout", async () => {
  let release: (value: ScrapeText) => void = () => {};
  const pending = new Promise<ScrapeText>((resolve) => {
    release = resolve;
  });
  const h = harness(() => pending);
  const running = h.poller.pollNow();
  h.clock.advance(4000);
  release({ text: "m 1\n" });
  await running;
  deepStrictEqual(h.failures, ["timeout"]);
  strictEqual(h.scrapes.length, 0);
});

test("failures back off up to one minute", async () => {
  const h = harness(() => Promise.reject(new Error("boom")));
  h.poller.start();
  await flush();
  deepStrictEqual(h.failures, ["http"]);
  strictEqual(h.clock.nextDue(), 10_000);
  h.clock.advance(10_000);
  await flush();
  strictEqual(h.clock.nextDue(), 30_000);
  h.clock.advance(20_000);
  await flush();
  strictEqual(h.clock.nextDue(), 70_000);
  h.clock.advance(40_000);
  await flush();
  strictEqual(h.clock.nextDue(), 130_000);
  h.clock.advance(60_000);
  await flush();
  strictEqual(h.clock.nextDue(), 190_000);
});

test("a refused key or a missing route stops the poll until it is started again", async () => {
  const h = harness(() => Promise.reject(Object.assign(new Error("no"), { code: "unauthorized" })));
  h.poller.start();
  await flush();
  deepStrictEqual(h.failures, ["unauthorized"]);
  strictEqual(h.clock.nextDue(), null);
  h.poller.start();
  await flush();
  strictEqual(h.calls, 2);
  strictEqual(h.clock.nextDue(), null);
});

test("an oversized scrape is refused before it reaches the parser", async () => {
  const h = harness(() => Promise.resolve({ text: "x".repeat(50) }), 5000, 10);
  h.poller.start();
  await flush();
  deepStrictEqual(h.failures, ["oversized"]);
  strictEqual(h.scrapes.length, 0);
});

test("failure kinds are classified", async () => {
  const errors: unknown[] = [
    Object.assign(new Error("t"), { name: "TimeoutError" }),
    Object.assign(new Error("a"), { name: "AbortError" }),
    Object.assign(new Error("u"), { code: "unauthorized" }),
    { code: "not_found" },
    { code: "network" },
    new Error("x"),
    // A plain 404 carries no contract code; the status decides.
    Object.assign(new Error("n"), { status: 404, code: "backend_error" }),
    Object.assign(new Error("n"), { status: 405, code: "backend_error" }),
    Object.assign(new Error("u"), { status: 401, code: "backend_error" }),
    Object.assign(new Error("l"), { code: "metrics_too_large" }),
    Object.assign(new Error("s"), { status: 503, code: "backend_error" }),
  ];
  const kinds: FailureKind[] = [];
  for (const error of errors) {
    const h = harness(() => Promise.reject(error));
    await h.poller.pollNow();
    kinds.push(h.failures[0]!);
  }
  deepStrictEqual(kinds, [
    "timeout",
    "timeout",
    "unauthorized",
    "unsupported",
    "network",
    "http",
    "unsupported",
    "unsupported",
    "unauthorized",
    "oversized",
    "http",
  ]);
});

test("changing the interval reschedules and stop cancels", async () => {
  const h = harness();
  h.poller.start();
  await flush();
  strictEqual(h.clock.nextDue(), 5000);
  h.poller.setIntervalMs(10_000);
  strictEqual(h.clock.nextDue(), 10_000);
  h.poller.stop();
  strictEqual(h.clock.nextDue(), null);
});
