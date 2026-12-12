import { test } from "node:test";
import { deepStrictEqual, rejects, strictEqual } from "node:assert";
import { MetricsPoller, type FailureKind, type RequestInfo, type ScrapeText, type SettledInfo } from "./poller.js";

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
  settled: number;
  started: RequestInfo[];
  settledInfos: SettledInfo[];
  /** Callback order: "scrape", "failure", "settled". */
  order: string[];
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
  const order: string[] = [];
  const h: Harness = { clock, scrapes, failures, calls: 0, settled: 0, started: [], settledInfos: [], order, hidden: false, poller: null as unknown as MetricsPoller };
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
      onScrape: (text, at, fetchMs) => {
        scrapes.push({ text, at, fetchMs });
        order.push("scrape");
      },
      onFailure: (kind) => {
        failures.push(kind);
        order.push("failure");
      },
      onStart: (info) => {
        h.started.push(info);
      },
      onSettled: (info) => {
        h.settled++;
        h.settledInfos.push(info);
        order.push("settled");
      },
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

test("a refusal that reaches an abandoned request after a restart does not close the board", async () => {
  // The abandoned request ignores its cancellation and is refused with 401 after the
  // replacement has begun. A refusal only counts for the generation it was asked in.
  let refuse: (reason: unknown) => void = () => {};
  let signal: AbortSignal | null = null;
  const h = harness((s) => {
    if (signal === null) {
      signal = s;
      return new Promise<ScrapeText>((_resolve, reject) => {
        refuse = reject;
      });
    }
    return Promise.resolve({ text: "m 2\n" });
  });
  h.poller.start();
  strictEqual(h.calls, 1);
  h.poller.stop();
  strictEqual(signal!.aborted, true, "the abandoned request was told to stop");
  h.poller.start();
  strictEqual(h.calls, 2, "the replacement began while the old one was still unanswered");
  refuse(Object.assign(new Error("unauthorized"), { status: 401 }));
  await flush();
  deepStrictEqual(h.failures, [], "the old refusal is not the board's state");
  strictEqual(h.scrapes.length, 1);
  strictEqual(h.scrapes[0]!.text, "m 2\n");
  strictEqual(h.settledInfos.at(-1)?.outcome, "dropped", "the abandoned request settled as dropped");
  // The board is still running: the next interval asks again and that answer is kept.
  h.clock.advance(5000);
  await flush();
  strictEqual(h.calls, 3);
  strictEqual(h.scrapes.length, 2);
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

test("a request is reported as settled once its processing has finished, whatever its outcome", async () => {
  // Ingested: the outcome is reported first, the settlement after it.
  const ok = harness();
  await ok.poller.pollNow();
  strictEqual(ok.calls, 1);
  deepStrictEqual(ok.order, ["scrape", "settled"]);
  deepStrictEqual(ok.started, [{ index: 0, reason: "manual" }]);
  deepStrictEqual(ok.settledInfos, [{ index: 0, reason: "manual", outcome: "ingested" }]);

  // Failed.
  const failed = harness(() => Promise.reject(new Error("down")));
  await failed.poller.pollNow();
  deepStrictEqual(failed.failures, ["http"]);
  deepStrictEqual(failed.order, ["failure", "settled"]);
  deepStrictEqual(failed.settledInfos, [{ index: 0, reason: "manual", outcome: "failed" }]);

  // Abandoned at its deadline.
  const timedOut = harness(
    (signal) =>
      new Promise<ScrapeText>((_, reject) => {
        signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      })
  );
  const timing = timedOut.poller.pollNow();
  timedOut.clock.advance(4000);
  await timing;
  deepStrictEqual(timedOut.failures, ["timeout"]);
  deepStrictEqual(timedOut.order, ["failure", "settled"]);
  deepStrictEqual(timedOut.settledInfos, [{ index: 0, reason: "manual", outcome: "failed" }]);

  // Oversized: refused before it reaches the parser.
  const oversized = harness(() => Promise.resolve({ text: "x".repeat(10) }), 5000, 5);
  await oversized.poller.pollNow();
  deepStrictEqual(oversized.failures, ["oversized"]);
  deepStrictEqual(oversized.order, ["failure", "settled"]);
  deepStrictEqual(oversized.settledInfos, [{ index: 0, reason: "manual", outcome: "failed" }]);

  // Abandoned by a hidden tab: the answer arrives after the interruption and is dropped.
  let release: (value: ScrapeText) => void = () => {};
  const pending = new Promise<ScrapeText>((resolve) => {
    release = resolve;
  });
  const dropped = harness(() => pending);
  dropped.poller.start();
  strictEqual(dropped.settled, 0);
  dropped.poller.invalidate();
  strictEqual(dropped.settled, 0);
  release({ text: "m 1\n" });
  await pending;
  await flush();
  strictEqual(dropped.scrapes.length, 0);
  deepStrictEqual(dropped.order, ["settled"]);
  deepStrictEqual(dropped.settledInfos, [{ index: 0, reason: "start", outcome: "dropped" }]);

  // A call that starts no request, because one is already in flight, is not a settlement.
  const busy = harness(
    (signal) =>
      new Promise<ScrapeText>((_, reject) => {
        signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      })
  );
  const running = busy.poller.pollNow();
  await busy.poller.pollNow();
  strictEqual(busy.calls, 1);
  strictEqual(busy.settled, 0);
  // The ignored call started no request.
  deepStrictEqual(busy.started, [{ index: 0, reason: "manual" }]);
  busy.poller.invalidate();
  await running;
  deepStrictEqual(busy.order, ["settled"]);
  deepStrictEqual(busy.settledInfos, [{ index: 0, reason: "manual", outcome: "dropped" }]);

  // A fetch that never settles, even when it is aborted, is never reported: its processing
  // has not finished.
  const stuck = harness(() => new Promise<ScrapeText>(() => {}));
  void stuck.poller.pollNow();
  stuck.poller.invalidate();
  await flush();
  strictEqual(stuck.settled, 0);
  deepStrictEqual(stuck.order, []);
  deepStrictEqual(stuck.settledInfos, []);
});

test("the return path's deadline is four seconds", async () => {
  let seen: AbortSignal | null = null;
  const h = harness(
    (signal) =>
      new Promise<ScrapeText>((_, reject) => {
        seen = signal;
        signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      })
  );
  const timing = h.poller.pollNow("return");
  h.clock.advance(3999);
  // One millisecond short of the deadline the request has not been abandoned, and no
  // rejection of it can be waiting for its turn either.
  strictEqual(seen!.aborted, false);
  await flush();
  strictEqual(h.settled, 0);
  strictEqual(h.failures.length, 0);
  h.clock.advance(1);
  strictEqual(seen!.aborted, true);
  await timing;
  deepStrictEqual(h.failures, ["timeout"]);
  deepStrictEqual(h.settledInfos, [{ index: 0, reason: "return", outcome: "failed" }]);
});

test("a start callback that throws is a failed request, and the poller keeps going", async () => {
  const h = harness();
  const deps = (h.poller as unknown as { deps: { onStart?: (info: RequestInfo) => void } }).deps;
  deps.onStart = () => {
    throw new Error("start observer failed");
  };
  h.poller.start();
  for (let i = 0; i < 5; i++) await flush();
  // No request was sent; the failure is reported, and the poll is counted as finished.
  strictEqual(h.calls, 0);
  deepStrictEqual(h.failures, ["http"]);
  deepStrictEqual(h.settledInfos, [{ index: 0, reason: "start", outcome: "failed" }]);
  // The poller is neither busy nor stopped: its next poll is scheduled.
  strictEqual(h.clock.nextDue(), 10000);
  h.poller.stop();
});

test("a failure callback that throws still reports a failed request", async () => {
  const h = harness(() => Promise.reject(new Error("down")));
  const deps = (h.poller as unknown as { deps: { onFailure: (kind: FailureKind, message: string) => void } }).deps;
  deps.onFailure = () => {
    throw new Error("failure observer failed");
  };
  await rejects(h.poller.pollNow(), /failure observer failed/);
  deepStrictEqual(h.settledInfos, [{ index: 0, reason: "manual", outcome: "failed" }]);
  // Not busy: the next call starts a request.
  deps.onFailure = () => {
    h.failures.push("http");
  };
  await h.poller.pollNow();
  strictEqual(h.calls, 2);
});

test("a failure callback that throws on an oversized answer is called once", async () => {
  const h = harness(() => Promise.resolve({ text: "x".repeat(11) }), 5000, 10);
  const deps = (h.poller as unknown as { deps: { onFailure: (kind: FailureKind, message: string) => void } }).deps;
  h.poller.start();
  for (let i = 0; i < 5; i++) await flush();
  deepStrictEqual(h.failures, ["oversized"]);
  let calls = 0;
  deps.onFailure = () => {
    calls++;
    throw new Error("failure observer failed");
  };
  await rejects(h.poller.pollNow(), /failure observer failed/);
  strictEqual(calls, 1);
  deepStrictEqual(h.settledInfos, [
    { index: 0, reason: "start", outcome: "failed" },
    { index: 1, reason: "manual", outcome: "failed" },
  ]);
  // One failure was counted, not two: with the first one, the backoff has doubled twice.
  strictEqual(h.clock.nextDue(), 20000);
  h.poller.stop();
});

test("a failure callback that throws on an answer that ignored its deadline is called once", async () => {
  let answer: ((scrape: ScrapeText) => void) | null = null;
  const h = harness(
    () =>
      new Promise<ScrapeText>((resolve) => {
        answer = resolve;
      })
  );
  const deps = (h.poller as unknown as { deps: { onFailure: (kind: FailureKind, message: string) => void } }).deps;
  let calls = 0;
  deps.onFailure = () => {
    calls++;
    throw new Error("failure observer failed");
  };
  const timing = h.poller.pollNow();
  h.clock.advance(4000);
  answer!({ text: "m 1\n" });
  await rejects(timing, /failure observer failed/);
  strictEqual(calls, 1);
  strictEqual(h.scrapes.length, 0);
  deepStrictEqual(h.settledInfos, [{ index: 0, reason: "manual", outcome: "failed" }]);
});

test("a start callback that throws a value that is not an error is still a failed request", async () => {
  const h = harness();
  const deps = (h.poller as unknown as { deps: { onStart?: (info: RequestInfo) => void } }).deps;
  deps.onStart = () => {
    throw null;
  };
  await h.poller.pollNow();
  strictEqual(h.calls, 0);
  deepStrictEqual(h.failures, ["http"]);
  deepStrictEqual(h.settledInfos, [{ index: 0, reason: "manual", outcome: "failed" }]);
});

test("a request reports why it was started", async () => {
  const h = harness();
  h.poller.start();
  for (let i = 0; i < 5; i++) await flush();
  deepStrictEqual(h.started, [{ index: 0, reason: "start" }]);
  // The next poll is the scheduled one.
  h.clock.advance(5000);
  for (let i = 0; i < 5; i++) await flush();
  deepStrictEqual(h.started, [
    { index: 0, reason: "start" },
    { index: 1, reason: "schedule" },
  ]);
  // Coming back to the tab is its own reason.
  await h.poller.pollNow("return");
  deepStrictEqual(h.started[2], { index: 2, reason: "return" });
  deepStrictEqual(h.settledInfos[2], { index: 2, reason: "return", outcome: "ingested" });
  h.poller.stop();
});

test("a settlement callback that throws does not leave the poller busy or unscheduled", async () => {
  const h = harness();
  const deps = (h.poller as unknown as { deps: { onSettled?: () => void } }).deps;
  h.poller.start();
  for (let i = 0; i < 5; i++) await flush();
  strictEqual(h.scrapes.length, 1);
  strictEqual(h.clock.nextDue(), 5000);
  // From here the observer throws, and the poller is running.
  deps.onSettled = () => {
    throw new Error("observer failed");
  };
  h.clock.advance(1000);
  // The error is reported by the promise of the poll that settled.
  await rejects(h.poller.pollNow(), /observer failed/);
  strictEqual(h.scrapes.length, 2);
  // That same request released the poller and scheduled the next poll.
  strictEqual(h.clock.nextDue(), 6000);
  await rejects(h.poller.pollNow(), /observer failed/);
  strictEqual(h.calls, 3);
  h.poller.stop();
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
