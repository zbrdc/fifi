import type { MetricsState } from "./diagnostics.js";
import type { PollOutcome, PollReason, TimerPurpose } from "./poller.js";

/**
 * What the metrics pipeline reports about itself to an observer installed
 * on `window.__fifiMetricsObserver`, if there is one: why a request was
 * started, which timer is a request's deadline (with the delay it was
 * set for and the times around installing it) and when a timer has run
 * or been cleared, when the tab has come back, the state the bar has been
 * put in, and how every request ended. The browser check reads these rather than inferring
 * them from timers and from the DOM. An observer is a bystander: the
 * pipeline does nothing else for it.
 */
export type MetricsEvent =
  | {
      type: "timer";
      purpose: TimerPurpose;
      timer: number;
      /** The delay the timer was set for, in milliseconds. */
      delay: number;
      /** `performance.now()` immediately before and after the timer was installed. */
      armedAt: number;
      installedAt: number;
      run: () => void;
    }
  | { type: "timerFired"; purpose: TimerPurpose; timer: number }
  | { type: "timerCleared"; purpose: TimerPurpose; timer: number }
  | { type: "request"; index: number; reason: PollReason }
  /** The tab has become visible and the handler is about to act on it. */
  | { type: "return" }
  | { type: "state"; state: MetricsState; detail: string | null }
  | {
      type: "settled";
      index: number;
      reason: PollReason;
      outcome: PollOutcome;
      state: MetricsState;
      detail: string | null;
      scrapes: number;
      failures: number;
      finished: number;
    };
