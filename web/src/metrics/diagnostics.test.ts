import { test } from "node:test";
import { deepStrictEqual, strictEqual } from "node:assert";
import { RollingStats } from "./diagnostics.js";

test("the first sample is its own median", () => {
  const stats = new RollingStats(4);
  deepStrictEqual(stats.snapshot(), { last: 0, median: 0, max: 0, count: 0 });
  stats.push(5);
  deepStrictEqual(stats.snapshot(), { last: 5, median: 5, max: 5, count: 1 });
});

test("the median of a partly filled ring uses only the samples in it", () => {
  const stats = new RollingStats(4);
  stats.push(10);
  stats.push(2);
  stats.push(6);
  deepStrictEqual(stats.snapshot(), { last: 6, median: 6, max: 10, count: 3 });
});

test("a full ring keeps the newest samples and remembers the maximum", () => {
  const stats = new RollingStats(4);
  for (const value of [1, 2, 3, 4, 5, 6]) stats.push(value);
  // The ring holds 3, 4, 5, 6.
  deepStrictEqual(stats.snapshot(), { last: 6, median: 4.5, max: 6, count: 6 });
  for (const value of [1, 1, 1, 1]) stats.push(value);
  deepStrictEqual(stats.snapshot(), { last: 1, median: 1, max: 6, count: 10 });
});

test("a duration that is not a finite number counts as zero", () => {
  const stats = new RollingStats(2);
  stats.push(Number.NaN);
  stats.push(-3);
  stats.push(4);
  deepStrictEqual(stats.snapshot(), { last: 4, median: 2, max: 4, count: 3 });
});
