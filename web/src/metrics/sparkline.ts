/**
 * Gap-aware sparkline paths in the 100x32 viewBox the Monitor
 * sparklines use, so the status bar reuses their CSS classes and
 * proportions. A null breaks the line: a missing metric is drawn as a
 * hole, never as zero. Given a window, points are placed by their time
 * across it, so a silence is as wide as it was long; without one they
 * are spaced evenly.
 *
 * Pure and DOM-free.
 */

/** Where each value sits on the x axis. */
export interface SparkWindow {
  /** Sample time of each value, in the same order. */
  times: readonly number[];
  from: number;
  to: number;
}

function xOf(i: number, last: number, window: SparkWindow | undefined): number {
  if (window === undefined || window.times.length !== last + 1 || window.to <= window.from) {
    return last === 0 ? 0 : (i / last) * 100;
  }
  const x = ((window.times[i]! - window.from) / (window.to - window.from)) * 100;
  return Math.min(100, Math.max(0, x));
}

/** The largest finite value, or `max` when it is larger. */
function topOf(values: readonly (number | null)[], max?: number): number {
  let top = max ?? 0;
  for (const value of values) {
    if (value !== null && Number.isFinite(value) && value > top) top = value;
  }
  return Math.max(top, 1e-9);
}

function segments(
  values: readonly (number | null)[],
  top: number,
  window: SparkWindow | undefined
): Array<Array<readonly [number, number]>> {
  const out: Array<Array<readonly [number, number]>> = [];
  const last = values.length - 1;
  let current: Array<readonly [number, number]> = [];
  for (let i = 0; i < values.length; i++) {
    const value = values[i]!;
    if (value === null || !Number.isFinite(value)) {
      if (current.length > 0) out.push(current);
      current = [];
      continue;
    }
    const x = xOf(i, last, window);
    const y = 30 - (Math.max(0, value) / top) * 26;
    current.push([x, y]);
  }
  if (current.length > 0) out.push(current);
  return out;
}

/** Half-width of the tick drawn for a run of one point, in viewBox units.
 *  Without it a single sample between two gaps would be invisible. */
const TICK = 0.5;

function tickEdges(x: number): [number, number] {
  return [Math.max(0, x - TICK), Math.min(100, x + TICK)];
}

function lineOf(run: Array<readonly [number, number]>): string {
  if (run.length === 1) {
    const [x0, x1] = tickEdges(run[0]![0]);
    const y = run[0]![1].toFixed(2);
    return "M" + x0.toFixed(2) + "," + y + "L" + x1.toFixed(2) + "," + y;
  }
  let path = "";
  for (let i = 0; i < run.length; i++) {
    const point = run[i]!;
    path += (i === 0 ? "M" : "L") + point[0].toFixed(2) + "," + point[1].toFixed(2);
  }
  return path;
}

/** Line path; one subpath per run of consecutive values. */
export function gapSparkPath(values: readonly (number | null)[], max?: number, window?: SparkWindow): string {
  if (values.length < 2) return "";
  const runs = segments(values, topOf(values, max), window);
  let path = "";
  for (const run of runs) path += lineOf(run);
  return path;
}

/** Filled area under each run, closed along the bottom edge. */
export function gapSparkArea(values: readonly (number | null)[], max?: number, window?: SparkWindow): string {
  if (values.length < 2) return "";
  const runs = segments(values, topOf(values, max), window);
  let path = "";
  for (const run of runs) {
    const first = run[0]!;
    const last = run[run.length - 1]!;
    const [x0, x1] = run.length === 1 ? tickEdges(first[0]) : [first[0], last[0]];
    path += lineOf(run);
    path += "L" + x1.toFixed(2) + ",32L" + x0.toFixed(2) + ",32Z";
  }
  return path;
}

/** Lowest and highest finite value, or null when there is none. */
export function valueRange(values: readonly (number | null)[]): { min: number; max: number } | null {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (value === null || !Number.isFinite(value)) continue;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return min === Number.POSITIVE_INFINITY ? null : { min, max };
}
