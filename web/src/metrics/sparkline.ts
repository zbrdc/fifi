/**
 * Gap-aware sparkline paths in the 100x32 viewBox the Monitor
 * sparklines use, so the status bar reuses their CSS classes and
 * proportions. A null breaks the line: a missing metric is drawn as a
 * hole, never as zero.
 *
 * Pure and DOM-free.
 */

/** The largest finite value, or `max` when it is larger. */
function topOf(values: readonly (number | null)[], max?: number): number {
  let top = max ?? 0;
  for (const value of values) {
    if (value !== null && Number.isFinite(value) && value > top) top = value;
  }
  return Math.max(top, 1e-9);
}

function segments(values: readonly (number | null)[], top: number): Array<Array<readonly [number, number]>> {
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
    const x = last === 0 ? 0 : (i / last) * 100;
    const y = 30 - (Math.max(0, value) / top) * 26;
    current.push([x, y]);
  }
  if (current.length > 0) out.push(current);
  return out;
}

/** Line path; one subpath per run of consecutive values. */
export function gapSparkPath(values: readonly (number | null)[], max?: number): string {
  if (values.length < 2) return "";
  const runs = segments(values, topOf(values, max));
  let path = "";
  for (const run of runs) {
    for (let i = 0; i < run.length; i++) {
      const point = run[i]!;
      path += (i === 0 ? "M" : "L") + point[0].toFixed(2) + "," + point[1].toFixed(2);
    }
  }
  return path;
}

/** Filled area under each run, closed along the bottom edge. */
export function gapSparkArea(values: readonly (number | null)[], max?: number): string {
  if (values.length < 2) return "";
  const runs = segments(values, topOf(values, max));
  let path = "";
  for (const run of runs) {
    if (run.length < 2) continue;
    for (let i = 0; i < run.length; i++) {
      const point = run[i]!;
      path += (i === 0 ? "M" : "L") + point[0].toFixed(2) + "," + point[1].toFixed(2);
    }
    path += "L" + run[run.length - 1]![0].toFixed(2) + ",32L" + run[0]![0].toFixed(2) + ",32Z";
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
