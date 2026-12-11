/**
 * Builders for synthetic Prometheus scrapes. Included only in the test
 * build (tsconfig.test.json); no production module imports it.
 */

/** One sample line with labels in the given order and an optional
 *  explicit timestamp in milliseconds. */
export function sampleLine(
  name: string,
  value: number | string,
  labels: Record<string, string> = {},
  timestampMs?: number
): string {
  const entries = Object.entries(labels);
  const labelText =
    entries.length === 0
      ? ""
      : "{" + entries.map(([key, v]) => key + '="' + v.replace(/\\/g, "\\\\").replace(/"/g, '\\"') + '"').join(",") + "}";
  return name + labelText + " " + value + (timestampMs === undefined ? "" : " " + timestampMs);
}

/** A HELP and TYPE header followed by sample lines. */
export function family(name: string, type: string, lines: string[]): string {
  return ["# HELP " + name + " " + name + " help text", "# TYPE " + name + " " + type, ...lines].join("\n");
}

/** Joins blocks into one scrape text. */
export function scrape(...blocks: string[]): string {
  return blocks.join("\n") + "\n";
}
