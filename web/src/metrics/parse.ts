/**
 * Prometheus text exposition parser (format version 0.0.4).
 *
 * Pure and DOM-free so Node tests exercise it directly. The parser never
 * throws: a line it cannot read is counted in `malformed` and skipped, so
 * one bad line from a newer server cannot blank the whole status bar.
 */

export type MetricType = "counter" | "gauge" | "histogram" | "summary" | "untyped";

/** The suffix a sample carries inside a histogram or summary family. */
export type SampleSuffix = "bucket" | "sum" | "count" | null;

export interface FamilyMeta {
  name: string;
  type: MetricType;
  help: string;
}

export interface Sample {
  /** Family the sample belongs to: its own name, or the base name of a
   *  `_bucket` / `_sum` / `_count` sample whose family declares a type. */
  family: string;
  /** The name exactly as written on the line. */
  name: string;
  /** Label pairs sorted by label name; empty for a label-less sample. */
  labels: ReadonlyArray<readonly [string, string]>;
  value: number;
  /** Explicit sample timestamp in milliseconds, or null when absent. */
  timestampMs: number | null;
  suffix: SampleSuffix;
}

export interface ParsedScrape {
  families: Map<string, FamilyMeta>;
  samples: Sample[];
  /** Lines the parser could not read. */
  malformed: number;
  /** Repeated name and label sets within one scrape; the first wins. */
  duplicates: number;
  /** Length of the parsed text in UTF-16 code units. */
  chars: number;
}

const NAME_RE = /^[a-zA-Z_:][a-zA-Z0-9_:]*$/;
/** A timestamp in the exposition format: a decimal integer. */
const TIMESTAMP_RE = /^[+-]?[0-9]+$/;
const LABEL_RE = /^[a-zA-Z_][a-zA-Z0-9_]*$/;
const FLOAT_RE = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
const SUFFIXES: ReadonlyArray<Exclude<SampleSuffix, null>> = ["bucket", "sum", "count"];
const TYPES: ReadonlyArray<MetricType> = ["counter", "gauge", "histogram", "summary", "untyped"];

function isSpace(code: number): boolean {
  return code === 32 || code === 9;
}

function tokenEnd(line: string, from: number): number {
  let i = from;
  while (i < line.length && !isSpace(line.charCodeAt(i))) i++;
  return i;
}

function parseValue(token: string): number | null {
  if (token === "+Inf" || token === "Inf") return Number.POSITIVE_INFINITY;
  if (token === "-Inf") return Number.NEGATIVE_INFINITY;
  if (token === "NaN") return Number.NaN;
  if (!FLOAT_RE.test(token)) return null;
  return Number(token);
}

/** The canonical identity of a sample: its name and its sorted labels.
 *  The labels are sorted here as well as in the scanner, so a caller that
 *  passes them in exposition order still gets the same key. */
export function seriesKey(name: string, labels: ReadonlyArray<readonly [string, string]>): string {
  if (labels.length === 0) return name;
  const sorted =
    labels.length > 1 ? [...labels].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)) : labels;
  let out = name + "{";
  for (let i = 0; i < sorted.length; i++) {
    const pair = sorted[i]!;
    if (i > 0) out += ",";
    out += pair[0] + '="' + pair[1].replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/\n/g, "\\n") + '"';
  }
  return out + "}";
}

function upsert(families: Map<string, FamilyMeta>, name: string): FamilyMeta {
  const existing = families.get(name);
  if (existing !== undefined) return existing;
  const meta: FamilyMeta = { name, type: "untyped", help: "" };
  families.set(name, meta);
  return meta;
}

/** Reads one `# ...` line. HELP and TYPE update the family table; every
 *  other comment (UNIT, exemplars in comments, free text) is ignored. */
function readMeta(line: string, families: Map<string, FamilyMeta>): void {
  const body = line.slice(1).trimStart();
  const keyword = body.startsWith("HELP") ? "HELP" : body.startsWith("TYPE") ? "TYPE" : null;
  if (keyword === null) return;
  const rest = body.slice(keyword.length).trimStart();
  const end = tokenEnd(rest, 0);
  const name = rest.slice(0, end);
  if (!NAME_RE.test(name)) return;
  const value = rest.slice(end).trim();
  const meta = upsert(families, name);
  if (keyword === "HELP") {
    meta.help = value;
    return;
  }
  const type = TYPES.find((candidate) => candidate === value);
  if (type !== undefined) meta.type = type;
}

interface LabelScan {
  labels: Array<readonly [string, string]>;
  next: number;
}

/** Reads `{k="v",...}` starting at the opening brace. Null when the label
 *  set is unterminated or malformed. */
function readLabels(line: string, open: number): LabelScan | null {
  const labels: Array<readonly [string, string]> = [];
  const n = line.length;
  let i = open + 1;
  for (;;) {
    while (i < n && (isSpace(line.charCodeAt(i)) || line.charCodeAt(i) === 44)) i++;
    if (i >= n) return null;
    if (line.charCodeAt(i) === 125) {
      i++;
      break;
    }
    const eq = line.indexOf("=", i);
    if (eq === -1) return null;
    const key = line.slice(i, eq).trim();
    if (!LABEL_RE.test(key)) return null;
    let j = eq + 1;
    while (j < n && isSpace(line.charCodeAt(j))) j++;
    if (j >= n || line.charCodeAt(j) !== 34) return null;
    j++;
    let value = "";
    let segment = j;
    let closed = false;
    while (j < n) {
      const code = line.charCodeAt(j);
      if (code === 92) {
        if (j + 1 >= n) return null;
        value += line.slice(segment, j);
        const escaped = line.charCodeAt(j + 1);
        value += escaped === 110 ? "\n" : escaped === 92 ? "\\" : escaped === 34 ? '"' : line.charAt(j + 1);
        j += 2;
        segment = j;
        continue;
      }
      if (code === 34) {
        value += line.slice(segment, j);
        j++;
        closed = true;
        break;
      }
      j++;
    }
    if (!closed) return null;
    labels.push([key, value]);
    i = j;
  }
  labels.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  return { labels, next: i };
}

interface RawSample {
  name: string;
  labels: ReadonlyArray<readonly [string, string]>;
  value: number;
  timestampMs: number | null;
}

function readSample(line: string): RawSample | null {
  const n = line.length;
  let i = 0;
  while (i < n && !isSpace(line.charCodeAt(i)) && line.charCodeAt(i) !== 123) i++;
  const name = line.slice(0, i);
  if (!NAME_RE.test(name)) return null;
  let labels: ReadonlyArray<readonly [string, string]> = [];
  if (i < n && line.charCodeAt(i) === 123) {
    const scan = readLabels(line, i);
    if (scan === null) return null;
    labels = scan.labels;
    i = scan.next;
  }
  while (i < n && isSpace(line.charCodeAt(i))) i++;
  const valueEnd = tokenEnd(line, i);
  const value = parseValue(line.slice(i, valueEnd));
  if (value === null) return null;
  i = valueEnd;
  while (i < n && isSpace(line.charCodeAt(i))) i++;
  let timestampMs: number | null = null;
  if (i < n && line.charCodeAt(i) !== 35) {
    const token = line.slice(i, tokenEnd(line, i));
    // The format's timestamp is a decimal integer. A token that is not
    // one leaves the sample's age unknown; it is not a sample without a
    // timestamp, so it is not accepted. Anything after the timestamp is
    // an exemplar or trailing text, and is ignored.
    if (!TIMESTAMP_RE.test(token)) return null;
    const ts = Number(token);
    if (!Number.isSafeInteger(ts)) return null;
    timestampMs = ts;
  }
  // Anything after the timestamp is an exemplar or trailing text; ignored.
  return { name, labels, value, timestampMs };
}

function resolveFamily(name: string, families: Map<string, FamilyMeta>): { family: string; suffix: SampleSuffix } {
  if (families.has(name)) return { family: name, suffix: null };
  for (const suffix of SUFFIXES) {
    if (!name.endsWith("_" + suffix)) continue;
    const base = name.slice(0, name.length - suffix.length - 1);
    const meta = families.get(base);
    if (meta !== undefined && (meta.type === "histogram" || meta.type === "summary")) {
      return { family: base, suffix };
    }
  }
  return { family: name, suffix: null };
}

/** Parses one complete scrape. Samples are resolved to their family after
 *  the whole text is read, so a TYPE line that follows its samples still
 *  classifies them. */
export function parseExposition(text: string): ParsedScrape {
  const families = new Map<string, FamilyMeta>();
  const raw: RawSample[] = [];
  const seen = new Set<string>();
  let malformed = 0;
  let duplicates = 0;
  let start = 0;
  const len = text.length;
  while (start <= len) {
    let end = text.indexOf("\n", start);
    if (end === -1) end = len;
    const line = text.slice(start, end).trim();
    start = end + 1;
    if (line.length === 0) continue;
    if (line.charCodeAt(0) === 35) {
      readMeta(line, families);
      continue;
    }
    const sample = readSample(line);
    if (sample === null) {
      malformed++;
      continue;
    }
    const key = seriesKey(sample.name, sample.labels);
    if (seen.has(key)) {
      duplicates++;
      continue;
    }
    seen.add(key);
    raw.push(sample);
  }
  const samples: Sample[] = raw.map((sample) => {
    const resolved = resolveFamily(sample.name, families);
    return {
      family: resolved.family,
      name: sample.name,
      labels: sample.labels,
      value: sample.value,
      timestampMs: sample.timestampMs,
      suffix: resolved.suffix,
    };
  });
  return { families, samples, malformed, duplicates, chars: len };
}

/** Reads one label from a sample's sorted label list. */
export function labelValue(labels: ReadonlyArray<readonly [string, string]>, name: string): string | undefined {
  for (const pair of labels) {
    if (pair[0] === name) return pair[1];
    if (pair[0] > name) return undefined;
  }
  return undefined;
}
