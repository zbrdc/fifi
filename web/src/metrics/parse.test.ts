import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import { labelValue, parseExposition, seriesKey, type Sample } from "./parse.js";
import { family, sampleLine, scrape } from "./test-support.js";

function byName(parsed: ReturnType<typeof parseExposition>, name: string): Sample[] {
  return parsed.samples.filter((sample) => sample.name === name);
}

test("reads families, types, and label-less samples", () => {
  const parsed = parseExposition(
    scrape(
      family("fifi_tokens_total", "counter", ["fifi_tokens_total 42"]),
      family("fifi_jobs", "gauge", [sampleLine("fifi_jobs", 3, { engine: "e1", model: "m" })])
    )
  );
  strictEqual(parsed.malformed, 0);
  strictEqual(parsed.duplicates, 0);
  strictEqual(parsed.families.get("fifi_tokens_total")?.type, "counter");
  strictEqual(parsed.families.get("fifi_jobs")?.help, "fifi_jobs help text");
  const scalar = byName(parsed, "fifi_tokens_total")[0]!;
  strictEqual(scalar.value, 42);
  deepStrictEqual(scalar.labels, []);
  strictEqual(scalar.timestampMs, null);
  const labelled = byName(parsed, "fifi_jobs")[0]!;
  deepStrictEqual(labelled.labels, [
    ["engine", "e1"],
    ["model", "m"],
  ]);
});

test("sorts labels and unescapes label values", () => {
  const parsed = parseExposition(
    'm{zeta="z",alpha="a\\"b\\\\c\\nd",empty=""} 1\n'
  );
  const sample = parsed.samples[0]!;
  deepStrictEqual(sample.labels, [
    ["alpha", 'a"b\\c\nd'],
    ["empty", ""],
    ["zeta", "z"],
  ]);
  strictEqual(labelValue(sample.labels, "zeta"), "z");
  strictEqual(labelValue(sample.labels, "missing"), undefined);
});

test("reads every numeric form and the special values", () => {
  const parsed = parseExposition(
    ["a 1", "b 1.5", "c 1e3", "d -2.5E-2", "e +Inf", "f -Inf", "g NaN", "h +7"].join("\n")
  );
  strictEqual(parsed.malformed, 0);
  strictEqual(byName(parsed, "a")[0]!.value, 1);
  strictEqual(byName(parsed, "b")[0]!.value, 1.5);
  strictEqual(byName(parsed, "c")[0]!.value, 1000);
  strictEqual(byName(parsed, "d")[0]!.value, -0.025);
  strictEqual(byName(parsed, "e")[0]!.value, Number.POSITIVE_INFINITY);
  strictEqual(byName(parsed, "f")[0]!.value, Number.NEGATIVE_INFINITY);
  ok(Number.isNaN(byName(parsed, "g")[0]!.value));
  strictEqual(byName(parsed, "h")[0]!.value, 7);
});

test("reads explicit timestamps and ignores exemplars", () => {
  const parsed = parseExposition(
    'm{k="v"} 2 1700000000000 # {trace_id="abc"} 0.5\nn 3 1700000001000\n'
  );
  strictEqual(parsed.malformed, 0);
  strictEqual(byName(parsed, "m")[0]!.timestampMs, 1700000000000);
  strictEqual(byName(parsed, "n")[0]!.timestampMs, 1700000001000);
});

test("counts unreadable lines and keeps the rest", () => {
  const parsed = parseExposition(
    [
      "# a free comment",
      "good 1",
      "bad name 1",
      'unterminated{k="v" 1',
      'novalue{k="v"}',
      'hex 0x10',
      'noquote{k=v} 1',
      "trailing 2 extra",
      "good2 5",
    ].join("\n")
  );
  // The trailing token after a value is a timestamp, so an unreadable
  // one makes the line unreadable too.
  strictEqual(parsed.malformed, 6);
  deepStrictEqual(
    parsed.samples.map((sample) => sample.name),
    ["good", "good2"]
  );
});

test("a sample whose timestamp cannot be read is not a sample", () => {
  const parsed = parseExposition(
    [
      "good 1",
      "badts 2 NaN",
      "infts 3 1e999",
      "hex 4 0x10",
      "exp 5 1e3",
      "frac 6 1.5",
      "huge 7 1700000000000000000000",
      "ok 8 1700000000000",
      "plus 9 +1700000000000",
      "nots 10",
      'exemplar 11 1700000000000 # {trace_id="x"} 0.5',
    ].join("\n")
  );
  // Only a decimal integer is a timestamp; what follows one is ignored.
  strictEqual(parsed.malformed, 6);
  deepStrictEqual(
    parsed.samples.map((sample) => [sample.name, sample.timestampMs]),
    [
      ["good", null],
      ["ok", 1_700_000_000_000],
      ["plus", 1_700_000_000_000],
      ["nots", null],
      ["exemplar", 1_700_000_000_000],
    ]
  );
});

test("keeps the first of a repeated series and counts it", () => {
  const parsed = parseExposition('m{a="1",b="2"} 1\nm{b="2",a="1"} 2\n');
  strictEqual(parsed.duplicates, 1);
  strictEqual(parsed.samples.length, 1);
  strictEqual(parsed.samples[0]!.value, 1);
});

test("handles CRLF, blank lines, and surrounding spaces", () => {
  const parsed = parseExposition("\r\n  m 1  \r\n\r\n# TYPE m gauge\r\n  m2 2\r\n");
  strictEqual(parsed.malformed, 0);
  strictEqual(parsed.samples.length, 2);
  strictEqual(parsed.families.get("m")?.type, "gauge");
});

test("resolves histogram samples to their family, whatever the TYPE order", () => {
  const parsed = parseExposition(
    [
      'h_bucket{le="1"} 1',
      'h_bucket{le="+Inf"} 3',
      "h_sum 2.5",
      "h_count 3",
      "# TYPE h histogram",
      "# TYPE other_count gauge",
      "other_count 9",
    ].join("\n")
  );
  const buckets = parsed.samples.filter((sample) => sample.name === "h_bucket");
  strictEqual(buckets.length, 2);
  ok(buckets.every((sample) => sample.family === "h" && sample.suffix === "bucket"));
  strictEqual(byName(parsed, "h_sum")[0]!.suffix, "sum");
  strictEqual(byName(parsed, "h_count")[0]!.suffix, "count");
  const other = byName(parsed, "other_count")[0]!;
  strictEqual(other.family, "other_count");
  strictEqual(other.suffix, null);
});

test("series keys are stable and escaped", () => {
  strictEqual(
    seriesKey("m", [
      ["b", "2"],
      ["a", 'x"y\\z\n'],
    ]),
    'm{a="x\\"y\\\\z\\n",b="2"}'
  );
  strictEqual(seriesKey("m", []), "m");
});
