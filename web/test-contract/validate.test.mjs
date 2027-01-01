// The contract script against an engine that follows the contract, and against one that breaks
// a rule. The fixture is not the real engine: it answers with bodies the contract's own schemas
// allow, which is what lets the session rules — which the qualification engine cannot serve —
// be exercised.
import test from "node:test";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { startFakeEngine } from "./fake-engine.mjs";
import { redactLineWith, redactWith } from "./redact.mjs";

const script = fileURLToPath(new URL("./validate.mjs", import.meta.url));
const contract = JSON.parse(readFileSync(new URL("../../engine/src/server/testdata/openapi.json", import.meta.url), "utf8"));
const REFERENCES = "every reference in the contract resolves";
const THINK = "think text arrives in reasoning_content and never in content";
const CUT = "a stream the client cut off after its first text is recorded as cancelled";
const COOKIE = "POST /v1/web-session sets an HttpOnly, SameSite=Strict session cookie";
const ALONE = "the session cookie authenticates a request on its own";
const REVOKED = "DELETE /v1/web-session with the cookie revokes it";
const AFTER = "the revoked session no longer authenticates";
const MODEL = "the model of the engine that served the completion is identified";
// The probes a run makes only against a server that requires a key, and the ones it makes only
// against a server that requires none.
const KEYED_ONLY = ["GET /v1/models without a key is refused", "GET /v1/models with a wrong key is refused", ALONE, AFTER];
const KEYLESS = ["GET /v1/models answers without a key", "GET /v1/models with the session cookie answers without a key", "GET /v1/models with the revoked cookie answers without a key"];
const ATTRIBUTION = "the process that listens on the base's address and port is the binary named on the command line";
// Every probe a run against the fixture makes, by name. A run that made fewer, or other, probes
// is not this run, whatever its counts say.
const PROBES = [
  "every reference in the contract resolves",
  "GET /health answers without a key",
  "GET /ready answers without a key",
  "GET /v1/models without a key is refused",
  "GET /v1/models with a wrong key is refused",
  "GET /v1/models",
  "GET /v1/system",
  "GET /v1/engines",
  "GET /v1/telemetry",
  "GET /v1/recent-requests",
  "GET /v1/logs",
  "GET /v1/hf/cache",
  "GET /v1/hf/downloads",
  "GET /v1/route-trace answers with a trace or with none",
  "GET /metrics answers with the Prometheus text the contract promises",
  "POST /v1/chat/completions answers with a completion",
  "POST /v1/chat/completions with stream answers with chunks that follow the contract",
  "think text arrives in reasoning_content and never in content",
  "POST /v1/chat/completions with an unknown model is not found",
  "POST /v1/chat/completions with a body that is not JSON is a bad request",
  "POST /v1/chat/completions with a token limit out of range is a bad request",
  "a stream the client cut off after its first text is recorded as cancelled",
  "GET /v1/sampler-trace for a completed request answers with a trace or with none",
  "POST /v1/web-session sets an HttpOnly, SameSite=Strict session cookie",
  "the session cookie authenticates a request on its own",
  "DELETE /v1/web-session with the cookie revokes it",
  "the revoked session no longer authenticates",
  "the process that listens on the base's address and port is the binary named on the command line",
  "the model of the engine that served the completion is identified",
];

const runScript = promisify(execFile);
// A run that exits 0 resolves without a code. A run that fails rejects with the code, or with its signal.
const exitStatus = (run) => (run instanceof Error ? (run.signal ? null : run.code) : 0);

async function check(breakRule, { key = "fake-key", revision = "fixture", modelDir = null } = {}) {
  const dir = mkdtempSync(join(tmpdir(), "fifi-contract-test-"));
  const recordPath = join(dir, "record.json");
  const engine = await startFakeEngine({ contract, key, breakRule, modelDir });
  let status;
  try {
    // The fixture shares this process, so the script must run without holding the loop.
    const run = await runScript(process.execPath, [script, "--base", `http://127.0.0.1:${engine.port}`, "--key", key, "--binary", process.execPath, "--revision", revision, "--record", recordPath], { encoding: "utf8" }).catch((err) => err);
    status = exitStatus(run);
    assert.equal(((run.stdout ?? "") + (run.stderr ?? "")).includes(key), false, "the key must not reach the output");
  } finally {
    await engine.close();
  }
  const record = JSON.parse(readFileSync(recordPath, "utf8"));
  rmSync(dir, { recursive: true, force: true });
  return { status, record, result: (name) => record.results.find((entry) => entry.probe === name) };
}

test("the exit status of a run is read from either end of the promise", async () => {
  // A run that exits 0 resolves. A run that exits 1 rejects with its code. A killed run rejects with its signal.
  // A command that cannot be spawned rejects with a string code.
  const run = (code) => runScript(process.execPath, ["-e", code]).catch((err) => err);
  assert.equal(exitStatus(await run("process.exit(0)")), 0);
  assert.equal(exitStatus(await run("process.exit(1)")), 1);
  assert.equal(exitStatus(await run("process.kill(process.pid, 'SIGKILL')")), null);
  assert.equal(exitStatus(await runScript("/nonexistent/fifi-contract-probe", []).catch((err) => err)), "ENOENT");
});

test("an engine that follows the contract passes every probe the contract itself can satisfy", { timeout: 180_000 }, async () => {
  const { status, record, result } = await check(null);
  assert.deepEqual(record.results.map((entry) => entry.probe).sort(), [...PROBES].sort());
  // The binary is attributed to the process that serves the requests only when every process
  // of that socket's user could be inspected. On a host where some cannot be looked into, that
  // probe is unexercised, and the run does not pass by that rule.
  const listener = record.binary.listening_process;
  const established = listener.pid !== undefined && listener.inspection?.not_inspectable === 0;
  // The run exits 0 only when nothing failed and no rule went unexercised.
  assert.equal(status, established ? 0 : 1);
  assert.equal(result(ATTRIBUTION)?.ok, established ? true : null);
  assert.equal(record.binary.same, established ? true : null);
  assert.equal(record.binary.attribution, established ? "listener established" : "listener not established");
  const others = record.results.filter((entry) => entry.probe !== ATTRIBUTION);
  assert.deepEqual(others.filter((entry) => entry.ok !== true), []);
  assert.equal(record.summary.unexercised, established ? 0 : 1);
  assert.equal(record.summary.failed, 0);
  assert.equal(result(REFERENCES)?.ok, true);
  for (const probe of [COOKIE, ALONE, REVOKED, AFTER]) {
    assert.equal(result(probe)?.ok, true, probe);
  }
  assert.equal(record.served.model, "fake-model");
  // The record of a stopped run goes through the same redaction as everything else: the path
  // of the record is checked by the run itself, which refuses to write a record holding the key.
});

test("a server that requires no key answers the model list without one", { timeout: 180_000 }, async () => {
  const { status, record, result } = await check("keyless");
  const expected = [...PROBES.filter((name) => !KEYED_ONLY.includes(name)), ...KEYLESS].sort();
  assert.deepEqual(record.results.map((entry) => entry.probe).sort(), expected);
  for (const probe of KEYLESS) assert.equal(result(probe)?.ok, true, probe);
  // The refusals a keyless server does not make are not asked for.
  for (const probe of KEYED_ONLY) assert.equal(result(probe), undefined, probe);
  const listener = record.binary.listening_process;
  const established = listener.pid !== undefined && listener.inspection?.not_inspectable === 0;
  assert.equal(status, established ? 0 : 1);
  const others = record.results.filter((entry) => entry.probe !== ATTRIBUTION);
  assert.deepEqual(others.filter((entry) => entry.ok !== true), []);
});

test("an engine whose last stream chunk carries text is reported", { timeout: 180_000 }, async () => {
  const { status, result } = await check("final-delta");
  const entry = result("POST /v1/chat/completions with stream answers with chunks that follow the contract");
  assert.equal(entry?.ok, false);
  assert.equal(status, 1);
});

test("an engine whose session cookie is not HttpOnly is reported", { timeout: 180_000 }, async () => {
  const { status, result } = await check("session-flags");
  const entry = result("POST /v1/web-session sets an HttpOnly, SameSite=Strict session cookie");
  assert.equal(entry?.ok, false);
  assert.equal(status, 1);
});

test("an engine whose cookie-authenticated models answer breaks the contract is reported", { timeout: 180_000 }, async () => {
  const { status, result } = await check("cookie-models-malformed");
  assert.equal(result(ALONE)?.ok, false);
  assert.equal(result(ALONE)?.status, 200);
  assert.equal(result(REVOKED)?.ok, true);
  assert.equal(status, 1);
});

test("an engine whose recent-requests answer breaks the contract is reported wherever it is read", { timeout: 180_000 }, async () => {
  const { status, result } = await check("recent-requests-malformed");
  assert.equal(result("GET /v1/recent-requests")?.ok, false);
  const cut = result(CUT);
  assert.equal(cut?.ok, false);
  // The row itself is there and says the stream was cancelled: what fails the probe is the
  // schema of the answer it was found in.
  assert.equal(cut?.outcome_is_cancelled, true);
  assert.ok(cut.errors.some((error) => error.includes("stream") && error.includes("boolean")), JSON.stringify(cut.errors));
  assert.equal(cut.errors.includes("the recent-request row is missing"), false);
  assert.equal(status, 1);
});

test("an engine whose answer to a revoked session cookie breaks the contract is reported", { timeout: 180_000 }, async () => {
  const { status, result } = await check("revoked-cookie-malformed");
  const after = result(AFTER);
  assert.equal(after?.status, 401);
  assert.equal(after?.ok, false);
  assert.ok(after.errors.some((error) => error.includes("expected object")), JSON.stringify(after.errors));
  assert.equal(result(ALONE)?.ok, true);
  assert.equal(status, 1);
});

test("a stopped run whose record cannot be written does not print the key", { timeout: 180_000 }, async () => {
  // The key is a word of the message itself: only a removal applied to the whole line keeps
  // it out.
  const key = "record";
  const dir = mkdtempSync(join(tmpdir(), "fifi-contract-test-"));
  writeFileSync(join(dir, "not-a-directory"), "x");
  const recordPath = join(dir, "not-a-directory", "record.json");
  const engine = await startFakeEngine({ contract, key, breakRule: "stop-midway" });
  let run;
  try {
    run = await runScript(process.execPath, [script, "--base", `http://127.0.0.1:${engine.port}`, "--key", key, "--binary", process.execPath, "--revision", "fixture", "--record", recordPath], { encoding: "utf8" }).catch((err) => err);
  } finally {
    await engine.close();
  }
  assert.equal(run.code, 1);
  const output = (run.stdout ?? "") + (run.stderr ?? "");
  assert.equal(output.includes(key), false, "the key must not reach the output");
  assert.match(output, /could not be written/);
  rmSync(dir, { recursive: true, force: true });
});

test("an engine that gives no session has its session rules reported as unexercised", { timeout: 180_000 }, async () => {
  const { status, record, result } = await check("no-session");
  assert.equal(result("POST /v1/web-session answers that it is refused, as the contract lists")?.ok, true);
  for (const probe of [COOKIE, ALONE, REVOKED, AFTER]) assert.equal(result(probe)?.ok, null, probe);
  // The rules that were not asked for are counted as unexercised, not left out.
  assert.ok(record.summary.unexercised >= 4);
  assert.equal(status, 1);
});

test("an engine that leaves think tags in the answer text is reported", { timeout: 180_000 }, async () => {
  const { status, result } = await check("think-tags");
  const entry = result(THINK);
  assert.equal(entry?.ok, false);
  assert.ok(entry.errors.some((error) => error.includes("think tags")));
  assert.equal(status, 1);
});

test("an engine that sends think text and answer text in one chunk is not reported for it", { timeout: 180_000 }, async () => {
  const { result } = await check("mixed-delta");
  const entry = result(THINK);
  assert.equal(entry?.ok, true);
  assert.equal(entry.think_events, 1);
});

test("an engine that answers the cut-off request with a completion that breaks the contract is reported", { timeout: 180_000 }, async () => {
  const { status, result } = await check("cut-json-malformed");
  const entry = result(CUT);
  assert.equal(entry?.status, 200);
  assert.equal(entry?.aborted, false);
  assert.equal(entry?.ok, false);
  assert.ok(entry.errors.some((error) => error.includes("choices") && error.includes("array")), JSON.stringify(entry.errors));
  assert.equal(status, 1);
});

test("an engine that answers the cut-off request with a completion that follows the contract leaves the cut unexercised", { timeout: 180_000 }, async () => {
  const { result } = await check("cut-json");
  const entry = result(CUT);
  assert.equal(entry?.status, 200);
  assert.equal(entry?.aborted, false);
  assert.equal(entry?.ok, null);
  assert.deepEqual(entry.errors, ["the engine did not answer the stream, so the cut was not exercised"]);
});

test("a key as short as a letter does not reach the output through what stands in for it", { timeout: 180_000 }, async () => {
  // What stands in for the key must not hold the key: the usual "[redacted]" holds an "a".
  // The record's own field names hold the letter too, so the run refuses to write it.
  const key = "a";
  const dir = mkdtempSync(join(tmpdir(), "fifi-contract-test-"));
  const recordPath = join(dir, "record.json");
  const engine = await startFakeEngine({ contract, key, breakRule: null });
  let run;
  try {
    run = await runScript(process.execPath, [script, "--base", `http://127.0.0.1:${engine.port}`, "--key", key, "--binary", process.execPath, "--revision", key, "--record", recordPath], { encoding: "utf8" }).catch((err) => err);
  } finally {
    await engine.close();
  }
  const output = (run.stdout ?? "") + (run.stderr ?? "");
  assert.equal(output.includes(key), false, "the key must not reach the output");
  assert.equal(run.code, 2);
  assert.match(output, /not written/);
  assert.equal(existsSync(recordPath), false);
  rmSync(dir, { recursive: true, force: true });
});

test("a key that holds every printable character does not come back through the text around its removal", { timeout: 180_000 }, async () => {
  // No printable stand-in is left for such a key. Removing the key from between its own first
  // character and its own rest would join them into the key again.
  const key = Array.from({ length: 95 }, (_, at) => String.fromCharCode(32 + at)).join("");
  const dir = mkdtempSync(join(tmpdir(), "fifi-contract-test-"));
  const recordPath = join(dir, key[0] + key + key.slice(1));
  const engine = await startFakeEngine({ contract, key, breakRule: null });
  let run;
  try {
    run = await runScript(process.execPath, [script, "--base", `http://127.0.0.1:${engine.port}`, "--key", key, "--binary", process.execPath, "--revision", "fixture", "--record", recordPath], { encoding: "utf8" }).catch((err) => err);
  } finally {
    await engine.close();
  }
  const output = (run.stdout ?? "") + (run.stderr ?? "");
  assert.equal(output.includes(key), false, "the key must not reach the output");
  assert.match(output, /record written to/);
  rmSync(dir, { recursive: true, force: true });
});

test("lines printed one after the other do not join into a key that holds a line ending", () => {
  const lines = [
    "PASS  every reference in the contract resolves",
    "FAIL  GET /health answers without a key",
    "",
    "resolves",
    "PASS  GET /ready answers without a key",
    "record written to /tmp/a resolves",
  ];
  for (const key of ["\n", "\n\n", "resolves\nPASS", "resolves\nFAIL", "resolves\n", "\nPASS", "a\nb\nc", "resolves\n\nPASS", "a\nb", "b\nc"]) {
    const { stdout } = redactLineWith(key);
    const printed = lines.map((text) => stdout(text)).join("");
    assert.equal(printed.includes(key), false, JSON.stringify(key) + " in " + JSON.stringify(printed));
  }
});

test("two lines of one stream do not join into a key across a line printed to the other stream", () => {
  // A reader is given one stream at a time: the end of one of its lines and the start of its
  // next make the key, whatever the other stream was given in between. A reader that is given
  // both streams as one is kept from the key as well.
  const key = "key\nrecord of the stopped run written to";
  const { stdout, stderr } = redactLineWith(key);
  const first = stdout("PASS  GET /health answers without a key");
  const between = stderr("the contract run stopped: the engine went away");
  const second = stdout("record of the stopped run written to /tmp/a");
  assert.ok(first.endsWith("without a key\n") && second.includes("record of the stopped run written to"), "the lines the key was to be found between were not printed");
  assert.equal((first + second).includes(key), false, "the key was put together in standard output");
  assert.equal(between.includes(key), false, "the key reached standard error");
  assert.equal((first + between + second).includes(key), false, "the key was put together in both streams as one");
});

test("the end of one stream does not join with the start of the other into the key, in either order of printing", () => {
  // A caller that captures the two streams separately may join them, one whole stream after the
  // other: the end of what one stream was given and the start of what the other was given then
  // meet, whichever of the two was printed first. The key's part in the other stream may also
  // be longer than that stream's first line.
  for (const key of ["record.json\nthe contract run stopped:", "record.json\nthe contract run\nstopped:"]) {
    for (const stderrFirst of [false, true]) {
      const { stdout, stderr } = redactLineWith(key);
      const outLine = () => stdout("record of the stopped run written to /tmp/record.json");
      const errLines = () => [stderr("the contract run"), stderr("stopped: not every probe was run")];
      let out;
      let err;
      if (stderrFirst) {
        err = errLines().join("");
        out = outLine();
      } else {
        out = outLine();
        err = errLines().join("");
      }
      assert.ok(out.includes("record of the stopped run written to") && err.includes("the contract run") && err.includes("not every probe was run"), "the lines the key was to be found between were not printed");
      assert.equal(out.includes(key), false, "the key reached standard output");
      assert.equal(err.includes(key), false, "the key reached standard error");
      assert.equal((out + err).includes(key), false, "the key was put together from standard output followed by standard error");
      assert.equal((err + out).includes(key), false, "the key was put together from standard error followed by standard output");
    }
  }
});

test("the end of one stream does not join with the start of the other into the key, whichever stream holds which part of it", () => {
  // Every stream ends with the line ending of its last line, and a key can begin with that
  // ending, hold it in its middle, or be made of the end of one stream and the start of the
  // other in either order: what sets the two streams apart must then come at the very end of
  // what the stream was given. The key's part in either stream may also be longer than one line
  // of it, and the two streams may be printed in either order.
  const cases = [
    // The key, the lines of the stream whose whole output comes first when the two are joined,
    // and the lines of the stream that comes second.
    ["\nthe contract run stopped:", ["record of the stopped run written to /tmp/record.json"], ["the contract run stopped: the engine went away"]],
    ["\nthe contract run\nstopped:", ["record of the stopped run written to /tmp/record.json"], ["the contract run", "stopped: not every probe was run"]],
    ["stopped run\nwritten to /tmp/record.json\nthe contract run stopped:", ["record of the stopped run", "written to /tmp/record.json"], ["the contract run stopped: the engine went away"]],
    ["\nwritten to /tmp/record.json\nthe contract run stopped:", ["record of the stopped run", "written to /tmp/record.json"], ["the contract run stopped: the engine went away"]],
    ["went away\nrecord of the stopped run", ["the contract run stopped: the engine went away"], ["record of the stopped run written to /tmp/record.json"]],
    ["went away\nrecord of the\nstopped run", ["the contract run stopped: the engine went away"], ["record of the", "stopped run written to /tmp/record.json"]],
  ];
  for (const [key, firstLines, secondLines] of cases) {
    // The case is of a key that the two streams' raw output, one whole stream after the other,
    // does put together: nothing else would be tested by it.
    const raw = firstLines.concat(secondLines).map((text) => text + "\n").join("");
    assert.ok(raw.includes(key), "the case does not put the key together: " + JSON.stringify(key));
    for (const firstIsStdout of [true, false]) {
      for (const stderrFirst of [false, true]) {
        const { stdout, stderr } = redactLineWith(key);
        const outLines = firstIsStdout ? firstLines : secondLines;
        const errLines = firstIsStdout ? secondLines : firstLines;
        let out;
        let err;
        if (stderrFirst) {
          err = errLines.map((text) => stderr(text)).join("");
          out = outLines.map((text) => stdout(text)).join("");
        } else {
          out = outLines.map((text) => stdout(text)).join("");
          err = errLines.map((text) => stderr(text)).join("");
        }
        const where = JSON.stringify({ key, firstIsStdout, stderrFirst });
        assert.ok(outLines.every((text) => out.includes(text)) && errLines.every((text) => err.includes(text)), "the lines the key was to be found between were not printed: " + where);
        assert.equal(out.includes(key), false, "the key reached standard output: " + where);
        assert.equal(err.includes(key), false, "the key reached standard error: " + where);
        assert.equal((out + err).includes(key), false, "the key was put together from standard output followed by standard error: " + where);
        assert.equal((err + out).includes(key), false, "the key was put together from standard error followed by standard output: " + where);
      }
    }
  }
});

test("a run that stops does not put the key together from the end of one stream and the start of the other", { timeout: 180_000 }, async () => {
  // The line that tells of the stopped run's record ends with "record.json", and the line that
  // tells of the stopped run starts with what the key goes on with. The run prints the second
  // line to standard error before the first to standard output: a caller that captures the two
  // streams separately and joins them, standard output first, puts the key together. The key may
  // also begin with the line ending that standard output's last line ends with.
  for (const key of ["record.json\nthe contract run stopped:", "\nthe contract run stopped:"]) {
    const dir = mkdtempSync(join(tmpdir(), "fifi-contract-test-"));
    const recordPath = join(dir, "record.json");
    const engine = await startFakeEngine({ contract, key, breakRule: "stop-at-ready" });
    let run;
    try {
      run = await runScript(process.execPath, [script, "--base", `http://127.0.0.1:${engine.port}`, "--key", key, "--binary", process.execPath, "--revision", "fixture", "--record", recordPath], { encoding: "utf8" }).catch((err) => err);
    } finally {
      await engine.close();
    }
    const out = run.stdout ?? "";
    const err = run.stderr ?? "";
    assert.ok(out.includes("record of the stopped run written to") && out.includes("record.json"), "the run did not print the line the key starts in");
    assert.ok(err.includes("the contract run stopped"), "the run did not print the line the key ends in");
    assert.equal(out.includes(key), false, "the key must not reach standard output: " + JSON.stringify(key));
    assert.equal(err.includes(key), false, "the key must not reach standard error: " + JSON.stringify(key));
    assert.equal((out + err).includes(key), false, "the key must not be put together from standard output followed by standard error: " + JSON.stringify(key));
    assert.equal((err + out).includes(key), false, "the key must not be put together from standard error followed by standard output: " + JSON.stringify(key));
    rmSync(dir, { recursive: true, force: true });
  }
});test("a run that stops does not put the key together in one stream from two lines the other stream came between", { timeout: 180_000 }, async () => {
  // The health line ends with "key", and the line that tells of the stopped run's record starts
  // with what the key goes on with: the two lines of standard output make the key when nothing
  // else is printed between them. The stopped run prints to standard error in between.
  const key = "key\nrecord of the stopped run written to";
  const dir = mkdtempSync(join(tmpdir(), "fifi-contract-test-"));
  const recordPath = join(dir, "record.json");
  const engine = await startFakeEngine({ contract, key, breakRule: "stop-at-ready" });
  let run;
  try {
    run = await runScript(process.execPath, [script, "--base", `http://127.0.0.1:${engine.port}`, "--key", key, "--binary", process.execPath, "--revision", "fixture", "--record", recordPath], { encoding: "utf8" }).catch((err) => err);
  } finally {
    await engine.close();
  }
  assert.equal(run.code, 1);
  const out = run.stdout ?? "";
  const err = run.stderr ?? "";
  assert.ok(out.includes("PASS  GET /health answers without a key"), "the run did not print the line the key starts in");
  assert.ok(out.includes("record of the stopped run written to"), "the run did not print the line the key ends in");
  assert.ok(err.includes("the contract run stopped"), "the run did not print to standard error between the two lines");
  assert.equal(out.includes(key), false, "the key must not reach standard output");
  assert.equal(err.includes(key), false, "the key must not reach standard error");
  assert.equal((out + err).includes(key), false, "the key must not reach both streams as one");
  rmSync(dir, { recursive: true, force: true });
});

test("a key that holds a line ending does not reach the output through the line endings that are printed", { timeout: 180_000 }, async () => {
  // The ending each printed line gets is part of the output: a key made of one reaches every
  // line, and a key that starts with the ending of one line and goes on with the start of the
  // next is put together by the two. The first probe printed is followed by the second, which
  // passes against this fixture whatever the first one's verdict.
  for (const key of ["\n", "\nPASS  GET /health"]) {
    const dir = mkdtempSync(join(tmpdir(), "fifi-contract-test-"));
    const recordPath = join(dir, "record.json");
    const engine = await startFakeEngine({ contract, key, breakRule: null });
    let run;
    try {
      run = await runScript(process.execPath, [script, "--base", `http://127.0.0.1:${engine.port}`, "--key", key, "--binary", process.execPath, "--revision", "fixture", "--record", recordPath], { encoding: "utf8" }).catch((err) => err);
    } finally {
      await engine.close();
    }
    const output = (run.stdout ?? "") + (run.stderr ?? "");
    assert.equal(output.includes(key), false, "the key must not reach the output");
    assert.ok(output.includes("every reference in the contract resolves") && output.includes("PASS  GET /health answers without a key"), "the run did not print the lines the key was to be found between");
    rmSync(dir, { recursive: true, force: true });
  }
});

test("an engine whose cut-off stream carries a chunk that breaks the contract is reported", { timeout: 180_000 }, async () => {
  const { status, result } = await check("cut-chunk-malformed");
  const entry = result(CUT);
  assert.equal(entry?.ok, false);
  assert.ok(entry.errors.some((error) => error.includes("chat.completion.chunk")));
  assert.equal(status, 1);
});

test("the record of a run that stops does not give the key back", { timeout: 180_000 }, async () => {
  // A key as JSON writes it is not the key as it stands: a search of the text for the key does
  // not find it, and whoever parses the record gets it back.
  const key = 'fa"ke\\key';
  const dir = mkdtempSync(join(tmpdir(), "fifi-contract-test-"));
  const recordPath = join(dir, "record.json");
  const engine = await startFakeEngine({ contract, key, breakRule: "stop-midway" });
  let run;
  try {
    run = await runScript(process.execPath, [script, "--base", `http://127.0.0.1:${engine.port}`, "--key", key, "--binary", process.execPath, "--revision", key, "--record", recordPath], { encoding: "utf8" }).catch((err) => err);
  } finally {
    await engine.close();
  }
  assert.equal(run.code, 1);
  assert.equal(((run.stdout ?? "") + (run.stderr ?? "")).includes(key), false, "the key must not reach the output");
  const text = readFileSync(recordPath, "utf8");
  assert.equal(text.includes(key), false);
  assert.equal(text.includes(JSON.stringify(key).slice(1, -1)), false);
  const record = JSON.parse(text);
  const strings = [];
  const walk = (value) => {
    if (typeof value === "string") strings.push(value);
    else if (Array.isArray(value)) value.forEach(walk);
    else if (value !== null && typeof value === "object") for (const [name, item] of Object.entries(value)) { strings.push(name); walk(item); }
  };
  walk(record);
  assert.deepEqual(strings.filter((string) => string.includes(key)), []);
  assert.equal(record.summary.stopped, true);
  assert.ok(record.results.length > 0, "the probes made before the run stopped are kept");
  assert.equal(record.revision.value, redactWith(key)(key));
  rmSync(dir, { recursive: true, force: true });
});

test("a model directory whose weights are a link to a file is identified by what that file holds", { timeout: 180_000 }, async () => {
  const dir = mkdtempSync(join(tmpdir(), "fifi-contract-model-"));
  const elsewhere = join(dir, "elsewhere");
  mkdirSync(elsewhere);
  writeFileSync(join(elsewhere, "weights.gguf"), "not real weights");
  const modelDir = join(dir, "model");
  mkdirSync(modelDir);
  symlinkSync(join(elsewhere, "weights.gguf"), join(modelDir, "weights.gguf"));
  try {
    const { record, result } = await check(null, { modelDir });
    assert.equal(result(MODEL)?.ok, true);
    assert.deepEqual(
      record.model.file_sha256.map((file) => ({ name: file.name, link: file.link, sha256: file.sha256 })),
      [{ name: "weights.gguf", link: true, sha256: createHash("sha256").update("not real weights").digest("hex") }]
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a model directory with a link to a directory inside it is not identified", { timeout: 180_000 }, async () => {
  const dir = mkdtempSync(join(tmpdir(), "fifi-contract-model-"));
  const elsewhere = join(dir, "elsewhere");
  mkdirSync(elsewhere);
  writeFileSync(join(elsewhere, "weights.gguf"), "not real weights");
  const modelDir = join(dir, "model");
  mkdirSync(modelDir);
  writeFileSync(join(modelDir, "config.json"), "{}");
  symlinkSync(elsewhere, join(modelDir, "linked"));
  try {
    const { record, result } = await check(null, { modelDir });
    assert.equal(result(MODEL)?.ok, false);
    assert.equal(record.model.sha256, "not identified");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
