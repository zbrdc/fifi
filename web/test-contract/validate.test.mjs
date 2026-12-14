// The contract script against an engine that follows the contract, and against one that breaks
// a rule. The fixture is not the real engine: it answers with bodies the contract's own schemas
// allow, which is what lets the session rules — which the qualification engine cannot serve —
// be exercised.
import test from "node:test";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { startFakeEngine } from "./fake-engine.mjs";

const script = fileURLToPath(new URL("./validate.mjs", import.meta.url));
const contract = JSON.parse(readFileSync(new URL("../../engine/src/server/testdata/openapi.json", import.meta.url), "utf8"));
const REFERENCES = "every reference in the contract resolves";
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

async function check(breakRule) {
  const dir = mkdtempSync(join(tmpdir(), "fifi-contract-test-"));
  const recordPath = join(dir, "record.json");
  const engine = await startFakeEngine({ contract, breakRule });
  let status;
  try {
    // The fixture shares this process, so the script must run without holding the loop.
    const run = await runScript(process.execPath, [script, "--base", `http://127.0.0.1:${engine.port}`, "--key", "fake-key", "--binary", process.execPath, "--revision", "fixture", "--record", recordPath], { encoding: "utf8" }).catch((err) => err);
    status = run.code;
    assert.doesNotMatch((run.stdout ?? "") + (run.stderr ?? ""), /fake-key/, "the key must not reach the output");
  } finally {
    await engine.close();
  }
  const record = JSON.parse(readFileSync(recordPath, "utf8"));
  rmSync(dir, { recursive: true, force: true });
  return { status, record, result: (name) => record.results.find((entry) => entry.probe === name) };
}

test("an engine that follows the contract passes every probe the contract itself can satisfy", { timeout: 180_000 }, async () => {
  const { record, result } = await check(null);
  assert.deepEqual(record.results.map((entry) => entry.probe).sort(), [...PROBES].sort());
  // The binary is attributed to the process that serves the requests only when every process
  // of that socket's user could be inspected. On a host where some cannot be looked into, that
  // probe is unexercised, and the run does not pass by that rule.
  const listener = record.binary.listening_process;
  const established = listener.pid !== undefined && listener.inspection?.not_inspectable === 0;
  assert.equal(result(ATTRIBUTION)?.ok, established ? true : null);
  assert.equal(record.binary.same, established ? true : null);
  assert.equal(record.binary.attribution, established ? "listener established" : "listener not established");
  const others = record.results.filter((entry) => entry.probe !== REFERENCES && entry.probe !== ATTRIBUTION);
  assert.deepEqual(others.filter((entry) => entry.ok !== true), []);
  assert.equal(record.summary.unexercised, established ? 0 : 1);
  assert.equal(record.summary.failed, 1);
  // The engine's own contract names a response it does not define; the script reports that, and
  // it is not this fixture's to fix.
  assert.equal(result(REFERENCES)?.ok, false);
  for (const probe of ["POST /v1/web-session sets an HttpOnly, SameSite=Strict session cookie", "the session cookie authenticates a request on its own", "DELETE /v1/web-session with the cookie revokes it", "the revoked session no longer authenticates"]) {
    assert.equal(result(probe)?.ok, true, probe);
  }
  assert.equal(record.served.model, "fake-model");
  // The record of a stopped run goes through the same redaction as everything else: the path
  // of the record is checked by the run itself, which refuses to write a record holding the key.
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
