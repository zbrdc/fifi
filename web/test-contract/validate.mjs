#!/usr/bin/env node
// Checks a running engine against its own contract: the OpenAPI definition in api/openapi.yaml,
// as generated into engine/src/server/testdata/openapi.json.
//
//   node test-contract/validate.mjs --base http://127.0.0.1:18791 --key-file ../gui-engine/api-key \
//     --binary ../engine-build/<commit>/fifisrv --provenance ../engine-build/<commit>/provenance.json \
//     --record test-contract/records/<run>.json
//
// Every answer the contract gives a schema for is validated against the schema for that route,
// status and content type; a probe that asks for a success requires the status that means
// success, and each refusal is asked for with the status it is meant to answer with. What the
// contract states in words about a stream is checked as well. No value that changes from run to
// run is compared with a fixed value (times, ids, counts, rates); the one value compared with
// another is a request's id with its own recent-request row. A rule the run could not exercise is
// reported as unexercised, and a run with one does not pass. The key is read from a file or given
// with --key; it is removed from everything printed or recorded, and a record that would still
// hold it is not written. What a server reported is recorded only when it has the shape of a
// name or of a path and is of a bounded size.

import { createHash } from "node:crypto";
import { createReadStream, mkdirSync, readdirSync, readFileSync, readlinkSync, statSync, writeFileSync } from "node:fs";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { redactLineWith, redactWith } from "./redact.mjs";
import { compile, describeResponse, documentedProperties } from "./schema.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, "../..");
const args = new Map();
for (let i = 2; i < process.argv.length; i += 2) args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
const base = (args.get("base") ?? "http://127.0.0.1:18791").replace(/\/$/, "");
const key = args.get("key") ?? (args.get("key-file") ? readFileSync(resolve(args.get("key-file")), "utf8").trim() : "");
const binary = args.get("binary");
const revision = args.get("revision");
const recordPath = args.get("record");
// What the binary is, as written by the build that made it: its commit and its digest.
const provenancePath = args.get("provenance");
if (key === "") {
  console.error("a key is required for redaction: --key-file <path> or --key <value>; " +
    "a server that requires none ignores it");
  process.exit(2);
}
const redact = redactWith(key);
// Every line that is printed goes through the printer of the stream it is printed to: the line
// and the ending it is printed with are one unit, so that a key holding a line ending, or put
// together by two lines printed one after the other to one stream, is removed from the output
// as a whole.
const lines = redactLineWith(key);

// What a server reported is recorded only when it has the shape of a name (an id, a version, a
// state) or of a path, and is of a bounded size; anything else is not copied into the output or
// the record. This keeps arbitrary answers out; it does not make a string safe.
const nameLike = (text) => typeof text === "string" && /^[A-Za-z0-9][A-Za-z0-9._:+-]{0,79}$/.test(text);
const pathLike = (text) => typeof text === "string" && /^[\w./~+-]{1,300}$/.test(text);
// A string this script made, or the file system gave, is recorded when it is bounded text.
const plain = (text) => typeof text === "string" && text.length <= 300 && !/[\u0000-\u001f\u007f]/.test(text);
const plainOnly = (value) => {
  if (typeof value === "string") return plain(value) ? value : "not recorded";
  if (Array.isArray(value)) return value.map(plainOnly);
  if (value !== null && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([name, item]) => [plainOnly(name), plainOnly(item)]));
  return value;
};

// Nothing a server said reaches the default error output: a run that stops is reported through
// the same removal as everything else.
// Kept outside main so that a run which stops still leaves what it had established.
const results = [];

// Whether a record would give the key back to whoever parses it. The key as JSON writes it is
// not the key as it stands — one with a quote or a backslash in it is escaped in the text — so
// the written record is parsed and every string in it is searched.
const holdsKey = (text) => {
  if (text.includes(key)) return true;
  let parsed;
  try { parsed = JSON.parse(text); } catch { return true; }
  const walk = (value) => typeof value === "string" ? value.includes(key)
    : Array.isArray(value) ? value.some(walk)
      : value !== null && typeof value === "object" ? Object.entries(value).some(([name, item]) => name.includes(key) || walk(item))
        : false;
  return walk(parsed);
};

async function main() {
  const fixturePath = join(repo, "engine/src/server/testdata/openapi.json");
  const fixture = readFileSync(fixturePath);
  const contract = JSON.parse(fixture.toString("utf8"));
  const { validate, defects } = compile(contract);
  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
  // No request, and no stream, is waited for without an end.
  const DEADLINE = 120000;

  const record = (probe, ok, detail = {}) => {
    const safe = redact(plainOnly(detail));
    results.push({ probe: redact(probe), ok, ...safe });
    const errors = safe.errors ?? [];
    const verdict = ok === null ? "UNEXERCISED" : ok ? "PASS" : "FAIL";
    // The whole line goes through the removal, its fixed words with it: a key can be as short
    // as a word.
    process.stdout.write(lines.stdout(`${verdict}  ${probe}${errors.length === 0 ? "" : ` :: ${errors.join("; ").slice(0, 400)}`}`));
  };

  const authorized = (extra = {}) => ({ authorization: `Bearer ${key}`, ...extra });
  const request = async (path, init = {}) => {
    const response = await fetch(base + path, {
      ...init,
      headers: { ...(init.auth === false ? {} : authorized()), ...(init.headers ?? {}) },
      signal: AbortSignal.timeout(DEADLINE),
    });
    const type = (response.headers.get("content-type") ?? "").split(";")[0].trim().slice(0, 80);
    const body = type === "application/json" ? await response.json().catch(() => null) : await response.text();
    return { status: response.status, type, body, headers: response.headers };
  };
  const post = (body) => ({
    method: "POST",
    headers: { "content-type": "application/json" },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
  const isEventStream = (response) => (response.headers.get("content-type") ?? "").split(";")[0].trim() === "text/event-stream";

  // The data lines of a stream. A frame ends at a blank line, written with either line ending.
  async function* events(response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      for (let at = buffer.search(/\r?\n\r?\n/); at !== -1; at = buffer.search(/\r?\n\r?\n/)) {
        const frame = buffer.slice(0, at);
        buffer = buffer.slice(at).replace(/^\r?\n\r?\n/, "");
        for (const line of frame.split(/\r?\n/)) {
          if (line.startsWith("data:")) yield line.slice(5).trim();
        }
      }
    }
  }

  // One stream, read to its end: every event against the chunk schema, and what the contract
  // states in words. [DONE] has to be the last event; the first chunk has to carry role
  // assistant and empty content; the final chunk has to have an empty delta, a finish reason
  // and usage.
  const readStream = async (response, chunkSchema) => {
    const errors = [];
    const chunks = [];
    let ended = false;
    try {
      for await (const data of events(response)) {
        if (ended) { errors.push("an event follows [DONE]"); continue; }
        if (data === "[DONE]") { ended = true; continue; }
        let chunk;
        try { chunk = JSON.parse(data); } catch { errors.push("an event is not JSON"); continue; }
        chunks.push(chunk);
        errors.push(...validate(chunkSchema, chunk, `event ${chunks.length}`));
      }
    } catch (err) {
      errors.push(`the stream could not be read to its end (${String(err?.name ?? "error")})`);
    }
    if (!ended) errors.push("the stream did not end with [DONE]");
    const first = chunks[0]?.choices?.[0]?.delta ?? {};
    if (first.role !== "assistant" || !("content" in first) || first.content !== "") errors.push("the first chunk does not carry role assistant and empty content");
    const last = chunks.at(-1);
    const lastDelta = last?.choices?.[0]?.delta ?? {};
    const finishReason = last?.choices?.[0]?.finish_reason;
    if (chunks.length === 0 || Object.keys(lastDelta).length !== 0 || finishReason === undefined || finishReason === null || last?.usage === undefined) {
      errors.push("the final chunk does not have an empty delta, a finish_reason and usage");
    }
    return { chunks, errors };
  };

  const digestFile = (path) => new Promise((done) => {
    const hash = createHash("sha256");
    createReadStream(path).on("data", (chunk) => hash.update(chunk)).on("end", () => done(hash.digest("hex"))).on("error", () => done(null));
  });
  const fileIdentity = async (path) => {
    const full = resolve(path);
    const sha256 = await digestFile(full);
    if (sha256 === null) return { path: full, sha256: "could not be read" };
    return { path: full, sha256, bytes: statSync(full).size };
  };
  // A model is one file or a directory of them: the digest of a directory covers every file in
  // it, by name, size and digest. Links to files are followed, so a directory whose weights are
  // links to files elsewhere is digested by what those files hold; a link to a directory inside
  // the tree is not followed, and one that cannot be read whole is not given a digest at all.
  // The path the engine reports is the one exception: it is resolved as given, so a model
  // directory that is itself a link to a directory is digested by what that directory holds.
  const treeIdentity = async (path) => {
    if (!pathLike(path)) return { path: "not recorded", sha256: "not identified", reason: "the engine did not report a usable model path" };
    if (!isAbsolute(path)) return { path, sha256: "not identified", reason: "the engine reports a relative path, which cannot be resolved from this host" };
    let info;
    try { info = statSync(path); } catch { return { path, sha256: "not identified", reason: "the path is not on this host" }; }
    if (info.isFile()) {
      const sha256 = await digestFile(path);
      return sha256 === null ? { path, sha256: "not identified", reason: "the file could not be read" } : { path, sha256, bytes: info.size };
    }
    const files = [];
    const unreadable = [];
    const walk = async (dir, prefix, depth) => {
      if (depth > 16) { unreadable.push(prefix + "(deeper than 16 levels)"); return; }
      let entries;
      try { entries = readdirSync(dir, { withFileTypes: true }); } catch { unreadable.push(prefix + "(the directory could not be read)"); return; }
      for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
        const full = join(dir, entry.name);
        const name = prefix + entry.name;
        let entryInfo;
        try { entryInfo = statSync(full); } catch { unreadable.push(name); continue; }
        if (entryInfo.isDirectory()) {
          // A link to a directory would make the same files stand under two names, or lead out
          // of the tree and back in: the digest does not follow one.
          if (entry.isSymbolicLink()) { unreadable.push(name + " (a link to a directory)"); continue; }
          await walk(full, name + "/", depth + 1);
        } else if (entryInfo.isFile()) {
          const sha256 = await digestFile(full);
          if (sha256 === null) unreadable.push(name);
          else files.push({ name, bytes: entryInfo.size, sha256, link: entry.isSymbolicLink() });
        } else unreadable.push(name);
      }
    };
    await walk(path, "", 0);
    if (unreadable.length > 0) return { path, files: files.length, sha256: "not identified", reason: `${unreadable.length} entries could not be read` };
    if (files.length === 0) return { path, files: 0, sha256: "not identified", reason: "the directory holds no file" };
    const listing = files.map((file) => `${file.name}:${file.bytes}:${file.sha256}\n`).join("");
    return { path, files: files.length, bytes: files.reduce((sum, file) => sum + file.bytes, 0), sha256: createHash("sha256").update(listing).digest("hex"), file_sha256: files };
  };
  // The process listening on the base's address and port, from the kernel's own tables: the
  // socket in LISTEN state a connection to that address would reach, and the process holding
  // it. Only a loopback address is looked up: a remote engine, or a proxy in front of one,
  // cannot be identified from this host, and is reported as not identified.
  const listeningProcess = async (url) => {
    const address = url.hostname.replace(/^\[|\]$/g, "");
    const port = url.port === "" ? null : Number(url.port);
    if (port === null) return { reason: "the base names no port" };
    const v4 = address === "127.0.0.1";
    if (!v4 && address !== "::1") return { reason: `the base names ${plain(address) ? address : "an address"}, which is not a loopback address` };
    const wanted = port.toString(16).toUpperCase().padStart(4, "0");
    // The address itself, or the wildcard that covers it, in the kernel's notation.
    const locals = v4
      ? new Set(["0100007F", "00000000"])
      : new Set(["00000000000000000000000001000000", "00000000000000000000000000000000"]);
    let lines;
    try { lines = readFileSync(v4 ? "/proc/net/tcp" : "/proc/net/tcp6", "utf8").split("\n").slice(1); } catch { return { reason: "the kernel's socket table could not be read" }; }
    // The sockets listening on that address and port. Which process serves the requests is
    // found by looking into every process on the host: the one that opened the socket and the
    // children that inherited it, and also a process of another user, which can hold the
    // socket by being handed it — a parent that keeps the listening descriptor and passes it to
    // a worker running as another user. A process that cannot be looked into makes the answer
    // unknown, whoever it runs as.
    const owners = new Map();
    for (const line of lines) {
      const parts = line.trim().split(/\s+/);
      const [local, localPort] = (parts[1] ?? "").toUpperCase().split(":");
      if (parts[3] !== "0A" || localPort !== wanted || !locals.has(local)) continue;
      owners.set(parts[9], Number(parts[7]));
    }
    if (owners.size === 0) return { reason: "nothing is listening on that address and port" };
    const pids = new Set();
    // What the scan could and could not look into, so that the record does not claim more than
    // was established: a process that cannot be looked into might hold the socket.
    const inspection = { candidates: 0, inspected: 0, not_inspectable: 0, zombies: 0 };
    for (const pid of readdirSync("/proc").filter((name) => /^\d+$/.test(name))) {
      let status;
      try { status = readFileSync(`/proc/${pid}/status`, "utf8"); } catch { inspection.not_inspectable += 1; continue; }
      // A zombie has no descriptors left to hold.
      if (/^State:\s+Z/m.test(status)) { inspection.zombies += 1; continue; }
      inspection.candidates += 1;
      let fds;
      try { fds = readdirSync(`/proc/${pid}/fd`); } catch { inspection.not_inspectable += 1; continue; }
      let held = false;
      let unreadable = false;
      for (const fd of fds) {
        try {
          const link = readlinkSync(`/proc/${pid}/fd/${fd}`);
          if (link.startsWith("socket:[") && owners.has(link.slice(8, -1))) { held = true; break; }
        } catch (err) {
          // A descriptor that went away is no error; one that cannot be read is.
          if (err?.code !== "ENOENT") unreadable = true;
        }
      }
      // A process that was seen to hold the socket is looked into; one that was not seen to
      // hold it, and has a descriptor that could not be read, is not.
      if (held || !unreadable) inspection.inspected += 1;
      else inspection.not_inspectable += 1;
      if (held) pids.add(Number(pid));
    }
    if (pids.size > 1) return { reason: `${pids.size} processes hold the listening socket`, inspection };
    if (pids.size === 0) return { reason: "no process found holds the listening socket", inspection };
    const pid = [...pids][0];
    try {
      return { pid, exe: readlinkSync(`/proc/${pid}/exe`), sha256: await digestFile(`/proc/${pid}/exe`), bytes: statSync(`/proc/${pid}/exe`).size, inspection };
    } catch {
      return { reason: `the process ${pid} could not be read`, inspection };
    }
  };

  // What the contract documents but the answer leaves out: the fields a client has to treat as optional.
  const absent = (schema, body) => {
    if (body === null || typeof body !== "object" || Array.isArray(body)) return [];
    return documentedProperties(contract, schema).filter((name) => !(name in body)).slice(0, 12);
  };
  // What the contract says of one answer: the status it was expected with, and the schema for
  // that route, status and content type. Nothing is recorded here: an answer that is only read
  // on the way to another rule — the polls for a cut-off stream's row, the body of a request
  // that was not answered with a stream — is held to the contract as well.
  const judgeResponse = (response, path, method, { expect } = {}) => {
    const errors = [];
    const allowed = expect === undefined ? null : Array.isArray(expect) ? expect : [expect];
    if (allowed !== null && !allowed.includes(response.status)) errors.push(`expected ${allowed.join(" or ")}, got ${response.status}`);
    let schema = null;
    try {
      const described = describeResponse(contract, path, method, response.status, response.type);
      if (described.kind === "undocumented") errors.push(`the contract does not define ${response.status} for ${method.toUpperCase()} ${path}`);
      else if (described.kind === "other-type") errors.push(`content type ${nameLike(response.type) ? response.type : "of an unrecorded form"}, the contract lists ${described.listed.join(", ")} for ${response.status}`);
      else if (described.kind === "schema") {
        schema = described.schema;
        errors.push(...validate(schema, response.body));
      }
      // A documented answer with no schema for its content type is checked by its status alone.
    } catch (err) {
      errors.push(String(err));
    }
    return { errors, schema };
  };
  const judge = (probe, response, path, method, options) => {
    const { errors, schema } = judgeResponse(response, path, method, options);
    record(probe, errors.length === 0, { status: response.status, errors, absent_optional: schema === null ? [] : absent(schema, response.body) });
    return errors.length === 0;
  };
  // An answer that is not the stream a probe asked for is still an answer: its body is held to
  // whatever the contract says of the status and content type it came with.
  const notAStream = async (response) => {
    const type = (response.headers.get("content-type") ?? "").split(";")[0].trim().slice(0, 80);
    const text = await response.text();
    let body = text;
    if (type === "application/json") { try { body = JSON.parse(text); } catch { body = null; } }
    return judgeResponse({ status: response.status, type, body }, "/v1/chat/completions", "post", { expect: 200 }).errors;
  };

  // The answers the checks below need to know something about.
  const answers = {};

  // 0. The contract itself: a reference it does not define makes the route it names unusable.
  record("every reference in the contract resolves", defects.length === 0, { errors: defects });

  // 1. Health and readiness answer without a key.
  judge("GET /health answers without a key", await request("/health", { auth: false }), "/health", "get", { expect: 200 });
  judge("GET /ready answers without a key", await request("/ready", { auth: false }), "/ready", "get", { expect: [200, 503] });

  // 2. A read without a key, and with the wrong key, is refused the way the contract says, when
  // the server requires a key (ENGINESRV_REQUIRE_API_KEY). A server that requires none answers
  // the read without a key.
  const anonymous = await request("/v1/models", { auth: false });
  const requiresKey = anonymous.status !== 200;
  if (requiresKey) {
    judge("GET /v1/models without a key is refused", anonymous, "/v1/models", "get", { expect: 401 });
    judge("GET /v1/models with a wrong key is refused", await request("/v1/models", { headers: { authorization: "Bearer not-the-key" } }), "/v1/models", "get", { expect: 401 });
  } else {
    judge("GET /v1/models answers without a key", anonymous, "/v1/models", "get", { expect: 200 });
  }

  // 3. Every read route the page uses, against the schema for the status it answers with.
  for (const path of ["/v1/models", "/v1/system", "/v1/engines", "/v1/telemetry", "/v1/recent-requests", "/v1/logs", "/v1/hf/cache", "/v1/hf/downloads"]) {
    answers[path] = await request(path);
    judge(`GET ${path}`, answers[path], path, "get", { expect: 200 });
  }
  answers["/v1/route-trace"] = await request("/v1/route-trace");
  judge("GET /v1/route-trace answers with a trace or with none", answers["/v1/route-trace"], "/v1/route-trace", "get", { expect: [200, 404] });
  const metrics = await request("/metrics");
  const families = [...String(metrics.body).matchAll(/^# TYPE (\S+)/gm)].map((match) => match[1]);
  record("GET /metrics answers with the Prometheus text the contract promises",
    metrics.status === 200 && metrics.type === "text/plain" && families.length > 0,
    { status: metrics.status, families: families.length, errors: metrics.status === 200 && metrics.type === "text/plain" && families.length > 0 ? [] : ["expected 200 text/plain with metric families"] });

  // 4. A completion, as JSON.
  const model = args.get("model") ?? answers["/v1/models"].body?.data?.[0]?.id;
  const chat = { model, messages: [{ role: "user", content: "Reply with the single word: ready." }], max_tokens: 16 };
  const completion = await request("/v1/chat/completions", post({ ...chat, stream: false }));
  judge("POST /v1/chat/completions answers with a completion", completion, "/v1/chat/completions", "post", { expect: 200 });

  // 5. A streamed completion: every event against the chunk schema, and what the contract states
  // in words.
  const chunkSchema = describeResponse(contract, "/v1/chat/completions", "post", 200, "text/event-stream").schema;
  const stream = await fetch(base + "/v1/chat/completions", {
    ...post({ ...chat, stream: true, max_tokens: 24 }),
    headers: authorized({ "content-type": "application/json" }),
    signal: AbortSignal.timeout(DEADLINE),
  });
  if (stream.status !== 200 || !isEventStream(stream)) {
    record("POST /v1/chat/completions with stream answers with chunks that follow the contract", false,
      { status: stream.status, errors: ["expected 200 text/event-stream", ...(await notAStream(stream))] });
  } else {
    const { chunks, errors } = await readStream(stream, chunkSchema);
    record("POST /v1/chat/completions with stream answers with chunks that follow the contract", errors.length === 0,
      { status: 200, events: chunks.length, errors, absent_optional: chunks.length > 0 ? absent(chunkSchema, chunks.at(-1)) : [] });
  }

  // 6. Think text arrives in reasoning_content and never in content. The request turns thinking
  // on with the setting the contract lists, so the rule is exercised; if no think text arrives,
  // that is reported rather than passed. This stream is held to the same rules as the one above.
  const thinkingOn = contract.components.schemas.ChatRequest?.properties?.["x-thinking"]?.enum?.includes("on") === true;
  const think = thinkingOn
    ? await fetch(base + "/v1/chat/completions", {
        ...post({
          model,
          messages: [{ role: "user", content: "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?" }],
          max_tokens: 200,
          stream: true,
          "x-thinking": "on",
        }),
        headers: authorized({ "content-type": "application/json" }),
        signal: AbortSignal.timeout(DEADLINE),
      })
    : null;
  if (think === null) {
    record("think text arrives in reasoning_content and never in content", null, { errors: ["the contract lists no setting that turns thinking on, so the rule was not exercised"] });
  } else if (think.status !== 200 || !isEventStream(think)) {
    record("think text arrives in reasoning_content and never in content", false,
      { status: think.status, errors: ["the engine did not answer a streamed reply with thinking turned on as the contract lists it", ...(await notAStream(think))] });
  } else {
    const { chunks, errors } = await readStream(think, chunkSchema);
    let thinkEvents = 0;
    let answer = "";
    for (const chunk of chunks) {
      const delta = chunk.choices?.[0]?.delta ?? {};
      if (typeof delta.reasoning_content === "string" && delta.reasoning_content !== "") thinkEvents += 1;
      if (typeof delta.content === "string") answer += delta.content;
    }
    // The answer text is searched as one string, so a tag split across two events is found. A
    // chunk may carry a think fragment and answer text together: the contract requires think
    // text to stay out of content, and says nothing against the two standing in one delta.
    if (/<\/?think>/.test(answer)) errors.push("the answer text carries think tags");
    if (errors.length > 0) {
      // A stream that broke the contract, or an answer with think tags in it, is reported as
      // it is: neither is the rule going unexercised.
      record("think text arrives in reasoning_content and never in content", false, { think_events: thinkEvents, errors });
    } else if (thinkEvents === 0) {
      record("think text arrives in reasoning_content and never in content", null, { think_events: 0, errors: ["no think text arrived, so the rule was not exercised"] });
    } else {
      record("think text arrives in reasoning_content and never in content", true, { think_events: thinkEvents, errors: [] });
    }
  }

  // 7. Refusals: an unknown model, a body that is not JSON, a parameter out of range.
  judge("POST /v1/chat/completions with an unknown model is not found",
    await request("/v1/chat/completions", post({ ...chat, model: "no-such-model" })), "/v1/chat/completions", "post", { expect: 404 });
  judge("POST /v1/chat/completions with a body that is not JSON is a bad request",
    await request("/v1/chat/completions", post("{")), "/v1/chat/completions", "post", { expect: 400 });
  judge("POST /v1/chat/completions with a token limit out of range is a bad request",
    await request("/v1/chat/completions", post({ ...chat, max_tokens: -1 })), "/v1/chat/completions", "post", { expect: 400 });

  // 8. A stream the client cuts off after its first text is recorded as cancelled.
  const controller = new AbortController();
  const cut = await fetch(base + "/v1/chat/completions", {
    ...post({ model, messages: [{ role: "user", content: "Count from one to two hundred, one number per line." }], max_tokens: 300, stream: true }),
    headers: authorized({ "content-type": "application/json" }),
    signal: AbortSignal.any([controller.signal, AbortSignal.timeout(DEADLINE)]),
  });
  let cancelledId = null;
  let cutAfter = 0;
  let aborted = false;
  // What the cut-off stream and the polls for its row broke, each kind of error once.
  const cutErrors = [];
  const note = (errors) => { for (const error of errors) if (!cutErrors.includes(error)) cutErrors.push(error); };
  if (cut.status === 200 && !isEventStream(cut)) {
    // A success that is not a stream is an answer like any other: its body is held to the
    // schema for the content type it came with.
    note(await notAStream(cut));
  } else if (cut.status === 200) {
    try {
      for await (const data of events(cut)) {
        if (data === "[DONE]") break;
        let chunk;
        try { chunk = JSON.parse(data); } catch { note(["an event before the cut is not JSON"]); continue; }
        // Every chunk that arrived before the cut is an answer the contract gives a schema for.
        note(validate(chunkSchema, chunk, `event ${cutAfter + 1}`));
        cancelledId ??= chunk.id;
        cutAfter += 1;
        const delta = chunk.choices?.[0]?.delta ?? {};
        if ((delta.content ?? "") !== "" || (delta.reasoning_content ?? "") !== "") {
          controller.abort();
          aborted = controller.signal.aborted;
          break;
        }
      }
    } catch { /* cutting the stream is what was asked for */ }
  } else {
    note(await notAStream(cut));
  }
  let row = null;
  let polls = 0;
  for (let attempt = 0; attempt < 60 && aborted && row === null; attempt++) {
    const recent = await request("/v1/recent-requests");
    polls += 1;
    note(judgeResponse(recent, "/v1/recent-requests", "get", { expect: 200 }).errors);
    const listed = Array.isArray(recent.body?.requests) ? recent.body.requests : [];
    row = listed.find((candidate) => candidate?.request_id === cancelledId) ?? null;
    if (row === null) await sleep(250);
  }
  const outcomeIsCancelled = row !== null && row.outcome === "cancelled";
  // The rule is the engine's record of the cut-off stream. An answer on the way to it that
  // broke the contract fails the probe as well; nothing broken and no cut leaves it unexercised.
  const cancelled = cutErrors.length > 0 ? false
    : cut.status === 200 && aborted ? outcomeIsCancelled
      : null;
  record("a stream the client cut off after its first text is recorded as cancelled", cancelled, {
    status: cut.status,
    cut_after_events: cutAfter,
    aborted,
    polls,
    // The id is the one value compared with another (its own row); it is recorded only when it
    // looks like an id.
    request: /^[A-Za-z0-9._:-]{1,80}$/.test(String(cancelledId)) ? String(cancelledId) : "not recorded",
    outcome_is_cancelled: outcomeIsCancelled,
    row_fields: row === null ? [] : Object.keys(row).filter((name) => /^[a-z][a-z0-9_]{0,39}$/.test(name)).sort(),
    errors: cancelled === true ? []
      : [...cutErrors.slice(0, 8),
        ...(cut.status !== 200 || !isEventStream(cut) ? ["the engine did not answer the stream, so the cut was not exercised"]
          : !aborted ? ["no text arrived before the stream ended, so the cut was not exercised"]
            : row === null ? ["the recent-request row is missing"]
              : outcomeIsCancelled ? [] : ["the row's outcome is not cancelled"])],
  });

  // 9. The sampler trace of the completion made above, when the server has one.
  const trace = await request(`/v1/sampler-trace?id=${encodeURIComponent(completion.body?.id ?? "")}`);
  judge("GET /v1/sampler-trace for a completed request answers with a trace or with none", trace, "/v1/sampler-trace", "get", { expect: [200, 404] });

  // 10. The session a browser is given for the page's own requests. The contract has the
  // exchange take the key with a same-origin Origin, and the cookie it sets to be HttpOnly and
  // SameSite=Strict; the cookie then authenticates a request on its own, until it is revoked.
  // The server requires an explicit matching Origin on a POST or a DELETE, and refuses a
  // Sec-Fetch-Site that is not same-origin.
  const sameOrigin = { origin: new URL(base).origin, "sec-fetch-site": "same-origin" };
  // A server that requires no key gives the page its session without a credential.
  const session = await request("/v1/web-session", { method: "POST", auth: requiresKey, headers: sameOrigin });
  const cookie = session.headers.get("set-cookie");
  const cookiePair = cookie === null ? null : cookie.split(";")[0];
  const COOKIE = "POST /v1/web-session sets an HttpOnly, SameSite=Strict session cookie";
  const ALONE = "the session cookie authenticates a request on its own";
  const REVOKED = "DELETE /v1/web-session with the cookie revokes it";
  const AFTER = "the revoked session no longer authenticates";
  // Every rule of the session is recorded, whatever the server answered: one it could not be
  // asked for is unexercised, not passed over.
  const notExercised = (names, why) => { for (const name of names) record(name, null, { status: session.status, errors: [why] }); };
  if (session.status === 204) {
    const flags = /;\s*httponly/i.test(cookie ?? "") && /;\s*samesite=strict/i.test(cookie ?? "");
    record(COOKIE,
      cookiePair !== null && cookiePair.includes("=") && flags,
      { status: session.status, errors: cookiePair === null || !cookiePair.includes("=") ? ["no Set-Cookie on the 204"] : flags ? [] : ["the cookie is not HttpOnly and SameSite=Strict"] });
    if (cookiePair !== null && cookiePair.includes("=")) {
      const withCookie = { auth: false, headers: { "sec-fetch-site": "same-origin", cookie: cookiePair } };
      // The answers the cookie gets are answers like any other: each is held to the schema for
      // the status it comes with.
      const alone = await request("/v1/models", withCookie);
      // A server that requires no key answers the read with or without the cookie, so the
      // cookie's own authentication shows only when the key is required.
      if (requiresKey) judge(ALONE, alone, "/v1/models", "get", { expect: 200 });
      else judge("GET /v1/models with the session cookie answers without a key", alone, "/v1/models", "get", { expect: 200 });
      const revoked = await request("/v1/web-session", { method: "DELETE", ...withCookie, headers: { ...sameOrigin, cookie: cookiePair } });
      judge(REVOKED, revoked, "/v1/web-session", "delete", { expect: 204 });
      const after = await request("/v1/models", withCookie);
      // A server that requires no key serves the read whatever the cookie is, so the revocation
      // shows only when the key is required.
      if (requiresKey) judge(AFTER, after, "/v1/models", "get", { expect: 401 });
      else judge("GET /v1/models with the revoked cookie answers without a key", after, "/v1/models", "get", { expect: 200 });
    } else {
      notExercised([ALONE, REVOKED, AFTER], "no session cookie was set, so this rule was not exercised");
    }
  } else if (session.status === 403 || session.status === 404) {
    judge("POST /v1/web-session answers that it is refused, as the contract lists", session, "/v1/web-session", "post", { expect: [403, 404] });
    notExercised([COOKIE, ALONE, REVOKED, AFTER], "the server does not give a session, so this rule was not exercised");
  } else {
    const { errors } = judgeResponse(session, "/v1/web-session", "post", { expect: [204, 403, 404] });
    record(COOKIE, false, { status: session.status, errors: ["expected 204, 403 or 404", ...errors] });
    notExercised([ALONE, REVOKED, AFTER], "no session was given, so this rule was not exercised");
  }

  // What was checked, and what it was checked against. The engine that served the completion is
  // the one whose model is recorded, and the binary is compared with the executable of the
  // only process found holding the listening socket on the base's address and port.
  const system = answers["/v1/system"].body;
  const engines = answers["/v1/engines"].body?.engines ?? [];
  const served = engines.find((candidate) => candidate.id === completion.body?.engine);
  const listener = await listeningProcess(new URL(base));
  const given = binary === undefined ? null : await fileIdentity(binary);
  // The process that listens on the base's address and port is established only when the scan
  // left no process on the host that it could not look into: one that it could not might hold
  // the socket as well. This identifies the listener and nothing more: a process that serves
  // an accepted connection in the listener's place, or that forwards the requests elsewhere,
  // is not found by looking for the listening descriptor. The record holds the process that
  // was found, how many could not be inspected, and that limit.
  const found = listener.pid !== undefined;
  const complete = found && listener.inspection?.not_inspectable === 0;
  const same = !complete || given === null || !/^[0-9a-f]{64}$/.test(given.sha256) ? null : listener.sha256 === given.sha256;
  record("the process that listens on the base's address and port is the binary named on the command line", same, {
    inspection: listener.inspection,
    found: found ? { pid: listener.pid, exe: listener.exe, sha256: listener.sha256 } : null,
    errors: same === true ? [] : [same === false ? "the two digests differ"
      : !found ? listener.reason
        : given === null ? "no binary was named on the command line"
          : `${listener.inspection?.not_inspectable ?? "some"} processes on the host could not be inspected, so the process that listens there is not established`],
  });
  // The revision is not something the engine reports. It is taken from the provenance file the
  // build wrote, and only when that file's digest is the digest of the binary under test;
  // otherwise it is whatever the command line says, and the record says so.
  let provenance = null;
  if (provenancePath !== undefined) {
    try { provenance = JSON.parse(readFileSync(resolve(provenancePath), "utf8")); } catch { provenance = null; }
  }
  const provenanceMatches = provenance === null
    ? null
    : given !== null && /^[0-9a-f]{64}$/.test(given.sha256) && provenance.sha256 === given.sha256;
  if (provenance !== null) {
    record("the provenance file describes the binary named on the command line", provenanceMatches,
      { errors: provenanceMatches === true ? [] : ["the provenance file's digest is not the binary's digest"] });
  }
  const modelIdentity = served === undefined ? null : await treeIdentity(served.model_dir);
  const identified = completion.status !== 200
    ? null
    : served !== undefined && modelIdentity !== null && /^[0-9a-f]{64}$/.test(modelIdentity.sha256);
  record("the model of the engine that served the completion is identified", identified, {
    errors: identified === true ? []
      : identified === null ? ["no completion was served, so there is no engine to ask"]
        : [served === undefined ? "the engine that served the completion is not in /v1/engines" : modelIdentity.reason],
  });
  const identity = redact(plainOnly({
    ran_at: new Date().toISOString(),
    base,
    revision: provenanceMatches === true && plain(provenance.commit)
      ? { value: provenance.commit, source: "the build provenance file for a binary with this digest; the engine does not report one" }
      : revision === undefined
        ? { value: null, source: "not recorded" }
        : { value: revision, source: "given on the command line; the engine does not report one" },
    binary: {
      listening_process: listener,
      given_on_the_command_line: given ?? "not given",
      same,
      attribution: same === true ? "listener established" : "listener not established",
      scope: "the process that listens on the base's address and port; a process that serves an accepted connection in the listener's place, or forwards the requests elsewhere, is not identified",
    },
    server: {
      version: nameLike(system?.version) ? system.version : "not recorded",
      backends_compiled: Array.isArray(system?.backends_compiled) ? system.backends_compiled.filter(nameLike) : "not recorded",
      capabilities: Array.isArray(system?.capabilities) ? system.capabilities.filter(nameLike) : "not recorded",
    },
    served: completion.status === 200
      ? {
          model: nameLike(completion.body?.model) ? completion.body.model : "not recorded",
          engine: nameLike(completion.body?.engine) ? completion.body.engine : "not recorded",
        }
      : "no completion was served",
    engine: served === undefined
      ? "the engine that served the completion is not in /v1/engines"
      : {
          id: nameLike(served.id) ? served.id : "not recorded",
          state: nameLike(served.state) ? served.state : "not recorded",
          context_limit: Number.isInteger(served.context_limit) ? served.context_limit : "not recorded",
          model_dir: pathLike(served.model_dir) ? served.model_dir : "not recorded",
        },
    model: modelIdentity ?? "not recorded",
    contract: {
      source: "api/openapi.yaml",
      fixture: "engine/src/server/testdata/openapi.json",
      source_sha256: contract["x-source-sha256"],
      fixture_sha256: createHash("sha256").update(fixture).digest("hex"),
      paths: Object.keys(contract.paths).length,
      schemas: Object.keys(contract.components.schemas).length,
    },
  }));

  const failed = results.filter((result) => result.ok === false);
  const unexercised = results.filter((result) => result.ok === null);
  const summary = { probes: results.length, passed: results.length - failed.length - unexercised.length, failed: failed.length, unexercised: unexercised.length };
  if (recordPath !== undefined) {
    const full = resolve(recordPath);
    const text = JSON.stringify({ ...identity, summary, results }, null, 2) + "\n";
    if (holdsKey(text)) {
      process.stderr.write(lines.stderr("the record would have held the API key; it was not written"));
      process.exit(2);
    }
    try {
      mkdirSync(dirname(full), { recursive: true });
      writeFileSync(full, text);
      process.stdout.write(lines.stdout(`record written to ${full}`));
    } catch (writeError) {
      // What is said of a record that could not be written goes through the same removal.
      process.stderr.write(lines.stderr(("the record could not be written: " + String(writeError?.message ?? writeError)).slice(0, 400)));
      process.exit(2);
    }
  }
  process.stdout.write(lines.stdout(`${summary.passed} of ${summary.probes} probes passed, ${summary.failed} failed, ${summary.unexercised} unexercised; engine ${nameLike(system?.version) ? system.version : "not reported"}; listener ${same === true ? "established" : "not established"}`));
  process.exit(failed.length === 0 && unexercised.length === 0 ? 0 : 1);
}

main().catch((err) => {
  // A run that stops — an engine that goes away in the middle of it, say — still leaves the
  // probes it had already made, and says that the engine was not identified. The record goes
  // through the same removal as everything else, what it is searched for is the same, and a
  // record that cannot be written is reported as that and nothing more.
  // What is printed goes through the removal as a whole line, like everything else.
  const stopped = redact("the contract run stopped: " + String(err?.stack ?? err)).slice(0, 2000);
  process.stderr.write(lines.stderr(stopped));
  if (recordPath !== undefined && results.length > 0) {
    try {
      const failed = results.filter((result) => result.ok === false);
      const unexercised = results.filter((result) => result.ok === null);
      const summary = { probes: results.length, passed: results.length - failed.length - unexercised.length, failed: failed.length, unexercised: unexercised.length, stopped: true };
      const text = JSON.stringify(redact(plainOnly({
        ran_at: new Date().toISOString(),
        base,
        revision: { value: plain(revision) ? revision : "not recorded", source: "given on the command line; the run stopped before the engine was identified" },
        identity: "not recorded: the run stopped before the engine was identified",
        stopped,
        summary,
        results,
      })), null, 2) + "\n";
      if (holdsKey(text)) {
        process.stderr.write(lines.stderr("the record of the stopped run would have held the API key; it was not written"));
      } else {
        const full = resolve(recordPath);
        mkdirSync(dirname(full), { recursive: true });
        writeFileSync(full, text);
        process.stdout.write(lines.stdout(`record of the stopped run written to ${full}`));
      }
    } catch (writeError) {
      process.stderr.write(lines.stderr(("the record of the stopped run could not be written: " + String(writeError?.message ?? writeError)).slice(0, 400)));
    }
  }
  process.exit(1);
});
