// An engine that answers the routes the contract script probes, with bodies built from the
// contract's own schemas. It lets the script's own rules be exercised — including the web
// session, which the engine used for qualification does not offer — without a model or a GPU.
// A breakRule makes it answer one rule wrongly, so that the script can be seen to fail.
import { createServer } from "node:http";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const isObject = (value) => typeof value === "object" && value !== null && !Array.isArray(value);

function sample(contract, schema, depth = 0) {
  if (schema === undefined || depth > 12) return null;
  if (schema.$ref) return sample(contract, schema.$ref.slice(2).split("/").reduce((node, part) => node[part], contract), depth + 1);
  if (schema.const !== undefined) return schema.const;
  if (schema.enum) return schema.enum[0];
  if (schema.oneOf) return sample(contract, schema.oneOf[0], depth + 1);
  if (schema.anyOf) return sample(contract, schema.anyOf[0], depth + 1);
  if (schema.allOf) {
    const parts = schema.allOf.map((part) => sample(contract, part, depth + 1));
    return parts.every(isObject) ? Object.assign({}, ...parts) : parts[0];
  }
  const type = Array.isArray(schema.type) ? schema.type.find((name) => name !== "null") ?? "null" : schema.type;
  switch (type) {
    case "string": return "s".repeat(Math.min(Math.max(schema.minLength ?? 1, 1), schema.maxLength ?? 100));
    case "integer":
    case "number": return schema.minimum ?? 1;
    case "boolean": return true;
    case "null": return null;
    case "array": return Array.from({ length: schema.minItems ?? 0 }, () => sample(contract, schema.items, depth + 1));
    case "object": {
      const out = {};
      for (const [name, part] of Object.entries(schema.properties ?? {})) out[name] = sample(contract, part, depth + 1);
      return out;
    }
    default: return {};
  }
}

export async function startFakeEngine({ contract, key = "fake-key", breakRule = null, modelDir: givenModelDir = null } = {}) {
  const MODEL = "fake-model";
  const resolve = (ref) => ref.slice(2).split("/").reduce((node, part) => node[part], contract);
  const schemaFor = (path, method, status, type = "application/json") => {
    const response = contract.paths[path]?.[method]?.responses?.[status];
    const node = response?.$ref ? resolve(response.$ref) : response;
    return node?.content?.[type]?.schema;
  };
  const json = (res, status, body, headers = {}) => {
    res.writeHead(status, { "content-type": "application/json", ...headers });
    res.end(JSON.stringify(body));
  };
  const refused = (res) => json(res, 401, sample(contract, schemaFor("/v1/models", "get", 401)));

  // A directory of its own, unless the test gives one to stand for a model directory.
  const modelDir = givenModelDir ?? mkdtempSync(join(tmpdir(), "fifi-fake-model-"));
  if (givenModelDir === null) writeFileSync(join(modelDir, "weights.gguf"), "not real weights");
  const sessions = new Set();
  const rows = new Map();
  const chunk = (id, delta, final = false) => ({
    id,
    object: "chat.completion.chunk",
    created: 1,
    model: MODEL,
    engine: "e1",
    choices: [{ index: 0, delta, ...(final ? { finish_reason: "stop" } : {}) }],
  });

  const server = createServer(async (req, res) => {
    const url = new URL(req.url, "http://x");
    const path = url.pathname;
    const method = req.method.toLowerCase();
    let raw = "";
    for await (const part of req) raw += part;
    const token = (req.headers.cookie?.match(/fifi_session=([^;]+)/) ?? [])[1];
    // A server that requires no key (break rule "keyless") answers the model list without a bearer.
    const authenticated = req.headers.authorization === `Bearer ${key}`
      || (token !== undefined && sessions.has(token))
      || (breakRule === "keyless" && path === "/v1/models");
    const sameOrigin = (mutating) => {
      const site = req.headers["sec-fetch-site"];
      if (site !== undefined && site !== "same-origin" && site !== "none") return false;
      const origin = req.headers.origin;
      if (mutating && origin === undefined) return false;
      return origin === undefined || origin === `http://${req.headers.host}`;
    };

    // An engine that goes away in the middle of a run.
    if (breakRule === "stop-midway" && path === "/v1/system") { req.socket.destroy(); return; }
    if (breakRule === "stop-at-ready" && path === "/ready") { req.socket.destroy(); return; }

    if (path === "/health" || path === "/ready") return json(res, 200, sample(contract, schemaFor(path, "get", 200)));
    if (path === "/metrics") {
      res.writeHead(200, { "content-type": "text/plain" });
      return res.end("# TYPE fifi_up gauge\nfifi_up 1\n");
    }
    if (path === "/v1/web-session") {
      // The server refuses a session change that does not come from the page's own origin.
      if (!sameOrigin(true)) return json(res, 403, { error: "refused" });
      if (method === "post") {
        if (breakRule === "no-session") return json(res, 404, sample(contract, schemaFor("/v1/web-session", "post", 404)));
        // A server that requires no key (break rule "keyless") gives the page its session without one.
        if (req.headers.authorization !== `Bearer ${key}` && breakRule !== "keyless") return refused(res);
        const fresh = `tok${Math.random().toString(36).slice(2)}`;
        sessions.add(fresh);
        const flags = breakRule === "session-flags" ? "SameSite=Strict; Path=/" : "HttpOnly; SameSite=Strict; Path=/";
        res.writeHead(204, { "set-cookie": `fifi_session=${fresh}; ${flags}` });
        return res.end();
      }
      if (method === "delete") {
        sessions.delete(token);
        res.writeHead(204, { "set-cookie": "fifi_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0" });
        return res.end();
      }
    }
    // The answer a revoked session cookie gets, with a body the contract does not allow.
    if (breakRule === "revoked-cookie-malformed" && path === "/v1/models" && req.headers.authorization === undefined && token !== undefined && !sessions.has(token)) {
      return json(res, 401, { error: "not an object" });
    }
    if (!authenticated) return refused(res);

    if (path === "/v1/chat/completions" && method === "post") {
      let body;
      try { body = JSON.parse(raw); } catch { return json(res, 400, sample(contract, schemaFor(path, "post", 400))); }
      if (body.model !== MODEL) return json(res, 404, sample(contract, schemaFor(path, "post", 404)));
      if (!(body.max_tokens >= 1)) return json(res, 400, sample(contract, schemaFor(path, "post", 400)));
      const id = `cmpl-${Math.random().toString(36).slice(2, 10)}`;
      // The stream that is cut off is told from the others by what it was asked to count.
      const counting = typeof body.messages?.[0]?.content === "string" && body.messages[0].content.startsWith("Count from one");
      // An engine that answers that request with a plain completion instead of a stream: one
      // whose body follows the contract, and one whose body breaks it.
      if (counting && (breakRule === "cut-json" || breakRule === "cut-json-malformed")) {
        const out = sample(contract, schemaFor(path, "post", 200));
        out.id = id; out.model = MODEL; out.engine = "e1";
        if (breakRule === "cut-json-malformed") out.choices = "not a list";
        rows.set(id, { request_id: id, outcome: "done" });
        return json(res, 200, out);
      }
      if (body.stream !== true) {
        const out = sample(contract, schemaFor(path, "post", 200));
        out.id = id; out.model = MODEL; out.engine = "e1";
        rows.set(id, { request_id: id, outcome: "done" });
        return json(res, 200, out);
      }
      res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
      const send = (data) => res.write(`data: ${data}\n\n`);
      send(JSON.stringify(chunk(id, { role: "assistant", content: "" })));
      const thinking = body["x-thinking"] === "on";
      if (counting && breakRule === "cut-chunk-malformed") send(JSON.stringify({ ...chunk(id, { content: "one" }), object: "not-a-chunk" }));
      if (thinking) {
        if (breakRule === "think-tags") send(JSON.stringify(chunk(id, { content: "<think>Let me think.</think>" })));
        else if (breakRule === "mixed-delta") send(JSON.stringify(chunk(id, { reasoning_content: "Let me think. ", content: "The ball " })));
        else send(JSON.stringify(chunk(id, { reasoning_content: "Let me think. " })));
      }
      // The row of a cut-off stream is written once the client has gone.
      let cut = false;
      res.on("close", () => {
        if (!res.writableEnded) { cut = true; setTimeout(() => rows.set(id, { request_id: id, outcome: "cancelled" }), 100); }
      });
      for (const piece of (thinking ? "The ball costs five cents. " : "ready ").match(/.{1,3}/g) ?? []) {
        await new Promise((resolve) => setTimeout(resolve, 10));
        if (cut) return;
        send(JSON.stringify(chunk(id, { content: piece })));
      }
      // Held open for a moment after the text, so that a client that cuts the stream off after
      // its first text has a stream to cut; a client that reads on gets the ending.
      for (let i = 0; i < 40 && !cut; i += 1) await new Promise((resolve) => setTimeout(resolve, 50));
      if (cut) return;
      send(JSON.stringify({ ...chunk(id, breakRule === "final-delta" ? { content: "extra" } : {}, true), usage: { prompt_tokens: 3, completion_tokens: 5, total_tokens: 8 } }));
      send("[DONE]");
      rows.set(id, { request_id: id, outcome: "done" });
      return res.end();
    }
    if (path === "/v1/recent-requests") {
      // A row of the engine's own, there from the first read, carries a field the contract
      // does not allow; the rows of the requests made are as they should be.
      if (breakRule === "recent-requests-malformed") {
        return json(res, 200, { requests: [{ request_id: "fixture-row", outcome: "done", stream: "not a boolean" }, ...rows.values()] });
      }
      const out = sample(contract, schemaFor(path, "get", 200));
      out.requests = [...rows.values()];
      return json(res, 200, out);
    }
    if (path === "/v1/engines") {
      const out = sample(contract, schemaFor(path, "get", 200));
      out.engines = [{ ...sample(contract, schemaFor(path, "get", 200).properties.engines.items), id: "e1", state: "ready", model_dir: modelDir, context_limit: 4096 }];
      return json(res, 200, out);
    }
    if (path === "/v1/system") {
      const out = sample(contract, schemaFor(path, "get", 200));
      out.version = "0.1.0";
      out.backends_compiled = ["cuda"];
      return json(res, 200, out);
    }
    if (path === "/v1/models") {
      // The answer a session cookie gets, with a body the contract does not allow.
      if (breakRule === "cookie-models-malformed" && req.headers.authorization === undefined && token !== undefined) return json(res, 200, { data: "not a list" });
      const out = sample(contract, schemaFor(path, "get", 200));
      out.data = [{ ...sample(contract, schemaFor(path, "get", 200).properties.data.items), id: MODEL }];
      return json(res, 200, out);
    }
    if (path === "/v1/route-trace" || path === "/v1/sampler-trace") return json(res, 404, sample(contract, schemaFor(path, "get", 404)));
    const schema = schemaFor(path, method, 200);
    if (schema === undefined) { res.writeHead(404); return res.end(); }
    return json(res, 200, sample(contract, schema));
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    port: server.address().port,
    close: () => new Promise((resolve) => {
      server.closeAllConnections();
      server.close(() => { if (givenModelDir === null) rmSync(modelDir, { recursive: true, force: true }); resolve(); });
    }),
  };
}
