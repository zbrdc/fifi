import test from "node:test";
import assert from "node:assert/strict";
import { compile, describeResponse, documentedProperties, responseSchema } from "./schema.mjs";

const contract = {
  components: {
    schemas: {
      Name: { type: "string", minLength: 1 },
      Row: {
        type: "object",
        required: ["id"],
        properties: {
          id: { $ref: "#/components/schemas/Name" },
          state: { enum: ["ok", "cancelled"] },
          count: { type: ["integer", "null"], minimum: 0 },
        },
        additionalProperties: false,
      },
    },
  },
  paths: {
    "/x": {
      get: {
        responses: {
          200: { content: { "application/json": { schema: { $ref: "#/components/schemas/Row" } } } },
        },
      },
    },
  },
};
const { validate } = compile(contract);

test("a value that follows the schema has no errors", () => {
  assert.deepEqual(validate({ $ref: "#/components/schemas/Row" }, { id: "r1", state: "cancelled", count: null }, "$"), []);
});

test("a missing required property, a value outside the enum and a wrong type are reported", () => {
  assert.deepEqual(validate({ $ref: "#/components/schemas/Row" }, { state: "lost", count: "3" }, "$"), [
    "$: missing id",
    "$.state: must be one of [\"ok\",\"cancelled\"]",
    "$.count: expected integer or null, got string",
  ]);
});

test("an unknown keyword is an error, not a field that is ignored", () => {
  assert.throws(() => validate({ type: "string", pattern: "^a" }, "a"), /unsupported keyword pattern/);
  assert.throws(() => validate({ type: "wat" }, "a"), /unsupported type wat/);
});

test("exactly one alternative of a oneOf has to match", () => {
  const schema = { oneOf: [{ type: "string" }, { type: "integer" }] };
  assert.deepEqual(validate(schema, "a"), []);
  assert.match(validate(schema, true)[0], /matched 0 of 2 alternatives/);
  assert.match(validate({ oneOf: [{ type: "integer" }, { minimum: 1 }] }, 3)[0], /matched 2 of 2 alternatives/);
});

test("an unsupported keyword is an error even where no answer reaches it", () => {
  const hidden = structuredClone(contract);
  hidden.components.schemas.Row.properties.later = { type: "string", pattern: "^a" };
  hidden.components.schemas.Row.properties.list = { type: "array", items: { type: "integer", multipleOf: 3 } };
  assert.throws(() => compile(hidden), /Row\.later: unsupported keyword pattern/);
  const response = structuredClone(contract);
  response.paths["/x"].get.responses["404"] = { content: { "application/json": { schema: { type: "string", pattern: "^a" } } } };
  assert.throws(() => compile(response), /GET \/x 404 application\/json: unsupported keyword pattern/);
  const request = structuredClone(contract);
  request.paths["/x"].post = { responses: {}, requestBody: { content: { "application/json": { schema: { type: "string", pattern: "^a" } } } } };
  assert.throws(() => compile(request), /POST \/x requestBody application\/json: unsupported keyword pattern/);
});

test("a reference the contract does not define is reported as a defect, not thrown", () => {
  const dangling = structuredClone(contract);
  dangling.paths["/x"].get.responses["409"] = { $ref: "#/components/responses/Missing" };
  const compiled = compile(dangling);
  assert.deepEqual(compiled.defects, ["GET /x 409: unresolved reference #/components/responses/Missing"]);
  assert.deepEqual(compile(contract).defects, []);
  assert.throws(() => responseSchema(dangling, "/x", "get", 409, "application/json"), /does not resolve/);
  // A request body that is a reference is checked the same way.
  const body = structuredClone(contract);
  body.paths["/x"].post = { responses: {}, requestBody: { $ref: "#/components/requestBodies/Missing" } };
  assert.deepEqual(compile(body).defects, ["POST /x requestBody: unresolved reference #/components/requestBodies/Missing"]);
});

test("a reference a schema does not define is a defect too, and the rest is still compiled", () => {
  const dangling = structuredClone(contract);
  dangling.components.schemas.Row.properties.gone = { $ref: "#/components/schemas/Missing" };
  dangling.components.schemas.Row.properties.list = { type: "array", items: { $ref: "#/components/schemas/Missing" } };
  dangling.components.schemas.Row.properties.other = { $ref: "#/components/schemas/AlsoMissing" };
  const compiled = compile(dangling);
  // One entry for each reference that does not resolve, wherever it is met from.
  assert.deepEqual(compiled.defects, [
    "Row.gone: unresolved reference #/components/schemas/Missing",
    "Row.other: unresolved reference #/components/schemas/AlsoMissing",
  ]);
  // An answer that does not reach the missing part is still checked.
  assert.deepEqual(compiled.validate({ $ref: "#/components/schemas/Row" }, { id: "r1" }), []);
  assert.throws(() => compiled.validate({ $ref: "#/components/schemas/Row" }, { id: "r1", gone: 1 }), /unresolved reference/);
  // A reference that is not local is a different fault and is not collected as one of these.
  const remote = structuredClone(contract);
  remote.components.schemas.Row.properties.gone = { $ref: "https://example.test/schema" };
  assert.throws(() => compile(remote), /only local references/);
});

test("an answer is told apart by whether the contract documents its status and content type", () => {
  const mixed = structuredClone(contract);
  mixed.paths["/x"].get.responses["204"] = { description: "No content." };
  mixed.paths["/x"].get.responses["403"] = { description: "Refused." };
  mixed.paths["/x"].get.responses["409"] = { $ref: "#/components/responses/Missing" };
  assert.deepEqual(describeResponse(mixed, "/x", "get", 200, "application/json"), { kind: "schema", schema: { $ref: "#/components/schemas/Row" } });
  assert.deepEqual(describeResponse(mixed, "/x", "get", 204, ""), { kind: "no-schema" });
  assert.deepEqual(describeResponse(mixed, "/x", "get", 403, "application/json"), { kind: "no-schema" });
  assert.deepEqual(describeResponse(mixed, "/x", "get", 200, "text/plain"), { kind: "other-type", listed: ["application/json"] });
  assert.deepEqual(describeResponse(mixed, "/x", "get", 404, "application/json"), { kind: "undocumented" });
  assert.throws(() => describeResponse(mixed, "/x", "get", 409, "application/json"), /does not resolve/);
});

test("what a value is decides which half of a conditional schema applies", () => {
  const schema = {
    type: "object",
    properties: { role: { type: "string" } },
    if: { properties: { role: { const: "tool" } } },
    then: { required: ["tool_call_id"] },
    else: { required: ["content"] },
  };
  assert.deepEqual(validate(schema, { role: "tool", tool_call_id: "c1" }), []);
  assert.deepEqual(validate(schema, { role: "tool" }), ["$: missing tool_call_id"]);
  assert.deepEqual(validate(schema, { role: "user", content: "hi" }), []);
  assert.deepEqual(validate(schema, { role: "user" }), ["$: missing content"]);
});

test("the schema for an answer is the one the contract gives for its status and content type", () => {
  assert.deepEqual(responseSchema(contract, "/x", "get", 200, "application/json"), { $ref: "#/components/schemas/Row" });
  assert.equal(responseSchema(contract, "/x", "get", 404, "application/json"), null);
  assert.equal(responseSchema(contract, "/x", "get", 200, "text/plain"), null);
  assert.throws(() => responseSchema(contract, "/nope", "get", 200, "application/json"), /does not define GET \/nope/);
});

test("documented properties are listed through references", () => {
  assert.deepEqual(documentedProperties(contract, { $ref: "#/components/schemas/Row" }), ["id", "state", "count"]);
});
