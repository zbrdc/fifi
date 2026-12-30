// A small JSON Schema validator for the keywords api/openapi.yaml uses, so that a real server's
// answers can be checked against the server's own contract. A keyword it does not implement is
// an error, never an ignored field: a contract that grows one cannot pass by being overlooked.

const KNOWN = new Set([
  "$ref", "type", "properties", "required", "items", "enum", "const", "minimum", "maximum",
  "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems", "minLength", "maxLength",
  "additionalProperties", "oneOf", "allOf", "not", "if", "then", "else", "nullable", "format",
  // annotations, which carry no assertion
  "description", "title", "default", "example", "examples", "deprecated", "summary", "$comment",
]);

const typeOk = (value, type) => {
  switch (type) {
    case "null": return value === null;
    case "boolean": return typeof value === "boolean";
    case "string": return typeof value === "string";
    case "integer": return typeof value === "number" && Number.isInteger(value);
    case "number": return typeof value === "number" && Number.isFinite(value);
    case "object": return typeof value === "object" && value !== null && !Array.isArray(value);
    case "array": return Array.isArray(value);
    default: throw new Error(`unsupported type ${type}`);
  }
};

const describe = (value) => (value === null ? "null" : Array.isArray(value) ? "array" : typeof value);
const isObject = (value) => typeof value === "object" && value !== null && !Array.isArray(value);
const canonical = (value) => JSON.stringify(value, (key, item) =>
  isObject(item) ? Object.fromEntries(Object.entries(item).sort()) : item);
const same = (a, b) => canonical(a) === canonical(b);

export function compile(contract) {
  const resolve = (ref) => {
    if (!ref.startsWith("#/")) throw new Error(`only local references are supported: ${ref}`);
    let node = contract;
    for (const part of ref.slice(2).split("/")) {
      node = node?.[part.replace(/~1/g, "/").replace(/~0/g, "~")];
      if (node === undefined) throw Object.assign(new Error(`unresolved reference ${ref}`), { unresolved: true });
    }
    return node;
  };
  // A reference the contract does not define is a defect of the contract: it is collected, and
  // the rest of the contract is still checked.
  const defects = [];
  // One entry for each reference that does not resolve, with the first place it was met.
  const addDefect = (where, err) => {
    if (!defects.some((defect) => defect.endsWith(err.message))) defects.push(`${where}: ${err.message}`);
  };

  // Every schema the contract names is checked for keywords this validator does not implement,
  // whether or not a run's answers reach it: an unsupported keyword is never passed over.
  const audit = (schema, where, seen) => {
    if (!isObject(schema) || seen.has(schema)) return;
    seen.add(schema);
    for (const keyword of Object.keys(schema)) {
      if (!KNOWN.has(keyword)) throw new Error(`${where}: unsupported keyword ${keyword}`);
    }
    const types = schema.type === undefined ? [] : Array.isArray(schema.type) ? schema.type : [schema.type];
    for (const type of types) typeOk(null, type);
    if (schema.$ref !== undefined) {
      try {
        audit(resolve(schema.$ref), `${where} -> ${schema.$ref}`, seen);
      } catch (err) {
        if (err.unresolved !== true) throw err;
        addDefect(where, err);
      }
    }
    for (const [name, part] of Object.entries(schema.properties ?? {})) audit(part, `${where}.${name}`, seen);
    if (schema.items !== undefined) audit(schema.items, `${where}[]`, seen);
    if (isObject(schema.additionalProperties)) audit(schema.additionalProperties, `${where}.*`, seen);
    for (const part of schema.allOf ?? []) audit(part, where, seen);
    for (const part of schema.oneOf ?? []) audit(part, where, seen);
    if (schema.not !== undefined) audit(schema.not, where, seen);
    if (schema.if !== undefined) audit(schema.if, `${where} if`, seen);
    if (schema.then !== undefined) audit(schema.then, `${where} then`, seen);
    if (schema.else !== undefined) audit(schema.else, `${where} else`, seen);
  };
  for (const [name, schema] of Object.entries(contract.components?.schemas ?? {})) audit(schema, name, new Set());
  // A request body and a response are walked the same way: each is a reference, or holds a
  // content type that names a schema.
  const auditBody = (body, where) => {
    let node = body;
    if (typeof node.$ref === "string") {
      try {
        node = resolve(node.$ref);
      } catch (err) {
        if (err.unresolved !== true) throw err;
        addDefect(where, err);
        return;
      }
    }
    for (const [type, content] of Object.entries(isObject(node) ? node.content ?? {} : {})) {
      if (isObject(content) && content.schema !== undefined) {
        audit(content.schema, `${where} ${type}`, new Set());
      }
    }
  };
  for (const [path, item] of Object.entries(contract.paths ?? {})) {
    for (const [method, operation] of Object.entries(item)) {
      if (!isObject(operation)) continue;
      const where = `${method.toUpperCase()} ${path}`;
      if (isObject(operation.requestBody)) auditBody(operation.requestBody, `${where} requestBody`);
      for (const [status, response] of Object.entries(operation.responses ?? {})) {
        if (isObject(response)) auditBody(response, `${where} ${status}`);
      }
    }
  }

  const check = (schema, value, path, errors) => {
    if (schema === true) return;
    if (schema === false) { errors.push(`${path}: no value is allowed here`); return; }
    if (!isObject(schema)) throw new Error(`${path}: not a schema`);
    for (const keyword of Object.keys(schema)) {
      if (!KNOWN.has(keyword)) throw new Error(`${path}: unsupported keyword ${keyword}`);
    }
    if (schema.$ref !== undefined) check(resolve(schema.$ref), value, path, errors);
    if (schema.nullable === true && value === null) return;
    if (schema.type !== undefined) {
      const types = Array.isArray(schema.type) ? schema.type : [schema.type];
      if (!types.some((type) => typeOk(value, type))) {
        errors.push(`${path}: expected ${types.join(" or ")}, got ${describe(value)}`);
        return;
      }
    }
    if (schema.const !== undefined && !same(value, schema.const)) {
      errors.push(`${path}: must be ${JSON.stringify(schema.const)}`);
    }
    if (schema.enum !== undefined && !schema.enum.some((option) => same(value, option))) {
      errors.push(`${path}: must be one of ${JSON.stringify(schema.enum)}`);
    }
    if (typeof value === "number") {
      if (schema.minimum !== undefined && value < schema.minimum) errors.push(`${path}: must be at least ${schema.minimum}`);
      if (schema.maximum !== undefined && value > schema.maximum) errors.push(`${path}: must be at most ${schema.maximum}`);
      if (schema.exclusiveMinimum !== undefined && value <= schema.exclusiveMinimum) errors.push(`${path}: must be more than ${schema.exclusiveMinimum}`);
      if (schema.exclusiveMaximum !== undefined && value >= schema.exclusiveMaximum) errors.push(`${path}: must be less than ${schema.exclusiveMaximum}`);
    }
    if (typeof value === "string") {
      if (schema.minLength !== undefined && value.length < schema.minLength) errors.push(`${path}: must be at least ${schema.minLength} characters`);
      if (schema.maxLength !== undefined && value.length > schema.maxLength) errors.push(`${path}: must be at most ${schema.maxLength} characters`);
    }
    if (Array.isArray(value)) {
      if (schema.minItems !== undefined && value.length < schema.minItems) errors.push(`${path}: must have at least ${schema.minItems} items`);
      if (schema.maxItems !== undefined && value.length > schema.maxItems) errors.push(`${path}: must have at most ${schema.maxItems} items`);
      if (schema.items !== undefined) value.forEach((item, index) => check(schema.items, item, `${path}[${index}]`, errors));
    }
    if (isObject(value)) {
      for (const name of schema.required ?? []) {
        if (!(name in value)) errors.push(`${path}: missing ${name}`);
      }
      const properties = schema.properties ?? {};
      for (const [name, item] of Object.entries(value)) {
        if (name in properties) check(properties[name], item, `${path}.${name}`, errors);
        else if (schema.additionalProperties === false) errors.push(`${path}: unexpected ${name}`);
        else if (isObject(schema.additionalProperties)) check(schema.additionalProperties, item, `${path}.${name}`, errors);
      }
    }
    for (const part of schema.allOf ?? []) check(part, value, path, errors);
    if (schema.oneOf !== undefined) {
      const matched = schema.oneOf.filter((part) => {
        const probe = [];
        check(part, value, path, probe);
        return probe.length === 0;
      });
      if (matched.length !== 1) errors.push(`${path}: matched ${matched.length} of ${schema.oneOf.length} alternatives, expected exactly one`);
    }
    if (schema.not !== undefined) {
      const probe = [];
      check(schema.not, value, path, probe);
      if (probe.length === 0) errors.push(`${path}: must not match ${JSON.stringify(schema.not)}`);
    }
    if (schema.if !== undefined) {
      // What the value is decides which of the two the rest of the schema applies.
      const probe = [];
      check(schema.if, value, path, probe);
      if (probe.length === 0) {
        if (schema.then !== undefined) check(schema.then, value, path, errors);
      } else if (schema.else !== undefined) {
        check(schema.else, value, path, errors);
      }
    }
  };

  return {
    defects: [...new Set(defects)],
    validate: (schema, value, path = "$") => {
      const errors = [];
      check(schema, value, path, errors);
      return errors;
    },
  };
}

// What the contract says about one answer, by route, method, status and content type:
//   { kind: "schema", schema }  the status and the content type are documented, with a schema
//   { kind: "no-schema" }        documented, with no schema for that content type (a status alone,
//                               or a type whose content carries no schema)
//   { kind: "other-type", listed }  the status is documented with other content types only
//   { kind: "undocumented" }     the contract does not document that status for the route
export function describeResponse(contract, path, method, status, contentType) {
  const operation = contract.paths[path]?.[method];
  if (operation === undefined) throw new Error(`the contract does not define ${method.toUpperCase()} ${path}`);
  const response = operation.responses[status];
  if (response === undefined) return { kind: "undocumented" };
  const node = response.$ref ? contract.components.responses?.[response.$ref.split("/").pop()] : response;
  if (node === undefined) throw new Error(`the contract's reference ${response.$ref} does not resolve`);
  const content = node.content ?? {};
  const entry = content[contentType];
  if (entry !== undefined) return entry.schema === undefined ? { kind: "no-schema" } : { kind: "schema", schema: entry.schema };
  if (Object.keys(content).length === 0) return { kind: "no-schema" };
  return { kind: "other-type", listed: Object.keys(content) };
}

// The schema for one answer, or null when the contract gives none for that status and type.
export function responseSchema(contract, path, method, status, contentType) {
  const described = describeResponse(contract, path, method, status, contentType);
  return described.kind === "schema" ? described.schema : null;
}

// The property names a schema documents, through references and allOf.
export function documentedProperties(contract, schema, seen = new Set()) {
  if (!isObject(schema) || seen.has(schema)) return [];
  seen.add(schema);
  const names = Object.keys(schema.properties ?? {});
  if (schema.$ref !== undefined) {
    const ref = schema.$ref;
    names.push(...documentedProperties(contract, contract.components.schemas[ref.split("/").pop()], seen));
  }
  for (const part of schema.allOf ?? []) names.push(...documentedProperties(contract, part, seen));
  return [...new Set(names)];
}
