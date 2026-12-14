import { test } from "node:test";
import { ok, strictEqual } from "node:assert";
import { keyOutcomeFor } from "./keynote.js";

/** Every notice of a Save or a Forget, for every state the tab's storage can be known in. */
const notices = (): string[] => {
  const all: string[] = [];
  for (const kind of ["set", "removed"] as const) {
    for (const held of ["same", "other", "none", "unknown"] as const) all.push(keyOutcomeFor(kind, held));
  }
  return all;
};

test("the notice of a key says what the tab's storage is known to hold of it, and nothing more", () => {
  // A reload has the key again only when the storage is known to hold that very key.
  strictEqual(keyOutcomeFor("set", "same"), "Key set for this tab. A reload has it again, unless the browser's storage cannot be read then.");
  ok(keyOutcomeFor("set", "other").startsWith("Key set for this page."));
  ok(keyOutcomeFor("set", "other").includes("keeps another key for this tab, not the one set here"));
  ok(keyOutcomeFor("set", "none").startsWith("Key set for this page."));
  ok(keyOutcomeFor("set", "none").includes("keeps no key for this tab"));
  ok(keyOutcomeFor("set", "unknown").startsWith("Key set for this page."));
  ok(keyOutcomeFor("set", "unknown").includes("could not be confirmed"));
  strictEqual(keyOutcomeFor("removed", "none"), "Key removed.");
  ok(keyOutcomeFor("removed", "other").startsWith("Key removed from this page."));
  ok(keyOutcomeFor("removed", "unknown").startsWith("Key removed from this page."));
  // No state of the storage is said to make the key set for the tab, but the one that holds it.
  for (const text of notices()) ok(!/set for this tab/.test(text) || text.startsWith("Key set for this tab."), text);
});

test("no notice of a key promises what a reload will ask for: the server decides that", () => {
  for (const text of notices()) {
    ok(!/asks? for/i.test(text), text);
    ok(!/prompt/i.test(text), text);
  }
});
