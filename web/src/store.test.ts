import { test } from "node:test";
import { deepStrictEqual, ok, strictEqual } from "node:assert";
import {
  coerceSettings,
  defaultSettings,
  loadApiKey,
  loadSettings,
  newChatRecord,
  newUiMessage,
  saveApiKey,
  saveSettings,
  sessionKeyHolds,
  sessionKeyState,
} from "./store.js";

test("chat and message IDs work when randomUUID is unavailable on LAN HTTP", () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "crypto");
  let sequence = 0;
  Object.defineProperty(globalThis, "crypto", {
    configurable: true,
    value: {
      getRandomValues(bytes: Uint8Array): Uint8Array {
        bytes.fill(++sequence);
        return bytes;
      },
    },
  });
  try {
    const chat = newChatRecord("fifi-q36");
    const message = newUiMessage("user", "hello");
    const uuidV4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
    ok(uuidV4.test(chat.id));
    ok(uuidV4.test(message.id));
    ok(chat.id !== message.id);
  } finally {
    if (original) Object.defineProperty(globalThis, "crypto", original);
    else Reflect.deleteProperty(globalThis, "crypto");
  }
});

/** A fully valid stored drawer; each case replaces one field. */
const baseDrawer = {
  temperature: 0.5,
  topP: 0.5,
  topK: 8,
  maxTokens: 64,
  thinking: "on",
  reasoningEffort: null,
  systemMessage: "s",
  recordTrace: true,
} as const;

test("valid stored settings pass through unchanged", () => {
  const raw = {
    theme: "dark",
    model: "fifi-8b",
    inspectorOpen: true,
    statusBar: false,
    statusRange: "1h",
    metricsIntervalSec: 15,
    drawer: {
      temperature: 0.2,
      topP: 0.9,
      topK: 40,
      maxTokens: 512,
      thinking: "on",
      reasoningEffort: "medium",
      systemMessage: "be brief",
      recordTrace: true,
    },
  };
  deepStrictEqual(coerceSettings(raw), {
    theme: "dark",
    model: "fifi-8b",
    inspectorOpen: true,
    statusBar: false,
    statusRange: "1h",
    metricsIntervalSec: 15,
    drawer: {
      temperature: 0.2,
      topP: 0.9,
      topK: 40,
      maxTokens: 512,
      thinking: "on",
      reasoningEffort: "medium",
      systemMessage: "be brief",
      recordTrace: true,
    },
  });
});

test("status bar settings coerce to the contract", () => {
  const kept = coerceSettings({ statusBar: false, statusRange: "2m", metricsIntervalSec: 30, drawer: baseDrawer });
  strictEqual(kept.statusBar, false);
  strictEqual(kept.statusRange, "2m");
  strictEqual(kept.metricsIntervalSec, 30);
  const on = coerceSettings({ statusBar: true, statusRange: "7d", metricsIntervalSec: 2, drawer: baseDrawer });
  strictEqual(on.statusBar, true);
  strictEqual(on.statusRange, defaultSettings.statusRange);
  strictEqual(on.metricsIntervalSec, defaultSettings.metricsIntervalSec);
  // Anything but an explicit true leaves the bar off: new behavior stays
  // off until it is turned on.
  const wrong = coerceSettings({ statusBar: "yes", statusRange: "1h", metricsIntervalSec: 30, drawer: baseDrawer });
  strictEqual(wrong.statusBar, false);
  const absent = coerceSettings({ drawer: baseDrawer });
  strictEqual(absent.statusBar, false);
  strictEqual(defaultSettings.statusBar, false);
  strictEqual(absent.statusRange, defaultSettings.statusRange);
  strictEqual(absent.metricsIntervalSec, defaultSettings.metricsIntervalSec);
});

test("explicitly saved legacy sampling numbers (e.g. temperature 0.7, topP 1) are preserved", () => {
  const saved = coerceSettings({
    theme: "system",
    model: "qwen36",
    drawer: { temperature: 0.7, topP: 1, topK: 0, maxTokens: 2048, thinking: "default", systemMessage: "" },
  });
  strictEqual(saved.drawer.temperature, 0.7);
  strictEqual(saved.drawer.topP, 1);
  // Legacy topK 0 meant "unset", so it maps to null (model default).
  strictEqual(saved.drawer.topK, null);
});

test("an explicit null maxTokens is preserved as the unset context default", () => {
  const saved = coerceSettings({ drawer: { ...baseDrawer, maxTokens: null } });
  strictEqual(saved.drawer.maxTokens, null);
  strictEqual(defaultSettings.drawer.maxTokens, null);
});

test("a wrong-typed field falls back to its default", () => {
  const out = coerceSettings({
    theme: "blue",
    model: null,
    drawer: {
      temperature: "abc",
      topP: null,
      topK: "40",
      maxTokens: "2048",
      thinking: "maybe",
      reasoningEffort: "turbo",
      systemMessage: 7,
    },
  });
  deepStrictEqual(out, defaultSettings);
});

test("missing or non-object input yields the defaults", () => {
  deepStrictEqual(coerceSettings(undefined), defaultSettings);
  deepStrictEqual(coerceSettings("junk"), defaultSettings);
  deepStrictEqual(coerceSettings({ drawer: "junk" }), defaultSettings);
});

test("null stored values yield the defaults instead of throwing", () => {
  deepStrictEqual(coerceSettings(null), defaultSettings);
  deepStrictEqual(coerceSettings({ drawer: null }), defaultSettings);
});

test("an array is never treated as a settings object", () => {
  const root = Object.assign(["junk"], {
    drawer: { ...baseDrawer },
  });
  deepStrictEqual(coerceSettings(root), defaultSettings);
  const drawer = Object.assign([], {
    temperature: 0.5,
    topP: 0.5,
    topK: 8,
    maxTokens: 64,
  });
  deepStrictEqual(coerceSettings({ drawer }), defaultSettings);
});

test("out-of-contract drawer values fall back to the field default", () => {
  const cases: Array<{ key: "temperature" | "topP" | "topK" | "maxTokens"; value: unknown }> = [
    { key: "temperature", value: -1 },
    { key: "temperature", value: 2.5 },
    { key: "temperature", value: NaN },
    { key: "temperature", value: Infinity },
    { key: "temperature", value: -Infinity },
    { key: "temperature", value: null },
    { key: "temperature", value: [0.7] },
    { key: "temperature", value: "0.7" },
    { key: "topP", value: 1.5 },
    { key: "topP", value: -0.1 },
    { key: "topP", value: NaN },
    { key: "topP", value: Infinity },
    { key: "topP", value: null },
    { key: "topP", value: [1] },
    { key: "topP", value: "1" },
    { key: "topK", value: 1.5 },
    { key: "topK", value: -1 },
    { key: "topK", value: NaN },
    { key: "topK", value: Infinity },
    { key: "topK", value: null },
    { key: "topK", value: [8] },
    { key: "topK", value: "8" },
    { key: "maxTokens", value: 0 },
    { key: "maxTokens", value: 1.5 },
    { key: "maxTokens", value: -5 },
    { key: "maxTokens", value: NaN },
    { key: "maxTokens", value: Infinity },
    { key: "maxTokens", value: null },
    { key: "maxTokens", value: [64] },
    { key: "maxTokens", value: "64" },
  ];
  for (const c of cases) {
    const out = coerceSettings({ drawer: { ...baseDrawer, [c.key]: c.value } });
    deepStrictEqual(
      out.drawer,
      { ...baseDrawer, [c.key]: defaultSettings.drawer[c.key] },
      c.key + " <- " + String(c.value) + " must fall back to " + defaultSettings.drawer[c.key]
    );
  }
});

test("the exact contract boundary values are accepted", () => {
  const lower = coerceSettings({
    drawer: { ...baseDrawer, temperature: 0, topP: 0, topK: 1, maxTokens: 1 },
  });
  deepStrictEqual(lower.drawer, {
    ...baseDrawer,
    temperature: 0,
    topP: 0,
    topK: 1,
    maxTokens: 1,
  });
  const upper = coerceSettings({ drawer: { ...baseDrawer, temperature: 2, topP: 1 } });
  strictEqual(upper.drawer.temperature, 2);
  strictEqual(upper.drawer.topP, 1);
});

test("the API key is kept for the tab's session and never reaches local storage", () => {
  const written: string[] = [];
  const session = new Map<string, string>();
  const originalLocal = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const originalSession = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: () =>
        JSON.stringify({ theme: "dark", model: "fifi-8b", apiKey: "sk-old", drawer: baseDrawer }),
      setItem: (_name: string, value: string) => written.push(value),
    },
  });
  Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true,
    value: {
      getItem: (name: string) => session.get(name) ?? null,
      setItem: (name: string, value: string) => {
        session.set(name, value);
      },
      removeItem: (name: string) => {
        session.delete(name);
      },
    },
  });
  try {
    saveApiKey("");
    const settings = loadSettings();
    strictEqual(settings.theme, "dark");
    strictEqual("apiKey" in settings, false);
    strictEqual(written.length, 1);
    ok(!written[0]?.includes("sk-old"));
    strictEqual(loadApiKey(), "");
    strictEqual(saveApiKey("sk-1"), true);
    strictEqual(loadApiKey(), "sk-1");
    strictEqual(session.get("fifi.api-key"), "sk-1");
    saveSettings({ ...loadSettings(), model: "fifi-9b" });
    ok(written.every((text) => !text.includes("sk-1")));
    // Forgetting the key takes it out of the tab's session as well.
    strictEqual(saveApiKey(""), true);
    strictEqual(session.has("fifi.api-key"), false);
    strictEqual(loadApiKey(), "");
  } finally {
    if (originalLocal) Object.defineProperty(globalThis, "localStorage", originalLocal);
    else Reflect.deleteProperty(globalThis, "localStorage");
    if (originalSession) Object.defineProperty(globalThis, "sessionStorage", originalSession);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});

test("a key saved earlier in the tab is there again after a reload", async () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true,
    value: {
      getItem: (name: string) => (name === "fifi.api-key" ? "sk-reloaded" : null),
      setItem: () => {},
      removeItem: () => {},
    },
  });
  try {
    // A second copy of the module is what a reload of the page gets.
    const path = "./store.js?reloaded=1";
    const reloaded = (await import(path)) as typeof import("./store.js");
    strictEqual(reloaded.loadApiKey(), "sk-reloaded");
  } finally {
    if (original) Object.defineProperty(globalThis, "sessionStorage", original);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});

test("a browser that refuses session storage keeps the key in memory for the page", () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true,
    get() {
      throw new Error("storage refused");
    },
  });
  try {
    strictEqual(saveApiKey("sk-2"), false);
    strictEqual(loadApiKey(), "sk-2");
    strictEqual(saveApiKey(""), false);
    strictEqual(loadApiKey(), "");
  } finally {
    if (original) Object.defineProperty(globalThis, "sessionStorage", original);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});

test("a slot that cannot be read back after the write leaves the save unconfirmed", () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  const session = new Map<string, string>();
  Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true,
    value: {
      getItem: (name: string) => {
        if (name === "fifi.api-key") throw new Error("read-back refused");
        return session.get(name) ?? null;
      },
      setItem: (name: string, value: string) => {
        session.set(name, value);
      },
      removeItem: (name: string) => {
        session.delete(name);
      },
    },
  });
  try {
    // The write took, and the page cannot know that: it is told that the save is not
    // confirmed, which is all a caller may say of it.
    strictEqual(saveApiKey("sk-3"), false);
    strictEqual(loadApiKey(), "sk-3");
    strictEqual(session.get("fifi.api-key"), "sk-3");
  } finally {
    if (original) Object.defineProperty(globalThis, "sessionStorage", original);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});

test("what the tab's storage is known to hold of a key asked about is that key, another key, nothing, or unknown", () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  const install = (getItem: (() => string | null) | null) =>
    Object.defineProperty(globalThis, "sessionStorage", {
      configurable: true,
      value: getItem === null ? undefined : { getItem },
    });
  try {
    install(() => "sk-4");
    strictEqual(sessionKeyHolds("sk-4"), "same");
    strictEqual(sessionKeyHolds("sk-5"), "other");
    // After a removal, any key that is still there is another key.
    strictEqual(sessionKeyHolds(""), "other");
    install(() => null);
    strictEqual(sessionKeyHolds("sk-4"), "none");
    strictEqual(sessionKeyHolds(""), "none");
    install(() => "");
    strictEqual(sessionKeyHolds("sk-4"), "none");
    strictEqual(sessionKeyHolds(""), "none");
    install(() => {
      throw new Error("read refused");
    });
    strictEqual(sessionKeyHolds("sk-4"), "unknown");
    // A browser without session storage says nothing either.
    install(null);
    strictEqual(sessionKeyHolds("sk-4"), "unknown");
  } finally {
    if (original) Object.defineProperty(globalThis, "sessionStorage", original);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});

test("what the tab's storage is known to hold of the key is a key, nothing, or unknown", () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  const install = (getItem: (() => string | null) | null) =>
    Object.defineProperty(globalThis, "sessionStorage", {
      configurable: true,
      value: getItem === null ? undefined : { getItem },
    });
  try {
    install(() => null);
    strictEqual(sessionKeyState(), "none");
    install(() => "");
    strictEqual(sessionKeyState(), "none");
    install(() => "sk-4");
    strictEqual(sessionKeyState(), "key");
    install(() => {
      throw new Error("read refused");
    });
    strictEqual(sessionKeyState(), "unknown");
    // A browser without session storage says nothing either.
    install(null);
    strictEqual(sessionKeyState(), "unknown");
  } finally {
    if (original) Object.defineProperty(globalThis, "sessionStorage", original);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});

test("recordTrace coerces strictly: only true is true", () => {
  strictEqual(coerceSettings({ drawer: { ...baseDrawer, recordTrace: true } }).drawer.recordTrace, true);
  strictEqual(coerceSettings({ drawer: { ...baseDrawer, recordTrace: undefined } }).drawer.recordTrace, false);
  strictEqual(
    coerceSettings({ drawer: { ...baseDrawer, recordTrace: "true" } }).drawer.recordTrace,
    false
  );
});


test("a browser that will not remove the saved key is told so, not that the key is gone", () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true,
    value: {
      getItem: (name: string) => (name === "fifi.api-key" ? "sk-old" : null),
      setItem: () => {},
      removeItem: () => {
        throw new Error("removal refused");
      },
    },
  });
  try {
    strictEqual(saveApiKey(""), false);
    // This page no longer uses the key, and the caller has been told that a
    // reload would find the old one.
    strictEqual(loadApiKey(), "");
  } finally {
    if (original) Object.defineProperty(globalThis, "sessionStorage", original);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});

test("a saved key that cannot be replaced is reported, and so is a write that did not take", () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true,
    value: {
      getItem: (name: string) => (name === "fifi.api-key" ? "sk-old" : null),
      setItem: () => {
        throw new Error("write refused");
      },
      removeItem: () => {},
    },
  });
  try {
    strictEqual(saveApiKey("sk-new"), false);
    strictEqual(loadApiKey(), "sk-new");
  } finally {
    if (original) Object.defineProperty(globalThis, "sessionStorage", original);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
  // A storage that accepts the call and keeps nothing is a write that did not take.
  Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true,
    value: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  });
  try {
    strictEqual(saveApiKey("sk-new"), false);
    strictEqual(loadApiKey(), "sk-new");
  } finally {
    if (original) Object.defineProperty(globalThis, "sessionStorage", original);
    else Reflect.deleteProperty(globalThis, "sessionStorage");
  }
});
