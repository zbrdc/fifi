import { test } from "node:test";
import { deepStrictEqual, strictEqual } from "node:assert";
import { buildChatBody, buildMessages, noModelNotice } from "./history.js";
import { defaultSettings, type Settings, type UiMessage } from "./store.js";

function msg(
  role: "user" | "assistant",
  content: string,
  state: UiMessage["state"] = "complete"
): UiMessage {
  return { id: role + "-" + content, role, content, state, createdAt: 0 };
}

/** Documentation guard of the removed pre-fix builder only: oldBuild is test-local, so this covers no production code. */
function oldBuild(systemMessage: string, history: UiMessage[], userText: string) {
  const messages: { role: string; content: string }[] = [];
  if (systemMessage.trim() !== "") {
    messages.push({ role: "system", content: systemMessage });
  }
  for (const m of history) {
    if (m.role === "user") messages.push({ role: "user", content: m.content });
    else if (m.content !== "") messages.push({ role: "assistant", content: m.content });
  }
  messages.push({ role: "user", content: userText });
  return messages;
}

test("the old two-step builder duplicated the newest user turn", () => {
  const history = [
    msg("user", "user1"),
    msg("assistant", "assistant1"),
    msg("user", "user2"),
  ];
  const userTurns = oldBuild("", history, "user2")
    .filter((m) => m.role === "user")
    .map((m) => m.content);
  deepStrictEqual(userTurns, ["user1", "user2", "user2"]);
});

test("after user1, assistant1, user2 each turn is sent exactly once", () => {
  const history = [
    msg("user", "user1"),
    msg("assistant", "assistant1"),
    msg("user", "user2"),
  ];
  deepStrictEqual(buildMessages("", history), [
    { role: "user", content: "user1" },
    { role: "assistant", content: "assistant1" },
    { role: "user", content: "user2" },
  ]);
});

test("a non-blank system message is sent first; a blank one is not sent", () => {
  const history = [msg("user", "hello")];
  deepStrictEqual(buildMessages("You are terse.", history), [
    { role: "system", content: "You are terse." },
    { role: "user", content: "hello" },
  ]);
  deepStrictEqual(buildMessages("   ", history), [{ role: "user", content: "hello" }]);
});

test("an assistant turn with empty content is skipped", () => {
  const history = [msg("user", "hi"), msg("assistant", ""), msg("user", "again")];
  deepStrictEqual(buildMessages("", history), [
    { role: "user", content: "hi" },
    { role: "user", content: "again" },
  ]);
});

test("a whitespace-only assistant turn is skipped", () => {
  const history = [msg("user", "hi"), msg("assistant", "   "), msg("user", "again")];
  deepStrictEqual(buildMessages("", history), [
    { role: "user", content: "hi" },
    { role: "user", content: "again" },
  ]);
});

test("a stopped partial assistant turn is kept", () => {
  const history = [msg("user", "hi"), msg("assistant", "partial answ", "stopped")];
  deepStrictEqual(buildMessages("", history), [
    { role: "user", content: "hi" },
    { role: "assistant", content: "partial answ" },
  ]);
});

test("reasoning text is never sent back", () => {
  const assistant = msg("assistant", "the answer");
  assistant.reasoning = "private chain of thought";
  deepStrictEqual(buildMessages("", [msg("user", "q"), assistant]), [
    { role: "user", content: "q" },
    { role: "assistant", content: "the answer" },
  ]);
});

test("the request body uses the contract keys and omits unset model-default sampling fields", () => {
  const settings: Settings = {
    ...defaultSettings,
    model: "fifi-8b",
    drawer: { ...defaultSettings.drawer, topK: null, thinking: "off" },
  };
  const body = buildChatBody(settings, buildMessages("", [msg("user", "hi")]));
  const sent = JSON.parse(JSON.stringify(body)) as Record<string, unknown>;
  deepStrictEqual(Object.keys(sent).sort(), [
    "messages",
    "model",
    "x-thinking",
  ]);
  strictEqual(sent["x-thinking"], "off");

  const unset: Settings = { ...defaultSettings, model: "", drawer: { ...defaultSettings.drawer } };
  const bare = JSON.parse(JSON.stringify(buildChatBody(unset, []))) as Record<string, unknown>;
  deepStrictEqual(Object.keys(bare).sort(), [
    "messages",
  ]);

  // Explicit greedy temperature 0 must still be sent verbatim.
  const greedy: Settings = {
    ...defaultSettings,
    model: "fifi-8b",
    drawer: { ...defaultSettings.drawer, temperature: 0 },
  };
  const greedySent = JSON.parse(JSON.stringify(buildChatBody(greedy, []))) as Record<string, unknown>;
  strictEqual(greedySent["temperature"], 0);

  // Authoritative server capability sample_trace=false suppresses x-sample-trace even when armed.
  const traced: Settings = {
    ...defaultSettings,
    model: "fifi-8b",
    drawer: { ...defaultSettings.drawer, recordTrace: true },
  };
  strictEqual(buildChatBody(traced, [], { sampleTraceAllowed: true })["x-sample-trace"], true);
  strictEqual(buildChatBody(traced, [], { sampleTraceAllowed: false })["x-sample-trace"], undefined);
});

test("a system message and non-empty assistant turns are all kept in order", () => {
  const history = [
    msg("user", "user1"),
    msg("assistant", "assistant1"),
    msg("user", "user2"),
  ];
  deepStrictEqual(buildMessages("You are terse.", history), [
    { role: "system", content: "You are terse." },
    { role: "user", content: "user1" },
    { role: "assistant", content: "assistant1" },
    { role: "user", content: "user2" },
  ]);
});

test("the body carries the drawer and model values exactly", () => {
  const settings: Settings = {
    ...defaultSettings,
    model: "fifi-8b",
    drawer: {
      ...defaultSettings.drawer,
      temperature: 0.35,
      topP: 0.75,
      topK: 40,
      maxTokens: 777,
    },
  };
  const body = buildChatBody(settings, []);
  strictEqual(body.model, "fifi-8b");
  strictEqual(body.temperature, 0.35);
  strictEqual(body.top_p, 0.75);
  strictEqual(body.top_k, 40);
  strictEqual(body.max_tokens, 777);

  // Clearing the field omits max_tokens, leaving only the engine's context as the bound.
  const uncapped: Settings = {
    ...defaultSettings,
    model: "fifi-8b",
    drawer: { ...defaultSettings.drawer, maxTokens: null },
  };
  strictEqual(buildChatBody(uncapped, []).max_tokens, undefined);
  deepStrictEqual(
    Object.keys(JSON.parse(JSON.stringify(buildChatBody(uncapped, []))) as Record<string, unknown>),
    ["model", "messages"]
  );
});

test("the serialized body carries x-thinking and never x_thinking", () => {
  const settings: Settings = {
    ...defaultSettings,
    drawer: { ...defaultSettings.drawer, thinking: "off" },
  };
  const sent = JSON.parse(
    JSON.stringify(buildChatBody(settings, []))
  ) as Record<string, unknown>;
  strictEqual(sent["x-thinking"], "off");
  strictEqual(Object.hasOwn(sent, "x_thinking"), false);
});

test("buildChatBody respects thinkingCapability toggleability and supported efforts", () => {
  const flintCap = {
    supported: true,
    toggleable: false,
    default: "model" as const,
    efforts: [],
  };
  const staleSettings: Settings = {
    ...defaultSettings,
    model: "flint",
    drawer: { ...defaultSettings.drawer, thinking: "off", reasoningEffort: "low" },
  };
  const flintBody = JSON.parse(
    JSON.stringify(buildChatBody(staleSettings, [], { thinkingCapability: flintCap }))
  ) as Record<string, unknown>;
  strictEqual(flintBody["x-thinking"], undefined);
  strictEqual(flintBody["reasoning_effort"], undefined);

  // Supported graded effort sends reasoning_effort without conflicting x-thinking.
  const flashCap = {
    supported: true,
    toggleable: true,
    default: "on" as const,
    efforts: ["none", "low", "medium", "high", "xhigh"] as Array<
      "none" | "minimal" | "low" | "medium" | "high" | "xhigh"
    >,
  };
  const flashLow: Settings = {
    ...defaultSettings,
    model: "flash-next",
    drawer: { ...defaultSettings.drawer, thinking: "on", reasoningEffort: "low" },
  };
  const flashBody = JSON.parse(
    JSON.stringify(buildChatBody(flashLow, [], { thinkingCapability: flashCap }))
  ) as Record<string, unknown>;
  strictEqual(flashBody["reasoning_effort"], "low");
  strictEqual(flashBody["x-thinking"], undefined);

  // Unsupported effort ("minimal" on flash-next) falls back cleanly to binary x-thinking.
  const flashMinimal: Settings = {
    ...defaultSettings,
    model: "flash-next",
    drawer: { ...defaultSettings.drawer, thinking: "on", reasoningEffort: "minimal" },
  };
  const fallbackBody = JSON.parse(
    JSON.stringify(buildChatBody(flashMinimal, [], { thinkingCapability: flashCap }))
  ) as Record<string, unknown>;
  strictEqual(fallbackBody["reasoning_effort"], undefined);
  strictEqual(fallbackBody["x-thinking"], "on");
});

test("noModelNotice names the missing selection and stays silent once set", () => {
  const notice = noModelNotice("");
  strictEqual(typeof notice, "string");
  strictEqual((notice ?? "").includes("No model is selected yet"), true);
  strictEqual(noModelNotice("fifi-q36"), null);
});

test("search keeps title matches and locates the first matching message by id", async () => {
  const { searchChat } = await import("./history.js");
  const answer = msg("assistant", "Find a\nTrain");
  const record = { title: "Train trip", messages: [msg("user", "where?"), answer, msg("user", "train")] };
  strictEqual(searchChat(record, "trip", true), "chat");
  strictEqual(searchChat(record, "TRAIN", false), "chat");
  strictEqual(searchChat(record, "where", false), "chat");
  strictEqual(searchChat(record, "plane", true), null);
  strictEqual(searchChat(record, "  ", true), "chat");
  deepStrictEqual(searchChat(record, " TRAIN ", true), { id: answer.id, query: "train", excerpt: "Find a Train" });
});

test("chat export renders title and turns as markdown", async () => {
  const { chatMarkdown } = await import("./history.js");
  const out = chatMarkdown({
    title: "Demo",
    messages: [
      { role: "user" as const, content: "hi" },
      { role: "assistant" as const, content: "" },
      { role: "assistant" as const, content: "hello" },
    ],
  });
  strictEqual(out, "# Demo\n\n## You\n\nhi\n\n## fifi\n\nhello\n");
});
