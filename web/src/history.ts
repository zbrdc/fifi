/**
 * No DOM and no storage access, so Node can unit test this module.
 */

import type {
  ChatMessage,
  ChatRequestBody,
  ReasoningEffort,
  ThinkingCapability,
  ThinkingMode,
} from "./api.js";
import type { ChatRecord, Settings } from "./store.js";

/** History turns as they are stored; only role and content are read. */
export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
}

/** Contract messages for a request: the system message first when set,
 *  every user turn exactly once, and assistant turns that produced text
 *  (a whitespace-only reply counts as no text). */
export function buildMessages(systemMessage: string, history: readonly HistoryTurn[]): ChatMessage[] {
  const messages: ChatMessage[] = [];
  if (systemMessage.trim() !== "") {
    messages.push({ role: "system", content: systemMessage });
  }
  for (const m of history) {
    if (m.role === "user") messages.push({ role: "user", content: m.content });
    else if (m.content.trim() !== "") messages.push({ role: "assistant", content: m.content });
  }
  return messages;
}

/** Why a send must not go out yet, or null when it may. The server
 * requires a model (or x-engine/x-session, which this UI never sends),
 * but buildChatBody omits the field while no model is selected — for
 * example in the moment between saving an API key and the model list
 * (which auto-selects the first model) landing. Sending then earned
 * an opaque server 400 rendered as "Reply failed". */
export function noModelNotice(model: string): string | null {
  if (model !== "") return null;
  return "No model is selected yet. Pick one in the model menu; if it is empty, the server has not reported a ready model.";
}

export function buildChatBody(
  settings: Settings,
  messages: ChatMessage[],
  opts: {
    sampleTraceAllowed?: boolean | null;
    thinkingCapability?: ThinkingCapability | null;
  } = {}
): ChatRequestBody {
  const allowTrace = opts.sampleTraceAllowed !== false;
  const cap = opts.thinkingCapability ?? null;
  let xThinking: ThinkingMode | undefined;
  let reasoningEffort: ReasoningEffort | undefined;

  if (cap?.toggleable === false) {
    xThinking = undefined;
    reasoningEffort = undefined;
  } else if (settings.drawer.thinking === "off") {
    xThinking = "off";
    reasoningEffort = undefined;
  } else if (
    settings.drawer.reasoningEffort !== null &&
    (cap === null || cap.efforts.includes(settings.drawer.reasoningEffort))
  ) {
    reasoningEffort = settings.drawer.reasoningEffort;
    xThinking = undefined;
  } else if (settings.drawer.thinking === "on") {
    xThinking = "on";
  }

  return {
    model: settings.model === "" ? undefined : settings.model,
    messages,
    temperature: settings.drawer.temperature === null ? undefined : settings.drawer.temperature,
    top_p: settings.drawer.topP === null ? undefined : settings.drawer.topP,
    top_k:
      settings.drawer.topK !== null && settings.drawer.topK > 0
        ? settings.drawer.topK
        : undefined,
    max_tokens: settings.drawer.maxTokens === null ? undefined : settings.drawer.maxTokens,
    "x-thinking": xThinking,
    reasoning_effort: reasoningEffort,
    "x-sample-trace": allowTrace && settings.drawer.recordTrace ? true : undefined,
  };
}

export interface MessageHit {
  id: string;
  query: string;
  excerpt: string;
}

/** One row per chat. Only read beyond a matching title when showing a message preview. */
export function searchChat(
  record: Pick<ChatRecord, "title" | "messages">, query: string, preview: boolean
): MessageHit | "chat" | null {
  const q = query.trim().toLowerCase();
  if (!q) return "chat";
  const title = record.title.toLowerCase().includes(q);
  if (title && !preview) return "chat";
  for (const message of record.messages) {
    const at = message.content.toLowerCase().indexOf(q);
    if (at < 0) continue;
    if (!preview) return "chat";
    const start = Math.max(0, at - 12);
    const excerpt = (start > 0 ? "…" : "") + message.content.slice(start, at + 60).replace(/\s+/g, " ");
    return { id: message.id, query: q, excerpt };
  }
  return title ? "chat" : null;
}

/** A conversation as markdown, for export. */
export function chatMarkdown(record: { title: string; messages: readonly HistoryTurn[] }): string {
  const lines: string[] = ["# " + record.title, ""];
  for (const m of record.messages) {
    if (m.content === "") continue;
    lines.push(m.role === "user" ? "## You" : "## fifi", "", m.content, "");
  }
  return lines.join("\n");
}
