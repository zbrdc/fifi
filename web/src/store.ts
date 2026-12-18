/**
 * Views never touch localStorage or IndexedDB directly; persistence
 * goes through this module.
 */

import type { FinishReason, ReasoningEffort, ThinkingMode, Usage } from "./api.js";

export interface DrawerSettings {
  /** Null omits temperature so the engine applies its generation_config.json default. */
  temperature: number | null;
  /** Null omits top_p so the engine applies its generation_config.json default. */
  topP: number | null;
  /** Null omits top_k so the engine applies its generation_config.json default. */
  topK: number | null;
  /** Null omits max_tokens so the engine's remaining context is the only output bound. */
  maxTokens: number | null;
  thinking: ThinkingMode;
  /** Null omits reasoning_effort so x-thinking or the model default governs. */
  reasoningEffort: ReasoningEffort | null;
  systemMessage: string;
  /** Sends `x-sample-trace` on new replies. No effect — the request
   * fails with 400 — when the server's sample_trace setting is off. */
  recordTrace: boolean;
}

export type ThemeChoice = "system" | "light" | "dark";

/** Window the status bar's trends and rate averages cover. */
export type StatusRange = "2m" | "10m" | "1h";

export interface Settings {
  theme: ThemeChoice;
  model: string;
  inspectorOpen: boolean;
  /** Shows the live status bar and polls /metrics. */
  statusBar: boolean;
  statusRange: StatusRange;
  /** Seconds between /metrics scrapes while the tab is visible. */
  metricsIntervalSec: number;
  drawer: DrawerSettings;
}

export const defaultSettings: Settings = {
  theme: "system",
  model: "",
  inspectorOpen: false,
  statusBar: false,
  statusRange: "10m",
  metricsIntervalSec: 5,
  drawer: {
    temperature: null,
    topP: null,
    topK: null,
    maxTokens: null,
    thinking: "default",
    reasoningEffort: null,
    systemMessage: "",
    recordTrace: false,
  },
};

const SETTINGS_KEY = "fifi-settings";

export function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (raw === null) return { ...defaultSettings };
    const stored: unknown = JSON.parse(raw);
    const settings = coerceSettings(stored);
    // A key persisted by an earlier build is never read; drop it with the next write.
    if (objectOf(stored)["apiKey"] !== undefined) {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
    }
    return settings;
  } catch {
    return { ...defaultSettings };
  }
}

/** Validate a persisted settings value field by field, falling back to
 *  the default wherever the stored value has the wrong type or sits
 *  outside the contract bounds of api/openapi.yaml ChatRequest. */
export function coerceSettings(raw: unknown): Settings {
  const root = objectOf(raw);
  const drawer = objectOf(root["drawer"]);
  return {
    theme: themeOf(root["theme"]),
    model: stringOf(root["model"], defaultSettings.model),
    inspectorOpen: root["inspectorOpen"] === true,
    // New behavior stays off until it is turned on explicitly.
    statusBar: root["statusBar"] === true,
    statusRange: statusRangeOf(root["statusRange"]),
    metricsIntervalSec: boundedIntegerOf(root["metricsIntervalSec"], defaultSettings.metricsIntervalSec, 5, 60),
    drawer: {
      // Preserve explicitly saved numeric overrides (including 0); null/unset falls back to model default.
      temperature: optionalBoundedNumberOf(drawer["temperature"], 0, 2),
      topP: optionalBoundedNumberOf(drawer["topP"], 0, 1),
      topK: optionalTopKOf(drawer["topK"]),
      maxTokens: optionalMaxTokensOf(drawer["maxTokens"]),
      thinking: thinkingOf(drawer["thinking"]),
      reasoningEffort: reasoningEffortOf(drawer["reasoningEffort"]),
      systemMessage: stringOf(drawer["systemMessage"], defaultSettings.drawer.systemMessage),
      recordTrace: drawer["recordTrace"] === true,
    },
  };
}

function objectOf(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function stringOf(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

function optionalBoundedNumberOf(value: unknown, min: number, max: number): number | null {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  return value < min || value > max ? null : value;
}

function optionalTopKOf(value: unknown): number | null {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1) return null;
  return value;
}

function optionalMaxTokensOf(value: unknown): number | null {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1) return null;
  return value;
}

function boundedIntegerOf(value: unknown, fallback: number, min: number, max: number): number {
  if (typeof value !== "number" || !Number.isInteger(value)) return fallback;
  return value < min || value > max ? fallback : value;
}

function statusRangeOf(value: unknown): StatusRange {
  return value === "2m" || value === "10m" || value === "1h" ? value : defaultSettings.statusRange;
}

function themeOf(value: unknown): ThemeChoice {
  return value === "light" || value === "dark" ? value : "system";
}

function thinkingOf(value: unknown): ThinkingMode {
  return value === "on" || value === "off" ? value : "default";
}

function reasoningEffortOf(value: unknown): ReasoningEffort | null {
  return value === "none" ||
    value === "minimal" ||
    value === "low" ||
    value === "medium" ||
    value === "high" ||
    value === "xhigh"
    ? value
    : null;
}

type SettingsListener = (s: Settings) => void;
const listeners = new Set<SettingsListener>();

type StorageErrorListener = (message: string) => void;
const errorListeners = new Set<StorageErrorListener>();

export function saveSettings(next: Settings): void {
  let failure: unknown = null;
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
  } catch (err) {
    failure = err;
  }
  for (const cb of listeners) cb(next);
  if (failure !== null) {
    const reason = failure instanceof Error ? failure.message : String(failure);
    for (const cb of errorListeners) cb("Could not save settings: " + reason);
  }
}

/** The bearer API key, for as long as the tab's session lasts: a reload does
 *  not ask for it again. It is kept in the tab's session storage, never in
 *  local storage or a cookie, so the browser clears it when the tab's session
 *  ends; a tab the browser duplicates or restores can carry it over, and a
 *  script in the page can read it while the tab is open, as it can read
 *  anything else the page holds. An engine that offers a web session keeps
 *  the key out of the page altogether (an HttpOnly cookie). */
export const API_KEY_SLOT = "fifi.api-key";

function readSessionKey(): string {
  try {
    return globalThis.sessionStorage?.getItem(API_KEY_SLOT) ?? "";
  } catch {
    // A browser can refuse storage; the key then lives in memory, for this page.
    return "";
  }
}

let apiKey = readSessionKey();

export function loadApiKey(): string {
  return apiKey;
}

/** What the tab's session storage is known to hold of a key that is asked about: that very
 *  key, another key, no key, or — when the browser refuses the read — nothing that can be
 *  said. The key is compared in memory, and does not leave this module. */
export function sessionKeyHolds(key: string): "same" | "other" | "none" | "unknown" {
  try {
    const held = globalThis.sessionStorage?.getItem(API_KEY_SLOT);
    // A slot that is not there reads as null, and one that was emptied as "".
    if (held === undefined) return "unknown";
    if (held === null || held === "") return "none";
    return held === key ? "same" : "other";
  } catch {
    return "unknown";
  }
}

/** What the tab's session storage is known to hold of the key: a key, nothing, or — when
 *  the browser refuses the read — nothing that can be said. */
export function sessionKeyState(): "key" | "none" | "unknown" {
  const held = sessionKeyHolds("");
  // A slot that holds something holds a key, and an emptied one holds none. The empty string
  // is not a key, so the slot can never be said to hold the same as it.
  return held === "other" ? "key" : held === "same" ? "none" : held;
}

/** Sets the key for this page and, where the browser allows it, for the tab's
 *  session. Returns whether the session storage is confirmed to hold what was
 *  asked: a write that did not take would leave the wrong key for the next
 *  reload, so the slot is read back before the save is called done. `false`
 *  is a storage that is refused, a write that did not take, and a slot that
 *  could not be read back after the write — in which last case the slot may
 *  hold the key. A caller that hears `false` has to say that much and no
 *  more; the key is in memory for this page either way. */
const keyListeners = new Set<(key: string) => void>();

/** Called whenever the key changes, from wherever it was changed, so that a
 *  control showing the key follows it instead of keeping an old copy. */
export function onApiKeyChange(cb: (key: string) => void): void {
  keyListeners.add(cb);
}

export function saveApiKey(key: string): boolean {
  apiKey = key;
  for (const cb of keyListeners) cb(key);
  try {
    const storage = globalThis.sessionStorage;
    if (storage === undefined) return false;
    if (key === "") storage.removeItem(API_KEY_SLOT);
    else storage.setItem(API_KEY_SLOT, key);
    return storage.getItem(API_KEY_SLOT) === (key === "" ? null : key);
  } catch {
    // As above: the key stays in memory for this page.
    return false;
  }
}

export function onSettingsChange(cb: SettingsListener): void {
  listeners.add(cb);
}

export function onStorageError(cb: StorageErrorListener): void {
  errorListeners.add(cb);
}

export interface UiToolCall {
  name: string;
  arguments: string;
}

/** One piece of the reply's raw text, as the GUI received it: which of
 * the three rendered regions the piece belongs to and its UTF-8 byte
 * length. Enough to map any trace offset to a region without storing
 * the piece text again (the packet carries it). Only recorded when
 * trace capture is armed for the reply. */
export interface TraceSeg {
  field: "content" | "reasoning" | "tool";
  bytes: number;
}

export type UiMessageState = "complete" | "streaming" | "stopped" | "error";

export interface UiMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  toolCalls?: UiToolCall[];
  state: UiMessageState;
  errorMessage?: string;
  finishReason?: FinishReason;
  usage?: Usage;
  durationMs?: number;
  createdAt: number;
  /** The server reply id — the key for /v1/sampler-trace. */
  replyId?: string;
  /** The server's creation time for the request behind this reply, Unix seconds. Kept with
   *  the reply for display. It does not identify the request: the server numbers requests
   *  from one when it starts, so after a restart the same id and second can name another. */
  replyCreated?: number;
  /** Present only when capture was armed; see TraceSeg. */
  traceSegs?: TraceSeg[];
  /** The model that generated this traced reply, even if the picker later changes. */
  traceModel?: string;
}

export interface ChatRecord {
  id: string;
  title: string;
  model: string;
  createdAt: number;
  updatedAt: number;
  messages: UiMessage[];
}

const DB_NAME = "fifi-web";
const DB_VERSION = 1;
const STORE = "chats";

let dbPromise: Promise<IDBDatabase> | null = null;

function openDb(): Promise<IDBDatabase> {
  if (dbPromise === null) {
    dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE)) {
          const store = db.createObjectStore(STORE, { keyPath: "id" });
          store.createIndex("updatedAt", "updatedAt");
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error("IndexedDB open failed"));
    });
  }
  return dbPromise;
}

function request<T>(mode: IDBTransactionMode, run: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return openDb().then(
    (db) =>
      new Promise<T>((resolve, reject) => {
        const tx = db.transaction(STORE, mode);
        const req = run(tx.objectStore(STORE));
        let result: T | undefined;
        req.onsuccess = () => { result = req.result; };
        req.onerror = () => reject(req.error ?? new Error("IndexedDB request failed"));
        // A request's success is not the transaction's: a transaction can still abort after
        // one of its requests succeeded, and nothing of it is then in the store. What was
        // written is given only when the transaction has committed.
        tx.oncomplete = () => resolve(result as T);
        tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction failed"));
        tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction was aborted"));
      })
  );
}

export function listChats(): Promise<ChatRecord[]> {
  return request<ChatRecord[]>("readonly", (s) => s.getAll()).then((rows) =>
    rows.sort((a, b) => b.updatedAt - a.updatedAt)
  );
}

export function getChat(id: string): Promise<ChatRecord | undefined> {
  return request<ChatRecord | undefined>("readonly", (s) => s.get(id));
}

export function putChat(chat: ChatRecord): Promise<ChatRecord> {
  return request<IDBValidKey>("readwrite", (s) => s.put(chat)).then(() => chat);
}

export function deleteChat(id: string): Promise<void> {
  return request<undefined>("readwrite", (s) => s.delete(id)).then(() => undefined);
}

/** Read a chat and write it back in one transaction, so that the change is applied to what
 *  the store holds at that moment and not to a copy that was read earlier. A chat that is not
 *  stored is left alone: the caller keeps its own copy. */
export function updateChat(id: string, change: (chat: ChatRecord) => ChatRecord): Promise<ChatRecord | undefined> {
  return openDb().then(
    (db) =>
      new Promise<ChatRecord | undefined>((resolve, reject) => {
        const tx = db.transaction(STORE, "readwrite");
        const store = tx.objectStore(STORE);
        let updated: ChatRecord | undefined;
        const read = store.get(id);
        read.onsuccess = () => {
          const current = read.result as ChatRecord | undefined;
          if (current === undefined) return;
          updated = change(current);
          store.put(updated);
        };
        tx.oncomplete = () => resolve(updated);
        tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction failed"));
        tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction was aborted"));
      })
  );
}

/** randomUUID requires HTTPS, while getRandomValues also works over LAN HTTP. */
function newId(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6]! & 0x0f) | 0x40;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function newChatRecord(model: string): ChatRecord {
  const now = Date.now();
  return {
    id: newId(),
    title: "New chat",
    model,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

export function newUiMessage(role: "user" | "assistant", content: string): UiMessage {
  return { id: newId(), role, content, state: "complete", createdAt: Date.now() };
}

export function titleFromText(text: string): string {
  const clean = text.trim().replace(/\s+/g, " ");
  return clean.length <= 42 ? clean : clean.slice(0, 41) + "\u2026";
}
