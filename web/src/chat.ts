/**
 * Streaming text accumulates on the message and the reply's markdown is
 * re-rendered at most once per animation frame, so code fences settle
 * as they stream without re-rendering per token.
 */

import {
  ApiError,
  chatStream,
  describeError,
  type ChatRequestBody,
  type EngineSamplingDefaults,
  type ThinkingCapability,
  type ToolCallDelta,
  type Usage,
} from "./api";
import { buildChatBody, buildMessages, noModelNotice } from "./history";
import {
  deleteChat,
  getChat,
  listChats as listStoredChats,
  loadSettings,
  onSettingsChange,
  saveSettings,
  newChatRecord,
  newUiMessage,
  putChat,
  updateChat,
  type ChatRecord,
  type Settings,
  type TraceSeg,
  type UiMessage,
} from "./store";
import type { InspectorField } from "./drawer";
import { formatDuration, formatSpeed, formatTokens } from "./format";
import { DeadChats } from "./deadchats";
import { renderMarkdown, renderMarkdownIncremental } from "./markdown";
import { copyText, downloadText, flashCopied } from "./copy";
import { composeOutgoing, isLargePaste, isLongMessage, looksTextual, pasteSummary } from "./paste";

export interface ChatHooks {
  onBusyChange(busy: boolean): void;
  /** The server rejected the credential a reply started with, in the credential generation
   *  that reply captured when its stream started. */
  onUnauthorized(credentialEpoch: number): void;
  onChatsChanged(): void;
  onNotice(text: string): void;
  /** One polite announcement per stream lifecycle event, never per token. */
  onAnnounce(text: string): void;
  /** The user asked to inspect a reply's sampler trace. */
  onShowTrace(message: UiMessage): void;
  /** The user clicked an inline parameter chip and wants the inspector focused there. */
  onOpenInspector?(field?: InspectorField): void;
  /** The user asked to see the request behind a reply. */
  onInspectRequest?(replyId: string, created: number): void;
  /** The page's credential generation when a reply starts; a reply's speed belongs to it. */
  getCredentialEpoch?(): number;
  /** Reported after a completed reply with positive decode speed, with the credential
   *  generation the reply started under. */
  onReplySpeed?(tokPerSec: number, credentialEpoch: number): void;
}

const utf8 = new TextEncoder();

/** Appends one piece to the reply's raw→field map, merging consecutive
 * pieces of the same field so the stored array stays small. Byte lengths
 * because the packet's offsets are UTF-8 bytes into the raw text. */
function appendSeg(segs: TraceSeg[], field: TraceSeg["field"], text: string): void {
  if (text === "") return;
  const bytes = utf8.encode(text).length;
  const last = segs[segs.length - 1];
  if (last !== undefined && last.field === field) last.bytes += bytes;
  else segs.push({ field, bytes });
}

interface StreamDom {
  root: HTMLElement;
  waiting: HTMLElement;
  thinking: HTMLDetailsElement | null;
  thinkingText: Text | null;
  /** The markdown host for the reply text; re-rendered per flush. */
  textHost: HTMLElement;
  /** The text the host currently shows, for incremental re-render. */
  renderedText: string;
  tools: HTMLElement | null;
  meta: HTMLElement;
  actions: HTMLElement;
}

/** One generation: the request, the reply it writes, and the elements it
 * streams into while its chat is the one on screen. */
interface Run {
  chat: ChatRecord;
  /** What the request is made with, taken when the send was pressed: the
   *  settings and the engine capabilities of that moment, not of the moment
   *  the stream starts. */
  settings: Settings;
  sampleTraceAllowed: boolean | null;
  thinkingCapability: ThinkingCapability | null;
  /** The reply being written; set when the stream starts. */
  message: UiMessage | null;
  controller: AbortController;
  started: boolean;
  /** The server admitted the request; the waiting line says so. */
  admitted: boolean;
  dom: StreamDom | null;
  pendingContent: string;
  pendingReasoning: string;
  flushHandle: number;
  startedAt: number;
  credentialEpoch: number;
  toolCalls: Map<number, { name: string; args: string }>;
}

export class ChatView {
  private readonly column: HTMLElement;
  private readonly scroll: HTMLElement;
  private readonly input: HTMLTextAreaElement;
  private readonly sendButton: HTMLButtonElement;
  private readonly sendIcon: HTMLElement;
  private readonly stopIcon: HTMLElement;
  private readonly hooks: ChatHooks;

  private chat: ChatRecord | null = null;
  private offline = false;
  private readonly deadChats = new DeadChats();
  /** Chats whose deletion succeeded: nothing of them is kept or saved after that. */
  private readonly droppedChats = new Set<string>();
  /** One generation per chat, by chat id: a chat that is not on screen keeps
   * generating, and the chat on screen streams into its own elements. */
  private readonly runs = new Map<string, Run>();
  /** The latest record of every chat whose last save has not been confirmed: a generation's
   *  own record, and a record whose save failed. Such a record is what the list and a reopened
   *  chat show; once its save has landed, the stored one is used again. */
  private readonly unsaved = new Map<string, { record: ChatRecord; version: number }>();
  /** Each list read waiting for storage, with the records the page held while it waited:
   *  an answer keeps a chat saved after the read took its copy, even once its save has landed
   *  and released it, so a later pending read cannot hide that chat. */
  private readonly listReads = new Set<Map<string, ChatRecord>>();
  /** How many saves have been started for a chat, and the last of them. */
  private readonly saveVersions = new Map<string, number>();
  private readonly saves = new Map<string, Promise<void>>();
  /** The latest title a rename gave a chat: a save that was already under way must not put
   *  the older one back. Kept for the life of the page: a title is a few characters, and a
   *  save started later must still put the newest one. */
  private readonly titles = new Map<string, string>();
  /** How many times the view has been asked to show a chat or a new chat. A read that is
   *  answered after a later choice was made does not replace it. */
  private navigation = 0;
  /** Large pastes held as composer attachments until Send. */
  private pendingPastes: string[] = [];
  private pasteTray: HTMLElement | null = null;
  private paramBar: HTMLElement | null = null;
  private engineDefaults: EngineSamplingDefaults | null = null;
  private sampleTraceAllowed: boolean | null = null;
  private thinkingCapability: ThinkingCapability | null = null;
  /** Text files held as attachments; sent as fenced blocks. */
  private pendingFiles: { name: string; text: string }[] = [];
  /** Image attachments: previewed, but a text-only engine cannot take
   * them; Send says so and sends the text parts only. */
  private pendingImages: { name: string; url: string }[] = [];

  constructor(
    column: HTMLElement,
    scroll: HTMLElement,
    input: HTMLTextAreaElement,
    sendButton: HTMLButtonElement,
    sendIcon: HTMLElement,
    stopIcon: HTMLElement,
    hooks: ChatHooks
  ) {
    this.column = column;
    this.scroll = scroll;
    this.input = input;
    this.sendButton = sendButton;
    this.sendIcon = sendIcon;
    this.stopIcon = stopIcon;
    this.hooks = hooks;

    this.input.addEventListener("input", () => this.autosize());
    this.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        void this.send();
      }
    });
    this.input.addEventListener("paste", (e) => {
      const files = e.clipboardData?.files;
      if (files !== undefined && files.length > 0) {
        e.preventDefault();
        void this.addFiles(files);
        return;
      }
      const pasted = e.clipboardData?.getData("text") ?? "";
      if (pasted === "" || !isLargePaste(pasted)) return; // small paste: normal textarea behaviour
      e.preventDefault();
      this.pendingPastes.push(pasted);
      this.renderPasteTray();
      this.updateSendEnabled();
      this.input.focus();
    });
    this.buildParamBar();
    this.buildPasteTray();
    this.buildAttachButton();
    onSettingsChange(() => this.renderParamBar());
    this.sendButton.addEventListener("click", () => {
      const run = this.currentRun();
      if (run !== null) run.controller.abort();
      else void this.send();
    });
    this.renderEmpty();
  }

  setOffline(offline: boolean): void {
    this.offline = offline;
    this.updateSendEnabled();
    if (offline) this.input.placeholder = "The server is unreachable. Sending is disabled.";
    else this.input.placeholder = "Message the model";
  }

  /** Update authoritative model sampling defaults and server trace/thinking capabilities. */
  setEngineContext(ctx: {
    defaults?: EngineSamplingDefaults | null;
    sampleTraceAllowed?: boolean | null;
    thinkingCapability?: ThinkingCapability | null;
  }): void {
    this.engineDefaults = ctx.defaults ?? null;
    this.sampleTraceAllowed = ctx.sampleTraceAllowed ?? null;
    this.thinkingCapability = ctx.thinkingCapability ?? null;
    this.renderParamBar();
  }

  private updateSendEnabled(): void {
    const hasText = this.input.value.trim() !== "" || this.pendingPastes.length > 0 || this.pendingFiles.length > 0;
    const streaming = this.currentRun() !== null;
    this.sendButton.disabled = !streaming && (!hasText || this.offline);
    // Exactly one icon at a time: the class drives CSS, `hidden` is the
    // no-CSS fallback. Both together fix the both-icons-visible state.
    this.sendButton.classList.toggle("is-streaming", streaming);
    this.sendIcon.hidden = streaming;
    this.stopIcon.hidden = !streaming;
    this.sendButton.setAttribute("aria-label", streaming ? "Stop" : "Send");
    this.sendButton.title = streaming ? "Stop" : "Send";
  }

  private autosize(): void {
    this.input.style.height = "auto";
    const cap = Math.max(5 * 24 + 18, Math.floor(window.innerHeight * 0.4));
    this.input.style.height = Math.min(this.input.scrollHeight, cap) + "px";
    this.updateSendEnabled();
  }

  /** The tray above the composer holding large pastes until Send. */
  private buildPasteTray(): void {
    const wrap = this.input.closest(".composer-wrap");
    const composer = this.input.closest(".composer");
    if (wrap === null || composer === null) return;
    const tray = document.createElement("div");
    tray.className = "paste-tray";
    tray.hidden = true;
    wrap.insertBefore(tray, composer);
    this.pasteTray = tray;
  }

  private attachChip(labelText: string, ariaLabel: string, onRemove: () => void, thumbUrl?: string): HTMLElement {
    const chip = document.createElement("span");
    chip.className = "paste-chip";
    if (thumbUrl !== undefined) {
      const img = document.createElement("img");
      img.className = "attach-thumb";
      img.src = thumbUrl;
      img.alt = "";
      chip.append(img);
    }
    const label = document.createElement("span");
    label.textContent = labelText;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "paste-remove";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", ariaLabel);
    remove.addEventListener("click", onRemove);
    chip.append(label, remove);
    return chip;
  }

  private renderPasteTray(): void {
    const tray = this.pasteTray;
    if (tray === null) return;
    tray.textContent = "";
    tray.hidden =
      this.pendingPastes.length === 0 && this.pendingFiles.length === 0 && this.pendingImages.length === 0;
    this.pendingPastes.forEach((text, index) => {
      tray.append(this.attachChip("Pasted text · " + pasteSummary(text), "Remove pasted text " + (index + 1), () => {
        this.pendingPastes.splice(index, 1);
        this.renderPasteTray();
        this.updateSendEnabled();
      }));
    });
    this.pendingFiles.forEach((file, index) => {
      tray.append(this.attachChip("File · " + file.name, "Remove file " + file.name, () => {
        this.pendingFiles.splice(index, 1);
        this.renderPasteTray();
        this.updateSendEnabled();
      }));
    });
    this.pendingImages.forEach((image, index) => {
      tray.append(this.attachChip("Image · " + image.name + " (not sent: text-only engine)", "Remove image " + image.name, () => {
        URL.revokeObjectURL(image.url);
        this.pendingImages.splice(index, 1);
        this.renderPasteTray();
        this.updateSendEnabled();
      }, image.url));
    });
  }

  private clearPastes(): void {
    this.pendingPastes = [];
    this.pendingFiles = [];
    for (const image of this.pendingImages) URL.revokeObjectURL(image.url);
    this.pendingImages = [];
    this.renderPasteTray();
  }

  /** Inline parameter strip above the composer: shows active settings at a glance
   * so sampling overrides, thinking mode, and system prompts are never hidden. */
  private buildParamBar(): void {
    const wrap = this.input.closest(".composer-wrap");
    const composer = this.input.closest(".composer");
    if (wrap === null || composer === null) return;
    const bar = document.createElement("div");
    bar.className = "param-bar";
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Active request settings");
    wrap.insertBefore(bar, composer);
    this.paramBar = bar;
    this.renderParamBar();
  }

  private renderParamBar(): void {
    const bar = this.paramBar;
    if (bar === null) return;
    const d = loadSettings().drawer;
    bar.textContent = "";

    const chip = (
      label: string,
      active: boolean,
      title: string,
      onClick: () => void
    ): HTMLButtonElement => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "param-chip" + (active ? " is-active" : "");
      btn.textContent = label;
      btn.title = title;
      btn.addEventListener("click", onClick);
      return btn;
    };

    const tempDefault = this.engineDefaults?.temperature;
    bar.append(
      chip(
        d.temperature === null
          ? tempDefault !== undefined
            ? `Temp: default (${tempDefault})`
            : "Temp: model default"
          : "Temp: " + d.temperature,
        d.temperature !== null,
        "Temperature — click to edit in inspector",
        () => this.hooks.onOpenInspector?.("temperature")
      )
    );
    if (d.topP !== null) {
      bar.append(
        chip("Top p: " + d.topP, true, "Top p override — click to edit in inspector", () =>
          this.hooks.onOpenInspector?.("topP")
        )
      );
    }
    if (d.topK !== null) {
      bar.append(
        chip("Top k: " + d.topK, true, "Top k override — click to edit in inspector", () =>
          this.hooks.onOpenInspector?.("topK")
        )
      );
    }
    bar.append(
      chip(
        "Max: " + d.maxTokens,
        d.maxTokens !== 2048,
        "Max output tokens — click to edit in inspector",
        () => this.hooks.onOpenInspector?.("maxTokens")
      )
    );
    const cap = this.thinkingCapability;
    if (cap?.toggleable === false) {
      bar.append(
        chip(
          "Thinking: model",
          false,
          "Model-controlled thinking — click to view in inspector",
          () => this.hooks.onOpenInspector?.("thinking")
        )
      );
    } else {
      const nextThinking: Record<typeof d.thinking, typeof d.thinking> = {
        default: "on",
        on: "off",
        off: "default",
      };
      const validEffort =
        d.thinking !== "off" &&
        d.reasoningEffort !== null &&
        (cap === null || cap.efforts.includes(d.reasoningEffort))
          ? d.reasoningEffort
          : null;
      const thinkingText =
        validEffort !== null
          ? "Thinking: " + validEffort
          : d.thinking === "default" && cap !== null
            ? "Thinking: default (" + cap.default + ")"
            : "Thinking: " + d.thinking;
      bar.append(
        chip(
          thinkingText,
          d.thinking !== "default" || validEffort !== null,
          "Click to cycle thinking mode (default → on → off)",
          () => {
            const s = loadSettings();
            saveSettings({ ...s, drawer: { ...s.drawer, thinking: nextThinking[s.drawer.thinking] } });
          }
        )
      );
    }
    const hasSystem = d.systemMessage.trim() !== "";
    bar.append(
      chip(
        hasSystem ? "System: set" : "System",
        hasSystem,
        hasSystem ? "System prompt active — click to edit" : "Add a system prompt",
        () => this.hooks.onOpenInspector?.("systemMessage")
      )
    );
    if (d.recordTrace && this.sampleTraceAllowed !== false) {
      bar.append(
        chip("Trace: on", true, "Sampler trace armed — click to configure", () =>
          this.hooks.onOpenInspector?.("recordTrace")
        )
      );
    }
  }

  /** Attach button and hidden file input at the composer's left edge,
   * plus drag-and-drop onto the composer. */
  private buildAttachButton(): void {
    const composer = this.input.closest(".composer");
    const wrap = this.input.closest(".composer-wrap");
    if (composer === null || wrap === null) return;
    const picker = document.createElement("input");
    picker.type = "file";
    picker.multiple = true;
    picker.hidden = true;
    picker.setAttribute("aria-label", "Attach files");
    picker.addEventListener("change", () => {
      if (picker.files !== null) void this.addFiles(picker.files);
      picker.value = "";
    });
    const button = document.createElement("button");
    button.type = "button";
    button.className = "attach-btn";
    button.textContent = "Attach";
    button.title = "Attach text files or images";
    button.addEventListener("click", () => picker.click());
    composer.insertBefore(button, this.input);
    composer.append(picker);
    wrap.addEventListener("dragover", (e) => e.preventDefault());
    wrap.addEventListener("drop", (e) => {
      e.preventDefault();
      const transfer = (e as DragEvent).dataTransfer;
      if (transfer !== null && transfer.files.length > 0) {
        void this.addFiles(transfer.files);
      }
    });
  }

  /** A record the page holds now: keep it with every list read still waiting. */
  private noteHeld(chat: ChatRecord): void {
    const held = this.runs.get(chat.id)?.chat ?? chat;
    for (const seen of this.listReads) seen.set(chat.id, held);
  }

  private async addFiles(files: FileList): Promise<void> {
    for (const file of Array.from(files)) {
      if (file.type.startsWith("image/")) {
        this.pendingImages.push({ name: file.name, url: URL.createObjectURL(file) });
        continue;
      }
      const text = await file.text().catch(() => null);
      if (text === null || !looksTextual(text)) {
        this.hooks.onNotice("Could not attach " + file.name + ": only text files and images are supported.");
        continue;
      }
      this.pendingFiles.push({ name: file.name, text });
    }
    this.renderPasteTray();
    this.updateSendEnabled();
    this.input.focus();
  }

  /** Stop the generation of the chat named, or of the chat on screen when
   * none is named. The partial reply is kept. */
  abort(id?: string): void {
    const run = id === undefined ? this.currentRun() : this.runs.get(id) ?? null;
    if (run !== null) run.controller.abort();
  }

  /** The ids of the chats that are generating. */
  activeChatIds(): string[] {
    return [...this.runs.keys()];
  }

  /** Mark a chat id as deleted so a finishing stream cannot write it back. */
  forgetChat(id: string): void {
    this.deadChats.mark(id);
  }

  /** The chat is gone from storage: nothing of it is kept in memory. */
  dropChat(id: string): void {
    this.droppedChats.add(id);
    this.unsaved.delete(id);
    this.titles.delete(id);
    this.saveVersions.delete(id);
    this.saves.delete(id);
  }

  /** The last save started for a chat, once it has ended. */
  settled(id: string): Promise<void> {
    return this.saves.get(id) ?? Promise.resolve();
  }

  /** The stored record of a chat, read in its turn among that chat's saves. A save that
   *  started before the read has landed when the read runs; a save that starts while the read
   *  is in flight runs after it, and is in `unsaved` for the caller to prefer. A read can
   *  therefore never be left behind by a save, and is not repeated. */
  private readStored(id: string): Promise<ChatRecord | undefined> {
    const previous = this.saves.get(id) ?? Promise.resolve();
    const read = previous.catch(() => undefined).then(() => getChat(id));
    const turn = read.then(() => undefined, () => undefined).finally(() => {
      if (this.saves.get(id) === turn) this.saves.delete(id);
    });
    this.saves.set(id, turn);
    return read;
  }

  /** Save a chat's record. The saves of one chat run one after the other, in the order they
   *  were started. The record is the chat's current one until its save has landed, and stays
   *  so if the save fails; a chat that was deleted is not written back. */
  private persist(chat: ChatRecord): Promise<void> {
    const id = chat.id;
    if (this.droppedChats.has(id)) return Promise.resolve();
    const title = this.titles.get(id);
    if (title !== undefined) chat.title = title;
    const version = (this.saveVersions.get(id) ?? 0) + 1;
    this.saveVersions.set(id, version);
    this.unsaved.set(id, { record: chat, version });
    this.noteHeld(chat);
    // A delete under way has not succeeded yet: keep the current record, without writing it
    // back while it is marked dead. A successful delete drops it; a failed delete unmarks the
    // chat and saves this record, so an interrupted reply is not lost.
    if (this.deadChats.has(id)) return Promise.resolve();
    const previous = this.saves.get(id) ?? Promise.resolve();
    const save = previous
      .catch(() => undefined)
      .then(() => {
        if (this.deadChats.has(id)) return false;
        return putChat(chat).then(() => true);
      })
      .then(
        (wrote) => {
          if (wrote && this.unsaved.get(id)?.version === version) this.unsaved.delete(id);
        },
        (err: unknown) => {
          this.hooks.onNotice("Could not save this chat: " + reasonOf(err));
        }
      )
      // Nothing is waiting on this chat's saves any more: the entry is dropped, so that the
      // finished save does not keep the record it wrote alive.
      .finally(() => {
        if (this.saves.get(id) === save) this.saves.delete(id);
      });
    this.saves.set(id, save);
    return save;
  }

  /** The records this page holds that are ahead of storage, or are not in it at all: a
   *  generation's own record, and a record whose save has not landed. */
  private heldRecords(): Map<string, ChatRecord> {
    const held = new Map<string, ChatRecord>();
    for (const [id, entry] of this.unsaved) held.set(id, entry.record);
    for (const [id, run] of this.runs) held.set(id, run.chat);
    return held;
  }

  /** The chats the list shows: the stored ones, with a generation's own record and a record
   *  whose save has not landed in their place. A record held when the stored read started stays
   *  in the answer even if its save landed and it was released while the read was in flight,
   *  so that a late answer cannot drop a chat that was there; a chat that is being deleted is
   *  left out, whatever the read saw. When the stored chats cannot be read, only the records
   *  this page holds at that moment are listed — the same records `openChat` can show without
   *  a read — and `stored` says that they are not the stored ones. */
  async listChats(): Promise<{ chats: ChatRecord[]; stored: boolean }> {
    const held = this.heldRecords();
    const seen = new Map(held);
    this.listReads.add(seen);
    let stored: ChatRecord[] = [];
    let readable = true;
    try {
      stored = await listStoredChats();
    } catch {
      readable = false;
    }
    const now = this.heldRecords();
    const merged = new Map<string, ChatRecord>();
    if (readable) {
      for (const record of stored) if (!this.deadChats.has(record.id)) merged.set(record.id, record);
      // A record the page held while this read waited has landed in storage, or was saved after
      // the read took its copy; the read may be too old to have it, so it is kept in the answer.
      // This holds for a read that succeeded only: a read that failed says nothing about
      // storage, and a record released before then cannot be opened, so it is not listed.
      for (const [id, record] of seen) if (!this.deadChats.has(id)) merged.set(id, record);
    }
    for (const [id, record] of now) if (!this.deadChats.has(id)) merged.set(id, record);
    this.listReads.delete(seen);
    // A rename completed while this read waited must show in its answer too, whether the record
    // came from storage before the rename's write or from a retained copy made before it.
    const chats = [...merged.values()].map((record) => {
      const title = this.titles.get(record.id);
      return title === undefined || title === record.title ? record : { ...record, title };
    });
    return { chats: chats.sort((a, b) => b.updatedAt - a.updatedAt), stored: readable };
  }

  /** Undo the dead mark: the delete failed, so the chat keeps saving, including the record
   *  it held while the delete was under way. */
  unforgetChat(id: string): void {
    this.deadChats.unmark(id);
    const held = this.unsaved.get(id);
    if (held !== undefined) void this.persist(held.record);
  }

  async openChat(id: string): Promise<void> {
    // A chat that is generating keeps generating: the view moves, the
    // generation does not.
    // A chat whose deletion is waiting is not opened, and one that was marked while the read
    // was in flight is not shown when the read comes back: the delete waits for this read, and
    // what it is about to delete must not be on screen while it waits.
    if (this.deadChats.has(id)) return;
    this.navigation += 1;
    const navigation = this.navigation;
    let record: ChatRecord | undefined;
    try {
      record = await this.readStored(id);
    } catch (err) {
      if (navigation !== this.navigation || this.deadChats.has(id)) return;
      // The stored copy could not be read. If this page still holds the chat — a generation's
      // own record, or one whose save failed — that record is what is shown; otherwise the
      // current view stays, for the read failed and not the chat.
      if (this.runs.get(id)?.chat === undefined && this.unsaved.get(id)?.record === undefined) {
        this.hooks.onNotice("Could not open this chat: " + reasonOf(err));
        return;
      }
      this.hooks.onNotice("The saved copy of this chat could not be read; showing what this page still holds.");
    }
    // A choice made while the read was in flight — another chat opened, a new chat — is the
    // one that stands; this read is not allowed to replace it.
    if (navigation !== this.navigation) return;
    if (this.deadChats.has(id)) return;
    this.detach();
    // The generation's own record, or a record whose save has not landed, is ahead of the
    // stored one: it holds the reply so far.
    const live = this.runs.get(id)?.chat ?? this.unsaved.get(id)?.record;
    let shown = record;
    if (shown !== undefined) {
      const title = this.titles.get(shown.id);
      if (title !== undefined && title !== shown.title) shown = { ...shown, title };
    }
    this.chat = live ?? shown ?? null;
    this.renderAll();
  }

  newChat(): void {
    this.navigation += 1;
    this.detach();
    this.chat = null;
    this.clearPastes();
    this.renderEmpty();
    this.updateSendEnabled();
    this.input.focus();
  }

  currentChatId(): string | null {
    return this.chat?.id ?? null;
  }

  private renderEmpty(): void {
    this.column.textContent = "";
    const hero = document.createElement("div");
    hero.className = "chat-empty-hero";
    const h2 = document.createElement("h2");
    h2.textContent = "Chat with fifi";
    hero.append(h2);
    this.column.append(hero);
  }

  private renderAll(): void {
    this.column.textContent = "";
    const messages = this.chat?.messages ?? [];
    const run = this.currentRun();
    this.updateSendEnabled();
    if (messages.length === 0) {
      this.renderEmpty();
      return;
    }
    // The reply that is still streaming is drawn by its generation, below.
    for (const m of messages) if (m !== run?.message) this.column.append(this.renderMessage(m));
    if (run !== null && run.message !== null && messages.includes(run.message)) this.attach(run);
    this.scrollToEnd();
  }

  private renderMessage(m: UiMessage): HTMLElement {
    const root = document.createElement("div");
    if (m.role === "user") {
      root.className = "msg msg-user";
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      if (isLongMessage(m.content)) {
        bubble.classList.add("bubble-collapsed");
        const preview = document.createElement("span");
        preview.textContent = m.content;
        const toggle = document.createElement("button");
        toggle.type = "button";
        toggle.className = "msg-expand";
        toggle.textContent = "Show more";
        toggle.setAttribute("aria-expanded", "false");
        toggle.addEventListener("click", () => {
          const expanded = bubble.classList.toggle("bubble-expanded");
          bubble.classList.toggle("bubble-collapsed", !expanded);
          toggle.textContent = expanded ? "Show less" : "Show more";
          toggle.setAttribute("aria-expanded", String(expanded));
        });
        bubble.append(preview, toggle);
      } else {
        bubble.textContent = m.content;
      }
      root.append(bubble);
      root.append(this.buildActions(m));
      return root;
    }
    root.className = "msg msg-assistant";
    if (m.reasoning !== undefined && m.reasoning !== "") {
      root.append(this.buildThinking(m.reasoning, true));
    }
    const text = document.createElement("div");
    text.className = "msg-text markdown";
    renderMarkdown(text, m.content, { onCopyCode: (code, btn) => void this.copyCode(code, btn) });
    root.append(text);
    if (m.toolCalls !== undefined && m.toolCalls.length > 0) {
      root.append(this.buildTools(m.toolCalls));
    }
    if (m.state === "error" && m.errorMessage !== undefined) {
      const err = document.createElement("div");
      err.className = "msg-error";
      err.textContent = m.errorMessage;
      root.append(err);
    }
    root.append(this.buildActions(m));
    root.append(this.buildMeta(m));
    return root;
  }

  private async copyCode(code: string, button: HTMLButtonElement): Promise<void> {
    flashCopied(button, await copyText(code));
  }

  /** Copy for a whole message, plus the trace shortcut on traced replies. */
  private buildActions(m: UiMessage): HTMLElement {
    const row = document.createElement("div");
    row.className = "msg-actions";
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "msg-copy";
    copy.textContent = "Copy";
    copy.setAttribute("aria-label", m.role === "user" ? "Copy your message" : "Copy reply");
    const raw = m.content;
    copy.addEventListener("click", () => {
      void copyText(raw).then((ok) => flashCopied(copy, ok));
    });
    row.append(copy);
    if (m.role === "user") {
      const edit = document.createElement("button");
      edit.type = "button";
      edit.className = "msg-copy";
      edit.textContent = "Edit";
      edit.setAttribute("aria-label", "Edit this message and resend");
      edit.addEventListener("click", () => this.editUserMessage(m));
      row.append(edit);
    } else {
      const regen = document.createElement("button");
      regen.type = "button";
      regen.className = "msg-copy";
      regen.textContent = m.state === "error" ? "Retry" : "Regenerate";
      regen.setAttribute("aria-label", "Regenerate this reply");
      regen.addEventListener("click", () => this.regenerate(m));
      const download = document.createElement("button");
      download.type = "button";
      download.className = "msg-copy";
      download.textContent = "Download";
      download.setAttribute("aria-label", "Download this reply as markdown");
      download.addEventListener("click", () => downloadText("reply.md", raw, "text/markdown"));
      row.append(regen, download);
    }
    if (m.role === "assistant" && m.replyId !== undefined && m.traceSegs !== undefined) {
      row.append(this.buildTraceButton(m));
    }
    if (
      m.role === "assistant" &&
      m.replyId !== undefined &&
      m.replyCreated !== undefined &&
      this.hooks.onInspectRequest !== undefined
    ) {
      row.append(this.buildInspectButton(m));
    }
    return row;
  }

  private buildInspectButton(m: UiMessage): HTMLButtonElement {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "msg-copy";
    btn.textContent = "Inspect request";
    btn.setAttribute("aria-label", "Show this reply's request in the inspector");
    btn.addEventListener("click", () => this.hooks.onInspectRequest?.(m.replyId ?? "", m.replyCreated ?? 0));
    return btn;
  }

  private buildTraceButton(m: UiMessage): HTMLButtonElement {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "msg-trace-btn";
    btn.textContent = "Token trace";
    btn.addEventListener("click", () => this.hooks.onShowTrace(m));
    return btn;
  }

  private buildThinking(reasoning: string, closed: boolean): HTMLDetailsElement {
    const details = document.createElement("details");
    details.className = "msg-thinking";
    if (!closed) details.open = true;
    const summary = document.createElement("summary");
    summary.textContent = "Thinking";
    const body = document.createElement("div");
    body.className = "thinking-text";
    body.textContent = reasoning;
    details.append(summary, body);
    return details;
  }

  private buildTools(calls: { name: string; arguments: string }[]): HTMLElement {
    const wrap = document.createElement("div");
    wrap.className = "msg-tools";
    for (const call of calls) {
      wrap.append(this.buildToolBlock(call.name, call.arguments));
    }
    return wrap;
  }

  private buildToolBlock(name: string, argsText: string): HTMLElement {
    const block = document.createElement("div");
    block.className = "tool-call";
    const head = document.createElement("div");
    head.className = "tool-call-head";
    const nameEl = document.createElement("div");
    nameEl.className = "tool-call-name";
    nameEl.textContent = name;
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "code-copy";
    copy.textContent = "Copy";
    copy.setAttribute("aria-label", "Copy tool arguments");
    copy.addEventListener("click", () => {
      void copyText(argsText).then((ok) => flashCopied(copy, ok));
    });
    head.append(nameEl, copy);
    const args = document.createElement("pre");
    args.className = "tool-call-args";
    args.textContent = argsText;
    block.append(head, args);
    return block;
  }

  private buildMeta(m: UiMessage): HTMLElement {
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    const parts: string[] = [];
    if (m.state === "stopped") parts.push("stopped");
    if (m.finishReason === "length") parts.push("Cut off: length");
    else if (m.finishReason === "tool_calls") parts.push("Tool calls");
    if (m.usage !== undefined) {
      parts.push(
        formatTokens(m.usage.prompt_tokens) + " prompt",
        formatTokens(m.usage.completion_tokens) + " out"
      );
      if (m.usage.reused_tokens !== undefined && m.usage.reused_tokens > 0) {
        parts.push(formatTokens(m.usage.reused_tokens) + " reused");
      }
    }
    if (m.durationMs !== undefined) {
      parts.push(formatDuration(m.durationMs));
      if (m.usage !== undefined) {
        const speed = formatSpeed(m.usage.completion_tokens, m.durationMs);
        if (speed !== "") parts.push(speed);
      }
    }
    meta.textContent = parts.join(" \u00b7 ");
    return meta;
  }

  private scrollToEnd(): void {
    this.scroll.scrollTop = this.scroll.scrollHeight;
  }

  private buildBody(run: Run): ChatRequestBody {
    const settings = run.settings;
    const body = buildChatBody(
      settings,
      buildMessages(settings.drawer.systemMessage, run.chat.messages),
      {
        sampleTraceAllowed: run.sampleTraceAllowed,
        thinkingCapability: run.thinkingCapability,
      }
    );
    // One named session per chat: turns stick to one engine, and the
    // monitor groups this chat's rates under its id.
    body["x-session"] = "web-" + run.chat.id;
    return body;
  }

  private async send(): Promise<void> {
    const fileBlocks = this.pendingFiles.map((f) => "File: " + f.name + "\n```\n" + f.text + "\n```");
    const text = composeOutgoing(this.input.value, [...this.pendingPastes, ...fileBlocks]);
    if (text !== "" && this.pendingImages.length > 0) {
      this.hooks.onNotice("Images are not sent: this engine takes text only.");
    }
    if (text === "" || this.offline) return;
    const noModel = noModelNotice(loadSettings().model);
    if (noModel !== null) {
      this.hooks.onNotice(noModel);
      return;
    }
    // A chat answers one message at a time; other chats are not held up.
    if (this.currentRun() !== null) return;
    if (this.chat === null) {
      this.chat = newChatRecord(loadSettings().model);
    }
    const chat = this.chat;
    // A chat whose deletion is waiting for a save takes no new turn.
    if (this.deadChats.has(chat.id)) return;
    // The generation is registered before the first await, so a second send
    // in this chat cannot start another, and a switch away does not end it.
    const run = this.beginRun(chat);
    // The composer belongs to the view, not to the chat: what was typed is
    // sent now, whether or not this chat is still on screen once it is saved.
    this.input.value = "";
    this.clearPastes();
    this.autosize();
    try {
      const userMsg = newUiMessage("user", text);
      chat.messages.push(userMsg);
      chat.title = chat.messages.some((m) => m.role === "user")
        ? titleOf(chat)
        : chat.title;
      chat.updatedAt = Date.now();
      // The turn is on screen and the generation is in the list before the save is awaited: a
      // slow store must not leave an accepted message invisible, nor its mark out of the list.
      if (this.chat === chat) this.renderTurn(chat, userMsg);
      this.hooks.onChatsChanged();
      const saving = this.persist(chat);
      // A stop, or the deletion of this chat, ends the generation at once, while the save goes
      // on in the background. The message itself was accepted; only its reply was stopped.
      const stopped = (): void => {
        if (run.started) return;
        this.endRun(run);
        this.hooks.onChatsChanged();
        this.hooks.onAnnounce("Stopped");
      };
      if (run.controller.signal.aborted) stopped();
      else run.controller.signal.addEventListener("abort", stopped, { once: true });
      await saving;
      if (run.controller.signal.aborted) return;
      if (this.deadChats.has(chat.id)) {
        // The chat was deleted while its save was under way: no generation starts for it.
        this.endRun(run);
        this.hooks.onChatsChanged();
        return;
      }
      this.launchAssistant(run);
    } catch (err) {
      // The stream never started; drop the busy state instead of wedging it.
      this.endRun(run);
      this.hooks.onNotice("Could not send the message: " + reasonOf(err));
    }
  }

  /** Push a fresh assistant message and start its stream. The chat's
   * generation must already be registered by the caller. */
  private launchAssistant(run: Run): void {
    const assistant = newUiMessage("assistant", "");
    assistant.state = "streaming";
    run.message = assistant;
    // The record joins the chat at stream start, so a reload, a chat switch,
    // and the next request all see it. buildMessages skips its empty content.
    run.chat.messages.push(assistant);
    this.startStream(run);
  }

  /** Re-run the turn of an assistant message: drop it and everything
   * after it, then stream a fresh reply to the same history. */
  private regenerate(m: UiMessage): void {
    const chat = this.chat;
    if (chat === null || this.currentRun() !== null || this.offline || this.deadChats.has(chat.id)) return;
    const idx = chat.messages.indexOf(m);
    if (idx < 0) return;
    const run = this.beginRun(chat);
    chat.messages.splice(idx);
    chat.updatedAt = Date.now();
    void this.persist(chat);
    this.hooks.onChatsChanged();
    this.renderAll();
    this.launchAssistant(run);
  }

  /** Load a user message back into the composer and drop it and
   * everything after it, so Send creates the revised turn. */
  private editUserMessage(m: UiMessage): void {
    const chat = this.chat;
    if (chat === null || this.currentRun() !== null || this.deadChats.has(chat.id)) return;
    const idx = chat.messages.indexOf(m);
    if (idx < 0) return;
    chat.messages.splice(idx);
    chat.updatedAt = Date.now();
    void this.persist(chat);
    this.input.value = m.content;
    this.renderAll();
    this.autosize();
    this.input.focus();
  }

  /** The generation of the chat on screen, if it has one. */
  private currentRun(): Run | null {
    if (this.chat === null) return null;
    return this.runs.get(this.chat.id) ?? null;
  }

  /** Register one generation for a chat, before anything is awaited. */
  private beginRun(chat: ChatRecord): Run {
    const run: Run = {
      chat,
      settings: loadSettings(),
      sampleTraceAllowed: this.sampleTraceAllowed,
      thinkingCapability: this.thinkingCapability,
      message: null,
      controller: new AbortController(),
      started: false,
      admitted: false,
      dom: null,
      pendingContent: "",
      pendingReasoning: "",
      flushHandle: 0,
      startedAt: 0,
      credentialEpoch: 0,
      toolCalls: new Map(),
    };
    this.runs.set(chat.id, run);
    this.noteHeld(chat);
    this.syncBusy();
    return run;
  }

  /** A generation that was ended before its stream started. */
  private endRun(run: Run): void {
    if (this.runs.get(run.chat.id) === run) this.runs.delete(run.chat.id);
    this.syncBusy();
  }

  /** The view's busy state follows the generations: every registration and
   *  every removal goes through here, so it cannot be left on or off. */
  private syncBusy(): void {
    this.updateSendEnabled();
    this.hooks.onBusyChange(this.runs.size > 0);
  }

  /** Rename the chat's current record — the generation's own copy, a copy whose save has not
   *  landed, and the stored one — and nothing else. The stored record is read and written in
   *  one transaction, so a reply saved just before or just after the rename is not replaced
   *  by the older list of messages the row was drawn from. */
  async renameChat(id: string, title: string): Promise<void> {
    this.titles.set(id, title);
    const run = this.runs.get(id);
    if (run !== undefined) run.chat.title = title;
    const live = this.unsaved.get(id)?.record;
    if (live !== undefined) live.title = title;
    if (this.chat?.id === id) this.chat.title = title;
    // A record retained by a list read that is still waiting carries the old title too: keep
    // its copy under the title this rename gave the chat, so an older answer cannot draw it
    // back or export it under the old name.
    for (const seen of this.listReads) {
      const held = seen.get(id);
      if (held !== undefined && held.title !== title) seen.set(id, { ...held, title });
    }
    try {
      await updateChat(id, (stored) => ({ ...stored, title }));
    } catch (err) {
      this.hooks.onNotice("Could not rename this chat: " + reasonOf(err));
    }
  }

  /** Draw the turn that was just accepted in the chat on screen. */
  private renderTurn(chat: ChatRecord, message: UiMessage): void {
    if (chat.messages.length <= 2) this.renderAll();
    else this.column.append(this.renderMessage(message));
    this.scrollToEnd();
  }

  /** The view leaves a chat that is generating: its elements go with the
   * view, the generation goes on and writes into the reply. */
  private detach(): void {
    const run = this.currentRun();
    if (run === null) return;
    if (run.flushHandle !== 0) {
      cancelAnimationFrame(run.flushHandle);
      run.flushHandle = 0;
    }
    run.pendingContent = "";
    run.pendingReasoning = "";
    run.dom = null;
  }

  /** The chat of a generation is on screen: its reply gets elements that
   * show what has streamed so far, and streaming goes on in them. */
  private attach(run: Run): void {
    const dom = this.createStreamDom();
    run.dom = dom;
    if (run.admitted) dom.waiting.textContent = "Admitted. Prefilling.";
    const msg = run.message;
    if (msg === null) return;
    run.pendingReasoning = msg.reasoning ?? "";
    run.pendingContent = msg.content;
    this.flushNow(run);
    this.renderToolsNow(run);
  }

  private startStream(run: Run): void {
    const chat = run.chat;
    const assistant = run.message;
    if (assistant === null) return;
    const body = this.buildBody(run);
    // Arming is pre-generation: the segment map is recorded only for
    // replies the server was asked to trace.
    if (body["x-sample-trace"] === true) {
      assistant.traceSegs = [];
      assistant.traceModel = body.model;
    }
    run.started = true;
    run.startedAt = performance.now();
    run.credentialEpoch = this.hooks.getCredentialEpoch?.() ?? 0;
    if (this.chat === chat && run.dom === null) this.attach(run);
    this.syncBusy();
    this.hooks.onAnnounce("Answering");

    const finish = (state: "complete" | "stopped" | "error", errorMessage?: string, usage?: Usage) => {
      const dom = run.dom;
      if (dom !== null) {
        dom.waiting.remove();
        dom.textHost.classList.remove("caret");
        // Final render settles any unterminated fence, then actions appear.
        renderMarkdown(dom.textHost, assistant.content, {
          onCopyCode: (code, btn) => void this.copyCode(code, btn),
        });
        if (state === "error" && errorMessage !== undefined) {
          const error = document.createElement("div");
          error.className = "msg-error";
          error.textContent = errorMessage;
          dom.root.insertBefore(error, dom.meta);
        }
        dom.actions.replaceChildren(...this.buildActions(assistant).childNodes);
        dom.meta.textContent = "";
      }
      // Keep the placeholder; the error line carries the reason.
      assistant.state = state;
      assistant.errorMessage = errorMessage;
      if (usage !== undefined) assistant.usage = usage;
      assistant.durationMs = performance.now() - run.startedAt;
      if (
        state === "complete" &&
        assistant.usage !== undefined &&
        assistant.usage.completion_tokens > 0 &&
        assistant.durationMs > 0
      ) {
        this.hooks.onReplySpeed?.((assistant.usage.completion_tokens / assistant.durationMs) * 1000, run.credentialEpoch);
      }
      if (dom !== null) dom.meta.textContent = this.buildMeta(assistant).textContent;
      chat.updatedAt = Date.now();
      // The record stays the chat's current one until this save has landed, and if it fails:
      // a reply that is not in storage is not lost when the view comes back to the chat. A
      // record finished while its deletion is under way is kept by persist for a failed delete;
      // a completed delete drops it instead of writing it back.
      void this.persist(chat);
      if (run.flushHandle !== 0) {
        cancelAnimationFrame(run.flushHandle);
        run.flushHandle = 0;
      }
      if (this.runs.get(chat.id) === run) this.runs.delete(chat.id);
      this.syncBusy();
      // The list's generating mark goes with the generation, whether or not the save lands.
      this.hooks.onChatsChanged();
      this.hooks.onAnnounce(
        state === "complete" ? "Reply finished" : state === "stopped" ? "Stopped" : "Reply failed"
      );
    };

    chatStream(
      body,
      {
        onRole: () => {
          run.admitted = true;
          const dom = run.dom;
          if (dom !== null) dom.waiting.textContent =
            "Admitted. Prefilling.";
        },
        onReplyId: (id, created) => {
          const msg = run.message;
          if (msg === null) return;
          msg.replyId = id;
          if (created !== null) msg.replyCreated = created;
        },
        onDelta: (delta) => {
          const msg = run.message;
          if (msg === null) return;
          if (delta.reasoning !== undefined) {
            msg.reasoning = (msg.reasoning ?? "") + delta.reasoning;
            run.pendingReasoning += delta.reasoning;
            if (msg.traceSegs !== undefined) appendSeg(msg.traceSegs, "reasoning", delta.reasoning);
          }
          if (delta.content !== undefined) {
            msg.content += delta.content;
            run.pendingContent += delta.content;
            if (msg.traceSegs !== undefined) appendSeg(msg.traceSegs, "content", delta.content);
          }
          if (delta.toolCall !== undefined) {
            // Tool-call pieces are part of the raw text the packet's
            // offsets run over, so they need a segment of their own —
            // otherwise every later offset would shift. The wire carries
            // re-serialized name + arguments, not the raw markup, so these
            // byte lengths are approximate; the trace view marks its region
            // labels accordingly (think tags shift them the same way).
            if (msg.traceSegs !== undefined) {
              appendSeg(
                msg.traceSegs,
                "tool",
                (delta.toolCall.function?.name ?? "") + (delta.toolCall.function?.arguments ?? "")
              );
            }
            this.mergeToolCall(run, delta.toolCall);
          }
          this.scheduleFlush(run);
        },
        onFinish: (reason, usage) => {
          const msg = run.message;
          if (msg === null) return;
          if (usage !== undefined) msg.usage = usage;
          msg.finishReason = reason;
        },
      },
      run.controller.signal
    )
      .then((end) => {
        this.flushNow(run);
        // A stream that ends without [DONE] was cancelled by disconnect.
        finish(end === "done" ? "complete" : "stopped");
      })
      .catch((err: unknown) => {
        this.flushNow(run);
        if (err instanceof Error && err.name === "AbortError") {
          finish("stopped");
          return;
        }
        if (err instanceof ApiError) {
          if (err.code === "unauthorized") this.hooks.onUnauthorized(run.credentialEpoch);
          finish("error", describeError(err), run.message?.usage);
          return;
        }
        finish("error", "The stream ended unexpectedly.");
      });
  }

  private mergeToolCall(run: Run, frag: ToolCallDelta): void {
    const name = frag.function?.name;
    const args = frag.function?.arguments ?? "";
    const existing = run.toolCalls.get(frag.index);
    if (existing === undefined) {
      run.toolCalls.set(frag.index, { name: name ?? "", args });
    } else {
      if (name !== undefined) existing.name = name;
      existing.args += args;
    }
    const msg = run.message;
    if (msg !== null) {
      msg.toolCalls = [...run.toolCalls.values()].map((c) => ({
        name: c.name,
        arguments: c.args,
      }));
    }
    this.renderToolsNow(run);
  }

  private createStreamDom(): StreamDom {
    const root = document.createElement("div");
    root.className = "msg msg-assistant";
    const waiting = document.createElement("div");
    waiting.className = "waiting";
    waiting.textContent = "Waiting for admission\u2026";
    const textEl = document.createElement("div");
    textEl.className = "msg-text markdown caret";
    const actions = document.createElement("div");
    actions.className = "msg-actions";
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    root.append(waiting, textEl, actions, meta);
    this.column.append(root);
    this.scrollToEnd();
    return { root, waiting, thinking: null, thinkingText: null, textHost: textEl, renderedText: "", tools: null, meta, actions };
  }

  private scheduleFlush(run: Run): void {
    if (run.dom === null) {
      // Nothing on screen to draw into: the reply itself holds the text.
      run.pendingContent = "";
      run.pendingReasoning = "";
      return;
    }
    if (run.flushHandle !== 0) return;
    run.flushHandle = requestAnimationFrame(() => {
      run.flushHandle = 0;
      this.flushNow(run);
    });
  }

  private flushNow(run: Run): void {
    if (run.flushHandle !== 0) {
      cancelAnimationFrame(run.flushHandle);
      run.flushHandle = 0;
    }
    const dom = run.dom;
    const msg = run.message;
    if (dom === null || msg === null) {
      run.pendingContent = "";
      run.pendingReasoning = "";
      return;
    }
    if (run.pendingReasoning !== "") {
      if (dom.thinking === null) {
        const details = this.buildThinking("", false);
        dom.waiting.remove();
        dom.root.prepend(details);
        const body = details.querySelector<HTMLElement>(".thinking-text");
        dom.thinking = details;
        dom.thinkingText = body !== null ? document.createTextNode("") : null;
        body?.prepend(dom.thinkingText ?? "");
      }
      dom.thinkingText?.insertData(dom.thinkingText.length, run.pendingReasoning);
      run.pendingReasoning = "";
    }
    if (run.pendingContent !== "") {
      dom.waiting.remove();
      run.pendingContent = "";
      // Re-render the markdown built so far. This runs at most once per
      // animation frame, so code fences and emphasis settle as they stream.
      renderMarkdownIncremental(dom.textHost, dom.renderedText, msg.content, {
        onCopyCode: (code, btn) => void this.copyCode(code, btn),
      });
      dom.renderedText = msg.content;
      dom.textHost.scrollIntoView({ block: "end" });
    }
  }

  private renderToolsNow(run: Run): void {
    const dom = run.dom;
    if (dom === null) return;
    if (dom.tools === null) {
      dom.tools = document.createElement("div");
      dom.tools.className = "msg-tools";
      dom.root.insertBefore(dom.tools, dom.actions);
    }
    dom.tools.textContent = "";
    for (const call of run.toolCalls.values()) {
      dom.tools.append(this.buildToolBlock(call.name, call.args));
    }
  }
}

function reasonOf(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function titleOf(chat: ChatRecord): string {
  const first = chat.messages.find((m) => m.role === "user");
  if (first === undefined) return chat.title;
  const clean = first.content.trim().replace(/\s+/g, " ");
  return clean.length <= 42 ? clean : clean.slice(0, 41) + "\u2026";
}
