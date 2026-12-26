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
import { buildChatBody, buildMessages, noModelNotice, type MessageHit } from "./history";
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
import { ChatState } from "./chatstate";
import { renderMarkdown, renderMarkdownIncremental } from "./markdown";
import { copyText, downloadText, flashCopied } from "./copy";
import { composeOutgoing, isLargePaste, isLongMessage, looksTextual, pasteSummary } from "./paste";

export interface ChatHooks {
  onBusyChange(busy: boolean): void;
  /** The server rejected the credential a reply started with, in the credential generation
   *  that reply captured when its stream started. */
  onUnauthorized(credentialEpoch: number): void;
  onChatsChanged(changed?: ChatRecord): void;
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

/** Unsent content lives only in this page. A file read can outlive its composer. */
class Draft {
  text = "";
  pastes: string[] = [];
  files: { name: string; text: string }[] = [];
  images: { name: string; url: string }[] = [];
  reading = 0;
  discarded = false;

  get hasAttachments(): boolean {
    return !!(this.reading || this.pastes.length || this.files.length || this.images.length);
  }

  discard(): void {
    this.discarded = true;
    for (const image of this.images) URL.revokeObjectURL(image.url);
  }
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
  private findBar: HTMLElement | null = null;
  private offline = false;
  /** One generation per chat, by chat id: a chat that is not on screen keeps
   * generating, and the chat on screen streams into its own elements. */
  private readonly runs = new Map<string, Run>();
  /** The saved state of the chats: what the page holds ahead of storage, the order of one
   *  chat's storage operations, the chats being deleted, and what a late read may show. */
  private readonly state: ChatState;
  private draft = new Draft();
  private picking: Draft | null = null;
  /** Inactive drafts with content or an open picker. Null is the unsent new chat. */
  private readonly drafts = new Map<string | null, Draft>();
  private pasteTray: HTMLElement | null = null;
  private paramBar: HTMLElement | null = null;
  private engineDefaults: EngineSamplingDefaults | null = null;
  private sampleTraceAllowed: boolean | null = null;
  private thinkingCapability: ThinkingCapability | null = null;
  readonly chatTools = new URLSearchParams(window.location.search).get("chattools") === "1";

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
    this.state = new ChatState(
      { getChat, putChat, listChats: listStoredChats, updateChat, deleteChat },
      (text) => this.hooks.onNotice(text)
    );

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
      this.draft.pastes.push(pasted);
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
    const hasText = this.input.value.trim() !== "" || this.draft.pastes.length > 0 || this.draft.files.length > 0;
    const streaming = this.currentRun() !== null;
    this.sendButton.disabled = !streaming && (!hasText || this.offline || (this.chatTools && this.draft.reading > 0));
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
      this.draft.pastes.length === 0 && this.draft.files.length === 0 && this.draft.images.length === 0;
    this.draft.pastes.forEach((text, index) => {
      tray.append(this.attachChip("Pasted text · " + pasteSummary(text), "Remove pasted text " + (index + 1), () => {
        this.draft.pastes.splice(index, 1);
        this.renderPasteTray();
        this.updateSendEnabled();
      }));
    });
    this.draft.files.forEach((file, index) => {
      tray.append(this.attachChip("File · " + file.name, "Remove file " + file.name, () => {
        this.draft.files.splice(index, 1);
        this.renderPasteTray();
        this.updateSendEnabled();
      }));
    });
    this.draft.images.forEach((image, index) => {
      tray.append(this.attachChip("Image · " + image.name + " (not sent: text-only engine)", "Remove image " + image.name, () => {
        URL.revokeObjectURL(image.url);
        this.draft.images.splice(index, 1);
        this.renderPasteTray();
        this.updateSendEnabled();
      }, image.url));
    });
  }

  private clearPastes(): void {
    this.draft.discard();
    this.draft = new Draft();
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
        d.maxTokens === null ? "Max: context" : "Max: " + d.maxTokens,
        d.maxTokens !== null,
        "Max output tokens (unset uses the remaining context) — click to edit in inspector",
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
    picker.addEventListener("cancel", () => { this.picking = null; });
    picker.addEventListener("change", () => {
      const owner = this.picking;
      this.picking = null;
      if (owner && !owner.discarded && picker.files) void this.addFiles(picker.files, owner);
      picker.value = "";
    });
    const button = document.createElement("button");
    button.type = "button";
    button.className = "attach-btn";
    button.textContent = "Attach";
    button.title = "Attach text files or images";
    button.addEventListener("click", () => {
      this.picking = this.draft;
      this.input.focus();
      picker.click();
    });
    composer.insertBefore(button, this.input);
    composer.append(picker);
    wrap.addEventListener("dragover", (e) => e.preventDefault());
    wrap.addEventListener("drop", (e) => {
      e.preventDefault();
      const transfer = (e as DragEvent).dataTransfer;
      if (transfer !== null && transfer.files.length > 0) {
        this.input.focus();
        void this.addFiles(transfer.files);
      }
    });
  }

  private async addFiles(files: FileList, draft = this.draft): Promise<void> {
    draft.reading++;
    this.updateSendEnabled();
    try {
      for (const file of Array.from(files)) {
        if (file.type.startsWith("image/")) {
          draft.images.push({ name: file.name, url: URL.createObjectURL(file) });
          continue;
        }
        const text = await file.text().catch(() => null);
        if (draft.discarded) return;
        if (text === null || !looksTextual(text)) {
          this.hooks.onNotice("Could not attach " + file.name + ": only text files and images are supported.");
          continue;
        }
        draft.files.push({ name: file.name, text });
      }
    } finally {
      draft.reading--;
      if (draft === this.draft) {
        this.renderPasteTray();
        this.updateSendEnabled();
      }
    }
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

  /** Delete a chat. It takes no new turn and is not written back while the delete is waited
   *  for; false, and the chat is whole again, when the delete failed. */
  async deleteChat(id: string): Promise<boolean> {
    if (!(await this.state.deleteChat(id))) return false;
    if (this.currentChatId() === id) this.newChat();
    this.drafts.get(id)?.discard();
    this.drafts.delete(id);
    return true;
  }

  /** Save the record this page still holds for a chat whose delete failed, so an interrupted
   *  reply is not left only in this page. */
  saveHeldRecord(id: string): void {
    const held = this.state.heldRecord(id);
    if (held !== undefined) void this.state.save(held);
  }

  /** The chats the list shows: the stored ones, with the records this page holds ahead of
   *  storage in their place. `stored` is false when the stored chats could not be read. */
  async listChats(): Promise<{ chats: ChatRecord[]; stored: boolean }> {
    return this.state.list();
  }

  async openChat(id: string, hit?: MessageHit): Promise<void> {
    // A chat that is generating keeps generating: the view moves, the generation does not.
    const opened = await this.state.open(id);
    if (opened.kind === "ignored") return;
    if (opened.kind === "unreadable") {
      this.hooks.onNotice(opened.notice);
      return;
    }
    this.showChat(opened.record);
    if (hit) this.findMessages(hit);
    if (opened.notice !== null) this.hooks.onNotice(opened.notice);
  }

  private showChat(next: ChatRecord | null): void {
    this.detach();
    if (this.chatTools) {
      this.draft.text = this.input.value;
      if (this.draft.text || this.draft.hasAttachments || this.draft === this.picking) {
        this.drafts.set(this.currentChatId(), this.draft);
      }
      const key = next?.id ?? null;
      this.draft = this.drafts.get(key) ?? new Draft();
      this.drafts.delete(key);
      this.input.value = this.draft.text;
      this.renderPasteTray();
      this.autosize();
    }
    this.chat = next;
    this.renderAll();
  }

  newChat(): void {
    this.state.leave();
    if (!this.chatTools) this.clearPastes();
    this.showChat(null);
    this.input.focus();
  }

  private fork(reply: UiMessage): void {
    const source = this.chat;
    if (!source || this.state.isDead(source.id) || reply.state !== "complete") return;
    const at = source.messages.indexOf(reply);
    if (at < 0) return;
    const branch = newChatRecord(source.model);
    branch.title = "Fork: " + source.title;
    branch.messages = structuredClone(source.messages.slice(0, at + 1));
    this.state.leave();
    this.showChat(branch);
    void this.state.save(branch);
    this.hooks.onChatsChanged(branch);
    this.hooks.onAnnounce("Opened " + branch.title);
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

  closeFind(): void {
    if (this.findBar === null) return;
    this.findBar.remove();
    this.findBar = null;
    this.column.querySelector(".msg-match")?.classList.remove("msg-match");
  }

  private findMessages(hit: MessageHit): void {
    // The list may predate a save or edit. Resolve by message id in the chat just opened.
    const matches = (this.chat?.messages ?? []).flatMap((message, index) =>
      message.content.toLowerCase().includes(hit.query) ? [{ id: message.id, index }] : []
    );
    let current = matches.findIndex((match) => match.id === hit.id);
    if (current < 0) {
      this.hooks.onNotice("That message is no longer available.");
      return;
    }
    const bar = document.createElement("div");
    bar.className = "chat-find";
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Matching messages");
    const status = document.createElement("span");
    status.setAttribute("role", "status");
    const move = (step: number) => {
      current = (current + step + matches.length) % matches.length;
      const target = this.column.children[matches[current]!.index]!;
      this.column.querySelector(".msg-match")?.classList.remove("msg-match");
      target.classList.add("msg-match");
      target.querySelector<HTMLButtonElement>('.msg-expand[aria-expanded="false"]')?.click();
      target.scrollIntoView({ block: "start" });
      status.textContent = `${current + 1} of ${matches.length} · ${hit.query}`;
    };
    const close = () => {
      this.closeFind();
      this.input.focus();
    };
    const button = (label: string, action: () => void) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "btn-subtle";
      b.textContent = label;
      b.addEventListener("click", action);
      return b;
    };
    bar.append(status);
    if (matches.length > 1) bar.append(button("Previous", () => move(-1)), button("Next", () => move(1)));
    bar.append(button("Done", close));
    bar.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        close();
      }
    });
    this.findBar = bar;
    this.scroll.before(bar);
    move(0);
    bar.querySelector("button")?.focus({ preventScroll: true });
  }

  private renderAll(): void {
    this.closeFind();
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
      root.append(this.buildRole("You"));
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
    root.append(this.buildRole("fifi"));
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

  /** The label in a message row's left column. */
  private buildRole(label: string): HTMLElement {
    const role = document.createElement("div");
    role.className = "msg-role";
    role.textContent = label;
    return role;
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
      if (this.chatTools && m.state === "complete") {
        const fork = document.createElement("button");
        fork.type = "button";
        fork.className = "msg-copy msg-fork";
        fork.textContent = "Fork from here";
        fork.title = "Open a new chat through this reply without changing the original";
        fork.addEventListener("click", () => this.fork(m));
        row.append(fork);
      }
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
    if (this.findBar === null) this.scroll.scrollTop = this.scroll.scrollHeight;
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
    if (this.chatTools && this.draft.reading > 0) return;
    const fileBlocks = this.draft.files.map((f) => "File: " + f.name + "\n```\n" + f.text + "\n```");
    const text = composeOutgoing(this.input.value, [...this.draft.pastes, ...fileBlocks]);
    if (text !== "" && this.draft.images.length > 0) {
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
    if (this.state.isDead(chat.id)) return;
    // The generation is registered before the first await, so a second send
    // in this chat cannot start another, and a switch away does not end it.
    const run = this.beginRun(chat);
    // Clear the accepted draft before a slow save can outlive the view.
    this.input.value = "";
    this.clearPastes();
    this.autosize();
    try {
      const userMsg = newUiMessage("user", text);
      chat.messages.push(userMsg);
      if (!this.chatTools || chat.messages.length === 1) chat.title = titleOf(chat);
      chat.updatedAt = Date.now();
      // The turn is on screen and the generation is in the list before the save is awaited: a
      // slow store must not leave an accepted message invisible, nor its mark out of the list.
      if (this.chat === chat) this.renderTurn(chat, userMsg);
      this.hooks.onChatsChanged();
      const saving = this.state.save(chat);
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
      if (this.state.isDead(chat.id)) {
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
    if (chat === null || this.currentRun() !== null || this.offline || this.state.isDead(chat.id)) return;
    const idx = chat.messages.indexOf(m);
    if (idx < 0) return;
    const run = this.beginRun(chat);
    chat.messages.splice(idx);
    chat.updatedAt = Date.now();
    void this.state.save(chat);
    this.hooks.onChatsChanged();
    this.renderAll();
    this.launchAssistant(run);
  }

  /** Load a user message back into the composer and drop it and
   * everything after it, so Send creates the revised turn. */
  private editUserMessage(m: UiMessage): void {
    const chat = this.chat;
    if (chat === null || this.currentRun() !== null || this.state.isDead(chat.id)) return;
    const idx = chat.messages.indexOf(m);
    if (idx < 0) return;
    if (this.chatTools && (this.input.value || this.draft.hasAttachments)) {
      this.hooks.onNotice("Send or clear this draft before editing an earlier message.");
      return;
    }
    chat.messages.splice(idx);
    chat.updatedAt = Date.now();
    void this.state.save(chat);
    if (this.chatTools) this.hooks.onChatsChanged(chat);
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
    this.closeFind();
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
    this.state.runStarted(chat);
    this.syncBusy();
    return run;
  }

  /** A generation that was ended before its stream started. */
  private endRun(run: Run): void {
    if (this.runs.get(run.chat.id) === run) this.runs.delete(run.chat.id);
    this.state.runEnded(run.chat);
    this.syncBusy();
  }

  /** The view's busy state follows the generations: every registration and
   *  every removal goes through here, so it cannot be left on or off. */
  private syncBusy(): void {
    this.updateSendEnabled();
    this.hooks.onBusyChange(this.runs.size > 0);
  }

  /** Rename the chat: the record on screen, and every record the page holds for it. */
  async renameChat(id: string, title: string): Promise<void> {
    if (this.chat?.id === id) this.chat.title = title;
    await this.state.rename(id, title);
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
      assistant.state = state;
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
      // chat that is being deleted is not written back; what it holds is kept only for a
      // delete that fails, and goes with a delete that does not.
      void this.state.save(chat);
      if (run.flushHandle !== 0) {
        cancelAnimationFrame(run.flushHandle);
        run.flushHandle = 0;
      }
      if (this.runs.get(chat.id) === run) this.runs.delete(chat.id);
      this.state.runEnded(chat);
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
    root.append(this.buildRole("fifi"));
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
      if (this.findBar === null) dom.textHost.scrollIntoView({ block: "end" });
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
