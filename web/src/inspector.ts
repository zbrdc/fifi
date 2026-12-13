/**
 * The shell's inspector: one panel for the whole application, beside
 * every view. Two tabs: the selected request's lifecycle, and the
 * sampling & prompt settings the chat composer sends.
 *
 * The panel owns the open state, the keyboard and the focus; no view owns
 * any of it. What it shows comes from the shell's one selection store and
 * one request board, so a request chosen in Chat, in Monitor or here is
 * the same request everywhere.
 */

import { copyText, flashCopied } from "./copy.js";
import type { RecentRequest } from "./api.js";
import type { MonitorInspectTarget } from "./monitor.js";
import { SamplingForm, type InspectorEngineContext, type InspectorField } from "./drawer.js";
import { formatBytes } from "./format.js";
import { Picker } from "./picker.js";
import {
  BOARD_CAPACITY,
  BOARD_TTL_MS,
  type BoardEntry,
  type BoardSnapshot,
  type RequestBoard,
} from "./requests/board.js";
import {
  compareRequests,
  finishedView,
  formatMs,
  formatRate,
  lastSeenView,
  lifecycleOf,
  requestLabel,
  type LifecycleView,
} from "./requests/lifecycle.js";
import type { Selection, SelectionStore } from "./selection.js";
import { loadSettings, saveSettings } from "./store.js";

export type InspectorTab = "request" | "sampling";

export interface InspectorEngine {
  id: string;
  model: string;
  state: string;
}

export interface InspectorOptions {
  /** The application root; it carries the open state. */
  root: HTMLElement;
  /** Where the panel is mounted. */
  host: HTMLElement;
  selection: SelectionStore;
  board: RequestBoard;
  now?: () => number;
  onToggle?: (open: boolean) => void;
  onTabChange?: (tab: InspectorTab) => void;
  /** Where the focus goes when the control that opened the panel is gone. */
  fallbackFocus?: () => HTMLElement | null;
}

const NARROW = "(max-width: 1179px)";
function div(cls: string, text?: string): HTMLElement {
  const node = document.createElement("div");
  node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function fact(dl: HTMLElement, name: string, value: string, title?: string): void {
  const dt = document.createElement("dt");
  dt.textContent = name;
  const dd = document.createElement("dd");
  dd.textContent = value;
  if (title !== undefined) dd.title = title;
  dl.append(dt, dd);
}

function clock(ms: number): string {
  return new Date(ms).toLocaleTimeString();
}

function stateBadge(view: LifecycleView): HTMLElement {
  const badge = div("");
  if (view.state === "active") {
    badge.className = "state-chip s-" + (view.phase ?? "queued");
    badge.textContent = view.phase ?? "in flight";
  } else if (view.state === "finished") {
    badge.className = "outcome-badge o-" + (view.outcome ?? "ok");
    badge.textContent =
      view.outcome === "ok"
        ? view.finishReason === "length"
          ? "Max tokens"
          : "Done"
        : view.outcome === "error"
          ? "Error" + (view.errorCode !== null ? " · " + view.errorCode : "")
          : "Stopped";
  } else {
    badge.className = "state-chip";
    // A request this page saw in flight and does not follow is named by what it last saw, not
    // by what became of it: the page knows no more than that.
    badge.textContent = view.phase === null ? "not visible" : `last seen: ${view.phase}`;
  }
  return badge;
}

export class Inspector {
  private readonly root: HTMLElement;
  private readonly backdrop: HTMLElement;
  private readonly panel: HTMLElement;
  private readonly tabButtons = new Map<InspectorTab, HTMLButtonElement>();
  private readonly panes = new Map<InspectorTab, HTMLElement>();
  private readonly form: SamplingForm;
  private readonly selection: SelectionStore;
  private readonly board: RequestBoard;
  private readonly now: () => number;
  private readonly onToggle?: (open: boolean) => void;
  private readonly onTabChange?: (tab: InspectorTab) => void;
  private readonly fallbackFocus?: () => HTMLElement | null;
  private tab: InspectorTab = "sampling";
  private lastFocus: { el: HTMLElement; request: string | null } | null = null;
  private note: string | null = null;
  private engine: InspectorEngine | null = null;
  private readonly engineLine: HTMLElement;
  private readonly requestPicker: Picker;
  private readonly body: HTMLElement;
  private readonly comparePicker: Picker;
  private readonly compareHost: HTMLElement;
  private readonly statusLine: HTMLElement;
  // The row a reader clicked in Monitor that the board does not hold as the same recorded row.
  // It is shown as the row Monitor received it, with nothing selected: an id and a start time
  // do not say that two rows are the same request.
  private record: MonitorInspectTarget | null = null;
  private renderedRecord: string | null = null;
  private generation = 0;
  // What the request view and the comparison were last drawn from.
  private renderedKey: string | null = null;
  private renderedRecent: RecentRequest | null = null;
  private renderedCompare: Array<RecentRequest | null> = [null, null];
  /** What the two compared requests were when the table was drawn: "finished", "active",
   *  "lost" or "missing". A request that was in flight or lost has no finished row, and a
   *  request that has left the board has none either: without this the two look alike. */
  private renderedCompareState: [string, string] = ["", ""];

  constructor(options: InspectorOptions) {
    this.root = options.root;
    this.selection = options.selection;
    this.board = options.board;
    this.now = options.now ?? Date.now;
    this.onToggle = options.onToggle;
    this.onTabChange = options.onTabChange;
    this.fallbackFocus = options.fallbackFocus;

    this.backdrop = div("inspector-backdrop");
    this.panel = document.createElement("aside");
    this.panel.className = "inspector";
    this.panel.setAttribute("aria-label", "Inspector");

    const head = document.createElement("header");
    head.className = "inspector-head";
    const h2 = document.createElement("h2");
    h2.textContent = "Inspector";
    const close = document.createElement("button");
    close.type = "button";
    close.className = "btn-icon";
    close.setAttribute("aria-label", "Close inspector");
    close.textContent = "\u2715";
    close.addEventListener("click", () => this.close());
    head.append(h2, close);

    const tabs = div("inspector-tabs");
    tabs.setAttribute("role", "tablist");
    tabs.setAttribute("aria-label", "Inspector sections");
    for (const [id, label] of [
      ["request", "Request"],
      ["sampling", "Sampling & prompt"],
    ] as Array<[InspectorTab, string]>) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "inspector-tab";
      button.id = "inspector-tab-" + id;
      button.dataset.inspectorTab = id;
      button.setAttribute("role", "tab");
      button.setAttribute("aria-controls", "inspector-pane-" + id);
      button.textContent = label;
      button.addEventListener("click", () => this.setTab(id));
      this.tabButtons.set(id, button);
      tabs.append(button);
    }
    // A tab list is driven with the arrow keys; the other tab is not in the tab order.
    tabs.addEventListener("keydown", (e) => {
      const order: InspectorTab[] = ["request", "sampling"];
      const at = order.indexOf(this.tab);
      const next =
        e.key === "ArrowRight" || e.key === "ArrowDown"
          ? (at + 1) % order.length
          : e.key === "ArrowLeft" || e.key === "ArrowUp"
            ? (at - 1 + order.length) % order.length
            : e.key === "Home"
              ? 0
              : e.key === "End"
                ? order.length - 1
                : -1;
      if (next < 0) return;
      e.preventDefault();
      const tab = order[next]!;
      this.setTab(tab);
      this.tabButtons.get(tab)?.focus();
    });

    // The request tab.
    const requestPane = div("inspector-pane");
    requestPane.id = "inspector-pane-request";
    requestPane.setAttribute("role", "tabpanel");
    requestPane.setAttribute("aria-labelledby", "inspector-tab-request");
    this.engineLine = div("inspector-line");
    const pickLabel = document.createElement("label");
    pickLabel.className = "field-label";
    pickLabel.htmlFor = "inspector-request";
    pickLabel.textContent = "Request";
    this.requestPicker = new Picker({
      id: "inspector-request",
      label: pickLabel,
      onChoose: (value) => this.selection.selectRequest(value),
    });
    this.body = div("inspector-body");
    const compareLabel = document.createElement("label");
    compareLabel.className = "field-label";
    compareLabel.htmlFor = "inspector-compare";
    compareLabel.textContent = "Compare with";
    this.comparePicker = new Picker({
      id: "inspector-compare",
      label: compareLabel,
      onChoose: (value) => this.selection.selectCompare(value),
    });
    this.compareHost = div("inspector-compare");
    this.statusLine = div("inspector-status");
    const retention = div(
      "inspector-note",
      `The board keeps at most ${BOARD_CAPACITY} requests for ${Math.round(BOARD_TTL_MS / 60_000)} minutes.`
    );
    requestPane.append(
      this.engineLine,
      pickLabel,
      this.requestPicker.root,
      this.body,
      compareLabel,
      this.comparePicker.root,
      this.compareHost,
      this.statusLine,
      retention
    );

    // The sampling tab.
    const samplingPane = div("inspector-pane");
    samplingPane.id = "inspector-pane-sampling";
    samplingPane.setAttribute("role", "tabpanel");
    samplingPane.setAttribute("aria-labelledby", "inspector-tab-sampling");
    this.form = new SamplingForm(samplingPane);

    this.panes.set("request", requestPane);
    this.panes.set("sampling", samplingPane);
    this.panel.append(head, tabs, requestPane, samplingPane);
    options.host.append(this.backdrop, this.panel);
    this.backdrop.addEventListener("click", () => this.close());
    // The backdrop belongs to the narrow sheet only; crossing the breakpoint puts it right.
    window.matchMedia(NARROW).addEventListener("change", () => this.syncBackdrop());
    this.setTab(this.tab, false);
    this.selection.subscribe(() => {
      this.note = null;
      this.record = null;
      this.refresh();
    });
    this.board.subscribe((snapshot) => {
      // The server's ids started again: a row Monitor showed before that is from another run.
      if (snapshot.generation !== this.generation) {
        this.generation = snapshot.generation;
        this.record = null;
      }
      this.refresh();
    });
    this.refresh();
  }

  get isOpen(): boolean {
    return this.panel.classList.contains("open");
  }

  /** The tab that is showing. */
  get activeTab(): InspectorTab {
    return this.tab;
  }

  toggle(): void {
    if (this.isOpen) this.close();
    else this.open();
  }

  /** Restore docked state on desktop without stealing composer focus. */
  restoreDocked(open: boolean): void {
    if (!open || window.matchMedia(NARROW).matches) return;
    this.form.sync();
    this.root.classList.add("inspector-open");
    this.panel.classList.add("open");
    this.syncBackdrop();
    this.onToggle?.(true);
  }

  open(opts: { tab?: InspectorTab; focusField?: InspectorField; requestKey?: string | null; note?: string } = {}): void {
    if (opts.requestKey !== undefined) this.selection.selectRequest(opts.requestKey);
    this.note = opts.note ?? null;
    this.record = null;
    if (opts.tab !== undefined) this.setTab(opts.tab, false);
    if (!this.isOpen) {
      const active = document.activeElement;
      this.lastFocus = active instanceof HTMLElement ? { el: active, request: active.dataset.request ?? null } : null;
    }
    this.form.sync();
    this.root.classList.add("inspector-open");
    this.panel.classList.add("open");
    this.syncBackdrop();
    this.persistOpen(true);
    this.onToggle?.(true);
    this.refresh();
    if (this.tab === "sampling") this.form.focus(opts.focusField);
    else this.requestPicker.focus();
  }

  close(): void {
    if (!this.isOpen) return;
    this.root.classList.remove("inspector-open");
    this.backdrop.classList.remove("open");
    this.panel.classList.remove("open");
    this.persistOpen(false);
    this.onToggle?.(false);
    this.restoreFocus();
  }

  /** A sentence for the request tab when no request is selected, for example why a chosen one is not shown. */
  setNote(note: string | null): void {
    this.note = note;
    this.refresh();
  }

  /** Shows a row the reader clicked in Monitor that the board does not hold as the same
   *  recorded row. Nothing is selected: the row is shown as Monitor received it. */
  showRecord(target: MonitorInspectTarget): void {
    this.record = target;
    this.note = null;
    this.refresh();
  }

  /** The finished row currently shown as a Monitor record, for the shell to match against the
   *  board when a sweep brings the same row. */
  shownFinishedRow(): RecentRequest | null {
    return this.record !== null && this.record.kind === "finished" ? this.record.row : null;
  }

  private syncBackdrop(): void {
    this.backdrop.classList.toggle("open", this.isOpen && window.matchMedia(NARROW).matches);
  }

  /** The focus goes back to what opened the panel. Monitor replaces its rows as it refreshes,
   *  so the control that was there may be gone: the row is looked up again by its request, and
   *  failing that the focus goes to the control that toggles the panel. */
  private restoreFocus(): void {
    const saved = this.lastFocus;
    this.lastFocus = null;
    if (saved === null) return;
    const usable = (el: HTMLElement | null): el is HTMLElement =>
      el !== null && el.isConnected && el.getClientRects().length > 0;
    let target: HTMLElement | null = saved.el;
    if (!usable(target) && saved.request !== null) {
      target = document.querySelector<HTMLElement>(`.req-inspect[data-request="${CSS.escape(saved.request)}"]`);
    }
    if (!usable(target)) target = this.fallbackFocus?.() ?? null;
    if (usable(target)) target.focus();
  }

  handleKeydown(e: KeyboardEvent): void {
    if (!this.isOpen) return;
    // Escape means several things in this shell (the status bar's panel, the chat list's
    // editor, the composer); the inspector answers only for the focus that is inside it.
    if (!(e.target instanceof Node) || !this.panel.contains(e.target)) return;
    if (e.key === "Escape") {
      e.preventDefault();
      this.close();
      return;
    }
    // Focus trap applies only when acting as a narrow overlay sheet.
    if (e.key !== "Tab" || !window.matchMedia(NARROW).matches) return;
    type Focusable = HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement | HTMLButtonElement;
    const focusables = Array.from(
      this.panel.querySelectorAll<Focusable>("input, select, textarea, button")
    ).filter((el) => !el.disabled && !el.hidden && el.getClientRects().length > 0);
    if (focusables.length === 0) return;
    const first = focusables[0]!;
    const last = focusables[focusables.length - 1]!;
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }

  /** The engine's sampling defaults and capabilities, and the engine the shell is looking at. */
  setEngineContext(ctx: InspectorEngineContext & { engine?: InspectorEngine | null }): void {
    this.form.setEngineContext(ctx);
    this.engine = ctx.engine ?? null;
    this.refresh();
  }

  setTab(tab: InspectorTab, notify = true): void {
    this.tab = tab;
    for (const [id, button] of this.tabButtons) {
      button.setAttribute("aria-selected", String(id === tab));
      button.tabIndex = id === tab ? 0 : -1;
    }
    for (const [id, pane] of this.panes) pane.hidden = id !== tab;
    if (notify) this.onTabChange?.(tab);
  }

  /** Repaints the request tab from the board and the selection. */
  refresh(): void {
    // No poll may be running to age the board out (the tab was closed, or a failure was
    // terminal); the limit is the same whenever the board is read.
    this.board.expire(this.now());
    const snapshot = this.board.snapshot();
    const selection = this.selection.snapshot();
    const now = this.now();
    // An engine chosen where the shell's last snapshot of the server has not seen it is named
    // as chosen, not as "none": the snapshot is what is behind, not the selection.
    const engineId = selection.engineId;
    this.engineLine.textContent =
      this.engine !== null
        ? `Engine: ${this.engine.id} · ${this.engine.model} · ${this.engine.state}`
        : engineId === null
          ? "Engine: none selected"
          : `Engine: ${engineId} · not in the server's last snapshot`;
    // The body is rebuilt first: it stands above the comparison list, and a list that is open is
    // fitted to where its button stands once the body has its new height, not to where it stood
    // before.
    this.renderBody(selection, now);
    this.syncPickers(snapshot, selection, now);
    this.renderCompare(selection, now);
    this.renderStatus(snapshot);
  }

  private labelOf(entry: BoardEntry, now: number): string {
    const view = lifecycleOf(entry, now);
    const at = view.startedAtMs === null ? "" : clock(view.startedAtMs) + " · ";
    return at + requestLabel(view);
  }

  /** The row of a list for one entry. Why a row stands apart from a finished row is a line of
   *  its own, so that a long label cannot push it out of what the row shows. */
  private optionOf(entry: BoardEntry, now: number): { value: string; text: string; note?: string } {
    const text = this.labelOf(entry, now);
    if (entry.mayBeKey === null) return { value: entry.key, text };
    return { value: entry.key, text, note: `— may be the request finished under ${entry.mayBeKey}` };
  }

  private syncPickers(snapshot: BoardSnapshot, selection: Selection, now: number): void {
    // The lists are drawn by this page (see picker.ts), so they are kept in step with the
    // board on every refresh, open or closed: a row the server adds is there, a row that has
    // left is gone, and the list a reader has open is not closed or rebuilt under their hand.
    const requests = snapshot.entries.map((entry) => this.optionOf(entry, now));
    const requestInBoard = selection.requestKey !== null && requests.some((option) => option.value === selection.requestKey);
    // A request selected elsewhere that the board does not have still needs a row of its own,
    // so that the list does not silently show "none" for a request that is selected.
    if (selection.requestKey !== null && !requestInBoard) {
      requests.push({ value: selection.requestKey, text: "Selected request (not in the board)" });
    }
    this.requestPicker.setOptions(
      [{ value: "", text: snapshot.entries.length === 0 ? "No requests yet" : "Choose a request…" }, ...requests],
      selection.requestKey,
      false
    );

    const others = snapshot.entries
      .filter((entry) => entry.state === "finished" && entry.key !== selection.requestKey)
      .map((entry) => this.optionOf(entry, now));
    const nothingToCompare = others.length === 0 && selection.compareKey === null;
    const compareInBoard = selection.compareKey !== null && others.some((option) => option.value === selection.compareKey);
    if (selection.compareKey !== null && !compareInBoard) {
      others.push({ value: selection.compareKey, text: "Compared request (not in the board)" });
    }
    this.comparePicker.setOptions([{ value: "", text: "None" }, ...others], selection.compareKey, nothingToCompare);
  }

  private renderBody(selection: Selection, now: number): void {
    const key = selection.requestKey;
    const entry = key === null ? null : this.board.get(key);
    // A finished row does not change once the server has written it: a sweep that brings the
    // same row again must not rebuild the view under a reader who is using it.
    if (
      key !== null &&
      entry !== null &&
      entry.state === "finished" &&
      this.renderedKey === key &&
      this.renderedRecent === entry.recent &&
      this.body.childElementCount > 0
    ) {
      return;
    }
    const record = key === null ? this.record : null;
    const recordKey = record === null ? null : JSON.stringify(record);
    if (recordKey !== null && recordKey === this.renderedRecord && this.body.childElementCount > 0) return;
    this.renderedRecord = recordKey;
    this.renderedKey = key;
    this.renderedRecent = entry?.recent ?? null;
    this.body.replaceChildren();
    if (record !== null) {
      // The row as Monitor received it, with nothing selected and nothing inferred.
      const finished = record.kind === "finished";
      const view = finished ? finishedView(record.row) : lastSeenView(record.row);
      const at = new Date(record.seenAtMs).toLocaleTimeString();
      this.body.append(
        this.summary(finished ? record.row : null, view),
        this.lifecycle(view),
        div(
          "panel-hint",
          finished
            ? `This is the row Monitor showed at ${at}, as Monitor received it. The request board does not hold the same row, so nothing is selected; if the board's next answer carries the same row, it is selected.`
            : `This is the row Monitor showed at ${at}, when the request was in flight. This page does not match a row Monitor shows in flight against the request board and does not follow it: an id and a start time do not say that two rows are the same request, and the row the board holds under that id may be a later look at the same request or another one. Nothing is selected, and what became of it is not known here.`
        )
      );
      return;
    }
    if (key === null) {
      this.body.append(
        div(
          "panel-hint",
          "Choose a request to see its lifecycle. A row in Monitor and the list above select the same request."
        )
      );
      if (this.note !== null) this.body.append(div("panel-hint", this.note));
      return;
    }
    if (entry === null) {
      this.body.append(
        div(
          "panel-hint",
          "This request is not in the board: the server has not shown it since the inspector was opened, or it is no longer retained."
        )
      );
      return;
    }
    const view = lifecycleOf(entry, now);
    this.body.append(this.summary(entry.recent, view), this.lifecycle(view));
    if (entry.mayBeKey !== null) {
      this.body.append(
        div(
          "panel-hint",
          `The server still lists this row as in flight, and the board keeps a finished row under the same id with the same start time and the same recorded fields. The two may be one request whose in-flight row has not been taken out yet, or two requests of different runs. Nothing in the rows tells them apart, so the board keeps them apart and has not emptied itself.`
        )
      );
    }
  }

  private summary(row: RecentRequest | null, view: LifecycleView): HTMLElement {
    const card = div("inspector-card");
    const head = div("inspector-card-head");
    const h3 = document.createElement("h3");
    h3.textContent = view.model ?? "Request";
    head.append(h3, stateBadge(view));
    const dl = document.createElement("dl");
    dl.className = "fact-grid";
    fact(dl, "Engine", view.engine ?? "—");
    fact(dl, "Session", view.session ?? "—");
    fact(dl, "Started", view.startedAtMs === null ? "—" : new Date(view.startedAtMs).toLocaleString());
    if (view.state === "finished") {
      fact(
        dl,
        "Result",
        [view.outcome, view.errorCode, view.finishReason, view.status === null ? null : "HTTP " + view.status]
          .filter((part): part is string => part !== null)
          .join(" · ")
      );
      fact(dl, "Stream", view.stream === null ? "—" : view.stream ? "yes" : "no");
      fact(
        dl,
        "Prompt tokens",
        view.promptTokens === null ? "—" : `${view.promptTokens} (${view.reusedTokens ?? 0} reused)`
      );
      fact(dl, "Output tokens", view.completionTokens === null ? "—" : String(view.completionTokens));
    } else if (view.state === "active") {
      fact(dl, "Phase", view.phase ?? "—");
      // A hole in the elapsed time says why it is a hole where the reader can see it: a
      // tooltip alone is not enough for the one fact that otherwise reads as a duration.
      fact(dl, "Elapsed", formatMs(view.elapsedMs), view.elapsedNote === null ? "From the server's start time and this device's clock, at the last check." : undefined);
      if (view.elapsedNote !== null) {
        const value = dl.lastElementChild;
        if (value instanceof HTMLElement) {
          const why = document.createElement("small");
          why.className = "fact-note";
          why.textContent = view.elapsedNote;
          value.append(why);
        }
      }
      fact(dl, "Prompt tokens", view.promptTokens === null ? "—" : String(view.promptTokens));
      fact(dl, "Output tokens so far", view.completionTokens === null ? "—" : String(view.completionTokens));
    } else if (view.state === "lost" && view.phase !== null) {
      // What the row Monitor showed said, and nothing about what followed.
      fact(dl, "Last seen in", view.phase);
      fact(dl, "Prompt tokens", view.promptTokens === null ? "—" : String(view.promptTokens));
      fact(dl, "Output tokens so far", view.completionTokens === null ? "—" : String(view.completionTokens));
    }
    if (row !== null && row.prefill_bank_passes != null) {
      const up = row.prefill_bank_upload_bytes;
      fact(
        dl,
        "Prefill expert bank",
        `${row.prefill_bank_passes} admit passes` +
          (row.prefill_bank_misses != null ? ` · ${row.prefill_bank_misses} experts moved` : "") +
          (up != null ? ` · ${formatBytes(up)} queued for copy` : "")
      );
    }
    card.append(head, dl);
    if (row !== null) {
      const copy = document.createElement("button");
      copy.type = "button";
      copy.className = "btn";
      copy.textContent = "Copy JSON";
      copy.addEventListener("click", () => {
        void copyText(JSON.stringify(row, null, 2), this.panel).then((ok) => flashCopied(copy, ok));
      });
      card.append(copy);
    }
    return card;
  }

  private lifecycle(view: LifecycleView): HTMLElement {
    const card = div("inspector-card");
    const h3 = document.createElement("h3");
    h3.textContent = "Lifecycle";
    card.append(h3);

    const measured = view.phases.filter((phase) => phase.ms !== null);
    const measuredMs = measured.reduce((sum, phase) => sum + (phase.ms ?? 0), 0);
    // "To the first batch" is said only when both halves of it were measured.
    const beforeBatch = view.phases.filter((phase) => phase.id === "queue" || phase.id === "prefill");
    const toFirstBatch = beforeBatch.every((phase) => phase.ms !== null);
    const missingBefore = beforeBatch.filter((phase) => phase.ms === null).map((phase) => phase.label);
    if (view.state === "finished" && measuredMs > 0) {
      const bar = div("lifecycle-bar");
      bar.setAttribute("role", "img");
      bar.setAttribute(
        "aria-label",
        measured.map((phase) => `${phase.label} ${formatMs(phase.ms)}`).join(", ") +
          (toFirstBatch
            ? "; no duration is reported after the first batch"
            : `; ${missingBefore.join(" and ")} not reported, so the time to the first batch is not known`)
      );
      for (const phase of measured) {
        const seg = div("lifecycle-seg lifecycle-seg-" + phase.id);
        seg.style.flexGrow = String(phase.ms);
        seg.title = `${phase.label}: ${formatMs(phase.ms)} (${phase.note})`;
        bar.append(seg);
      }
      card.append(
        bar,
        div(
          "inspector-note",
          toFirstBatch
            ? `Measured to the first batch: ${formatMs(measuredMs)} (queue wait and prefill). The bar is drawn only from durations the server reports; nothing after the first batch has a reported duration.`
            : `Reported: ${measured.map((phase) => `${phase.label} ${formatMs(phase.ms)}`).join(", ")}. ${missingBefore.join(" and ")} ${missingBefore.length === 1 ? "was" : "were"} not reported, so the time to the first batch is not known. Nothing after the first batch has a reported duration.`
        )
      );
    } else if (view.state === "active") {
      const bar = div("lifecycle-bar");
      bar.setAttribute("role", "img");
      bar.setAttribute(
        "aria-label",
        `In flight in ${view.phase ?? "an unknown phase"} for ${formatMs(view.elapsedMs)} at the last check; no phase duration is reported`
      );
      const seg = div("lifecycle-seg lifecycle-seg-" + (view.phase ?? "queued"));
      seg.style.flexGrow = "1";
      bar.append(seg);
      card.append(
        bar,
        div(
          "inspector-note",
          `In flight in ${view.phase ?? "an unknown phase"} for ${formatMs(view.elapsedMs)} at the last check (the server's start time and this device's clock). The server publishes the current phase, not when each phase began.`
        )
      );
    }

    const list = document.createElement("ul");
    list.className = "lifecycle-phases";
    for (const phase of view.phases) {
      const item = document.createElement("li");
      const tag = div(
        "basis-tag " + (phase.measured ? "basis-measured" : "basis-missing"),
        phase.measured ? "measured" : "not reported"
      );
      item.append(
        div("lifecycle-phase-name", phase.label),
        div("lifecycle-phase-value", formatMs(phase.ms)),
        tag,
        div("lifecycle-phase-note", phase.note)
      );
      list.append(item);
    }
    card.append(list);

    const dl = document.createElement("dl");
    dl.className = "fact-grid";
    fact(
      dl,
      "First token",
      formatMs(view.ttftMs),
      "Admission to first batch, as the server reports it. It spans the queue wait and the prefill, so it is a figure and not a third segment."
    );
    fact(
      dl,
      "Decode rate",
      formatRate(view.decodeRate),
      "Tokens after the first batch over the time from the first batch to the last, as the server reports it."
    );
    fact(dl, "Prompt processing", "—", "The server does not report it separately.");
    card.append(dl);
    return card;
  }

  private renderCompare(selection: Selection, now: number): void {
    if (selection.requestKey === null || selection.compareKey === null) {
      // No comparison is chosen. That is not a comparison whose request has gone missing:
      // there is nothing to draw and nothing to remember. Whatever the pane still holds is
      // cleared, a warning about a comparison that has gone missing included.
      this.renderedCompare = [null, null];
      this.renderedCompareState = ["", ""];
      this.compareHost.replaceChildren();
      return;
    }
    const a = this.board.get(selection.requestKey);
    const b = this.board.get(selection.compareKey);
    // Drawn again only when one of the two rows is a different row, or is still in flight.
    const drawn: Array<RecentRequest | null> = [a?.recent ?? null, b?.recent ?? null];
    const stable = (entry: BoardEntry | null): boolean => entry === null || entry.state === "finished";
    const state = (entry: BoardEntry | null): string => (entry === null ? "missing" : entry.state);
    const drawnState: [string, string] = [state(a), state(b)];
    if (
      stable(a) &&
      stable(b) &&
      this.renderedCompare[0] === drawn[0] &&
      this.renderedCompare[1] === drawn[1] &&
      this.renderedCompareState[0] === drawnState[0] &&
      this.renderedCompareState[1] === drawnState[1]
    ) {
      return;
    }
    this.renderedCompare = drawn;
    this.renderedCompareState = drawnState;
    this.compareHost.replaceChildren();
    if (a === null || b === null) {
      this.compareHost.append(div("panel-hint", "One of the two requests is no longer in the board."));
      return;
    }
    const rows = compareRequests(lifecycleOf(a, now), lifecycleOf(b, now));
    const table = document.createElement("table");
    table.className = "compare-table";
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const label of ["", "This request", "Compared", "Difference"]) {
      const th = document.createElement("th");
      th.textContent = label;
      headRow.append(th);
    }
    thead.append(headRow);
    const tbody = document.createElement("tbody");
    for (const row of rows) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = row.label;
      tr.append(th);
      for (const text of [row.a, row.b, row.delta ?? "—"]) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.append(td);
      }
      tbody.append(tr);
    }
    table.append(thead, tbody);
    this.compareHost.append(table);
  }

  private renderStatus(snapshot: BoardSnapshot): void {
    const retained = snapshot.entries.length;
    const inFlight = snapshot.activeKeys.length;
    if (snapshot.error !== null) {
      this.statusLine.dataset.state = "error";
      this.statusLine.textContent = `Board: ${snapshot.error}. No live row is shown; the ${retained} retained request${retained === 1 ? " is" : "s are"} history.`;
      return;
    }
    this.statusLine.dataset.state = "ok";
    const checked = snapshot.checkedAt === 0 ? "not checked yet" : "checked " + clock(snapshot.checkedAt);
    this.statusLine.textContent = `Board: ${retained} request${retained === 1 ? "" : "s"} retained · ${inFlight} in flight · ${checked}.`;
  }

  private persistOpen(open: boolean): void {
    const settings = loadSettings();
    if (settings.inspectorOpen !== open) {
      saveSettings({ ...settings, inspectorOpen: open });
    }
  }
}
