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
import { SamplingForm, type InspectorEngineContext, type InspectorField } from "./drawer.js";
import { formatBytes } from "./format.js";
import {
  BOARD_CAPACITY,
  BOARD_TTL_MS,
  type BoardEntry,
  type BoardSnapshot,
  type RequestBoard,
} from "./requests/board.js";
import {
  compareRequests,
  formatMs,
  formatRate,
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
}

const NARROW = "(max-width: 1179px)";

function div(cls: string, text?: string): HTMLElement {
  const node = document.createElement("div");
  node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function option(value: string, text: string): HTMLOptionElement {
  const node = document.createElement("option");
  node.value = value;
  node.textContent = text;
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
    badge.textContent = "not visible";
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
  private tab: InspectorTab = "sampling";
  private lastFocus: HTMLElement | null = null;
  private engine: InspectorEngine | null = null;
  private readonly engineLine: HTMLElement;
  private readonly requestSelect: HTMLSelectElement;
  private readonly body: HTMLElement;
  private readonly compareSelect: HTMLSelectElement;
  private readonly compareHost: HTMLElement;
  private readonly statusLine: HTMLElement;
  private pickerSignature = "";
  private compareSignature = "";
  // What the request view and the comparison were last drawn from.
  private renderedKey: string | null = null;
  private renderedRecent: RecentRequest | null = null;
  private renderedCompare: Array<RecentRequest | null> = [null, null];

  constructor(options: InspectorOptions) {
    this.root = options.root;
    this.selection = options.selection;
    this.board = options.board;
    this.now = options.now ?? Date.now;
    this.onToggle = options.onToggle;
    this.onTabChange = options.onTabChange;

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
    this.requestSelect = document.createElement("select");
    this.requestSelect.id = "inspector-request";
    this.requestSelect.className = "select-field";
    this.requestSelect.addEventListener("change", () => {
      this.selection.selectRequest(this.requestSelect.value === "" ? null : this.requestSelect.value);
    });
    this.body = div("inspector-body");
    const compareLabel = document.createElement("label");
    compareLabel.className = "field-label";
    compareLabel.htmlFor = "inspector-compare";
    compareLabel.textContent = "Compare with";
    this.compareSelect = document.createElement("select");
    this.compareSelect.id = "inspector-compare";
    this.compareSelect.className = "select-field";
    this.compareSelect.addEventListener("change", () => {
      this.selection.selectCompare(this.compareSelect.value === "" ? null : this.compareSelect.value);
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
      this.requestSelect,
      this.body,
      compareLabel,
      this.compareSelect,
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
    this.setTab(this.tab, false);
    this.selection.subscribe(() => this.refresh());
    this.board.subscribe(() => this.refresh());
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
    this.onToggle?.(true);
  }

  open(opts: { tab?: InspectorTab; focusField?: InspectorField; requestKey?: string | null } = {}): void {
    if (opts.requestKey !== undefined) this.selection.selectRequest(opts.requestKey);
    if (opts.tab !== undefined) this.setTab(opts.tab, false);
    if (!this.isOpen) {
      this.lastFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    }
    this.form.sync();
    this.root.classList.add("inspector-open");
    this.backdrop.classList.add("open");
    this.panel.classList.add("open");
    this.persistOpen(true);
    this.onToggle?.(true);
    this.refresh();
    if (this.tab === "sampling") this.form.focus(opts.focusField);
    else this.requestSelect.focus();
  }

  close(): void {
    if (!this.isOpen) return;
    this.root.classList.remove("inspector-open");
    this.backdrop.classList.remove("open");
    this.panel.classList.remove("open");
    this.persistOpen(false);
    this.onToggle?.(false);
    this.lastFocus?.focus();
    this.lastFocus = null;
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
    ).filter((el) => !el.disabled && !el.hidden);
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
    const snapshot = this.board.snapshot();
    const selection = this.selection.snapshot();
    const now = this.now();
    this.engineLine.textContent =
      this.engine === null
        ? "Engine: none selected"
        : `Engine: ${this.engine.id} · ${this.engine.model} · ${this.engine.state}`;
    this.syncPickers(snapshot, selection, now);
    this.renderBody(selection, now);
    this.renderCompare(selection, now);
    this.renderStatus(snapshot);
  }

  private labelOf(entry: BoardEntry, now: number): string {
    const view = lifecycleOf(entry, now);
    const at = view.startedAtMs === null ? "" : clock(view.startedAtMs) + " · ";
    return at + requestLabel(view);
  }

  private syncPickers(snapshot: BoardSnapshot, selection: Selection, now: number): void {
    // An open list is left alone while it has the focus: a sweep that arrives while the reader
    // is choosing must not close the list under them.
    const options = snapshot.entries.map((entry) => [entry.key, this.labelOf(entry, now)] as const);
    const signature = JSON.stringify(options);
    if (signature !== this.pickerSignature && document.activeElement !== this.requestSelect) {
      this.pickerSignature = signature;
      const nodes = [option("", snapshot.entries.length === 0 ? "No requests yet" : "Choose a request…")];
      for (const [key, text] of options) nodes.push(option(key, text));
      // A request selected elsewhere that the board does not have still needs a row of its own,
      // so that the list does not silently show "none" for a request that is selected.
      if (selection.requestKey !== null && !options.some(([key]) => key === selection.requestKey)) {
        nodes.push(option(selection.requestKey, "Selected request (not in the board)"));
      }
      this.requestSelect.replaceChildren(...nodes);
    }
    this.requestSelect.value = selection.requestKey ?? "";

    const others = snapshot.entries
      .filter((entry) => entry.state === "finished" && entry.key !== selection.requestKey)
      .map((entry) => [entry.key, this.labelOf(entry, now)] as const);
    const compareSignature = JSON.stringify(others);
    if (compareSignature !== this.compareSignature && document.activeElement !== this.compareSelect) {
      this.compareSignature = compareSignature;
      const nodes = [option("", "None")];
      for (const [key, text] of others) nodes.push(option(key, text));
      if (selection.compareKey !== null && !others.some(([key]) => key === selection.compareKey)) {
        nodes.push(option(selection.compareKey, "Compared request (not in the board)"));
      }
      this.compareSelect.replaceChildren(...nodes);
    }
    this.compareSelect.value = selection.compareKey ?? "";
    this.compareSelect.disabled = others.length === 0 && selection.compareKey === null;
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
    this.renderedKey = key;
    this.renderedRecent = entry?.recent ?? null;
    this.body.replaceChildren();
    if (key === null) {
      this.body.append(
        div(
          "panel-hint",
          "Choose a request to see its lifecycle. A reply in Chat, a row in Monitor and the list above all select the same request."
        )
      );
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
    this.body.append(this.summary(entry, view), this.lifecycle(view));
  }

  private summary(entry: BoardEntry, view: LifecycleView): HTMLElement {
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
      fact(
        dl,
        "Elapsed",
        formatMs(view.elapsedMs),
        "From the server's start time and this device's clock, at the last check."
      );
      fact(dl, "Prompt tokens", view.promptTokens === null ? "—" : String(view.promptTokens));
      fact(dl, "Output tokens so far", view.completionTokens === null ? "—" : String(view.completionTokens));
    }
    const row = entry.recent;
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
    const missing = view.phases.filter((phase) => phase.ms === null).map((phase) => phase.label);
    if (view.state === "finished" && measuredMs > 0) {
      const bar = div("lifecycle-bar");
      bar.setAttribute("role", "img");
      bar.setAttribute(
        "aria-label",
        measured.map((phase) => `${phase.label} ${formatMs(phase.ms)}`).join(", ") +
          (missing.length > 0 ? `; no duration is reported for ${missing.join(" or ")}` : "")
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
          `Measured to the first batch: ${formatMs(measuredMs)}. The bar is drawn only from durations the server reports; nothing after the first batch has a reported duration.`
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
    const a = selection.requestKey === null ? null : this.board.get(selection.requestKey);
    const b = selection.compareKey === null ? null : this.board.get(selection.compareKey);
    // Drawn again only when one of the two rows is a different row, or is still in flight.
    const drawn: Array<RecentRequest | null> = [a?.recent ?? null, b?.recent ?? null];
    const stable = (entry: BoardEntry | null): boolean => entry === null || entry.state === "finished";
    if (stable(a) && stable(b) && this.renderedCompare[0] === drawn[0] && this.renderedCompare[1] === drawn[1]) {
      return;
    }
    this.renderedCompare = drawn;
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
