import type { EngineSamplingDefaults } from "./api";
import {
  defaultSettings,
  loadSettings,
  onSettingsChange,
  saveSettings,
  type DrawerSettings,
} from "./store";

export type InspectorField =
  | "temperature"
  | "topP"
  | "topK"
  | "maxTokens"
  | "thinking"
  | "recordTrace"
  | "systemMessage";

export interface InspectorEngineContext {
  defaults?: EngineSamplingDefaults | null;
  sampleTraceAllowed?: boolean | null;
}

export class Drawer {
  private readonly view: HTMLElement;
  private readonly backdrop: HTMLElement;
  private readonly panel: HTMLElement;
  private readonly fieldFocus = new Map<InspectorField, HTMLElement>();
  private readonly syncOnOpen = new Map<string, () => void>();
  private lastFocus: HTMLElement | null = null;
  private onToggle?: (open: boolean) => void;
  private engineDefaults: EngineSamplingDefaults | null = null;
  private sampleTraceAllowed: boolean | null = null;

  constructor(view: HTMLElement, host: HTMLElement, opts: { onToggle?: (open: boolean) => void } = {}) {
    this.view = view;
    this.onToggle = opts.onToggle;
    this.backdrop = document.createElement("div");
    this.backdrop.className = "drawer-backdrop";
    this.panel = document.createElement("aside");
    this.panel.className = "drawer";
    this.panel.setAttribute("aria-label", "Chat inspector");
    host.append(this.backdrop, this.panel);
    this.build();
    this.backdrop.addEventListener("click", () => this.close());
    onSettingsChange(() => this.syncFields());
  }

  /** Update authoritative model sampling defaults and server trace capability. */
  setEngineContext(ctx: InspectorEngineContext): void {
    this.engineDefaults = ctx.defaults ?? null;
    this.sampleTraceAllowed = ctx.sampleTraceAllowed ?? null;
    this.syncFields();
  }

  get isOpen(): boolean {
    return this.panel.classList.contains("open");
  }

  toggle(): void {
    if (this.isOpen) this.close();
    else this.open();
  }

  /** Restore docked state on desktop without stealing composer focus. */
  restoreDocked(open: boolean): void {
    if (!open || window.matchMedia("(max-width: 1179px)").matches) return;
    this.syncFields();
    this.view.classList.add("inspector-open");
    this.panel.classList.add("open");
    this.onToggle?.(true);
  }

  open(focusField?: InspectorField): void {
    const wasOpen = this.isOpen;
    if (!wasOpen) {
      this.lastFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    }
    this.syncFields();
    this.view.classList.add("inspector-open");
    this.backdrop.classList.add("open");
    this.panel.classList.add("open");
    this.persistOpen(true);
    this.onToggle?.(true);
    const target =
      (focusField !== undefined ? this.fieldFocus.get(focusField) : undefined) ??
      this.panel.querySelector<HTMLElement>("input, select, textarea, button");
    target?.focus();
  }

  close(): void {
    if (!this.isOpen) return;
    this.view.classList.remove("inspector-open");
    this.backdrop.classList.remove("open");
    this.panel.classList.remove("open");
    this.persistOpen(false);
    this.onToggle?.(false);
    this.lastFocus?.focus();
    this.lastFocus = null;
  }

  handleKeydown(e: KeyboardEvent): void {
    if (!this.isOpen) return;
    if (e.key === "Escape") {
      e.preventDefault();
      this.close();
      return;
    }
    // Focus trap applies only when acting as a narrow overlay sheet.
    if (e.key !== "Tab" || !window.matchMedia("(max-width: 1179px)").matches) return;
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

  private persistOpen(open: boolean): void {
    const settings = loadSettings();
    if (settings.inspectorOpen !== open) {
      saveSettings({ ...settings, inspectorOpen: open });
    }
  }

  private update(patch: Partial<DrawerSettings>): void {
    const settings = loadSettings();
    saveSettings({ ...settings, drawer: { ...settings.drawer, ...patch } });
  }

  private optionalRange(
    label: string,
    key: "temperature" | "topP",
    min: number,
    max: number,
    step: number,
    sliderFallback: number
  ): HTMLElement {
    const row = document.createElement("div");
    row.className = "inspector-field";
    const head = document.createElement("div");
    head.className = "field-head";
    const labelEl = document.createElement("label");
    labelEl.className = "field-label";
    labelEl.textContent = label;
    const clear = document.createElement("button");
    clear.type = "button";
    clear.className = "field-reset";
    clear.textContent = "Use model default";
    clear.addEventListener("click", () => {
      this.update({ [key]: null } as Partial<DrawerSettings>);
    });
    head.append(labelEl, clear);

    const wrap = document.createElement("div");
    wrap.className = "range-row";
    const input = document.createElement("input");
    input.type = "range";
    input.id = "drawer-" + key;
    labelEl.htmlFor = input.id;
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    const value = document.createElement("span");
    value.className = "range-value";

    const sync = () => {
      const current = loadSettings().drawer[key];
      const modelDefault =
        key === "temperature" ? this.engineDefaults?.temperature : this.engineDefaults?.top_p;
      if (current === null) {
        input.value = String(modelDefault ?? sliderFallback);
        input.dataset.unset = "true";
        value.textContent = modelDefault !== undefined ? `default (${modelDefault})` : "default";
        clear.hidden = true;
      } else {
        input.value = String(current);
        delete input.dataset.unset;
        value.textContent = String(current);
        clear.hidden = false;
      }
    };
    this.syncOnOpen.set(key, sync);
    this.fieldFocus.set(key, input);
    input.addEventListener("input", () => {
      const num = Number(input.value);
      delete input.dataset.unset;
      value.textContent = input.value;
      clear.hidden = false;
      this.update({ [key]: num } as Partial<DrawerSettings>);
    });
    sync();
    wrap.append(input, value);
    row.append(head, wrap);
    return row;
  }

  private optionalInt(label: string, key: "topK", min: number): HTMLElement {
    const row = document.createElement("div");
    row.className = "inspector-field";
    const head = document.createElement("div");
    head.className = "field-head";
    const labelEl = document.createElement("label");
    labelEl.className = "field-label";
    labelEl.textContent = label;
    const clear = document.createElement("button");
    clear.type = "button";
    clear.className = "field-reset";
    clear.textContent = "Use model default";
    clear.addEventListener("click", () => {
      this.update({ [key]: null } as Partial<DrawerSettings>);
    });
    head.append(labelEl, clear);

    const input = document.createElement("input");
    input.type = "number";
    input.id = "drawer-" + key;
    labelEl.htmlFor = input.id;
    input.className = "number-field";
    input.min = String(min);
    input.placeholder = "Model default";
    input.addEventListener("change", () => {
      const raw = input.value.trim();
      if (raw === "") {
        this.update({ [key]: null } as Partial<DrawerSettings>);
        return;
      }
      const parsed = Number(raw);
      if (Number.isFinite(parsed) && parsed >= min) {
        this.update({ [key]: Math.floor(parsed) } as Partial<DrawerSettings>);
      } else {
        const cur = loadSettings().drawer[key];
        input.value = cur === null ? "" : String(cur);
      }
    });
    const sync = () => {
      const cur = loadSettings().drawer[key];
      input.value = cur === null ? "" : String(cur);
      const modelTopK = this.engineDefaults?.top_k;
      input.placeholder =
        modelTopK === undefined
          ? "Model default"
          : modelTopK > 0
            ? `Model default (${modelTopK})`
            : "Model default (off)";
      clear.hidden = cur === null;
    };
    this.syncOnOpen.set(key, sync);
    this.fieldFocus.set(key, input);
    sync();
    row.append(head, input);
    return row;
  }

  private number(label: string, key: "maxTokens", min: number, placeholder: string): HTMLElement {
    const row = document.createElement("div");
    row.className = "inspector-field";
    const labelEl = document.createElement("label");
    labelEl.className = "field-label";
    labelEl.textContent = label;
    const input = document.createElement("input");
    input.type = "number";
    input.id = "drawer-" + key;
    labelEl.htmlFor = input.id;
    input.className = "number-field";
    input.min = String(min);
    input.placeholder = placeholder;
    input.addEventListener("change", () => {
      const parsed = Number(input.value);
      if (Number.isFinite(parsed) && parsed >= min) {
        this.update({ [key]: Math.floor(parsed) } as Partial<DrawerSettings>);
      } else {
        input.value = String(loadSettings().drawer[key]);
      }
    });
    const sync = () => {
      input.value = String(loadSettings().drawer[key]);
    };
    this.syncOnOpen.set(key, sync);
    this.fieldFocus.set(key, input);
    sync();
    row.append(labelEl, input);
    return row;
  }

  private build(): void {
    const head = document.createElement("div");
    head.className = "drawer-head";
    const h2 = document.createElement("h2");
    h2.textContent = "Sampling & prompt";
    const close = document.createElement("button");
    close.className = "btn-icon";
    close.type = "button";
    close.setAttribute("aria-label", "Close inspector");
    close.textContent = "\u2715";
    close.addEventListener("click", () => this.close());
    head.append(h2, close);

    const note = document.createElement("p");
    note.className = "inspector-note";
    note.textContent = "Unset sampling fields are omitted so each engine uses its model defaults.";

    const thinkingRow = document.createElement("div");
    thinkingRow.className = "inspector-field";
    const thinkingLabel = document.createElement("label");
    thinkingLabel.className = "field-label";
    thinkingLabel.textContent = "Thinking";
    const thinkingSelect = document.createElement("select");
    thinkingSelect.className = "select-field";
    thinkingSelect.id = "drawer-thinking";
    thinkingLabel.htmlFor = thinkingSelect.id;
    for (const mode of ["default", "on", "off"] as const) {
      const option = document.createElement("option");
      option.value = mode;
      option.textContent = mode === "default" ? "default (model choice)" : mode;
      thinkingSelect.append(option);
    }
    thinkingSelect.addEventListener("change", () => {
      this.update({ thinking: thinkingSelect.value as DrawerSettings["thinking"] });
    });
    const syncThinking = () => {
      thinkingSelect.value = loadSettings().drawer.thinking;
    };
    this.syncOnOpen.set("thinking", syncThinking);
    this.fieldFocus.set("thinking", thinkingSelect);
    syncThinking();
    thinkingRow.append(thinkingLabel, thinkingSelect);

    const traceWrap = document.createElement("div");
    traceWrap.className = "inspector-field";
    const traceRow = document.createElement("div");
    traceRow.className = "drawer-check";
    traceRow.title =
      "Sends x-sample-trace with new replies. Requires the server's sample_trace setting.";
    const traceBox = document.createElement("input");
    traceBox.type = "checkbox";
    traceBox.id = "drawer-record-trace";
    const traceLabel = document.createElement("label");
    traceLabel.className = "field-label";
    traceLabel.htmlFor = traceBox.id;
    traceLabel.textContent = "Trace sampling alternatives";
    const traceNote = document.createElement("p");
    traceNote.className = "inspector-note";
    traceNote.hidden = true;
    traceBox.addEventListener("change", () => {
      this.update({ recordTrace: traceBox.checked });
    });
    const syncTrace = () => {
      const disabled = this.sampleTraceAllowed === false;
      traceBox.disabled = disabled;
      traceBox.checked = !disabled && loadSettings().drawer.recordTrace;
      traceNote.hidden = !disabled;
      traceNote.textContent = disabled
        ? "Unavailable on this server (start with sample_trace: true)."
        : "";
    };
    this.syncOnOpen.set("recordTrace", syncTrace);
    this.fieldFocus.set("recordTrace", traceBox);
    syncTrace();
    traceRow.append(traceBox, traceLabel);
    traceWrap.append(traceRow, traceNote);

    const systemRow = document.createElement("div");
    systemRow.className = "inspector-field";
    const systemLabel = document.createElement("label");
    systemLabel.className = "field-label";
    systemLabel.textContent = "System message";
    const systemArea = document.createElement("textarea");
    systemArea.className = "text-field";
    systemArea.id = "drawer-system";
    systemLabel.htmlFor = systemArea.id;
    systemArea.placeholder = "Sent once, before the conversation";
    systemArea.addEventListener("change", () => {
      this.update({ systemMessage: systemArea.value });
    });
    const syncSystem = () => {
      if (document.activeElement !== systemArea) {
        systemArea.value = loadSettings().drawer.systemMessage;
      }
    };
    this.syncOnOpen.set("systemMessage", syncSystem);
    this.fieldFocus.set("systemMessage", systemArea);
    syncSystem();
    systemRow.append(systemLabel, systemArea);

    const actions = document.createElement("div");
    actions.className = "drawer-actions";
    const reset = document.createElement("button");
    reset.className = "btn";
    reset.type = "button";
    reset.textContent = "Reset to model defaults";
    reset.addEventListener("click", () => {
      const settings = loadSettings();
      saveSettings({ ...settings, drawer: { ...defaultSettings.drawer } });
      this.syncFields();
    });
    actions.append(reset);

    this.panel.append(
      head,
      note,
      this.optionalRange("Temperature", "temperature", 0, 2, 0.1, 0.7),
      this.optionalRange("Top p", "topP", 0, 1, 0.01, 1),
      this.optionalInt("Top k", "topK", 1),
      this.number("Max tokens", "maxTokens", 1, "2048"),
      thinkingRow,
      traceWrap,
      systemRow,
      actions
    );
  }

  private syncFields(): void {
    for (const sync of this.syncOnOpen.values()) sync();
  }
}
