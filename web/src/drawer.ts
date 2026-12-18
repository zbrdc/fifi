import type { EngineSamplingDefaults, ReasoningEffort, ThinkingCapability } from "./api";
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
  | "reasoningEffort"
  | "recordTrace"
  | "systemMessage";

export interface InspectorEngineContext {
  defaults?: EngineSamplingDefaults | null;
  sampleTraceAllowed?: boolean | null;
  thinkingCapability?: ThinkingCapability | null;
}

/**
 * The sampling & prompt settings the chat composer sends. This is the
 * inspector's second tab: the shell's inspector owns the panel, the open
 * state and the keyboard; this class owns the fields and their settings.
 */
/** Whether a control is rendered and can take the focus. */
function showing(el: HTMLElement): boolean {
  return !(el as HTMLInputElement).disabled && !el.hidden && el.getClientRects().length > 0;
}

function firstShowing(host: HTMLElement): HTMLElement | null {
  for (const el of host.querySelectorAll<HTMLElement>("input, select, textarea, button")) {
    if (showing(el)) return el;
  }
  return null;
}

export class SamplingForm {
  private readonly host: HTMLElement;
  private readonly fieldFocus = new Map<InspectorField, HTMLElement>();
  private readonly syncOnOpen = new Map<string, () => void>();
  private engineDefaults: EngineSamplingDefaults | null = null;
  private sampleTraceAllowed: boolean | null = null;
  private thinkingCapability: ThinkingCapability | null = null;

  constructor(host: HTMLElement) {
    this.host = host;
    this.build();
    onSettingsChange(() => this.sync());
  }

  /** Update authoritative model sampling defaults and server trace/thinking capabilities. */
  setEngineContext(ctx: InspectorEngineContext): void {
    this.engineDefaults = ctx.defaults ?? null;
    this.sampleTraceAllowed = ctx.sampleTraceAllowed ?? null;
    this.thinkingCapability = ctx.thinkingCapability ?? null;
    this.sync();
  }

  /** Re-reads every field from the saved settings and the engine's capabilities. */
  sync(): void {
    for (const sync of this.syncOnOpen.values()) sync();
  }

  /** Moves focus to one field, or to the first control that is showing when none is named. */
  focus(field?: InspectorField): void {
    const named = field !== undefined ? this.fieldFocus.get(field) : undefined;
    // A control that is not showing (the button that clears a default the reader has not
    // changed, a field the engine does not offer) cannot take the focus: the panel would then
    // open with the focus left outside it.
    const target = named !== undefined && showing(named) ? named : firstShowing(this.host);
    target?.focus();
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
      if (input.value.trim() === "") {
        this.update({ [key]: null } as Partial<DrawerSettings>);
        return;
      }
      const parsed = Number(input.value);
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
    };
    this.syncOnOpen.set(key, sync);
    this.fieldFocus.set(key, input);
    sync();
    row.append(labelEl, input);
    return row;
  }

  private build(): void {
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
    const defaultOption = document.createElement("option");
    defaultOption.value = "default";
    defaultOption.textContent = "default (model choice)";
    thinkingSelect.append(defaultOption);
    for (const mode of ["on", "off"] as const) {
      const option = document.createElement("option");
      option.value = mode;
      option.textContent = mode;
      thinkingSelect.append(option);
    }
    const thinkingNote = document.createElement("p");
    thinkingNote.className = "inspector-note";
    thinkingNote.hidden = true;
    thinkingSelect.addEventListener("change", () => {
      this.update({ thinking: thinkingSelect.value as DrawerSettings["thinking"] });
    });

    const effortRow = document.createElement("div");
    effortRow.className = "inspector-field";
    const effortLabel = document.createElement("label");
    effortLabel.className = "field-label";
    effortLabel.textContent = "Reasoning effort";
    const effortSelect = document.createElement("select");
    effortSelect.className = "select-field";
    effortSelect.id = "drawer-reasoning-effort";
    effortLabel.htmlFor = effortSelect.id;
    effortSelect.addEventListener("change", () => {
      const val = effortSelect.value;
      this.update({ reasoningEffort: val === "" ? null : (val as ReasoningEffort) });
    });

    const syncThinking = () => {
      const cap = this.thinkingCapability;
      const saved = loadSettings().drawer;
      const locked = cap?.toggleable === false;
      if (locked) {
        defaultOption.textContent = "model-controlled";
      } else if (cap?.default === "on") {
        defaultOption.textContent = "default (on)";
      } else if (cap?.default === "off") {
        defaultOption.textContent = "default (off)";
      } else {
        defaultOption.textContent = "default (model choice)";
      }
      thinkingSelect.disabled = locked;
      thinkingSelect.value = locked ? "default" : saved.thinking;
      thinkingNote.hidden = !locked;
      thinkingNote.textContent = locked
        ? "This model manages its own reasoning sections and does not accept overrides."
        : "";

      const gradedEfforts =
        cap !== null &&
        cap.toggleable &&
        cap.efforts.some((e) => e !== "none" && e !== "high")
          ? cap.efforts
          : [];
      effortRow.hidden = gradedEfforts.length === 0;
      if (gradedEfforts.length > 0) {
        effortSelect.replaceChildren();
        const unsetOpt = document.createElement("option");
        unsetOpt.value = "";
        unsetOpt.textContent = "default (from thinking mode)";
        effortSelect.append(unsetOpt);
        for (const level of gradedEfforts) {
          const opt = document.createElement("option");
          opt.value = level;
          opt.textContent = level;
          effortSelect.append(opt);
        }
        const activeEffort =
          saved.reasoningEffort !== null && gradedEfforts.includes(saved.reasoningEffort)
            ? saved.reasoningEffort
            : "";
        effortSelect.value = activeEffort;
        effortSelect.disabled = saved.thinking === "off";
      }
    };
    this.syncOnOpen.set("thinking", syncThinking);
    this.fieldFocus.set("thinking", thinkingSelect);
    this.fieldFocus.set("reasoningEffort", effortSelect);
    syncThinking();
    thinkingRow.append(thinkingLabel, thinkingSelect, thinkingNote);
    effortRow.append(effortLabel, effortSelect);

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
      this.sync();
    });
    actions.append(reset);

    this.host.append(
      note,
      this.optionalRange("Temperature", "temperature", 0, 2, 0.1, 0.7),
      this.optionalRange("Top p", "topP", 0, 1, 0.01, 1),
      this.optionalInt("Top k", "topK", 1),
      this.number("Max tokens", "maxTokens", 1, "Remaining context"),
      thinkingRow,
      effortRow,
      traceWrap,
      systemRow,
      actions
    );
  }
}
