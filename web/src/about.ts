import type { Model } from "./api";
import {
  loadApiKey,
  loadSettings,
  onApiKeyChange,
  saveApiKey,
  saveSettings,
  sessionKeyState,
  type ThemeChoice,
} from "./store";

// The note under the key field says what is known of the key's keeping, and no more: what the
// tab's session storage is known to hold, as a fresh read of it shows.
const keyNoteFor = (known: "key" | "none" | "unknown"): string =>
  known === "key"
    ? "The tab's session storage holds a key. A reload asks for it again and has it, unless the browser's storage cannot be read then. The browser clears it when the tab's session ends. Select Forget to remove it now."
    : known === "none"
      ? "No key is kept for this tab's session."
      : "This page cannot say whether the browser keeps a key for this tab: a reload has one again only if the browser's session storage holds it and can be read then. Select Forget to remove it now.";

// What a Save or a Forget of the field did, as the same fresh read shows it: `kept` is what
// the write itself was confirmed to have done, `known` what the tab's storage holds now.
const keyOutcomeFor = (kind: "set" | "removed", kept: boolean, known: "key" | "none" | "unknown"): string => {
  if (kind === "removed") {
    return known === "none"
      ? "Key removed."
      : known === "key"
        ? "Key removed from this page. The browser still keeps a key for this tab: it may come back on reload and be sent with requests. Close the tab to be sure it is gone."
        : "Key removed from this page. Whether this browser has removed the copy it keeps for the tab could not be confirmed. Close the tab to be sure it is gone.";
  }
  return known === "key"
    ? kept
      ? "Key set for this tab. A reload has it again, unless the browser's storage cannot be read then."
      : "Key set for this page. The browser keeps a key for this tab, but this one was not confirmed to be it: a key it already keeps may come back on reload and be sent with requests."
    : known === "none"
      ? "Key set for this page. The browser keeps no key for this tab: a reload asks for one again."
      : "Key set for this page. Whether this browser keeps it for the tab could not be confirmed: it may not keep it, and a key it already keeps may come back on reload.";
};

export class AboutView {
  private readonly section: HTMLElement;
  private keyInput: HTMLInputElement | null = null;
  private keyReason: HTMLElement | null = null;
  private keyNote: HTMLElement | null = null;
  /** The last Save or Forget of the key field, while its notice is shown. */
  private keyOutcome: { kind: "set" | "removed"; kept: boolean } | null = null;
  private serverFacts: HTMLElement | null = null;

  constructor(section: HTMLElement) {
    this.section = section;
    this.render();
    // The key can be set or forgotten from the bar at the top of the page as well. The field
    // follows it, so that it never keeps a key the page no longer uses.
    onApiKeyChange((key) => {
      if (this.keyInput !== null && this.keyInput.value !== key) this.keyInput.value = key;
      if (this.keyReason !== null) this.keyReason.hidden = true;
      this.keyOutcome = null;
      // The note is read again once the change has reached the tab's storage, which is after
      // this listener has returned.
      queueMicrotask(() => this.followKeyNote());
    });
  }

  /** The note under the key field, and the notice of the field's last Save or Forget, follow
   *  one fresh read of the tab's storage: they are never told by two different reads. */
  followKeyNote(): void {
    if (this.keyNote === null) return;
    const known = sessionKeyState();
    this.keyNote.textContent = keyNoteFor(known);
    if (this.keyReason !== null && this.keyOutcome !== null) {
      this.keyReason.textContent = keyOutcomeFor(this.keyOutcome.kind, this.keyOutcome.kept, known);
    }
  }

  focusApiKey(reason: string): void {
    this.keyOutcome = null;
    this.keyReason !== null ? (this.keyReason.textContent = reason) : undefined;
    this.keyInput?.focus();
  }

  updateModels(models: Model[] | null): void {
    if (this.serverFacts === null) return;
    this.serverFacts.textContent = "";
    if (models === null) {
      this.serverFacts.textContent = "No model list yet.";
      return;
    }
    if (models.length === 0) {
      this.serverFacts.textContent = "The server lists no models.";
      return;
    }
    const ul = document.createElement("ul");
    ul.style.margin = "0";
    ul.style.paddingLeft = "18px";
    for (const model of models) {
      const li = document.createElement("li");
      li.textContent = model.id + " \u00b7 " + (model.engines?.length ?? 0) + " engine(s)";
      ul.append(li);
    }
    this.serverFacts.append(ul);
  }

  private render(): void {
    this.section.textContent = "";
    const scroll = document.createElement("div");
    scroll.className = "panel-scroll";
    const column = document.createElement("div");
    column.className = "panel-column";
    const head = document.createElement("div");
    head.className = "panel-head";
    const h2 = document.createElement("h2");
    h2.textContent = "About";
    head.append(h2);
    column.append(head);

    const { card: connCard, body: connBody } = this.card("Connection");
    const grid = document.createElement("dl");
    grid.className = "fact-grid";
    const origin = window.location.origin;
    const routes: Array<[string, string]> = [
      ["Origin", origin],
      ["Health", origin + "/health"],
      ["Ready", origin + "/ready"],
      ["Models", origin + "/v1/models"],
      ["Chat", origin + "/v1/chat/completions"],
    ];
    for (const [name, url] of routes) {
      const dt = document.createElement("dt");
      dt.textContent = name;
      const dd = document.createElement("dd");
      const code = document.createElement("span");
      code.className = "mono";
      code.textContent = url;
      dd.append(code);
      grid.append(dt, dd);
    }
    connBody.append(grid);
    column.append(connCard);

    const { card: modelCard, body: modelBody } = this.card("Server");
    this.serverFacts = modelBody;
    modelBody.textContent = "No model list yet.";
    column.append(modelCard);

    const { card: settingsCard, body: settingsBody } = this.card("Settings");
    this.buildSettings(settingsBody);
    column.append(settingsCard);

    scroll.append(column);
    this.section.append(scroll);
  }

  private card(title: string): { card: HTMLElement; body: HTMLElement } {
    const card = document.createElement("div");
    card.className = "card";
    const h3 = document.createElement("h3");
    h3.textContent = title;
    const body = document.createElement("div");
    card.append(h3, body);
    return { card, body };
  }

  private buildSettings(body: HTMLElement): void {
    const reason = document.createElement("p");
    reason.className = "notice";
    reason.hidden = true;
    this.keyReason = reason;

    const keyLabel = document.createElement("label");
    keyLabel.className = "field-label";
    keyLabel.textContent = "API key";
    const keyRow = document.createElement("div");
    keyRow.className = "key-row";
    const input = document.createElement("input");
    input.type = "password";
    input.className = "text-field";
    input.id = "about-api-key";
    keyLabel.htmlFor = input.id;
    input.placeholder = "sk-\u2026";
    input.value = loadApiKey();
    this.keyInput = input;
    const show = document.createElement("button");
    show.className = "btn";
    show.type = "button";
    show.textContent = "Show";
    show.setAttribute("aria-pressed", "false");
    show.addEventListener("click", () => {
      const reveal = input.type === "password";
      input.type = reveal ? "text" : "password";
      show.textContent = reveal ? "Hide" : "Show";
      show.setAttribute("aria-pressed", reveal ? "true" : "false");
    });
    const save = document.createElement("button");
    save.className = "btn btn-primary";
    save.type = "button";
    save.textContent = "Save";
    save.addEventListener("click", () => {
      const key = input.value.trim();
      const kept = saveApiKey(key);
      // An empty field is a removal, not a key. `kept` is false when the write did not take
      // and when the slot could not be read back: what is said of it is told by a fresh read,
      // which says what is known, and what is not.
      this.keyOutcome = { kind: key === "" ? "removed" : "set", kept };
      reason.hidden = false;
      this.followKeyNote();
    });
    const forget = document.createElement("button");
    forget.className = "btn";
    forget.type = "button";
    forget.textContent = "Forget";
    forget.addEventListener("click", () => {
      const removed = saveApiKey("");
      input.value = "";
      this.keyOutcome = { kind: "removed", kept: removed };
      reason.hidden = false;
      this.followKeyNote();
    });
    keyRow.append(input, show, save, forget);
    const keyNote = document.createElement("p");
    keyNote.className = "sub";
    this.keyNote = keyNote;
    keyNote.textContent = keyNoteFor(sessionKeyState());

    const themeLabel = document.createElement("label");
    themeLabel.className = "field-label";
    themeLabel.textContent = "Appearance";
    const segmented = document.createElement("div");
    segmented.className = "segmented";
    segmented.setAttribute("role", "group");
    segmented.setAttribute("aria-label", "Appearance");
    const buttons = new Map<ThemeChoice, HTMLButtonElement>();
    for (const choice of ["system", "light", "dark"] as const) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = choice === "system" ? "System" : choice === "light" ? "Light" : "Dark";
      b.addEventListener("click", () => {
        const settings = loadSettings();
        saveSettings({ ...settings, theme: choice });
        applyTheme(choice);
        syncPressed();
      });
      buttons.set(choice, b);
      segmented.append(b);
    }
    const syncPressed = () => {
      const current = loadSettings().theme;
      for (const [choice, b] of buttons) {
        b.setAttribute("aria-pressed", choice === current ? "true" : "false");
      }
    };
    syncPressed();
    body.append(reason, keyLabel, keyRow, keyNote, themeLabel, segmented);
  }
}

export function applyTheme(choice: ThemeChoice): void {
  if (choice === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = choice;
}
