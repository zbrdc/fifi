/**
 * A list the reader picks one entry from, drawn by this page so that the page
 * knows when it is open.
 *
 * A native `<select>` popup cannot be observed where the browser does not
 * report `:open`: the page sees the press that opens it, and a change, a blur
 * or Escape when it closes, but not a dismissal that sends no event, and never
 * whether it is still open. This list is in the document. The page opens and
 * closes it, and can add, relabel and remove rows while it is open without
 * disturbing the reader: the row they are on stays the same row.
 *
 * The focus stays on the button; the highlighted row is named by
 * `aria-activedescendant`.
 */

export interface PickerOption {
  value: string;
  text: string;
  /** A line of its own under the text, shown in full however long the text is. */
  note?: string;
}

export class Picker {
  readonly root: HTMLElement;
  readonly button: HTMLButtonElement;
  readonly list: HTMLUListElement;
  private readonly id: string;
  private readonly onChoose: (value: string | null) => void;
  private open = false;
  /** The value of the highlighted row; null while the list is closed. */
  private active: string | null = null;
  private value: string | null = null;
  private options: PickerOption[] = [];
  private readonly elements = new Map<string, HTMLLIElement>();
  private nextId = 0;
  private wantDisabled = false;
  /** Watches the sizes an open list depends on, where the browser can. */
  private readonly observer: ResizeObserver | null =
    typeof ResizeObserver === "function" ? new ResizeObserver(() => this.refit()) : null;

  constructor(options: { id: string; label: HTMLLabelElement; onChoose: (value: string | null) => void }) {
    this.id = options.id;
    this.onChoose = options.onChoose;
    options.label.id = `${options.id}-label`;
    options.label.htmlFor = options.id;

    this.root = document.createElement("div");
    this.root.className = "picker";
    this.button = document.createElement("button");
    this.button.type = "button";
    this.button.id = options.id;
    this.button.className = "select-field picker-button";
    this.button.setAttribute("role", "combobox");
    this.button.setAttribute("aria-haspopup", "listbox");
    this.button.setAttribute("aria-expanded", "false");
    this.button.setAttribute("aria-controls", `${options.id}-list`);
    this.button.setAttribute("aria-labelledby", `${options.id}-label ${options.id}`);
    const text = document.createElement("span");
    text.className = "picker-text";
    const caret = document.createElement("span");
    caret.className = "picker-caret";
    caret.setAttribute("aria-hidden", "true");
    caret.textContent = "▾";
    this.button.append(text, caret);

    this.list = document.createElement("ul");
    this.list.id = `${options.id}-list`;
    this.list.className = "picker-list";
    this.list.setAttribute("role", "listbox");
    this.list.setAttribute("aria-labelledby", `${options.id}-label`);
    this.list.hidden = true;
    this.root.append(this.button, this.list);

    this.button.addEventListener("click", () => this.toggle());
    this.button.addEventListener("keydown", (e) => this.onKeydown(e));
    this.button.addEventListener("keyup", (e) => {
      // Space activates a button on release; the list answers it here, so that the click the
      // browser would send for it does not toggle the list a second time.
      if (e.key !== " ") return;
      e.preventDefault();
      if (!this.button.disabled) this.activate();
    });
    this.button.addEventListener("blur", () => this.close());
    // A press on a row must not take the focus off the button: the focus is what says the
    // list is still in use.
    this.list.addEventListener("mousedown", (e) => e.preventDefault());
    this.list.addEventListener("click", (e) => {
      const row = e.target instanceof Element ? e.target.closest<HTMLElement>('[role="option"]') : null;
      if (row !== null && row.dataset.value !== undefined) this.choose(row.dataset.value);
    });
    this.list.addEventListener("mousemove", (e) => {
      const row = e.target instanceof Element ? e.target.closest<HTMLElement>('[role="option"]') : null;
      // The pointer is already on the row: scrolling to show all of it could put another row
      // under the pointer before the press. Scrolling is for the keyboard.
      if (row !== null && row.dataset.value !== undefined) this.setActive(row.dataset.value, false);
    });
    // A press that reaches the page from anywhere but the list is a press made with no list
    // open: the list is closed.
    document.addEventListener("pointerdown", (e) => {
      if (this.open && e.target instanceof Node && !this.root.contains(e.target)) this.close();
    });
    // The room an open list has changes under the reader: the pane it sits in scrolls, the
    // window changes size, the pane changes shape, the rows change. The list is fitted again
    // at each of those, so that it never keeps a height or a side that hides rows.
    window.addEventListener("resize", () => this.refit());
    // Scroll does not bubble, so the pane's scrolls are caught as they pass down to it. The
    // list's own scrolling changes nothing it is fitted to.
    document.addEventListener("scroll", (e) => {
      if (e.target !== this.list) this.refit();
    }, { capture: true, passive: true });
    document.addEventListener("wheel", (e) => {
      if (e.target !== this.list) this.refit();
    }, { capture: true, passive: true });
  }

  get isOpen(): boolean {
    return this.open;
  }

  get disabled(): boolean {
    return this.button.disabled;
  }

  focus(): void {
    this.button.focus();
  }

  /** Brings the list up to date. Rows are added, relabelled, reordered and removed in place. */
  setOptions(options: PickerOption[], value: string | null, disabled: boolean): void {
    this.options = options;
    this.value = value;
    this.wantDisabled = disabled;
    // Whether the row the reader is on is shown, before anything is moved.
    const shownBefore = this.activeShown();
    const wanted = new Set(options.map((option) => option.value));
    // Where the highlighted row stands before anything is taken out.
    const activeRow = this.active === null ? null : (this.elements.get(this.active) ?? null);
    const activeIndex = this.open && activeRow !== null ? Array.prototype.indexOf.call(this.list.children, activeRow) : -1;
    for (const [key, element] of this.elements) {
      if (wanted.has(key)) continue;
      element.remove();
      this.elements.delete(key);
    }
    const nodes: HTMLLIElement[] = [];
    for (const option of options) {
      let element = this.elements.get(option.value);
      if (element === undefined) {
        element = document.createElement("li");
        element.className = "picker-option";
        element.setAttribute("role", "option");
        element.dataset.value = option.value;
        element.id = `${this.id}-opt-${(this.nextId += 1)}`;
        this.elements.set(option.value, element);
      }
      let label = element.firstElementChild;
      if (label === null) {
        label = document.createElement("span");
        label.className = "picker-option-label";
        element.append(label);
      }
      if (label.textContent !== option.text) label.textContent = option.text;
      let note = element.querySelector<HTMLElement>(".picker-option-note");
      if (option.note === undefined || option.note === "") {
        note?.remove();
      } else {
        if (note === null) {
          note = document.createElement("span");
          note.className = "picker-option-note";
          element.append(note);
        }
        if (note.textContent !== option.note) note.textContent = option.note;
      }
      element.setAttribute("aria-selected", String(option.value === (value ?? "")));
      nodes.push(element);
    }
    for (let i = 0; i < nodes.length; i += 1) {
      if (this.list.children[i] === nodes[i]) continue;
      this.list.insertBefore(nodes[i]!, this.list.children[i] ?? null);
    }
    if (activeIndex !== -1 && this.active !== null && !this.elements.has(this.active)) {
      // The row under the reader left: the highlight goes to the row that now stands where
      // it was, or to the last row when it was the last one. It is not scrolled to here: a
      // reader who had scrolled away from the row that left keeps the place they scrolled to.
      this.setActive(nodes[Math.min(activeIndex, nodes.length - 1)]?.dataset.value ?? null, false);
    }
    // A control that must not be used is disabled only once its list is closed: a reader who
    // has it open is choosing from what is there.
    this.button.disabled = this.wantDisabled && !this.open;
    // The choice, for whoever reads it from the control.
    this.button.dataset.value = value ?? "";
    const chosen = this.elements.get(value ?? "");
    const text = this.button.firstElementChild;
    if (text !== null) text.textContent = chosen?.querySelector(".picker-option-label")?.textContent ?? chosen?.textContent ?? "";
    // Rows came or went: the room the list needs is not the room it needed.
    if (this.open) {
      this.place();
      // Rows that arrived above the one the reader is on can push it below the part of the
      // list that is shown. It is brought back into view only when it was shown before: a
      // reader who scrolled away from it keeps the place they scrolled to.
      if (shownBefore && this.open && !this.activeShown()) this.revealActive();
    }
  }

  /** Whether the highlighted row is shown in the part of the list that is visible. */
  private activeShown(): boolean {
    const element = this.active === null ? null : (this.elements.get(this.active) ?? null);
    if (element === null || this.list.hidden) return false;
    const list = this.list.getBoundingClientRect();
    const row = element.getBoundingClientRect();
    return row.top >= list.top - 1 && row.bottom <= list.bottom + 1;
  }

  /** Scrolls the list, and nothing else, so that the highlighted row is shown. */
  private revealActive(): void {
    const element = this.active === null ? null : (this.elements.get(this.active) ?? null);
    if (element === null) return;
    const list = this.list.getBoundingClientRect();
    const row = element.getBoundingClientRect();
    if (row.top < list.top) this.list.scrollTop -= list.top - row.top;
    else if (row.bottom > list.bottom) this.list.scrollTop += row.bottom - list.bottom;
  }

  toggle(): void {
    if (this.open) this.close();
    else this.openList();
  }

  openList(): void {
    if (this.open || this.button.disabled) return;
    this.open = true;
    this.list.hidden = false;
    this.button.setAttribute("aria-expanded", "true");
    const { clippers } = this.room();
    this.place();
    if (!this.open) return;
    this.observer?.observe(this.root);
    for (const node of clippers) this.observer?.observe(node);
    this.setActive(this.value ?? this.options[0]?.value ?? null);
  }

  /** Fits an open list into the room it can really cover: under the button when there is room,
   *  above it when there is not. */
  private place(): void {
    const { top, bottom } = this.room();
    const button = this.button.getBoundingClientRect();
    if (button.bottom <= top || button.top >= bottom) {
      // The reader has scrolled the button out of sight. Nothing in the list can be reached
      // from where it stands, so the list goes down with it.
      this.close();
      return;
    }
    const wanted = Math.min(240, this.list.scrollHeight);
    const below = bottom - button.bottom - 8;
    const above = button.top - top - 8;
    const up = below < wanted && above > below;
    this.list.classList.toggle("drop-up", up);
    this.list.style.maxHeight = `${Math.max(60, Math.floor(up ? above : below))}px`;
  }

  /** The room an open list can cover: the window, cut down to the part of every ancestor that
   *  clips what it scrolls, because a list that ran under the inspector's header, or past the
   *  bottom of a short window, would hide rows that nobody could reach. */
  private room(): { top: number; bottom: number; clippers: HTMLElement[] } {
    let top = 0;
    let bottom = window.innerHeight;
    const clippers: HTMLElement[] = [];
    for (let node: HTMLElement | null = this.root.parentElement; node !== null; node = node.parentElement) {
      const style = window.getComputedStyle(node);
      if (style.overflowY === "visible" && style.overflowX === "visible") continue;
      const rect = node.getBoundingClientRect();
      const inner = rect.top + node.clientTop;
      top = Math.max(top, inner);
      bottom = Math.min(bottom, inner + node.clientHeight);
      clippers.push(node);
    }
    return { top, bottom, clippers };
  }

  /** Fits an open list again after something moved or its rows changed. */
  private refit(): void {
    if (!this.open) return;
    const shown = this.activeShown();
    this.place();
    // The room the list has can shrink under the row the reader is on. It is brought back
    // into view when it was shown before the change, and left alone when it was not.
    if (shown && this.open && !this.activeShown()) this.revealActive();
  }

  close(): void {
    if (!this.open) return;
    this.open = false;
    this.observer?.disconnect();
    this.list.hidden = true;
    this.button.setAttribute("aria-expanded", "false");
    this.button.removeAttribute("aria-activedescendant");
    this.active = null;
    for (const element of this.elements.values()) element.removeAttribute("data-active");
    this.button.disabled = this.wantDisabled;
  }

  private activate(): void {
    if (this.open) this.choose(this.active);
    else this.openList();
  }

  private choose(value: string | null): void {
    this.close();
    this.onChoose(value === null || value === "" ? null : value);
  }

  private setActive(value: string | null, scroll = true): void {
    this.active = value;
    for (const [key, element] of this.elements) {
      if (key === value) element.setAttribute("data-active", "true");
      else element.removeAttribute("data-active");
    }
    const element = value === null ? undefined : this.elements.get(value);
    if (element === undefined) {
      this.button.removeAttribute("aria-activedescendant");
      return;
    }
    this.button.setAttribute("aria-activedescendant", element.id);
    if (scroll) element.scrollIntoView({ block: "nearest" });
  }

  private onKeydown(e: KeyboardEvent): void {
    if (this.button.disabled) return;
    const index = this.active === null ? -1 : this.options.findIndex((option) => option.value === this.active);
    const move = (to: number): void => {
      const next = Math.min(Math.max(to, 0), this.options.length - 1);
      this.setActive(this.options[next]?.value ?? null);
    };
    switch (e.key) {
      case "ArrowDown":
      case "ArrowUp":
        e.preventDefault();
        if (e.altKey) {
          if (e.key === "ArrowDown") this.openList();
          else this.close();
          return;
        }
        if (!this.open) this.openList();
        else move(index + (e.key === "ArrowDown" ? 1 : -1));
        return;
      case "Home":
      case "End":
        if (!this.open) return;
        e.preventDefault();
        move(e.key === "Home" ? 0 : this.options.length - 1);
        return;
      case "Enter":
        e.preventDefault();
        this.activate();
        return;
      case " ":
        // Answered on release, where a button acts on Space.
        e.preventDefault();
        return;
      case "F4":
        e.preventDefault();
        this.toggle();
        return;
      case "Escape":
        // Escape closes an open list and nothing else: the panel stays open behind it.
        if (!this.open) return;
        e.preventDefault();
        e.stopPropagation();
        this.close();
        return;
      case "Tab":
        if (this.open) this.close();
        return;
      default:
        return;
    }
  }
}
