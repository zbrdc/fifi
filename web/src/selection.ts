/**
 * One selection for the whole shell: the engine and the request the
 * inspector is about, and the request a comparison is made against.
 *
 * DOM-free, so the rules are unit-tested without a page. Every view
 * reads and writes this one store; nothing keeps a second copy of
 * "which engine" or "which request".
 */

export interface Selection {
  /** The engine the shell is looking at; null when none is chosen. */
  engineId: string | null;
  /** The request the inspector shows; null when none is chosen. */
  requestKey: string | null;
  /** The request the inspector compares it with; null when none is chosen. */
  compareKey: string | null;
}

export type SelectionListener = (selection: Selection) => void;

const EMPTY: Selection = { engineId: null, requestKey: null, compareKey: null };

function normalize(value: string | null): string | null {
  return value === null || value === "" ? null : value;
}

export class SelectionStore {
  private state: Selection = { ...EMPTY };
  private readonly listeners = new Set<SelectionListener>();

  snapshot(): Selection {
    return { ...this.state };
  }

  /** Selects an engine. The request selection is left alone: the two are independent. */
  selectEngine(id: string | null): void {
    const next = normalize(id);
    if (next === this.state.engineId) return;
    this.state = { ...this.state, engineId: next };
    this.emit();
  }

  /** Selects the request to show. A comparison against that same request is dropped. */
  selectRequest(key: string | null): void {
    const next = normalize(key);
    if (next === this.state.requestKey) return;
    this.state = {
      ...this.state,
      requestKey: next,
      compareKey: this.state.compareKey === next ? null : this.state.compareKey,
    };
    this.emit();
  }

  /** Selects the request to compare with. A request is never compared with itself:
   * a call that names the shown request is ignored. */
  selectCompare(key: string | null): void {
    const next = normalize(key);
    if (next !== null && next === this.state.requestKey) return;
    if (next === this.state.compareKey) return;
    this.state = { ...this.state, compareKey: next };
    this.emit();
  }

  clear(): void {
    if (
      this.state.engineId === null &&
      this.state.requestKey === null &&
      this.state.compareKey === null
    ) {
      return;
    }
    this.state = { ...EMPTY };
    this.emit();
  }

  subscribe(listener: SelectionListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    const copy = this.snapshot();
    for (const listener of [...this.listeners]) listener(copy);
  }
}
