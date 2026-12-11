/**
 * The persistent status bar: live facts with sparklines, a trend-range
 * selector, and a diagnostics panel showing what the metrics pipeline
 * costs. The DOM is built once and updated in place; a scrape touches
 * text nodes and two path attributes per fact and nothing else.
 */

import { formatBytes } from "../format.js";
import type { MetricsDiagnostics } from "./diagnostics.js";
import { gapSparkArea, gapSparkPath } from "./sparkline.js";
import { RANGES, type RangeId, type StatusFact, type StatusModel } from "./status-model.js";

export interface StatusBarHooks {
  onOpenMonitor: () => void;
  onRange: (range: RangeId) => void;
  onInterval: (seconds: number) => void;
  /** The reader asked for another attempt after polling stopped. */
  onRetry: () => void;
  /** The diagnostics panel was opened; fill it before it paints. */
  onDiagnosticsOpen: () => void;
}

/** Poll intervals the diagnostics panel offers, in seconds. */
export const POLL_INTERVALS_SEC: readonly number[] = [5, 10, 30];

interface FactNodes {
  button: HTMLButtonElement;
  label: HTMLElement;
  value: HTMLElement;
  svg: SVGSVGElement;
  area: SVGPathElement;
  line: SVGPathElement;
  name: string;
  linePath: string;
  areaPath: string;
}

const SVG_NS = "http://www.w3.org/2000/svg";

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  return node;
}

function setText(node: HTMLElement, text: string): void {
  if (node.textContent !== text) node.textContent = text;
}

function ms(value: number): string {
  return value.toFixed(1) + " ms";
}

function stage(label: string, stats: MetricsDiagnostics["fetch"]): [string, string] {
  return [label, stats.count === 0 ? "no samples" : ms(stats.last) + " last · " + ms(stats.median) + " median · " + ms(stats.max) + " max"];
}

export class StatusBar {
  private readonly factsHost = element("div", "status-facts");
  private readonly state = element("span", "status-state");
  private readonly rangeButtons = new Map<RangeId, HTMLButtonElement>();
  private readonly diagToggle = element("button", "btn-subtle status-diag-toggle");
  private readonly retryButton = element("button", "btn-subtle status-retry");
  private readonly diagPanel = element("div", "status-diag");
  private readonly diagGrid = element("dl", "fact-grid");
  private readonly intervalButtons = new Map<number, HTMLButtonElement>();
  private readonly facts = new Map<string, FactNodes>();
  private lastState: string | null = null;

  constructor(
    private readonly host: HTMLElement,
    private readonly hooks: StatusBarHooks
  ) {
    const controls = element("div", "status-controls");
    const rangeGroup = element("div", "segmented segmented-compact status-range");
    rangeGroup.setAttribute("role", "group");
    rangeGroup.setAttribute("aria-label", "Trend range");
    for (const option of RANGES) {
      const button = element("button", "");
      button.type = "button";
      button.textContent = option.label;
      button.dataset.range = option.id;
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => hooks.onRange(option.id));
      this.rangeButtons.set(option.id, button);
      rangeGroup.append(button);
    }
    this.diagToggle.type = "button";
    this.diagToggle.textContent = "Metrics";
    this.diagToggle.setAttribute("aria-expanded", "false");
    this.diagToggle.setAttribute("aria-controls", "status-diag");
    this.diagToggle.addEventListener("click", () => this.toggleDiagnostics());
    this.retryButton.type = "button";
    this.retryButton.textContent = "Retry";
    this.retryButton.setAttribute("aria-label", "Retry the metrics poll");
    this.retryButton.hidden = true;
    this.retryButton.addEventListener("click", () => hooks.onRetry());
    controls.append(this.state, this.retryButton, rangeGroup, this.diagToggle);

    this.diagPanel.id = "status-diag";
    this.diagPanel.hidden = true;
    this.diagPanel.setAttribute("role", "region");
    this.diagPanel.setAttribute("aria-label", "Metrics diagnostics");
    const diagControls = element("div", "status-diag-controls");
    const intervalLabel = element("span", "status-diag-label");
    intervalLabel.textContent = "Poll every";
    const intervalGroup = element("div", "segmented segmented-compact");
    intervalGroup.setAttribute("role", "group");
    intervalGroup.setAttribute("aria-label", "Metrics poll interval");
    for (const seconds of POLL_INTERVALS_SEC) {
      const button = element("button", "");
      button.type = "button";
      button.textContent = seconds + " s";
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => this.hooks.onInterval(seconds));
      this.intervalButtons.set(seconds, button);
      intervalGroup.append(button);
    }
    diagControls.append(intervalLabel, intervalGroup);
    this.diagPanel.append(diagControls, this.diagGrid);

    this.host.append(this.factsHost, controls, this.diagPanel);
    this.host.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !this.diagPanel.hidden) {
        event.preventDefault();
        this.closeDiagnostics(true);
      }
    });
    document.addEventListener("pointerdown", (event) => {
      if (this.diagPanel.hidden) return;
      const target = event.target;
      // An outside press keeps its own focus; only Escape returns focus.
      if (target instanceof Node && !this.host.contains(target)) this.closeDiagnostics(false);
    });
  }

  /** Elements the bar owns, for the diagnostics panel's DOM cost row. */
  nodeCount(): number {
    return this.host.querySelectorAll("*").length;
  }

  isDiagnosticsOpen(): boolean {
    return !this.diagPanel.hidden;
  }

  toggleDiagnostics(): void {
    if (this.diagPanel.hidden) {
      this.diagPanel.hidden = false;
      this.diagToggle.setAttribute("aria-expanded", "true");
      this.hooks.onDiagnosticsOpen();
    } else {
      this.closeDiagnostics();
    }
  }

  closeDiagnostics(restoreFocus = true): void {
    if (this.diagPanel.hidden) return;
    this.diagPanel.hidden = true;
    this.diagToggle.setAttribute("aria-expanded", "false");
    if (restoreFocus) this.diagToggle.focus();
  }

  update(model: StatusModel): void {
    const present = new Set<string>();
    for (const fact of model.facts) {
      present.add(fact.id);
      let nodes = this.facts.get(fact.id);
      if (nodes === undefined) {
        nodes = this.createFact(fact.id);
        this.facts.set(fact.id, nodes);
        this.factsHost.append(nodes.button);
      }
      this.applyFact(nodes, fact);
    }
    for (const [id, nodes] of this.facts) {
      if (present.has(id)) continue;
      nodes.button.remove();
      this.facts.delete(id);
    }
    setText(this.state, model.stateText);
    if (model.state !== this.lastState) {
      this.host.dataset.state = model.state;
      this.lastState = model.state;
      // Polling only stops for good on a refused key or a missing route;
      // both are worth another try when the reader asks for one.
      const stopped = model.state === "unauthorized" || model.state === "unsupported";
      this.retryButton.hidden = !stopped;
    }
    for (const [id, button] of this.rangeButtons) {
      const pressed = String(id === model.range);
      if (button.getAttribute("aria-pressed") !== pressed) button.setAttribute("aria-pressed", pressed);
    }
  }

  /** Rewrites the diagnostics rows. Only called while the panel is open. */
  updateDiagnostics(diag: MetricsDiagnostics): void {
    const seconds = Math.round(diag.intervalMs / 1000);
    for (const [option, button] of this.intervalButtons) {
      const pressed = String(option === seconds);
      if (button.getAttribute("aria-pressed") !== pressed) button.setAttribute("aria-pressed", pressed);
    }
    const rows: Array<[string, string]> = [
      ["State", diag.state],
      ["Poll interval", Math.round(diag.intervalMs / 1000) + " s"],
      ["Scrapes", diag.scrapes + " ok · " + diag.failures + " failed"],
      ["Requests finished", String(diag.finished)],
      [
        "Newest scrape",
        diag.lastScrapeAt === null
          ? "none yet"
          : new Date(diag.lastScrapeAt).toLocaleTimeString() +
            " · " +
            diag.scrapeChars.toLocaleString() +
            " chars · " +
            diag.scrapeSamples.toLocaleString() +
            " samples" +
            (diag.malformed > 0 ? " · " + diag.malformed + " unreadable lines" : "") +
            (diag.duplicates > 0 ? " · " + diag.duplicates + " duplicates" : ""),
      ],
      stage("Fetch", diag.fetch),
      stage("Parse", diag.parse),
      stage("Store update", diag.ingest),
      stage("View model + render", diag.render),
      stage("Freshness tick", diag.tick),
      [
        "Retained history",
        diag.retainedSeries +
          " series · " +
          diag.retainedSamples.toLocaleString() +
          " samples · " +
          formatBytes(diag.storeBytes) +
          (diag.goneSeries > 0 ? " · " + diag.goneSeries + " gone" : "") +
          (diag.droppedSeries > 0 ? " · " + diag.droppedSeries + " dropped" : ""),
      ],
      ["Page JS heap", diag.heapBytes === null ? "not exposed by this browser" : formatBytes(diag.heapBytes)],
      ["Status bar DOM", diag.statusBarNodes === null ? "not mounted" : diag.statusBarNodes + " elements"],
    ];
    this.diagGrid.replaceChildren();
    for (const [name, value] of rows) {
      const dt = element("dt", "");
      dt.textContent = name;
      const dd = element("dd", "");
      dd.textContent = value;
      this.diagGrid.append(dt, dd);
    }
  }

  private createFact(id: string): FactNodes {
    const button = element("button", "status-fact");
    button.type = "button";
    button.dataset.fact = id;
    const label = element("span", "status-fact-label");
    const value = element("span", "status-fact-value");
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 100 32");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("class", "spark status-spark");
    svg.setAttribute("role", "img");
    const area = document.createElementNS(SVG_NS, "path");
    area.setAttribute("class", "spark-area");
    const line = document.createElementNS(SVG_NS, "path");
    line.setAttribute("class", "spark-line");
    svg.append(area, line);
    button.append(label, value, svg);
    button.addEventListener("click", () => this.hooks.onOpenMonitor());
    return { button, label, value, svg, area, line, name: "", linePath: "", areaPath: "" };
  }

  private applyFact(nodes: FactNodes, fact: StatusFact): void {
    setText(nodes.label, fact.label);
    setText(nodes.value, fact.value);
    const name = fact.label + ": " + fact.value + ". " + fact.detail + ". " + fact.trendLabel + ". Open Monitor.";
    if (nodes.name !== name) {
      nodes.name = name;
      nodes.button.title = fact.label + ": " + fact.value + " — " + fact.detail + ". Open Monitor.";
      nodes.button.setAttribute("aria-label", name);
    }
    if (nodes.button.dataset.tone !== fact.tone) nodes.button.dataset.tone = fact.tone;
    // Points are placed by time across the selected range, so a silence
    // is as wide as it was long.
    const window = { times: fact.trendTimes, from: fact.trendFrom, to: fact.trendTo };
    const linePath = gapSparkPath(fact.trend, undefined, window);
    if (nodes.linePath !== linePath) {
      nodes.linePath = linePath;
      nodes.line.setAttribute("d", linePath);
    }
    const areaPath = gapSparkArea(fact.trend, undefined, window);
    if (nodes.areaPath !== areaPath) {
      nodes.areaPath = areaPath;
      nodes.area.setAttribute("d", areaPath);
    }
  }
}
