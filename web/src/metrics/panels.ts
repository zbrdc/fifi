/**
 * The Monitor's metrics tab: the status bar's facts and the engine
 * groups, each with its trend over the selected range. Every figure
 * comes from the status model, so this module only draws: a family the
 * server does not publish has no card, and a fact that cannot be
 * trusted reads "—" with the reason in its tooltip.
 */

import { gapSparkArea, gapSparkPath } from "./sparkline.js";
import { buildEngineGroups, buildStatusModel, type EngineGroup, type StatusFact, type StatusInput } from "./status-model.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  return node;
}

function card(fact: StatusFact): HTMLElement {
  const box = element("div", "spark-card");
  box.title = fact.detail;
  const head = element("div", "spark-head");
  const name = element("span", "spark-title");
  name.textContent = fact.label;
  const value = element("span", "spark-current");
  value.textContent = fact.value;
  head.append(name, value);
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 100 32");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("class", "spark");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", fact.trendLabel);
  const window = { times: fact.trendTimes, from: fact.trendFrom, to: fact.trendTo };
  const area = document.createElementNS(SVG_NS, "path");
  area.setAttribute("d", gapSparkArea(fact.trend, undefined, window));
  area.setAttribute("class", "spark-area");
  const line = document.createElementNS(SVG_NS, "path");
  line.setAttribute("d", gapSparkPath(fact.trend, undefined, window));
  line.setAttribute("class", "spark-line");
  svg.append(area, line);
  box.append(head, svg);
  if (fact.tone === "warn") box.classList.add("spark-card-warn");
  return box;
}

function section(group: EngineGroup): HTMLElement {
  const block = element("section", "metrics-group");
  const title = element("h3", "metrics-group-title");
  title.textContent = group.title;
  const grid = element("div", "spark-grid");
  for (const fact of group.facts) grid.append(card(fact));
  block.append(title, grid);
  return block;
}

/** Draws the tab's groups into `host`, replacing what was there. */
export function renderMetricsPanels(host: HTMLElement, input: StatusInput): void {
  const model = buildStatusModel(input);
  const groups: EngineGroup[] = [{ id: "serving", title: "Serving", facts: model.facts }, ...buildEngineGroups(input)];
  const shown = groups.filter((group) => group.facts.length > 0);
  host.replaceChildren();
  if (model.state !== "live") {
    const state = element("p", "panel-hint");
    state.textContent = model.stateText;
    host.append(state);
  }
  if (shown.length === 0) {
    const empty = element("p", "panel-hint");
    empty.textContent = "This server publishes none of the families this tab reads.";
    host.append(empty);
    return;
  }
  for (const group of shown) host.append(section(group));
}
