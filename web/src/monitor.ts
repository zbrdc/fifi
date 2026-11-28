import {
  ApiError,
  getHealth,
  getReady,
  getSystem,
  getTelemetry,
  listLogs,
  listModels,
  type ActiveRequest,
  type LogEvent,
  type Model,
  type RecentRequest,
  type SystemInfo,
  type TelemetryInfo,
} from "./api";
import { formatBytes, formatClock, formatDate, formatTokens } from "./format";
import {
  applyProbe,
  engineErrorLines,
  engineStageLine,
  liveSpeeds,
  mlxExecutionLine,
  prefixHitRate,
  refreshRecentRows,
  requestTotals,
  schedulerLines,
  settingsLines,
  sparkArea,
  sparkPath,
  systemEngineFor,
  type ActiveSnapshot,
  type PanelData,
} from "./panel";
import { InternalsView } from "./internals";
import { fixture as routingFixture } from "./internals.fixture";
import { byteRate, cpuUtilization, groupSpeed, speedSummary } from "./speed";
import { appendPoint, HISTORY_KEY, parseHistory, serialize, values, type SparkPoint } from "./sparkstore";
import { copyText, downloadText, flashCopied } from "./copy";

export type MonitorData = PanelData;
export type MonitorTab = "overview" | "requests" | "events" | "routing";
type RateGroup = "model" | "engine" | "session";
type OutcomeFilter = "all" | "ok" | "error" | "cancelled";
type LogFilter = "all" | "errors" | "engine" | "downloads";

const HISTORY_CAP = 24;

export function filterRecentRequests(
  rows: readonly RecentRequest[],
  outcome: OutcomeFilter,
  query: string
): RecentRequest[] {
  const q = query.trim().toLowerCase();
  return rows.filter((row) => {
    if (outcome !== "all" && row.outcome !== outcome) return false;
    if (q === "") return true;
    const haystack = [row.model, row.engine ?? "", row.session ?? "", row.error_code ?? ""]
      .join(" ")
      .toLowerCase();
    return haystack.includes(q);
  });
}

export function filterLogEvents(
  events: readonly LogEvent[],
  category: LogFilter,
  query: string
): LogEvent[] {
  const q = query.trim().toLowerCase();
  return events.filter((ev) => {
    const line = ev.line;
    if (category === "errors" && !/failed|error|refused|fatal/i.test(line)) return false;
    if (category === "engine" && !/\bengine\b|worker|loaded|ready|stopped|model/i.test(line)) return false;
    if (category === "downloads" && !/download|hub|snapshot|cache|blob/i.test(line)) return false;
    if (q !== "" && !line.toLowerCase().includes(q)) return false;
    return true;
  });
}

function seriesRange(series: readonly (number | null)[], unit: string, decimals = 1): string {
  const nums = series.filter((v): v is number => v !== null && Number.isFinite(v));
  if (nums.length === 0) return "no samples";
  const min = Math.min(...nums);
  const max = Math.max(...nums);
  const fmt = (n: number) => (decimals === 0 ? Math.round(n).toLocaleString() : n.toFixed(decimals));
  if (nums.length === 1) return `${fmt(min)} ${unit} (1 sample)`;
  return `${fmt(min)}–${fmt(max)} ${unit}`;
}

export class MonitorView {
  private refreshing = false;
  private paused = false;
  private data: MonitorData = {
    healthOk: false,
    readyOk: false,
    notReadyCode: null,
    models: null,
    modelsError: null,
    system: null,
    systemError: null,
    recent: null,
    recentError: null,
    active: null,
    checkedAt: 0,
  };
  private decodeHistory: (number | null)[] = [];
  private ttftHistory: (number | null)[] = [];
  private prefillHistory: (number | null)[] = [];
  private decodePoints: SparkPoint[] = [];
  private ttftPoints: SparkPoint[] = [];
  private prefillPoints: SparkPoint[] = [];
  private activeSnapshot: ActiveSnapshot = {};
  private activeSpeeds: Record<string, number> = {};
  private activeTotalPerSecond = 0;
  private readonly scroll = document.createElement("div");
  private readonly requestDrawer = document.createElement("dialog");
  private readonly routingHost = document.createElement("div");
  private readonly routingView: InternalsView;
  private activeTab: MonitorTab = "overview";
  private rateGroup: RateGroup = "model";
  private outcomeFilter: OutcomeFilter = "all";
  private requestQuery = "";
  private logFilter: LogFilter = "all";
  private logQuery = "";
  private requestKey: string | null = null;
  private telemetry: TelemetryInfo | null = null;
  private telemetryError: string | null = null;
  private logs: LogEvent[] | null = null;
  private logsError: string | null = null;
  private hostPrev: { host: SystemInfo["host"]; at: number } | null = null;
  private hostRates: { cpu: number | null; read: number | null; write: number | null } = {
    cpu: null,
    read: null,
    write: null,
  };
  private logOffset: number | null = null;

  constructor(section: HTMLElement) {
    this.scroll.className = "panel-scroll";
    this.requestDrawer.className = "side-drawer monitor-request-drawer";
    this.requestDrawer.id = "monitor-request-detail";
    this.requestDrawer.setAttribute("aria-labelledby", "monitor-request-title");
    this.requestDrawer.addEventListener("close", () => {
      const key = this.requestKey;
      this.requestKey = null;
      if (section.hidden || this.activeTab !== "requests") return;
      const trigger = Array.from(this.scroll.querySelectorAll<HTMLButtonElement>(".req-inspect"))
        .find((button) => button.dataset.request === key);
      (trigger ?? this.scroll.querySelector<HTMLButtonElement>(".monitor-refresh"))?.focus();
    });
    section.replaceChildren(this.scroll, this.requestDrawer);
    this.routingHost.className = "monitor-routing-pane";
    this.routingView = new InternalsView(this.routingHost, routingFixture);
    try {
      const stored = parseHistory(window.localStorage.getItem(HISTORY_KEY), Date.now());
      this.decodePoints = stored.decode;
      this.ttftPoints = stored.ttft;
      this.prefillPoints = stored.prefill ?? [];
      this.decodeHistory = values(stored.decode);
      this.ttftHistory = values(stored.ttft);
      this.prefillHistory = values(this.prefillPoints);
    } catch {
      // Storage unavailable (private mode, quota): history stays in memory.
    }
    this.render();
  }

  isPaused(): boolean {
    return this.paused;
  }

  async refresh(manual = false): Promise<MonitorData> {
    if (this.paused && !manual) return this.data;
    if (this.refreshing) return this.data;
    this.refreshing = true;
    try {
      return await this.sweep();
    } finally {
      this.refreshing = false;
    }
  }

  private async sweep(): Promise<MonitorData> {
    let healthOk = false;
    try {
      await getHealth(AbortSignal.timeout(4000));
      healthOk = true;
    } catch {
      healthOk = false;
    }
    let readyOk = false;
    let notReadyCode: string | null = null;
    try {
      await getReady(AbortSignal.timeout(4000));
      readyOk = true;
    } catch (err) {
      notReadyCode = err instanceof ApiError && err.code === "not_ready" ? "not_ready" : null;
    }
    let models: Model[] | null = null;
    let modelsError: string | null = null;
    let system: SystemInfo | null = null;
    let systemError: string | null = null;
    let panel: { recent: RecentRequest[] | null; recentError: string | null; active: ActiveRequest[] | null } = {
      recent: null,
      recentError: null,
      active: null,
    };

    if (healthOk) {
      await Promise.all([
        listModels(AbortSignal.timeout(4000))
          .then((res) => {
            models = res.data;
          })
          .catch((err) => {
            modelsError = err instanceof ApiError ? err.code : "network";
          }),
        getSystem(AbortSignal.timeout(4000))
          .then((res) => {
            system = res;
          })
          .catch((err) => {
            systemError = err instanceof ApiError ? err.code : "network";
          }),
        this.refreshLogs(),
        refreshRecentRows().then((res) => {
          panel = res;
        }),
        getTelemetry(AbortSignal.timeout(4000))
          .then((res) => {
            this.telemetry = res;
            this.telemetryError = null;
          })
          .catch((err) => {
            this.telemetry = null;
            this.telemetryError = err instanceof ApiError ? err.code : "network";
          }),
      ]);
    } else {
      this.logs = null;
      this.logsError = null;
      this.telemetry = null;
      this.telemetryError = null;
    }

    const host = (system as SystemInfo | null)?.host;
    this.updateHostRates(host, performance.now());

    this.data = applyProbe({
      healthOk,
      readyOk,
      notReadyCode,
      models,
      modelsError,
      system,
      systemError,
      recent: panel.recent,
      recentError: panel.recentError,
      active: panel.active,
    });

    if (this.data.active !== null) {
      const live = liveSpeeds(this.activeSnapshot, this.data.active, this.data.checkedAt);
      this.activeSnapshot = live.next;
      this.activeSpeeds = live.speeds;
      this.activeTotalPerSecond = live.totalPerSecond;
    } else {
      this.activeSnapshot = {};
      this.activeSpeeds = {};
      this.activeTotalPerSecond = 0;
    }

    if (this.data.recent !== null) {
      const speed = speedSummary(this.data.recent);
      this.decodePoints = appendPoint(this.decodePoints, this.data.checkedAt, speed.decodePerSecond);
      this.ttftPoints = appendPoint(this.ttftPoints, this.data.checkedAt, speed.firstTokenMs);
      this.prefillPoints = appendPoint(this.prefillPoints, this.data.checkedAt, speed.prefillPerSecond);
      this.decodeHistory = values(this.decodePoints).slice(-HISTORY_CAP);
      this.ttftHistory = values(this.ttftPoints).slice(-HISTORY_CAP);
      this.prefillHistory = values(this.prefillPoints).slice(-HISTORY_CAP);
      try {
        window.localStorage.setItem(
          HISTORY_KEY,
          serialize({ decode: this.decodePoints, ttft: this.ttftPoints, prefill: this.prefillPoints })
        );
      } catch {
        // Best effort.
      }
    }
    this.render();
    return this.data;
  }

  closeRequestDetail(): void {
    if (this.requestDrawer.open) this.requestDrawer.close();
  }

  setTab(tab: MonitorTab): void {
    this.activeTab = tab;
    if (tab === "routing") this.routingView.activate();
    else this.routingView.deactivate();
    this.render();
  }

  deactivate(): void {
    this.closeRequestDetail();
    this.routingView.deactivate();
  }

  private async refreshLogs(): Promise<void> {
    try {
      this.logs = (await listLogs(AbortSignal.timeout(4000))).events.slice(-200);
      this.logsError = null;
    } catch (err) {
      this.logs = null;
      this.logsError = err instanceof ApiError ? err.code : "network";
    }
  }

  private updateHostRates(host: SystemInfo["host"] | undefined, at: number): void {
    const prev = this.hostPrev;
    const before = prev?.host.proc_io;
    const after = host?.proc_io;
    const dt = at - (prev?.at ?? at);
    this.hostRates = {
      cpu: cpuUtilization(prev?.host.cpu_times, host?.cpu_times),
      read: before && after ? byteRate(before.read_bytes, after.read_bytes, dt) : null,
      write: before && after ? byteRate(before.write_bytes, after.write_bytes, dt) : null,
    };
    this.hostPrev = host ? { host, at } : null;
  }

  private section(title: string, sub?: string): { card: HTMLElement; body: HTMLElement; head: HTMLElement } {
    const card = document.createElement("section");
    card.className = "monitor-section";
    const head = document.createElement("div");
    head.className = "monitor-section-head";
    const h3 = document.createElement("h3");
    h3.textContent = title;
    head.append(h3);
    card.append(head);
    if (sub !== undefined) {
      const p = document.createElement("p");
      p.className = "sub";
      p.textContent = sub;
      card.append(p);
    }
    const body = document.createElement("div");
    card.append(body);
    return { card, body, head };
  }

  private fact(body: HTMLElement, name: string, value: string): void {
    const dt = document.createElement("dt");
    dt.textContent = name;
    const dd = document.createElement("dd");
    dd.textContent = value;
    const grid = body.querySelector("dl.fact-grid") ?? document.createElement("dl");
    if (!grid.isConnected) {
      grid.className = "fact-grid";
      body.append(grid);
    }
    grid.append(dt, dd);
  }

  private hint(body: HTMLElement, text: string): void {
    const hint = document.createElement("p");
    hint.className = "panel-hint";
    hint.textContent = text;
    body.append(hint);
  }

  private bar(body: HTMLElement, label: string, valueText: string, fraction: number | null, tone?: string): void {
    const row = document.createElement("div");
    row.className = "bar-row";
    const name = document.createElement("span");
    name.textContent = label;
    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = valueText;
    row.append(name, value);
    const track = document.createElement("div");
    track.className = "bar-track";
    if (tone !== undefined) track.dataset.tone = tone;
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-label", label);
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = fraction === null ? "0%" : Math.min(100, Math.max(0, fraction * 100)).toFixed(1) + "%";
    track.append(fill);
    body.append(row, track);
  }

  private sparkCard(
    title: string,
    currentText: string,
    series: readonly (number | null)[],
    unit: string,
    decimals = 1
  ): HTMLElement {
    const box = document.createElement("div");
    box.className = "spark-card";
    const top = document.createElement("div");
    top.className = "spark-head";
    const name = document.createElement("span");
    name.className = "spark-title";
    name.textContent = title;
    const val = document.createElement("span");
    val.className = "spark-current";
    val.textContent = currentText;
    top.append(name, val);
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 100 32");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("class", "spark");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", title + " trend");
    const area = document.createElementNS("http://www.w3.org/2000/svg", "path");
    area.setAttribute("d", sparkArea(series));
    area.setAttribute("class", "spark-area");
    const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
    line.setAttribute("d", sparkPath(series));
    line.setAttribute("class", "spark-line");
    svg.append(area, line);
    const range = document.createElement("div");
    range.className = "stat-sub";
    range.textContent = seriesRange(series, unit, decimals);
    box.append(top, svg, range);
    return box;
  }

  /** Four-column KPI grid on Overview: Throughput, Workload, GPU, Host. */
  private renderKpiGrid(): HTMLElement {
    const grid = document.createElement("div");
    grid.className = "monitor-hero monitor-kpi-grid";

    const engines = this.data.system?.engines;
    const queued = engines?.some((e) => e.queued === undefined)
      ? null
      : engines?.reduce((sum, e) => sum + (e.queued ?? 0), 0) ?? null;
    const inFlight = this.data.active;
    const recent = this.data.recent;
    const speed = recent === null ? null : speedSummary(recent);
    const totals = recent === null ? null : requestTotals(recent);

    // 1. Throughput
    const kpiSpeed = document.createElement("div");
    kpiSpeed.className = "kpi-cell";
    const hasLive = inFlight !== null && inFlight.length > 0;
    const primarySpeed = hasLive
      ? this.activeTotalPerSecond.toFixed(1) + " tok/s"
      : speed?.decodePerSecond != null
        ? speed.decodePerSecond.toFixed(1) + " tok/s"
        : "—";
    const speedSub = hasLive
      ? "Live · all requests"
      : "Decode median · finished";
    const speedDetail = speed === null
      ? "Waiting for request history"
      : `Prefill ${speed.prefillPerSecond == null ? "—" : Math.round(speed.prefillPerSecond).toLocaleString() + " tok/s"} · TTFT ${speed.firstTokenMs == null ? "—" : Math.round(speed.firstTokenMs) + " ms"}`;
    kpiSpeed.append(
      this.kpiLabel("Throughput"),
      this.kpiNum(primarySpeed),
      this.kpiMeta(speedSub),
      this.kpiMeta(speedDetail)
    );

    // 2. Workload
    const kpiWork = document.createElement("div");
    kpiWork.className = "kpi-cell";
    const activeCount = inFlight === null ? "—" : String(inFlight.length);
    const waitText = queued === null ? "— waiting" : `${queued} waiting`;
    const totalsText = totals === null
      ? "No request totals"
      : `${totals.ok} ok · ${totals.errors} err · ${totals.cancelled} stopped`;
    kpiWork.append(
      this.kpiLabel("Workload"),
      this.kpiNum(`${activeCount} in flight`),
      this.kpiMeta(waitText),
      this.kpiMeta(totalsText)
    );

    // 3. GPU (all processes)
    const kpiGpu = document.createElement("div");
    kpiGpu.className = "kpi-cell";
    const gpus = this.telemetry?.gpus ?? [];
    const memGpus = gpus.filter((g) => g.mem_used_bytes !== null && (g.mem_total_bytes ?? 0) > 0);
    const used = memGpus.reduce((s, g) => s + (g.mem_used_bytes ?? 0), 0);
    const total = memGpus.reduce((s, g) => s + (g.mem_total_bytes ?? 0), 0);
    const utilGpus = gpus.filter((g) => g.util_percent !== null);
    const load = utilGpus.length === 0
      ? null
      : utilGpus.reduce((s, g) => s + (g.util_percent ?? 0), 0) / utilGpus.length;
    kpiGpu.append(
      this.kpiLabel(gpus.length > 1 ? `GPU load (${gpus.length} cards)` : "GPU load"),
      this.kpiNum(load === null ? "—" : Math.round(load) + "%")
    );
    if (total > 0) {
      this.bar(
        kpiGpu,
        "VRAM (all procs)",
        `${formatBytes(used)} / ${formatBytes(total)}`,
        used / total,
        used / total > 0.92 ? "danger" : undefined
      );
    } else {
      kpiGpu.append(this.kpiMeta(this.telemetryError ? `Telemetry: ${this.telemetryError}` : "No GPU reported"));
    }

    // 4. Host
    const kpiHost = document.createElement("div");
    kpiHost.className = "kpi-cell";
    const host = this.data.system?.host;
    const ramUsed = typeof host?.mem_total_bytes === "number" && typeof host?.mem_available_bytes === "number"
      ? host.mem_total_bytes - host.mem_available_bytes
      : null;
    const rate = (v: number | null) => (v === null ? "—" : formatBytes(Math.round(v)) + "/s");
    const cpuText = this.hostRates.cpu === null ? "—" : Math.round(this.hostRates.cpu) + "%";
    const diskText = this.hostRates.read === null && this.hostRates.write === null
      ? "—"
      : `↓ ${rate(this.hostRates.read)} · ↑ ${rate(this.hostRates.write)}`;
    kpiHost.append(
      this.kpiLabel("Host CPU" + (host ? ` · ${host.cpu_threads}T` : "")),
      this.kpiNum(cpuText)
    );
    if (ramUsed !== null && typeof host?.mem_total_bytes === "number" && host.mem_total_bytes > 0) {
      this.bar(
        kpiHost,
        "System RAM",
        `${formatBytes(ramUsed)} / ${formatBytes(host.mem_total_bytes)}`,
        ramUsed / host.mem_total_bytes,
        ramUsed / host.mem_total_bytes > 0.92 ? "danger" : undefined
      );
    }
    kpiHost.append(this.kpiMeta(`Process disk ${diskText}`));

    grid.append(kpiSpeed, kpiWork, kpiGpu, kpiHost);
    return grid;
  }

  private kpiLabel(text: string): HTMLElement {
    const el = document.createElement("span");
    el.className = "kpi-label";
    el.textContent = text;
    return el;
  }

  private kpiNum(text: string): HTMLElement {
    const el = document.createElement("span");
    el.className = "hero-num";
    el.textContent = text;
    return el;
  }

  private kpiMeta(text: string): HTMLElement {
    const el = document.createElement("span");
    el.className = "hero-label";
    el.textContent = text;
    return el;
  }

  private renderStatusBadge(): HTMLElement {
    let serverStatus = "Checking…";
    let serverState = "offline";
    if (this.data.checkedAt !== 0) {
      serverStatus = "No answer";
      if (this.data.healthOk) {
        serverStatus = this.data.readyOk ? "Ready" : "Not ready";
        serverState = this.data.readyOk ? "ready" : "busy";
      }
    }
    const status = document.createElement("span");
    status.className = "hero-status";
    const dot = document.createElement("span");
    dot.className = "stat-dot s-" + serverState;
    dot.setAttribute("aria-hidden", "true");
    status.append(
      dot,
      document.createTextNode(serverStatus + (this.data.notReadyCode ? " · " + this.data.notReadyCode : ""))
    );
    return status;
  }

  private render(): void {
    const column = document.createElement("div");
    column.className = "panel-column monitor-column";

    const head = document.createElement("div");
    head.className = "panel-head monitor-head";
    const titleWrap = document.createElement("div");
    titleWrap.className = "monitor-title-wrap";
    const h2 = document.createElement("h2");
    h2.textContent = "Server overview";
    titleWrap.append(h2, this.renderStatusBadge());

    const live = document.createElement("span");
    live.className = "live-badge";
    live.textContent = this.data.checkedAt
      ? `${this.paused ? "Paused" : "Checked"} ${formatClock(this.data.checkedAt)}`
      : "Not checked yet";

    const pauseBtn = document.createElement("button");
    pauseBtn.type = "button";
    pauseBtn.className = "btn monitor-pause";
    pauseBtn.setAttribute("aria-pressed", String(this.paused));
    pauseBtn.textContent = this.paused ? "Resume" : "Pause";
    pauseBtn.addEventListener("click", () => {
      this.paused = !this.paused;
      this.render();
      if (!this.paused) void this.refresh(true);
    });

    const refresh = document.createElement("button");
    refresh.className = "btn monitor-refresh";
    refresh.type = "button";
    refresh.textContent = "Refresh";
    refresh.addEventListener("click", () => void this.refresh(true));

    head.append(titleWrap, live, pauseBtn, refresh);
    column.append(head);

    const recentCount = this.data.recent?.length ?? 0;
    const logCount = this.logs?.length ?? 0;
    const logErrors = (this.logs ?? []).filter((ev) => /failed|error/i.test(ev.line)).length;

    const tabs = document.createElement("div");
    tabs.className = "monitor-tabs";
    tabs.setAttribute("role", "tablist");
    tabs.setAttribute("aria-label", "Monitor sections");
    const tabDefs: Array<{ id: MonitorTab; label: string; count?: string; danger?: boolean }> = [
      { id: "overview", label: "Overview" },
      { id: "requests", label: "Requests & Rates", count: recentCount > 0 ? String(recentCount) : undefined },
      {
        id: "events",
        label: "Events",
        count: logCount > 0 ? (logErrors > 0 ? `${logCount} · ${logErrors} err` : String(logCount)) : undefined,
        danger: logErrors > 0,
      },
      { id: "routing", label: "MoE routing" },
    ];
    for (const def of tabDefs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "monitor-tab";
      btn.dataset.tab = def.id;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(this.activeTab === def.id));
      btn.textContent = def.label;
      if (def.count !== undefined) {
        const badge = document.createElement("span");
        badge.className = "tab-count" + (def.danger ? " tab-count-err" : "");
        badge.textContent = def.count;
        btn.append(badge);
      }
      btn.addEventListener("click", () => this.setTab(def.id));
      tabs.append(btn);
    }
    column.append(tabs);

    if (this.activeTab === "routing") {
      column.append(this.routingHost);
      this.scroll.replaceChildren(column);
      return;
    }

    this.appendAlerts(column);

    if (this.activeTab === "overview") {
      column.append(this.renderKpiGrid(), this.renderActiveCard());
      const ops = document.createElement("div");
      ops.className = "monitor-ops-grid";
      ops.append(this.renderEnginesCard(), this.renderHardwareAndSystem());
      column.append(ops);
    } else if (this.activeTab === "requests") {
      column.append(this.renderTrendsCard(), this.renderRatesCard(), this.renderRequestsCard());
    } else if (this.activeTab === "events") {
      column.append(this.renderLogCard());
    }

    const focused = document.activeElement;
    const focusId = focused instanceof HTMLElement ? focused.dataset.keepFocus : undefined;
    const selectionStart = focused instanceof HTMLInputElement ? focused.selectionStart : null;
    const selectionEnd = focused instanceof HTMLInputElement ? focused.selectionEnd : null;
    const requestKey = focused instanceof HTMLButtonElement ? focused.dataset.request : undefined;
    const keepRefresh = this.scroll.contains(focused) && focused?.classList.contains("monitor-refresh");
    const oldTail = this.scroll.querySelector<HTMLElement>(".log-tail");
    if (oldTail && oldTail.clientHeight > 0) {
      const atEnd = oldTail.scrollTop + oldTail.clientHeight >= oldTail.scrollHeight - 4;
      this.logOffset = atEnd ? null : oldTail.scrollTop;
    }
    const openDetails = new Set(
      Array.from(this.scroll.querySelectorAll<HTMLDetailsElement>("details[data-key][open]"), (d) => d.dataset.key)
    );
    const tableScrolls = Array.from(this.scroll.querySelectorAll<HTMLElement>(".req-table-wrap"), (w) => w.scrollLeft);

    this.scroll.replaceChildren(column);

    for (const details of Array.from(column.querySelectorAll<HTMLDetailsElement>("details[data-key]"))) {
      details.open = openDetails.has(details.dataset.key);
    }
    const newTables = Array.from(column.querySelectorAll<HTMLElement>(".req-table-wrap"));
    newTables.forEach((wrap, idx) => {
      const left = tableScrolls[idx];
      if (left !== undefined && left > 0) wrap.scrollLeft = left;
    });
    const tail = column.querySelector<HTMLElement>(".log-tail");
    if (tail) {
      tail.scrollTop = this.logOffset ?? tail.scrollHeight;
      if (focused === oldTail) tail.focus({ preventScroll: true });
    }
    if (focusId !== undefined) {
      const target = column.querySelector<HTMLElement>(`[data-keep-focus="${focusId}"]`);
      if (target) {
        target.focus({ preventScroll: true });
        if (target instanceof HTMLInputElement && selectionStart !== null && selectionEnd !== null) {
          target.setSelectionRange(selectionStart, selectionEnd);
        }
      }
    } else if (requestKey !== undefined) {
      const request = Array.from(column.querySelectorAll<HTMLButtonElement>(".req-inspect"))
        .find((button) => button.dataset.request === requestKey);
      (request ?? refresh).focus({ preventScroll: true });
    } else if (keepRefresh) {
      refresh.focus({ preventScroll: true });
    }
  }

  private appendAlerts(column: HTMLElement): void {
    if (!this.data.healthOk && this.data.checkedAt !== 0) {
      const alert = document.createElement("div");
      alert.className = "monitor-alert";
      alert.setAttribute("role", "status");
      alert.textContent = "Server not answering. Check that enginesrv is running, then select Refresh.";
      column.append(alert);
    }
    const engineErrors = (this.data.models ?? [])
      .flatMap((m) => m.engines ?? [])
      .filter((e) => e.state === "error");
    const queuedTotal = (this.data.system?.engines ?? []).reduce((sum, e) => sum + (e.queued ?? 0), 0);
    if (engineErrors.length > 0 || queuedTotal >= 4) {
      const alert = document.createElement("div");
      alert.className = "monitor-alert";
      alert.setAttribute("role", "alert");
      const parts: string[] = [];
      if (engineErrors.length > 0) {
        parts.push("Engine error: " + engineErrors.map((e) => e.id).join(", ") + ".");
      }
      if (queuedTotal >= 4) parts.push("Queue building: " + queuedTotal + " requests waiting.");
      alert.textContent = parts.join(" ");
      column.append(alert);
    }
  }

  private renderTrendsCard(): HTMLElement {
    const { card, body } = this.section(
      "Speed & latency trends",
      "Medians over finished requests in the retained ring · one sample per refresh."
    );
    if (this.data.recentError !== null) {
      this.hint(
        body,
        this.data.recentError === "unauthorized"
          ? "Enter the API key in the top bar to see speed trends."
          : "The recent-requests route failed: " + this.data.recentError
      );
      return card;
    }
    if (this.data.recent === null) {
      this.hint(body, "No answer from the server yet.");
      return card;
    }
    const speed = speedSummary(this.data.recent);
    const grid = document.createElement("div");
    grid.className = "spark-grid";
    grid.append(
      this.sparkCard(
        "Decode median",
        speed.decodePerSecond === null ? "—" : speed.decodePerSecond.toFixed(1) + " tok/s",
        this.decodeHistory,
        "tok/s",
        1
      ),
      this.sparkCard(
        "Prefill median",
        speed.prefillPerSecond === null ? "—" : Math.round(speed.prefillPerSecond).toLocaleString() + " tok/s",
        this.prefillHistory,
        "tok/s",
        0
      ),
      this.sparkCard(
        "First token (TTFT)",
        speed.firstTokenMs === null ? "—" : Math.round(speed.firstTokenMs) + " ms",
        this.ttftHistory,
        "ms",
        0
      )
    );
    body.append(grid);
    return card;
  }

  private renderRatesCard(): HTMLElement {
    const { card, body, head } = this.section(
      "Rates breakdown",
      "Medians over finished requests grouped by model, engine, or session."
    );
    const switcher = document.createElement("div");
    switcher.className = "segmented monitor-seg";
    switcher.setAttribute("role", "group");
    switcher.setAttribute("aria-label", "Group rates by");
    for (const [id, label] of [
      ["model", "By model"],
      ["engine", "By engine"],
      ["session", "By session"],
    ] as Array<[RateGroup, string]>) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.rateGroup = id;
      btn.setAttribute("aria-pressed", String(this.rateGroup === id));
      btn.textContent = label;
      btn.addEventListener("click", () => {
        this.rateGroup = id;
        this.render();
      });
      switcher.append(btn);
    }
    head.append(switcher);

    if (this.data.recent === null) {
      this.hint(
        body,
        this.data.recentError !== null
          ? "The recent-requests route failed: " + this.data.recentError
          : "No answer from the server yet."
      );
      return card;
    }
    if (this.data.recent.length === 0) {
      this.hint(body, "No finished requests yet.");
      return card;
    }

    const [kind, groups] =
      this.rateGroup === "model"
        ? (["Model", groupSpeed(this.data.recent, (row) => row.model ?? "unknown model")] as const)
        : this.rateGroup === "engine"
          ? (["Engine", groupSpeed(this.data.recent, (row) => row.engine ?? "unknown engine")] as const)
          : (["Session", groupSpeed(this.data.recent, (row) => row.session ?? "no session")] as const);

    const wrap = document.createElement("div");
    wrap.className = "req-table-wrap";
    const table = document.createElement("table");
    table.className = "req-table";
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const [label, numeric] of [
      [kind, false],
      ["Requests", true],
      ["Prefill tok/s", true],
      ["Decode tok/s", true],
      ["Queue", true],
      ["First token", true],
    ] as Array<[string, boolean]>) {
      const th = document.createElement("th");
      th.textContent = label;
      if (numeric) th.className = "num";
      headRow.append(th);
    }
    thead.append(headRow);
    const tbody = document.createElement("tbody");
    for (const g of groups) {
      const tr = document.createElement("tr");
      const name = document.createElement("td");
      name.className = "mono req-model";
      name.textContent = kind + " · " + g.key;
      tr.append(name);
      const cells = [
        String(g.total),
        g.prefillPerSecond === null ? "—" : Math.round(g.prefillPerSecond).toLocaleString() + " tok/s",
        g.decodePerSecond === null ? "—" : g.decodePerSecond.toFixed(1) + " tok/s",
        g.queueWaitMs === null ? "—" : Math.round(g.queueWaitMs) + " ms",
        g.firstTokenMs === null ? "—" : Math.round(g.firstTokenMs) + " ms",
      ];
      for (const text of cells) {
        const td = document.createElement("td");
        td.className = "num";
        td.textContent = text;
        tr.append(td);
      }
      tbody.append(tr);
    }
    table.append(thead, tbody);
    wrap.append(table);
    body.append(wrap);
    return card;
  }

  private renderLogCard(): HTMLElement {
    const { card, body, head } = this.section(
      "Server events",
      "Engine, worker, and download lifecycle · newest last."
    );
    const controls = document.createElement("div");
    controls.className = "monitor-filter-bar";

    const pills = document.createElement("div");
    pills.className = "segmented monitor-seg";
    pills.setAttribute("role", "group");
    pills.setAttribute("aria-label", "Filter event categories");
    for (const [id, label] of [
      ["all", "All"],
      ["errors", "Errors"],
      ["engine", "Engine"],
      ["downloads", "Downloads"],
    ] as Array<[LogFilter, string]>) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.logFilter = id;
      btn.setAttribute("aria-pressed", String(this.logFilter === id));
      btn.textContent = label;
      btn.addEventListener("click", () => {
        this.logFilter = id;
        this.render();
      });
      pills.append(btn);
    }

    const search = document.createElement("input");
    search.type = "search";
    search.className = "text-field monitor-filter-input";
    search.placeholder = "Filter events…";
    search.setAttribute("aria-label", "Filter server events");
    search.dataset.keepFocus = "monitor-log-filter";
    search.value = this.logQuery;
    search.addEventListener("input", () => {
      this.logQuery = search.value;
      this.render();
    });

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "btn";
    copyBtn.textContent = "Copy log";
    copyBtn.disabled = this.logs === null || this.logs.length === 0;
    copyBtn.addEventListener("click", () => {
      const filtered = filterLogEvents(this.logs ?? [], this.logFilter, this.logQuery);
      const text = filtered.map((ev) => `${formatClock(ev.ts_ms)} ${ev.line}`).join("\n");
      void copyText(text, this.scroll).then((ok) => flashCopied(copyBtn, ok));
    });

    controls.append(pills, search, copyBtn);
    head.append(controls);

    if (this.logs === null) {
      this.hint(
        body,
        this.logsError === "unauthorized"
          ? "Enter the API key in the top bar to see server events."
          : this.logsError === null
            ? "Waiting for the server."
            : "Server events unavailable (" + this.logsError + ")."
      );
      return card;
    }
    if (this.logs.length === 0) {
      this.hint(body, "No server events yet.");
      return card;
    }

    const visible = filterLogEvents(this.logs, this.logFilter, this.logQuery);
    if (visible.length === 0) {
      this.hint(body, "No events match the current filter.");
      return card;
    }

    const tail = document.createElement("div");
    tail.className = "log-tail log-tail-full";
    tail.tabIndex = 0;
    tail.setAttribute("role", "region");
    tail.setAttribute("aria-label", "Server events");
    for (const event of visible) {
      const row = document.createElement("div");
      row.className = "log-line" + (/failed|error/i.test(event.line) ? " log-bad" : "");
      const time = document.createElement("span");
      time.className = "log-time";
      time.textContent = formatClock(event.ts_ms);
      const text = document.createElement("span");
      text.textContent = event.line;
      row.append(time, text);
      tail.append(row);
    }
    body.append(tail);
    return card;
  }

  private renderHardwareAndSystem(): HTMLElement {
    const col = document.createElement("div");
    col.className = "monitor-side-stack";
    col.append(this.renderGpuCard(), this.renderSystemCard());
    return col;
  }

  private renderGpuCard(): HTMLElement {
    const { card, body } = this.section("GPUs", "GPU-wide utilisation, VRAM (all processes), temperature, and power.");
    if (this.telemetryError !== null) {
      this.hint(
        body,
        this.telemetryError === "unauthorized"
          ? "Enter the API key in the top bar to see GPU telemetry."
          : "The telemetry route failed: " + this.telemetryError
      );
      return card;
    }
    if (this.telemetry === null) {
      this.hint(body, "No answer from the server yet.");
      return card;
    }
    if (this.telemetry.gpus.length === 0) {
      this.hint(body, "No GPU data. " + (this.telemetry.error ?? "The probe returned no rows."));
      return card;
    }
    for (const gpu of this.telemetry.gpus) {
      const block = document.createElement("div");
      block.className = "model-block";
      const name = document.createElement("div");
      name.className = "mono";
      name.textContent = "GPU " + (gpu.index ?? "?") + " · " + (gpu.name ?? "unknown");
      block.append(name);
      if (gpu.util_percent !== null) {
        this.bar(block, "Utilisation", Math.round(gpu.util_percent) + "%", gpu.util_percent / 100);
      }
      if (gpu.mem_used_bytes !== null && gpu.mem_total_bytes !== null && gpu.mem_total_bytes > 0) {
        this.bar(
          block,
          "GPU VRAM (all processes)",
          formatBytes(gpu.mem_used_bytes) + " / " + formatBytes(gpu.mem_total_bytes),
          gpu.mem_used_bytes / gpu.mem_total_bytes,
          gpu.mem_used_bytes / gpu.mem_total_bytes > 0.92 ? "danger" : undefined
        );
      }
      const facts = document.createElement("div");
      facts.className = "cache-facts";
      facts.textContent =
        (gpu.temp_c === null ? "temp —" : "temp " + Math.round(gpu.temp_c) + " °C") +
        " · " +
        (gpu.power_w === null ? "power —" : "power " + Math.round(gpu.power_w) + " W");
      block.append(facts);
      body.append(block);
    }
    const tie = document.createElement("p");
    tie.className = "panel-hint";
    tie.textContent = "VRAM reflects all GPU processes; per-engine card assignment is not reported.";
    body.append(tie);
    return card;
  }

  private renderSystemCard(): HTMLElement {
    const { card, body } = this.section("Server & capabilities");
    if (this.data.systemError !== null) {
      this.hint(
        body,
        this.data.systemError === "unauthorized"
          ? "Enter the API key in the top bar to see system facts."
          : "The system route failed: " + this.data.systemError
      );
      return card;
    }
    const system: SystemInfo | null = this.data.system;
    if (system === null) {
      this.hint(body, "No answer from the server yet.");
      return card;
    }
    this.fact(body, "Version", system.version);
    this.fact(body, "Backends", system.backends_compiled.length === 0 ? "none compiled" : system.backends_compiled.join(", "));
    this.fact(body, "CPU threads", String(system.host.cpu_threads));
    const avail = system.host.mem_available_bytes;
    this.fact(
      body,
      "RAM available",
      typeof avail === "number" ? formatBytes(avail) : "unavailable (" + avail.unavailable + ")"
    );
    if (system.capabilities) {
      const caps = system.capabilities;
      const flags = [
        caps.sample_trace ? "sample trace" : null,
        caps.supervised_engines ? "supervised workers" : null,
        caps.route_trace ? "route trace" : null,
        caps.grammar_constrained ? "grammar" : null,
      ].filter((x): x is string => x !== null);
      this.fact(body, "Capabilities", flags.length > 0 ? flags.join(" · ") : "standard chat/completions");
    }
    return card;
  }

  private renderEnginesCard(): HTMLElement {
    const { card, body } = this.section(
      "Models & engines",
      "State, scheduler depth, KV cache, placement, and startup settings."
    );
    if (this.data.modelsError !== null) {
      this.hint(
        body,
        this.data.modelsError === "unauthorized"
          ? "Enter the API key in the top bar to see engines."
          : "The models route failed: " + this.data.modelsError
      );
      return card;
    }
    if (this.data.models === null) {
      this.hint(body, "No answer from the server yet.");
      return card;
    }
    if (this.data.models.length === 0) {
      this.hint(body, "No models loaded.");
      return card;
    }
    for (const model of this.data.models) this.renderModel(body, model);
    return card;
  }

  private contextLimitOf(row: ActiveRequest): number | null {
    const engines = this.data.system?.engines ?? [];
    const engine = engines.find((e) => e.id === row.engine) ?? engines.find((e) => e.model === row.model);
    return engine?.context_limit ?? null;
  }

  private activeRow(row: ActiveRequest): HTMLTableRowElement {
    const tr = document.createElement("tr");
    const phase = document.createElement("td");
    const chip = document.createElement("span");
    chip.className = "state-chip s-" + row.phase;
    chip.textContent = row.phase;
    phase.append(chip);
    const model = document.createElement("td");
    const name = document.createElement("div");
    name.textContent = row.model;
    const engineSub = document.createElement("div");
    engineSub.className = "stat-sub";
    engineSub.textContent = row.engine ?? "—";
    model.append(name, engineSub);
    const session = document.createElement("td");
    session.textContent = row.session ?? "—";
    const elapsedMs = Math.max(0, Date.now() - row.started_at_ms);
    const limit = this.contextLimitOf(row);
    const used = row.prompt_tokens + row.completion_tokens;
    const context = document.createElement("td");
    if (limit !== null && limit > 0) {
      context.className = "num";
      context.title =
        used.toLocaleString() + " of " + limit.toLocaleString() + " tokens · prompt " + row.prompt_tokens.toLocaleString();
      context.textContent = Math.round((used / limit) * 100) + "%";
    } else {
      context.textContent = "—";
    }
    tr.append(phase, model, session, context);
    const speed = this.activeSpeeds[row.request_id];
    const cells: Array<[string, boolean]> = [
      [String(row.completion_tokens), true],
      [speed === undefined ? "—" : speed.toFixed(1), true],
      [
        elapsedMs >= 60_000
          ? Math.floor(elapsedMs / 60_000) + " m " + String(Math.floor((elapsedMs % 60_000) / 1000)).padStart(2, "0") + " s"
          : (elapsedMs / 1000).toFixed(1) + " s",
        true,
      ],
    ];
    for (const [text, numeric] of cells) {
      const td = document.createElement("td");
      td.textContent = text;
      if (numeric) td.className = "num";
      tr.append(td);
    }
    return tr;
  }

  private renderActiveCard(): HTMLElement {
    const active = this.data.active ?? [];
    if (this.data.recentError === null && active.length === 0) {
      const quiet = document.createElement("div");
      quiet.className = "monitor-quiet-strip";
      const label = document.createElement("strong");
      label.textContent = "Active now";
      const msg = document.createElement("span");
      msg.textContent = "Idle — queued, prefill, and decode lanes appear here live.";
      quiet.append(label, msg);
      return quiet;
    }

    const { card, body } = this.section(
      "Active now",
      "In-flight requests from queue to finish · tok/s measured between refreshes."
    );
    if (this.data.recentError !== null && this.data.active === null) {
      this.hint(
        body,
        this.data.recentError === "unauthorized"
          ? "Enter the API key in the top bar to see active requests."
          : "The recent-requests route failed: " + this.data.recentError
      );
      return card;
    }
    const wrap = document.createElement("div");
    wrap.className = "req-table-wrap";
    const table = document.createElement("table");
    table.className = "req-table";
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const [label, numeric] of [
      ["Phase", false],
      ["Model", false],
      ["Session", false],
      ["Context", true],
      ["Out", true],
      ["tok/s", true],
      ["Elapsed", true],
    ] as Array<[string, boolean]>) {
      const th = document.createElement("th");
      th.textContent = label;
      if (numeric) th.className = "num";
      headRow.append(th);
    }
    thead.append(headRow);
    const tbody = document.createElement("tbody");
    for (const row of active) tbody.append(this.activeRow(row));
    table.append(thead, tbody);
    wrap.append(table);
    body.append(wrap);
    return card;
  }

  private renderRequestsCard(): HTMLElement {
    const { card, body, head } = this.section(
      "Recent requests",
      "Newest first · click any row to inspect full timings and expert-bank activity."
    );
    const controls = document.createElement("div");
    controls.className = "monitor-filter-bar";

    const pills = document.createElement("div");
    pills.className = "segmented monitor-seg";
    pills.setAttribute("role", "group");
    pills.setAttribute("aria-label", "Filter by outcome");
    for (const [id, label] of [
      ["all", "All"],
      ["ok", "Done"],
      ["error", "Errors"],
      ["cancelled", "Stopped"],
    ] as Array<[OutcomeFilter, string]>) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.outcomeFilter = id;
      btn.setAttribute("aria-pressed", String(this.outcomeFilter === id));
      btn.textContent = label;
      btn.addEventListener("click", () => {
        this.outcomeFilter = id;
        this.render();
      });
      pills.append(btn);
    }

    const search = document.createElement("input");
    search.type = "search";
    search.className = "text-field monitor-filter-input";
    search.placeholder = "Filter model, engine, session…";
    search.setAttribute("aria-label", "Filter recent requests");
    search.dataset.keepFocus = "monitor-req-filter";
    search.value = this.requestQuery;
    search.addEventListener("input", () => {
      this.requestQuery = search.value;
      this.render();
    });

    const exportBtn = document.createElement("button");
    exportBtn.type = "button";
    exportBtn.className = "btn";
    exportBtn.textContent = "Export JSONL";
    exportBtn.disabled = this.data.recent === null || this.data.recent.length === 0;
    exportBtn.addEventListener("click", () => {
      const rows = this.data.recent ?? [];
      downloadText("recent-requests.jsonl", rows.map((r) => JSON.stringify(r)).join("\n") + "\n", "application/json");
    });

    controls.append(pills, search, exportBtn);
    head.append(controls);

    if (this.data.recentError !== null) {
      this.hint(
        body,
        this.data.recentError === "unauthorized"
          ? "Enter the API key in the top bar to see requests."
          : "The recent-requests route failed: " + this.data.recentError
      );
      return card;
    }
    if (this.data.recent === null) {
      this.hint(body, "No answer from the server yet.");
      return card;
    }
    if (this.data.recent.length === 0) {
      this.hint(body, "No requests yet. Chat replies and API calls will appear here.");
      return card;
    }

    const filtered = filterRecentRequests(this.data.recent, this.outcomeFilter, this.requestQuery);
    if (filtered.length === 0) {
      this.hint(body, "No requests match the current filter.");
      return card;
    }

    const wrap = document.createElement("div");
    wrap.className = "req-table-wrap";
    const table = document.createElement("table");
    table.className = "req-table";
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const [label, numeric] of [
      ["Time", false],
      ["Model", false],
      ["Result", false],
      ["Prompt", true],
      ["Out", true],
      ["Queue", true],
      ["Prefill", true],
      ["First token", true],
      ["Decode", true],
    ] as Array<[string, boolean]>) {
      const th = document.createElement("th");
      th.textContent = label;
      if (numeric) th.className = "num";
      headRow.append(th);
    }
    thead.append(headRow);
    const tbody = document.createElement("tbody");
    for (const row of filtered.slice(0, 25)) {
      tbody.append(this.requestRow(row));
    }
    table.append(thead, tbody);
    wrap.append(table);
    body.append(wrap);

    const totals = requestTotals(this.data.recent);
    const foot = document.createElement("p");
    foot.className = "req-totals";
    foot.textContent =
      `Showing ${Math.min(filtered.length, 25)} of ${filtered.length} matching · ` +
      `Kept: ${totals.total} (${totals.ok} ok · ${totals.errors} errors · ${totals.cancelled} stopped) · ` +
      `${formatTokens(totals.promptTokens)} prompt (${formatTokens(totals.reusedTokens)} reused) · ` +
      `${formatTokens(totals.completionTokens)} out`;
    body.append(foot);
    return card;
  }

  private openRequestDetail(row: RecentRequest, key: string): void {
    this.requestKey = key;
    const head = document.createElement("header");
    head.className = "side-drawer-head";
    const title = document.createElement("h2");
    title.id = "monitor-request-title";
    title.textContent = "Request detail";
    const close = document.createElement("button");
    close.type = "button";
    close.className = "btn";
    close.textContent = "Close";
    close.autofocus = true;
    close.addEventListener("click", () => this.closeRequestDetail());
    head.append(title, close);
    const host = document.createElement("div");
    host.className = "monitor-detail-body";
    const dl = document.createElement("dl");
    dl.className = "fact-grid";
    const copyJson = document.createElement("button");
    copyJson.type = "button";
    copyJson.className = "btn";
    copyJson.textContent = "Copy JSON";
    copyJson.addEventListener("click", () => {
      void copyText(JSON.stringify(row, null, 2), this.requestDrawer).then((ok) => flashCopied(copyJson, ok));
    });
    host.append(dl, copyJson);
    const facts: Array<[string, string]> = [
      ["Time", row.started_at_ms === undefined ? "—" : new Date(row.started_at_ms).toLocaleString()],
      ["Model", row.model],
      ["Engine", row.engine ?? "—"],
      ["Session", row.session ?? "—"],
      ["Result", row.outcome + (row.error_code !== null ? " · " + row.error_code : "") + (row.finish_reason ? " · " + row.finish_reason : "")],
      ["HTTP status", row.status === null ? "—" : String(row.status)],
      ["Stream", row.stream ? "yes" : "no"],
      ["Prompt tokens", String(row.prompt_tokens)],
      ["Reused tokens", String(row.reused_tokens)],
      ["Output tokens", String(row.completion_tokens)],
      ["Queue wait", row.queue_wait_ms == null ? "—" : Math.round(row.queue_wait_ms) + " ms"],
      ["Prefill", row.prefill_ms == null ? "—" : Math.round(row.prefill_ms) + " ms"],
      ["First token", row.time_to_first_token_ms === null ? "—" : Math.round(row.time_to_first_token_ms) + " ms"],
      ["Decode", row.decode_tokens_per_second === null ? "—" : row.decode_tokens_per_second.toFixed(1) + " tok/s"],
    ];
    if (row.prefill_bank_passes != null) {
      const up = row.prefill_bank_upload_bytes;
      facts.push([
        "Prefill expert bank",
        `${row.prefill_bank_passes} admit passes` +
          (row.prefill_bank_misses != null ? ` · ${row.prefill_bank_misses} experts moved` : "") +
          (up != null ? ` · ${formatBytes(up)} queued for copy` : ""),
      ]);
    }
    for (const [name, value] of facts) {
      const dt = document.createElement("dt");
      dt.textContent = name;
      const dd = document.createElement("dd");
      dd.textContent = value;
      dl.append(dt, dd);
    }
    this.requestDrawer.replaceChildren(head, host);
    this.requestDrawer.showModal();
  }

  private requestRow(row: RecentRequest): HTMLTableRowElement {
    const tr = document.createElement("tr");
    tr.className = "req-row-clickable";
    const key = JSON.stringify(row);
    tr.addEventListener("click", () => this.openRequestDetail(row, key));
    const time = document.createElement("td");
    time.className = "num";
    time.textContent = row.started_at_ms === undefined ? "—" : formatClock(row.started_at_ms);
    tr.append(time);
    const model = document.createElement("td");
    model.className = "req-model";
    const inspect = document.createElement("button");
    inspect.type = "button";
    inspect.className = "req-inspect";
    inspect.textContent = row.model;
    inspect.dataset.request = key;
    inspect.setAttribute("aria-label", `Show request detail for ${row.model}`);
    inspect.setAttribute("aria-haspopup", "dialog");
    model.append(inspect);
    if (row.engine) {
      const engine = document.createElement("span");
      engine.className = "req-status";
      engine.textContent = row.engine;
      model.append(engine);
    }
    const result = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "outcome-badge o-" + row.outcome;
    badge.textContent =
      row.outcome === "ok"
        ? row.finish_reason === "length"
          ? "Max tokens"
          : "Done"
        : row.outcome === "error"
          ? "Error" + (row.error_code !== null ? " · " + row.error_code : "")
          : "Stopped";
    result.append(badge);
    if (row.status !== null && row.outcome === "error") {
      const status = document.createElement("span");
      status.className = "req-status";
      status.textContent = " HTTP " + row.status;
      result.append(status);
    }
    tr.append(model, result);
    const promptCell =
      row.reused_tokens > 0
        ? `${formatTokens(row.prompt_tokens)} (${formatTokens(row.reused_tokens)} reused)`
        : formatTokens(row.prompt_tokens);
    const cells: Array<[string, string]> = [
      [promptCell, "num"],
      [formatTokens(row.completion_tokens), "num"],
      [row.queue_wait_ms == null ? "—" : `${Math.round(row.queue_wait_ms)} ms`, "num"],
      [row.prefill_ms == null ? "—" : `${Math.round(row.prefill_ms)} ms`, "num"],
      [row.time_to_first_token_ms === null ? "—" : Math.round(row.time_to_first_token_ms) + " ms", "num"],
      [row.decode_tokens_per_second === null ? "—" : row.decode_tokens_per_second.toFixed(1) + " tok/s", "num"],
    ];
    for (const [text, cls] of cells) {
      const td = document.createElement("td");
      td.className = cls;
      td.textContent = text;
      tr.append(td);
    }
    return tr;
  }

  private renderModel(body: HTMLElement, model: Model): void {
    const block = document.createElement("div");
    block.className = "engine-card";
    const head = document.createElement("div");
    head.className = "engine-card-head";
    const name = document.createElement("div");
    name.className = "mono engine-model-name";
    name.textContent = model.id;
    const sub = document.createElement("div");
    sub.className = "stat-sub";
    sub.textContent =
      "served since " + formatDate(model.created * 1000) + (model.owned_by !== "" ? " · " + model.owned_by : "");
    head.append(name, sub);
    block.append(head);

    const engines = model.engines ?? [];
    if (engines.length === 0) {
      const none = document.createElement("div");
      none.className = "cache-facts";
      none.textContent = "no engines hold this model";
      block.append(none);
    }

    for (const engine of engines) {
      const systemEngine = systemEngineFor(this.data.system, engine.id);
      const row = document.createElement("div");
      row.className = "engine-row";
      const left = document.createElement("div");
      left.className = "engine-id-group";
      const id = document.createElement("span");
      id.className = "engine-id";
      id.textContent = engine.id;
      left.append(id);
      if (systemEngine?.family) {
        const fam = document.createElement("span");
        fam.className = "engine-tag";
        fam.textContent = systemEngine.family;
        left.append(fam);
      }
      const chip = document.createElement("span");
      chip.className = "state-chip s-" + engine.state;
      chip.textContent = engine.state;
      row.append(left, chip);
      block.append(row);

      const stage = engineStageLine(engine);
      if (stage !== null) {
        const stageLine = document.createElement("div");
        stageLine.className = "cache-facts";
        stageLine.textContent = stage;
        block.append(stageLine);
      }
      for (const line of engineErrorLines(engine)) {
        const failure = document.createElement("div");
        failure.className = "cache-facts engine-error";
        failure.textContent = line;
        block.append(failure);
      }

      const kv = document.createElement("dl");
      kv.className = "engine-kv";
      const addKv = (label: string, value: string, cls = "", title?: string) => {
        const dt = document.createElement("dt");
        dt.textContent = label;
        const dd = document.createElement("dd");
        dd.textContent = value;
        if (cls) dd.className = cls;
        if (title) dd.title = title;
        kv.append(dt, dd);
      };

      if (systemEngine !== null) {
        addKv(
          "Context",
          (systemEngine.context_limit > 0 ? formatTokens(systemEngine.context_limit) + " tokens" : "—") +
            (systemEngine.queued !== undefined ? ` · ${systemEngine.queued} queued` : "")
        );
        const execLine = mlxExecutionLine(systemEngine);
        if (execLine !== null) addKv("Execution", execLine);
        for (const sLine of schedulerLines(systemEngine)) {
          const split = sLine.indexOf(": ");
          if (split !== -1) addKv(sLine.slice(0, split), sLine.slice(split + 2));
          else addKv("Scheduler", sLine);
        }
        const placement = systemEngine.expert_placement;
        if (placement) {
          const label = {
            resident: "GPU resident",
            host_streamed: "RAM streaming",
            disk_streamed: "Disk streaming",
          }[placement.mode];
          const tiers = [
            ["VRAM bank", placement.vram_bytes],
            ["Pinned RAM store", placement.ram_bytes],
            ["Disk backing", placement.disk_bytes],
          ] as const;
          const text = [
            label,
            ...tiers.flatMap(([tier, bytes]) => (bytes === undefined ? [] : [tier + " " + formatBytes(bytes)])),
            ...(placement.slots_per_layer === undefined ? [] : [placement.slots_per_layer + " slots/layer"]),
          ].join(" · ");
          addKv(
            "Experts at load",
            text,
            "expert-placement",
            "Startup capacity. The pinned RAM store excludes staging and the disk victim cache. Backing can overlap the VRAM bank."
          );
        }
      }
      if (engine.cache !== undefined) {
        addKv(
          "KV & prefix",
          "KV " +
            formatBytes(engine.cache.kv_bytes) +
            " · hits " +
            formatTokens(engine.cache.prefix_hits) +
            " · misses " +
            formatTokens(engine.cache.prefix_misses) +
            (engine.cache.snapshot_bytes !== undefined
              ? " · snapshots " + formatBytes(engine.cache.snapshot_bytes)
              : "")
        );
      }
      if (kv.childElementCount > 0) block.append(kv);

      if (engine.cache !== undefined) {
        const rate = prefixHitRate(engine.cache);
        if (rate !== null) {
          const barHost = document.createElement("div");
          this.bar(barHost, "Prefix hit rate", Math.round(rate * 100) + "%", rate);
          block.append(barHost);
        }
      }

      if (systemEngine !== null && systemEngine.settings.length > 0) {
        const details = document.createElement("details");
        details.className = "cache-facts engine-settings";
        details.dataset.key = "settings-" + engine.id;
        const summary = document.createElement("summary");
        summary.textContent = `Startup settings (${systemEngine.settings.length})`;
        details.append(summary);
        for (const line of settingsLines(systemEngine)) {
          const setting = document.createElement("div");
          setting.textContent = line;
          details.append(setting);
        }
        block.append(details);
      }
    }
    body.append(block);
  }
}
