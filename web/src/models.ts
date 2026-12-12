import {
  type AddEngineRequest,
  type EngineSummary,
  type HubCache,
  type HubCacheModel,
  type HubDownloadJob,
  type HubSearchRow,
  type HubSearchSort,
  type HubTree,
  type LaunchFamilyCapabilities,
  type ResourceEstimate,
  addEngine,
  cancelHubDownload,
  getHubTree,
  getSystem,
  getTelemetry,
  listEngines,
  listHubCache,
  listHubDownloads,
  removeEngine,
  removeHubCache,
  searchHubModels,
  startHubDownload,
} from "./api.js";
import { formatBytes, formatDate, formatTokens } from "./format.js";
import { assessFit, ggufVariants, type Fit, type FitBudget } from "./model-fit.js";

const GiB = 2 ** 30;
const tierLabels: Record<Fit, string> = {
  gpu: "VRAM only",
  ram: "VRAM → RAM streaming",
  ssd: "VRAM → RAM → SSD streaming candidate",
  "disk-unknown": "SSD streaming candidate · free space unknown",
  "too-large": "Not enough SSD space",
  unknown: "Not enough data to estimate fit",
};

type ModelsTab = "discover" | "local";
type CacheFilter = "all" | "servable" | "other";

interface SearchPreset {
  label: string;
  q: string;
  format: "" | "gguf" | "exl3";
  sort: HubSearchSort | "";
}

const SEARCH_PRESETS: readonly SearchPreset[] = [
  { label: "Popular GGUF", q: "", format: "gguf", sort: "downloads" },
  { label: "Trending GGUF", q: "", format: "gguf", sort: "trendingScore" },
  { label: "Qwen3.6", q: "Qwen3.6", format: "gguf", sort: "downloads" },
  { label: "Qwen3.8", q: "Qwen3.8", format: "gguf", sort: "downloads" },
  { label: "Raon", q: "raon", format: "gguf", sort: "downloads" },
  { label: "SenseNova", q: "SenseNova", format: "gguf", sort: "downloads" },
  { label: "Inkling", q: "Inkling", format: "gguf", sort: "downloads" },
  { label: "Gemma 4", q: "gemma-4", format: "gguf", sort: "downloads" },
];

function available(bytes?: number): string {
  return bytes === undefined ? "Not reported" : formatBytes(bytes);
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, text = "", className = "",
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function button(text: string, action: (button: HTMLButtonElement) => void, label = text): HTMLButtonElement {
  const node = el("button", text, "btn");
  node.type = "button";
  node.setAttribute("aria-label", label);
  node.addEventListener("click", () => action(node));
  return node;
}

function card(title: string, description?: string): { root: HTMLElement; body: HTMLDivElement } {
  const root = el("section", "", "card models-card");
  const body = el("div");
  root.append(el("h2", title));
  if (description) root.append(el("p", description, "models-muted"));
  root.append(body);
  return { root, body };
}

function capacityStrip(budget: FitBudget | null): HTMLDListElement {
  const strip = el("dl", "", "models-capacity");
  const entries = [
    ["Free GPU VRAM (best card)", budget ? available(budget.vram) : "…"],
    ["Available RAM", budget ? available(budget.ram) : "…"],
    ["Free SSD (cache volume)", budget ? available(budget.ssd) : "…"],
  ];
  for (const [label, amount] of entries) {
    const cell = el("div", "", "models-capacity-cell");
    cell.append(el("dt", label), el("dd", amount));
    strip.append(cell);
  }
  return strip;
}

function badge(text: string, tone = ""): HTMLSpanElement {
  return el("span", text, `models-badge ${tone}`.trim());
}

function row(title: string | HTMLElement, detail: string, status?: HTMLElement): HTMLElement {
  const node = el("article", "", "models-row");
  const heading = el("h3");
  heading.append(title);
  const head = el("div", "", "models-row-head");
  head.append(heading);
  if (status) head.append(status);
  node.append(head, el("p", detail, "models-muted"));
  return node;
}

function empty(text: string): HTMLElement {
  return el("p", text, "models-empty");
}

function estimateDetails(est: ResourceEstimate): HTMLElement {
  const details = el("details", "", "models-details");
  const summary = el("summary", est.planned ? "Resource estimate" : "Resource estimate · weights only");
  const facts = el("dl", "", "models-resources");
  for (const [label, bytes] of [
    ["GPU VRAM", est.vram_bytes], ["Host RAM", est.ram_bytes], ["Disk", est.disk_bytes],
  ] as const) {
    const item = el("div");
    item.append(el("dt", label), el("dd", formatBytes(bytes)));
    facts.append(item);
  }
  details.append(summary, facts, el("p", est.basis, "models-muted"), el("p", est.mode, "models-muted"));
  return details;
}

export function statusOf(job: HubDownloadJob): string {
  switch (job.state) {
    case "downloading": {
      const parts: string[] = [];
      if (job.files_total !== undefined) parts.push(`${job.files_done ?? 0}/${job.files_total} files`);
      if (job.bytes_total !== undefined) {
        parts.push(`${formatBytes(job.bytes ?? 0)} of ${formatBytes(job.bytes_total)}`);
      } else if (job.bytes !== undefined) {
        parts.push(`${formatBytes(job.bytes)} received`);
      }
      const progress = parts.join(", ") || "Preparing download";
      return job.current_file ? `${progress} — ${job.current_file}` : progress;
    }
    case "failed":
      return job.detail ?? "failed";
    default:
      return job.state;
  }
}

export function stopQuestion(id: string, memoryHeld: boolean): string {
  return memoryHeld
    ? `Stop engine ${id}? Running jobs on it are cancelled. Its card memory is not ` +
      "returned until the server process restarts, and this server cannot load another " +
      "engine of this family before then."
    : `Stop engine ${id}? Running jobs on it are cancelled.`;
}

export function removeCacheQuestion(repo: string, bytes: number): string {
  return `Remove ${repo} from the local cache? This deletes ${formatBytes(bytes)} from disk.`;
}

export function stoppedLine(
  id: string,
  result: { memory_released: boolean; note?: string },
): string {
  return result.memory_released
    ? `Engine ${id} stopped.`
    : `Engine ${id} ${result.note ?? "stopped; card memory returns when the server process restarts"}`;
}

export function snapshotStatus(snapshot: {
  complete: boolean;
  servable: boolean;
  families: string[];
}): string {
  if (!snapshot.complete) return "incomplete: a download is unfinished or a file is missing";
  if (!snapshot.servable) return "no family of this build recognises it";
  return `serves as ${snapshot.families.join(", ")}`;
}

export function launchCapabilitiesFor(
  families: readonly string[],
  launchFamilies?: Record<string, LaunchFamilyCapabilities>,
): { contextLimit: boolean; kvDtypes: string[] } {
  if (launchFamilies === undefined) return { contextLimit: false, kvDtypes: [] };
  for (const family of families) {
    const caps = launchFamilies[family];
    if (caps !== undefined) {
      return { contextLimit: caps.context_limit, kvDtypes: caps.kv_dtypes };
    }
  }
  return { contextLimit: false, kvDtypes: [] };
}

export function buildServeRequest(
  modelDir: string,
  opts: { contextLimit?: string; kvDtype?: string; family?: string } = {},
): AddEngineRequest {
  const req: AddEngineRequest = { model_dir: modelDir.trim() };
  const fam = opts.family?.trim() ?? "";
  if (fam !== "") req.family = fam;
  const rawCtx = opts.contextLimit?.trim() ?? "";
  if (rawCtx !== "") {
    const parsed = Number(rawCtx);
    if (Number.isInteger(parsed) && parsed > 0) req.context_limit = parsed;
  }
  const kv = opts.kvDtype?.trim() ?? "";
  if (kv !== "") req.kv_dtype = kv;
  return req;
}

export function engineDetailLine(engine: EngineSummary): string {
  const ctx =
    engine.context_limit !== undefined && engine.context_limit > 0
      ? `${formatTokens(engine.context_limit)} token context`
      : "context pending";
  const origin = engine.supervised
    ? "Supervised worker (frees memory on stop)"
    : engine.runtime_added
      ? "Runtime"
      : "Server config";
  return `${engine.id} · ${ctx} · ${origin}`;
}

export function filterCachedModels(
  models: readonly HubCacheModel[],
  filter: CacheFilter,
  query: string,
): HubCacheModel[] {
  const q = query.trim().toLowerCase();
  return models.filter((model) => {
    const hasServable = model.snapshots.some((s) => s.complete && s.servable);
    if (filter === "servable" && !hasServable) return false;
    if (filter === "other" && hasServable) return false;
    if (q !== "" && !model.repo.toLowerCase().includes(q)) return false;
    return true;
  });
}

export class ModelsView {
  private readonly discovery = card("Discover on Hugging Face", "Search by model name, quant, or owner/repository, or pick a family below.");
  private readonly library = card("Local cache");
  private readonly serving = card("Running engines");
  private readonly downloadsCard = card("Downloads");
  private readonly queryInput = el("input", "", "text-field");
  private readonly format = el("select", "", "text-field");
  private readonly sortSelect = el("select", "", "text-field");
  private readonly feedback = el("p", "", "models-feedback");
  private readonly localFeedback = el("p", "", "models-feedback");
  private readonly searchStatus = el("p", "", "models-muted models-search-status");
  private readonly results = el("div", "", "models-results");
  private readonly capacity = el("div");
  private readonly downloadList = el("div", "", "models-download-list-inline");
  private readonly downloadFeedback = el("p", "", "models-feedback");
  private readonly clearFinishedButton = button("Clear finished", () => this.clearFinishedDownloads());
  private readonly tabDiscoverBtn = el("button", "Discover (Hugging Face)", "monitor-tab");
  private readonly tabLocalBtn = el("button", "Installed & Local", "monitor-tab");
  private readonly tabLocalCount = el("span", "", "tab-count");
  private readonly discoverPane = el("div", "", "models-pane");
  private readonly localPane = el("div", "", "models-pane");
  private readonly cacheFilterInput = el("input", "", "text-field monitor-filter-input");
  private readonly cacheListHost = el("div");
  private readonly localPathFamily = el("select", "", "text-field");
  private readonly clearedDownloads = new Set<number>();
  private activeTab: ModelsTab = "discover";
  private cacheFilter: CacheFilter = "all";
  private cacheQuery = "";
  private lastCache: HubCache | null = null;
  private cachedRepos = new Set<string>();
  private budgetRead: Promise<FitBudget> | null = null;
  private lastBudget: FitBudget = {};
  private launchFamilies: Record<string, LaunchFamilyCapabilities> | undefined = undefined;
  private engines: EngineSummary[] = [];
  private downloads: HubDownloadJob[] = [];
  private searchController: AbortController | null = null;
  private pollTimer: ReturnType<typeof setInterval> | null = null;
  private refreshing = false;
  private refreshAgain = false;

  private readonly hooks: { onInspectEngine?: (id: string) => void };

  constructor(section: HTMLElement, hooks: { onInspectEngine?: (id: string) => void } = {}) {
    this.hooks = hooks;
    const header = el("div", "", "panel-head models-page-head");
    header.append(
      el("h2", "Models"),
      button("Refresh", () => {
        void this.readBudget();
        void this.refresh(true);
      }, "Refresh local status"),
    );

    const hardware = card("Server capacity");
    this.capacity.replaceChildren(capacityStrip(null));
    hardware.body.append(this.capacity);

    this.feedback.setAttribute("role", "status");
    this.localFeedback.setAttribute("role", "status");
    this.searchStatus.setAttribute("role", "status");
    this.buildSearch();
    this.buildDownloads();
    this.buildLocalPane();

    this.serving.body.append(empty("Loading…"));
    this.cacheListHost.append(empty("Loading…"));

    const topBand = el("div", "", "models-top-band");
    topBand.setAttribute("aria-label", "Server capacity and active models");
    const statusGrid = el("div", "", "models-status-grid");
    statusGrid.append(hardware.root, this.serving.root);
    topBand.append(statusGrid, this.downloadsCard.root);

    const tabs = el("div", "", "monitor-tabs models-tabs");
    tabs.setAttribute("role", "tablist");
    tabs.setAttribute("aria-label", "Models workspace sections");
    this.tabDiscoverBtn.type = "button";
    this.tabDiscoverBtn.dataset.modelsTab = "discover";
    this.tabDiscoverBtn.setAttribute("role", "tab");
    this.tabDiscoverBtn.addEventListener("click", () => this.setTab("discover"));

    this.tabLocalBtn.type = "button";
    this.tabLocalBtn.dataset.modelsTab = "local";
    this.tabLocalBtn.setAttribute("role", "tab");
    this.tabLocalCount.hidden = true;
    this.tabLocalBtn.append(this.tabLocalCount);
    this.tabLocalBtn.addEventListener("click", () => this.setTab("local"));
    tabs.append(this.tabDiscoverBtn, this.tabLocalBtn);

    this.discoverPane.append(this.discovery.root);
    this.syncTabs();

    const content = el("div", "", "models-content");
    content.append(header, topBand, tabs, this.discoverPane, this.localPane);
    section.replaceChildren(content);
  }

  setTab(tab: ModelsTab): void {
    this.activeTab = tab;
    this.syncTabs();
  }

  private syncTabs(): void {
    this.tabDiscoverBtn.setAttribute("aria-selected", String(this.activeTab === "discover"));
    this.tabLocalBtn.setAttribute("aria-selected", String(this.activeTab === "local"));
    this.discoverPane.hidden = this.activeTab !== "discover";
    this.localPane.hidden = this.activeTab !== "local";
  }

  private buildDownloads(): void {
    this.downloadsCard.root.id = "models-downloads";
    this.downloadsCard.root.hidden = true;
    const tools = el("div", "", "models-download-tools-inline");
    const hint = el("p", "Clearing removes finished entries from this view only.", "models-muted");
    this.downloadFeedback.setAttribute("role", "status");
    this.clearFinishedButton.disabled = true;
    tools.append(this.clearFinishedButton, hint);
    this.downloadsCard.body.append(tools, this.downloadFeedback, this.downloadList);
  }

  closeDownloads(): void {
    // Downloads render inline; kept as a no-op hook for view switching.
  }

  private clearFinishedDownloads(): void {
    for (const job of this.downloads) {
      if (job.state !== "downloading") this.clearedDownloads.add(job.id);
    }
    this.replaceRows(this.downloadList, this.downloadRows());
    this.downloadFeedback.textContent = "Finished downloads cleared from this view.";
  }

  private downloadRows(): HTMLElement[] {
    const activeCount = this.downloads.filter((job) => job.state === "downloading").length;
    const visible = this.downloads.filter((job) => job.state === "downloading" || !this.clearedDownloads.has(job.id));
    this.clearFinishedButton.disabled = visible.length === activeCount;
    visible.sort((a, b) => Number(b.state === "downloading") - Number(a.state === "downloading") || b.id - a.id);
    this.downloadsCard.root.hidden = visible.length === 0;
    const heading = this.downloadsCard.root.querySelector("h2");
    if (heading !== null) {
      heading.textContent = activeCount > 0 ? `Downloads · ${activeCount} active` : "Downloads";
    }
    return visible.length ? visible.map((job) => this.downloadRow(job)) : [];
  }

  private buildSearch(): void {
    const form = el("form", "", "models-search");
    form.setAttribute("role", "search");
    this.queryInput.type = "search";
    this.queryInput.placeholder = "e.g. Qwen3.6, unsloth/Qwen3.6-35B-A3B-GGUF, or leave blank with a filter";
    this.queryInput.setAttribute("aria-label", "Search Hugging Face");

    this.format.setAttribute("aria-label", "Model format");
    for (const [label, value] of [["All formats", ""], ["GGUF", "gguf"], ["EXL3", "exl3"]]) {
      this.format.add(new Option(label, value));
    }

    this.sortSelect.setAttribute("aria-label", "Sort results");
    for (const [label, value] of [
      ["Sort: Most downloaded", "downloads"],
      ["Sort: Trending", "trendingScore"],
      ["Sort: Most liked", "likes"],
      ["Sort: Recently updated", "lastModified"],
      ["Sort: Hub relevance", ""],
    ]) {
      this.sortSelect.add(new Option(label, value));
    }

    const search = el("button", "Search", "btn btn-primary");
    search.type = "submit";
    form.append(this.queryInput, this.format, this.sortSelect, search);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      void this.search();
    });

    const presets = el("div", "", "models-presets");
    presets.setAttribute("aria-label", "Quick model presets");
    presets.append(el("span", "Quick browse:", "models-presets-label"));
    for (const preset of SEARCH_PRESETS) {
      const chip = el("button", preset.label, "param-chip models-preset-chip");
      chip.type = "button";
      chip.addEventListener("click", () => {
        this.queryInput.value = preset.q;
        this.format.value = preset.format;
        this.sortSelect.value = preset.sort;
        void this.search();
      });
      presets.append(chip);
    }

    this.results.append(
      empty("Search Hugging Face above or pick a quick browse preset to inspect quants and hardware fit."),
    );
    this.discovery.body.append(form, presets, this.feedback, this.searchStatus, this.results);
  }

  private buildLocalPane(): void {
    // Serve a local path outside the HF hub cache (e.g. ~/models/...).
    const localServe = el("details", "", "models-local-serve");
    localServe.dataset.key = "serve-local-path";
    const summary = el("summary", "Serve a local model path (GGUF file or directory)");
    const form = el("form", "", "models-local-form");
    const pathInput = el("input", "", "text-field");
    pathInput.type = "text";
    pathInput.required = true;
    pathInput.placeholder = "/path/to/model-dir or /path/to/model.gguf";
    pathInput.setAttribute("aria-label", "Local model path");

    this.localPathFamily.setAttribute("aria-label", "Model family (optional)");
    this.localPathFamily.add(new Option("Family: auto-detect", ""));

    const ctxInput = el("input", "", "text-field");
    ctxInput.type = "number";
    ctxInput.min = "1";
    ctxInput.placeholder = "Context limit (auto)";
    ctxInput.setAttribute("aria-label", "Context limit for local path");

    const kvSelect = el("select", "", "text-field");
    kvSelect.setAttribute("aria-label", "KV dtype for local path");
    for (const [label, value] of [["KV: auto", ""], ["q8", "q8"], ["bf16", "bf16"], ["f32", "f32"]]) {
      kvSelect.add(new Option(label, value));
    }

    const submit = el("button", "Serve path", "btn btn-primary");
    submit.type = "submit";

    form.append(pathInput, this.localPathFamily, ctxInput, kvSelect, submit);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const modelDir = pathInput.value.trim();
      if (modelDir === "") return;
      void this.act(
        submit,
        async () => {
          const req = buildServeRequest(modelDir, {
            family: this.localPathFamily.value,
            contextLimit: ctxInput.value,
            kvDtype: kvSelect.value,
          });
          const engine = await addEngine(req);
          pathInput.value = "";
          return `Started engine ${engine.id} for ${engine.model}.`;
        },
        this.localFeedback,
      );
    });
    localServe.append(summary, form);

    // Filter bar for cached snapshots
    const filterBar = el("div", "", "models-cache-toolbar");
    const pills = el("div", "", "segmented monitor-seg");
    pills.setAttribute("role", "group");
    pills.setAttribute("aria-label", "Filter cached models");
    const pillButtons: HTMLButtonElement[] = [];
    const syncPills = () => {
      for (const b of pillButtons) {
        b.setAttribute("aria-pressed", String(b.dataset.cacheFilter === this.cacheFilter));
      }
    };
    for (const [id, label] of [
      ["all", "All"],
      ["servable", "Ready to serve"],
      ["other", "Other / incomplete"],
    ] as Array<[CacheFilter, string]>) {
      const b = el("button", label);
      b.type = "button";
      b.dataset.cacheFilter = id;
      b.addEventListener("click", () => {
        this.cacheFilter = id;
        syncPills();
        if (this.lastCache !== null) this.replaceRows(this.cacheListHost, this.cacheRows(this.lastCache));
      });
      pillButtons.push(b);
      pills.append(b);
    }
    syncPills();

    this.cacheFilterInput.type = "search";
    this.cacheFilterInput.placeholder = "Filter cached repositories…";
    this.cacheFilterInput.setAttribute("aria-label", "Filter cached repositories");
    this.cacheFilterInput.addEventListener("input", () => {
      this.cacheQuery = this.cacheFilterInput.value;
      if (this.lastCache !== null) this.replaceRows(this.cacheListHost, this.cacheRows(this.lastCache));
    });
    filterBar.append(pills, this.cacheFilterInput);

    this.library.body.append(localServe, this.localFeedback, filterBar, this.cacheListHost);
    this.localPane.append(this.library.root);
  }

  private syncFamilyDropdown(): void {
    const selected = this.localPathFamily.value;
    this.localPathFamily.replaceChildren(new Option("Family: auto-detect", ""));
    const keys = Object.keys(this.launchFamilies ?? {}).sort();
    for (const fam of keys) {
      this.localPathFamily.add(new Option(fam, fam));
    }
    if (selected !== "" && keys.includes(selected)) {
      this.localPathFamily.value = selected;
    }
  }

  private readBudget(): Promise<FitBudget> {
    const signal = AbortSignal.timeout(4_000);
    const request = Promise.all([
      getSystem(signal).catch(() => undefined),
      getTelemetry(signal).catch(() => undefined),
    ]).then(([system, telemetry]) => {
      this.launchFamilies = system?.capabilities?.launch_families;
      this.syncFamilyDropdown();
      const ram = system?.host?.mem_available_bytes;
      let vram: number | undefined;
      for (const gpu of telemetry?.gpus ?? []) {
        if (gpu.mem_total_bytes == null || gpu.mem_used_bytes == null) continue;
        const free = gpu.mem_total_bytes - gpu.mem_used_bytes;
        if (free >= 0 && (vram === undefined || free > vram)) vram = free;
      }
      const ssd = typeof this.lastCache?.free_bytes === "number" ? this.lastCache.free_bytes : this.lastBudget.ssd;
      const budget: FitBudget = { vram, ram: typeof ram === "number" ? ram : undefined, ssd };
      this.lastBudget = budget;
      return budget;
    });
    this.budgetRead = request;
    void request.then((budget) => {
      if (this.budgetRead === request) this.capacity.replaceChildren(capacityStrip(budget));
    });
    return request;
  }

  async refresh(afterAction = false): Promise<void> {
    if (this.budgetRead === null) void this.readBudget();
    if (this.refreshing) {
      this.refreshAgain ||= afterAction;
      return;
    }
    this.refreshing = true;
    try {
      await Promise.all([
        this.refreshPanel(this.serving.body, listEngines(AbortSignal.timeout(4_000)), ({ engines }) => {
          this.engines = engines;
          return engines.length
            ? [this.enginesGrid(engines)]
            : [empty("No engines running.")];
        }),
        this.refreshPanel(this.downloadList, listHubDownloads(AbortSignal.timeout(4_000)), ({ downloads }) => {
          this.downloads = downloads;
          const finished = new Set(downloads.filter((job) => job.state !== "downloading").map((job) => job.id));
          for (const id of this.clearedDownloads) {
            if (!finished.has(id)) this.clearedDownloads.delete(id);
          }
          return this.downloadRows();
        }).then(async () => {
          if (this.budgetRead !== null) await this.budgetRead;
          await this.refreshPanel(
            this.cacheListHost,
            listHubCache(AbortSignal.timeout(4_000)),
            (cache) => {
              this.lastCache = cache;
              this.cachedRepos = new Set((cache.models ?? []).map((m) => m.repo));
              if (typeof cache.free_bytes === "number") {
                this.lastBudget = { ...this.lastBudget, ssd: cache.free_bytes };
                this.capacity.replaceChildren(capacityStrip(this.lastBudget));
              }
              const count = Array.isArray(cache.models) ? cache.models.length : 0;
              this.tabLocalCount.textContent = String(count);
              this.tabLocalCount.hidden = count === 0;
              return this.cacheRows(cache);
            },
          );
        }),
      ]);
    } finally {
      this.refreshing = false;
      this.schedulePoll();
      if (this.refreshAgain) {
        this.refreshAgain = false;
        void this.refresh();
      }
    }
  }

  private enginesGrid(engines: EngineSummary[]): HTMLElement {
    const grid = el("div", "", "models-engines-grid");
    for (const engine of engines) grid.append(this.engineRow(engine));
    return grid;
  }

  private async refreshPanel<T>(
    target: HTMLElement, request: Promise<T>, render: (value: T) => HTMLElement[],
  ): Promise<void> {
    try {
      const data = await request;
      const key = JSON.stringify(data);
      if (target.dataset.state === key) return;
      const rows = render(data);
      target.dataset.state = key;
      this.replaceRows(target, rows);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      if (target.dataset.state === message) return;
      target.dataset.state = message;
      target.replaceChildren(empty(message));
    }
  }

  private replaceRows(target: HTMLElement, rows: HTMLElement[]): void {
    const focus = target.contains(document.activeElement) ? document.activeElement?.getAttribute("aria-label") : null;
    const open = new Set(Array.from(target.querySelectorAll<HTMLDetailsElement>("details[data-key][open]"), (d) => d.dataset.key));
    target.replaceChildren(...rows);
    for (const details of Array.from(target.querySelectorAll<HTMLDetailsElement>("details[data-key]"))) {
      details.open = open.has(details.dataset.key);
    }
    if (focus) Array.from(target.querySelectorAll("button"))
      .find((control) => control.getAttribute("aria-label") === focus)?.focus({ preventScroll: true });
  }

  private schedulePoll(): void {
    const active = this.downloads.some((job) => job.state === "downloading")
      || this.engines.some((engine) => engine.state === "loading");
    if (active && this.pollTimer === null) {
      this.pollTimer = setInterval(() => void this.refresh(), 2_000);
    } else if (!active && this.pollTimer !== null) {
      clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
  }

  private async search(): Promise<void> {
    const query = this.queryInput.value.trim();
    const gguf = this.format.value === "gguf";
    const exl3 = this.format.value === "exl3";
    const sort = this.sortSelect.value as HubSearchSort | "";
    if (!query && !gguf && !exl3 && !sort) {
      this.searchStatus.textContent = "Enter a model name or pick a format/sort filter.";
      return;
    }
    this.searchController?.abort();
    const controller = new AbortController();
    this.searchController = controller;
    this.searchStatus.textContent = "Searching Hugging Face…";
    this.results.replaceChildren();
    try {
      const { results } = await searchHubModels(
        query,
        { gguf, exl3, sort },
        AbortSignal.any([controller.signal, AbortSignal.timeout(8_000)]),
      );
      if (controller.signal.aborted) return;
      this.searchStatus.textContent = results.length
        ? `${results.length} ${results.length === 1 ? "result" : "results"}`
        : "No models match your search.";
      this.results.replaceChildren(...results.map((model, index) => this.resultRow(model, index)));
    } catch (err) {
      if (!controller.signal.aborted) {
        this.searchStatus.textContent = err instanceof Error ? err.message : "Search failed.";
      }
    }
  }

  private resultRow(model: HubSearchRow, index: number): HTMLElement {
    const link = el("a", model.id);
    const repoPath = model.id.split("/").map(encodeURIComponent).join("/");
    link.href = `https://huggingface.co/${repoPath}`;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const updated = Date.parse(model.last_modified ?? "");
    const stats = [
      model.pipeline_tag,
      `${formatTokens(model.downloads)} downloads`,
      `${formatTokens(model.likes)} likes`,
      Number.isFinite(updated) ? `Updated ${formatDate(updated)}` : "",
    ].filter(Boolean).join(" · ");

    const statusWrap = el("div", "", "models-result-badges");
    if (this.cachedRepos.has(model.id)) statusWrap.append(badge("Cached", "models-ready"));
    if (this.downloads.some((job) => job.repo === model.id && job.state === "downloading")) {
      statusWrap.append(badge("Downloading", "models-warning"));
    }
    if (model.gated) statusWrap.append(badge("Access required", "models-warning"));

    const node = row(link, stats, statusWrap.childElementCount > 0 ? statusWrap : undefined);
    node.classList.add("models-result");

    if (model.tags && model.tags.length > 0) {
      const tagRow = el("div", "", "models-tags");
      for (const tag of model.tags.slice(0, 6)) {
        tagRow.append(el("span", tag, "models-tag"));
      }
      node.append(tagRow);
    }

    if (model.gated) {
      node.append(el("p", "Request access on Hugging Face and download with the HF CLI.", "models-muted"));
      return node;
    }

    const content = el("div", "", "models-fit");
    content.id = `models-fit-${index}`;
    content.hidden = true;
    const download = button("Download full revision", (control) => void this.act(control, async () => {
      if (this.downloads.some((job) => job.repo === model.id && job.state === "downloading")) {
        return `${model.id} is already downloading.`;
      }
      const { id } = await startHubDownload(model.id);
      this.clearedDownloads.delete(id);
      return `Download started for ${model.id}.`;
    }, this.feedback, () => {
      this.downloadsCard.root.hidden = false;
    }), `Download full revision for ${model.id}`);
    const compare = button("Inspect quants & fit", (control) => {
      content.hidden = !content.hidden;
      control.setAttribute("aria-expanded", String(!content.hidden));
      if (content.hidden || content.childElementCount) return;
      void this.compareModel(content, model.id, (tree) => {
        download.textContent = `Download full revision · ${formatBytes(tree.total_bytes)}`;
      });
    });
    compare.setAttribute("aria-controls", content.id);
    compare.setAttribute("aria-expanded", "false");
    const actions = el("div", "", "models-actions");
    actions.append(compare, download);
    node.append(actions, content);
    return node;
  }

  private async compareModel(
    content: HTMLElement, repo: string, onLoaded: (tree: HubTree) => void,
  ): Promise<void> {
    const status = el("p", "Checking model files and server memory…", "models-muted");
    status.setAttribute("role", "status");
    content.append(status);
    try {
      const signal = AbortSignal.timeout(22_000);
      const [tree, budget] = await Promise.all([getHubTree(repo, signal), this.readBudget()]);
      onLoaded(tree);
      content.replaceChildren(this.fitPanel(repo, tree, budget));
    } catch (err) {
      status.textContent = err instanceof Error ? err.message : "Could not load model files.";
      content.append(button("Retry comparison", () => {
        content.replaceChildren();
        void this.compareModel(content, repo, onLoaded);
      }));
    }
  }

  private fitPanel(repo: string, tree: HubTree, budget: FitBudget): HTMLElement {
    const panel = el("div", "", "models-fit-content");
    const disk = el("input", "", "text-field");
    disk.type = "number";
    disk.min = "0";
    disk.step = "any";
    if (budget.ssd !== undefined) {
      disk.value = (budget.ssd / GiB).toFixed(1);
    } else {
      disk.placeholder = "e.g. 64";
    }
    const diskLabel = el("label", "Free SSD space (GiB)");
    diskLabel.append(disk);
    const targets = el("div", "", "models-fit-targets");
    targets.append(
      el("span", `${available(budget.vram)} free GPU VRAM (best single GPU)`),
      el("span", `${available(budget.ram)} available RAM`),
      diskLabel,
    );
    const variants = ggufVariants(tree.files);
    const hasGguf = tree.files.some((file) => /\.gguf$/i.test(file.path));
    if (!hasGguf && tree.estimate.vram_bytes > 0) {
      variants.push({ name: "Checkpoint weights", files: [], bytes: tree.estimate.vram_bytes });
    }
    const estimates = el("div");
    const downloadNote = el("p", "", "models-muted");
    const render = (): void => {
      const ssd = disk.validity.valid && Number.isFinite(disk.valueAsNumber)
        ? disk.valueAsNumber * GiB
        : budget.ssd;
      const fits = variants.map((variant) => ({ ...variant, fit: assessFit(variant.bytes, { ...budget, ssd }) }));
      const largestFirst = fits.slice().reverse();
      const pick = largestFirst.find((variant) => variant.fit === "gpu")
        ?? largestFirst.find((variant) => variant.fit === "ram");
      const rows = fits.map((variant) => {
        const item = el("div", "", "models-fit-option");
        const heading = el("div", "", "models-fit-row");
        const name = el("strong", variant.name);
        const size = el("span", formatBytes(variant.bytes), "models-fit-size");
        heading.append(name, size, badge(tierLabels[variant.fit], variant === pick ? "models-ready" : ""));
        if (variant.files.length > 0) {
          const dlQuant = button(
            "Download",
            (control) => void this.act(
              control,
              async () => {
                if (this.downloads.some((job) => job.repo === repo && job.state === "downloading")) {
                  return `${repo} is already downloading.`;
                }
                const { id } = await startHubDownload(repo, undefined, variant.files);
                this.clearedDownloads.delete(id);
                return `Download started for ${repo} (${variant.name}, ${formatBytes(variant.bytes)}).`;
              },
              this.feedback,
              () => {
                this.downloadsCard.root.hidden = false;
              },
            ),
            `Download ${variant.name} for ${repo}`,
          );
          dlQuant.classList.add(variant === pick ? "btn-primary" : "btn-sm");
          heading.append(dlQuant);
        }
        item.append(heading);
        if (variant === pick) item.append(badge("Recommended starting point", "models-ready"));
        item.append(el("p", `Target ${formatBytes(Math.ceil(variant.bytes / 0.85))} free VRAM or available RAM.`, "models-muted"));
        if (variant.files.length) item.append(this.quantFiles(repo, tree.commit, variant.files));
        return item;
      });
      estimates.replaceChildren(...(rows.length ? rows : [empty("No complete weight variant found in this revision.")]));
      const total = formatBytes(tree.total_bytes);
      downloadNote.textContent = ssd !== undefined && ssd < tree.total_bytes
        ? `Full revision: ${total} (exceeds free space). Download a single quant above instead.`
        : `Full revision: ${total}. Downloading a single quant above fetches only its shards plus config and tokenizer files.`;
    };
    panel.append(
      targets,
      el("p", "Weights-only estimates leave 15% memory headroom. Fifi checks backend support, context, and KV cache at load time.", "models-muted"),
      estimates,
      downloadNote,
    );
    disk.addEventListener("input", render);
    render();
    return panel;
  }

  private quantFiles(repo: string, commit: string, files: string[]): HTMLElement {
    const details = el("details", "", "models-details");
    const revision = /^[a-f\d]{40}$/i.test(commit) ? commit : undefined;
    if (!revision) {
      details.append(el("summary", "Show filenames"));
      for (const file of files) details.append(el("code", file));
      return details;
    }
    details.append(el("summary", files.length === 1 ? "Open exact GGUF file on Hugging Face" : `Open all ${files.length} shard links on Hugging Face`));
    const repoPath = repo.split("/").map(encodeURIComponent).join("/");
    for (const file of files) {
      const link = el("a", file);
      link.href = `https://huggingface.co/${repoPath}/blob/${revision}/${file.split("/").map(encodeURIComponent).join("/")}`;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      details.append(link);
    }
    return details;
  }

  private downloadRow(job: HubDownloadJob): HTMLElement {
    const states = { downloading: "Downloading", done: "Complete", failed: "Failed", cancelled: "Cancelled" };
    const detail = job.state === "downloading" || job.state === "failed" ? statusOf(job) : `Revision: ${job.revision}`;
    const node = row(job.repo, detail, badge(states[job.state], job.state === "done" ? "models-ready" : ""));
    if (job.state === "downloading") {
      const progress = el("progress");
      progress.setAttribute("aria-label", `Download progress for ${job.repo}`);
      if (job.bytes_total && job.bytes !== undefined) {
        progress.max = job.bytes_total;
        progress.value = job.bytes;
      }
      node.append(progress, button("Cancel", (control) => void this.act(control, async () => {
        await cancelHubDownload(job.id);
        return `Cancellation requested for ${job.repo}.`;
      }, this.downloadFeedback), `Cancel download of ${job.repo}`));
    }
    if (job.estimate) {
      const estimate = estimateDetails(job.estimate);
      estimate.dataset.key = String(job.id);
      node.append(estimate);
    }
    return node;
  }

  private cacheRows(cache: HubCache): HTMLElement[] {
    if (!Array.isArray(cache.models)) {
      return [empty((cache as { error?: string }).error ?? "Cache scan failed.")];
    }
    const locationText = typeof cache.free_bytes === "number"
      ? `${cache.hub_dir} (${formatBytes(cache.free_bytes)} free)`
      : cache.hub_dir;
    const location = el("details", "", "models-details models-cache-location");
    location.dataset.key = "cache-path";
    location.append(el("summary", "Cache location"), el("code", locationText, "mono"));

    if (!cache.models.length) {
      return [empty("No models cached yet. Download one from Discover or use Serve a local model path above."), location];
    }
    const filtered = filterCachedModels(cache.models, this.cacheFilter, this.cacheQuery);
    if (!filtered.length) {
      return [empty("No cached models match the current filter."), location];
    }
    const items = filtered.map((model) => {
      const activeEngine = this.engines.find(
        (eng) =>
          eng.state !== "stopped" &&
          model.snapshots.some(
            (snap) => eng.model_dir === snap.path || eng.model_dir.startsWith(snap.path + "/"),
          ),
      );
      const isDownloading = this.downloads.some(
        (job) => job.repo === model.repo && job.state === "downloading",
      );
      const removeBtn = button(
        "Remove",
        (control) => {
          if (!window.confirm(removeCacheQuestion(model.repo, model.bytes))) return;
          void this.act(
            control,
            async () => {
              const res = await removeHubCache(model.repo);
              return `Removed ${res.repo} from local cache (freed ${formatBytes(res.freed_bytes)}).`;
            },
            this.localFeedback,
            () => {
              void this.readBudget();
            },
          );
        },
        `Remove ${model.repo} from local cache`,
      );
      removeBtn.classList.add("btn-danger");
      if (activeEngine) {
        removeBtn.disabled = true;
        removeBtn.title = `In use by engine ${activeEngine.id}; stop it before removing.`;
      } else if (isDownloading) {
        removeBtn.disabled = true;
        removeBtn.title = "Download in progress; cancel it before removing.";
      }
      const headStatus = el("div", "", "models-result-badges");
      if (activeEngine) headStatus.append(badge(`Serving (${activeEngine.id})`, "models-ready"));
      headStatus.append(removeBtn);

      const node = row(model.repo, `${formatBytes(model.bytes)} on disk`, headStatus);
      for (const snapshot of model.snapshots) {
        const item = el("div", "", "models-snapshot");
        const refs = model.refs.filter((ref) => ref.commit === snapshot.commit).map((ref) => ref.name);
        const revision = el("code", [...refs, snapshot.commit.slice(0, 8)].join(" · "), "mono");
        revision.title = snapshot.commit;
        let state = "Incomplete";
        if (snapshot.complete) state = snapshot.servable ? "Ready to serve" : "Unsupported";
        item.append(
          revision,
          badge(state, snapshot.complete && snapshot.servable ? "models-ready" : "models-warning"),
          el("p", snapshotStatus(snapshot), "models-muted"),
        );
        if (snapshot.gguf.length > 0) {
          item.append(el("p", `GGUF: ${snapshot.gguf.join(", ")}`, "models-muted mono"));
        }
        if (snapshot.complete && snapshot.servable) {
          const caps = launchCapabilitiesFor(snapshot.families, this.launchFamilies);
          let ctxInput: HTMLInputElement | null = null;
          let kvSelect: HTMLSelectElement | null = null;
          const serveRow = el("div", "", "models-actions");
          const serveBtn = button("Serve", (control) => void this.act(control, async () => {
            const req = buildServeRequest(snapshot.path, {
              contextLimit: ctxInput?.value,
              kvDtype: kvSelect?.value,
            });
            const engine = await addEngine(req);
            return `Started engine ${engine.id} for ${engine.model}. See Running engines above.`;
          }, this.localFeedback), `Serve ${model.repo} at ${snapshot.commit.slice(0, 8)}`);
          serveBtn.classList.add("btn-primary");
          serveRow.append(serveBtn);
          item.append(serveRow);
          if (caps.contextLimit || caps.kvDtypes.length > 0) {
            const launchOpts = el("details", "", "models-details models-launch-opts");
            launchOpts.dataset.key = "launch-" + snapshot.path;
            const optsGrid = el("div", "", "models-launch-grid");
            if (caps.contextLimit) {
              ctxInput = el("input", "", "text-field");
              ctxInput.type = "number";
              ctxInput.min = "1";
              ctxInput.placeholder = "auto";
              ctxInput.setAttribute("aria-label", `Context limit for ${model.repo}`);
              const ctxLabel = el("label", "Context limit");
              ctxLabel.append(ctxInput);
              optsGrid.append(ctxLabel);
            }
            if (caps.kvDtypes.length > 0) {
              kvSelect = el("select", "", "text-field");
              kvSelect.setAttribute("aria-label", `KV dtype for ${model.repo}`);
              kvSelect.add(new Option("KV: auto", ""));
              for (const dtype of caps.kvDtypes) kvSelect.add(new Option(dtype, dtype));
              const kvLabel = el("label", "KV dtype");
              kvLabel.append(kvSelect);
              optsGrid.append(kvLabel);
            }
            launchOpts.append(el("summary", "Launch options"), optsGrid);
            item.append(launchOpts);
          }
        }
        if (snapshot.estimate) {
          const estimate = estimateDetails(snapshot.estimate);
          estimate.dataset.key = snapshot.path;
          item.append(estimate);
        }
        node.append(item);
      }
      return node;
    });
    return [...items, location];
  }

  private engineRow(engine: EngineSummary): HTMLElement {
    const label = { loading: "Loading", ready: "Ready", busy: "Busy", error: "Error", stopped: "Stopped", "native-failed": "Failed" }[engine.state];
    const node = row(
      engine.model,
      engineDetailLine(engine),
      badge(label, engine.state === "ready" ? "models-ready" : ""),
    );
    node.classList.add("models-engine-item");
    if (engine.error ?? engine.load_stage) {
      node.append(el("p", engine.error?.message ?? engine.load_stage, "models-muted"));
    }
    if (this.hooks.onInspectEngine !== undefined) {
      node.append(
        button("Inspect", () => this.hooks.onInspectEngine?.(engine.id), `Show engine ${engine.id} in the inspector`)
      );
    }
    if (engine.runtime_added && engine.state !== "stopped") {
      node.append(button("Stop", (control) => {
        if (!window.confirm(stopQuestion(engine.id, engine.memory_held_until_restart))) return;
        void this.act(control, async () => stoppedLine(engine.id, await removeEngine(engine.id)));
      }, `Stop engine ${engine.id}`));
    }
    return node;
  }

  private async act(
    control: HTMLButtonElement, run: () => Promise<string>, feedback = this.feedback,
    onSuccess?: () => void,
  ): Promise<void> {
    control.disabled = true;
    feedback.textContent = "Working…";
    try {
      feedback.textContent = await run();
      onSuccess?.();
      await this.refresh(true);
    } catch (err) {
      feedback.textContent = err instanceof Error ? err.message : String(err);
    } finally {
      control.disabled = false;
    }
  }
}
