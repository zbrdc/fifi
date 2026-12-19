export interface QueueJob {
  job_id: string;
  submitter: string;
  profile: string;
  source_revision: string;
  snapshot_hash: string;
  state: string;
  attempt: number;
  runner_id: string | null;
  local_job_id: string | null;
  reason_code: string;
  priority_class: string;
  depends_on: string[];
  max_sec: number | null;
  wait_sec: number | null;
  has_receipt: boolean;
  log_available: boolean;
  cancel_requested: boolean;
  heartbeat_at: number | null;
  created_at: number;
  updated_at: number;
}

export interface QueueRunner {
  runner_id: string;
  status: string;
  alive: boolean;
  heartbeat_age_sec: number;
  started_at: number;
  heartbeat_at: number;
}

export interface QueueEvent {
  seq: number;
  job_id: string;
  attempt: number;
  event_type: string;
  reason_code: string;
  created_at: number;
}

const TERMINAL_STATES = new Set(["completed", "failed", "canceled", "outcome_unknown"]);

export function canCancel(job: Pick<QueueJob, "state" | "cancel_requested">): boolean {
  return !TERMINAL_STATES.has(job.state) && !job.cancel_requested;
}

export function sortJobsForBoard(jobs: readonly QueueJob[]): QueueJob[] {
  const rank = (state: string): number => {
    if (state === "running" || state === "runner_accepted") return 0;
    if (state === "dispatched" || state === "blocked") return 1;
    if (state === "queued" || state === "accepted") return 2;
    return 3;
  };
  return [...jobs].sort((a, b) => rank(a.state) - rank(b.state) || b.updated_at - a.updated_at || a.job_id.localeCompare(b.job_id));
}

export function parseSseFrame(frame: string): { id: number | null; event: string; data: string } | null {
  let id: number | null = null;
  let event = "message";
  const dataLines: string[] = [];
  for (const line of frame.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("id:")) {
      const raw = line.slice(3).trim();
      if (/^[0-9]+$/.test(raw)) id = Number(raw);
    } else if (line.startsWith("event:")) {
      event = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }
  if (dataLines.length === 0) return null;
  return { id, event, data: dataLines.join("\n") };
}

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`missing element #${id}`);
  return node as T;
}

function mountQueueDashboard(): void {
  const baseInput = el<HTMLInputElement>("api-base");
  const tokenInput = el<HTMLInputElement>("api-token");
  const connectBtn = el<HTMLButtonElement>("connect-btn");
  const statusLine = el<HTMLSpanElement>("status-line");
  const runnersEl = el<HTMLDivElement>("runners");
  const jobsBody = el<HTMLTableSectionElement>("jobs-body");
  const detailEl = el<HTMLPreElement>("job-detail");
  const logsEl = el<HTMLPreElement>("job-logs");
  const eventsEl = el<HTMLPreElement>("events-log");

  let selectedJob: string | null = null;
  let lastEventId = 0;
  let streamAbort: AbortController | null = null;
  let eventLines: string[] = [];

  const authHeaders = (): Record<string, string> => ({
    Authorization: `Bearer ${tokenInput.value.trim()}`,
  });

  const apiBase = (): string => baseInput.value.trim().replace(/\/+$/, "");

  const fetchJson = async (path: string, init?: RequestInit): Promise<Record<string, unknown>> => {
    const resp = await fetch(`${apiBase()}${path}`, {
      ...init,
      headers: { ...authHeaders(), ...(init?.headers ?? {}) },
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${path}`);
    return (await resp.json()) as Record<string, unknown>;
  };

  const loadJobDetail = async (jobId: string): Promise<void> => {
    selectedJob = jobId;
    const [detail, logs] = await Promise.all([
      fetchJson(`/v1/queue/jobs/${encodeURIComponent(jobId)}`),
      fetchJson(`/v1/queue/jobs/${encodeURIComponent(jobId)}/logs`),
    ]);
    detailEl.textContent = JSON.stringify(detail.job ?? detail, null, 2);
    logsEl.textContent = String(logs.data ?? "");
  };

  const renderJobs = (jobs: QueueJob[]): void => {
    jobsBody.replaceChildren();
    for (const job of sortJobsForBoard(jobs)) {
      const tr = document.createElement("tr");
      const cols = [
        job.job_id,
        job.state,
        job.profile,
        job.priority_class,
        job.depends_on.length ? job.depends_on.join(", ") : "-",
        job.reason_code || "-",
      ];
      for (const text of cols) {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      }
      const actions = document.createElement("td");
      const viewBtn = document.createElement("button");
      viewBtn.type = "button";
      viewBtn.textContent = "Inspect";
      viewBtn.addEventListener("click", () => void loadJobDetail(job.job_id));
      actions.appendChild(viewBtn);
      if (canCancel(job)) {
        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.className = "danger";
        cancelBtn.textContent = "Cancel";
        cancelBtn.addEventListener("click", () => {
          void fetchJson(`/v1/queue/jobs/${encodeURIComponent(job.job_id)}/cancel`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ reason: "dashboard_cancel" }),
          }).then(() => refresh());
        });
        actions.appendChild(cancelBtn);
      }
      tr.appendChild(actions);
      jobsBody.appendChild(tr);
    }
  };

  const refresh = async (): Promise<void> => {
    const [jobsData, runnersData] = await Promise.all([
      fetchJson("/v1/queue/jobs"),
      fetchJson("/v1/queue/runners"),
    ]);
    const runners = (runnersData.runners as QueueRunner[] | undefined) ?? [];
    runnersEl.textContent = runners.length
      ? runners.map((r) => `${r.runner_id} (${r.status}, alive=${r.alive}, hb=${r.heartbeat_age_sec}s)`).join(" | ")
      : "No runner registered";
    renderJobs((jobsData.jobs as QueueJob[] | undefined) ?? []);
    if (selectedJob) void loadJobDetail(selectedJob);
  };

  const startSse = async (): Promise<void> => {
    streamAbort?.abort();
    const ctrl = new AbortController();
    streamAbort = ctrl;
    const headers: Record<string, string> = authHeaders();
    if (lastEventId > 0) headers["Last-Event-ID"] = String(lastEventId);
    const resp = await fetch(`${apiBase()}/v1/queue/events`, { headers, signal: ctrl.signal });
    if (!resp.ok || !resp.body) throw new Error(`SSE HTTP ${resp.status}`);
    statusLine.textContent = `Connected (after_seq=${lastEventId})`;
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (!ctrl.signal.aborted) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() ?? "";
      for (const part of parts) {
        const parsed = parseSseFrame(part);
        if (!parsed) continue;
        if (parsed.id !== null) lastEventId = parsed.id;
        eventLines.unshift(`#${parsed.id ?? "?"} ${parsed.event} ${parsed.data}`);
        eventLines = eventLines.slice(0, 60);
        eventsEl.textContent = eventLines.join("\n");
        void refresh();
      }
    }
  };

  connectBtn.addEventListener("click", () => {
    if (!tokenInput.value.trim()) {
      statusLine.textContent = "Bearer token required";
      return;
    }
    statusLine.textContent = "Connecting...";
    void refresh()
      .then(() => startSse())
      .catch((err: unknown) => {
        statusLine.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
      });
  });
}

if (typeof document !== "undefined" && document.getElementById("jobs-body")) {
  mountQueueDashboard();
}
