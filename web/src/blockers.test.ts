import { strictEqual } from "node:assert";
import { test } from "node:test";
import {
  bannerText, buildViewModel, capacityLines, createLoadGuard, degradedSources, describeEntity, formatAge,
  formatChain, parseSseFrame, safeIssueHref,
  type BlockerEntity, type BlockerPayload, type BlockerSource,
} from "./blockers.js";

const source = (o: Partial<BlockerSource> = {}): BlockerSource => ({ available: true, captured_at: 1000,
  observation_age_sec: 5, stale: false, uncertainty: "none", provenance: "/v1/queue/host", ...o });
const entity = (o: Partial<BlockerEntity> = {}): BlockerEntity => ({
  entity_key: "durable:j1", durable_job_id: "j1", attempts: [
    { attempt: 1, state: "queued", local_job_id: "fq-1-a1", reason_code: "", heartbeat_at: null, updated_at: 1000 },
    { attempt: 2, state: "running", local_job_id: "fq-1-a2", reason_code: "", heartbeat_at: 1000, updated_at: 1000 }],
  coordinator_job_id: "fq-1-a2", issue_id: 307, lane: "issue-fix-307", gate_stage: "review",
  decision_id: "d1", reservation: null, observed_at: 1000,
  cache: { requested: null, effective: null, fallback_reason: null, uncertainty: "missing_source" },
  uncertainty: "none", resolved: false, resolved_at: null,
  lifecycle: { state: "running", blocker_class: "running_arm", blocker_summary: "active arm", blocker_evidence: "heartbeat" },
  blocker: { class: "running_arm", target_key: "lane:issue-fix-622", edge_type: "final_integration", confidence: "verified" },
  wake: { next_wake_condition: "current arm completion", owner_action: "wait" }, ...o,
});
const payload = (o: Partial<BlockerPayload> = {}): BlockerPayload => ({
  schema: "fifi.queue-blockers.v1", captured_at: 1000, sources: { host: source() },
  entities: [entity()], summary: { entities: 1, durable_jobs: 1, direct_coordinator_jobs: 0,
    coordinator_jobs: 1, attempts: 2 }, chains: [], capacity: { storage_by_device: {}, slots: {}, locks: {} },
  advisor: { available: false, health: null, scheduling_mode: null, fallback_reason: null, decision_id: null, uncertainty: "missing_source" },
  limits: { max_depth: 8, max_nodes: 64, max_chains: 50, truncated: false }, ...o,
});

test("safeIssueHref links only real integer issues to the bug-worker page", () => {
  strictEqual(safeIssueHref(307), "/issue-fix.html");
  for (const bad of [null, undefined, 0, -1, 1.5, "307", {}, NaN]) strictEqual(safeIssueHref(bad), "");
});

test("formatAge reports bounded relative ages and unknown values", () => {
  strictEqual(formatAge(12), "12s ago");
  strictEqual(formatAge(180), "3m ago");
  strictEqual(formatAge(172800), "2d ago");
  strictEqual(formatAge(null), "unknown");
});

const healthyHealth = { degraded: false, observed: true, observation_age_sec: 12,
  last_error_class: "", consecutive_errors: 0, abstentions: 0 };
const healthyAdvisor = { available: true, health: healthyHealth, scheduling_mode: "plan",
  fallback_reason: null, decision_id: "d1", uncertainty: "none" };

test("degraded banner names stale and missing sources with text ages", () => {
  const p = payload({ advisor: healthyAdvisor, sources: {
    host: source({ stale: true, observation_age_sec: 42, uncertainty: "stale" }),
    durable: source({ available: false, observation_age_sec: null, uncertainty: "permission_denied" }) } });
  strictEqual(bannerText(p), "Degraded view — durable: permission_denied, host: stale (aged 42s)");
  strictEqual(bannerText(payload({ advisor: healthyAdvisor })), "");
});

test("missing or empty sources degrade instead of looking healthy", () => {
  for (const sources of [undefined, {}, null, "broken"] as unknown as Record<string, BlockerSource>[]) {
    const p = payload({ advisor: healthyAdvisor, sources });
    strictEqual(bannerText(p), "Degraded view — sources: missing_source");
    strictEqual(degradedSources(p).includes("sources"), true);
  }
});

test("degraded advisor health triggers the banner even with advisor uncertainty none", () => {
  const stale = payload({ advisor: { ...healthyAdvisor,
    health: { ...healthyHealth, degraded: true, observation_age_sec: 301 } } });
  strictEqual(bannerText(stale), "Degraded view — advisor: degraded (aged 301s)");
  const errored = payload({ advisor: { ...healthyAdvisor, health: { ...healthyHealth,
    degraded: true, last_error_class: "auth_failure", observation_age_sec: 9 } } });
  strictEqual(bannerText(errored), "Degraded view — advisor: degraded (error=auth_failure, aged 9s)");
  const missing = payload({ advisor: { available: false, health: null, scheduling_mode: null,
    fallback_reason: null, decision_id: null, uncertainty: "missing_source" } });
  strictEqual(bannerText(missing), "Degraded view — advisor: unavailable");
  const view = buildViewModel(stale);
  strictEqual(view.sources.some((line) => line.startsWith("advisor (advisor_health): degraded")), true);
});

test("describeEntity joins durable attempts, coordinator job, lane, reservation and stage", () => {
  const meta = describeEntity(entity({ reservation: { lane: "issue-fix-307", generation: "g2",
    job: "j9", progress_at: 1000 } }));
  strictEqual(meta.title, "lane:issue-fix-307 #307");
  strictEqual(meta.href, "/issue-fix.html");
  strictEqual(meta.badge, "running_arm");
  const get = (k: string): string | undefined => meta.meta.find(([name]) => name === k)?.[1];
  strictEqual(get("durable"), "j1 · 2 attempt(s)");
  strictEqual(get("attempt 2"), "fq-1-a2 · running");
  strictEqual(get("coordinator"), "fq-1-a2");
  strictEqual(get("reservation"), "issue-fix-307:g2");
  strictEqual(get("stage"), "review");
  strictEqual(get("decision"), "d1");
  strictEqual(describeEntity(entity({ issue_id: null })).href, "");
  strictEqual(describeEntity(entity({ resolved: true })).badge, "resolved");
});

test("formatChain gives text alternatives for cycles, resolution and truncation", () => {
  const nodes = ["lane:a", "lane:b"].map((k, i) => ({ entity_key: k, blocker_class: "external_lock",
    target_key: i ? "lane:a" : "lane:b", edge_type: "final_integration", confidence: "verified", uncertainty: "none" }));
  const chain = { head: "lane:a", nodes, cycle: false, cycle_verified: false, cycle_class: null,
    uncertainty: "none", truncated: false, resolved: false, resolved_at: null, owner_action: "", next_wake_condition: "" };
  strictEqual(formatChain({ ...chain, cycle: true, cycle_verified: true, cycle_class: "verified_ancestor_cycle",
    uncertainty: "inferred", owner_action: "release lock", next_wake_condition: "holder release" }),
  "lane:a -> lane:b [verified_ancestor_cycle] · uncertainty: inferred · wake: holder release · owner action: release lock");
  strictEqual(formatChain({ ...chain, resolved: true, truncated: true }),
  "lane:a -> lane:b [resolved] · uncertainty: none · wake: unknown · owner action: none");
});

test("buildViewModel bounds large payloads and marks truncation", () => {
  const many = Array.from({ length: 60 }, (_, i) => entity({ entity_key: `coord:c${i}` }));
  const view = buildViewModel(payload({ entities: many }));
  strictEqual(view.entities.length, 50);
  strictEqual(view.truncated, true);
  strictEqual(view.summary, "1 durable jobs · 0 direct jobs · 2 attempts · 1 degraded source(s)");
  strictEqual(view.banner, "Degraded view — advisor: unavailable");
  strictEqual(view.capacity.some((line) => line.startsWith("advisor — status: unavailable")), true);
});

test("capacity lines show advisor health, slots, locks and device pressure", () => {
  const lines = capacityLines(payload({ advisor: { ...healthyAdvisor,
    health: { ...healthyAdvisor.health, observation_age_sec: 301, degraded: true } },
    capacity: { storage_by_device: { res_root: { pressure: "high", accounting_complete: true } },
      slots: { max_slots: 4, free_slots: 1 }, locks: { device_lock: "gpu0" } } }));
  strictEqual(lines[0]?.includes("status: degraded (aged 301s)"), true);
  strictEqual(lines[0]?.includes("degraded: yes"), true);
  strictEqual(lines[1]?.includes("mode: plan"), true);
  strictEqual(lines[2], "slots — max_slots: 4 · free_slots: 1");
  strictEqual(lines[3], "locks — device_lock: gpu0");
  strictEqual(lines[4], "res_root — pressure: high · accounting: complete");
  const empty = capacityLines(payload());
  strictEqual(empty[2], "slots — unknown");
  strictEqual(empty[3], "locks — unknown");
});

test("the load guard drops overlapping requests and frees the slot on failure", async () => {
  const guard = createLoadGuard();
  let started = 0;
  let release: () => void = () => {};
  const pending = new Promise<void>((resolve) => { release = resolve; });
  const run = async (): Promise<void> => { started += 1; await pending; };
  const first = guard(run);
  await guard(run);
  strictEqual(started, 1);
  release();
  await first;
  await guard(async () => { started += 1; throw new Error("failed"); }).catch(() => undefined);
  await guard(async () => { started += 1; });
  strictEqual(started, 3);
});

test("parseSseFrame reads invalidation events and ignores keepalive", () => {
  strictEqual(parseSseFrame(": keepalive"), null);
  const frame = parseSseFrame("id: 12\nevent: blockers.invalidate\ndata: {\"cursor\":12}");
  strictEqual(frame?.id, 12);
  strictEqual(frame?.event, "blockers.invalidate");
  strictEqual(frame?.data, "{\"cursor\":12}");
  strictEqual(parseSseFrame("id: bogus\ndata: x")?.id, null);
});
