import assert from "node:assert/strict";
import test from "node:test";
import { canCancel, parseSseFrame, sortJobsForBoard, type QueueJob } from "./queue.js";

function job(partial: Partial<QueueJob> & { job_id: string; state: string }): QueueJob {
  return {
    submitter: "a",
    profile: "noop",
    source_revision: "a".repeat(40),
    snapshot_hash: "a".repeat(40),
    attempt: 0,
    runner_id: null,
    local_job_id: null,
    reason_code: "",
    priority_class: "normal",
    depends_on: [],
    max_sec: 60,
    wait_sec: 300,
    has_receipt: false,
    log_available: false,
    cancel_requested: false,
    heartbeat_at: null,
    created_at: 1,
    updated_at: 1,
    ...partial,
  };
}

test("canCancel refuses terminal and already-requested jobs", () => {
  assert.equal(canCancel(job({ job_id: "j1", state: "running" })), true);
  assert.equal(canCancel(job({ job_id: "j2", state: "running", cancel_requested: true })), false);
  assert.equal(canCancel(job({ job_id: "j3", state: "completed" })), false);
  assert.equal(canCancel(job({ job_id: "j4", state: "outcome_unknown" })), false);
});

test("sortJobsForBoard puts active jobs ahead of queued and terminal", () => {
  const ordered = sortJobsForBoard([
    job({ job_id: "done", state: "completed", updated_at: 99 }),
    job({ job_id: "q", state: "queued", updated_at: 50 }),
    job({ job_id: "run", state: "running", updated_at: 10 }),
  ]);
  assert.deepEqual(ordered.map((j) => j.job_id), ["run", "q", "done"]);
});

test("parseSseFrame parses id, event, and data while ignoring keepalives", () => {
  assert.equal(parseSseFrame(": keepalive"), null);
  const parsed = parseSseFrame('id: 42\nevent: job.running\ndata: {"job_id":"j1"}');
  assert.deepEqual(parsed, { id: 42, event: "job.running", data: '{"job_id":"j1"}' });
});
