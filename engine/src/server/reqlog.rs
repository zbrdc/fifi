//! The request log: one JSON line on standard error for each chat request that has a prompt.
//!
//! Rules: the server design ("Request log"). The log shows counts, timings, and codes. It never
//! shows prompt text, reply text, a key, or a header value. `RequestLog` follows one request. The
//! line goes out once, at the end of the request. A request that the client abandons ends with the
//! drop of its `RunningJob`, and its line says `cancelled`.

use super::error::ServerError;
use super::wire::{FinishReason, Usage};
use crate::EngError;
use crate::family::execution_identity::{self, ExecutionReceipt, PreparedTerms};
use crate::family::session_park::SessionParkReport;
use crate::sched::job::{
    BudgetState, BudgetTerms, JobState, KindState, PrefillBankReport, PrefillPieces, PrefixReport,
};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::budget::{BudgetPlan, BudgetReceipt};

pub(crate) type Sink = Arc<Mutex<dyn Write + Send>>;

/// The sink of a new server state: standard error. The unit tests of this crate get a sink that
/// discards, so that the requests of other tests print no lines. A test that reads the log sets
/// its own sink.
pub(crate) fn default_sink() -> Sink {
    if cfg!(test) {
        Arc::new(Mutex::new(std::io::sink()))
    } else {
        Arc::new(Mutex::new(std::io::stderr()))
    }
}

pub(crate) type Clock = Box<dyn FnMut() -> Instant + Send>;

/// The clock of a new request: the wall clock in a server, and in a test build a clock with fixed 2
/// ms steps. Thus every span a test reads is exact, and no test waits on the wall clock.
pub(crate) fn default_clock() -> Clock {
    if cfg!(test) {
        stepped_clock(Duration::from_millis(2))
    } else {
        Box::new(Instant::now)
    }
}

fn stepped_clock(step: Duration) -> Clock {
    let start = Instant::now();
    let mut reads = 0_u32;
    Box::new(move || {
        let at = start + step.saturating_mul(reads);
        reads = reads.saturating_add(1);
        at
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Ok,
    Error,
    Cancelled,
}

impl Outcome {
    fn as_str(self) -> &'static str {
        match self {
            Outcome::Ok => "ok",
            Outcome::Error => "error",
            Outcome::Cancelled => "cancelled",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DecisionLogMeta {
    pub(crate) n_questions: u32,
    pub(crate) queue_depth_at_admit: usize,
    pub(crate) exec_span: Option<Duration>,
}

struct Entry<'a> {
    method: Option<&'a str>,
    endpoint: Option<&'a str>,
    digests: Option<&'a PromptDigest>,
    request_id: Option<&'a str>,
    model: &'a str,
    /// The engine that took the job, for a handler that routed to one.
    engine: Option<&'a str>,
    /// The named session of a request that carried one.
    session: Option<&'a str>,
    /// Wall-clock start (Unix milliseconds) for monitor timelines.
    started_at_ms: u64,
    /// Submit to engine-start, for an engine that reported its start.
    queue_wait: Option<Duration>,
    /// Engine-start to first batch, on the same condition.
    prefill: Option<Duration>,
    stream: bool,
    /// Which request field set the output cap. `None` for a log whose builder never said (a
    /// test-built log).
    cap_source: Option<&'static str>,
    /// The HTTP status that the client got. `None` for a client that got no response.
    status: Option<u16>,
    outcome: Outcome,
    error_code: Option<&'a str>,
    finish_reason: Option<FinishReason>,
    prompt_tokens: u32,
    completion_tokens: u32,
    reused_tokens: u32,
    first_token: Option<Duration>,
    /// The tokens after the first batch and the time from the first to the last batch.
    decode: Option<(u32, Duration)>,
    /// The prefix report of the job. It is `None` until the pump reads the `Finished` event of the
    /// request's own job. `None` keeps the `prefix_*` keys out of the line. A cancelled, failed,
    /// refused, or stop-string request logs no prefix keys. Neither does an executor without a
    /// prefix report.
    prefix: Option<PrefixReport>,
    /// The expert-bank counters of the job (log-only): the delta between the samples
    /// taken around the request. `None` keeps the `prefill_bank_*` keys out of the line.
    prefill_bank: Option<PrefillBankReport>,
    dormant: Option<crate::sched::job::DormantReport>,
    /// The prefill piece shape of the job (log-only): pieces fed and the largest piece's token
    /// count. The value is zeros for a job that ran no piece. The pump also falls back to zeros for
    /// a job whose `Finished` event it never read (a dropped stream, an error, or a never-started
    /// job). Thus zeros alone do not distinguish those cases.
    prefill_pieces: PrefillPieces,
    /// The top-two logit margin at the request's first decode position (log-only). The margin is
    /// the gap between the two largest logits of the row the first token came from. Null (`None`)
    /// for a request with no draw, or for a greedy device argmax that returned only the selected
    /// token (no runner-up logit). Zero means the top two tied. A small value flags the flip risk
    /// behind greedy divergence between serving paths.
    first_token_margin: Option<f32>,
    session_park: Option<SessionParkReport>,
    /// The receipt of this request, for a switch that is on.
    execution: Option<ExecutionReceipt>,
    /// The request's budget receipt, on every admitted request's line.
    budget: Option<BudgetReceipt>,
    /// Decision-route telemetry (`POST /v1/decision` only). `None` omits these keys.
    decision_meta: Option<DecisionLogMeta>,
}

/// Milliseconds with one decimal.
fn millis(time: Duration) -> f64 {
    (time.as_secs_f64() * 10_000.0).round() / 10.0
}

fn rate(tokens: u32, span: Duration) -> Option<f64> {
    if tokens == 0 || span.is_zero() {
        return None;
    }
    Some((f64::from(tokens) / span.as_secs_f64() * 100.0).round() / 100.0)
}

/// The first-token margin rounded to six decimals: `serde_json` stores an `f32` as an
/// `f64`, so an unrounded `0.3_f32` would print `0.30000001192092896`.
fn margin(value: f32) -> f64 {
    (f64::from(value) * 1_000_000.0).round() / 1_000_000.0
}

/// The log line without the final newline. `queue_wait_ms` and `prefill_ms` are null until
/// the engine thread reports its start (`JobEvent::Started`). A refused or never-started job
/// keeps null.
fn render(entry: &Entry<'_>) -> String {
    let mut line = json!({
        "request_id": entry.request_id,
        "method": entry.method,
        "endpoint": entry.endpoint,
        "model": entry.model,
        "engine": entry.engine,
        "session": entry.session,
        "started_at_ms": entry.started_at_ms,
        "stream": entry.stream,
        "status": entry.status,
        "outcome": entry.outcome.as_str(),
        "error_code": entry.error_code,
        "finish_reason": entry.finish_reason.map(FinishReason::as_str),
        "prompt_tokens": entry.prompt_tokens,
        "completion_tokens": entry.completion_tokens,
        "reused_tokens": entry.reused_tokens,
        "prefill_pieces": entry.prefill_pieces.count,
        "prefill_max_piece": entry.prefill_pieces.max_rows,
        "first_token_margin": entry.first_token_margin.map(margin),
        "queue_wait_ms": entry.queue_wait.map(millis),
        "prefill_ms": entry.prefill.map(millis),
        "time_to_first_token_ms": entry.first_token.map(millis),
        "decode_tokens_per_second": entry.decode.and_then(|(tokens, span)| rate(tokens, span)),
    });
    if let Some(object) = line.as_object_mut() {
        // Only a log whose route said which field set the cap carries the key -
        // a test-built log's line stays byte-identical to before the field
        // existed, and the count_tokens route (which has no cap) is unchanged.
        if let Some(source) = entry.cap_source {
            object.insert("max_tokens_cap_field".to_string(), json!(source));
        }
        if let Some(digests) = entry.digests {
            insert_digests(object, digests);
        }
        if let Some(prefix) = entry.prefix {
            insert_prefix(object, prefix);
        }
        if let Some(bank) = entry.prefill_bank.as_ref() {
            insert_prefill_bank(object, bank);
        }
        if let Some(dormant) = entry.dormant.as_ref() {
            insert_dormant(object, dormant);
        }
        if let Some(sp) = entry.session_park.as_ref() {
            insert_session_park(object, sp);
        }
        if let Some(receipt) = &entry.execution {
            object.insert("fifi_execution".to_string(), json!(receipt));
        }
        if let Some(budget) = &entry.budget {
            object.insert("fifi_budget".to_string(), json!(budget));
        }
        if let Some(meta) = entry.decision_meta {
            insert_decision_meta(object, meta, entry.prompt_tokens);
        }
    }
    line.to_string()
}

fn insert_digests(object: &mut serde_json::Map<String, Value>, digests: &PromptDigest) {
    object.insert("prompt_hash_1024".to_string(), json!(digests.first_1024));
    object.insert("prompt_hash_4096".to_string(), json!(digests.first_4096));
    object.insert("prompt_hash_full".to_string(), json!(digests.full));
    object.insert("prompt_hash_anchors".to_string(), json!(digests.anchors));
    object.insert(
        "lcp_prev_request_tokens".to_string(),
        json!(digests.lcp_prev_request),
    );
}

fn insert_prefix(object: &mut serde_json::Map<String, Value>, prefix: PrefixReport) {
    object.insert("prefix_hit".to_string(), json!(prefix.hit.as_str()));
    object.insert("prefix_entries".to_string(), json!(prefix.entries));
    object.insert("prefix_bytes".to_string(), json!(prefix.bytes));
    // Restore attribution: LIFETIME totals; ONE sample per request line (taken after
    // the request's own restore/prefill; lines land in completion order). Attribute
    // a request's drops against the sample of the restore that ran just before it -
    // ordering samples by value recovers restore order - never against the previous
    // line. Requests that write no prefix keys (failed, refused, cancelled, or
    // stop-string) surface their drops in a LATER request's sample.
    object.insert(
        "prefix_restore_drops".to_string(),
        json!(prefix.restore_drops),
    );
    object.insert("prefix_evictions".to_string(), json!(prefix.evictions));
    // The tier that served the restore, and what a disk read cost: bytes and wall time of
    // the verified read (zero for a restore from device or pinned memory).
    object.insert(
        "prefix_source".to_string(),
        json!(prefix.tier.source.as_str()),
    );
    object.insert(
        "prefix_disk_bytes".to_string(),
        json!(prefix.tier.disk_bytes),
    );
    object.insert("prefix_disk_ms".to_string(), json!(prefix.tier.disk_ms));
    // What the disk tier has done since the engine started (lifetime totals): entries and
    // bytes written because pinned memory ran short or at a stop, spills dropped, stored
    // entries that served no restore (damaged, gone, no host memory to land in, or read but
    // not kept by the store), and writes that failed.
    object.insert(
        "prefix_disk_written_entries".to_string(),
        json!(prefix.tier.disk_written_entries),
    );
    object.insert(
        "prefix_disk_written_bytes".to_string(),
        json!(prefix.tier.disk_written_bytes),
    );
    object.insert(
        "prefix_disk_dropped".to_string(),
        json!(prefix.tier.disk_dropped),
    );
    object.insert(
        "prefix_disk_missed".to_string(),
        json!(prefix.tier.disk_missed),
    );
    object.insert(
        "prefix_disk_failed".to_string(),
        json!(prefix.tier.disk_failed),
    );
    object.insert(
        "prefix_uncached_shared".to_string(),
        json!(prefix.uncached_shared),
    );
    // Save attribution: the SAVE side of the store - LIFETIME totals with the same
    // one-sample-per-request-line rule as the restore pair above.
    // `prefix_save_room_removals` is the churn `prefix_evictions` cannot see: entries
    // silently removed to admit OTHER saves (the room loop and the denial retry inside
    // save). A lineage whose marks vanish between turns shows a rising room_removals, not
    // evictions; a save that stored nothing shows in `prefix_save_refusals`; a save that
    // was only a use shows in `prefix_save_duplicate_uses`; a Block cut that rolled the
    // lineage's previous cut away shows in `prefix_save_block_rolls`; a tip that replaced
    // the restored entry in place shows in `prefix_save_restored_replaces`. Saves rise at
    // saves, so ordering samples by value recovers save order.
    object.insert(
        "prefix_save_room_removals".to_string(),
        json!(prefix.save_side.room_removals),
    );
    object.insert(
        "prefix_save_refusals".to_string(),
        json!(prefix.save_side.save_refusals),
    );
    object.insert(
        "prefix_save_duplicate_uses".to_string(),
        json!(prefix.save_side.duplicate_uses),
    );
    object.insert(
        "prefix_save_block_rolls".to_string(),
        json!(prefix.save_side.block_rolls),
    );
    object.insert(
        "prefix_save_restored_replaces".to_string(),
        json!(prefix.save_side.restored_replaces),
    );
    // The shadow block-LCP observation, only on a report whose lookup ran with the shadow
    // on: what a block-granular restore could have used, beside the exact-key facts above
    // and `reused_tokens`.
    if let Some(shadow) = prefix.shadow {
        object.insert(
            "shadow_block_lcp_128_tokens".to_string(),
            json!(shadow.block_lcp_128),
        );
        object.insert(
            "shadow_block_lcp_256_tokens".to_string(),
            json!(shadow.block_lcp_256),
        );
        object.insert(
            "shadow_usable_checkpoint_tokens".to_string(),
            json!(shadow.usable_checkpoint_tokens),
        );
        object.insert(
            "shadow_divergence_offset_tokens".to_string(),
            json!(shadow.divergence_offset),
        );
        object.insert("shadow_reason".to_string(), json!(shadow.reason.as_str()));
        object.insert(
            "shadow_token_comparisons".to_string(),
            json!(shadow.token_comparisons),
        );
    }
}

fn insert_prefill_bank(object: &mut serde_json::Map<String, Value>, bank: &PrefillBankReport) {
    // THIS request's prefill admits, as a before/after delta over the executor's
    // admit-path counters (decode traffic never enters them). The histograms are arrays
    // (`miss_histogram`: admits by their miss count; `route_histogram`: distinct experts
    // per prefill resolve by row count), both bucketed 1, 2, 3-4, 5-8, ..., 1025-2048,
    // 2049+ — buckets 0-2 carry the rows under the prefill's eight-row CPU-tail tiering,
    // bucket 3 straddles the edge at exactly eight. `upload_bytes` counts the admit copies
    // and the ring's streamed records; `upload_ns` is the admit copy spans' wall time,
    // each ending in the store synchronize the copy path already performs.
    object.insert("prefill_bank_passes".to_string(), json!(bank.passes));
    object.insert("prefill_bank_misses".to_string(), json!(bank.misses));
    object.insert(
        "prefill_bank_miss_histogram".to_string(),
        json!(bank.miss_histogram),
    );
    object.insert(
        "prefill_bank_route_histogram".to_string(),
        json!(bank.route_histogram),
    );
    object.insert(
        "prefill_bank_upload_bytes".to_string(),
        json!(bank.upload_bytes),
    );
    object.insert("prefill_bank_upload_ns".to_string(), json!(bank.upload_ns));
}

/// The executor's dormant counters. Unlike `prefill_bank_*` they are cumulative since the
/// executor's last reset, not a per-request delta. `dormant_recall_us_p50`/`p95`/`p99`/`mean`
/// describe the most recent `dormant_recall_us_window_cap` visits, while
/// `dormant_recall_us_total` and `dormant_recall_us_samples` cover every visit.
fn insert_dormant(
    object: &mut serde_json::Map<String, Value>,
    dormant: &crate::sched::job::DormantReport,
) {
    object.insert("dormant_mode".to_string(), json!(dormant.mode));
    object.insert("dormant_compacted".to_string(), json!(dormant.compacted));
    object.insert(
        "dormant_hot_kv_bytes".to_string(),
        json!(dormant.hot_kv_bytes),
    );
    object.insert(
        "dormant_dense_kv_bytes".to_string(),
        json!(dormant.dense_kv_bytes),
    );
    object.insert(
        "dormant_peak_park_bytes".to_string(),
        json!(dormant.peak_park_bytes),
    );
    object.insert(
        "dormant_nvme_write_bytes".to_string(),
        json!(dormant.nvme_write_bytes),
    );
    object.insert(
        "dormant_nvme_read_bytes".to_string(),
        json!(dormant.nvme_read_bytes),
    );
    object.insert(
        "dormant_blocks_demoted".to_string(),
        json!(dormant.blocks_demoted),
    );
    object.insert(
        "dormant_blocks_promoted".to_string(),
        json!(dormant.blocks_promoted),
    );
    object.insert(
        "dormant_fault_visits".to_string(),
        json!(dormant.fault_visits),
    );
    object.insert(
        "dormant_zero_fault_visits".to_string(),
        json!(dormant.zero_fault_visits),
    );
    object.insert(
        "dormant_recall_us_p50".to_string(),
        json!(dormant.recall_us_p50),
    );
    object.insert(
        "dormant_recall_us_p95".to_string(),
        json!(dormant.recall_us_p95),
    );
    object.insert(
        "dormant_recall_us_p99".to_string(),
        json!(dormant.recall_us_p99),
    );
    object.insert(
        "dormant_recall_us_mean".to_string(),
        json!(dormant.recall_us_mean),
    );
    object.insert(
        "dormant_recall_us_total".to_string(),
        json!(dormant.recall_us_total),
    );
    object.insert(
        "dormant_recall_us_samples".to_string(),
        json!(dormant.recall_us_samples),
    );
    object.insert(
        "dormant_recall_us_window_samples".to_string(),
        json!(dormant.recall_us_window_samples),
    );
    object.insert(
        "dormant_recall_us_window_cap".to_string(),
        json!(dormant.recall_us_window_cap),
    );
    object.insert("dormant_cold_waves".to_string(), json!(dormant.cold_waves));
    object.insert(
        "dormant_cold_waves_overlapped".to_string(),
        json!(dormant.cold_waves_overlapped),
    );
    object.insert(
        "dormant_cold_wave_host_waits".to_string(),
        json!(dormant.cold_wave_host_waits),
    );
    object.insert(
        "dormant_cold_wave_host_wait_us".to_string(),
        json!(dormant.cold_wave_host_wait_us),
    );
    object.insert(
        "dormant_prefill_select_us".to_string(),
        json!(dormant.prefill_select_us),
    );
    object.insert(
        "dormant_prefill_waves_us".to_string(),
        json!(dormant.prefill_waves_us),
    );
    if dormant.peer.is_active() {
        object.insert(
            "dormant_peer_blocks_parked".to_string(),
            json!(dormant.peer.blocks_parked),
        );
        object.insert(
            "dormant_peer_blocks_recalled".to_string(),
            json!(dormant.peer.blocks_recalled),
        );
        object.insert(
            "dormant_peer_blocks_spilled".to_string(),
            json!(dormant.peer.blocks_spilled),
        );
        object.insert(
            "dormant_peer_bytes_h2p".to_string(),
            json!(dormant.peer.bytes_h2p),
        );
        object.insert(
            "dormant_peer_bytes_p2h".to_string(),
            json!(dormant.peer.bytes_p2h),
        );
        object.insert(
            "dormant_peer_bytes_spilled".to_string(),
            json!(dormant.peer.bytes_spilled),
        );
    }
}

fn insert_session_park(object: &mut serde_json::Map<String, Value>, sp: &SessionParkReport) {
    object.insert(
        "session_park_gdn_anchors_live".to_string(),
        json!(sp.gdn_anchors_live),
    );
    object.insert(
        "session_park_gdn_anchors_bytes".to_string(),
        json!(sp.gdn_anchors_bytes),
    );
    object.insert(
        "session_park_gdn_anchors_evicted".to_string(),
        json!(sp.gdn_anchors_evicted_total),
    );
    object.insert(
        "session_park_block_dedup_reused".to_string(),
        json!(sp.block_dedup_reused_total),
    );
    object.insert(
        "session_park_block_writes".to_string(),
        json!(sp.block_writes_total),
    );
    object.insert(
        "session_park_reclaimed_vram_bytes".to_string(),
        json!(sp.reclaimed_vram_bytes_total),
    );
    object.insert(
        "session_park_reclaimed_cells".to_string(),
        json!(sp.reclaimed_cells_total),
    );
    object.insert(
        "session_park_restore_peer".to_string(),
        json!(sp.restore_count_peer),
    );
    object.insert(
        "session_park_restore_host_ram".to_string(),
        json!(sp.restore_count_host_ram),
    );
    object.insert(
        "session_park_restore_nvme".to_string(),
        json!(sp.restore_count_nvme),
    );
    object.insert(
        "session_park_peak_allocated_cells".to_string(),
        json!(sp.peak_allocated_cells),
    );
    object.insert(
        "session_park_alloc_deferrals".to_string(),
        json!(sp.alloc_deferrals_total),
    );
}

fn insert_decision_meta(
    object: &mut serde_json::Map<String, Value>,
    meta: DecisionLogMeta,
    prompt_tokens: u32,
) {
    object.insert("n_questions".to_string(), json!(meta.n_questions));
    object.insert(
        "queue_depth_at_admit".to_string(),
        json!(meta.queue_depth_at_admit),
    );
    object.insert("exec_ms".to_string(), json!(meta.exec_span.map(millis)));
    object.insert(
        "decision_tokens_per_second".to_string(),
        json!(meta.exec_span.and_then(|span| rate(prompt_tokens, span))),
    );
}

/// Fixed non-secret digest key. The prompt digests must stay stable across restarts, so logs of
/// different sessions compare. They are only obfuscation, not secrecy: anyone with the source can
/// reproduce them from known text. Every digest is 16 hex characters.
const DIGEST_KEY: u64 = 0x5f1f_3a7c_d2e1_9b04;

/// The keys a ring row exposes: an ALLOWLIST. Thus the digest keys, `prefix_*`, and `shadow_*`
/// (prefix-overlap detail) never reach the panel. A key that a future `render` adds cannot leak
/// automatically. `engine`, `started_at_ms`, `queue_wait_ms`, and `prefill_ms` are in: the panel
/// groups rates by engine and splits queue from prefill. `reused_tokens` stays in, so reuse is
/// visible on the panel.
const RING_KEYS: [&str; 22] = [
    "request_id",
    "method",
    "endpoint",
    "model",
    "engine",
    "session",
    "started_at_ms",
    "stream",
    "status",
    "outcome",
    "error_code",
    "finish_reason",
    "prompt_tokens",
    "completion_tokens",
    "reused_tokens",
    "queue_wait_ms",
    "prefill_ms",
    "time_to_first_token_ms",
    "decode_tokens_per_second",
    "prefill_bank_passes",
    "prefill_bank_misses",
    "prefill_bank_upload_bytes",
];

pub(crate) const RING_CAP: usize = 64;

/// The keys an active row exposes: the same ALLOWLIST discipline as the ring — counts, names,
/// and clocks only, never prompt text. `request_id` keys the board's rows. The monitor uses it as a
/// stable row id.
const ACTIVE_KEYS: [&str; 8] = [
    "request_id",
    "model",
    "engine",
    "session",
    "phase",
    "prompt_tokens",
    "completion_tokens",
    "started_at_ms",
];

/// The monitor's active-request board: one row per request between
/// admission and its written line, fed by the same lifecycle calls the
/// timings come from (`admit`, `started`, `batch`, `write`). Like the
/// ring, one per state, so every test server owns its own rows.
#[derive(Clone, Default)]
pub(crate) struct ActiveBoard(Arc<Mutex<Vec<Value>>>);

impl ActiveBoard {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Replaces this request's row, or appends it, after reducing it to
    /// the allowlisted keys (the ring's `push` discipline). A row without
    /// a request id is skipped: the served routes set one before
    /// admission, and an id-less row could neither be replaced nor removed.
    fn upsert(&self, row: &Value) {
        let Some(id) = row.get("request_id").and_then(Value::as_str) else {
            return;
        };
        let mut filtered = serde_json::Map::new();
        for key in ACTIVE_KEYS {
            if let Some(value) = row.get(key) {
                filtered.insert(key.to_string(), value.clone());
            }
        }
        let row = Value::Object(filtered);
        let mut board = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        match board
            .iter()
            .position(|existing| existing.get("request_id").and_then(Value::as_str) == Some(id))
        {
            Some(slot) => board[slot] = row.clone(),
            None => board.push(row.clone()),
        }
    }

    fn remove(&self, id: &str) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|row| row.get("request_id").and_then(Value::as_str) != Some(id));
    }

    pub(crate) fn rows_oldest_first(&self) -> Vec<Value> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// The monitor's recent-request ring, owned by `AppState` like the log sink. Every server —
/// and every test server — gets its own ring, so the parallel suite never shares rows. It holds the
/// last `RING_CAP` written lines that passed the endpoint filter, newest last.
#[derive(Clone, Default)]
pub(crate) struct RecentRing(Arc<Mutex<VecDeque<Value>>>);

impl RecentRing {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Pushes one written line's row: only the allowlisted keys. A count_tokens line never lands,
    /// because Claude Code floods it and it would inflate the panel's finished-ok count. A line
    /// that fails to parse as a JSON object is skipped, never fatal.
    fn push(&self, line: &str) {
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            return;
        };
        let Some(object) = value.as_object() else {
            return;
        };
        if object.get("endpoint").and_then(Value::as_str) == Some("/v1/messages/count_tokens") {
            return;
        }
        let mut row = serde_json::Map::new();
        for key in RING_KEYS {
            if let Some(value) = object.get(key) {
                row.insert(key.to_string(), value.clone());
            }
        }
        let mut ring = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if ring.len() == RING_CAP {
            ring.pop_front();
        }
        ring.push_back(Value::Object(row));
    }

    pub(crate) fn rows_newest_first(&self) -> Vec<Value> {
        let ring = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        ring.iter().rev().cloned().collect()
    }
}

/// The keyed digest of a token slice, truncated to 16 hex characters. The naive reference the pins
/// compare against. The function is kept independent of the single-walk implementation on purpose.
#[cfg(test)]
fn digest(ids: &[u32]) -> String {
    let mut state = DIGEST_KEY;
    for &id in ids {
        state ^= u64::from(id);
        state = state.wrapping_mul(0x0100_0000_01b3);
    }
    finalize(state)
}

fn finalize(state: u64) -> String {
    let mut z = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    format!("{:016x}", z ^ (z >> 31))
}

/// The prompt digests of one request: the first-1024 and first-4096 token digests, and the
/// full-prompt digest. The struct also holds an anchor digest at every 2048-token boundary. The
/// anchor digests are prefix digests, so a shared anchor list pins the common prefix length. It
/// also holds the longest common token prefix with the previous request of the same model. That
/// prefix comes from the server's own memory, not the engine store.
#[derive(Clone, Debug, Default)]
pub(crate) struct PromptDigest {
    first_1024: String,
    first_4096: String,
    full: String,
    anchors: Vec<String>,
    lcp_prev_request: u32,
}

impl PromptDigest {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.first_1024.len()
            + self.first_4096.len()
            + self.full.len()
            + self.anchors.iter().map(String::len).sum::<usize>()
            + self.anchors.capacity() * std::mem::size_of::<String>()
            + 64
    }

    pub(crate) fn with_lcp(mut self, lcp_prev_request: u32) -> Self {
        self.lcp_prev_request = lcp_prev_request;
        self
    }

    pub(crate) fn of(ids: &[u32], lcp_prev_request: u32) -> Self {
        // One walk: the rolling state mixes each token exactly once and
        // every boundary finalizes only a copy of it, so the anchors stay
        // linear in the prompt length even near the context limit. A
        // boundary at exactly the end still counts (a 2048-token prompt
        // has one anchor).
        let mut state = DIGEST_KEY;
        let mut first_1024 = None;
        let mut first_4096 = None;
        let mut anchors = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            state ^= u64::from(id);
            state = state.wrapping_mul(0x0100_0000_01b3);
            let n = i + 1;
            if n == 1024 {
                first_1024 = Some(finalize(state));
            }
            if n == 4096 {
                first_4096 = Some(finalize(state));
            }
            if n >= 2048 && n % 2048 == 0 {
                anchors.push(finalize(state));
            }
        }
        Self {
            first_1024: first_1024.unwrap_or_else(|| finalize(state)),
            first_4096: first_4096.unwrap_or_else(|| finalize(state)),
            full: finalize(state),
            anchors,
            lcp_prev_request,
        }
    }
}

pub(crate) struct RequestLog {
    sink: Sink,
    clock: Clock,
    model: String,
    stream: bool,
    /// Which request field set the output cap (`max_completion_tokens`,
    /// `max_tokens`, or `default`), recorded on the request line.
    cap_source: Option<&'static str>,
    /// The budget as admission planned it. The line's receipt is completed at the write of
    /// the line.
    budget: Option<BudgetPlan>,
    request_id: Option<String>,
    prompt_tokens: u32,
    /// Set at the queue's admission of the job. A stream sends its headers at that moment.
    admitted: Option<Instant>,
    /// Set at the engine thread's report that it started the job (`JobEvent::Started` read by the
    /// reply pump).
    started: Option<Instant>,
    engine: Option<String>,
    admitted_engine: Option<Box<execution_identity::EngineReceipt>>,
    session: Option<String>,
    started_at_ms: u64,
    first_batch: Option<(Instant, u32)>,
    last_batch: Option<Instant>,
    completion_tokens: u32,
    written: bool,
    /// True after the handler marked a prefix boundary on this request.
    prefix_boundary: bool,
    prefix: Option<PrefixReport>,
    prefill_bank: Option<PrefillBankReport>,
    dormant: Option<crate::sched::job::DormantReport>,
    prefill_pieces: PrefillPieces,
    first_token_margin: Option<f32>,
    session_park: Option<SessionParkReport>,
    kv_transform: crate::family::kv_format::KvTransformMeta,
    /// The state kinds the worker reported for this request, absent for a worker that reported
    /// none. It rides on the receipt's existing `state` slot, so a request log and a continuation
    /// receipt name the same kinds.
    job_state: Option<JobState>,
    /// The HTTP method and path that produced this request, and the prompt digests of the rendered
    /// prompt. Set by the handlers before any line is written. A log built by a test may leave
    /// them unset.
    method: Option<&'static str>,
    endpoint: Option<&'static str>,
    digests: Option<PromptDigest>,
    /// The monitor's ring this request's line feeds, for a handler that wired one (the served
    /// routes do, a test-built log may skip it).
    ring: Option<RecentRing>,
    /// The monitor's active board this request mirrors onto, for a handler that wired one. The row
    /// lives from admission to the written line, so the panel sees queue, prefill, and decode as
    /// they happen.
    active: Option<ActiveBoard>,
    /// Lock-free serving token/timing counters and active SLO contract snapshot.
    serving_counters: Option<(
        std::sync::Arc<crate::capability::nvml::ServingTokenCounters>,
        Option<crate::sched::slo::SloConfig>,
    )>,
    /// Decision-only metadata populated by `POST /v1/decision`.
    decision_meta: Option<DecisionLogMeta>,
}

impl RequestLog {
    pub(crate) fn new(
        sink: Sink,
        clock: Clock,
        model: &str,
        stream: bool,
        prompt_tokens: u32,
        method: &'static str,
        endpoint: &'static str,
    ) -> Self {
        Self {
            sink,
            clock,
            model: model.to_string(),
            stream,
            cap_source: None,
            budget: None,
            request_id: None,
            prompt_tokens,
            admitted: None,
            started: None,
            engine: None,
            admitted_engine: None,
            session: None,
            started_at_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| {
                    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
                }),
            first_batch: None,
            last_batch: None,
            completion_tokens: 0,
            written: false,
            prefix_boundary: false,
            prefix: None,
            prefill_bank: None,
            dormant: None,
            prefill_pieces: PrefillPieces::default(),
            first_token_margin: None,
            session_park: None,
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
            job_state: None,
            method: Some(method),
            endpoint: Some(endpoint),
            digests: None,
            ring: None,
            active: None,
            serving_counters: None,
            decision_meta: None,
        }
    }

    pub(crate) fn set_ring(&mut self, ring: RecentRing) {
        self.ring = Some(ring);
    }

    pub(crate) fn set_active(&mut self, board: ActiveBoard) {
        self.active = Some(board);
    }

    pub(crate) fn set_serving_counters(
        &mut self,
        counters: std::sync::Arc<crate::capability::nvml::ServingTokenCounters>,
        slo: Option<crate::sched::slo::SloConfig>,
    ) {
        self.serving_counters = Some((counters, slo));
    }

    pub(crate) fn set_prompt_digests(&mut self, ids: &[u32], lcp_prev_request: u32) {
        self.set_precomputed_digests(PromptDigest::of(ids, lcp_prev_request));
    }

    pub(crate) fn set_precomputed_digests(&mut self, digests: PromptDigest) {
        self.digests = Some(digests);
    }

    pub(crate) fn set_id(&mut self, id: &str) {
        self.request_id = Some(id.to_string());
    }

    pub(crate) fn admit(&mut self) {
        self.admitted = Some((self.clock)());
        self.push_active();
    }

    /// A cache hit has a route and timing but no admitting worker. Only
    /// successful submissions reach here. Never retain a handle in the log.
    pub(crate) fn admit_on(&mut self, handle: &crate::sched::worker::EngineHandle) {
        self.admit();
        if let Some(instance) = handle.instance()
            && execution_identity::process_identity().is_some()
        {
            self.admitted_engine = Some(Box::new(execution_identity::EngineReceipt {
                configured_id: instance.configured_id.clone(),
                instance_id: instance.instance_id.clone(),
                numerical_digest: handle.numerical_digest().map(str::to_owned),
                residency: handle.expert_placement().map(|placement| {
                    execution_identity::ResidencyCondition {
                        expert_placement: Some(*placement),
                        ..Default::default()
                    }
                }),
            }));
        }
    }

    pub(crate) fn set_engine(&mut self, id: &str) {
        self.engine = Some(id.to_string());
        self.push_active();
    }

    pub(crate) fn set_kv_transform(&mut self, tx: crate::family::kv_format::KvTransformMeta) {
        self.kv_transform = tx;
    }

    pub(crate) fn set_session(&mut self, id: &str) {
        self.session = Some(id.to_string());
        self.push_active();
    }

    /// Which request field set the output cap. The serving routes call it before any line is
    /// written. A test-built log leaves it unset, and the line omits the key entirely.
    pub(crate) fn set_cap_source(&mut self, source: &'static str) {
        self.cap_source = Some(source);
    }

    /// The budget as admission planned it (E2): the line carries its receipt.
    pub(crate) fn set_budget(&mut self, plan: BudgetPlan) {
        self.budget = Some(plan);
    }

    /// The engine thread started this job. First call wins.
    pub(crate) fn started(&mut self) {
        if self.started.is_none() {
            self.started = Some((self.clock)());
        }
        self.push_active();
    }

    pub(crate) fn batch(&mut self, tokens: u32) {
        if tokens == 0 {
            return;
        }
        let now = (self.clock)();
        self.first_batch.get_or_insert((now, tokens));
        self.last_batch = Some(now);
        self.completion_tokens = self.completion_tokens.saturating_add(tokens);
        self.push_active();
    }

    /// The request's phase on the active board: queued until the engine
    /// thread takes the job, prefill until its first batch, decode after.
    fn phase(&self) -> &'static str {
        if self.first_batch.is_some() {
            "decode"
        } else if self.started.is_some() {
            "prefill"
        } else {
            "queued"
        }
    }

    /// Mirrors this request onto the active board, for a handler that wired one. The row leaves the
    /// board at the write of the line.
    fn push_active(&self) {
        let Some(board) = &self.active else {
            return;
        };
        board.upsert(&json!({
            "request_id": self.request_id,
            "model": self.model,
            "engine": self.engine,
            "session": self.session,
            "phase": self.phase(),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "started_at_ms": self.started_at_ms,
        }));
    }

    /// Marks the request as one with a prefix boundary. The line then carries the `prefix_*` keys
    /// with the prefix report of its job, for a job whose `Finished` event is read. A request
    /// without a boundary keeps the old line byte for byte.
    pub(crate) fn set_prefix_boundary(&mut self) {
        self.prefix_boundary = true;
    }

    /// Records the cumulative dormant KV recall telemetry snapshot for this request line.
    pub(crate) fn set_dormant(&mut self, dormant: Option<crate::sched::job::DormantReport>) {
        self.dormant = dormant;
    }

    pub(crate) fn set_session_park(&mut self, report: Option<SessionParkReport>) {
        self.session_park = report;
    }

    /// Records the mutable state kinds the worker reported while the sampler was alive.
    pub(crate) fn set_job_state(&mut self, state: Option<JobState>) {
        self.job_state = state;
    }

    /// Updates prompt tokens for requests whose count is known only after execution.
    pub(crate) fn set_prompt_tokens(&mut self, prompt_tokens: u32) {
        self.prompt_tokens = prompt_tokens;
    }

    /// Records decision-route metadata (`POST /v1/decision` only).
    pub(crate) fn set_decision_meta(&mut self, n_questions: u32, queue_depth_at_admit: usize) {
        self.decision_meta = Some(DecisionLogMeta {
            n_questions,
            queue_depth_at_admit,
            exec_span: None,
        });
    }

    /// The report lands in the line's `prefix_*` keys only for a request with a boundary and a
    /// report that arrived. `None` omits the keys.
    pub(crate) fn done(
        &mut self,
        finish: FinishReason,
        usage: &Usage,
        prefix: Option<&PrefixReport>,
        prefill_bank: Option<&PrefillBankReport>,
        prefill_pieces: PrefillPieces,
        first_token_margin: Option<f32>,
    ) {
        self.prefix = prefix.copied();
        self.prefill_bank = prefill_bank.cloned();
        self.prefill_pieces = prefill_pieces;
        self.first_token_margin = first_token_margin;
        self.write(
            Some(200),
            Outcome::Ok,
            None,
            Some(finish),
            usage.reused_tokens(),
        );
    }

    /// Writes the line of a count_tokens reply: a served request that ran
    /// no job. The count is the whole work, so the line has neither finish
    /// reason nor timings, and no completion tokens.
    pub(crate) fn counted(&mut self) {
        self.write(Some(200), Outcome::Ok, None, None, 0);
    }

    /// The reused count is the one the job had already reported at its failure. It is 0 without a
    /// `Finished` event read before the failure, matching the prefix keys.
    pub(crate) fn fail(&mut self, error: &ServerError, reused_tokens: u32) {
        let status = if self.headers_sent() {
            200
        } else {
            error.status().as_u16()
        };
        // The log keeps its own vocabulary: the over-length refusal logs as
        // prompt_too_long even though the OpenAI wire code says
        // context_length_exceeded, so the two stay distinguishable in daily.log.
        let code = match error {
            ServerError::Eng(EngError::PromptTooLong { .. }) => "prompt_too_long",
            other => other.code(),
        };
        self.write(
            Some(status),
            Outcome::Error,
            Some(code),
            None,
            reused_tokens,
        );
    }

    fn headers_sent(&self) -> bool {
        self.stream && self.admitted.is_some()
    }

    fn write(
        &mut self,
        status: Option<u16>,
        outcome: Outcome,
        error_code: Option<&str>,
        finish_reason: Option<FinishReason>,
        reused_tokens: u32,
    ) {
        if self.written {
            return;
        }
        self.written = true;
        let first_token = match (self.admitted, self.first_batch) {
            (Some(admitted), Some((first, _))) => Some(first.duration_since(admitted)),
            _ => None,
        };
        let decode = match (self.first_batch, self.last_batch) {
            (Some((first, first_tokens)), Some(last)) => Some((
                self.completion_tokens.saturating_sub(first_tokens),
                last.duration_since(first),
            )),
            _ => None,
        };
        let queue_wait = match (self.admitted, self.started) {
            (Some(admitted), Some(started)) => Some(started.duration_since(admitted)),
            _ => None,
        };
        let prefill = match (self.started, self.first_batch) {
            (Some(started), Some((first, _))) => Some(first.duration_since(started)),
            _ => None,
        };
        let decision_meta = self.decision_meta.map(|mut meta| {
            if let Some(started) = self.started {
                meta.exec_span = Some((self.clock)().saturating_duration_since(started));
            }
            meta
        });
        let prefix = self.prefix.filter(|_| self.prefix_boundary);
        let budget = self.budget.as_ref().map(|plan| {
            plan.receipt(
                self.completion_tokens,
                outcome.as_str(),
                error_code,
                finish_reason,
            )
        });
        let entry = Entry {
            method: self.method,
            endpoint: self.endpoint,
            digests: self.digests.as_ref(),
            request_id: self.request_id.as_deref(),
            model: &self.model,
            engine: self.engine.as_deref(),
            session: self.session.as_deref(),
            started_at_ms: self.started_at_ms,
            queue_wait,
            prefill,
            stream: self.stream,
            cap_source: self.cap_source,
            status,
            outcome,
            error_code,
            finish_reason,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            reused_tokens,
            first_token,
            decode,
            prefix,
            prefill_bank: self.prefill_bank.clone(),
            dormant: self.dormant,
            prefill_pieces: self.prefill_pieces,
            first_token_margin: self.first_token_margin,
            session_park: self.session_park,
            execution: execution_identity::process_identity().map(|identity| {
                // One structure per job: the kinds the worker reported, or every kind recorded as
                // dropped when it reported none. The budget and identity kinds come from their own
                // owners on this line, in the same terms the receipts beside it use.
                let mut state = self
                    .job_state
                    .clone()
                    .unwrap_or_else(|| JobState::all_dropped("the_worker_reported_no_state"));
                state.budget = match &budget {
                    Some(receipt) => BudgetState::carried(BudgetTerms {
                        requested_budget: receipt.plan.requested_budget,
                        effective_budget: receipt.plan.effective_budget,
                    }),
                    None => BudgetState::dropped("no_budget_plan_on_this_request"),
                };
                let mut receipt = identity.receipt(
                    json!({"request_id": self.request_id}),
                    PreparedTerms {
                        kv_transform: execution_identity::kv_transform_term(self.kv_transform),
                        restoration: execution_identity::restoration(prefix.as_ref()),
                        ..Default::default()
                    },
                    Some(state),
                );
                receipt.engine = self.admitted_engine.take();
                let identity_digest = receipt.identity.clone();
                if let Some(state) = receipt.state.as_mut() {
                    state.identity = KindState::carried(identity_digest);
                }
                receipt
            }),
            budget,
            decision_meta,
        };
        let mut line = render(&entry);
        line.push('\n');
        if let Some(ring) = &self.ring {
            ring.push(&line);
        }
        if let (Some(board), Some(id)) = (&self.active, self.request_id.as_deref()) {
            board.remove(id);
        }
        if outcome == Outcome::Ok
            && finish_reason.is_some()
            && let Some((counters, slo)) = &self.serving_counters
        {
            counters.record_completed(crate::capability::nvml::CompletedRequestStats {
                prompt_tokens: self.prompt_tokens,
                reused_tokens,
                completion_tokens: self.completion_tokens,
                prefill,
                decode,
                first_token,
                slo: *slo,
            });
        }
        let mut sink = self.sink.lock().unwrap_or_else(PoisonError::into_inner);
        // A failed write must not fail the request.
        let _ = sink.write_all(line.as_bytes());
    }
}

impl Drop for RequestLog {
    fn drop(&mut self) {
        let status = self.headers_sent().then_some(200);
        self.write(status, Outcome::Cancelled, None, None, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::digest;

    /// R2 pin: every FULL 2048 boundary produces an anchor, including the
    /// boundary that lands exactly on the prompt end.
    /// The head digests of short prompts fall back to the whole-ids
    /// digest, exactly like the naive oracle's min(K, len) — including
    /// the empty prompt.
    #[test]
    fn the_head_digests_of_short_prompts_match_the_whole_ids_digest() {
        for len in [0usize, 1, 1023, 1024, 1025, 4095] {
            let ids: Vec<u32> = (0..len).map(|i| 7 + i as u32).collect();
            let d = PromptDigest::of(&ids, 0);
            let oracle = digest(&ids[..len.min(1024)]);
            assert_eq!(d.first_1024, oracle, "len {len}: {d:?}");
            let oracle = digest(&ids[..len.min(4096)]);
            assert_eq!(d.first_4096, oracle, "len {len}: {d:?}");
        }
    }

    #[test]
    fn a_prompt_of_exactly_2048_tokens_still_carries_one_anchor() {
        let ids: Vec<u32> = (0..2048).map(|i| 1000 + i).collect();
        let d = PromptDigest::of(&ids, 0);
        assert_eq!(d.anchors, vec![digest(&ids)], "exact-2048: {d:?}");
    }

    #[test]
    fn a_prompt_of_exactly_4096_tokens_carries_two_anchors() {
        let ids: Vec<u32> = (0..4096).map(|i| 1000 + i).collect();
        let d = PromptDigest::of(&ids, 0);
        assert_eq!(
            d.anchors,
            vec![digest(&ids[..2048]), digest(&ids)],
            "exact-4096: {d:?}"
        );
    }

    /// R3 pin: anchors are CUMULATIVE prefix digests — the second anchor is
    /// the digest of the whole first 4096 tokens, and an early divergence
    /// changes every subsequent anchor, not just the first.
    #[test]
    fn every_anchor_is_the_digest_of_its_full_prefix_and_early_divergence_spreads() {
        let ids: Vec<u32> = (0..6144).map(|i| 1000 + i).collect();
        let d = PromptDigest::of(&ids, 0);
        assert_eq!(
            d.anchors,
            vec![digest(&ids[..2048]), digest(&ids[..4096]), digest(&ids)],
            "cumulative: {d:?}"
        );
        assert_eq!(d.first_1024, digest(&ids[..1024]));
        assert_eq!(d.first_4096, digest(&ids[..4096]));
        let mut diverged = ids.clone();
        diverged[10] ^= 1;
        let e = PromptDigest::of(&diverged, 0);
        assert_ne!(d.anchors[1], e.anchors[1]);
    }

    use super::{
        ACTIVE_KEYS, ActiveBoard, Entry, Outcome, PromptDigest, RecentRing, RequestLog,
        default_clock, millis, rate, render, stepped_clock,
    };
    use crate::EngError;
    use crate::sched::job::{PrefillBankReport, PrefillPieces, PrefixHit, PrefixReport};
    use crate::sched::worker::{Engine, EngineState};
    use crate::server::contract::assert_schema;
    use crate::server::router::router;
    use crate::server::state::AppState;
    use crate::server::testkit::{self, Ending};
    use crate::server::wire::{FinishReason, Usage};
    use axum::Router;
    use axum::http::StatusCode;
    use futures::StreamExt;
    use serde_json::{Value, json};
    use std::io::Write;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    const CALL: &str = "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>";

    /// ROUTE_KEYS minus the cap field: a count_tokens line has no output cap,
    /// so its line never carries `max_tokens_cap_field`.
    const COUNT_KEYS: [&str; 27] = [
        "completion_tokens",
        "decode_tokens_per_second",
        "endpoint",
        "engine",
        "error_code",
        "finish_reason",
        "first_token_margin",
        "lcp_prev_request_tokens",
        "method",
        "model",
        "outcome",
        "prefill_max_piece",
        "prefill_ms",
        "prefill_pieces",
        "prompt_hash_1024",
        "prompt_hash_4096",
        "prompt_hash_anchors",
        "prompt_hash_full",
        "prompt_tokens",
        "queue_wait_ms",
        "request_id",
        "reused_tokens",
        "session",
        "started_at_ms",
        "status",
        "stream",
        "time_to_first_token_ms",
    ];

    /// The keys of every line without a prefix boundary, sorted.
    /// The keys of a route-produced row: the serving path always sets the
    /// prompt digests after the prompt renders.
    const ROUTE_KEYS: [&str; 28] = [
        "completion_tokens",
        "decode_tokens_per_second",
        "endpoint",
        "engine",
        "error_code",
        "finish_reason",
        "first_token_margin",
        "lcp_prev_request_tokens",
        "max_tokens_cap_field",
        "method",
        "model",
        "outcome",
        "prefill_max_piece",
        "prefill_ms",
        "prefill_pieces",
        "prompt_hash_1024",
        "prompt_hash_4096",
        "prompt_hash_anchors",
        "prompt_hash_full",
        "prompt_tokens",
        "queue_wait_ms",
        "request_id",
        "reused_tokens",
        "session",
        "started_at_ms",
        "status",
        "stream",
        "time_to_first_token_ms",
    ];

    const KEYS: [&str; 22] = [
        "completion_tokens",
        "decode_tokens_per_second",
        "endpoint",
        "engine",
        "error_code",
        "finish_reason",
        "first_token_margin",
        "method",
        "model",
        "outcome",
        "prefill_max_piece",
        "prefill_ms",
        "prefill_pieces",
        "prompt_tokens",
        "queue_wait_ms",
        "request_id",
        "reused_tokens",
        "session",
        "started_at_ms",
        "status",
        "stream",
        "time_to_first_token_ms",
    ];

    /// The keys of a line whose request carried a prefix boundary: the keys above plus
    /// the `prefix_*` keys, sorted.
    const PREFIX_KEYS: [&str; 47] = [
        "completion_tokens",
        "decode_tokens_per_second",
        "endpoint",
        "engine",
        "error_code",
        "finish_reason",
        "first_token_margin",
        "lcp_prev_request_tokens",
        "max_tokens_cap_field",
        "method",
        "model",
        "outcome",
        "prefill_max_piece",
        "prefill_ms",
        "prefill_pieces",
        "prefix_bytes",
        "prefix_disk_bytes",
        "prefix_disk_dropped",
        "prefix_disk_failed",
        "prefix_disk_missed",
        "prefix_disk_ms",
        "prefix_disk_written_bytes",
        "prefix_disk_written_entries",
        "prefix_entries",
        "prefix_evictions",
        "prefix_hit",
        "prefix_restore_drops",
        "prefix_save_block_rolls",
        "prefix_save_duplicate_uses",
        "prefix_save_refusals",
        "prefix_save_restored_replaces",
        "prefix_save_room_removals",
        "prefix_source",
        "prefix_uncached_shared",
        "prompt_hash_1024",
        "prompt_hash_4096",
        "prompt_hash_anchors",
        "prompt_hash_full",
        "prompt_tokens",
        "queue_wait_ms",
        "request_id",
        "reused_tokens",
        "session",
        "started_at_ms",
        "status",
        "stream",
        "time_to_first_token_ms",
    ];

    /// A sink that keeps every `write` call apart, so that a test sees how many writes a line took.
    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<Vec<u8>>>>);

    impl Write for Capture {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().expect("capture lock").push(bytes.to_vec());
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Capture {
        fn writes(&self) -> Vec<String> {
            let writes = self.0.lock().expect("capture lock");
            writes
                .iter()
                .map(|bytes| String::from_utf8(bytes.clone()).expect("utf-8 write"))
                .collect()
        }

        /// The lines as JSON. Each write must be one complete line whose keys are exactly the
        /// keys of a request without a prefix boundary, so a stray prefix key fails
        /// here. A caller whose requests carried a boundary and finished calls
        /// `lines_with_prefix` instead.
        fn lines(&self) -> Vec<Value> {
            self.lines_with_keys(&KEYS)
        }

        /// The lines as JSON of requests that carried a prefix boundary and finished: each
        /// write must be one complete line whose keys are exactly the keys of a
        /// boundary request.
        fn lines_with_prefix(&self) -> Vec<Value> {
            self.lines_with_keys(&PREFIX_KEYS)
        }

        /// A written line parsed as JSON with the observability keys (method,
        /// endpoint, prompt digests) removed: the legacy exact-object pins
        /// compare the operational fields; the observability keys have their
        /// own dedicated pins.
        fn row_like(write: &str) -> Value {
            let mut line: Value = serde_json::from_str(write).expect("json line");
            let object = line.as_object_mut().expect("object");
            for key in [
                "method",
                "endpoint",
                // Wall-clock start: real, but no test can pin its value.
                "started_at_ms",
                "prompt_hash_1024",
                "prompt_hash_4096",
                "prompt_hash_full",
                "prompt_hash_anchors",
                "lcp_prev_request_tokens",
            ] {
                object.remove(key);
            }
            line
        }

        fn lines_with_keys(&self, expected: &[&str]) -> Vec<Value> {
            // With the fingerprint switch on, every written line also carries the receipt.
            let mut expected = expected.to_vec();
            if crate::family::execution_identity::process_identity().is_some() {
                expected.push("fifi_execution");
                expected.sort_unstable();
            }
            self.writes()
                .iter()
                .map(|write| {
                    assert!(write.ends_with('\n'), "{write:?}");
                    assert_eq!(write.matches('\n').count(), 1, "{write:?}");
                    let mut line: Value = serde_json::from_str(write).expect("json line");
                    // Every admitted request also carries its budget receipt.
                    if let Some(object) = line.as_object_mut() {
                        object.remove("fifi_budget");
                    }
                    let mut keys: Vec<&str> = line
                        .as_object()
                        .expect("object")
                        .keys()
                        .map(String::as_str)
                        .collect();
                    keys.sort_unstable();
                    assert_eq!(keys, expected, "the keys are not the expected set");
                    line
                })
                .collect()
        }
    }

    fn app(engine: &Engine, context_limit: u32) -> (Router, Capture) {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let capture = Capture::default();
        let entry = testkit::entry("e1", "model-a", engine, context_limit);
        let state = AppState::new(testkit::API_KEY, vec![entry]).with_request_log(capture.clone());
        (router(Arc::new(state)), capture)
    }

    /// A server over one engine with a UNIQUE model name plus its own ring
    /// and request-log capture, so ring tests read exactly their own rows
    /// (the ring is per-`AppState` — no process-global state).
    fn ring_app(engine: &Engine, model: &'static str) -> (Router, RecentRing, Capture) {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let capture = Capture::default();
        let entry = testkit::entry("e1", model, engine, 4_096);
        let state = AppState::new(testkit::API_KEY, vec![entry]).with_request_log(capture.clone());
        let ring = state.recent_ring();
        (router(Arc::new(state)), ring, capture)
    }

    #[test]
    fn the_active_board_tracks_phases_and_clears_when_the_line_is_written() {
        let board = ActiveBoard::new();
        let capture = Capture::default();
        let mut log = RequestLog::new(
            Arc::new(Mutex::new(capture.clone())),
            default_clock(),
            "active-model",
            false,
            12,
            "POST",
            "/v1/chat/completions",
        );
        log.set_id("chatcmpl-active-1");
        log.set_active(board.clone());
        log.set_engine("engine-a");
        log.set_session("session-a");
        log.admit();
        let row = board.rows_oldest_first()[0].clone();
        assert_eq!(row["phase"], "queued", "admitted, not yet taken");
        assert_eq!(row["engine"], "engine-a");
        assert_eq!(row["session"], "session-a");
        log.started();
        assert_eq!(board.rows_oldest_first()[0]["phase"], "prefill");
        log.batch(4);
        log.batch(2);
        let row = board.rows_oldest_first()[0].clone();
        assert_eq!(row["phase"], "decode");
        assert_eq!(row["completion_tokens"], 6);
        let mut keys: Vec<&str> = row
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        let mut expected = ACTIVE_KEYS;
        expected.sort_unstable();
        assert_eq!(
            keys, expected,
            "the row exposes exactly the allowlisted keys"
        );
        log.done(
            FinishReason::Stop,
            &Usage::new(12, 6, 0),
            None,
            None,
            PrefillPieces::default(),
            None,
        );
        assert!(
            board.rows_oldest_first().is_empty(),
            "the written line removes the row"
        );
    }

    #[tokio::test]
    async fn the_recent_requests_route_serves_only_the_allowlisted_keys() {
        let engine = testkit::engine(testkit::script("a"));
        let model = "monitor-ring-only-1";
        let (app, ring, _capture) = ring_app(&engine, model);
        let body = json!({
            "model": model,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        });
        let (status, _headers, _bytes) =
            testkit::send(&app, testkit::post_json("/v1/messages", &body)).await;
        assert_eq!(status, StatusCode::OK);
        let (status, _headers, _bytes) =
            testkit::send(&app, testkit::get("/v1/recent-requests", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let request = testkit::get("/v1/recent-requests", Some(testkit::API_KEY));
        let (status, _headers, bytes) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);
        let reply = testkit::json_of(&bytes);
        // The row carries values this request never set (session, error
        // code): the schema must accept them, as null members.
        assert_schema("RecentRequests", &reply);
        let rows = reply["requests"].as_array().expect("requests array");
        assert_eq!(rows.len(), 1, "this server's ring holds exactly its row");
        let row = &rows[0];
        let mut keys: Vec<&str> = row
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        let mut expected: Vec<_> = super::RING_KEYS
            .into_iter()
            .filter(|key| !key.starts_with("prefill_bank_"))
            .collect();
        expected.sort_unstable();
        assert_eq!(
            keys, expected,
            "the fake executor did not measure expert activity"
        );
        assert_eq!(row["model"], model);
        assert_eq!(row["endpoint"], "/v1/messages");
        assert_eq!(row["outcome"], "ok");
        assert_eq!(&ring.rows_newest_first()[0], row);
        // A second row with a fractional timing proves the schema's number
        // type for the three timing fields on real ring data, not by luck
        // of an integral millisecond.
        ring.push(
            &json!({
                "model": "m", "endpoint": "/v1/messages", "queue_wait_ms": 12.4,
                "prefill_bank_passes": 4, "prefill_bank_misses": 2, "prefill_bank_upload_bytes": 512,
                "prefill_bank_miss_histogram": [0, 1],
            })
            .to_string(),
        );
        let request = testkit::get("/v1/recent-requests", Some(testkit::API_KEY));
        let (status, _headers, bytes) = testkit::send(&app, request).await;
        assert_eq!(status, StatusCode::OK);
        let reply = testkit::json_of(&bytes);
        assert_schema("RecentRequests", &reply);
        let rows = reply["requests"].as_array().expect("requests array");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["queue_wait_ms"].as_f64(), Some(12.4));
        assert_eq!(rows[0]["prefill_bank_passes"], 4);
        assert_eq!(rows[0]["prefill_bank_misses"], 2);
        assert_eq!(rows[0]["prefill_bank_upload_bytes"], 512);
        assert!(rows[0].get("prefill_bank_miss_histogram").is_none());
    }

    #[test]
    fn the_ring_filter_drops_count_tokens_lines_in_push() {
        // N1: exercise the filter where it lives — push() itself. (The
        // count_tokens route wires no ring, so driving the route proved
        // nothing: the test passed even with the filter removed.)
        let ring = RecentRing::new();
        ring.push(
            "{\"endpoint\": \"/v1/messages/count_tokens\", \"model\": \"m\", \"prompt_tokens\": 3}",
        );
        assert!(
            ring.rows_newest_first().is_empty(),
            "Claude Code floods count_tokens; it must not inflate the panel"
        );
        ring.push("{\"endpoint\": \"/v1/messages\", \"model\": \"m\", \"prompt_tokens\": 3}");
        assert_eq!(ring.rows_newest_first().len(), 1, "a served line lands");
    }

    /// A ring row is EXACTLY the written log line reduced to the
    /// allowlist — the capture sink holds the line, the state holds the row.
    #[tokio::test]
    async fn a_ring_row_equals_the_log_line_reduced_to_the_allowlist() {
        let engine = testkit::engine(testkit::script("a"));
        let model = "monitor-ring-only-3";
        let (app, ring, capture) = ring_app(&engine, model);
        let body = json!({
            "model": model,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        });
        let (status, _headers, _bytes) =
            testkit::send(&app, testkit::post_json("/v1/messages", &body)).await;
        assert_eq!(status, StatusCode::OK);
        let line: Value =
            serde_json::from_str(capture.writes().first().expect("one line")).expect("json");
        let mut expected = serde_json::Map::new();
        for key in super::RING_KEYS {
            if let Some(value) = line.get(key) {
                expected.insert(key.to_string(), value.clone());
            }
        }
        assert_eq!(
            ring.rows_newest_first()[0],
            Value::Object(expected),
            "the row is the line minus everything the allowlist does not name"
        );
    }

    #[test]
    fn the_ring_keeps_only_the_last_ring_cap_rows() {
        let ring = RecentRing::new();
        for i in 0..70u32 {
            ring.push(
                &format!(
                    "{{\"endpoint\": \"/v1/messages\", \"model\": \"ring-cap-only\", \"prompt_tokens\": {i}}}"
                ),
            );
        }
        let rows = ring.rows_newest_first();
        assert_eq!(rows.len(), super::RING_CAP, "the ring is capped");
        let tokens: Vec<&Value> = rows.iter().map(|row| &row["prompt_tokens"]).collect();
        assert_eq!(tokens[0], 69, "newest first");
        assert_eq!(
            tokens.last().copied(),
            Some(&Value::from(6)),
            "a row older than the cap is gone"
        );
        assert!(!tokens.iter().any(|value| *value == 5), "row 5 was evicted");
    }

    fn request(extra: Value) -> Value {
        let mut body = json!({"model": "model-a", "messages": [{"role": "user", "content": "hi"}]});
        for (key, value) in extra.as_object().expect("object").iter() {
            body[key] = value.clone();
        }
        body
    }

    #[tokio::test]
    async fn count_tokens_writes_one_ok_line() {
        let engine = testkit::engine(Vec::new());
        let (app, capture) = app(&engine, 4_096);
        let body = request(json!({}));
        let (status, _headers, bytes) =
            testkit::send(&app, testkit::post_json("/v1/messages/count_tokens", &body)).await;
        assert_eq!(status, StatusCode::OK);
        let reply = testkit::json_of(&bytes);
        let lines = capture.lines_with_keys(&COUNT_KEYS);
        assert_eq!(lines.len(), 1, "one line per count_tokens request");
        let line = &lines[0];
        assert_eq!(line["status"], 200);
        assert_eq!(line["outcome"], "ok");
        assert_eq!(line["prompt_tokens"], reply["input_tokens"]);
        assert_eq!(line["completion_tokens"], 0);
        assert_eq!(line["finish_reason"], Value::Null);
        assert_eq!(line["stream"], false);
        assert_eq!(line["method"], "POST");
        assert_eq!(line["endpoint"], "/v1/messages/count_tokens");
        assert!(
            line["prompt_hash_full"].is_string(),
            "the count carries the prompt digests too: a count_tokens prompt is exactly the next generation prompt"
        );
        let (_status, _headers, _bytes) =
            testkit::send(&app, testkit::post_json("/v1/messages/count_tokens", &body)).await;
        let lines = capture.lines_with_keys(&COUNT_KEYS);
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[1]["lcp_prev_request_tokens"],
            lines[1]["prompt_tokens"]
        );
    }

    #[tokio::test]
    async fn the_token_routes_write_one_ok_line_each_and_failures_write_none() {
        let engine = testkit::engine(Vec::new());
        let (app, capture) = app(&engine, 4_096);
        let hi = json!([{"role": "user", "content": "hi"}]);
        let calls = [
            (
                "/v1/token/encode",
                json!({"model": "model-a", "text": "hi!"}),
                3,
            ),
            (
                "/v1/token/decode",
                json!({"model": "model-a", "tokens": [104, 105]}),
                2,
            ),
            (
                "/v1/apply-template",
                json!({"model": "model-a", "messages": hi}),
                0,
            ),
        ];
        for (uri, body, _) in &calls {
            let (status, _headers, _bytes) =
                testkit::send(&app, testkit::post_json(uri, body)).await;
            assert_eq!(status, StatusCode::OK, "{uri}");
        }
        let failed = json!({"model": "model-a", "tokens": "x"});
        testkit::send(&app, testkit::post_json("/v1/token/decode", &failed)).await;
        let lines: Vec<Value> = capture
            .writes()
            .iter()
            .map(|write| serde_json::from_str(write).expect("json line"))
            .collect();
        assert_eq!(lines.len(), 3, "one line per served request: {lines:?}");
        for (line, (uri, _, tokens)) in lines.iter().zip(&calls) {
            assert_eq!(line["endpoint"], *uri);
            assert_eq!(line["method"], "POST");
            assert_eq!(line["status"], 200);
            assert_eq!(line["outcome"], "ok");
            assert_eq!(line["model"], "model-a");
            assert_eq!(line["stream"], false);
            assert_eq!(line["prompt_tokens"], *tokens);
            assert_eq!(line["completion_tokens"], 0);
            assert_eq!(line["finish_reason"], Value::Null);
        }
    }

    #[test]
    fn prompt_digests_are_stable_truncated_and_anchored() {
        let ids: Vec<u32> = (0..5000).map(|i| u32::try_from(i).unwrap()).collect();
        let first = PromptDigest::of(&ids, 7);
        let second = PromptDigest::of(&ids, 7);
        assert_eq!(first.first_1024, second.first_1024, "same ids, same digest");
        assert_eq!(first.first_1024.len(), 16, "truncated to 16 hex chars");
        assert_ne!(first.first_1024, first.first_4096, "different heads differ");
        assert_ne!(first.full, first.first_4096, "full differs from any head");
        // Anchors at 2048 and 4096, not at 5000 (only full blocks).
        assert_eq!(first.anchors.len(), 2, "one anchor per full 2048 block");
        // A different tail changes the full digest and the last anchor, not
        // the first head.
        let mut other = ids.clone();
        other[4999] = 99;
        let changed = PromptDigest::of(&other, 0);
        assert_eq!(changed.first_1024, first.first_1024, "head unaffected");
        assert_ne!(changed.full, first.full, "full digest follows the tail");
        // A divergent prefix at token 5: heads, anchors, and full all move.
        let mut early = ids.clone();
        early[5] = 99;
        let early_digest = PromptDigest::of(&early, 0);
        assert_ne!(early_digest.first_1024, first.first_1024);
        assert_ne!(early_digest.anchors.first(), first.anchors.first());
        // The LCP is carried verbatim; with_lcp overrides only the LCP field.
        let with_lcp = PromptDigest::of(&ids, 4242);
        assert_eq!(with_lcp.lcp_prev_request, 4242);
        let cleared = with_lcp.clone().with_lcp(0);
        assert_eq!(cleared.lcp_prev_request, 0);
        assert_eq!(cleared.first_1024, with_lcp.first_1024);
        assert_eq!(cleared.first_4096, with_lcp.first_4096);
        assert_eq!(cleared.full, with_lcp.full);
        assert_eq!(cleared.anchors, with_lcp.anchors);
    }

    #[test]
    fn a_line_carries_the_route_and_the_prompt_digests() {
        let capture = Capture::default();
        let ids: Vec<u32> = (0..3000).map(|i| u32::try_from(i + 100).unwrap()).collect();
        let mut log = RequestLog::new(
            Arc::new(Mutex::new(capture.clone())),
            default_clock(),
            "m",
            false,
            3000,
            "POST",
            "/v1/messages",
        );
        log.set_prompt_digests(&ids, 2999);
        log.done(
            FinishReason::Stop,
            &Usage::new(3000, 0, 0),
            None,
            None,
            PrefillPieces::default(),
            None,
        );
        let line = &capture.lines_with_keys(&COUNT_KEYS)[0];
        assert_eq!(line["method"], "POST");
        assert_eq!(line["endpoint"], "/v1/messages");
        assert_eq!(line["prompt_hash_1024"].as_str().map(str::len), Some(16));
        assert_eq!(line["lcp_prev_request_tokens"], 2999);
        assert_eq!(
            line["prompt_hash_anchors"].as_array().map(Vec::len),
            Some(1),
            "one anchor for 3000 tokens"
        );
        assert!(line["prompt_hash_full"].is_string());
    }

    #[tokio::test]
    async fn a_messages_route_request_logs_its_endpoint() {
        let engine = testkit::engine(testkit::script("a"));
        let (app, capture) = app(&engine, 4_096);
        let body = json!({
            "model": "model-a",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
        });
        let (status, _headers, _bytes) =
            testkit::send(&app, testkit::post_json("/v1/messages", &body)).await;
        assert_eq!(status, StatusCode::OK);
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert_eq!(lines[0]["method"], "POST");
        assert_eq!(lines[0]["endpoint"], "/v1/messages");
        assert!(
            lines[0]["prompt_hash_full"].is_string(),
            "digests flow on the messages route"
        );
    }

    /// The keys of a written line without the execution receipt and the budget receipt, which
    /// ride on their own terms.
    fn keys_without_receipt(line: &Value) -> Vec<&str> {
        line.as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .filter(|key| *key != "fifi_execution" && *key != "fifi_budget")
            .collect()
    }

    fn empty_entry() -> Entry<'static> {
        Entry {
            method: None,
            endpoint: None,
            digests: None,
            request_id: None,
            model: "m",
            engine: None,
            session: None,
            started_at_ms: 0,
            queue_wait: None,
            prefill: None,
            cap_source: None,
            stream: false,
            first_token_margin: None,
            status: None,
            outcome: Outcome::Cancelled,
            error_code: None,
            finish_reason: None,
            prompt_tokens: 0,
            completion_tokens: 0,
            reused_tokens: 0,
            first_token: None,
            decode: None,
            prefix: None,
            prefill_bank: None,
            dormant: None,
            prefill_pieces: PrefillPieces::default(),
            session_park: None,
            execution: None,
            budget: None,
            decision_meta: None,
        }
    }

    #[test]
    fn the_session_park_keys_render_only_with_a_report() {
        let mut entry = empty_entry();
        let bare: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert!(bare.get("session_park_gdn_anchors_live").is_none());
        entry.session_park = Some(super::SessionParkReport {
            gdn_anchors_live: 3,
            gdn_anchors_bytes: 12_288,
            gdn_anchors_evicted_total: 1,
            block_dedup_reused_total: 4,
            block_writes_total: 2,
            reclaimed_vram_bytes_total: 65_536,
            reclaimed_cells_total: 1024,
            restore_count_peer: 0,
            restore_count_host_ram: 2,
            restore_count_nvme: 1,
            peak_allocated_cells: 2048,
            alloc_deferrals_total: 0,
        });
        let line: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert_eq!(line["session_park_gdn_anchors_live"], 3);
        assert_eq!(line["session_park_gdn_anchors_bytes"], 12_288);
        assert_eq!(line["session_park_gdn_anchors_evicted"], 1);
        assert_eq!(line["session_park_block_dedup_reused"], 4);
        assert_eq!(line["session_park_block_writes"], 2);
        assert_eq!(line["session_park_reclaimed_vram_bytes"], 65_536);
        assert_eq!(line["session_park_reclaimed_cells"], 1024);
        assert_eq!(line["session_park_restore_host_ram"], 2);
        assert_eq!(line["session_park_restore_nvme"], 1);
        assert_eq!(line["session_park_peak_allocated_cells"], 2048);
        assert_eq!(line["session_park_alloc_deferrals"], 0);
    }

    #[test]
    fn the_prefill_bank_keys_render_only_with_a_report() {
        let mut entry = empty_entry();
        let bare: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert!(bare.get("prefill_bank_misses").is_none());
        assert_eq!(bare["prefill_pieces"], 0);
        assert_eq!(bare["prefill_max_piece"], 0);
        // The decode-side pick counters were removed with the lifetime semantics.
        entry.prefill_bank = Some(PrefillBankReport {
            passes: 4,
            misses: 2,
            miss_histogram: vec![2, 1, 1],
            route_histogram: vec![1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            upload_bytes: 123_456,
            upload_ns: 1_070_000_000,
        });
        let line: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert_eq!(line["prefill_bank_passes"], 4);
        assert!(line.get("prefill_bank_picks").is_none());
        assert_eq!(line["prefill_bank_misses"], 2);
        assert_eq!(line["prefill_bank_miss_histogram"], json!([2, 1, 1]));
        assert_eq!(
            line["prefill_bank_route_histogram"],
            json!([1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        assert_eq!(line["prefill_bank_upload_bytes"], 123_456);
        assert_eq!(line["prefill_bank_upload_ns"], 1_070_000_000);
    }

    #[test]
    fn the_dormant_keys_render_only_with_a_report_and_peer_keys_only_when_active() {
        use crate::sched::job::{DormantReport, PeerTierReport};

        let mut entry = empty_entry();
        let bare: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert!(bare.get("dormant_mode").is_none());
        assert!(bare.get("dormant_peer_blocks_parked").is_none());

        let mut report = DormantReport {
            mode: "exact",
            compacted: false,
            hot_kv_bytes: 64_000,
            dense_kv_bytes: 128_000,
            peak_park_bytes: 32_000,
            nvme_write_bytes: 8_192,
            nvme_read_bytes: 4_096,
            blocks_demoted: 12,
            blocks_promoted: 7,
            fault_visits: 3,
            zero_fault_visits: 9,
            recall_us_p50: 125,
            recall_us_p95: 450,
            recall_us_p99: 910,
            recall_us_mean: 200,
            recall_us_total: 6_000,
            recall_us_samples: 30,
            recall_us_window_samples: 30,
            recall_us_window_cap: 4_096,
            cold_waves: 12,
            cold_waves_overlapped: 11,
            cold_wave_host_waits: 1,
            cold_wave_host_wait_us: 40,
            prefill_select_us: 1_234,
            prefill_waves_us: 5_678,
            peer: PeerTierReport::default(),
        };
        entry.dormant = Some(report);
        let line: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert_eq!(line["dormant_mode"], "exact");
        assert_eq!(line["dormant_compacted"], false);
        assert_eq!(line["dormant_hot_kv_bytes"], 64_000);
        assert_eq!(line["dormant_peak_park_bytes"], 32_000);
        assert_eq!(line["dormant_nvme_write_bytes"], 8_192);
        assert_eq!(line["dormant_nvme_read_bytes"], 4_096);
        assert_eq!(line["dormant_blocks_demoted"], 12);
        assert_eq!(line["dormant_blocks_promoted"], 7);
        assert_eq!(line["dormant_recall_us_p50"], 125);
        assert_eq!(line["dormant_recall_us_p95"], 450);
        assert_eq!(line["dormant_recall_us_total"], 6_000);
        assert_eq!(line["dormant_recall_us_samples"], 30);
        assert_eq!(line["dormant_recall_us_window_samples"], 30);
        assert_eq!(line["dormant_recall_us_window_cap"], 4_096);
        assert_eq!(line["dormant_cold_waves"], 12);
        assert_eq!(line["dormant_cold_waves_overlapped"], 11);
        assert_eq!(line["dormant_cold_wave_host_waits"], 1);
        assert_eq!(line["dormant_cold_wave_host_wait_us"], 40);
        assert_eq!(line["dormant_prefill_select_us"], 1_234);
        assert_eq!(line["dormant_prefill_waves_us"], 5_678);
        assert!(line.get("dormant_peer_blocks_parked").is_none());

        report.peer = PeerTierReport {
            blocks_parked: 5,
            blocks_recalled: 2,
            blocks_spilled: 1,
            bytes_h2p: 40_960,
            bytes_p2h: 16_384,
            bytes_spilled: 8_192,
        };
        entry.dormant = Some(report);
        let peer_line: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert_eq!(peer_line["dormant_peer_blocks_parked"], 5);
        assert_eq!(peer_line["dormant_peer_blocks_recalled"], 2);
        assert_eq!(peer_line["dormant_peer_blocks_spilled"], 1);
        assert_eq!(peer_line["dormant_peer_bytes_h2p"], 40_960);
        assert_eq!(peer_line["dormant_peer_bytes_p2h"], 16_384);
        assert_eq!(peer_line["dormant_peer_bytes_spilled"], 8_192);
    }

    #[test]
    fn the_line_holds_every_key_with_the_given_values() {
        let entry = Entry {
            request_id: Some("chatcmpl-0000000000000007"),
            model: "demo",
            engine: None,
            session: None,
            started_at_ms: 0,
            queue_wait: None,
            prefill: None,
            stream: true,
            cap_source: Some("max_completion_tokens"),
            status: Some(200),
            outcome: Outcome::Ok,
            finish_reason: Some(FinishReason::Length),
            prompt_tokens: 21,
            completion_tokens: 10,
            reused_tokens: 3,
            first_token: Some(Duration::from_millis(1500)),
            decode: Some((9, Duration::from_secs(2))),
            ..empty_entry()
        };
        let line: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert_eq!(
            line,
            json!({
                "method": null,
                "endpoint": null,
                "request_id": "chatcmpl-0000000000000007",
                "model": "demo",
                "engine": null,
                "session": null,
                "started_at_ms": 0,
                "stream": true,
                "max_tokens_cap_field": "max_completion_tokens",
                "status": 200,
                "outcome": "ok",
                "error_code": null,
                "finish_reason": "length",
                "prompt_tokens": 21,
                "completion_tokens": 10,
                "reused_tokens": 3,
                "prefill_pieces": 0,
                "prefill_max_piece": 0,
                "first_token_margin": null,
                "queue_wait_ms": null,
                "prefill_ms": null,
                "time_to_first_token_ms": 1500.0,
                "decode_tokens_per_second": 4.5,
            })
        );
    }

    #[test]
    fn the_line_gives_null_for_every_value_that_the_request_never_had() {
        let line: Value = serde_json::from_str(&render(&empty_entry())).expect("json");
        // The cap key is omitted, not null, when the log never said.
        assert!(line.get("max_tokens_cap_field").is_none(), "{line}");
        for key in [
            "request_id",
            "status",
            "error_code",
            "finish_reason",
            "queue_wait_ms",
            "prefill_ms",
            "time_to_first_token_ms",
            "decode_tokens_per_second",
        ] {
            assert_eq!(line[key], Value::Null, "{key} in {line}");
        }
        assert_eq!(line["outcome"], "cancelled");
        assert_eq!(line["prompt_tokens"], 0);
    }

    #[test]
    fn a_rate_needs_a_token_and_a_span_and_times_keep_one_decimal() {
        assert_eq!(rate(0, Duration::from_secs(1)), None);
        assert_eq!(rate(5, Duration::ZERO), None);
        assert_eq!(rate(1, Duration::from_secs(3)), Some(0.33));
        assert_eq!(millis(Duration::from_micros(1234)), 1.2);
        assert_eq!(millis(Duration::from_micros(1999)), 2.0);
    }

    fn stamped_line(step: Duration, batches: u32) -> Value {
        let capture = Capture::default();
        let mut log = RequestLog::new(
            Arc::new(Mutex::new(capture.clone())),
            stepped_clock(step),
            "model-a",
            false,
            21,
            "GET",
            "/v1/test",
        );
        log.admit();
        for _ in 0..batches {
            log.batch(1);
        }
        log.done(
            FinishReason::Length,
            &Usage::new(21, batches, 0),
            None,
            None,
            PrefillPieces {
                count: 94,
                max_rows: 256,
            },
            None,
        );
        drop(log);
        let mut lines = capture.lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        lines.remove(0)
    }

    #[test]
    fn a_stamped_line_holds_the_counts_of_its_batches() {
        let line = stamped_line(Duration::from_millis(2), 3);
        assert_eq!(line["prompt_tokens"], 21, "{line}");
        assert_eq!(line["completion_tokens"], 3, "{line}");
        assert_eq!(line["reused_tokens"], 0, "{line}");
    }

    /// The one bound check of the rate computation, on fixed synthetic timings: 10 decode tokens
    /// over 20 ms give exactly the 500 tokens per second bound, and a zero duration gives the
    /// documented fallback of no rate.
    #[test]
    fn the_rate_computation_holds_its_bound_on_fixed_timings_and_a_zero_duration_gives_no_rate() {
        let fast = stamped_line(Duration::from_millis(2), 11);
        assert_eq!(fast["decode_tokens_per_second"], 500.0, "{fast}");
        let flat = stamped_line(Duration::ZERO, 11);
        assert_eq!(flat["decode_tokens_per_second"], Value::Null, "{flat}");
    }

    /// A line whose request carried a prefix boundary carries the prefix keys with the
    /// report of its job.
    ///
    /// Mutation check (the keys-without-a-boundary patch): rendering the prefix keys
    /// unconditionally makes the byte-for-byte test of a boundary-free request fail.
    #[test]
    fn a_line_of_a_request_with_a_boundary_carries_the_four_prefix_keys() {
        let entry = Entry {
            prefix: Some(PrefixReport {
                entries: 3,
                bytes: 422_379_520,
                hit: PrefixHit::Root,
                uncached_shared: 6,
                shadow: None,
                restore_drops: 0,
                evictions: 0,
                save_side: crate::family::session::SaveSideTotals::default(),
                tier: Default::default(),
            }),
            ..empty_entry()
        };
        let line: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert_eq!(
            line,
            json!({
                "request_id": null,
                "method": null,
                "endpoint": null,
                "model": "m",
                "engine": null,
                "session": null,
                "started_at_ms": 0,
                "stream": false,
                "status": null,
                "outcome": "cancelled",
                "error_code": null,
                "finish_reason": null,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reused_tokens": 0,
                "prefill_pieces": 0,
                "prefill_max_piece": 0,
                "first_token_margin": null,
                "queue_wait_ms": null,
                "prefill_ms": null,
                "time_to_first_token_ms": null,
                "decode_tokens_per_second": null,
                "prefix_hit": "root",
                "prefix_entries": 3,
                "prefix_bytes": 422379520,
                "prefix_restore_drops": 0,
                "prefix_evictions": 0,
                "prefix_source": "none",
                "prefix_disk_bytes": 0,
                "prefix_disk_ms": 0,
                "prefix_disk_written_entries": 0,
                "prefix_disk_written_bytes": 0,
                "prefix_disk_dropped": 0,
                "prefix_disk_missed": 0,
                "prefix_disk_failed": 0,
                "prefix_save_room_removals": 0,
                "prefix_save_refusals": 0,
                "prefix_save_duplicate_uses": 0,
                "prefix_save_block_rolls": 0,
                "prefix_save_restored_replaces": 0,
                "prefix_uncached_shared": 6,
            })
        );
    }

    /// A report with a shadow section renders the six shadow keys after the prefix keys: what a
    /// block-granular restore could have used beside what the exact-key restore took. A report
    /// without one renders none of them.
    #[test]
    fn a_line_of_a_shadowed_report_carries_the_shadow_keys() {
        let entry = Entry {
            prefix: Some(PrefixReport {
                entries: 1,
                bytes: 1_000,
                hit: PrefixHit::Miss,
                uncached_shared: 6,
                shadow: Some(crate::family::session::ShadowLcp {
                    block_lcp_128: 128,
                    block_lcp_256: 0,
                    usable_checkpoint_tokens: 0,
                    divergence_offset: 200,
                    reason: crate::family::session::ShadowReason::NoUsableCheckpoint,
                    token_comparisons: 201,
                }),
                restore_drops: 0,
                evictions: 0,
                save_side: crate::family::session::SaveSideTotals::default(),
                tier: Default::default(),
            }),
            ..empty_entry()
        };
        let line: Value = serde_json::from_str(&render(&entry)).expect("json");
        assert_eq!(line["shadow_block_lcp_128_tokens"], 128, "{line}");
        assert_eq!(line["shadow_block_lcp_256_tokens"], 0, "{line}");
        assert_eq!(line["shadow_usable_checkpoint_tokens"], 0, "{line}");
        assert_eq!(line["shadow_divergence_offset_tokens"], 200, "{line}");
        assert_eq!(line["shadow_reason"], "no-usable-checkpoint", "{line}");
        assert_eq!(line["shadow_token_comparisons"], 201, "{line}");
        // A report without a shadow section renders no shadow key.
        let plain = Entry {
            prefix: Some(PrefixReport {
                entries: 1,
                bytes: 1_000,
                hit: PrefixHit::Miss,
                uncached_shared: 6,
                ..PrefixReport::default()
            }),
            ..empty_entry()
        };
        let plain_line = render(&plain);
        assert!(!plain_line.contains("shadow_"), "{plain_line}");
    }

    #[test]
    fn a_line_goes_out_in_one_write_and_the_drop_adds_none() {
        let capture = Capture::default();
        let sink = Arc::new(Mutex::new(capture.clone()));
        let mut log = RequestLog::new(sink, default_clock(), "m", false, 4, "GET", "/v1/test");
        log.set_id("chatcmpl-9");
        log.admit();
        log.batch(0);
        log.batch(1);
        log.batch(2);
        log.done(
            FinishReason::Stop,
            &Usage::new(4, 3, 1),
            None,
            None,
            PrefillPieces::default(),
            None,
        );
        drop(log);
        let lines = capture.lines();
        assert_eq!(lines.len(), 1, "{:?}", capture.writes());
        assert_eq!(lines[0]["request_id"], "chatcmpl-9");
        assert_eq!(lines[0]["completion_tokens"], 3);
        assert_eq!(lines[0]["reused_tokens"], 1);
        assert_eq!(lines[0]["finish_reason"], "stop");
    }

    struct Broken;

    impl Write for Broken {
        fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_sink_that_fails_loses_the_line_and_nothing_else() {
        let mut log = RequestLog::new(
            Arc::new(Mutex::new(Broken)),
            default_clock(),
            "m",
            false,
            4,
            "GET",
            "/v1/test",
        );
        log.done(
            FinishReason::Stop,
            &Usage::new(4, 0, 0),
            None,
            None,
            PrefillPieces::default(),
            None,
        );
        drop(log);
    }

    #[tokio::test]
    async fn a_non_streaming_reply_writes_one_line_with_its_counts_and_timings() {
        let probes = testkit::probes(Duration::ZERO);
        let (app, capture) = app(&probes.engine, 100_000);
        let body = request(json!({"temperature": 0, "max_tokens": 5}));
        let post = testkit::post_json("/v1/chat/completions", &body);
        let (status, _headers, bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::OK);
        let reply = testkit::json_of(&bytes);
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["request_id"], reply["id"]);
        assert_eq!(line["model"], "model-a");
        assert_eq!(line["stream"], false);
        assert_eq!(line["status"], 200);
        assert_eq!(line["outcome"], "ok");
        assert_eq!(line["error_code"], Value::Null);
        assert_eq!(line["finish_reason"], "length");
        assert_eq!(line["prompt_tokens"], reply["usage"]["prompt_tokens"]);
        assert_eq!(line["prompt_tokens"], 21);
        assert_eq!(line["completion_tokens"], 5);
        assert_eq!(line["reused_tokens"], 0);
        assert_eq!(line["queue_wait_ms"], 2.0);
        assert_eq!(line["prefill_ms"], 2.0);
        // The clock of a test request stamps every moment 2 ms after the last, so the timings are
        // exact: the first token needs 2 ms, and the 4 later tokens need 8 ms, which gives exactly
        // 500 tokens per second, the cap that the wall-clock test flaked on.
        assert_eq!(line["time_to_first_token_ms"], 4.0, "{line}");
        assert_eq!(line["decode_tokens_per_second"], 500.0, "{line}");
    }

    #[tokio::test]
    async fn the_line_of_a_request_that_reused_a_prefix_reports_the_reused_tokens() {
        let engine = testkit::engine([testkit::script("a"), testkit::script("b")].concat());
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let capture = Capture::default();
        let mut entry = testkit::entry("e1", "model-a", &engine, 100_000);
        entry.prefix_reuse = true;
        let state = AppState::new(testkit::API_KEY, vec![entry]).with_request_log(capture.clone());
        let app = router(Arc::new(state));
        let first = request(json!({}));
        let mut second = request(json!({}));
        second["messages"] = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "more"},
        ]);
        let mut replies = Vec::new();
        for body in [first, second] {
            let post = testkit::post_json("/v1/chat/completions", &body);
            let (status, _headers, bytes) = testkit::send(&app, post).await;
            assert_eq!(status, StatusCode::OK);
            replies.push(testkit::json_of(&bytes));
        }
        let lines = capture.lines_with_prefix();
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[0]["reused_tokens"], 0, "first line");
        assert_eq!(lines[1]["reused_tokens"], 10, "second line");
        assert_eq!(
            lines[1]["reused_tokens"],
            replies[1]["usage"]["reused_tokens"]
        );
    }

    fn prefix_app(engine: &Engine) -> (Router, Capture) {
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let capture = Capture::default();
        let mut entry = testkit::entry("e1", "model-a", engine, 4_096);
        entry.prefix_reuse = true;
        let state = AppState::new(testkit::API_KEY, vec![entry]).with_request_log(capture.clone());
        (router(Arc::new(state)), capture)
    }

    /// Two conversations that share a system prompt of 2,100 "a" bytes; the first user turn is
    /// "hi", the second "yo". Under the fixture tokenizer every ASCII byte is one id and every
    /// special marker is one id, so the system message renders as `<|im_start|>` (1) +
    /// "system\n" (7) + 2,100 + `<|im_end|>` (1) + "\n" (1) = 2,110 ids (the root), each user
    /// turn as `<|im_start|>` (1) + "user\n" + content + `<|im_end|>` (1) + "\n" (1) = 10 ids,
    /// and the generation tail `<|im_start|>assistant\n` as 11 ids: every prompt holds 2,131
    /// ids with its boundary (the tip) at 2,120. The two user turns share the six header ids
    /// 2,110..2,115 (`<|im_start|>` + "user\n") and diverge at the seventh ("y" against
    /// "h"), so the second conversation restores the root, shares 6 ids with the stored tip
    /// beyond it, and restores no tip.
    fn same_system_conversations() -> [Value; 2] {
        let system = "a".repeat(2_100);
        let turn = |content: &str| {
            request(json!({"messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ]}))
        };
        [turn("hi"), turn("yo")]
    }

    #[tokio::test]
    async fn the_first_request_with_a_boundary_logs_a_miss_and_the_two_entries() {
        let engine = testkit::engine_with_prefix_limits(
            [testkit::script("a"), testkit::script("b")].concat(),
            2,
            6,
        );
        let (app, capture) = prefix_app(&engine);
        let first = same_system_conversations();
        let post = testkit::post_json("/v1/chat/completions", &first[0]);
        let (status, _headers, bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::OK);
        let reply = testkit::json_of(&bytes);
        let lines = capture.lines_with_prefix();
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["prompt_tokens"], 2_131, "{line}");
        // The store was empty at the restore and holds the root and the tip after the prefill:
        // the worker takes the report after the job's save points.
        assert_eq!(line["prefix_hit"], "miss", "{line}");
        assert_eq!(line["prefix_entries"], 2, "the root and the tip, {line}");
        // The fake charges a flat 1,000 bytes per stored entry, and the value flows
        // worker → `JobUsage` → the reply pump → this line.
        assert_eq!(
            line["prefix_bytes"], 2_000,
            "two entries at 1,000 charged bytes each, {line}"
        );
        assert_eq!(line["prefix_uncached_shared"], 0, "{line}");
        // The rendered line itself, not only its parsed keys: the old keys in
        // their render order, then the prefix keys in theirs, in one write.
        let want = json!({
            "request_id": reply["id"],
            "model": "model-a",
            "engine": "e1",
                "session": null,
            "stream": false,
            "status": 200,
            "outcome": "ok",
            "error_code": null,
            "finish_reason": "stop",
            "prompt_tokens": 2_131,
            "completion_tokens": 2,
            "reused_tokens": 0,
            "prefill_pieces": 7,
            "prefill_max_piece": 512,
            "first_token_margin": null,
            "queue_wait_ms": 2.0,
            "prefill_ms": 2.0,
            "time_to_first_token_ms": 4.0,
            "decode_tokens_per_second": 500.0,
            "max_tokens_cap_field": "default",
            "prefix_hit": "miss",
            "prefix_entries": 2,
            "prefix_bytes": 2_000,
            "prefix_restore_drops": 0,
            "prefix_evictions": 0,
            "prefix_source": "none",
            "prefix_disk_bytes": 0,
            "prefix_disk_ms": 0,
            "prefix_disk_written_entries": 0,
            "prefix_disk_written_bytes": 0,
            "prefix_disk_dropped": 0,
            "prefix_disk_missed": 0,
            "prefix_disk_failed": 0,
            "prefix_save_room_removals": 0,
            "prefix_save_refusals": 0,
            "prefix_save_duplicate_uses": 0,
            "prefix_save_block_rolls": 0,
            "prefix_save_restored_replaces": 0,
            "prefix_uncached_shared": 0,
        });
        let mut got = Capture::row_like(&capture.writes()[0]);
        // The receipt rides on its own terms; the rest of the line stays byte for byte.
        got.as_object_mut()
            .expect("object")
            .remove("fifi_execution");
        got.as_object_mut().expect("object").remove("fifi_budget");
        assert_eq!(got, want);
    }

    #[tokio::test]
    async fn the_second_conversation_with_the_same_system_prompt_logs_the_root_hit() {
        let engine = testkit::engine_with_prefix_limits(
            [testkit::script("a"), testkit::script("b")].concat(),
            2,
            6,
        );
        let (app, capture) = prefix_app(&engine);
        for body in same_system_conversations() {
            let post = testkit::post_json("/v1/chat/completions", &body);
            let (status, _headers, _bytes) = testkit::send(&app, post).await;
            assert_eq!(status, StatusCode::OK);
        }
        let lines = capture.lines_with_prefix();
        assert_eq!(lines.len(), 2, "{lines:?}");
        let line = &lines[1];
        assert_eq!(
            line["reused_tokens"], 2_110,
            "the root covers the system prompt"
        );
        assert_eq!(line["prefix_hit"], "root", "the root restored, not a tip");
        // The tip of the first conversation shares the template header
        // `<|im_start|>user\n` — the ids 2,110..2,115 — with the second conversation's user
        // turn "yo" before the two diverge ("y" against "h"), so the longest common prefix
        // with the stored tip is 2,116 tokens: 6 beyond the restored root are shared with a
        // stored key that no checkpoint covered.
        assert_eq!(
            line["prefix_uncached_shared"], 6,
            "the header of the user turn is shared but uncached, {line}"
        );
        assert_eq!(
            line["prefix_entries"], 3,
            "the root and the two tips, {line}"
        );
        assert_eq!(
            line["prefix_bytes"], 3_000,
            "three entries at 1,000 charged bytes each, {line}"
        );
    }

    /// A line of a request that never read its job's `Finished` event carries no prefix keys: a
    /// stream that the client drops is cancelled, so the pump reads no report even though the
    /// request had a boundary and the engine had a store.
    ///
    /// Mutation check: emitting the prefix keys whenever the boundary flag is set (with a
    /// zeroed report) fails the keys row.
    #[tokio::test]
    async fn a_cancelled_request_with_a_boundary_logs_no_prefix_keys() {
        let engine = testkit::engine_with_prefix_limits(testkit::script(&"a".repeat(2_100)), 2, 6);
        let (app, capture) = prefix_app(&engine);
        let first = same_system_conversations();
        let mut body = request(json!({"stream": true}));
        body["messages"] = first[0]["messages"].clone();
        let post = testkit::post_json("/v1/chat/completions", &body);
        let response = tower::ServiceExt::oneshot(app.clone(), post)
            .await
            .expect("response");
        let mut frames = response.into_body().into_data_stream();
        // The role chunk and the first content chunk show that the pump read a batch.
        for _ in 0..2 {
            frames.next().await.expect("a frame").expect("frame bytes");
        }
        drop(frames);
        testkit::wait_until("the cancelled line", || !capture.writes().is_empty());
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["outcome"], "cancelled", "{line}");
        let mut keys = keys_without_receipt(line);
        keys.sort_unstable();
        assert_eq!(
            keys, ROUTE_KEYS,
            "a cancelled request logs the route keys and no prefix key"
        );
    }

    /// A request that the server refused before admission never ran a job, so it carries no
    /// prefix keys either, although its engine entry turns `prefix_reuse` on.
    ///
    /// Mutation check: emitting the prefix keys whenever the boundary flag is set (with a
    /// zeroed report) fails the keys row.
    #[tokio::test]
    async fn a_refused_request_with_a_boundary_engine_logs_no_prefix_keys() {
        let engine = testkit::engine_with_prefix_limits(Vec::new(), 2, 6);
        testkit::wait_for_state(&engine.handle(), EngineState::Ready);
        let capture = Capture::default();
        let mut entry = testkit::entry("e1", "model-a", &engine, 21);
        entry.prefix_reuse = true;
        let state = AppState::new(testkit::API_KEY, vec![entry]).with_request_log(capture.clone());
        let app = router(Arc::new(state));
        let post = testkit::post_json("/v1/chat/completions", &request(json!({})));
        let (status, _headers, _bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::CONFLICT);
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["outcome"], "error", "{line}");
        assert_eq!(line["error_code"], "context_limit", "{line}");
        assert!(line["fifi_execution"].get("engine").is_none());
        let mut keys = keys_without_receipt(line);
        keys.sort_unstable();
        assert_eq!(
            keys, ROUTE_KEYS,
            "a refused request logs the route keys and no prefix key"
        );
    }

    #[tokio::test]
    async fn the_line_of_a_request_without_a_boundary_stays_byte_for_byte() {
        let probes = testkit::probes(Duration::ZERO);
        let (app, capture) = app(&probes.engine, 100_000);
        let body = request(json!({"temperature": 0, "max_tokens": 5}));
        let post = testkit::post_json("/v1/chat/completions", &body);
        let (status, _headers, bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::OK);
        let reply = testkit::json_of(&bytes);
        // The exact bytes of the old line: the same keys, in the render order, with
        // the values of this request; the stepped test clock makes the timings exact. A line
        // that gained the prefix keys of a request without a boundary fails here.
        let want = json!({
            "request_id": reply["id"],
            "model": "model-a",
            "engine": "e1",
                "session": null,
            "stream": false,
            "max_tokens_cap_field": "max_tokens",
            "status": 200,
            "outcome": "ok",
            "error_code": null,
            "finish_reason": "length",
            "prompt_tokens": 21,
            "completion_tokens": 5,
            "reused_tokens": 0,
            "prefill_pieces": 1,
            "prefill_max_piece": 21,
            "first_token_margin": 1.0,
            "queue_wait_ms": 2.0,
            "prefill_ms": 2.0,
            "time_to_first_token_ms": 4.0,
            "decode_tokens_per_second": 500.0,
        });
        let mut got = Capture::row_like(&capture.writes()[0]);
        // The receipt rides on its own terms; the rest of the line stays byte for byte.
        got.as_object_mut()
            .expect("object")
            .remove("fifi_execution");
        got.as_object_mut().expect("object").remove("fifi_budget");
        assert_eq!(got, want);
    }

    #[tokio::test]
    async fn admission_receipts_follow_the_worker_not_the_configured_name() {
        use crate::family::expert_placement::{ExpertPlacement, ExpertPlacementMode};

        let mut previous = None;
        for streamed in [true, false] {
            let engine = crate::sched::worker::spawn_engine(512, move |_| {
                let mut exec = crate::exec_fake::FakeExecutor::new(
                    testkit::script("ok"),
                    &[testkit::EOS],
                    100_000,
                );
                exec.numerical_terms =
                    streamed.then(|| crate::family::execution_identity::NumericalTerms {
                        weights: Some("private-weight-identity".into()),
                        ..Default::default()
                    });
                exec.expert_placement = streamed.then_some(ExpertPlacement {
                    mode: ExpertPlacementMode::HostStreamed,
                    vram_bytes: Some(48),
                    ram_bytes: Some(96),
                    disk_bytes: None,
                    slots_per_layer: Some(3),
                    layer_slots_min_max: None,
                });
                Ok((exec, Default::default()))
            })
            .unwrap();
            let (app, capture) = app(&engine, 100_000);
            let body = request(json!({"temperature": 0, "max_tokens": 5}));
            let post = testkit::post_json("/v1/chat/completions", &body);
            let (status, _, _) = testkit::send(&app, post).await;
            assert_eq!(status, StatusCode::OK);
            let line: Value = serde_json::from_str(&capture.writes()[0]).unwrap();
            let receipt = &line["fifi_execution"];
            let handle = engine.handle();
            assert_eq!(
                handle.numerical_digest().is_some(),
                streamed && handle.instance().is_some()
            );
            match (
                crate::family::execution_identity::process_identity(),
                handle.instance(),
            ) {
                (Some(process), Some(instance)) => {
                    let worker = &receipt["engine"];
                    assert_eq!(receipt["identity"], process.digest);
                    assert_eq!(worker["configured_id"], "e1");
                    assert_eq!(worker["instance_id"], instance.instance_id);
                    assert_ne!(previous.as_ref(), Some(&instance.instance_id));
                    previous = Some(instance.instance_id.clone());
                    assert!(worker.get("pid").is_none());
                    if streamed {
                        assert_eq!(
                            worker["numerical_digest"],
                            handle.numerical_digest().unwrap()
                        );
                        assert!(!line.to_string().contains("private-weight-identity"));
                        assert_eq!(worker["residency"]["expert_placement"]["ram_bytes"], 96);
                    } else {
                        assert!(worker.get("numerical_digest").is_none());
                        assert!(worker.get("residency").is_none());
                    }
                }
                _ => assert!(receipt.get("engine").is_none()),
            }
        }
    }

    #[tokio::test]
    async fn a_written_line_carries_the_receipt_exactly_when_the_switch_is_on() {
        let probes = testkit::probes(Duration::ZERO);
        let (app, capture) = app(&probes.engine, 100_000);
        let body = request(json!({"temperature": 0, "max_tokens": 5}));
        let post = testkit::post_json("/v1/chat/completions", &body);
        let (status, _headers, bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::OK);
        let reply = testkit::json_of(&bytes);
        let line: Value = serde_json::from_str(&capture.writes()[0]).expect("json line");
        match crate::family::execution_identity::process_identity() {
            Some(identity) => {
                assert_eq!(line["fifi_execution"]["schema"], 1);
                assert_eq!(line["fifi_execution"]["identity"], identity.digest);
                assert_eq!(
                    line["fifi_execution"]["telemetry"]["request_id"],
                    reply["id"]
                );
                assert!(line["fifi_execution"]["prepared"]["restoration"].is_null());
                // The state names the budget kind in the budget receipt's own terms.
                assert_eq!(
                    line["fifi_execution"]["state"]["budget"]["carried"]["terms"]["requested_budget"],
                    line["fifi_budget"]["requested_budget"]
                );
                assert_eq!(
                    line["fifi_execution"]["state"]["budget"]["carried"]["terms"]["effective_budget"],
                    line["fifi_budget"]["effective_budget"]
                );
                // A worker that reported nothing leaves its kinds dropped by name, never null.
                assert_eq!(
                    line["fifi_execution"]["state"]["sampler"]["dropped"]["reason"],
                    "the_worker_reported_no_state"
                );
                // The identity kind is R1's own receipt identity, named beside it.
                assert_eq!(
                    line["fifi_execution"]["state"]["identity"]["carried"]["digest"],
                    line["fifi_execution"]["identity"]
                );
                assert!(line["fifi_execution"]["prepared"]["kv_transform"].is_null());
            }
            None => assert!(line.get("fifi_execution").is_none()),
        }
    }

    #[test]
    fn kv_transform_prepared_term_serializes_when_enabled() {
        use crate::family::execution_identity::{
            BuildIdentity, ExecutionIdentity, ExecutionProfile, PreparedTerms, kv_transform_term,
        };
        let tx_term = kv_transform_term(crate::family::kv_format::KvTransformMeta::FWHT_Q8_D256)
            .expect("active kv transform term");
        let profile = ExecutionProfile::new(
            BuildIdentity::of_this_build(),
            vec![],
            crate::family::hardware_capability::record().statics.clone(),
        );
        let identity = ExecutionIdentity::new(&profile, &[], PreparedTerms::default());
        let receipt = identity.receipt(
            json!({"request_id": "req-tx"}),
            PreparedTerms {
                kv_transform: Some(tx_term),
                ..Default::default()
            },
            None,
        );
        let wire = json!(receipt);
        assert_eq!(wire["prepared"]["kv_transform"]["basis"], "fwht256");
        assert!(kv_transform_term(crate::family::kv_format::KvTransformMeta::NONE).is_none());
    }

    #[tokio::test]
    async fn a_stream_with_a_tool_call_writes_one_line_that_matches_its_usage_chunk() {
        let engine = testkit::engine(testkit::script(&format!("Adding.{CALL}")));
        let (app, capture) = app(&engine, 4_096);
        let tool = json!([{"type": "function", "function": {"name": "add", "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "number"}}}}}]);
        let user = json!([{"role": "user", "content": "zebra-prompt"}]);
        let body = request(json!({"stream": true, "tools": tool, "messages": user}));
        let post = testkit::post_json("/v1/chat/completions", &body);
        let (status, _headers, bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::OK);
        let events = testkit::sse_events(&bytes);
        let last: Value = serde_json::from_str(&events[events.len() - 2].data).expect("last chunk");
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["request_id"], last["id"]);
        assert_eq!(line["stream"], true);
        assert_eq!(line["status"], 200);
        assert_eq!(line["outcome"], "ok");
        assert_eq!(line["finish_reason"], "tool_calls");
        assert_eq!(line["prompt_tokens"], last["usage"]["prompt_tokens"]);
        assert_eq!(
            line["completion_tokens"],
            last["usage"]["completion_tokens"]
        );
        // One token for each byte of the reply, and the end-of-sequence token.
        let expected = "Adding.".len() + CALL.len() + 1;
        assert_eq!(line["completion_tokens"], expected);
        let raw = &capture.writes()[0];
        for canary in ["zebra-prompt", "Adding", "function", testkit::API_KEY] {
            assert!(!raw.contains(canary), "{canary} reached the log: {raw}");
        }
    }

    #[tokio::test]
    async fn a_stream_that_the_client_drops_writes_one_cancelled_line() {
        let probes = testkit::probes(Duration::ZERO);
        let (app, capture) = app(&probes.engine, 100_000);
        let body = request(json!({"stream": true, "max_tokens": 50_000}));
        let post = testkit::post_json("/v1/chat/completions", &body);
        let response = tower::ServiceExt::oneshot(app.clone(), post)
            .await
            .expect("response");
        let mut frames = response.into_body().into_data_stream();
        // The role chunk and the first content chunk show that the pump read a batch.
        for _ in 0..2 {
            frames.next().await.expect("a frame").expect("frame bytes");
        }
        assert!(capture.writes().is_empty(), "a line came before the end");
        drop(frames);
        testkit::wait_until("the cancelled line", || !capture.writes().is_empty());
        let handle = probes.engine.handle();
        testkit::wait_until("the job to stop", || handle.state() == EngineState::Ready);
        assert!(probes.decodes.load(Ordering::SeqCst) < 50_000);
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["stream"], true);
        assert_eq!(line["status"], 200);
        assert_eq!(line["outcome"], "cancelled");
        assert_eq!(line["error_code"], Value::Null);
        assert_eq!(line["finish_reason"], Value::Null);
        let produced = line["completion_tokens"].as_u64().expect("count");
        assert!((1..50_000).contains(&produced), "{produced}");
        assert_eq!(line["time_to_first_token_ms"], 4.0, "{line}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_non_streaming_request_writes_a_cancelled_line_without_a_status() {
        // The probe delay keeps the job mid-generation until the abort: the non-streaming pump
        // runs eagerly, and a fast probe could finish the 50_000 tokens first. It feeds no
        // asserted duration.
        let probes = testkit::probes(Duration::from_millis(2));
        let (app, capture) = app(&probes.engine, 100_000);
        let body = request(json!({"max_tokens": 50_000}));
        let pending = tokio::spawn(async move {
            let post = testkit::post_json("/v1/chat/completions", &body);
            testkit::send(&app, post).await
        });
        testkit::wait_until("the first decode", || {
            probes.decodes.load(Ordering::SeqCst) > 0
        });
        pending.abort();
        testkit::wait_until("the cancelled line", || !capture.writes().is_empty());
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["stream"], false);
        assert_eq!(line["status"], Value::Null);
        assert_eq!(line["outcome"], "cancelled");
        assert_eq!(line["finish_reason"], Value::Null);
    }

    #[tokio::test]
    async fn a_prompt_above_the_context_limit_writes_a_409_line_without_an_id() {
        let engine = testkit::engine(Vec::new());
        let (app, capture) = app(&engine, 21);
        let post = testkit::post_json("/v1/chat/completions", &request(json!({})));
        let (status, _headers, _bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::CONFLICT);
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        // started_at_ms is wall clock: present, but no value can be pinned.
        assert!(lines[0]["started_at_ms"].is_number(), "{lines:?}");
        let mut got = lines[0].clone();
        let object = got.as_object_mut().expect("object");
        object.remove("started_at_ms");
        object.remove("fifi_execution");
        object.remove("fifi_budget");
        assert_eq!(
            got,
            json!({
                "request_id": null,
                "method": "POST",
                "endpoint": "/v1/chat/completions",
                "model": "model-a",
                "engine": "e1",
                "session": null,
                "stream": false,
                "status": 409,
                "outcome": "error",
                "error_code": "context_limit",
                "finish_reason": null,
                "prompt_tokens": 21,
                "completion_tokens": 0,
                "reused_tokens": 0,
                "prefill_pieces": 0,
                "prefill_max_piece": 0,
                "first_token_margin": null,
                "queue_wait_ms": null,
                "prefill_ms": null,
                "time_to_first_token_ms": null,
                "decode_tokens_per_second": null,
                "max_tokens_cap_field": "default",
                "prompt_hash_1024": "ea09b61c2b659ce4",
                "prompt_hash_4096": "ea09b61c2b659ce4",
                "prompt_hash_full": "ea09b61c2b659ce4",
                "prompt_hash_anchors": [],
                "lcp_prev_request_tokens": 0,
            })
        );
    }

    #[tokio::test]
    async fn a_streaming_request_refused_before_admission_logs_the_status_of_the_error() {
        let engine = testkit::engine(Vec::new());
        let (app, capture) = app(&engine, 21);
        let body = request(json!({"stream": true}));
        let post = testkit::post_json("/v1/chat/completions", &body);
        let (status, _headers, _bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::CONFLICT);
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert_eq!(lines[0]["stream"], true);
        assert_eq!(lines[0]["status"], 409);
        assert_eq!(lines[0]["error_code"], "context_limit");
    }

    #[tokio::test]
    async fn an_engine_refusal_after_admission_writes_the_error_line_with_the_id() {
        let engine = testkit::refusing_engine(EngError::MemoryPlan("no room".to_string()));
        let (app, capture) = app(&engine, 4_096);
        let post = testkit::post_json("/v1/chat/completions", &request(json!({})));
        let (status, _headers, _bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::CONFLICT);
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["request_id"], "chatcmpl-0000000000000001");
        assert_eq!(line["status"], 409);
        assert_eq!(line["outcome"], "error");
        assert_eq!(line["error_code"], "memory_plan");
        assert_eq!(line["prompt_tokens"], 21);
        assert_eq!(line["completion_tokens"], 0);
        assert_eq!(line["time_to_first_token_ms"], Value::Null);
        assert_eq!(line["method"], "POST");
        assert_eq!(line["endpoint"], "/v1/chat/completions");
    }

    #[tokio::test]
    async fn a_bad_request_from_a_running_job_logs_backend_error_at_500() {
        let engine = testkit::refusing_engine(EngError::BadRequest(
            "the executor planned a prefill piece of 0".to_string(),
        ));
        let (app, capture) = app(&engine, 4_096);
        let post = testkit::post_json("/v1/chat/completions", &request(json!({})));
        let (status, _headers, _bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["status"], 500);
        assert_eq!(line["outcome"], "error");
        assert_eq!(line["error_code"], "backend_error");
    }

    #[tokio::test]
    async fn an_over_length_refusal_logs_prompt_too_long_not_the_wire_code() {
        let engine = testkit::refusing_engine(EngError::PromptTooLong {
            prompt_tokens: 118_930,
            limit_tokens: 110_000,
        });
        let (app, capture) = app(&engine, 262_144);
        let post = testkit::post_json("/v1/chat/completions", &request(json!({})));
        let (status, _headers, _bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert_eq!(lines[0]["status"], 400);
        assert_eq!(lines[0]["outcome"], "error");
        assert_eq!(lines[0]["error_code"], "prompt_too_long");
    }

    #[tokio::test]
    async fn an_over_length_refusal_on_a_stream_logs_status_200_and_prompt_too_long() {
        // The 0018 pattern: the pool denial arrives after the 200 headers, so
        // the log line keeps status 200 while the error code names the refusal.
        let engine = testkit::refusing_engine(EngError::PromptTooLong {
            prompt_tokens: 118_930,
            limit_tokens: 110_000,
        });
        let (app, capture) = app(&engine, 262_144);
        let body = request(json!({"stream": true}));
        let post = testkit::post_json("/v1/chat/completions", &body);
        let (status, _headers, bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::OK);
        let events = testkit::sse_events(&bytes);
        assert_eq!(events[events.len() - 1].name.as_deref(), Some("error"));
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert_eq!(lines[0]["stream"], true);
        assert_eq!(lines[0]["status"], 200);
        assert_eq!(lines[0]["outcome"], "error");
        assert_eq!(lines[0]["error_code"], "prompt_too_long");
    }

    #[tokio::test]
    async fn an_error_event_after_the_headers_writes_status_200_and_hides_the_diagnostic() {
        let failure = EngError::Backend {
            operation: "qmm",
            message: "Metal command buffer 7 failed".to_string(),
        };
        let engine = testkit::ending_engine("ab", Ending::Error(failure));
        let (app, capture) = app(&engine, 4_096);
        let body = request(json!({"stream": true}));
        let post = testkit::post_json("/v1/chat/completions", &body);
        let (status, _headers, bytes) = testkit::send(&app, post).await;
        assert_eq!(status, StatusCode::OK);
        let events = testkit::sse_events(&bytes);
        assert_eq!(events[events.len() - 1].name.as_deref(), Some("error"));
        let lines = capture.lines_with_keys(&ROUTE_KEYS);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert_eq!(line["stream"], true);
        assert_eq!(line["status"], 200);
        assert_eq!(line["outcome"], "error");
        assert_eq!(line["error_code"], "backend_error");
        assert_eq!(line["finish_reason"], Value::Null);
        assert_eq!(line["completion_tokens"], 2);
        assert_eq!(line["time_to_first_token_ms"], 4.0, "{line}");
        let raw = &capture.writes()[0];
        assert!(
            !raw.contains("Metal"),
            "the diagnostic reached the log: {raw}"
        );
    }
}
