//! One generation job: the prompt, the generation state, and the bounded output channel.
//!
//! Design: the scheduler design ("Threads and channels"). A job carries portable data only.
//!
//! Terminal events: the output channel holds `EVENT_CAPACITY` events. The engine sends a data event
//! (a batch) only while at least two slots are free. Thus the last slot always remains for the one
//! terminal event of the job (`Finished` or `Error`). A terminal event therefore never lacks room.
//! A job whose batch does not fit is cancelled as a slow client and gets no terminal event. Its
//! channel closes with the cancel flag set.
//!
//! Disconnect: dropping the `JobHandle` cancels the job. A queued job never starts. A running
//! job stops after its current pass.

use crate::EngError;
use crate::family::decision::{DecisionOutput, DecisionRequest};
use crate::family::execution_identity::digest_of;
use crate::family::executor::GenerationState;
use crate::family::sampler::TokenLogprob;
use crate::family::scoring::{ScoreOutput, ScoreRequest};
use crate::family::session::SaveKind;
use crate::family::session_park::SessionParkReport;
use crate::tokenizer::{DecodeBatch, DecodeFinish};
use serde::Serialize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

/// Capacity of the bounded queue in front of one engine (scheduler.md, item 4).
pub(crate) const QUEUE_CAPACITY: usize = 32;

/// Capacity of the bounded output channel of one job (scheduler.md, item 3).
/// 1,024 data/terminal events plus one slot for the `Started` control
/// event, so the data capacity the slow-client rule sees is unchanged.
pub(crate) const EVENT_CAPACITY: usize = 1_025;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct JobUsage {
    pub(crate) prompt_tokens: u32,
    /// Tokens in the batches that the executor committed, including a final EOS token.
    pub(crate) completion_tokens: u32,
    /// It is 0 for a job that carries no prefix boundary or whose executor restored no
    /// saved prefix.
    pub(crate) reused_tokens: u32,
    /// The prefix-store report of the job (log-only). It is the store of a job with a
    /// prefix boundary, or `None` for an executor that keeps no prefix report (the default
    /// of `ExecutorOps::prefix_report`).
    pub(crate) prefix: Option<PrefixReport>,
    /// The expert-bank counters of the prefill pass (log-only diagnostics). They are the delta
    /// between the samples taken around the request, or `None` for an executor that keeps no report
    /// — the default of `ExecutorOps::prefill_bank_report`. The field is boxed, as the dormant
    /// report is, so `JobEvent` stays lean on the token channel.
    pub(crate) prefill_bank: Option<Box<PrefillBankReport>>,
    /// Cumulative dormant KV recall and tiering snapshot for this engine with
    /// `FIFI_KV_DORMANT_RECALL=1` armed (`None` for inactive dormant recall). The snapshot is boxed
    /// so `JobEvent` stays lean on the token channel with dormant recall off.
    pub(crate) dormant: Option<Box<DormantReport>>,
    /// The prefill piece shape of the request (log-only): how many pieces the worker fed and the
    /// largest piece's token count. Zeros mean no piece ran (a refused, cancelled before start,
    /// or never-started job). The request pump that never read the `Finished` event also falls back
    /// to zeros. Zeros alone therefore do not distinguish those cases.
    pub(crate) prefill_pieces: PrefillPieces,
    /// The top-two logit margin at the request's first decode position (log-only). It is the gap
    /// between the two largest logits of the row the first token came from, before temperature,
    /// top-k and top-p. `None` for a job with no draw (a refused or cancelled-before-decode job)
    /// or a row with one entry. A CUDA device-greedy path that recorded only the selected token id
    /// (no runner-up logit) gives the same result. A small value is the flip risk behind greedy
    /// divergence between serving paths.
    pub(crate) first_token_margin: Option<f32>,
    /// Session parking and semantic GDN anchor facts for the request (log-only, `None` in the
    /// unarmed case).
    pub(crate) session_park: Option<Box<SessionParkReport>>,
    /// The layer visits of the request on a looped-depth model (log-only, `None` for an executor
    /// that keeps no visit list, the default of `ExecutorOps::layer_visit_report`).
    pub(crate) layer_visits: Option<Box<LayerVisitReport>>,
}

/// The prefill piece shape of one request, for the request log's `prefill_pieces`
/// and `prefill_max_piece` keys: the pieces the serving run fed, and the largest piece's token
/// count. A restart of the prefill resets the count, so the keys carry the run that served the
/// prompt. A job cancelled between pieces keeps what ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefillPieces {
    pub(crate) count: u32,
    pub(crate) max_rows: u32,
}

/// The layer visits of one request on a looped-depth model, for the Adaptive Reasoning Control
/// lane. They are the operation classes of a visit list that walks a core range `passes` times over
/// `physical_layers` weights. `logical_visits` counts every visit of the list, the prelude, the
/// passes over the core and the coda. `replay_visits` counts the visits beyond the first pass over
/// the core (the work a second pass adds). `replay_tokens` is that work in tokens (replay visits
/// times the rows the request fed). `replay_state_bytes` is the device state the extra passes hold
/// (fixed recurrent and convolution slots plus the attention planes of `cells` positions). A
/// single-pass list reports zeros for every replay field. Executors that keep no visit list omit
/// the report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LayerVisitReport {
    pub(crate) passes: u8,
    pub(crate) core_layers: u16,
    pub(crate) physical_layers: u16,
    pub(crate) logical_visits: u32,
    pub(crate) replay_visits: u32,
    pub(crate) replay_tokens: u64,
    pub(crate) replay_state_bytes: u64,
}

/// The admit-path expert-bank counters of one prefill, for the request log's `prefill_bank_*`
/// keys. The serial worker samples one prefill interval. The batch worker accumulates the
/// intervals spent prefilling this slot, including retries. Decode and other slots' work
/// are excluded. An executor without a bank omits the fields.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefillBankReport {
    /// Admit passes: the layer resolves whose experts the bank moved in.
    pub(crate) passes: u64,
    /// Experts the admits moved in (not resident at admit), summed over passes.
    pub(crate) misses: u64,
    /// Passes by their miss count, bucketed 1, 2, 3-4, 5-8, ..., 1025-2048, 2049+ (13 buckets). A
    /// zero-miss pass lands in no bucket. `passes` minus the histogram sum carries it.
    pub(crate) miss_histogram: Vec<u64>,
    /// Distinct experts per prefill resolve by their row count, the same 13 buckets.
    pub(crate) route_histogram: Vec<u64>,
    /// Bytes the prefill uploads queued: the admit copies (H2D plus any demotion D2H) and
    /// any streamed expert records the copy path enqueues.
    pub(crate) upload_bytes: u64,
    /// Wall time of the admit copy spans, ending at the synchronization the copy path already
    /// performs (no added wait). Streamed records are counted in the bytes only, because their wait
    /// is a GPU-side enqueue that returns at once.
    pub(crate) upload_ns: u64,
}

/// Aggregated secondary-GPU peer KV tier counters across all layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PeerTierReport {
    pub(crate) blocks_parked: u64,
    pub(crate) blocks_recalled: u64,
    pub(crate) blocks_spilled: u64,
    pub(crate) bytes_h2p: u64,
    pub(crate) bytes_p2h: u64,
    pub(crate) bytes_spilled: u64,
}

impl PeerTierReport {
    pub(crate) fn is_active(self) -> bool {
        self.blocks_parked > 0
            || self.blocks_recalled > 0
            || self.blocks_spilled > 0
            || self.bytes_h2p > 0
            || self.bytes_p2h > 0
            || self.bytes_spilled > 0
    }
}

/// Portable production telemetry snapshot for 4-tier dormant KV recall.
///
/// Exposed on Prometheus `GET /metrics` and stderr JSON request logs only for an engine with
/// `FIFI_KV_DORMANT_RECALL=1` armed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DormantReport {
    pub(crate) mode: &'static str,
    pub(crate) compacted: bool,
    pub(crate) hot_kv_bytes: u64,
    pub(crate) dense_kv_bytes: u64,
    pub(crate) peak_park_bytes: u64,
    pub(crate) nvme_write_bytes: u64,
    pub(crate) nvme_read_bytes: u64,
    pub(crate) blocks_demoted: u64,
    pub(crate) blocks_promoted: u64,
    pub(crate) fault_visits: u64,
    pub(crate) zero_fault_visits: u64,
    pub(crate) recall_us_p50: u64,
    pub(crate) recall_us_p95: u64,
    pub(crate) recall_us_p99: u64,
    pub(crate) recall_us_mean: u64,
    /// Sum of every recall visit's latency in microseconds since the executor's last reset.
    /// This total is cumulative for the engine. It is not a per-request total.
    /// A pure-RAM cold wave 0 that stages after the hot ranges are pushed on the stream includes
    /// the host time spent enqueuing those ranges.
    pub(crate) recall_us_total: u64,
    /// Recall visits behind `recall_us_total`, since the executor's last reset.
    /// The same wave 0 scope applies.
    pub(crate) recall_us_samples: u64,
    /// Samples behind `recall_us_p50`/`p95`/`p99`/`mean`.
    /// They are the most recent `recall_us_window_cap` visits, not the whole run.
    pub(crate) recall_us_window_samples: u64,
    /// The most samples the window keeps (4,096). `recall_us_window_samples` never exceeds it.
    pub(crate) recall_us_window_cap: u64,
    /// Cold waves staged by the tiered decode path since the executor's last reset.
    pub(crate) cold_waves: u64,
    /// Of those, waves whose pack started after at least one range had been pushed on the
    /// stream. This does not prove the kernels were still running.
    pub(crate) cold_waves_overlapped: u64,
    /// Of those, waves whose pack blocked the host on the slot's outstanding transfer, counted
    /// for the wave's own staging only.
    pub(crate) cold_wave_host_waits: u64,
    /// Total microseconds the host spent in those waits.
    pub(crate) cold_wave_host_wait_us: u64,
    pub(crate) prefill_select_us: u64,
    /// Host staging, NVMe wait, and kernel submission time for prefill waves (excludes async tail GPU drain).
    pub(crate) prefill_waves_us: u64,
    pub(crate) peer: PeerTierReport,
}

impl PrefillBankReport {
    /// The per-request view of `self` given the pre-prefill snapshot `before`: every counter
    /// element-wise, saturating (a bank rebuild between the samples reads as zero).
    pub(crate) fn saturating_sub(&self, before: &Self) -> Self {
        let mut delta = Self::default();
        delta.add_delta(before, self);
        delta
    }

    pub(crate) fn add_delta(&mut self, before: &Self, after: &Self) {
        fn add(total: &mut u64, before: u64, after: u64) {
            *total = total.saturating_add(after.saturating_sub(before));
        }
        fn add_histogram(total: &mut Vec<u64>, before: &[u64], after: &[u64]) {
            if total.len() < after.len() {
                total.resize(after.len(), 0);
            }
            for (i, &value) in after.iter().enumerate() {
                add(&mut total[i], before.get(i).copied().unwrap_or(0), value);
            }
        }
        add(&mut self.passes, before.passes, after.passes);
        add(&mut self.misses, before.misses, after.misses);
        add(
            &mut self.upload_bytes,
            before.upload_bytes,
            after.upload_bytes,
        );
        add(&mut self.upload_ns, before.upload_ns, after.upload_ns);
        add_histogram(
            &mut self.miss_histogram,
            &before.miss_histogram,
            &after.miss_histogram,
        );
        add_histogram(
            &mut self.route_histogram,
            &before.route_histogram,
            &after.route_histogram,
        );
    }
}

/// The kind of the stored prefix entry that a job restored, for the request-log field
/// `prefix_hit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefixHit {
    Miss,
    Root,
    Periodic,
    Tip,
    /// The job restored a block cut: the rolling intermediate entry of the lineage, so a
    /// rewritten prompt's reuse is distinguishable from a tip's exact extension.
    Block,
}

impl PrefixHit {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            PrefixHit::Miss => "miss",
            PrefixHit::Root => "root",
            PrefixHit::Periodic => "periodic",
            PrefixHit::Tip => "tip",
            PrefixHit::Block => "block",
        }
    }
}

impl From<Option<SaveKind>> for PrefixHit {
    fn from(kind: Option<SaveKind>) -> Self {
        match kind {
            Some(SaveKind::Root) => PrefixHit::Root,
            Some(SaveKind::Periodic) => PrefixHit::Periodic,
            Some(SaveKind::Tip) => PrefixHit::Tip,
            Some(SaveKind::Block) => PrefixHit::Block,
            None => PrefixHit::Miss,
        }
    }
}

/// The prefix-store facts of one job: what the engine's store holds after the job's save points
/// and what the job restored. The worker takes it after the prefill, before the first decode,
/// and carries it in `JobUsage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefixReport {
    /// The entries the store holds after the job's save points, pinned roots and LRU entries
    /// together.
    pub(crate) entries: u32,
    /// The charged bytes of the stored snapshots (the measured cost, report M0). Each entry charges
    /// the KV bytes of its positions plus its fixed state bytes. The executor sums the charge of
    /// its own entries. The store never sizes a snapshot, and an executor without a charge
    /// reports 0. It is a payload figure, not a footprint: pinned slots are allocated at capacity,
    /// so the RAM the store holds is larger than this sum.
    pub(crate) bytes: u64,
    pub(crate) hit: PrefixHit,
    /// Prompt tokens shared with the longest stored key beyond the restored prefix. These are
    /// tokens that were shared with a stored key but not covered by a checkpoint. It is 0 for a
    /// longest stored key that equals the restored prefix.
    pub(crate) uncached_shared: u32,
    /// The shadow block-LCP observation of the job's lookup, or `None` for a shadow that stayed
    /// off. It rides beside the restore facts: what a block-granular restore could have used, for
    /// the request log.
    pub(crate) shadow: Option<crate::family::session::ShadowLcp>,
    /// Restore attribution: candidates the store dropped after an adoption `MemoryPlan` denial,
    /// and entries spent by the radix-order eviction. Zero on executors without a store. The CUDA
    /// path also reports 0 by design. Its store still runs the adoption retry, but it does not
    /// surface the counters into its report. LIFETIME store totals, never reset. Each request line
    /// carries ONE sample. The sample is taken right after the request's own (last) restore on the
    /// batch worker and after its prefill on the single worker. Lines are written at completion.
    /// Thus attribute a request's own restore drops against the sample of the restore that ran just
    /// before it. Never attribute them against the previous line. `restore_drops` rises only at
    /// restores, so ordering samples by value recovers restore order. `evictions` counts only
    /// `evict_lru_one` spends and also rises between samples through other slots' denial evictions.
    /// A self-spend counts BOTH counters once, so drops + evictions over-counts entries lost by the
    /// number of self-evictions. A rise in `restore_drops` between a request's restore sample
    /// and the previous RESTORE's sample points at the adoption denial. It does not point at a
    /// store that never held the anchor.
    pub(crate) restore_drops: u32,
    pub(crate) evictions: u32,
    /// Save attribution: the store's save-side lifetime totals (room churn, refusals, duplicate
    /// uses, block rolls, in-place replaces). Zero on executors without a store. The same
    /// one-sample-per-request-line attribution rule as the restore pair. `save_side.room_removals`
    /// is the churn `evictions` cannot see. A store can lose every mark of a lineage to other
    /// saves' room pressure while reporting `evictions` 0.
    pub(crate) save_side: crate::family::session::SaveSideTotals,
    /// Where the restored state came from and what a disk read cost.
    pub(crate) tier: PrefixTier,
}

/// The storage tier that served a prefix restore, for the request-log field `prefix_source`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PrefixSource {
    /// Nothing was restored, or the executor does not name a tier.
    #[default]
    None,
    /// The state came back from the device's own copy of the tip.
    Device,
    /// The state came back from pinned host memory.
    Pinned,
    /// The state was read from the on-disk cache first, then restored.
    Disk,
}

impl PrefixSource {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            PrefixSource::None => "none",
            PrefixSource::Device => "device",
            PrefixSource::Pinned => "pinned",
            PrefixSource::Disk => "disk",
        }
    }
}

/// The tier facts of one restore: the source, and for a disk restore the bytes read and the wall
/// time of the read (verification included). The `disk_written_*`, `disk_dropped`, `disk_missed`
/// and `disk_failed` fields are lifetime totals of the disk tier since the engine started. They
/// count the entries and bytes written for pinned memory that ran short, or at a stop. They count
/// the spills dropped because their slot was needed. They count the stored entries that served no
/// restore. Such an entry is damaged, gone, without host memory to land in, or read but not kept by
/// the store (the prompt was prefilled). They count the writes that failed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefixTier {
    pub(crate) source: PrefixSource,
    pub(crate) disk_bytes: u64,
    pub(crate) disk_ms: u32,
    pub(crate) disk_written_entries: u32,
    pub(crate) disk_written_bytes: u64,
    pub(crate) disk_dropped: u32,
    pub(crate) disk_missed: u32,
    pub(crate) disk_failed: u32,
}

impl Default for PrefixReport {
    fn default() -> Self {
        Self {
            entries: 0,
            bytes: 0,
            hit: PrefixHit::Miss,
            uncached_shared: 0,
            shadow: None,
            restore_drops: 0,
            evictions: 0,
            save_side: crate::family::session::SaveSideTotals::default(),
            tier: PrefixTier::default(),
        }
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "JobUsage is boxed-reported once on finish while Batch stays lean"
)]
#[derive(Debug, PartialEq)]
pub(crate) enum JobEvent {
    /// The engine thread dequeued the job and started work on it. Lets the server split queue wait
    /// from prefill. Carries no payload.
    Started,
    /// The batch with `finish` set is the last one.
    Batch(DecodeBatch),
    Finished(JobUsage),
    /// The scheduler shed this job at queue head because its SLO deadline expired.
    Overloaded {
        message: String,
        retry_after_secs: u64,
    },
    Error(EngError),
}

/// One state kind of the elastic plan's section 7.2 at a boundary. It is the digest its owner
/// reported, or the owner's record that it carries none and why. A dropped kind is a recorded
/// decision, never an implicit loss.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum KindState {
    /// The owner reported this kind's digest at the boundary.
    Carried { digest: String },
    /// The owner named the kind and the reason it carries no digest at the boundary.
    Dropped { reason: String },
}

impl KindState {
    /// The kind as its owner reported it.
    pub(crate) fn carried(digest: String) -> Self {
        Self::Carried { digest }
    }

    /// The kind as the boundary records it for an owner that exposes no digest.
    pub(crate) fn dropped(reason: &str) -> Self {
        Self::Dropped {
            reason: reason.to_string(),
        }
    }
}

/// The remaining-budget kind: E2's two caps and the digest that names the pair, or the record
/// that no budget owner reported them at the boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BudgetState {
    /// The cap the request resolved to and the cap the jobs ran with, in E2's own field names.
    Carried { digest: String, terms: BudgetTerms },
    /// No budget owner reported these caps at the boundary.
    Dropped { reason: String },
}

impl BudgetState {
    /// The kind from E2's own terms. No second budget vocabulary is defined here. The budget
    /// receipt and this entry carry the same two field names, so the two records join without
    /// a translation.
    pub(crate) fn carried(terms: BudgetTerms) -> Self {
        Self::Carried {
            digest: digest_of("fifi-budget-v1", &terms),
            terms,
        }
    }

    /// The kind as the boundary records it with no report from a budget owner.
    pub(crate) fn dropped(reason: &str) -> Self {
        Self::Dropped {
            reason: reason.to_string(),
        }
    }
}

/// E2's budget terms, named exactly as `server/budget.rs` names them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct BudgetTerms {
    pub(crate) requested_budget: u32,
    pub(crate) effective_budget: u32,
}

/// What the pending-generation kind names at a boundary: the step in flight and the finish
/// status. No step is in flight at a job's end, and no suspended step exists before E10.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct PendingGeneration {
    in_flight: Option<String>,
    finish: String,
}

/// Why the KV and recurrent kinds carry no digest of their own. The plan gives those two kinds the
/// shared-execution lane's R2 boundary identity. This lane defines no second digest.
const AWAITING_R2: &str = "awaiting_r2_boundary_identity";

/// The mutable state one job carries: one entry per kind of the elastic plan's section 7.2, beside
/// `Job`. Every entry names its kind, the engine location that owns it, and the digest that names
/// its state. A kind whose owner exposes no digest at this boundary is recorded as dropped with the
/// reason. A dropped kind is therefore never read as a kind that carries nothing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct JobState {
    /// KV cache. Owner: `family/parking.rs` `ParkedPayload` and the disk tier of
    /// `family/kv_disk/mod.rs`. Digest: the shared-execution R2 boundary identity.
    pub(crate) kv: KindState,
    /// Recurrent state. Owner: `family/step/snapshot.rs` `StateSnapshot` and the fixed-state
    /// objects of `family/kv_disk/mod.rs`. Digest: the shared-execution R2 boundary identity.
    pub(crate) recurrent: KindState,
    /// Sampler and RNG state. Owner: `family/sampler.rs` `Sampler`. Digest: `fifi-sampler-v1` over
    /// the sampling parameters, the seed and generator state, `token_counts` and `logit_bias`.
    pub(crate) sampler: KindState,
    /// Grammar state. Owner: `tokenizer/lazy_grammar.rs` `LazyGrammarController`, the `Sampler`'s
    /// `grammar` field. Digest: `fifi-grammar-v1` over the active grammar, its phase and position.
    pub(crate) grammar: KindState,
    /// Token positions. Owner: `family/session.rs`, `TokenStepper::fed` and the pending token of
    /// `DecodeSession`. Digest: `fifi-token-positions-v1` over the committed tokens, the fed
    /// position and the pending token.
    pub(crate) positions: KindState,
    /// Pending generation state. Owner: `tokenizer/output.rs` `DecodeFinish`,
    /// `family/executor.rs` `GenerationState` and this `Job`. Digest:
    /// `fifi-pending-generation-v1` over the step in flight and the finish status.
    pub(crate) pending: KindState,
    /// Remaining budgets. Owner: `server/budget.rs` `BudgetPlan`, E2's receipt contract. Digest:
    /// `fifi-budget-v1` over `requested_budget` and `effective_budget`.
    pub(crate) budget: BudgetState,
    /// Execution identity. Owner: `family/execution_identity.rs` `ExecutionIdentity`, R1's
    /// per-request identity as the response header and `server/reqlog.rs` carry it. Digest: R1's
    /// own receipt identity.
    pub(crate) identity: KindState,
}

impl JobState {
    /// The digest of this job's state, for the tests that compare two reports. Every kind
    /// contributes: a carried kind by its digest and a dropped kind by the reason it was dropped.
    #[cfg(test)]
    pub(crate) fn digest(&self) -> String {
        digest_of("fifi-job-state-v1", self)
    }

    /// Every kind recorded as dropped with one reason. A request whose worker reported nothing
    /// still gets one structure, and the receipt names what it does not carry.
    pub(crate) fn all_dropped(reason: &str) -> Self {
        Self {
            kv: KindState::dropped(reason),
            recurrent: KindState::dropped(reason),
            sampler: KindState::dropped(reason),
            grammar: KindState::dropped(reason),
            positions: KindState::dropped(reason),
            pending: KindState::dropped(reason),
            budget: BudgetState::dropped(reason),
            identity: KindState::dropped(reason),
        }
    }

    /// The digest of the token-position kind, from the owner's three terms.
    pub(crate) fn positions_digest(committed: &[u32], fed: usize, pending: Option<u32>) -> String {
        digest_of("fifi-token-positions-v1", &(committed, fed, pending))
    }

    /// The kinds the worker reports at a job's end, while the sampler that owns two of them is
    /// still alive. They are the sampler and RNG state, the grammar for a request that carries one,
    /// and the token positions for a session that exposes them. They also include the pending
    /// generation state, which at this boundary has no step in flight and the last batch's finish
    /// status. The KV and recurrent kinds wait for R2's boundary identity, and the budget
    /// and identity owners report on the receipt. Every value is an identity for comparing two
    /// boundaries, not a serialized form: restoring any of them uses its owner's own snapshot,
    /// never these digests.
    pub(crate) fn at_job_end(
        sampler: &crate::family::sampler::Sampler,
        positions: Option<String>,
        finish: Option<DecodeFinish>,
    ) -> Self {
        Self {
            kv: KindState::dropped(AWAITING_R2),
            recurrent: KindState::dropped(AWAITING_R2),
            sampler: KindState::carried(sampler.state_digest()),
            grammar: match sampler.grammar_state_digest() {
                Some(digest) => KindState::carried(digest),
                None => KindState::dropped("no_grammar_on_this_request"),
            },
            positions: match positions {
                Some(digest) => KindState::carried(digest),
                None => KindState::dropped("the_session_does_not_expose_its_positions"),
            },
            pending: match finish {
                Some(finish) => KindState::carried(digest_of(
                    "fifi-pending-generation-v1",
                    &PendingGeneration {
                        in_flight: None,
                        finish: finish_name(finish).to_string(),
                    },
                )),
                None => KindState::dropped("no_finish_status_at_this_boundary"),
            },
            budget: BudgetState::dropped("the_budget_owner_reports_on_the_receipt"),
            identity: KindState::dropped("the_identity_owner_reports_on_the_receipt"),
        }
    }
}

/// One stable token per finish status: `Debug` output is a log convenience, not a contract.
fn finish_name(finish: DecodeFinish) -> &'static str {
    match finish {
        DecodeFinish::Stop => "stop",
        DecodeFinish::Length => "length",
        DecodeFinish::Cancelled => "cancelled",
    }
}

/// Preserved usage and emitted token prefix for a job preempted and re-queued by `batch_worker`.
pub(super) struct PreemptResumeState {
    pub(super) original_prompt_tokens: u32,
    pub(super) prior_completion_tokens: u32,
    pub(super) prior_first_token_margin: Option<f32>,
    pub(super) emitted_tokens: Vec<u32>,
    pub(super) swapped: bool,
}

pub(crate) struct Job {
    pub(super) prompt: Vec<u32>,
    pub(super) generation: GenerationState,
    /// Present for a scoring job. `None` for a generation job.
    pub(super) score: Option<ScoreJob>,
    /// Present for a decision job. `None` for generation and scoring jobs.
    pub(super) decision: Option<DecisionJob>,
    pub(super) events: mpsc::Sender<JobEvent>,
    /// One-shot report of the state kinds this job's worker could name while their owner was
    /// alive (log-only). Dropping the sender without sending is the worker's silence.
    pub(super) state: oneshot::Sender<JobState>,
    /// Arrival timestamp recorded at request ingress so SLO deadlines include queueing.
    pub(super) arrived_at: Instant,
    /// The number of leading prompt tokens that end at the last message boundary. `None` turns
    /// prefix reuse off for this job.
    pub(super) prefix_boundary: Option<usize>,
    /// The number of leading prompt tokens that end at the first system message, for a job that
    /// carries one. It is set only beside a prefix boundary, and it lies inside it.
    pub(super) root_boundary: Option<usize>,
    /// Canonical tenant or trusted shared-namespace cache scope resolved at request auth.
    pub(super) tenant_scope: Option<Arc<str>>,
    /// Optional per-request reasoning effort forwarded to steering-capable executors.
    pub(super) reasoning_effort: Option<crate::tokenizer::ReasoningEffort>,
    /// Saved generation continuity for a preempted and re-queued job.
    pub(super) resume: Option<PreemptResumeState>,
    /// The job's tracing span. It carries `request_id` under `spans` after a caller names the
    /// request with `set_request_id`. Until then, and with tracing off, it is a disabled span whose
    /// `enter` is a no-op.
    pub(super) span: tracing::Span,
}

/// The one-shot result of a scoring job and the channel that carries it.
pub(crate) type ScoreResult = std::result::Result<ScoreOutput, EngError>;
pub(crate) type ScoreReply = oneshot::Receiver<ScoreResult>;
type ScoreReplySender = oneshot::Sender<ScoreResult>;
/// A submitted scoring job, its event handle, and the one-shot score receiver.
pub(crate) type ScoreJobParts = (Job, JobHandle, ScoreReply);

/// One scoring job's request and the one-shot reply of its score. The worker still sends the
/// ordinary `Finished` event, so admission, cancellation, accounting, and the request log see the
/// same job shape as generation.
pub(crate) struct ScoreJob {
    pub(crate) request: ScoreRequest,
    pub(crate) reply: ScoreReplySender,
}

/// The one-shot result of a decision job (`Ok(None)` on cancellation) and its channel.
pub(crate) type DecisionResult = std::result::Result<Option<DecisionOutput>, EngError>;
pub(crate) type DecisionReply = oneshot::Receiver<DecisionResult>;
type DecisionReplySender = oneshot::Sender<DecisionResult>;
/// A submitted decision job, its event handle, and the one-shot reply receiver.
pub(crate) type DecisionJobParts = (Job, JobHandle, DecisionReply);

/// One decision job's payload, work-unit estimate, and one-shot reply sender.
pub(crate) struct DecisionJob {
    pub(crate) request: DecisionRequest,
    pub(crate) n_questions: u32,
    pub(crate) estimated_work_units: u64,
    pub(crate) reply: DecisionReplySender,
}

pub(crate) struct JobHandle {
    pub(crate) events: mpsc::Receiver<JobEvent>,
    state: oneshot::Receiver<JobState>,
    logprobs: Option<mpsc::UnboundedReceiver<Vec<TokenLogprob>>>,
    cancel: Arc<AtomicBool>,
}

impl Job {
    pub(crate) fn new(
        prompt: Vec<u32>,
        mut generation: GenerationState,
    ) -> Result<(Job, JobHandle), EngError> {
        if prompt.is_empty() {
            return Err(EngError::BadRequest("prompt has no tokens".to_string()));
        }
        let (events, receiver) = mpsc::channel(EVENT_CAPACITY);
        let (state, state_report) = oneshot::channel();
        let logprobs = if generation.sampler.wants_logprobs() {
            let (tx, rx) = mpsc::unbounded_channel();
            generation.set_logprobs_sender(tx);
            Some(rx)
        } else {
            None
        };
        let cancel = Arc::clone(&generation.cancel);
        Ok((
            Job {
                prompt,
                generation,
                score: None,
                decision: None,
                events,
                state,
                arrived_at: Instant::now(),
                prefix_boundary: None,
                root_boundary: None,
                tenant_scope: None,
                reasoning_effort: None,
                resume: None,
                span: tracing::Span::none(),
            },
            JobHandle {
                events: receiver,
                state: state_report,
                logprobs,
                cancel,
            },
        ))
    }

    /// Builds a scoring job. `prompt` is the full context (prompt plus continuation) so the
    /// shared admission and context checks see the whole request. The score itself keeps the two
    /// regions apart.
    pub(crate) fn new_score(
        prompt: Vec<u32>,
        generation: GenerationState,
        request: ScoreRequest,
    ) -> Result<ScoreJobParts, EngError> {
        let (mut job, handle) = Self::new(prompt, generation)?;
        let (reply, received) = oneshot::channel();
        job.score = Some(ScoreJob { request, reply });
        Ok((job, handle, received))
    }

    /// Builds a decision job carrying a JSON payload without pre-tokenized prompt ids.
    /// Admission, cancellation, and request logging share the worker job lifecycle.
    pub(crate) fn new_decision(
        generation: GenerationState,
        request: DecisionRequest,
    ) -> DecisionJobParts {
        let (events, receiver) = mpsc::channel(EVENT_CAPACITY);
        let (state, state_report) = oneshot::channel();
        let (reply, received) = oneshot::channel();
        let cancel = Arc::clone(&generation.cancel);
        let (n_questions, estimated_work_units) =
            super::decision_sched::inspect_decision_payload(&request.payload);
        (
            Job {
                prompt: Vec::new(),
                generation,
                score: None,
                decision: Some(DecisionJob {
                    request,
                    n_questions,
                    estimated_work_units,
                    reply,
                }),
                events,
                state,
                arrived_at: Instant::now(),
                prefix_boundary: None,
                root_boundary: None,
                tenant_scope: None,
                reasoning_effort: None,
                resume: None,
                span: tracing::Span::none(),
            },
            JobHandle {
                events: receiver,
                state: state_report,
                logprobs: None,
                cancel,
            },
            received,
        )
    }

    /// Returns the question count for a decision job, or `0` for non-decision jobs.
    pub(crate) fn decision_question_count(&self) -> u32 {
        self.decision.as_ref().map_or(0, |d| d.n_questions)
    }

    /// Takes the one-shot state sender out of the job for the one report a worker sends. It leaves
    /// a disconnected sender in its place: `send` consumes the sender, and the job stays whole for
    /// the callers that borrow it afterwards. A second take yields that idle sender, whose send
    /// reaches nobody: the report of a job is sent exactly once.
    pub(super) fn take_state_sender(&mut self) -> oneshot::Sender<JobState> {
        let (idle, _never_read) = oneshot::channel();
        std::mem::replace(&mut self.state, idle)
    }

    /// Names this job's request, so every transition the worker reports for it nests under a
    /// span that carries `request_id`. A disabled span costs one callsite check and no
    /// allocation, so a job without a name, and every job while tracing is off, pays nothing.
    pub(crate) fn set_request_id(&mut self, id: &str) {
        self.span = crate::sched::worker::job_span(id);
    }

    /// Marks the first `boundary` prompt tokens as the reusable prefix. The engine restores a
    /// saved prefix that matches them and saves the state after them.
    pub(crate) fn with_prefix_boundary(mut self, boundary: usize) -> Result<Job, EngError> {
        if boundary == 0 || boundary >= self.prompt.len() {
            return Err(EngError::BadRequest(
                "prefix boundary must lie inside the prompt".to_string(),
            ));
        }
        if self.root_boundary.is_some_and(|root| root >= boundary) {
            return Err(EngError::BadRequest(
                "the prefix boundary must lie after the root boundary".to_string(),
            ));
        }
        self.prefix_boundary = Some(boundary);
        Ok(self)
    }

    /// Marks the first `root` prompt tokens as the root save point: the engine saves them as a
    /// pinned root after prefilling them. The 2,048-token minimum of a root is the worker's
    /// rule, not the job's.
    pub(crate) fn with_root_boundary(mut self, root: usize) -> Result<Job, EngError> {
        let Some(boundary) = self.prefix_boundary else {
            return Err(EngError::BadRequest(
                "a root boundary needs a prefix boundary first".to_string(),
            ));
        };
        if root == 0 || root >= boundary {
            return Err(EngError::BadRequest(
                "the root boundary must lie inside the reusable prefix".to_string(),
            ));
        }
        self.root_boundary = Some(root);
        Ok(self)
    }

    /// Overrides the arrival timestamp (recorded at HTTP request entry or in tests).
    pub(crate) fn with_arrived_at(mut self, arrived_at: Instant) -> Self {
        self.arrived_at = arrived_at;
        self
    }

    /// Binds the canonical tenant/namespace scope onto this job for executor cache isolation.
    pub(crate) fn with_tenant_scope(mut self, scope: impl Into<Arc<str>>) -> Self {
        let scope: Arc<str> = scope.into();
        self.tenant_scope = (!scope.is_empty()).then_some(scope);
        self
    }

    /// Binds an optional per-request reasoning effort for steering-capable executors.
    pub(crate) fn with_reasoning_effort(
        mut self,
        effort: Option<crate::tokenizer::ReasoningEffort>,
    ) -> Self {
        self.reasoning_effort = effort;
        self
    }
}

impl JobHandle {
    pub(crate) fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// The state kinds the worker reported for this job, taken once, or `None` for a worker
    /// that reported none. `None` is the worker's silence, never a claim that the job carries
    /// no such state.
    pub(crate) fn take_state(&mut self) -> Option<JobState> {
        self.state.try_recv().ok()
    }

    /// Drains all buffered per-token logprob entries sent prior to the latest `JobEvent::Batch`.
    pub(crate) fn drain_logprobs(&mut self) -> Vec<TokenLogprob> {
        let Some(rx) = &mut self.logprobs else {
            return Vec::new();
        };
        let mut out = Vec::new();
        while let Ok(mut batch) = rx.try_recv() {
            out.append(&mut batch);
        }
        out
    }
}

impl Drop for JobHandle {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Sends a data event, keeping the last slot free for the terminal event.
pub(super) fn send_data(events: &mpsc::Sender<JobEvent>, event: JobEvent) -> bool {
    events.capacity() >= 2 && events.try_send(event).is_ok()
}

/// Sends the one terminal event into the slot that `send_data` keeps free.
pub(super) fn send_terminal(events: &mpsc::Sender<JobEvent>, event: JobEvent) {
    let _ = events.try_send(event);
}

pub(super) fn send_cancelled(events: &mpsc::Sender<JobEvent>, prompt_tokens: u32) {
    send_cancelled_with_resume(events, prompt_tokens, None);
}

pub(super) fn send_cancelled_with_resume(
    events: &mpsc::Sender<JobEvent>,
    prompt_tokens: u32,
    resume: Option<&PreemptResumeState>,
) {
    let (prompt_tokens, completion_tokens, first_token_margin) = match resume {
        Some(prev) => (
            prev.original_prompt_tokens,
            prev.prior_completion_tokens,
            prev.prior_first_token_margin,
        ),
        None => (prompt_tokens, 0, None),
    };
    send_data(
        events,
        JobEvent::Batch(DecodeBatch {
            tokens: Vec::new(),
            text: String::new(),
            finish: Some(DecodeFinish::Cancelled),
        }),
    );
    send_terminal(
        events,
        JobEvent::Finished(JobUsage {
            prompt_tokens,
            completion_tokens,
            reused_tokens: 0,
            prefix: None,
            prefill_bank: None,
            dormant: None,
            prefill_pieces: PrefillPieces::default(),
            first_token_margin,
            session_park: None,
            layer_visits: None,
        }),
    );
}

#[cfg(test)]
mod tests {
    use super::{
        EVENT_CAPACITY, Job, JobEvent, JobUsage, PrefillBankReport, PrefillPieces, PrefixHit,
        PrefixReport, PrefixTier,
    };
    use crate::EngError;
    use crate::family::executor::GenerationState;
    use crate::tokenizer::{IncrementalDecoder, Tokenizer};
    use std::sync::atomic::Ordering;

    const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2},"merges":[]}}"#;

    fn generation() -> GenerationState {
        let tokenizer = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("parse tokenizer");
        GenerationState::new(IncrementalDecoder::new(&tokenizer))
    }

    fn usage_event() -> JobEvent {
        JobEvent::Finished(JobUsage {
            prompt_tokens: 1,
            completion_tokens: 0,
            reused_tokens: 0,
            prefix: None,
            prefill_bank: None,
            dormant: None,
            prefill_pieces: PrefillPieces::default(),
            first_token_margin: None,
            session_park: None,
            layer_visits: None,
        })
    }

    #[test]
    fn prefill_bank_delta_saturates_and_keeps_each_after_histogram_length() {
        let after = PrefillBankReport {
            passes: 3,
            misses: 4,
            miss_histogram: vec![2, 8, 5],
            route_histogram: vec![2, 8],
            upload_bytes: 5,
            upload_ns: 6,
        };
        let before = PrefillBankReport {
            passes: 7,
            misses: 8,
            miss_histogram: vec![3, 4],
            route_histogram: vec![3, 4, 9],
            upload_bytes: 9,
            upload_ns: 10,
        };
        assert_eq!(
            after.saturating_sub(&before),
            PrefillBankReport {
                passes: 0,
                misses: 0,
                miss_histogram: vec![0, 4, 5],
                route_histogram: vec![0, 4],
                upload_bytes: 0,
                upload_ns: 0,
            }
        );
        // Reverse the shapes too: each histogram sees both a longer and a shorter baseline.
        assert_eq!(
            before.saturating_sub(&after),
            PrefillBankReport {
                passes: 4,
                misses: 4,
                miss_histogram: vec![1, 0],
                route_histogram: vec![1, 0, 9],
                upload_bytes: 4,
                upload_ns: 4,
            }
        );
    }

    #[test]
    fn a_default_prefix_report_is_all_zero_with_a_miss_and_the_hits_have_names() {
        assert_eq!(
            PrefixReport::default(),
            PrefixReport {
                entries: 0,
                bytes: 0,
                hit: PrefixHit::Miss,
                uncached_shared: 0,
                shadow: None,
                restore_drops: 0,
                evictions: 0,
                save_side: crate::family::session::SaveSideTotals::default(),
                tier: PrefixTier::default(),
            },
            "a literal, not the default under test"
        );
        let names = [
            (PrefixHit::Miss, "miss"),
            (PrefixHit::Root, "root"),
            (PrefixHit::Periodic, "periodic"),
            (PrefixHit::Tip, "tip"),
        ];
        for (hit, name) in names {
            assert_eq!(hit.as_str(), name, "{hit:?}");
        }
    }

    /// The `Periodic` row is the one no other test reaches, because the store-level tests
    /// restore roots and tips only.
    ///
    /// Mutation check: mapping `Some(SaveKind::Periodic)` to `PrefixHit::Tip` fails the
    /// periodic row.
    #[test]
    fn the_restored_kind_maps_to_its_prefix_hit_class() {
        use crate::family::session::SaveKind;
        let hits = [
            (None, PrefixHit::Miss),
            (Some(SaveKind::Root), PrefixHit::Root),
            (Some(SaveKind::Periodic), PrefixHit::Periodic),
            (Some(SaveKind::Tip), PrefixHit::Tip),
        ];
        for (kind, want) in hits {
            assert_eq!(
                PrefixHit::from(kind),
                want,
                "kind {kind:?} must name its own class"
            );
        }
    }

    #[test]
    fn a_job_rejects_an_empty_prompt() {
        let error = Job::new(Vec::new(), generation())
            .err()
            .expect("an empty prompt must fail");
        assert!(matches!(error, EngError::BadRequest(_)), "got {error:?}");
    }

    #[test]
    fn a_prefix_boundary_must_leave_a_token_after_it_and_cover_one_before_it() {
        let cases: [(usize, bool); 5] = [(0, false), (1, true), (2, true), (3, false), (4, false)];
        for (boundary, accepted) in cases {
            let (job, _handle) = Job::new(vec![5, 6, 7], generation()).expect("job");
            let result = job.with_prefix_boundary(boundary);
            assert_eq!(result.is_ok(), accepted, "boundary {boundary}");
            if let Ok(job) = result {
                assert_eq!(job.prefix_boundary, Some(boundary), "stored boundary");
            }
        }
    }

    #[test]
    fn a_new_job_carries_no_prefix_boundary() {
        let (job, _handle) = Job::new(vec![5, 6, 7], generation()).expect("job");
        assert_eq!(job.prefix_boundary, None);
        assert_eq!(job.root_boundary, None, "a fresh job carries no root");
    }

    #[test]
    fn a_root_boundary_needs_a_prefix_boundary_first() {
        let (job, _handle) = Job::new(vec![5, 6, 7], generation()).expect("job");
        let error = job
            .with_root_boundary(1)
            .err()
            .expect("a root without a tip must fail");
        assert!(matches!(error, EngError::BadRequest(_)), "got {error:?}");
    }

    #[test]
    fn a_new_prefix_boundary_must_stay_after_the_root_boundary() {
        let cases: [(usize, bool); 3] = [(2, false), (3, false), (5, true)];
        for (boundary, accepted) in cases {
            let (job, _handle) = Job::new(vec![5, 6, 7, 8, 9, 10], generation()).expect("job");
            let job = job.with_prefix_boundary(4).expect("tip");
            let job = job.with_root_boundary(3).expect("root");
            let result = job.with_prefix_boundary(boundary);
            assert_eq!(result.is_ok(), accepted, "boundary {boundary}");
            if let Ok(job) = result {
                assert_eq!(job.prefix_boundary, Some(boundary), "stored tip");
                assert_eq!(job.root_boundary, Some(3), "the root stays");
            }
        }
    }

    #[test]
    fn a_root_boundary_must_lie_inside_the_reusable_prefix() {
        let cases: [(usize, bool); 5] = [(0, false), (1, true), (2, true), (3, false), (4, false)];
        for (root, accepted) in cases {
            let (job, _handle) = Job::new(vec![5, 6, 7, 8], generation()).expect("job");
            let job = job.with_prefix_boundary(3).expect("boundary");
            let result = job.with_root_boundary(root);
            assert_eq!(result.is_ok(), accepted, "root {root}");
            if let Ok(job) = result {
                assert_eq!(job.root_boundary, Some(root), "stored root");
            }
        }
    }

    #[test]
    fn the_job_channel_holds_1024_events_and_then_reports_full() {
        let (job, _handle) = Job::new(vec![0], generation()).expect("job");
        for index in 0..EVENT_CAPACITY {
            job.events
                .try_send(usage_event())
                .unwrap_or_else(|error| panic!("event {index} did not fit: {error:?}"));
        }
        // 1,024 data events plus the one Started control slot.
        assert_eq!(EVENT_CAPACITY, 1_025);
        assert!(
            job.events.try_send(usage_event()).is_err(),
            "event 1026 fit into the channel"
        );
    }

    #[test]
    fn dropping_the_handle_cancels_the_job() {
        let (job, handle) = Job::new(vec![0], generation()).expect("job");
        assert!(!job.generation.cancel.load(Ordering::SeqCst));
        drop(handle);
        assert!(
            job.generation.cancel.load(Ordering::SeqCst),
            "a dropped handle left the job running"
        );
    }

    #[test]
    fn the_handle_cancels_the_flag_that_the_executor_reads() {
        let (job, handle) = Job::new(vec![0], generation()).expect("job");
        assert!(!handle.is_cancelled(), "a new job starts cancelled");
        handle.cancel();
        assert!(handle.is_cancelled(), "the handle lost its own cancel");
        assert!(
            job.generation.cancel.load(Ordering::SeqCst),
            "the generation state does not see the cancel"
        );
    }
}

#[cfg(test)]
mod state_contract_tests {
    use super::*;

    /// The eight kinds of the elastic plan's section 7.2: the field, the engine file that owns it,
    /// and the item in that file the field's own doc comment must name.
    const KINDS: [(&str, &str, &str); 8] = [
        ("kv", "family/parking.rs", "ParkedPayload"),
        ("recurrent", "family/step/snapshot.rs", "StateSnapshot"),
        ("sampler", "family/sampler.rs", "Sampler"),
        (
            "grammar",
            "tokenizer/lazy_grammar.rs",
            "LazyGrammarController",
        ),
        ("positions", "family/session.rs", "TokenStepper"),
        ("pending", "tokenizer/output.rs", "DecodeFinish"),
        ("budget", "server/budget.rs", "BudgetPlan"),
        (
            "identity",
            "family/execution_identity.rs",
            "ExecutionIdentity",
        ),
    ];

    fn source(relative: &str) -> String {
        std::fs::read_to_string(format!("{}/{}", env!("CARGO_MANIFEST_DIR"), relative))
            .unwrap_or_else(|error| panic!("{relative} is readable: {error}"))
    }

    /// The doc comment directly above one field of `JobState`.
    fn field_doc(kind: &str) -> String {
        let file = source("src/sched/job.rs");
        let needle = format!("pub(crate) {kind}: ");
        let at = file
            .find(&needle)
            .unwrap_or_else(|| panic!("JobState has a `{kind}` field"));
        let line_start = file[..at].rfind('\n').map_or(0, |index| index + 1);
        let mut doc = String::new();
        for line in file[..line_start].lines().rev() {
            let line = line.trim();
            if !line.starts_with("///") {
                break;
            }
            doc.push_str(line);
            doc.push('\n');
        }
        doc
    }

    #[test]
    fn every_kind_names_its_owner_in_the_engine() {
        for (kind, owner_path, owner_item) in KINDS {
            let doc = field_doc(kind);
            assert!(
                doc.contains(owner_path),
                "the `{kind}` doc comment names {owner_path}: {doc}"
            );
            assert!(
                doc.contains(owner_item),
                "the `{kind}` doc comment names {owner_item}: {doc}"
            );
            assert!(
                source(&format!("src/{owner_path}")).contains(owner_item),
                "{owner_path} owns {owner_item}"
            );
        }
    }

    #[test]
    fn the_report_names_exactly_the_eight_kinds() {
        let value = serde_json::to_value(JobState::all_dropped("test")).expect("state serializes");
        let mut names: Vec<&str> = value
            .as_object()
            .expect("an object")
            .keys()
            .map(String::as_str)
            .collect();
        names.sort_unstable();
        let mut want: Vec<&str> = KINDS.iter().map(|(kind, _, _)| *kind).collect();
        want.sort_unstable();
        assert_eq!(names, want);
    }

    #[test]
    fn a_kind_recorded_as_dropped_is_not_a_kind_carried() {
        let dropped = JobState::all_dropped("no_owner_reported");
        let mut carried = dropped.clone();
        carried.kv = KindState::carried(String::new());
        assert_ne!(dropped.digest(), carried.digest());
        let terms = BudgetTerms {
            requested_budget: 4,
            effective_budget: 2,
        };
        assert_eq!(
            serde_json::to_value(BudgetState::carried(terms)).expect("budget serializes"),
            serde_json::json!({
                "carried": {
                    "digest": digest_of("fifi-budget-v1", &terms),
                    "terms": {"requested_budget": 4, "effective_budget": 2}
                }
            })
        );
        assert_ne!(
            JobState::positions_digest(&[1, 2], 2, None),
            JobState::positions_digest(&[1, 2], 3, None)
        );
        assert_ne!(
            JobState::positions_digest(&[1, 2], 2, None),
            JobState::positions_digest(&[1, 2], 2, Some(3))
        );
    }

    #[test]
    fn a_job_end_report_carries_what_its_owners_expose() {
        let sampler = crate::family::sampler::Sampler::new(
            crate::family::sampler::SamplingParams::greedy(),
            7,
        );
        let state = JobState::at_job_end(&sampler, None, Some(DecodeFinish::Length));
        assert!(matches!(state.sampler, KindState::Carried { .. }));
        assert_eq!(
            state.grammar,
            KindState::dropped("no_grammar_on_this_request")
        );
        assert_eq!(
            state.positions,
            KindState::dropped("the_session_does_not_expose_its_positions")
        );
        assert!(matches!(state.pending, KindState::Carried { .. }));
        assert!(matches!(state.budget, BudgetState::Dropped { .. }));
        assert!(matches!(state.identity, KindState::Dropped { .. }));
        // Two samplers built the same way name the same sampler kind; another seed names another.
        let same = crate::family::sampler::Sampler::new(
            crate::family::sampler::SamplingParams::greedy(),
            7,
        );
        assert_eq!(
            state.sampler,
            JobState::at_job_end(&same, None, Some(DecodeFinish::Length)).sampler
        );
        let other = crate::family::sampler::Sampler::new(
            crate::family::sampler::SamplingParams::greedy(),
            8,
        );
        assert_ne!(
            state.sampler,
            JobState::at_job_end(&other, None, Some(DecodeFinish::Length)).sampler
        );
        // The terminal boundary's pending kind names the finish status, never a suspended step.
        assert_ne!(
            state.pending,
            JobState::at_job_end(&sampler, None, Some(DecodeFinish::Stop)).pending
        );
    }
}
