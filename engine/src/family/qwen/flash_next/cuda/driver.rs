//! The Flash-Next token driver: one token end to end, behind the shared `TokenStepper` seam.
//!
//! WHAT: [`TokenDriver`] runs the sequence of the host reference (`family/qwen/flash_next/step.rs`) over
//! two collaborators and owns the position, the poison flag and the fed count:
//!
//! 1. [`TokenFeeds::begin`]: the embedding row repeated over the branches (the initial stream) and
//!    the PLE embedding of the token, both host work (`feeds`, `embedding`, `ple_feed`).
//! 2. [`write_start`] to the device: the step parameters (token and position) and the stream.
//! 3. The layers before the PLE layer.
//! 4. The PLE block: the stream comes back to the host, [`TokenFeeds::ple_update`] returns the
//!    update, and the sum goes back to the device (the host reference adds it to the stream before
//!    the PLE layer's attention read).
//! 5. The remaining layers.
//! 6. With logits wanted: the final mixer, `lm_head` and the read-back of the logits row.
//! 7. The health check (status word and the sticky arithmetic flag) and the position advance.
//!
//! The device half is [`TokenDevice`] (the decode step and its MoE block on a card), the host half is
//! [`TokenFeeds`] (the pack's embedding and the PLE feed). The traits exist so that the sequence,
//! the poison rule and the executor on top of it run in host tests against fakes; the card
//! implementations are `device.rs` and `pack_feeds.rs`.
//!
//! The fed rule of `TokenStepper`: `fed` advances when, and only when, the model state consumed the
//! token. A failure anywhere after the first write to the card poisons the driver: every later
//! feed is refused until `reset`, as the host reference does after a failed step.
//!
//! Sampling is the shared one: [`TokenStepper::next_token`] reads the logits row and
//! `sample_logits` draws from the first `sampler_vocab` values, so the padded ids of the head
//! (above the tokenizer's vocabulary) are never drawn and a greedy request is argmax.

use std::{
    ops::Range,
    time::{Duration, Instant},
};

use super::feeds::{StartShape, StartSink, write_start};
use super::phases::Phases;
use super::ple_feed::PleKeyValue;
use crate::family::scoring::CompactRow;
use crate::{EngError, family::session::TokenStepper};

type Result<T> = std::result::Result<T, EngError>;

/// Shared specialist arena state slot identifier (`step::layout::ArenaStateSlot`),
/// re-exported here so host driver/executor tests and CUDA steps name the same slot enum.
pub(in super::super) use crate::family::step::layout::ArenaStateSlot as StateSlot;

/// The sizes the driver checks and splits the layers by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::family::qwen::flash_next) struct DriverShape {
    /// Decoder layers the device runs.
    pub(in crate::family::qwen::flash_next) layers: usize,
    /// The layer whose attention read follows the PLE update.
    pub(in crate::family::qwen::flash_next) ple_layer: usize,
    /// Positions the K/V caches hold: the context limit of the driver.
    pub(in crate::family::qwen::flash_next) positions: usize,
    /// The sizes of one token start.
    pub(in crate::family::qwen::flash_next) start: StartShape,
}

/// Where the wall time of the last token went. The layer launches are queued, but each MoE block
/// waits on the host for its classify log, so a phase holds the device work it had to wait for; the
/// work still queued when a phase ends is paid by the next call that waits (the stream read-back
/// or the logits read-back).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct TokenTimes {
    /// The embedding row, the n-gram plan and the n-gram row reads.
    pub(super) rows: Duration,
    /// The start write: step parameters and stream.
    pub(super) start: Duration,
    /// The layers before the PLE layer.
    pub(super) layers_before: Duration,
    /// The stream read-back at the PLE layer: the wait for everything queued before it.
    pub(super) ple_sync: Duration,
    /// The host PLE step (convolution, projections, norms).
    pub(super) ple_host: Duration,
    /// The stream write-back.
    pub(super) ple_write: Duration,
    /// The layers from the PLE layer on.
    pub(super) layers_after: Duration,
    /// The final mixer, the head and the logits read-back (zero for a fed token).
    pub(super) head: Duration,
    /// The health read.
    pub(super) health: Duration,
}

/// The start vectors of a token.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::family::qwen::flash_next) struct StartVectors {
    /// `branches * hidden`: the embedding row once per branch.
    pub(in crate::family::qwen::flash_next) stream: Vec<f32>,
    /// `ple_embed`: the PLE embedding of the token (its n-gram rows).
    pub(in crate::family::qwen::flash_next) ple_embedding: Vec<f32>,
}

/// Wall times nested inside the chunk driver's `begin(host feeds)` phase.
#[derive(Clone, Copy, Default)]
pub(in crate::family::qwen::flash_next) struct FeedProfile {
    pub(super) serial_rows: usize,
    pub(super) bulk_rows: usize,
    pub(super) token_embedding: Duration,
    pub(super) serial_ngram: Duration,
    pub(super) bulk_plan_submit: Duration,
    pub(super) bulk_join: Duration,
    pub(super) bulk_assembly: Duration,
}

impl std::fmt::Display for FeedProfile {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "serial_rows={} bulk_rows={} token_embedding_ns={} serial_ngram_ns={} \
             bulk_plan_submit_ns={} bulk_join_ns={} bulk_assembly_ns={}",
            self.serial_rows,
            self.bulk_rows,
            self.token_embedding.as_nanos(),
            self.serial_ngram.as_nanos(),
            self.bulk_plan_submit.as_nanos(),
            self.bulk_join.as_nanos(),
            self.bulk_assembly.as_nanos(),
        )
    }
}

/// The host side of a token: the embedding table and the PLE feed.
pub(in crate::family::qwen::flash_next) trait TokenFeeds {
    /// The start vectors of `token`. Reads the pack and the n-gram table; changes no state.
    fn begin(&mut self, token: u32) -> Result<StartVectors>;
    /// The start vectors of a whole chunk, in order. The default reads one token at a time,
    /// which serves a stateless feed; a feed whose `ple_update` consumes per-token rows must
    /// override it, because the plain `begin` holds one pending row set at a time.
    fn begin_chunk(&mut self, tokens: &[u32], _profile: bool) -> Result<Vec<StartVectors>> {
        tokens.iter().map(|&token| self.begin(token)).collect()
    }

    fn take_feed_profile(&mut self) -> Option<FeedProfile> {
        None
    }
    /// Optional host pre-gather overlapped while the device executes layers `0..ple_layer`.
    fn prepare_ple(&mut self, _token: u32) -> Result<()> {
        Ok(())
    }
    /// The PLE update for `token` given the stream at the PLE layer's input (`branches * hidden`).
    fn ple_update(&mut self, token: u32, stream: &[f32]) -> Result<Vec<f32>>;
    /// Installs the key/value pair a device-projected row returns, for the next `ple_update`.
    /// The default refuses: only the device PLE route takes pairs.
    fn set_ple_pair(&mut self, _pair: PleKeyValue) -> Result<()> {
        Err(EngError::BadRequest(
            "this feed does not take device PLE pairs".to_string(),
        ))
    }
    /// Forgets the history and the ring: a new sequence.
    fn reset(&mut self);
    /// The host half of a resume snapshot (token history, host ring mirror), or `None` for a
    /// feed with no PLE state. The default is `None`.
    fn ple_state(&self) -> Option<(&[u32], &[f32])> {
        None
    }
    /// Installs a saved host half, as a prefix restore brings the feed back to a boundary.
    /// The default refuses: only a feed with PLE state resumes.
    fn ple_resume(&mut self, _history: &[u32], _ring: &[f32]) -> Result<()> {
        Err(EngError::BadRequest(
            "this feed has no PLE state to resume".to_string(),
        ))
    }
}

/// The fixed device state a resume saves: one raw byte image per copied slot (the GDN recurrent
/// states, their conv rings, the PLE device ring AND the QSA raw-key ring — its slots hold the
/// open block's accumulated raw keys, which the saving job's own continuation overwrites), the
/// position the model had consumed, and the PLE feed's host half. The QSA K/V planes and the
/// indexer keys are not here: they stay in place on the card and a restore rewinds the valid
/// length onto them.
#[derive(Clone)]
pub(in super::super) struct ResumeSnapshot {
    /// `(slot, bytes)` for every copied slot (the GDN recurrent states, their conv rings, the
    /// PLE device ring, the QSA raw-key ring).
    pub(in super::super) parts: Vec<(StateSlot, Vec<u8>)>,
    /// Tokens the model had consumed when the boundary was saved (the pending token excluded).
    pub(in super::super) pos: usize,
    /// The PLE feed's token history at the boundary.
    pub(in super::super) ple_history: Vec<u32>,
    /// The PLE feed's host ring mirror at the boundary.
    pub(in super::super) ple_ring: Vec<f32>,
}

impl ResumeSnapshot {
    /// The host bytes this snapshot holds: its fixed parts, the PLE token history and the
    /// PLE ring mirror.
    pub(in super::super) fn host_bytes(&self) -> u64 {
        let parts: u64 = self.parts.iter().map(|(_, bytes)| bytes.len() as u64).sum();
        let history = (self.ple_history.len() as u64) * std::mem::size_of::<u32>() as u64;
        let ring = (self.ple_ring.len() as u64) * std::mem::size_of::<f32>() as u64;
        parts + history + ring
    }
}

/// Fixed-state and canonical snapshot device IO for a driver's device: the seam a [`ResumesState`]
/// driver reads and installs its boundary or full [`StateSnapshot`] through.
pub(super) trait StateIo {
    /// Reads every copied slot, behind the queued work.
    fn read_fixed_state(&self) -> Result<Vec<(StateSlot, Vec<u8>)>>;
    /// The bytes [`Self::read_fixed_state`] will produce, without reading them: the host
    /// charge of one snapshot's fixed part.
    fn fixed_state_bytes(&self) -> u64;
    /// Installs every copied slot, ordered before the next launch.
    fn write_fixed_state(&mut self, parts: &[(StateSlot, Vec<u8>)]) -> Result<()>;
    /// Canonical `step-state-v2` shape when this device backs full-arena persistence.
    fn device_snapshot_shape(
        &self,
        _tail_bytes: usize,
    ) -> Option<Result<crate::family::step::snapshot::SnapshotShape>> {
        None
    }
    /// Exports a canonical [`StateSnapshot`] at `fed` with `tail` appended to `ExtraFixed`.
    fn export_device_snapshot(
        &self,
        _fed: usize,
        _tail: &[u8],
    ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>> {
        Ok(None)
    }
    /// Imports a canonical [`StateSnapshot`] carrying `tail_bytes` of host fixed state.
    fn import_device_snapshot<'s>(
        &mut self,
        _snap: &'s crate::family::step::snapshot::StateSnapshot,
        _tail_bytes: usize,
    ) -> Result<(usize, &'s [u8])> {
        Err(EngError::BadRequest(
            "this device does not support full state snapshots".to_string(),
        ))
    }
}

pub(super) fn driver_snapshot_shape<D: StateIo, F: TokenFeeds>(
    device: &D,
    feeds: &F,
) -> Option<Result<crate::family::step::snapshot::SnapshotShape>> {
    let tail_bytes = match feeds.ple_state() {
        Some((_, ring)) => match crate::family::step::snapshot::host_ple_tail_bytes(ring.len()) {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        },
        None => 0,
    };
    device.device_snapshot_shape(tail_bytes)
}

pub(super) fn export_driver_snapshot<D: StateIo, F: TokenFeeds>(
    device: &D,
    feeds: &F,
    pos: usize,
) -> Result<Option<crate::family::step::snapshot::StateSnapshot>> {
    let tail = match feeds.ple_state() {
        Some((history, ring)) => crate::family::step::snapshot::pack_host_ple_tail(history, ring)?,
        None => Vec::new(),
    };
    device.export_device_snapshot(pos, &tail)
}

pub(super) fn import_driver_snapshot<D: StateIo, F: TokenFeeds>(
    device: &mut D,
    feeds: &mut F,
    snap: &crate::family::step::snapshot::StateSnapshot,
) -> Result<usize> {
    let ring_len = feeds.ple_state().map(|(_, ring)| ring.len());
    let tail_bytes = match ring_len {
        Some(len) => crate::family::step::snapshot::host_ple_tail_bytes(len)?,
        None => 0,
    };
    let (fed, tail) = device.import_device_snapshot(snap, tail_bytes)?;
    if let Some(len) = ring_len {
        let (history, ring) = crate::family::step::snapshot::unpack_host_ple_tail(tail, len)?;
        feeds.ple_resume(&history, &ring)?;
    }
    Ok(fed)
}

/// The resume seam of the drivers: what the executor's prefix store saves and restores. The
/// position count comes from [`TokenStepper::fed`].
pub(in super::super) trait ResumesState: StepperPositions {
    /// This owner's accounting publication point, when it owns one.
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        None
    }
    /// Publish at an owner-thread lifecycle boundary. The default publishes nothing.
    fn publish_accounting(&self) -> bool {
        false
    }

    fn save_resume(&self) -> Result<ResumeSnapshot>;
    fn restore_resume(&mut self, snapshot: &ResumeSnapshot) -> Result<()>;
    fn snapshot_shape(&self) -> Option<Result<crate::family::step::snapshot::SnapshotShape>> {
        None
    }
    fn supports_full_snapshot(&self) -> bool {
        self.snapshot_shape().is_some_and(|r| r.is_ok())
    }
    fn export_full_snapshot(&self) -> Result<Option<crate::family::step::snapshot::StateSnapshot>> {
        Ok(None)
    }
    fn import_full_snapshot(
        &mut self,
        _snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<()> {
        Err(EngError::BadRequest(
            "this driver does not support full state snapshots".to_string(),
        ))
    }
    /// The arena generation the driver is in: one advance per fresh sequence. The executor
    /// stamps it into the prefix store's path, so a restore at any other generation never
    /// matches the entry — the rows it left in place may have been overwritten meanwhile.
    fn resume_generation(&self) -> u64;
    /// The expert bank's lifetime counters for the request log's `prefill_bank_*` keys
    /// (log-only). The default is `None`: a driver without an expert bank reports nothing.
    fn bank_snapshot(&self) -> Option<crate::sched::job::PrefillBankReport> {
        None
    }
    /// The rung's decode miss line for the turn boundary (log-only). The
    /// default is `None`: a driver without a disk-rung bank reports nothing.
    fn rung_miss_line(&self) -> Option<String> {
        None
    }
    /// Drops the rung's open decode step — the one an aborted turn leaves
    /// half-observed — so an aborted turn's line counts only closed steps.
    /// The default does nothing: a driver without a rung has nothing open.
    fn discard_decode_step(&self) {}
    /// The host bytes [`Self::save_resume`] would produce now, without reading any device
    /// state: the budget charge of one more entry.
    fn resume_host_bytes(&self) -> u64;
}

/// What the head of one token should produce. `None` is a plain feed, `Logits` is the host
/// readback path, and `Compact` is the shared device reduction.
#[derive(Clone, Copy)]
enum HeadRequest {
    None,
    Logits,
    Compact { selected: u32, sampler_vocab: usize },
}

impl HeadRequest {
    fn runs_head(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// What the head produced. The caller's mode decides which variant is expected.
enum HeadResult {
    None,
    Logits(Vec<f32>),
    Compact(CompactRow),
}

/// The device side of a token. It is the sink of the token start.
pub(in crate::family::qwen::flash_next) trait TokenDevice:
    StartSink
{
    /// This owner's accounting publication point, when it owns one.
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        None
    }
    /// Publish at an owner-thread lifecycle boundary. The default publishes nothing.
    fn publish_accounting(&self) -> bool {
        false
    }

    /// Clears the per-token flags (the EXL3 flag and the status word). Called once per token, after
    /// the start is written and before the first layer.
    fn begin_token(&mut self) -> Result<()>;
    /// Queues layers `range` for the token at `pos`.
    fn layers(&mut self, range: Range<usize>, pos: usize) -> Result<()>;
    /// The stream (`branches * hidden`), read back behind the queued work.
    fn read_stream(&mut self) -> Result<Vec<f32>>;
    /// Replaces the stream.
    fn write_stream_back(&mut self, stream: &[f32]) -> Result<()>;
    /// Queues the final mixer and the head.
    fn head(&mut self) -> Result<()>;
    /// The logits row of the last head, behind the queued work.
    fn read_logits(&mut self) -> Result<Vec<f32>>;
    /// The width of the resident logits row when this device can score it without a readback.
    /// The default is `None`: a device without a resident row reports no compact capability.
    fn compact_vocab(&self) -> Option<usize> {
        None
    }
    /// Whether [`Self::compact_row`] can report the shared reduction. A device reports it only
    /// when its logits slot and the shared row-score kernel are both available.
    fn supports_compact_scoring(&self) -> bool {
        self.compact_vocab().is_some()
    }
    /// Scores the resident row after [`Self::head`] for `selected` over the first
    /// `sampler_vocab` ids. The default is `None`; a caller chooses this path only after
    /// [`Self::supports_compact_scoring`] says yes.
    fn compact_row(&mut self, _selected: u32, _sampler_vocab: usize) -> Result<Option<CompactRow>> {
        Ok(None)
    }
    /// Reads the status word and the arithmetic flag; refuses a token that set either.
    fn check_health(&mut self) -> Result<()>;
    /// Zeroes the persistent state: a new sequence.
    fn reset(&mut self) -> Result<()>;
    /// Expert bank misses so far, for a device with a bank.
    fn bank_misses(&self) -> Option<u64> {
        None
    }
    /// The bank's lifetime counters for the request log's `prefill_bank_*` keys (log-only),
    /// for a device with a bank.
    fn bank_snapshot(&self) -> Option<crate::sched::job::PrefillBankReport> {
        None
    }
    /// The rung's decode miss line for the turn boundary (log-only), for a
    /// device with a disk-rung bank.
    fn rung_miss_line(&self) -> Option<String> {
        None
    }
    /// Drops the rung's open decode step (an aborted turn's half-observed
    /// one), for a device with a disk-rung bank.
    fn discard_decode_step(&self) {}
    /// Opens device phase `phase` of the token's phase clock (the profile switch), for a device
    /// that carries the clock; any other device does nothing.
    fn mark(&mut self, _phase: usize) -> Result<()> {
        Ok(())
    }
    /// Adds the host time the driver spent in host phase `phase`, for a device that carries the
    /// clock.
    fn host_phase(&mut self, _phase: Phases, _spent: Duration) {}
    /// Names the step: `sampled` when it ends in the head and the logits row, for a device that
    /// carries the phase clock; any other device does nothing.
    fn step_kind(&mut self, _sampled: bool) {}
}

/// The token driver: a [`TokenStepper`] over a device and its feeds.
pub(in crate::family::qwen::flash_next) struct TokenDriver<D: TokenDevice, F: TokenFeeds> {
    device: D,
    feeds: F,
    shape: DriverShape,
    /// Tokens the state has consumed: the next position.
    pos: usize,
    poisoned: bool,
    /// Advances once per fresh sequence (at the ATTEMPT of its first row, so a failed or
    /// partial first write also advances it; the row never needs to commit): the
    /// in-place rows a resume leaves on the card belong to the generation that wrote them, so a
    /// snapshot saved at another generation is structurally unusable and never matches.
    generation: u64,
    times: TokenTimes,
}

impl<D: TokenDevice, F: TokenFeeds> TokenDriver<D, F> {
    pub(in crate::family::qwen::flash_next) fn new(
        device: D,
        feeds: F,
        shape: DriverShape,
    ) -> Result<Self> {
        super::driver::chunk::prof::check_switch_spelling()?;
        if shape.layers == 0 || shape.ple_layer >= shape.layers || shape.positions == 0 {
            return Err(EngError::BadRequest(format!(
                "Flash-Next driver: {} layers with the PLE layer at {} and {} positions",
                shape.layers, shape.ple_layer, shape.positions
            )));
        }
        Ok(Self {
            device,
            feeds,
            shape,
            pos: 0,
            generation: 0,
            poisoned: false,
            times: TokenTimes::default(),
        })
    }

    /// Where the last token's time went.
    pub(super) fn last_times(&self) -> TokenTimes {
        self.times
    }

    /// Expert bank misses so far.
    pub(super) fn bank_misses(&self) -> Option<u64> {
        self.device.bank_misses()
    }

    /// The bank's lifetime counters for the request log (log-only).
    pub(super) fn bank_snapshot(&self) -> Option<crate::sched::job::PrefillBankReport> {
        self.device.bank_snapshot()
    }

    /// Positions the caches hold.
    pub(super) fn positions(&self) -> usize {
        self.shape.positions
    }

    /// The device, shared with the routing-diagnostics reads; tests also poke it directly.
    pub(in super::super) fn device(&self) -> &D {
        &self.device
    }

    /// The device mutably, for the executor tests' failure injection and fixture writes.
    #[cfg(test)]
    pub(super) fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    #[cfg(test)]
    pub(super) fn feeds(&self) -> &F {
        &self.feeds
    }

    /// One token. `head` selects a plain feed, a full logits readback, or the device reduction.
    fn run_token(&mut self, token: u32, head: HeadRequest) -> Result<HeadResult> {
        if self.poisoned {
            return Err(EngError::BadRequest(
                "Flash-Next driver: the state needs a reset after a failed step".into(),
            ));
        }
        if self.pos >= self.shape.positions {
            return Err(EngError::ContextLimit(format!(
                "Flash-Next driver: the caches hold {} positions",
                self.shape.positions
            )));
        }
        // A refused id changes nothing; `write_start` repeats the rule, but inside the queued part,
        // where a failure poisons the driver.
        if usize::try_from(token).is_ok_and(|id| id >= self.shape.start.sampler_vocab) {
            return Err(EngError::BadRequest(format!(
                "token id {token} is outside the sampler vocabulary 0..{}",
                self.shape.start.sampler_vocab
            )));
        }
        // Host reads only: a failure here leaves the state as it was.
        let opened = Instant::now();
        let start = self.feeds.begin(token)?;
        self.device.host_phase(Phases::Rows, opened.elapsed());
        // The generation advances at the ATTEMPT of a fresh sequence's first row, not only on
        // success: a first chunk that fails after queueing device work may still have written
        // the rows, and a stale snapshot must never survive that.
        if self.pos == 0 {
            self.generation += 1;
        }
        self.times = TokenTimes {
            rows: opened.elapsed(),
            ..TokenTimes::default()
        };
        let outcome = self.queue(token, &start, head);
        match outcome {
            Ok(output) => {
                self.pos += 1;
                Ok(output)
            }
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }

    /// Everything after the first write to the card.
    fn queue(&mut self, token: u32, start: &StartVectors, head: HeadRequest) -> Result<HeadResult> {
        let pos = self.pos;
        let shape = self.shape;
        self.device.step_kind(head.runs_head());
        let mut clock = Instant::now();
        let mut lap = || {
            let spent = clock.elapsed();
            clock = Instant::now();
            spent
        };
        write_start(
            &mut self.device,
            &shape.start,
            token,
            pos,
            &start.stream,
            &start.ple_embedding,
        )?;
        self.device.begin_token()?;
        self.times.start = lap();
        self.device.host_phase(Phases::Start, self.times.start);
        self.device.mark(Phases::Begin.index())?;
        self.device.layers(0..shape.ple_layer, pos)?;
        self.feeds.prepare_ple(token)?;
        self.times.layers_before = lap();
        self.device.mark(Phases::PleSync.index())?;
        let mut stream = self.device.read_stream()?;
        self.times.ple_sync = lap();
        self.device.mark(Phases::PleHost.index())?;
        let update = self.feeds.ple_update(token, &stream)?;
        self.times.ple_host = lap();
        if update.len() != stream.len() {
            return Err(EngError::BadRequest(format!(
                "Flash-Next driver: the PLE update has {} values for a stream of {}",
                update.len(),
                stream.len()
            )));
        }
        for (value, delta) in stream.iter_mut().zip(&update) {
            *value += delta;
        }
        self.device.mark(Phases::PleWrite.index())?;
        self.device.write_stream_back(&stream)?;
        self.times.ple_write = lap();
        self.device.layers(shape.ple_layer..shape.layers, pos)?;
        self.times.layers_after = lap();
        let output = match head {
            HeadRequest::None => HeadResult::None,
            HeadRequest::Logits => {
                self.device.mark(Phases::Head.index())?;
                self.device.head()?;
                self.device.mark(Phases::Logits.index())?;
                let row = self.device.read_logits()?;
                self.times.head = lap();
                HeadResult::Logits(row)
            }
            HeadRequest::Compact {
                selected,
                sampler_vocab,
            } => {
                self.device.mark(Phases::Head.index())?;
                self.device.head()?;
                self.device.mark(Phases::Logits.index())?;
                let row = self
                    .device
                    .compact_row(selected, sampler_vocab)?
                    .ok_or_else(|| {
                        EngError::BadRequest(
                            "score: the Flash-Next device returned no compact row".to_string(),
                        )
                    })?;
                self.times.head = lap();
                HeadResult::Compact(row)
            }
        };
        self.device.mark(Phases::Health.index())?;
        self.device.check_health()?;
        self.times.health = lap();
        Ok(output)
    }
}

/// The one [`TokenStepper`] method beyond the trait that an executor calls: the number of
/// positions the caches hold.
pub(crate) trait StepperPositions: TokenStepper {
    fn positions(&self) -> usize;
}

impl<D: TokenDevice, F: TokenFeeds> StepperPositions for TokenDriver<D, F> {
    fn positions(&self) -> usize {
        self.positions()
    }
}

impl<D: TokenDevice, F: TokenFeeds> TokenStepper for TokenDriver<D, F> {
    const OPERATION: &'static str = "flash_next_cuda";

    fn feed(&mut self, token: u32) -> Result<()> {
        self.run_token(token, HeadRequest::None).map(|_| ())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
        match self.run_token(token, HeadRequest::Logits)? {
            HeadResult::Logits(row) => Ok(row),
            _ => Err(EngError::Backend {
                operation: Self::OPERATION,
                message: "the logits step returned no logits".to_string(),
            }),
        }
    }

    fn supports_compact_scoring(&self) -> bool {
        self.device.supports_compact_scoring()
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>> {
        let Some(vocab) = self.device.compact_vocab() else {
            return Ok(None);
        };
        if !(2..=vocab).contains(&sampler_vocab) {
            return Err(EngError::BadRequest(format!(
                "score: sampler vocabulary {sampler_vocab} is outside 2..={vocab}"
            )));
        }
        match self.run_token(
            token,
            HeadRequest::Compact {
                selected,
                sampler_vocab,
            },
        )? {
            HeadResult::Compact(row) => Ok(Some(row)),
            _ => Err(EngError::BadRequest(
                "score: the Flash-Next device returned no compact row".to_string(),
            )),
        }
    }

    fn fed(&self) -> usize {
        self.pos
    }

    fn reset(&mut self) -> Result<()> {
        self.device.reset()?;
        self.feeds.reset();
        self.pos = 0;
        self.poisoned = false;
        Ok(())
    }
}

impl<D: TokenDevice + StateIo, F: TokenFeeds> ResumesState for TokenDriver<D, F> {
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        TokenDevice::accounting_slot(&self.device)
    }
    fn publish_accounting(&self) -> bool {
        TokenDevice::publish_accounting(&self.device)
    }

    fn rung_miss_line(&self) -> Option<String> {
        self.device.rung_miss_line()
    }

    fn discard_decode_step(&self) {
        self.device.discard_decode_step();
    }

    fn resume_generation(&self) -> u64 {
        self.generation
    }

    fn bank_snapshot(&self) -> Option<crate::sched::job::PrefillBankReport> {
        TokenDriver::bank_snapshot(self)
    }

    fn save_resume(&self) -> Result<ResumeSnapshot> {
        let parts = self.device.read_fixed_state()?;
        let (ple_history, ple_ring) = self.feeds.ple_state().unwrap_or((&[], &[]));
        Ok(ResumeSnapshot {
            parts,
            pos: self.pos,
            ple_history: ple_history.to_vec(),
            ple_ring: ple_ring.to_vec(),
        })
    }

    fn restore_resume(&mut self, snapshot: &ResumeSnapshot) -> Result<()> {
        self.device.write_fixed_state(&snapshot.parts)?;
        if !snapshot.ple_ring.is_empty() {
            self.feeds
                .ple_resume(&snapshot.ple_history, &snapshot.ple_ring)?;
        }
        self.pos = snapshot.pos;
        self.poisoned = false;
        Ok(())
    }

    fn resume_host_bytes(&self) -> u64 {
        let (ple_history, ple_ring) = self.feeds.ple_state().unwrap_or((&[], &[]));
        let history = (ple_history.len() as u64) * std::mem::size_of::<u32>() as u64;
        let ring = (ple_ring.len() as u64) * std::mem::size_of::<f32>() as u64;
        self.device.fixed_state_bytes() + history + ring
    }

    fn snapshot_shape(&self) -> Option<Result<crate::family::step::snapshot::SnapshotShape>> {
        driver_snapshot_shape(&self.device, &self.feeds)
    }

    fn export_full_snapshot(&self) -> Result<Option<crate::family::step::snapshot::StateSnapshot>> {
        export_driver_snapshot(&self.device, &self.feeds, self.pos)
    }

    fn import_full_snapshot(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<()> {
        let fed = import_driver_snapshot(&mut self.device, &mut self.feeds, snap)?;
        self.generation += 1;
        self.pos = fed;
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "staged for the chunked prefill step")
)]
pub(in super::super) mod chunk;
#[cfg(test)]
pub(in super::super) mod fakes;
#[cfg(test)]
mod tests;
