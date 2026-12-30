//! The Flash-Next token driver: one token end to end, behind the shared `TokenStepper` seam.
//!
//! WHAT: [`TokenDriver`] runs the sequence of the host reference (`family/qwen/flash_next/step.rs`) over
//! two collaborators and owns the position, the poison flag and the fed count:
//!
//! 1. [`TokenFeeds::begin`]: the embedding row repeated over the branches (the initial stream),
//!    plus the PLE embedding of the token. Both are host work (`feeds`, `embedding`, `ple_feed`).
//! 2. [`write_start`] to the device: the step parameters (token and position) and the stream.
//! 3. The layers before the PLE layer.
//! 4. The PLE block: the stream returns to the host, and [`TokenFeeds::ple_update`] returns the
//!    update. The sum then goes back to the device. The host reference adds it to the stream
//!    before the PLE layer's attention read.
//! 5. The remaining layers.
//! 6. With logits wanted: the final mixer, `lm_head` and the read-back of the logits row.
//! 7. The health check (status word and the sticky arithmetic flag) and the position advance.
//!
//! The device half is [`TokenDevice`] (the decode step and its MoE block on a card). The host half
//! is [`TokenFeeds`] (the pack's embedding and the PLE feed). The traits let host tests run the
//! sequence, the poison rule, and the executor against fakes. The card implementations are
//! `device.rs` and `pack_feeds.rs`.
//!
//! The fed rule of `TokenStepper`: `fed` advances solely for tokens that the model state consumed.
//! A failure anywhere after the first write to the card poisons the driver. The driver refuses
//! every later feed until `reset`, as the host reference does after a failed step.
//!
//! Sampling uses the shared path. With [`TokenDevice::takes_tokens`] advertised and sampler
//! permission (after the first token latches its top-2 margin), [`TokenStepper::next_token`] takes
//! the 8-byte device greedy argmax path. Otherwise it reads the logits row and `sample_logits`
//! draws from the first `sampler_vocab` values. Thus the padded ids of the head (above the
//! tokenizer's vocabulary) are never drawn.

use std::{
    ops::Range,
    time::{Duration, Instant},
};

use super::feeds::{StartShape, StartSink, write_start};
use super::phases::Phases;
use super::ple_feed::PleKeyValue;
use crate::EngError;
#[cfg(feature = "native-cuda")]
use crate::family::{
    mem::accounting_report::AccountingOwner,
    session::Kept,
    step::{
        pooled_host::PooledDeviceStep,
        snapshot::{SnapshotShape, StateSnapshot, pack_resume_ple_parts, unpack_resume_ple_parts},
        stepper::DeviceStep,
    },
};
use crate::family::{scoring::CompactRow, session::TokenStepper};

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

/// Where the wall time of the last token went. The driver queues the layer calls, but each MoE
/// block waits on the host for its classify log. Thus a phase holds the device work it waited for.
/// The next waiting call (the stream read-back or the logits read-back) pays for work still queued
/// at the end of the phase.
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
    /// The start vectors of `token`. Reads the pack and the n-gram table. Changes no state.
    fn begin(&mut self, token: u32) -> Result<StartVectors>;
    /// The start vectors of a whole chunk, in order. The default reads one token at a time,
    /// which serves a stateless feed. A feed whose `ple_update` consumes per-token rows must
    /// override this method. The reason is that the plain `begin` holds one pending row set at
    /// a time.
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

/// A token feed that can make a fresh feed for another session while sharing its read-only
/// model weights and reader. The fork starts with a clean PLE history and no pending rows.
pub(in crate::family::qwen::flash_next) trait TokenFeedsFork:
    TokenFeeds
{
    fn fork_fresh(&self) -> Self;
}

/// A resume saves this fixed device state: one raw byte image per copied slot, the consumed
/// position, and the PLE feed's host half. Those slots are the GDN recurrent states, their conv
/// rings, the PLE device ring, AND the QSA raw-key ring. The QSA raw-key ring slots hold the open
/// block's accumulated raw keys, which the saving job's own continuation overwrites. The QSA K/V
/// planes and the indexer keys are not here. They stay in place on the card, and a restore rewinds
/// the valid length onto them.
#[derive(Clone)]
pub(in super::super) struct ResumeSnapshot {
    /// `(slot, bytes)` for every copied slot (the GDN recurrent states, their conv rings, the
    /// PLE device ring, the QSA raw-key ring).
    pub(in super::super) parts: Vec<(StateSlot, Vec<u8>)>,
    /// Tokens the model consumed at the saved boundary (the pending token excluded).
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
pub(crate) trait StateIo {
    /// Reads every copied slot, behind the queued work.
    fn read_fixed_state(&self) -> Result<Vec<(StateSlot, Vec<u8>)>>;
    /// The bytes [`Self::read_fixed_state`] will produce, without reading them: the host
    /// charge of one snapshot's fixed part.
    fn fixed_state_bytes(&self) -> u64;
    /// Installs every copied slot, ordered before the next kernel call.
    fn write_fixed_state(&mut self, parts: &[(StateSlot, Vec<u8>)]) -> Result<()>;
    /// Canonical `step-state-v2` shape for a device that backs full-arena persistence.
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
    /// Saves a Honeycomb mixed-visit anchor directly from device state.
    #[cfg(feature = "native-cuda")]
    fn save_mixed_park_anchor(
        &self,
        _park: &mut crate::family::session_park::SessionParkStore,
        _key: &[u32],
        _kind: crate::family::session_park::AnchorKind,
        _tail: &[u8],
        _cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Restores a Honeycomb mixed-visit anchor directly into device state.
    #[cfg(feature = "native-cuda")]
    fn restore_mixed_park_anchor(
        &mut self,
        _park: &mut crate::family::session_park::SessionParkStore,
        _prompt: &[u32],
        _limit: usize,
    ) -> Result<Option<(usize, Vec<u8>)>> {
        Ok(None)
    }
}

pub(super) fn driver_resume_host_bytes<D: StateIo, F: TokenFeeds>(device: &D, feeds: &F) -> u64 {
    let (h, r) = feeds.ple_state().unwrap_or((&[], &[]));
    device.fixed_state_bytes() + (h.len() + r.len()) as u64 * 4
}

pub(super) fn driver_save_resume<D: StateIo, F: TokenFeeds>(
    device: &D,
    feeds: &F,
    pos: usize,
) -> Result<ResumeSnapshot> {
    let parts = device.read_fixed_state()?;
    let (h, r) = feeds.ple_state().unwrap_or((&[], &[]));
    Ok(ResumeSnapshot {
        parts,
        pos,
        ple_history: h.to_vec(),
        ple_ring: r.to_vec(),
    })
}

pub(super) fn driver_restore_resume<D: StateIo, F: TokenFeeds>(
    device: &mut D,
    feeds: &mut F,
    snap: &ResumeSnapshot,
) -> Result<()> {
    device.write_fixed_state(&snap.parts)?;
    if !snap.ple_ring.is_empty() {
        feeds.ple_resume(&snap.ple_history, &snap.ple_ring)?;
    }
    Ok(())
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

use crate::family::mem::accounting_report::AccountingOwner as Owner;
use crate::family::mem::accounting_report::forward_accounting_owner as forward_owner;

/// The resume seam of the drivers: what the executor's prefix store saves and restores. The
/// position count comes from [`TokenStepper::fed`].
pub(in super::super) trait ResumesState: StepperPositions + Owner {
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
    /// The arena generation the driver is in: one advance per fresh sequence. The executor stamps
    /// it into the prefix store's path, so a restore at any other generation never matches the
    /// entry. The rows that entry left in place may have been overwritten meanwhile.
    fn resume_generation(&self) -> u64;
    /// Preferred prefill chunk width reported through [`TokenStepper::stepper_prefill_piece`].
    fn prefill_piece(&self) -> Option<usize> {
        None
    }
    /// The expert bank's lifetime counters for the request log's `prefill_bank_*` keys
    /// (log-only). The default is `None`: a driver without an expert bank reports nothing.
    fn bank_snapshot(&self) -> Option<crate::sched::job::PrefillBankReport> {
        None
    }
    /// The host bytes [`Self::save_resume`] would produce now, without reading any device
    /// state: the budget charge of one more entry.
    fn resume_host_bytes(&self) -> u64;
}

/// What the head of one token should produce. `None` is a plain feed, `Logits` is the host
/// readback path, `Compact` is the shared device reduction, and `Greedy` reads only the 8-byte
/// device `ResultPair` (token id + post-OR status word).
enum HeadRequest<'a> {
    None,
    Logits,
    Compact {
        selected: u32,
        sampler_vocab: usize,
    },
    Greedy(usize),
    /// Leaves the logits row resident in `Slot::Logits` without downloading or checking health
    /// until the caller runs shortlist sampling or `after_decode_sync`.
    Resident,
    Shortlist {
        sampler: &'a mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
    },
    ShortlistMasked {
        sampler: &'a mut crate::family::sampler::Sampler,
        bitmask: &'a crate::tokenizer::lazy_grammar::LogitBitmask,
        sampler_vocab: usize,
    },
}

impl HeadRequest<'_> {
    fn runs_head(&self) -> bool {
        !matches!(self, Self::None)
    }
}

/// What the head produced. The caller's mode decides which variant is expected.
enum HeadResult {
    None,
    Logits(Vec<f32>),
    Compact(CompactRow),
    Token(u32),
}

/// The device side of a token. It is the sink of the token start.
pub(in super::super) trait TokenDevice: StartSink + Owner {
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
    /// The width of the resident logits row for a device that can score it without a readback. The
    /// default is `None`: a device without a resident row reports no compact capability.
    fn compact_vocab(&self) -> Option<usize> {
        None
    }
    /// Whether [`Self::compact_row`] can report the shared reduction. A device reports it only with
    /// both its logits slot and the shared row-score kernel available.
    fn supports_compact_scoring(&self) -> bool {
        self.compact_vocab().is_some()
    }
    /// Scores the resident row after [`Self::head`] for `selected` over the first `sampler_vocab`
    /// ids. The default is `None`. A caller chooses this path only
    /// after [`Self::supports_compact_scoring`] says yes.
    fn compact_row(&mut self, _selected: u32, _sampler_vocab: usize) -> Result<Option<CompactRow>> {
        Ok(None)
    }
    /// Whether [`Self::greedy_token`] can select a greedy token on the device without reading the
    /// full logits row back to the host.
    fn takes_tokens(&self) -> bool {
        false
    }
    /// Runs device greedy selection after [`Self::head`] over the first `sampler_vocab` logits
    /// and checks the device status word carried in the 8-byte result pair.
    fn greedy_token(&mut self, _sampler_vocab: usize) -> Result<Option<u32>> {
        Ok(None)
    }
    /// Whether [`Self::shortlist_token`] and [`Self::shortlist_token_masked`] can draw directly
    /// on the device without reading the full logits row back to the host.
    fn takes_shortlist(&self) -> bool {
        false
    }
    /// Draws from the device logits row via shared `sample_shortlist_range` (176–240 B readback).
    fn shortlist_token(
        &self,
        _sampler: &mut crate::family::sampler::Sampler,
        _sampler_vocab: usize,
    ) -> Result<Option<u32>> {
        Ok(None)
    }
    /// Draws from the device logits row under `bitmask` via shared `sample_shortlist_masked_range`.
    fn shortlist_token_masked(
        &self,
        _sampler: &mut crate::family::sampler::Sampler,
        _bitmask: &crate::tokenizer::lazy_grammar::LogitBitmask,
        _sampler_vocab: usize,
    ) -> Result<Option<u32>> {
        Ok(None)
    }
    /// Drains and checks token health after a [`HeadRequest::Resident`] step without `&mut self`.
    fn finish_resident_head(&self) -> Result<()> {
        Ok(())
    }
    /// Reads the status word and the arithmetic flag. Refuses a token that set either.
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
    /// Opens device phase `phase` of the token's phase clock (the profile switch) for a device
    /// that carries the clock. Any other device does nothing.
    fn mark(&mut self, _phase: usize) -> Result<()> {
        Ok(())
    }
    /// Adds the host time the driver spent in host phase `phase`, for a device that carries the
    /// clock.
    fn host_phase(&mut self, _phase: Phases, _spent: Duration) {}
    /// Names the step for a device that carries the phase clock: `sampled` for a step ending in the
    /// head and the logits row. Any other device does nothing.
    fn step_kind(&mut self, _sampled: bool) {}
}

/// A token device whose persistent state arena can be exchanged with another sequence's part
/// without moving the loaded weights, context or stream. The pool host swaps one part in for
/// each session row.
#[cfg(feature = "native-cuda")]
pub(crate) trait FlashStateDevice: TokenDevice {
    type StatePart;

    /// Whether this device can host more than one sequence.
    fn check_sessions(&self) -> Result<()> {
        Ok(())
    }
    /// Allocates a fresh zeroed state part on this device.
    fn new_state_part(&mut self) -> Result<Self::StatePart>;
    /// Exchanges the running part with `part`.
    fn swap_state_part(&mut self, part: &mut Self::StatePart);
    /// Allocated bytes of one persistent state part.
    fn state_bytes(&self) -> u64;
    /// Free device memory, for devices that support the query.
    fn free_device_bytes(&self) -> Option<u64> {
        None
    }
    /// Rows in the embedding table (the token id bound before sampling).
    fn embedding_rows(&self) -> usize;
    /// Whether the active state part is poisoned by a failed step.
    fn state_is_poisoned(&self) -> bool;
    /// Drains queued work before an inactive part's buffers are released.
    fn sync_stream(&self) -> Result<()>;
    /// Whether this device executes an exact shared decode window over several state parts.
    fn batched(&self) -> bool {
        false
    }
    /// The allocated direct GGUF decode width. The pooled host chunks larger windows exactly.
    fn direct_window_rows(&self) -> usize {
        2
    }
    /// Steps `m` inactive state parts together, one token and position per row, and draws each
    /// row's next token from its sampler.
    #[allow(clippy::too_many_arguments)]
    fn step_parts<F: TokenFeeds>(
        &mut self,
        _parts: &mut [&mut Self::StatePart],
        _feeds: &mut [&mut F],
        _tokens: &[u32],
        _positions: &[usize],
        _samplers: &[&crate::family::sampler::Sampler],
        _sampler_vocab: usize,
    ) -> Result<Vec<u32>> {
        Err(EngError::Backend {
            operation: "flash_next_cuda",
            message: "this Flash-Next device has no batched step".to_string(),
        })
    }
}

/// One sequence's mutable Flash-Next state hosted by a pooled executor. It holds the persistent
/// state arena, the host PLE feed, allocated cells, the shared stepper cursor, and snapshot
/// slot tags.
#[cfg(feature = "native-cuda")]
pub(crate) struct FlashPart<P, F> {
    pub(super) state: P,
    pub(super) feeds: F,
    pub(super) cells: usize,
    pub(super) fed: usize,
    pub(super) failed: bool,
    pub(super) slot_tags: Vec<StateSlot>,
}

/// The token driver: a [`TokenStepper`] over a device and its feeds.
pub(in crate::family::qwen::flash_next) struct TokenDriver<D: TokenDevice, F: TokenFeeds> {
    device: D,
    feeds: F,
    shape: DriverShape,
    /// Tokens the state has consumed: the next position.
    pos: usize,
    poisoned: bool,
    /// Advances once per fresh sequence at the ATTEMPT of its first row. Thus a failed or partial
    /// first write also advances it, and the row never needs to commit. The in-place rows a resume
    /// leaves on the card belong to the generation that wrote them. Thus a snapshot saved at
    /// another generation is structurally unusable and never matches.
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

    /// The device, shared with the routing-diagnostics reads. Tests also poke it directly.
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

    /// Runs one token and selects the greedy next token on the device (8-byte result pair readback).
    pub(super) fn greedy_token(&mut self, token: u32, sampler_vocab: usize) -> Result<u32> {
        if sampler_vocab == 0 || sampler_vocab > self.shape.start.sampler_vocab {
            return Err(EngError::BadRequest(format!(
                "greedy: sampler_vocab {sampler_vocab} is outside 1..={}",
                self.shape.start.sampler_vocab
            )));
        }
        match self.run_token(token, HeadRequest::Greedy(sampler_vocab))? {
            HeadResult::Token(id) => Ok(id),
            _ => Err(EngError::BadRequest(
                "greedy: the Flash-Next device returned no token".to_string(),
            )),
        }
    }

    /// One token. `head` selects a plain feed, a full logits readback, compact score, or greedy.
    fn run_token(&mut self, token: u32, head: HeadRequest<'_>) -> Result<HeadResult> {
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
    fn queue(
        &mut self,
        token: u32,
        start: &StartVectors,
        head: HeadRequest<'_>,
    ) -> Result<HeadResult> {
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
        let skip_health = matches!(head, HeadRequest::Greedy(_) | HeadRequest::Resident);
        let output = match head {
            HeadRequest::None => HeadResult::None,
            HeadRequest::Resident => {
                self.device.mark(Phases::Head.index())?;
                self.device.head()?;
                self.device.mark(Phases::Logits.index())?;
                self.times.head = lap();
                HeadResult::None
            }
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
            HeadRequest::Greedy(sampler_vocab) => {
                self.device.mark(Phases::Head.index())?;
                self.device.head()?;
                self.device.mark(Phases::Logits.index())?;
                let id = self.device.greedy_token(sampler_vocab)?.ok_or_else(|| {
                    EngError::BadRequest(
                        "greedy: the Flash-Next device returned no token".to_string(),
                    )
                })?;
                self.times.head = lap();
                HeadResult::Token(id)
            }
            HeadRequest::Shortlist {
                sampler,
                sampler_vocab,
            } => {
                self.device.mark(Phases::Head.index())?;
                self.device.head()?;
                self.device.mark(Phases::Logits.index())?;
                let id = self
                    .device
                    .shortlist_token(sampler, sampler_vocab)?
                    .ok_or_else(|| {
                        EngError::BadRequest(
                            "sample: the Flash-Next device returned no shortlist token".to_string(),
                        )
                    })?;
                self.times.head = lap();
                HeadResult::Token(id)
            }
            HeadRequest::ShortlistMasked {
                sampler,
                bitmask,
                sampler_vocab,
            } => {
                self.device.mark(Phases::Head.index())?;
                self.device.head()?;
                self.device.mark(Phases::Logits.index())?;
                let id = self
                    .device
                    .shortlist_token_masked(sampler, bitmask, sampler_vocab)?
                    .ok_or_else(|| {
                        EngError::BadRequest(
                            "sample: the Flash-Next device returned no masked shortlist token"
                                .to_string(),
                        )
                    })?;
                self.times.head = lap();
                HeadResult::Token(id)
            }
        };
        // `argmax` validates `params.status` via its 8-byte `ResultPair`; `Resident` defers
        // health drain to `after_decode_sync` / `sample_from_logits[_masked]`.
        if !skip_health {
            self.device.mark(Phases::Health.index())?;
            self.device.check_health()?;
            self.times.health = lap();
        }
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
        crate::family::scoring::check_compact_row_token(vocab, sampler_vocab, selected)?;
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

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
    ) -> Result<u32> {
        if self.device.takes_tokens()
            && sampler_vocab > 0
            && sampler_vocab <= self.shape.start.sampler_vocab
            && sampler.can_take_device_greedy(true, false)
        {
            let picked = self.greedy_token(token, sampler_vocab)?;
            sampler.accept_device_greedy(picked)?;
            return Ok(picked);
        }
        if self.device.takes_shortlist()
            && sampler_vocab > 0
            && sampler_vocab <= self.shape.start.sampler_vocab
        {
            // `kernels::cuda` exists only in native-cuda builds on Linux.
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            if !sampler.is_grammar_mask_active()
                && sampler
                    .can_take_device_shortlist(crate::kernels::cuda::resident::shortlist::K as u32)
            {
                let constrained = sampler.is_constrained();
                let picked = match self.run_token(
                    token,
                    HeadRequest::Shortlist {
                        sampler,
                        sampler_vocab,
                    },
                )? {
                    HeadResult::Token(id) => id,
                    _ => {
                        return Err(EngError::BadRequest(
                            "sample: the Flash-Next device returned no shortlist token".to_string(),
                        ));
                    }
                };
                if constrained {
                    sampler.observe_external_token(picked)?;
                }
                return Ok(picked);
            }
            if sampler.can_shortlist_sample_masked(true)
                && let Some(mask) = sampler.next_grammar_bitmask()?
                && mask.vocab >= sampler_vocab
                && mask.has_any_allowed_in(sampler_vocab)
            {
                let picked = match self.run_token(
                    token,
                    HeadRequest::ShortlistMasked {
                        sampler,
                        bitmask: &mask,
                        sampler_vocab,
                    },
                )? {
                    HeadResult::Token(id) => id,
                    _ => {
                        return Err(EngError::BadRequest(
                            "sample: the Flash-Next device returned no masked shortlist token"
                                .to_string(),
                        ));
                    }
                };
                sampler.observe_external_token(picked)?;
                return Ok(picked);
            }
        }
        let logits = self.logits(token)?;
        crate::family::session::sample_logits(Self::OPERATION, &logits, sampler, sampler_vocab)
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
    fn resume_generation(&self) -> u64 {
        self.generation
    }

    fn bank_snapshot(&self) -> Option<crate::sched::job::PrefillBankReport> {
        TokenDriver::bank_snapshot(self)
    }

    fn save_resume(&self) -> Result<ResumeSnapshot> {
        driver_save_resume(&self.device, &self.feeds, self.pos)
    }

    fn restore_resume(&mut self, snapshot: &ResumeSnapshot) -> Result<()> {
        driver_restore_resume(&mut self.device, &mut self.feeds, snapshot)?;
        self.pos = snapshot.pos;
        self.poisoned = false;
        Ok(())
    }

    fn resume_host_bytes(&self) -> u64 {
        driver_resume_host_bytes(&self.device, &self.feeds)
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
forward_owner!([D: TokenDevice + StateIo, F: TokenFeeds] TokenDriver<D, F>, device);

/// Shared-device adapter for a Flash-Next token driver hosted by the shared
/// [`PooledStepHost`](crate::family::step::pooled_host::PooledStepHost).
///
/// The step keeps the loaded weights, scratch, and one stream. Sequence parts swap only the
/// persistent state arena, per-session PLE feed, slot tags, and the stepper cursor. With a
/// multi-row step plan, `PooledSessions` steps an exact window of up to eight rows through
/// `step_parts_drawn`. The plan's slots are row-indexed. Stateless projections, hyper reads, the
/// router, and the head run over the rows. Stateful mixer work stays per row with that row's state
/// part swapped in. A one-row step keeps the original single-row path.
#[cfg(feature = "native-cuda")]
pub(crate) struct FlashDeviceStep<D, F>
where
    D: FlashStateDevice + StateIo,
    F: TokenFeedsFork,
{
    driver: TokenDriver<D, F>,
    shape: SnapshotShape,
    load_identity: Option<(
        String,
        crate::family::step::layout::QsaIndexFormat,
        [u8; 32],
    )>,
    slot_tags: std::cell::RefCell<Vec<StateSlot>>,
    /// True after `decode_to_logits` queues `HeadRequest::Resident` until drained.
    pending_health: std::cell::Cell<bool>,
}

#[cfg(feature = "native-cuda")]
impl<D, F> FlashDeviceStep<D, F>
where
    D: FlashStateDevice + StateIo,
    F: TokenFeedsFork,
{
    pub(in crate::family::qwen::flash_next) fn new(driver: TokenDriver<D, F>) -> Result<Self> {
        let shape = match driver_snapshot_shape(&driver.device, &driver.feeds) {
            Some(Ok(shape)) => shape,
            Some(Err(err)) => return Err(err),
            None => {
                return Err(EngError::BadRequest(
                    "Flash-Next pooled step has no full-state snapshot shape".into(),
                ));
            }
        };
        Ok(Self {
            driver,
            shape,
            load_identity: None,
            slot_tags: std::cell::RefCell::new(Vec::new()),
            pending_health: std::cell::Cell::new(false),
        })
    }

    /// Retains the load-time weights digest and QSA index format for optional numerical reporting.
    /// An empty weights digest clears the identity.
    pub(in crate::family::qwen::flash_next) fn with_load_identity(
        mut self,
        weights_hex: String,
        index_format: crate::family::step::layout::QsaIndexFormat,
        rope_digest: [u8; 32],
    ) -> Self {
        self.load_identity =
            (!weights_hex.is_empty()).then_some((weights_hex, index_format, rope_digest));
        self
    }

    /// Advances the driver to the stepper's position and mirrors the active part's poison.
    fn at_position(&mut self, pos: usize) {
        self.driver.pos = pos;
        self.driver.poisoned = self.driver.device.state_is_poisoned();
    }

    fn drain_health(&self) -> Result<()> {
        if self.pending_health.replace(false) {
            self.driver.device.finish_resident_head()
        } else {
            Ok(())
        }
    }

    fn draw_resident(
        &self,
        sampler_vocab: usize,
        missing_msg: &str,
        draw: impl FnOnce(&D) -> Result<Option<u32>>,
    ) -> Result<u32> {
        let max_vocab = self.driver.shape.start.sampler_vocab;
        if sampler_vocab == 0 || sampler_vocab > max_vocab {
            let _ = self.drain_health();
            return Err(EngError::BadRequest(format!(
                "shortlist: sampler_vocab {sampler_vocab} is outside 1..={max_vocab}"
            )));
        }
        let res = draw(&self.driver.device);
        let post = self.drain_health();
        let id = res?.ok_or_else(|| EngError::BadRequest(missing_msg.to_string()))?;
        post?;
        Ok(id)
    }
}

/// Reports whether a [`TokenStepper`] overrides [`TokenStepper::feed_rows`] with a bulk path.
///
/// [`RowFeedStep::forward_rows`] sends one `tracing::debug!` event (`reason = "serial"`, `rows`)
/// for a multi-token serial fallback. It skips the event for zero or one token and omits token ids.
#[cfg(any(test, feature = "native-cuda"))]
trait RowFeedStep: TokenStepper {
    const BULK_FEED_ROWS: bool = false;

    fn forward_rows(&mut self, tokens: &[u32]) -> Result<()> {
        let (operation, rows) = (Self::OPERATION, tokens.len());
        if rows > 1 && !Self::BULK_FEED_ROWS {
            tracing::debug!(operation, reason = "serial", rows);
        }
        TokenStepper::feed_rows(self, tokens)
    }
}

#[cfg(any(test, feature = "native-cuda"))]
impl<D: TokenDevice, F: TokenFeeds> RowFeedStep for TokenDriver<D, F> {}

#[cfg(feature = "native-cuda")]
impl<D, F> DeviceStep for FlashDeviceStep<D, F>
where
    D: FlashStateDevice + StateIo,
    F: TokenFeedsFork,
{
    fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
        AccountingOwner::accounting_slot(&self.driver)
    }

    fn publish_accounting(&self) -> bool {
        AccountingOwner::publish_accounting(&self.driver)
    }

    const OPERATION: &'static str = "flash_next_cuda";

    fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<()> {
        self.at_position(pos);
        self.driver.forward_rows(tokens)
    }

    fn logits(&mut self, token: u32, pos: usize) -> Result<Vec<f32>> {
        self.at_position(pos);
        TokenStepper::logits(&mut self.driver, token)
    }

    fn supports_compact_scoring(&self) -> bool {
        TokenStepper::supports_compact_scoring(&self.driver)
    }

    fn compact_vocab(&self) -> Option<usize> {
        self.driver.device.compact_vocab()
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        pos: usize,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>> {
        self.at_position(pos);
        TokenStepper::compact_row(&mut self.driver, token, selected, sampler_vocab)
    }

    fn takes_tokens(&self) -> bool {
        self.driver.device.takes_tokens()
    }

    fn decode_token(&mut self, token: u32, pos: usize, sampler_vocab: usize) -> Result<u32> {
        self.at_position(pos);
        self.driver.greedy_token(token, sampler_vocab)
    }

    fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<()> {
        self.at_position(pos);
        let res = self.driver.run_token(token, HeadRequest::Resident);
        self.pending_health.set(res.is_ok());
        res.map(|_| ())
    }

    fn after_decode_sync(&self) -> Result<()> {
        self.drain_health()
    }

    fn takes_shortlist(&self) -> bool {
        self.driver.device.takes_shortlist()
    }

    fn sample_from_logits(
        &self,
        sampler: &mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
    ) -> Result<u32> {
        self.draw_resident(
            sampler_vocab,
            "sample: the Flash-Next device returned no shortlist token",
            |dev| dev.shortlist_token(sampler, sampler_vocab),
        )
    }

    fn takes_masked_shortlist(&self) -> bool {
        self.driver.device.takes_shortlist()
    }

    fn sample_from_logits_masked(
        &self,
        sampler: &mut crate::family::sampler::Sampler,
        bitmask: &crate::tokenizer::lazy_grammar::LogitBitmask,
        sampler_vocab: usize,
    ) -> Result<u32> {
        self.draw_resident(
            sampler_vocab,
            "sample: the Flash-Next device returned no masked shortlist token",
            |dev| dev.shortlist_token_masked(sampler, bitmask, sampler_vocab),
        )
    }

    fn reset(&mut self) -> Result<()> {
        self.pending_health.set(false);
        TokenStepper::reset(&mut self.driver)
    }

    fn reset_running(&mut self) -> Result<()> {
        self.pending_health.set(false);
        TokenStepper::reset(&mut self.driver)
    }

    fn kept_bytes(&self) -> u64 {
        driver_resume_host_bytes(&self.driver.device, &self.driver.feeds)
    }

    fn keep(&self, rows: usize) -> Result<Kept> {
        let snap = driver_save_resume(&self.driver.device, &self.driver.feeds, rows)?;
        let has_ple = !snap.ple_history.is_empty() || !snap.ple_ring.is_empty();
        let mut tags = Vec::with_capacity(snap.parts.len());
        let mut parts = Vec::with_capacity(snap.parts.len() + usize::from(has_ple) * 2);
        for (slot, bytes) in snap.parts {
            tags.push(slot);
            parts.push(bytes);
        }
        if has_ple {
            let (history_bytes, ring_bytes) =
                pack_resume_ple_parts(&snap.ple_history, &snap.ple_ring);
            parts.push(history_bytes);
            parts.push(ring_bytes);
        }
        *self.slot_tags.borrow_mut() = tags;
        Ok(Kept {
            rows: snap.pos,
            parts,
        })
    }

    fn put_back(&mut self, kept: &Kept) -> Result<()> {
        let tags = self.slot_tags.borrow();
        let slot_count = tags.len();
        if kept.parts.len() != slot_count && kept.parts.len() != slot_count + 2 {
            return Err(EngError::Checkpoint(format!(
                "Flash-Next resume snapshot holds {} parts, expected {} or {}",
                kept.parts.len(),
                slot_count,
                slot_count + 2
            )));
        }
        let parts: Vec<(StateSlot, Vec<u8>)> = tags
            .iter()
            .copied()
            .zip(kept.parts[..slot_count].iter().cloned())
            .collect();
        let (ple_history, ple_ring) = if kept.parts.len() == slot_count + 2 {
            unpack_resume_ple_parts(&kept.parts[slot_count], &kept.parts[slot_count + 1])?
        } else {
            (Vec::new(), Vec::new())
        };
        drop(tags);
        ResumesState::restore_resume(
            &mut self.driver,
            &ResumeSnapshot {
                parts,
                pos: kept.rows,
                ple_history,
                ple_ring,
            },
        )
    }

    fn supports_full_snapshot(&self) -> bool {
        true
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        let (weights, index_format, rope_digest) = self.load_identity.as_ref()?;
        Some(self.shape.numerical_terms(
            weights.clone(),
            "flash-next-cuda-qsa".to_string(),
            crate::family::step::snapshot::StepEncoding::Cuda {
                rope_digest: *rope_digest,
            },
            vec![
                format!("qsa_index={index_format:?}"),
                crate::kernels::cuda::numeric_switches(),
            ],
        ))
    }

    fn export_snapshot(&self, rows: usize) -> Result<Option<StateSnapshot>> {
        export_driver_snapshot(&self.driver.device, &self.driver.feeds, rows)
    }

    fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<()> {
        let fed = import_driver_snapshot(&mut self.driver.device, &mut self.driver.feeds, snap)?;
        self.driver.generation += 1;
        self.driver.pos = fed;
        self.driver.poisoned = false;
        self.slot_tags.get_mut().clear();
        Ok(())
    }
}

#[cfg(feature = "native-cuda")]
impl<D, F> PooledDeviceStep for FlashDeviceStep<D, F>
where
    D: FlashStateDevice + StateIo + 'static,
    F: TokenFeedsFork + 'static,
{
    type Part = FlashPart<D::StatePart, F>;
    type PrefixPath = String;
    const LABEL: &'static str = "flash-next gguf cuda";

    fn prefix_path(&self) -> String {
        "flash-next-cuda-qsa".to_string()
    }

    fn check_sessions(&self) -> Result<()> {
        self.driver.device.check_sessions()
    }

    fn context_cells(&self) -> usize {
        self.driver.positions()
    }

    fn ceiling_cells(&self) -> usize {
        self.driver.positions()
    }

    fn vocab_rows(&self) -> usize {
        self.driver.device.embedding_rows()
    }

    fn new_part(&mut self, cells: usize) -> Result<Self::Part> {
        if cells > self.driver.positions() {
            return Err(EngError::BadRequest(format!(
                "Flash-Next pooled part asks for {cells} cells above the {} cached positions",
                self.driver.positions()
            )));
        }
        let state = self.driver.device.new_state_part()?;
        let feeds = self.driver.feeds.fork_fresh();
        Ok(FlashPart {
            state,
            feeds,
            cells,
            fed: 0,
            failed: false,
            slot_tags: Vec::new(),
        })
    }

    fn swap_part(&mut self, part: &mut Self::Part) {
        self.pending_health.set(false);
        self.driver.device.swap_state_part(&mut part.state);
        std::mem::swap(&mut self.driver.feeds, &mut part.feeds);
        std::mem::swap(self.slot_tags.get_mut(), &mut part.slot_tags);
    }

    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<()> {
        if cells > self.driver.positions() {
            return Err(EngError::BadRequest(format!(
                "Flash-Next pooled part grows to {cells} cells above the {} cached positions",
                self.driver.positions()
            )));
        }
        part.cells = cells;
        Ok(())
    }

    fn part_cells(part: &Self::Part) -> usize {
        part.cells
    }

    fn part_fed(part: &Self::Part) -> usize {
        part.fed
    }

    fn part_cursor_mut(part: &mut Self::Part) -> (&mut usize, &mut bool) {
        (&mut part.fed, &mut part.failed)
    }

    fn part_bytes_at(&self, _cells: usize) -> u64 {
        self.driver.device.state_bytes()
    }

    fn free_device_bytes(&self) -> Option<u64> {
        self.driver.device.free_device_bytes()
    }

    fn sync_for_reclaim(&mut self) -> Result<()> {
        self.driver.device.sync_stream()
    }

    fn snapshot_shape(&self) -> SnapshotShape {
        self.shape.clone()
    }

    fn snapshot_bytes(&self, fed: usize) -> Result<usize> {
        self.shape.bytes(fed)
    }

    fn save_mixed_semantic_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool> {
        // PooledStepHost::save_semantic_anchor validates stepper.fed() + 1 == key.len();
        // self.driver.pos is not updated by swap_part.
        let tail = match self.driver.feeds.ple_state() {
            Some((history, ring)) => {
                crate::family::step::snapshot::pack_host_ple_tail(history, ring)?
            }
            None => Vec::new(),
        };
        self.driver
            .device
            .save_mixed_park_anchor(park, key, kind, &tail, cancel)
    }

    fn restore_mixed_semantic_anchor(
        &mut self,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize> {
        let Some((restored_len, tail)) = self
            .driver
            .device
            .restore_mixed_park_anchor(park, prompt, limit)?
        else {
            return Ok(0);
        };
        let fed = restored_len
            .checked_sub(1)
            .ok_or_else(|| EngError::Checkpoint("restored park anchor length is 0".into()))?;
        if let Some((_, ring)) = self.driver.feeds.ple_state() {
            let len = ring.len();
            let (history, ring) = crate::family::step::snapshot::unpack_host_ple_tail(&tail, len)?;
            self.driver.feeds.ple_resume(&history, &ring)?;
        } else if !tail.is_empty() {
            return Err(EngError::Checkpoint(format!(
                "unexpected {} host PLE tail bytes for feed without PLE state",
                tail.len()
            )));
        }
        self.pending_health.set(false);
        self.slot_tags.get_mut().clear();
        self.driver.pos = fed;
        self.driver.generation += 1;
        self.driver.poisoned = false;
        Ok(restored_len)
    }

    fn batched(&self) -> bool {
        self.driver.device.batched()
    }

    fn direct_window_rows(&self) -> usize {
        self.driver.device.direct_window_rows()
    }

    fn step_parts_drawn(
        &mut self,
        parts: &mut [&mut Self::Part],
        tokens: &[u32],
        samplers: &[&crate::family::sampler::Sampler],
        sampler_vocab: usize,
    ) -> Result<Vec<u32>> {
        let m = parts.len();
        if m < 2 || m != tokens.len() || m != samplers.len() {
            return Err(EngError::BadRequest(
                "a Flash-Next batched window needs 2 or more matching parts, tokens and samplers"
                    .into(),
            ));
        }
        let positions: Vec<usize> = parts.iter().map(|part| part.fed).collect();
        let mut states = Vec::with_capacity(m);
        let mut feeds = Vec::with_capacity(m);
        for part in parts.iter_mut() {
            let (state, feed) = (&mut part.state, &mut part.feeds);
            states.push(state);
            feeds.push(feed);
        }
        let drawn = self.driver.device.step_parts(
            &mut states,
            &mut feeds,
            tokens,
            &positions,
            samplers,
            sampler_vocab,
        )?;
        for part in parts.iter_mut() {
            part.fed += 1;
        }
        Ok(drawn)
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

#[cfg(test)]
mod feed_rows_tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use tracing::field::{Field, Visit};
    use tracing_subscriber::layer::{Context, Layer, SubscriberExt};

    use super::{RowFeedStep, TokenStepper};
    use crate::EngError;

    type Captured = Arc<Mutex<Vec<BTreeMap<String, String>>>>;

    #[derive(Clone, Default)]
    struct CaptureLayer {
        events: Captured,
    }

    struct MapVisitor(BTreeMap<String, String>);

    impl Visit for MapVisitor {
        fn record_u64(&mut self, field: &Field, value: u64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_i64(&mut self, field: &Field, value: i64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            let text = format!("{value:?}").trim_matches('"').to_string();
            self.0.insert(field.name().to_string(), text);
        }
    }

    impl<S: tracing::Subscriber> Layer<S> for CaptureLayer {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
            let mut visitor = MapVisitor(BTreeMap::new());
            event.record(&mut visitor);
            if visitor.0.contains_key("reason") {
                self.events.lock().unwrap().push(visitor.0);
            }
        }
    }

    fn capture_events<T>(body: impl FnOnce() -> T) -> (T, Vec<BTreeMap<String, String>>) {
        let layer = CaptureLayer::default();
        let captured = Arc::clone(&layer.events);
        let subscriber = tracing_subscriber::registry().with(layer);
        // Keep a second live `Dispatch` so parallel tests cannot cache `Interest::never()`.
        let _keep_multi_dispatch = tracing::Dispatch::new(tracing_subscriber::registry());
        let dispatch = tracing::Dispatch::new(subscriber);
        let out = tracing::dispatcher::with_default(&dispatch, || {
            tracing::callsite::rebuild_interest_cache();
            body()
        });
        let events = captured.lock().unwrap().clone();
        (out, events)
    }

    #[derive(Default)]
    struct BulkStepper {
        bulk_calls: Vec<Vec<u32>>,
        serial_calls: Vec<u32>,
    }

    impl TokenStepper for BulkStepper {
        const OPERATION: &'static str = "fake_bulk";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.serial_calls.push(token);
            Ok(())
        }

        fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
            self.bulk_calls.push(tokens.to_vec());
            Ok(())
        }

        fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
            Ok(Vec::new())
        }

        fn fed(&self) -> usize {
            self.bulk_calls.iter().map(Vec::len).sum()
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.bulk_calls.clear();
            self.serial_calls.clear();
            Ok(())
        }
    }

    impl RowFeedStep for BulkStepper {
        const BULK_FEED_ROWS: bool = true;
    }

    #[derive(Default)]
    struct SerialStepper {
        serial_calls: Vec<u32>,
        fail_on: Option<u32>,
    }

    impl TokenStepper for SerialStepper {
        const OPERATION: &'static str = "fake_serial";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.serial_calls.push(token);
            if self.fail_on == Some(token) {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "injected failure".to_owned(),
                });
            }
            Ok(())
        }

        fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
            Ok(Vec::new())
        }

        fn fed(&self) -> usize {
            self.serial_calls.len()
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.serial_calls.clear();
            self.fail_on = None;
            Ok(())
        }
    }

    impl RowFeedStep for SerialStepper {}

    #[test]
    fn forward_rows_reaches_bulk_override_once_and_stays_quiet() {
        let mut stepper = BulkStepper::default();
        let (res, events) = capture_events(|| stepper.forward_rows(&[4, 5, 4]));
        res.unwrap();
        assert_eq!(stepper.bulk_calls, vec![vec![4, 5, 4]]);
        assert!(stepper.serial_calls.is_empty());
        assert_eq!(stepper.fed(), 3);
        assert!(events.is_empty(), "{events:?}");
    }

    #[test]
    fn forward_rows_logs_multi_row_serial_fallback_once_and_keeps_tail_quiet() {
        let mut stepper = SerialStepper::default();
        let (res, events) = capture_events(|| stepper.forward_rows(&[4, 5, 4]));
        res.unwrap();
        assert_eq!(stepper.serial_calls, vec![4, 5, 4]);
        assert_eq!(events.len(), 1, "{events:?}");
        let keys: Vec<&str> = events[0].keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["operation", "reason", "rows"]);
        assert_eq!(events[0]["operation"], "fake_serial");
        assert_eq!(events[0]["reason"], "serial");
        assert_eq!(events[0]["rows"], "3");

        let (tail_res, tail_events) = capture_events(|| stepper.forward_rows(&[2]));
        tail_res.unwrap();
        let (empty_res, empty_events) = capture_events(|| stepper.forward_rows(&[]));
        empty_res.unwrap();
        assert_eq!(stepper.serial_calls, vec![4, 5, 4, 2]);
        assert!(tail_events.is_empty(), "{tail_events:?}");
        assert!(empty_events.is_empty(), "{empty_events:?}");
    }

    #[test]
    fn forward_rows_serial_stops_at_first_error() {
        let mut stepper = SerialStepper {
            serial_calls: Vec::new(),
            fail_on: Some(2),
        };
        let (res, events) = capture_events(|| stepper.forward_rows(&[1, 2, 3]));
        assert!(matches!(res, Err(EngError::Backend { .. })));
        assert_eq!(stepper.serial_calls, vec![1, 2]);
        assert_eq!(events.len(), 1, "{events:?}");
        assert_eq!(events[0]["rows"], "3");
    }

    #[cfg(feature = "native-cuda")]
    mod adapter {
        use std::cell::Cell;

        use super::capture_events;
        use crate::EngError;
        use crate::family::kv_disk::RecurrenceDescriptor;
        use crate::family::mem::accounting_report::AccountingOwner;
        use crate::family::qwen::flash_next::cuda::driver::fakes::{
            FakeDevice, FakeFeeds, LOGITS, SAMPLER_VOCAB, STREAM, shape,
        };
        use crate::family::qwen::flash_next::cuda::driver::{
            FlashDeviceStep, FlashStateDevice, StartSink, StartVectors, StateIo, StateSlot,
            TokenDevice, TokenDriver, TokenFeeds, TokenFeedsFork,
        };
        use crate::family::step::snapshot::SnapshotShape;
        use crate::family::step::stepper::DeviceStep;

        #[derive(Default)]
        struct ForkFeeds(FakeFeeds);

        impl TokenFeeds for ForkFeeds {
            fn begin(&mut self, token: u32) -> Result<StartVectors, EngError> {
                self.0.begin(token)
            }

            fn ple_update(&mut self, token: u32, stream: &[f32]) -> Result<Vec<f32>, EngError> {
                self.0.ple_update(token, stream)
            }

            fn reset(&mut self) {
                self.0.reset();
            }
        }

        impl TokenFeedsFork for ForkFeeds {
            fn fork_fresh(&self) -> Self {
                Self::default()
            }
        }

        struct AdapterFake {
            inner: FakeDevice,
            poisoned: Cell<bool>,
        }

        impl AccountingOwner for AdapterFake {}

        impl StartSink for AdapterFake {
            fn write_step_params(&mut self, token: i32, pos: i32) -> Result<(), EngError> {
                self.inner.write_step_params(token, pos)
            }

            fn write_stream(&mut self, stream: &[f32]) -> Result<(), EngError> {
                self.inner.write_stream(stream)
            }

            fn write_ple_embedding(&mut self, embedding: &[f32]) -> Result<(), EngError> {
                self.inner.write_ple_embedding(embedding)
            }
        }

        impl TokenDevice for AdapterFake {
            fn begin_token(&mut self) -> Result<(), EngError> {
                self.inner.begin_token()
            }

            fn layers(
                &mut self,
                range: std::ops::Range<usize>,
                pos: usize,
            ) -> Result<(), EngError> {
                self.inner.layers(range, pos)
            }

            fn read_stream(&mut self) -> Result<Vec<f32>, EngError> {
                self.inner.read_stream()
            }

            fn write_stream_back(&mut self, stream: &[f32]) -> Result<(), EngError> {
                self.inner.write_stream_back(stream)
            }

            fn head(&mut self) -> Result<(), EngError> {
                self.inner.head()
            }

            fn read_logits(&mut self) -> Result<Vec<f32>, EngError> {
                self.inner.read_logits()
            }

            fn check_health(&mut self) -> Result<(), EngError> {
                self.inner.check_health()
            }

            fn reset(&mut self) -> Result<(), EngError> {
                self.poisoned.set(false);
                self.inner.reset()
            }
        }

        impl StateIo for AdapterFake {
            fn read_fixed_state(&self) -> Result<Vec<(StateSlot, Vec<u8>)>, EngError> {
                Ok(Vec::new())
            }

            fn fixed_state_bytes(&self) -> u64 {
                0
            }

            fn write_fixed_state(&mut self, _: &[(StateSlot, Vec<u8>)]) -> Result<(), EngError> {
                Ok(())
            }

            fn device_snapshot_shape(&self, _: usize) -> Option<Result<SnapshotShape, EngError>> {
                Some(Ok(SnapshotShape {
                    recurrent_kind: None,
                    ring: None,
                    record: None,
                    extra_fixed: None,
                    visits: Vec::new(),
                    visit_transforms: Vec::new(),
                    position_encoding: None,
                    recurrence: RecurrenceDescriptor::stock(),
                }))
            }
        }

        impl FlashStateDevice for AdapterFake {
            type StatePart = ();

            fn new_state_part(&mut self) -> Result<(), EngError> {
                Ok(())
            }

            fn swap_state_part(&mut self, _: &mut ()) {}

            fn state_bytes(&self) -> u64 {
                0
            }

            fn embedding_rows(&self) -> usize {
                SAMPLER_VOCAB
            }

            fn state_is_poisoned(&self) -> bool {
                self.poisoned.get()
            }

            fn sync_stream(&self) -> Result<(), EngError> {
                Ok(())
            }
        }

        fn adapter() -> FlashDeviceStep<AdapterFake, ForkFeeds> {
            let dev = AdapterFake {
                inner: FakeDevice::default(),
                poisoned: Cell::new(false),
            };
            let driver = TokenDriver::new(dev, ForkFeeds::default(), shape()).unwrap();
            FlashDeviceStep::new(driver).unwrap()
        }

        #[test]
        fn flash_device_step_feed_rows_nonzero_pos_multi_row_tail_and_logits() {
            let mut step = adapter();

            let (empty_res, empty_events) = capture_events(|| step.feed_rows(&[], 2));
            empty_res.unwrap();
            assert_eq!(step.driver.pos, 2);
            assert!(step.driver.device.inner.log.is_empty());
            assert!(empty_events.is_empty(), "{empty_events:?}");

            // Positions 2 and 3 with distinct tokens so order and position are observable.
            let (multi_res, multi_events) = capture_events(|| step.feed_rows(&[4, 5], 2));
            multi_res.unwrap();
            assert_eq!(step.driver.pos, 4);
            assert_eq!(
                step.driver.feeds.0.updates,
                vec![(4, vec![11.0; STREAM]), (5, vec![14.0; STREAM])]
            );
            assert_eq!(step.driver.device.inner.stream, vec![27.5; STREAM]);
            assert_eq!(multi_events.len(), 1, "{multi_events:?}");
            let keys: Vec<&str> = multi_events[0].keys().map(String::as_str).collect();
            assert_eq!(keys, vec!["operation", "reason", "rows"]);
            assert_eq!(multi_events[0]["operation"], "flash_next_cuda");
            assert_eq!(multi_events[0]["reason"], "serial");
            assert_eq!(multi_events[0]["rows"], "2");

            // Singleton tail at position 4 stays quiet.
            let (tail_res, tail_events) = capture_events(|| step.feed_rows(&[1], 4));
            tail_res.unwrap();
            assert_eq!(step.driver.pos, 5);
            assert_eq!(step.driver.feeds.0.updates.len(), 3);
            assert_eq!(step.driver.feeds.0.updates[2], (1, vec![12.0; STREAM]));
            assert_eq!(step.driver.device.inner.stream, vec![27.5; STREAM]);
            assert!(tail_events.is_empty(), "{tail_events:?}");

            // Final logits at position 5: 2 + (1+5 + 2+5) + 0.5 + (3+5 + 4+5) = 32.5 per element.
            let logits = step.logits(2, 5).unwrap();
            assert_eq!(logits.len(), LOGITS);
            for (i, value) in logits.iter().enumerate() {
                assert_eq!(*value, 32.5 * i as f32);
            }
            let params: Vec<&str> = step
                .driver
                .device
                .inner
                .log
                .iter()
                .filter(|line| line.starts_with("params "))
                .map(String::as_str)
                .collect();
            assert_eq!(
                params,
                vec!["params 4 2", "params 5 3", "params 1 4", "params 2 5"]
            );
        }

        #[test]
        fn flash_device_step_feed_rows_stops_at_first_host_error() {
            let mut step = adapter();
            step.driver.feeds.0.fail_begin = Some(5);
            let (res, events) = capture_events(|| step.feed_rows(&[4, 5, 1], 1));
            assert!(matches!(res, Err(EngError::Checkpoint(_))));
            assert_eq!(step.driver.pos, 2);
            assert!(!step.driver.poisoned);
            assert_eq!(step.driver.feeds.0.updates, vec![(4, vec![9.0; STREAM])]);
            let params: Vec<&str> = step
                .driver
                .device
                .inner
                .log
                .iter()
                .filter(|line| line.starts_with("params "))
                .map(String::as_str)
                .collect();
            assert_eq!(params, vec!["params 4 1"]);
            assert_eq!(events.len(), 1, "{events:?}");
            assert_eq!(events[0]["rows"], "3");
        }

        #[test]
        fn flash_device_step_feed_rows_stops_and_poisons_on_first_device_error() {
            let mut step = adapter();
            step.driver.device.inner.fail = Some("layers");
            let (res, events) = capture_events(|| step.feed_rows(&[4, 5, 1], 1));
            assert!(matches!(res, Err(EngError::Backend { .. })));
            assert_eq!(step.driver.pos, 1);
            assert!(step.driver.poisoned);
            assert!(step.driver.feeds.0.updates.is_empty());
            let params: Vec<&str> = step
                .driver
                .device
                .inner
                .log
                .iter()
                .filter(|line| line.starts_with("params "))
                .map(String::as_str)
                .collect();
            assert_eq!(params, vec!["params 4 1"]);
            assert_eq!(events.len(), 1, "{events:?}");
            assert_eq!(events[0]["rows"], "3");
        }
    }
}
