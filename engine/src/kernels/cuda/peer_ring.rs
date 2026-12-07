//! The peer mailbox ring: one mailbox allocation per device, and the
//! exchange that turns per-device partial rows into the replicated row.
//!
//! The protocol and slot layout are stated in `native/abi_ring.h`; this
//! module owns the layout arithmetic (pure, in [`MailboxLayout`]) and the
//! mailbox allocations. An exchange publishes every device's partial into
//! every peer's slot, then each device waits and sums locally, so a
//! finished exchange leaves the identical full row on every device. The
//! sequence advances once per exchange and the slot parity follows it, so
//! a slot is only reused two exchanges later and never needs clearing.
//!
//! Slot reuse requires the stream contract stated in `native/abi_ring.h`:
//! all ring work for one device is queued in exchange order on one stream.
//! For sums and gathers, each device's own wait supplies a two-exchange
//! dependency chain. Consecutive broadcasts have only one publisher, so
//! they also need a consumer barrier before a slot can be reused. The
//! card stack's callers offer opt-in host or cross-device event
//! synchronization for this case.
//!
//! [`PeerRing::reset`] re-zeroes every mailbox and restarts the sequence;
//! it is the session boundary. It also serves the (practically unreachable)
//! sequence exhaustion, which `exchange_sum` refuses rather than wrapping
//! into a slot a peer might still read. Construction does not enable peer
//! access: `peer::enable_peer_access` runs first, at engine start. Two
//! contexts on one physical device are a legal ring (the addresses are
//! ordinary allocations then), which is how the protocol is tested on a
//! single-card box.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "staged for the multi-device decode step, its first production caller"
    )
)]

use std::cell::{Cell, RefCell};

use super::context::{CudaContext, DeviceBuffer, DeviceEvent, DeviceStream, PinnedBuf};
use super::native;
use crate::EngError;
use crate::kernels::cuda::DeviceRange;

/// The transport's payload ceiling, in f32 values: the largest single
/// exchange the ring accepts (and the chunk driver's row cap basis).
pub(crate) const MAX_VALUES: usize = native::peer_ring::MAX_VALUES;

/// Bytes of slot header before the payload. Matches `kHeaderBytes` in
/// `native/peer_ring.cu`.
const HEADER_BYTES: usize = 128;
/// Payloads are allocated at the f32 stride so the fp32 diagnostic mode
/// needs no second mailbox.
const VALUE_BYTES: usize = 4;
/// The spin budget of one wait, in SM clock cycles: about a second on a
/// 1.7 GHz part. A peer that has not published within it has failed, and
/// the status word says so instead of hanging the device.
pub(crate) const TIMEOUT_CYCLES: u64 = 1_700_000_000;

/// The status bit a wait sets when a peer never published.
pub(crate) const STATUS_TIMEOUT: u32 = native::peer_ring::STATUS_TIMEOUT;
/// The status bit a wait sets when a received fp16 payload overflowed.
pub(crate) const STATUS_OVERFLOW: u32 = native::peer_ring::STATUS_OVERFLOW;

fn bad(message: String) -> EngError {
    EngError::BadRequest(format!("peer ring: {message}"))
}

/// Where every slot of one device's mailbox lies. Pure arithmetic over the
/// device count and the largest payload (in f32 values) an exchange carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MailboxLayout {
    cards: usize,
    max_values: usize,
}

impl MailboxLayout {
    pub(crate) fn new(cards: usize, max_values: usize) -> Result<Self, EngError> {
        if !(1..=super::peer::MAX_DEVICES).contains(&cards) {
            return Err(bad(format!(
                "{cards} devices is outside 1..={}",
                super::peer::MAX_DEVICES
            )));
        }
        if max_values == 0 || max_values > native::peer_ring::MAX_VALUES {
            return Err(bad(format!(
                "a payload of {max_values} values is outside 1..={}",
                native::peer_ring::MAX_VALUES
            )));
        }
        Ok(Self { cards, max_values })
    }

    /// Header plus the f32-stride payload, padded for the native 16-byte
    /// alignment requirement on every slot, including odd capacities.
    pub(crate) fn slot_bytes(&self) -> usize {
        (HEADER_BYTES + self.max_values * VALUE_BYTES).next_multiple_of(16)
    }

    /// Bytes of one device's whole mailbox: a slot per source and parity.
    pub(crate) fn total_bytes(&self) -> usize {
        self.slot_bytes() * self.cards * 2
    }

    /// Byte offset of the slot that `source` publishes into for `seq`.
    pub(crate) fn slot_offset(&self, source: usize, seq: u32) -> Result<usize, EngError> {
        if source >= self.cards {
            return Err(bad(format!(
                "source device {source} is outside the {}-device ring",
                self.cards
            )));
        }
        Ok((source * 2 + (seq as usize & 1)) * self.slot_bytes())
    }
}

/// Which payload representation an exchange uses. `F32` is the diagnostic
/// mode that keeps ring numerics attributable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RingMode {
    F16,
    F32,
}

impl RingMode {
    fn f32_payload(self) -> bool {
        matches!(self, RingMode::F32)
    }
}

/// Per-connection physical transport for publishing from `source` to `owner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinkTransport {
    LocalSelf,
    DirectP2P,
    HostStaged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostStagingBudget {
    pub(crate) active_sources: usize,
    pub(crate) active_edges: usize,
    pub(crate) stage_bytes: usize,
    pub(crate) pinned_bytes: u64,
    pub(crate) total_host_bytes: u64,
}

pub(crate) fn compute_host_staging_budget(
    routes: &[Vec<LinkTransport>],
    stage_bytes: usize,
) -> Result<HostStagingBudget, EngError> {
    let cards = routes.len();
    let mut active_sources = 0usize;
    let mut active_edges = 0usize;
    for (source, row) in routes.iter().enumerate() {
        let mut source_has_staged = false;
        for (owner, &link) in row.iter().enumerate() {
            if source != owner && link == LinkTransport::HostStaged {
                active_edges += 1;
                source_has_staged = true;
            }
        }
        if source_has_staged {
            active_sources += 1;
        }
    }
    if active_edges == 0 {
        return Ok(HostStagingBudget {
            active_sources: 0,
            active_edges: 0,
            stage_bytes,
            pinned_bytes: 0,
            total_host_bytes: 0,
        });
    }
    // Each active host-staged source keeps 2 pinned buffers (slot parity 0/1) for D2H,
    // and each active directed (source -> owner) edge keeps 2 pinned buffers for async H2D;
    // `PinnedBuf::copy_to` transfers pinned-to-pinned directly without pageable bounce scratch.
    let pinned_slots = active_sources
        .checked_mul(2)
        .and_then(|s| active_edges.checked_mul(2).and_then(|e| s.checked_add(e)))
        .ok_or_else(|| bad("host staging pinned slot count overflows".into()))?;
    let stage_u64 =
        u64::try_from(stage_bytes).map_err(|_| bad("host staging byte total overflows".into()))?;
    let pinned_bytes = u64::try_from(pinned_slots)
        .ok()
        .and_then(|n| n.checked_mul(stage_u64))
        .ok_or_else(|| bad("host staging byte total overflows".into()))?;
    let _ = cards;
    Ok(HostStagingBudget {
        active_sources,
        active_edges,
        stage_bytes,
        pinned_bytes,
        total_host_bytes: pinned_bytes,
    })
}

fn validate_routes(cards: usize, routes: &[Vec<LinkTransport>]) -> Result<(), EngError> {
    if routes.len() != cards || routes.iter().any(|row| row.len() != cards) {
        return Err(bad(format!(
            "peer ring route matrix must be {cards}x{cards}"
        )));
    }
    for (source, row) in routes.iter().enumerate() {
        if row[source] != LinkTransport::LocalSelf {
            return Err(bad(format!(
                "peer ring diagonal route ({source}, {source}) must be LocalSelf"
            )));
        }
        for (owner, &link) in row.iter().enumerate() {
            if source != owner && link == LinkTransport::LocalSelf {
                return Err(bad(format!(
                    "peer ring off-diagonal route ({source}, {owner}) cannot be LocalSelf"
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn uniform_routes(cards: usize, transport: RingTransport) -> Vec<Vec<LinkTransport>> {
    let off_diag = match transport {
        RingTransport::DirectP2P => LinkTransport::DirectP2P,
        RingTransport::HostStaged => LinkTransport::HostStaged,
    };
    (0..cards)
        .map(|source| {
            (0..cards)
                .map(|owner| {
                    if source == owner {
                        LinkTransport::LocalSelf
                    } else {
                        off_diag
                    }
                })
                .collect()
        })
        .collect()
}

fn check_exchange_count(
    layout: MailboxLayout,
    count: usize,
    mode: RingMode,
) -> Result<(), EngError> {
    if count == 0 || count > layout.max_values {
        return Err(bad(format!(
            "an exchange of {count} values exceeds the mailbox payload of {}",
            layout.max_values
        )));
    }
    // Refuse before any device has published: FP16 still uses the
    // single-block publisher and keeps its previous payload limit.
    if mode == RingMode::F16 && count > native::peer_ring::MAX_F16_VALUES {
        return Err(bad("an fp16 exchange exceeds its payload limit".into()));
    }
    Ok(())
}

/// Selects the physical cross-device publication path used by [`PeerRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RingTransport {
    DirectP2P,
    HostStaged,
}

struct SourceHostStage {
    pinned: [PinnedBuf; 2],
    events: [DeviceEvent; 2],
}

struct EdgeHostStage {
    devs: [DeviceBuffer; 2],
    pinned: [PinnedBuf; 2],
    events: [DeviceEvent; 2],
}

struct HostStagingBuffers {
    src_stages: Vec<Option<SourceHostStage>>,
    dst_edges: Vec<Option<EdgeHostStage>>,
}

struct HostStaging {
    buffers: RefCell<HostStagingBuffers>,
    reservation: crate::family::mem::HostReservation,
}

impl HostStaging {
    fn drain_pending(&self) -> Result<(), EngError> {
        let mut buffers = self.buffers.borrow_mut();
        for src in buffers.src_stages.iter_mut().flatten() {
            for slot in 0..2 {
                if src.pinned[slot].pending_stream().is_some() {
                    src.pinned[slot].wait(&src.events[slot])?;
                }
            }
        }
        for edge in buffers.dst_edges.iter_mut().flatten() {
            for slot in 0..2 {
                if edge.pinned[slot].pending_stream().is_some() {
                    edge.pinned[slot].wait(&edge.events[slot])?;
                }
            }
        }
        Ok(())
    }
}

/// The mailboxes and sequence state of one device set. Not `Send`: the
/// mailbox buffers share their contexts' leases and thread.
pub(crate) struct PeerRing {
    layout: MailboxLayout,
    mailboxes: Vec<DeviceBuffer>,
    /// Device address of each mailbox allocation, in device order, recorded
    /// at construction. The allocations live in `mailboxes` for the ring's
    /// whole life, so these stay valid.
    bases: Vec<u64>,
    next_seq: Cell<u32>,
    routes: Vec<Vec<LinkTransport>>,
    host_staging: Option<HostStaging>,
}

impl PeerRing {
    /// Values required to carry two independent regions (`count_a`, `count_b`)
    /// in one sequence slot with 16-byte internal alignment for both f16 and f32.
    pub(crate) const fn pair_payload_values(count_a: usize, count_b: usize) -> Option<usize> {
        native::peer_ring::pair_payload_values(count_a, count_b)
    }

    /// Allocates and zeroes one mailbox per context using [`RingTransport::DirectP2P`].
    pub(crate) fn new(contexts: &[CudaContext], max_values: usize) -> Result<Self, EngError> {
        Self::new_with_transport(contexts, max_values, RingTransport::DirectP2P)
    }

    /// Allocates and zeroes one mailbox per context under the chosen [`RingTransport`].
    pub(crate) fn new_with_transport(
        contexts: &[CudaContext],
        max_values: usize,
        transport: RingTransport,
    ) -> Result<Self, EngError> {
        let routes = uniform_routes(contexts.len(), transport);
        Self::new_with_routes(contexts, max_values, routes)
    }

    /// Allocates and zeroes one mailbox per context using directional per-pair routes,
    /// allowing [`LinkTransport::DirectP2P`] and double-buffered async
    /// [`LinkTransport::HostStaged`] edges to coexist in one ring.
    pub(crate) fn new_with_routes(
        contexts: &[CudaContext],
        max_values: usize,
        routes: Vec<Vec<LinkTransport>>,
    ) -> Result<Self, EngError> {
        let layout = MailboxLayout::new(contexts.len(), max_values)?;
        validate_routes(contexts.len(), &routes)?;
        let zeros = vec![0u8; layout.total_bytes()];
        let mut mailboxes = Vec::with_capacity(contexts.len());
        let mut bases = Vec::with_capacity(contexts.len());
        for context in contexts {
            let buffer = context.allocate(layout.total_bytes())?;
            let stream = context.stream()?;
            buffer.write_at(&stream, 0, &zeros)?;
            bases.push(context.owned(&buffer)?.address());
            mailboxes.push(buffer);
        }
        let stage_bytes = layout
            .max_values
            .checked_mul(VALUE_BYTES)
            .ok_or_else(|| bad("host staging buffer overflows".into()))?;
        let budget = compute_host_staging_budget(&routes, stage_bytes)?;
        let host_staging = if budget.active_edges == 0 {
            None
        } else {
            let mut reservation = crate::family::mem::HostReservation::acquire(
                budget.total_host_bytes,
                "peer ring host staging",
            )?;
            let cards = contexts.len();
            let mut src_stages = Vec::with_capacity(cards);
            for (source, row) in routes.iter().enumerate() {
                let needs_src = row
                    .iter()
                    .enumerate()
                    .any(|(owner, &link)| owner != source && link == LinkTransport::HostStaged);
                if needs_src {
                    let ctx = &contexts[source];
                    src_stages.push(Some(SourceHostStage {
                        pinned: [ctx.pinned_buf(stage_bytes)?, ctx.pinned_buf(stage_bytes)?],
                        events: [ctx.host_sync_event()?, ctx.host_sync_event()?],
                    }));
                } else {
                    src_stages.push(None);
                }
            }
            let mut dst_edges = Vec::with_capacity(cards * cards);
            for (source, row) in routes.iter().enumerate() {
                for (owner, &link) in row.iter().enumerate() {
                    if source != owner && link == LinkTransport::HostStaged {
                        let owner_ctx = &contexts[owner];
                        dst_edges.push(Some(EdgeHostStage {
                            devs: [
                                owner_ctx.allocate(stage_bytes)?,
                                owner_ctx.allocate(stage_bytes)?,
                            ],
                            pinned: [
                                owner_ctx.pinned_buf(stage_bytes)?,
                                owner_ctx.pinned_buf(stage_bytes)?,
                            ],
                            events: [owner_ctx.host_sync_event()?, owner_ctx.host_sync_event()?],
                        }));
                    } else {
                        dst_edges.push(None);
                    }
                }
            }
            // All CUDA pinned allocations (`LIVE_PINNED`) now occupy physical RAM;
            // settle them so `PERSISTENT_RESERVED` does not double-count `MemAvailable`.
            reservation.settle_materialized(budget.pinned_bytes);
            Some(HostStaging {
                buffers: RefCell::new(HostStagingBuffers {
                    src_stages,
                    dst_edges,
                }),
                reservation,
            })
        };
        Ok(Self {
            layout,
            mailboxes,
            bases,
            next_seq: Cell::new(1),
            routes,
            host_staging,
        })
    }

    pub(crate) fn routes(&self) -> &[Vec<LinkTransport>] {
        &self.routes
    }

    pub(crate) fn host_reserved_bytes(&self) -> u64 {
        self.host_staging
            .as_ref()
            .map_or(0, |staging| staging.reservation.total_bytes())
    }

    pub(crate) fn cards(&self) -> usize {
        self.layout.cards
    }

    /// Re-zeroes every mailbox and restarts the sequence. The caller queues
    /// this on `streams` it knows are ordered after earlier exchanges.
    pub(crate) fn reset(
        &self,
        contexts: &[CudaContext],
        streams: &[DeviceStream],
    ) -> Result<(), EngError> {
        self.check_members(contexts, streams.len())?;
        if let Some(staging) = &self.host_staging {
            staging.drain_pending()?;
        }
        let zeros = vec![0u8; self.layout.total_bytes()];
        for (context, (stream, mailbox)) in contexts.iter().zip(streams.iter().zip(&self.mailboxes))
        {
            context.owned(mailbox)?;
            mailbox.write_at(stream, 0, &zeros)?;
        }
        self.next_seq.set(1);
        Ok(())
    }

    fn check_members(&self, contexts: &[CudaContext], streams: usize) -> Result<(), EngError> {
        if contexts.len() != self.layout.cards || streams != self.layout.cards {
            return Err(bad(format!(
                "the ring spans {} devices, got {} contexts and {streams} streams",
                self.layout.cards,
                contexts.len()
            )));
        }
        Ok(())
    }

    /// The next sequence of the shared stream and its successor. Every ring
    /// operation (sum, broadcast, gather) takes exactly one, so slot parity
    /// alternates across operation kinds too.
    fn take_seq(&self) -> Result<(u32, u32), EngError> {
        let seq = self.next_seq.get();
        let Some(next) = seq.checked_add(1) else {
            return Err(bad("the ring sequence is exhausted; reset the ring".into()));
        };
        Ok((seq, next))
    }

    fn slot_address(&self, owner: usize, source: usize, seq: u32) -> Result<u64, EngError> {
        let offset = self.layout.slot_offset(source, seq)?;
        self.bases[owner]
            .checked_add(u64::try_from(offset).map_err(|_| bad("slot offset overflow".into()))?)
            .ok_or_else(|| bad("slot address overflow".into()))
    }

    /// Queues one exchange: every device publishes `partials[i]` to its
    /// peers, then waits and writes the full sum to `outs[i]`. All slices are
    /// per-device, in ring order; every buffer must hold `count` f32 values
    /// (and each `statuses[i]` one u32, zeroed by the caller, which the wait
    /// ORs its outcome into). The caller MUST read every status word before
    /// using any `outs[i]`: on timeout the wait writes nothing, so the row
    /// still holds a previous exchange's valid result, and an overflow bit
    /// means a peer partial saturated in fp16. Any nonzero status poisons
    /// the token; there is no valid row. On one device the exchange
    /// degenerates to the wait-sum over zero peers, an in-order copy of the
    /// partial row.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exchange_sum(
        &self,
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        partials: &[DeviceRange<'_>],
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count: usize,
        mode: RingMode,
    ) -> Result<(), EngError> {
        self.check_members(contexts, streams.len())?;
        if partials.len() != self.layout.cards
            || outs.len() != self.layout.cards
            || statuses.len() != self.layout.cards
        {
            return Err(bad(
                "partials, outs and statuses are one range per device".into()
            ));
        }
        check_exchange_count(self.layout, count, mode)?;
        let (seq, next) = self.take_seq()?;
        let bytes = count * VALUE_BYTES;
        if (partials
            .iter()
            .chain(outs)
            .any(|range| range.bytes() < bytes))
            || statuses.iter().any(|range| range.bytes() < 4)
        {
            return Err(bad("an exchange range is shorter than its payload".into()));
        }
        let batch: Vec<(usize, DeviceRange<'_>, usize)> = partials
            .iter()
            .enumerate()
            .map(|(source, &range)| (source, range, count))
            .collect();
        self.publish_batch_single(contexts, streams, &batch, seq, mode.f32_payload(), true)?;
        for (owner, context) in contexts.iter().enumerate() {
            let out = context.raw_range(&outs[owner])?;
            let own = context.raw_range(&partials[owner])?;
            let word = context.raw_range(&statuses[owner])?;
            let mut slots = Vec::with_capacity(self.layout.cards - 1);
            for source in 0..self.layout.cards {
                if source != owner {
                    slots.push(self.slot_address(owner, source, seq)?);
                }
            }
            context.launch_on(&streams[owner], |stream| {
                native::peer_ring::wait_sum(
                    stream,
                    out,
                    own,
                    &slots,
                    count,
                    seq,
                    mode.f32_payload(),
                    TIMEOUT_CYCLES,
                    word,
                )
            })?;
        }
        self.next_seq.set(next);
        Ok(())
    }

    /// Queues one broadcast: device `source_card` publishes `count` f32
    /// values of `src` into every device's mailbox (its own included), and
    /// every device copies them to `outs[i]`. The copy is bit-exact, so
    /// integer payloads (router picks) ride bit-cast through f32. Status
    /// handling is the exchange's: read every `statuses[i]` before using
    /// any output; a timeout leaves the previous contents in place.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn broadcast(
        &self,
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        source_card: usize,
        src: DeviceRange<'_>,
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count: usize,
    ) -> Result<(), EngError> {
        self.check_members(contexts, streams.len())?;
        if source_card >= self.layout.cards {
            return Err(bad(format!(
                "broadcast source {source_card} is outside the {}-device ring",
                self.layout.cards
            )));
        }
        if outs.len() != self.layout.cards || statuses.len() != self.layout.cards {
            return Err(bad("outs and statuses are one range per device".into()));
        }
        if count == 0 || count > self.layout.max_values {
            return Err(bad(format!(
                "a broadcast of {count} values exceeds the mailbox payload of {}",
                self.layout.max_values
            )));
        }
        let (seq, next) = self.take_seq()?;
        let bytes = count * VALUE_BYTES;
        if src.bytes() < bytes
            || outs.iter().any(|range| range.bytes() < bytes)
            || statuses.iter().any(|range| range.bytes() < 4)
        {
            return Err(bad("a broadcast range is shorter than its payload".into()));
        }
        self.publish_batch_single(
            contexts,
            streams,
            &[(source_card, src, count)],
            seq,
            true,
            false,
        )?;
        for (owner, context) in contexts.iter().enumerate() {
            let out = context.raw_range(&outs[owner])?;
            let word = context.raw_range(&statuses[owner])?;
            let slot = self.slot_address(owner, source_card, seq)?;
            context.launch_on(&streams[owner], |stream| {
                native::peer_ring::wait_copy(stream, out, slot, count, seq, TIMEOUT_CYCLES, word)
            })?;
        }
        self.next_seq.set(next);
        Ok(())
    }

    /// Queues one all-gather of a row dealt across devices: device `i`
    /// computed the values `ranges[i]` of a `total` row (its new K or V
    /// slice, say) in `parts[i]`; afterwards every `outs[i]` holds the full
    /// row, each slice at its range offset. Only the new row moves —
    /// anything accumulated from earlier rows already lives in every
    /// replica. Ranges must be in ring order and exactly tile `total`.
    /// Status handling is the exchange's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn all_gather_row(
        &self,
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        parts: &[DeviceRange<'_>],
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        ranges: &[std::ops::Range<usize>],
        total: usize,
    ) -> Result<(), EngError> {
        self.check_members(contexts, streams.len())?;
        if parts.len() != self.layout.cards
            || outs.len() != self.layout.cards
            || statuses.len() != self.layout.cards
            || ranges.len() != self.layout.cards
        {
            return Err(bad(
                "parts, outs, statuses and ranges are one per device".into()
            ));
        }
        if statuses.iter().any(|range| range.bytes() < 4)
            || outs.iter().any(|range| range.bytes() < total * VALUE_BYTES)
        {
            return Err(bad("a gather range is shorter than its payload".into()));
        }
        let mut next_start = 0usize;
        for range in ranges {
            if range.start != next_start || range.is_empty() || range.len() > self.layout.max_values
            {
                return Err(bad(format!(
                    "gather ranges {ranges:?} do not tile 0..{total} within the mailbox payload"
                )));
            }
            next_start = range.end;
        }
        if next_start != total {
            return Err(bad(format!(
                "gather ranges end at {next_start}, the row is {total} values"
            )));
        }
        let (seq, next) = self.take_seq()?;
        let mut batch = Vec::with_capacity(contexts.len());
        for (source, _) in contexts.iter().enumerate() {
            let count = ranges[source].len();
            if parts[source].bytes() < count * VALUE_BYTES {
                return Err(bad("a gather part is shorter than its slice".into()));
            }
            batch.push((source, parts[source], count));
        }
        self.publish_batch_single(contexts, streams, &batch, seq, true, false)?;
        for (owner, context) in contexts.iter().enumerate() {
            let word = context.raw_range(&statuses[owner])?;
            for (source, range) in ranges.iter().enumerate() {
                let (offset, len) = (range.start * VALUE_BYTES, range.len() * VALUE_BYTES);
                let out = context.raw_range(
                    &outs[owner]
                        .buffer()
                        .range(outs[owner].offset() + offset, len)?,
                )?;
                let slot = self.slot_address(owner, source, seq)?;
                let count = range.len();
                context.launch_on(&streams[owner], |stream| {
                    native::peer_ring::wait_copy(
                        stream,
                        out,
                        slot,
                        count,
                        seq,
                        TIMEOUT_CYCLES,
                        word,
                    )
                })?;
            }
        }
        self.next_seq.set(next);
        Ok(())
    }

    fn wait_if_pending(pinned: &mut PinnedBuf, event: &DeviceEvent) -> Result<(), EngError> {
        if pinned.pending_stream().is_some() {
            pinned.wait(event)?;
        }
        Ok(())
    }

    fn record_after_enqueue(
        pinned: &mut PinnedBuf,
        stream: &DeviceStream,
        event: &DeviceEvent,
        queued: Result<(), EngError>,
    ) -> Result<(), EngError> {
        if let Err(err) = queued {
            return pinned.synchronize_after_enqueue(stream, Err(err));
        }
        if let Err(err) = stream.record(event) {
            return pinned.synchronize_after_enqueue(stream, Err(err));
        }
        Ok(())
    }

    fn publish_batch_single(
        &self,
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        batch: &[(usize, DeviceRange<'_>, usize)],
        seq: u32,
        f32_payload: bool,
        skip_self: bool,
    ) -> Result<(), EngError> {
        let slot = (seq as usize) & 1;
        let cards = self.layout.cards;
        let mut staged_sources: Vec<(usize, usize)> = Vec::new();
        // Phase 1: enqueue all local/DirectP2P publishes and async D2H copies concurrently.
        for &(source, src, count) in batch {
            let context = &contexts[source];
            let raw_src = context.raw_range(&src)?;
            let mut has_host_staged = false;
            for owner in 0..cards {
                if skip_self && owner == source {
                    continue;
                }
                match self.routes[source][owner] {
                    LinkTransport::LocalSelf | LinkTransport::DirectP2P => {
                        let dst = self.slot_address(owner, source, seq)?;
                        context.launch_on(&streams[source], |stream| {
                            native::peer_ring::publish(
                                stream,
                                raw_src,
                                dst,
                                count,
                                seq,
                                f32_payload,
                            )
                        })?;
                    }
                    LinkTransport::HostStaged => {
                        has_host_staged = true;
                    }
                }
            }
            if has_host_staged {
                let staging = self
                    .host_staging
                    .as_ref()
                    .ok_or_else(|| bad("host staging storage is absent".into()))?;
                let mut buffers = staging.buffers.borrow_mut();
                let src_stage = buffers.src_stages[source]
                    .as_mut()
                    .ok_or_else(|| bad("source host staging slot is absent".into()))?;
                let bytes = count * VALUE_BYTES;
                let src_prefix = src.buffer().range(src.offset(), bytes)?;
                Self::wait_if_pending(&mut src_stage.pinned[slot], &src_stage.events[slot])?;
                let queued = context.copy_to_pinned(
                    &streams[source],
                    src_prefix,
                    &mut src_stage.pinned[slot],
                    0,
                );
                Self::record_after_enqueue(
                    &mut src_stage.pinned[slot],
                    &streams[source],
                    &src_stage.events[slot],
                    queued,
                )?;
                staged_sources.push((source, bytes));
            }
        }
        if staged_sources.is_empty() {
            return Ok(());
        }
        // Phase 2: wait per-source D2H event, copy pinned-to-pinned directly, and queue async
        // double-buffered H2D + publish on each host-staged owner without blocking its stream.
        let staging = self
            .host_staging
            .as_ref()
            .ok_or_else(|| bad("host staging storage is absent".into()))?;
        let mut buffers = staging.buffers.borrow_mut();
        let buffers = &mut *buffers;
        for (source, bytes) in staged_sources {
            let count = bytes / VALUE_BYTES;
            let src_stage = buffers.src_stages[source]
                .as_mut()
                .ok_or_else(|| bad("source host staging slot is absent".into()))?;
            src_stage.pinned[slot].wait(&src_stage.events[slot])?;
            for (owner, owner_ctx) in contexts.iter().enumerate() {
                if owner == source || self.routes[source][owner] != LinkTransport::HostStaged {
                    continue;
                }
                let dst = self.slot_address(owner, source, seq)?;
                let edge = buffers.dst_edges[source * cards + owner]
                    .as_mut()
                    .ok_or_else(|| bad("edge host staging slot is absent".into()))?;
                Self::wait_if_pending(&mut edge.pinned[slot], &edge.events[slot])?;
                src_stage.pinned[slot].copy_to(0, &mut edge.pinned[slot], 0, bytes)?;
                let stage_range = edge.devs[slot].range(0, bytes)?;
                let queued = owner_ctx.copy_from_pinned(
                    &streams[owner],
                    &mut edge.pinned[slot],
                    0,
                    stage_range,
                );
                Self::record_after_enqueue(
                    &mut edge.pinned[slot],
                    &streams[owner],
                    &edge.events[slot],
                    queued,
                )?;
                let raw_stage = owner_ctx.raw_range(&stage_range)?;
                owner_ctx.launch_on(&streams[owner], |stream| {
                    native::peer_ring::publish(stream, raw_stage, dst, count, seq, f32_payload)
                })?;
            }
        }
        Ok(())
    }

    fn publish_batch_pair(
        &self,
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        batch: &[(usize, DeviceRange<'_>, usize, DeviceRange<'_>, usize)],
        seq: u32,
        f32_payload: bool,
    ) -> Result<(), EngError> {
        let slot = (seq as usize) & 1;
        let cards = self.layout.cards;
        let mut staged_sources: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::new();
        // Phase 1: enqueue DirectP2P publishes and async D2H copies concurrently.
        for &(source, src_a, count_a, src_b, count_b) in batch {
            let context = &contexts[source];
            let raw_a = context.raw_range(&src_a)?;
            let raw_b = context.raw_range(&src_b)?;
            let mut has_host_staged = false;
            for owner in 0..cards {
                if owner == source {
                    continue;
                }
                match self.routes[source][owner] {
                    LinkTransport::LocalSelf | LinkTransport::DirectP2P => {
                        let dst = self.slot_address(owner, source, seq)?;
                        context.launch_on(&streams[source], |stream| {
                            native::peer_ring::publish_pair(
                                stream,
                                raw_a,
                                count_a,
                                raw_b,
                                count_b,
                                dst,
                                seq,
                                f32_payload,
                            )
                        })?;
                    }
                    LinkTransport::HostStaged => {
                        has_host_staged = true;
                    }
                }
            }
            if has_host_staged {
                let bytes_a = count_a * VALUE_BYTES;
                let bytes_b = count_b * VALUE_BYTES;
                let b_off_elems = native::peer_ring::pair_b_offset(count_a)
                    .ok_or_else(|| bad("paired payload offset overflows".into()))?;
                let b_off_bytes = b_off_elems * VALUE_BYTES;
                let total_bytes = b_off_bytes + bytes_b;
                let pref_a = src_a.buffer().range(src_a.offset(), bytes_a)?;
                let pref_b = src_b.buffer().range(src_b.offset(), bytes_b)?;
                let staging = self
                    .host_staging
                    .as_ref()
                    .ok_or_else(|| bad("host staging storage is absent".into()))?;
                let mut buffers = staging.buffers.borrow_mut();
                let src_stage = buffers.src_stages[source]
                    .as_mut()
                    .ok_or_else(|| bad("source host staging slot is absent".into()))?;
                Self::wait_if_pending(&mut src_stage.pinned[slot], &src_stage.events[slot])?;
                let q1 = context.copy_to_pinned(
                    &streams[source],
                    pref_a,
                    &mut src_stage.pinned[slot],
                    0,
                );
                if let Err(err) = q1 {
                    return src_stage.pinned[slot]
                        .synchronize_after_enqueue(&streams[source], Err(err));
                }
                let q2 = context.copy_to_pinned(
                    &streams[source],
                    pref_b,
                    &mut src_stage.pinned[slot],
                    b_off_bytes,
                );
                Self::record_after_enqueue(
                    &mut src_stage.pinned[slot],
                    &streams[source],
                    &src_stage.events[slot],
                    q2,
                )?;
                staged_sources.push((source, count_a, count_b, bytes_a, b_off_bytes, total_bytes));
            }
        }
        if staged_sources.is_empty() {
            return Ok(());
        }
        // Phase 2: wait source D2H events, copy pinned-to-pinned directly, and queue async H2D + publish_pair.
        let staging = self
            .host_staging
            .as_ref()
            .ok_or_else(|| bad("host staging storage is absent".into()))?;
        let mut buffers = staging.buffers.borrow_mut();
        let buffers = &mut *buffers;
        for (source, count_a, count_b, bytes_a, b_off_bytes, total_bytes) in staged_sources {
            let bytes_b = count_b * VALUE_BYTES;
            let src_stage = buffers.src_stages[source]
                .as_mut()
                .ok_or_else(|| bad("source host staging slot is absent".into()))?;
            src_stage.pinned[slot].wait(&src_stage.events[slot])?;
            for (owner, owner_ctx) in contexts.iter().enumerate() {
                if owner == source || self.routes[source][owner] != LinkTransport::HostStaged {
                    continue;
                }
                let dst = self.slot_address(owner, source, seq)?;
                let edge = buffers.dst_edges[source * cards + owner]
                    .as_mut()
                    .ok_or_else(|| bad("edge host staging slot is absent".into()))?;
                Self::wait_if_pending(&mut edge.pinned[slot], &edge.events[slot])?;
                src_stage.pinned[slot].copy_to(0, &mut edge.pinned[slot], 0, total_bytes)?;
                let stage_a = edge.devs[slot].range(0, bytes_a)?;
                let stage_b = edge.devs[slot].range(b_off_bytes, bytes_b)?;
                let q1 =
                    owner_ctx.copy_from_pinned(&streams[owner], &mut edge.pinned[slot], 0, stage_a);
                if let Err(err) = q1 {
                    return edge.pinned[slot].synchronize_after_enqueue(&streams[owner], Err(err));
                }
                let q2 = owner_ctx.copy_from_pinned(
                    &streams[owner],
                    &mut edge.pinned[slot],
                    b_off_bytes,
                    stage_b,
                );
                Self::record_after_enqueue(
                    &mut edge.pinned[slot],
                    &streams[owner],
                    &edge.events[slot],
                    q2,
                )?;
                let raw_a = owner_ctx.raw_range(&stage_a)?;
                let raw_b = owner_ctx.raw_range(&stage_b)?;
                owner_ctx.launch_on(&streams[owner], |stream| {
                    native::peer_ring::publish_pair(
                        stream,
                        raw_a,
                        count_a,
                        raw_b,
                        count_b,
                        dst,
                        seq,
                        f32_payload,
                    )
                })?;
            }
        }
        Ok(())
    }

    /// Queues one combined exchange over two independent per-device partial
    /// regions `(partials_a, partials_b)` under a single mailbox sequence,
    /// writing elementwise peer sums in ring order into `(outs_a, outs_b)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exchange_sum_pair(
        &self,
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        partials_a: &[DeviceRange<'_>],
        partials_b: &[DeviceRange<'_>],
        outs_a: &[DeviceRange<'_>],
        outs_b: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count_a: usize,
        count_b: usize,
        mode: RingMode,
    ) -> Result<(), EngError> {
        self.check_members(contexts, streams.len())?;
        if partials_a.len() != self.layout.cards
            || partials_b.len() != self.layout.cards
            || outs_a.len() != self.layout.cards
            || outs_b.len() != self.layout.cards
            || statuses.len() != self.layout.cards
        {
            return Err(bad(
                "paired partials, outs and statuses are one range per device".into(),
            ));
        }
        let total = Self::pair_payload_values(count_a, count_b).ok_or_else(|| {
            bad(format!(
                "invalid paired exchange counts ({count_a}, {count_b})"
            ))
        })?;
        check_exchange_count(self.layout, total, mode)?;
        let (seq, next) = self.take_seq()?;
        let bytes_a = count_a * VALUE_BYTES;
        let bytes_b = count_b * VALUE_BYTES;
        if partials_a
            .iter()
            .chain(outs_a)
            .any(|range| range.bytes() < bytes_a)
            || partials_b
                .iter()
                .chain(outs_b)
                .any(|range| range.bytes() < bytes_b)
            || statuses.iter().any(|range| range.bytes() < 4)
        {
            return Err(bad(
                "a paired exchange range is shorter than its payload".into()
            ));
        }
        let batch: Vec<(usize, DeviceRange<'_>, usize, DeviceRange<'_>, usize)> =
            (0..self.layout.cards)
                .map(|source| {
                    (
                        source,
                        partials_a[source],
                        count_a,
                        partials_b[source],
                        count_b,
                    )
                })
                .collect();
        self.publish_batch_pair(contexts, streams, &batch, seq, mode.f32_payload())?;
        for (owner, context) in contexts.iter().enumerate() {
            let out_a = context.raw_range(&outs_a[owner])?;
            let own_a = context.raw_range(&partials_a[owner])?;
            let out_b = context.raw_range(&outs_b[owner])?;
            let own_b = context.raw_range(&partials_b[owner])?;
            let word = context.raw_range(&statuses[owner])?;
            let mut slots = Vec::with_capacity(self.layout.cards - 1);
            for source in 0..self.layout.cards {
                if source != owner {
                    slots.push(self.slot_address(owner, source, seq)?);
                }
            }
            context.launch_on(&streams[owner], |stream| {
                native::peer_ring::wait_sum_pair(
                    stream,
                    out_a,
                    own_a,
                    count_a,
                    out_b,
                    own_b,
                    count_b,
                    &slots,
                    seq,
                    mode.f32_payload(),
                    TIMEOUT_CYCLES,
                    word,
                )
            })?;
        }
        self.next_seq.set(next);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_f32_exchange_does_not_extend_the_fp16_bound() {
        let layout = MailboxLayout::new(2, MAX_VALUES).expect("wide layout");
        assert!(check_exchange_count(layout, MAX_VALUES, RingMode::F32).is_ok());
        assert!(
            check_exchange_count(layout, native::peer_ring::MAX_F16_VALUES, RingMode::F16).is_ok()
        );
        assert!(
            check_exchange_count(layout, native::peer_ring::MAX_F16_VALUES + 1, RingMode::F16)
                .is_err()
        );
        assert!(check_exchange_count(layout, MAX_VALUES + 1, RingMode::F32).is_err());
        assert!(check_exchange_count(layout, 0, RingMode::F32).is_err());
    }

    #[test]
    fn the_layout_tiles_slots_by_source_then_parity() {
        let layout = MailboxLayout::new(3, 2048).expect("layout");
        assert_eq!(layout.slot_bytes(), 128 + 2048 * 4);
        assert_eq!(layout.total_bytes(), layout.slot_bytes() * 6);
        assert_eq!(layout.slot_offset(0, 1).expect("slot"), layout.slot_bytes());
        assert_eq!(layout.slot_offset(0, 2).expect("slot"), 0);
        assert_eq!(
            layout.slot_offset(2, 3).expect("slot"),
            layout.slot_bytes() * 5
        );
        // Consecutive sequences alternate slots for every source.
        for source in 0..3 {
            assert_ne!(
                layout.slot_offset(source, 7).expect("slot"),
                layout.slot_offset(source, 8).expect("slot")
            );
            assert_eq!(
                layout.slot_offset(source, 7).expect("slot"),
                layout.slot_offset(source, 9).expect("slot")
            );
        }
    }

    #[test]
    fn the_layout_refuses_bad_shapes() {
        assert!(MailboxLayout::new(0, 8).is_err());
        assert!(MailboxLayout::new(5, 8).is_err());
        assert!(MailboxLayout::new(2, 0).is_err());
        assert!(MailboxLayout::new(2, native::peer_ring::MAX_VALUES + 1).is_err());
        let layout = MailboxLayout::new(2, 8).expect("layout");
        assert!(layout.slot_offset(2, 1).is_err());
    }

    #[test]
    fn the_layout_aligns_every_slot_for_odd_capacities() {
        for capacity in [1, 2, 3, 5, 2049, native::peer_ring::MAX_VALUES - 1] {
            let layout = MailboxLayout::new(3, capacity).expect("layout");
            let unpadded = HEADER_BYTES + capacity * VALUE_BYTES;
            assert!(layout.slot_bytes() >= unpadded);
            assert!(layout.slot_bytes() - unpadded < 16);
            for source in 0..3 {
                for sequence in 1..=2 {
                    assert_eq!(layout.slot_offset(source, sequence).expect("slot") % 16, 0);
                }
            }
        }
    }

    #[test]
    fn pair_payload_values_keeps_eight_element_alignment() {
        assert_eq!(PeerRing::pair_payload_values(16_384, 2048), Some(18_432));
        assert_eq!(PeerRing::pair_payload_values(1, 5), Some(13));
        assert_eq!(PeerRing::pair_payload_values(17, 3), Some(27));
        assert_eq!(PeerRing::pair_payload_values(0, 1), None);
        assert_eq!(PeerRing::pair_payload_values(1, 0), None);
        let layout = MailboxLayout::new(2, 18_432).expect("combined MoE layout");
        assert!(check_exchange_count(layout, 18_432, RingMode::F32).is_ok());
        assert!(check_exchange_count(layout, 18_432, RingMode::F16).is_ok());
    }

    #[test]
    fn host_staged_admission_respects_authoritative_host_spare_and_overflow() {
        let _serialized = crate::family::mem::host_ledger::RESERVATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let staged_routes = uniform_routes(2, RingTransport::HostStaged);
        assert!(compute_host_staging_budget(&staged_routes, usize::MAX).is_err());
        let budget = compute_host_staging_budget(&staged_routes, 1 << 20).expect("2x 1 MiB stage");
        // 2 active sources * 2 slots + 2 active edges * 2 slots = 8 MiB pinned, 0 scratch.
        assert_eq!(budget.total_host_bytes, 8 << 20);

        // MemTotal = 16 GiB (os_floor = 4 GiB), MemAvailable = 4 GiB + 12 MiB -> ~12 MiB spare.
        // First 8 MiB reservation fits; second concurrent 8 MiB reservation fails; Drop restores room.
        let tight = crate::family::mem::HostFacts::from_meminfo(
            "test",
            "MemTotal: 16777216 kB\nMemAvailable: 4206592 kB\n",
            None,
        )
        .expect("tight meminfo");
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = Some(tight));
        let spare_before = crate::family::mem::entry_room_bytes("test").expect("spare before");
        assert!(((8 << 20)..(16 << 20)).contains(&spare_before));
        {
            let guard = crate::family::mem::HostReservation::acquire(
                budget.total_host_bytes,
                "peer ring host staging",
            )
            .expect("first 8 MiB reservation fits");
            let spare_while_held =
                crate::family::mem::entry_room_bytes("test").expect("spare while held");
            assert_eq!(spare_while_held, spare_before - (8 << 20));
            let err = crate::family::mem::HostReservation::acquire(
                budget.total_host_bytes,
                "peer ring host staging",
            )
            .expect_err("second concurrent 8 MiB reservation must refuse");
            assert!(matches!(err, EngError::MemoryPlan(_)), "{err:?}");
            drop(guard);
        }
        let spare_after_drop =
            crate::family::mem::entry_room_bytes("test").expect("spare after drop");
        assert_eq!(spare_after_drop, spare_before);
        let rebound = crate::family::mem::HostReservation::acquire(
            budget.total_host_bytes,
            "peer ring host staging",
        )
        .expect("room restored after drop");
        drop(rebound);
        crate::family::mem::FAKE_HOST.with(|slot| *slot.borrow_mut() = None);
    }

    #[test]
    fn mixed_route_budget_charges_only_host_staged_edges() {
        let p2p_routes = uniform_routes(3, RingTransport::DirectP2P);
        assert_eq!(
            compute_host_staging_budget(&p2p_routes, 65_536)
                .expect("p2p")
                .total_host_bytes,
            0
        );
        // 3 cards: cards 1 <-> 2 are DirectP2P; card 0 <-> 1,2 are HostStaged.
        let mixed = vec![
            vec![
                LinkTransport::LocalSelf,
                LinkTransport::HostStaged,
                LinkTransport::HostStaged,
            ],
            vec![
                LinkTransport::HostStaged,
                LinkTransport::LocalSelf,
                LinkTransport::DirectP2P,
            ],
            vec![
                LinkTransport::HostStaged,
                LinkTransport::DirectP2P,
                LinkTransport::LocalSelf,
            ],
        ];
        let mixed_budget = compute_host_staging_budget(&mixed, 4096).expect("mixed budget");
        assert_eq!(mixed_budget.active_sources, 3);
        assert_eq!(mixed_budget.active_edges, 4);
        assert_eq!(mixed_budget.pinned_bytes, (3 * 2 + 4 * 2) * 4096);
        assert_eq!(mixed_budget.total_host_bytes, (3 * 2 + 4 * 2) * 4096);
        assert!(validate_routes(3, &mixed).is_ok());
        let bad_diag = vec![
            vec![LinkTransport::DirectP2P, LinkTransport::HostStaged],
            vec![LinkTransport::HostStaged, LinkTransport::LocalSelf],
        ];
        assert!(validate_routes(2, &bad_diag).is_err());
        let bad_off_diag = vec![
            vec![LinkTransport::LocalSelf, LinkTransport::LocalSelf],
            vec![LinkTransport::HostStaged, LinkTransport::LocalSelf],
        ];
        assert!(validate_routes(2, &bad_off_diag).is_err());

        let asymmetric = vec![
            vec![LinkTransport::LocalSelf, LinkTransport::HostStaged],
            vec![LinkTransport::DirectP2P, LinkTransport::LocalSelf],
        ];
        let asym_budget = compute_host_staging_budget(&asymmetric, 4096).expect("asymmetric");
        assert_eq!(asym_budget.active_sources, 1);
        assert_eq!(asym_budget.active_edges, 1);
        assert_eq!(asym_budget.pinned_bytes, 4 * 4096);
        assert_eq!(asym_budget.total_host_bytes, 4 * 4096);

        let full_staged = uniform_routes(3, RingTransport::HostStaged);
        let full_budget = compute_host_staging_budget(&full_staged, 4096).expect("full staged");
        assert_eq!(full_budget.active_edges, 6);
        assert!(mixed_budget.total_host_bytes < full_budget.total_host_bytes);
    }

    #[test]
    fn high_sequence_parity_keeps_aligned_alternating_slots() {
        let layout = MailboxLayout::new(2, 2051).expect("odd wide layout");
        for source in 0..2 {
            let odd = layout.slot_offset(source, u32::MAX).expect("max seq");
            let even = layout.slot_offset(source, u32::MAX - 1).expect("max-1 seq");
            assert_ne!(odd, even);
            assert_eq!(odd, layout.slot_offset(source, 1).expect("seq 1"));
            assert_eq!(even, layout.slot_offset(source, 2).expect("seq 2"));
            assert_eq!(odd % 16, 0);
            assert_eq!(even % 16, 0);
        }
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use crate::family::project::cuda::served_admission;
    use crate::kernels::cuda::testkit::device_present;

    fn upload_f32(
        context: &CudaContext,
        stream: &DeviceStream,
        values: &[f32],
    ) -> Result<DeviceBuffer, EngError> {
        let buffer = context.allocate(values.len() * 4)?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        buffer.write_at(stream, 0, &bytes)?;
        Ok(buffer)
    }

    fn download_f32(
        buffer: &DeviceBuffer,
        stream: &DeviceStream,
        count: usize,
    ) -> Result<Vec<f32>, EngError> {
        let mut bytes = vec![0u8; count * 4];
        buffer.read_at(stream, 0, &mut bytes)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    fn status_of(buffer: &DeviceBuffer, stream: &DeviceStream) -> Result<u32, EngError> {
        Ok(download_f32(buffer, stream, 1)?[0].to_bits())
    }

    /// The whole buffer as one range: what the step-level callers pass for
    /// the ring operations that take arena slots (a `DeviceRange`).
    fn whole(buffer: &DeviceBuffer) -> DeviceRange<'_> {
        buffer.range(0, buffer.bytes()).expect("whole range")
    }

    /// Two contexts on the one physical device of this box: the mailbox
    /// addresses are ordinary allocations, so the whole protocol runs and
    /// only the PCIe hop is absent. A real peer pair needs a second card.
    #[test]
    fn two_contexts_exchange_a_sum_and_repeat_it() {
        if !device_present("two_contexts_exchange_a_sum_and_repeat_it") {
            return;
        }
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("context 0"),
            CudaContext::with_admission_on(0, &admission).expect("context 1"),
        ];
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        let ring = PeerRing::new(&contexts, 2048).expect("ring");
        let a: Vec<f32> = (0..2048).map(|i| (i as f32) * 0.25 - 100.0).collect();
        let b: Vec<f32> = (0..2048).map(|i| 50.0 - (i as f32) * 0.125).collect();
        let partials = [
            upload_f32(&contexts[0], &streams[0], &a).expect("partial 0"),
            upload_f32(&contexts[1], &streams[1], &b).expect("partial 1"),
        ];
        let outs = [
            contexts[0].allocate(2048 * 4).expect("out 0"),
            contexts[1].allocate(2048 * 4).expect("out 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        assert_eq!(ring.cards(), 2);
        for round in 0..3 {
            ring.exchange_sum(
                &contexts,
                &streams,
                &[whole(&partials[0]), whole(&partials[1])],
                &[whole(&outs[0]), whole(&outs[1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                2048,
                RingMode::F32,
            )
            .expect("exchange");
            for (index, stream) in streams.iter().enumerate() {
                stream.synchronize().expect("sync");
                assert_eq!(
                    status_of(&statuses[index], stream).expect("status"),
                    0,
                    "round {round} device {index}"
                );
                let got = download_f32(&outs[index], stream, 2048).expect("download");
                for (i, (&g, (&x, &y))) in got.iter().zip(a.iter().zip(&b)).enumerate() {
                    assert_eq!(g, x + y, "round {round} device {index} value {i}");
                }
            }
        }
    }

    /// The chunk-prefill transport probe: one 256x2048 f32 mixer-sum-sized
    /// exchange (the payload every layer of a 256-row chunk sums over the
    /// ring), on TWO PHYSICAL devices when the process sees them - the
    /// real PCIe hop - timed over repeats so the chunk design carries a
    /// measured per-exchange cost, not an estimate.
    #[test]
    #[ignore = "requires two physical peer-enabled CUDA devices"]
    fn chunk_sized_exchange_sums_on_a_physical_pair() {
        const NAME: &str = "chunk_sized_exchange_sums_on_a_physical_pair";
        assert!(device_present(NAME), "{NAME}: CUDA devices are required");
        let admission = served_admission();
        let devices: Vec<usize> = (0..2).collect();
        let mut contexts = Vec::new();
        for &device in &devices {
            if let Ok(context) = CudaContext::with_admission_on(device, &admission) {
                contexts.push(context);
            }
        }
        assert_eq!(contexts.len(), 2, "{NAME}: two CUDA devices are required");
        // The real pair needs the same peer-enable the serving start does;
        // without it the wait kernels fault reading a peer's mailbox.
        crate::kernels::cuda::peer::enable_peer_access(&devices).expect("peer access");
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        const ROWS: usize = 256;
        const HIDDEN: usize = 2048;
        let values = ROWS * HIDDEN;
        let ring = PeerRing::new(&contexts, values).expect("ring at chunk payload");
        let partials: Vec<Vec<f32>> = (0..2)
            .map(|card| {
                (0..values)
                    .map(|i| (card as f32) + (i % 977) as f32 * 0.5)
                    .collect()
            })
            .collect();
        let uploaded = [
            upload_f32(&contexts[0], &streams[0], &partials[0]).expect("partial 0"),
            upload_f32(&contexts[1], &streams[1], &partials[1]).expect("partial 1"),
        ];
        let outs = [
            contexts[0].allocate(values * 4).expect("out 0"),
            contexts[1].allocate(values * 4).expect("out 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        // Correctness first, then the timed repeats.
        ring.exchange_sum(
            &contexts,
            &streams,
            &[whole(&uploaded[0]), whole(&uploaded[1])],
            &[whole(&outs[0]), whole(&outs[1])],
            &[whole(&statuses[0]), whole(&statuses[1])],
            values,
            RingMode::F32,
        )
        .expect("exchange");
        for index in 0..2 {
            streams[index].synchronize().expect("sync");
            assert_eq!(
                status_of(&statuses[index], &streams[index]).expect("status"),
                0
            );
            let got = download_f32(&outs[index], &streams[index], values).expect("download");
            for (i, &g) in got.iter().enumerate() {
                assert_eq!(
                    g,
                    partials[0][i] + partials[1][i],
                    "device {index} value {i}"
                );
            }
        }
        let repeats = 40u32;
        let began = std::time::Instant::now();
        for _ in 0..repeats {
            ring.exchange_sum(
                &contexts,
                &streams,
                &[whole(&uploaded[0]), whole(&uploaded[1])],
                &[whole(&outs[0]), whole(&outs[1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                values,
                RingMode::F32,
            )
            .expect("exchange");
        }
        for stream in &streams {
            stream.synchronize().expect("sync");
        }
        let per = began.elapsed().as_secs_f64() / repeats as f64;
        println!(
            "{NAME}: {ROWS}x{HIDDEN} f32 ({:.2} MB payload) exchange_sum: {per}*1e3 = {:.3} ms              per exchange; a 40-layer chunk pays 80 sums = {:.1} ms",
            values as f64 * 4.0 / 1e6,
            per * 1e3,
            per * 1e3 * 80.0,
        );
    }

    /// Exercise the widened f32 limit and both parity slots on physical peers.
    /// Different values per round expose a stale-slot read; the outputs are
    /// checked in full on both cards after all exchanges have been queued.
    #[test]
    #[ignore = "requires two physical peer-enabled CUDA devices"]
    fn wide_f32_exchanges_reuse_slots_on_physical_peers() {
        const NAME: &str = "wide_f32_exchanges_reuse_slots_on_physical_peers";
        const N: usize = MAX_VALUES;
        const ROUNDS: usize = 3;
        assert!(device_present(NAME), "{NAME}: CUDA devices are required");
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("context 0"),
            CudaContext::with_admission_on(1, &admission).expect("context 1"),
        ];
        crate::kernels::cuda::peer::enable_peer_access(&[0, 1]).expect("peer access");
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        let ring = PeerRing::new(&contexts, N).expect("wide ring");
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        let inputs: Vec<[DeviceBuffer; 2]> = (0..ROUNDS)
            .map(|round| {
                let value = (round + 1) as f32;
                [
                    upload_f32(&contexts[0], &streams[0], &vec![value; N]).expect("input 0"),
                    upload_f32(&contexts[1], &streams[1], &vec![value * 10.0; N]).expect("input 1"),
                ]
            })
            .collect();
        let outputs: Vec<[DeviceBuffer; 2]> = (0..ROUNDS)
            .map(|_| {
                [
                    contexts[0].allocate(N * 4).expect("output 0"),
                    contexts[1].allocate(N * 4).expect("output 1"),
                ]
            })
            .collect();
        for round in 0..ROUNDS {
            ring.exchange_sum(
                &contexts,
                &streams,
                &[whole(&inputs[round][0]), whole(&inputs[round][1])],
                &[whole(&outputs[round][0]), whole(&outputs[round][1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                N,
                RingMode::F32,
            )
            .expect("queue wide exchange");
        }
        for (round, outputs_round) in outputs.iter().enumerate() {
            for card in 0..2 {
                let got = download_f32(&outputs_round[card], &streams[card], N).expect("output");
                let expected = (round + 1) as f32 * 11.0;
                assert!(
                    got.iter().all(|&value| value == expected),
                    "round {round}, card {card}: stale or incorrect output"
                );
            }
        }
        for card in 0..2 {
            assert_eq!(
                status_of(&statuses[card], &streams[card]).expect("status"),
                0
            );
        }
    }

    #[test]
    #[ignore = "requires two physical peer-enabled CUDA devices"]
    fn odd_capacity_exchanges_on_physical_peers() {
        const NAME: &str = "odd_capacity_exchanges_on_physical_peers";
        const N: usize = 2049;
        assert!(device_present(NAME), "{NAME}: CUDA devices are required");
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("context 0"),
            CudaContext::with_admission_on(1, &admission).expect("context 1"),
        ];
        crate::kernels::cuda::peer::enable_peer_access(&[0, 1]).expect("peer access");
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        let ring = PeerRing::new(&contexts, N).expect("odd-capacity ring");
        let partials = [
            upload_f32(&contexts[0], &streams[0], &[1.5; N]).expect("partial 0"),
            upload_f32(&contexts[1], &streams[1], &[-0.25; N]).expect("partial 1"),
        ];
        let outs = [
            contexts[0].allocate(N * 4).expect("out 0"),
            contexts[1].allocate(N * 4).expect("out 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        // Three rounds exercise both parity slots and reuse the first slot.
        for mode in [RingMode::F16, RingMode::F32, RingMode::F32] {
            ring.exchange_sum(
                &contexts,
                &streams,
                &[whole(&partials[0]), whole(&partials[1])],
                &[whole(&outs[0]), whole(&outs[1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                N,
                mode,
            )
            .expect("exchange");
            for (index, stream) in streams.iter().enumerate() {
                stream.synchronize().expect("sync");
                assert_eq!(status_of(&statuses[index], stream).expect("status"), 0);
                assert_eq!(
                    download_f32(&outs[index], stream, N).expect("sum"),
                    vec![1.25; N]
                );
            }
        }
    }

    #[test]
    fn a_reset_ring_exchanges_again_from_sequence_one() {
        if !device_present("a_reset_ring_exchanges_again_from_sequence_one") {
            return;
        }
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("context 0"),
            CudaContext::with_admission_on(0, &admission).expect("context 1"),
        ];
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        let ring = PeerRing::new(&contexts, 4).expect("ring");
        let partials = [
            upload_f32(&contexts[0], &streams[0], &[1.0, 2.0, 3.0, 4.0]).expect("partial 0"),
            upload_f32(&contexts[1], &streams[1], &[10.0, 20.0, 30.0, 40.0]).expect("partial 1"),
        ];
        let outs = [
            contexts[0].allocate(16).expect("out 0"),
            contexts[1].allocate(16).expect("out 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        let exchange = |ring: &PeerRing| {
            ring.exchange_sum(
                &contexts,
                &streams,
                &[whole(&partials[0]), whole(&partials[1])],
                &[whole(&outs[0]), whole(&outs[1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                4,
                RingMode::F32,
            )
            .expect("exchange");
            for stream in &streams {
                stream.synchronize().expect("sync");
            }
            download_f32(&outs[0], &streams[0], 4).expect("download")
        };
        assert_eq!(exchange(&ring), [11.0, 22.0, 33.0, 44.0]);
        ring.reset(&contexts, &streams).expect("reset");
        assert_eq!(exchange(&ring), [11.0, 22.0, 33.0, 44.0]);
    }

    #[test]
    fn the_fp16_exchange_sums_within_half_precision_and_flags_overflow() {
        if !device_present("the_fp16_exchange_sums_within_half_precision_and_flags_overflow") {
            return;
        }
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("context 0"),
            CudaContext::with_admission_on(0, &admission).expect("context 1"),
        ];
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        let ring = PeerRing::new(&contexts, 16).expect("ring");
        // Device 1 publishes 70000.0, outside fp16: device 0 must see the
        // overflow status bit; device 1 sums only device 0's in-range row.
        let a = [1.5f32; 16];
        let mut b = [2.25f32; 16];
        b[3] = 70_000.0;
        let partials = [
            upload_f32(&contexts[0], &streams[0], &a).expect("partial 0"),
            upload_f32(&contexts[1], &streams[1], &b).expect("partial 1"),
        ];
        let outs = [
            contexts[0].allocate(16 * 4).expect("out 0"),
            contexts[1].allocate(16 * 4).expect("out 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        ring.exchange_sum(
            &contexts,
            &streams,
            &[whole(&partials[0]), whole(&partials[1])],
            &[whole(&outs[0]), whole(&outs[1])],
            &[whole(&statuses[0]), whole(&statuses[1])],
            16,
            RingMode::F16,
        )
        .expect("exchange");
        for stream in &streams {
            stream.synchronize().expect("sync");
        }
        assert_eq!(
            status_of(&statuses[0], &streams[0]).expect("status 0"),
            native::peer_ring::STATUS_OVERFLOW
        );
        assert_eq!(status_of(&statuses[1], &streams[1]).expect("status 1"), 0);
        let got = download_f32(&outs[1], &streams[1], 16).expect("download");
        assert_eq!(got[0], 3.75);
        assert_eq!(got[3], 70_000.0 + 1.5);
    }

    #[test]
    fn large_f32_exchange_clears_an_earlier_fp16_overflow_in_the_reused_slot() {
        if !device_present("large_f32_exchange_clears_an_earlier_fp16_overflow_in_the_reused_slot")
        {
            return;
        }
        let (contexts, streams, ring) = two_context_ring(2049);
        assert_large_f32_exchange_clears_overflow(contexts, streams, ring);
    }

    #[test]
    #[ignore = "requires two physical peer-enabled CUDA devices"]
    fn physical_pair_clears_fp16_overflow_when_a_large_f32_slot_is_reused() {
        const NAME: &str = "physical_pair_clears_fp16_overflow_when_a_large_f32_slot_is_reused";
        assert!(device_present(NAME), "{NAME}: CUDA devices are required");
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("context 0"),
            CudaContext::with_admission_on(1, &admission).expect("context 1"),
        ];
        crate::kernels::cuda::peer::enable_peer_access(&[0, 1]).expect("peer access");
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        let ring = PeerRing::new(&contexts, 2049).expect("ring");
        assert_large_f32_exchange_clears_overflow(contexts, streams, ring);
    }

    fn assert_large_f32_exchange_clears_overflow(
        contexts: [CudaContext; 2],
        streams: [DeviceStream; 2],
        ring: PeerRing,
    ) {
        const N: usize = 2049;
        let a = vec![1.5f32; N];
        let b = vec![2.25f32; N];
        let mut overflow = b.clone();
        overflow[N - 1] = 70_000.0;
        let safe = [
            upload_f32(&contexts[0], &streams[0], &a).expect("partial 0"),
            upload_f32(&contexts[1], &streams[1], &b).expect("partial 1"),
        ];
        let overflowing = [
            upload_f32(&contexts[0], &streams[0], &a).expect("overflow partial 0"),
            upload_f32(&contexts[1], &streams[1], &overflow).expect("overflow partial 1"),
        ];
        let outs = [
            contexts[0].allocate(N * 4).expect("out 0"),
            contexts[1].allocate(N * 4).expect("out 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];

        // Sequences 1 and 3 use the same slot. Sequence 1 leaves an FP16
        // overflow flag there; the large FP32 publish must replace it.
        for round in 0..3 {
            for index in 0..2 {
                statuses[index]
                    .write_at(&streams[index], 0, &0u32.to_le_bytes())
                    .expect("clear status");
            }
            let (partials, mode) = if round == 0 {
                (&overflowing, RingMode::F16)
            } else {
                (&safe, RingMode::F32)
            };
            ring.exchange_sum(
                &contexts,
                &streams,
                &[whole(&partials[0]), whole(&partials[1])],
                &[whole(&outs[0]), whole(&outs[1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                N,
                mode,
            )
            .expect("exchange");
            for (index, stream) in streams.iter().enumerate() {
                stream.synchronize().expect("sync");
                let expected = if round == 0 && index == 0 {
                    STATUS_OVERFLOW
                } else {
                    0
                };
                assert_eq!(
                    status_of(&statuses[index], stream).expect("status"),
                    expected
                );
                if round > 0 {
                    assert_eq!(
                        download_f32(&outs[index], stream, N).expect("sum"),
                        vec![3.75; N]
                    );
                }
            }
        }
    }

    fn two_context_ring(max_values: usize) -> ([CudaContext; 2], [DeviceStream; 2], PeerRing) {
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("context 0"),
            CudaContext::with_admission_on(0, &admission).expect("context 1"),
        ];
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        let ring = PeerRing::new(&contexts, max_values).expect("ring");
        (contexts, streams, ring)
    }

    #[test]
    fn a_broadcast_lands_bit_exact_on_every_device() {
        if !device_present("a_broadcast_lands_bit_exact_on_every_device") {
            return;
        }
        let (contexts, streams, ring) = two_context_ring(64);
        // Router-shaped payload: top-8 (id, weight) pairs, ids bit-cast.
        let mut picks = [0f32; 16];
        for i in 0..8 {
            picks[2 * i] = f32::from_bits(100 + i as u32 * 37);
            picks[2 * i + 1] = 0.125 * (i as f32 + 1.0);
        }
        let src = upload_f32(&contexts[1], &streams[1], &picks).expect("src");
        let outs = [
            upload_f32(&contexts[0], &streams[0], &[-9.0; 16]).expect("out 0"),
            upload_f32(&contexts[1], &streams[1], &[-9.0; 16]).expect("out 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        // Interleave with a sum exchange: both operations share one sequence.
        let partials = [
            upload_f32(&contexts[0], &streams[0], &[1.0; 16]).expect("partial 0"),
            upload_f32(&contexts[1], &streams[1], &[2.0; 16]).expect("partial 1"),
        ];
        let sums = [
            contexts[0].allocate(64).expect("sum 0"),
            contexts[1].allocate(64).expect("sum 1"),
        ];
        ring.exchange_sum(
            &contexts,
            &streams,
            &[whole(&partials[0]), whole(&partials[1])],
            &[whole(&sums[0]), whole(&sums[1])],
            &[whole(&statuses[0]), whole(&statuses[1])],
            16,
            RingMode::F32,
        )
        .expect("exchange");
        ring.broadcast(
            &contexts,
            &streams,
            1,
            whole(&src),
            &[whole(&outs[0]), whole(&outs[1])],
            &[whole(&statuses[0]), whole(&statuses[1])],
            16,
        )
        .expect("broadcast");
        ring.exchange_sum(
            &contexts,
            &streams,
            &[whole(&partials[0]), whole(&partials[1])],
            &[whole(&sums[0]), whole(&sums[1])],
            &[whole(&statuses[0]), whole(&statuses[1])],
            16,
            RingMode::F32,
        )
        .expect("exchange after broadcast");
        for (index, stream) in streams.iter().enumerate() {
            stream.synchronize().expect("sync");
            assert_eq!(status_of(&statuses[index], stream).expect("status"), 0);
            let got = download_f32(&outs[index], stream, 16).expect("download picks");
            for (g, w) in got.iter().zip(&picks) {
                assert_eq!(g.to_bits(), w.to_bits(), "device {index}");
            }
            assert_eq!(
                download_f32(&sums[index], stream, 16).expect("download sum"),
                [3.0; 16],
                "device {index}"
            );
        }
    }

    #[test]
    fn an_all_gather_row_replicates_the_full_row_on_every_device() {
        if !device_present("an_all_gather_row_replicates_the_full_row_on_every_device") {
            return;
        }
        let (contexts, streams, ring) = two_context_ring(512);
        // Uneven KV-row slices: 192 values from device 0, 320 from device 1.
        let full: Vec<f32> = (0..512).map(|i| i as f32 * -0.5).collect();
        let parts = [
            upload_f32(&contexts[0], &streams[0], &full[0..192]).expect("part 0"),
            upload_f32(&contexts[1], &streams[1], &full[192..512]).expect("part 1"),
        ];
        let outs = [
            upload_f32(&contexts[0], &streams[0], &[777.0; 512]).expect("out 0"),
            upload_f32(&contexts[1], &streams[1], &[777.0; 512]).expect("out 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        ring.all_gather_row(
            &contexts,
            &streams,
            &[whole(&parts[0]), whole(&parts[1])],
            &[whole(&outs[0]), whole(&outs[1])],
            &[whole(&statuses[0]), whole(&statuses[1])],
            &[0..192, 192..512],
            512,
        )
        .expect("gather");
        for (index, stream) in streams.iter().enumerate() {
            stream.synchronize().expect("sync");
            assert_eq!(status_of(&statuses[index], stream).expect("status"), 0);
            assert_eq!(
                download_f32(&outs[index], stream, 512).expect("download"),
                full,
                "device {index}"
            );
        }
        // Ranges that do not tile refuse before any launch.
        assert!(
            ring.all_gather_row(
                &contexts,
                &streams,
                &[whole(&parts[0]), whole(&parts[1])],
                &[whole(&outs[0]), whole(&outs[1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                &[0..192, 200..512],
                512,
            )
            .is_err()
        );
    }

    #[test]
    fn a_wait_with_no_publisher_times_out_in_the_status_word() {
        if !device_present("a_wait_with_no_publisher_times_out_in_the_status_word") {
            return;
        }
        let admission = served_admission();
        let context = CudaContext::with_admission_on(0, &admission).expect("context");
        let stream = context.stream().expect("stream");
        let own = upload_f32(&context, &stream, &[1.0, 2.0, 3.0, 4.0]).expect("own");
        let out = upload_f32(&context, &stream, &[-1.0; 4]).expect("out");
        let status = upload_f32(&context, &stream, &[0.0]).expect("status");
        let mailbox = context.allocate(HEADER_BYTES + 16).expect("mailbox");
        let zeros = vec![0u8; HEADER_BYTES + 16];
        mailbox.write_at(&stream, 0, &zeros).expect("zero mailbox");
        let slot = context.owned(&mailbox).expect("owned").address();
        let out_range = context
            .raw_range(&out.range(0, 16).expect("out range"))
            .expect("raw out");
        let own_range = context
            .raw_range(&own.range(0, 16).expect("own range"))
            .expect("raw own");
        let word_range = context
            .raw_range(&status.range(0, 4).expect("word range"))
            .expect("raw word");
        context
            .launch_on(&stream, |stream_raw| {
                native::peer_ring::wait_sum(
                    stream_raw,
                    out_range,
                    own_range,
                    &[slot],
                    4,
                    1,
                    true,
                    1_000_000,
                    word_range,
                )
            })
            .expect("launch wait");
        stream.synchronize().expect("sync");
        assert_eq!(
            status_of(&status, &stream).expect("status"),
            native::peer_ring::STATUS_TIMEOUT
        );
        assert_eq!(download_f32(&out, &stream, 4).expect("out"), [-1.0; 4]);
    }

    #[test]
    fn large_waits_with_no_publisher_report_timeout_and_leave_output_unchanged() {
        if !device_present("large_waits_with_no_publisher_report_timeout") {
            return;
        }
        const N: usize = 65_536;
        let admission = served_admission();
        let context = CudaContext::with_admission_on(0, &admission).expect("context");
        let stream = context.stream().expect("stream");
        let own = upload_f32(&context, &stream, &vec![1.0; N]).expect("own");
        let out = upload_f32(&context, &stream, &vec![-1.0; N]).expect("out");
        let status = upload_f32(&context, &stream, &[0.0]).expect("status");
        let mailbox = context.allocate(HEADER_BYTES + N * 4).expect("mailbox");
        mailbox
            .write_at(&stream, 0, &vec![0u8; HEADER_BYTES + N * 4])
            .expect("zero mailbox");
        let slot = context.owned(&mailbox).expect("owned").address();
        let out_range = context.raw_range(&whole(&out)).expect("raw out");
        let own_range = context.raw_range(&whole(&own)).expect("raw own");
        let word = context.raw_range(&whole(&status)).expect("raw status");

        // With the option on, all three cases launch multiple waiting blocks.
        // Every block must time out without writing any portion of the output.
        for mode in 0..3 {
            status
                .write_at(&stream, 0, &0u32.to_le_bytes())
                .expect("clear status");
            context
                .launch_on(&stream, |raw_stream| match mode {
                    0 | 1 => native::peer_ring::wait_sum(
                        raw_stream,
                        out_range,
                        own_range,
                        &[slot],
                        N,
                        1,
                        mode == 0,
                        1_000_000,
                        word,
                    ),
                    _ => native::peer_ring::wait_copy(
                        raw_stream, out_range, slot, N, 1, 1_000_000, word,
                    ),
                })
                .expect("launch wait");
            stream.synchronize().expect("sync");
            assert_eq!(
                status_of(&status, &stream).expect("status"),
                native::peer_ring::STATUS_TIMEOUT,
                "mode {mode}"
            );
            assert_eq!(download_f32(&out, &stream, N).expect("out"), vec![-1.0; N]);
        }
    }

    #[test]
    #[ignore = "requires two physical peer-enabled CUDA devices"]
    fn physical_pair_chains_large_exchanges_without_host_synchronization() {
        const NAME: &str = "physical_pair_chains_large_exchanges_without_host_synchronization";
        const N: usize = 256 * 2048;
        const ROUNDS: usize = 16;
        assert!(device_present(NAME), "{NAME}: CUDA devices are required");
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("context 0"),
            CudaContext::with_admission_on(1, &admission).expect("context 1"),
        ];
        crate::kernels::cuda::peer::enable_peer_access(&[0, 1]).expect("peer access");
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        let ring = PeerRing::new(&contexts, N).expect("ring");
        let a: Vec<f32> = (0..N).map(|i| (i % 101) as f32 - 50.0).collect();
        let b: Vec<f32> = (0..N).map(|i| (i % 97) as f32 * 0.5 + 1.0).collect();
        let partials = [
            upload_f32(&contexts[0], &streams[0], &a).expect("partial 0"),
            upload_f32(&contexts[1], &streams[1], &b).expect("partial 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        let outs: Vec<[DeviceBuffer; 2]> = (0..ROUNDS)
            .map(|_| {
                [
                    contexts[0].allocate(N * 4).expect("out 0"),
                    contexts[1].allocate(N * 4).expect("out 1"),
                ]
            })
            .collect();
        for round in 0..ROUNDS {
            let input = if round == 0 {
                &partials
            } else {
                &outs[round - 1]
            };
            ring.exchange_sum(
                &contexts,
                &streams,
                &[whole(&input[0]), whole(&input[1])],
                &[whole(&outs[round][0]), whole(&outs[round][1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                N,
                RingMode::F32,
            )
            .expect("queue exchange");
        }
        // No host wait is issued until every exchange has been queued.
        for (round, pair) in outs.iter().enumerate() {
            let scale = (1u32 << round) as f32;
            for (card, buffer) in pair.iter().enumerate() {
                let got = download_f32(buffer, &streams[card], N).expect("download");
                for (i, &value) in got.iter().enumerate() {
                    assert_eq!(
                        value,
                        (a[i] + b[i]) * scale,
                        "round {round}, card {card}, value {i}"
                    );
                }
            }
        }
        for (card, stream) in streams.iter().enumerate() {
            assert_eq!(
                status_of(&statuses[card], stream).expect("status"),
                0,
                "card {card}"
            );
        }
    }

    /// The coordinator invariant, pinned: ONE stream per card, all ring work
    /// in exchange order, and NO host synchronization between exchanges.
    /// Each round's PARTIAL is the previous round's `wait_sum` OUTPUT on the
    /// same stream, so a publish that could overtake its stream's wait, or a
    /// wait that could sum a slot before the peer's publish landed, shows up
    /// as a wrong value: the peer's round-R publish reads a buffer the peer's
    /// round-(R-1) wait wrote on that same stream. Sixteen rounds queue
    /// back-to-back on both cards; verification happens once at the end.
    /// Round R's expected row is 2^(R-1) * (a + b): exact in f32, the scaling
    /// is a power of two.
    ///
    /// Receipt limit: both contexts sit on the ONE physical device of this
    /// box, so this pins local stream sequencing and the mailbox protocol,
    /// not the PCIe hop or peer visibility of a real card pair.
    #[test]
    fn chained_exchanges_keep_producer_and_consumer_order_without_host_syncs() {
        if !device_present("chained_exchanges_keep_producer_and_consumer_order") {
            return;
        }
        let (contexts, streams, ring) = two_context_ring(64);
        let n = 64usize;
        let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 8.0).collect();
        let b: Vec<f32> = (0..n).map(|i| 16.0 - i as f32 * 0.25).collect();
        // Round 0's partials are preloaded; every later round's partial is a
        // previous round's out, so no host write joins the queue phase.
        let partials = [
            upload_f32(&contexts[0], &streams[0], &a).expect("partial 0"),
            upload_f32(&contexts[1], &streams[1], &b).expect("partial 1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
        ];
        let rounds = 16usize;
        let outs: Vec<[DeviceBuffer; 2]> = (0..rounds)
            .map(|_| {
                [
                    contexts[0].allocate(n * 4).expect("out 0"),
                    contexts[1].allocate(n * 4).expect("out 1"),
                ]
            })
            .collect();
        let exchange = |partial: &[DeviceRange<'_>; 2], out: &[DeviceRange<'_>; 2]| {
            ring.exchange_sum(
                &contexts,
                &streams,
                partial,
                out,
                &[whole(&statuses[0]), whole(&statuses[1])],
                n,
                RingMode::F32,
            )
        };
        exchange(
            &[whole(&partials[0]), whole(&partials[1])],
            &[whole(&outs[0][0]), whole(&outs[0][1])],
        )
        .expect("round 0");
        for round in 1..rounds {
            exchange(
                &[whole(&outs[round - 1][0]), whole(&outs[round - 1][1])],
                &[whole(&outs[round][0]), whole(&outs[round][1])],
            )
            .expect("chained round");
        }
        let mut want = a.iter().zip(&b).map(|(&x, &y)| x + y).collect::<Vec<_>>();
        for (round, pair) in outs.iter().enumerate() {
            for (card, buffer) in pair.iter().enumerate() {
                let got = download_f32(buffer, &streams[card], n).expect("download");
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(g, w, "round {round} card {card} value {i}");
                }
            }
            if round + 1 < rounds {
                for w in &mut want {
                    *w += *w;
                }
            }
        }
        for (card, stream) in streams.iter().enumerate() {
            assert_eq!(
                status_of(&statuses[card], stream).expect("status"),
                0,
                "card {card}: every chained exchange succeeded"
            );
        }
    }

    #[test]
    fn odd_tail_and_wraparound_exchanges_preserve_exact_parity() {
        if !device_present("odd_tail_and_wraparound_exchanges_preserve_exact_parity") {
            return;
        }
        const MAX_N: usize = 2051;
        let (contexts, streams, ring) = two_context_ring(MAX_N);
        let counts = [1usize, 2, 3, 4, 5, 7, 15, 17, 63, 2049, 2051];
        let mut seq_calls = 0usize;
        for &n in &counts {
            let a: Vec<f32> = (0..n).map(|i| ((i % 29) as f32) * 0.25 - 3.5).collect();
            let b: Vec<f32> = (0..n).map(|i| 11.0 - ((i % 17) as f32) * 0.5).collect();
            let partials = [
                upload_f32(&contexts[0], &streams[0], &a).expect("partial 0"),
                upload_f32(&contexts[1], &streams[1], &b).expect("partial 1"),
            ];
            let outs = [
                contexts[0].allocate(n * 4).expect("out 0"),
                contexts[1].allocate(n * 4).expect("out 1"),
            ];
            let statuses = [
                upload_f32(&contexts[0], &streams[0], &[0.0]).expect("status 0"),
                upload_f32(&contexts[1], &streams[1], &[0.0]).expect("status 1"),
            ];
            for mode in [RingMode::F32, RingMode::F16] {
                ring.exchange_sum(
                    &contexts,
                    &streams,
                    &[whole(&partials[0]), whole(&partials[1])],
                    &[whole(&outs[0]), whole(&outs[1])],
                    &[whole(&statuses[0]), whole(&statuses[1])],
                    n,
                    mode,
                )
                .expect("odd-tail exchange");
                seq_calls += 1;
                for (card, stream) in streams.iter().enumerate() {
                    stream.synchronize().expect("sync");
                    assert_eq!(status_of(&statuses[card], stream).expect("status"), 0);
                    let got = download_f32(&outs[card], stream, n).expect("download");
                    for (i, (&g, (&x, &y))) in got.iter().zip(a.iter().zip(&b)).enumerate() {
                        assert_eq!(g, x + y, "mode {mode:?} count {n} card {card} idx {i}");
                    }
                }
            }
            let bcast_outs = [
                contexts[0].allocate(n * 4).expect("bcast 0"),
                contexts[1].allocate(n * 4).expect("bcast 1"),
            ];
            ring.broadcast(
                &contexts,
                &streams,
                0,
                whole(&partials[0]),
                &[whole(&bcast_outs[0]), whole(&bcast_outs[1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                n,
            )
            .expect("odd-tail broadcast");
            seq_calls += 1;
            for (card, stream) in streams.iter().enumerate() {
                stream.synchronize().expect("sync");
                assert_eq!(status_of(&statuses[card], stream).expect("status"), 0);
                let got = download_f32(&bcast_outs[card], stream, n).expect("download");
                assert_eq!(got, a, "broadcast count {n} card {card}");
            }
        }
        assert!(seq_calls > 25, "must cycle slot parity across many rounds");
        // Verify sequence exhaustion refuses without advancing and reset recovers.
        ring.next_seq.set(u32::MAX);
        let p0 = upload_f32(&contexts[0], &streams[0], &[1.0]).expect("p0");
        let p1 = upload_f32(&contexts[1], &streams[1], &[2.0]).expect("p1");
        let o0 = contexts[0].allocate(4).expect("o0");
        let o1 = contexts[1].allocate(4).expect("o1");
        let s0 = upload_f32(&contexts[0], &streams[0], &[0.0]).expect("s0");
        let s1 = upload_f32(&contexts[1], &streams[1], &[0.0]).expect("s1");
        assert!(
            ring.exchange_sum(
                &contexts,
                &streams,
                &[whole(&p0), whole(&p1)],
                &[whole(&o0), whole(&o1)],
                &[whole(&s0), whole(&s1)],
                1,
                RingMode::F32,
            )
            .is_err()
        );
        ring.reset(&contexts, &streams)
            .expect("reset after exhaustion");
        ring.exchange_sum(
            &contexts,
            &streams,
            &[whole(&p0), whole(&p1)],
            &[whole(&o0), whole(&o1)],
            &[whole(&s0), whole(&s1)],
            1,
            RingMode::F32,
        )
        .expect("exchange after reset");
        for (card, (stream, out)) in streams.iter().zip([&o0, &o1]).enumerate() {
            stream.synchronize().expect("sync");
            assert_eq!(status_of([&s0, &s1][card], stream).expect("status"), 0);
            assert_eq!(download_f32(out, stream, 1).expect("out"), vec![3.0]);
        }
    }

    #[test]
    fn concurrent_independent_rings_exchange_without_interference() {
        if !device_present("concurrent_independent_rings_exchange_without_interference") {
            return;
        }
        const N: usize = 2051;
        let (contexts_a, streams_a, ring_a) = two_context_ring(N);
        let (contexts_b, streams_b, ring_b) = two_context_ring(N);
        let a0: Vec<f32> = (0..N).map(|i| i as f32 * 0.5).collect();
        let a1: Vec<f32> = (0..N).map(|i| 100.0 - i as f32 * 0.25).collect();
        let b0: Vec<f32> = (0..N).map(|i| -(i as f32) * 0.125).collect();
        let b1: Vec<f32> = (0..N).map(|i| (i % 19) as f32 + 1.5).collect();
        let pa = [
            upload_f32(&contexts_a[0], &streams_a[0], &a0).expect("pa0"),
            upload_f32(&contexts_a[1], &streams_a[1], &a1).expect("pa1"),
        ];
        let pb = [
            upload_f32(&contexts_b[0], &streams_b[0], &b0).expect("pb0"),
            upload_f32(&contexts_b[1], &streams_b[1], &b1).expect("pb1"),
        ];
        let oa = [
            contexts_a[0].allocate(N * 4).expect("oa0"),
            contexts_a[1].allocate(N * 4).expect("oa1"),
        ];
        let ob = [
            contexts_b[0].allocate(N * 4).expect("ob0"),
            contexts_b[1].allocate(N * 4).expect("ob1"),
        ];
        let sa = [
            upload_f32(&contexts_a[0], &streams_a[0], &[0.0]).expect("sa0"),
            upload_f32(&contexts_a[1], &streams_a[1], &[0.0]).expect("sa1"),
        ];
        let sb = [
            upload_f32(&contexts_b[0], &streams_b[0], &[0.0]).expect("sb0"),
            upload_f32(&contexts_b[1], &streams_b[1], &[0.0]).expect("sb1"),
        ];
        ring_a
            .exchange_sum(
                &contexts_a,
                &streams_a,
                &[whole(&pa[0]), whole(&pa[1])],
                &[whole(&oa[0]), whole(&oa[1])],
                &[whole(&sa[0]), whole(&sa[1])],
                N,
                RingMode::F32,
            )
            .expect("ring_a");
        ring_b
            .exchange_sum(
                &contexts_b,
                &streams_b,
                &[whole(&pb[0]), whole(&pb[1])],
                &[whole(&ob[0]), whole(&ob[1])],
                &[whole(&sb[0]), whole(&sb[1])],
                N,
                RingMode::F32,
            )
            .expect("ring_b");
        for card in 0..2 {
            streams_a[card].synchronize().expect("sync a");
            streams_b[card].synchronize().expect("sync b");
            assert_eq!(status_of(&sa[card], &streams_a[card]).expect("sa"), 0);
            assert_eq!(status_of(&sb[card], &streams_b[card]).expect("sb"), 0);
            let got_a = download_f32(&oa[card], &streams_a[card], N).expect("got_a");
            let got_b = download_f32(&ob[card], &streams_b[card], N).expect("got_b");
            for i in 0..N {
                assert_eq!(got_a[i], a0[i] + a1[i], "ring_a card {card} idx {i}");
                assert_eq!(got_b[i], b0[i] + b1[i], "ring_b card {card} idx {i}");
            }
        }
    }

    #[test]
    fn combined_pair_exchange_matches_split_f32_and_f16_and_uses_one_sequence() {
        if !device_present("combined_pair_exchange_matches_split_f32_and_f16_and_uses_one_sequence")
        {
            return;
        }
        for &(ca, cb) in &[(17usize, 5usize), (2051usize, 1029usize)] {
            let cap = PeerRing::pair_payload_values(ca, cb).expect("pair capacity");
            let (contexts, streams, ring) = two_context_ring(cap);
            let a0: Vec<f32> = (0..ca).map(|i| ((i % 23) as f32) * 0.25 - 2.0).collect();
            let a1: Vec<f32> = (0..ca).map(|i| 5.0 - ((i % 19) as f32) * 0.5).collect();
            let b0: Vec<f32> = (0..cb).map(|i| (i as f32) * 0.125 + 1.0).collect();
            let b1: Vec<f32> = (0..cb).map(|i| -0.5 + ((i % 13) as f32) * 0.25).collect();
            let pa = [
                upload_f32(&contexts[0], &streams[0], &a0).expect("pa0"),
                upload_f32(&contexts[1], &streams[1], &a1).expect("pa1"),
            ];
            let pb = [
                upload_f32(&contexts[0], &streams[0], &b0).expect("pb0"),
                upload_f32(&contexts[1], &streams[1], &b1).expect("pb1"),
            ];
            let oa_split = [
                contexts[0].allocate(ca * 4).expect("oas0"),
                contexts[1].allocate(ca * 4).expect("oas1"),
            ];
            let ob_split = [
                contexts[0].allocate(cb * 4).expect("obs0"),
                contexts[1].allocate(cb * 4).expect("obs1"),
            ];
            let oa_pair = [
                contexts[0].allocate(ca * 4).expect("oap0"),
                contexts[1].allocate(ca * 4).expect("oap1"),
            ];
            let ob_pair = [
                contexts[0].allocate(cb * 4).expect("obp0"),
                contexts[1].allocate(cb * 4).expect("obp1"),
            ];
            let s_split = [
                upload_f32(&contexts[0], &streams[0], &[0.0]).expect("ss0"),
                upload_f32(&contexts[1], &streams[1], &[0.0]).expect("ss1"),
            ];
            let s_pair = [
                upload_f32(&contexts[0], &streams[0], &[0.0]).expect("sp0"),
                upload_f32(&contexts[1], &streams[1], &[0.0]).expect("sp1"),
            ];
            for mode in [RingMode::F32, RingMode::F16] {
                let seq_before_split = ring.next_seq.get();
                ring.exchange_sum(
                    &contexts,
                    &streams,
                    &[whole(&pa[0]), whole(&pa[1])],
                    &[whole(&oa_split[0]), whole(&oa_split[1])],
                    &[whole(&s_split[0]), whole(&s_split[1])],
                    ca,
                    mode,
                )
                .expect("split a");
                ring.exchange_sum(
                    &contexts,
                    &streams,
                    &[whole(&pb[0]), whole(&pb[1])],
                    &[whole(&ob_split[0]), whole(&ob_split[1])],
                    &[whole(&s_split[0]), whole(&s_split[1])],
                    cb,
                    mode,
                )
                .expect("split b");
                assert_eq!(ring.next_seq.get(), seq_before_split + 2);

                let seq_before_pair = ring.next_seq.get();
                ring.exchange_sum_pair(
                    &contexts,
                    &streams,
                    &[whole(&pa[0]), whole(&pa[1])],
                    &[whole(&pb[0]), whole(&pb[1])],
                    &[whole(&oa_pair[0]), whole(&oa_pair[1])],
                    &[whole(&ob_pair[0]), whole(&ob_pair[1])],
                    &[whole(&s_pair[0]), whole(&s_pair[1])],
                    ca,
                    cb,
                    mode,
                )
                .expect("pair sum");
                assert_eq!(ring.next_seq.get(), seq_before_pair + 1);

                for (card, stream) in streams.iter().enumerate() {
                    stream.synchronize().expect("sync");
                    assert_eq!(status_of(&s_split[card], stream).expect("ss"), 0);
                    assert_eq!(status_of(&s_pair[card], stream).expect("sp"), 0);
                    assert_eq!(
                        download_f32(&oa_pair[card], stream, ca).expect("dl a pair"),
                        download_f32(&oa_split[card], stream, ca).expect("dl a split"),
                        "pair A bit-exact vs split ({ca},{cb}) {mode:?} card {card}"
                    );
                    assert_eq!(
                        download_f32(&ob_pair[card], stream, cb).expect("dl b pair"),
                        download_f32(&ob_split[card], stream, cb).expect("dl b split"),
                        "pair B bit-exact vs split ({ca},{cb}) {mode:?} card {card}"
                    );
                }
            }
        }
    }

    #[test]
    fn host_staged_ring_exchanges_f32_f16_pair_and_broadcast_cleanly() {
        if !device_present("host_staged_ring_exchanges_f32_f16_pair_and_broadcast_cleanly") {
            return;
        }
        let ca = 17usize;
        let cb = 9usize;
        let cap = PeerRing::pair_payload_values(ca, cb).expect("pair cap");
        let contexts = vec![
            CudaContext::with_admission_on(0, &served_admission()).expect("c0"),
            CudaContext::with_admission_on(0, &served_admission()).expect("c1"),
        ];
        let streams = vec![
            contexts[0].stream().expect("s0"),
            contexts[1].stream().expect("s1"),
        ];
        let ring =
            PeerRing::new_with_transport(&contexts, cap, RingTransport::HostStaged).expect("ring");
        let a0: Vec<f32> = (0..ca).map(|i| i as f32 + 0.5).collect();
        let a1: Vec<f32> = (0..ca).map(|i| 10.0 - i as f32).collect();
        let b0: Vec<f32> = (0..cb).map(|i| (i as f32) * 0.25).collect();
        let b1: Vec<f32> = (0..cb).map(|i| 3.0 + (i as f32) * 0.5).collect();
        let pa = [
            upload_f32(&contexts[0], &streams[0], &a0).expect("pa0"),
            upload_f32(&contexts[1], &streams[1], &a1).expect("pa1"),
        ];
        let pb = [
            upload_f32(&contexts[0], &streams[0], &b0).expect("pb0"),
            upload_f32(&contexts[1], &streams[1], &b1).expect("pb1"),
        ];
        let oa = [
            contexts[0].allocate(ca * 4).expect("oa0"),
            contexts[1].allocate(ca * 4).expect("oa1"),
        ];
        let ob = [
            contexts[0].allocate(cb * 4).expect("ob0"),
            contexts[1].allocate(cb * 4).expect("ob1"),
        ];
        let statuses = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("st0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("st1"),
        ];
        for mode in [RingMode::F32, RingMode::F16] {
            ring.exchange_sum_pair(
                &contexts,
                &streams,
                &[whole(&pa[0]), whole(&pa[1])],
                &[whole(&pb[0]), whole(&pb[1])],
                &[whole(&oa[0]), whole(&oa[1])],
                &[whole(&ob[0]), whole(&ob[1])],
                &[whole(&statuses[0]), whole(&statuses[1])],
                ca,
                cb,
                mode,
            )
            .expect("host-staged pair exchange");
            for (card, stream) in streams.iter().enumerate() {
                stream.synchronize().expect("sync");
                assert_eq!(status_of(&statuses[card], stream).expect("status"), 0);
                let got_a = download_f32(&oa[card], stream, ca).expect("got_a");
                let got_b = download_f32(&ob[card], stream, cb).expect("got_b");
                for i in 0..ca {
                    assert_eq!(got_a[i], a0[i] + a1[i]);
                }
                for i in 0..cb {
                    assert_eq!(got_b[i], b0[i] + b1[i]);
                }
            }
        }
        ring.broadcast(
            &contexts,
            &streams,
            1,
            whole(&pa[1]),
            &[whole(&oa[0]), whole(&oa[1])],
            &[whole(&statuses[0]), whole(&statuses[1])],
            ca,
        )
        .expect("host-staged broadcast");
        for (card, stream) in streams.iter().enumerate() {
            stream.synchronize().expect("sync bcast");
            assert_eq!(download_f32(&oa[card], stream, ca).expect("got"), a1);
        }
    }

    fn verify_ring_routes_roundtrip(
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        routes: Vec<Vec<LinkTransport>>,
        iterations: usize,
    ) {
        let cards = contexts.len();
        assert!(cards >= 2);
        assert_eq!(streams.len(), cards);
        let ca = 259usize;
        let cb = 131usize;
        let cap = PeerRing::pair_payload_values(ca, cb).expect("pair cap");
        let ring = PeerRing::new_with_routes(contexts, cap, routes).expect("ring");

        let a_host: Vec<Vec<f32>> = (0..cards)
            .map(|k| {
                (0..ca)
                    .map(|i| (((i + 3 * k) % 17) as f32) * 0.25 + 0.5)
                    .collect()
            })
            .collect();
        let b_host: Vec<Vec<f32>> = (0..cards)
            .map(|k| {
                (0..cb)
                    .map(|i| (((i + 5 * k) % 11) as f32) * 0.125 - 1.0)
                    .collect()
            })
            .collect();
        let pa: Vec<_> = (0..cards)
            .map(|k| upload_f32(&contexts[k], &streams[k], &a_host[k]).expect("pa"))
            .collect();
        let pb: Vec<_> = (0..cards)
            .map(|k| upload_f32(&contexts[k], &streams[k], &b_host[k]).expect("pb"))
            .collect();
        let oa: Vec<_> = (0..cards)
            .map(|k| contexts[k].allocate(ca * 4).expect("oa"))
            .collect();
        let ob: Vec<_> = (0..cards)
            .map(|k| contexts[k].allocate(cb * 4).expect("ob"))
            .collect();
        let statuses: Vec<_> = (0..cards)
            .map(|k| upload_f32(&contexts[k], &streams[k], &[0.0]).expect("st"))
            .collect();
        let pa_r: Vec<_> = pa.iter().map(whole).collect();
        let pb_r: Vec<_> = pb.iter().map(whole).collect();
        let oa_r: Vec<_> = oa.iter().map(whole).collect();
        let ob_r: Vec<_> = ob.iter().map(whole).collect();
        let st_r: Vec<_> = statuses.iter().map(whole).collect();

        // Queue consecutive exchanges across both parity slots without intermediate stream syncs
        // to exercise double-buffered async H2D/D2H overlap and fence reuse.
        for iter in 0..iterations {
            let mode = if iter % 2 == 0 {
                RingMode::F32
            } else {
                RingMode::F16
            };
            ring.exchange_sum_pair(
                contexts, streams, &pa_r, &pb_r, &oa_r, &ob_r, &st_r, ca, cb, mode,
            )
            .expect("pipelined pair exchange");
        }
        // Validate pre-launch error atomicity leaves next_seq and prior outputs intact.
        let seq_before_err = ring.next_seq.get();
        assert!(
            ring.exchange_sum(
                contexts,
                streams,
                &pa_r,
                &oa_r,
                &st_r,
                cap + 1,
                RingMode::F32
            )
            .is_err()
        );
        assert_eq!(ring.next_seq.get(), seq_before_err);

        for (card, stream) in streams.iter().enumerate() {
            stream.synchronize().expect("sync pipelined");
            assert_eq!(status_of(&statuses[card], stream).expect("status"), 0);
            let got_a = download_f32(&oa[card], stream, ca).expect("got_a");
            let got_b = download_f32(&ob[card], stream, cb).expect("got_b");
            for i in 0..ca {
                let expected: f32 = (0..cards).map(|k| a_host[k][i]).sum();
                assert_eq!(got_a[i], expected);
            }
            for i in 0..cb {
                let expected: f32 = (0..cards).map(|k| b_host[k][i]).sum();
                assert_eq!(got_b[i], expected);
            }
        }

        // Reset settles pending staging buffers cleanly and restarts sequence at 1.
        ring.reset(contexts, streams).expect("reset");
        assert_eq!(ring.next_seq.get(), 1);
        let chunk = 64usize;
        let gather_total = chunk * cards;
        let gp_host: Vec<Vec<f32>> = (0..cards)
            .map(|k| ((k * chunk)..((k + 1) * chunk)).map(|i| i as f32).collect())
            .collect();
        let gp: Vec<_> = (0..cards)
            .map(|k| upload_f32(&contexts[k], &streams[k], &gp_host[k]).expect("gp"))
            .collect();
        let gp_r: Vec<_> = gp.iter().map(whole).collect();
        let gather_out: Vec<_> = (0..cards)
            .map(|k| contexts[k].allocate(gather_total * 4).expect("gather out"))
            .collect();
        let gather_out_r: Vec<_> = gather_out.iter().map(whole).collect();
        let ranges: Vec<_> = (0..cards).map(|k| (k * chunk)..((k + 1) * chunk)).collect();
        ring.all_gather_row(
            contexts,
            streams,
            &gp_r,
            &gather_out_r,
            &st_r,
            &ranges,
            gather_total,
        )
        .expect("post-reset mixed gather");
        for (card, stream) in streams.iter().enumerate() {
            stream.synchronize().expect("sync gather");
            assert_eq!(status_of(&statuses[card], stream).expect("status"), 0);
            let got = download_f32(&gather_out[card], stream, gather_total).expect("gather");
            let expected: Vec<f32> = (0..gather_total).map(|i| i as f32).collect();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn mixed_asymmetric_routes_ring_exchanges_and_pipelined_reuse() {
        if !device_present("mixed_asymmetric_routes_ring_exchanges_and_pipelined_reuse") {
            return;
        }
        let _serialized = crate::family::mem::host_ledger::RESERVATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let contexts = [
            CudaContext::with_admission_on(0, &served_admission()).expect("c0"),
            CudaContext::with_admission_on(0, &served_admission()).expect("c1"),
        ];
        let streams = [
            contexts[0].stream().expect("s0"),
            contexts[1].stream().expect("s1"),
        ];
        let routes = vec![
            vec![LinkTransport::LocalSelf, LinkTransport::HostStaged],
            vec![LinkTransport::DirectP2P, LinkTransport::LocalSelf],
        ];
        verify_ring_routes_roundtrip(&contexts, &streams, routes, 6);
        // Each active adapter lease holds its own CHUNK_LIMIT staging envelope until dropped;
        // once contexts/streams drop, persistent host reservations return to zero cleanly.
        assert_eq!(
            crate::family::mem::host_ledger::HostLedger::persistent_reserved_bytes(),
            2 * u64::try_from(crate::kernels::CHUNK_LIMIT).expect("chunk limit")
        );
        drop((streams, contexts));
        assert_eq!(
            crate::family::mem::host_ledger::HostLedger::persistent_reserved_bytes(),
            0
        );
    }

    #[test]
    fn pinned_to_pinned_copy_cost_benchmark_across_payload_sizes() {
        if !device_present("pinned_to_pinned_copy_cost_benchmark_across_payload_sizes") {
            return;
        }
        let ctx0 = CudaContext::with_admission_on(0, &served_admission()).expect("c0");
        let ctx1 = CudaContext::with_admission_on(0, &served_admission()).expect("c1");
        let s0 = ctx0.stream().expect("s0");
        let s1 = ctx1.stream().expect("s1");
        let max_bytes = 8usize << 20;
        let mut p_src = ctx0.pinned_buf(max_bytes).expect("p_src");
        let mut p_dst = ctx1.pinned_buf(max_bytes).expect("p_dst");
        let d_src = ctx0.allocate(max_bytes).expect("d_src");
        let d_dst = ctx1.allocate(max_bytes).expect("d_dst");
        let ev_d2h = ctx0.host_sync_event().expect("ev_d2h");
        let ev_h2d = ctx1.host_sync_event().expect("ev_h2d");
        let sizes = [
            ("8KiB_decode", 8usize << 10),
            ("64KiB_moe", 64usize << 10),
            ("72KiB_combined_moe", 72usize << 10),
            ("512KiB_chunk", 512usize << 10),
            ("2MiB_prefill", 2usize << 20),
            ("8MiB_migrate", 8usize << 20),
        ];
        for (label, bytes) in sizes {
            let iters = if bytes <= (72 << 10) { 200 } else { 30 };
            p_src
                .copy_to(0, &mut p_dst, 0, bytes)
                .expect("warmup cpu copy");
            let t_cpu_start = std::time::Instant::now();
            for _ in 0..iters {
                p_src.copy_to(0, &mut p_dst, 0, bytes).expect("cpu copy");
            }
            let cpu_us = t_cpu_start.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let r_src = d_src.range(0, bytes).expect("r_src");
            let r_dst = d_dst.range(0, bytes).expect("r_dst");
            let t_e2e_start = std::time::Instant::now();
            for _ in 0..iters {
                ctx0.copy_to_pinned(&s0, r_src, &mut p_src, 0).expect("d2h");
                s0.record(&ev_d2h).expect("rec d2h");
                p_src.wait(&ev_d2h).expect("wait d2h");
                p_src.copy_to(0, &mut p_dst, 0, bytes).expect("p2p copy");
                ctx1.copy_from_pinned(&s1, &mut p_dst, 0, r_dst)
                    .expect("h2d");
                s1.record(&ev_h2d).expect("rec h2d");
                p_dst.wait(&ev_h2d).expect("wait h2d");
            }
            let e2e_us = t_e2e_start.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let cpu_pct = if e2e_us > 0.0 {
                (cpu_us / e2e_us) * 100.0
            } else {
                0.0
            };
            let cpu_gb_s = (bytes as f64) / (cpu_us * 1e3);
            eprintln!(
                "PINNED_COPY_BENCH {label} ({bytes} B, {iters} iters): cpu_copy={cpu_us:.2}us ({cpu_gb_s:.2} GB/s), d2h_cpu_h2d={e2e_us:.2}us, cpu_share={cpu_pct:.1}%"
            );
        }
    }

    fn measure_multi_gpu_routes_and_bulk_migration(devices: &[usize]) {
        let cards = devices.len();
        assert!(cards >= 2);
        let facts = crate::kernels::cuda::peer::probe_device_set(devices).expect("probe devices");
        let policy = crate::kernels::cuda::peer::PeerTopologyPolicy {
            allow_mixed_compute_capability: true,
            allow_host_staged_fallback: true,
            min_cc: crate::kernels::cuda::peer::ComputeCapability::new(7, 0),
        };
        let plan = crate::kernels::cuda::peer::plan_peer_execution(&facts, policy)
            .expect("peer execution plan");
        if plan.has_direct_p2p() {
            crate::kernels::cuda::peer::enable_qualified_peer_links(&facts, &plan)
                .expect("enable qualified links");
        }
        let admission = served_admission();
        let contexts: Vec<_> = devices
            .iter()
            .map(|&dev| CudaContext::with_admission_on(dev, &admission).expect("ctx"))
            .collect();
        let streams: Vec<_> = contexts
            .iter()
            .map(|ctx| ctx.stream().expect("stream"))
            .collect();

        // 1. Collective parity + pipelined double-buffered overlap across Staged, Direct, and Mixed.
        verify_ring_routes_roundtrip(
            &contexts,
            &streams,
            uniform_routes(cards, RingTransport::HostStaged),
            6,
        );
        let all_direct = (0..cards).all(|src| {
            (0..cards)
                .all(|dst| src == dst || plan.route(src, dst) == Some(LinkTransport::DirectP2P))
        });
        let mixed_routes = if all_direct {
            verify_ring_routes_roundtrip(
                &contexts,
                &streams,
                uniform_routes(cards, RingTransport::DirectP2P),
                6,
            );
            let mut forced = uniform_routes(cards, RingTransport::DirectP2P);
            forced[0][1] = LinkTransport::HostStaged;
            forced
        } else {
            plan.ring_routes()
        };
        verify_ring_routes_roundtrip(&contexts, &streams, mixed_routes.clone(), 6);

        // 2. Collective latency measurement (MoE 64 KiB and chunk 512 KiB) per route matrix.
        let mut candidates: Vec<(&str, Vec<Vec<LinkTransport>>)> = vec![
            (
                "host_staged",
                uniform_routes(cards, RingTransport::HostStaged),
            ),
            ("mixed", mixed_routes),
        ];
        if all_direct {
            candidates.push((
                "direct_p2p",
                uniform_routes(cards, RingTransport::DirectP2P),
            ));
        }
        for (route_name, routes) in candidates {
            for (size_label, values) in [
                ("64KiB_moe", 16usize << 10),
                ("512KiB_chunk", 128usize << 10),
            ] {
                let ring = PeerRing::new_with_routes(&contexts, values, routes.clone())
                    .expect("bench ring");
                let inputs: Vec<_> = (0..cards)
                    .map(|k| {
                        let vals: Vec<f32> = (0..values)
                            .map(|i| (((i + k) % 16) as f32) * 0.25)
                            .collect();
                        upload_f32(&contexts[k], &streams[k], &vals).expect("in")
                    })
                    .collect();
                let outputs: Vec<_> = (0..cards)
                    .map(|k| contexts[k].allocate(values * 4).expect("out"))
                    .collect();
                let statuses: Vec<_> = (0..cards)
                    .map(|k| upload_f32(&contexts[k], &streams[k], &[0.0]).expect("st"))
                    .collect();
                let in_r: Vec<_> = inputs.iter().map(whole).collect();
                let out_r: Vec<_> = outputs.iter().map(whole).collect();
                let st_r: Vec<_> = statuses.iter().map(whole).collect();
                ring.exchange_sum(
                    &contexts,
                    &streams,
                    &in_r,
                    &out_r,
                    &st_r,
                    values,
                    RingMode::F32,
                )
                .expect("warmup");
                for stream in &streams {
                    stream.synchronize().expect("warmup sync");
                }
                let iters = 20usize;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    ring.exchange_sum(
                        &contexts,
                        &streams,
                        &in_r,
                        &out_r,
                        &st_r,
                        values,
                        RingMode::F32,
                    )
                    .expect("bench iter");
                }
                for stream in &streams {
                    stream.synchronize().expect("bench sync");
                }
                let avg_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                eprintln!(
                    "MULTI_GPU_RING_BENCH cards={cards} route={route_name} payload={size_label} avg={avg_us:.2}us"
                );
            }
        }

        // 3. Representative P0 bulk hierarchical resource migration workloads (2 MiB & 8 MiB)
        //    across physical devices[0] -> devices[last].
        let dst_idx = cards - 1;
        let max_bytes = 8usize << 20;
        let host_payload: Vec<f32> = (0..(max_bytes / 4))
            .map(|i| ((i % 251) as f32) * 0.25 - 16.0)
            .collect();
        let src_dev = upload_f32(&contexts[0], &streams[0], &host_payload).expect("bulk src");
        let dst_dev = contexts[dst_idx].allocate(max_bytes).expect("bulk dst");
        let mut p_src = contexts[0].pinned_buf(max_bytes).expect("p_src");
        let mut p_dst = contexts[dst_idx].pinned_buf(max_bytes).expect("p_dst");
        let ev_d2h = contexts[0].host_sync_event().expect("ev_d2h");
        let ev_h2d = contexts[dst_idx].host_sync_event().expect("ev_h2d");
        let ev_p2p = contexts[0].event().expect("ev_p2p");
        for (label, bytes) in [
            ("2MiB_tier_page", 2usize << 20),
            ("8MiB_tier_page", 8usize << 20),
        ] {
            let values = bytes / 4;
            let r_src = src_dev.range(0, bytes).expect("r_src");
            let r_dst = dst_dev.range(0, bytes).expect("r_dst");
            let t_staged = std::time::Instant::now();
            let iters = 10usize;
            for _ in 0..iters {
                contexts[0]
                    .copy_to_pinned(&streams[0], r_src, &mut p_src, 0)
                    .expect("d2h");
                streams[0].record(&ev_d2h).expect("rec d2h");
                p_src.wait(&ev_d2h).expect("wait d2h");
                p_src.copy_to(0, &mut p_dst, 0, bytes).expect("pinned copy");
                contexts[dst_idx]
                    .copy_from_pinned(&streams[dst_idx], &mut p_dst, 0, r_dst)
                    .expect("h2d");
                streams[dst_idx].record(&ev_h2d).expect("rec h2d");
                p_dst.wait(&ev_h2d).expect("wait h2d");
            }
            let staged_us = t_staged.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let staged_gb_s = (bytes as f64) / (staged_us * 1e3);
            let got = download_f32(&dst_dev, &streams[dst_idx], values).expect("dl staged");
            assert_eq!(got, host_payload[..values]);
            eprintln!(
                "BULK_MIGRATE_BENCH cards={cards} link=0->{dst_idx} mode=host_staged size={label} avg={staged_us:.2}us ({staged_gb_s:.2} GB/s)"
            );
            if plan.route(0, dst_idx) == Some(LinkTransport::DirectP2P) {
                let t_p2p = std::time::Instant::now();
                for _ in 0..iters {
                    contexts[0]
                        .copy_to_peer(&contexts[dst_idx], &streams[0], r_src, r_dst)
                        .expect("direct p2p");
                    streams[0].record(&ev_p2p).expect("rec p2p");
                    streams[dst_idx].wait_peer_event(&ev_p2p).expect("wait p2p");
                }
                streams[dst_idx].synchronize().expect("sync p2p");
                let p2p_us = t_p2p.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                let p2p_gb_s = (bytes as f64) / (p2p_us * 1e3);
                let got_p2p = download_f32(&dst_dev, &streams[dst_idx], values).expect("dl p2p");
                assert_eq!(got_p2p, host_payload[..values]);
                eprintln!(
                    "BULK_MIGRATE_BENCH cards={cards} link=0->{dst_idx} mode=direct_p2p size={label} avg={p2p_us:.2}us ({p2p_gb_s:.2} GB/s)"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires two physical CUDA devices; run under the GPU lease"]
    fn physical_multi_gpu_direct_staged_and_mixed_routes_qualify() {
        const NAME: &str = "physical_multi_gpu_direct_staged_and_mixed_routes_qualify";
        assert!(device_present(NAME), "{NAME}: CUDA devices required");
        measure_multi_gpu_routes_and_bulk_migration(&[0usize, 1usize]);
    }

    #[test]
    #[ignore = "requires three physical CUDA devices; run under the GPU lease"]
    fn physical_three_gpu_mixed_routes_and_bulk_migration_qualify() {
        const NAME: &str = "physical_three_gpu_mixed_routes_and_bulk_migration_qualify";
        assert!(device_present(NAME), "{NAME}: CUDA devices required");
        assert!(
            crate::kernels::cuda::device_count().expect("device count") >= 3,
            "{NAME}: at least three physical CUDA devices required"
        );
        measure_multi_gpu_routes_and_bulk_migration(&[0usize, 1usize, 2usize]);
    }

    #[test]
    fn non_collective_point_to_point_transfer_leaves_ring_sequence_and_third_context_untouched() {
        if !device_present(
            "non_collective_point_to_point_transfer_leaves_ring_sequence_and_third_context_untouched",
        ) {
            return;
        }
        let admission = served_admission();
        // Three contexts admitted concurrently via capability/resource-gated leases.
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("c0"),
            CudaContext::with_admission_on(0, &admission).expect("c1"),
            CudaContext::with_admission_on(0, &admission).expect("c2"),
        ];
        let streams = [
            contexts[0].stream().expect("s0"),
            contexts[1].stream().expect("s1"),
            contexts[2].stream().expect("s2"),
        ];
        let routes = vec![
            vec![
                LinkTransport::LocalSelf,
                LinkTransport::HostStaged,
                LinkTransport::DirectP2P,
            ],
            vec![
                LinkTransport::DirectP2P,
                LinkTransport::LocalSelf,
                LinkTransport::DirectP2P,
            ],
            vec![
                LinkTransport::DirectP2P,
                LinkTransport::DirectP2P,
                LinkTransport::LocalSelf,
            ],
        ];
        let ring = PeerRing::new_with_routes(&contexts, 256, routes).expect("3-card mixed ring");
        assert_eq!(ring.next_seq.get(), 1);
        let payload: Vec<f32> = (0..128).map(|i| (i as f32) * 0.5 + 1.0).collect();
        let src_buf = upload_f32(&contexts[0], &streams[0], &payload).expect("src0");
        let dst_p2p = contexts[2].allocate(128 * 4).expect("dst2");
        let dst_staged = contexts[1].allocate(128 * 4).expect("dst1");

        // DirectP2P point-to-point range migration (0 -> 2) with zero collective barrier or context 1 work.
        let p2p_done = contexts[0].event().expect("p2p event");
        contexts[0]
            .copy_to_peer(&contexts[2], &streams[0], whole(&src_buf), whole(&dst_p2p))
            .expect("direct p2p range transfer");
        streams[0].record(&p2p_done).expect("record p2p");
        streams[2].wait_peer_event(&p2p_done).expect("wait peer");

        // HostStaged point-to-point range migration (0 -> 1) via PinnedBuf::copy_to with zero scratch bounce.
        let src_pinned_bytes = 128 * 4;
        let mut p_src = contexts[0].pinned_buf(src_pinned_bytes).expect("p_src");
        let mut p_dst = contexts[1].pinned_buf(src_pinned_bytes).expect("p_dst");
        let ev_d2h = contexts[0].host_sync_event().expect("ev_d2h");
        let ev_h2d = contexts[1].host_sync_event().expect("ev_h2d");
        contexts[0]
            .copy_to_pinned(&streams[0], whole(&src_buf), &mut p_src, 0)
            .expect("d2h");
        streams[0].record(&ev_d2h).expect("rec d2h");
        p_src.wait(&ev_d2h).expect("wait d2h");
        p_src
            .copy_to(0, &mut p_dst, 0, src_pinned_bytes)
            .expect("direct pinned-to-pinned copy");
        contexts[1]
            .copy_from_pinned(&streams[1], &mut p_dst, 0, whole(&dst_staged))
            .expect("h2d");
        streams[1].record(&ev_h2d).expect("rec h2d");
        p_dst.wait(&ev_h2d).expect("wait h2d");

        streams[2].synchronize().expect("sync 2");
        assert_eq!(ring.next_seq.get(), 1);
        assert_eq!(
            download_f32(&dst_p2p, &streams[2], 128).expect("dl2"),
            payload
        );
        assert_eq!(
            download_f32(&dst_staged, &streams[1], 128).expect("dl1"),
            payload
        );
    }

    #[test]
    fn ring_collective_latency_benchmark() {
        if !device_present("ring_collective_latency_benchmark") {
            return;
        }
        let max_values = 131_072usize;
        let (contexts, streams, ring) = two_context_ring(max_values);
        let st = [
            upload_f32(&contexts[0], &streams[0], &[0.0]).expect("st0"),
            upload_f32(&contexts[1], &streams[1], &[0.0]).expect("st1"),
        ];
        let st_r = [whole(&st[0]), whole(&st[1])];
        for (label, count) in [
            ("8KiB_decode_2048", 2048usize),
            ("64KiB_moe_16384", 16384usize),
            ("512KiB_chunk_131072", 131_072usize),
        ] {
            let v0: Vec<f32> = (0..count).map(|i| ((i % 32) as f32) * 0.25).collect();
            let v1: Vec<f32> = (0..count)
                .map(|i| 1.0 - ((i % 16) as f32) * 0.125)
                .collect();
            let p0 = upload_f32(&contexts[0], &streams[0], &v0).expect("p0");
            let p1 = upload_f32(&contexts[1], &streams[1], &v1).expect("p1");
            let o0 = contexts[0].allocate(count * 4).expect("o0");
            let o1 = contexts[1].allocate(count * 4).expect("o1");
            let in_r = [whole(&p0), whole(&p1)];
            let out_r = [whole(&o0), whole(&o1)];
            for _ in 0..10 {
                ring.exchange_sum(
                    &contexts,
                    &streams,
                    &in_r,
                    &out_r,
                    &st_r,
                    count,
                    RingMode::F32,
                )
                .expect("warmup");
            }
            streams[0].synchronize().expect("s0");
            streams[1].synchronize().expect("s1");
            let iters = 100usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                ring.exchange_sum(
                    &contexts,
                    &streams,
                    &in_r,
                    &out_r,
                    &st_r,
                    count,
                    RingMode::F32,
                )
                .expect("bench");
            }
            streams[0].synchronize().expect("s0");
            streams[1].synchronize().expect("s1");
            let avg_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            eprintln!("RING_AB_BENCH {label}: avg={avg_us:.2}us");
        }
        // Combined MoE (16384 + 2048) vs Split (exchange_sum(16384) + exchange_sum(2048)).
        let ca = 16384usize;
        let cb = 2048usize;
        let a0: Vec<f32> = (0..ca).map(|i| (i % 17) as f32 * 0.25).collect();
        let a1: Vec<f32> = (0..ca).map(|i| (i % 13) as f32 * 0.5).collect();
        let b0: Vec<f32> = (0..cb).map(|i| (i % 11) as f32 * 0.125).collect();
        let b1: Vec<f32> = (0..cb).map(|i| (i % 7) as f32 * 0.25).collect();
        let pa = [
            upload_f32(&contexts[0], &streams[0], &a0).expect("pa0"),
            upload_f32(&contexts[1], &streams[1], &a1).expect("pa1"),
        ];
        let pb = [
            upload_f32(&contexts[0], &streams[0], &b0).expect("pb0"),
            upload_f32(&contexts[1], &streams[1], &b1).expect("pb1"),
        ];
        let oa = [
            contexts[0].allocate(ca * 4).expect("oa0"),
            contexts[1].allocate(ca * 4).expect("oa1"),
        ];
        let ob = [
            contexts[0].allocate(cb * 4).expect("ob0"),
            contexts[1].allocate(cb * 4).expect("ob1"),
        ];
        let pa_r = [whole(&pa[0]), whole(&pa[1])];
        let pb_r = [whole(&pb[0]), whole(&pb[1])];
        let oa_r = [whole(&oa[0]), whole(&oa[1])];
        let ob_r = [whole(&ob[0]), whole(&ob[1])];
        let iters = 100usize;
        for _ in 0..10 {
            ring.exchange_sum(&contexts, &streams, &pa_r, &oa_r, &st_r, ca, RingMode::F32)
                .expect("w_split_a");
            ring.exchange_sum(&contexts, &streams, &pb_r, &ob_r, &st_r, cb, RingMode::F32)
                .expect("w_split_b");
        }
        streams[0].synchronize().expect("s0");
        streams[1].synchronize().expect("s1");
        let t_split = std::time::Instant::now();
        for _ in 0..iters {
            ring.exchange_sum(&contexts, &streams, &pa_r, &oa_r, &st_r, ca, RingMode::F32)
                .expect("split_a");
            ring.exchange_sum(&contexts, &streams, &pb_r, &ob_r, &st_r, cb, RingMode::F32)
                .expect("split_b");
        }
        streams[0].synchronize().expect("s0");
        streams[1].synchronize().expect("s1");
        let split_us = t_split.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        for _ in 0..10 {
            ring.exchange_sum_pair(
                &contexts,
                &streams,
                &pa_r,
                &pb_r,
                &oa_r,
                &ob_r,
                &st_r,
                ca,
                cb,
                RingMode::F32,
            )
            .expect("w_pair");
        }
        streams[0].synchronize().expect("s0");
        streams[1].synchronize().expect("s1");
        let t_pair = std::time::Instant::now();
        for _ in 0..iters {
            ring.exchange_sum_pair(
                &contexts,
                &streams,
                &pa_r,
                &pb_r,
                &oa_r,
                &ob_r,
                &st_r,
                ca,
                cb,
                RingMode::F32,
            )
            .expect("pair");
        }
        streams[0].synchronize().expect("s0");
        streams[1].synchronize().expect("s1");
        let pair_us = t_pair.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        eprintln!("RING_MOE_COMBINE_BENCH split={split_us:.2}us pair={pair_us:.2}us");
    }
}
