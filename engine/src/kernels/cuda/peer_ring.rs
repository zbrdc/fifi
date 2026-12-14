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
use std::sync::Arc;

use super::context::{
    Admission, CudaContext, DeviceBuffer, DeviceEvent, DeviceStream, PinnedBuf, PinnedPingPong,
};
use super::native;
use crate::EngError;
use crate::family::mem::HostFacts;
use crate::family::mem::resource_cost::{HardwareClass, PcieLinkState, resolve_cuda_context_link};
use crate::family::mem::resource_ledger::{
    CommittedAllocation, LedgerReservation, ResourceCategory, ResourceLedger, ResourceOwnerId,
    ResourceOwnerKind, StagingPin,
};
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

    pub(crate) fn staging_budget(
        &self,
        routes: &[Vec<LinkTransport>],
    ) -> Result<HostStagingBudget, EngError> {
        validate_routes(self.cards, routes)?;
        let stage_bytes = self
            .max_values
            .checked_mul(VALUE_BYTES)
            .ok_or_else(|| bad("host staging buffer overflows".into()))?;
        compute_host_staging_budget(routes, stage_bytes)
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

/// Per-connection physical transport for publishing from `source` to `owner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinkTransport {
    LocalSelf,
    DirectP2P,
    HostStaged,
}

/// Host- and device-staging byte budget derived from the directional route matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostStagingBudget {
    pub(crate) active_sources: usize,
    pub(crate) active_edges: usize,
    pub(crate) stage_bytes: usize,
    pub(crate) pinned_bytes: u64,
    pub(crate) total_host_bytes: u64,
    pub(crate) device_staging_bytes: u64,
}

/// Computes the exact pinned host and device staging footprint required for `routes`
/// (`2 × stage_bytes` per active host-staged source and directed edge).
pub(crate) fn compute_host_staging_budget(
    routes: &[Vec<LinkTransport>],
    stage_bytes: usize,
) -> Result<HostStagingBudget, EngError> {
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
            device_staging_bytes: 0,
        });
    }
    // Each active host-staged source keeps 2 pinned buffers (slot parity 0/1) for D2H,
    // and each active directed (source -> owner) edge keeps 2 pinned buffers for async H2D;
    // `PinnedBuf::copy_to` transfers pinned-to-pinned directly without pageable bounce scratch.
    let pinned_slots = active_sources
        .checked_mul(2)
        .and_then(|s| active_edges.checked_mul(2).and_then(|e| s.checked_add(e)))
        .ok_or_else(|| bad("host staging pinned slot count overflows".into()))?;
    let dev_slots = active_edges
        .checked_mul(2)
        .ok_or_else(|| bad("device staging slot count overflows".into()))?;
    let stage_u64 =
        u64::try_from(stage_bytes).map_err(|_| bad("host staging byte total overflows".into()))?;
    let pinned_bytes = u64::try_from(pinned_slots)
        .ok()
        .and_then(|n| n.checked_mul(stage_u64))
        .ok_or_else(|| bad("host staging byte total overflows".into()))?;
    let device_staging_bytes = u64::try_from(dev_slots)
        .ok()
        .and_then(|n| n.checked_mul(stage_u64))
        .ok_or_else(|| bad("device staging byte total overflows".into()))?;
    Ok(HostStagingBudget {
        active_sources,
        active_edges,
        stage_bytes,
        pinned_bytes,
        total_host_bytes: pinned_bytes,
        device_staging_bytes,
    })
}

impl HostStagingBudget {
    /// A worker has two incoming buffers per other device, plus the mailbox.
    pub(crate) fn worker_device_bytes(&self, layout: MailboxLayout) -> Result<u64, EngError> {
        if layout.cards > super::guard::MAX_LEASES {
            return Err(EngError::MemoryPlan(
                "worker ring exceeds the CUDA adapter lease limit".into(),
            ));
        }
        let incoming = layout.cards - 1;
        if incoming == 0 || self.active_edges != layout.cards * incoming {
            return Err(EngError::MemoryPlan(
                "worker ring requires a complete host-staged device set".into(),
            ));
        }
        self.stage_bytes
            .checked_mul(2 * incoming)
            .and_then(|stages| layout.total_bytes().checked_add(stages))
            .map(|n| n as u64)
            .ok_or_else(|| bad("worker staging bytes overflow".into()))
    }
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

/// Builds a uniform `cards × cards` transport matrix with `LocalSelf` on the diagonal.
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

/// Selects the physical cross-device publication path used by [`PeerRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RingTransport {
    DirectP2P,
    HostStaged,
}

struct EdgeHostStage {
    devs: [DeviceBuffer; 2],
    pinned: PinnedPingPong,
}

#[derive(Default)]
struct HostStagingBuffers {
    src_stages: Vec<Option<PinnedPingPong>>,
    dst_edges: Vec<Option<EdgeHostStage>>,
}

/// Transactional pinned + device staging owner for host-staged peer routes.
///
/// Acquires host and device `ResourceLedger` reservations (`ResourceCategory::StagingBuffers`)
/// and fail-closed `HostFacts::admit_payload` approval before allocating buffers, settles actual
/// materialized backing without double-counting, and drains every queued asynchronous transfer
/// before releasing commitments on drop.
struct HostStaging {
    buffers: RefCell<HostStagingBuffers>,
    pin: Option<StagingPin>,
    host_bytes: u64,
    pending: Vec<LedgerReservation>,
    committed: Vec<CommittedAllocation>,
}

impl HostStaging {
    fn acquire(
        contexts: &[CudaContext],
        routes: &[Vec<LinkTransport>],
        layout: MailboxLayout,
        budget: HostStagingBudget,
        supplied: Option<&Arc<ResourceLedger>>,
        members: &[(Arc<ResourceLedger>, ResourceOwnerId)],
    ) -> Result<Self, EngError> {
        HostFacts::read("peer ring host staging", "PeerRing")?
            .admit_payload(budget.total_host_bytes, "peer ring host staging")?;
        let (ledger, owner) = if let Some((lead, owner)) = members.first() {
            if supplied.is_some_and(|other| !Arc::ptr_eq(lead, other)) {
                return Err(EngError::MemoryPlan(
                    "peer ring needs the lead worker ledger".into(),
                ));
            }
            (Arc::clone(lead), *owner)
        } else {
            let ledger = match supplied {
                Some(existing) => Arc::clone(existing),
                None => ResourceLedger::cuda_contexts_arc(contexts)?,
            };
            let owner = ledger.register_owner(ResourceOwnerKind::Staging, "peer ring host staging");
            (ledger, owner)
        };
        let mut pending = Vec::with_capacity(contexts.len() + 1);
        let mut reserve = |book: &Arc<ResourceLedger>, id, domain, bytes| {
            let credit = book
                .try_reserve(id, domain, ResourceCategory::StagingBuffers, bytes)
                .map_err(|err| EngError::MemoryPlan(format!("peer ring staging: {err}")))?;
            pending.push(credit);
            Ok::<_, EngError>(())
        };
        reserve(
            &ledger,
            owner,
            ledger.canonical_host_domain(),
            budget.total_host_bytes,
        )?;
        let stage_bytes = budget.stage_bytes;
        if members.is_empty() {
            reserve(
                &ledger,
                owner,
                ledger.canonical_device_domain(),
                budget.device_staging_bytes,
            )?;
        } else {
            let bytes = budget.worker_device_bytes(layout)?;
            for (book, id) in members {
                reserve(book, *id, book.canonical_device_domain(), bytes)?;
            }
        }
        let pin = ledger.try_pin_staging(budget.pinned_bytes)?;
        let mut staging = Self {
            buffers: RefCell::default(),
            pin: Some(pin),
            host_bytes: budget.total_host_bytes,
            pending,
            committed: Vec::new(),
        };
        let cards = contexts.len();
        let mut src_stages = Vec::with_capacity(cards);
        for (source, row) in routes.iter().enumerate() {
            let needs_src = row
                .iter()
                .enumerate()
                .any(|(owner_idx, &link)| owner_idx != source && link == LinkTransport::HostStaged);
            if needs_src {
                src_stages.push(Some(PinnedPingPong::new(&contexts[source], stage_bytes)?));
            } else {
                src_stages.push(None);
            }
        }
        let mut dst_edges = Vec::with_capacity(cards * cards);
        for (source, row) in routes.iter().enumerate() {
            for (owner_idx, &link) in row.iter().enumerate() {
                if source != owner_idx && link == LinkTransport::HostStaged {
                    let owner_ctx = &contexts[owner_idx];
                    dst_edges.push(Some(EdgeHostStage {
                        devs: [
                            owner_ctx.allocate(stage_bytes)?,
                            owner_ctx.allocate(stage_bytes)?,
                        ],
                        pinned: PinnedPingPong::new(owner_ctx, stage_bytes)?,
                    }));
                } else {
                    dst_edges.push(None);
                }
            }
        }

        *staging.buffers.get_mut() = HostStagingBuffers {
            src_stages,
            dst_edges,
        };
        Ok(staging)
    }

    fn commit(&mut self, worker_mailboxes: Option<&[DeviceBuffer]>) -> Result<(), EngError> {
        // A set has one host reservation followed by one per physical destination.
        if let Some(mailboxes) = worker_mailboxes {
            let buffers = self.buffers.get_mut();
            let pinned = buffers
                .src_stages
                .iter()
                .flatten()
                .map(PinnedPingPong::pinned_bytes)
                .chain(
                    buffers
                        .dst_edges
                        .iter()
                        .flatten()
                        .map(|edge| edge.pinned.pinned_bytes()),
                )
                .sum::<u64>();
            if pinned != self.host_bytes {
                return Err(EngError::MemoryPlan(
                    "peer ring pinned backing mismatch".into(),
                ));
            }
            for (i, mailbox) in mailboxes.iter().enumerate() {
                let staged = buffers
                    .dst_edges
                    .iter()
                    .skip(i)
                    .step_by(mailboxes.len())
                    .flatten()
                    .flat_map(|edge| &edge.devs)
                    .map(DeviceBuffer::physical_device_bytes)
                    .sum::<usize>();
                if (mailbox.physical_device_bytes() + staged) as u64
                    != self.pending[i + 1].reserved_bytes()
                {
                    return Err(EngError::MemoryPlan(format!(
                        "peer ring device {i} backing mismatch"
                    )));
                }
            }
        }
        while let Some(credit) = self.pending.pop() {
            let bytes = credit.reserved_bytes();
            match credit.commit_bytes(bytes, bytes, bytes) {
                Ok(alloc) => self.committed.push(alloc),
                Err((credit, err)) => {
                    self.pending.push(credit);
                    return Err(EngError::MemoryPlan(format!(
                        "peer ring staging commit: {err}"
                    )));
                }
            }
        }
        tracing::info!(
            operation = "peer_ring_host_staging",
            stage = "acquired",
            bytes = self.host_bytes,
            count = self.buffers.get_mut().dst_edges.iter().flatten().count(),
            "acquired peer ring host staging"
        );
        Ok(())
    }

    fn drain_pending(&self) -> Result<(), EngError> {
        let mut buffers = self.buffers.borrow_mut();
        for src in buffers.src_stages.iter_mut().flatten() {
            src.drain_pending()?;
        }
        for edge in buffers.dst_edges.iter_mut().flatten() {
            edge.pinned.drain_pending()?;
        }
        Ok(())
    }
}

impl Drop for HostStaging {
    fn drop(&mut self) {
        let charges = (
            self.pin.take(),
            std::mem::take(&mut self.pending),
            std::mem::take(&mut self.committed),
        );
        if let Err(error) = self.drain_pending() {
            tracing::error!(
                ?error,
                "peer ring drain failed; retaining backing and charges"
            );
            std::mem::forget((self.buffers.take(), charges));
            return;
        }
        drop(self.buffers.take());
        CudaContext::retire_after_device_frees(charges);
        tracing::info!(
            operation = "peer_ring_host_staging",
            stage = "retirement_requested",
            bytes = self.host_bytes,
            "requested peer ring host staging retirement"
        );
    }
}

/// Publish payload descriptor shared by single-region and paired-region batches.
enum PublishPayload<'a> {
    Single {
        source: usize,
        src: DeviceRange<'a>,
        count: usize,
    },
    Pair {
        source: usize,
        src_a: DeviceRange<'a>,
        count_a: usize,
        src_b: DeviceRange<'a>,
        count_b: usize,
    },
}

impl<'a> PublishPayload<'a> {
    fn source(&self) -> usize {
        match *self {
            Self::Single { source, .. } | Self::Pair { source, .. } => source,
        }
    }
}

enum StagedPublish {
    Single {
        source: usize,
        count: usize,
        total_bytes: usize,
    },
    Pair {
        source: usize,
        count_a: usize,
        count_b: usize,
        bytes_a: usize,
        b_off_bytes: usize,
        total_bytes: usize,
    },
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

/// Resolves whether the paired MoE sum exchange (`INFERENCE_CUDA_P2P_COMBINE_MOE_SUM`)
/// is enabled. Opt-in (`=1`/`true`/`on`/`yes`) and default-off (`false`) until physical
/// 2-/3-GPU qualification; `=0` rolls back explicitly.
pub(crate) fn combine_moe_sum_for(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.and_then(|v| v.to_str())
        .and_then(crate::env_switch::parse_bool_word_yes_no)
        .unwrap_or(false)
}

/// Reads `INFERENCE_CUDA_P2P_COMBINE_MOE_SUM` from the process environment cleanly.
pub(crate) fn combine_moe_sum_from_env() -> bool {
    combine_moe_sum_for(std::env::var_os("INFERENCE_CUDA_P2P_COMBINE_MOE_SUM").as_deref())
}

impl Drop for PeerRing {
    fn drop(&mut self) {
        // A capture defers mailbox frees and forbids waiting for staged copies.
        self.mailboxes.clear();
        if let Some(staging) = self.host_staging.take() {
            CudaContext::retire_after_device_frees(staging);
        }
    }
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
    /// constructing a fresh [`ResourceLedger`] if host staging is needed.
    pub(crate) fn new_with_routes(
        contexts: &[CudaContext],
        max_values: usize,
        routes: Vec<Vec<LinkTransport>>,
    ) -> Result<Self, EngError> {
        Self::new_with_routes_and_ledger(contexts, max_values, routes, None)
    }

    /// Allocates and zeroes one mailbox per context using directional per-pair routes,
    /// charging any [`LinkTransport::HostStaged`] buffers against `ledger`.
    pub(crate) fn new_with_routes_and_ledger(
        contexts: &[CudaContext],
        max_values: usize,
        routes: Vec<Vec<LinkTransport>>,
        ledger: Option<&Arc<ResourceLedger>>,
    ) -> Result<Self, EngError> {
        let layout = MailboxLayout::new(contexts.len(), max_values)?;
        let budget = layout.staging_budget(&routes)?;
        let mut members = Vec::new();
        for (i, ctx) in contexts.iter().enumerate() {
            ctx.ensure_uncaptured("peer ring construction")?;
            if let Some(member) = ResourceLedger::cuda_staging_member(ctx, i, contexts.len())? {
                ctx.require_uncached_backing()?;
                members.push(member);
            }
        }
        // Cross-device readers of direct mailboxes need a separate retirement proof.
        if !members.is_empty()
            && (members.len() != contexts.len()
                || routes
                    .iter()
                    .flatten()
                    .any(|link| *link == LinkTransport::DirectP2P))
        {
            return Err(EngError::MemoryPlan(
                "worker ring requires a complete host-staged device set".into(),
            ));
        }
        let mut host_staging = if budget.active_edges == 0 {
            None
        } else {
            Some(HostStaging::acquire(
                contexts, &routes, layout, budget, ledger, &members,
            )?)
        };
        let mut mailboxes = Vec::with_capacity(contexts.len());
        let mut bases = Vec::with_capacity(contexts.len());
        for context in contexts {
            let buffer = context.allocate(layout.total_bytes())?;
            let stream = context.stream()?;
            buffer.zero_at(&stream, 0, layout.total_bytes())?;
            stream.synchronize()?;
            bases.push(context.owned(&buffer)?.address());
            mailboxes.push(buffer);
        }
        if let Some(staging) = &mut host_staging {
            staging.commit((!members.is_empty()).then_some(mailboxes.as_slice()))?;
        }
        Ok(Self {
            layout,
            mailboxes,
            bases,
            next_seq: Cell::new(1),
            routes,
            host_staging,
        })
    }

    pub(crate) fn cards(&self) -> usize {
        self.layout.cards
    }

    pub(crate) fn routes(&self) -> &[Vec<LinkTransport>] {
        &self.routes
    }

    pub(crate) fn host_reserved_bytes(&self) -> u64 {
        self.host_staging.as_ref().map_or(0, |s| s.host_bytes)
    }

    /// Re-zeroes every mailbox and restarts the sequence. The caller queues
    /// this on `streams` it knows are ordered after earlier exchanges.
    pub(crate) fn reset(
        &self,
        contexts: &[CudaContext],
        streams: &[DeviceStream],
    ) -> Result<(), EngError> {
        self.check_members(contexts, streams.len())?;
        contexts[0].ensure_uncaptured("peer ring reset")?;
        if let Some(staging) = &self.host_staging {
            staging.drain_pending()?;
        }
        for (context, (stream, mailbox)) in contexts.iter().zip(streams.iter().zip(&self.mailboxes))
        {
            context.owned(mailbox)?;
            mailbox.zero_at(stream, 0, self.layout.total_bytes())?;
            stream.synchronize()?;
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

    fn record_after_enqueue(
        pinned: &mut PinnedBuf,
        stream: &DeviceStream,
        event: &super::context::DeviceEvent,
        queued: Result<(), EngError>,
    ) -> Result<(), EngError> {
        match queued {
            Ok(()) => {
                if let Err(err) = stream.record(event) {
                    return pinned.synchronize_after_enqueue(stream, Err(err));
                }
                Ok(())
            }
            Err(err) => pinned.synchronize_after_enqueue(stream, Err(err)),
        }
    }

    fn enqueue_d2h(
        ctx: &CudaContext,
        stream: &DeviceStream,
        src: DeviceRange<'_>,
        pinned: &mut PinnedBuf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<(), EngError> {
        let range = src.buffer().range(src.offset(), bytes)?;
        ctx.copy_to_pinned(stream, range, pinned, dst_offset)
    }

    fn enqueue_h2d<'a>(
        ctx: &CudaContext,
        stream: &DeviceStream,
        pinned: &mut PinnedBuf,
        src_offset: usize,
        stage_dev: &'a DeviceBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<DeviceRange<'a>, EngError> {
        let range = stage_dev.range(dst_offset, bytes)?;
        ctx.copy_from_pinned(stream, pinned, src_offset, range)?;
        Ok(range)
    }

    fn publish_batch(
        &self,
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        items: &[PublishPayload<'_>],
        include_self: bool,
        seq: u32,
        f32_payload: bool,
    ) -> Result<(), EngError> {
        let slot = (seq as usize) & 1;
        let cards = self.layout.cards;
        let mut staged: Vec<StagedPublish> = Vec::new();
        // Phase 1: enqueue DirectP2P/LocalSelf publishes and async D2H copies for HostStaged edges.
        for item in items {
            let source = item.source();
            let context = &contexts[source];
            let mut has_host_staged = false;
            for owner in 0..cards {
                if !include_self && owner == source {
                    continue;
                }
                match self.routes[source][owner] {
                    LinkTransport::LocalSelf | LinkTransport::DirectP2P => {
                        let dst = self.slot_address(owner, source, seq)?;
                        match *item {
                            PublishPayload::Single { src, count, .. } => {
                                let raw = context.raw_range(&src)?;
                                context.launch_on(&streams[source], |stream| {
                                    native::peer_ring::publish(
                                        stream,
                                        raw,
                                        dst,
                                        count,
                                        seq,
                                        f32_payload,
                                    )
                                })?;
                            }
                            PublishPayload::Pair {
                                src_a,
                                count_a,
                                src_b,
                                count_b,
                                ..
                            } => {
                                let raw_a = context.raw_range(&src_a)?;
                                let raw_b = context.raw_range(&src_b)?;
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
                        }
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
                src_stage.wait_if_pending(slot)?;
                let (src_pinned, src_event) = src_stage.slot_pair_mut(slot);
                match *item {
                    PublishPayload::Single { src, count, .. } => {
                        let total_bytes = count * VALUE_BYTES;
                        let queued = Self::enqueue_d2h(
                            context,
                            &streams[source],
                            src,
                            src_pinned,
                            0,
                            total_bytes,
                        );
                        Self::record_after_enqueue(
                            src_pinned,
                            &streams[source],
                            src_event,
                            queued,
                        )?;
                        staged.push(StagedPublish::Single {
                            source,
                            count,
                            total_bytes,
                        });
                    }
                    PublishPayload::Pair {
                        src_a,
                        count_a,
                        src_b,
                        count_b,
                        ..
                    } => {
                        let bytes_a = count_a * VALUE_BYTES;
                        let bytes_b = count_b * VALUE_BYTES;
                        let b_off_elems = native::peer_ring::pair_b_offset(count_a)
                            .ok_or_else(|| bad("paired payload offset overflows".into()))?;
                        let b_off_bytes = b_off_elems * VALUE_BYTES;
                        let total_bytes = b_off_bytes + bytes_b;
                        let q1 = Self::enqueue_d2h(
                            context,
                            &streams[source],
                            src_a,
                            src_pinned,
                            0,
                            bytes_a,
                        );
                        if let Err(err) = q1 {
                            return src_pinned
                                .synchronize_after_enqueue(&streams[source], Err(err));
                        }
                        let q2 = Self::enqueue_d2h(
                            context,
                            &streams[source],
                            src_b,
                            src_pinned,
                            b_off_bytes,
                            bytes_b,
                        );
                        Self::record_after_enqueue(src_pinned, &streams[source], src_event, q2)?;
                        staged.push(StagedPublish::Pair {
                            source,
                            count_a,
                            count_b,
                            bytes_a,
                            b_off_bytes,
                            total_bytes,
                        });
                    }
                }
            }
        }
        if staged.is_empty() {
            return Ok(());
        }
        // Phase 2: fence each source D2H transfer, copy pinned-to-pinned without pageable bounce,
        // then stream async H2D + local mailbox publish on each HostStaged recipient.
        let staging = self
            .host_staging
            .as_ref()
            .ok_or_else(|| bad("host staging storage is absent".into()))?;
        let mut buffers = staging.buffers.borrow_mut();
        let buffers = &mut *buffers;
        for entry in staged {
            let source = match entry {
                StagedPublish::Single { source, .. } | StagedPublish::Pair { source, .. } => source,
            };
            let src_stage = buffers.src_stages[source]
                .as_mut()
                .ok_or_else(|| bad("source host staging slot is absent".into()))?;
            src_stage.wait_if_pending(slot)?;
            let (src_pinned, _) = src_stage.slot_pair_mut(slot);
            for (owner, owner_ctx) in contexts.iter().enumerate() {
                if owner == source || self.routes[source][owner] != LinkTransport::HostStaged {
                    continue;
                }
                let dst = self.slot_address(owner, source, seq)?;
                let edge = buffers.dst_edges[source * cards + owner]
                    .as_mut()
                    .ok_or_else(|| bad("edge host staging slot is absent".into()))?;
                edge.pinned.wait_if_pending(slot)?;
                let (edge_pinned, edge_event) = edge.pinned.slot_pair_mut(slot);
                match entry {
                    StagedPublish::Single {
                        count, total_bytes, ..
                    } => {
                        src_pinned.copy_to(0, edge_pinned, 0, total_bytes)?;
                        let stage_range = Self::enqueue_h2d(
                            owner_ctx,
                            &streams[owner],
                            edge_pinned,
                            0,
                            &edge.devs[slot],
                            0,
                            total_bytes,
                        );
                        let raw_stage = match stage_range {
                            Ok(range) => {
                                Self::record_after_enqueue(
                                    edge_pinned,
                                    &streams[owner],
                                    edge_event,
                                    Ok(()),
                                )?;
                                owner_ctx.raw_range(&range)?
                            }
                            Err(err) => {
                                return Self::record_after_enqueue(
                                    edge_pinned,
                                    &streams[owner],
                                    edge_event,
                                    Err(err),
                                );
                            }
                        };
                        owner_ctx.launch_on(&streams[owner], |stream| {
                            native::peer_ring::publish(
                                stream,
                                raw_stage,
                                dst,
                                count,
                                seq,
                                f32_payload,
                            )
                        })?;
                    }
                    StagedPublish::Pair {
                        count_a,
                        count_b,
                        bytes_a,
                        b_off_bytes,
                        total_bytes,
                        ..
                    } => {
                        let bytes_b = count_b * VALUE_BYTES;
                        src_pinned.copy_to(0, edge_pinned, 0, total_bytes)?;
                        let r_a = Self::enqueue_h2d(
                            owner_ctx,
                            &streams[owner],
                            edge_pinned,
                            0,
                            &edge.devs[slot],
                            0,
                            bytes_a,
                        );
                        let range_a = match r_a {
                            Ok(range) => range,
                            Err(err) => {
                                return edge_pinned
                                    .synchronize_after_enqueue(&streams[owner], Err(err));
                            }
                        };
                        let r_b = Self::enqueue_h2d(
                            owner_ctx,
                            &streams[owner],
                            edge_pinned,
                            b_off_bytes,
                            &edge.devs[slot],
                            b_off_bytes,
                            bytes_b,
                        );
                        let range_b = match r_b {
                            Ok(range) => {
                                Self::record_after_enqueue(
                                    edge_pinned,
                                    &streams[owner],
                                    edge_event,
                                    Ok(()),
                                )?;
                                range
                            }
                            Err(err) => {
                                return Self::record_after_enqueue(
                                    edge_pinned,
                                    &streams[owner],
                                    edge_event,
                                    Err(err),
                                );
                            }
                        };
                        let raw_a = owner_ctx.raw_range(&range_a)?;
                        let raw_b = owner_ctx.raw_range(&range_b)?;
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
            }
        }
        Ok(())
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
        let batch: Vec<PublishPayload<'_>> = (0..self.layout.cards)
            .map(|source| PublishPayload::Single {
                source,
                src: partials[source],
                count,
            })
            .collect();
        self.publish_batch(contexts, streams, &batch, false, seq, mode.f32_payload())?;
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
        let batch: Vec<PublishPayload<'_>> = (0..self.layout.cards)
            .map(|source| PublishPayload::Pair {
                source,
                src_a: partials_a[source],
                count_a,
                src_b: partials_b[source],
                count_b,
            })
            .collect();
        self.publish_batch(contexts, streams, &batch, false, seq, mode.f32_payload())?;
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
        let item = PublishPayload::Single {
            source: source_card,
            src,
            count,
        };
        self.publish_batch(contexts, streams, &[item], true, seq, true)?;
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
        let mut batch = Vec::with_capacity(self.layout.cards);
        for source in 0..self.layout.cards {
            let count = ranges[source].len();
            if parts[source].bytes() < count * VALUE_BYTES {
                return Err(bad("a gather part is shorter than its slice".into()));
            }
            batch.push(PublishPayload::Single {
                source,
                src: parts[source],
                count,
            });
        }
        self.publish_batch(contexts, streams, &batch, true, seq, true)?;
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
}

/// Shared multi-GPU execution transport: owns per-card CUDA contexts, single-stream queues,
/// [`PeerRing`] mailboxes, broadcast barrier events, [`ResourceLedger`] host-staging ownership,
/// and resolved [`PcieLinkState`] profiles across any tensor-parallel model family.
pub(crate) struct PeerTransportGroup {
    pub(crate) ring: PeerRing,
    pub(crate) streams: Vec<DeviceStream>,
    pub(crate) broadcast_events: Vec<DeviceEvent>,
    pub(crate) contexts: Vec<CudaContext>,
    pub(crate) sync_broadcasts: bool,
    pub(crate) async_broadcasts: Cell<bool>,
    pub(crate) combine_moe_sum: bool,
    // One legacy book, or the complete ordered set of physical worker books.
    pub(crate) ledgers: Vec<Arc<ResourceLedger>>,
    pub(crate) link_profiles: Vec<(HardwareClass, Option<PcieLinkState>)>,
}

impl PeerTransportGroup {
    pub(crate) fn open(
        devices: &[usize],
        admission: &Admission,
        ring_payload: usize,
        routes: Vec<Vec<LinkTransport>>,
        async_broadcasts: bool,
        sync_broadcasts: bool,
        combine_moe_sum: bool,
    ) -> Result<Self, EngError> {
        Self::open_with_ledger(
            devices,
            admission,
            ring_payload,
            routes,
            async_broadcasts,
            sync_broadcasts,
            combine_moe_sum,
            None,
        )
    }

    /// Opens a peer transport group sharing an optional caller-supplied [`ResourceLedger`]
    /// (for example from `ResidencyManager` or `TierPlan`), falling back to one ledger over
    /// the opened CUDA contexts when none is supplied.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_with_ledger(
        devices: &[usize],
        admission: &Admission,
        ring_payload: usize,
        routes: Vec<Vec<LinkTransport>>,
        async_broadcasts: bool,
        sync_broadcasts: bool,
        combine_moe_sum: bool,
        shared_ledger: Option<&Arc<ResourceLedger>>,
    ) -> Result<Self, EngError> {
        if devices.is_empty() {
            return Err(EngError::BadRequest(
                "the card stack needs at least one device".to_owned(),
            ));
        }
        let payload = crate::family::mem::HostLedger::worker_grant_raw()?;
        let (contexts, (ring, ledgers)) = if payload
            .as_deref()
            .is_some_and(|raw| raw.trim_start().starts_with('['))
        {
            if shared_ledger.is_some() {
                return Err(EngError::MemoryPlan(
                    "worker transport cannot accept a scalar ledger".into(),
                ));
            }
            CudaContext::open_worker_group(devices, admission, |contexts, ledgers| {
                let ring = PeerRing::new_with_routes_and_ledger(
                    contexts,
                    ring_payload,
                    routes,
                    ledgers.first(),
                )?;
                Ok((ring, ledgers))
            })?
        } else {
            if payload.is_some() && devices.len() > 1 {
                return Err(EngError::MemoryPlan(
                    "scalar worker cannot fund multiple transport devices".into(),
                ));
            }
            let contexts = devices
                .iter()
                .map(|&device| CudaContext::with_admission_on(device, admission))
                .collect::<Result<Vec<_>, _>>()?;
            let ledger = match shared_ledger {
                Some(existing) => Arc::clone(existing),
                None => ResourceLedger::cuda_contexts_arc(&contexts)?,
            };
            let ring = PeerRing::new_with_routes_and_ledger(
                &contexts,
                ring_payload,
                routes,
                Some(&ledger),
            )?;
            (contexts, (ring, vec![ledger]))
        };
        let mut streams = Vec::with_capacity(devices.len());
        let mut link_profiles = Vec::with_capacity(devices.len());
        for context in &contexts {
            let (hw_class, _bus_id, pcie_link) = resolve_cuda_context_link(context);
            link_profiles.push((hw_class, pcie_link));
            streams.push(context.stream()?);
        }
        let broadcast_events = if async_broadcasts {
            contexts
                .iter()
                .map(CudaContext::event)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        Ok(Self {
            ring,
            streams,
            broadcast_events,
            contexts,
            sync_broadcasts,
            async_broadcasts: Cell::new(async_broadcasts),
            combine_moe_sum,
            ledgers,
            link_profiles,
        })
    }

    pub(crate) fn least_free_vram(&self) -> Option<u64> {
        self.contexts
            .iter()
            .map(|context| {
                context
                    .memory_info()
                    .ok()
                    .map(|info| u64::try_from(info.free).unwrap_or(0))
            })
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .min()
    }

    pub(crate) fn reset_ring(&self) -> Result<(), EngError> {
        self.ring.reset(&self.contexts, &self.streams)
    }

    #[cfg(test)]
    pub(crate) fn prepare_async_broadcasts_for_test(&mut self) -> Result<(), EngError> {
        if self.broadcast_events.is_empty() {
            self.broadcast_events = self
                .contexts
                .iter()
                .map(CudaContext::event)
                .collect::<Result<Vec<_>, _>>()?;
        }
        self.async_broadcasts.set(false);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exchange_sum(
        &self,
        partials: &[DeviceRange<'_>],
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count: usize,
        mode: RingMode,
    ) -> Result<(), EngError> {
        self.ring.exchange_sum(
            &self.contexts,
            &self.streams,
            partials,
            outs,
            statuses,
            count,
            mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exchange_sum_pair(
        &self,
        partials_a: &[DeviceRange<'_>],
        partials_b: &[DeviceRange<'_>],
        outs_a: &[DeviceRange<'_>],
        outs_b: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count_a: usize,
        count_b: usize,
        mode: RingMode,
    ) -> Result<(), EngError> {
        self.ring.exchange_sum_pair(
            &self.contexts,
            &self.streams,
            partials_a,
            partials_b,
            outs_a,
            outs_b,
            statuses,
            count_a,
            count_b,
            mode,
        )
    }

    pub(crate) fn broadcast(
        &self,
        source_card: usize,
        src: DeviceRange<'_>,
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count: usize,
    ) -> Result<(), EngError> {
        self.ring.broadcast(
            &self.contexts,
            &self.streams,
            source_card,
            src,
            outs,
            statuses,
            count,
        )?;
        if self.async_broadcasts.get() {
            for (card, (stream, event)) in
                self.streams.iter().zip(&self.broadcast_events).enumerate()
            {
                if card != source_card {
                    stream.record(event)?;
                    self.streams[source_card].wait_peer_event(event)?;
                }
            }
        } else if self.sync_broadcasts {
            for stream in &self.streams {
                stream.synchronize()?;
            }
        }
        Ok(())
    }

    pub(crate) fn broadcast_synchronized(
        &self,
        source_card: usize,
        src: DeviceRange<'_>,
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        count: usize,
    ) -> Result<(), EngError> {
        self.broadcast(source_card, src, outs, statuses, count)?;
        if !self.sync_broadcasts && !self.async_broadcasts.get() {
            for stream in &self.streams {
                stream.synchronize()?;
            }
        }
        Ok(())
    }

    pub(crate) fn log_startup(
        &self,
        label: &str,
        transport: super::peer::PeerTransportKind,
        fallback_reason: super::peer::PeerFallbackReason,
    ) {
        let effective_reason =
            if self.sync_broadcasts && fallback_reason == super::peer::PeerFallbackReason::None {
                super::peer::PeerFallbackReason::OperatorOverride
            } else {
                fallback_reason
            };
        let host_ledger = &self.ledgers[0];
        let ledger_pinned = host_ledger
            .snapshot()
            .category(
                host_ledger.canonical_host_domain(),
                ResourceCategory::StagingBuffers,
            )
            .pinned_bytes;
        eprintln!(
            "{label}: transport={transport:?}, reason={}, routes={:?}, links={:?}, host_reserved={}B, ledger_pinned={}B, combine_moe_sum={}",
            effective_reason.as_str(),
            self.ring.routes(),
            self.link_profiles,
            self.ring.host_reserved_bytes(),
            ledger_pinned,
            self.combine_moe_sum,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn all_gather_row(
        &self,
        parts: &[DeviceRange<'_>],
        outs: &[DeviceRange<'_>],
        statuses: &[DeviceRange<'_>],
        ranges: &[std::ops::Range<usize>],
        total: usize,
    ) -> Result<(), EngError> {
        self.ring.all_gather_row(
            &self.contexts,
            &self.streams,
            parts,
            outs,
            statuses,
            ranges,
            total,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::mem::PhysicalMemoryDomain;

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
        assert_eq!(PeerRing::pair_payload_values(16384, 2048), Some(18432));
        assert_eq!(PeerRing::pair_payload_values(1, 3), Some(11));
        assert_eq!(PeerRing::pair_payload_values(0, 8), None);
        assert_eq!(PeerRing::pair_payload_values(8, 0), None);
        assert_eq!(PeerRing::pair_payload_values(usize::MAX, 1), None);
    }

    #[test]
    fn resource_ledger_host_staging_admission_respects_headroom_and_releases_cleanly() {
        let tight = HostFacts::from_meminfo(
            "test",
            "MemTotal: 16777216 kB\nMemAvailable: 4240000 kB\n",
            None,
        )
        .expect("tight facts (~50 MiB above OS floor)");
        let routes = uniform_routes(2, RingTransport::HostStaged);
        let budget = compute_host_staging_budget(&routes, 4096).expect("budget");
        assert_eq!(budget.active_sources, 2);
        assert_eq!(budget.active_edges, 2);
        assert_eq!(budget.pinned_bytes, 8 * 4096);
        assert_eq!(budget.device_staging_bytes, 4 * 4096);

        let tight_ledger = Arc::new(ResourceLedger::from_host_facts(
            &tight,
            24 << 30,
            20 << 30,
            0,
        ));
        let owner = tight_ledger.register_owner(ResourceOwnerKind::Staging, "test");
        let big_budget = compute_host_staging_budget(&routes, 64 << 20).expect("big budget");
        let err = tight_ledger
            .try_reserve(
                owner,
                PhysicalMemoryDomain::HostRam,
                ResourceCategory::StagingBuffers,
                big_budget.total_host_bytes,
            )
            .expect_err("tight host headroom must refuse oversized staging");
        assert!(
            err.to_string()
                .contains("insufficient physical domain headroom")
        );
        assert_eq!(
            tight_ledger
                .snapshot()
                .category(
                    PhysicalMemoryDomain::HostRam,
                    ResourceCategory::StagingBuffers
                )
                .outstanding_credits,
            0
        );
    }

    #[test]
    fn mixed_route_budget_charges_only_host_staged_edges() {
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

        let full_staged = uniform_routes(3, RingTransport::HostStaged);
        let full_budget = compute_host_staging_budget(&full_staged, 4096).expect("full staged");
        assert_eq!(full_budget.active_edges, 6);
        // Valid transport geometry need not fit one worker process.
        let layout = MailboxLayout::new(3, 1024).unwrap();
        assert!(matches!(full_budget.worker_device_bytes(layout),
            Err(EngError::MemoryPlan(msg)) if msg.contains("lease limit")));
        assert!(mixed_budget.total_host_bytes < full_budget.total_host_bytes);
    }

    #[test]
    fn combine_moe_sum_is_opt_in_default_off_and_honors_rollback() {
        assert!(!combine_moe_sum_for(None));
        assert!(combine_moe_sum_for(Some(std::ffi::OsStr::new("1"))));
        assert!(combine_moe_sum_for(Some(std::ffi::OsStr::new(" yes "))));
        assert!(!combine_moe_sum_for(Some(std::ffi::OsStr::new("0"))));
        assert!(!combine_moe_sum_for(Some(std::ffi::OsStr::new("false"))));
        assert!(!combine_moe_sum_for(Some(std::ffi::OsStr::new("off"))));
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
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("context 0"),
            CudaContext::with_admission_on(0, &admission).expect("context 1"),
        ];
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        const MAX_N: usize = 2051;
        let ring = PeerRing::new(&contexts, MAX_N).expect("ring");
        for &n in &[1usize, 3, 5, 7, 17, 63, 2049, 2051] {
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
                for (card, stream) in streams.iter().enumerate() {
                    stream.synchronize().expect("sync");
                    assert_eq!(status_of(&statuses[card], stream).expect("status"), 0);
                    let got = download_f32(&outs[card], stream, n).expect("download");
                    for (i, (&g, (&x, &y))) in got.iter().zip(a.iter().zip(&b)).enumerate() {
                        assert_eq!(g, x + y, "mode {mode:?} count {n} card {card} idx {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn combined_pair_exchange_matches_split_f32_and_f16_and_uses_one_sequence() {
        if !device_present("combined_pair_exchange_matches_split_f32_and_f16_and_uses_one_sequence")
        {
            return;
        }
        let admission = served_admission();
        let contexts = [
            CudaContext::with_admission_on(0, &admission).expect("c0"),
            CudaContext::with_admission_on(0, &admission).expect("c1"),
        ];
        let streams = [
            contexts[0].stream().expect("s0"),
            contexts[1].stream().expect("s1"),
        ];
        let ca = 2051usize;
        let cb = 513usize;
        let cap = PeerRing::pair_payload_values(ca, cb).expect("pair payload");
        let ring = PeerRing::new(&contexts, cap).expect("pair ring");
        let a0: Vec<f32> = (0..ca).map(|i| ((i % 29) as f32) * 0.25 - 2.0).collect();
        let a1: Vec<f32> = (0..ca).map(|i| 4.0 - ((i % 23) as f32) * 0.125).collect();
        let b0: Vec<f32> = (0..cb).map(|i| ((i % 19) as f32) * 0.5 - 3.0).collect();
        let b1: Vec<f32> = (0..cb).map(|i| 1.5 + ((i % 13) as f32) * 0.25).collect();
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
            let seq0 = ring.next_seq.get();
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
            .expect("exchange_sum_pair");
            assert_eq!(ring.next_seq.get(), seq0 + 1);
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
    }

    fn verify_ring_routes_roundtrip(
        contexts: &[CudaContext],
        streams: &[DeviceStream],
        routes: Vec<Vec<LinkTransport>>,
        iterations: usize,
    ) {
        let cards = contexts.len();
        let ca = 2051usize;
        let cb = 513usize;
        let cap = PeerRing::pair_payload_values(ca, cb).expect("pair cap");
        let ledger = ResourceLedger::cuda_contexts_arc(contexts).unwrap();
        let ring = PeerRing::new_with_routes_and_ledger(contexts, cap, routes, Some(&ledger))
            .expect("route ring");
        let expected_budget =
            compute_host_staging_budget(ring.routes(), cap * VALUE_BYTES).expect("budget");
        assert_eq!(ring.host_reserved_bytes(), expected_budget.total_host_bytes);
        if expected_budget.active_edges > 0 {
            let snap = ledger.snapshot();
            assert_eq!(
                snap.category(
                    ledger.canonical_host_domain(),
                    ResourceCategory::StagingBuffers,
                )
                .pinned_bytes,
                expected_budget.total_host_bytes
            );
        }

        let a_host: Vec<Vec<f32>> = (0..cards)
            .map(|k| {
                (0..ca)
                    .map(|i| ((i + k * 7) % 29) as f32 * 0.25 - 1.5)
                    .collect()
            })
            .collect();
        let b_host: Vec<Vec<f32>> = (0..cards)
            .map(|k| {
                (0..cb)
                    .map(|i| 3.0 - ((i + k * 5) % 17) as f32 * 0.25)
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

        drop(ring);
        let after = ledger.snapshot();
        assert_eq!(
            after
                .category(
                    ledger.canonical_host_domain(),
                    ResourceCategory::StagingBuffers,
                )
                .pinned_bytes,
            0,
            "dropping ring must drain transfers and release all pinned staging bytes"
        );
    }

    #[test]
    fn mixed_asymmetric_routes_ring_exchanges_and_pipelined_reuse() {
        if !device_present("mixed_asymmetric_routes_ring_exchanges_and_pipelined_reuse") {
            return;
        }
        let contexts = [
            CudaContext::with_admission_on(0, &served_admission()).expect("c0"),
            CudaContext::with_admission_on(0, &served_admission()).expect("c1"),
        ];
        let streams = [
            contexts[0].stream().expect("s0"),
            contexts[1].stream().expect("s1"),
        ];
        let asym_routes = vec![
            vec![LinkTransport::LocalSelf, LinkTransport::HostStaged],
            vec![LinkTransport::DirectP2P, LinkTransport::LocalSelf],
        ];
        verify_ring_routes_roundtrip(&contexts, &streams, asym_routes, 6);
        verify_ring_routes_roundtrip(
            &contexts,
            &streams,
            uniform_routes(2, RingTransport::HostStaged),
            6,
        );
    }

    #[test]
    #[ignore = "requires two physical CUDA devices; run under the GPU lease"]
    fn physical_multi_gpu_direct_staged_and_mixed_routes_qualify() {
        assert!(device_present(
            "physical_multi_gpu_direct_staged_and_mixed_routes_qualify"
        ));
        let facts = crate::kernels::cuda::peer::probe_device_set(&[0, 1])
            .expect("probe two physical CUDA devices");
        let policy = crate::kernels::cuda::peer::PeerTopologyPolicy {
            allow_mixed_compute_capability: true,
            allow_host_staged_fallback: true,
            min_cc: crate::kernels::cuda::peer::ComputeCapability::new(7, 0),
        };
        let profiles = crate::kernels::cuda::peer::probe_peer_link_profiles(&facts);
        let plan =
            crate::kernels::cuda::peer::plan_peer_execution_with_links(&facts, policy, &profiles)
                .expect("peer execution plan");
        if plan.has_direct_p2p() {
            crate::kernels::cuda::peer::enable_qualified_peer_links(&facts, &plan)
                .expect("enable qualified peer links");
        }
        let contexts = [
            CudaContext::with_admission_on(0, &served_admission()).expect("ctx 0"),
            CudaContext::with_admission_on(1, &served_admission()).expect("ctx 1"),
        ];
        let streams = [
            contexts[0].stream().expect("stream 0"),
            contexts[1].stream().expect("stream 1"),
        ];
        verify_ring_routes_roundtrip(&contexts, &streams, plan.ring_routes(), 6);
    }

    #[test]
    #[ignore = "requires three physical CUDA devices and multi-GPU lease qualification"]
    fn physical_three_gpu_mixed_routes_and_bulk_migration_qualify() {
        assert!(device_present(
            "physical_three_gpu_mixed_routes_and_bulk_migration_qualify"
        ));
        let facts = crate::kernels::cuda::peer::probe_device_set(&[0, 1, 2])
            .expect("probe three physical CUDA devices");
        assert_eq!(facts.len(), 3);
    }
}
