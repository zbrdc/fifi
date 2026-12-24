//! The resident state owner.
//!
//! [`ResidentState`] holds the three device buffers of [`StateLayout`] for one session. These
//! buffers store DeltaNet recurrent and convolution state, the KV cache, and the persistent words
//! (`StepParams`, the result pair, the prefill status word). Addresses never change
//! after allocation (captured graphs bake them in), so there is no grow and no reallocation.
//! `reset` and `import_state` write in place. The type is thread confined because its buffers are.
//! Slot 0 is the committed state. The rows, the pending steps, and the health live in the pure
//! [`StateBook`]. The host export lives in `export`.
//!
//! Every host copy goes through `DeviceBuffer::read_at` / `write_at` (`buffer_io.rs`). These calls
//! take the `DeviceStream` that owns the work on the buffer, queue the copy behind that work,
//! and wait for that stream only. Every state call checks that the stream is the one the state was
//! allocated with (`DeviceStream::id`, `context/stream.rs`). Bytes produced on another stream (a
//! forked expert branch) must be joined into the owning stream with [`join_branches`] first.
//!
//! The device is little endian, so every value is read and written as little-endian bytes.
use crate::family::graph_state::book::{Admitted, CommitRefusal, Health, StateBook};

use std::{
    cell::RefCell,
    rc::Rc,
    sync::{Arc, OnceLock},
};

use super::{
    paging_store::{
        PagedKv,
        device_first::{DeviceCachePlan, DeviceFirstKv},
    },
    state_layout::{DeltaPool, Plane, StateLayout},
};
use crate::family::{
    kv_format::KvTransformMeta,
    mem::{
        paging_plan::PagingPlan,
        resource_ledger::{CommittedAllocation, LedgerReservation, ResourceLedger},
    },
    state_words::Word,
    step_dims::{KvMode, StepDims, StepOptions},
};
use crate::{
    EngError,
    family::{AttentionKind, project::cuda::WeightLayout},
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream,
        resident::step_params::{
            OFFSET_KV_LEN, OFFSET_KV_SLOT, OFFSET_POS, OFFSET_STATUS, OFFSET_TOKEN_ID, StepParams,
        },
    },
};

pub(crate) mod device_tip;
pub(crate) mod export;
#[cfg(test)]
mod export_tests;
pub(crate) mod grow;
pub(crate) mod pinned;
pub(crate) mod prefix;

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) mod grow_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod paged_prefix_tests;
#[cfg(all(test, feature = "native-cuda"))]
mod prefix_refusal_tests;
#[cfg(test)]
mod tests;

/// Names the element orders of `state_layout.rs`. Change it each time one of them changes.
pub(crate) const LAYOUT_TAG: &str = "qwen36-gguf-xq-1";
const F32: usize = size_of::<f32>();

// `poison_device` writes `pos`, `kv_len` and `kv_slot` as one run of 12 bytes.
const _: () = assert!(OFFSET_KV_LEN == OFFSET_POS + 4 && OFFSET_KV_SLOT == OFFSET_POS + 8);

/// One 4-byte field of the `StepParams` block. A kernel that reads or writes a single field takes
/// that 4-byte range and never the 32-byte block. Otherwise the router would OR its bit into
/// `token_id` (byte 0). `TokenId` is the id the embedding gathers. The `kv_slot` field gets a
/// variant for the first kernel that takes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepField {
    TokenId,
    Pos,
    KvLen,
    Status,
}

impl StepField {
    pub(crate) const fn offset(self) -> usize {
        match self {
            Self::TokenId => OFFSET_TOKEN_ID,
            Self::Pos => OFFSET_POS,
            Self::KvLen => OFFSET_KV_LEN,
            Self::Status => OFFSET_STATUS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StateIdentity {
    pub(crate) layout: &'static str,
    pub(crate) kv_mode: KvMode,
    pub(crate) kv_transform: KvTransformMeta,
    delta_layers: usize,
    attn_layers: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    conv_taps: usize,
    conv_dim: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl StateIdentity {
    pub(crate) fn new(dims: &StepDims, kv_mode: KvMode) -> Self {
        Self::with_kv_heads(dims, kv_mode, dims.shape.attn.heads_kv)
    }

    pub(crate) fn new_tagged(layout_tag: &'static str, dims: &StepDims, kv_mode: KvMode) -> Self {
        Self::with_kv_heads_tagged(layout_tag, dims, kv_mode, dims.shape.attn.heads_kv)
    }

    /// The sliced form: a state of `kv_heads` K/V heads per plane never
    /// identifies with a full-replica layout (or a different slice).
    pub(crate) fn with_kv_heads(dims: &StepDims, kv_mode: KvMode, kv_heads: usize) -> Self {
        Self::with_kv_heads_tagged(LAYOUT_TAG, dims, kv_mode, kv_heads)
    }

    pub(crate) fn with_kv_heads_tagged(
        layout_tag: &'static str,
        dims: &StepDims,
        kv_mode: KvMode,
        kv_heads: usize,
    ) -> Self {
        let (d, a) = (&dims.shape.delta, &dims.shape.attn);
        Self {
            layout: layout_tag,
            kv_mode,
            kv_transform: KvTransformMeta::NONE,
            delta_layers: dims.layers_of(AttentionKind::DeltaNet),
            attn_layers: dims.layers_of(AttentionKind::Full),
            value_heads: d.value_heads,
            key_dim: d.key_dim,
            value_dim: d.value_dim,
            conv_taps: d.conv_kernel - 1,
            conv_dim: d.conv_dim(),
            kv_heads,
            head_dim: a.head_dim,
        }
    }
}

/// Checked physical state sizing, retained from admission through allocation.
pub(crate) struct PagedStatePlan {
    layout: StateLayout,
    identity: StateIdentity,
    paging: PagingPlan,
    host_limit_bytes: usize,
    cache: Option<DeviceCachePlan>,
}

impl PagedStatePlan {
    pub(crate) fn check_options(options: &StepOptions) -> Result<(), EngError> {
        if options.kv_mode != KvMode::Int8G32
            || options.layout != WeightLayout::Native
            || options.tiered.is_some()
            || options.forked_experts
        {
            return Err(EngError::BadRequest(
                "paged state requires Native Int8G32 without tiered or forked experts".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn new_cached(
        dims: &StepDims,
        options: &StepOptions,
        cache: DeviceCachePlan,
    ) -> Result<Self, EngError> {
        Self::check_options(options)?;
        cache.check_geometry(dims, options.context_tokens)?;
        let layout = StateLayout::new(dims, options)?;
        if layout.delta.total == 0 || layout.kv.total == 0 {
            return Err(EngError::Checkpoint(
                "the family needs both DeltaNet and attention layers".into(),
            ));
        }
        let plan = Self {
            layout,
            identity: StateIdentity::new(dims, options.kv_mode),
            paging: PagingPlan::new(dims, options.context_tokens)?,
            host_limit_bytes: cache.host_limit(),
            cache: Some(cache),
        };
        plan.device_bytes()?;
        Ok(plan)
    }

    pub(crate) fn capacity(&self) -> usize {
        self.layout.kv.capacity
    }
    pub(crate) fn cache_rows(&self) -> Option<usize> {
        self.cache.as_ref().map(DeviceCachePlan::rows)
    }

    pub(crate) fn new(
        dims: &StepDims,
        options: &StepOptions,
        host_limit_bytes: usize,
    ) -> Result<Self, EngError> {
        Self::check_options(options)?;
        let layout = StateLayout::new(dims, options)?;
        if layout.delta.total == 0 || layout.kv.total == 0 {
            return Err(EngError::Checkpoint(
                "the family needs both DeltaNet and attention layers".to_owned(),
            ));
        }
        let paging = PagingPlan::new(dims, options.context_tokens)?;
        let minimum = PagedKv::minimum_host_bytes(&paging)?;
        if minimum > host_limit_bytes {
            return Err(EngError::MemoryPlan(format!(
                "paged state needs at least {minimum} host bytes; limit is {host_limit_bytes}"
            )));
        }
        let plan = Self {
            layout,
            identity: StateIdentity::new(dims, options.kv_mode),
            paging,
            host_limit_bytes,
            cache: None,
        };
        plan.device_bytes()?;
        Ok(plan)
    }

    pub(crate) fn page_cells(&self) -> usize {
        self.paging.group_cells
    }

    pub(crate) fn device_bytes(&self) -> Result<usize, EngError> {
        let kv_bytes = match &self.cache {
            Some(cache) => cache.device_bytes()?,
            None => self.paging.device_bytes,
        };
        self.layout
            .delta
            .total
            .checked_add(self.layout.words.total)
            .and_then(|bytes| bytes.checked_add(kv_bytes))
            .ok_or_else(|| EngError::MemoryPlan("paged state device size overflows".to_owned()))
    }
}

enum KvStorage {
    Resident(DeviceBuffer),
    Paged {
        store: Box<RefCell<PagedKv>>,
        device_bytes: usize,
    },
    Cached {
        store: Box<RefCell<DeviceFirstKv>>,
        device_bytes: usize,
    },
}

enum StateFunding {
    Late(OnceLock<Option<CommittedAllocation>>),
    Reserved(Option<LedgerReservation>),
    Funded(Option<CommittedAllocation>),
}

impl Drop for StateFunding {
    fn drop(&mut self) {
        match self {
            Self::Late(_) => {}
            Self::Reserved(charge) => CudaContext::retire_after_device_frees(charge.take()),
            Self::Funded(charge) => CudaContext::retire_after_device_frees(charge.take()),
        }
    }
}

/// The logical state and its selected physical KV owner. Paged serving/snapshots are staged.
pub(crate) struct ResidentState {
    // Declaration order is drop order: the larger KV pool goes first.
    kv: KvStorage,
    delta: DeviceBuffer,
    words: DeviceBuffer,
    layout: StateLayout,
    identity: StateIdentity,
    // Import-compatible layouts do not identify the same physical KV owner.
    instance: Rc<()>,
    book: StateBook,
    resident_tip: Option<device_tip::DeviceTipKey>,
    // Drop after the three device buffers, including when initialization fails.
    funding: StateFunding,
}

impl ResidentState {
    /// Allocates the buffers and zeroes the DeltaNet state and the words, ordered on `stream`,
    /// which becomes the owning stream. `Int8G32` allocates the four KV8 planes of
    /// `state_layout.rs` and zeroes their codes and scales. Thus a cell that no step appended holds
    /// scale 0 and code 0 (it dequantizes to 0, never NaN). The `Fp16` path is unchanged (its KV
    /// plane holds no valid row until a step appends one, as before).
    pub(crate) fn allocate(
        context: &CudaContext,
        stream: &DeviceStream,
        dims: &StepDims,
        options: &StepOptions,
    ) -> Result<Self, EngError> {
        Self::allocate_with_kv_heads(context, stream, dims, options, dims.shape.attn.heads_kv)
    }

    /// The sliced form: the KV pool holds only `kv_heads` heads per plane (a multi-device card's
    /// own K/V head groups). The identity records the slice so it never imports into a differently
    /// shaped layout.
    pub(crate) fn allocate_with_kv_heads(
        context: &CudaContext,
        stream: &DeviceStream,
        dims: &StepDims,
        options: &StepOptions,
        kv_heads: usize,
    ) -> Result<Self, EngError> {
        Self::allocate_with_kv_heads_tagged(LAYOUT_TAG, context, stream, dims, options, kv_heads)
    }

    pub(crate) fn allocate_with_kv_heads_tagged(
        layout_tag: &'static str,
        context: &CudaContext,
        stream: &DeviceStream,
        dims: &StepDims,
        options: &StepOptions,
        kv_heads: usize,
    ) -> Result<Self, EngError> {
        let layout = StateLayout::new_with_kv_heads(dims, options, kv_heads)?;
        if layout.delta.total == 0 || layout.kv.total == 0 {
            return Err(EngError::Checkpoint(
                "the family needs both DeltaNet and attention layers".to_owned(),
            ));
        }
        let mut funding = if let Some(ledger) =
            ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(context))?
        {
            context.ensure_uncaptured("resident state construction")?;
            context.require_uncached_backing()?;
            context.check_launch_stream(stream)?;
            StateFunding::Reserved(Some(ledger.reserve_worker_state(layout.bytes()? as u64)?))
        } else {
            StateFunding::Late(OnceLock::new())
        };
        let delta = context.allocate(layout.delta.total)?;
        let kv = context.allocate(layout.kv.total)?;
        let words = context.allocate(layout.words.total)?;
        if let StateFunding::Reserved(slot) = &mut funding {
            let backed = [&delta, &kv, &words]
                .iter()
                .map(|buf| buf.physical_device_bytes() as u64)
                .sum::<u64>();
            if backed != layout.bytes()? as u64 {
                return Err(EngError::MemoryPlan(
                    "resident backing differs from the reserved layout".into(),
                ));
            }
            let credit = slot
                .take()
                .expect("new resident state owns its reservation");
            match credit.commit_bytes(backed, backed, backed) {
                Ok(allocation) => funding = StateFunding::Funded(Some(allocation)),
                Err((credit, err)) => {
                    *slot = Some(credit);
                    return Err(EngError::MemoryPlan(format!(
                        "resident state commit: {err}"
                    )));
                }
            }
        }
        let book = StateBook::new(layout.kv.capacity, stream.id());
        let mut state = Self {
            kv: KvStorage::Resident(kv),
            delta,
            words,
            layout,
            identity: StateIdentity::with_kv_heads_tagged(
                layout_tag,
                dims,
                options.kv_mode,
                kv_heads,
            ),
            instance: Rc::new(()),
            book,
            resident_tip: None,
            funding,
        };
        if matches!(options.kv_mode, KvMode::Int8G32) {
            state.clear_kv(stream)?;
        }
        state.reset(stream)?;
        Ok(state)
    }

    pub(crate) fn layout(&self) -> &StateLayout {
        &self.layout
    }

    /// Physical KV device bytes. Paged mode holds only its two transfer slots.
    pub(crate) fn kv_bytes(&self) -> usize {
        match &self.kv {
            KvStorage::Resident(buffer) => buffer.bytes(),
            KvStorage::Paged { device_bytes, .. } | KvStorage::Cached { device_bytes, .. } => {
                *device_bytes
            }
        }
    }

    /// Physical device backing of this private state by
    /// `(GlobalKv, SlidingWindowKv, RecurrentState)`. Returns `None` for paged/cached KV owners
    /// whose physical backing belongs to a store, so an unknown figure stays absent.
    pub(crate) fn category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
        if !matches!(self.kv, KvStorage::Resident(_)) {
            return None;
        }
        Some((
            self.kv_bytes() as u64,
            0,
            (self.delta.bytes() as u64).saturating_add(self.words.bytes() as u64),
        ))
    }

    /// Materialized `(GlobalKv, SlidingWindowKv)` bytes for `materialized_rows` positions.
    pub(crate) fn category_occupied_bytes(&self, materialized_rows: usize) -> Option<(u64, u64)> {
        if !matches!(self.kv, KvStorage::Resident(_)) {
            return None;
        }
        let per_position = self
            .layout
            .kv
            .canonical_kv_layout()
            .ok()?
            .kv_bytes_per_position()
            .ok()?;
        let rows = materialized_rows.min(self.layout.kv.capacity) as u64;
        Some((
            rows.saturating_mul(per_position)
                .min(self.kv_bytes() as u64),
            0,
        ))
    }

    /// Opens a fresh ledger after state allocation for fixed loads.
    pub(crate) fn bind_after_load(
        &self,
        ctx: &CudaContext,
    ) -> Result<Arc<ResourceLedger>, EngError> {
        if let Some(ledger) = ctx.backing_ledger()? {
            self.bind_post_allocation_ledger(&ledger);
            Ok(ledger)
        } else {
            let ledger = ResourceLedger::cuda_arc(ctx)?;
            self.bind_resource_ledger(&ledger);
            Ok(ledger)
        }
    }

    /// Binds this resident state's host backing (in paged or device-first cached mode) and physical
    /// accelerator buffers to an authoritative shared [`ResourceLedger`].
    pub(crate) fn bind_resource_ledger(
        &self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        // Eager worker states skip the late-binding path. Check the actual
        // argument against the committed charge before that early return.
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        if let StateFunding::Funded(Some(charge)) = &self.funding {
            charge.assert_funded_by(ledger);
        }
        self.bind_resource_ledger_with(ledger, true);
    }

    /// Attributes newly allocated post-snapshot KV and recurrent buffers onto `ledger` without
    /// consuming startup baseline.
    pub(crate) fn bind_post_allocation_ledger(
        &self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    ) {
        self.bind_resource_ledger_with(ledger, false);
    }

    fn bind_resource_ledger_with(
        &self,
        ledger: &Arc<crate::family::mem::resource_ledger::ResourceLedger>,
        adopt_preallocated: bool,
    ) {
        use crate::family::mem::resource_ledger::{ResourceCategory, ResourceOwnerKind};

        match &self.kv {
            KvStorage::Paged { store, .. } => store.borrow().bind_resource_ledger(ledger),
            KvStorage::Cached { store, .. } => store.borrow().bind_resource_ledger(ledger),
            KvStorage::Resident(_) => {}
        }
        let StateFunding::Late(allocation) = &self.funding else {
            return;
        };
        let _ = allocation.get_or_init(|| {
            let dev = ledger.canonical_device_domain();
            if ledger.domain_capacity(dev) == 0 {
                return None;
            }
            let total = (self.kv_bytes() as u64)
                .saturating_add(self.delta.bytes() as u64)
                .saturating_add(self.words.bytes() as u64);
            if total == 0 {
                return None;
            }
            let owner = ledger.register_owner(ResourceOwnerKind::PagedKv, "resident_state");
            Some(if adopt_preallocated {
                ledger.adopt_preallocated(owner, dev, ResourceCategory::GlobalKv, total)
            } else {
                ledger.record_committed(owner, dev, ResourceCategory::GlobalKv, total)
            })
        });
    }

    pub(crate) fn cached_store(&self) -> Option<&RefCell<DeviceFirstKv>> {
        match &self.kv {
            KvStorage::Cached { store, .. } => Some(store),
            _ => None,
        }
    }

    pub(crate) fn paged_store(&self) -> Result<&RefCell<PagedKv>, EngError> {
        match &self.kv {
            KvStorage::Paged { store, .. } => Ok(store),
            KvStorage::Resident(_) | KvStorage::Cached { .. } => Err(EngError::BadRequest(
                "paged mixer resources require a paged state".to_owned(),
            )),
        }
    }

    fn resident_kv(&self) -> Result<&DeviceBuffer, EngError> {
        match &self.kv {
            KvStorage::Resident(buffer) => Ok(buffer),
            KvStorage::Paged { .. } | KvStorage::Cached { .. } => Err(EngError::BadRequest(
                "paged state has no full resident KV plane; snapshot/mixer integration is pending"
                    .to_owned(),
            )),
        }
    }

    pub(crate) fn identity(&self) -> &StateIdentity {
        &self.identity
    }

    pub(crate) fn kv_transform(&self) -> KvTransformMeta {
        self.identity.kv_transform
    }

    /// Arms an opt-in KV basis/quantization transform on an empty resident state. Fails closed for
    /// already-committed tokens or a transform that disagrees with `kv_mode` or `head_dim`.
    #[allow(
        dead_code,
        reason = "armed by qualification harnesses and device tests before serving promotion"
    )]
    pub(crate) fn set_kv_transform(&mut self, tx: KvTransformMeta) -> Result<(), EngError> {
        if self.book.tokens() != 0 {
            return Err(EngError::BadRequest(
                "kv transform: cannot change transform after tokens are committed".to_owned(),
            ));
        }
        let fmt = self.identity.kv_mode.format();
        tx.validate_for_formats(fmt, Some(fmt), self.layout.kv.head_dim as u64)?;
        if tx.repr.is_native() && !tx.is_none() && self.identity.kv_mode != KvMode::Int8G32 {
            return Err(EngError::BadRequest(format!(
                "kv transform: native {:?} transform requires Int8G32 kv_mode (got {:?})",
                tx.tag(),
                self.identity.kv_mode
            )));
        }
        self.identity.kv_transform = tx;
        self.resident_tip = None;
        Ok(())
    }

    pub(in crate::family) fn health(&self) -> Health {
        self.book.health()
    }

    pub(crate) fn tokens(&self) -> usize {
        self.book.tokens()
    }

    pub(crate) fn delta_rec(
        &self,
        slot: usize,
        ordinal: usize,
    ) -> Result<DeviceRange<'_>, EngError> {
        let pool = self.layout.delta;
        let bytes = pool.rec_values * F32;
        self.delta.range(pool.rec_offset(slot, ordinal)?, bytes)
    }

    pub(crate) fn delta_conv(
        &self,
        slot: usize,
        ordinal: usize,
    ) -> Result<DeviceRange<'_>, EngError> {
        let pool = self.layout.delta;
        let bytes = pool.conv_values * F32;
        self.delta.range(pool.conv_offset(slot, ordinal)?, bytes)
    }

    /// One whole plane (capacity positions) of the `ordinal`-th attention layer's KV cache.
    pub(crate) fn kv_plane(
        &self,
        ordinal: usize,
        plane: Plane,
    ) -> Result<DeviceRange<'_>, EngError> {
        let (offset, bytes) = self.layout.kv.plane_extent(ordinal, plane)?;
        self.resident_kv()?.range(offset, bytes)
    }

    pub(crate) fn word(&self, word: Word) -> Result<DeviceRange<'_>, EngError> {
        self.words.range(word.offset(), word.bytes())
    }

    /// One 4-byte field of `StepParams` as a checked range, for the kernels that take a single
    /// word: `attn_prep` (`Pos`, `Status`), `attn_decode` (`KvLen`), the router (`Status`).
    pub(crate) fn step_field(&self, field: StepField) -> Result<DeviceRange<'_>, EngError> {
        self.words
            .range(Word::StepParams.offset() + field.offset(), 4)
    }

    /// The `status` word: every status writer ORs its bit into this range only.
    pub(crate) fn step_status(&self) -> Result<DeviceRange<'_>, EngError> {
        self.step_field(StepField::Status)
    }

    /// Admits one more step of `advance` rows (`ensure_rows` over the whole look-ahead window)
    /// and returns the host mirror of the device `pos` word at its start, for `attn_prep`'s
    /// `admit_pos`. Per-row order in stage 1: `write_step_params`, `enqueue_rows`, `run_block`,
    /// `commit_step`. Any `Err` from `run_block` means `poison`.
    pub(in crate::family) fn enqueue_rows(&mut self, advance: usize) -> Result<Admitted, EngError> {
        let admitted = self.book.enqueue(advance)?;
        self.invalidate_tip_before_write();
        Ok(admitted)
    }

    /// Takes back the newest `enqueue_rows` after a step failure before `run_block` queued
    /// anything. After an `Err` from `run_block`, call `poison` instead.
    pub(crate) fn cancel_enqueue(&mut self) -> Result<(), EngError> {
        self.book.cancel_last()
    }

    /// Commits the oldest pending step after the host read its result pair. `status` is the pair's
    /// status word. **In stage 1 any non-zero status bit (1, 2, 4, 8 or unknown) poisons the
    /// state** and commits nothing. The refusal is the wrapper's status class (`Backend`,
    /// `StepStatus::error()`, precedence 4 > 8 > 1 > 2) behind `CommitRefusal::Status`.
    /// That variant converts to `EngError` with that class. Stage 1 commits whole steps only
    /// (`accepted` equals the step's advance). A lower count means the step already ran and cannot
    /// be undone. The DeltaNet slot is then ahead of `tokens`, with no per-row snapshot.
    /// Thus `CommitRefusal::Partial` POISONS too. Any other refusal changes nothing.
    pub(crate) fn commit_step(
        &mut self,
        accepted: usize,
        status: i32,
    ) -> Result<(), CommitRefusal> {
        self.book.commit(accepted, status)
    }

    /// Admits a step of `advance` rows into the state book (rule 1 of `book.rs`). The card session
    /// enqueues its one-row steps so the books carry the token count the prefix export reads.
    pub(crate) fn enqueue_step(&mut self, advance: usize) -> Result<(), EngError> {
        self.book.enqueue(advance).map(|_| ())
    }

    /// Marks the state untrustworthy until the next `reset` or a successful `import_state`. The
    /// executor calls it for ANY non-zero status bit of a step or prefill report (1, 2, 4, 8
    /// or unknown bits). The executor also calls it for any error after the first kernel call of a
    /// step. Host flag only: it stops new work at `enqueue_rows` and gates commit, export,
    /// and `revalidate`. It cannot cancel kernels already queued. See `poison_device`.
    pub(crate) fn poison(&mut self) {
        self.resident_tip = None;
        self.book.poison();
    }

    /// `poison`, plus a write of -1 into `pos`, `kv_len`, and `kv_slot` (12 bytes). `status`
    /// and `token_id` stay, so mask bits the host still needs survive. The write is queued on
    /// `stream` BEHIND everything already queued, so it cannot stop replays that were queued
    /// before it. Those earlier replays run on valid words and their results are discarded. It
    /// protects kernel calls queued after it (graph replays that bypass `enqueue_rows`). Their
    /// consumers find an invalid word and stop, which is the poison-consumer rule. The caller must
    /// stop enqueuing, synchronize the stream before it reads anything, and `reset`. The call
    /// blocks the host (`write_at`).
    #[expect(dead_code, reason = "first caller: prefill (0049)")]
    pub(crate) fn poison_device(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        self.book.begin_poison_device(stream.id())?;
        self.resident_tip = None;
        let poison = [0xFF_u8; 12];
        self.words
            .write_at(stream, Word::StepParams.offset() + OFFSET_POS, &poison)
    }

    /// Opens a prefill chunk: decode steps are refused until `revalidate`.
    pub(crate) fn begin_prefill(&mut self) -> Result<(), EngError> {
        self.book.begin_prefill()?;
        self.invalidate_tip_before_write();
        Ok(())
    }

    /// Publishes `tokens` committed rows after a clean prefill chunk. Allowed only from a prefill
    /// opened by `begin_prefill`: a state poisoned by a status report stays poisoned until reset.
    /// `prefill_status` is the prefill status word the caller read after joining every other stream
    /// into `stream`. A non-zero word poisons. This call waits for `stream` itself, so the chunk's
    /// writes have finished. A failed wait poisons. A start block is owed afterwards.
    #[cfg_attr(not(test), expect(dead_code, reason = "first caller: prefill (0049)"))]
    pub(crate) fn revalidate(
        &mut self,
        stream: &DeviceStream,
        tokens: usize,
        prefill_status: i32,
    ) -> Result<(), EngError> {
        self.book.begin_revalidate(stream.id())?;
        stream.synchronize().inspect_err(|_| self.book.poison())?;
        self.book.revalidate(tokens, prefill_status)
    }

    /// Zeroes the prefill status word via a 4-byte stream-ordered async `DeviceBuffer::zero_at`
    /// (`cudaMemsetAsync`) of `Word::PrefillStatus`, ordered on `stream` behind any queued work.
    /// Called at chunk open, right after `begin_prefill`. The stream is drained at a chunk boundary
    /// because the previous chunk ended with its status read. Thus a bit left by an earlier chunk
    /// cannot fail this one. A failed enqueue leaves the state `PrefillOpen`, not poisoned. An open
    /// chunk already refuses decode, commit, export, and a new `begin_prefill`. `reset` accepts any
    /// health, and the driver poisons on any error of the chunk body.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "first caller: the chunked prefill driver")
    )]
    pub(crate) fn clear_prefill_status(&self, stream: &DeviceStream) -> Result<(), EngError> {
        self.book
            .begin_prefill_word(stream.id(), "clear_prefill_status")?;
        self.words.zero_at(stream, Word::PrefillStatus.offset(), 4)
    }

    /// Reads the prefill status word after the chunk's work, once per chunk, at chunk close. It
    /// performs one ordered 4-byte D2H on `stream`, after joining every other stream into `stream`,
    /// as `revalidate` requires of its caller. `read_at` queues the copy behind the chunk's kernel
    /// calls and waits for the stream, the sync pattern of every host copy of this type. The value
    /// goes to `revalidate` as `prefill_status`, which maps it (`status_error`, precedence 4 > 8 >
    /// 1 > 2). A failed read leaves the state `PrefillOpen`, not poisoned, for the same reasons
    /// as a failed clear.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "first caller: the chunked prefill driver")
    )]
    pub(crate) fn read_prefill_status(&self, stream: &DeviceStream) -> Result<i32, EngError> {
        self.book
            .begin_prefill_word(stream.id(), "read_prefill_status")?;
        let mut word = [0u8; 4];
        self.words
            .read_at(stream, Word::PrefillStatus.offset(), &mut word)?;
        Ok(i32::from_le_bytes(word))
    }

    /// Writes the start block of a step chain (`StepParams::new(token, pos)`), ordered on `stream`.
    /// Call this only at a committed boundary with `pos == tokens`. With replays in flight the
    /// device owns the words (token chaining). A `pos` that differs from the host mirror attends
    /// over rows that were never written. Stage 1 per-row order: this call, then `enqueue_rows`,
    /// `run_block`, `commit_step`. Required after a reset, an import, and a prefill: `enqueue_rows`
    /// refuses until it runs. A failed write poisons the state (rule 3).
    pub(crate) fn write_step_params(
        &mut self,
        stream: &DeviceStream,
        params: &StepParams,
    ) -> Result<(), EngError> {
        self.book.begin_write_params(stream.id(), params)?;
        self.words
            .write_at(stream, Word::StepParams.offset(), &params.to_bytes())
            .inspect_err(|_| self.book.poison())?;
        self.book.params_written();
        Ok(())
    }

    /// Stream-ordered non-blocking twin of [`Self::write_step_params`] for batched windows.
    pub(crate) fn write_step_params_enqueue(
        &mut self,
        stream: &DeviceStream,
        params: &StepParams,
    ) -> Result<(), EngError> {
        self.book.begin_write_params(stream.id(), params)?;
        self.words
            .write_at_enqueue(stream, Word::StepParams.offset(), &params.to_bytes())
            .inspect_err(|_| self.book.poison())?;
        self.book.params_written();
        Ok(())
    }

    /// Returns the 4-byte device range holding this sequence's `StepParams.status` word so callers
    /// can coalesce status readback into a single pinned D2H wait alongside drawn tokens.
    pub(crate) fn step_status_range(&self) -> Result<DeviceRange<'_>, EngError> {
        self.words
            .range(Word::StepParams.offset() + OFFSET_STATUS, size_of::<i32>())
    }

    pub(crate) fn check_block(&self, stream: &DeviceStream) -> Result<(), EngError> {
        self.book.begin_block(stream.id())
    }

    /// The book guard of the chunk body: the owning stream and an open prefill chunk. `check_block`
    /// requires `Valid` and refuses every chunk.
    pub(crate) fn check_chunk(&self, stream: &DeviceStream) -> Result<(), EngError> {
        self.book.begin_prefill_word(stream.id(), "run_chunk")
    }

    /// Zeroes every DeltaNet slot and the words in place, ordered on `stream`, and forgets the KV
    /// positions and the pending steps. The fills run behind all work queued on the stream.
    ///
    /// Reset invariant under Int8G32: a reset leaves the STALE codes and scales in every cell >=
    /// the new kv_len. Nothing rewrites or clears them. That is correct only
    /// because `attn_decode_q8` reads cells `[0, kv_len)`, and every cell it reads was appended in
    /// the CURRENT session before that read. `pos` restarts at 0 after the reset. Thus the decode
    /// at position p (kv_len = p + 1) reads exactly the cells that tokens 0..=p of this session
    /// appended. The step device test pins it: 64 tokens of a foreign prompt, a reset, then P5 is
    /// bitwise a fresh session's P5.
    pub(crate) fn reset(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        let valid = self.health() == Health::Valid;
        self.book.begin_reset(stream.id())?;
        if let KvStorage::Paged { store, .. } = &self.kv {
            store
                .try_borrow_mut()
                .map_err(|_| EngError::BadRequest("paged state is already borrowed".to_owned()))?
                .invalidate(stream)?;
        }
        if let KvStorage::Cached { store, .. } = &self.kv {
            store
                .try_borrow_mut()
                .map_err(|_| EngError::BadRequest("cached state is already borrowed".into()))?
                .invalidate(stream)?;
        }
        if !valid {
            self.resident_tip = None;
        }
        self.clear_delta(stream, 0)?;
        self.clear_words(stream)?;
        self.book.finish_overwrite(0);
        Ok(())
    }

    /// Zeroes every DeltaNet slot from `first_slot` on, ordered on `stream`. This uses one
    /// stream-ordered device-side fill per record/conv block. The fills run behind all work queued
    /// on the stream. The host never pages zeros in and never syncs per chunk. The pageable storm
    /// this replaced could wedge a `cuStreamSynchronize` on the patched libcuda at deep contexts.
    fn clear_delta(&self, stream: &DeviceStream, first_slot: usize) -> Result<(), EngError> {
        for (offset, bytes) in delta_clear_ranges(&self.layout.delta, first_slot)? {
            self.delta.zero_at(stream, offset, bytes)?;
        }
        Ok(())
    }

    /// Zeroes the whole KV pool in place, ordered on `stream`, as ONE device-side fill. The fill
    /// runs behind all work queued on the stream. The Int8G32 codes and scales start at 0.
    fn clear_kv(&self, stream: &DeviceStream) -> Result<(), EngError> {
        self.resident_kv()?.zero_at(stream, 0, self.layout.kv.total)
    }

    fn clear_words(&self, stream: &DeviceStream) -> Result<(), EngError> {
        self.words.zero_at(stream, 0, self.layout.words.total)
    }

    fn park_kv_and_delta(
        &self,
    ) -> Result<(&DeviceBuffer, &DeviceBuffer, StateLayout, usize), EngError> {
        Ok((
            self.resident_kv()?,
            &self.delta,
            self.layout,
            self.book.tokens(),
        ))
    }

    fn park_begin_export(&self, stream: &DeviceStream) -> Result<(), EngError> {
        self.book.begin_export(stream.id())
    }

    fn park_begin_import(&mut self, stream: &DeviceStream) -> Result<(), EngError> {
        self.resident_kv()?;
        self.book.begin_import(stream.id(), true)?;
        self.resident_tip = None;
        self.clear_words(stream)?;
        self.clear_delta(stream, 1)
    }

    /// Exports a semantic GDN anchor from this resident state into `park`.
    pub(crate) fn park_save_anchor(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        park: &mut crate::family::session_park::SessionParkStore,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        self.park_begin_export(stream)?;
        let (kv, d, ly, fed) = self.park_kv_and_delta()?;
        let tgt = crate::family::session_park::Qwen36AnchorTarget::new(ctx, stream, kv, d, &ly);
        park.save_qwen36_anchor(tgt, fed, key, kind, cancel)
    }

    /// Restores a matching semantic GDN anchor into this resident state. Returns `Err((err, true))`
    /// on an import error so the caller resets the device state.
    pub(crate) fn park_restore_anchor(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        park: &mut crate::family::session_park::SessionParkStore,
        prompt: &[u32],
        limit: usize,
        allow_exact: bool,
    ) -> Result<usize, (EngError, bool)> {
        let cap = self.layout.kv.capacity;
        let mut import_failed = false;
        park.restore_qwen36_anchor_with_exact(cap, prompt, limit, allow_exact, |p, a, l| {
            self.park_begin_import(stream)
                .and_then(|()| {
                    let (kv, d, ly, _) = self.park_kv_and_delta()?;
                    let tgt = crate::family::session_park::Qwen36AnchorTarget::new(
                        ctx, stream, kv, d, &ly,
                    );
                    p.apply_qwen36_anchor(tgt, a, l)
                })
                .inspect_err(|_| import_failed = true)
        })
        .map_err(|err| (err, import_failed))
    }

    pub(crate) fn park_finish_import(&mut self, tokens: usize) {
        self.book.finish_overwrite(tokens);
    }
}

/// The byte ranges [`ResidentState::clear_delta`] zeroes for slots `first_slot..`. This is pure
/// layout arithmetic (host-computable, no device), so the host tests pin the cover. The device half
/// is one `zero_at` per range.
fn delta_clear_ranges(
    pool: &DeltaPool,
    first_slot: usize,
) -> Result<Vec<(usize, usize)>, EngError> {
    let mut ranges = Vec::with_capacity(pool.slots.saturating_sub(first_slot) * pool.layers * 2);
    for slot in first_slot..pool.slots {
        for ordinal in 0..pool.layers {
            ranges.push((pool.rec_offset(slot, ordinal)?, pool.rec_values * F32));
            ranges.push((pool.conv_offset(slot, ordinal)?, pool.conv_values * F32));
        }
    }
    Ok(ranges)
}

/// Orders work queued on branch streams before whatever the owning stream queues next. Each branch
/// records its event and `main` waits for it (fork and join, `DeviceStream::record` and `wait`).
/// `main` must own `state`. The copies of this module wait for their own stream only. Thus a caller
/// that ran a forked step (stage 1b) joins first, also before a reset after a poison. The record
/// and its wait are queued next to each other, so one event may serve several branches.
#[expect(dead_code, reason = "first caller: the forked step (stage 1b)")]
pub(crate) fn join_branches(
    state: &ResidentState,
    main: &DeviceStream,
    branches: &[(&DeviceStream, &DeviceEvent)],
) -> Result<(), EngError> {
    state.book.begin_join(main.id())?;
    for &(branch, event) in branches {
        branch.record(event)?;
        main.wait(event)?;
    }
    Ok(())
}

impl ResidentState {
    /// Chooses host-paged KV before any full resident KV allocation.
    /// Step/mixer and packed snapshot integration remain separate delivery slices.
    pub(crate) fn allocate_paged(
        context: &CudaContext,
        stream: &DeviceStream,
        dims: &StepDims,
        options: &StepOptions,
        host_limit_bytes: usize,
    ) -> Result<Self, EngError> {
        context.ensure_uncaptured("paged state construction")?;
        context.check_launch_stream(stream)?;
        let plan = PagedStatePlan::new(dims, options, host_limit_bytes)?;
        Self::allocate_from_plan(context, stream, &plan)
    }

    pub(crate) fn allocate_from_plan(
        context: &CudaContext,
        stream: &DeviceStream,
        plan: &PagedStatePlan,
    ) -> Result<Self, EngError> {
        context.ensure_uncaptured("paged state construction")?;
        context.check_launch_stream(stream)?;
        if ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(context))?.is_some() {
            return Err(EngError::MemoryPlan(
                "worker sets do not fund paged state".into(),
            ));
        }
        let kv = match &plan.cache {
            Some(cache) => KvStorage::Cached {
                store: Box::new(RefCell::new(DeviceFirstKv::allocate(
                    context, stream, cache,
                )?)),
                device_bytes: cache.device_bytes()?,
            },
            None => KvStorage::Paged {
                store: Box::new(RefCell::new(PagedKv::allocate_planned(
                    context,
                    &plan.paging,
                    plan.host_limit_bytes,
                )?)),
                device_bytes: plan.paging.device_bytes,
            },
        };
        let delta = context.allocate(plan.layout.delta.total)?;
        let words = context.allocate(plan.layout.words.total)?;
        let mut state = Self {
            kv,
            delta,
            words,
            layout: plan.layout,
            identity: plan.identity.clone(),
            instance: Rc::new(()),
            book: StateBook::new(plan.capacity(), stream.id()),
            resident_tip: None,
            funding: StateFunding::Late(OnceLock::new()),
        };
        state.reset(stream)?;
        Ok(state)
    }
}
