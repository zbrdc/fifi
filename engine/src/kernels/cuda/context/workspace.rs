//! The activation workspace of a CUDA context.
//!
//! The tiled matmul reads the fp16 buffer `xf`, which it packs from the f32 input `x`, and writes
//! the f32 output `y`. A [`Workspace`] keeps these three device regions in ONE allocation at the
//! offsets of [`place`], so a linear call allocates and frees nothing. Per-call
//! `cudaMalloc`/`cudaFree` pairs for the three regions took 58 percent of a token. It is the seed
//! of the resident decode's static arena. The resident decode adds streams, holds, and admission
//! sizing to this owner.
//!
//! Size. A context allocates its workspace at creation, with the sizes of its [`Admission`]. The
//! admission holds the shapes the caller admits, and the model's numbers live with the caller, not
//! here. Thus the context's live-byte count is fixed from its first line (the projector's leak
//! tests compare that count before and after a load). What a larger call does depends on the
//! admission's [`Growth`]. With `Unbounded`, a call that needs more in any region grows the
//! workspace ([`CudaContext::reserve_workspace`]). Each region becomes the larger of its old
//! and new size, and one new allocation replaces the old one. The workspace never shrinks, and a
//! failed grow is `MemoryPlan` that leaves the old workspace in place. With `Fixed`, a larger call
//! is `MemoryPlan` and nothing changes. A prefill-sized call uses a temporary `DeviceArena`
//! that frees on drop, so a 2048-token projection never keeps a gigabyte `y` for good.
//!
//! "Retire, never free": a buffer whose address a captured graph holds is never freed, moved,
//! or resized while that graph lives. A graph takes an [`ArenaHold`]
//! ([`CudaContext::workspace_hold`]). While any hold lives, a grow is refused with `BadRequest`
//! before it allocates. Thus the old allocation is never freed under a graph. The caller builds a
//! new arena (and new graphs) instead. A grow that no hold prevents frees the old allocation at
//! once (it holds old plus new bytes for a moment). A retired list for growing under graphs is
//! not built.
//!
//! Serialization. A context is `!Send` and `!Sync`, so one thread owns its workspace. `linear_rows`
//! enters the process dispatch guard first, then borrows the workspace for one call. The native
//! call, a grow, and the free of the old allocation are thus serialized with the native calls of
//! every other context. Nothing between the borrow and its release calls back into the context. A
//! nested borrow is still a typed error.

use crate::family::mem::resource_ledger::{VmmAdmission, worker_set::WorkerBacking};
use crate::family::mem::{HostFacts, HostLedger, ResourceCategory, ResourceLedger};
use crate::kernels::vmm_core::VmmSwitchConfig;
use std::rc::Rc;
use std::sync::Arc;

use super::device_arena::{ArenaHold, HoldCount};
use super::graph::ensure_closed;
use super::{ArenaBacking, CudaContext, DeviceBuffer, Lease, workspace_in_use};
use crate::EngError;
use crate::kernels::cuda::arena::{ArenaTensor, plan_arena};
use crate::kernels::cuda::native::{
    self, Activations, MAX_DIM, RawDevice, Region, TILE_COLS, TILE_ROWS, Work,
};
use crate::kernels::cuda::{ADAPTER_OPERATION, TERMINAL, native_error};

/// Byte ranges of the three regions inside the workspace allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Placement {
    pub(super) x: Region,
    pub(super) xf: Region,
    pub(super) y: Region,
    pub(super) total: usize,
}

/// One device allocation that holds the x, xf and y regions of a linear call.
pub(super) struct Workspace {
    pub(super) buffer: DeviceBuffer,
    pub(super) caps: Activations,
    pub(super) placement: Placement,
    /// Holds on this allocation. A grown workspace starts with none.
    holds: HoldCount,
    // Must retire after the buffer, including deferred CUDA frees.
    charge: Option<WorkerBacking>,
}

/// How a workspace may change size after it is allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Growth {
    /// A larger call replaces the workspace with a bigger one.
    Unbounded,
    /// A larger call is refused. The workspace keeps its allocation.
    Fixed,
}

/// One projection shape the workspace must hold: `tokens` rows of `k` values
/// against `n_rows` output rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkspaceShape {
    pub(crate) n_rows: usize,
    pub(crate) k: usize,
    pub(crate) tokens: usize,
}

/// The sizes a context allocates its workspace for, and whether a larger call may
/// grow it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Admission {
    pub(crate) shapes: Vec<WorkspaceShape>,
    pub(crate) growth: Growth,
}

impl WorkspaceShape {
    fn need(&self) -> Result<Activations, EngError> {
        self.validate()?;
        native::activation_bytes(self.n_rows, self.k, self.tokens)
            .map_err(|status| native_error(&TERMINAL, ADAPTER_OPERATION, status))
    }

    /// `BadRequest` for a shape the adapter does not accept. The checks repeat the adapter's, so a
    /// caller mistake is refused here and never reaches a native call whose rejection would latch
    /// the backend.
    fn validate(&self) -> Result<(), EngError> {
        let tile_ok = self.n_rows > 0
            && std::ffi::c_int::try_from(self.n_rows).is_ok()
            && self.n_rows.is_multiple_of(TILE_ROWS);
        let k_ok = (1..=MAX_DIM).contains(&self.k) && self.k.is_multiple_of(TILE_COLS);
        let tokens_ok = (1..=MAX_DIM).contains(&self.tokens);
        if tile_ok && k_ok && tokens_ok {
            return Ok(());
        }
        Err(EngError::BadRequest(format!(
            "cuda workspace shape of {} rows, k {} and {} tokens: rows must be a positive multiple of {TILE_ROWS} fitting a C int, k a multiple of {TILE_COLS} up to {MAX_DIM}, tokens 1 to {MAX_DIM}",
            self.n_rows, self.k, self.tokens
        )))
    }
}

impl Admission {
    pub(crate) fn workspace_bytes(&self) -> Result<u64, EngError> {
        Ok(place(self.caps()?)?.total as u64)
    }

    /// One grow keeps the old allocation live until the complete union is installed.
    pub(crate) fn replacement_bytes(&self, call: WorkspaceShape) -> Result<u64, EngError> {
        let caps = self.caps()?;
        let need = call.need()?;
        if caps.covers(need) {
            return Ok(0);
        }
        if self.growth == Growth::Fixed {
            return Err(EngError::MemoryPlan(
                "cannot plan growth of a fixed CUDA workspace".into(),
            ));
        }
        Ok(place(caps.union(need))?.total as u64)
    }

    /// The workspace sizes that hold every shape: the largest of each region.
    ///
    /// Returns `BadRequest` for no shapes or a shape the adapter would reject.
    pub(in crate::kernels::cuda) fn caps(&self) -> Result<Activations, EngError> {
        let mut caps: Option<Activations> = None;
        for shape in &self.shapes {
            let need = shape.need()?;
            caps = Some(caps.map_or(need, |sofar| sofar.union(need)));
        }
        caps.ok_or_else(|| EngError::BadRequest("cuda admission lists no shapes".to_owned()))
    }
}

/// The sizes of the served model's workspace. The tests that pin the default numbers read
/// them here.
#[cfg(test)]
pub(super) fn default_caps() -> Result<Activations, EngError> {
    crate::family::project::cuda::served_admission().caps()
}

/// Places x, xf, and y with the arena planner. All three are live for the whole call: pack reads x,
/// matmul reads xf, and matmul writes y before the copy back. They thus get one lifetime and never
/// share an address.
pub(super) fn place(caps: Activations) -> Result<Placement, EngError> {
    let whole_call = |bytes: usize| ArenaTensor {
        bytes,
        first: 0,
        last: 0,
    };
    let plan = plan_arena(&[whole_call(caps.x), whole_call(caps.xf), whole_call(caps.y)])?;
    let region = |index: usize, bytes: usize| Region {
        offset: plan.offsets[index],
        bytes,
    };
    Ok(Placement {
        x: region(0, caps.x),
        xf: region(1, caps.xf),
        y: region(2, caps.y),
        total: plan.total,
    })
}

impl Workspace {
    pub(super) fn allocate(lease: &Rc<Lease>, caps: Activations) -> Result<Self, EngError> {
        Self::provision(lease, caps, place(caps)?, None)
    }

    fn provision(
        lease: &Rc<Lease>,
        caps: Activations,
        placement: Placement,
        credit: Option<WorkerBacking>,
    ) -> Result<Self, EngError> {
        let backing =
            ArenaBacking::materialize(credit, || DeviceBuffer::allocate(lease, placement.total))?;
        Ok(Self {
            buffer: backing.buffer,
            caps,
            placement,
            holds: HoldCount::default(),
            charge: backing._credit,
        })
    }

    pub(super) fn hold(&self) -> ArenaHold {
        self.holds.take()
    }

    /// The regions as the native call takes them, inside the allocation `device`.
    pub(super) fn work<'a>(&self, device: &'a RawDevice) -> Work<'a> {
        Work {
            device,
            x: self.placement.x,
            xf: self.placement.xf,
            y: self.placement.y,
        }
    }
}

impl CudaContext {
    fn pending_workspace(
        lease: Rc<Lease>,
        caps: Activations,
        placement: Placement,
        growth: Growth,
    ) -> Self {
        let pending = Workspace {
            buffer: DeviceBuffer::empty(&lease),
            caps,
            placement,
            holds: HoldCount::default(),
            charge: None,
        };
        Self::from_workspace(lease, pending, growth)
    }

    pub(super) fn open_workspace(
        lease: Rc<Lease>,
        caps: Activations,
        growth: Growth,
    ) -> Result<Self, EngError> {
        ensure_closed("workspace construction")?;
        let placement = place(caps)?;
        let mut ctx = Self::pending_workspace(lease, caps, placement, growth);
        // Array grants use the all-card claim below. A pre-claim probe must
        // not register a scalar ledger on one of the group's devices.
        let credit = if VmmSwitchConfig::from_env()?.enabled
            && !HostLedger::worker_grant_raw()?.is_some_and(|v| v.trim_start().starts_with('['))
            && ctx.probe_vmm().supported
        {
            Some(ctx.initial_workspace_credit(placement.total)?)
        } else {
            None
        };
        let workspace = Workspace::provision(&ctx.lease, caps, placement, credit)?;
        if let Some(charge) = &workspace.charge {
            ctx.bind_step_backing(charge);
        }
        *ctx.workspace.get_mut() = workspace;
        Ok(ctx)
    }

    // The shared snapshot must precede this allocation, even on the first lease.
    fn initial_workspace_credit(&self, bytes: usize) -> Result<WorkerBacking, EngError> {
        let admission = VmmAdmission::cuda(self, None)?;
        WorkerBacking::step(
            &admission,
            ResourceCategory::ExecutionWorkspace,
            bytes as u64,
        )
    }

    // Probe with leases only. Reserve all workspaces before provisioning peer
    // buffers, then finish the contexts only after the whole group fits.
    pub(in crate::kernels::cuda) fn open_worker_group<T>(
        devices: &[usize],
        admission: &Admission,
        provision: impl FnOnce(&[Self], Vec<Arc<ResourceLedger>>) -> Result<T, EngError>,
    ) -> Result<(Vec<Self>, T), EngError> {
        ensure_closed("worker transport construction")?;
        let caps = admission.caps()?;
        let placement = place(caps)?;
        let mut contexts = Vec::with_capacity(devices.len());
        for &device in devices {
            contexts.push(Self::pending_workspace(
                Self::acquire_on(device)?,
                caps,
                placement,
                admission.growth,
            ));
        }
        let host = HostFacts::read("CUDA worker transport", "PeerTransportGroup")?;
        let (ledgers, _) = ResourceLedger::claim_cuda_worker_set(&contexts, host.budget())?;
        let credits = ledgers
            .iter()
            .map(|ledger| {
                WorkerBacking::device(
                    ledger,
                    ResourceCategory::ExecutionWorkspace,
                    placement.total as u64,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let group = provision(&contexts, ledgers)?;
        for (ctx, credit) in contexts.iter_mut().zip(credits) {
            *ctx.workspace.get_mut() =
                Workspace::provision(&ctx.lease, caps, placement, Some(credit))?;
        }
        Ok((contexts, group))
    }

    /// Grows `workspace` until it holds `need`. It is a no-op for a workspace that already holds
    /// that size.
    ///
    /// Refusals come before any allocation and leave the workspace, the live bytes, and the
    /// terminal flag untouched. A `Fixed` workspace answers `MemoryPlan` (the call does not fit).
    /// Next, a workspace under a hold answers `BadRequest` (the caller must build a new arena
    /// instead). The new allocation of a grow is made first, so a failure (`MemoryPlan`) leaves the
    /// old workspace and its sizes untouched. Callers hold the dispatch guard.
    pub(super) fn reserve_workspace(
        &self,
        workspace: &mut Workspace,
        need: Activations,
    ) -> Result<(), EngError> {
        if workspace.caps.covers(need) {
            return Ok(());
        }
        // A grow allocates and frees, which a capture window forbids; refuse before any change.
        ensure_closed("a workspace grow")?;
        if self.growth == Growth::Fixed {
            return Err(EngError::MemoryPlan(format!(
                "cuda workspace: a call needs {need:?} but this workspace is fixed at {:?}; serve it from a separate arena",
                workspace.caps
            )));
        }
        if workspace.holds.active() > 0 {
            return Err(EngError::BadRequest(
                "cuda workspace: a captured graph holds the current allocation (retire, never free); build a new arena instead of growing it"
                    .to_owned(),
            ));
        }
        let caps = workspace.caps.union(need);
        // Reserve the entire replacement while the old allocation is still live.
        let placement = place(caps)?;
        let credit = self.workspace_credit_uncached(placement.total)?;
        if workspace.charge.is_some() && credit.is_none() {
            return Err(EngError::MemoryPlan("missing CUDA workspace grant".into()));
        }
        let next = Workspace::provision(&self.lease, caps, placement, credit)?;
        #[cfg(test)]
        self.workspace_allocations
            .set(self.workspace_allocations.get() + 1);
        // No hold refers to the old allocation, so it is freed here.
        *workspace = next;
        Ok(())
    }

    /// Takes a hold on the current workspace allocation, so a grow is refused
    /// until the hold is dropped. The capture of a graph is the first caller.
    pub(crate) fn workspace_hold(&self) -> Result<ArenaHold, EngError> {
        self.ensure_usable()?;
        let workspace = self
            .workspace
            .try_borrow()
            .map_err(|_| workspace_in_use())?;
        Ok(workspace.hold())
    }
}

#[cfg(test)]
mod tests;
