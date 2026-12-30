//! Stored-byte layouts for GGUF expert records and part-major stack planning. The stack plan
//! describes kernel byte ranges. It does not allocate or dispatch.

use std::ops::Range;

use super::GgufModel;
use crate::{EngError, family::recipe::Role, weights::GgufType};

pub(in super::super::super) use crate::family::expert_bank::PartedExpertStacks as ExpertStacks;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in super::super::super) struct ExpertPart {
    pub(in super::super::super) role: Role,
    pub(in super::super::super) ty: GgufType,
    pub(in super::super::super) bytes: Range<usize>,
}

/// A packed host record, with no implied CUDA alignment or allocation policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in super::super::super) struct ExpertLayout {
    pub(in super::super::super) parts: [ExpertPart; 3],
    pub(in super::super::super) bytes: usize,
}

impl crate::family::expert_bank::PartedRecord for ExpertLayout {
    fn record_bytes(&self) -> usize {
        self.bytes
    }

    fn part_ranges(&self) -> [Range<usize>; 3] {
        [
            self.parts[0].bytes.clone(),
            self.parts[1].bytes.clone(),
            self.parts[2].bytes.clone(),
        ]
    }
}

/// Exact allocations for one device stack per layer and one reusable host record.
/// Excludes allocator overhead, other device buffers and any pinned-host store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in super::super::super) struct ExpertAllocation {
    pub(in super::super::super) layer_bytes: Vec<usize>,
    pub(in super::super::super) device_bytes: usize,
    pub(in super::super::super) staging_bytes: usize,
}

impl ExpertAllocation {
    pub(in super::super::super) fn for_model(
        model: &GgufModel,
        slots: usize,
    ) -> Result<Self, EngError> {
        if slots == 0 || slots > model.config().dims.experts as usize {
            return Err(EngError::MemoryPlan(
                "invalid GGUF expert allocation slot count".into(),
            ));
        }
        let mut layer_bytes = Vec::with_capacity(model.config().layers());
        let mut device_bytes = 0usize;
        let mut staging_bytes = 0usize;
        for layer in 0..model.config().layers() {
            let layout = ExpertLayout::for_layer(model, layer)?;
            let bytes = ExpertStacks::new(&layout, slots)?.bytes;
            device_bytes = device_bytes
                .checked_add(bytes)
                .ok_or_else(|| EngError::MemoryPlan("GGUF expert allocation overflow".into()))?;
            staging_bytes = staging_bytes.max(layout.bytes);
            layer_bytes.push(bytes);
        }
        Ok(Self {
            layer_bytes,
            device_bytes,
            staging_bytes,
        })
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in super::super::super) use crate::family::expert_bank::pinned_region::{
    ExpertProjection, ExpertProjectionInputs,
};

/// Staged device owner. Every slot must be initialized before exposing any stack,
/// since indexed kernels may access any slot. Cross-stream ordering is the caller's duty.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in super::super::super) struct ExpertDeviceStacks<'a> {
    source: Option<(&'a GgufModel, usize)>,
    slot_experts: Option<Vec<u32>>,
    layout: ExpertLayout,
    stacks: ExpertStacks,
    buffer: crate::kernels::cuda::DeviceBuffer,
    ready: Vec<bool>,
    poisoned: bool,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl<'a> ExpertDeviceStacks<'a> {
    pub(in super::super::super) fn new(
        ctx: &crate::kernels::cuda::CudaContext,
        layout: ExpertLayout,
        slots: usize,
    ) -> Result<Self, EngError> {
        let stacks = ExpertStacks::new(&layout, slots)?;
        let buffer = ctx.allocate(stacks.bytes)?;
        Ok(Self {
            source: None,
            slot_experts: None,
            layout,
            stacks,
            buffer,
            ready: vec![false; slots],
            poisoned: false,
        })
    }

    /// Initialize slots from one GGUF layer, in caller-specified order. The caller must
    /// admit both the device allocation and one host record before calling this function.
    pub(in super::super::super) fn from_model(
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        model: &'a GgufModel,
        layer: usize,
        experts: &[u32],
    ) -> Result<Self, EngError> {
        let invalid = || EngError::BadRequest("invalid GGUF initial expert list".into());
        let count = model.config().dims.experts;
        let mut unique = std::collections::BTreeSet::new();
        if experts.is_empty() || experts.iter().any(|&id| id >= count || !unique.insert(id)) {
            return Err(invalid());
        }
        let layout = ExpertLayout::for_layer(model, layer)?;
        let mut device = Self::new(ctx, layout, experts.len())?;
        device.source = Some((model, layer));
        let mut record = vec![0; device.layout.bytes];
        for (slot, &expert) in experts.iter().enumerate() {
            device
                .layout
                .read(model, layer, u64::from(expert), &mut record)?;
            device.upload(stream, slot, &record)?;
        }
        device.slot_experts = Some(experts.to_vec());
        Ok(device)
    }

    pub(in super::super::super) fn device_bytes(&self) -> usize {
        self.buffer.bytes()
    }

    /// Execute a disk-mode pass. The shared policy advances during planning, so any subsequent
    /// failure poisons it before this method returns.
    pub(in super::super::super) fn step_disk<P: crate::family::expert_bank::SlotPolicy>(
        &mut self,
        stream: &crate::kernels::cuda::DeviceStream,
        model: &GgufModel,
        state: &mut crate::family::expert_bank::ExpertBankState<P>,
        layer: usize,
        picks: &[i32],
    ) -> Result<crate::family::expert_bank::PassCopies, EngError> {
        self.step_disk_with(model, state, layer, picks, |bank, slot, expert| {
            bank.replace_from_model(stream, model, layer, slot, expert)
        })
    }

    fn step_disk_with<P: crate::family::expert_bank::SlotPolicy>(
        &mut self,
        model: &GgufModel,
        state: &mut crate::family::expert_bank::ExpertBankState<P>,
        layer: usize,
        picks: &[i32],
        mut replace: impl FnMut(&mut Self, usize, u32) -> Result<(), EngError>,
    ) -> Result<crate::family::expert_bank::PassCopies, EngError> {
        use crate::family::expert_bank::HostMode;
        if self.poisoned || state.is_poisoned() {
            self.poisoned = true;
            return Err(EngError::BadRequest("poisoned GGUF expert bank".into()));
        }
        if state.mode() != HostMode::Disk {
            return Err(EngError::BadRequest(
                "GGUF disk step requires disk mode".into(),
            ));
        }
        self.check_source(model, layer)?;
        let mut slots = self.check_state(state)?.to_vec();
        let result = crate::family::expert_bank::disk_pass(
            state,
            layer,
            picks,
            &mut slots,
            |slot, expert| replace(self, slot, expert),
        );
        if state.is_poisoned() {
            self.poisoned = true;
        }
        let copies = result?;
        self.slot_experts = Some(slots);
        Ok(copies)
    }

    /// Read the incoming expert before overwriting its slot. `begin_pass` advances shared bank
    /// state before copies. Thus its caller must poison that state on any replacement failure. The
    /// caller must not expose the new slot row before success.
    pub(in super::super::super) fn replace_from_model(
        &mut self,
        stream: &crate::kernels::cuda::DeviceStream,
        model: &GgufModel,
        layer: usize,
        slot: usize,
        expert: u32,
    ) -> Result<(), EngError> {
        self.check_source(model, layer)?;
        if slot >= self.ready.len() || expert >= model.config().dims.experts {
            return Err(EngError::BadRequest(
                "invalid GGUF expert replacement".into(),
            ));
        }
        if ExpertLayout::for_layer(model, layer)? != self.layout {
            return Err(EngError::BadRequest(
                "GGUF expert replacement layout mismatch".into(),
            ));
        }
        let mut record = vec![0; self.layout.bytes];
        self.layout
            .read(model, layer, u64::from(expert), &mut record)?;
        self.upload(stream, slot, &record)
    }

    fn check_source(&self, model: &GgufModel, layer: usize) -> Result<(), EngError> {
        if !self.source.is_some_and(|(source, original_layer)| {
            std::ptr::eq(source, model) && original_layer == layer
        }) {
            return Err(EngError::BadRequest(
                "GGUF expert bank source mismatch".into(),
            ));
        }
        Ok(())
    }

    /// An upload error invalidates that slot, including after a partial copy failure.
    pub(in super::super::super) fn upload(
        &mut self,
        stream: &crate::kernels::cuda::DeviceStream,
        slot: usize,
        record: &[u8],
    ) -> Result<(), EngError> {
        if self.poisoned {
            return Err(EngError::BadRequest("poisoned GGUF expert bank".into()));
        }
        self.slot_experts = None;
        let ready = self
            .ready
            .get_mut(slot)
            .ok_or_else(|| EngError::BadRequest("invalid GGUF device expert slot".into()))?;
        *ready = false;
        self.stacks
            .upload_record(&self.layout, slot, record, &self.buffer, stream)?;
        *ready = true;
        Ok(())
    }

    /// One reusable pinned record feeds all three ordered copies. CUDA stream order guarantees all
    /// three copies complete before any subsequent kernel on `stream` reads `slot`. The caller must
    /// fence `record` before mutating the source slice on the host.
    fn upload_pinned_async(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        slot: usize,
        record: &mut crate::kernels::cuda::PinnedBuf,
    ) -> Result<(), EngError> {
        self.upload_pinned_async_at(ctx, stream, slot, record, 0)
    }

    fn upload_pinned_async_at(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        slot: usize,
        record: &mut crate::kernels::cuda::PinnedBuf,
        record_offset: usize,
    ) -> Result<(), EngError> {
        if self.poisoned {
            return Err(EngError::BadRequest("poisoned GGUF expert bank".into()));
        }
        let destinations =
            self.stacks
                .copy_ranges(&self.layout, slot, self.layout.bytes, self.buffer.bytes())?;
        let ready = self
            .ready
            .get_mut(slot)
            .ok_or_else(|| EngError::BadRequest("invalid GGUF device expert slot".into()))?;
        *ready = false;
        self.slot_experts = None;
        let part_ranges =
            <ExpertLayout as crate::family::expert_bank::PartedRecord>::part_ranges(&self.layout);
        crate::family::expert_bank::pinned_region::upload_parted_pinned_async_at(
            ctx,
            stream,
            &part_ranges,
            &destinations,
            record,
            record_offset,
            &self.buffer,
        )?;
        *ready = true;
        Ok(())
    }

    /// Blocking pinned upload for standalone single-buffer disk refill callers.
    fn upload_pinned(
        &mut self,
        ctx: &crate::kernels::cuda::CudaContext,
        stream: &crate::kernels::cuda::DeviceStream,
        slot: usize,
        record: &mut crate::kernels::cuda::PinnedBuf,
    ) -> Result<(), EngError> {
        self.upload_pinned_async(ctx, stream, slot, record)?;
        record.synchronize(stream)
    }

    fn check_state<P: crate::family::expert_bank::SlotPolicy>(
        &self,
        state: &crate::family::expert_bank::ExpertBankState<P>,
    ) -> Result<&[u32], EngError> {
        if self.poisoned || state.is_poisoned() {
            return Err(EngError::BadRequest("poisoned GGUF expert bank".into()));
        }
        let (model, layer) = self
            .source
            .ok_or_else(|| EngError::BadRequest("missing GGUF expert source".into()))?;
        let slots = self
            .slot_experts
            .as_deref()
            .ok_or_else(|| EngError::BadRequest("unknown GGUF device slot identities".into()))?;
        if state.geometry().slots != slots.len()
            || state.geometry().experts != model.config().dims.experts as usize
            || layer >= state.geometry().layers
            || slots.iter().enumerate().any(|(slot, &expert)| {
                state.expert_in_slot(layer, slot).map(u32::from) != Some(expert)
            })
        {
            return Err(EngError::BadRequest(
                "GGUF device slots disagree with bank state".into(),
            ));
        }
        Ok(slots)
    }

    /// Derive projection metadata only for a published policy that agrees with the device slots.
    pub(in super::super::super) fn projection<'b, P: crate::family::expert_bank::SlotPolicy>(
        &'b self,
        state: &'b crate::family::expert_bank::ExpertBankState<P>,
        role: Role,
    ) -> Result<ExpertProjection<'b>, EngError> {
        use crate::kernels::cuda::resident::matvec_q::QuantType;
        let invalid = || EngError::BadRequest("invalid GGUF expert projection".into());
        self.check_state(state)?;
        let (model, layer) = self.source.ok_or_else(invalid)?;
        let index = self
            .layout
            .parts
            .iter()
            .position(|part| part.role == role)
            .ok_or_else(invalid)?;
        let part = &self.layout.parts[index];
        let tensor = model.map().get(role, Some(layer)).ok_or_else(invalid)?;
        let [k, rows, _] = tensor.dims.as_slice() else {
            return Err(invalid());
        };
        if tensor.ty != part.ty {
            return Err(invalid());
        }
        Ok(ExpertProjection {
            ty: QuantType::from_gguf(part.ty).ok_or_else(invalid)?,
            weights: self.part(index)?,
            k: usize::try_from(*k).map_err(|_| invalid())?,
            rows: usize::try_from(*rows).map_err(|_| invalid())?,
            slots: self.ready.len(),
            glu_gate: None,
        })
    }

    pub(in super::super::super) fn part(
        &self,
        index: usize,
    ) -> Result<crate::kernels::cuda::DeviceRange<'_>, EngError> {
        if self.poisoned {
            return Err(EngError::BadRequest("poisoned GGUF expert bank".into()));
        }
        if self.ready.iter().any(|ready| !ready) {
            return Err(EngError::BadRequest(
                "GGUF expert stack has uninitialized slots".into(),
            ));
        }
        let range = self
            .stacks
            .parts
            .get(index)
            .ok_or_else(|| EngError::BadRequest("invalid GGUF expert stack part".into()))?;
        self.buffer.range(range.start, range.len())
    }
}

/// Per-layer GGUF refill metadata with precomputed output row counts and zero per-miss
/// layout rescan.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(in super::super::super) struct PinnedDiskRefill<'a> {
    ctx: &'a crate::kernels::cuda::CudaContext,
    stream: &'a crate::kernels::cuda::DeviceStream,
    model: &'a GgufModel,
    layer: usize,
    layout: ExpertLayout,
    outputs: [u64; 3],
    record: Option<crate::kernels::cuda::PinnedBuf>,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl<'a> PinnedDiskRefill<'a> {
    pub(in super::super::super) fn without_record(
        ctx: &'a crate::kernels::cuda::CudaContext,
        stream: &'a crate::kernels::cuda::DeviceStream,
        model: &'a GgufModel,
        layer: usize,
    ) -> Result<Self, EngError> {
        ctx.check_launch_stream(stream)?;
        let layout = ExpertLayout::for_layer(model, layer)?;
        let outputs = layout.outputs(model, layer)?;
        Ok(Self {
            ctx,
            stream,
            model,
            layer,
            layout,
            outputs,
            record: None,
        })
    }

    pub(in super::super::super) fn new(
        ctx: &'a crate::kernels::cuda::CudaContext,
        stream: &'a crate::kernels::cuda::DeviceStream,
        model: &'a GgufModel,
        layer: usize,
    ) -> Result<Self, EngError> {
        let mut refill = Self::without_record(ctx, stream, model, layer)?;
        let mut record = ctx.pinned_buf(refill.layout.bytes)?;
        // Begin with no in-flight DMA on a validated adapter stream.
        record.synchronize(stream)?;
        refill.record = Some(record);
        Ok(refill)
    }

    pub(in super::super::super) fn pinned_bytes(&self) -> usize {
        self.record.as_ref().map_or(0, |r| r.len())
    }

    pub(in super::super::super) fn step<P: crate::family::expert_bank::SlotPolicy>(
        &mut self,
        bank: &mut ExpertDeviceStacks<'_>,
        state: &mut crate::family::expert_bank::ExpertBankState<P>,
        picks: &[i32],
    ) -> Result<crate::family::expert_bank::PassCopies, EngError> {
        let record = self.record.as_mut().ok_or_else(|| {
            EngError::BadRequest("GGUF pinned refill lacks per-layer record buffer".into())
        })?;
        if bank.layout != self.layout {
            return Err(EngError::BadRequest(
                "GGUF pinned refill layout mismatch".into(),
            ));
        }
        // Reject foreign owners even on a hit-only pass, before policy state advances.
        self.ctx.owned(&bank.buffer)?;
        let (ctx, stream, model, layer, layout, outputs) = (
            self.ctx,
            self.stream,
            self.model,
            self.layer,
            &self.layout,
            self.outputs,
        );
        bank.step_disk_with(model, state, layer, picks, |bank, slot, expert| {
            if slot >= bank.ready.len() || expert >= model.config().dims.experts {
                return Err(EngError::BadRequest(
                    "invalid GGUF expert replacement".into(),
                ));
            }
            record.fill(layout.bytes, |buf| {
                layout.read_precomputed(model, layer, outputs, u64::from(expert), buf)
            })?;
            bank.upload_pinned(ctx, stream, slot, record)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super::super) fn step_with_host_cache<
        P: crate::family::expert_bank::SlotPolicy,
    >(
        &self,
        layer_idx: usize,
        host_cache: &mut crate::family::expert_bank::pinned_region::PinnedHostExpertCache,
        ring: &mut crate::family::expert_bank::pinned_region::PinnedStageRing,
        bank: &mut ExpertDeviceStacks<'_>,
        state: &mut crate::family::expert_bank::ExpertBankState<P>,
        picks: &[i32],
    ) -> Result<crate::family::expert_bank::PassCopies, EngError> {
        if bank.layout != self.layout {
            return Err(EngError::BadRequest(
                "GGUF pinned refill layout mismatch".into(),
            ));
        }
        self.ctx.owned(&bank.buffer)?;
        let (model, layer, ctx, stream, layout, outputs) = (
            self.model,
            self.layer,
            self.ctx,
            self.stream,
            &self.layout,
            self.outputs,
        );
        bank.step_disk_with(model, state, layer, picks, |bank, slot, expert| {
            if slot >= bank.ready.len() || expert >= model.config().dims.experts {
                return Err(EngError::BadRequest(
                    "invalid GGUF expert replacement".into(),
                ));
            }
            let served = host_cache.fetch_or_load(
                ctx,
                stream,
                layer_idx,
                expert,
                |buf| layout.read_precomputed(model, layer, outputs, u64::from(expert), buf),
                |slab, offset| bank.upload_pinned_async_at(ctx, stream, slot, slab, offset),
            )?;
            if served {
                return Ok(());
            }
            let record = ring.next_buf();
            record.complete(stream)?;
            record.fill(layout.bytes, |buf| {
                layout.read_precomputed(model, layer, outputs, u64::from(expert), buf)
            })?;
            bank.upload_pinned_async(ctx, stream, slot, record)
        })
    }
}

impl ExpertLayout {
    pub(in super::super::super) fn for_layer(
        model: &GgufModel,
        layer: usize,
    ) -> Result<Self, EngError> {
        let bad = || {
            EngError::MemoryPlan(format!(
                "Flash-Next GGUF expert layout invalid at layer {layer}"
            ))
        };
        let mut offset = 0usize;
        let mut parts = Vec::with_capacity(3);
        for role in [Role::ExpertGate, Role::ExpertUp, Role::ExpertDown] {
            let tensor = model.map().get(role, Some(layer)).ok_or_else(bad)?;
            let [_, outputs, experts] = tensor.dims.as_slice() else {
                return Err(bad());
            };
            if *experts == 0 {
                return Err(bad());
            }
            let (first, len) = tensor.row_span(Some(0), 0..*outputs)?;
            let (last, last_len) = tensor.row_span(Some(experts - 1), 0..*outputs)?;
            if first != 0 || len != last_len || last.checked_add(len as u64) != Some(tensor.bytes) {
                return Err(bad());
            }
            let end = offset.checked_add(len).ok_or_else(bad)?;
            parts.push(ExpertPart {
                role,
                ty: tensor.ty,
                bytes: offset..end,
            });
            offset = end;
        }
        Ok(Self {
            parts: parts.try_into().map_err(|_| bad())?,
            bytes: offset,
        })
    }

    fn outputs(&self, model: &GgufModel, layer: usize) -> Result<[u64; 3], EngError> {
        let bad = || EngError::BadRequest("invalid GGUF expert record request".into());
        let mut rows = [0u64; 3];
        for (i, part) in self.parts.iter().enumerate() {
            let tensor = model.map().get(part.role, Some(layer)).ok_or_else(bad)?;
            let [_, outputs, _] = tensor.dims.as_slice() else {
                return Err(bad());
            };
            let (_, bytes) = tensor.row_span(Some(0), 0..*outputs)?;
            if bytes != part.bytes.len() {
                return Err(bad());
            }
            rows[i] = *outputs;
        }
        Ok(rows)
    }

    /// Fill a packed host record. Validation precedes reads. An I/O error can still leave an
    /// already-read prefix in `out`, so callers must discard the whole record on error.
    pub(in super::super::super) fn read(
        &self,
        model: &GgufModel,
        layer: usize,
        expert: u64,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        let bad = || EngError::BadRequest("invalid GGUF expert record request".into());
        if out.len() != self.bytes || *self != Self::for_layer(model, layer)? {
            return Err(bad());
        }
        let rows = self.outputs(model, layer)?;
        self.read_precomputed(model, layer, rows, expert, out)
    }

    /// Reads one expert record using output row counts validated at construction.
    pub(in super::super::super) fn read_precomputed(
        &self,
        model: &GgufModel,
        layer: usize,
        outputs: [u64; 3],
        expert: u64,
        out: &mut [u8],
    ) -> Result<(), EngError> {
        if out.len() != self.bytes {
            return Err(EngError::BadRequest(
                "invalid GGUF expert record request".into(),
            ));
        }
        for (part, rows) in self.parts.iter().zip(outputs) {
            model.read_expert_rows(
                layer,
                part.role,
                expert,
                0..rows,
                &mut out[part.bytes.clone()],
            )?;
        }
        Ok(())
    }
}
