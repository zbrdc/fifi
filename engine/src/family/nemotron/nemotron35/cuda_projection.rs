//! Staged CUDA projections for host-orchestrated NemotronH forwards.

#![allow(
    dead_code,
    reason = "staged adapter; stack wiring follows qualification"
)]

use super::{
    admission::cuda::{CudaAdmission, CudaTransferLimits},
    diagnostics::HostSpan,
    transport_accounting::{self as accounting, Category},
};

use std::{
    cell::Cell,
    collections::{HashMap, VecDeque},
    rc::Rc,
    time::{Duration, Instant},
};

use crate::{
    EngError,
    family::{
        mem::resource_ledger::{
            CommittedAllocation, LedgerReservation, PhysicalMemoryDomain, ResourceCategory,
            ResourceLedger, ResourceOwnerId,
        },
        project::Projector,
        step::mamba::{
            F32MambaDeviceStep, F32MambaHostPair, F32MambaLinear, F32MambaMirror, F32MambaWeights,
            MambaDims,
        },
    },
    kernels::cuda::CudaContext,
    kernels::cuda::DeviceBuffer,
    kernels::cuda::PINNED_STAGE_LIMIT_BYTES,
    tensor::{Dtype, Tensor},
};

/// One admitted device-resident weight. Retaining the host tensor pins the
/// keyed allocation, so a cache key can never be reused by a different live
/// tensor while the entry exists.
struct CachedWeight {
    tensor: Tensor,
    buffer: DeviceBuffer,
    bytes: u64,
    ledger_hold: Option<CommittedAllocation>,
}

/// One admitted device-resident packed pair. The key is a caller-assigned checkpoint identity
/// (layer, expert, projection), not a pointer. The loader re-reads packed bytes on every use,
/// so the retained vectors both pin the host bytes and supply the upload payload.
struct CachedPacked {
    packed: Vec<u8>,
    scale: Vec<u8>,
    weight_scale_2: f32,
    device_packed: DeviceBuffer,
    device_scale: DeviceBuffer,
    bytes: u64,
    ledger_hold: Option<CommittedAllocation>,
}

/// One packed expert pair that stays on the device for the whole run (a GPU-resident MoE layer
/// of the hybrid). It keeps no host copy and is never evicted.
struct ResidentPacked {
    device_packed: DeviceBuffer,
    device_scale: DeviceBuffer,
    weight_scale_2: f32,
    bytes: u64,
    ledger_hold: Option<CommittedAllocation>,
}

/// Cumulative wall time of the device entry points, for the per-token split of the hybrid.
/// The cells are shared with the timers so a timer needs no borrow of the projector.
#[derive(Default)]
struct CallClock {
    calls: Cell<u64>,
    call_nanos: Cell<u64>,
    upload_nanos: Cell<u64>,
    upload_bytes: Cell<u64>,
}

/// A snapshot of the clock. `call` includes the uploads made inside the calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceStats {
    pub(crate) calls: u64,
    pub(crate) call: Duration,
    pub(crate) upload: Duration,
    pub(crate) upload_bytes: u64,
}

/// Adds the lifetime of one device entry point to the clock on drop.
struct CallTimer {
    clock: Rc<CallClock>,
    started: Instant,
}

impl CallTimer {
    fn start(clock: &Rc<CallClock>) -> Self {
        Self {
            clock: Rc::clone(clock),
            started: Instant::now(),
        }
    }
}

impl Drop for CallTimer {
    fn drop(&mut self) {
        let nanos = u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.clock.calls.set(self.clock.calls.get() + 1);
        self.clock
            .call_nanos
            .set(self.clock.call_nanos.get().saturating_add(nanos));
    }
}

/// One MoE layer's shared expert, device-resident in stored NVFP4 form.
struct ResidentShared {
    packed_up: DeviceBuffer,
    scale_up: DeviceBuffer,
    ws_up: f32,
    shape_up: [u32; 2],
    packed_down: DeviceBuffer,
    scale_down: DeviceBuffer,
    ws_down: f32,
    shape_down: [u32; 2],
    bytes: u64,
    ledger_hold: Option<CommittedAllocation>,
}

/// One dense weight, device-resident in stored code form (FP8 or BF16).
struct ResidentF8 {
    codes: DeviceBuffer,
    scale: f32,
    shape: [usize; 2],
    /// True for BF16 codes (bf16_matvec computes, and scale is unused).
    is_bf16: bool,
    ledger_hold: Option<CommittedAllocation>,
}

/// One LRU identity across both cache maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CacheKey {
    F32(usize),
    Packed(u64),
}

/// Owns one CUDA context and reuses its dense-weight staging allocation.
/// `weight_cache` keeps admitted weights resident on the device (LRU by byte
/// budget) so repeated projections skip the per-call host transfer.
pub(crate) struct CudaProjector {
    context: CudaContext,
    limits: CudaTransferLimits,
    weight_cache: HashMap<usize, CachedWeight>,
    packed_cache: HashMap<u64, CachedPacked>,
    resident_shared: HashMap<u32, ResidentShared>,
    resident_f8: HashMap<String, ResidentF8>,
    /// Maps a decoded F32 tensor's data pointer to its FP8-resident name,
    /// so `linear` can route to `f8_matvec` without a per-call upload.
    f8_pointer_map: HashMap<usize, String>,
    /// Shared CUDA Mamba-2 device runner (`NEM35_DEVICE_CHAIN`).
    mamba_runner: Option<F32MambaDeviceStep>,
    device_chain_enabled: bool,
    /// Per-token device path counters, read by the gate guard.
    pub(crate) device_mamba_steps: std::cell::Cell<u64>,
    pub(crate) grouped_launches: std::cell::Cell<u64>,
    lru: VecDeque<CacheKey>,
    cached_bytes: u64,
    cache_budget: u64,
    stream_plan: Option<super::admission::ChunkStreamPlan>,
    resident_packed: HashMap<u64, ResidentPacked>,
    resident_bytes: u64,
    /// Hybrid decode: routed experts are resident or CPU-served, so a miss is a bug, not an upload.
    resident_experts_only: bool,
    /// Device bytes the pinned staging slot of the admitted maximum payload can take.
    stage_bytes: u64,
    ledger: Option<(std::sync::Arc<ResourceLedger>, ResourceOwnerId)>,
    clock: Rc<CallClock>,
}

/// A borrowed view of one device-resident packed expert (the #5 streaming
/// tier seam: grouped callback reads these without owning them).
pub(crate) struct PackedExpertView<'a> {
    pub packed: &'a DeviceBuffer,
    pub scale: &'a DeviceBuffer,
    pub weight_scale_2: f32,
    pub bytes: u64,
}

pub(crate) const DEVICE_CHAIN_ENV: &str = "NEM35_DEVICE_CHAIN";

fn parse_device_chain_value(raw: Option<&std::ffi::OsStr>) -> Result<bool, EngError> {
    let text =
        crate::env_switch::parse_opt_utf8(DEVICE_CHAIN_ENV, raw).map_err(EngError::BadRequest)?;
    let parsed = crate::env_switch::parse_tri_state_bool(DEVICE_CHAIN_ENV, text, true)
        .map_err(EngError::BadRequest)?;
    Ok(parsed.unwrap_or(false))
}

fn parse_device_chain_env() -> Result<bool, EngError> {
    parse_device_chain_value(std::env::var_os(DEVICE_CHAIN_ENV).as_deref())
}

/// Admission and timing guard for one projection launched through the
/// streaming tier's shared callback instead of this file's wrappers.
/// Dropping it records the call, matching the wrapper contract. The
/// caller records the per-key `transport_accounting` counters after its
/// real kernel call — this seam deliberately does not.
pub(crate) struct ProjectionGuard {
    _timer: CallTimer,
}

impl CudaProjector {
    /// Ensures one packed expert pair is device-resident (upload on first
    /// use), without computing. The key must be a checkpoint identity.
    pub(crate) fn ensure_packed_resident(
        &mut self,
        key: u64,
        packed: &[u8],
        scale: &[u8],
        weight_scale_2: f32,
        shape: [u32; 2],
    ) -> Result<(), EngError> {
        let _timer = CallTimer::start(&self.clock);
        if self.resident_packed.contains_key(&key) || self.packed_cache.contains_key(&key) {
            return Ok(());
        }
        self.refuse_unresident_expert()?;
        self.context.ensure_usable()?;
        let rows =
            usize::try_from(shape[0]).map_err(|_| invalid("row count exceeds host limits"))?;
        let columns =
            usize::try_from(shape[1]).map_err(|_| invalid("column count exceeds host limits"))?;
        self.limits.check_shape([rows, columns])?;
        self.limits.check_packed(packed.len(), scale.len())?;
        if self.cache_budget == 0 {
            return Err(invalid(
                "stored packed residency requires an admitted device weight cache",
            ));
        }
        if !weight_scale_2.is_finite() || weight_scale_2 <= 0.0 {
            return Err(invalid("weight_scale_2 must be finite and positive"));
        }
        let pair_bytes = u64::try_from(
            packed
                .len()
                .checked_add(scale.len())
                .ok_or_else(|| invalid("packed pair size overflow"))?,
        )
        .map_err(|_| invalid("packed pair exceeds u64"))?;
        if pair_bytes > self.cache_budget {
            return Err(invalid("packed pair exceeds the admitted cache budget"));
        }
        self.evict_for(pair_bytes);
        let reservation = self.try_reserve_device(ResourceCategory::ExpertWeights, pair_bytes)?;
        accounting::record_upload(Category::Routed, packed.len() + scale.len());
        let device_packed = self.timed_upload(packed)?;
        let device_scale = self.timed_upload(scale)?;
        self.cached_bytes += pair_bytes;
        self.lru.push_back(CacheKey::Packed(key));
        self.packed_cache.insert(
            key,
            CachedPacked {
                packed: packed.to_vec(),
                scale: scale.to_vec(),
                weight_scale_2,
                device_packed,
                device_scale,
                bytes: pair_bytes,
                ledger_hold: reservation.map(LedgerReservation::commit),
            },
        );
        Ok(())
    }

    /// Loads one MoE layer's shared expert as device-resident NVFP4. Uploads once. Subsequent calls
    /// skip all checkpoint reads and uploads.
    #[allow(clippy::too_many_arguments, reason = "up/down pair per layer")]
    pub(crate) fn ensure_shared_resident(
        &mut self,
        layer: u32,
        packed_up: &[u8],
        scale_up: &[u8],
        ws_up: f32,
        shape_up: [u32; 2],
        packed_down: &[u8],
        scale_down: &[u8],
        ws_down: f32,
        shape_down: [u32; 2],
    ) -> Result<(), EngError> {
        if self.resident_shared.contains_key(&layer) {
            return Ok(());
        }
        self.context.ensure_usable()?;
        let up_rows = usize::try_from(shape_up[0]).map_err(|_| invalid("row count"))?;
        let up_cols = usize::try_from(shape_up[1]).map_err(|_| invalid("col count"))?;
        self.limits.check_shape([up_rows, up_cols])?;
        self.limits.check_packed(packed_up.len(), scale_up.len())?;
        let bytes = packed_up
            .len()
            .checked_add(scale_up.len())
            .and_then(|n| n.checked_add(packed_down.len()))
            .and_then(|n| n.checked_add(scale_down.len()))
            .ok_or_else(|| invalid("shared expert size overflow"))?;
        let bytes = u64::try_from(bytes).map_err(|_| invalid("shared expert size exceeds u64"))?;
        let reservation = self.try_reserve_device(ResourceCategory::DenseWeights, bytes)?;
        let d_pu = self.context.upload(packed_up)?;
        let d_su = self.context.upload(scale_up)?;
        let d_pd = self.context.upload(packed_down)?;
        let d_sd = self.context.upload(scale_down)?;
        self.resident_shared.insert(
            layer,
            ResidentShared {
                packed_up: d_pu,
                scale_up: d_su,
                ws_up,
                shape_up,
                packed_down: d_pd,
                scale_down: d_sd,
                ws_down,
                shape_down,
                bytes,
                ledger_hold: reservation.map(LedgerReservation::commit),
            },
        );
        Ok(())
    }

    /// Computes shared expert up → relu2 → down on device-resident NVFP4.
    /// No checkpoint read, no per-call upload, no F32 materialization.
    pub(crate) fn shared_mlp(&self, layer: u32, input: &[f32]) -> Result<Vec<f32>, EngError> {
        let entry = self
            .resident_shared
            .get(&layer)
            .ok_or_else(|| invalid("shared expert not resident"))?;
        let up_rows = usize::try_from(entry.shape_up[0]).map_err(|_| invalid("rows"))?;
        let up_cols = usize::try_from(entry.shape_up[1]).map_err(|_| invalid("cols"))?;
        let down_rows = usize::try_from(entry.shape_down[0]).map_err(|_| invalid("rows"))?;
        let down_cols = usize::try_from(entry.shape_down[1]).map_err(|_| invalid("cols"))?;
        if input.len() != up_cols {
            return Err(invalid("shared expert input width mismatch"));
        }
        let up = self.context.nvfp4_matvec(
            &entry.packed_up,
            &entry.scale_up,
            entry.ws_up,
            [up_rows, up_cols],
            input,
        )?;
        // relu2: clamp to zero then square, matching the reference mlp.
        let activated: Vec<f32> = up.iter().map(|v| v.max(0.0).powi(2)).collect();
        self.context.nvfp4_matvec(
            &entry.packed_down,
            &entry.scale_down,
            entry.ws_down,
            [down_rows, down_cols],
            &activated,
        )
    }

    pub(crate) fn link_f8_pointer(&mut self, pointer: usize, name: &str) {
        self.f8_pointer_map.insert(pointer, name.to_owned());
    }

    pub(crate) fn f8_name_for(&self, weight: &Tensor) -> Option<&str> {
        let pointer = weight
            .host_bytes()
            .map(|b| b.as_ptr() as usize)
            .unwrap_or(0);
        self.f8_pointer_map.get(&pointer).map(String::as_str)
    }

    /// Startup-guard accessors: expose resident/cache sizes without
    /// leaking the private fields.
    pub(crate) fn resident_f8_count(&self) -> usize {
        self.resident_f8.len()
    }
    pub(crate) fn resident_f8_bytes(&self) -> u64 {
        self.resident_f8
            .values()
            .map(|e| e.codes.bytes() as u64)
            .sum()
    }
    pub(crate) fn resident_shared_count(&self) -> usize {
        self.resident_shared.len()
    }
    pub(crate) fn f32_cache_count(&self) -> usize {
        self.weight_cache.len()
    }
    pub(crate) fn f32_cache_bytes(&self) -> u64 {
        self.cached_bytes
    }

    pub(crate) fn linear_by_name(
        &self,
        name: &str,
        input: &[f32],
    ) -> Option<Result<Vec<f32>, EngError>> {
        let entry = self.resident_f8.get(name)?;
        Some(if entry.is_bf16 {
            self.context.bf16_matvec(&entry.codes, entry.shape, input)
        } else {
            self.context
                .f8_matvec(&entry.codes, entry.scale, entry.shape, input)
        })
    }

    pub(crate) fn is_dense_resident(&self, name: &str) -> bool {
        self.resident_f8.contains_key(name)
    }

    pub(crate) fn resident_shape_of(&self, name: &str) -> Option<[usize; 2]> {
        self.resident_f8.get(name).map(|e| e.shape)
    }

    /// Counter accessors for the gate guard.
    pub(crate) fn device_mamba_count(&self) -> u64 {
        self.device_mamba_steps.get()
    }
    pub(crate) fn grouped_launch_count(&self) -> u64 {
        self.grouped_launches.get()
    }
    pub(crate) fn mamba_device_chain_enabled(&self) -> bool {
        self.device_chain_enabled
    }

    #[cfg(test)]
    pub(crate) fn set_mamba_device_chain_enabled(&mut self, on: bool) {
        self.device_chain_enabled = on;
    }

    fn ensure_mamba_runner(&mut self) -> Result<(), EngError> {
        if self.mamba_runner.is_none() {
            let ledger = self.ledger.as_ref().map(|(l, o)| (l, *o));
            self.mamba_runner = Some(F32MambaDeviceStep::new_with_ledger(&self.context, ledger)?);
        }
        Ok(())
    }

    /// Ensures `mirror` holds valid device state matching `rings`/`records`.
    pub(crate) fn ensure_mamba_mirror(
        &mut self,
        mirror: &mut Option<F32MambaMirror>,
        dims: &[MambaDims],
        rings: &[&[u8]],
        records: &[&[u8]],
        ledger: Option<(
            &std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
            crate::family::mem::resource_ledger::ResourceOwnerId,
        )>,
    ) -> Result<(), EngError> {
        self.ensure_mamba_runner()?;
        let runner = self
            .mamba_runner
            .as_ref()
            .expect("mamba runner initialized");
        let need_alloc = mirror.as_ref().is_none_or(|m| !m.matches_dims(dims));
        if need_alloc {
            // Drop any previous mirror first so replacement never double-reserves ledger VRAM.
            *mirror = None;
            *mirror = Some(F32MambaMirror::new_with_ledger(
                &self.context,
                runner,
                dims,
                ledger,
            )?);
        }
        let m = mirror.as_mut().expect("mamba mirror allocated");
        if let Some((ledger, owner)) = ledger {
            m.bind_resource_ledger(ledger, owner);
        }
        if !m.is_valid() {
            runner.upload_mirror(m, rings, records)?;
        }
        Ok(())
    }

    pub(crate) fn has_resident_mamba_projs(&self, in_name: &str, out_name: &str) -> bool {
        self.is_dense_resident(in_name) && self.is_dense_resident(out_name)
    }

    /// Runs `in_proj`, Mamba-2 conv1d/SSM/norm, and `out_proj` on one stream with one sync.
    #[allow(clippy::too_many_arguments, reason = "forwards chained Mamba-2 inputs")]
    pub(crate) fn mamba_step_mirror_chained(
        &mut self,
        mirror: &mut F32MambaMirror,
        slot: usize,
        layer_key: &str,
        dims: MambaDims,
        weights: F32MambaWeights<'_>,
        in_name: &str,
        out_name: &str,
        norm_row: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let _timer = CallTimer::start(&self.clock);
        self.ensure_mamba_runner()?;
        let in_e = self
            .resident_f8
            .get(in_name)
            .ok_or_else(|| invalid("mamba in_proj not device-resident"))?;
        let out_e = self
            .resident_f8
            .get(out_name)
            .ok_or_else(|| invalid("mamba out_proj not device-resident"))?;
        let runner = self
            .mamba_runner
            .as_mut()
            .expect("mamba runner initialized");
        let in_w = F32MambaLinear {
            codes: &in_e.codes,
            shape: in_e.shape,
            scale: in_e.scale,
            is_bf16: in_e.is_bf16,
        };
        let out_w = F32MambaLinear {
            codes: &out_e.codes,
            shape: out_e.shape,
            scale: out_e.scale,
            is_bf16: out_e.is_bf16,
        };
        let out = runner.step_mirror_chained(
            &self.context,
            mirror,
            slot,
            layer_key,
            dims,
            weights,
            in_w,
            out_w,
            norm_row,
        )?;
        self.device_mamba_steps
            .set(self.device_mamba_steps.get() + 1);
        Ok(out)
    }

    /// Runs one Mamba-2 conv1d/SSM/gated-norm step on `mirror` and increments
    /// `device_mamba_steps` only after GPU execution succeeds.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards Mamba-2 mirror step inputs"
    )]
    pub(crate) fn mamba_step_mirror(
        &mut self,
        mirror: &mut F32MambaMirror,
        slot: usize,
        layer_key: &str,
        dims: MambaDims,
        weights: F32MambaWeights<'_>,
        proj_row: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let _timer = CallTimer::start(&self.clock);
        self.ensure_mamba_runner()?;
        let runner = self
            .mamba_runner
            .as_mut()
            .expect("mamba runner initialized");
        let out = runner.step_mirror(
            &self.context,
            mirror,
            slot,
            layer_key,
            dims,
            weights,
            proj_row,
        )?;
        self.device_mamba_steps
            .set(self.device_mamba_steps.get() + 1);
        Ok(out)
    }

    /// Downloads all active Mamba-2 device mirror layers into finite-checked F32 LE byte buffers.
    pub(crate) fn download_mamba_mirror(
        &self,
        mirror: &F32MambaMirror,
    ) -> Result<F32MambaHostPair, EngError> {
        let runner = self
            .mamba_runner
            .as_ref()
            .ok_or_else(|| invalid("mamba device runner missing for dirty mirror"))?;
        runner.download_mirror(mirror)
    }

    pub(crate) fn packed_expert_view(&self, key: u64) -> Option<PackedExpertView<'_>> {
        // Permanent residents take precedence, matching resident_entry.
        if let Some(entry) = self.resident_packed.get(&key) {
            return Some(PackedExpertView {
                packed: &entry.device_packed,
                scale: &entry.device_scale,
                weight_scale_2: entry.weight_scale_2,
                bytes: entry.bytes,
            });
        }
        let entry = self.packed_cache.get(&key)?;
        Some(PackedExpertView {
            packed: &entry.device_packed,
            scale: &entry.device_scale,
            weight_scale_2: entry.weight_scale_2,
            bytes: entry.bytes,
        })
    }

    pub(crate) fn begin_projection(&self, shape: [u32; 2]) -> Result<ProjectionGuard, EngError> {
        let _timer = CallTimer::start(&self.clock);
        self.context.ensure_usable()?;
        let rows =
            usize::try_from(shape[0]).map_err(|_| invalid("row count exceeds host limits"))?;
        let columns =
            usize::try_from(shape[1]).map_err(|_| invalid("column count exceeds host limits"))?;
        self.limits.check_shape([rows, columns])?;
        Ok(ProjectionGuard { _timer })
    }

    fn try_reserve_device(
        &self,
        category: ResourceCategory,
        bytes: u64,
    ) -> Result<Option<LedgerReservation>, EngError> {
        if bytes == 0 {
            return Ok(None);
        }
        let Some((ledger, owner)) = &self.ledger else {
            return Ok(None);
        };
        // Pass DiscreteDevice directly so unified ledgers enforce accelerator_budget_bytes.
        ledger
            .try_reserve(
                *owner,
                PhysicalMemoryDomain::DiscreteDevice,
                category,
                bytes,
            )
            .map(Some)
            .map_err(|e| {
                EngError::BadRequest(format!(
                    "nemotron35 cuda projector: VRAM ledger reserve failed ({bytes} B): {e}"
                ))
            })
    }

    /// Binds this projector to `ledger` under `owner` and adopts already-resident entries.
    pub(crate) fn bind_resource_ledger(
        &mut self,
        ledger: &std::sync::Arc<ResourceLedger>,
        owner: ResourceOwnerId,
    ) {
        if let Some((existing, existing_owner)) = &self.ledger {
            assert!(
                std::sync::Arc::ptr_eq(existing, ledger) && *existing_owner == owner,
                "CudaProjector already bound to a different ResourceLedger or owner"
            );
            return;
        }
        self.ledger = Some((std::sync::Arc::clone(ledger), owner));
        // Adopt pre-existing allocations using DiscreteDevice so unified ledgers track accelerator usage.
        let adopt = |hold: &mut Option<CommittedAllocation>, cat, bytes| {
            if hold.is_none() {
                *hold = Some(ledger.adopt_preallocated(
                    owner,
                    PhysicalMemoryDomain::DiscreteDevice,
                    cat,
                    bytes,
                ));
            }
        };
        for e in self.resident_f8.values_mut() {
            adopt(
                &mut e.ledger_hold,
                ResourceCategory::DenseWeights,
                e.codes.bytes() as u64,
            );
        }
        for e in self.resident_shared.values_mut() {
            adopt(&mut e.ledger_hold, ResourceCategory::DenseWeights, e.bytes);
        }
        for e in self.weight_cache.values_mut() {
            adopt(&mut e.ledger_hold, ResourceCategory::DenseWeights, e.bytes);
        }
        for e in self.resident_packed.values_mut() {
            adopt(&mut e.ledger_hold, ResourceCategory::ExpertWeights, e.bytes);
        }
        for e in self.packed_cache.values_mut() {
            adopt(&mut e.ledger_hold, ResourceCategory::ExpertWeights, e.bytes);
        }
        if let Some(runner) = self.mamba_runner.as_mut() {
            runner.bind_resource_ledger(ledger, owner);
        }
    }

    /// Loads one dense weight as device-resident codes (FP8 or BF16). Uploads once. `is_bf16`
    /// dispatches the compute kernel.
    #[allow(clippy::too_many_arguments, reason = "mirrors the weight shape")]
    pub(crate) fn ensure_f8_resident(
        &mut self,
        name: &str,
        codes: &[u8],
        scale: f32,
        shape: [usize; 2],
        is_bf16: bool,
    ) -> Result<(), EngError> {
        if self.resident_f8.contains_key(name) {
            return Ok(());
        }
        self.context.ensure_usable()?;
        let bytes = u64::try_from(codes.len()).map_err(|_| invalid("dense weight exceeds u64"))?;
        let reservation = self.try_reserve_device(ResourceCategory::DenseWeights, bytes)?;
        let buffer = self.context.upload(codes)?;
        self.resident_f8.insert(
            name.to_owned(),
            ResidentF8 {
                codes: buffer,
                scale,
                shape,
                is_bf16,
                ledger_hold: reservation.map(LedgerReservation::commit),
            },
        );
        Ok(())
    }

    fn resident_f8_dispatch<R>(
        &self,
        name: &str,
        bf16: impl FnOnce(&CudaContext, &DeviceBuffer, [usize; 2]) -> Result<R, EngError>,
        f8: impl FnOnce(&CudaContext, &DeviceBuffer, f32, [usize; 2]) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        let entry = self
            .resident_f8
            .get(name)
            .ok_or_else(|| invalid("dense weight not resident"))?;
        if entry.is_bf16 {
            bf16(&self.context, &entry.codes, entry.shape)
        } else {
            f8(&self.context, &entry.codes, entry.scale, entry.shape)
        }
    }

    pub(crate) fn f8_linear(&self, name: &str, input: &[f32]) -> Result<Vec<f32>, EngError> {
        self.resident_f8_dispatch(
            name,
            |ctx, codes, shape| ctx.bf16_matvec(codes, shape, input),
            |ctx, codes, scale, shape| ctx.f8_matvec(codes, scale, shape, input),
        )
    }

    /// Every key must already be resident (ensure_packed_resident). Repeated keys are legal (the
    /// same expert serving several tokens).
    pub(crate) fn nvfp4_matvec_batch_keyed(
        &mut self,
        keys: &[u64],
        shape: [u32; 2],
        inputs: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let _timer = CallTimer::start(&self.clock);
        self.context.ensure_usable()?;
        let rows =
            usize::try_from(shape[0]).map_err(|_| invalid("row count exceeds host limits"))?;
        let columns =
            usize::try_from(shape[1]).map_err(|_| invalid("column count exceeds host limits"))?;
        self.limits.check_shape([rows, columns])?;
        let n = keys.len();
        // Borrow the resident buffers immutably; the context call is also an
        // immutable borrow, so the cache stays alive through the call.
        let mut packed_refs: Vec<&DeviceBuffer> = Vec::with_capacity(n);
        let mut scale_refs: Vec<&DeviceBuffer> = Vec::with_capacity(n);
        let mut weight_scales: Vec<f32> = Vec::with_capacity(n);
        for &key in keys {
            let (packed, scale, weight_scale_2) = self
                .resident_entry(key)
                .ok_or_else(|| invalid("batch key is not resident"))?;
            packed_refs.push(packed);
            scale_refs.push(scale);
            weight_scales.push(weight_scale_2);
        }
        let result = if std::env::var_os("NEM35_CUDA_GROUPED_EXPERTS").is_some_and(|v| v == "1") {
            self.grouped_launches.set(self.grouped_launches.get() + 1);
            self.context.nvfp4_grouped_gemm(
                &packed_refs,
                &scale_refs,
                &weight_scales,
                [rows, columns],
                inputs,
            )?
        } else {
            self.context.nvfp4_matvec_batch(
                &packed_refs,
                &scale_refs,
                &weight_scales,
                [rows, columns],
                inputs,
            )?
        };
        for _ in 0..n {
            accounting::record_resident_call(Category::Routed);
        }
        Ok(result)
    }

    /// The device buffers and per-tensor scale of one resident or cached packed projection.
    fn resident_entry(&self, key: u64) -> Option<(&DeviceBuffer, &DeviceBuffer, f32)> {
        if let Some(entry) = self.resident_packed.get(&key) {
            return Some((
                &entry.device_packed,
                &entry.device_scale,
                entry.weight_scale_2,
            ));
        }
        self.packed_cache.get(&key).map(|entry| {
            (
                &entry.device_packed,
                &entry.device_scale,
                entry.weight_scale_2,
            )
        })
    }

    fn refuse_unresident_expert(&self) -> Result<(), EngError> {
        if self.resident_experts_only {
            return Err(invalid(
                "a routed expert is neither device-resident nor CPU-served; hybrid decode uploads none per token",
            ));
        }
        Ok(())
    }

    /// Uploads through the context and charges the wall time and bytes to the clock.
    fn timed_upload(&self, bytes: &[u8]) -> Result<DeviceBuffer, EngError> {
        let started = Instant::now();
        let buffer = self.context.upload(bytes);
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.clock
            .upload_nanos
            .set(self.clock.upload_nanos.get().saturating_add(nanos));
        self.clock.upload_bytes.set(
            self.clock
                .upload_bytes
                .get()
                .saturating_add(bytes.len() as u64),
        );
        buffer
    }

    /// Hybrid decode: routed experts are device-resident or CPU-served from here on, so the
    /// per-token packed upload paths and the packed LRU are closed.
    pub(crate) fn close_packed_uploads(&mut self) {
        self.resident_experts_only = true;
        self.packed_cache.clear();
        self.lru.retain(|key| !matches!(key, CacheKey::Packed(_)));
        self.cached_bytes = self.weight_cache.values().map(|entry| entry.bytes).sum();
    }

    /// Uploads one routed expert projection for the whole run. Keeps no host copy.
    pub(crate) fn load_resident_expert(
        &mut self,
        key: u64,
        packed: &[u8],
        scale: &[u8],
        weight_scale_2: f32,
        shape: [u32; 2],
    ) -> Result<(), EngError> {
        let _timer = CallTimer::start(&self.clock);
        self.context.ensure_usable()?;
        let rows =
            usize::try_from(shape[0]).map_err(|_| invalid("row count exceeds host limits"))?;
        let columns =
            usize::try_from(shape[1]).map_err(|_| invalid("column count exceeds host limits"))?;
        self.limits.check_shape([rows, columns])?;
        self.limits.check_packed(packed.len(), scale.len())?;
        if !weight_scale_2.is_finite() || weight_scale_2 <= 0.0 {
            return Err(invalid("weight_scale_2 must be finite and positive"));
        }
        if self.resident_packed.contains_key(&key) {
            return Err(invalid("resident expert key loaded twice"));
        }
        let pair_bytes = u64::try_from(
            packed
                .len()
                .checked_add(scale.len())
                .ok_or_else(|| invalid("resident expert size overflow"))?,
        )
        .map_err(|_| invalid("resident expert size exceeds u64"))?;
        let reservation = self.try_reserve_device(ResourceCategory::ExpertWeights, pair_bytes)?;
        let device_packed = self.timed_upload(packed)?;
        let device_scale = self.timed_upload(scale)?;
        self.resident_bytes = self.resident_bytes.saturating_add(pair_bytes);
        self.resident_packed.insert(
            key,
            ResidentPacked {
                device_packed,
                device_scale,
                weight_scale_2,
                bytes: pair_bytes,
                ledger_hold: reservation.map(LedgerReservation::commit),
            },
        );
        Ok(())
    }

    pub(crate) fn is_resident(&self, key: u64) -> bool {
        self.resident_packed.contains_key(&key)
    }

    pub(crate) fn resident_nvfp4_matvec(
        &mut self,
        key: u64,
        shape: [u32; 2],
        input: &[f32],
    ) -> Option<Result<Vec<f32>, EngError>> {
        let entry = self.resident_packed.get(&key)?;
        let _timer = CallTimer::start(&self.clock);
        let result = (|| {
            let rows =
                usize::try_from(shape[0]).map_err(|_| invalid("row count exceeds host limits"))?;
            let columns = usize::try_from(shape[1])
                .map_err(|_| invalid("column count exceeds host limits"))?;
            self.context.ensure_usable()?;
            self.limits.check_shape([rows, columns])?;
            accounting::record_resident_call(Category::Routed);
            self.context.nvfp4_matvec(
                &entry.device_packed,
                &entry.device_scale,
                entry.weight_scale_2,
                [rows, columns],
                input,
            )
        })();
        Some(result)
    }

    pub(crate) fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Free device memory as the driver reports it.
    pub(crate) fn free_device_bytes(&self) -> Result<u64, EngError> {
        let info = self.context.memory_info()?;
        u64::try_from(info.free).map_err(|_| invalid("free device memory exceeds u64"))
    }

    pub(crate) fn stage_bytes(&self) -> u64 {
        self.stage_bytes
    }

    pub(crate) fn weight_cache_budget(&self) -> u64 {
        self.cache_budget
    }

    /// Device memory that the dense weight cache and the staging slot may still take. A hybrid must
    /// not give this part of the free VRAM to resident experts.
    pub(crate) fn dense_reserve_bytes(&self) -> u64 {
        self.cache_budget.saturating_add(self.stage_bytes)
    }

    /// Lowers the dense weight cache ceiling. The cache evicts down to the new ceiling at the
    /// next insert.
    pub(crate) fn clamp_weight_cache_budget(&mut self, bytes: u64) {
        self.cache_budget = self.cache_budget.min(bytes);
    }

    pub(crate) fn stats(&self) -> DeviceStats {
        DeviceStats {
            calls: self.clock.calls.get(),
            call: Duration::from_nanos(self.clock.call_nanos.get()),
            upload: Duration::from_nanos(self.clock.upload_nanos.get()),
            upload_bytes: self.clock.upload_bytes.get(),
        }
    }

    pub(crate) fn stream_plan(&self) -> Option<super::admission::ChunkStreamPlan> {
        self.stream_plan
    }

    pub(crate) fn context(&self) -> &CudaContext {
        &self.context
    }

    fn touch(lru: &mut VecDeque<CacheKey>, key: CacheKey) {
        if let Some(position) = lru.iter().position(|&existing| existing == key) {
            lru.remove(position);
        }
        lru.push_back(key);
    }

    /// Evicts least-recently-used entries until `incoming` bytes fit.
    fn evict_for(&mut self, incoming: u64) {
        while self.cached_bytes.saturating_add(incoming) > self.cache_budget {
            let Some(evicted) = self.lru.pop_front() else {
                return;
            };
            let freed = match evicted {
                CacheKey::F32(pointer) => self.weight_cache.remove(&pointer).map(|old| old.bytes),
                CacheKey::Packed(key) => self.packed_cache.remove(&key).map(|old| old.bytes),
            };
            if let Some(bytes) = freed {
                self.cached_bytes = self.cached_bytes.saturating_sub(bytes);
            }
        }
    }

    #[cfg(test)]
    fn cached_weights(&self) -> usize {
        self.weight_cache.len()
    }

    pub(crate) fn new(admission: CudaAdmission) -> Result<Self, EngError> {
        let device_chain_enabled = parse_device_chain_env()?;
        let limits = admission.transfer_limits();
        let max_payload = admission.max_payload();
        let workspace = admission.workspace().clone();
        let mut cache_budget = 0;
        let stream_plan = admission.stream_plan();
        let context =
            CudaContext::with_pinned_stage(&workspace, max_payload, |memory, integrated| {
                admission.into_cleanup_with_cache(memory, integrated, &mut cache_budget)
            })?;
        Ok(Self {
            context,
            limits,
            weight_cache: HashMap::new(),
            packed_cache: HashMap::new(),
            resident_shared: HashMap::new(),
            resident_f8: HashMap::new(),
            f8_pointer_map: HashMap::new(),
            mamba_runner: None,
            device_chain_enabled,
            device_mamba_steps: std::cell::Cell::new(0),
            grouped_launches: std::cell::Cell::new(0),
            lru: VecDeque::new(),
            cached_bytes: 0,
            cache_budget,
            stream_plan,
            resident_packed: HashMap::new(),
            resident_bytes: 0,
            resident_experts_only: false,
            stage_bytes: u64::try_from(max_payload).unwrap_or(u64::MAX),
            ledger: None,
            clock: Rc::new(CallClock::default()),
        })
    }

    /// Projects one row and returns the winning vocabulary index without
    /// copying the row back to the host.
    pub(crate) fn head_argmax(
        &mut self,
        weight: &Tensor,
        input: &[f32],
    ) -> Result<(u32, f32), EngError> {
        let _timer = CallTimer::start(&self.clock);
        let (shape, bytes) = checked_matrix(weight, input)?;
        let _host_span = HostSpan::new("head_projection");
        self.context.ensure_usable()?;
        self.limits.check_shape(shape)?;
        if bytes.len() <= PINNED_STAGE_LIMIT_BYTES {
            self.context.linear_argmax_pinned_f32(bytes, shape, input)
        } else {
            self.limits.check_pageable(bytes.len())?;
            let device_weight = self.timed_upload(bytes)?;
            self.context.linear_argmax_f32(&device_weight, shape, input)
        }
    }

    /// Projects one head row on the device and returns the 60-byte compact row reduction without
    /// copying vocabulary logits back to the host. Covers F32, BF16, and F8 resident weights.
    pub(crate) fn head_row_score(
        &mut self,
        weight: &Tensor,
        input: &[f32],
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<crate::kernels::cuda::resident::top_logits::RowScore, EngError> {
        let _timer = CallTimer::start(&self.clock);
        if let Some(name) = self.f8_name_for(weight) {
            return self.resident_f8_dispatch(
                name,
                |ctx, codes, shape| {
                    ctx.bf16_matvec_row_score(codes, shape, input, selected, sampler_vocab)
                },
                |ctx, codes, scale, shape| {
                    ctx.f8_matvec_row_score(codes, scale, shape, input, selected, sampler_vocab)
                },
            );
        }
        let (shape, bytes) = checked_matrix(weight, input)?;
        let _host_span = HostSpan::new("head_compact_projection");
        self.project_f32(
            weight,
            bytes,
            shape,
            |ctx, bytes, shape| {
                ctx.linear_row_score_pinned_f32(bytes, shape, input, selected, sampler_vocab)
            },
            |ctx, buf, shape| ctx.linear_row_score_f32(buf, shape, input, selected, sampler_vocab),
        )
    }

    /// Projects one head row on the device and draws one token via the shared shortlist
    /// (`176–240 B/tok` D2H), covering resident F32, BF16, and F8 weights. Returns `Ok(None)`
    /// for small uncached pinned F32 heads without launching a projection so the caller can
    /// fall back to full logits.
    pub(crate) fn head_shortlist_sample(
        &mut self,
        weight: &Tensor,
        input: &[f32],
        sampler: &mut crate::family::sampler::Sampler,
        sampler_vocab: usize,
        bitmask: Option<&crate::tokenizer::lazy_grammar::LogitBitmask>,
    ) -> Result<Option<u32>, EngError> {
        let _timer = CallTimer::start(&self.clock);
        if let Some(name) = self.f8_name_for(weight) {
            let entry = self
                .resident_f8
                .get(name)
                .ok_or_else(|| invalid("dense weight not resident"))?;
            let picked = if entry.is_bf16 {
                self.context.bf16_matvec_shortlist_sample(
                    &entry.codes,
                    entry.shape,
                    input,
                    sampler,
                    sampler_vocab,
                    bitmask,
                )?
            } else {
                self.context.f8_matvec_shortlist_sample(
                    &entry.codes,
                    entry.scale,
                    entry.shape,
                    input,
                    sampler,
                    sampler_vocab,
                    bitmask,
                )?
            };
            return Ok(Some(picked));
        }
        let (shape, bytes) = checked_matrix(weight, input)?;
        let _host_span = HostSpan::new("head_shortlist_projection");
        self.project_f32(
            weight,
            bytes,
            shape,
            |_ctx, _bytes, _shape| Ok(None),
            |ctx, buf, shape| {
                ctx.linear_shortlist_sample_f32(buf, shape, input, sampler, sampler_vocab, bitmask)
                    .map(Some)
            },
        )
    }

    fn project_f32<R>(
        &mut self,
        weight: &Tensor,
        bytes: &[u8],
        shape: [usize; 2],
        pinned: impl FnOnce(&CudaContext, &[u8], [usize; 2]) -> Result<R, EngError>,
        resident: impl FnOnce(&CudaContext, &DeviceBuffer, [usize; 2]) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        self.context.ensure_usable()?;
        self.limits.check_shape(shape)?;
        // NEM35_NO_F32_CACHE=1 falls back to the per-call pinned/pageable
        // upload path for isolating F32-cache issues at production scale.
        if std::env::var_os("NEM35_NO_F32_CACHE").is_some_and(|v| v == "1") {
            if bytes.len() <= PINNED_STAGE_LIMIT_BYTES {
                return pinned(&self.context, bytes, shape);
            }
            self.limits.check_pageable(bytes.len())?;
            let device_weight = self.timed_upload(bytes)?;
            return resident(&self.context, &device_weight, shape);
        }
        let key = bytes.as_ptr() as usize;
        if let Some(entry) = self.weight_cache.get(&key) {
            Self::touch(&mut self.lru, CacheKey::F32(key));
            accounting::record_resident_call(Category::Dense);
            return resident(&self.context, &entry.buffer, shape);
        }
        if self.cache_budget == 0 {
            if bytes.len() <= PINNED_STAGE_LIMIT_BYTES {
                return pinned(&self.context, bytes, shape);
            }
            self.limits.check_pageable(bytes.len())?;
            let device_weight = self.timed_upload(bytes)?;
            return resident(&self.context, &device_weight, shape);
        }
        // Cache mode: one pageable upload per weight, then device residency.
        self.limits.check_pageable(bytes.len())?;
        let byte_len = u64::try_from(bytes.len()).map_err(|_| invalid("weight exceeds u64"))?;
        accounting::record_upload(Category::Dense, bytes.len());
        let buffer = self.timed_upload(bytes)?;
        let result = resident(&self.context, &buffer, shape);
        if result.is_ok() && byte_len <= self.cache_budget {
            self.evict_for(byte_len);
            if let Ok(reservation) =
                self.try_reserve_device(ResourceCategory::DenseWeights, byte_len)
            {
                self.cached_bytes += byte_len;
                self.lru.push_back(CacheKey::F32(key));
                self.weight_cache.insert(
                    key,
                    CachedWeight {
                        tensor: weight.clone(),
                        buffer,
                        bytes: byte_len,
                        ledger_hold: reservation.map(LedgerReservation::commit),
                    },
                );
            }
        }
        result
    }
}

impl Projector for CudaProjector {
    type Weight = Tensor;

    fn linear(&mut self, weight: &Tensor, input: &[f32]) -> Result<Vec<f32>, EngError> {
        let _timer = CallTimer::start(&self.clock);
        if let Some(name) = self.f8_name_for(weight) {
            return self.f8_linear(name, input);
        }
        let (shape, bytes) = checked_matrix(weight, input)?;
        let _host_span = HostSpan::new("f32_projection");
        self.project_f32(
            weight,
            bytes,
            shape,
            |ctx, bytes, shape| ctx.linear_pinned_f32(bytes, shape, input),
            |ctx, buf, shape| ctx.linear_f32(buf, shape, input),
        )
    }

    fn nvfp4_matvec_keyed(
        &mut self,
        key: u64,
        packed: &[u8],
        scale: &[u8],
        weight_scale_2: f32,
        shape: [u32; 2],
        input: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let _timer = CallTimer::start(&self.clock);
        let _host_span = HostSpan::new("nvfp4_projection");
        self.context.ensure_usable()?;
        let rows =
            usize::try_from(shape[0]).map_err(|_| invalid("row count exceeds host limits"))?;
        let columns =
            usize::try_from(shape[1]).map_err(|_| invalid("column count exceeds host limits"))?;
        self.limits.check_shape([rows, columns])?;
        self.limits.check_packed(packed.len(), scale.len())?;
        if let Some(entry) = self.resident_packed.get(&key) {
            accounting::record_resident_call(Category::Routed);
            return self.context.nvfp4_matvec(
                &entry.device_packed,
                &entry.device_scale,
                entry.weight_scale_2,
                [rows, columns],
                input,
            );
        }
        self.refuse_unresident_expert()?;
        if let Some(entry) = self.packed_cache.get(&key) {
            Self::touch(&mut self.lru, CacheKey::Packed(key));
            accounting::record_resident_call(Category::Routed);
            return self.context.nvfp4_matvec(
                &entry.device_packed,
                &entry.device_scale,
                weight_scale_2,
                [rows, columns],
                input,
            );
        }
        accounting::record_upload(Category::Routed, packed.len() + scale.len());
        let device_packed = self.timed_upload(packed)?;
        let device_scale = self.timed_upload(scale)?;
        let result = self.context.nvfp4_matvec(
            &device_packed,
            &device_scale,
            weight_scale_2,
            [rows, columns],
            input,
        );
        let pair_bytes = u64::try_from(
            packed
                .len()
                .checked_add(scale.len())
                .ok_or_else(|| invalid("packed pair size overflow"))?,
        )
        .map_err(|_| invalid("packed pair exceeds u64"))?;
        // NEM35_NO_PACKED_CACHE=1 skips device residency (upload per call).
        let cache_enabled = self.cache_budget > 0
            && !std::env::var_os("NEM35_NO_PACKED_CACHE").is_some_and(|v| v == "1");
        if result.is_ok() && cache_enabled && pair_bytes <= self.cache_budget {
            self.evict_for(pair_bytes);
            if let Ok(reservation) =
                self.try_reserve_device(ResourceCategory::ExpertWeights, pair_bytes)
            {
                self.cached_bytes += pair_bytes;
                self.lru.push_back(CacheKey::Packed(key));
                self.packed_cache.insert(
                    key,
                    CachedPacked {
                        packed: packed.to_vec(),
                        scale: scale.to_vec(),
                        weight_scale_2,
                        device_packed,
                        device_scale,
                        bytes: pair_bytes,
                        ledger_hold: reservation.map(LedgerReservation::commit),
                    },
                );
            }
        }
        result
    }

    fn bf16_matvec(
        &mut self,
        codes: &[u8],
        shape: [u32; 2],
        input: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let _host_span = HostSpan::new("bf16_projection");
        self.context.ensure_usable()?;
        let rows =
            usize::try_from(shape[0]).map_err(|_| invalid("row count exceeds host limits"))?;
        let columns =
            usize::try_from(shape[1]).map_err(|_| invalid("column count exceeds host limits"))?;
        self.limits.check_shape([rows, columns])?;
        if !codes.len().is_multiple_of(2) {
            return Err(invalid("BF16 codes must hold whole 16-bit values"));
        }
        if self.cache_budget == 0 {
            return Err(invalid(
                "stored BF16 projection requires an admitted device weight cache",
            ));
        }
        self.limits.check_pageable(codes.len())?;
        let buffer = self.context.upload_weight(codes)?;
        self.context.bf16_matvec(&buffer, [rows, columns], input)
    }

    fn f8_matvec(
        &mut self,
        codes: &[u8],
        weight_scale: f32,
        shape: [u32; 2],
        input: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let _host_span = HostSpan::new("f8_projection");
        self.context.ensure_usable()?;
        let rows =
            usize::try_from(shape[0]).map_err(|_| invalid("row count exceeds host limits"))?;
        let columns =
            usize::try_from(shape[1]).map_err(|_| invalid("column count exceeds host limits"))?;
        self.limits.check_shape([rows, columns])?;
        if self.cache_budget == 0 {
            return Err(invalid(
                "stored F8 projection requires an admitted device weight cache",
            ));
        }
        self.limits.check_pageable(codes.len())?;
        // No residency yet: the caller's slice has no stable identity here, so
        // a cached entry could be confused with a different later allocation
        // at the same address. Device residency for F8 arrives with the loader
        // wiring, which supplies checkpoint-identity keys like the packed path.
        let buffer = self.context.upload_weight(codes)?;
        self.context
            .f8_matvec(&buffer, weight_scale, [rows, columns], input)
    }

    fn expert_linear(&mut self, _: &Tensor, _: u32, _: &[f32]) -> Result<Vec<f32>, EngError> {
        self.context.ensure_usable()?;
        Err(invalid(
            "CUDA Mamba projector does not support expert_linear",
        ))
    }

    fn rows(&mut self, _: &Tensor, _: &[u32]) -> Result<Vec<f32>, EngError> {
        self.context.ensure_usable()?;
        Err(invalid("CUDA Mamba projector does not support rows"))
    }
}

/// Checks one matrix weight and one input row, returning the shape and the
/// weight bytes the device upload needs.
fn checked_matrix<'a>(
    weight: &'a Tensor,
    input: &[f32],
) -> Result<([usize; 2], &'a [u8]), EngError> {
    let _host_span = HostSpan::new("matrix_validation");
    let &[rows, columns] = weight.shape() else {
        return Err(invalid("linear weight must be a matrix"));
    };
    if weight.dtype() != Dtype::F32 {
        return Err(invalid("linear weight must be F32"));
    }
    let rows = usize::try_from(rows).map_err(|_| invalid("row count exceeds host limits"))?;
    let columns =
        usize::try_from(columns).map_err(|_| invalid("column count exceeds host limits"))?;
    if rows == 0 || columns == 0 {
        return Err(invalid("linear dimensions must be positive"));
    }
    if input.len() != columns || input.iter().any(|value| !value.is_finite()) {
        return Err(invalid(
            "linear input must be one finite row of the weight width",
        ));
    }
    let expected_bytes = rows
        .checked_mul(columns)
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| invalid("linear weight byte length exceeds host limits"))?;
    let bytes = weight
        .host_bytes()
        .ok_or_else(|| invalid("linear weight is not host-backed"))?;
    if bytes.len() != expected_bytes {
        return Err(invalid("linear weight byte length differs from its shape"));
    }
    if bytes
        .as_chunks::<4>()
        .0
        .iter()
        .any(|bytes| !f32::from_le_bytes(*bytes).is_finite())
    {
        return Err(invalid("linear weight must be finite"));
    }
    Ok(([rows, columns], bytes))
}

fn invalid(message: &str) -> EngError {
    EngError::BadRequest(format!("NemotronH CUDA projector: {message}"))
}

#[cfg(test)]
mod batch_tests {
    use super::CudaProjector;
    use crate::{
        EngError,
        family::nemotron::nemotron35::admission::{
            self, ACTIVATION_WORKSPACE_BYTES,
            cuda::{CudaPlanInput, admit_cuda_plan},
        },
        kernels::cuda::CudaContext,
        memory::MemoryPolicy,
    };

    fn projector() -> CudaProjector {
        let largest = 2048_u64;
        let host_base = largest
            .checked_mul(8)
            .and_then(|copies| copies.checked_add(ACTIVATION_WORKSPACE_BYTES))
            .and_then(|bytes| bytes.checked_add(1 << 20))
            .unwrap();
        let admission = admit_cuda_plan(
            CudaPlanInput {
                host_base_bytes: host_base,
                largest_tensor_bytes: largest,
                packed_pair_bytes: largest,
                // The batch multiplies rows by the expert count, so the fixed
                // workspace must cover n * rows of output (3 * 16 here).
                max_shape: [48, 32],
                device_weight_cache_bytes: 1 << 20,
            },
            MemoryPolicy::default_share(),
            admission::host_available_bytes().expect("measured host memory"),
        )
        .unwrap();
        CudaProjector::new(admission).unwrap()
    }

    fn context(projector: &CudaProjector) -> &CudaContext {
        projector.context()
    }

    /// One synthetic expert: distinct packed nibbles and scales so any cross
    /// expert mixing in the batch kernel would change the result.
    fn expert(seed: u8) -> (Vec<u8>, Vec<u8>, f32) {
        let mut packed = vec![0u8; 16 * 32 / 2];
        let mut scale = vec![0u8; 16 * 32 / 16];
        for (index, byte) in packed.iter_mut().enumerate() {
            *byte = seed.wrapping_add(index as u8);
        }
        for (index, byte) in scale.iter_mut().enumerate() {
            *byte = 0x30u8.wrapping_add(seed).wrapping_add(index as u8);
        }
        let weight_scale_2 = 0.5 + f32::from(seed) * 0.01;
        (packed, scale, weight_scale_2)
    }

    #[test]
    fn batched_matvec_is_bit_identical_to_single_calls() -> Result<(), EngError> {
        if !crate::kernels::cuda::device_present("batched_matvec_is_bit_identical_to_single_calls")
        {
            return Ok(());
        }
        let projector = projector();
        let context = context(&projector);
        const N: usize = 3;
        const ROWS: usize = 16;
        const COLS: usize = 32;
        let experts: Vec<_> = (0..N).map(|seed| expert(seed as u8)).collect();
        let inputs: Vec<Vec<f32>> = (0..N)
            .map(|e| (0..COLS).map(|c| (e * 7 + c) as f32 * 0.25 - 8.0).collect())
            .collect();
        // Single-call truth.
        let mut singles = Vec::new();
        for ((packed, scale, weight_scale_2), input) in experts.iter().zip(&inputs) {
            let device_packed = context.upload(packed)?;
            let device_scale = context.upload(scale)?;
            singles.push(context.nvfp4_matvec(
                &device_packed,
                &device_scale,
                *weight_scale_2,
                [ROWS, COLS],
                input,
            )?);
        }
        // Batch: one launch, one sync.
        let packed_buffers: Vec<_> = experts
            .iter()
            .map(|(packed, _, _)| context.upload(packed))
            .collect::<Result<Vec<_>, _>>()?;
        let scale_buffers: Vec<_> = experts
            .iter()
            .map(|(_, scale, _)| context.upload(scale))
            .collect::<Result<Vec<_>, _>>()?;
        let packed_refs: Vec<&_> = packed_buffers.iter().collect();
        let scale_refs: Vec<&_> = scale_buffers.iter().collect();
        let scales: Vec<f32> = experts.iter().map(|(_, _, s)| *s).collect();
        let mut flat_inputs = Vec::with_capacity(N * COLS);
        for input in &inputs {
            flat_inputs.extend_from_slice(input);
        }
        let batched = context.nvfp4_matvec_batch(
            &packed_refs,
            &scale_refs,
            &scales,
            [ROWS, COLS],
            &flat_inputs,
        )?;
        for expert in 0..N {
            let single = &singles[expert];
            let batch_slice = &batched[expert * ROWS..(expert + 1) * ROWS];
            assert_eq!(single, batch_slice, "expert {expert} differs");
        }
        Ok(())
    }
}

#[cfg(test)]
mod bf16_f8_tests {
    use super::CudaProjector;
    use crate::family::project::Projector;

    fn projector(cache_bytes: u64) -> CudaProjector {
        use crate::{
            family::nemotron::nemotron35::admission::{
                self, ACTIVATION_WORKSPACE_BYTES,
                cuda::{CudaPlanInput, admit_cuda_plan},
            },
            memory::MemoryPolicy,
        };
        let largest = 32_u64;
        let host_base_bytes = largest
            .checked_mul(4)
            .and_then(|copies| copies.checked_add(ACTIVATION_WORKSPACE_BYTES))
            .and_then(|bytes| bytes.checked_add(cache_bytes))
            .unwrap();
        let admission = admit_cuda_plan(
            CudaPlanInput {
                host_base_bytes,
                largest_tensor_bytes: largest,
                packed_pair_bytes: 0,
                max_shape: [4, 4],
                device_weight_cache_bytes: cache_bytes,
            },
            MemoryPolicy::default_share(),
            admission::host_available_bytes().expect("measured host memory"),
        )
        .unwrap();
        CudaProjector::new(admission).unwrap()
    }

    #[test]
    fn stored_bf16_projection_matches_the_widened_reference_exactly() {
        if !crate::kernels::cuda::device_present(
            "stored_bf16_projection_matches_the_widened_reference_exactly",
        ) {
            return;
        }
        // 1.0, -2.0, 0.5, 4.0 as BF16 bit patterns: exactly representable, so
        // widening is exact and the reference dot products are the F32 truth.
        let values = [1.0f32, -2.0, 0.5, 4.0, 0.25, -0.5, 2.0, 8.0];
        let codes: Vec<u8> = values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let input = [1.0, -2.0, 0.5, 4.0];
        let dot = |row: usize| {
            values[row * 4..row * 4 + 4]
                .iter()
                .zip(&input)
                .map(|(w, x)| w * x)
                .sum::<f32>()
        };
        let mut cuda = projector(64);
        let actual = cuda.bf16_matvec(&codes, [2, 4], &input).unwrap();
        assert_eq!(actual.len(), 2);
        assert_eq!(actual[0], dot(0));
        assert_eq!(actual[1], dot(1));
    }
}

#[cfg(test)]
mod f8_tests {
    use super::CudaProjector;
    use crate::{family::project::Projector, kernels::f8};

    fn projector() -> CudaProjector {
        use crate::{
            family::nemotron::nemotron35::admission::{
                self, ACTIVATION_WORKSPACE_BYTES,
                cuda::{CudaPlanInput, admit_cuda_plan},
            },
            memory::MemoryPolicy,
        };
        let largest = 16_u64;
        let host_base_bytes = largest
            .checked_mul(4)
            .and_then(|copies| copies.checked_add(ACTIVATION_WORKSPACE_BYTES))
            .unwrap();
        let admission = admit_cuda_plan(
            CudaPlanInput {
                host_base_bytes: host_base_bytes
                    .checked_add(16)
                    .expect("fixture budget fits"),
                largest_tensor_bytes: largest,
                packed_pair_bytes: 0,
                max_shape: [4, 4],
                device_weight_cache_bytes: 16,
            },
            MemoryPolicy::default_share(),
            admission::host_available_bytes().expect("measured host memory"),
        )
        .unwrap();
        CudaProjector::new(admission).unwrap()
    }

    #[test]
    fn stored_f8_projection_matches_the_decoded_reference_exactly() {
        if !crate::kernels::cuda::device_present(
            "stored_f8_projection_matches_the_decoded_reference_exactly",
        ) {
            return;
        }
        // Codes from the existing fixture family: finite E4M3FN values with a
        // positive per-tensor scale, so the decoded reference is finite.
        let codes = [0x38, 0x40, 0xb8, 0x30, 0x38, 0x40, 0xb8, 0x30];
        let weight_scale = 2.0f32;
        let (reference, _) = f8::WeightBlock {
            codes: &codes,
            weight_scale: &weight_scale.to_le_bytes(),
            input_scale: None,
        }
        .decode(&[2, 4])
        .unwrap();
        let expected: Vec<f32> = reference
            .host_bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let input = [1.0, -2.0, 0.5, 4.0];
        let dot = |row: usize| {
            expected[row * 4..row * 4 + 4]
                .iter()
                .zip(&input)
                .map(|(w, x)| w * x)
                .sum::<f32>()
        };
        let mut cuda = projector();
        let actual = cuda
            .f8_matvec(&codes, weight_scale, [2, 4], &input)
            .unwrap();
        assert_eq!(actual.len(), 2);
        assert_eq!(actual[0], dot(0));
        assert_eq!(actual[1], dot(1));
    }
}

#[cfg(test)]
mod tests {
    // Each test owns a live CUDA adapter lease and the process-wide admission
    // ledger retains host credit on ordinary drops, so this group is designed
    // for serialized execution: run it with --test-threads=1 (the process cap
    // is two concurrent adapter leases; parallel construction fails fast).

    use super::CudaProjector;
    use crate::{
        EngError,
        family::project::Projector,
        kernels::{f8, nvfp4},
        tensor::{Dtype, Tensor},
    };

    fn tensor(shape: &[u32], values: &[f32]) -> Tensor {
        Tensor::try_from_host(
            Dtype::F32,
            shape.to_vec(),
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )
        .unwrap()
    }

    fn admitted_projector(max_shape: [u64; 2]) -> CudaProjector {
        use crate::{
            family::nemotron::nemotron35::admission::{
                self, ACTIVATION_WORKSPACE_BYTES,
                cuda::{CudaPlanInput, admit_cuda_plan},
            },
            memory::MemoryPolicy,
        };
        let largest = max_shape[0]
            .checked_mul(max_shape[1])
            .and_then(|elements| elements.checked_mul(4))
            .unwrap();
        let host_base_bytes = largest
            .checked_mul(4)
            .and_then(|copies| copies.checked_add(ACTIVATION_WORKSPACE_BYTES))
            .unwrap();
        let admission = admit_cuda_plan(
            CudaPlanInput {
                host_base_bytes,
                largest_tensor_bytes: largest,
                packed_pair_bytes: 0,
                max_shape,
                device_weight_cache_bytes: 0,
            },
            MemoryPolicy::default_share(),
            admission::host_available_bytes().expect("measured host memory"),
        )
        .unwrap();
        CudaProjector::new(admission).unwrap()
    }

    fn cached_projector(max_shape: [u64; 2], cache_bytes: u64) -> CudaProjector {
        use crate::{
            family::nemotron::nemotron35::admission::{
                self, ACTIVATION_WORKSPACE_BYTES,
                cuda::{CudaPlanInput, admit_cuda_plan},
            },
            memory::MemoryPolicy,
        };
        let largest = max_shape[0]
            .checked_mul(max_shape[1])
            .and_then(|elements| elements.checked_mul(4))
            .unwrap();
        let host_base_bytes = largest
            .checked_mul(4)
            .and_then(|copies| copies.checked_add(ACTIVATION_WORKSPACE_BYTES))
            .unwrap()
            .saturating_add(cache_bytes);
        let admission = admit_cuda_plan(
            CudaPlanInput {
                host_base_bytes,
                largest_tensor_bytes: largest,
                packed_pair_bytes: 0,
                max_shape,
                device_weight_cache_bytes: cache_bytes,
            },
            MemoryPolicy::default_share(),
            admission::host_available_bytes().expect("measured host memory"),
        )
        .unwrap();
        CudaProjector::new(admission).unwrap()
    }

    #[test]
    fn cuda_projection_matches_exact_decoded_fp8_and_nvfp4_fixtures() {
        if !crate::kernels::cuda::device_present(
            "cuda_projection_matches_exact_decoded_fp8_and_nvfp4_fixtures",
        ) {
            return;
        }
        let mut projector = admitted_projector([1, 16]);
        // Same codes and scales as tests/nemotron35_loader.rs; input scales are not weights.
        let (fp8, scale) = f8::WeightBlock {
            codes: &[0x38, 0x40, 0xb8, 0x30],
            weight_scale: &2.0f32.to_le_bytes(),
            input_scale: Some(&0.25f32.to_le_bytes()),
        }
        .decode(&[1, 4])
        .unwrap();
        assert_eq!(scale, Some(0.25));
        let nvfp4 = nvfp4::WeightBlock {
            packed: &[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe],
            weight_scale: &[0x40],
            weight_scale_2: 0.5,
            input_scale: Some(0.125),
        }
        .decode(&[1, 16], Dtype::F32)
        .unwrap();
        let fp8_bytes = fp8.host_bytes().unwrap().to_vec();
        let nvfp4_bytes = nvfp4.host_bytes().unwrap().to_vec();
        assert_eq!(
            projector.linear(&fp8, &[1.0, -2.0, 0.5, 4.0]).unwrap(),
            [-3.0]
        );
        let mut selector = [0.0; 16];
        selector[7] = 2.0;
        selector[15] = -1.0;
        assert_eq!(projector.linear(&nvfp4, &selector).unwrap(), [18.0]);
        assert_eq!(
            projector.linear(&fp8, &[-1.0, 2.0, -0.5, -4.0]).unwrap(),
            [3.0]
        );
        assert_eq!(fp8.host_bytes().unwrap(), fp8_bytes);
        assert_eq!(nvfp4.host_bytes().unwrap(), nvfp4_bytes);
        assert_eq!(selector[7], 2.0);
        assert_eq!(selector[15], -1.0);
    }

    #[test]
    fn cuda_projection_rejects_invalid_weights_inputs_and_unsupported_operations() {
        if !crate::kernels::cuda::device_present(
            "cuda_projection_rejects_invalid_weights_inputs_and_unsupported_operations",
        ) {
            return;
        }
        let mut projector = admitted_projector([1, 2]);
        let weight = tensor(&[1, 2], &[1.0, 2.0]);
        for invalid in [
            tensor(&[2], &[1.0, 2.0]),
            tensor(&[0, 2], &[]),
            tensor(&[1, 0], &[]),
            tensor(&[1, 2], &[f32::NAN, 1.0]),
            tensor(&[1, 2], &[1.0, f32::INFINITY]),
            tensor(&[1, 2], &[f32::NEG_INFINITY, 1.0]),
            Tensor::try_from_host(Dtype::U8, vec![1, 2], vec![1, 2]).unwrap(),
        ] {
            assert!(matches!(
                projector.linear(&invalid, &[1.0, 1.0]),
                Err(EngError::BadRequest(_))
            ));
        }
        for input in [
            &[][..],
            &[1.0],
            &[1.0, 2.0, 3.0],
            &[f32::NAN, 1.0],
            &[1.0, f32::INFINITY],
            &[f32::NEG_INFINITY, 1.0],
        ] {
            assert!(matches!(
                projector.linear(&weight, input),
                Err(EngError::BadRequest(_))
            ));
        }
        assert!(matches!(
            projector.expert_linear(&weight, 0, &[1.0, 1.0]),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            projector.rows(&weight, &[0]),
            Err(EngError::BadRequest(_))
        ));
        assert_eq!(projector.linear(&weight, &[2.0, 3.0]).unwrap(), [8.0]);
    }

    #[test]
    fn cached_linear_returns_identical_results_and_resuses_resident_weights() {
        if !crate::kernels::cuda::device_present(
            "cached_linear_returns_identical_results_and_resuses_resident_weights",
        ) {
            return;
        }
        let mut cached = cached_projector([2, 2], 1 << 20);
        let mut streaming = admitted_projector([2, 2]);
        let a = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = tensor(&[2, 2], &[0.5, -1.0, 2.5, 0.0]);
        for weight in [&a, &b] {
            let expected = streaming.linear(weight, &[2.0, 1.0]).unwrap();
            assert_eq!(cached.linear(weight, &[2.0, 1.0]).unwrap(), expected);
            // The repeat comes from the resident device copy, not a new upload.
            assert_eq!(cached.linear(weight, &[2.0, 1.0]).unwrap(), expected);
        }
        assert_eq!(cached.cached_weights(), 2);
    }

    #[test]
    fn cache_evicts_lru_under_budget_and_keeps_exact_results() {
        if !crate::kernels::cuda::device_present(
            "cache_evicts_lru_under_budget_and_keeps_exact_results",
        ) {
            return;
        }
        // The budget holds exactly one [2, 2] tensor (16 bytes).
        let mut cached = cached_projector([2, 2], 16);
        let mut streaming = admitted_projector([2, 2]);
        let a = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = tensor(&[2, 2], &[0.5, -1.0, 2.5, 0.0]);
        for round in 0..3 {
            for weight in [&a, &b] {
                let expected = streaming.linear(weight, &[2.0, 1.0]).unwrap();
                assert_eq!(
                    cached.linear(weight, &[2.0, 1.0]).unwrap(),
                    expected,
                    "round {round}"
                );
            }
        }
        assert_eq!(
            cached.cached_weights(),
            1,
            "budget admits exactly one entry"
        );
    }

    #[test]
    fn cuda_head_argmax_returns_the_lowest_index_of_the_largest_logit() {
        if !crate::kernels::cuda::device_present(
            "cuda_head_argmax_returns_the_lowest_index_of_the_largest_logit",
        ) {
            return;
        }
        let mut projector = admitted_projector([3, 2]);
        // Rows 1 and 2 tie at the maximum.
        let weight = tensor(&[3, 2], &[1.0, 0.0, 3.0, 0.0, 3.0, 0.0]);
        let (token, value) = projector.head_argmax(&weight, &[2.0, 5.0]).unwrap();
        assert_eq!(token, 1);
        assert_eq!(value, 6.0);
        let row = projector.linear(&weight, &[2.0, 5.0]).unwrap();
        assert_eq!(row, vec![2.0, 6.0, 6.0]);
        assert_eq!(row[token as usize], value);
        let single = tensor(&[1, 2], &[2.0, -1.0]);
        assert_eq!(projector.head_argmax(&single, &[1.0, 1.0]).unwrap().0, 0);
    }

    #[test]
    fn cuda_head_row_score_covers_pinned_f32_bf16_and_f8_resident_paths() {
        use crate::family::{
            scoring::assert_compact_row_close,
            step::stepper::{compact_row_from_logits, compact_row_from_score},
        };

        if !crate::kernels::cuda::device_present(
            "cuda_head_row_score_covers_pinned_f32_bf16_and_f8_resident_paths",
        ) {
            return;
        }
        let f32_weight = tensor(&[3, 2], &[1.0, -0.5, 2.0, 0.25, -1.5, 3.0]);
        let input = [2.0f32, -1.0];

        // 1. budget=0 exercises the pinned F32 linear_row_score_pinned_f32 path.
        let mut pinned = admitted_projector([3, 2]);
        assert_eq!(pinned.weight_cache_budget(), 0);
        let full = pinned.linear(&f32_weight, &input).unwrap();
        let want_f32 = compact_row_from_logits(&full, 3, 3, 2).unwrap();
        let got_f32 =
            compact_row_from_score(pinned.head_row_score(&f32_weight, &input, 2, 3).unwrap());
        assert_compact_row_close(&got_f32, &want_f32);

        // 2. BF16 resident link via ensure_f8_resident(..., bf16=true) -> bf16_matvec_row_score.
        let bf16_vals = [1.0f32, -2.0, 0.5, 4.0, 0.25, -0.5];
        let bf16_codes: Vec<u8> = bf16_vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let bf16_ptr = f32_weight.host_bytes().unwrap().as_ptr() as usize;
        pinned
            .ensure_f8_resident("lm_head_bf16", &bf16_codes, 1.0, [3, 2], true)
            .unwrap();
        pinned.link_f8_pointer(bf16_ptr, "lm_head_bf16");
        let bf16_logits = pinned.f8_linear("lm_head_bf16", &input).unwrap();
        let want_bf16 = compact_row_from_logits(&bf16_logits, 3, 2, 1).unwrap();
        let got_bf16 =
            compact_row_from_score(pinned.head_row_score(&f32_weight, &input, 1, 2).unwrap());
        assert_compact_row_close(&got_bf16, &want_bf16);

        // 3. F8_E4M3 resident link via ensure_f8_resident(..., bf16=false) -> f8_matvec_row_score.
        let f8_weight = tensor(&[3, 2], &[0.0; 6]);
        let f8_codes = [0x38u8, 0x40, 0xb8, 0x30, 0x3c, 0xbc];
        let f8_ptr = f8_weight.host_bytes().unwrap().as_ptr() as usize;
        pinned
            .ensure_f8_resident("lm_head_f8", &f8_codes, 2.0, [3, 2], false)
            .unwrap();
        pinned.link_f8_pointer(f8_ptr, "lm_head_f8");
        let f8_logits = pinned.f8_linear("lm_head_f8", &input).unwrap();
        let want_f8 = compact_row_from_logits(&f8_logits, 3, 3, 0).unwrap();
        let got_f8 =
            compact_row_from_score(pinned.head_row_score(&f8_weight, &input, 0, 3).unwrap());
        assert_compact_row_close(&got_f8, &want_f8);
    }

    #[test]
    fn cuda_head_shortlist_sample_covers_f32_bf16_and_f8_resident_paths() {
        use crate::family::sampler::{Sampler, SamplingParams};

        if !crate::kernels::cuda::device_present(
            "cuda_head_shortlist_sample_covers_f32_bf16_and_f8_resident_paths",
        ) {
            return;
        }
        let f32_weight = tensor(&[3, 2], &[1.0, -0.5, 2.0, 0.25, -1.5, 3.0]);
        let input = [2.0f32, -1.0];
        let params = SamplingParams::new(0.8, 1.0, 2).unwrap();

        // 1. budget=0 small F32 falls back cleanly (Ok(None)) without mutating sampler.
        let mut pinned = admitted_projector([3, 2]);
        let mut s_pin = Sampler::new(params, 7);
        let rng0 = s_pin.rng_state();
        assert_eq!(
            pinned
                .head_shortlist_sample(&f32_weight, &input, &mut s_pin, 3, None)
                .unwrap(),
            None
        );
        assert_eq!(s_pin.rng_state(), rng0);

        // 2. BF16 resident shortlist matches host sampler.
        let bf16_vals = [1.0f32, -2.0, 0.5, 4.0, 0.25, -0.5];
        let bf16_codes: Vec<u8> = bf16_vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let bf16_ptr = f32_weight.host_bytes().unwrap().as_ptr() as usize;
        pinned
            .ensure_f8_resident("lm_head_bf16_sl", &bf16_codes, 1.0, [3, 2], true)
            .unwrap();
        pinned.link_f8_pointer(bf16_ptr, "lm_head_bf16_sl");
        let bf16_logits = pinned.f8_linear("lm_head_bf16_sl", &input).unwrap();
        let mut host_b = Sampler::new(params, 11);
        let mut dev_b = Sampler::new(params, 11);
        assert_eq!(
            pinned
                .head_shortlist_sample(&f32_weight, &input, &mut dev_b, 3, None)
                .unwrap(),
            Some(host_b.sample(&bf16_logits).unwrap())
        );
        assert_eq!(dev_b.rng_state(), host_b.rng_state());

        // 3. F8_E4M3 resident shortlist matches host sampler.
        let f8_weight = tensor(&[3, 2], &[0.0; 6]);
        let f8_codes = [0x38u8, 0x40, 0xb8, 0x30, 0x3c, 0xbc];
        let f8_ptr = f8_weight.host_bytes().unwrap().as_ptr() as usize;
        pinned
            .ensure_f8_resident("lm_head_f8_sl", &f8_codes, 2.0, [3, 2], false)
            .unwrap();
        pinned.link_f8_pointer(f8_ptr, "lm_head_f8_sl");
        let f8_logits = pinned.f8_linear("lm_head_f8_sl", &input).unwrap();
        let mut host_f8 = Sampler::new(params, 13);
        let mut dev_f8 = Sampler::new(params, 13);
        assert_eq!(
            pinned
                .head_shortlist_sample(&f8_weight, &input, &mut dev_f8, 3, None)
                .unwrap(),
            Some(host_f8.sample(&f8_logits).unwrap())
        );
        assert_eq!(dev_f8.rng_state(), host_f8.rng_state());

        // 4. Cached resident F32 shortlist matches host sampler.
        let mut cached = cached_projector([3, 2], 4096);
        let full = cached.linear(&f32_weight, &input).unwrap();
        let mut host_f32 = Sampler::new(params, 17);
        let mut dev_f32 = Sampler::new(params, 17);
        assert_eq!(
            cached
                .head_shortlist_sample(&f32_weight, &input, &mut dev_f32, 3, None)
                .unwrap(),
            Some(host_f32.sample(&full).unwrap())
        );
        assert_eq!(dev_f32.rng_state(), host_f32.rng_state());
    }

    #[test]
    fn parse_device_chain_value_validates_tri_state_and_fails_closed() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        assert!(!super::parse_device_chain_value(None).unwrap());
        assert!(!super::parse_device_chain_value(Some(OsStr::new(""))).unwrap());
        assert!(!super::parse_device_chain_value(Some(OsStr::new("   "))).unwrap());
        for truthy in ["1", "on", "TRUE", " Yes "] {
            assert!(
                super::parse_device_chain_value(Some(OsStr::new(truthy))).unwrap(),
                "expected true for {truthy:?}"
            );
        }
        for falsy in ["0", "off", "FALSE", " No "] {
            assert!(
                !super::parse_device_chain_value(Some(OsStr::new(falsy))).unwrap(),
                "expected false for {falsy:?}"
            );
        }
        for invalid in ["ture", "2", "auto"] {
            let err = super::parse_device_chain_value(Some(OsStr::new(invalid))).unwrap_err();
            match err {
                EngError::BadRequest(msg) => assert!(
                    msg.contains(super::DEVICE_CHAIN_ENV),
                    "missing switch name in {msg}"
                ),
                other => panic!("expected BadRequest for {invalid:?}, got {other:?}"),
            }
        }
        let non_utf8 = OsStr::from_bytes(b"\xff");
        let err = super::parse_device_chain_value(Some(non_utf8)).unwrap_err();
        match err {
            EngError::BadRequest(msg) => assert!(
                msg.contains(super::DEVICE_CHAIN_ENV),
                "missing switch name in {msg}"
            ),
            other => panic!("expected BadRequest for non-UTF-8, got {other:?}"),
        }
    }

    fn packed_cached_projector(
        max_shape: [u64; 2],
        cache_bytes: u64,
        packed_pair_bytes: u64,
    ) -> CudaProjector {
        use crate::{
            family::nemotron::nemotron35::admission::{
                self, ACTIVATION_WORKSPACE_BYTES,
                cuda::{CudaPlanInput, admit_cuda_plan},
            },
            memory::MemoryPolicy,
        };
        let largest = max_shape[0]
            .checked_mul(max_shape[1])
            .and_then(|elements| elements.checked_mul(4))
            .unwrap();
        let host_base_bytes = largest
            .checked_mul(4)
            .and_then(|copies| copies.checked_add(ACTIVATION_WORKSPACE_BYTES))
            .unwrap()
            .saturating_add(cache_bytes)
            .saturating_add(packed_pair_bytes);
        let admission = admit_cuda_plan(
            CudaPlanInput {
                host_base_bytes,
                largest_tensor_bytes: largest,
                packed_pair_bytes,
                max_shape,
                device_weight_cache_bytes: cache_bytes,
            },
            MemoryPolicy::default_share(),
            admission::host_available_bytes().expect("measured host memory"),
        )
        .unwrap();
        CudaProjector::new(admission).unwrap()
    }

    #[test]
    fn cuda_projector_resource_ledger_adopts_tracks_evicts_and_releases() {
        use crate::family::mem::resource_ledger::{
            PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
        };
        use std::sync::Arc;

        if !crate::kernels::cuda::device_present(
            "cuda_projector_resource_ledger_adopts_tracks_evicts_and_releases",
        ) {
            return;
        }
        let mut projector = packed_cached_projector([16, 32], 512, 512);
        let f8_codes = [0x38u8; 16 * 32];
        projector
            .ensure_f8_resident("pre_f8", &f8_codes, 1.0, [16, 32], false)
            .unwrap();
        let (packed, scale, ws2) = (
            vec![0x10u8; 16 * 32 / 2],
            vec![0x40u8; 16 * 32 / 16],
            1.0f32,
        );
        projector
            .load_resident_expert(1, &packed, &scale, ws2, [16, 32])
            .unwrap();

        let ledger = Arc::new(ResourceLedger::from_current_host(1 << 28, 1 << 28, 0));
        let owner = ledger.register_owner(ResourceOwnerKind::Engine, "nem35_proj_test");
        let slot_dom = ledger.slot_domain(PhysicalMemoryDomain::DiscreteDevice);
        let backed = |cat| ledger.snapshot().category(slot_dom, cat).backed_bytes;
        projector.bind_resource_ledger(&ledger, owner);
        let pre_dense = f8_codes.len() as u64;
        let pre_expert = (packed.len() + scale.len()) as u64;
        assert_eq!(backed(ResourceCategory::DenseWeights), pre_dense);
        assert_eq!(backed(ResourceCategory::ExpertWeights), pre_expert);
        // Re-binding the same Arc and owner is idempotent (zero double-count).
        projector.bind_resource_ledger(&ledger, owner);
        assert_eq!(backed(ResourceCategory::DenseWeights), pre_dense);
        assert_eq!(backed(ResourceCategory::ExpertWeights), pre_expert);

        // Post-bind shared dense and cached packed uploads reserve exact bytes.
        projector
            .ensure_shared_resident(
                0,
                &packed,
                &scale,
                ws2,
                [16, 32],
                &packed,
                &scale,
                ws2,
                [16, 32],
            )
            .unwrap();
        let shared_bytes = pre_expert * 2;
        assert_eq!(
            backed(ResourceCategory::DenseWeights),
            pre_dense + shared_bytes
        );
        projector
            .ensure_packed_resident(2, &packed, &scale, ws2, [16, 32])
            .unwrap();
        assert_eq!(backed(ResourceCategory::ExpertWeights), pre_expert * 2);
        // Adding key 3 exceeds the 512 B cache budget and evicts key 2's ledger hold.
        projector
            .ensure_packed_resident(3, &packed, &scale, ws2, [16, 32])
            .unwrap();
        assert_eq!(backed(ResourceCategory::ExpertWeights), pre_expert * 2);

        // close_packed_uploads frees cached packed bytes cleanly while retaining resident entries.
        projector.close_packed_uploads();
        assert_eq!(backed(ResourceCategory::ExpertWeights), pre_expert);

        // Dropping projector releases every remaining dense and expert byte back to 0.
        drop(projector);
        assert_eq!(backed(ResourceCategory::DenseWeights), 0);
        assert_eq!(backed(ResourceCategory::ExpertWeights), 0);

        // Tight ledger refuses new post-bind resident upload before allocating.
        let mut tight_proj = packed_cached_projector([16, 32], 512, 512);
        let tight = Arc::new(ResourceLedger::from_current_host(128, 128, 0));
        let tight_owner = tight.register_owner(ResourceOwnerKind::Engine, "nem35_proj_tight");
        let tight_dom = tight.slot_domain(PhysicalMemoryDomain::DiscreteDevice);
        tight_proj.bind_resource_ledger(&tight, tight_owner);
        let err = tight_proj
            .ensure_f8_resident("too_big", &f8_codes, 1.0, [16, 32], false)
            .unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)), "unexpected {err:?}");
        assert_eq!(tight_proj.resident_f8_count(), 0);
        assert_eq!(
            tight
                .snapshot()
                .category(tight_dom, ResourceCategory::DenseWeights)
                .backed_bytes,
            0
        );
    }
}
