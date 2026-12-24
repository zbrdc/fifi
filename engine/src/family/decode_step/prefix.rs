//! Committed checkpoint payloads and numerical path identity for specialist CUDA prefix reuse.

use super::{
    state::{
        ResidentState,
        device_tip::DeviceTip,
        export::ExportedState,
        pinned::{MAX_RETAINED, PendingPinned, PinnedSnapshot, PrefixPinPool},
    },
    state_layout::StateLayout,
};
use crate::EngError;
use crate::family::graph_state::book::Health;
use crate::family::kv_disk::{FamilyContract, LoadIdentity};
use crate::family::kv_format::KvTransformMeta;
use crate::family::session::{
    DecodeSession, PrefixIdentity, PrefixSlot, SaveKind, StoreLimits, shadow_block_lcp_enabled,
};
pub(crate) use crate::family::session_park::{
    HOST_HEADROOM, admission_budget, admit_pageable, byte_limit,
    default_pin_bytes as shared_default_pin_bytes, entry_bytes,
    planned_entries as shared_planned_entries, second_tiered_entry_refusal,
};
#[cfg(test)]
pub(crate) use crate::family::session_park::{admit_or_log, pageable_required};
use crate::family::step_dims::KvMode;
use crate::kernels::cuda::{CudaContext, DeviceStream};
use crate::sched::job::{PrefixReport, PrefixSource};
use std::time::Instant;

pub(crate) enum CudaSavedPrefix {
    Pageable(ExportedState),
    Pinned {
        state: PinnedSnapshot,
        payload_bytes: usize,
    },
}

pub(crate) trait CheckpointPayload {
    fn payload_bytes(&self) -> u64;
}

impl CheckpointPayload for CudaSavedPrefix {
    fn payload_bytes(&self) -> u64 {
        match self {
            Self::Pageable(state) => state.payload_bytes(),
            Self::Pinned { payload_bytes, .. } => *payload_bytes as u64,
        }
    }
}

impl CheckpointPayload for Vec<ExportedState> {
    fn payload_bytes(&self) -> u64 {
        self.iter().map(ExportedState::payload_bytes).sum()
    }
}

/// Only published roots and LRU entries contribute. Reading the report never completes a copy.
pub(crate) fn stored_prefix_report<S: CheckpointPayload, P>(
    store: &PrefixSlot<S, P>,
    lookup: PrefixReport,
) -> PrefixReport {
    PrefixReport {
        entries: u32::try_from(store.entries_len().saturating_add(store.roots_len()))
            .unwrap_or(u32::MAX),
        bytes: store
            .snapshots()
            .map(CheckpointPayload::payload_bytes)
            .sum(),
        ..lookup
    }
}

pub(crate) struct PendingPrefix {
    pub(crate) session: DecodeSession,
    pub(crate) fed: usize,
    pub(crate) kind: SaveKind,
    pub(crate) path: (CudaPrefillPath, PrefixIdentity),
    pub(crate) state: PendingPinned,
}
/// This type is the numeric prefill path that built a saved entry. A state restores only under the
/// path that built it, because a batched prefill matches one-token steps only within a tolerance.
/// The key also binds the actual KV format before native restore validation. Chunked prefill must
/// add `Chunked(n)` and pass it here, exactly like the Flash-Next twin.
///
/// Neither this path nor `StateIdentity` covers the WEIGHT LAYOUT. The reason is that an entry
/// matches the device buffers it was exported from only while it lives in memory. That lifetime is
/// one step's, inside one process with one loaded model, and the layout cannot change in it.
/// Persisting an entry, or a store shared by several steps, must add the weight layout to what a
/// restore checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CudaPrefillPath {
    Steps(KvMode),
    /// Non-identity KV basis/sign/sink/carrier transform over [`Self::Steps`].
    StepsTransformed(KvMode, crate::family::kv_format::KvTransformMeta),
    /// Diagnostic identity only. The production chunk path still disables reuse.
    #[cfg(test)]
    ChunkedForTest(KvMode, usize),
}

impl CudaPrefillPath {
    pub(crate) fn for_kv(mode: KvMode, tx: KvTransformMeta) -> Self {
        if tx.is_none() {
            Self::Steps(mode)
        } else {
            Self::StepsTransformed(mode, tx)
        }
    }
}

/// Canonical numeric-path string for specialist Qwen3.6 CUDA loads, shared between the disk
/// identity and runtime numerical-identity reporting.
pub(crate) fn qwen36_numeric_path(layout: &StateLayout, kv_transform: KvTransformMeta) -> String {
    let path = CudaPrefillPath::for_kv(layout.kv.mode, kv_transform);
    let tx_suffix = kv_transform
        .canonical_tag()
        .map(|tag| format!("; tx={tag}"))
        .unwrap_or_default();
    format!(
        "{:?}; {}{tx_suffix}",
        path,
        crate::kernels::cuda::numeric_switches()
    )
}

pub(crate) fn qwen36_load_identity(
    layout_tag: &'static str,
    contract: FamilyContract,
    identity: &PrefixIdentity,
    layout: &StateLayout,
    kv_transform: KvTransformMeta,
) -> LoadIdentity {
    let per_token: usize = layout
        .kv
        .prefix_ranges(0, 1)
        .map_or(0, |ranges| ranges.iter().map(|range| range.bytes).sum());
    let tx_suffix = kv_transform
        .canonical_tag()
        .map(|tag| format!("; tx={tag}"))
        .unwrap_or_default();
    LoadIdentity::from_prefix(
        identity,
        qwen36_numeric_path(layout, kv_transform),
        format!(
            "{layout_tag}; delta {} layers rec {} conv {}; kv {} layers {:?} {per_token} B/token/layer{tx_suffix}",
            layout.delta.layers,
            layout.delta.rec_values,
            layout.delta.conv_values,
            layout.kv.layers,
            layout.kv.mode,
        ),
        contract,
    )
}

pub(crate) type SpecialistPrefixSlot =
    PrefixSlot<CudaSavedPrefix, (CudaPrefillPath, PrefixIdentity)>;

pub(crate) fn default_pin_bytes(checkpoint: usize, available: Option<usize>) -> usize {
    shared_default_pin_bytes(checkpoint, available, MAX_RETAINED)
}

pub(crate) fn planned_entries(checkpoint: usize, limit: usize, available: Option<usize>) -> usize {
    shared_planned_entries(checkpoint, limit, available, MAX_RETAINED)
}

pub(crate) struct PinnedPoolAdmission<'a> {
    pub(crate) label: &'a str,
    pub(crate) budget_label: &'static str,
    pub(crate) pin_bytes_env: &'a str,
    pub(crate) kill_switches_hint: &'a str,
}

pub(crate) fn configure_tiered_store(
    label: &str,
    budget_label: &'static str,
    extra_env: &str,
    prefix: &mut SpecialistPrefixSlot,
    layout: &StateLayout,
    capacity: usize,
) -> Result<(), EngError> {
    let Some(raw) = std::env::var_os(extra_env) else {
        return Ok(());
    };
    if prefix.limits().entries == 0 {
        eprintln!("{label}: {extra_env} is set but ignored: tiered prefix reuse is off");
        return Ok(());
    }
    let budget = byte_limit(extra_env, Some(&raw))?.unwrap_or_default();
    let payload = entry_bytes(layout, capacity)?;
    let available = admission_budget(budget_label, "one entry stays");
    if let Some(cause) = second_tiered_entry_refusal(payload, capacity, budget, available) {
        eprintln!("{label}: tiered prefix second entry refused: {cause}");
    } else {
        *prefix = PrefixSlot::with_limits(StoreLimits {
            roots: 0,
            entries: 2,
        })
        .with_recent_longer_protection()
        .with_blocks_per_lineage();
    }
    eprintln!(
        "{label}: tiered prefix store, {} entries, extra budget {budget} B",
        prefix.limits().entries
    );
    Ok(())
}

pub(crate) fn admit_pinned_pool(
    spec: &PinnedPoolAdmission<'_>,
    context: &CudaContext,
    layout: StateLayout,
    cap: Option<usize>,
    prefix: &mut SpecialistPrefixSlot,
) -> Result<Option<PrefixPinPool>, EngError> {
    *prefix = PrefixSlot::with_limits(StoreLimits {
        roots: 0,
        entries: 0,
    });
    prefix.set_shadow_enabled(shadow_block_lcp_enabled());
    let checkpoint = PrefixPinPool::checkpoint_bytes(&layout)?;
    let available = admission_budget(spec.budget_label, "pins stay off");
    let limit = match cap {
        Some(bytes) => bytes,
        None => byte_limit(
            spec.pin_bytes_env,
            std::env::var_os(spec.pin_bytes_env).as_deref(),
        )?
        .unwrap_or_else(|| default_pin_bytes(checkpoint, available)),
    };
    let entries = planned_entries(checkpoint, limit, available);
    if entries == 0 {
        eprintln!(
            "{}: pinned prefix refused, checkpoint {checkpoint} B, cap {limit} B, host headroom {HOST_HEADROOM} B, budget {available:?}; retained entries 0, bytes 0",
            spec.label
        );
        return Ok(None);
    }
    let pool = match PrefixPinPool::new(context, layout, entries) {
        Ok(pool) => pool,
        Err(EngError::MemoryPlan(_)) => {
            eprintln!(
                "{}: pinned prefix allocation refused; retained entries 0, bytes 0",
                spec.label
            );
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let retained = pool.retained_entries();
    *prefix = PrefixSlot::with_limits(StoreLimits {
        roots: 0,
        entries: retained,
    })
    .with_recent_longer_protection()
    .with_blocks_per_lineage();
    prefix.set_shadow_enabled(shadow_block_lcp_enabled());
    eprintln!(
        "{}: persistent pinned prefix, retained {retained}, staging 1, checkpoint {} B, total {} B; kill switches: {}",
        spec.label,
        pool.bytes() / (retained + 1),
        pool.bytes(),
        spec.kill_switches_hint
    );
    Ok(Some(pool))
}

pub(crate) fn admit_device_tip(
    label: &str,
    disable_hint: &str,
    context: &CudaContext,
    stream: &DeviceStream,
    state: &ResidentState,
) -> Result<Option<DeviceTip>, EngError> {
    let tip = match DeviceTip::new(context, stream, state) {
        Ok(tip) => tip,
        Err(EngError::MemoryPlan(_)) => {
            eprintln!("{label}: device tip allocation refused; pinned host fallback");
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let bytes = tip.bytes();
    eprintln!("{label}: state-only device tip, {bytes} B; disable: {disable_hint}");
    Ok(Some(tip))
}

pub(crate) struct StagePinnedArgs<'a> {
    pub(crate) context: &'a CudaContext,
    pub(crate) stream: &'a DeviceStream,
    pub(crate) state: &'a mut ResidentState,
    pub(crate) prefix: &'a mut SpecialistPrefixSlot,
    pub(crate) pool: &'a mut PrefixPinPool,
    pub(crate) device_tip: Option<&'a mut DeviceTip>,
}

pub(crate) fn stage_pinned_save(
    args: StagePinnedArgs<'_>,
    frozen: DecodeSession,
    fed: usize,
    key: &[u32],
    kind: SaveKind,
    path: (CudaPrefillPath, PrefixIdentity),
) -> Result<Option<PendingPrefix>, EngError> {
    let StagePinnedArgs {
        context,
        stream,
        state,
        prefix,
        pool,
        device_tip,
    } = args;
    let recycled = if kind == SaveKind::Tip {
        prefix.take_tip_if(key, &path, |saved| match saved {
            CudaSavedPrefix::Pinned { state: saved, .. } => pool.can_recycle(stream, state, saved),
            _ => false,
        })
    } else {
        None
    };
    let recycled = match recycled {
        Some(CudaSavedPrefix::Pinned { state: saved, .. }) => Some(saved),
        _ => None,
    };
    let mut staged = match pool.begin(context, stream, state, recycled) {
        Ok(staged) => staged,
        Err(EngError::MemoryPlan(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    if let Some(device) = device_tip {
        let tip_key = device.capture(context, stream, state)?;
        staged.attach_device_tip(tip_key)?;
    }
    Ok(Some(PendingPrefix {
        session: frozen,
        fed,
        kind,
        path,
        state: staged,
    }))
}

pub(crate) fn complete_pinned_save(
    label: &str,
    context: &CudaContext,
    stream: &DeviceStream,
    state: &ResidentState,
    prefix: &mut SpecialistPrefixSlot,
    pool: &mut PrefixPinPool,
    pending: PendingPrefix,
) -> Result<bool, EngError> {
    if state.health() != Health::Valid {
        return Ok(false);
    }
    let began = Instant::now();
    let snapshot = pool.finish(context, stream, state, pending.state)?;
    let positions = snapshot.tokens();
    let charge = entry_bytes(state.layout(), positions)?;
    let copied_kv_bytes = snapshot.copied_kv_bytes();
    let mut ready = Some(CudaSavedPrefix::Pinned {
        state: snapshot,
        payload_bytes: charge,
    });
    let saved = pending.session.save_prefix(
        prefix,
        pending.session.history(),
        pending.path,
        pending.fed,
        pending.kind,
        || {
            ready
                .take()
                .ok_or_else(|| EngError::BadRequest("prefix already published".into()))
        },
    )?;
    if saved {
        eprintln!(
            "{label}: prefix saved {positions} positions, {charge} B, {:.1} ms, KV copied {copied_kv_bytes} B",
            began.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(saved)
}

pub(crate) fn restore_pinned_snapshot(
    label: &str,
    context: &CudaContext,
    stream: &DeviceStream,
    state: &mut ResidentState,
    pool: &mut PrefixPinPool,
    device_tip: Option<&DeviceTip>,
    saved: &PinnedSnapshot,
) -> Result<PrefixSource, EngError> {
    let on_device = pool.restore(context, stream, state, saved, device_tip)?;
    if device_tip.is_some() {
        eprintln!(
            "{label}: prefix restore source {}",
            if on_device { "device" } else { "host" }
        );
    }
    Ok(if on_device {
        PrefixSource::Device
    } else {
        PrefixSource::Pinned
    })
}
