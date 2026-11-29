//! Committed checkpoint payloads and numerical path identity for Qwen CUDA prefix reuse.

use super::dims::KvMode;
use super::state::{
    export::ExportedState,
    pinned::{PendingPinned, PinnedSnapshot},
};
use crate::family::session::{DecodeSession, PrefixIdentity, PrefixSlot, SaveKind};
pub(super) use crate::family::session_park::{HOST_HEADROOM, admit_pageable, entry_bytes};
#[cfg(test)]
pub(super) use crate::family::session_park::{admit_or_log, pageable_required};
use crate::sched::job::PrefixReport;

pub(crate) enum CudaSavedPrefix {
    Pageable(ExportedState),
    Pinned {
        state: PinnedSnapshot,
        payload_bytes: usize,
    },
}

pub(super) trait CheckpointPayload {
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
pub(super) fn stored_prefix_report<S: CheckpointPayload, P>(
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

pub(super) struct PendingPrefix {
    pub(super) session: DecodeSession,
    pub(super) fed: usize,
    pub(super) kind: SaveKind,
    pub(super) path: (CudaPrefillPath, PrefixIdentity),
    pub(super) state: PendingPinned,
}
/// The numeric prefill path that built a saved entry: a state restores only under the path that
/// built it, because a batched prefill matches one-token steps only within a tolerance. The key
/// also binds the actual KV format before native restore validation; chunked prefill must add
/// `Chunked(n)` and pass it here, exactly like the Flash-Next twin.
///
/// Neither this path nor `StateIdentity` covers the WEIGHT LAYOUT: an entry matches the device
/// buffers it was exported from only while it lives in memory, inside one step's lifetime (one
/// process, one loaded model, where the layout cannot change). Persisting an entry, or a store
/// shared by several steps, must add the weight layout to what a restore checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CudaPrefillPath {
    Steps(KvMode),
    /// Diagnostic identity only. The production chunk path still disables reuse.
    #[cfg(test)]
    ChunkedForTest(KvMode, usize),
}
