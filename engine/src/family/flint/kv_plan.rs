//! Host allocation and physical storage policy for the CUDA state.
//! Physical capacity is separate from the causal window and compact checkpoint rows.

use super::{config::FULL_LAYERS, reference::ChunkWindow};
use crate::EngError;
use crate::family::kv_format::{KvFormat, KvRowShape};

pub(crate) const LAYERS: usize = 49;
pub(super) const WINDOW: usize = 513;
const MODEL_CONTEXT_LIMIT: usize = 262_144;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvStorage {
    F16,
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "the int8 K/V layout is built by the staged CUDA views and tests only"
        )
    )]
    Q8G32,
}

/// The geometry every Flint K/V plane allocates: 4 KV heads of 128 each.
#[allow(
    dead_code,
    reason = "Portable serving does not use the CUDA KV adapter"
)]
const FLINT_KV_ROW: KvRowShape = KvRowShape {
    heads_kv: 4,
    head_dim: 128,
};

#[allow(
    dead_code,
    reason = "Portable serving does not use the CUDA KV adapter"
)]
impl KvStorage {
    /// The shared-format identity of this storage: the byte arithmetic lives in
    /// `family::kv_format`. This mapping carries only the family vocabulary.
    pub(crate) fn format(self) -> KvFormat {
        match self {
            Self::F16 => KvFormat::F16,
            // One f16 scale per 32-element group: 4 heads * (128/32) groups * 2 bytes.
            Self::Q8G32 => KvFormat::INT8_G32,
        }
    }

    /// Payload and scale bytes per row of one K or V plane, computed by the shared format. This is
    /// the production path. Flint's fixed geometry (128 divides into 32-wide groups, 4*128
    /// elements) cannot trip the shared refusals. Thus the error arm is unreachable and folds onto
    /// the family's byte-error text. The literal test in `kv_plan_tests` keeps the equality to the
    /// old numbers honest.
    pub(crate) fn checked_plane_row_bytes(self) -> Result<(usize, usize), EngError> {
        let format = self.format();
        match (
            format.payload_bytes(FLINT_KV_ROW),
            format.scale_bytes(FLINT_KV_ROW),
        ) {
            (Ok(data), Ok(scales)) => Ok((
                usize::try_from(data).map_err(|_| byte_error())?,
                usize::try_from(scales).map_err(|_| byte_error())?,
            )),
            _ => Err(byte_error()),
        }
    }

    /// Total encoded bytes per row of one K or V plane (test helper).
    #[cfg(test)]
    pub(crate) fn row_bytes(self) -> usize {
        let (data, scales) = self
            .checked_plane_row_bytes()
            .expect("the shared Flint row arithmetic cannot refuse its own geometry");
        2 * (data + scales)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPlan {
    context_rows: usize,
    /// Per-plane storage. K and V may differ (profile parameter: "q8k" quantizes K and keeps V at
    /// F16). `with_storage` sets both together and stays the default uniform path.
    k_storage: KvStorage,
    v_storage: KvStorage,
    cache_rows: [usize; LAYERS],
    snapshots: Option<SnapshotPlan>,
    /// Most rows one append may carry.
    chunk_rows: usize,
    /// Ring attention window the capacities were computed with. Production [`Self::new`] always
    /// passes WINDOW. Tests may substitute a smaller window.
    window: usize,
}

impl KvPlan {
    /// The caller admits backend context/chunk limits first. False retains full capacities
    /// and disables these checkpoints. No environment variable or native state is changed.
    pub fn new(context: usize, chunk_rows: usize, ring_enabled: bool) -> Result<Self, EngError> {
        Self::new_with_window(context, chunk_rows, ring_enabled, WINDOW)
    }

    /// Test-only variant of [`Self::new`] substituting the ring window so a short walk still
    /// crosses the wrap boundary. Absent from production builds.
    #[cfg(test)]
    pub(crate) fn new_test_window(
        context: usize,
        chunk_rows: usize,
        ring_enabled: bool,
        window: usize,
    ) -> Result<Self, EngError> {
        Self::new_with_window(context, chunk_rows, ring_enabled, window)
    }

    fn new_with_window(
        context: usize,
        chunk_rows: usize,
        ring_enabled: bool,
        window: usize,
    ) -> Result<Self, EngError> {
        if context == 0 || chunk_rows == 0 {
            return Err(EngError::BadRequest(
                "Flint KV context and chunk rows must be positive".into(),
            ));
        }
        if context > MODEL_CONTEXT_LIMIT {
            return Err(EngError::ContextLimit(format!(
                "Flint KV context exceeds {MODEL_CONTEXT_LIMIT} positions"
            )));
        }
        let required = ChunkWindow::new(window, window - 1, chunk_rows)?.required_slots();
        let mut cache_rows = [context; LAYERS];
        if ring_enabled {
            for (layer, capacity) in cache_rows.iter_mut().enumerate() {
                if !FULL_LAYERS.contains(&(layer as u64)) {
                    *capacity = context.min(required);
                }
            }
        }
        Ok(Self {
            context_rows: context,
            k_storage: KvStorage::F16,
            v_storage: KvStorage::F16,
            cache_rows,
            snapshots: ring_enabled.then_some(SnapshotPlan {
                rows: context.min(window),
            }),
            chunk_rows,
            window,
        })
    }

    #[cfg(test)]
    pub(crate) fn window(&self) -> usize {
        self.window
    }

    #[allow(
        dead_code,
        reason = "Only the uniform-profile tests use the both-planes sugar"
    )]
    pub(crate) fn with_storage(mut self, storage: KvStorage) -> Self {
        self.k_storage = storage;
        self.v_storage = storage;
        self
    }

    /// Per-plane profile parameter. Only an explicit mixed profile (settings "q8k") reaches a
    /// non-uniform plan.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "the int8 K/V layout is built by the staged CUDA views and tests only"
        )
    )]
    pub(crate) fn with_kv_storage(mut self, k: KvStorage, v: KvStorage) -> Self {
        self.k_storage = k;
        self.v_storage = v;
        self
    }

    #[allow(
        dead_code,
        reason = "Portable serving does not use the CUDA KV adapter"
    )]
    pub(crate) fn storage(&self) -> KvStorage {
        self.k_storage
    }

    #[cfg(test)]
    pub(crate) fn k_storage(&self) -> KvStorage {
        self.k_storage
    }

    #[cfg(test)]
    pub(crate) fn v_storage(&self) -> KvStorage {
        self.v_storage
    }

    /// Encoded (K, V) row bytes for one cache position, each plane on its own storage, computed by
    /// the shared format per plane. Returns the shared refusal for a rejected geometry of either
    /// plane. Flint's fixed geometry never trips that refusal. Tests unwrap, production propagates.
    #[cfg(test)]
    pub(crate) fn per_plane_row_bytes(&self) -> Result<(usize, usize), EngError> {
        let k = self.k_storage.checked_plane_row_bytes()?;
        let v = self.v_storage.checked_plane_row_bytes()?;
        Ok((k.0 + k.1, v.0 + v.1))
    }

    #[cfg(test)]
    pub(crate) fn context_rows(&self) -> usize {
        self.context_rows
    }

    pub fn cache_rows(&self, layer: usize) -> Result<usize, EngError> {
        self.cache_rows
            .get(layer)
            .copied()
            .ok_or_else(|| EngError::BadRequest("Flint layer is outside 0..49".into()))
    }

    /// Encoded K/V bytes per layer-position include codec scales. Non-row padding,
    /// allocator overhead, and other owners must be charged separately by the caller.
    pub fn bytes(&self, row_bytes: usize) -> Result<usize, EngError> {
        if row_bytes == 0 {
            return Err(byte_error());
        }
        self.cache_rows.iter().try_fold(0usize, |total, rows| {
            rows.checked_mul(row_bytes)
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(byte_error)
        })
    }

    pub fn snapshots(&self) -> Option<SnapshotPlan> {
        self.snapshots
    }
}

/// Maximum compact payload shape. Copy ownership/publication belongs to the later state slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotPlan {
    rows: usize,
}

impl SnapshotPlan {
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Two reusable slots, including an in-progress replacement, never a third staging slot.
    pub fn keep(&self) -> usize {
        2
    }

    /// Charge both maximum payloads, with last logits in their actual encoded format.
    pub fn bytes(&self, row_bytes: usize, logits_bytes: usize) -> Result<usize, EngError> {
        if row_bytes == 0 {
            return Err(byte_error());
        }
        self.rows
            .checked_mul(LAYERS - FULL_LAYERS.len())
            .and_then(|rows| rows.checked_mul(row_bytes))
            .and_then(|bytes| bytes.checked_add(logits_bytes))
            .and_then(|bytes| bytes.checked_mul(self.keep()))
            .ok_or_else(byte_error)
    }
}

fn byte_error() -> EngError {
    EngError::MemoryPlan("Flint KV row byte charge is zero or the total overflows".into())
}

#[cfg(test)]
mod kv_plan_tests {
    use super::{KvPlan, KvStorage};
    use crate::EngError;
    use crate::family::flint::{config::FULL_LAYERS, reference::ChunkWindow};

    #[test]
    fn the_shared_format_computes_flints_literal_row_numbers() {
        // The literals are Flint's fixed row figures; the equality stands on
        // the shared format directly, with no golden switch in between.
        assert_eq!(KvStorage::F16.checked_plane_row_bytes().unwrap(), (1024, 0));
        assert_eq!(
            KvStorage::Q8G32.checked_plane_row_bytes().unwrap(),
            (512, 32)
        );
        assert_eq!(KvStorage::F16.row_bytes(), 2048);
        assert_eq!(KvStorage::Q8G32.row_bytes(), 1088);
        // The mixed q8k plan: K on q8g32 (512+32), V on f16 (1024+0).
        let mixed = KvPlan::new(4096, 8, true)
            .unwrap()
            .with_kv_storage(KvStorage::Q8G32, KvStorage::F16);
        assert_eq!(mixed.per_plane_row_bytes().unwrap(), (544, 1024));
    }

    #[test]
    fn ring_plan_separates_layer_capacity_and_compact_snapshot_shape() {
        let plan = KvPlan::new(262_144, 512, true).unwrap();
        let mut full = 0;
        let mut sliding = 0;
        for layer in 0..49 {
            if FULL_LAYERS.contains(&(layer as u64)) {
                full += 1;
                assert_eq!(plan.cache_rows(layer).unwrap(), 262_144);
            } else {
                sliding += 1;
                assert_eq!(plan.cache_rows(layer).unwrap(), 1024);
            }
        }
        assert_eq!((full, sliding), (14, 35));
        assert_eq!(plan.bytes(2048).unwrap(), 7_589_593_088);
        let snapshot = plan.snapshots().unwrap();
        assert_eq!(snapshot.rows(), 513);
        assert_eq!(snapshot.keep(), 2);
        assert_eq!(snapshot.bytes(2048, 150_144 * 4).unwrap(), 74_744_832);
    }

    #[test]
    fn flag_off_keeps_full_capacities_and_no_ring_snapshots() {
        let plan = KvPlan::new(8192, 512, false).unwrap();
        for layer in 0..49 {
            assert_eq!(plan.cache_rows(layer).unwrap(), 8192);
        }
        assert!(plan.snapshots().is_none());
        assert_eq!(plan.bytes(2048).unwrap(), 49 * 8192 * 2048);
    }

    #[test]
    fn short_contexts_and_chunk_limits_clip_only_physical_capacity() {
        for context in [1, 512, 513, 514, 262_144] {
            for chunk in [1, 4, 512] {
                let plan = KvPlan::new(context, chunk, true).unwrap();
                for layer in 0..49 {
                    let expected = if FULL_LAYERS.contains(&(layer as u64)) {
                        context
                    } else {
                        context.min(512 + chunk)
                    };
                    assert_eq!(plan.cache_rows(layer).unwrap(), expected);
                }
                let snapshot = plan.snapshots().unwrap();
                assert_eq!(snapshot.rows(), context.min(513));
                assert_eq!(snapshot.keep(), 2);
            }
        }
    }

    #[test]
    fn planned_capacity_survives_the_whole_chunk_append_union() {
        for chunk in [1, 4, 512] {
            let plan = KvPlan::new(262_144, chunk, true).unwrap();
            let capacity = plan.cache_rows(2).unwrap();
            for start in [0, 512, 513, 1023, 1024, 262_144 - chunk] {
                let window = ChunkWindow::new(513, start, chunk).unwrap();
                let mut seen = vec![false; capacity];
                for position in window.live_range() {
                    let slot = window.slot(position, capacity).unwrap();
                    assert!(!seen[slot], "live rows alias at {position}");
                    seen[slot] = true;
                }
                if chunk > 1 && start >= 512 {
                    assert!(window.slot(start, 513).is_err());
                }
            }
        }
    }

    #[test]
    fn zero_and_overflowing_byte_charges_are_refused() {
        let plan = KvPlan::new(262_144, 512, true).unwrap();
        for row_bytes in [0, usize::MAX] {
            assert!(matches!(
                plan.bytes(row_bytes),
                Err(EngError::MemoryPlan(_))
            ));
            assert!(matches!(
                plan.snapshots().unwrap().bytes(row_bytes, 0),
                Err(EngError::MemoryPlan(_))
            ));
        }
        for logits_bytes in [usize::MAX / 2, usize::MAX] {
            assert!(matches!(
                plan.snapshots().unwrap().bytes(1, logits_bytes),
                Err(EngError::MemoryPlan(_))
            ));
        }
    }

    #[test]
    fn zero_or_overflowing_extents_and_invalid_layers_are_refused() {
        for (context, chunk) in [(0, 1), (1, 0), (1, usize::MAX)] {
            assert!(matches!(
                KvPlan::new(context, chunk, true),
                Err(EngError::BadRequest(_))
            ));
        }
        let plan = KvPlan::new(8192, 1, true).unwrap();
        for layer in [49, usize::MAX] {
            assert!(matches!(
                plan.cache_rows(layer),
                Err(EngError::BadRequest(_))
            ));
        }
    }

    #[test]
    fn contexts_outside_the_pinned_model_are_refused_before_allocation() {
        for ring_enabled in [false, true] {
            for context in [262_145, usize::MAX] {
                assert!(matches!(
                    KvPlan::new(context, 1, ring_enabled),
                    Err(EngError::ContextLimit(_))
                ));
            }
        }
    }
}

#[cfg(test)]
mod kv_bytes_golden_tests {
    //! The K/V bytes golden of the flint plan: per-plane row bytes for both storage modes, the
    //! full K+V row bytes, and the uniform/mixed plans' own bookkeeping at real ring sizes.
    //! A change that moves any of these numbers must re-capture deliberately and name the move
    //! in the commit message. `FIFI_GOLDEN_UPDATE=1` rewrites this family's golden file beside
    //! the module.
    use super::{KvPlan, KvStorage};
    use crate::family::flint::config::FULL_LAYERS;
    use std::fmt::Write as _;

    fn storage_label(storage: KvStorage) -> &'static str {
        match storage {
            KvStorage::F16 => "f16",
            KvStorage::Q8G32 => "q8g32",
        }
    }

    fn digest(text: &str) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(text.as_bytes());
        format!("{:x}", hasher.finalize())
    }

    /// Per-plane payload and scale bytes, then the full row, for both storage modes.
    fn plane_text() -> String {
        let mut text = String::new();
        // Local labels, not {storage:?}: the golden must move on bytes, not on a
        // Debug name.
        for (label, storage) in [("f16", KvStorage::F16), ("q8g32", KvStorage::Q8G32)] {
            let (data, scales) = storage.checked_plane_row_bytes().unwrap();
            let _ = writeln!(
                text,
                "{label} plane_data_bytes={data} plane_scale_bytes={scales} row_bytes={}",
                storage.row_bytes()
            );
        }
        text
    }

    /// The ring plan's own bytes bookkeeping at the sizes the executor tests use: uniform F16,
    /// uniform Q8G32, and the K/V mixed plan.
    fn plan_text() -> String {
        let mut text = String::new();
        let full_layers = FULL_LAYERS.len();
        let _ = writeln!(text, "full_layers={full_layers}");
        let plans = [
            ("uniform", KvPlan::new(262_144, 512, true).unwrap()),
            (
                "uniform_q8",
                KvPlan::new(262_144, 512, true)
                    .unwrap()
                    .with_storage(KvStorage::Q8G32),
            ),
            (
                "mixed",
                KvPlan::new(262_144, 512, true)
                    .unwrap()
                    .with_kv_storage(KvStorage::Q8G32, KvStorage::F16),
            ),
        ];
        for (name, plan) in plans {
            let (k_bytes, v_bytes) = plan.per_plane_row_bytes().unwrap();
            let _ = writeln!(
                text,
                "{name} cache_rows[0]={} cache_rows[48]={} k_row={k_bytes} v_row={v_bytes} k={} v={}",
                plan.cache_rows(0).unwrap(),
                plan.cache_rows(48).unwrap(),
                storage_label(plan.k_storage()),
                storage_label(plan.v_storage())
            );
        }
        text
    }

    /// The digests of this family's arms.
    fn sections() -> serde_json::Map<String, serde_json::Value> {
        let mut map = serde_json::Map::new();
        for (name, text) in [("plane", plane_text()), ("plan", plan_text())] {
            map.insert(name.into(), digest(&text).into());
        }
        map
    }

    /// Serializes `FIFI_GOLDEN_UPDATE` captures under a `create_new` guard beside the golden.
    /// This family's golden file is ours alone.
    fn with_golden_lock<R>(path: &std::path::Path, update: impl FnOnce() -> R) -> R {
        let lock = path.with_extension("lock");
        let began = std::time::Instant::now();
        while std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock)
            .is_err()
        {
            if began.elapsed() > std::time::Duration::from_secs(60) {
                panic!(
                    "the kv-bytes update lock {} is held or stale; delete it if no capture runs",
                    lock.display()
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let result = update();
        let _ = std::fs::remove_file(&lock);
        result
    }

    #[test]
    fn the_kv_bytes_hold_their_golden_digests() {
        const GOLDENS_TEXT: &str = include_str!("testdata/kv-bytes-goldens.json");
        let path = std::path::Path::new(file!())
            .parent()
            .unwrap()
            .join("testdata/kv-bytes-goldens.json");
        let sections = sections();
        if std::env::var_os("FIFI_GOLDEN_UPDATE").is_some_and(|value| !value.is_empty()) {
            with_golden_lock(&path, || {
                let mut goldens: serde_json::Value = serde_json::from_str(GOLDENS_TEXT)
                    .unwrap_or_else(|_| serde_json::json!({ "family": "flint" }));
                goldens["family"] = "flint".into();
                let mut arms: std::collections::BTreeMap<&str, serde_json::Value> = goldens
                    .get("arms")
                    .and_then(|v| v.as_object())
                    .map(|arms| arms.iter().map(|(k, v)| (k.as_str(), v.clone())).collect())
                    .unwrap_or_default();
                for (name, sha) in &sections {
                    arms.insert(name, sha.clone());
                }
                goldens["arms"] = serde_json::Value::Object(
                    arms.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
                );
                // Atomic: a capture that dies mid-write never leaves a half-written
                // golden; the rename is the commit point.
                let rendered = serde_json::to_string_pretty(&goldens).unwrap() + "\n";
                let temp = path.with_extension("json.tmp");
                std::fs::write(&temp, rendered).unwrap();
                std::fs::rename(&temp, &path).unwrap();
                println!("GOLDEN UPDATED flint kv bytes");
            });
            return;
        }
        let pinned: serde_json::Value =
            serde_json::from_str(GOLDENS_TEXT).expect("the committed kv bytes goldens");
        let pinned_arms = pinned["arms"]
            .as_object()
            .unwrap_or_else(|| panic!("no flint kv arms; capture with FIFI_GOLDEN_UPDATE=1"));
        // Report every drift in one assert, not just the first failure.
        let mut drifted: Vec<String> = Vec::new();
        for (name, sha) in &sections {
            let pinned_sha = pinned_arms.get(name).and_then(|v| v.as_str()).unwrap_or("");
            if pinned_sha != sha {
                drifted.push(format!("arm {name}: pinned {pinned_sha}, rendered {sha}"));
            }
        }
        for name in pinned_arms.keys() {
            if !sections.contains_key(name) {
                drifted.push(format!("arm {name}: pinned but no longer renders"));
            }
        }
        assert!(
            drifted.is_empty(),
            "kv bytes goldens moved (capture deliberately and name the move in the commit):\n{}",
            drifted.join("\n")
        );
        println!("GOLDEN MATCH flint kv bytes");
    }
}
