//! Explicit F16/Q8G32 allocation adapter for the Flint CUDA caller, with no default selection.

use super::{
    config::FULL_LAYERS,
    kv_plan::{KvPlan, KvStorage},
    reference::ChunkWindow,
};
use crate::EngError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayerKvAllocation {
    storage: KvStorage,
    /// V plane storage. This field equals `storage`, except that a mixed profile ("q8k") sets the
    /// planes apart.
    v_storage: KvStorage,
    cache_rows: usize,
    data_bytes: usize,
    scale_bytes: usize,
    v_data_bytes: usize,
    v_scale_bytes: usize,
    context_rows: usize,
    window_rows: usize,
}

impl LayerKvAllocation {
    pub(crate) fn new(plan: &KvPlan, layer: usize) -> Result<Self, EngError> {
        let cache_rows = plan.cache_rows(layer)?;
        let plane = |storage: KvStorage| {
            let (data_row, scale_row) = storage.checked_plane_row_bytes()?;
            let plane_bytes = cache_rows
                .checked_mul(data_row + scale_row)
                .ok_or_else(|| EngError::MemoryPlan("Flint KV plane size overflows".into()))?;
            Ok::<_, EngError>((plane_bytes - scale_row * cache_rows, scale_row * cache_rows))
        };
        let (data_bytes, scale_bytes) = plane(plan.k_storage())?;
        let (v_data_bytes, v_scale_bytes) = plane(plan.v_storage())?;
        Ok(Self {
            storage: plan.k_storage(),
            v_storage: plan.v_storage(),
            cache_rows,
            data_bytes,
            scale_bytes,
            v_data_bytes,
            v_scale_bytes,
            context_rows: plan.context_rows(),
            window_rows: if FULL_LAYERS.contains(&(layer as u64)) {
                plan.context_rows()
            } else {
                plan.window()
            },
        })
    }

    #[cfg(test)]
    pub(crate) fn cache_rows(&self) -> usize {
        self.cache_rows
    }

    /// One K or V payload including its scales, not the combined K+V charge.
    #[cfg(test)]
    pub(crate) fn plane_bytes(&self) -> usize {
        self.data_bytes + self.scale_bytes
    }

    /// V-plane payload plus scales, equal to [`Self::plane_bytes`] on every uniform profile.
    #[cfg(test)]
    pub(crate) fn v_plane_bytes(&self) -> usize {
        self.v_data_bytes + self.v_scale_bytes
    }

    /// Host bytes of one data plane covering the committed rows `[0, committed)`: the
    /// prefix-snapshot copy bound. Rows below the first wrap sit at slots `[0, committed)` (slot =
    /// position % cache_rows), so these rows are a plane-prefix byte range. A wrapped ring
    /// (committed >= cache_rows) needs the whole plane. Scales are excluded: f16-only snapshots
    /// carry none.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn committed_data_bytes(&self, committed: usize) -> usize {
        self.data_bytes * committed.min(self.cache_rows) / self.cache_rows
    }

    #[cfg(test)]
    pub(crate) fn plane_components(&self) -> (usize, usize) {
        (self.data_bytes, self.scale_bytes)
    }

    pub(crate) fn cursor(&self) -> KvCursor {
        KvCursor {
            allocation: *self,
            committed_prefix: 0,
            poisoned: false,
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn allocate(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
    ) -> Result<LayerKv, EngError> {
        Ok(LayerKv {
            keys: ctx.allocate(self.data_bytes)?,
            values: ctx.allocate(self.v_data_bytes)?,
            scales: match (self.scale_bytes, self.v_scale_bytes) {
                (0, 0) => None,
                // Uniform: both planes quantized, both scale planes live.
                (same, v) if same == v && same > 0 => Some([
                    ctx.allocate(self.scale_bytes)?,
                    ctx.allocate(self.v_scale_bytes)?,
                ]),
                // Mixed "q8k": the f16 V plane carries no scales; the empty
                // placeholder keeps the pair shape and is never read or written.
                (k, 0) if k > 0 => Some([ctx.allocate(self.scale_bytes)?, ctx.empty_buffer()?]),
                (0, v) if v > 0 => Some([ctx.empty_buffer()?, ctx.allocate(self.v_scale_bytes)?]),
                _ => {
                    return Err(EngError::MemoryPlan(
                        "Flint KV scale planes disagree across K and V".into(),
                    ));
                }
            },
            cursor: self.cursor(),
        })
    }
}

pub(crate) struct KvCursor {
    allocation: LayerKvAllocation,
    committed_prefix: usize,
    poisoned: bool,
}

impl KvCursor {
    pub(crate) fn committed_prefix(&self) -> usize {
        self.committed_prefix
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn test_poisoned(&self) -> bool {
        self.poisoned
    }

    /// The native owner must drain all in-flight users before this metadata reset.
    pub(crate) fn reset_after_quiescence(&mut self) {
        self.committed_prefix = 0;
        self.poisoned = false;
    }

    pub(crate) fn begin_append(
        &mut self,
        start: usize,
        rows: usize,
    ) -> Result<KvAppend<'_>, EngError> {
        if self.poisoned {
            return Err(EngError::Backend {
                operation: "flint_kv_append",
                message: "Flint KV cursor requires reset after an uncommitted append".into(),
            });
        }
        if start != self.committed_prefix {
            return Err(EngError::BadRequest(
                "Flint KV append must continue the committed absolute prefix".into(),
            ));
        }
        let window = ChunkWindow::new(self.allocation.window_rows, start, rows)?;
        if window.live_range().end > self.allocation.context_rows {
            return Err(EngError::ContextLimit(
                "Flint KV append exceeds the admitted logical context".into(),
            ));
        }
        window.slot(start, self.allocation.cache_rows)?;
        // Mark first so even a forgotten append view remains fail-closed.
        self.poisoned = true;
        Ok(KvAppend {
            cursor: self,
            window,
        })
    }
}

/// Exclusive append view. The integration owner accepts stream/status before commit.
pub(crate) struct KvAppend<'a> {
    cursor: &'a mut KvCursor,
    window: ChunkWindow,
}

impl KvAppend<'_> {
    pub(crate) fn live_range(&self) -> std::ops::Range<usize> {
        self.window.live_range()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn window(&self) -> usize {
        self.window.window()
    }

    pub(crate) fn storage(&self) -> KvStorage {
        self.cursor.allocation.storage
    }

    pub(crate) fn cache_rows(&self) -> usize {
        self.cursor.allocation.cache_rows
    }

    pub(crate) fn slot(&self, position: usize) -> Result<usize, EngError> {
        self.window
            .slot(position, self.cursor.allocation.cache_rows)
    }

    /// Physical cell start and source-row range. An empty second run means no wrap.
    pub(crate) fn runs(&self) -> Result<[(usize, std::ops::Range<usize>); 2], EngError> {
        let start = self.cursor.committed_prefix;
        let rows = self.window.live_range().end - start;
        let slot = self.slot(start)?;
        let first = rows.min(self.cache_rows() - slot);
        Ok([(slot, 0..first), (0, first..rows)])
    }

    pub(crate) fn commit(self) {
        self.cursor.committed_prefix = self.window.live_range().end;
        self.cursor.poisoned = false;
    }
}

impl KvCursor {
    /// Installs a restored committed boundary (prefix snapshot restore):
    /// planes were refilled whole, so the cursor only needs the count.
    /// Only the native-cuda restore path calls it (portable test builds
    /// compile the cursor but never restore).
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn restore_committed(&mut self, committed: usize) -> Result<(), EngError> {
        if self.poisoned || self.committed_prefix != 0 {
            return Err(EngError::BadRequest(
                "flint cuda prefix restore needs a reset cursor".into(),
            ));
        }
        self.committed_prefix = committed;
        Ok(())
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) struct LayerKv {
    pub(crate) keys: crate::kernels::cuda::DeviceBuffer,
    pub(crate) values: crate::kernels::cuda::DeviceBuffer,
    pub(crate) scales: Option<[crate::kernels::cuda::DeviceBuffer; 2]>,
    pub(crate) cursor: KvCursor,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl LayerKv {
    /// The committed-bounds data-plane byte size (see
    /// [`LayerKvAllocation::committed_data_bytes`]) for this layer's planes.
    pub(crate) fn committed_data_bytes(&self, committed: usize) -> usize {
        self.cursor.allocation.committed_data_bytes(committed)
    }
}

#[cfg(test)]
mod cuda_kv_tests {
    use super::LayerKvAllocation;
    use crate::EngError;
    use crate::family::flint::{
        config::FULL_LAYERS,
        kv_plan::{KvPlan, KvStorage},
    };

    #[test]
    fn append_commit_keeps_absolute_prefix_across_the_m1_ring_wrap() {
        let plan = KvPlan::new(8192, 1, true).unwrap();
        let allocation = LayerKvAllocation::new(&plan, 2).unwrap();
        let mut cursor = allocation.cursor();
        for position in 0usize..514 {
            assert_eq!(cursor.committed_prefix(), position);
            let append = cursor.begin_append(position, 1).unwrap();
            assert_eq!(
                append.live_range(),
                position.saturating_sub(512)..position + 1
            );
            assert_eq!(append.slot(position).unwrap(), position % 513);
            append.commit();
        }
        assert_eq!(cursor.committed_prefix(), 514);
    }

    #[test]
    fn abandoned_append_refuses_another_append() {
        let plan = KvPlan::new(8192, 1, true).unwrap();
        let allocation = LayerKvAllocation::new(&plan, 2).unwrap();
        let mut cursor = allocation.cursor();
        {
            let _append = cursor.begin_append(0, 1).unwrap();
        }
        assert_eq!(cursor.committed_prefix(), 0);
        assert!(cursor.begin_append(0, 1).is_err());
    }

    #[test]
    fn quiescent_reset_restarts_the_prefix_without_replacing_the_allocation() {
        let plan = KvPlan::new(8192, 1, true).unwrap();
        let allocation = LayerKvAllocation::new(&plan, 2).unwrap();
        let mut cursor = allocation.cursor();
        cursor.begin_append(0, 1).unwrap().commit();
        {
            let _append = cursor.begin_append(1, 1).unwrap();
        }
        assert_eq!(cursor.committed_prefix(), 1);
        cursor.reset_after_quiescence();
        assert_eq!(cursor.committed_prefix(), 0);
        cursor.begin_append(0, 1).unwrap().commit();
        assert_eq!(cursor.committed_prefix(), 1);
    }

    #[test]
    fn allocator_charges_the_selected_capacity_per_plane_without_changing_defaults() {
        for (enabled, expected_bytes) in [(false, 26_306_674_688), (true, 7_589_593_088)] {
            let plan = KvPlan::new(262_144, 512, enabled).unwrap();
            let mut bytes = 0;
            for layer in 0..49 {
                let allocation = LayerKvAllocation::new(&plan, layer).unwrap();
                assert_eq!(allocation.cache_rows(), plan.cache_rows(layer).unwrap());
                assert_eq!(
                    allocation.plane_bytes(),
                    allocation.cache_rows() * 4 * 128 * 2
                );
                bytes += 2 * allocation.plane_bytes();
            }
            assert_eq!(bytes, expected_bytes);
            assert_eq!(bytes, plan.bytes(2048).unwrap());
        }
    }

    #[test]
    fn allocator_clips_short_contexts_and_keeps_the_whole_chunk_union() {
        for context in [1, 512, 513, 514, 262_144] {
            for chunk in [1, 4, 512] {
                for enabled in [false, true] {
                    let plan = KvPlan::new(context, chunk, enabled).unwrap();
                    for layer in 0..49 {
                        let allocation = LayerKvAllocation::new(&plan, layer).unwrap();
                        let full = !enabled || FULL_LAYERS.contains(&(layer as u64));
                        let rows = if full {
                            context
                        } else {
                            context.min(512 + chunk)
                        };
                        assert_eq!(allocation.cache_rows(), rows);
                        assert_eq!(allocation.plane_bytes(), rows * 1024);
                    }
                }
            }
        }
    }

    #[test]
    fn internal_storage_charge_includes_both_native_scale_planes() {
        let default = KvPlan::new(4096, 8, true).unwrap();
        assert_eq!(default.storage(), KvStorage::F16);
        for (storage, row_bytes, plane_row) in [
            (KvStorage::F16, 2048, (1024, 0)),
            (KvStorage::Q8G32, 1088, (512, 32)),
        ] {
            let plan = default.with_storage(storage);
            assert_eq!(storage.checked_plane_row_bytes().unwrap(), plane_row);
            assert_eq!(storage.row_bytes(), row_bytes);
            assert_eq!(plan.snapshots(), default.snapshots());
            let bytes: usize = (0..49)
                .map(|layer| {
                    let allocation = LayerKvAllocation::new(&plan, layer).unwrap();
                    let cells = allocation.cache_rows();
                    assert_eq!(
                        allocation.plane_components(),
                        (cells * plane_row.0, cells * plane_row.1)
                    );
                    allocation.plane_bytes() * 2
                })
                .sum();
            assert_eq!(bytes, plan.bytes(row_bytes).unwrap());
        }
    }

    #[test]
    fn mixed_q8k_plan_sizes_k_and_v_planes_independently() {
        let plan = KvPlan::new(4096, 8, true)
            .unwrap()
            .with_kv_storage(KvStorage::Q8G32, KvStorage::F16);
        assert_eq!(plan.per_plane_row_bytes().unwrap(), (544, 1024));
        let bytes: usize = (0..49)
            .map(|layer| {
                let allocation = LayerKvAllocation::new(&plan, layer).unwrap();
                let cells = allocation.cache_rows();
                // K carries payload+scale; V is the plain f16 payload.
                assert_eq!(allocation.plane_components(), (cells * 512, cells * 32));
                assert_eq!(allocation.v_plane_bytes(), cells * 1024);
                allocation.plane_bytes() + allocation.v_plane_bytes()
            })
            .sum();
        let (k, v) = plan.per_plane_row_bytes().unwrap();
        assert_eq!(bytes, plan.bytes(k + v).unwrap());
        // Same physical capacities as the uniform profiles of the same context.
        let uniform = KvPlan::new(4096, 8, true)
            .unwrap()
            .with_storage(KvStorage::Q8G32);
        for layer in [0, 2, 48] {
            assert_eq!(
                LayerKvAllocation::new(&plan, layer).unwrap().cache_rows(),
                LayerKvAllocation::new(&uniform, layer)
                    .unwrap()
                    .cache_rows()
            );
        }
    }

    #[test]
    fn append_runs_use_physical_capacity_not_encoded_plane_bytes() {
        for (storage, layer) in [
            (KvStorage::F16, 0),
            (KvStorage::F16, 2),
            (KvStorage::Q8G32, 0),
            (KvStorage::Q8G32, 2),
        ] {
            for chunk in 1..=8 {
                let plan = KvPlan::new(2048, chunk, true)
                    .unwrap()
                    .with_storage(storage);
                for position in [0, 511, 512, 513, 519, 520, 521, 1039, 1040, 1041] {
                    assert_append_runs(&plan, layer, position, chunk);
                }
            }
        }
    }

    #[test]
    fn append_runs_clip_short_linear_contexts_and_final_partial_chunks() {
        for (storage, layer) in [
            (KvStorage::F16, 0),
            (KvStorage::F16, 2),
            (KvStorage::Q8G32, 0),
            (KvStorage::Q8G32, 2),
        ] {
            for (context, position, enabled) in [
                (1, 0, true),
                (4, 0, false),
                (512, 508, true),
                (513, 512, true),
                (514, 512, false),
                (520, 516, true),
                (521, 519, false),
                (1043, 1039, true),
                (1043, 1039, false),
            ] {
                let plan = KvPlan::new(context, 8, enabled)
                    .unwrap()
                    .with_storage(storage);
                assert_append_runs(&plan, layer, position, context - position);
            }
        }
    }

    fn assert_append_runs(plan: &KvPlan, layer: usize, position: usize, rows: usize) {
        let allocation = LayerKvAllocation::new(plan, layer).unwrap();
        let capacity = allocation.cache_rows();
        let mut cursor = allocation.cursor();
        while cursor.committed_prefix() < position {
            let start = cursor.committed_prefix();
            cursor
                .begin_append(start, rows.min(position - start))
                .unwrap()
                .commit();
        }
        let append = cursor.begin_append(position, rows).unwrap();
        assert_eq!(append.cache_rows(), capacity);
        assert_eq!(append.storage(), plan.storage());
        let first = rows.min(capacity - position % capacity);
        let runs = append.runs().unwrap();
        assert_eq!(runs, [(position % capacity, 0..first), (0, first..rows)]);
        for (cell, source) in runs {
            assert!(cell + source.len() <= capacity);
            for (offset, row) in source.enumerate() {
                assert_eq!(cell + offset, append.slot(position + row).unwrap());
            }
        }
        append.commit();
        assert_eq!(cursor.committed_prefix(), position + rows);
    }

    #[test]
    fn allocator_rejects_an_out_of_range_layer_before_native_allocation() {
        let plan = KvPlan::new(8192, 512, true).unwrap();
        for layer in [49, usize::MAX] {
            assert!(matches!(
                LayerKvAllocation::new(&plan, layer),
                Err(EngError::BadRequest(_))
            ));
        }
    }

    #[test]
    fn small_test_window_plans_wrap_cursors_at_the_substituted_window() {
        let linear = KvPlan::new(131, 1, false).unwrap();
        let ring = KvPlan::new_test_window(131, 1, true, 65).unwrap();
        for (label, plan, rows) in [("linear", &linear, 131), ("ring", &ring, 65)] {
            let allocation = LayerKvAllocation::new(plan, 2).unwrap();
            assert_eq!(allocation.cache_rows(), rows, "{label} capacity");
            let mut cursor = allocation.cursor();
            for position in 0usize..131 {
                let append = cursor
                    .begin_append(position, 1)
                    .unwrap_or_else(|e| panic!("{label} append at {position}: {e:?}"));
                assert_eq!(append.slot(position).unwrap(), position % rows);
                append.commit();
            }
            assert!(matches!(
                cursor.begin_append(131, 1),
                Err(EngError::ContextLimit(_))
            ));
        }
    }
}
