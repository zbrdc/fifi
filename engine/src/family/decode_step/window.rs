//! Shared device scratch and chunking for a batched multi-sequence decode window.
//!
//! A pooled resident step implementing
//! [`crate::family::pooled_sessions::PartHost::step_parts_drawn`] lazily allocates one
//! [`WindowScratch`] at the first multi-sequence window. Single-sequence serving has zero device
//! overhead. The step grows the scratch buffer to the runtime row limit. It reuses the logits,
//! draw, pointer-table and status buffers across every window without per-step allocations.

use crate::EngError;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::decode_step::draw::DrawBuffers;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceRange, DeviceStream,
    resident::{
        multi_row::{
            KvRow, KvRows, LayerTableCache, ROW_RECORD_BYTES, STATE_TABLE_ENTRY_BYTES, StateRows,
        },
        shortlist,
    },
};

pub(crate) use crate::family::window::window_chunk_ranges;

/// Environment switch for the Qwen3.6 specialist batched multi-sequence decode window.
/// Enabled by default. Set `Q36_BATCHED_WINDOW` to `0`, `false`, `off`, or `no` to fall back
/// to time-sliced decode.
pub(crate) const BATCHED_WINDOW_VAR: &str = "Q36_BATCHED_WINDOW";

/// Shared boolean parser for opt-out step switches (`Q36_BATCHED_WINDOW`,
/// `FIFI_STEP_BATCHED_WINDOW`, `FIFI_STEP_POOLED_SESSIONS`, and `FIFI_STEP_PINNED_STAGE`). Returns
/// `true` for every value except `0`, `false`, `off`, and `no`.
pub(crate) fn batched_window_enabled(value: Option<&str>) -> bool {
    value.is_none_or(|raw| crate::env_switch::parse_bool_word(raw, true) != Some(false))
}

/// Opt-in tri-state switch for CUDA Graph capture/replay of batched decode window trunks (default
/// off until qualified and measured). `=1`/`true`/`on`/`yes` opts in, and `=0` rolls back.
pub(crate) const STEP_WINDOW_GRAPH_VAR: &str = "FIFI_STEP_WINDOW_GRAPH";

/// Opt-in tri-state switch permitting unnormed dense rotary attention layers in batched
/// multi-sequence decode windows (default off pending checkpoint parity qualification).
pub(crate) const STEP_BATCHED_WINDOW_UNNORMED_VAR: &str = "FIFI_STEP_BATCHED_WINDOW_UNNORMED";

/// Default VRAM node budget for multi-sequence decode window CUDA graphs (10 KiB/node).
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) const WINDOW_GRAPH_BUDGET_BYTES: usize = 256 << 20;

/// Key identifying a captured batched decode window trunk graph over fixed-address indirection
/// tables (`state_tables`, `kv_tables`, `window_rows_buf`). This key is reusable across session
/// swaps, CoW block allocations, and decode positions (`cascade_shared_prefix` normalized to `0`
/// below crossover).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct WindowGraphKey {
    rows: usize,
    window_cap: usize,
    cow_buf_bytes: usize,
    cascade_shared_prefix: usize,
    q8_kv: bool,
    steer_scale_bits: u32,
}

impl WindowGraphKey {
    pub(crate) const fn new(
        rows: usize,
        window_cap: usize,
        cow_buf_bytes: usize,
        cascade_shared_prefix: usize,
        q8_kv: bool,
        steer_scale_bits: u32,
    ) -> Self {
        Self {
            rows,
            window_cap,
            cow_buf_bytes,
            cascade_shared_prefix,
            q8_kv,
            steer_scale_bits,
        }
    }
}

/// Parses [`STEP_WINDOW_GRAPH_VAR`] via the shared tri-state parser (default off, invalid refused).
pub(crate) fn step_window_graph_from_raw(raw: Option<&str>) -> Result<bool, EngError> {
    Ok(
        crate::env_switch::parse_auto_or_bool(STEP_WINDOW_GRAPH_VAR, raw)
            .map_err(EngError::BadRequest)?
            .unwrap_or(false),
    )
}

/// Reads and validates [`STEP_WINDOW_GRAPH_VAR`] from the process environment.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn step_window_graph_from_env() -> Result<bool, EngError> {
    let raw = crate::env_switch::read_env_opt(
        STEP_WINDOW_GRAPH_VAR,
        std::env::var(STEP_WINDOW_GRAPH_VAR),
    )
    .map_err(EngError::BadRequest)?;
    step_window_graph_from_raw(raw.as_deref())
}

/// Parses [`STEP_BATCHED_WINDOW_UNNORMED_VAR`] through the shared tri-state parser (default off).
pub(crate) fn step_batched_window_unnormed_from_raw(raw: Option<&str>) -> Result<bool, EngError> {
    Ok(
        crate::env_switch::parse_auto_or_bool(STEP_BATCHED_WINDOW_UNNORMED_VAR, raw)
            .map_err(EngError::BadRequest)?
            .unwrap_or(false),
    )
}

/// Reads and validates [`STEP_BATCHED_WINDOW_UNNORMED_VAR`] from the process environment.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn unnormed_from_env() -> Result<bool, EngError> {
    let raw = crate::env_switch::read_env_opt(
        STEP_BATCHED_WINDOW_UNNORMED_VAR,
        std::env::var(STEP_BATCHED_WINDOW_UNNORMED_VAR),
    )
    .map_err(EngError::BadRequest)?;
    step_batched_window_unnormed_from_raw(raw.as_deref())
}

/// Executes a batched decode window trunk walk through `replays`. It reclaims orphaned graphs on
/// monotonic growth of `cow_buf_bytes`. It invokes `record_fences` on `Capture | Replay`
/// and `record_replay_telemetry` on `Replay`.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_window_graph<T: Copy>(
    replays: &crate::family::step::replay::ReplaySlot<WindowGraphKey, T>,
    high_water_cow_bytes: &std::cell::Cell<usize>,
    ctx: &CudaContext,
    stream: &crate::kernels::cuda::DeviceStream,
    key: WindowGraphKey,
    walk: impl FnMut() -> Result<T, EngError>,
    record_fences: impl FnOnce() -> Result<(), EngError>,
    record_replay_telemetry: impl FnOnce(),
) -> Result<T, EngError> {
    use crate::family::speculate::planner::VerifyStepKind;
    if key.cow_buf_bytes > high_water_cow_bytes.get() {
        replays.clear()?;
        high_water_cow_bytes.set(key.cow_buf_bytes);
    }
    let (outcome, kind) = replays.run_with_kind(key, ctx, stream, walk)?;
    if matches!(kind, VerifyStepKind::Capture | VerifyStepKind::Replay) {
        record_fences()?;
    }
    if matches!(kind, VerifyStepKind::Replay) {
        record_replay_telemetry();
    }
    Ok(outcome)
}

/// Capacity rung for [`WindowScratch`]: the smallest power of two that covers the runtime request.
/// It has a four-row minimum, so modest concurrency pays only for what it uses.
pub(crate) fn window_capacity(rows: usize) -> Result<usize, EngError> {
    rows.max(2)
        .checked_next_power_of_two()
        .map(|cap| cap.max(4))
        .ok_or_else(|| EngError::MemoryPlan("window scratch: row capacity overflows".into()))
}

/// Computes whether a lazily allocated packed KV slot-table buffer needs allocation or growth.
/// Returns `Ok(None)` for `existing_bytes` that already covers
/// `attn_layers.max(1) * row_table_bytes`. Otherwise, it returns `Ok(Some(need))` for required
/// allocation or reallocation.
pub(crate) fn packed_kv_table_needed_bytes(
    existing_bytes: Option<usize>,
    attn_layers: usize,
    row_table_bytes: usize,
) -> Result<Option<usize>, EngError> {
    let need = attn_layers
        .max(1)
        .checked_mul(row_table_bytes)
        .ok_or_else(|| {
            EngError::MemoryPlan("window scratch: packed kv table size overflows".into())
        })?;
    if existing_bytes.is_some_and(|have| have >= need) {
        return Ok(None);
    }
    Ok(Some(need))
}

/// Rejects a multi-sequence decode window with any armed step or part KV transform.
#[cfg_attr(
    not(all(feature = "native-cuda", target_os = "linux")),
    allow(
        dead_code,
        reason = "consumed by CUDA batched decode windows and cross-platform unit tests"
    )
)]
pub(crate) fn check_window_kv_transform_unarmed(
    step_tx: crate::family::kv_format::KvTransformMeta,
    part_txs: impl IntoIterator<Item = crate::family::kv_format::KvTransformMeta>,
) -> Result<(), EngError> {
    if !step_tx.is_none() || part_txs.into_iter().any(|tx| !tx.is_none()) {
        return Err(EngError::BadRequest("window decode: transformed KV".into()));
    }
    Ok(())
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
/// Reusable device buffers for batched multi-sequence decode windows of up to `cap` rows.
pub(crate) struct WindowScratch {
    pub(crate) cap: usize,
    pub(crate) head_rows: usize,
    pub(crate) logits: DeviceBuffer,
    pub(crate) draw: DrawBuffers,
    kv_tables: DeviceBuffer,
    kv_table_cache: std::cell::RefCell<LayerTableCache>,
    /// Lazily allocated persistent packed KV slot-table buffer (`attn_layers * cap * 80 B`),
    /// sharing `WindowScratch` lifetime to eliminate per-step allocations and error-path UAF.
    pub(crate) packed_kv_tables: std::cell::RefCell<Option<DeviceBuffer>>,
    state_tables: DeviceBuffer,
    state_table_cache: std::cell::RefCell<LayerTableCache>,
    pub(crate) status: DeviceBuffer,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl WindowScratch {
    /// Allocates reusable scratch for up to the runtime `rows` request.
    pub(crate) fn new(
        ctx: &CudaContext,
        rows: usize,
        sampler_vocab: usize,
        head_rows: usize,
        delta_layers: usize,
        attn_layers: usize,
    ) -> Result<Self, EngError> {
        let cap = window_capacity(rows)?;
        let logits_bytes = cap
            .checked_mul(head_rows)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| EngError::MemoryPlan("window scratch: logits size overflows".into()))?;
        let kv_bytes = attn_layers
            .max(1)
            .checked_mul(cap)
            .and_then(|n| n.checked_mul(ROW_RECORD_BYTES))
            .ok_or_else(|| {
                EngError::MemoryPlan("window scratch: kv table size overflows".into())
            })?;
        let state_bytes = delta_layers
            .max(1)
            .checked_mul(2)
            .and_then(|n| n.checked_mul(cap))
            .and_then(|n| n.checked_mul(STATE_TABLE_ENTRY_BYTES))
            .ok_or_else(|| {
                EngError::MemoryPlan("window scratch: state table size overflows".into())
            })?;
        let status_bytes = cap
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| EngError::MemoryPlan("window scratch: status size overflows".into()))?;
        let draw = DrawBuffers::new_strided(ctx, cap, sampler_vocab, head_rows, shortlist::WIDE_K)?;
        let logits = ctx.allocate(logits_bytes)?;
        let kv_tables = ctx.allocate(kv_bytes)?;
        let state_tables = ctx.allocate(state_bytes)?;
        let status = ctx.allocate(status_bytes)?;
        Ok(Self {
            cap,
            head_rows,
            logits,
            draw,
            kv_tables,
            kv_table_cache: std::cell::RefCell::new(LayerTableCache::default()),
            packed_kv_tables: std::cell::RefCell::new(None),
            state_tables,
            state_table_cache: std::cell::RefCell::new(LayerTableCache::default()),
            status,
        })
    }

    /// Builds or reuses cached device state pointer tables in `self.state_tables`. For matching
    /// steady-state addresses, it skips repeated `O(m^2)` disjointness validation and H2D upload.
    pub(crate) fn state_rows_layers<'b>(
        &'b self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layers: &[Vec<DeviceRange<'b>>],
    ) -> Result<Vec<StateRows<'b>>, EngError> {
        let mut cache = self.state_table_cache.borrow_mut();
        ctx.state_rows_layers_cached(stream, &self.state_tables, &mut cache, layers)
    }

    /// Builds or reuses cached device KV pointer tables in `self.kv_tables`. For matching
    /// steady-state addresses, it skips repeated `O(m^2)` disjointness validation and H2D upload.
    pub(crate) fn kv_rows_layers<'b>(
        &'b self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layers: &[Vec<KvRow<'b>>],
    ) -> Result<Vec<KvRows<'b>>, EngError> {
        let mut cache = self.kv_table_cache.borrow_mut();
        ctx.kv_rows_layers_cached(stream, &self.kv_tables, &mut cache, layers)
    }

    /// Lazily allocates persistent packed KV slot-table storage (`attn_layers * cap * 80 B`),
    /// or grows it for reuse across a larger `attn_layers` count. Zero bytes allocated on uniform
    /// `F16` / `Int8G32` workloads.
    pub(crate) fn ensure_packed_kv_tables(
        &self,
        ctx: &CudaContext,
        attn_layers: usize,
    ) -> Result<(), EngError> {
        let mut slot = self.packed_kv_tables.borrow_mut();
        let row_table_bytes =
            crate::kernels::cuda::resident::kv_packed_attn::kv_packed_slot_table_bytes(self.cap);
        let existing = slot.as_ref().map(|b| b.bytes());
        let Some(need) = packed_kv_table_needed_bytes(existing, attn_layers, row_table_bytes)?
        else {
            return Ok(());
        };
        // Drop any undersized buffer first to avoid transient double allocation.
        *slot = None;
        *slot = Some(ctx.allocate(need)?);
        Ok(())
    }

    /// Ensures `slot` holds a [`WindowScratch`] covering at least `rows` rows, freeing any smaller
    /// rung first to avoid transient double allocation. The caller's runtime window limit bounds
    /// `rows`. This allocator adds no separate global cap.
    pub(crate) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        ctx: &CudaContext,
        rows: usize,
        sampler_vocab: usize,
        head_rows: usize,
        delta_layers: usize,
        attn_layers: usize,
    ) -> Result<&'a Self, EngError> {
        if rows == 0 {
            return Err(EngError::BadRequest(
                "window scratch needs at least one row".into(),
            ));
        }
        if slot.as_ref().is_none_or(|buf| buf.cap < rows) {
            *slot = None;
            *slot = Some(Self::new(
                ctx,
                rows,
                sampler_vocab,
                head_rows,
                delta_layers,
                attn_layers,
            )?);
        }
        Ok(slot.as_ref().expect("allocated above"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_window_flag_defaults_on_and_honors_explicit_disable() {
        assert!(batched_window_enabled(None));
        assert!(batched_window_enabled(Some("")));
        assert!(batched_window_enabled(Some("1")));
        assert!(batched_window_enabled(Some("true")));
        assert!(batched_window_enabled(Some("on")));
        assert!(!batched_window_enabled(Some("0")));
        assert!(!batched_window_enabled(Some(" 0 ")));
        assert!(!batched_window_enabled(Some("false")));
        assert!(!batched_window_enabled(Some("False")));
        assert!(!batched_window_enabled(Some("off")));
        assert!(!batched_window_enabled(Some("Off")));
        assert!(!batched_window_enabled(Some("NO")));
    }

    #[test]
    fn step_window_graph_switch_defaults_off_and_rejects_invalid() {
        assert!(!step_window_graph_from_raw(None).unwrap());
        assert!(!step_window_graph_from_raw(Some("")).unwrap());
        assert!(!step_window_graph_from_raw(Some("auto")).unwrap());
        assert!(!step_window_graph_from_raw(Some("0")).unwrap());
        assert!(!step_window_graph_from_raw(Some("false")).unwrap());
        assert!(step_window_graph_from_raw(Some("1")).unwrap());
        assert!(step_window_graph_from_raw(Some("true")).unwrap());
        assert!(step_window_graph_from_raw(Some("on")).unwrap());
        assert!(step_window_graph_from_raw(Some("maybe")).is_err());
    }

    #[test]
    fn window_graph_key_distinguishes_geometry_and_cascade() {
        let base = WindowGraphKey::new(4, 8, 512, 0, true, 0);
        assert_ne!(base, WindowGraphKey::new(3, 8, 512, 0, true, 0));
        assert_ne!(base, WindowGraphKey::new(4, 16, 512, 0, true, 0));
        assert_ne!(base, WindowGraphKey::new(4, 8, 1024, 0, true, 0));
        assert_ne!(base, WindowGraphKey::new(4, 8, 512, 256, true, 0));
        assert_ne!(base, WindowGraphKey::new(4, 8, 512, 0, false, 0));
        assert_ne!(
            base,
            WindowGraphKey::new(4, 8, 512, 0, true, 0.3f32.to_bits())
        );
        assert_eq!(base, WindowGraphKey::new(4, 8, 512, 0, true, 0));
    }

    #[test]
    fn window_chunks_honor_every_runtime_limit_without_stranding_a_single_row() {
        for max_rows in [1usize, 2, 3, 4, 5, 8, 16, 31] {
            assert_eq!(window_chunk_ranges(0, max_rows), vec![]);
            for total in 1..=64usize {
                let chunks = window_chunk_ranges(total, max_rows);
                assert_eq!(chunks.iter().map(|&(_, len)| len).sum::<usize>(), total);
                assert!(chunks.iter().all(|&(_, len)| len > 0 && len <= max_rows));
                assert_eq!(chunks.first().map(|&(start, _)| start), Some(0));
                for pair in chunks.windows(2) {
                    assert_eq!(pair[0].0 + pair[0].1, pair[1].0);
                }
                if max_rows > 1 && total > max_rows {
                    assert!(chunks.last().is_some_and(|&(_, len)| len >= 2));
                }
            }
        }
        assert_eq!(window_chunk_ranges(9, 8), vec![(0, 7), (7, 2)]);
        assert_eq!(window_chunk_ranges(17, 8), vec![(0, 8), (8, 7), (15, 2)]);
        assert_eq!(window_chunk_ranges(17, 16), vec![(0, 15), (15, 2)]);
        assert_eq!(window_chunk_ranges(5, 3), vec![(0, 3), (3, 2)]);
        assert_eq!(window_chunk_ranges(3, 1), vec![(0, 1), (1, 1), (2, 1)]);
    }

    #[test]
    fn packed_kv_table_grows_when_reused_for_more_layers_and_checks_overflow() {
        let row_bytes = 80 * 4;
        assert_eq!(
            packed_kv_table_needed_bytes(None, 0, row_bytes).unwrap(),
            Some(row_bytes)
        );
        assert_eq!(
            packed_kv_table_needed_bytes(None, 10, row_bytes).unwrap(),
            Some(10 * row_bytes)
        );
        assert_eq!(
            packed_kv_table_needed_bytes(Some(10 * row_bytes), 10, row_bytes).unwrap(),
            None
        );
        assert_eq!(
            packed_kv_table_needed_bytes(Some(10 * row_bytes), 6, row_bytes).unwrap(),
            None
        );
        assert_eq!(
            packed_kv_table_needed_bytes(Some(10 * row_bytes), 16, row_bytes).unwrap(),
            Some(16 * row_bytes)
        );
        assert!(packed_kv_table_needed_bytes(None, usize::MAX, row_bytes).is_err());
    }

    #[test]
    fn window_capacity_uses_dynamic_power_of_two_rungs() {
        assert_eq!(window_capacity(1).unwrap(), 4);
        assert_eq!(window_capacity(2).unwrap(), 4);
        assert_eq!(window_capacity(4).unwrap(), 4);
        assert_eq!(window_capacity(5).unwrap(), 8);
        assert_eq!(window_capacity(8).unwrap(), 8);
        assert_eq!(window_capacity(9).unwrap(), 16);
        assert_eq!(window_capacity(16).unwrap(), 16);
        assert_eq!(window_capacity(17).unwrap(), 32);
        assert!(window_capacity(usize::MAX).is_err());
    }

    #[test]
    fn step_batched_window_unnormed_switch_defaults_off_and_rejects_invalid() {
        assert!(!step_batched_window_unnormed_from_raw(None).unwrap());
        assert!(!step_batched_window_unnormed_from_raw(Some("")).unwrap());
        assert!(!step_batched_window_unnormed_from_raw(Some("auto")).unwrap());
        assert!(!step_batched_window_unnormed_from_raw(Some("0")).unwrap());
        assert!(!step_batched_window_unnormed_from_raw(Some("false")).unwrap());
        assert!(step_batched_window_unnormed_from_raw(Some("1")).unwrap());
        assert!(step_batched_window_unnormed_from_raw(Some("true")).unwrap());
        assert!(step_batched_window_unnormed_from_raw(Some("on")).unwrap());
        assert!(step_batched_window_unnormed_from_raw(Some("maybe")).is_err());
    }

    #[test]
    fn window_kv_transform_guard_refuses_armed_step_or_part() {
        use crate::family::kv_format::KvTransformMeta;
        let none = KvTransformMeta::NONE;
        check_window_kv_transform_unarmed(none, std::iter::empty()).expect("empty parts unarmed");
        check_window_kv_transform_unarmed(none, [none; 2]).expect("all unarmed");
        let assert_refused = |err: EngError| match err {
            EngError::BadRequest(msg) => assert_eq!(msg, "window decode: transformed KV"),
            other => panic!("expected BadRequest, got {other:?}"),
        };
        for armed in [
            KvTransformMeta::FWHT_Q8_D256,
            KvTransformMeta::FWHT_Q8_D128,
            KvTransformMeta::FWHT_Q8_D128_SINK4_F16,
            KvTransformMeta::FWHT_D256_SINK4_F16,
        ] {
            assert_refused(
                check_window_kv_transform_unarmed(armed, std::iter::empty())
                    .expect_err("armed step with empty parts"),
            );
            assert_refused(
                check_window_kv_transform_unarmed(armed, [none, none])
                    .expect_err("armed step with unarmed parts"),
            );
            assert_refused(
                check_window_kv_transform_unarmed(none, [none, armed])
                    .expect_err("unarmed step with armed part"),
            );
            assert_refused(
                check_window_kv_transform_unarmed(armed, [armed, armed])
                    .expect_err("armed step and parts"),
            );
        }
    }
}
