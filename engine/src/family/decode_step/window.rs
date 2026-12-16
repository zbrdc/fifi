//! Shared device scratch and chunking for a batched multi-sequence decode window.
//!
//! A pooled resident step that implements [`crate::family::pooled_sessions::PartHost::step_parts_drawn`]
//! lazily allocates one [`WindowScratch`] when the first multi-sequence window arrives (zero
//! device overhead when only one sequence is served), grows it up to [`WINDOW_MAX_ROWS`] rows,
//! and reuses the logits, draw, pointer-table and status buffers across every window without
//! per-step allocations.

use crate::EngError;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::decode_step::draw::DrawBuffers;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer,
    resident::{
        multi_row::{ROW_RECORD_BYTES, STATE_TABLE_ENTRY_BYTES},
        shortlist,
    },
};

/// Maximum sequences stepped together in one exact batched decode window. This is the shared
/// [`crate::family::step::rows::EXACT_BATCH_ROWS`] contract, not a performance heuristic:
/// every caller is chunked into windows at or below the proven row-invariant kernel width.
/// Raising it requires first extending the backend conformance tests to the new width.
pub(crate) const WINDOW_MAX_ROWS: usize = crate::family::step::rows::EXACT_BATCH_ROWS;

/// Environment switch for Qwen3.6 batched multi-sequence decode windows (enabled by default;
/// set `Q36_BATCHED_WINDOW=0` / `false` / `off` / `no` to fall back to time-sliced decode).
pub(crate) const BATCHED_WINDOW_VAR: &str = "Q36_BATCHED_WINDOW";

/// Parses [`BATCHED_WINDOW_VAR`]: enabled by default unless explicitly set to `0`, `false`,
/// `off`, or `no` (case-insensitive).
pub(crate) fn batched_window_enabled(value: Option<&str>) -> bool {
    value.is_none_or(|raw| crate::env_switch::parse_bool_word(raw, true) != Some(false))
}

/// Splits `total` concurrent rows into `(start, len)` sub-windows of `2..=WINDOW_MAX_ROWS`
/// (except when `total < 2`, which returns `[(0, total)]` or empty). Avoids stranding a
/// trailing 1-row chunk when `total > WINDOW_MAX_ROWS` by borrowing one row from the previous
/// chunk (`17 -> [(0, 15), (15, 2)]`).
pub(crate) fn window_chunk_ranges(total: usize) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    if total <= WINDOW_MAX_ROWS {
        return vec![(0, total)];
    }
    let mut out = Vec::with_capacity(total.div_ceil(WINDOW_MAX_ROWS));
    let mut start = 0;
    while start < total {
        let rem = total - start;
        let len = if rem <= WINDOW_MAX_ROWS {
            rem
        } else if rem == WINDOW_MAX_ROWS + 1 {
            WINDOW_MAX_ROWS - 1
        } else {
            WINDOW_MAX_ROWS
        };
        out.push((start, len));
        start += len;
    }
    out
}

/// Capacity rung for [`WindowScratch`]: 4 or 8 rows so modest concurrency pays only for what
/// it uses and never reallocates while staying inside a rung.
pub(crate) fn window_capacity(rows: usize) -> usize {
    rows.clamp(2, WINDOW_MAX_ROWS)
        .next_power_of_two()
        .clamp(4, WINDOW_MAX_ROWS)
}

/// Computes whether a lazily allocated packed KV slot-table buffer needs allocation or growth.
/// Returns `Ok(None)` when `existing_bytes` already covers `attn_layers.max(1) * row_table_bytes`,
/// or `Ok(Some(need))` when allocation/reallocation is required.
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

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
/// Reusable device buffers for batched multi-sequence decode windows of up to `cap` rows.
pub(crate) struct WindowScratch {
    pub(crate) cap: usize,
    pub(crate) head_rows: usize,
    pub(crate) logits: DeviceBuffer,
    pub(crate) draw: DrawBuffers,
    pub(crate) kv_tables: DeviceBuffer,
    /// Lazily allocated persistent packed KV slot-table buffer (`attn_layers * cap * 80 B`),
    /// sharing `WindowScratch` lifetime to eliminate per-step allocations and error-path UAF.
    pub(crate) packed_kv_tables: std::cell::RefCell<Option<DeviceBuffer>>,
    pub(crate) state_tables: DeviceBuffer,
    pub(crate) status: DeviceBuffer,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl WindowScratch {
    /// Allocates reusable scratch for up to `cap` rows (at most [`WINDOW_MAX_ROWS`]).
    pub(crate) fn new(
        ctx: &CudaContext,
        rows: usize,
        sampler_vocab: usize,
        head_rows: usize,
        delta_layers: usize,
        attn_layers: usize,
    ) -> Result<Self, EngError> {
        let cap = window_capacity(rows);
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
        let draw = DrawBuffers::new_strided(ctx, cap, sampler_vocab, head_rows, shortlist::WIDE_K)?;
        let logits = ctx.allocate(logits_bytes)?;
        let kv_tables = ctx.allocate(kv_bytes)?;
        let state_tables = ctx.allocate(state_bytes)?;
        let status = ctx.allocate(size_of::<i32>())?;
        Ok(Self {
            cap,
            head_rows,
            logits,
            draw,
            kv_tables,
            packed_kv_tables: std::cell::RefCell::new(None),
            state_tables,
            status,
        })
    }

    /// Lazily allocates (or grows if reused across a larger `attn_layers` count) persistent packed
    /// KV slot-table storage (`attn_layers * cap * 80 B`).
    /// Zero bytes allocated on uniform `F16` / `Int8G32` workloads.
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

    /// Ensures `slot` holds a [`WindowScratch`] covering at least `rows` rows (in
    /// `1..=WINDOW_MAX_ROWS`), freeing any smaller rung first to avoid transient double allocation.
    pub(crate) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        ctx: &CudaContext,
        rows: usize,
        sampler_vocab: usize,
        head_rows: usize,
        delta_layers: usize,
        attn_layers: usize,
    ) -> Result<&'a Self, EngError> {
        if rows == 0 || rows > WINDOW_MAX_ROWS {
            return Err(EngError::BadRequest(format!(
                "window scratch takes 1 to {WINDOW_MAX_ROWS} rows, got {rows}"
            )));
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
    fn window_chunks_never_strand_a_single_row_above_max() {
        assert_eq!(window_chunk_ranges(0), vec![]);
        assert_eq!(window_chunk_ranges(1), vec![(0, 1)]);
        assert_eq!(window_chunk_ranges(2), vec![(0, 2)]);
        assert_eq!(window_chunk_ranges(8), vec![(0, 8)]);
        assert_eq!(window_chunk_ranges(9), vec![(0, 7), (7, 2)]);
        assert_eq!(window_chunk_ranges(16), vec![(0, 8), (8, 8)]);
        assert_eq!(window_chunk_ranges(17), vec![(0, 8), (8, 7), (15, 2)]);
        assert_eq!(window_chunk_ranges(18), vec![(0, 8), (8, 8), (16, 2)]);
        assert_eq!(
            window_chunk_ranges(32),
            vec![(0, 8), (8, 8), (16, 8), (24, 8)]
        );
        assert_eq!(
            window_chunk_ranges(33),
            vec![(0, 8), (8, 8), (16, 8), (24, 7), (31, 2)]
        );
        for total in 2..=64 {
            let chunks = window_chunk_ranges(total);
            let sum: usize = chunks.iter().map(|&(_, len)| len).sum();
            assert_eq!(sum, total);
            assert!(
                chunks
                    .iter()
                    .all(|&(_, len)| (2..=WINDOW_MAX_ROWS).contains(&len))
            );
        }
    }

    #[test]
    fn window_contract_is_the_shared_exact_eight_row_bound() {
        assert_eq!(WINDOW_MAX_ROWS, crate::family::step::rows::EXACT_BATCH_ROWS);
        assert_eq!(WINDOW_MAX_ROWS, 8);
        for total in 1..=64 {
            let chunks = window_chunk_ranges(total);
            assert!(
                chunks.iter().all(|&(_, len)| len <= WINDOW_MAX_ROWS),
                "total {total} crossed the exact window bound: {chunks:?}"
            );
        }
    }

    #[test]
    fn window_capacity_uses_power_of_two_rungs_up_to_max() {
        assert_eq!(window_capacity(2), 4);
        assert_eq!(window_capacity(4), 4);
        assert_eq!(window_capacity(5), 8);
        assert_eq!(window_capacity(8), 8);
        assert_eq!(window_capacity(9), 8);
        assert_eq!(window_capacity(16), 8);
        assert_eq!(window_capacity(32), 8);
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
        // Reuse when existing allocation already covers the requested layer count.
        assert_eq!(
            packed_kv_table_needed_bytes(Some(10 * row_bytes), 10, row_bytes).unwrap(),
            None
        );
        assert_eq!(
            packed_kv_table_needed_bytes(Some(10 * row_bytes), 6, row_bytes).unwrap(),
            None
        );
        // Reallocate when reused across a larger attn_layers count (NB2 guard).
        assert_eq!(
            packed_kv_table_needed_bytes(Some(10 * row_bytes), 16, row_bytes).unwrap(),
            Some(16 * row_bytes)
        );
        assert!(packed_kv_table_needed_bytes(None, usize::MAX, row_bytes).is_err());
    }
}
