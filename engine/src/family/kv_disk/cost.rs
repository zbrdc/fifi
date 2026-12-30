//! Calibrated latency-aware NVMe restoration breakeven cost model (`T_restore + T_delta <= T_cold`).
//!
//! Shared across both [`crate::family::step::state_disk::StepDiskTier`] and
//! [`crate::family::kv_disk::HostStoreDisk`] so every CUDA and Apple Silicon MLX backend applies
//! the same dual-regime prefill/restore EWMA admission policy without duplicating cost math.

/// Opt-out switch for latency-aware NVMe restore admission (`T_restore + T_delta <= T_cold`).
/// Default is ON. Set `FIFI_KV_DISK_COST_GATE=0`/`false`/`off`/`no` to force unconditional
/// disk hits.
pub(crate) const KV_DISK_COST_GATE_VAR: &str = "FIFI_KV_DISK_COST_GATE";

/// Minimum prefill rows required before recording a throughput sample into the prefill EWMA so
/// tiny 1-token suffix boundaries do not distort chunked prefill rate estimates.
pub(crate) const MIN_PREFILL_CALIBRATION_ROWS: usize = 16;

/// Row threshold separating weight-bandwidth-bound conversational deltas (`< 512` rows) from
/// compute-amortized bulk prefill chunks (`>= 512` rows), preventing small MoE delta samples from
/// overestimating multi-thousand-token cold prefill latency.
pub(crate) const BULK_PREFILL_ROWS: usize = 512;

const COST_EWMA_ALPHA: f64 = 0.30;
const RESTORE_BASE_OVERHEAD_MS: f64 = 12.0;
const MIN_PREFILL_TOKS_PER_MS: f64 = 0.01;
const MAX_PREFILL_TOKS_PER_MS: f64 = 1_000.0;
const MIN_RESTORE_BYTES_PER_MS: f64 = 10_000.0;
const MAX_RESTORE_BYTES_PER_MS: f64 = 20_000_000.0;

#[cfg(test)]
#[allow(dead_code)]
static COST_GATE_TEST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
#[allow(dead_code)]
pub(crate) struct CostGateTestGuard(std::sync::MutexGuard<'static, ()>);

#[cfg(test)]
impl Drop for CostGateTestGuard {
    fn drop(&mut self) {
        COST_GATE_TEST_OVERRIDE.store(0, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn cost_gate_test_guard() -> CostGateTestGuard {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    CostGateTestGuard(LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_cost_gate_override_for_test(enabled: Option<bool>) {
    let raw = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    COST_GATE_TEST_OVERRIDE.store(raw, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn cost_gate_enabled() -> bool {
    #[cfg(test)]
    match COST_GATE_TEST_OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    match std::env::var(KV_DISK_COST_GATE_VAR).ok().as_deref() {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Model-agnostic latency comparison between restoring a disk checkpoint (`T_restore + T_delta`)
/// and recomputing from the best in-memory baseline (`T_cold`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RestoreCostEstimate {
    pub(crate) restore_ms: f64,
    pub(crate) delta_prefill_ms: f64,
    pub(crate) cold_prefill_ms: f64,
}

impl RestoreCostEstimate {
    /// Estimated total prefill-completion latency for restoring the disk checkpoint.
    pub(crate) fn total_restored_ms(self) -> f64 {
        self.restore_ms + self.delta_prefill_ms
    }

    /// Reports whether disk restore plus delta prefill is faster than or equal to recomputation.
    pub(crate) fn favors_restore(self) -> bool {
        self.total_restored_ms() <= self.cold_prefill_ms
    }
}

/// Dual-regime EWMA model tracking small-delta prefill, bulk prefill, and end-to-end disk restore
/// throughput so disk tiers skip restorations slower than recomputation without deleting valid
/// checkpoints.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RestoreCostModel {
    ewma_small_prefill_toks_per_ms: Option<f64>,
    ewma_bulk_prefill_toks_per_ms: Option<f64>,
    ewma_restore_bytes_per_ms: Option<f64>,
}

impl RestoreCostModel {
    pub(crate) fn has_prefill_calibration(&self) -> bool {
        self.ewma_bulk_prefill_toks_per_ms.is_some()
            || self.ewma_small_prefill_toks_per_ms.is_some()
    }

    #[allow(dead_code, reason = "read by shared family::mem::resource_cost bridge")]
    pub(crate) fn small_prefill_toks_per_ms(&self) -> Option<f64> {
        self.ewma_small_prefill_toks_per_ms
    }

    #[allow(dead_code, reason = "read by shared family::mem::resource_cost bridge")]
    pub(crate) fn bulk_prefill_toks_per_ms(&self) -> Option<f64> {
        self.ewma_bulk_prefill_toks_per_ms
    }

    #[allow(dead_code, reason = "read by shared family::mem::resource_cost bridge")]
    pub(crate) fn restore_bytes_per_ms(&self) -> Option<f64> {
        self.ewma_restore_bytes_per_ms
    }

    fn rate_for_rows(&self, rows: usize) -> Option<f64> {
        if rows >= BULK_PREFILL_ROWS {
            self.ewma_bulk_prefill_toks_per_ms
                .or(self.ewma_small_prefill_toks_per_ms)
        } else {
            self.ewma_small_prefill_toks_per_ms
                .or(self.ewma_bulk_prefill_toks_per_ms)
        }
    }

    /// Records an observed prefill throughput sample (`rows` tokens fed in `ms` milliseconds) into
    /// either the bulk (`>= 512` rows) or small-delta (`16..512` rows) EWMA. Sub-millisecond
    /// synthetic samples (such as zero-weight test fakes) are ignored.
    pub(crate) fn record_prefill_sample(&mut self, rows: usize, ms: f64) {
        if rows < MIN_PREFILL_CALIBRATION_ROWS || !ms.is_finite() || ms < 1.0 {
            return;
        }
        let sample = ((rows as f64) / ms).clamp(MIN_PREFILL_TOKS_PER_MS, MAX_PREFILL_TOKS_PER_MS);
        let slot = if rows >= BULK_PREFILL_ROWS {
            &mut self.ewma_bulk_prefill_toks_per_ms
        } else {
            &mut self.ewma_small_prefill_toks_per_ms
        };
        *slot = Some(match *slot {
            Some(prev) => COST_EWMA_ALPHA * sample + (1.0 - COST_EWMA_ALPHA) * prev,
            None => sample,
        });
        #[cfg(test)]
        push_prefill_sample_for_test(rows, ms);
    }

    /// Records an observed end-to-end disk restore sample (`bytes` payload restored + imported in
    /// `ms` milliseconds).
    pub(crate) fn record_restore_sample(&mut self, bytes: u64, ms: f64) {
        if bytes == 0 || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let sample =
            ((bytes as f64) / ms).clamp(MIN_RESTORE_BYTES_PER_MS, MAX_RESTORE_BYTES_PER_MS);
        self.ewma_restore_bytes_per_ms = Some(match self.ewma_restore_bytes_per_ms {
            Some(prev) => COST_EWMA_ALPHA * sample + (1.0 - COST_EWMA_ALPHA) * prev,
            None => sample,
        });
        #[cfg(test)]
        push_restore_sample_for_test(bytes, ms);
    }

    /// Estimates `T_restore + T_delta_prefill` vs `T_cold_prefill` after measuring restore byte
    /// throughput and the applicable prefill throughput regime.
    ///
    /// Both arms execute `delta_rows` at the delta regime rate. Cold recomputation replaces
    /// `T_restore` with `bypassed_rows / bulk_rate`. For `bypassed_rows >= BULK_PREFILL_ROWS`, cold
    /// recomputation requires a bulk sample so weight-bound MoE deltas never inflate `T_cold`.
    pub(crate) fn estimate_restore_cost(
        &self,
        total_prompt_tokens: usize,
        ram_best_len: usize,
        candidate_key_len: usize,
        snapshot_bytes: u64,
    ) -> Option<RestoreCostEstimate> {
        let restore_rate = self.ewma_restore_bytes_per_ms?;
        if candidate_key_len < 2 || total_prompt_tokens < candidate_key_len || snapshot_bytes == 0 {
            return None;
        }
        let positions = candidate_key_len - 1;
        let restore_ms = RESTORE_BASE_OVERHEAD_MS + (snapshot_bytes as f64) / restore_rate;
        let total_rows = total_prompt_tokens.saturating_sub(1);
        let baseline_rows = if ram_best_len >= 2 {
            ram_best_len - 1
        } else {
            0
        };
        let bypassed_rows = positions.saturating_sub(baseline_rows);
        let bypassed_rate = if bypassed_rows >= BULK_PREFILL_ROWS {
            self.ewma_bulk_prefill_toks_per_ms?
        } else {
            self.rate_for_rows(bypassed_rows)?
        };
        let delta_rows = total_rows.saturating_sub(positions);
        let delta_rate = self.rate_for_rows(delta_rows)?;
        let delta_prefill_ms = (delta_rows as f64) / delta_rate;
        let cold_prefill_ms = (bypassed_rows as f64) / bypassed_rate + delta_prefill_ms;
        Some(RestoreCostEstimate {
            restore_ms,
            delta_prefill_ms,
            cold_prefill_ms,
        })
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub(crate) struct CostGateTrace {
    pub(crate) decisions: [(usize, usize, RestoreCostEstimate); 8],
    pub(crate) decision_count: usize,
    pub(crate) last_restore: Option<(u64, f64)>,
    pub(crate) prefill_ms_sum: f64,
    pub(crate) prefill_rows_sum: usize,
}

#[cfg(test)]
static TRACE_COST_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static TRACE_COST_STATE: std::sync::Mutex<Option<CostGateTrace>> = std::sync::Mutex::new(None);

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn begin_cost_gate_trace_for_test() {
    let empty = CostGateTrace {
        decisions: [(
            0,
            0,
            RestoreCostEstimate {
                restore_ms: 0.0,
                delta_prefill_ms: 0.0,
                cold_prefill_ms: 0.0,
            },
        ); 8],
        decision_count: 0,
        last_restore: None,
        prefill_ms_sum: 0.0,
        prefill_rows_sum: 0,
    };
    *TRACE_COST_STATE.lock().unwrap() = Some(empty);
    TRACE_COST_ACTIVE.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn take_cost_gate_trace_for_test() -> Option<CostGateTrace> {
    TRACE_COST_ACTIVE.store(false, std::sync::atomic::Ordering::SeqCst);
    TRACE_COST_STATE.lock().unwrap().take()
}

#[cfg(test)]
pub(crate) fn push_cost_decision_for_test(prompt: usize, key_len: usize, est: RestoreCostEstimate) {
    if !TRACE_COST_ACTIVE.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    if let Some(tr) = TRACE_COST_STATE.lock().unwrap().as_mut()
        && tr.decision_count < tr.decisions.len()
    {
        tr.decisions[tr.decision_count] = (prompt, key_len, est);
        tr.decision_count += 1;
    }
}

#[cfg(test)]
fn push_restore_sample_for_test(bytes: u64, ms: f64) {
    if !TRACE_COST_ACTIVE.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    if let Some(tr) = TRACE_COST_STATE.lock().unwrap().as_mut() {
        tr.last_restore = Some((bytes, ms));
    }
}

#[cfg(test)]
fn push_prefill_sample_for_test(rows: usize, ms: f64) {
    if !TRACE_COST_ACTIVE.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    if let Some(tr) = TRACE_COST_STATE.lock().unwrap().as_mut() {
        tr.prefill_rows_sum += rows;
        tr.prefill_ms_sum += ms;
    }
}
