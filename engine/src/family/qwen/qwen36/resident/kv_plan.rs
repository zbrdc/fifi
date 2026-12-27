//! Qwen3.6 flash-prefill and query-slice environment adapter over [`crate::family::mem::mlx_kv_plan`].

#![allow(dead_code, reason = "consumed by Mac native-mlx prefill and decoder")]

use crate::EngError;
#[allow(unused_imports)]
pub(super) use crate::family::mem::mlx_kv_plan::{
    KV_STEP, SCORE_BUDGET_BYTES, ScoreBound, chunk_rows_for_depth, depth_ranges, logical_bytes,
    next_capacity, parse_query_slice_var, query_block_ranges, round_up, session_bytes,
};

fn bad(message: &str) -> EngError {
    EngError::BadRequest(format!("q36 kv plan: {message}"))
}

/// Whether the fused flash-prefill kernel replaces the composite prefix attention (`Q36_FLASH_PREFILL=0` disables).
pub(super) fn flash_prefill_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("Q36_FLASH_PREFILL").is_some_and(|v| v == "0"))
}

/// Whether the REP 6 dense pad path runs. `Q36_FLASH_PREFILL=1` opts in, and the default is off.
pub(super) fn flash_dense_pad_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("Q36_FLASH_PREFILL").as_deref() == Ok("1"))
}

/// Whether the flash kernel serves `(heads_q, heads_kv, head_dim, kv)` and omits score-matrix splitting.
pub(super) fn flash_prefill_split(
    heads_q: u32,
    heads_kv: u32,
    head_dim: u32,
    kv: crate::family::qwen::qwen36::settings::KvDtype,
) -> bool {
    let rep = heads_q / heads_kv.max(1);
    flash_prefill_enabled()
        && head_dim >= 128
        && (rep == 8 || (rep == 6 && flash_dense_pad_enabled()))
        && kv == crate::family::qwen::qwen36::settings::KvDtype::Q8
}

/// Query-block rows of opt-in sliced prefill attention (`Q36_PREFILL_QUERY_SLICE`).
pub(super) fn query_slice_rows() -> Result<Option<u32>, EngError> {
    static SLICE: std::sync::OnceLock<Result<Option<u32>, String>> = std::sync::OnceLock::new();
    SLICE
        .get_or_init(|| match std::env::var("Q36_PREFILL_QUERY_SLICE") {
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(error) => Err(format!(
                "Q36_PREFILL_QUERY_SLICE is not valid text: {error}"
            )),
            Ok(text) => parse_query_slice_var("Q36_PREFILL_QUERY_SLICE", Some(&text)),
        })
        .clone()
        .map_err(|message| bad(&message))
}

/// Score bound applied by the Q36 prefill planner for a model shape.
pub(super) fn prefill_score_bound(
    heads_q: u32,
    heads_kv: u32,
    head_dim: u32,
    kv: crate::family::qwen::qwen36::settings::KvDtype,
) -> Result<ScoreBound, EngError> {
    if flash_prefill_split(heads_q, heads_kv, head_dim, kv) {
        return Ok(u64::MAX.into());
    }
    Ok(ScoreBound {
        budget: SCORE_BUDGET_BYTES,
        slice_rows: query_slice_rows()?,
    })
}
