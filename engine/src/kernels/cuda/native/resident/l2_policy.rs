//! Safe Rust FFI to `native/resident/l2_policy.{h,cu}` (Ampere+ L2 persistence carveout and
//! per-stream `cudaStreamAttributeAccessPolicyWindow`).
//!
//! Safety invariants:
//! - Mirrors every validation rule in `l2_policy.cu` before the native call so invalid inputs
//!   return `DeviceFailure` / `invalid_argument` without latching `TERMINAL`.
//! - `stream_l2_window_set` reads only the base pointer and byte length of a validated
//!   [`RawRange`]. The CUDA access-policy window only advises L2 cache retention.
//!   The host never dereferences the address.
//! - Callers hold the process dispatch guard on the context-owning thread.

#![allow(
    dead_code,
    reason = "shared Ampere+ L2 residency API staged for opt-in callers"
)]

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

use super::super::{STATUS_INVALID_ARGUMENT, status_message};
use super::{DeviceFailure, RawRange, RawStream, STAGE_NONE, checked, invalid_argument};
use crate::EngError;

/// Hardware L2 residency capabilities that the active CUDA device reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct L2PolicyCaps {
    pub(crate) l2_bytes: usize,
    pub(crate) max_persist_bytes: usize,
    pub(crate) max_window_bytes: usize,
}

impl L2PolicyCaps {
    pub(crate) fn supports_persistence(self) -> bool {
        self.max_persist_bytes > 0 && self.max_window_bytes > 0
    }
}

/// Access-policy property values matching `INFERENCE_CUDA_L2_PROP_*` / `cudaAccessProperty`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum L2AccessProperty {
    Normal = 0,
    Streaming = 1,
    Persisting = 2,
}

/// Computed persisting-L2 carveout and access-policy window plan for a hot KV / state buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct L2WindowPlan {
    pub(crate) carve_bytes: usize,
    pub(crate) window_bytes: usize,
    pub(crate) hit_ratio: f32,
}

/// Computes a persisting-L2 carveout and window plan within Ampere/Ada hardware limits.
///
/// Clamps `carve_bytes` to a 256-byte multiple `<= caps.max_persist_bytes`.
/// Clamps `window_bytes` to `<= caps.max_window_bytes`.
/// Sets `hit_ratio = min(1.0, carve_bytes / window_bytes)` so oversized buffers do not thrash
/// the persisting partition (`0.671x` on `sm_89` and `0.932x` on `sm_86` vs streaming weights
/// alone, at `hit_ratio == 1.0` above `max_persist_bytes`).
pub(in crate::kernels::cuda) fn compute_kv_l2_window_plan(
    caps: L2PolicyCaps,
    buf_bytes: usize,
) -> Option<L2WindowPlan> {
    if !caps.supports_persistence() || buf_bytes == 0 {
        return None;
    }
    let carve_cap = caps.max_persist_bytes & !255usize;
    let carve_bytes = buf_bytes.min(carve_cap) & !255usize;
    let window_bytes = buf_bytes.min(caps.max_window_bytes);
    if carve_bytes == 0 || window_bytes == 0 {
        return None;
    }
    let hit_ratio = ((carve_bytes as f64) / (window_bytes as f64)).min(1.0) as f32;
    Some(L2WindowPlan {
        carve_bytes,
        window_bytes,
        hit_ratio,
    })
}

/// Resolves `FIFI_CUDA_PERSISTING_L2` (`1`, `true`, or `on` enables it.
/// `0`, `false`, `off`, unset, or invalid values keep it off during qualification).
pub(in crate::kernels::cuda) fn eval_persisting_l2_switch(raw: Option<&str>) -> bool {
    match crate::env_switch::parse_tri_state_bool("FIFI_CUDA_PERSISTING_L2", raw, false) {
        Ok(Some(v)) => v,
        Ok(None) => false,
        Err(msg) => {
            eprintln!("warning: {msg}; defaulting to off");
            false
        }
    }
}

pub(in crate::kernels::cuda) fn persisting_l2_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("FIFI_CUDA_PERSISTING_L2") {
        Ok(raw) => eval_persisting_l2_switch(Some(&raw)),
        Err(std::env::VarError::NotPresent) => false,
        Err(std::env::VarError::NotUnicode(_)) => {
            eprintln!(
                "warning: invalid non-UTF-8 value for FIFI_CUDA_PERSISTING_L2; defaulting to off"
            );
            false
        }
    })
}

/// Maps an L2 residency failure without latching the backend terminal.
/// `STATUS_INVALID_ARGUMENT` maps to `EngError::BadRequest`.
pub(in crate::kernels::cuda) fn l2_policy_error(
    operation: &'static str,
    failure: DeviceFailure,
) -> EngError {
    if failure.status == STATUS_INVALID_ARGUMENT {
        return EngError::BadRequest(format!("{operation}: invalid argument"));
    }
    EngError::Backend {
        operation,
        message: format!(
            "{} (status {})",
            status_message(failure.status),
            failure.status
        ),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawCaps {
    l2_bytes: c_int,
    max_persist_bytes: c_int,
    max_window_bytes: c_int,
}

unsafe extern "C" {
    #[link_name = "inference_cuda_l2_policy_query"]
    fn l2_policy_query_raw(out_caps: *mut RawCaps, out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_l2_persist_set"]
    fn l2_persist_set_raw(
        requested_bytes: usize,
        out_applied_bytes: *mut usize,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_l2_persist_reset"]
    fn l2_persist_reset_raw(out_stage: *mut c_int) -> c_int;
    #[link_name = "inference_cuda_stream_l2_window_set"]
    fn stream_l2_window_set_raw(
        stream: *mut c_void,
        base_ptr: *const c_void,
        num_bytes: usize,
        hit_ratio: f32,
        hit_prop: c_int,
        miss_prop: c_int,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_stream_l2_window_clear"]
    fn stream_l2_window_clear_raw(stream: *mut c_void, out_stage: *mut c_int) -> c_int;
}

pub(in crate::kernels::cuda) fn l2_policy_query() -> Result<L2PolicyCaps, DeviceFailure> {
    let mut raw = RawCaps::default();
    let mut stage = STAGE_NONE;
    // SAFETY: `raw` and `stage` are valid writable out-parameters on this thread under dispatch guard.
    let err = unsafe { l2_policy_query_raw(&mut raw, &mut stage) };
    checked(err, stage)?;
    Ok(L2PolicyCaps {
        l2_bytes: usize::try_from(raw.l2_bytes).unwrap_or(0),
        max_persist_bytes: usize::try_from(raw.max_persist_bytes).unwrap_or(0),
        max_window_bytes: usize::try_from(raw.max_window_bytes).unwrap_or(0),
    })
}

pub(in crate::kernels::cuda) fn l2_persist_set(
    requested_bytes: usize,
) -> Result<usize, DeviceFailure> {
    if (1..256).contains(&requested_bytes) {
        return Err(invalid_argument());
    }
    let mut applied = 0usize;
    let mut stage = STAGE_NONE;
    // SAFETY: `applied` and `stage` are valid writable out-parameters under dispatch guard.
    let err = unsafe { l2_persist_set_raw(requested_bytes, &mut applied, &mut stage) };
    checked(err, stage)?;
    Ok(applied)
}

pub(in crate::kernels::cuda) fn l2_persist_reset() -> Result<(), DeviceFailure> {
    let mut stage = STAGE_NONE;
    // SAFETY: `stage` is a valid writable out-parameter under dispatch guard.
    let err = unsafe { l2_persist_reset_raw(&mut stage) };
    checked(err, stage)
}

pub(in crate::kernels::cuda) fn stream_l2_window_set(
    stream: &RawStream,
    range: &RawRange<'_>,
    num_bytes: usize,
    max_window_bytes: usize,
    hit_ratio: f32,
    hit_prop: L2AccessProperty,
    miss_prop: L2AccessProperty,
) -> Result<(), DeviceFailure> {
    if !hit_ratio.is_finite()
        || !(0.0..=1.0).contains(&hit_ratio)
        || num_bytes > range.bytes()
        || (max_window_bytes > 0 && num_bytes > max_window_bytes)
    {
        return Err(invalid_argument());
    }
    let base_ptr = if num_bytes == 0 {
        std::ptr::null()
    } else {
        range.address()
    };
    let mut stage = STAGE_NONE;
    // SAFETY: `stream` is live and `range.address()` spans `range.bytes()` >= `num_bytes`.
    let err = unsafe {
        stream_l2_window_set_raw(
            stream.as_ptr(),
            base_ptr,
            num_bytes,
            hit_ratio,
            hit_prop as c_int,
            miss_prop as c_int,
            &mut stage,
        )
    };
    checked(err, stage)
}

pub(in crate::kernels::cuda) fn stream_l2_window_clear(
    stream: &RawStream,
) -> Result<(), DeviceFailure> {
    stream_l2_window_clear_token(capture_clear_token(stream))
}

/// Copyable raw handle captured from a live [`RawStream`] for deferred `L2WindowGuard` cleanup.
#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) struct L2WindowClearToken(usize);

pub(in crate::kernels::cuda) fn capture_clear_token(stream: &RawStream) -> L2WindowClearToken {
    L2WindowClearToken(stream.as_ptr() as usize)
}

/// Clears the access-policy window using a token from a live stream under the dispatch guard.
pub(in crate::kernels::cuda) fn stream_l2_window_clear_token(
    token: L2WindowClearToken,
) -> Result<(), DeviceFailure> {
    let mut stage = STAGE_NONE;
    // SAFETY: `token` came from a live `RawStream` borrowed by `L2WindowGuard`; FIFO
    // `run_or_defer` runs this before `DeviceStream::drop`, with the dispatch guard held.
    let err = unsafe { stream_l2_window_clear_raw(token.0 as *mut c_void, &mut stage) };
    checked(err, stage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_l2_window_plan_clamps_carve_window_and_hit_ratio() {
        // sm_86 caps: 6 MiB L2, 4.125 MiB max_persist, 128 MiB max_window.
        let sm86 = L2PolicyCaps {
            l2_bytes: 6 * 1024 * 1024,
            max_persist_bytes: 4_325_376,
            max_window_bytes: 128 * 1024 * 1024,
        };
        let small = compute_kv_l2_window_plan(sm86, 2 * 1024 * 1024).unwrap();
        assert_eq!(small.carve_bytes, 2 * 1024 * 1024);
        assert_eq!(small.window_bytes, 2 * 1024 * 1024);
        assert_eq!(small.hit_ratio, 1.0);

        // Oversized KV (6 MiB > 4.125 MiB max_persist) throttles hit_ratio to carve / window.
        let over = compute_kv_l2_window_plan(sm86, 6 * 1024 * 1024).unwrap();
        assert_eq!(over.carve_bytes, 4_325_376);
        assert_eq!(over.window_bytes, 6 * 1024 * 1024);
        assert!((over.hit_ratio - 0.6875).abs() < 1e-6);

        // Pre-Ampere returns None cleanly.
        assert_eq!(
            compute_kv_l2_window_plan(L2PolicyCaps::default(), 4096),
            None
        );
        assert_eq!(compute_kv_l2_window_plan(sm86, 128), None);
    }

    #[test]
    fn persisting_l2_switch_defaults_off_and_supports_opt_in_and_rollback() {
        assert!(!eval_persisting_l2_switch(None));
        assert!(!eval_persisting_l2_switch(Some("")));
        assert!(!eval_persisting_l2_switch(Some("0")));
        assert!(!eval_persisting_l2_switch(Some("off")));
        assert!(!eval_persisting_l2_switch(Some("yes")));
        assert!(!eval_persisting_l2_switch(Some("bogus")));
        assert!(eval_persisting_l2_switch(Some("1")));
        assert!(eval_persisting_l2_switch(Some("true")));
        assert!(eval_persisting_l2_switch(Some("on")));
    }

    #[test]
    fn l2_policy_c_abi_rejects_invalid_arguments_before_device_calls() {
        let refused = (STATUS_INVALID_ARGUMENT, STAGE_NONE);
        let mut stage = STAGE_NONE;
        // SAFETY: NULL out-pointer is rejected before touching device state.
        let s = unsafe { l2_policy_query_raw(std::ptr::null_mut(), &mut stage) };
        assert_eq!((s, stage), refused);

        stage = STAGE_NONE;
        // SAFETY: NULL out-pointer is rejected before touching device state.
        let s = unsafe { l2_persist_set_raw(4096, std::ptr::null_mut(), &mut stage) };
        assert_eq!((s, stage), refused);

        let fake_stream = std::ptr::dangling_mut::<c_void>();
        let fake_base = std::ptr::dangling::<c_void>();
        for (name, stream, base, bytes, ratio, hp, mp) in [
            ("null stream", std::ptr::null_mut(), fake_base, 0, 0.0, 0, 0),
            ("NaN ratio", fake_stream, fake_base, 256, f32::NAN, 2, 1),
            ("neg ratio", fake_stream, fake_base, 256, -0.1, 2, 1),
            ("ratio > 1", fake_stream, fake_base, 256, 1.1, 2, 1),
            ("bad hit_prop", fake_stream, fake_base, 256, 0.5, 9, 1),
            ("bad miss_prop", fake_stream, fake_base, 256, 0.5, 2, -1),
            ("null base", fake_stream, std::ptr::null(), 256, 0.5, 2, 1),
        ] {
            stage = STAGE_NONE;
            // SAFETY: every case fails pre-CUDA argument validation without dereferencing pointers.
            let s =
                unsafe { stream_l2_window_set_raw(stream, base, bytes, ratio, hp, mp, &mut stage) };
            assert_eq!((s, stage), refused, "{name}");
        }

        // Rust-side sub-256B persist check and non-latching error mapping.
        assert_eq!(
            l2_persist_set(128).unwrap_err().status,
            STATUS_INVALID_ARGUMENT
        );
        assert!(matches!(
            l2_policy_error("l2 persist set", invalid_argument()),
            EngError::BadRequest(_)
        ));
    }
}
