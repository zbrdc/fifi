//! Shared CUDA device-presence gate and structured qualification receipts.
//!
//! Crate unit tests (`kernels::cuda::device_present`) and integration suites
//! (`tests/cuda_smoke.rs`) share this gate. Thus no test duplicates driver-probing logic
//! or panics with CUDA status 35 (`cudaErrorInsufficientDriver`) during a run without a GPU.

use std::sync::OnceLock;

use crate::EngError;

/// `cudaErrorInsufficientDriver` of `cuda_runtime_api.h` (the build image's CUDA 12.2). The
/// runtime cannot use the host's driver library. A host with no CUDA driver at all reports this
/// status from `cudaDeviceCount`.
const CUDA_ERROR_INSUFFICIENT_DRIVER: i32 = 35;

/// `cudaErrorNoDevice` of `cuda_runtime_api.h`: a usable driver with no device. The adapter already
/// maps this status to a count of zero (`native/abi.h`), so reading it here is defensive. Like
/// 35, it means "no usable CUDA driver or device".
const CUDA_ERROR_NO_DEVICE: i32 = 100;

/// The panic text of a run that demands a device on a host without one. The `assert!` of the old
/// per-file copies printed this message, kept so logs read the same.
const REQUIRE_DEVICE_MESSAGE: &str =
    "INFERENCE_CUDA_REQUIRE_DEVICE is set but no CUDA device is visible";

/// Machine-readable device-gate receipt kinds printed for qualification accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceGateReceipt {
    /// `device_present` confirmed a usable GPU and admitted the test to device execution.
    DeviceAdmitted,
    /// `device_present` skipped the test because no CUDA driver or GPU was visible.
    SkippedNoDevice,
    /// The test recorded completion after its hardware execution assertions succeeded.
    PassedWithGpu,
}

impl DeviceGateReceipt {
    /// Returns the token parsed by `scripts/qual_inventory.py`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceAdmitted => "device_admitted",
            Self::SkippedNoDevice => "skipped_no_device",
            Self::PassedWithGpu => "passed_with_gpu",
        }
    }
}

/// Formats one structured GPU device-gate receipt line for qualification logs.
pub fn format_device_gate_receipt(kind: DeviceGateReceipt, test: &str) -> String {
    format!("FIFI_DEVICE_GATE {} {test}", kind.as_str())
}

/// Records an explicit completion receipt after `test` passes its GPU assertions.
pub fn record_device_test_passed(test: &str) {
    println!(
        "{}",
        format_device_gate_receipt(DeviceGateReceipt::PassedWithGpu, test)
    );
}

#[derive(Debug, Clone, PartialEq)]
enum Presence {
    /// A device is visible. The test runs.
    Present,
    /// No driver or device exists, and none is required. The test prints SKIPPED.
    Skip,
    /// The probe failed for a reason other than a missing driver or device, or a required device is
    /// missing. The test panics with the message.
    Fail(String),
}

/// The decision of [`device_present`], pure so each branch is testable on a host without a driver.
/// A visible device gives [`Presence::Present`] whatever `required` says. Without a device
/// requirement, a count of zero skips. Without a device requirement, an error whose status means
/// "no usable CUDA driver or device" (35 and 100) also skips. With a device requirement, those
/// cases fail. Every other error fails, required or not, keeping its text. Reports whether a failed
/// CUDA device query reflects an absent driver or GPU (`35` or `100`) rather than a runtime
/// or topology failure.
pub(in crate::kernels::cuda) fn missing_device_status(
    error: &EngError,
    latched: Option<i32>,
) -> bool {
    matches!(
        status_of(error).or(latched),
        Some(CUDA_ERROR_INSUFFICIENT_DRIVER | CUDA_ERROR_NO_DEVICE)
    )
}

fn presence(count: Result<i32, EngError>, required: bool) -> Presence {
    let missing = match &count {
        Ok(visible) => *visible == 0,
        Err(error) => missing_device_status(error, None),
    };
    if missing {
        return if required {
            Presence::Fail(REQUIRE_DEVICE_MESSAGE.to_owned())
        } else {
            Presence::Skip
        };
    }
    match count {
        Ok(_) => Presence::Present,
        Err(error) => Presence::Fail(format!("CUDA device count query: {error:?}")),
    }
}

/// The runtime status of a failed count query. `EngError` has no structured status field. Thus the
/// "(status N)" suffix that `native_error` writes into every `Backend` message is the only place
/// the status survives. Other variants, and a message without the suffix, give `None`.
fn status_of(error: &EngError) -> Option<i32> {
    let EngError::Backend { message, .. } = error else {
        return None;
    };
    let (_, digits) = message.rsplit_once("(status ")?;
    digits
        .strip_suffix(')')
        .and_then(|digits| digits.parse().ok())
}

/// The count of [`super::device_count`], widened back: it returned a `usize` converted
/// from a non-negative `c_int`, so the value always fits an `i32`.
fn probe_count() -> Result<i32, EngError> {
    let count = super::device_count().map(|visible| visible as i32);
    recover_latched_status(count, super::latched_status())
}

/// A terminal backend's count refusal carries no "(status N)" suffix, so `presence` would fail it.
/// For a native failure that stored its status with the latch, this function re-emits the refusal
/// with that status. Thus the probe classifies it exactly as the first probe would: Skip on 35/100,
/// Fail on every other cause. Pure, so it is host-testable.
fn recover_latched_status(
    count: Result<i32, EngError>,
    latched: Option<i32>,
) -> Result<i32, EngError> {
    match (&count, latched) {
        (Err(error), Some(status)) if status_of(error).is_none() => Err(EngError::Backend {
            operation: super::INITIALIZE_OPERATION,
            message: format!("latched CUDA device query (status {status})"),
        }),
        _ => count,
    }
}

/// What the process's one device probe saw: the count, and the decision [`presence`]
/// made of it with `required` false (`Present` and `Skip` do not depend on `required`).
#[derive(Debug)]
struct Probed {
    /// The visible count, or `None` after a failed probe.
    visible: Option<i32>,
    /// The decision for `required` false. A cached `Skip` still fails every test of a run
    /// that sets `INFERENCE_CUDA_REQUIRE_DEVICE`.
    decision: Presence,
}

impl Probed {
    fn of(count: Result<i32, EngError>) -> Self {
        let visible = count.as_ref().copied().ok();
        Self {
            visible,
            decision: presence(count, false),
        }
    }
}

/// Caches one probe decision for a whole process. The no-driver count error latches the backend
/// TERMINAL inside `native_error`, so only the FIRST probe sees status 35. Every later
/// `device_count()` of the same process would return the terminal refusal instead. The gate
/// therefore probes once and every test shares the outcome, because device presence cannot change
/// inside a process. The production `device_count()` and its latch stay unchanged.
struct ProbeCache {
    probed: OnceLock<Probed>,
}

impl ProbeCache {
    const fn new() -> Self {
        Self {
            probed: OnceLock::new(),
        }
    }

    /// The cached decision, running `probe` only the first time.
    fn decision(&self, probe: impl FnOnce() -> Result<i32, EngError>) -> &Probed {
        self.probed.get_or_init(|| Probed::of(probe()))
    }
}

static DEVICE_PROBE: ProbeCache = ProbeCache::new();

#[cfg(test)]
fn reset_terminal_latch_before_probe() {
    // Before anything else: an earlier test's assert failure must not fail this
    // one (the unwind latched TERMINAL and left its lease reserved). The reset
    // is test-only; serving keeps the latch for the process lifetime. It does
    // NOT make multi-threaded device runs safe: keep --test-threads=1 on the
    // card — the leases and the context are still single-owner.
    super::reset_terminal_latch_for_test();
}

#[cfg(not(test))]
fn reset_terminal_latch_before_probe() {}

/// By default, a host with no driver or device skips the test. Setting
/// `INFERENCE_CUDA_REQUIRE_DEVICE` (non-empty and not "0") turns the missing device into a
/// failure. A count-query error that is not a missing driver still panics, with its text. Every
/// CUDA device test of the crate and integration tests (`tests/cuda_smoke.rs`) shares this gate.
/// The count comes from the one cached probe ([`DEVICE_PROBE`]). A second probe would see the
/// TERMINAL latch the first no-driver error set, not status 35.
pub fn device_present(test: &str) -> bool {
    reset_terminal_latch_before_probe();
    let probed = DEVICE_PROBE.decision(probe_count);
    // The count line prints for every `Ok` on record, as before the cache: a runtime
    // that reports zero devices still prints "CUDA devices visible: 0".
    if let Some(visible) = probed.visible {
        println!("CUDA devices visible: {visible}");
    }
    match &probed.decision {
        Presence::Present => {
            println!(
                "{}",
                format_device_gate_receipt(DeviceGateReceipt::DeviceAdmitted, test)
            );
            true
        }
        Presence::Skip => {
            let required = std::env::var("INFERENCE_CUDA_REQUIRE_DEVICE")
                .is_ok_and(|value| !value.is_empty() && value != "0");
            assert!(!required, "{REQUIRE_DEVICE_MESSAGE}");
            println!("SKIPPED {test}: no CUDA device");
            println!(
                "{}",
                format_device_gate_receipt(DeviceGateReceipt::SkippedNoDevice, test)
            );
            false
        }
        Presence::Fail(message) => panic!("{message}"),
    }
}

/// The pure cases of the device-presence decision. They run on any host, driver or not.
#[cfg(test)]
mod tests {
    use super::*;

    /// A `Backend` error exactly as `native_error` writes it for a failed count query.
    fn backend_error(status: i32) -> EngError {
        EngError::Backend {
            operation: "cuda initialize",
            message: format!("the runtime refused the count (status {status})"),
        }
    }

    fn query_failure(error: &EngError) -> Presence {
        Presence::Fail(format!("CUDA device count query: {error:?}"))
    }

    #[test]
    fn a_visible_device_is_present_required_or_not() {
        assert_eq!(presence(Ok(1), false), Presence::Present);
        assert_eq!(presence(Ok(1), true), Presence::Present);
    }

    #[test]
    fn zero_devices_skip_unless_a_device_is_required() {
        assert_eq!(presence(Ok(0), false), Presence::Skip);
        assert_eq!(
            presence(Ok(0), true),
            Presence::Fail(REQUIRE_DEVICE_MESSAGE.to_owned())
        );
    }

    #[test]
    fn an_insufficient_driver_skips_unless_a_device_is_required() {
        assert_eq!(presence(Err(backend_error(35)), false), Presence::Skip);
        assert_eq!(
            presence(Err(backend_error(35)), true),
            Presence::Fail(REQUIRE_DEVICE_MESSAGE.to_owned())
        );
    }

    #[test]
    fn the_no_device_status_behaves_like_an_insufficient_driver() {
        assert_eq!(presence(Err(backend_error(100)), false), Presence::Skip);
        assert_eq!(
            presence(Err(backend_error(100)), true),
            Presence::Fail(REQUIRE_DEVICE_MESSAGE.to_owned())
        );
    }

    /// An unknown runtime status, a negative adapter status and a `Backend` message with
    /// no "(status N)" suffix are all failures, with the error's text, `required` or not.
    #[test]
    fn any_other_error_fails_required_or_not() {
        let other_error = |case: i32| match case {
            0 => backend_error(999),
            1 => EngError::Backend {
                operation: "cuda adapter",
                message: "the adapter entry is missing (status -3)".to_owned(),
            },
            _ => EngError::Backend {
                operation: "cuda initialize",
                message: "the adapter could not be loaded".to_owned(),
            },
        };
        for case in 0..3 {
            let want = query_failure(&other_error(case));
            assert_eq!(presence(Err(other_error(case)), false), want.clone());
            assert_eq!(presence(Err(other_error(case)), true), want);
        }
    }

    /// The probe runs once and every call shares its decision:
    /// the later probes would answer differently, but the cache never runs them, and a
    /// fresh cache probes again on its own.
    #[test]
    fn the_probe_runs_once_and_every_call_shares_its_decision() {
        use std::cell::Cell;
        let cache = ProbeCache::new();
        let calls = Cell::new(0);
        let run = |calls: &Cell<i32>| {
            calls.set(calls.get() + 1);
        };
        let first = cache.decision(|| {
            run(&calls);
            Err(backend_error(35))
        });
        assert_eq!(first.visible, None);
        assert_eq!(first.decision, Presence::Skip);
        for _ in 0..3 {
            let again = cache.decision(|| {
                run(&calls);
                Ok(1)
            });
            assert_eq!(again.visible, None, "the cached outcome of the first probe");
            assert_eq!(again.decision, Presence::Skip);
        }
        assert_eq!(calls.get(), 1, "the probe ran once across several calls");
        let second = ProbeCache::new();
        assert_eq!(second.decision(|| Ok(1)).visible, Some(1));
        assert_eq!(
            second.decision(|| Err(backend_error(35))).decision,
            Presence::Present
        );
    }

    /// An already-terminal backend's status-less refusal is classified by the cause that
    /// latched it: 35/100 skip like the first probe, any other cause (or none) fails.
    #[test]
    fn a_latched_terminal_refusal_is_classified_by_its_stored_cause() {
        let terminal_refusal = || EngError::Backend {
            operation: "execute",
            message: "CUDA backend is terminal after an earlier native failure".to_owned(),
        };
        for status in [35, 100] {
            assert_eq!(
                presence(
                    recover_latched_status(Err(terminal_refusal()), Some(status)),
                    false
                ),
                Presence::Skip
            );
            assert_eq!(
                presence(
                    recover_latched_status(Err(terminal_refusal()), Some(status)),
                    true
                ),
                Presence::Fail(REQUIRE_DEVICE_MESSAGE.to_owned())
            );
        }
        for status in [999, -3, 2] {
            let recovered = recover_latched_status(Err(terminal_refusal()), Some(status));
            assert!(matches!(presence(recovered, false), Presence::Fail(_)));
        }
        // No stored cause (a panic-latch) stays a failure.
        let recovered = recover_latched_status(Err(terminal_refusal()), None);
        assert!(matches!(presence(recovered, false), Presence::Fail(_)));
        // A result that already carries a status, or a visible count, is untouched.
        let untouched = recover_latched_status(Err(backend_error(35)), Some(999));
        assert_eq!(presence(untouched, false), Presence::Skip);
        assert_eq!(
            presence(recover_latched_status(Ok(1), Some(35)), false),
            Presence::Present
        );
    }

    #[test]
    fn device_gate_receipt_lines_match_inventory_parser_contract() {
        assert_eq!(
            format_device_gate_receipt(DeviceGateReceipt::DeviceAdmitted, "smoke::test_a"),
            "FIFI_DEVICE_GATE device_admitted smoke::test_a"
        );
        assert_eq!(
            format_device_gate_receipt(DeviceGateReceipt::SkippedNoDevice, "smoke::test_b"),
            "FIFI_DEVICE_GATE skipped_no_device smoke::test_b"
        );
        assert_eq!(
            format_device_gate_receipt(DeviceGateReceipt::PassedWithGpu, "smoke::test_c"),
            "FIFI_DEVICE_GATE passed_with_gpu smoke::test_c"
        );
    }
}
