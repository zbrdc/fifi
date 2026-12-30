//! Load policy of the CUDA model loads on an integrated GPU: the qwen36
//! projector and the Inkling-2 GGUF loader share it.
//!
//! On a Jetson, the device memory is system RAM. `cudaMemGetInfo` counts the page cache as free,
//! yet the allocator must reclaim that cache while allocating. A warm cache of a 20 GiB checkpoint
//! made a whole-model load fail once in two runs on the Xavier (`cuda allocate: out of memory`). A
//! discrete GPU has its own memory, so none of this applies to it.
//!
//! An integrated device therefore gets four rules:
//! 1. Evict the model file before admission, and again after the scale scan. The scan reads every
//!    Q6_K and Q8_0 tensor and refills the cache.
//! 2. Drop each tensor's pages right after its upload, even without a caller-passed file. A
//!    caller-passed file wins, so its choice and failures stay visible.
//! 3. Retry one tensor's upload at most [`OOM_RETRIES`] times after a device out-of-memory. Evict
//!    the file and pause before each retry.
//! 4. Do nothing else: no thread, no timer, and no native call besides `posix_fadvise` plus
//!    `madvise(MADV_DONTNEED)` for a mapped checkpoint.
//!
//! A discrete GPU keeps the caller's options and never retries.
//!
//! The device class selects the rule set (`for_device`), except for an Inkling-2 switch left to the
//! load (unset or `auto`, the row's default). In that case, the host selects the rule set
//! ([`LoadRequirement`]). The discrete rules apply while the stock procedure's peak fits
//! `HostFacts::window` (the budget less the other engines' promises). That peak sums the uploaded
//! device bytes, the file's pages, and the tier's reserve. Otherwise, the integrated rules apply.
//! Under the switch ([`LoadMode`], [`decide`]), `0` selects the stock procedure and `1` selects the
//! device class rules. The rule reads figures their owners already hold and keeps none of its own.
//! A load that cannot read them takes the integrated rules and says so.
//!
//! The Inkling-2 loader reads its checkpoint through a whole-file mapping. `posix_fadvise` leaves a
//! mapped page in place. For a mapped checkpoint, rule 2 therefore unmaps the range first,
//! after the synchronous upload that read it returned. That is the order of the load. Because the
//! mapping is read-only and shared, a reader of the range re-faults the file's bytes, not zeros. On
//! the 30.26 GiB Xavier, a measured load kept 12 to 13 GiB of mapped file pages beside 17 to 19 GiB
//! of device copies. That load was refused once in two.
//!
//! Ownership of a retried attempt: the loader allocates a tensor's device buffer once, before any
//! read of that tensor. Thus the out-of-memory happens at the start of the upload. The failed
//! attempt's `DeviceBuffer` drops on the error path, which frees it and decrements `LIVE_BYTES`
//! back. The native allocation leaves nothing on failure. The weights under construction hold only
//! completed tensors. Only `MemoryPlan` errors of the allocate stage are retried. A `Backend` error
//! is terminal or a caller fault and is never retried.

use std::{cell::Cell, fs::File, time::Duration};

use super::drop_page_cache;
use crate::EngError;

/// Device out-of-memory retries per tensor on an integrated GPU. Warm/keep failed once in two
/// Xavier loads, and the rerun passed. The failing request was one tensor while about 17 GiB of
/// cache was reclaimable, so the cause is a race with reclaim. After the whole-file eviction, one
/// retry is the expected recovery, and the second covers a race with other files' cache. More
/// retries mostly hide real exhaustion. The budget is per tensor, not per load.
pub(crate) const OOM_RETRIES: u32 = 2;
/// Pause before a retry: a fraction of one tensor's upload time (0.2 to 0.6
/// GiB/s on the Xavier), enough for reclaim to make progress.
pub(crate) const OOM_RETRY_PAUSE: Duration = Duration::from_millis(100);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LoadPolicy {
    /// Evict the whole model file before admission and after the scale scan.
    pub(crate) evict_file: bool,
    /// Drop each tensor's pages after its upload even without a caller-passed file.
    pub(crate) drop_each_tensor: bool,
    pub(crate) oom_retries: u32,
    pub(crate) retry_pause: Duration,
}

impl LoadPolicy {
    pub(crate) const DISCRETE: Self = Self {
        evict_file: false,
        drop_each_tensor: false,
        oom_retries: 0,
        retry_pause: Duration::ZERO,
    };
    pub(crate) const INTEGRATED: Self = Self {
        evict_file: true,
        drop_each_tensor: true,
        oom_retries: OOM_RETRIES,
        retry_pause: OOM_RETRY_PAUSE,
    };

    pub(crate) fn for_device(integrated: bool) -> Self {
        if integrated {
            Self::INTEGRATED
        } else {
            Self::DISCRETE
        }
    }

    /// The rules' name as the loads print and record it.
    pub(crate) fn name(self) -> &'static str {
        if self == Self::DISCRETE {
            "discrete"
        } else {
            "integrated"
        }
    }

    pub(crate) fn drop_file<'a>(
        &self,
        own: &'a File,
        requested: Option<&'a File>,
    ) -> Option<&'a File> {
        requested.or_else(|| self.drop_each_tensor.then_some(own))
    }
}

/// What the two load procedures keep in the unified memory of an integrated device, and the bytes
/// they are chosen against. Every figure comes from its existing authority. The loader supplies the
/// plan's bytes, the expert tier supplies the reserve, and `HostFacts` supplies what a plan may
/// spend. Every admission refuses against that reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LoadRequirement {
    /// Device bytes the stock plan uploads: every expert layer's bytes inside the expert budget.
    pub(crate) planned_device_bytes: u64,
    /// Bytes of the mapped file: what the stock procedure leaves in the page cache after every
    /// tensor is read (`posix_fadvise` leaves a mapped page in place).
    pub(crate) file_bytes: u64,
    /// Bytes later allocations need after the load finishes (the expert tier's device headroom).
    pub(crate) reserve_bytes: u64,
    /// What a plan may spend on this host (`HostFacts::spare`). That figure is `MemAvailable` above
    /// the OS floor, less the other live engines' promises inside their load window. Every
    /// admission refuses against it, and logs print it beside the window with the selection.
    pub(crate) host_spare: u64,
    /// The host's memory at the load (`HostFacts::window`), equal to the budget less the other
    /// engines' promises. While those promises fit the spare, this equals the spare plus the bytes
    /// the floor keeps from a plan. Otherwise, it is less. The stock procedure keeps every file
    /// page it reads beside the uploaded copies until reclaim takes the pages. On the unified pool,
    /// the pages and the copies share one memory, so its peak is measured against the whole pool.
    /// An AGX Xavier sweep tested three files across natural points up to 70 % of the device total.
    /// Three of its cells were re-run under this rule. In the seven cell runs where this peak fit
    /// the window, every stock load succeeded on its first attempt with every layer full. However,
    /// four of those seven runs spent the reserve (one in the sweep and the three re-runs).
    /// Where the peak did not fit, no run kept the reserve. There, four runs were refused, and two
    /// ended with fewer layers (four counting the two 60 % cells run later under this rule). Seven
    /// runs kept every layer full beside a spent reserve.
    pub(crate) host_window: u64,
}

impl LoadRequirement {
    /// The stock procedure's peak in the unified pool: the device copies beside the file's pages,
    /// with the reserve kept. Returns `None` for a sum beyond `u64` (it does not fit).
    pub(crate) fn stock_peak_bytes(&self) -> Option<u64> {
        self.planned_device_bytes
            .checked_add(self.file_bytes)?
            .checked_add(self.reserve_bytes)
    }

    /// The rules of an integrated device for this load. While the stock peak fits the host's memory
    /// at the load, the discrete rules apply (those of every load before the policy was shared).
    /// Else the integrated rules apply. This chooses between two procedures and admits nothing. The
    /// load's own checks still refuse what does not fit.
    pub(crate) fn select(&self) -> LoadPolicy {
        if self
            .stock_peak_bytes()
            .is_some_and(|peak| peak <= self.host_window)
        {
            LoadPolicy::DISCRETE
        } else {
            LoadPolicy::INTEGRATED
        }
    }

    /// The line that records a selection made from these figures. It lists the load's rules
    /// and their cause, the host's own selection, and then the figures. `label` names the load.
    pub(crate) fn selection_line(&self, label: &str, chosen: LoadPolicy, source: &str) -> String {
        format!(
            "{}: {} rules by {}; the host selects the {} rules; stock peak {} bytes (expert plan \
             {}, file {}, reserve {}) against a host window of {} bytes (a host spare of {} bytes)",
            label,
            chosen.name(),
            source,
            self.select().name(),
            self.stock_peak_bytes()
                .map_or_else(|| "beyond u64".to_owned(), |peak| peak.to_string()),
            self.planned_device_bytes,
            self.file_bytes,
            self.reserve_bytes,
            self.host_window,
            self.host_spare,
        )
    }
}

/// What the Inkling-2 switch asks of a load, as its row resolves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoadMode {
    /// `0`: the stock procedure, the rollback control.
    Stock,
    /// `1`: the rules of the device class, by the switch.
    Forced,
    /// The unset name or `auto`: on an integrated device the host's figures choose.
    Auto,
}

impl LoadMode {
    /// The mode of a switch row's value ([`crate::family::switch_table`]): `None` is the row's
    /// `auto` default.
    pub(crate) fn of_value(value: Option<bool>) -> Self {
        match value {
            None => Self::Auto,
            Some(true) => Self::Forced,
            Some(false) => Self::Stock,
        }
    }
}

/// The rules of an integrated device for a load that records its choice. A stock load asks nothing
/// and prints nothing. On a discrete device, every mode runs the discrete rules and prints nothing
/// (`integrated` is the only question asked). On an integrated device, the function reads the
/// host's pair (`host`: [`LoadRequirement::host_spare`] and [`LoadRequirement::host_window`]). It
/// builds the rule's figures from that pair via `requirement`, which reads the device's reserve. It
/// records the host's own selection beside the rules taken. A forced load takes the rules of the
/// device class whatever the host selects. A load that cannot read the host's figures takes the
/// integrated rules and says so, whichever mode asked. In the sweep, those rules never did worse
/// than the stock procedure. Without the host's figures, nothing shows that the stock procedure
/// fits. A `requirement` error propagates because the reserve is the device's own figure and an
/// unreadable reserve ends the load.
pub(crate) fn decide(
    mode: LoadMode,
    label: &str,
    integrated: impl FnOnce() -> Result<bool, EngError>,
    host: impl FnOnce() -> Result<(u64, u64), EngError>,
    requirement: impl FnOnce(u64, u64) -> Result<LoadRequirement, EngError>,
) -> Result<(LoadPolicy, Vec<String>), EngError> {
    if mode == LoadMode::Stock {
        return Ok((LoadPolicy::DISCRETE, Vec::new()));
    }
    if !integrated()? {
        return Ok((LoadPolicy::DISCRETE, Vec::new()));
    }
    let forced = mode == LoadMode::Forced;
    let (policy, line) = match host() {
        Ok((host_spare, host_window)) => {
            let figures = requirement(host_spare, host_window)?;
            let source = if forced { "the switch" } else { "the host" };
            let policy = if forced {
                LoadPolicy::INTEGRATED
            } else {
                figures.select()
            };
            (policy, figures.selection_line(label, policy, source))
        }
        Err(error) => {
            let kept = if forced {
                "the switch's integrated rules stay"
            } else {
                "taking the integrated rules"
            };
            (
                LoadPolicy::INTEGRATED,
                format!("{label}: the host's figures are unreadable ({error:?}); {kept}"),
            )
        }
    };
    Ok((policy, vec![line]))
}

/// Returns `true` for a non-terminal device out-of-memory failure from the
/// allocate stage. Accepts the optional trailing byte-count suffix added by
/// `named_allocation`. Rejects host chunk failures, size refusals, admission
/// errors, and `Backend` errors.
pub(crate) fn is_device_out_of_memory(error: &EngError) -> bool {
    let EngError::MemoryPlan(text) = error else {
        return false;
    };
    let Some(rest) = text.strip_prefix("cuda allocate: ") else {
        return false;
    };
    let head = match rest.rsplit_once("; ") {
        Some((head, tail))
            if tail.strip_suffix(" bytes requested").is_some_and(|digits| {
                !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
            }) =>
        {
            head
        }
        _ => rest,
    };
    head.ends_with("(status 2)")
}

/// Drops every cached page of `file` (`posix_fadvise` with length 0 reaches
/// the end of the file).
pub(crate) fn evict_model(file: &File) -> Result<(), EngError> {
    drop_page_cache(file, 0, 0)
}

/// Drops the cached pages of every file of the checkpoint (one file, or each shard of a
/// split set), then waits `pause`.
pub(crate) fn recover_files(files: &[File], pause: Duration) -> Result<(), EngError> {
    for file in files {
        evict_model(file)?;
    }
    std::thread::sleep(pause);
    Ok(())
}

pub(crate) fn retry_on_oom<T>(
    policy: &LoadPolicy,
    retries: &Cell<u32>,
    mut attempt: impl FnMut() -> Result<T, EngError>,
    mut between: impl FnMut() -> Result<(), EngError>,
) -> Result<T, EngError> {
    let mut used = 0;
    loop {
        match attempt() {
            Err(error) if used < policy.oom_retries && is_device_out_of_memory(&error) => {
                between()?;
                used += 1;
                retries.set(retries.get() + 1);
            }
            outcome => return outcome,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{fs, io::Write, path::Path, process::Command};

    use super::*;

    const OUT_OF_MEMORY: &str = "cuda allocate: out of memory (status 2)";

    fn out_of_memory() -> EngError {
        EngError::MemoryPlan(OUT_OF_MEMORY.into())
    }

    fn backend(operation: &'static str) -> EngError {
        EngError::Backend {
            operation,
            message: "test".into(),
        }
    }

    /// Bytes of `path` in the page cache (`fincore`), or `None` when the tool fails.
    pub(crate) fn resident_bytes(path: &Path) -> Option<u64> {
        let output = Command::new("fincore")
            .args(["--bytes", "--noheadings", "--output", "RES,SIZE"])
            .arg(path)
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8(output.stdout).ok()?;
        text.split_whitespace().next()?.parse().ok()
    }

    /// True when the job demands its probes (`INFERENCE_CUDA_REQUIRE_DEVICE`, the convention of
    /// the device tests): then a test that cannot observe the page cache fails instead of skipping.
    pub(crate) fn page_cache_probe_required() -> bool {
        std::env::var("INFERENCE_CUDA_REQUIRE_DEVICE")
            .is_ok_and(|value| !value.is_empty() && value != "0")
    }

    #[test]
    fn the_policy_follows_the_integrated_attribute() {
        assert_eq!(LoadPolicy::for_device(true), LoadPolicy::INTEGRATED);
        assert_eq!(LoadPolicy::for_device(false), LoadPolicy::DISCRETE);
        let integrated = LoadPolicy::INTEGRATED;
        assert!(integrated.evict_file && integrated.drop_each_tensor);
        assert_eq!(integrated.oom_retries, 2);
        assert_eq!(integrated.retry_pause, Duration::from_millis(100));
        let discrete = LoadPolicy::DISCRETE;
        assert!(!discrete.evict_file && !discrete.drop_each_tensor);
        assert_eq!(discrete.oom_retries, 0);
        assert_eq!(discrete.retry_pause, Duration::ZERO);
    }

    #[test]
    fn the_callers_file_wins_and_an_integrated_policy_fills_a_missing_one() {
        let own = File::open("/dev/null").expect("open own");
        let theirs = File::open("/dev/null").expect("open theirs");
        let pick = |policy: LoadPolicy, requested: Option<&File>| {
            policy.drop_file(&own, requested).map(std::ptr::from_ref)
        };
        let own_ptr = Some(std::ptr::from_ref(&own));
        let their_ptr = Some(std::ptr::from_ref(&theirs));
        assert_eq!(pick(LoadPolicy::INTEGRATED, Some(&theirs)), their_ptr);
        assert_eq!(pick(LoadPolicy::INTEGRATED, None), own_ptr);
        assert_eq!(pick(LoadPolicy::DISCRETE, Some(&theirs)), their_ptr);
        assert_eq!(pick(LoadPolicy::DISCRETE, None), None);
    }

    #[test]
    fn only_a_device_allocation_failure_is_retriable() {
        let cases = [
            (out_of_memory(), true),
            (
                EngError::MemoryPlan(
                    "cuda allocate: out of memory (status 2); 26366754816 bytes requested".into(),
                ),
                true,
            ),
            (
                EngError::MemoryPlan(
                    "cuda allocate: out of memory (status 2); 0 bytes requested".into(),
                ),
                true,
            ),
            (
                EngError::MemoryPlan(
                    "cuda allocate: other (status 1); 26366754816 bytes requested".into(),
                ),
                false,
            ),
            (
                EngError::MemoryPlan(
                    "cuda allocate: out of memory (status 2); abc bytes requested".into(),
                ),
                false,
            ),
            (
                EngError::MemoryPlan(
                    "cuda allocate: out of memory (status 2);  bytes requested".into(),
                ),
                false,
            ),
            (
                EngError::MemoryPlan(
                    "cuda allocate: out of memory (status 2); 123 bytes requested extra".into(),
                ),
                false,
            ),
            (
                EngError::MemoryPlan("cuda allocate: out of memory (status 2); 123".into()),
                false,
            ),
            (
                EngError::MemoryPlan(
                    "cuda allocate: host source chunk of tensor w: memory allocation of 8 bytes failed"
                        .into(),
                ),
                false,
            ),
            (
                EngError::MemoryPlan(
                    "cuda allocate: host source chunk of tensor w: memory allocation of 8 bytes failed; 8 bytes requested"
                        .into(),
                ),
                false,
            ),
            (
                EngError::MemoryPlan("cuda allocate: tensor w does not fit".into()),
                false,
            ),
            (
                EngError::MemoryPlan("cuda admission: need 5 bytes, 4 free".into()),
                false,
            ),
            (backend("execute"), false),
            (backend("cuda copy"), false),
            (EngError::BadRequest("cuda allocate: x (status 2)".into()), false),
        ];
        for (error, expected) in cases {
            assert_eq!(is_device_out_of_memory(&error), expected, "{error:?}");
        }
    }

    #[test]
    fn a_persistent_out_of_memory_is_attempted_retries_plus_one_times() {
        let retries = Cell::new(0);
        let (mut attempts, mut betweens) = (0, 0);
        let outcome: Result<u32, EngError> = retry_on_oom(
            &LoadPolicy::INTEGRATED,
            &retries,
            || {
                attempts += 1;
                Err(out_of_memory())
            },
            || {
                betweens += 1;
                Ok(())
            },
        );
        assert_eq!(outcome, Err(out_of_memory()));
        assert_eq!((attempts, betweens, retries.get()), (3, 2, 2));
    }

    #[test]
    fn a_retry_that_succeeds_returns_its_value_after_one_recovery() {
        let retries = Cell::new(0);
        let (mut attempts, mut betweens) = (0, 0);
        let outcome = retry_on_oom(
            &LoadPolicy::INTEGRATED,
            &retries,
            || {
                attempts += 1;
                if attempts == 1 {
                    Err(out_of_memory())
                } else {
                    Ok(7)
                }
            },
            || {
                betweens += 1;
                Ok(())
            },
        );
        assert_eq!(outcome, Ok(7));
        assert_eq!((attempts, betweens, retries.get()), (2, 1, 1));
    }

    #[test]
    fn other_errors_and_a_discrete_policy_are_never_retried() {
        let cases: [(LoadPolicy, fn() -> EngError); 3] = [
            (LoadPolicy::INTEGRATED, || backend("execute")),
            (LoadPolicy::INTEGRATED, || backend("cuda copy")),
            (LoadPolicy::DISCRETE, out_of_memory),
        ];
        for (policy, make_error) in cases {
            let retries = Cell::new(0);
            let (mut attempts, mut betweens) = (0, 0);
            let outcome: Result<u32, EngError> = retry_on_oom(
                &policy,
                &retries,
                || {
                    attempts += 1;
                    Err(make_error())
                },
                || {
                    betweens += 1;
                    Ok(())
                },
            );
            assert_eq!(outcome, Err(make_error()));
            assert_eq!((attempts, betweens, retries.get()), (1, 0, 0));
        }
    }

    #[test]
    fn a_failing_recovery_ends_the_retry_with_its_error() {
        let retries = Cell::new(0);
        let mut attempts = 0;
        let outcome: Result<u32, EngError> = retry_on_oom(
            &LoadPolicy::INTEGRATED,
            &retries,
            || {
                attempts += 1;
                Err(out_of_memory())
            },
            || Err(backend("cuda adapter")),
        );
        assert_eq!(outcome, Err(backend("cuda adapter")));
        assert_eq!((attempts, retries.get()), (1, 0));
    }

    #[test]
    fn evict_model_drops_every_page_of_the_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("evict.bin");
        let mut file = File::create(&path).expect("create");
        file.write_all(&vec![0x5a; 1 << 20]).expect("write");
        file.sync_all().expect("sync");
        let file = File::open(&path).expect("open");
        // Control: the raw call must evict on this filesystem, else the test
        // cannot tell a no-op from a working eviction (tmpfs keeps its pages).
        fs::read(&path).expect("warm");
        if resident_bytes(&path).is_none_or(|bytes| bytes == 0) {
            assert!(
                !page_cache_probe_required(),
                "evict_model_drops_every_page_of_the_file: fincore must show the file cached here"
            );
            println!(
                "SKIPPED evict_model_drops_every_page_of_the_file: fincore shows no cached pages"
            );
            return;
        }
        drop_page_cache(&file, 0, 0).expect("control drop");
        if resident_bytes(&path) != Some(0) {
            assert!(
                !page_cache_probe_required(),
                "evict_model_drops_every_page_of_the_file: the control drop must evict here"
            );
            println!(
                "SKIPPED evict_model_drops_every_page_of_the_file: the filesystem keeps its pages"
            );
            return;
        }
        fs::read(&path).expect("warm again");
        assert!(resident_bytes(&path).is_some_and(|bytes| bytes > 0));
        evict_model(&file).expect("evict");
        assert_eq!(resident_bytes(&path), Some(0));
    }

    #[test]
    fn the_stock_rules_hold_while_their_peak_fits_the_host_s_memory_at_the_load() {
        const GIB: u64 = 1 << 30;
        // IQ3_S at its natural point on the 30.26 GiB qualification board: the peak is above the
        // spare (the sweep's stock load was clean there) and inside the window.
        let iq3_s = LoadRequirement {
            planned_device_bytes: 9 * GIB,
            file_bytes: 11 * GIB,
            reserve_bytes: 3 * GIB,
            host_spare: 18 * GIB,
            host_window: 23 * GIB,
        };
        assert_eq!(iq3_s.stock_peak_bytes(), Some(23 * GIB));
        assert_eq!(iq3_s.select(), LoadPolicy::DISCRETE);
        let q4_k_xl = LoadRequirement {
            planned_device_bytes: 15 * GIB,
            file_bytes: 16 * GIB,
            ..iq3_s
        };
        assert_eq!(q4_k_xl.select(), LoadPolicy::INTEGRATED);
        // The rule reads what the host has, not the device's total: the same load under less
        // moves across. One GiB less than the peak is a cell past the boundary: the copies and
        // the pages would fit the load's memory, the reserve is the part that does not.
        let pressured = LoadRequirement {
            host_spare: 17 * GIB,
            host_window: 22 * GIB,
            ..iq3_s
        };
        assert_eq!(pressured.select(), LoadPolicy::INTEGRATED);
    }

    #[test]
    fn the_names_and_the_line_of_a_selection() {
        assert_eq!(LoadPolicy::DISCRETE.name(), "discrete");
        assert_eq!(LoadPolicy::INTEGRATED.name(), "integrated");
        let figures = LoadRequirement {
            planned_device_bytes: 4,
            file_bytes: 5,
            reserve_bytes: 1,
            host_spare: 9,
            host_window: 10,
        };
        assert_eq!(
            figures.selection_line("a load", LoadPolicy::DISCRETE, "the host"),
            "a load: discrete rules by the host; the host selects the discrete rules; stock peak 10 \
             bytes (expert plan 4, file 5, reserve 1) against a host window of 10 bytes \
             (a host spare of 9 bytes)"
        );
    }

    #[test]
    fn a_peak_at_the_host_s_memory_at_the_load_fits_and_one_beyond_u64_does_not() {
        let exact = LoadRequirement {
            planned_device_bytes: 4,
            file_bytes: 5,
            reserve_bytes: 1,
            host_spare: 9,
            host_window: 10,
        };
        assert_eq!(exact.stock_peak_bytes(), Some(10));
        assert_eq!(exact.select(), LoadPolicy::DISCRETE);
        let over = LoadRequirement {
            host_window: 9,
            ..exact
        };
        assert_eq!(over.select(), LoadPolicy::INTEGRATED);
        let beyond = LoadRequirement {
            planned_device_bytes: u64::MAX,
            file_bytes: u64::MAX,
            reserve_bytes: u64::MAX,
            host_spare: u64::MAX,
            host_window: u64::MAX,
        };
        assert_eq!(beyond.stock_peak_bytes(), None);
        assert_eq!(beyond.select(), LoadPolicy::INTEGRATED);
        assert_eq!(
            beyond.selection_line("load", LoadPolicy::INTEGRATED, "the switch"),
            "load: integrated rules by the switch; the host selects the integrated rules; stock peak \
             beyond u64 bytes (expert plan 18446744073709551615, file 18446744073709551615, \
             reserve 18446744073709551615) against a host window of 18446744073709551615 bytes \
             (a host spare of 18446744073709551615 bytes)"
        );
    }

    #[test]
    fn a_switch_row_answers_its_mode() {
        // The row answers None for the name unset, `auto` or another value, Some(false) for
        // `0`, and Some(true) for `1`.
        assert_eq!(LoadMode::of_value(None), LoadMode::Auto);
        assert_eq!(LoadMode::of_value(Some(false)), LoadMode::Stock);
        assert_eq!(LoadMode::of_value(Some(true)), LoadMode::Forced);
    }

    /// One load's rules, lines and the questions it asked: the device class, the host, the rule's
    /// figures from a peak of 23 GiB (expert plan 9, file 11, reserve 3).
    fn run(
        mode: LoadMode,
        integrated: bool,
        host: Result<(u64, u64), EngError>,
    ) -> (LoadPolicy, Vec<String>, [u32; 3]) {
        let gib = 1u64 << 30;
        let reads = Cell::new([0u32; 3]);
        let asked = |index: usize| {
            let mut counts = reads.get();
            counts[index] += 1;
            reads.set(counts);
        };
        let (policy, lines) = decide(
            mode,
            "a load",
            || {
                asked(0);
                Ok(integrated)
            },
            || {
                asked(1);
                host
            },
            |host_spare, host_window| {
                asked(2);
                Ok(LoadRequirement {
                    planned_device_bytes: 9 * gib,
                    file_bytes: 11 * gib,
                    reserve_bytes: 3 * gib,
                    host_spare,
                    host_window,
                })
            },
        )
        .unwrap();
        (policy, lines, reads.get())
    }

    #[test]
    fn the_switch_value_the_device_class_and_the_host_decide_the_rules() {
        let gib = 1u64 << 30;
        let fits = || Ok((18 * gib, 23 * gib));
        let tight = || Ok((17 * gib, 22 * gib));
        let unreadable = || Err(EngError::MemoryPlan("unreadable host".into()));

        // `0`: the stock procedure, whatever the device and the host; nothing is asked.
        for integrated in [true, false] {
            let (policy, lines, reads) = run(LoadMode::Stock, integrated, unreadable());
            assert_eq!(
                (policy, lines.is_empty(), reads),
                (LoadPolicy::DISCRETE, true, [0, 0, 0])
            );
        }
        // unset, `auto` or `1` on a discrete device: the discrete rules; only the class is asked.
        for mode in [LoadMode::Auto, LoadMode::Forced] {
            let (policy, lines, reads) = run(mode, false, unreadable());
            assert_eq!(
                (policy, lines.is_empty(), reads),
                (LoadPolicy::DISCRETE, true, [1, 0, 0]),
                "{mode:?}"
            );
        }
        // `auto` on an integrated device: the host's selection, recorded as the host's.
        let (policy, lines, reads) = run(LoadMode::Auto, true, fits());
        assert_eq!((policy, reads), (LoadPolicy::DISCRETE, [1, 1, 1]));
        assert_eq!(
            lines[0],
            "a load: discrete rules by the host; the host selects the discrete rules; stock peak \
             24696061952 bytes (expert plan 9663676416, file 11811160064, reserve 3221225472) \
             against a host window of 24696061952 bytes (a host spare of 19327352832 bytes)"
        );
        let (policy, lines, reads) = run(LoadMode::Auto, true, tight());
        assert_eq!((policy, reads), (LoadPolicy::INTEGRATED, [1, 1, 1]));
        assert_eq!(
            lines[0],
            "a load: integrated rules by the host; the host selects the integrated rules; stock \
             peak 24696061952 bytes (expert plan 9663676416, file 11811160064, reserve \
             3221225472) against a host window of 23622320128 bytes (a host spare of \
             18253611008 bytes)"
        );
        // `1` on an integrated device: the switch's rules; the host's own selection recorded.
        let (policy, lines, reads) = run(LoadMode::Forced, true, fits());
        assert_eq!(
            (policy, reads),
            (LoadPolicy::INTEGRATED, [1, 1, 1]),
            "forced where the host keeps the stock procedure"
        );
        assert_eq!(
            lines[0],
            "a load: integrated rules by the switch; the host selects the discrete rules; stock \
             peak 24696061952 bytes (expert plan 9663676416, file 11811160064, reserve \
             3221225472) against a host window of 24696061952 bytes (a host spare of \
             19327352832 bytes)"
        );
        let (_, lines, _) = run(LoadMode::Forced, true, tight());
        assert_eq!(
            lines[0],
            "a load: integrated rules by the switch; the host selects the integrated rules; stock \
             peak 24696061952 bytes (expert plan 9663676416, file 11811160064, reserve \
             3221225472) against a host window of 23622320128 bytes (a host spare of \
             18253611008 bytes)"
        );
        // An unreadable host: the integrated rules; the rule's figures are not built.
        let (policy, lines, reads) = run(LoadMode::Auto, true, unreadable());
        assert_eq!((policy, reads), (LoadPolicy::INTEGRATED, [1, 1, 0]));
        assert_eq!(
            lines,
            [
                "a load: the host's figures are unreadable (MemoryPlan(\"unreadable host\")); taking \
              the integrated rules"
            ]
        );
        let (policy, lines, reads) = run(LoadMode::Forced, true, unreadable());
        assert_eq!((policy, reads), (LoadPolicy::INTEGRATED, [1, 1, 0]));
        assert_eq!(
            lines,
            [
                "a load: the host's figures are unreadable (MemoryPlan(\"unreadable host\")); the \
              switch's integrated rules stay"
            ]
        );
    }

    #[test]
    fn a_failing_question_ends_the_choice_with_its_error() {
        fn refuse<T>() -> Result<T, EngError> {
            Err(EngError::MemoryPlan("refused".into()))
        }
        let refused = Err(EngError::MemoryPlan("refused".into()));
        let host_reads = Cell::new(0u32);
        let outcome = decide(
            LoadMode::Auto,
            "a load",
            refuse::<bool>,
            || {
                host_reads.set(host_reads.get() + 1);
                Ok((1, 2))
            },
            |_, _| {
                Ok(LoadRequirement {
                    planned_device_bytes: 1,
                    file_bytes: 1,
                    reserve_bytes: 1,
                    host_spare: 1,
                    host_window: 2,
                })
            },
        );
        assert_eq!(outcome, refused);
        assert_eq!(
            host_reads.get(),
            0,
            "the host is not asked after a refused class"
        );
        let outcome = decide(
            LoadMode::Auto,
            "a load",
            || Ok(true),
            || Ok((1, 2)),
            |_, _| refuse::<LoadRequirement>(),
        );
        assert_eq!(outcome, refused);
    }
}
