//! This module holds hardware fact descriptors (`HardwareFacts`, `DeviceFacts`,
//! `MemoryTopology`), the sysfs PCIe link helper, and the shared decode attention split sizing and
//! prefix identity helpers.

/// Per-device facts of one accelerator card.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct DeviceFacts {
    pub(crate) vram_free_bytes: u64,
    pub(crate) vram_total_bytes: u64,
    pub(crate) sm_count: u32,
    pub(crate) compute_capability: (u32, u32),
    /// This field holds the PCIe link (generation, width). The value is (0, 0)
    /// for a sysfs that does not say.
    pub(crate) pcie_link: (u32, u32),
}

/// The host's memory topology: CPU-only, discrete accelerator cards, or
/// one unified memory pool. The unified form leaves room for the MLX
/// budget object without merging it here.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum MemoryTopology {
    // The CUDA start only ever builds the Discrete form; the other two
    // are exercised by tests until an MLX start constructs Unified.
    #[allow(dead_code)]
    CpuOnly { host_budget_bytes: u64 },
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "hardware fact descriptors retained for CUDA device reporting and tests"
        )
    )]
    Discrete {
        host_budget_bytes: u64,
        devices: Vec<DeviceFacts>,
    },
    #[allow(dead_code)]
    Unified {
        pool_bytes: u64,
        working_set_limit_bytes: Option<u64>,
    },
}

/// One hardware fact set, probed once at load.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HardwareFacts {
    pub(crate) topology: MemoryTopology,
    pub(crate) cpu_threads: u32,
    pub(crate) cpu_isa: String,
    /// This field holds a short random-read probe of the pack file. The value
    /// is bytes per second at queue depth 1 and 16, or `None` until a decision
    /// needs the figure.
    pub(crate) drive: Option<(u64, u64)>,
}

impl HardwareFacts {
    /// Returns the PCIe link of a device from sysfs. The function takes a
    /// validated PCI bus id ("0000:01:00.0") and the sysfs root, so a test can
    /// inject one. Generation comes from `max_link_speed` — a card idles at
    /// Gen1 (ASPM), so the current speed understates the link. Width is the
    /// current width. An unreadable sysfs is (0, 0), a fact like any other.
    pub(crate) fn pcie_link_of(bus_id: &str, sysfs_root: &std::path::Path) -> (u32, u32) {
        super::probe::pcie_max_link_of(bus_id, sysfs_root)
    }
}

/// The multiprocessor count the decode attention split counts were measured on (an RTX 3090).
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "only the CUDA starts size their attention splits")
)]
pub(crate) const SPLIT_TUNED_SM_COUNT: u32 = 82;

/// The kernels' ceiling on the splits of one attention kernel invocation.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "only the CUDA starts size their attention splits")
)]
pub(crate) const SPLIT_CEILING: usize = 128;

/// Returns the splits of a decode attention kernel invocation on a device of `sm_count`
/// multiprocessors, from the count `tuned` on the 82-SM card. The blocks each multiprocessor runs
/// stay what the tuning measured, so a smaller card does not over-split into partial rows it must
/// combine. A larger card therefore fills its multiprocessors. The tuned card keeps its count
/// exactly. A device that reports no count keeps the tuned one. The result is never below one nor
/// above [`SPLIT_CEILING`].
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "only the CUDA starts size their attention splits")
)]
pub(crate) fn attention_splits(tuned: usize, sm_count: u32) -> usize {
    if sm_count == 0 {
        return tuned.clamp(1, SPLIT_CEILING);
    }
    let scaled = (tuned as u64 * u64::from(sm_count)).div_ceil(u64::from(SPLIT_TUNED_SM_COUNT));
    usize::try_from(scaled)
        .unwrap_or(SPLIT_CEILING)
        .clamp(1, SPLIT_CEILING)
}

/// This constant gives the default target blocks across query heads for scaling decode
/// attention splits by head count. For example, 8 heads x 32 splits = 256, and 32 heads x 8
/// splits = 256 on 82 SMs.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "only the CUDA starts size their attention splits")
)]
pub(crate) const SPLIT_TARGET_BLOCKS: usize = 256;

/// The tuned split count on the 82-SM card for `max_heads` query heads, targeting
/// [`SPLIT_TARGET_BLOCKS`] blocks and capped at `ceiling.clamp(1, SPLIT_CEILING)`.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "only the CUDA starts size their attention splits")
)]
pub(crate) fn attention_splits_tuned_for_heads(max_heads: usize, ceiling: usize) -> usize {
    let cap = ceiling.clamp(1, SPLIT_CEILING);
    (SPLIT_TARGET_BLOCKS / max_heads.max(1)).clamp(1, cap)
}

/// Returns the decode attention split count scaled by both `max_heads` and `sm_count`
/// multiprocessors. `ceiling` caps the tuned 82-SM count before SM scaling. On devices with
/// more than 82 SMs, however, the scaled count may exceed `ceiling` up to [`SPLIT_CEILING`].
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared head-scaled split sizing wired into LoopStep/MiniCPM5 in S1b"
    )
)]
pub(crate) fn attention_splits_for_heads(max_heads: usize, ceiling: usize, sm_count: u32) -> usize {
    attention_splits(
        attention_splits_tuned_for_heads(max_heads, ceiling),
        sm_count,
    )
}

/// The decode attention split count for `max_heads` query heads: `env`'s value (1 to
/// [`SPLIT_CEILING`]) for a variable that is set, else [`attention_splits_for_heads`]. A bad
/// value is refused.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "only the CUDA starts size their attention splits")
)]
pub(crate) fn attention_splits_for_heads_or_env(
    env: &str,
    max_heads: usize,
    ceiling: usize,
    sm_count: u32,
) -> Result<usize, crate::EngError> {
    attention_splits_or_env(
        env,
        attention_splits_tuned_for_heads(max_heads, ceiling),
        sm_count,
    )
}

/// The split count of a family's decode attention: `env`'s value (1 to [`SPLIT_CEILING`]) for a
/// variable the operator sets, else `tuned` scaled to the device. A bad value is refused.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "only the CUDA starts size their attention splits")
)]
pub(crate) fn attention_splits_or_env(
    env: &str,
    tuned: usize,
    sm_count: u32,
) -> Result<usize, crate::EngError> {
    attention_splits_from(env, std::env::var(env).ok().as_deref(), tuned, sm_count)
}

/// [`attention_splits_or_env`] over the variable's text, so the rule has a host test: edition 2024
/// makes `std::env::set_var` unsafe and the crate denies `unsafe_code`.
fn attention_splits_from(
    env: &str,
    raw: Option<&str>,
    tuned: usize,
    sm_count: u32,
) -> Result<usize, crate::EngError> {
    match raw.map(|text| (text, text.trim().parse::<usize>())) {
        None => Ok(attention_splits(tuned, sm_count)),
        Some((_, Ok(count))) if (1..=SPLIT_CEILING).contains(&count) => Ok(count),
        Some((text, _)) => Err(crate::EngError::BadRequest(format!(
            "{env} takes 1 to {SPLIT_CEILING}, got {text:?}"
        ))),
    }
}

/// The numeric-path name of an attention split in a prefix entry's identity: off, the tuned count
/// (the name entries were written under), or another count. Another count sums the softmax in
/// another order and so names another path.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "only the CUDA starts name their attention split")
)]
pub(crate) fn split_path_name(prefix: &str, splits: Option<usize>, tuned: usize) -> String {
    match splits {
        None => format!("{prefix} attention-split false"),
        Some(count) if count == tuned => format!("{prefix} attention-split true"),
        Some(count) => format!("{prefix} attention-split true splits {count}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test files live under the build directory, never `/tmp`: unique
    /// per run, cleaned by the test, ignored by git.
    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        let base = std::path::PathBuf::from(
            std::env::var("CARGO_TARGET_DIR").unwrap_or_else(|_| "target".into()),
        )
        .join("tuning-tests")
        .join(format!("{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&base).expect("create the scratch dir");
        base
    }

    #[test]
    fn pcie_link_parses_an_injected_sysfs_and_rejects_bad_bus_ids() {
        let dir = scratch_dir("pcie");
        let device = dir.join("0000:01:00.0");
        std::fs::create_dir_all(&device).expect("create the device dir");
        std::fs::write(device.join("max_link_speed"), "16 GT/s\n").expect("write speed");
        std::fs::write(device.join("current_link_width"), "16\n").expect("write width");
        assert_eq!(
            HardwareFacts::pcie_link_of("0000:01:00.0", &dir),
            (4, 16),
            "Gen4 from 16 GT/s, width 16"
        );
        assert_eq!(
            HardwareFacts::pcie_link_of("0000:01:00.0", &dir.join("absent")),
            (0, 0)
        );
        // Uppercase hex and a wrong shape are rejected as facts of (0, 0).
        assert_eq!(HardwareFacts::pcie_link_of("0000:01:00.A", &dir), (0, 0));
        assert_eq!(HardwareFacts::pcie_link_of("01:00.0", &dir), (0, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn attention_splits_keep_the_tuned_card_and_follow_the_multiprocessor_count() {
        // The tuned card keeps its counts exactly, whatever they were tuned to.
        for tuned in [1, 4, 16, 32, 64, 128] {
            assert_eq!(attention_splits(tuned, SPLIT_TUNED_SM_COUNT), tuned);
        }
        // Blocks per multiprocessor stay: a 20-SM laptop card runs a quarter of the splits, a
        // 170-SM card about twice.
        assert_eq!(attention_splits(32, 20), 8);
        assert_eq!(attention_splits(16, 20), 4);
        assert_eq!(attention_splits(32, 170), 67);
        assert_eq!(attention_splits(16, 170), 34);
        // No count reported keeps the tuning; the result stays within the kernels' bounds.
        assert_eq!(attention_splits(32, 0), 32);
        assert_eq!(attention_splits(32, 1), 1);
        assert_eq!(attention_splits(128, 1_000), SPLIT_CEILING);
        let mut last = 0;
        for sms in 1..400 {
            let splits = attention_splits(32, sms);
            assert!(splits >= last && (1..=SPLIT_CEILING).contains(&splits));
            last = splits;
        }
    }

    #[test]
    fn the_split_variable_overrides_the_device_count_and_a_bad_value_is_refused() {
        let at = |raw: Option<&str>| attention_splits_from("X_SPLITS", raw, 32, 20);
        // Unset: the tuned count scaled to the device.
        assert_eq!(at(None).expect("unset"), 8);
        // In range, spaces trimmed: the operator's count wins, at the bounds too.
        assert_eq!(at(Some("32")).expect("32"), 32);
        assert_eq!(at(Some(" 7 ")).expect("7"), 7);
        assert_eq!(at(Some("1")).expect("1"), 1);
        assert_eq!(at(Some("128")).expect("128"), SPLIT_CEILING);
        // Out of range or not a count: refused, naming the variable and the text.
        for bad in ["0", "129", "-1", "", "many", "3.5"] {
            let refusal = format!("{:?}", at(Some(bad)).expect_err(bad));
            assert!(
                refusal.contains("X_SPLITS") && refusal.contains("takes 1 to 128"),
                "{bad}: {refusal}"
            );
        }
    }

    #[test]
    fn the_split_path_name_keeps_the_tuned_name_and_names_any_other_count() {
        // Off, the tuned count (the name entries were written under), another count.
        assert_eq!(split_path_name("p", None, 32), "p attention-split false");
        assert_eq!(split_path_name("p", Some(32), 32), "p attention-split true");
        assert_eq!(
            split_path_name("p", Some(8), 32),
            "p attention-split true splits 8"
        );
        // The tuned count of another family keeps its own name.
        assert_eq!(split_path_name("q", Some(16), 16), "q attention-split true");
        assert_eq!(
            split_path_name("q", Some(32), 16),
            "q attention-split true splits 32"
        );
    }

    #[test]
    fn head_scaled_splits_keep_target_blocks_and_clamp_bounds() {
        assert_eq!(attention_splits_tuned_for_heads(8, 32), 32);
        assert_eq!(attention_splits_tuned_for_heads(32, 32), 8);
        assert_eq!(attention_splits_tuned_for_heads(0, 32), 32);
        assert_eq!(attention_splits_tuned_for_heads(1, 0), 1);
        assert_eq!(attention_splits_tuned_for_heads(1, 512), SPLIT_CEILING);
        assert_eq!(attention_splits_for_heads(8, 32, 82), 32);
        assert_eq!(attention_splits_for_heads(32, 32, 82), 8);
        assert_eq!(attention_splits_for_heads(8, 32, 32), 13);
        assert_eq!(
            attention_splits_from(
                "X_SPLITS",
                None,
                attention_splits_tuned_for_heads(32, 32),
                82
            )
            .expect("unset"),
            8
        );
    }
}
