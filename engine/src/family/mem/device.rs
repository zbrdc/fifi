//! The device policy table: every headroom, margin, floor and charge a plan keeps back on a card
//! (or on unified memory), once.
//!
//! A family supplies the byte costs of its own objects and reads what it keeps back from here.
//! Before there was one table, the same ideas were literals in a dozen files. Two stages of one
//! Qwen3.6 start disagreed about the headroom. The ladder promised slots against 256 MiB, while the
//! bank admission charged 1 GiB. Each field names who reads it.

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// The device policy numbers. Read the fields through [`DEVICE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DevicePolicy {
    /// The flat per-part charge of chunked attention. It equals the kernel cap `CPF_ATTN_PART_CAP`,
    /// which a const assertion in the kernel plan checks.
    pub(crate) part_charge: u64,
    /// What the fixed CUDA admission keeps below measured free VRAM before any charge
    /// (`budget = free - margin`). Read by the Qwen3.6 fixed admission and by every estimate that
    /// mirrors it.
    pub(crate) admission_margin: u64,
    /// The spare the fixed admission leaves after every charge (the smallest chunk it admits).
    pub(crate) spare_min: u64,
    /// The measurement gap an estimate cannot close (probe free VRAM against the serving
    /// process's own post-load reading). Slack inside it is borderline, not a verdict.
    pub(crate) uncertainty_band: u64,
    /// What a plan adds for allocations that the serving process makes after measuring free memory
    /// (prefill arena, decode arena, eager module workspace). For an estimate in another process,
    /// this also covers the serving context beyond a fresh probe's. Measured on the Qwen3.6 Q4_K_M
    /// server of the 2026-11-03 qualification (n=1). Charged as one floor, never a precise term.
    /// Flash-Next borrows it for its own post-load allocations.
    pub(crate) runtime_overhead_floor: u64,
    /// The device bytes a Qwen3.6 weight load takes beyond its planned tensor bytes. Those bytes
    /// cover kernel modules loaded eagerly at start and the context's own workspace. Measured on
    /// the UD-IQ4_XS file on a 3090 (n=1) as free bytes before the load less free bytes after, less
    /// planned tensor bytes. The value is 269,850,112, rounded up to a whole MiB.
    pub(crate) load_unplanned: u64,
    /// The device bytes a legacy (non-fixed) admission keeps free: the Qwen3.6 admission
    /// headroom, its free-after-load floor, and the tiered bank admission's reserve.
    pub(crate) load_headroom: u64,
    /// Device bytes every Flint load keeps free beside its weights and named charges.
    pub(crate) flint_headroom: u64,
    /// Device bytes the Flint bank leaves free beyond its declared reserve.
    pub(crate) flint_bank_margin: u64,
    /// Device bytes the Bolt load keeps free beside its weights, KV cache and scratch.
    pub(crate) bolt_headroom: u64,
    /// VRAM kept free beyond the Qwen3.6 sparse planes during their admission.
    pub(crate) sparse_headroom: u64,
    /// VRAM the expert tier leaves free after its resident experts and the dense weight cache.
    pub(crate) expert_tier_headroom: u64,
    /// Device bytes the Raon-1 load keeps free beside the weights, the scratch and the cache.
    pub(crate) raon_headroom: u64,
    /// Inkling controller admission keeps this for lazy staging and allocator rounding.
    pub(crate) inkling_controller_margin: u64,
    /// Free bytes the filesystem of an on-disk cache keeps beyond an entry's bytes. The cache skips
    /// any write that would leave less, so the cache never takes the last bytes of a shared disk.
    pub(crate) disk_free_reserve: u64,
    /// Device bytes a step keeps free while putting a token embedding table on the device for the
    /// token tail. With less left after the table, the table stays on the host.
    pub(crate) embedding_table_reserve: u64,
    /// The room family reserves leave for memory outside their tensor estimates on unified
    /// memory (the Mac prefill reserve and its derivation).
    pub(crate) unified_pressure_margin: u64,
    /// Safety margin subtracted from free memory before sizing batched Metal decision workspaces.
    pub(crate) decision_metal_work_margin: u64,
}

/// The table.
pub(crate) const DEVICE: DevicePolicy = DevicePolicy {
    part_charge: 64 * MIB,
    admission_margin: 256 * MIB,
    spare_min: 64 * MIB,
    uncertainty_band: 128 * MIB,
    runtime_overhead_floor: 384 * MIB,
    load_unplanned: 258 * MIB,
    load_headroom: GIB,
    flint_headroom: 512 * MIB,
    flint_bank_margin: 160 * MIB,
    bolt_headroom: 512 * MIB,
    sparse_headroom: 2 * GIB,
    expert_tier_headroom: 3 * GIB,
    raon_headroom: 768 * MIB,
    inkling_controller_margin: 32 * MIB,
    disk_free_reserve: 512 * MIB,
    embedding_table_reserve: 256 * MIB,
    unified_pressure_margin: GIB,
    decision_metal_work_margin: 64 * MIB,
};

/// Capacity-aware expert-tier VRAM headroom derived from effective CUDA-allocatable capacity
/// (`cudaMemGetInfo().total`). That capacity excludes driver/display/firmware reservations
/// reported in `nvidia-smi`'s physical board total (for example, `5,780.7 MiB` vs `6,141 MiB` on a
/// 6 GiB RTX 4050).
///
/// GPUs with `>= 24 GiB` allocatable VRAM keep the full shipped [`DEVICE.expert_tier_headroom`]
/// (`3 GiB`). Smaller cards scale at `total / 8` down to a floor of [`DEVICE.bolt_headroom`]
/// (`512 MiB`). Thus constrained cards do not lose half their physical VRAM to a 24 GiB desktop
/// reserve. They still leave well above `runtime_overhead_floor` for runtime allocations. Examples
/// are 6 GiB -> ~723 MiB of 5,781 MiB CUDA-allocatable and 8 GiB -> 1 GiB. Passing `0` (unknown
/// total) fails safe to [`DEVICE.expert_tier_headroom`].
pub(crate) const fn expert_tier_headroom_for_total(total_vram_bytes: u64) -> u64 {
    if total_vram_bytes == 0 {
        return DEVICE.expert_tier_headroom;
    }
    let scaled = total_vram_bytes / 8;
    if scaled >= DEVICE.expert_tier_headroom {
        DEVICE.expert_tier_headroom
    } else if scaled <= DEVICE.bolt_headroom {
        DEVICE.bolt_headroom
    } else {
        scaled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers every family measured and shipped with, byte for byte: moving them into the
    /// table changes no figure.
    #[test]
    fn the_table_holds_the_shipped_numbers() {
        assert_eq!(DEVICE.part_charge, 67_108_864);
        assert_eq!(DEVICE.admission_margin, 268_435_456);
        assert_eq!(DEVICE.spare_min, 67_108_864);
        assert_eq!(DEVICE.uncertainty_band, 134_217_728);
        assert_eq!(DEVICE.runtime_overhead_floor, 402_653_184);
        assert_eq!(DEVICE.load_unplanned, 270_532_608);
        assert_eq!(DEVICE.load_headroom, 1_073_741_824);
        assert_eq!(DEVICE.flint_headroom, 536_870_912);
        assert_eq!(DEVICE.flint_bank_margin, 167_772_160);
        assert_eq!(DEVICE.bolt_headroom, 536_870_912);
        assert_eq!(DEVICE.sparse_headroom, 2_147_483_648);
        assert_eq!(DEVICE.expert_tier_headroom, 3_221_225_472);
        assert_eq!(DEVICE.raon_headroom, 805_306_368);
        assert_eq!(DEVICE.inkling_controller_margin, 33_554_432);
        assert_eq!(DEVICE.disk_free_reserve, 536_870_912);
        assert_eq!(DEVICE.embedding_table_reserve, 268_435_456);
        assert_eq!(DEVICE.unified_pressure_margin, 1_073_741_824);
        assert_eq!(DEVICE.decision_metal_work_margin, 67_108_864);
    }

    /// The Raon-1 card load adds only the embedding table's own bytes to its fixed demand. That is
    /// exact while the Raon-1 headroom covers the keep-free base of the shared card path.
    #[test]
    fn raon_headroom_covers_the_embedding_table_keep_free_base() {
        let keep_free_base = DEVICE
            .runtime_overhead_floor
            .max(DEVICE.embedding_table_reserve);
        assert!(
            DEVICE.raon_headroom >= keep_free_base,
            "raon_headroom {} is below the keep-free base {}",
            DEVICE.raon_headroom,
            keep_free_base
        );
    }

    #[test]
    fn expert_tier_headroom_scales_for_small_cards_and_holds_3gib_at_24gib() {
        assert_eq!(expert_tier_headroom_for_total(0), 3 * GIB);
        assert_eq!(expert_tier_headroom_for_total(4 * GIB), 512 * MIB);
        assert_eq!(expert_tier_headroom_for_total(6 * GIB), 768 * MIB);
        assert_eq!(expert_tier_headroom_for_total(8 * GIB), GIB);
        assert_eq!(expert_tier_headroom_for_total(12 * GIB), 1536 * MIB);
        assert_eq!(expert_tier_headroom_for_total(16 * GIB), 2 * GIB);
        assert_eq!(expert_tier_headroom_for_total(24 * GIB), 3 * GIB);
        assert_eq!(expert_tier_headroom_for_total(48 * GIB), 3 * GIB);
    }

    fn rust_files(dir: &std::path::Path, found: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rust_files(&path, found);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                found.push(path);
            }
        }
    }

    /// A headroom, margin or reserve constant in a family file is a second copy of this table.
    /// The scan refuses a `const` whose name says it keeps device bytes back and whose value is a
    /// bare shift literal.
    #[test]
    fn no_family_declares_a_device_headroom_literal() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&root, &mut files);
        let mut found = Vec::new();
        for file in files {
            let relative = file.strip_prefix(&root).unwrap().to_path_buf();
            if relative.starts_with("family/mem") {
                continue;
            }
            let text = std::fs::read_to_string(&file).unwrap();
            for (number, line) in text.lines().enumerate() {
                let line = line.trim();
                let declares = line.starts_with("pub const ")
                    || line.starts_with("pub(crate) const ")
                    || line.starts_with("pub(super) const ")
                    || line.starts_with("const ");
                let upper = line.to_ascii_uppercase();
                let named = [
                    "HEADROOM",
                    "MARGIN",
                    "RESERVE",
                    "OVERHEAD_FLOOR",
                    "SPARE_MIN",
                    "FREE_AFTER_LOAD",
                ]
                .iter()
                .any(|word| {
                    upper
                        .split('=')
                        .next()
                        .is_some_and(|name| name.contains(word))
                });
                let literal = line.split('=').nth(1).is_some_and(|value| {
                    let value = value.trim().trim_end_matches(';');
                    value.contains("<<")
                        && value
                            .chars()
                            .all(|c| c.is_ascii_digit() || " <_*usizeu64".contains(c))
                });
                if declares && named && literal {
                    found.push(format!("{}:{}: {line}", relative.display(), number + 1));
                }
            }
        }
        assert!(found.is_empty(), "{found:#?}");
    }
}
