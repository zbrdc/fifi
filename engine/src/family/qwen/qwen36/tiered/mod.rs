//! Host-only tier policy and residency tables of the Q36 expert banks.
//!
//! Qwen3.6-35B-A3B decode keeps the expert weights in the OS page cache and holds a
//! small per-layer VRAM bank of the hot experts; the rest is served on the CPU. This
//! module is the pure-host brain of that split: the config and per-token report, the
//! tier policy of the bank ([`policy`]) and the residency ledger of its slots
//! ([`residency`]). There is no CUDA here and no clock read outside [`server`]'s
//! thread and the pool's bounded `finish` (whose waits time themselves); time
//! otherwise arrives as a parameter, and the only file access is the read-only
//! mapping of [`crate::family::mapped_file`]. The tiered step uses it through `cuda/tiered_step.rs`
//! and `cuda/tiered_load.rs`.

pub use crate::expert_tier::{cpu_pool, guess, locator, server};
pub mod host;
pub mod policy;
pub mod report;
pub mod residency;
pub mod watchdog;

/// Environment override disabling chunked prefill in tiered Q36 sessions (`0` turns it off).
pub(crate) const TIERED_CHUNK_VAR: &str = "Q36_TIERED_CHUNK";

/// Maximum distinct cold-staging channels per layer funded for tiered chunked prefill.
pub(crate) const COLD_CHANNELS_MAX: usize = 78;

/// Whether the tiered session takes the chunked prefill arm (`Q36_TIERED_CHUNK != "0"`).
pub(crate) fn tiered_chunk_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

/// Resolves [`TIERED_CHUNK_VAR`] from the environment.
pub(crate) fn tiered_chunk_arm() -> bool {
    tiered_chunk_enabled(std::env::var_os(TIERED_CHUNK_VAR).as_deref())
}

/// Shared joint tiered demand summary returned by [`plan_tiered_demand_from_header`].
pub(crate) use crate::family::tier_budget::TieredDemandSummary;

/// Computes joint tiered hot-bank and cold-staging demand directly from a GGUF header without
/// creating a CUDA context.
pub(crate) fn plan_tiered_demand_from_header(
    header: &crate::weights::GgufHeader,
    shape: &super::host::HostShape,
    slot_request: Option<usize>,
    free_bytes_after_fixed: Option<u64>,
    reserves: (u64, u64),
) -> Result<TieredDemandSummary, crate::EngError> {
    let moe = &shape.moe;
    let cold_target = if tiered_chunk_arm() || slot_request.is_some() {
        COLD_CHANNELS_MAX
    } else {
        0
    };
    crate::family::tier_budget::plan_gguf_tiered_demand(
        header,
        &locator::ExpertTensorNames::standard(),
        (
            shape.kinds.len(),
            moe.experts,
            moe.top_k,
            shape.hidden,
            moe.inter,
        ),
        slot_request,
        (cold_target, free_bytes_after_fixed),
        reserves,
    )
}

impl crate::family::tier_budget::ExpertSize {
    /// WHY: the split is only meaningful for the same layer count the policy
    /// and residency tables index, so the geometry is borrowed from the one
    /// config instead of being retyped (and drifting).
    pub fn from_config(cfg: &TieredConfig, bytes: u64) -> Self {
        Self {
            bytes,
            layers: cfg.layers,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyMode {
    /// The bank holds a fixed profile for the whole run and never swaps.
    Static,
    /// The bank starts empty and chases the routing popularity, credit-limited.
    Adaptive,
}

/// The shape and the rates of the tiered expert banks, plain data so it can travel
/// between threads. `check` validates the invariants before any consumer runs.
#[derive(Clone, Debug, PartialEq)]
pub struct TieredConfig {
    /// MoE layer count (40 for Qwen3.6-35B-A3B); layers are indexed `0..layers`.
    pub layers: usize,
    /// Experts per MoE layer (256 for Qwen3.6-35B-A3B); ids are `0..experts`.
    pub experts: usize,
    /// Experts routed per token and layer (top-8 for Qwen3.6-35B-A3B).
    pub top_k: usize,
    pub bank_slots_per_layer: usize,
    pub mode: PolicyMode,
    /// Swap credit added per token; `floor` of the credit is the swap budget of a
    /// token boundary. Units: swaps per token (0.25 by default).
    pub swaps_per_token: f64,
    /// Popularity decay applied per token, in `(0, 1]` (0.999 keeps roughly a
    /// thousand-token horizon).
    pub decay: f64,
}

impl TieredConfig {
    pub fn qwen36(bank_slots_per_layer: usize, mode: PolicyMode) -> Self {
        Self {
            layers: 40,
            experts: 256,
            top_k: 8,
            bank_slots_per_layer,
            mode,
            swaps_per_token: 0.25,
            decay: 0.999,
        }
    }

    pub fn check(&self) -> Result<(), String> {
        if self.layers == 0 {
            return Err(String::from("tiered config: layers must be nonzero"));
        }
        if self.experts == 0 {
            return Err(String::from("tiered config: experts must be nonzero"));
        }
        // Expert ids and slot indices are stored as u16 by the policy and the
        // residency table; a larger layer would truncate them silently.
        if self.experts > usize::from(u16::MAX) + 1 {
            return Err(format!(
                "tiered config: {experts} experts exceed the 65,536 a u16 id can name",
                experts = self.experts
            ));
        }
        if self.bank_slots_per_layer == 0 {
            return Err(String::from(
                "tiered config: bank_slots_per_layer must be nonzero",
            ));
        }
        if self.top_k > self.experts {
            return Err(format!(
                "tiered config: top_k {top_k} exceeds the {experts} experts",
                top_k = self.top_k,
                experts = self.experts
            ));
        }
        if self.bank_slots_per_layer > self.experts {
            return Err(format!(
                "tiered config: bank of {bank} slots exceeds the {experts} experts",
                bank = self.bank_slots_per_layer,
                experts = self.experts
            ));
        }
        if !(0.0 < self.decay && self.decay <= 1.0) {
            return Err(format!(
                "tiered config: decay {decay} is outside (0, 1]",
                decay = self.decay
            ));
        }
        if !self.swaps_per_token.is_finite() || self.swaps_per_token < 0.0 {
            return Err(format!(
                "tiered config: swaps_per_token {rate} is negative or not finite",
                rate = self.swaps_per_token
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod from_config_tests {
    use super::{PolicyMode, TieredConfig};
    use crate::family::tier_budget::ExpertSize;

    #[test]
    fn from_config_borrows_the_layer_count_and_keeps_the_bytes() {
        let cfg = TieredConfig::qwen36(1, PolicyMode::Static);
        let size = ExpertSize::from_config(&cfg, 1_769_472);
        assert_eq!(size.bytes, 1_769_472);
        assert_eq!(size.layers, cfg.layers);
    }
}

#[cfg(test)]
mod tests {
    use super::{PolicyMode, TieredConfig};

    /// The shared mapped-file tests' deterministic generator (same LCG as
    /// family/mapped_file.rs's own fixtures).
    struct Lcg(u64);

    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            let mixed = self.0.wrapping_mul(6364136223846793005);
            self.0 = mixed.wrapping_add(1442695040888963407);
            self.0 ^ (self.0 >> 21)
        }

        fn fill(&mut self, bytes: &mut [u8]) {
            for chunk in bytes.chunks_mut(8) {
                let value = self.next_u64().to_le_bytes();
                chunk.copy_from_slice(&value[..chunk.len()]);
            }
        }
    }

    #[test]
    fn the_mapped_file_serves_the_pool_as_a_shared_region() {
        use crate::family::mapped_file::MappedFile;
        use std::io::Write as _;
        use std::sync::Arc;
        use tempfile::NamedTempFile;

        use super::cpu_pool::MappedRegion;

        let len = (1u64 << 20) + 13;
        let mut file = NamedTempFile::new().expect("temp file in TMPDIR");
        let mut bytes = vec![0u8; usize::try_from(len).expect("test length fits usize")];
        bytes[..4].copy_from_slice(b"GGUF");
        Lcg(0x5eed_1234_5678_9abc).fill(&mut bytes[4..]);
        file.write_all(&bytes).expect("fixture write");
        file.flush().expect("fixture flush");
        let mapped = MappedFile::open(file.path(), len).expect("matching length maps");
        assert_eq!(mapped.len(), len);
        assert_eq!(&mapped.as_ref()[..4], b"GGUF");
        let plain = std::fs::read(file.path()).expect("plain read");
        assert_eq!(mapped.as_ref(), plain.as_slice());
        // The pool story: the value serves as a shared region through the
        // blanket `MappedRegion` impl for every `AsRef<[u8]>`.
        let region: Arc<dyn MappedRegion> = Arc::new(mapped);
        assert_eq!(region.bytes(), plain.as_slice());
    }

    #[test]
    fn the_module_has_exactly_two_unsafe_blocks_and_the_other_tiered_modules_have_none() {
        let this_file = include_str!("../../../mapped_file.rs");
        let production = this_file.split("mod tests").next().unwrap_or_default();
        // Assembled at run time so this source omits the literal it counts.
        let needle: String = ["uns", "afe", " {"].concat();
        // The map call and the release of an uploaded range: the module's docs name both.
        assert_eq!(production.matches(&needle).count(), 2);
        for source in [
            include_str!("mod.rs"),
            include_str!("policy.rs"),
            include_str!("residency.rs"),
            include_str!("report.rs"),
            include_str!("../../../../expert_tier/cpu_pool.rs"),
            include_str!("../../../../expert_tier/guess.rs"),
            include_str!("../../../../expert_tier/locator.rs"),
        ] {
            assert!(!source.contains(&needle));
        }
    }

    #[test]
    fn tiered_config_defaults_and_checks() {
        let cfg = TieredConfig::qwen36(61, PolicyMode::Adaptive);
        assert_eq!(
            (cfg.layers, cfg.experts, cfg.top_k, cfg.bank_slots_per_layer),
            (40, 256, 8, 61)
        );
        assert_eq!((cfg.swaps_per_token, cfg.decay), (0.25, 0.999));
        assert_eq!(cfg.mode, PolicyMode::Adaptive);
        assert_eq!(TieredConfig::qwen36(4, PolicyMode::Static).check(), Ok(()));
        for bad in [
            TieredConfig {
                layers: 0,
                ..cfg.clone()
            },
            TieredConfig {
                experts: 0,
                ..cfg.clone()
            },
            TieredConfig {
                bank_slots_per_layer: 0,
                ..cfg.clone()
            },
            TieredConfig {
                top_k: 257,
                ..cfg.clone()
            },
            TieredConfig {
                bank_slots_per_layer: 257,
                ..cfg.clone()
            },
            TieredConfig {
                decay: 0.0,
                ..cfg.clone()
            },
            TieredConfig {
                decay: 1.001,
                ..cfg.clone()
            },
            TieredConfig {
                swaps_per_token: -0.1,
                ..cfg.clone()
            },
        ] {
            assert!(bad.check().is_err(), "{bad:?} must be refused");
        }
        assert_eq!(
            TieredConfig {
                decay: 1.0,
                ..cfg.clone()
            }
            .check(),
            Ok(())
        );
        assert_eq!(
            TieredConfig {
                swaps_per_token: 0.0,
                ..cfg
            }
            .check(),
            Ok(())
        );
    }

    #[test]
    fn tiered_config_refuses_more_experts_than_a_u16_id_names() {
        let wide = |experts: usize| TieredConfig {
            layers: 1,
            experts,
            top_k: 1,
            bank_slots_per_layer: experts,
            mode: PolicyMode::Adaptive,
            swaps_per_token: 0.25,
            decay: 0.999,
        };
        assert_eq!(wide(65_536).check(), Ok(()));
        assert!(wide(65_537).check().is_err());
        assert!(wide(70_000).check().is_err());
    }
}
