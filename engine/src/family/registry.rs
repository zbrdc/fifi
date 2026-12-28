//! Single declarative metadata table for all model families recognized by `fifisrv`.
//!
//! `server/config.rs`, `server/model_serve.rs`, `server/run.rs`, and `capability/preflight.rs`
//! read family flags and capability bits from [`FAMILY_METADATA`] so adding or changing a family
//! cannot silently drift across separate lists and matches.

use crate::family::{
    QWEN_FAMILY, QWEN3_6_35B_A3B, QWEN3_8_27B_DENSE, flint,
    gemma::gemma4,
    inkling::{inkling2, inkling2_mini},
    mellum,
    minicpm::minicpm5,
    muse_glimmer, nemochonk,
    nemotron::{nemotron_h_moe, nemotron35},
    qwen::flash_next,
    qwen::qwen36,
    qwen::sensenova,
    raon::raon1,
};

const Q36_KV_DTYPES: &[&str] = &["f32", "bf16", "q8"];
const EMPTY_SLICE: &[&str] = &[];
const INKLING_MINI_MODEL_TYPES: &[&str] = &[inkling2_mini::MODEL_TYPE];

/// Where a family stores its on-disk prefix cache options in `EngineConfig` and which
/// subdirectory name it uses under the default cache root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvCacheSlot {
    /// Family does not accept on-disk prefix cache options.
    None,
    /// Uses `EngineConfig::kv_cache` with the named default cache subdirectory.
    TopLevel(&'static str),
    /// Uses legacy `EngineConfig::qwen36.kv_cache` under `"qwen36"`.
    Qwen36,
    /// Uses legacy `EngineConfig::gemma4.kv_cache` under `"gemma4"`.
    Gemma4,
}

/// Declarative preflight route selected by `capability::preflight::evaluate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreflightKind {
    Shallow,
    SenseNova,
    SenseNovaDecision,
    NemoChonk,
    Raon1CudaOnly,
    Gemma4,
    Inkling2,
    Qwen36,
    FlashNext,
    Flint,
    MuseGlimmer,
}

/// Declarative per-family registration metadata shared by config validation, runtime
/// launch detection, engine-starter policy, and preflight dispatch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FamilyMeta {
    pub(crate) name: &'static str,
    pub(crate) preflight: PreflightKind,
    /// Builds a Metal-resident executor on a `native-mlx` build (auto-budget one-model rule).
    #[cfg_attr(
        not(any(
            test,
            all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
        )),
        allow(dead_code)
    )]
    pub(crate) metal_resident_on_mlx: bool,
    /// Weights live for the process lifetime (one-engine-per-process guard).
    pub(crate) holds_memory_until_restart: bool,
    /// GGUF `general.architecture` that identifies this family with no `config.json`.
    pub(crate) gguf_architecture: Option<&'static str>,
    /// `config.json` `model_type` values for auto-detection (`Some(&[])` for the `qwen` alias).
    pub(crate) model_types: Option<&'static [&'static str]>,
    /// Whether `config.rs` accepts `context_limit` in a config file entry.
    pub(crate) accepts_context_limit: bool,
    /// Whether `serve --model` / `POST /v1/engines` accepts an explicit `context_limit`. Note:
    /// intentionally preserves the existing divergence from `accepts_context_limit`
    /// (`qwen3_6_35b_a3b` / `qwen3_8_27b_dense` runtime-only, `fake` / `inkling2_mini` /
    /// `mellum2_1` config-only).
    pub(crate) runtime_context_limit: bool,
    /// `kv_dtype` values accepted by `serve --model` / `POST /v1/engines`.
    pub(crate) runtime_kv_dtypes: &'static [&'static str],
    /// Whether `serve --model` / `POST /v1/engines` exposes this family in `GET /v1/system`.
    pub(crate) runtime_launchable: bool,
    /// Whether `GET /v1/system` reports route trace support for this family.
    pub(crate) supports_route_trace: bool,
    /// On-disk prefix cache configuration slot and default cache subdirectory.
    pub(crate) kv_cache_slot: KvCacheSlot,
}

/// Authoritative registration metadata for all 17 families recognized by this build.
pub(crate) const FAMILY_METADATA: &[FamilyMeta] = &[
    FamilyMeta {
        // `server::fake` owns this name. The literal keeps the family tree free of a reference
        // into the server; the starter linkage test fails if the two names ever differ.
        name: "fake",
        preflight: PreflightKind::Shallow,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: None,
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: false,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: false,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::None,
    },
    FamilyMeta {
        name: flash_next::factory::FAMILY,
        preflight: PreflightKind::FlashNext,
        metal_resident_on_mlx: true,
        holds_memory_until_restart: true,
        gguf_architecture: None,
        model_types: None,
        accepts_context_limit: false,
        runtime_context_limit: false,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: false,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("flash_next"),
    },
    FamilyMeta {
        name: qwen36::factory::FAMILY,
        preflight: PreflightKind::Qwen36,
        metal_resident_on_mlx: true,
        holds_memory_until_restart: true,
        gguf_architecture: Some("qwen35moe"),
        model_types: Some(QWEN3_6_35B_A3B.model_types),
        accepts_context_limit: false,
        runtime_context_limit: true,
        runtime_kv_dtypes: Q36_KV_DTYPES,
        runtime_launchable: true,
        supports_route_trace: true,
        kv_cache_slot: KvCacheSlot::Qwen36,
    },
    FamilyMeta {
        name: qwen36::factory::DENSE_FAMILY,
        preflight: PreflightKind::Shallow,
        metal_resident_on_mlx: true,
        holds_memory_until_restart: true,
        gguf_architecture: None,
        model_types: Some(QWEN3_8_27B_DENSE.model_types),
        accepts_context_limit: false,
        runtime_context_limit: true,
        runtime_kv_dtypes: Q36_KV_DTYPES,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::Qwen36,
    },
    FamilyMeta {
        name: QWEN_FAMILY,
        preflight: PreflightKind::Shallow,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: None,
        model_types: Some(EMPTY_SLICE),
        accepts_context_limit: false,
        runtime_context_limit: false,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::None,
    },
    FamilyMeta {
        name: flint::FAMILY,
        preflight: PreflightKind::Flint,
        metal_resident_on_mlx: true,
        holds_memory_until_restart: false,
        gguf_architecture: Some("flint"),
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: true,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("flint"),
    },
    FamilyMeta {
        name: nemotron35::factory::FAMILY,
        preflight: PreflightKind::Shallow,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: None,
        model_types: None,
        accepts_context_limit: false,
        runtime_context_limit: false,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: false,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("nemotron35"),
    },
    FamilyMeta {
        name: gemma4::FAMILY,
        preflight: PreflightKind::Gemma4,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: Some("gemma4"),
        model_types: None,
        accepts_context_limit: false,
        runtime_context_limit: false,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::Gemma4,
    },
    FamilyMeta {
        name: inkling2_mini::FAMILY,
        preflight: PreflightKind::Shallow,
        metal_resident_on_mlx: true,
        holds_memory_until_restart: false,
        gguf_architecture: None,
        model_types: Some(INKLING_MINI_MODEL_TYPES),
        accepts_context_limit: true,
        runtime_context_limit: false,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("inkling2_mini"),
    },
    FamilyMeta {
        name: sensenova::FAMILY,
        preflight: PreflightKind::SenseNova,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: None,
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: true,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("sensenova"),
    },
    FamilyMeta {
        name: sensenova::decision::FAMILY,
        preflight: PreflightKind::SenseNovaDecision,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        // `qwen35` is shared with other architectures; detection matches `decision.type`.
        gguf_architecture: None,
        model_types: None,
        accepts_context_limit: false,
        runtime_context_limit: false,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::None,
    },
    FamilyMeta {
        name: raon1::serve::FAMILY,
        preflight: PreflightKind::Raon1CudaOnly,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: Some("raon1"),
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: true,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("raon1"),
    },
    FamilyMeta {
        name: inkling2::FAMILY,
        preflight: PreflightKind::Inkling2,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: None,
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: true,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: false,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("inkling2"),
    },
    FamilyMeta {
        name: mellum::FAMILY,
        preflight: PreflightKind::Shallow,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: None,
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: false,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: false,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("mellum2_1"),
    },
    FamilyMeta {
        name: minicpm5::serve::FAMILY,
        preflight: PreflightKind::Shallow,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: Some(minicpm5::ARCHITECTURE),
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: true,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("minicpm5"),
    },
    FamilyMeta {
        name: muse_glimmer::FAMILY,
        preflight: PreflightKind::MuseGlimmer,
        metal_resident_on_mlx: false,
        // Linux native-cuda acquires SingleEngineGuard and Box::leaks CudaWeights;
        // Apple Silicon native-metal owns WeightMap and drops cleanly.
        holds_memory_until_restart: cfg!(all(feature = "native-cuda", target_os = "linux")),
        gguf_architecture: Some(muse_glimmer::ARCH),
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: true,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel("muse_glimmer"),
    },
    FamilyMeta {
        name: nemochonk::FAMILY,
        preflight: PreflightKind::NemoChonk,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: Some(nemochonk::ARCHITECTURE),
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: true,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel(nemochonk::FAMILY),
    },
    FamilyMeta {
        name: nemotron_h_moe::FAMILY,
        preflight: PreflightKind::Shallow,
        metal_resident_on_mlx: false,
        holds_memory_until_restart: false,
        gguf_architecture: Some(nemotron_h_moe::ARCH),
        model_types: None,
        accepts_context_limit: true,
        runtime_context_limit: true,
        runtime_kv_dtypes: EMPTY_SLICE,
        runtime_launchable: true,
        supports_route_trace: false,
        kv_cache_slot: KvCacheSlot::TopLevel(nemotron_h_moe::FAMILY),
    },
];

pub(crate) fn find(family: &str) -> Option<&'static FamilyMeta> {
    FAMILY_METADATA.iter().find(|entry| entry.name == family)
}

pub(crate) fn family_names() -> impl Iterator<Item = &'static str> {
    FAMILY_METADATA.iter().map(|entry| entry.name)
}

pub(crate) fn family_names_joined() -> String {
    family_names().collect::<Vec<_>>().join(", ")
}

pub(crate) fn is_known_family(family: &str) -> bool {
    find(family).is_some()
}

pub(crate) fn gguf_architecture_families() -> impl Iterator<Item = (&'static str, &'static str)> {
    FAMILY_METADATA
        .iter()
        .filter_map(|entry| entry.gguf_architecture.map(|arch| (arch, entry.name)))
}

pub(crate) fn detectable_families() -> impl Iterator<Item = (&'static str, &'static [&'static str])>
{
    FAMILY_METADATA
        .iter()
        .filter_map(|entry| entry.model_types.map(|types| (entry.name, types)))
}

pub(crate) fn is_detectable_family(family: &str) -> bool {
    find(family).is_some_and(|entry| entry.model_types.is_some())
}

#[cfg_attr(
    not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) fn metal_resident_on_mlx(family: &str) -> bool {
    find(family).is_some_and(|entry| entry.metal_resident_on_mlx)
}

pub(crate) fn holds_memory_until_restart(family: &str) -> bool {
    find(family).is_some_and(|entry| entry.holds_memory_until_restart)
}

pub(crate) fn accepts_context_limit(family: &str) -> bool {
    find(family).is_some_and(|entry| entry.accepts_context_limit)
}

pub(crate) fn supports_runtime_context_limit(family: &str) -> bool {
    find(family).is_some_and(|entry| entry.runtime_context_limit)
}

pub(crate) fn supported_runtime_kv_dtypes(family: &str) -> &'static [&'static str] {
    find(family).map_or(EMPTY_SLICE, |entry| entry.runtime_kv_dtypes)
}

pub(crate) fn supports_route_trace(family: &str) -> bool {
    find(family).is_some_and(|entry| entry.supports_route_trace)
}

pub(crate) fn kv_cache_slot(family: &str) -> KvCacheSlot {
    find(family).map_or(KvCacheSlot::None, |entry| entry.kv_cache_slot)
}

pub(crate) fn preflight_kind(family: &str) -> PreflightKind {
    find(family).map_or(PreflightKind::Shallow, |entry| entry.preflight)
}

pub(crate) fn runtime_launch_families() -> Vec<(&'static str, bool, &'static [&'static str])> {
    FAMILY_METADATA
        .iter()
        .filter(|entry| entry.runtime_launchable)
        .map(|entry| {
            (
                entry.name,
                entry.runtime_context_limit,
                entry.runtime_kv_dtypes,
            )
        })
        .collect()
}
