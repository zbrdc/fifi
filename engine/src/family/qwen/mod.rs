//! The Qwen lineage: its children, each a spec, a recipe and a weight map over the shared engine.
//! What the children share and the engine does not (name conventions, chat template quirks and
//! layer kinds unique to the lineage) belongs here.

#[allow(
    dead_code,
    reason = "the factory wires the MLX and the opt-in CUDA executors (`cuda_decode`); the allow covers the pieces still reached only by tests until the family is qualified"
)]
pub(crate) mod flash_next;
/// The `qwen` family: which model a checkpoint is, and which starter serves it.
pub(crate) mod identity;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod quality_run;
#[allow(
    dead_code,
    reason = "the Q36 host reference serves later work; until it lands, only tests and the Mac reference run call it"
)]
pub mod qwen36;
#[cfg(any(
    feature = "native-cuda",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "routed streams and CUDA load list are CUDA-only")
)]
pub(crate) mod recipe;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod reuse_device_tests;
pub(crate) mod sensenova;
#[cfg(all(test, feature = "native-cuda"))]
mod serve_startup_tests;
