//! NemoChonk's host step plugs into the shared serial decode session.

use std::path::Path;
use std::sync::Arc;

use crate::family::executor::StartedEngine;
use crate::{
    EngError,
    family::{
        NEMOCHONK_PROTOCOL, NEMOCHONK_TEMPLATE,
        engine_announce::bounded_context,
        executor::SerialDecode,
        kv_disk::{self, KvCacheSettings},
        session::{DecodeSession, POOLED_PREFIX_LIMITS},
        step::{
            layout::PositionEncoding,
            state_disk::{admit_host_entry_for, open_serial_disk_tier},
        },
    },
    sched::worker::{ReadyNote, spawn_engine_noted},
    tokenizer::tekken::{bundle_from_tekken_dir_with_template, bundle_from_tekken_for_gguf},
    weights::{
        GgufWeights, Hidden, MetaValue, gguf_identity_digest, pack_digest_with_manifests,
        sha256_hex, shared_header, shared_identity_header,
    },
};

pub(crate) use super::backend::{Backend, select_backend};
#[cfg(feature = "server")]
pub(crate) use super::backend::{has_checkpoint, select_gguf, weight_format};
use super::{
    FAMILY,
    backend::checkpoint_context,
    checkpoint::CheckpointManifest,
    step::{ServeStep, snapshot_shape},
    weights::{LIMITS, Weights},
};

// Process prompts in 16-row chunks so cold MoE experts stage once per chunk while allowing
// cancellation between chunks.
const PREFILL_PIECE: usize = 16;

/// The context the model was trained for, from its header.
fn trained_context(file: &Path) -> Result<u32, EngError> {
    let header = shared_header(file, LIMITS.max_header_bytes)?;
    match header.meta("nemochonk.context_length") {
        Some(MetaValue::U32(n)) if *n > 1 => Ok(*n),
        _ => Err(EngError::Checkpoint(
            "nemochonk: invalid context_length".into(),
        )),
    }
}

/// Resolve whether NemoChonk GGUF serving selects the CUDA path.
///
/// `FIFI_NEMOCHONK_CUDA=0` (or `false`/`off`/`no`) forces the host CPU fallback for explicit
/// rollback. An unset value keeps the build default (`native-cuda` on Linux).
pub(crate) fn resolve_cuda_enabled(env_override: Option<&str>, native_cuda: bool) -> bool {
    if !native_cuda {
        return false;
    }
    !matches!(
        env_override.map(str::trim),
        Some("0" | "false" | "off" | "no")
    )
}

pub(crate) fn cuda_enabled_for_gguf() -> bool {
    let raw = std::env::var("FIFI_NEMOCHONK_CUDA").ok();
    resolve_cuda_enabled(
        raw.as_deref(),
        cfg!(all(feature = "native-cuda", target_os = "linux")),
    )
}

/// Resolves opt-in `FIFI_NEMOCHONK_LOOP_STEP` selection (`FIFI_NEMOCHONK_CUDA=0` takes precedence).
pub(crate) fn resolve_loop_step_enabled(env_override: Option<&str>, cuda: bool) -> bool {
    if !cuda {
        return false;
    }
    matches!(
        env_override.map(str::trim),
        Some("1" | "true" | "on" | "yes")
    )
}

pub(crate) fn loop_step_enabled_for_gguf(cuda: bool) -> bool {
    let raw = std::env::var("FIFI_NEMOCHONK_LOOP_STEP").ok();
    resolve_loop_step_enabled(raw.as_deref(), cuda)
}

/// Returns whether the full-state disk tier may attach to the selected step path.
pub(crate) fn disk_tier_eligible(prefix_reuse: bool, loop_step: bool) -> bool {
    prefix_reuse && !loop_step
}

pub fn start_engine(
    model: &Path,
    tokenizer_dir: &Path,
    requested_context: Option<u32>,
    prefix_reuse: bool,
    kv_cache: Option<KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(StartedEngine, &'static str, bool), EngError> {
    let backend = select_backend(model)?;
    let (bundle, trained) = match &backend {
        Backend::Gguf(file) => (
            bundle_from_tekken_for_gguf(
                file,
                tokenizer_dir,
                NEMOCHONK_PROTOCOL,
                NEMOCHONK_TEMPLATE,
            )?,
            trained_context(file)?,
        ),
        Backend::Checkpoint(directory) => (
            bundle_from_tekken_dir_with_template(
                tokenizer_dir,
                NEMOCHONK_PROTOCOL,
                NEMOCHONK_TEMPLATE,
            )?,
            checkpoint_context(directory)?,
        ),
    };
    let (sampler_vocab, eos) = (
        bundle.vocab_size() as usize,
        bundle.eos_token_ids().to_vec(),
    );
    let text_identity = *bundle.identity();
    let limit = bounded_context(FAMILY, requested_context, trained)?;
    let cuda = cuda_enabled_for_gguf() && matches!(&backend, Backend::Gguf(_));
    let loop_step = loop_step_enabled_for_gguf(cuda);
    let metal = if !cuda && matches!(&backend, Backend::Gguf(_)) {
        super::metal_serve::metal_enabled_for_gguf()?
    } else {
        false
    };
    let backend_name = if cuda {
        "cuda"
    } else if metal {
        "metal"
    } else {
        "cpu"
    };
    if cuda {
        crate::family::mem::require_discrete_cuda_host(
            crate::family::mem::is_integrated_uma_host(),
        )?;
    }
    let kv_disk_armed = if disk_tier_eligible(prefix_reuse, loop_step) {
        kv_disk::plan_explicit_origin(kv_cache.as_ref(), FAMILY)?.is_some()
    } else {
        if kv_cache.is_some() {
            if loop_step {
                eprintln!(
                    "nemochonk: FIFI_NEMOCHONK_LOOP_STEP=1 keeps running-only snapshots; on-disk kv_cache stays inactive"
                );
            } else {
                eprintln!("nemochonk: prefix_reuse is off; on-disk kv_cache stays inactive");
            }
        }
        false
    };
    let engine = spawn_engine_noted(PREFILL_PIECE, ready_note, move |_| {
        let weights_hex =
            if prefix_reuse {
                match &backend {
                    Backend::Gguf(file) => {
                        let header = shared_identity_header(file, LIMITS.max_header_bytes)?;
                        sha256_hex(&gguf_identity_digest(&header, file, None).map_err(|e| {
                            EngError::Checkpoint(format!("nemochonk identity: {e}"))
                        })?)
                    }
                    Backend::Checkpoint(directory) => sha256_hex(&pack_digest_with_manifests(
                        directory,
                        Hidden::Skipped,
                        &["params.json", "consolidated.safetensors.index.json"],
                    )?),
                }
            } else {
                String::new()
            };
        let step = match &backend {
            #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
            Backend::Gguf(file) if metal => {
                let gguf = GgufWeights::open_any_type(file, LIMITS, None)?;
                let geometry = super::weights::validate_metadata(&gguf)?;
                ServeStep::open_metal(file, geometry, limit, PREFILL_PIECE)?
            }
            Backend::Gguf(file) => {
                let gguf = Arc::new(GgufWeights::open_any_type(file, LIMITS, None)?);
                ServeStep::open(Weights::open(gguf)?, cuda, loop_step, limit)?
            }
            Backend::Checkpoint(directory) => {
                let weights = Weights::open_checkpoint(CheckpointManifest::open(directory)?)?;
                ServeStep::open(weights, cuda, loop_step, limit)?
            }
        };
        let disk_tier = if disk_tier_eligible(prefix_reuse, loop_step) {
            let shape = snapshot_shape(step.geometry())?;
            let (label, adapter, backend_tag, numeric_path) = if cuda {
                (
                    "nemochonk cuda",
                    "nemochonk.cuda",
                    "cuda.single-card",
                    "nemochonk-cuda-f32-state-v1".to_owned(),
                )
            } else if metal {
                (
                    "nemochonk metal",
                    "nemochonk.metal",
                    "metal.apple-silicon",
                    "nemochonk-metal-f32-state-v1".to_owned(),
                )
            } else {
                (
                    "nemochonk cpu",
                    "nemochonk.cpu",
                    "cpu.host",
                    "nemochonk-cpu-f32-state-v1".to_owned(),
                )
            };
            open_serial_disk_tier(
                label,
                FAMILY,
                adapter,
                backend_tag,
                kv_cache.as_ref(),
                prefix_reuse,
                weights_hex,
                &text_identity,
                &shape,
                limit as usize,
                &PositionEncoding::None,
                PREFILL_PIECE,
                numeric_path,
                false,
            )?
        } else {
            None
        };
        let mut exec = SerialDecode::new(step, eos, sampler_vocab, limit as usize);
        if prefix_reuse {
            let admit = |b| admit_host_entry_for("a NemoChonk prefix state", "NemoChonk", b);
            exec = exec.with_reuse_limits(1, None, admit, POOLED_PREFIX_LIMITS);
            if let Some(tier) = disk_tier {
                exec = exec.with_disk_tier(tier);
            }
        }
        Ok((exec, DecodeSession::default()))
    })?;
    let started = StartedEngine {
        engine,
        bundle,
        context_limit: limit,
    };
    Ok((started, backend_name, kv_disk_armed))
}

#[cfg(test)]
mod tests {
    use super::{disk_tier_eligible, resolve_cuda_enabled, resolve_loop_step_enabled};

    #[test]
    fn cuda_rollback_override_disables_gguf_cuda_only_on_explicit_false() {
        assert!(resolve_cuda_enabled(None, true));
        assert!(resolve_cuda_enabled(Some("1"), true));
        assert!(resolve_cuda_enabled(Some(" true "), true));
        assert!(!resolve_cuda_enabled(Some("0"), true));
        assert!(!resolve_cuda_enabled(Some(" 0 "), true));
        assert!(!resolve_cuda_enabled(Some("false"), true));
        assert!(!resolve_cuda_enabled(Some("off"), true));
        assert!(!resolve_cuda_enabled(Some("no"), true));
        assert!(!resolve_cuda_enabled(None, false));
        assert!(!resolve_cuda_enabled(Some("1"), false));
    }

    #[test]
    fn loop_step_switch_stays_default_off_and_honors_cuda_rollback() {
        assert!(!resolve_loop_step_enabled(None, true));
        assert!(!resolve_loop_step_enabled(Some("0"), true));
        assert!(!resolve_loop_step_enabled(Some("false"), true));
        assert!(!resolve_loop_step_enabled(Some("off"), true));
        assert!(!resolve_loop_step_enabled(Some("maybe"), true));
        assert!(resolve_loop_step_enabled(Some("1"), true));
        assert!(resolve_loop_step_enabled(Some(" true "), true));
        assert!(resolve_loop_step_enabled(Some("on"), true));
        assert!(resolve_loop_step_enabled(Some("yes"), true));
        assert!(!resolve_loop_step_enabled(None, false));
        assert!(!resolve_loop_step_enabled(Some("1"), false));
        assert!(disk_tier_eligible(true, false));
        assert!(!disk_tier_eligible(true, true));
        assert!(!disk_tier_eligible(false, false));
    }
}
