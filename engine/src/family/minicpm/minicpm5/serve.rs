//! The serving entry of the MiniCPM5 family: the engine start that `enginesrv` calls for a
//! `minicpm5` entry. The weights are one GGUF file; the tokenizer bundle comes from the same
//! file.
//!
//! One session per engine, driven by the shared `SerialDecode` executor over the shared
//! `DeviceStepper`. The model side is `RowsDeviceStep` over `MiniCPM5Step`: prompt rows run as
//! chunks of the row attention's launch limit, the walk reads every chunk's status word, and
//! non-greedy sampling draws through the shared shortlist and host sampler.
//!
//! The context is admitted from the device, not fixed: after the weights are resident the start
//! measures free VRAM, prices one position from the model's own KV geometry, and takes the
//! smaller of the requested limit, the trained limit and what the card can fund with a 2 GiB
//! reserve. The requested and effective limits, the constraining resource and the measured cost
//! are printed at load.

use std::path::Path;

use crate::{
    EngError, family::qwen::flash_next::factory::StartedEngine, sched::worker::ReadyNote,
    tokenizer::TokenizerBundle,
};

/// The server-family key a config names to select this family.
pub(crate) const FAMILY: &str = "minicpm5";

#[cfg(not(feature = "native-cuda"))]
pub(crate) fn start_minicpm5_engine(
    model_path: &Path,
    context_limit: Option<u32>,
    bundle: TokenizerBundle,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let _ = (
        model_path,
        context_limit,
        bundle,
        kv_cache,
        prefix_reuse,
        ready_note,
    );
    Err(EngError::BadRequest(
        "engine config: MiniCPM5 serves on CUDA; build with --features native-cuda on Linux".into(),
    ))
}

#[cfg(feature = "native-cuda")]
pub(crate) use device::start_minicpm5_engine;

#[cfg(feature = "native-cuda")]
mod device {
    use super::*;
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::minicpm::minicpm5::{
        ARCHITECTURE, CHUNK, MiniCPM5Spec, open_minicpm5_15b_a2b5,
    };
    use crate::family::step::layout::PositionEncoding;
    use crate::family::step::stepper::serial_reuse_gguf_disk;
    use crate::kernels::cuda::CudaContext;
    use std::rc::Rc;

    /// The reserve left free after the weights and the admitted state: allocator slack and the
    /// row scratch of a chunk. Not a model limit; a runtime headroom with its reason, read from the
    /// shared device policy table (`DEVICE.load_headroom * 2`, matching `admission.rs`).
    const RESERVE_BYTES: u64 = crate::family::mem::DEVICE.load_headroom.saturating_mul(2);

    /// The bytes one admitted position holds in every layer: K and V, f16, two KV heads of 128.
    pub(super) fn bytes_per_cell(spec: MiniCPM5Spec) -> u64 {
        spec.layers as u64 * spec.kv_heads * spec.head_dim * 2 * 2
    }

    fn validate_vocab(eos: &[u32], vocab: usize, spec: MiniCPM5Spec) -> Result<(), EngError> {
        if eos.is_empty() || eos.iter().any(|&id| id as usize >= vocab) {
            return Err(EngError::Checkpoint(
                "minicpm5 serve: EOS ids must be non-empty and within the vocabulary".into(),
            ));
        }
        if vocab > spec.vocab as usize {
            return Err(EngError::Checkpoint(
                "minicpm5 serve: the tokenizer vocabulary exceeds the checkpoint's".into(),
            ));
        }
        Ok(())
    }

    /// The effective context: the requested limit, the trained limit and the device capacity,
    /// whichever is smallest. The second value names the constraint for the load receipt.
    fn plan_cells(
        ctx: &CudaContext,
        weights_bytes: u64,
        wanted: Option<usize>,
        spec: MiniCPM5Spec,
    ) -> Result<(usize, &'static str), EngError> {
        let info = ctx.memory_info()?;
        let per_cell = bytes_per_cell(spec);
        let usable = (info.free as u64)
            .saturating_sub(weights_bytes)
            .saturating_sub(RESERVE_BYTES);
        let capacity = usize::try_from(usable / per_cell).unwrap_or(0);
        let trained = spec.context as usize;
        let requested = wanted.unwrap_or(trained).min(trained);
        if capacity < CHUNK {
            return Err(EngError::MemoryPlan(format!(
                "minicpm5 serve: {} bytes free cannot fund {} weight bytes, a {} byte reserve and \
                 one chunk of {} positions ({} bytes per position); requested context {}",
                info.free, weights_bytes, RESERVE_BYTES, CHUNK, per_cell, requested
            )));
        }
        let (cells, limit) = if requested <= capacity {
            (requested, "the requested limit")
        } else {
            (capacity, "device memory")
        };
        Ok((cells, limit))
    }

    /// Starts the engine thread for the GGUF at `model_path` (the file, or a directory with one
    /// MiniCPM5 GGUF). `context_limit` is the requested limit; `None` asks for the trained limit.
    pub(crate) fn start_minicpm5_engine(
        model_path: &Path,
        context_limit: Option<u32>,
        bundle: TokenizerBundle,
        kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        let files = crate::family::gguf_select::of_architecture(model_path, ARCHITECTURE)?;
        if files.len() > 1 {
            let others: Vec<String> = files[1..]
                .iter()
                .map(|file| file.path.display().to_string())
                .collect();
            eprintln!(
                "engine: serving {}, the largest of {} minicpm5 files; name one file as model_dir \
                 to choose another ({})",
                files[0].path.display(),
                files.len(),
                others.join(", ")
            );
        }
        let path = files[0].path.clone();
        let weights_bytes = std::fs::metadata(&path)
            .map_err(|error| {
                EngError::Checkpoint(format!("minicpm5 serve: {}: {error}", path.display()))
            })?
            .len();
        let text_identity = *bundle.identity();
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).map_err(|_| {
            EngError::Checkpoint("minicpm5 serve: the vocabulary exceeds usize".into())
        })?;
        let wanted = context_limit.map(|limit| limit as usize);
        let (engine, context) =
            spawn_planned_engine(CHUNK, ready_note, "minicpm5", move |_, announce| {
                let model = open_minicpm5_15b_a2b5(&path, None)?;
                let spec = model.spec();
                validate_vocab(&eos, vocab, spec)?;
                let ctx = Rc::new(CudaContext::with_admission(
                    &crate::family::project::cuda::served_admission(),
                )?);
                let (cells, limit) = plan_cells(&ctx, weights_bytes, wanted, spec)?;
                announce(u32::try_from(cells).unwrap_or(u32::MAX));
                let pos_enc = PositionEncoding::rotary(
                    spec.head_dim as usize,
                    spec.rope_theta,
                    1.0,
                    spec.context as usize,
                    [0, 0, 0],
                    None,
                );
                let numeric = format!(
                    "minicpm5-cuda-q4km-f16kv; {}",
                    crate::kernels::cuda::numeric_switches()
                );
                eprintln!(
                    "minicpm5 cuda: context requested={} effective={} constrained_by={} \
                     free_bytes={} weights_bytes={} bytes_per_cell={} prefix_reuse={}",
                    wanted
                        .unwrap_or(spec.context as usize)
                        .min(spec.context as usize),
                    cells,
                    limit,
                    ctx.memory_info().map(|info| info.free).unwrap_or(0),
                    weights_bytes,
                    bytes_per_cell(spec),
                    prefix_reuse
                );
                let step = model.device_step(Rc::clone(&ctx), cells)?;
                let (exec, session) = serial_reuse_gguf_disk(
                    step.into_device(),
                    eos,
                    vocab,
                    cells,
                    CHUNK,
                    FAMILY,
                    "step.minicpm5",
                    kv_cache.as_ref(),
                    prefix_reuse,
                    &path,
                    model.header(),
                    &text_identity,
                    &pos_enc,
                    numeric,
                )?;
                Ok((exec, session))
            })?;
        Ok(StartedEngine {
            engine,
            bundle,
            context_limit: context,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_family_key_is_the_chat_protocol_key() {
        assert!(
            crate::family::chat_protocols::protocols_for_family(FAMILY)
                .iter()
                .any(|protocol| protocol.name == FAMILY)
        );
    }

    #[test]
    fn bytes_per_cell_the_published_kv_geometry() {
        #[cfg(feature = "native-cuda")]
        assert_eq!(
            super::device::bytes_per_cell(crate::family::minicpm::minicpm5::MINICPM5_15B_A2B5),
            28 * 2 * 128 * 4
        );
    }
}
