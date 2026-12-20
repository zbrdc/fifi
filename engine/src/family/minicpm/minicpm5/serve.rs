//! The serving entry of the MiniCPM5 family: the engine start that `fifisrv` calls for a
//! `minicpm5` entry. The weights are one GGUF file; the tokenizer bundle comes from the same
//! file.
//!
//! Serving delegates directly to the shared `LoopStep`, `CardDevice`, and `PooledSessions` /
//! `SerialDecode` host in `family::step::card_device::start_minicpm5` so tensor-core multi-row
//! prefill, `Int8G32` KV, CUDA graph replay, progressive KV, Honeycomb prefix reuse, session
//! parking, and `TierPlan`/`ResourceLedger` accounting are inherited uniformly.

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
    use crate::family::minicpm::minicpm5::{ARCHITECTURE, MiniCPM5Spec, open_minicpm5_15b_a2b5};

    /// The bytes one admitted position holds in every F16 layer: K and V, f16, two KV heads of 128.
    #[cfg(test)]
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

    /// Starts the engine thread for the GGUF at `model_path` (the file, or a directory with one
    /// MiniCPM5 GGUF) through the shared `LoopStep` starter in `family::step::card_device`.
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
        let preview = open_minicpm5_15b_a2b5(&path, None)?;
        let spec = preview.spec();
        drop(preview);
        let text_identity = *bundle.identity();
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).map_err(|_| {
            EngError::Checkpoint("minicpm5 serve: the vocabulary exceeds usize".into())
        })?;
        validate_vocab(&eos, vocab, spec)?;
        let (engine, context) = crate::family::step::card_device::start_minicpm5(
            path,
            ready_note,
            eos,
            vocab,
            text_identity,
            kv_cache,
            context_limit,
            prefix_reuse,
        )?;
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
