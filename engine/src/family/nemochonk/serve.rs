//! NemoChonk's host step plugs into the shared serial decode session.

use std::path::Path;
use std::sync::Arc;

pub(crate) use crate::family::qwen::flash_next::factory::StartedEngine;
use crate::{
    EngError,
    family::{
        NEMOCHONK_PROTOCOL, NEMOCHONK_TEMPLATE, engine_announce::bounded_context,
        executor::SerialDecode, session::DecodeSession,
    },
    sched::worker::{ReadyNote, spawn_engine_noted},
    tokenizer::tekken::{bundle_from_tekken_dir_with_template, bundle_from_tekken_for_gguf},
    weights::{GgufWeights, MetaValue, shared_header},
};

use super::{
    FAMILY,
    step::Step,
    weights::{LIMITS, Weights},
};
pub(crate) use crate::weights::nemochonk_backend::{
    Backend, has_checkpoint, select_backend, select_gguf, weight_format,
};
use crate::weights::{
    nemochonk_backend::checkpoint_context, nemochonk_checkpoint::CheckpointManifest,
};

// Every row is a synchronous host forward; allow cancellation between rows.
const PREFILL_PIECE: usize = 1;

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

pub(crate) fn start_engine(
    model: &Path,
    tokenizer_dir: &Path,
    requested_context: Option<u32>,
    ready_note: ReadyNote,
) -> Result<(StartedEngine, bool), EngError> {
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
    let limit = bounded_context(FAMILY, requested_context, trained)?;
    let cuda = cfg!(all(feature = "native-cuda", target_os = "linux"))
        && matches!(&backend, Backend::Gguf(_));
    if cuda {
        crate::family::project::nemo::require_discrete_cuda_host(
            crate::family::mem::is_integrated_uma_host(),
        )?;
    }
    let engine = spawn_engine_noted(PREFILL_PIECE, ready_note, move |_| {
        let weights = match &backend {
            Backend::Gguf(file) => {
                let gguf = Arc::new(GgufWeights::open_any_type(file, LIMITS, None)?);
                Weights::open(gguf)?
            }
            Backend::Checkpoint(directory) => {
                Weights::open_checkpoint(CheckpointManifest::open(directory)?)?
            }
        };
        let step = Step::open_for_serve(weights, cuda, limit)?;
        let exec = SerialDecode::new(step, eos, sampler_vocab, limit as usize);
        Ok((exec, DecodeSession::default()))
    })?;
    let started = StartedEngine {
        engine,
        bundle,
        context_limit: limit,
    };
    Ok((started, cuda))
}
