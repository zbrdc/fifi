//! The serving entry of the Raon-1 family: the engine start that `enginesrv` calls for a
//! `raon1` entry. The weights are one GGUF file; the tokenizer bundle comes from the same file.
//!
//! One session per engine, driven by the shared [`SerialDecode`] executor with prompt reuse over
//! [`DecodeSession`]. The model side is [`RaonStep`], the shared [`DeviceStepper`] over
//! [`Raon1Device`]: prompt rows run as chunks without the head, greedy decode picks tokens on the
//! device when the embedding table is resident, non-greedy requests with `top_k <= 20` or open
//! vocabulary draw via the host-equal device shortlist and softmax-mass certificate, and other
//! requests read the logits row back to the host sampler.

use std::path::Path;

use crate::{
    EngError, family::qwen::flash_next::factory::StartedEngine, sched::worker::ReadyNote,
    tokenizer::TokenizerBundle,
};

/// The server-family key a config names to select this family.
pub(crate) const FAMILY: &str = "raon1";

/// Starts the engine thread for the GGUF at `model_path` (the file, or a directory with one
/// Raon-1 GGUF). `context_limit` is the configured limit; `None` derives it from device memory.
#[cfg(not(feature = "native-cuda"))]
pub(crate) fn start_raon1_engine(
    model_path: &Path,
    context_limit: Option<u32>,
    bundle: TokenizerBundle,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let _ = (model_path, context_limit, bundle, kv_cache, prefix_reuse, ready_note);
    Err(EngError::BadRequest(
        "engine config: Raon-1 serves on CUDA; build with --features native-cuda on Linux".into(),
    ))
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use device::RaonStep;
#[cfg(feature = "native-cuda")]
pub(crate) use device::start_raon1_engine;

#[cfg(feature = "native-cuda")]
mod device {
    use super::*;
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::raon::raon1::cuda::{CHUNK, HeadRows, Raon1Device};
    use crate::family::session::Kept;
    #[cfg(test)]
    use crate::family::step::stepper::DeviceStepper;
    use crate::family::step::stepper::{DeviceStep, ShortlistIo, serial_reuse_gguf_disk};

    /// The served stepper of Raon-1: shared position/generation/failure tracking over
    /// [`Raon1Device`].
    #[cfg(test)]
    pub(crate) type RaonStep = DeviceStepper<Raon1Device>;

    impl DeviceStep for Raon1Device {
        const OPERATION: &'static str = "raon1";

        fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
            self.feed(tokens, pos, HeadRows::None)?;
            Ok(())
        }

        fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
            self.step_decode(token, pos)
        }

        fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
            Some(self.shortlist_io())
        }

        fn takes_tokens(&self) -> bool {
            self.takes_tokens()
        }

        fn decode_token(
            &mut self,
            token: u32,
            pos: usize,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            self.decode_token(token, pos, sampler_vocab)
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.reset()
        }

        fn reset_running(&mut self) -> Result<(), EngError> {
            self.reset_running()
        }

        fn kept_bytes(&self) -> u64 {
            self.kept_bytes()
        }

        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            self.keep(rows)
        }

        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            self.put_back(kept)
        }

        fn step_state(
            &self,
        ) -> Option<(&crate::family::step::state::State, &crate::kernels::cuda::DeviceStream)>
        {
            Some(self.step_state())
        }

        fn after_state_import(&mut self) {
            self.clear_cursor();
        }

        fn export_snapshot(
            &self,
            rows: usize,
        ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
            Raon1Device::export_snapshot(self, rows).map(Some)
        }

        fn import_snapshot(
            &mut self,
            snap: &crate::family::step::snapshot::StateSnapshot,
        ) -> Result<(), EngError> {
            Raon1Device::import_snapshot(self, snap)
        }

        fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
            self.moe_heat_report()
        }
    }

    /// The engine thread loads the model and announces the context it planned once validated.
    pub(crate) fn start_raon1_engine(
        model_path: &Path,
        context_limit: Option<u32>,
        bundle: TokenizerBundle,
        kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        let (_, files) = crate::family::gguf_select::candidates(model_path)?;
        let path = files
            .first()
            .map(|file| file.path.clone())
            .ok_or_else(|| EngError::Checkpoint("raon1 serve: no GGUF file found".into()))?;
        let text_identity = *bundle.identity();
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).map_err(|_| {
            EngError::Checkpoint("raon1 serve: the vocabulary exceeds usize".into())
        })?;
        let wanted = context_limit.map(|limit| limit as usize);
        let (engine, context) =
            spawn_planned_engine(CHUNK, ready_note, "raon1", move |_, announce| {
                let model = Raon1Device::load(&path, wanted, &mut |_| {})?;
                if eos.is_empty() || eos.iter().any(|&id| id as usize >= model.vocab()) {
                    return Err(EngError::Checkpoint(
                        "raon1 serve: EOS ids must be non-empty and within the vocabulary".into(),
                    ));
                }
                if vocab > model.vocab() {
                    return Err(EngError::Checkpoint(
                        "raon1 serve: the tokenizer vocabulary exceeds the checkpoint's".into(),
                    ));
                }
                let (cells, header, pos_enc) = (model.cells(), model.weights_header().clone(), model.position_encoding());
                announce(u32::try_from(cells).unwrap_or(u32::MAX));
                serial_reuse_gguf_disk(
                    model, eos, vocab, cells, CHUNK, FAMILY, "step.raon1",
                    kv_cache.as_ref(), prefix_reuse, &path, &header, &text_identity, &pos_enc,
                    format!("raon1-cuda-f16-mla; {}", crate::kernels::cuda::numeric_switches()),
                )
            })?;
        Ok(StartedEngine { engine, bundle, context_limit: context })
    }
}
