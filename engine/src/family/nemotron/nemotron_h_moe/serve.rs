//! Server factory and unified `ExecutorOps` adapter for `nemotron_h_moe` GGUF models.
//!
//! Composes Fifi's shared serving infrastructure with zero parallel implementations:
//! - `SerialDecode<Step>` + `DecodeSession` (execution, cancellation, sampling, grammar)
//! - `HostSnapshotReuse` + `HostStoreDisk` (`step-state-v2`) via `impl_host_snapshot_reuse_ops!`
//!   (tenant-scoped prefix isolation, persistent KV-disk restore across restart, `SharedDiskBudget`)
//! - `ResourceLedger` binding across both `HostStepState` and `HostSnapshotReuse`
//! - `tokenizer::gguf::bundle_from_gguf` (`gpt2` + `tekken`)
//! - `bounded_context` + `spawn_engine_noted`

use std::{path::Path, sync::Arc};

pub(crate) use crate::family::executor::StartedEngine;
use crate::{
    EngError,
    family::{
        engine_announce::bounded_context,
        executor::{ExecutorOps, GenerationState, SerialDecode},
        kv_disk::KvCacheSettings,
        mem::resource_ledger::ResourceLedger,
        session::{DecodeSession, POOLED_PREFIX_LIMITS, SaveKind, TokenStepper},
        step::state_disk::{HostSnapshotReuse, impl_host_snapshot_reuse_ops},
    },
    sched::worker::{ReadyNote, spawn_engine_noted},
    tokenizer::{DecodeBatch, gguf::bundle_from_gguf},
};

use super::{
    FAMILY,
    step::Step,
    weights::{Weights, select_gguf},
};

// Every token runs synchronously on the host reference path; allow cancellation between tokens.
const PREFILL_PIECE: usize = 1;

/// Thin `ExecutorOps` wrapper composing `SerialDecode<Step>` with shared `HostSnapshotReuse`,
/// `HostStoreDisk` (`step-state-v2`), `SharedDiskBudget`, tenant scoping, and `ResourceLedger`.
pub(crate) struct NemotronHMoeExec {
    inner: SerialDecode<Step>,
    reuse: Option<HostSnapshotReuse>,
}

impl NemotronHMoeExec {
    pub(crate) fn new(
        step: Step,
        eos: Vec<u32>,
        sampler_vocab: usize,
        context_limit: usize,
        mut reuse: Option<HostSnapshotReuse>,
    ) -> Self {
        let ledger = step.resource_ledger_arc();
        if let Some(r) = reuse.as_mut() {
            r.attach_resource_ledger(&ledger);
        }
        Self {
            inner: SerialDecode::new(step, eos, sampler_vocab, context_limit),
            reuse,
        }
    }
}

impl ExecutorOps for NemotronHMoeExec {
    type Session = DecodeSession;

    fn enforces_output_constraints(&self) -> bool {
        self.inner.enforces_output_constraints()
    }

    fn residency_degradation(&self) -> Option<String> {
        self.inner.residency_degradation()
    }

    fn check_prompt(&self, prompt_tokens: usize) -> Result<(), EngError> {
        self.inner.check_prompt(prompt_tokens)
    }

    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
        self.inner.history(st)
    }

    fn state_positions(&self, st: &Self::Session) -> Option<(usize, Option<u32>)> {
        self.inner.state_positions(st)
    }

    fn reset(&mut self, st: &mut Self::Session) -> Result<(), EngError> {
        self.inner.reset(st)
    }

    fn reset_for_request(
        &mut self,
        st: &mut Self::Session,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    ) -> Result<(), EngError> {
        self.inner
            .reset_for_request(st, prompt_tokens, completion_limit, has_prefix_boundary)
    }

    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<(), EngError> {
        self.inner.prefill(st, toks)
    }

    fn prefill_for_decode(
        &mut self,
        st: &mut Self::Session,
        toks: &[u32],
    ) -> Result<(), EngError> {
        self.inner.prefill_for_decode(st, toks)
    }

    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        self.inner.decode(st, generation)
    }

    fn boundary(&mut self, st: &mut Self::Session) {
        self.inner.boundary(st);
    }

    impl_host_snapshot_reuse_ops!(reuse);

    fn save_prefix(
        &mut self,
        st: &Self::Session,
        key: &[u32],
        kind: SaveKind,
    ) -> Result<bool, EngError> {
        let Some(reuse) = self.reuse.as_mut() else {
            return Ok(false);
        };
        let fed = self.inner.step().fed();
        let inner = &mut self.inner;
        reuse.save(st, fed, key, kind, FAMILY, || {
            inner.step_mut().export_state_snapshot()
        })
    }

    fn restore_prefix(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
    ) -> Result<usize, EngError> {
        let Some(reuse) = self.reuse.as_mut() else {
            return Ok(0);
        };
        let inner = &mut self.inner;
        reuse.restore(st, prompt, |snap| {
            inner.step_mut().import_state_snapshot(snap)
        })
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(self.inner.step().resource_ledger_arc())
    }
}

pub(crate) fn start_engine(
    model_dir: &Path,
    requested_context: Option<u32>,
    prefix_reuse: bool,
    kv_cache: Option<&KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(StartedEngine, bool), EngError> {
    let file = select_gguf(model_dir)?;
    let bundle = bundle_from_gguf(&file)?;
    let text_identity = *bundle.identity();
    let (sampler_vocab, eos) = (
        bundle.vocab_size() as usize,
        bundle.eos_token_ids().to_vec(),
    );
    let weights = Weights::open(&file)?;
    let trained = weights.spec().context_length;
    let limit = bounded_context(FAMILY, requested_context, trained)?;
    let kv_cache_owned = kv_cache.cloned();
    let kv_disk_armed = if prefix_reuse {
        crate::family::kv_disk::plan_explicit_origin(kv_cache_owned.as_ref(), FAMILY)?.is_some()
    } else {
        false
    };
    let engine = spawn_engine_noted(PREFILL_PIECE, ready_note, move |_| {
        let model_path = weights.path().to_path_buf();
        let step = Step::open(weights, limit as usize)?;
        let reuse = if prefix_reuse {
            let weights_hex = crate::weights::sha256_hex(&crate::weights::pack_digest(
                &model_path,
                crate::weights::Hidden::Skipped,
            )?);
            Some(HostSnapshotReuse::open_explicit(
                FAMILY,
                FAMILY,
                "step.nemotron_h_moe",
                "cpu.reference",
                kv_cache_owned.as_ref(),
                true,
                weights_hex,
                &text_identity,
                step.state_layout(),
                "f32.host".to_string(),
                POOLED_PREFIX_LIMITS,
            )?)
        } else {
            None
        };
        let exec = NemotronHMoeExec::new(step, eos, sampler_vocab, limit as usize, reuse);
        Ok((exec, DecodeSession::default()))
    })?;
    Ok((
        StartedEngine {
            engine,
            bundle,
            context_limit: limit,
        },
        kv_disk_armed,
    ))
}
