//! Flash-Next CUDA stepper adapter over the shared [`SerialDecode`] executor.
//!
//! [`FlashStepper`] bridges a [`ResumesState`] driver onto [`TokenStepper`] (`Kept` boundary
//! packing, arena generation tracking, expert-bank prefill reports, and per-turn rung diagnostics),
//! and [`FlashCudaExecutor`] is a type alias for [`SerialDecode<FlashStepper<S>>`].

use std::sync::Arc;

use crate::{
    EngError,
    family::{
        executor::SerialDecode,
        sampler::Sampler,
        session::{DecodeSession, Kept, PrefixIdentity, StoreLimits, TokenStepper},
    },
};

use super::driver::{ResumeSnapshot, ResumesState, StateSlot};
use super::resume;

type Result<T> = std::result::Result<T, EngError>;

/// Tokenizer-derived generation rules handed to [`SerialDecode`].
pub(in super::super) struct CudaRules {
    pub(in super::super) eos: Arc<[u32]>,
    pub(in super::super) sampler_vocab: usize,
}

const RESUME_LIMITS: StoreLimits = StoreLimits {
    roots: 0,
    entries: 2,
};

const RESUME_BLOCK_SPACING: usize = 64;

#[cfg(test)]
fn resume_limits(on: bool) -> StoreLimits {
    if on {
        RESUME_LIMITS
    } else {
        StoreLimits::default()
    }
}

#[cfg(test)]
fn resume_spacing(on: bool, spacing: usize) -> Option<usize> {
    if on {
        Some(spacing)
    } else {
        crate::family::session::prefix_block_spacing()
    }
}

/// [`TokenStepper`] adapter wrapping a Flash-Next [`ResumesState`] driver for [`SerialDecode`].
pub(in super::super) struct FlashStepper<S> {
    driver: S,
    slot_tags: Vec<StateSlot>,
    #[cfg(test)]
    last_turn_line: Option<String>,
}

impl<S> FlashStepper<S> {
    fn new(driver: S) -> Self {
        Self {
            driver,
            slot_tags: Vec::new(),
            #[cfg(test)]
            last_turn_line: None,
        }
    }
}

impl<S: ResumesState> TokenStepper for FlashStepper<S> {
    const OPERATION: &'static str = S::OPERATION;

    fn feed(&mut self, token: u32) -> Result<()> {
        self.driver.feed(token)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<()> {
        self.driver.feed_rows(tokens)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
        self.driver.logits(token)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32> {
        self.driver.next_token(token, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.driver.fed()
    }

    fn reset(&mut self) -> Result<()> {
        self.driver.reset()
    }

    fn kept_bytes(&self) -> Option<u64> {
        resume::on().then(|| self.driver.resume_host_bytes())
    }

    fn keep(&mut self) -> Result<Kept> {
        let snap = self.driver.save_resume()?;
        let has_ple = !snap.ple_history.is_empty() || !snap.ple_ring.is_empty();
        let mut tags = Vec::with_capacity(snap.parts.len());
        let mut parts = Vec::with_capacity(snap.parts.len() + usize::from(has_ple) * 2);
        for (slot, bytes) in snap.parts {
            tags.push(slot);
            parts.push(bytes);
        }
        if has_ple {
            let mut history_bytes = Vec::with_capacity(snap.ple_history.len() * 4);
            for tok in snap.ple_history {
                history_bytes.extend_from_slice(&tok.to_le_bytes());
            }
            let mut ring_bytes = Vec::with_capacity(snap.ple_ring.len() * 4);
            for val in snap.ple_ring {
                ring_bytes.extend_from_slice(&val.to_le_bytes());
            }
            parts.push(history_bytes);
            parts.push(ring_bytes);
        }
        self.slot_tags = tags;
        Ok(Kept {
            rows: snap.pos,
            parts,
        })
    }

    fn put_back(&mut self, kept: &Kept) -> Result<()> {
        let slot_count = self.slot_tags.len();
        if kept.parts.len() != slot_count && kept.parts.len() != slot_count + 2 {
            return Err(EngError::Checkpoint(format!(
                "Flash-Next resume snapshot holds {} parts, expected {} or {}",
                kept.parts.len(),
                slot_count,
                slot_count + 2
            )));
        }
        let parts: Vec<(StateSlot, Vec<u8>)> = self
            .slot_tags
            .iter()
            .copied()
            .zip(kept.parts[..slot_count].iter().cloned())
            .collect();
        let (ple_history, ple_ring) = if kept.parts.len() == slot_count + 2 {
            let hist_raw = &kept.parts[slot_count];
            let ring_raw = &kept.parts[slot_count + 1];
            if !hist_raw.len().is_multiple_of(4) || !ring_raw.len().is_multiple_of(4) {
                return Err(EngError::Checkpoint(
                    "Flash-Next resume PLE buffers are not 4-byte aligned".to_string(),
                ));
            }
            let history = hist_raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            let ring = ring_raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            (history, ring)
        } else {
            (Vec::new(), Vec::new())
        };
        self.driver.restore_resume(&ResumeSnapshot {
            parts,
            pos: kept.rows,
            ple_history,
            ple_ring,
        })
    }

    fn kept_generation(&self) -> u64 {
        self.driver.resume_generation()
    }

    fn stepper_prefill_bank_report(&self) -> Option<crate::sched::job::PrefillBankReport> {
        ResumesState::bank_snapshot(&self.driver)
    }

    fn on_turn_end(&mut self, aborted: bool) {
        if aborted {
            self.driver.discard_decode_step();
        }
        let Some(line) = self.driver.rung_miss_line() else {
            return;
        };
        let line = if aborted {
            format!("{line} (turn aborted)")
        } else {
            line
        };
        #[cfg(test)]
        {
            self.last_turn_line = Some(line.clone());
        }
        eprintln!("{line}");
    }
}

/// Shared [`SerialDecode`] executor specialized to [`FlashStepper`].
pub(in super::super) type FlashCudaExecutor<S> = SerialDecode<FlashStepper<S>>;

impl<S: ResumesState> FlashCudaExecutor<S> {
    /// Builds the shared [`SerialDecode`] executor and initial [`DecodeSession`].
    pub(in super::super) fn open(
        driver: S,
        rules: CudaRules,
        _identity: PrefixIdentity,
    ) -> Result<(Self, DecodeSession)> {
        Self::build_with_budget(driver, rules, resume::HOST_BUDGET_BYTES, resume::on())
    }

    /// Builds the executor unarmed regardless of `INFERENCE_FLASH_NEXT_PREFIX_RESUME`.
    pub(in super::super) fn without_prefix_resume(
        driver: S,
        rules: CudaRules,
        _identity: PrefixIdentity,
    ) -> Result<(Self, DecodeSession)> {
        Self::build_with_budget(driver, rules, resume::HOST_BUDGET_BYTES, false)
    }

    fn build_with_budget(
        driver: S,
        rules: CudaRules,
        host_budget: u64,
        armed: bool,
    ) -> Result<(Self, DecodeSession)> {
        if rules.sampler_vocab == 0 {
            return Err(EngError::Checkpoint(
                "Flash-Next CUDA: the sampler vocabulary must be above 0".to_string(),
            ));
        }
        let context_limit = driver.positions();
        let mut exec = SerialDecode::new(
            FlashStepper::new(driver),
            rules.eos.to_vec(),
            rules.sampler_vocab,
            context_limit,
        );
        if armed {
            exec = exec
                .with_reuse_limits(1, Some(host_budget), |_| Ok(()), RESUME_LIMITS)
                .with_recent_longer_protection()
                .with_block_spacing(RESUME_BLOCK_SPACING);
        }
        Ok((exec, DecodeSession::default()))
    }

    #[cfg(test)]
    pub(in super::super) fn stepper(&mut self) -> &mut S {
        &mut self.step_mut().driver
    }

    #[cfg(test)]
    pub(in super::super) fn stepper_ref(&self) -> &S {
        &self.step().driver
    }

    #[cfg(test)]
    pub(in super::super) fn last_turn_line(&self) -> Option<&str> {
        self.step().last_turn_line.as_deref()
    }

    #[cfg(test)]
    pub(in super::super) fn with_host_budget_for_tests(
        driver: S,
        rules: CudaRules,
        host_budget: u64,
    ) -> Result<(Self, DecodeSession)> {
        Self::build_with_budget(driver, rules, host_budget, resume::on())
    }

    #[cfg(test)]
    pub(in super::super) fn with_block_spacing_for_tests(self, spacing: usize) -> Self {
        self.with_block_spacing(spacing)
    }

    #[cfg(test)]
    pub(in super::super) fn with_armed_for_tests(self, armed: bool) -> Self {
        if armed {
            self
        } else {
            self.without_reuse()
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod worker_tests;
