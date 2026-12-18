//! Nemotron `ExecutorOps` adapter. It consumes tokens before publishing them.
//!
//! Entry-count weight caching and context capacity do not bound total serving bytes.
//! Retained pristine tensors, live replacements, cached weights, and forward scratch coexist.

use std::{marker::PhantomData, sync::atomic::Ordering};

use super::exec::{NemotronFork, NemotronStack, WeightSource};
use crate::{
    EngError,
    family::executor::{ExecutorOps, GenerationState},
    tokenizer::{DecodeBatch, DecodeFinish},
};

struct PendingDecode {
    token: u32,
    eos: bool,
    finish: Option<DecodeFinish>,
    need_logits: bool,
    tokens: Vec<u32>,
}

pub(crate) struct NemotronSession<S> {
    stack: NemotronStack<S>,
    history: Vec<u32>,
    finished: bool,
}

impl<S: WeightSource> NemotronSession<S> {
    fn clear(&mut self) {
        self.stack.reset();
        self.history.clear();
        self.finished = false;
    }

    #[cfg(test)]
    pub(super) fn stack(&self) -> &NemotronStack<S> {
        &self.stack
    }

    #[cfg(test)]
    pub(super) fn stack_mut(&mut self) -> &mut NemotronStack<S> {
        &mut self.stack
    }
}

pub(crate) struct NemotronExecutor<S> {
    eos: Vec<u32>,
    vocab_size: u32,
    context_limit: usize,
    max_seqs: usize,
    ledger: std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    fork: NemotronFork<S>,
    source: PhantomData<fn() -> S>,
}

impl<S: WeightSource> NemotronExecutor<S> {
    pub(crate) fn new(
        stack: NemotronStack<S>,
        eos: Vec<u32>,
    ) -> Result<(Self, NemotronSession<S>), EngError> {
        Self::new_with_max_seqs(stack, eos, 1)
    }

    pub(crate) fn new_with_max_seqs(
        stack: NemotronStack<S>,
        eos: Vec<u32>,
        max_seqs: usize,
    ) -> Result<(Self, NemotronSession<S>), EngError> {
        if max_seqs == 0 {
            return Err(bad("max_seqs must be positive"));
        }
        let vocab_size = stack.vocab_size();
        let context_limit = usize::try_from(stack.context_capacity())
            .map_err(|_| bad("context capacity exceeds host limits"))?;
        if eos.is_empty() || eos.iter().any(|&id| id >= vocab_size) {
            return Err(bad("EOS ids must be non-empty and within vocabulary"));
        }
        if stack.state().position() != 0
            || stack.logits().is_some()
            || stack.last_prediction().is_some()
        {
            return Err(bad("executor requires a pristine stack"));
        }
        let ledger = crate::family::mem::resource_ledger::ResourceLedger::host_arc();
        stack.bind_resource_ledger(&ledger);
        let fork = stack.fork_handle();
        Ok((
            Self {
                eos,
                vocab_size,
                context_limit,
                max_seqs,
                ledger,
                fork,
                source: PhantomData,
            },
            NemotronSession {
                stack,
                history: Vec::new(),
                finished: false,
            },
        ))
    }

    fn cancel(
        st: &mut NemotronSession<S>,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        st.clear();
        let text = generation.decoder.finish()?;
        Ok(DecodeBatch {
            tokens: Vec::new(),
            text,
            finish: Some(DecodeFinish::Cancelled),
        })
    }

    fn prefill_inner(&self, st: &mut NemotronSession<S>, toks: &[u32]) -> Result<(), EngError> {
        if st.finished || toks.is_empty() {
            return Err(bad(
                "prefill requires an unfinished session and non-empty tokens",
            ));
        }
        if toks.iter().any(|&id| id >= self.vocab_size) {
            return Err(bad("prompt token exceeds vocabulary"));
        }
        let length = st
            .history
            .len()
            .checked_add(toks.len())
            .ok_or_else(|| bad("prompt history length overflow"))?;
        if length >= self.context_limit {
            return Err(EngError::ContextLimit(
                "Nemotron prompt must be shorter than context_limit".into(),
            ));
        }
        st.history.try_reserve(toks.len()).map_err(|_| memory())?;
        st.stack.prefill(toks)?;
        st.history.extend_from_slice(toks);
        Ok(())
    }

    fn prepare_decode(
        &self,
        st: &mut NemotronSession<S>,
        generation: &mut GenerationState,
    ) -> Result<PendingDecode, EngError> {
        let banned = generation.min_tokens_remaining() > 0;
        if banned {
            generation.sampler.set_banned_tokens(&self.eos);
        }
        let sampled = if let Some(logits) = st.stack.logits() {
            generation.sampler.sample(logits)
        } else if can_use_device_greedy(&generation.sampler) {
            match st.stack.last_prediction() {
                Some(token) => generation
                    .sampler
                    .accept_device_greedy(token)
                    .map(|()| token),
                None => Err(bad("prefill prediction is missing")),
            }
        } else {
            st.stack
                .ensure_logits()
                .and_then(|logits| generation.sampler.sample(logits))
        };
        if banned {
            generation.sampler.set_banned_tokens(&[]);
        }
        let token = sampled?;
        if token >= self.vocab_size {
            return Err(EngError::Backend {
                operation: "nemotron35_sample",
                message: format!(
                    "sampled token {token} exceeds vocabulary size {}",
                    self.vocab_size
                ),
            });
        }
        st.history.try_reserve(1).map_err(|_| memory())?;
        let mut tokens = Vec::new();
        tokens.try_reserve_exact(1).map_err(|_| memory())?;
        let eos = self.eos.contains(&token);
        let finish = if eos {
            Some(DecodeFinish::Stop)
        } else if generation.remaining_tokens() == Some(1)
            || st.history.len() == self.context_limit - 1
        {
            Some(DecodeFinish::Length)
        } else {
            None
        };
        let eos_banned_next = !eos && generation.min_tokens_remaining() > 1;
        let need_logits =
            finish.is_none() && (eos_banned_next || !can_use_device_greedy(&generation.sampler));
        Ok(PendingDecode {
            token,
            eos,
            finish,
            need_logits,
            tokens,
        })
    }

    fn finish_decode(
        st: &mut NemotronSession<S>,
        generation: &mut GenerationState,
        token: u32,
        eos: bool,
        finish: Option<DecodeFinish>,
        mut tokens: Vec<u32>,
    ) -> Result<DecodeBatch, EngError> {
        if generation.cancel.load(Ordering::SeqCst) {
            return Self::cancel(st, generation);
        }
        let mut text = if eos {
            String::new()
        } else {
            generation.decoder.push(token)?
        };
        if finish.is_some() {
            text.push_str(&generation.decoder.finish()?);
        }
        st.history.push(token);
        if !eos {
            generation.record_generated(1);
        }
        st.finished = finish.is_some();
        tokens.push(token);
        Ok(DecodeBatch {
            tokens,
            text,
            finish,
        })
    }

    fn decode_inner(
        &self,
        st: &mut NemotronSession<S>,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        if st.finished || st.history.is_empty() {
            return Err(bad("decode requires prefill and an unfinished session"));
        }
        if generation.cancel.load(Ordering::SeqCst) {
            return Self::cancel(st, generation);
        }
        if generation.remaining_tokens() == Some(0) || st.history.len() >= self.context_limit {
            let text = generation.decoder.finish()?;
            st.finished = true;
            return Ok(DecodeBatch {
                tokens: Vec::new(),
                text,
                finish: Some(DecodeFinish::Length),
            });
        }
        let pending = self.prepare_decode(st, generation)?;
        st.stack
            .step_for_decode(pending.token, pending.need_logits)?;
        Self::finish_decode(
            st,
            generation,
            pending.token,
            pending.eos,
            pending.finish,
            pending.tokens,
        )
    }

    fn batch_eligible(
        &self,
        sessions: &[&mut NemotronSession<S>],
        generations: &[&mut GenerationState],
    ) -> bool {
        sessions.len() >= 2
            && sessions.iter().all(|st| {
                !st.finished
                    && !st.history.is_empty()
                    && st.history.len() < self.context_limit
                    && st.stack.supports_exact_batch()
            })
            && generations.iter().all(|generation| {
                !generation.cancel.load(Ordering::SeqCst)
                    && generation.remaining_tokens() != Some(0)
            })
    }
    fn clear_on_error<T>(
        r: Result<T, EngError>,
        st: &mut NemotronSession<S>,
    ) -> Result<T, EngError> {
        if r.as_ref()
            .is_err_and(|e| !matches!(e, EngError::Backend { .. }))
        {
            st.clear();
        }
        r
    }
}

impl<S: WeightSource> ExecutorOps for NemotronExecutor<S> {
    type Session = NemotronSession<S>;

    /// Both host and CUDA backends honour output constraints: unconstrained and pre-trigger
    /// greedy steps use the device prediction directly while non-greedy sampling, logit modifiers,
    /// logprobs, sample capture, and active grammar masks draw through `Sampler::sample`.
    fn enforces_output_constraints(&self) -> bool {
        true
    }

    fn max_seqs(&self) -> usize {
        self.max_seqs
    }

    fn new_session(&mut self) -> Result<Self::Session, EngError> {
        let stack = self.fork.new_stack()?;
        stack.bind_resource_ledger(&self.ledger);
        Ok(NemotronSession {
            stack,
            history: Vec::new(),
            finished: false,
        })
    }

    fn decode_window(
        &mut self,
        sessions: &mut [&mut Self::Session],
        generations: &mut [&mut GenerationState],
    ) -> Result<Vec<std::result::Result<DecodeBatch, EngError>>, EngError> {
        if sessions.is_empty()
            || sessions.len() != generations.len()
            || sessions.len() > self.max_seqs
        {
            return Err(bad(
                "a decode window needs equal nonempty slices within max_seqs",
            ));
        }
        if !self.batch_eligible(sessions, generations) {
            let mut results = Vec::with_capacity(sessions.len());
            for (session, generation) in sessions.iter_mut().zip(generations.iter_mut()) {
                results.push(self.decode(&mut **session, generation));
            }
            return Ok(results);
        }
        let count = sessions.len();
        let direct = sessions[0].stack.direct_window_rows();
        let mut results: Vec<Option<Result<DecodeBatch, EngError>>> =
            (0..count).map(|_| None).collect();
        let mut active = Vec::with_capacity(count);
        for index in 0..count {
            let st = &mut *sessions[index];
            let generation = &mut *generations[index];
            match self.prepare_decode(st, generation) {
                Ok(pending) => active.push((index, pending)),
                Err(error) => {
                    if !matches!(&error, EngError::Backend { .. }) {
                        st.clear();
                    }
                    results[index] = Some(Err(error));
                }
            }
        }
        let chunks = crate::family::window::window_chunk_ranges(active.len(), direct);
        for (_, take) in chunks {
            let chunk: Vec<(usize, PendingDecode)> = active.drain(..take).collect();
            let mut forward_errors: Vec<Option<EngError>> =
                (0..chunk.len()).map(|_| None).collect();
            if chunk.len() >= 2 {
                let tokens: Vec<u32> = chunk.iter().map(|(_, row)| row.token).collect();
                let need_logits: Vec<bool> = chunk.iter().map(|(_, row)| row.need_logits).collect();
                let indices: Vec<usize> = chunk.iter().map(|(index, _)| *index).collect();
                let mut stacks = Vec::with_capacity(chunk.len());
                for (slot, session) in sessions.iter_mut().enumerate() {
                    if indices.contains(&slot) {
                        stacks.push(&mut session.stack);
                    }
                }
                let batch = NemotronStack::step_parts(&mut stacks, &tokens, &need_logits);
                drop(stacks);
                if batch.is_err() {
                    for (slot, (index, row)) in chunk.iter().enumerate() {
                        let st = &mut *sessions[*index];
                        let step = st.stack.step_for_decode(row.token, row.need_logits);
                        if let Err(error) = Self::clear_on_error(step, st) {
                            forward_errors[slot] = Some(error);
                        }
                    }
                }
            } else {
                let (index, row) = &chunk[0];
                let st = &mut *sessions[*index];
                let step = st.stack.step_for_decode(row.token, row.need_logits);
                if let Err(error) = Self::clear_on_error(step, st) {
                    forward_errors[0] = Some(error);
                }
            }
            for (slot, (index, row)) in chunk.into_iter().enumerate() {
                if let Some(error) = forward_errors[slot].take() {
                    results[index] = Some(Err(error));
                    continue;
                }
                let st = &mut *sessions[index];
                let generation = &mut *generations[index];
                let finished =
                    Self::finish_decode(st, generation, row.token, row.eos, row.finish, row.tokens);
                results[index] = Some(Self::clear_on_error(finished, st));
            }
        }
        Ok(results
            .into_iter()
            .map(|result| result.expect("decode window result"))
            .collect())
    }

    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
        &st.history
    }

    fn reset(&mut self, st: &mut Self::Session) -> Result<(), EngError> {
        st.clear();
        Ok(())
    }

    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<(), EngError> {
        Self::clear_on_error(self.prefill_inner(st, toks), st)
    }

    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch, EngError> {
        Self::clear_on_error(self.decode_inner(st, generation), st)
    }

    fn boundary(&mut self, _st: &mut Self::Session) {}

    fn prefix_limits(&self) -> crate::family::session::StoreLimits {
        crate::family::session::StoreLimits::NONE
    }

    fn resource_ledger_arc(
        &self,
    ) -> Option<std::sync::Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
        Some(std::sync::Arc::clone(&self.ledger))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))] #[rustfmt::skip]    crate::family::executor::impl_serial_score!(NemotronSession<S>, |this, st| (crate::family::stack_score::StackScoreStep(&mut st.stack), this.vocab_size as usize));
}

fn can_use_device_greedy(sampler: &crate::family::sampler::Sampler) -> bool {
    sampler.can_take_device_greedy(false, false)
        && !sampler.has_logits_modifiers()
        && !sampler.wants_logprobs()
        && !sampler.params().has_distribution_truncation()
}

#[rustfmt::skip] fn bad(message: &str) -> EngError { EngError::BadRequest(format!("Nemotron executor: {message}")) }

fn memory() -> EngError {
    EngError::MemoryPlan("Nemotron executor: cannot reserve token publication".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        family::{
            nemotron::nemotron35::{
                NemotronBlockKind, NemotronGeometry, NemotronMambaGeometry, NemotronMoeGeometry,
                exec::{ExpertIndex, ExpertProjection, NemotronExecSpec, NemotronState},
            },
            sampler::{Sampler, SamplingParams},
        },
        sched::{
            job::{Job, JobEvent},
            worker::spawn_engine,
        },
        tensor::{Dtype, Tensor},
        tokenizer::{IncrementalDecoder, Tokenizer},
    };
    use std::sync::{Arc, Mutex, atomic::AtomicBool};

    #[derive(Default)]
    struct Control {
        dense: usize,
        experts: usize,
        fail: Option<EngError>,
        fail_at: Option<usize>,
        cancel: Option<Arc<AtomicBool>>,
    }

    struct Source {
        control: Arc<Mutex<Control>>,
        uniform: bool,
    }

    fn tensor(shape: &[u32], data: &[f32]) -> Tensor {
        Tensor::try_from_host(
            Dtype::F32,
            shape.to_vec(),
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap()
    }

    impl WeightSource for Source {
        fn dense(&mut self, name: &str) -> Result<Tensor, EngError> {
            self.control.lock().unwrap().dense += 1;
            let suffix = name.strip_prefix("language_model.backbone.");
            Ok(match suffix {
                Some("embeddings.weight") => tensor(
                    &[4, 4],
                    &[
                        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
                    ],
                ),
                Some("norm_f.weight" | "layers.0.norm.weight") => tensor(&[4], &[1.; 4]),
                // Row e reads hidden[e]: token t (identity embedding) routes
                // to expert t, so a second prompt token fetches a fresh expert.
                Some("layers.0.mixer.gate.weight") => {
                    tensor(&[2, 4], &[1., 0., 0., 0., 0., 1., 0., 0.])
                }
                Some("layers.0.mixer.gate.e_score_correction_bias") => tensor(&[2], &[0.; 2]),
                Some("layers.0.mixer.fc1_latent_proj.weight") => tensor(&[2, 4], &[0.; 8]),
                Some("layers.0.mixer.fc2_latent_proj.weight") => tensor(&[4, 2], &[0.; 8]),
                None if name == "language_model.lm_head.weight" => {
                    // Independent cycle: input 0 predicts 1, then 2, then 3, then 0.
                    let head = if self.uniform {
                        [0.; 16]
                    } else {
                        [
                            0., 0., 0., 1., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.,
                        ]
                    };
                    tensor(&[4, 4], &head)
                }
                _ => {
                    return Err(EngError::Checkpoint(format!(
                        "unknown fixture weight {name}"
                    )));
                }
            })
        }

        fn expert(
            &mut self,
            layer: u32,
            index: ExpertIndex,
            projection: ExpertProjection,
        ) -> Result<Tensor, EngError> {
            assert_eq!(layer, 0);
            let mut control = self.control.lock().unwrap();
            control.experts += 1;
            if control.fail_at.is_none_or(|at| at == control.experts)
                && let Some(error) = control.fail.take()
            {
                return Err(error);
            }
            if let Some(flag) = control.cancel.take() {
                flag.store(true, Ordering::SeqCst);
            }
            let width = if index == ExpertIndex::Shared { 4 } else { 2 };
            let shape = match projection {
                ExpertProjection::Up => [1, width],
                ExpertProjection::Down => [width, 1],
            };
            Ok(tensor(&shape, &vec![0.; width as usize]))
        }
    }

    fn stack(capacity: u32, control: Arc<Mutex<Control>>, uniform: bool) -> NemotronStack<Source> {
        let spec = NemotronExecSpec::new(
            NemotronGeometry {
                hidden_size: 4,
                vocab_size: 4,
                num_attention_heads: 1,
                num_key_value_heads: 1,
                head_dim: 4,
                max_position_embeddings: 8,
                layer_norm_epsilon: 1.0,
            },
            NemotronMambaGeometry {
                groups: 1,
                state_size: 1,
                conv_kernel: 2,
                heads: 1,
                head_dim: 4,
                expand: 1,
                inner_size: 4,
                chunk_size: 1,
            },
            NemotronMoeGeometry {
                intermediate_size: 1,
                moe_intermediate_size: 1,
                latent_size: 2,
                shared_expert_intermediate_size: 1,
                routed_experts: 2,
                shared_experts: 1,
                experts_per_token: 1,
                n_group: 1,
                n_groups: 1,
                topk_group: 1,
                norm_topk_prob: true,
                routed_scaling_factor: 1.0,
            },
            vec![NemotronBlockKind::Moe],
        )
        .unwrap();
        let state = NemotronState::new(&spec, capacity).unwrap();
        NemotronStack::new(spec, Source { control, uniform }, state).unwrap()
    }

    fn adapter(
        capacity: u32,
        eos: &[u32],
        uniform: bool,
    ) -> (
        NemotronExecutor<Source>,
        NemotronSession<Source>,
        Arc<Mutex<Control>>,
    ) {
        let control = Arc::new(Mutex::new(Control::default()));
        let (exec, st) =
            NemotronExecutor::new(stack(capacity, control.clone(), uniform), eos.to_vec()).unwrap();
        (exec, st, control)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[test]
    fn host_logits_executor_scores_and_advertises_the_capability() {
        use crate::family::scoring::ScoreRequest;
        let (mut exec, mut st, _) = adapter(8, &[3], false);
        assert!(exec.supports_score());
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let req = |p, c, inc| ScoreRequest {
            prompt: p,
            continuation: c,
            top_n: 2,
            include_prompt_logprobs: inc,
        };
        let out = exec
            .score(&mut st, &req(vec![0, 1], vec![2], true), &cancel)
            .unwrap();
        assert_eq!(
            [
                out.prompt_tokens,
                out.continuation_tokens,
                out.continuation.len()
            ],
            [2, 1, 1]
        );
        assert!(out.prompt[0].is_none() && out.prompt[1].is_some());
        assert!(out.continuation[0].logprob.is_finite() && out.nll.is_some_and(f64::is_finite));
        let cont = exec
            .score(&mut st, &req(vec![0, 1, 2], vec![3], false), &cancel)
            .unwrap();
        assert_eq!(
            [
                cont.prompt_tokens,
                cont.continuation_tokens,
                cont.reused_tokens
            ],
            [3, 1, 0]
        );
        assert!(cont.continuation[0].logprob.is_finite() && exec.history(&st).is_empty());
    }

    #[test]
    fn executor_enforces_output_constraints_and_preserves_device_greedy_fast_path() {
        let (mut host_exec, mut host_st, _) = adapter(8, &[3], false);
        assert!(host_exec.enforces_output_constraints());

        let mut dev_stack = stack(8, Arc::new(Mutex::new(Control::default())), false);
        dev_stack.set_greedy_head_only(true);
        let (mut dev_exec, mut dev_st) = NemotronExecutor::new(dev_stack, vec![3]).unwrap();
        assert!(dev_exec.enforces_output_constraints());

        host_exec.prefill(&mut host_st, &[0]).unwrap();
        dev_exec.prefill(&mut dev_st, &[0]).unwrap();
        assert!(
            dev_st.stack.logits().is_none(),
            "device-greedy prefill must avoid retaining a vocabulary row"
        );
        assert!(dev_st.stack.has_head_hidden());

        let mut host_job = generation();
        let mut dev_job = generation();
        assert!(dev_job.sampler.allows_device_greedy());
        for _ in 0..2 {
            let h = host_exec.decode(&mut host_st, &mut host_job).unwrap();
            let d = dev_exec.decode(&mut dev_st, &mut dev_job).unwrap();
            assert_eq!(d, h);
            assert!(
                dev_st.stack.logits().is_none(),
                "unconstrained device-greedy decode must keep logits uncopied"
            );
            assert_eq!(dev_job.sampler.first_top2_margin(), None);
        }
    }

    #[test]
    fn deferred_head_supports_sampling_modifiers_logprobs_and_lazy_grammar() {
        use crate::tokenizer::{
            AllowedTokenSet, GrammarPhase, LazyGrammarConfig, LazyGrammarController,
        };

        // Case 1: non-greedy with extensions (min_p, typical_p, repetition_penalty), penalties,
        // logit_bias, logprobs, and capture armed on token 0 right after device-greedy prefill.
        let mut dev_stack = stack(8, Arc::new(Mutex::new(Control::default())), false);
        dev_stack.set_greedy_head_only(true);
        let (mut dev_exec, mut dev_st) = NemotronExecutor::new(dev_stack, vec![3]).unwrap();
        let (mut ref_exec, mut ref_st, _) = adapter(8, &[3], false);
        dev_exec.prefill(&mut dev_st, &[0]).unwrap();
        ref_exec.prefill(&mut ref_st, &[0]).unwrap();

        let sampled_params = SamplingParams::new(0.8, 0.9, 3)
            .unwrap()
            .with_penalties(0.25, 0.25)
            .unwrap()
            .with_extensions(0.05, 0.9, 1.15)
            .unwrap();
        let make_sampled_job = || {
            let mut s = Sampler::new(sampled_params, 17)
                .with_logit_bias(vec![(0, 1.5)])
                .unwrap()
                .with_logprobs(Some(2))
                .unwrap();
            let cap = s.arm_capture(8);
            let state = GenerationState::with_sampler(generation().decoder, s).with_max_tokens(3);
            (state, cap)
        };
        let (mut dev_job, dev_cap) = make_sampled_job();
        let (mut ref_job, ref_cap) = make_sampled_job();
        for step_idx in 0..3 {
            let d = dev_exec.decode(&mut dev_st, &mut dev_job).unwrap();
            let r = ref_exec.decode(&mut ref_st, &mut ref_job).unwrap();
            assert_eq!(d, r, "step {step_idx}");
            if d.finish.is_none() {
                crate::test_parity::assert_all_finite(
                    "deferred head logits",
                    dev_st.stack.logits().unwrap(),
                );
                assert_eq!(
                    crate::test_parity::strict_max_abs_diff(
                        dev_st.stack.logits().unwrap(),
                        ref_st.stack.logits().unwrap()
                    ),
                    0.0
                );
            } else {
                assert!(dev_st.stack.logits().is_none());
                assert!(dev_st.stack.has_head_hidden());
                break;
            }
        }
        assert_eq!(
            dev_job.sampler.rng_state(),
            ref_job.sampler.rng_state(),
            "RNG progression must stay bit-exact across device/host path"
        );
        assert_eq!(
            dev_job.sampler.first_top2_margin(),
            ref_job.sampler.first_top2_margin()
        );
        assert_eq!(
            dev_job.sampler.take_logprobs(),
            ref_job.sampler.take_logprobs()
        );
        assert_eq!(
            dev_cap.lock().unwrap().positions,
            ref_cap.lock().unwrap().positions
        );

        // Case 2: immediate active LazyGrammar overriding unconstrained argmax (token 1) at step 0.
        let mut imm_stack = stack(8, Arc::new(Mutex::new(Control::default())), false);
        imm_stack.set_greedy_head_only(true);
        let (mut imm_exec, mut imm_st) = NemotronExecutor::new(imm_stack, vec![3]).unwrap();
        imm_exec.prefill(&mut imm_st, &[0]).unwrap();
        assert!(imm_st.stack.logits().is_none());
        let imm_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(4, 3, vec![]).with_reenter(false),
            AllowedTokenSet::new(vec![0, 2], vec![]),
        )
        .into_boxed();
        let mut imm_job = GenerationState::with_sampler(
            generation().decoder,
            Sampler::greedy().with_lazy_grammar(imm_ctrl),
        );
        let first = imm_exec.decode(&mut imm_st, &mut imm_job).unwrap();
        assert_eq!(
            first.tokens,
            [0],
            "grammar must override unconstrained argmax 1"
        );
        assert!(imm_st.stack.logits().is_some());

        // Case 3: pre-trigger greedy LazyGrammar runs head-only pre-trigger, switches to host
        // masking on trigger, and returns to device greedy when reenter_after_span finishes.
        let mut trig_stack = stack(8, Arc::new(Mutex::new(Control::default())), false);
        trig_stack.set_greedy_head_only(true);
        let (mut trig_exec, mut trig_st) = NemotronExecutor::new(trig_stack, vec![3]).unwrap();
        trig_exec.prefill(&mut trig_st, &[0]).unwrap();
        let trig_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(4, 3, vec![1]).with_reenter(true),
            AllowedTokenSet::new(vec![0], vec![0]),
        )
        .into_boxed();
        let mut trig_job = GenerationState::with_sampler(
            generation().decoder,
            Sampler::greedy().with_lazy_grammar(trig_ctrl),
        )
        .with_max_tokens(3);
        // Step 0: pre-trigger greedy consumes argmax 1 without host logits readback before decode,
        // triggers Constrained on 1, and step_for_decode computes host logits for step 1.
        let b0 = trig_exec.decode(&mut trig_st, &mut trig_job).unwrap();
        assert_eq!(b0.tokens, [1]);
        assert_eq!(
            trig_job.sampler.grammar_phase(),
            Some(&GrammarPhase::Constrained)
        );
        assert!(trig_st.stack.logits().is_some());
        // Step 1: Constrained picks allowed closing token 0, re-entering Unconstrained and leaving
        // logits uncopied for step 2.
        let b1 = trig_exec.decode(&mut trig_st, &mut trig_job).unwrap();
        assert_eq!(b1.tokens, [0]);
        assert_eq!(
            trig_job.sampler.grammar_phase(),
            Some(&GrammarPhase::Unconstrained)
        );
        assert!(trig_st.stack.logits().is_none());
        // Step 2: back on device greedy path (logits uncopied).
        let b2 = trig_exec.decode(&mut trig_st, &mut trig_job).unwrap();
        assert_eq!(b2.tokens, [1]);

        // Case 4: min_tokens forces host logits to ban EOS, then releases back to device greedy.
        let mut min_stack = stack(8, Arc::new(Mutex::new(Control::default())), false);
        min_stack.set_greedy_head_only(true);
        let (mut min_exec, mut min_st) = NemotronExecutor::new(min_stack, vec![1]).unwrap();
        min_exec.prefill(&mut min_st, &[0]).unwrap();
        let mut min_job = generation().with_min_tokens(1).with_max_tokens(2);
        let m0 = min_exec.decode(&mut min_st, &mut min_job).unwrap();
        assert_eq!(
            m0.tokens,
            [0],
            "EOS 1 must be banned when min_tokens_remaining > 0"
        );
        assert!(
            min_st.stack.logits().is_none(),
            "next step no longer bans EOS"
        );
        assert!(
            !min_job.sampler.has_logits_modifiers(),
            "temporary EOS ban must clear"
        );
        let m1 = min_exec.decode(&mut min_st, &mut min_job).unwrap();
        assert_eq!(m1.tokens, [1]);
        assert_eq!(m1.finish, Some(DecodeFinish::Stop));
    }

    #[test]
    fn grammar_negative_controls_and_rollback_preserve_state_and_parity() {
        use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

        // Negative control: empty allowed mask refuses cleanly, clears EOS ban, and resets session.
        let mut neg_stack = stack(8, Arc::new(Mutex::new(Control::default())), false);
        neg_stack.set_greedy_head_only(true);
        let (mut exec, mut st) = NemotronExecutor::new(neg_stack, vec![3]).unwrap();
        exec.prefill(&mut st, &[0]).unwrap();
        let empty_ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(4, 3, vec![]).with_reenter(false),
            AllowedTokenSet::new(vec![], vec![]),
        )
        .into_boxed();
        let mut bad_job = GenerationState::with_sampler(
            generation().decoder,
            Sampler::greedy().with_lazy_grammar(empty_ctrl),
        )
        .with_min_tokens(1);
        let err = exec.decode(&mut st, &mut bad_job).unwrap_err();
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
        assert!(!bad_job.sampler.has_logits_modifiers());
        empty(&st, &exec);
        assert!(!st.stack.has_head_hidden());

        // Subsequent valid job succeeds cleanly on the reset session.
        exec.prefill(&mut st, &[0]).unwrap();
        assert_eq!(exec.decode(&mut st, &mut generation()).unwrap().tokens, [1]);

        // Speculative checkpoint + rollback parity across pre-trigger + constrained grammar steps.
        let (mut oracle_exec, mut oracle_st, _) = adapter(8, &[3], false);
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &[0]).unwrap();
        oracle_exec.prefill(&mut oracle_st, &[0]).unwrap();
        let ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(4, 3, vec![1]).with_reenter(true),
            AllowedTokenSet::new(vec![0, 2], vec![2]),
        )
        .into_boxed();
        let mut sampler =
            Sampler::new(SamplingParams::new(0.8, 0.9, 2).unwrap(), 99).with_lazy_grammar(ctrl);
        let ckpt = sampler.checkpoint_state().unwrap();
        assert_eq!(ckpt, 1);
        let snap = st.stack.export_state_snapshot().unwrap();
        let logits_spec = st.stack.ensure_logits().unwrap().to_vec();
        let _speculative_tok = sampler.sample(&logits_spec).unwrap();
        sampler.rollback_state(1).unwrap();
        st.stack.import_state_snapshot(&snap).unwrap();
        assert!(!st.stack.has_head_hidden());
        assert_eq!(st.stack.logits(), None);

        // Re-prefill to base position 1 and compare against fresh oracle decoding identically.
        exec.reset(&mut st).unwrap();
        exec.prefill(&mut st, &[0]).unwrap();
        let mut job =
            GenerationState::with_sampler(generation().decoder, sampler).with_max_tokens(2);
        let mut oracle_job = GenerationState::with_sampler(
            generation().decoder,
            Sampler::new(SamplingParams::new(0.8, 0.9, 2).unwrap(), 99).with_lazy_grammar(
                LazyGrammarController::new(
                    LazyGrammarConfig::new(4, 3, vec![1]).with_reenter(true),
                    AllowedTokenSet::new(vec![0, 2], vec![2]),
                )
                .into_boxed(),
            ),
        )
        .with_max_tokens(2);
        for _ in 0..2 {
            assert_eq!(
                exec.decode(&mut st, &mut job).unwrap(),
                oracle_exec.decode(&mut oracle_st, &mut oracle_job).unwrap()
            );
        }
        assert_eq!(job.sampler.rng_state(), oracle_job.sampler.rng_state());
        assert_eq!(
            job.sampler.grammar_state_digest(),
            oracle_job.sampler.grammar_state_digest()
        );
    }

    #[test]
    fn shared_stack_sessions_step_independently_through_decode_window() {
        let control = Arc::new(Mutex::new(Control::default()));
        let (mut exec, mut first) =
            NemotronExecutor::new_with_max_seqs(stack(8, control, false), vec![3], 2).unwrap();
        assert_eq!(exec.max_seqs(), 2);
        let mut second = exec.new_session().unwrap();
        let (mut solo_a_exec, mut solo_a, _) = adapter(8, &[3], false);
        let (mut solo_b_exec, mut solo_b, _) = adapter(8, &[3], false);
        assert!(matches!(
            NemotronExecutor::new_with_max_seqs(
                stack(8, Arc::new(Mutex::new(Control::default())), false),
                vec![3],
                0
            ),
            Err(EngError::BadRequest(_))
        ));

        exec.prefill(&mut first, &[0]).unwrap();
        exec.prefill(&mut second, &[1]).unwrap();
        solo_a_exec.prefill(&mut solo_a, &[0]).unwrap();
        solo_b_exec.prefill(&mut solo_b, &[1]).unwrap();
        let mut generation_a = generation();
        let mut generation_b = generation();
        let mut solo_generation_a = generation();
        let mut solo_generation_b = generation();
        for _ in 0..2 {
            let batches = exec
                .decode_window(
                    &mut [&mut first, &mut second],
                    &mut [&mut generation_a, &mut generation_b],
                )
                .unwrap();
            assert_eq!(batches.len(), 2);
            assert_eq!(
                batches[0].as_ref().unwrap(),
                &solo_a_exec
                    .decode(&mut solo_a, &mut solo_generation_a)
                    .unwrap()
            );
            assert_eq!(
                batches[1].as_ref().unwrap(),
                &solo_b_exec
                    .decode(&mut solo_b, &mut solo_generation_b)
                    .unwrap()
            );
        }
        assert_eq!(exec.history(&first), solo_a_exec.history(&solo_a));
        assert_eq!(exec.history(&second), solo_b_exec.history(&solo_b));
        assert_eq!(
            first.stack.state().position(),
            solo_a.stack.state().position()
        );
        assert_eq!(
            second.stack.state().position(),
            solo_b.stack.state().position()
        );
        let mut one_session = [&mut first];
        let mut two_generations = [&mut generation_a, &mut generation_b];
        assert!(matches!(
            exec.decode_window(&mut one_session, &mut two_generations),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn decode_window_falls_back_rowwise_after_batch_forward_error() {
        let control = Arc::new(Mutex::new(Control::default()));
        let (mut exec, mut first) =
            NemotronExecutor::new_with_max_seqs(stack(8, control.clone(), false), vec![3], 2)
                .unwrap();
        let mut second = exec.new_session().unwrap();
        let (mut solo_a_exec, mut solo_a, _) = adapter(8, &[3], false);
        let (mut solo_b_exec, mut solo_b, _) = adapter(8, &[3], false);
        exec.prefill(&mut first, &[0]).unwrap();
        exec.prefill(&mut second, &[1]).unwrap();
        solo_a_exec.prefill(&mut solo_a, &[0]).unwrap();
        solo_b_exec.prefill(&mut solo_b, &[1]).unwrap();
        let mut generation_a = generation();
        let mut generation_b = generation();
        let mut solo_generation_a = generation();
        let mut solo_generation_b = generation();
        first.stack.clear_expert_cache();
        control.lock().unwrap().fail = Some(EngError::Checkpoint("injected batch failure".into()));
        let batches = exec
            .decode_window(
                &mut [&mut first, &mut second],
                &mut [&mut generation_a, &mut generation_b],
            )
            .unwrap();
        assert!(control.lock().unwrap().fail.is_none());
        assert_eq!(
            batches[0].as_ref().unwrap(),
            &solo_a_exec
                .decode(&mut solo_a, &mut solo_generation_a)
                .unwrap()
        );
        assert_eq!(
            batches[1].as_ref().unwrap(),
            &solo_b_exec
                .decode(&mut solo_b, &mut solo_generation_b)
                .unwrap()
        );
        let batches = exec
            .decode_window(
                &mut [&mut first, &mut second],
                &mut [&mut generation_a, &mut generation_b],
            )
            .unwrap();
        assert_eq!(
            batches[0].as_ref().unwrap(),
            &solo_a_exec
                .decode(&mut solo_a, &mut solo_generation_a)
                .unwrap()
        );
        assert_eq!(
            batches[1].as_ref().unwrap(),
            &solo_b_exec
                .decode(&mut solo_b, &mut solo_generation_b)
                .unwrap()
        );
        assert_eq!(exec.history(&first), solo_a_exec.history(&solo_a));
        assert_eq!(exec.history(&second), solo_b_exec.history(&solo_b));
    }

    #[test]
    fn decode_window_chunks_above_the_runtime_direct_width_exactly() {
        let prompts: Vec<Vec<u32>> = (0..10)
            .map(|index| match index % 4 {
                0 => vec![0],
                1 => vec![3],
                2 => vec![0, 3],
                _ => vec![3, 0],
            })
            .collect();
        let control = Arc::new(Mutex::new(Control::default()));
        let (mut exec, first) =
            NemotronExecutor::new_with_max_seqs(stack(8, control, false), vec![3], 10).unwrap();
        let mut sessions = vec![first];
        for _ in 1..10 {
            sessions.push(exec.new_session().unwrap());
        }
        // Ten caller rows exercise a runtime direct width other than the historical eight.
        exec.fork.set_direct_window_rows_for_test(3);
        for session in &mut sessions {
            session.stack.set_direct_window_rows_for_test(3);
        }
        let mut solos: Vec<_> = prompts
            .iter()
            .map(|prompt| {
                let (mut solo_exec, mut solo, _) = adapter(8, &[3], false);
                solo_exec.prefill(&mut solo, prompt).unwrap();
                (solo_exec, solo, generation())
            })
            .collect();
        for (session, prompt) in sessions.iter_mut().zip(&prompts) {
            exec.prefill(session, prompt).unwrap();
        }
        let mut generations: Vec<_> = (0..10).map(|_| generation()).collect();
        for round in 0..2 {
            let mut session_refs: Vec<_> = sessions.iter_mut().collect();
            let mut generation_refs: Vec<_> = generations.iter_mut().collect();
            let batches = exec
                .decode_window(&mut session_refs, &mut generation_refs)
                .unwrap();
            assert_eq!(batches.len(), 10);
            for index in 0..10 {
                let (solo_exec, solo, solo_generation) = &mut solos[index];
                let expected = solo_exec.decode(solo, solo_generation).unwrap();
                assert_eq!(
                    batches[index].as_ref().unwrap(),
                    &expected,
                    "round {round} session {index}"
                );
                assert_eq!(
                    exec.history(&sessions[index]),
                    solo_exec.history(solo),
                    "round {round} session {index} history"
                );
                assert_eq!(
                    sessions[index].stack.state().position(),
                    solo.stack.state().position()
                );
            }
        }
    }

    fn generation() -> GenerationState {
        let tokenizer = Tokenizer::from_bytes(br#"{"version":"1.0","added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2,"d":3},"unk_token":"a"}}"#).unwrap();
        GenerationState::new(IncrementalDecoder::new(&tokenizer))
    }

    fn empty(st: &NemotronSession<Source>, exec: &NemotronExecutor<Source>) {
        assert!(exec.history(st).is_empty());
        assert_eq!(st.stack.state().position(), 0);
        assert!(st.stack.logits().is_none());
        assert!(!st.stack.has_head_hidden());
        assert_eq!(st.stack.last_prediction(), None);
    }

    #[test]
    fn first_token_uses_prefill_logits_and_each_publication_is_consumed() {
        let (mut exec, mut st, _) = adapter(8, &[3], false);
        exec.prefill(&mut st, &[0]).unwrap();
        let mut job = generation();
        let first = exec.decode(&mut st, &mut job).unwrap();
        assert_eq!(
            first,
            DecodeBatch {
                tokens: vec![1],
                text: "b".into(),
                finish: None
            }
        );
        assert_eq!(exec.history(&st), &[0, 1]);
        assert_eq!(st.stack.state().position(), 2);
        assert_eq!(st.stack.last_prediction(), Some(2));
        assert_eq!(exec.decode(&mut st, &mut job).unwrap().tokens, [2]);
        assert_eq!(exec.history(&st), &[0, 1, 2]);
    }

    #[test]
    fn seeded_sampling_and_filters_use_the_job_sampler() {
        for (top_p, top_k, expected) in [(1.0, 0, 3), (1.0, 2, 1), (0.0, 0, 0)] {
            let (mut exec, mut st, _) = adapter(8, &[2], true);
            exec.prefill(&mut st, &[0]).unwrap();
            let mut job = generation();
            job.sampler = Sampler::new(SamplingParams::new(1.0, top_p, top_k).unwrap(), 0);
            let batch = exec.decode(&mut st, &mut job).unwrap();
            assert_eq!(batch.tokens, [expected], "top_p={top_p}, top_k={top_k}");
            assert_eq!(exec.history(&st), &[0, expected]);
        }
    }

    #[test]
    fn zero_and_one_output_limits_do_not_overconsume() {
        for limit in [0, 1] {
            let (mut exec, mut st, control) = adapter(8, &[3], false);
            exec.prefill(&mut st, &[0]).unwrap();
            st.stack.clear_expert_cache();
            let before = control.lock().unwrap().experts;
            let mut job = generation().with_max_tokens(limit);
            let batch = exec.decode(&mut st, &mut job).unwrap();
            assert_eq!(batch.finish, Some(DecodeFinish::Length));
            assert_eq!(batch.tokens, if limit == 0 { vec![] } else { vec![1] });
            assert_eq!(st.stack.state().position(), limit + 1);
            assert_eq!(job.remaining_tokens(), Some(0));
            assert_eq!(control.lock().unwrap().experts, before + limit as usize * 4);
        }
    }

    #[test]
    fn every_eos_is_consumed_but_not_detokenized_or_counted_against_budget() {
        for (prompt, eos) in [(0, 1), (1, 2)] {
            let (mut exec, mut st, _) = adapter(2, &[1, 2], false);
            exec.prefill(&mut st, &[prompt]).unwrap();
            let mut job = generation().with_max_tokens(1);
            let batch = exec.decode(&mut st, &mut job).unwrap();
            assert_eq!(
                batch,
                DecodeBatch {
                    tokens: vec![eos],
                    text: String::new(),
                    finish: Some(DecodeFinish::Stop)
                }
            );
            assert_eq!(exec.history(&st), &[prompt, eos]);
            assert_eq!(st.stack.state().position(), 2);
            assert_eq!(job.remaining_tokens(), Some(1));
        }
    }

    #[test]
    fn final_context_position_is_available_for_a_consumed_output() {
        let (mut exec, mut st, _) = adapter(3, &[3], false);
        exec.prefill(&mut st, &[0]).unwrap();
        exec.prefill(&mut st, &[1]).unwrap();
        let batch = exec.decode(&mut st, &mut generation()).unwrap();
        assert_eq!(batch.tokens, [2]);
        assert_eq!(batch.finish, Some(DecodeFinish::Length));
        assert_eq!(exec.history(&st), &[0, 1, 2]);
        assert_eq!(st.stack.state().position(), 3);
    }

    #[test]
    fn cancellation_before_decode_and_during_forward_resets_without_publication() {
        for during in [false, true] {
            let (mut exec, mut st, control) = adapter(8, &[3], false);
            exec.prefill(&mut st, &[0]).unwrap();
            st.stack.clear_expert_cache();
            let mut job = generation().with_max_tokens(2);
            if during {
                control.lock().unwrap().cancel = Some(job.cancel.clone());
            } else {
                job.cancel.store(true, Ordering::SeqCst);
            }
            let batch = exec.decode(&mut st, &mut job).unwrap();
            assert_eq!(
                batch,
                DecodeBatch {
                    tokens: vec![],
                    text: String::new(),
                    finish: Some(DecodeFinish::Cancelled)
                }
            );
            empty(&st, &exec);
            assert_eq!(job.remaining_tokens(), Some(2));
            exec.prefill(&mut st, &[0]).unwrap();
            assert_eq!(exec.decode(&mut st, &mut generation()).unwrap().tokens, [1]);
        }
    }

    #[test]
    fn failed_forward_preserves_error_and_resets_without_publication() {
        let (mut exec, mut st, control) = adapter(8, &[3], false);
        exec.prefill(&mut st, &[0]).unwrap();
        st.stack.clear_expert_cache();
        control.lock().unwrap().fail =
            Some(EngError::Checkpoint("injected forward failure".into()));
        let mut job = generation().with_max_tokens(1);
        assert_eq!(
            exec.decode(&mut st, &mut job),
            Err(EngError::Checkpoint("injected forward failure".into()))
        );
        assert_eq!(job.remaining_tokens(), Some(1));
        assert_eq!(job.decoder.finish().unwrap(), "");
        empty(&st, &exec);
        exec.prefill(&mut st, &[0]).unwrap();
        assert_eq!(exec.decode(&mut st, &mut generation()).unwrap().tokens, [1]);
    }

    #[test]
    fn partial_chunk_failure_discards_all_previous_prompt_consumption() {
        let (mut exec, mut st, control) = adapter(8, &[3], false);
        {
            let mut control = control.lock().unwrap();
            // Fail on the fifth expert fetch: token 0 publishes first (its
            // four projections, calls 1-4); token 1's forward then re-fetches
            // its routed pair (routed experts stream every step — the stack
            // caches only shared), so call 5 fails after published state
            // exists to discard. The per-token gate rows keep the routing
            // deterministic rather than tie-broken.
            control.fail = Some(EngError::Checkpoint("second prompt token failed".into()));
            control.fail_at = Some(5);
        }
        assert_eq!(
            exec.prefill(&mut st, &[0, 1]),
            Err(EngError::Checkpoint("second prompt token failed".into()))
        );
        empty(&st, &exec);
        exec.prefill(&mut st, &[0]).unwrap();
        assert_eq!(exec.decode(&mut st, &mut generation()).unwrap().tokens, [1]);
    }

    #[test]
    fn backend_failure_is_unchanged_and_does_not_reset_the_failed_session() {
        let (mut exec, mut st, control) = adapter(8, &[3], false);
        exec.prefill(&mut st, &[0]).unwrap();
        st.stack.clear_expert_cache();
        control.lock().unwrap().fail = Some(EngError::Backend {
            operation: "fixture",
            message: "native failed".into(),
        });
        assert_eq!(
            exec.decode(&mut st, &mut generation()),
            Err(EngError::Backend {
                operation: "fixture",
                message: "native failed".into()
            })
        );
        assert_eq!(exec.history(&st), &[0]);
        assert_eq!(st.stack.state().position(), 1);
    }

    #[test]
    fn invalid_prefill_and_call_order_clear_the_entire_session() {
        let (mut exec, mut st, _) = adapter(3, &[3], false);
        assert!(matches!(
            exec.decode(&mut st, &mut generation()),
            Err(EngError::BadRequest(_))
        ));
        for tokens in [vec![], vec![4], vec![0, 1]] {
            exec.prefill(&mut st, &[0]).unwrap();
            assert!(exec.prefill(&mut st, &tokens).is_err());
            empty(&st, &exec);
        }
        exec.prefill(&mut st, &[0]).unwrap();
        exec.decode(&mut st, &mut generation().with_max_tokens(0))
            .unwrap();
        assert!(exec.decode(&mut st, &mut generation()).is_err());
        empty(&st, &exec);
    }

    #[test]
    fn decoder_failure_after_forward_does_not_publish_history_or_budget() {
        let (mut exec, mut st, _) = adapter(8, &[3], false);
        exec.prefill(&mut st, &[0]).unwrap();
        let tokenizer = Tokenizer::from_bytes(
            br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"a":0},"unk_token":"a"}}"#,
        )
        .unwrap();
        let mut job = GenerationState::new(IncrementalDecoder::new(&tokenizer)).with_max_tokens(1);
        assert!(matches!(
            exec.decode(&mut st, &mut job),
            Err(EngError::Checkpoint(_))
        ));
        empty(&st, &exec);
        assert_eq!(job.remaining_tokens(), Some(1));
    }

    #[test]
    fn reset_reuses_weights_and_matches_fresh_execution_without_prefix_reuse() {
        let (mut exec, mut st, control) = adapter(8, &[3], false);
        exec.prefill(&mut st, &[0, 1]).unwrap();
        exec.decode(&mut st, &mut generation()).unwrap();
        let weights = control.lock().unwrap().dense;
        exec.reset(&mut st).unwrap();
        empty(&st, &exec);
        assert!(
            !exec
                .save_prefix(&st, &[0], crate::family::session::SaveKind::Tip)
                .unwrap()
        );
        assert_eq!(exec.restore_prefix(&mut st, &[0, 1]).unwrap(), 0);
        exec.boundary(&mut st);
        exec.prefill(&mut st, &[1]).unwrap();
        let actual = exec.decode(&mut st, &mut generation()).unwrap();
        let (mut fresh_exec, mut fresh, _) = adapter(8, &[3], false);
        fresh_exec.prefill(&mut fresh, &[1]).unwrap();
        assert_eq!(
            actual,
            fresh_exec.decode(&mut fresh, &mut generation()).unwrap()
        );
        assert_eq!(control.lock().unwrap().dense, weights);
    }

    #[test]
    fn worker_repeated_jobs_reuse_weights_and_usage_counts_consumed_eos() {
        let control = Arc::new(Mutex::new(Control::default()));
        let source_control = control.clone();
        let engine = spawn_engine(1, move |_| {
            NemotronExecutor::new(stack(8, source_control, false), vec![2])
        })
        .unwrap();
        let mut weights = 0;
        for _ in 0..2 {
            let (job, mut handle) = Job::new(vec![0], generation().with_max_tokens(2)).unwrap();
            engine.handle().try_submit(job).unwrap();
            let mut batches = Vec::new();
            let mut usage = None;
            while let Some(event) = handle.events.blocking_recv() {
                match event {
                    JobEvent::Started => {}
                    JobEvent::Batch(batch) => batches.push(batch),
                    JobEvent::Finished(value) => usage = Some(value),
                    JobEvent::Error(error) => panic!("job failed: {error:?}"),
                    JobEvent::Overloaded { message, .. } => panic!("job overloaded: {message}"),
                }
            }
            assert_eq!(batches[0].tokens, [1]);
            assert_eq!(batches[0].text, "b");
            assert_eq!(
                batches[1],
                DecodeBatch {
                    tokens: vec![2],
                    text: String::new(),
                    finish: Some(DecodeFinish::Stop)
                }
            );
            let usage = usage.unwrap();
            assert_eq!(usage.prompt_tokens, 1);
            assert_eq!(
                usage.completion_tokens, 2,
                "worker usage includes consumed EOS"
            );
            assert_eq!(usage.reused_tokens, 0);
            let current = control.lock().unwrap().dense;
            if weights != 0 {
                assert_eq!(current, weights);
            }
            weights = current;
        }
        engine.shutdown();
    }

    #[test]
    fn worker_deferred_head_enforces_constraints_and_sampling() {
        use crate::tokenizer::{AllowedTokenSet, LazyGrammarConfig, LazyGrammarController};

        let run_worker_case = |make_gen: &dyn Fn() -> GenerationState, greedy_only: bool| {
            let control = Arc::new(Mutex::new(Control::default()));
            let engine = spawn_engine(1, move |_| {
                let mut dev_stack = stack(8, control, false);
                dev_stack.set_greedy_head_only(greedy_only);
                NemotronExecutor::new(dev_stack, vec![3])
            })
            .unwrap();
            let (job, mut handle) = Job::new(vec![0], make_gen()).unwrap();
            engine.handle().try_submit(job).unwrap();
            let mut tokens = Vec::new();
            let mut text = String::new();
            let mut usage = None;
            let mut started = false;
            while let Some(event) = handle.events.blocking_recv() {
                match event {
                    JobEvent::Started => {
                        started = true;
                        assert!(engine.handle().enforces_output_constraints());
                        assert_eq!(engine.handle().published_output_constraints(), Some(true));
                    }
                    JobEvent::Batch(batch) => {
                        tokens.extend(batch.tokens);
                        text.push_str(&batch.text);
                    }
                    JobEvent::Finished(value) => usage = Some(value),
                    JobEvent::Error(error) => panic!("job failed: {error:?}"),
                    JobEvent::Overloaded { message, .. } => panic!("job overloaded: {message}"),
                }
            }
            assert!(started);
            engine.shutdown();
            (tokens, text, usage.unwrap())
        };

        // Case 1: unconstrained greedy keeps first_token_margin unset on deferred head path.
        let greedy_gen = || generation().with_max_tokens(2);
        let (dev_tokens, dev_text, dev_usage) = run_worker_case(&greedy_gen, true);
        let (host_tokens, host_text, _) = run_worker_case(&greedy_gen, false);
        assert_eq!(dev_tokens, host_tokens);
        assert_eq!(dev_text, host_text);
        assert_eq!(dev_usage.first_token_margin, None);

        // Case 2: seeded sampling + penalties + logit_bias + extensions match host oracle identically.
        let sampled_gen = || {
            let params = SamplingParams::new(0.8, 0.9, 3)
                .unwrap()
                .with_penalties(0.25, 0.25)
                .unwrap()
                .with_extensions(0.05, 0.9, 1.15)
                .unwrap();
            let sampler = Sampler::new(params, 23)
                .with_logit_bias(vec![(0, 1.5), (2, -0.5)])
                .unwrap();
            GenerationState::with_sampler(generation().decoder, sampler).with_max_tokens(3)
        };
        let (dev_tokens, dev_text, dev_usage) = run_worker_case(&sampled_gen, true);
        let (host_tokens, host_text, host_usage) = run_worker_case(&sampled_gen, false);
        assert_eq!(dev_tokens, host_tokens);
        assert_eq!(dev_text, host_text);
        assert!(dev_usage.first_token_margin.is_some());
        assert_eq!(dev_usage.first_token_margin, host_usage.first_token_margin);

        // Case 3: immediate LazyGrammar overrides argmax 1 and preserves margin + parity.
        let grammar_gen = || {
            let ctrl = LazyGrammarController::new(
                LazyGrammarConfig::new(4, 3, vec![]).with_reenter(false),
                AllowedTokenSet::new(vec![0, 2], vec![]),
            )
            .into_boxed();
            GenerationState::with_sampler(
                generation().decoder,
                Sampler::greedy().with_lazy_grammar(ctrl),
            )
            .with_max_tokens(2)
        };
        let (dev_tokens, dev_text, dev_usage) = run_worker_case(&grammar_gen, true);
        let (host_tokens, host_text, host_usage) = run_worker_case(&grammar_gen, false);
        assert_eq!(dev_tokens[0], 0);
        assert_eq!(dev_tokens, host_tokens);
        assert_eq!(dev_text, host_text);
        assert_eq!(dev_usage.first_token_margin, host_usage.first_token_margin);
    }
}
