//! Hardware-only differential test over two private, dense, attention-only stages.
use super::{DenseStageEnd, LoopStep, le_f32};
use crate::EngError;
use crate::family::{
    executor::GenerationState,
    sampler::Sampler,
    session::{DecodeSession, Kept, Limits, TokenStepper},
    speculate::{
        config::{DraftMode, SpecConfig},
        cuda_output::{GgufEmbedding, TargetEmbedding},
        driver::ngram_speculator,
        planner::VerifyStepKind,
        rollback::SwaRingSpec,
    },
    step::{
        embed_norm::norm_embed_rows,
        layout::SlidingWindow,
        rows::VERIFY_WINDOW_ROWS,
        verify::{StepVerifyBackend, StepWindowModel},
    },
};
use crate::tokenizer::{IncrementalDecoder, TokenizerBundle};
use sha2::{Digest, Sha256};
use std::time::Instant;

type Result<T> = std::result::Result<T, EngError>;
const DRAFTS: usize = 6;

fn checked_ring(s: SlidingWindow, physical_rows: usize) -> Result<SwaRingSpec> {
    s.validate()?;
    let spec = SwaRingSpec::with_slack(s.window, s.slack, DRAFTS)?;
    spec.validate_capacity(physical_rows, DRAFTS)?;
    Ok(spec)
}

struct DensePair<'a> {
    first: LoopStep<'a>,
    last: LoopStep<'a>,
    embedding: GgufEmbedding,
    piece: usize,
    ring: Option<SwaRingSpec>,
}

impl DensePair<'_> {
    fn forward(&mut self, ids: &[u32], pos: usize, end: DenseStageEnd) -> Result<()> {
        let mut x = self.embedding.embed_rows(ids)?;
        if let Some(eps) = self.first.embed_norm_eps() {
            norm_embed_rows(&mut x, self.first.shape.hidden, eps);
        }
        let bridge = self
            .first
            .run_dense_stage(&le_f32(&x), pos, DenseStageEnd::Transfer)?;
        self.last.run_dense_stage(&bridge, pos, end)?;
        Ok(())
    }

    fn committed(&self, fed: usize) -> Result<Vec<String>> {
        [&self.first, &self.last]
            .into_iter()
            .map(|step| {
                // Never compare discarded slots: only logical KV in canonical chronological order.
                let snap = step.state.export_cuda_snapshot(step.stream(), fed)?;
                Ok(format!("{:x}", Sha256::digest(snap.buffer())))
            })
            .collect()
    }
}

impl StepVerifyBackend for DensePair<'_> {
    const OPERATION: &'static str = "dense_pair_verify";

    fn feed_rows(&mut self, tokens: &[u32], mut pos: usize) -> Result<()> {
        for batch in tokens.chunks(self.piece) {
            self.forward(batch, pos, DenseStageEnd::CacheOnly)?;
            pos += batch.len();
        }
        self.last.stream().synchronize()
    }

    fn decode_row_greedy(&mut self, token: u32, pos: usize, vocab: usize) -> Result<Option<u32>> {
        assert_eq!(vocab, self.last.shape.vocab);
        self.forward(&[token], pos, DenseStageEnd::Logits)?;
        self.last.dense_stage_pick().map(Some)
    }

    fn verify_rows_greedy(
        &mut self,
        ids: &[u32],
        pos: usize,
        vocab: usize,
    ) -> Result<Option<Vec<u32>>> {
        let m = ids.len();
        assert!((1..=DRAFTS + 1).contains(&m));
        assert_eq!(vocab, self.last.shape.vocab);
        // Both halves need row-position attention even above FEW_ROWS.
        self.first.verify_window_active.set(true);
        self.last.verify_window_active.set(true);
        let run = self.forward(ids, pos, DenseStageEnd::CacheOnly);
        self.first.verify_window_active.set(false);
        self.last.verify_window_active.set(false);
        run?;
        let s = &self.last;
        let spec = s.verify_spec.as_ref().expect("allocated verifier");
        let core = &s.rows.core;
        assert!(!core.pending_forward_delta.get());
        spec.finish_norm_and_head_device(
            &s.io(false),
            &core.resid[core.cur.get()],
            s.output_norm_buf()
                .ok_or_else(|| EngError::BadRequest("dense stage requires output_norm".into()))?,
            &core.normed,
            &core.normed_q8,
            s.shape.eps,
            s.head_weight(),
            m,
            vocab,
            s.softcap,
        )?;
        spec.read_greedy_tokens(s.stream(), m, vocab).map(Some)
    }

    fn last_verify_step_kind(&self) -> VerifyStepKind {
        VerifyStepKind::EagerWarm
    }
    fn swa_ring(&self) -> Option<SwaRingSpec> {
        self.ring
    }
    fn reset(&mut self) -> Result<()> {
        self.first.reset()?;
        self.last.reset()
    }
    fn reset_running(&mut self) -> Result<()> {
        self.reset()
    }
    fn kept_bytes(&self) -> u64 {
        0
    }
    fn keep(&self, _: usize) -> Result<Kept> {
        unreachable!("no recurrent state")
    }
    fn put_back(&mut self, _: &Kept) -> Result<()> {
        unreachable!("no recurrent state")
    }
    fn decode_row_logits(&mut self, _: u32, _: usize) -> Result<Vec<f32>> {
        unreachable!("greedy only")
    }
    fn verify_rows_logits(&mut self, _: &[u32], _: usize) -> Result<Vec<Vec<f32>>> {
        unreachable!("greedy only")
    }
}

pub(crate) fn compare<'a>(
    first: LoopStep<'a>,
    mut last: LoopStep<'a>,
    embedding: GgufEmbedding,
    bundle: &TokenizerBundle,
    prompt: &[u32],
) -> Result<()> {
    let piece = first.prefill_piece_rows()?.min(last.prefill_piece_rows()?);
    assert!(piece > DRAFTS && VERIFY_WINDOW_ROWS > DRAFTS);
    let limits = Limits {
        context_limit: first.cache_rows().min(last.cache_rows()),
        sampler_vocab: bundle.vocab_size() as usize,
        eos: bundle.eos_token_ids(),
    };
    assert_eq!(limits.sampler_vocab, last.shape.vocab);
    let mut ring = None;
    for s in [&first, &last] {
        assert!(!s.dq && !s.exact_chunks && s.dormant.is_none() && s.expert_store.is_none());
        assert!(s.resident_category_backed_bytes().is_some());
        assert_eq!(s.state.recurrent_slots(), 0);
        assert_eq!(s.state.attention_slots(), s.visit_count());
        for slot in 0..s.state.attention_slots() {
            let v = s.state.visit_spec(slot)?;
            assert!(v.indexer.is_none());
            if let Some(sw) = v.sliding {
                let spec = checked_ring(sw, v.physical_rows)?;
                if ring.is_none_or(|bound: SwaRingSpec| spec.slack < bound.slack) {
                    ring = Some(spec);
                }
            }
        }
    }
    last.enable_verify_spec(DRAFTS)?;
    assert!(last.verify_spec.as_ref().unwrap().max_rows() > DRAFTS);
    let mut model = StepWindowModel::over(DensePair {
        first,
        last,
        embedding,
        piece,
        ring,
    });
    let mut reference = None;
    for k in [0, 2, DRAFTS] {
        model.reset()?;
        let mut session = DecodeSession::default();
        let mut generation = GenerationState::with_sampler(
            IncrementalDecoder::including_special_tokens(bundle.tokenizer()),
            Sampler::greedy(),
        )
        .with_max_tokens(768);
        let mut arm = ngram_speculator(
            &SpecConfig {
                mode: if k == 0 {
                    DraftMode::Disabled
                } else {
                    DraftMode::Ngram
                },
                ngram_match_min: 2,
                num_draft_tokens: k,
                max_rows: DRAFTS + 1,
                ..Default::default()
            },
            false,
        )?;
        let start = Instant::now();
        session.prefill(&mut model, prompt, limits.context_limit)?;
        let prefill_ns = start.elapsed().as_nanos();
        assert_eq!(model.fed() + 1, prompt.len());
        let mut tokens = Vec::new();
        let mut commits = Vec::new();
        let start = Instant::now();
        loop {
            let batch = match &mut arm {
                Some(a) => a.decode(&mut session, &mut model, &mut generation, &limits)?,
                None => session.decode(&mut model, &mut generation, &limits)?,
            };
            assert!(!batch.tokens.is_empty() && !model.has_pending_window());
            commits.push(batch.tokens.len());
            tokens.extend(batch.tokens);
            assert_eq!(model.fed() + 1, prompt.len() + tokens.len());
            if batch.finish.is_some() {
                break;
            }
        }
        let decode_ns = start.elapsed().as_nanos();
        assert!(limits.eos.contains(tokens.last().unwrap()));
        let kv = model.backend().committed(model.fed())?;
        let stats = arm.as_ref().map(|a| {
            assert!(a.stats.windows > 0 && a.stats.drafted > a.stats.accepted);
            // DensePair runs both plain decode and verification eagerly.
            assert_eq!(a.timing.verify_calls, a.stats.windows);
            assert_eq!(a.timing.eager_calls, a.stats.windows + a.timing.plain_calls);
            serde_json::json!({"windows":a.stats.windows, "drafted":a.stats.drafted,
                "accepted":a.stats.accepted, "plain":a.timing.plain_calls, "depths":a.timing.depth_counts})
        });
        eprintln!(
            "WINDOW {}",
            serde_json::json!({"k":k, "prefill_ns":prefill_ns, "decode_ns":decode_ns,
            "fed":model.fed(), "tokens":tokens, "kv":kv, "commits":commits, "stats":stats})
        );
        if let Some((expected, hashes)) = &reference {
            assert_eq!(&tokens, expected, "token mismatch k={k}");
            assert_eq!(&kv, hashes, "committed state mismatch k={k}");
        } else {
            reference = Some((tokens, kv));
        }
    }
    Ok(())
}

#[test]
fn reject_insufficient_physical_or_logical_slack_before_launch() {
    let s = SlidingWindow::new(11, DRAFTS + 1, 11 + DRAFTS + 1).unwrap();
    assert!(checked_ring(s, s.ring_capacity - 1).is_err());
    assert!(checked_ring(SlidingWindow { slack: DRAFTS, ..s }, s.ring_capacity).is_err());
    assert!(
        checked_ring(s, s.ring_capacity)
            .unwrap()
            .allows_verify_window(DRAFTS + 1)
    );
}
