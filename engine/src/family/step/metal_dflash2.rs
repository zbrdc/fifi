//! Native Metal target head, embedding provider, and DFlash2 speculative serving tests.
//!
//! Shares the target's already-resident [`MetalWeights`] via `Rc` with zero extra weight memory.

use std::rc::Rc;

use crate::EngError;
use crate::family::speculate::driver::DraftOutput;
use crate::family::speculate::taps::TargetEmbedding;
use crate::family::step::embed_norm::norm_embed_rows;
use crate::family::step::rows::{Metal, Rows, StepIo, q8};
use crate::kernels::metal::{DeviceBuffer as MetalBuffer, MetalContext, MetalFrame, MetalWeights};

const F32: usize = size_of::<f32>();

/// Maximum rows projected in a single Metal draft-head launch.
const MAX_BATCH_ROWS: usize = 16;

/// Target LM-head and embedding adapter for Metal model-conditioned drafters.
pub(crate) struct MetalHeadOutput {
    ctx: MetalContext,
    frame: MetalFrame,
    weights: Rc<MetalWeights>,
    family: &'static str,
    hidden: usize,
    vocab: usize,
    max_m: usize,
    embed_norm_eps: Option<f32>,
    x_f32: MetalBuffer,
    x_q8: MetalBuffer,
    y_logits: MetalBuffer,
    product_q8: MetalBuffer,
    fixup: MetalBuffer,
}

impl MetalHeadOutput {
    /// Creates a draft-head adapter sharing `weights` without duplicating weight memory.
    pub(crate) fn new(
        ctx: MetalContext,
        weights: Rc<MetalWeights>,
        family: &'static str,
        vocab: usize,
        hidden: usize,
        max_m: usize,
        embed_norm_eps: Option<f32>,
    ) -> Result<Self, EngError> {
        let head = weights.native(family, "output.weight")?;
        if head.n_rows() != vocab || head.k() != hidden {
            return Err(EngError::BadRequest(format!(
                "{family}: metal draft head shape mismatch: weight is {}x{}, expected {vocab}x{hidden}",
                head.n_rows(),
                head.k()
            )));
        }
        let max_m = max_m.clamp(1, MAX_BATCH_ROWS);
        let x_f32 = ctx.allocate(max_m * hidden * F32)?;
        let x_q8 = ctx.allocate(q8(hidden, max_m).max(F32))?;
        let y_logits = ctx.allocate(max_m * vocab * F32)?;
        let product_q8 = ctx.allocate(F32)?;
        let fixup = ctx.allocate(F32)?;
        let frame = MetalFrame::new(ctx.frame());
        Ok(Self {
            ctx,
            frame,
            weights,
            family,
            hidden,
            vocab,
            max_m,
            embed_norm_eps,
            x_f32,
            x_q8,
            y_logits,
            product_q8,
            fixup,
        })
    }

    fn dequant_raw_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        let mut out = Vec::with_capacity(tokens.len().saturating_mul(self.hidden));
        for &tok in tokens {
            let row =
                self.weights
                    .dequantize_row(self.family, "token_embd.weight", tok as usize)?;
            if row.len() != self.hidden {
                return Err(EngError::BadRequest(format!(
                    "{}: token_embd row width {} does not match hidden {}",
                    self.family,
                    row.len(),
                    self.hidden
                )));
            }
            out.extend_from_slice(&row);
        }
        Ok(out)
    }

    fn project_chunk(&self, rows: &[&[f32]]) -> Result<Vec<Vec<f32>>, EngError> {
        let m = rows.len();
        debug_assert!(m >= 1 && m <= self.max_m);
        let mut x_bytes = Vec::with_capacity(m * self.hidden * F32);
        for &row in rows {
            if row.len() != self.hidden {
                return Err(EngError::BadRequest(format!(
                    "{}: metal draft head input width {}, expected {}",
                    self.family,
                    row.len(),
                    self.hidden
                )));
            }
            for &val in row {
                x_bytes.extend_from_slice(&val.to_le_bytes());
            }
        }
        self.x_f32.write(0, &x_bytes)?;
        let res = (|| -> Result<(), EngError> {
            let io: StepIo<'_, Metal> = StepIo {
                family: self.family,
                ctx: &self.ctx,
                stream: &self.frame,
                weights: &self.weights,
                derived: None,
                product_q8: &self.product_q8,
                fixup: &self.fixup,
                exact: false,
            };
            let head = io.native("output.weight")?;
            io.project(head, Rows::both(&self.x_q8, &self.x_f32), &self.y_logits, m)?;
            Ok(())
        })();
        if let Err(err) = res {
            let _ = self.frame.drain();
            return Err(err);
        }
        self.frame.drain()?;
        let raw = self.y_logits.read(0, m * self.vocab * F32)?;
        let mut out = Vec::with_capacity(m);
        let floats: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        for (r, row) in floats.chunks_exact(self.vocab).enumerate() {
            if let Some((idx, &val)) = row.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(EngError::Backend {
                    operation: "metal draft head projection",
                    message: format!(
                        "{}: non-finite draft logit {val} at row {r} id {idx}",
                        self.family
                    ),
                });
            }
            out.push(row.to_vec());
        }
        Ok(out)
    }
}

impl TargetEmbedding for MetalHeadOutput {
    fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, EngError> {
        let mut rows = self.dequant_raw_rows(tokens)?;
        if let Some(eps) = self.embed_norm_eps {
            norm_embed_rows(&mut rows, self.hidden, eps);
        }
        Ok(rows)
    }

    fn draft_output(&self) -> Option<&dyn DraftOutput> {
        Some(self)
    }
}

impl DraftOutput for MetalHeadOutput {
    fn embedding(&self, token: u32) -> Result<Vec<f32>, EngError> {
        self.dequant_raw_rows(&[token])
    }

    fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
        let mut rows = self.project_chunk(&[hidden])?;
        Ok(rows.pop().unwrap_or_default())
    }

    fn project_batch(&self, hidden: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngError> {
        if hidden.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(hidden.len());
        for chunk in hidden.chunks(self.max_m) {
            let refs: Vec<&[f32]> = chunk.iter().map(Vec::as_slice).collect();
            out.extend(self.project_chunk(&refs)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use crate::family::executor::{ExecutorOps, GenerationState};
    use crate::family::sampler::{Sampler, SamplingParams};
    use crate::family::session::DecodeSession;
    use crate::family::speculate::dflash2::tests::synthetic_dflash2_gguf_for;
    use crate::family::speculate::rollback::SwaRingSpec;
    use crate::family::step::metal_runner::MetalStepRunner;
    use crate::family::step::metal_runner::tests::{
        write_synthetic_muse_gguf_with_ctx, write_synthetic_qwen35moe_gguf,
    };
    use crate::family::step::tapped_spec::{
        Dflash2ServeOptions, Dflash2TapMode, open_tapped_dflash2_executor,
    };
    use crate::tokenizer::{IncrementalDecoder, Tokenizer};

    fn test_tokenizer(vocab: usize) -> Tokenizer {
        let entries: Vec<String> = (0..vocab).map(|i| format!(r#""t{i}":{i}"#)).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{{{}}},"merges":[]}}}}"#,
            entries.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).expect("test tokenizer")
    }

    fn run_one_row(
        runner: &mut MetalStepRunner,
        prompt: &[u32],
        steps: usize,
        params: SamplingParams,
        seed: u64,
    ) -> Vec<u32> {
        runner.reset().expect("reset");
        let last = prompt.len() - 1;
        runner.feed_tokens(&prompt[..last], 0).expect("feed");
        let mut sampler = Sampler::new(params, seed);
        let mut pending = prompt[last];
        let mut pos = last;
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let next = if params.is_greedy() {
                runner.decode_greedy(pending, pos).expect("decode").0
            } else {
                let logits = runner.decode_logits(pending, pos).expect("logits");
                sampler.sample(&logits).expect("sample")
            };
            out.push(next);
            pending = next;
            pos += 1;
        }
        out
    }

    fn run_dflash2(
        exec: &mut crate::family::step::tapped_spec::TappedDflash2Executor<
            MetalStepRunner,
            super::MetalHeadOutput,
        >,
        tok: &Tokenizer,
        prompt: &[u32],
        steps: usize,
        params: SamplingParams,
        seed: u64,
    ) -> Vec<u32> {
        let mut session = DecodeSession::default();
        exec.reset(&mut session).expect("reset spec");
        exec.prefill(&mut session, prompt).expect("prefill spec");
        let mut gstate =
            GenerationState::with_sampler(IncrementalDecoder::new(tok), Sampler::new(params, seed))
                .with_max_tokens(steps as u32);
        let mut out = Vec::new();
        loop {
            let batch = exec.decode(&mut session, &mut gstate).expect("decode spec");
            out.extend(batch.tokens);
            if batch.finish.is_some() {
                break;
            }
        }
        exec.boundary(&mut session);
        assert!(
            exec.speculator().stats.windows > 0,
            "expected at least one speculative verify window"
        );
        out
    }

    #[test]
    fn synthetic_muse_metal_dflash2_matches_single_row_and_reports_swa_ring() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target_path = dir.path().join("tiny-muse.gguf");
        let draft_path = dir.path().join("tiny-dflash2.gguf");
        write_synthetic_muse_gguf_with_ctx(&target_path, 64);
        std::fs::write(
            &draft_path,
            synthetic_dflash2_gguf_for("dflash.target_visits", &[0, 1], 128, 32, Some(1.0)),
        )
        .expect("write synthetic dflash2");

        let tok = test_tokenizer(32);
        let mut ref_runner =
            MetalStepRunner::open_gguf_muse(&target_path, 64, 8).expect("open ref muse");
        let ring = ref_runner
            .swa_ring_spec()
            .expect("muse exposes SwaRingSpec");
        assert_eq!(
            ring,
            SwaRingSpec {
                window: 8,
                slack: 64 - 8,
            }
        );
        assert!(ring.allows_verify_window(4));

        let prompt = [3u32, 17, 2, 9];
        let greedy = SamplingParams::greedy();
        let expected_greedy = run_one_row(&mut ref_runner, &prompt, 6, greedy, 42);
        let sampled = SamplingParams::new(0.8, 1.0, 0).expect("params");
        let expected_stoch = run_one_row(&mut ref_runner, &prompt, 6, sampled, 777);

        let spec_runner =
            MetalStepRunner::open_gguf_muse(&target_path, 64, 8).expect("open spec muse");
        let visits = spec_runner.trunk_visits();
        assert_eq!(visits, 2);
        let opts = Dflash2ServeOptions {
            drafter_path: draft_path,
            max_drafts: Some(3),
            adaptive: false,
            tap_mode: Dflash2TapMode::Post,
            verify_graphs: false,
        };
        let (mut exec, active_k) = open_tapped_dflash2_executor(
            spec_runner,
            None,
            visits,
            vec![],
            32,
            64,
            &opts,
            |_| Ok(()),
            |step, _drafter, max_drafts| step.metal_head_output(max_drafts),
        )
        .expect("open metal dflash2");
        assert_eq!(active_k, 3);

        let got_greedy = run_dflash2(&mut exec, &tok, &prompt, 6, greedy, 42);
        assert_eq!(
            got_greedy, expected_greedy,
            "greedy Muse DFlash-2 diverged from one-row"
        );
        let got_stoch = run_dflash2(&mut exec, &tok, &prompt, 6, sampled, 777);
        assert_eq!(
            got_stoch, expected_stoch,
            "stochastic Muse DFlash-2 diverged from one-row"
        );
    }

    #[test]
    fn synthetic_qwen_hybrid_metal_dflash2_rollback_matches_single_row() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target_path = dir.path().join("tiny-qwen.gguf");
        let draft_path = dir.path().join("tiny-dflash2-qwen.gguf");
        write_synthetic_qwen35moe_gguf(&target_path);
        std::fs::write(
            &draft_path,
            synthetic_dflash2_gguf_for("dflash.target_visits", &[0, 1], 256, 64, None),
        )
        .expect("write synthetic dflash2 qwen");

        let tok = test_tokenizer(64);
        let mut ref_runner =
            MetalStepRunner::open_gguf_qwen(&target_path, 64, 8).expect("open ref qwen");
        let prompt = [1u32, 4, 2, 7];
        let greedy = SamplingParams::greedy();
        let expected = run_one_row(&mut ref_runner, &prompt, 6, greedy, 99);

        let spec_runner =
            MetalStepRunner::open_gguf_qwen(&target_path, 64, 8).expect("open spec qwen");
        assert!(
            spec_runner.kept_bytes() > 0,
            "hybrid target carries recurrent state"
        );
        let visits = spec_runner.trunk_visits();
        let opts = Dflash2ServeOptions {
            drafter_path: draft_path,
            max_drafts: Some(3),
            adaptive: false,
            tap_mode: Dflash2TapMode::Post,
            verify_graphs: false,
        };
        let (mut exec, _active_k) = open_tapped_dflash2_executor(
            spec_runner,
            None,
            visits,
            vec![],
            64,
            64,
            &opts,
            |_| Ok(()),
            |step, _drafter, max_drafts| step.metal_head_output(max_drafts),
        )
        .expect("open qwen metal dflash2");
        let got = run_dflash2(&mut exec, &tok, &prompt, 6, greedy, 99);
        assert_eq!(got, expected, "hybrid Qwen DFlash-2 rollback diverged");
    }
}
