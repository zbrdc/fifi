//! SenseNova's host step plugs into the shared serial decode session.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::family::executor::StartedEngine;
use crate::{
    EngError,
    family::{
        engine_announce::{bounded_context, spawn_planned_engine},
        executor::SerialDecode,
        gguf_select,
        project::gguf::GgufProjector,
        session::{DecodeSession, TokenStepper},
    },
    sched::worker::ReadyNote,
    tokenizer::gguf::bundle_from_lone_gguf_for,
    weights::{GgufLimits, GgufWeights, MetaValue, shared_header},
};

use super::{
    ARCHITECTURE,
    step::{self, LoopState},
    weights::LoopWeights,
};

// Every row is a synchronous host forward; allow cancellation between rows.
const PREFILL_PIECE: usize = 1;
// The host reference step serves this many positions: it keeps an f32 cache in host memory and
// takes minutes per token, so it is a reference, not a serving path. The card step has no such
// constant: it serves the model's trained context, cut to what the device admits.
pub(super) const CONTEXT_LIMIT: u32 = 4096;
pub(super) const LIMITS: GgufLimits = GgufLimits {
    max_header_bytes: 32 << 20,
    max_tensor_bytes: 8 << 30,
};

/// An explicit file selects its own shard set. In a directory select only the text architecture.
pub(crate) fn select_gguf(model: &Path) -> Result<PathBuf, EngError> {
    gguf_select::select_by_architecture(
        model,
        ARCHITECTURE,
        "SenseNova model",
        "SenseNova weights",
        LIMITS.max_header_bytes,
        "sensenova",
    )
}

/// The context the model was trained for, from its header.
fn trained_context(file: &Path) -> Result<u32, EngError> {
    let header = shared_header(file, LIMITS.max_header_bytes)?;
    match header.meta("sensenova_loop.context_length") {
        Some(MetaValue::U32(n)) if *n > 1 => Ok(*n),
        _ => Err(EngError::Checkpoint(
            "sensenova: invalid context_length".into(),
        )),
    }
}

/// The refusal for a context above the host reference step's cap.
pub(super) fn host_context_refusal(wanted: u32) -> String {
    let remedy = if cfg!(feature = "native-cuda") {
        "set FIFI_SENSENOVA_CUDA=1 for the card step, which plans the context with the shared planner"
    } else {
        "the card step needs a build with the native-cuda feature"
    };
    format!(
        "sensenova: the host reference step serves at most {CONTEXT_LIMIT} positions, got {wanted}; {remedy}"
    )
}

pub fn start_engine(
    model: &Path,
    requested_context: Option<u32>,
    prefix_reuse: bool,
    kv_cache: Option<&crate::family::kv_disk::KvCacheSettings>,
    ready_note: ReadyNote,
) -> Result<(StartedEngine, bool, bool), EngError> {
    let cuda = std::env::var("FIFI_SENSENOVA_CUDA").is_ok_and(|v| v == "1");
    if !cuda && kv_cache.is_some() {
        return Err(EngError::BadRequest(
            "engine config: SenseNova CPU serving keeps no on-disk kv_cache (set FIFI_SENSENOVA_CUDA=1)".into(),
        ));
    }
    let file = select_gguf(model)?;
    let bundle = bundle_from_lone_gguf_for(&file, crate::family::QWEN_PROTOCOL)?;
    let (sampler_vocab, eos, trained) = (
        bundle.vocab_size() as usize,
        bundle.eos_token_ids().to_vec(),
        trained_context(&file)?,
    );
    let (engine, context_limit, kv_disk) = if cuda {
        #[cfg(feature = "native-cuda")]
        {
            crate::family::step::loop_step::serve::start(
                file,
                LIMITS,
                ready_note,
                eos,
                sampler_vocab,
                trained,
                requested_context,
                prefix_reuse,
                kv_cache,
                bundle.identity(),
                super::FAMILY,
                crate::family::qwen::recipe::ROUTED_EXPERTS,
                crate::family::qwen::recipe::model_of,
            )?
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            let _ = (
                file,
                ready_note,
                eos,
                sampler_vocab,
                trained,
                requested_context,
                prefix_reuse,
                kv_cache,
            );
            return Err(EngError::BadRequest(
                "engine config: FIFI_SENSENOVA_CUDA=1 needs a build with the native-cuda feature"
                    .into(),
            ));
        }
    } else {
        // The step's own cap binds only when the checkpoint was trained for more than the cap.
        if let Some(wanted) =
            requested_context.filter(|wanted| *wanted > CONTEXT_LIMIT && *wanted <= trained)
        {
            return Err(EngError::BadRequest(host_context_refusal(wanted)));
        }
        let limit = bounded_context("sensenova", requested_context, trained.min(CONTEXT_LIMIT))?;
        let (engine, limit) = spawn_planned_engine::<SerialDecode<HostLoopStep>, _>(
            PREFILL_PIECE,
            ready_note,
            "sensenova",
            move |_, announce| {
                let step = HostLoopStep::open(&file)?;
                let exec = SerialDecode::new(step, eos, sampler_vocab, limit as usize);
                announce(limit);
                Ok((exec, DecodeSession::default()))
            },
        )?;
        (engine, limit, false)
    };
    let started = StartedEngine {
        engine,
        bundle,
        context_limit,
    };
    Ok((started, cuda, kv_disk))
}

pub(super) struct HostLoopStep {
    weights: LoopWeights,
    projector: GgufProjector,
    state: LoopState,
    pos: u32,
}

impl HostLoopStep {
    pub(super) fn open(file: &Path) -> Result<Self, EngError> {
        // Check each used matrix and vector in its host role, including BF16 matrices;
        // the GGUF reader's default admission list is for native CUDA kernels.
        let weights = LoopWeights::open(Arc::new(GgufWeights::open_any_type(file, LIMITS, None)?))?;
        let projector = weights.projector();
        let state = LoopState::new(weights.shape(), weights.plan());
        Ok(Self {
            weights,
            projector,
            state,
            pos: 0,
        })
    }

    fn advance(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        let hidden = step::trunk(
            &mut self.projector,
            &self.weights,
            &mut self.state,
            token,
            self.pos,
        )?;
        self.pos += 1;
        Ok(hidden)
    }
}

impl TokenStepper for HostLoopStep {
    const OPERATION: &'static str = "sensenova_logits";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.advance(token).map(drop)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        let hidden = self.advance(token)?;
        step::logits(&mut self.projector, &self.weights, &hidden)
    }

    fn fed(&self) -> usize {
        self.pos as usize
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.state.clear();
        self.pos = 0;
        Ok(())
    }

    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        host_numerical_terms(
            self.weights.sampled_identity(),
            self.weights.shape(),
            self.weights.plan(),
            self.weights.rope(),
        )
    }
}

fn host_numerical_terms(
    weights_sha: Option<String>,
    shape: &crate::family::step::loop_shape::LoopShape,
    plan: &super::LoopPlan,
    rope: &crate::family::step::loop_shape::RopePlan,
) -> Option<crate::family::execution_identity::NumericalTerms> {
    use crate::family::execution_identity::{NumericalTerms, digest_of};
    let weights = weights_sha.filter(|sha| !sha.is_empty())?;
    Some(NumericalTerms {
        weights: Some(weights),
        numeric_path: Some("sensenova-host-f32".to_owned()),
        kv: Some(digest_of("sensenova-host-kv-v1", &(rope, shape))),
        recurrence: Some(digest_of("sensenova-host-recurrence-v1", plan)),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn sensenova_refuses_a_cached_header_over_its_cap() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large-header.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes()); // no tensors
        bytes.extend_from_slice(&2_u64.to_le_bytes()); // two metadata entries
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8_u32.to_le_bytes()); // string
        string(&mut bytes, ARCHITECTURE);
        string(&mut bytes, "test.padding");
        bytes.extend_from_slice(&9_u32.to_le_bytes()); // array
        bytes.extend_from_slice(&0_u32.to_le_bytes()); // u8 elements
        bytes.extend_from_slice(&LIMITS.max_header_bytes.to_le_bytes());
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&bytes).unwrap();
        let length = bytes.len() as u64 + LIMITS.max_header_bytes;
        file.set_len(length).unwrap();
        drop(file);

        let header = shared_header(&path, length).unwrap();
        assert_eq!(header.header_len(), length);
        let err = select_gguf(&path).unwrap_err();
        assert!(err.describe().contains("exceeds 32 MiB"), "{err:?}");
    }

    #[test]
    fn host_numerical_terms_bind_weights_rope_and_loop_count() {
        use crate::family::execution_identity::EngineNumericalIdentity;
        use crate::family::step::loop_shape::{LoopShape, RopePlan};
        let shape = LoopShape {
            hidden: 8,
            feed_forward: 16,
            heads_q: 2,
            heads_kv: 1,
            head_dim: 4,
            delta_key_heads: 1,
            delta_key_dim: 2,
            delta_value_heads: 2,
            delta_value_dim: 2,
            conv_kernel: 2,
            vocab: 11,
            context: 512,
            eps: 1e-6,
        };
        let plan = super::super::LoopPlan {
            loop_start: 4,
            loop_end: 28,
            loop_count: 2,
            mhc_start: 4,
            mhc_end: 28,
            mhc_iterations: 20,
            mhc_pre_scale: 1.0,
            mhc_fixed_identity: false,
            recurrent: vec![true; 56],
        };
        let rope = RopePlan {
            dims: 4,
            sections: [1, 1, 0, 0],
            freq_base: 10_000.0,
            factor: 1.0,
            original_context: 512,
        };
        assert!(host_numerical_terms(None, &shape, &plan, &rope).is_none());
        assert!(host_numerical_terms(Some(String::new()), &shape, &plan, &rope).is_none());

        let base = EngineNumericalIdentity::new(
            host_numerical_terms(Some("weights-a".into()), &shape, &plan, &rope).unwrap(),
        );
        let repeat = EngineNumericalIdentity::new(
            host_numerical_terms(Some("weights-a".into()), &shape, &plan, &rope).unwrap(),
        );
        let other_weights = EngineNumericalIdentity::new(
            host_numerical_terms(Some("weights-b".into()), &shape, &plan, &rope).unwrap(),
        );
        let mut other_rope = rope.clone();
        other_rope.freq_base = 1_000_000.0;
        let diff_rope = EngineNumericalIdentity::new(
            host_numerical_terms(Some("weights-a".into()), &shape, &plan, &other_rope).unwrap(),
        );
        let mut other_plan = plan.clone();
        other_plan.loop_count = 3;
        let diff_loop = EngineNumericalIdentity::new(
            host_numerical_terms(Some("weights-a".into()), &shape, &other_plan, &rope).unwrap(),
        );
        assert_eq!(base.digest, repeat.digest);
        assert_ne!(base.digest, other_weights.digest);
        assert_ne!(base.digest, diff_rope.digest);
        assert_ne!(base.digest, diff_loop.digest);
    }
}
