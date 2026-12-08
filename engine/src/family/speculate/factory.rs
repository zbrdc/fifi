//! Unified drafter factory across N-gram, MTP, DFlash/DSpark v1, and DFlash2.
//!
//! Staged: only tests construct a drafter through [`build_drafter`] or
//! [`UnifiedDrafter::open_dflash`] until a family adopts the factory.

use std::path::Path;

use super::{
    accept::Accepted,
    config::{DraftMode, SpecConfig, draft_mode_name},
    dflash2::Dflash2Drafter,
    driver::{Drafter, Proposal, RepeatDrafter, Speculator, TargetConditioning},
    floodgates::{FloodgatesConfig, FloodgatesDrafter, FloodgatesLora, ShallowLoopDraft},
    mtp::{ChainSettings, MtpDrafter, MtpHead},
    planner::VerifyCostModel,
    window::Window,
};
use crate::{
    EngError,
    weights::{GgufLimits, GgufWeights, MetaValue},
};

#[cfg(target_pointer_width = "64")]
use super::dspark::DsparkDrafter;
#[cfg(target_pointer_width = "64")]
use crate::weights::dspark_gguf::DsparkGguf;

const PEEK_HEADER_LIMIT: u64 = 32 << 20;
const PEEK_TENSOR_LIMIT: u64 = 1 << 30;

/// Variant of a DFlash GGUF sidecar detected from its header metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DflashKind {
    Dspark,
    Dflash2,
}

/// Conditioning geometry required by a loaded DFlash sidecar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DflashSpec {
    pub(crate) kind: DflashKind,
    pub(crate) target_layers: Vec<usize>,
    pub(crate) max_drafts: usize,
    pub(crate) width: usize,
    pub(crate) vocab: usize,
}

/// One drafter type covering every speculative strategy in the shared tree.
pub(crate) enum UnifiedDrafter {
    Repeat(RepeatDrafter),
    Mtp(MtpDrafter<Box<dyn MtpHead>>),
    #[cfg(target_pointer_width = "64")]
    Dspark(Box<DsparkDrafter>),
    Dflash2(Box<Dflash2Drafter>),
    Floodgates(Box<FloodgatesDrafter<Box<dyn ShallowLoopDraft>>>),
}

impl UnifiedDrafter {
    /// Opens a DFlash GGUF sidecar, auto-detecting DFlash2 vs DSpark v1 from the header.
    pub(crate) fn open_dflash(path: &Path) -> Result<(Self, DflashSpec), EngError> {
        let kind = detect_dflash_kind(path)?;
        match kind {
            DflashKind::Dflash2 => {
                let drafter = Dflash2Drafter::open(path)?;
                let c = drafter.config();
                let spec = DflashSpec {
                    kind,
                    target_layers: c.target_visits.clone(),
                    max_drafts: c.draft_count(),
                    width: c.target_hidden_size,
                    vocab: c.vocab_size,
                };
                Ok((Self::Dflash2(Box::new(drafter)), spec))
            }
            DflashKind::Dspark => {
                #[cfg(target_pointer_width = "64")]
                {
                    let model = DsparkGguf::open(path)?;
                    let c = model.config();
                    let spec = DflashSpec {
                        kind,
                        target_layers: c.target_layers.clone(),
                        max_drafts: c.block_size.saturating_sub(1),
                        width: c.width,
                        vocab: c.vocab,
                    };
                    Ok((Self::Dspark(Box::new(DsparkDrafter::new(model))), spec))
                }
                #[cfg(not(target_pointer_width = "64"))]
                {
                    Err(EngError::BadRequest(
                        "DSpark GGUF drafter requires a 64-bit host".into(),
                    ))
                }
            }
        }
    }

    /// Enables CUDA acceleration on backends that support it (DSpark and DFlash2).
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn enable_cuda(
        &mut self,
        cuda: &crate::kernels::cuda::CudaContext,
        context: usize,
        reserve_floor: impl Fn(u64) -> u64,
    ) -> Result<(), EngError> {
        match self {
            #[cfg(target_pointer_width = "64")]
            Self::Dspark(d) => d.enable_cuda(cuda, context, reserve_floor),
            Self::Dflash2(d) => d.enable_cuda(cuda, reserve_floor),
            Self::Repeat(_) | Self::Mtp(_) | Self::Floodgates(_) => Ok(()),
        }
    }
}

impl Drafter for UnifiedDrafter {
    fn propose(&mut self, history: &[u32], room: usize) -> Result<Proposal, EngError> {
        match self {
            Self::Repeat(d) => d.propose(history, room),
            Self::Mtp(d) => d.propose(history, room),
            #[cfg(target_pointer_width = "64")]
            Self::Dspark(d) => d.propose(history, room),
            Self::Dflash2(d) => d.propose(history, room),
            Self::Floodgates(d) => d.propose(history, room),
        }
    }

    fn propose_conditioned(
        &mut self,
        history: &[u32],
        room: usize,
        target: Option<TargetConditioning<'_>>,
    ) -> Result<Proposal, EngError> {
        match self {
            Self::Repeat(d) => d.propose_conditioned(history, room, target),
            Self::Mtp(d) => d.propose_conditioned(history, room, target),
            #[cfg(target_pointer_width = "64")]
            Self::Dspark(d) => d.propose_conditioned(history, room, target),
            Self::Dflash2(d) => d.propose_conditioned(history, room, target),
            Self::Floodgates(d) => d.propose_conditioned(history, room, target),
        }
    }

    fn observe(&mut self, window: &Window, accepted: &Accepted) -> Result<(), EngError> {
        match self {
            Self::Repeat(d) => d.observe(window, accepted),
            Self::Mtp(d) => d.observe(window, accepted),
            #[cfg(target_pointer_width = "64")]
            Self::Dspark(d) => d.observe(window, accepted),
            Self::Dflash2(d) => d.observe(window, accepted),
            Self::Floodgates(d) => d.observe(window, accepted),
        }
    }
}

/// Model-provided inputs for constructing a Floodgates shallow-loop drafter.
pub(crate) struct FloodgatesInputs {
    pub(crate) source: Box<dyn ShallowLoopDraft>,
    pub(crate) config: FloodgatesConfig,
}

/// Builds the configured drafter for any model family.
///
/// Returns `Ok(None)` when `config.mode == DraftMode::Disabled`. For `DraftMode::Dflash`, returns
/// the auto-detected DSpark or DFlash2 drafter together with its [`DflashSpec`].
pub(crate) fn build_drafter(
    config: &SpecConfig,
    mtp_head: Option<Box<dyn MtpHead>>,
) -> Result<Option<(UnifiedDrafter, Option<DflashSpec>)>, EngError> {
    build_drafter_with_floodgates(config, mtp_head, None)
}

/// Builds the configured drafter, including [`DraftMode::Floodgates`] when a looped model supplies
/// [`FloodgatesInputs`].
pub(crate) fn build_drafter_with_floodgates(
    config: &SpecConfig,
    mtp_head: Option<Box<dyn MtpHead>>,
    floodgates: Option<FloodgatesInputs>,
) -> Result<Option<(UnifiedDrafter, Option<DflashSpec>)>, EngError> {
    match config.mode {
        DraftMode::Disabled => Ok(None),
        DraftMode::Ngram => Ok(Some((
            UnifiedDrafter::Repeat(RepeatDrafter::new(
                (config.ngram_match_min, config.hybrid_tokens),
                (config.window_drafts(), config.hybrid_drafts()),
            )),
            None,
        ))),
        DraftMode::Mtp => {
            let head = mtp_head.ok_or_else(|| {
                EngError::BadRequest(
                    "draft_mode mtp requires a target family MtpHead implementation".into(),
                )
            })?;
            let settings = ChainSettings {
                ceiling: config.window_drafts(),
                dynamic: config.dynamic,
                confidence: config.confidence,
            };
            Ok(Some((
                UnifiedDrafter::Mtp(MtpDrafter::new(head, settings)),
                None,
            )))
        }
        DraftMode::Dflash => {
            let path = config.draft_model_path.as_deref().ok_or_else(|| {
                EngError::BadRequest("draft_mode dflash needs draft_model_path".into())
            })?;
            let (drafter, spec) = UnifiedDrafter::open_dflash(path)?;
            Ok(Some((drafter, Some(spec))))
        }
        DraftMode::Floodgates => {
            let mut inputs = floodgates.ok_or_else(|| {
                EngError::BadRequest(
                    "draft_mode floodgates requires a looped model ShallowLoopDraft implementation"
                        .into(),
                )
            })?;
            if let Some(passes) = config.floodgates_passes {
                inputs.config.min_passes = passes;
                inputs.config.max_passes = passes;
                inputs.config.elastic = false;
            }
            let lora = match config.floodgates_lora_path.as_deref() {
                Some(path) => FloodgatesLora::open_gguf(path)?,
                None => FloodgatesLora::empty(),
            };
            let drafter = FloodgatesDrafter::new(inputs.source, inputs.config, lora)?;
            Ok(Some((UnifiedDrafter::Floodgates(Box::new(drafter)), None)))
        }
    }
}

fn detect_dflash_kind(path: &Path) -> Result<DflashKind, EngError> {
    let w = GgufWeights::open_any_type(
        path,
        GgufLimits {
            max_header_bytes: PEEK_HEADER_LIMIT,
            max_tensor_bytes: PEEK_TENSOR_LIMIT,
        },
        None,
    )?;
    w.require_single_file("DFlash")?;
    let h = w.header();
    if !matches!(h.meta("general.architecture"), Some(MetaValue::String(a)) if a == "dflash") {
        return Err(EngError::BadRequest(
            "DFlash sidecar: general.architecture must be \"dflash\"".into(),
        ));
    }
    let is_dflash2 = h.meta_u32("dflash.selector_top_k").is_some_and(|k| k > 0)
        || matches!(
            h.meta("dflash.selector_softcap_after_correction"),
            Some(MetaValue::Bool(true))
        );
    if is_dflash2 {
        Ok(DflashKind::Dflash2)
    } else {
        Ok(DflashKind::Dspark)
    }
}

/// Per-model prior of the n-gram arm's verification cost curve, in milliseconds: the single-row
/// step, the marginal cost of each further row and the sampler overhead of a verify step. The
/// Qwen3.6 window is eager — every row goes through the one-row `run_token` — so the marginal
/// cost of a row is about one more single-row step and the prior seeds it that way. `Speculator`
/// measures `T(1)` with one plain step before it prices any depth, and the online medians then
/// replace both figures, so the prior only shapes the first windows.
const NGRAM_PRIOR_BASE_MS: f64 = 10.0;
const NGRAM_PRIOR_SLOPE_MS_PER_ROW: f64 = 10.0;
const NGRAM_PRIOR_SAMPLER_MS: f64 = 0.0;

/// The n-gram arm a config asks for, priced against the plain one-row step when `price` is on.
/// A disabled entry arms nothing; any other mode is refused, because a `Speculator` over
/// [`RepeatDrafter`] carries the n-gram arm only. The family keeps its own window cap in front
/// of this call.
pub(crate) fn ngram_speculator(
    config: &SpecConfig,
    price: bool,
) -> Result<Option<Speculator<RepeatDrafter>>, EngError> {
    match config.mode {
        DraftMode::Disabled => Ok(None),
        DraftMode::Ngram => Ok(Some(priced_ngram(
            Speculator::new(
                RepeatDrafter::new(
                    (config.ngram_match_min, config.hybrid_tokens),
                    (config.window_drafts(), config.hybrid_drafts()),
                ),
                config.max_rows - 1,
            ),
            price,
        ))),
        _ => Err(EngError::BadRequest(format!(
            "draft_mode {} has no draft step yet",
            draft_mode_name(config.mode)
        ))),
    }
}

/// `speculator` priced against the plain one-row step when `price` is on: the shared
/// [`VerifyCostModel`] carries the n-gram prior and `k = 0` becomes a candidate like any other,
/// so an unprofitable window stands down instead of spending the whole room. With `price` off
/// the speculator is returned as it is, so the explicit rollback keeps the full-room drafter.
pub(crate) fn priced_ngram(
    speculator: Speculator<RepeatDrafter>,
    price: bool,
) -> Speculator<RepeatDrafter> {
    if !price {
        return speculator;
    }
    speculator.with_cost_model(VerifyCostModel::new(
        NGRAM_PRIOR_BASE_MS,
        NGRAM_PRIOR_SLOPE_MS_PER_ROW,
        NGRAM_PRIOR_SAMPLER_MS,
    ))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use super::*;
    use crate::family::speculate::{
        config::SpecOptions, dflash2::tests::synthetic_dflash2_gguf, driver::DraftOutput,
        mtp::HeadStep,
    };

    #[test]
    fn spec_price_attaches_the_pricer_only_when_the_decision_is_on() {
        let arm = || Speculator::new(RepeatDrafter::new((2, 64), (4, 2)), 7);
        let unpriced = priced_ngram(arm(), false);
        assert!(
            unpriced.cost_model().is_none(),
            "the rollback keeps the full-room drafter"
        );
        let priced = priced_ngram(arm(), true);
        let model = priced.cost_model().expect("a pricer");
        assert_eq!(model.forward_ms(1), 10.0, "the eager-window prior");
        assert_eq!(
            model.slope_ms_per_row(),
            10.0,
            "one more single-row step per row"
        );
        assert!(
            !model.has_bucket(1),
            "the first decode measures T(1) with a plain step before any depth is priced"
        );
    }

    struct FakeMtpHead;

    impl MtpHead for FakeMtpHead {
        fn begin(&mut self) -> Result<(), EngError> {
            Ok(())
        }

        fn step(&mut self, previous: u32) -> Result<HeadStep, EngError> {
            Ok(HeadStep {
                token: previous + 1,
                probability: 0.9,
            })
        }

        fn commit(&mut self, _: &Window, _: usize) -> Result<(), EngError> {
            Ok(())
        }
    }

    struct FakeOutput;

    impl DraftOutput for FakeOutput {
        fn embedding(&self, token: u32) -> Result<Vec<f32>, EngError> {
            Ok((0..16).map(|i| (token + i) as f32 * 0.01).collect())
        }

        fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
            let s: f32 = hidden.iter().sum();
            Ok((0..32).map(|v| (v as f32 * 0.1 + s).sin()).collect())
        }
    }

    #[test]
    fn build_drafter_handles_disabled_ngram_mtp_and_dflash2() {
        assert!(
            build_drafter(&SpecConfig::default(), None)
                .unwrap()
                .is_none()
        );

        let ngram_cfg = SpecConfig::new(&SpecOptions {
            draft_mode: Some("ngram".into()),
            ..SpecOptions::default()
        })
        .unwrap();
        let (mut ngram, spec) = build_drafter(&ngram_cfg, None).unwrap().unwrap();
        assert!(spec.is_none());
        let prop = ngram.propose(&[1, 2, 3, 4, 1, 2], 2).unwrap();
        assert_eq!(prop.tokens, vec![3, 4]);

        let mtp_cfg = SpecConfig::new(&SpecOptions {
            draft_mode: Some("mtp".into()),
            mtp_model_dir: Some(PathBuf::from("/tmp/fake-mtp")),
            ..SpecOptions::default()
        })
        .unwrap();
        assert!(build_drafter(&mtp_cfg, None).is_err());
        let (mut mtp, spec) = build_drafter(&mtp_cfg, Some(Box::new(FakeMtpHead)))
            .unwrap()
            .unwrap();
        assert!(spec.is_none());
        let prop = mtp.propose(&[10], 2).unwrap();
        assert_eq!(prop.tokens, vec![11, 12]);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dflash2.gguf");
        std::fs::write(&path, synthetic_dflash2_gguf("dflash.target_layers")).unwrap();
        let dflash_cfg = SpecConfig::new(&SpecOptions {
            draft_mode: Some("dflash".into()),
            draft_model_path: Some(path),
            ..SpecOptions::default()
        })
        .unwrap();
        let (mut dflash, spec) = build_drafter(&dflash_cfg, None).unwrap().unwrap();
        let spec = spec.expect("DflashSpec returned");
        assert_eq!(spec.kind, DflashKind::Dflash2);
        assert_eq!(spec.target_layers, vec![1, 3]);
        assert_eq!(spec.max_drafts, 3);

        let features: Vec<Arc<[f32]>> = (0..2)
            .map(|_| Arc::<[f32]>::from(vec![0.1f32; 32]))
            .collect();
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let lineage = Arc::new(());
        let cond = TargetConditioning {
            features: &features,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            lineage: &lineage,
            output: &FakeOutput,
        };
        let prop = dflash
            .propose_conditioned(&[1, 2, 5], 3, Some(cond))
            .unwrap();
        assert_eq!(prop.tokens.len(), 3);

        struct FakeShallow;
        impl ShallowLoopDraft for FakeShallow {
            fn draft_shallow(
                &mut self,
                inputs: &[u32],
                _: usize,
                _: &crate::family::speculate::floodgates::ShallowPassPlan,
                _: &FloodgatesLora,
                room: usize,
            ) -> Result<Proposal, EngError> {
                Ok(Proposal {
                    tokens: (1..=room).map(|k| inputs[0] + k as u32).collect(),
                    scores: Vec::new(),
                })
            }
        }
        let fg_cfg = SpecConfig::new(&SpecOptions {
            draft_mode: Some("floodgates".into()),
            floodgates_passes: Some(1),
            ..SpecOptions::default()
        })
        .unwrap();
        assert!(build_drafter(&fg_cfg, None).is_err());
        let (mut fg, spec) = build_drafter_with_floodgates(
            &fg_cfg,
            None,
            Some(FloodgatesInputs {
                source: Box::new(FakeShallow),
                config: FloodgatesConfig {
                    topology: crate::family::speculate::floodgates::LoopedTopology::inkling2_mini(),
                    min_passes: 1,
                    max_passes: 2,
                    draft_tokens: 3,
                    mask_token_id: Some(99),
                    elastic: true,
                    kv_alignment:
                        crate::family::speculate::floodgates::KvSlotAlignment::PassAligned,
                },
            }),
        )
        .unwrap()
        .unwrap();
        assert!(spec.is_none());
        let prop = fg.propose(&[1, 10], 2).unwrap();
        assert_eq!(prop.tokens, vec![11, 12]);
    }
}
