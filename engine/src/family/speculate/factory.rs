//! Unified drafter factory across N-gram, MTP, DFlash/DSpark v1, and DFlash2.
//!
//! Any target model family (CUDA, Metal/Mac, or CPU) constructs its drafter through
//! [`build_drafter`] or [`UnifiedDrafter::open_dflash`] and runs it through the shared
//! [`super::driver::Speculator`] and [`Drafter`] interface.

#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "unified speculative drafter factory staged for cross-family serving integration"
    )
)]

use std::path::Path;

use super::{
    accept::Accepted,
    config::{DraftMode, SpecConfig},
    dflash2::Dflash2Drafter,
    driver::{Drafter, Proposal, RepeatDrafter, TargetConditioning},
    floodgates::{FloodgatesConfig, FloodgatesDrafter, FloodgatesLora, ShallowLoopDraft},
    mtp::{ChainSettings, MtpDrafter, MtpHead},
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

    /// Enables CUDA acceleration on backends that support it (currently DSpark; DFlash2 keeps its
    /// portable CPU fallback until its CUDA backend lands).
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
            Self::Repeat(_) | Self::Mtp(_) | Self::Dflash2(_) | Self::Floodgates(_) => Ok(()),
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use super::*;
    use crate::family::speculate::{
        config::SpecOptions, dflash2::tests::synthetic_dflash2_gguf, driver::DraftOutput,
        mtp::HeadStep,
    };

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
