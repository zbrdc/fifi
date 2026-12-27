use super::{NemotronBlockKind, NemotronTextSpec};
use crate::EngError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NemotronKeyClass {
    Embedding,
    FinalNorm,
    LmHead,
    BlockNorm,
    MambaStateDecay,
    MambaSkip,
    MambaTimeBias,
    MambaConvolution,
    MambaInputProjection,
    MambaNorm,
    MambaOutputProjection,
    AttentionQuery,
    AttentionKey,
    AttentionValue,
    AttentionOutput,
    MoeRouter,
    MoeRouterCorrection,
    MoeLatentInput,
    MoeLatentOutput,
    MoeExpertUp,
    MoeExpertDown,
    MoeSharedUp,
    MoeSharedDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronTensorPart {
    Weight,
    Bias,
    InputScale,
    WeightScale,
    WeightScale2,
    Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemotronPlannedKey {
    pub block: Option<usize>,
    pub class: NemotronKeyClass,
    pub expert: Option<u32>,
    pub part: NemotronTensorPart,
}

impl NemotronBlockKind {
    /// Key classes observed in the pinned index, independent of quantization tensor parts.
    pub fn expected_key_classes(self) -> &'static [NemotronKeyClass] {
        use NemotronKeyClass::*;
        match self {
            Self::Mamba => &[
                BlockNorm,
                MambaStateDecay,
                MambaSkip,
                MambaTimeBias,
                MambaConvolution,
                MambaInputProjection,
                MambaNorm,
                MambaOutputProjection,
            ],
            Self::Attention => &[
                BlockNorm,
                AttentionQuery,
                AttentionKey,
                AttentionValue,
                AttentionOutput,
            ],
            Self::Moe => &[
                BlockNorm,
                MoeRouter,
                MoeRouterCorrection,
                MoeLatentInput,
                MoeLatentOutput,
                MoeExpertUp,
                MoeExpertDown,
                MoeSharedUp,
                MoeSharedDown,
            ],
        }
    }
}

use std::str::FromStr;

use NemotronKeyClass as K;
use NemotronTensorPart as P;

type KeyPart = (K, P);
type BlockKey = (Option<u32>, K, P);

impl NemotronTextSpec {
    /// Classify one index name. This method does not validate payloads or inventory completeness.
    pub fn key_plan(&self, name: &str) -> Result<NemotronPlannedKey, EngError> {
        let err = |d: &str| key_error(name, d);
        for (p, m) in [
            ("language_model.mtp.", "llm_config.num_nextn_predict_layers"),
            ("vision_model.", "vision_config"),
            ("vision_projector.", "vision_config"),
            ("mlp1.", "projector_hidden_size"),
            ("sound_model.", "sound_config"),
            ("audio_model.", "audio_config"),
        ] {
            if name.starts_with(p) {
                return Err(err(&format!("{m} is out of scope for text execution")));
            }
        }
        if let Some((class, part)) = match name {
            "language_model.backbone.embeddings.weight" => Some((K::Embedding, P::Weight)),
            "language_model.backbone.norm_f.weight" => Some((K::FinalNorm, P::Weight)),
            _ => name
                .strip_prefix("language_model.lm_head.")
                .and_then(|p| projection_part(p, false))
                .map(|p| (K::LmHead, p)),
        } {
            return Ok(planned(None, class, None, part));
        }
        let tail = name
            .strip_prefix("language_model.backbone.layers.")
            .ok_or_else(|| err("unknown text tensor namespace"))?;
        let (idx, tail) = tail
            .split_once('.')
            .ok_or_else(|| err("missing block component"))?;
        let block: usize = parse_idx(idx, name, "block")?;
        let kind = self
            .block_order()
            .get(block)
            .ok_or_else(|| err("block index out of range"))?;
        let (expert, class, part) = self.parse_block_tail(name, tail)?;
        if !kind.expected_key_classes().contains(&class) {
            return Err(err("tensor class does not match block type"));
        }
        Ok(planned(Some(block), class, expert, part))
    }

    fn parse_block_tail(&self, name: &str, tail: &str) -> Result<BlockKey, EngError> {
        let err = |d: &str| key_error(name, d);
        if let Some((c, p)) = fixed_block_key(tail) {
            return Ok((None, c, p));
        }
        let rest = tail
            .strip_prefix("mixer.")
            .ok_or_else(|| err("unknown block tensor"))?;
        let pieces: Vec<_> = rest.split('.').collect();
        match pieces.as_slice() {
            [proj, part] => {
                let c = match *proj {
                    "in_proj" => K::MambaInputProjection,
                    "out_proj" => K::MambaOutputProjection,
                    "q_proj" => K::AttentionQuery,
                    "k_proj" => K::AttentionKey,
                    "v_proj" => K::AttentionValue,
                    "o_proj" => K::AttentionOutput,
                    _ => return Err(err("unknown projection")),
                };
                let p = projection_part(part, false)
                    .ok_or_else(|| err("unknown projection tensor part"))?;
                Ok((None, c, p))
            }
            ["experts", num, proj, part] => {
                let n: u32 = parse_idx(num, name, "expert")?;
                if n >= self.moe_geometry().routed_experts {
                    return Err(err("expert index out of range"));
                }
                expert_proj(name, Some(n), proj, part)
            }
            ["shared_experts", proj, part] => expert_proj(name, None, proj, part),
            _ => Err(err("unknown block tensor")),
        }
    }
}

fn planned(block: Option<usize>, class: K, expert: Option<u32>, part: P) -> NemotronPlannedKey {
    NemotronPlannedKey {
        block,
        class,
        expert,
        part,
    }
}

fn fixed_block_key(tail: &str) -> Option<KeyPart> {
    Some(match tail {
        "norm.weight" => (K::BlockNorm, P::Weight),
        "mixer.A_log" => (K::MambaStateDecay, P::Value),
        "mixer.D" => (K::MambaSkip, P::Value),
        "mixer.dt_bias" => (K::MambaTimeBias, P::Value),
        "mixer.conv1d.weight" => (K::MambaConvolution, P::Weight),
        "mixer.conv1d.bias" => (K::MambaConvolution, P::Bias),
        "mixer.norm.weight" => (K::MambaNorm, P::Weight),
        "mixer.gate.weight" => (K::MoeRouter, P::Weight),
        "mixer.gate.e_score_correction_bias" => (K::MoeRouterCorrection, P::Value),
        "mixer.fc1_latent_proj.weight" => (K::MoeLatentInput, P::Weight),
        "mixer.fc2_latent_proj.weight" => (K::MoeLatentOutput, P::Weight),
        _ => return None,
    })
}

fn expert_proj(name: &str, ex: Option<u32>, proj: &str, p: &str) -> Result<BlockKey, EngError> {
    let shared = ex.is_none();
    let label = if shared { "shared expert" } else { "expert" };
    let class = match (shared, proj) {
        (false, "up_proj") => K::MoeExpertUp,
        (false, "down_proj") => K::MoeExpertDown,
        (true, "up_proj") => K::MoeSharedUp,
        (true, "down_proj") => K::MoeSharedDown,
        _ => return Err(key_error(name, &format!("unknown {label} projection"))),
    };
    let part = projection_part(p, true)
        .ok_or_else(|| key_error(name, &format!("unknown {label} tensor part")))?;
    Ok((ex, class, part))
}

fn parse_idx<T: FromStr + ToString>(s: &str, name: &str, kind: &str) -> Result<T, EngError> {
    let value: T = s
        .parse()
        .map_err(|_| key_error(name, &format!("invalid {kind} index")))?;
    if value.to_string() != s {
        return Err(key_error(name, &format!("noncanonical {kind} index")));
    }
    Ok(value)
}

fn projection_part(part: &str, second_scale: bool) -> Option<P> {
    match part {
        "weight" => Some(P::Weight),
        "input_scale" => Some(P::InputScale),
        "weight_scale" => Some(P::WeightScale),
        "weight_scale_2" if second_scale => Some(P::WeightScale2),
        _ => None,
    }
}

fn key_error(name: &str, detail: &str) -> EngError {
    EngError::Checkpoint(format!("Nemotron 3.5 text key {name}: {detail}"))
}
