use super::quantization::ModuleQuantization;
use super::spec::{AttentionKind, FamilySpec};
use super::weight_plan::WeightPlan;
use crate::EngError;
use crate::kernels::{PackedWeight, QuantizationMode, QuantizationSpec};
use crate::tensor::{Dtype, Tensor};
use crate::weights::WeightSource;

/// Validated at construction: payload, scale, and bias storage are compared against the logical
/// shape and the quantization the weight plan resolved.
#[derive(Debug)]
pub struct ProjectionWeights {
    packed: PackedWeight,
}

impl ProjectionWeights {
    pub fn packed(&self) -> &PackedWeight {
        &self.packed
    }
}

pub struct ExpertStack {
    pub gate: ProjectionWeights,
    pub up: ProjectionWeights,
    pub down: ProjectionWeights,
}

pub struct SharedExpertWeights {
    pub shared_gate: ProjectionWeights,
    pub gate: ProjectionWeights,
    pub up: ProjectionWeights,
    pub down: ProjectionWeights,
}

pub struct AttentionWeights {
    pub q: ProjectionWeights,
    pub k: ProjectionWeights,
    pub v: ProjectionWeights,
    pub o: ProjectionWeights,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
}

pub struct DeltaWeights {
    pub in_proj_qkv: ProjectionWeights,
    pub in_proj_z: ProjectionWeights,
    pub in_proj_a: ProjectionWeights,
    pub in_proj_b: ProjectionWeights,
    pub out_proj: ProjectionWeights,
    pub conv1d: Tensor,
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    pub norm: Tensor,
}

pub enum MixerWeights {
    Attention(Box<AttentionWeights>),
    DeltaNet(Box<DeltaWeights>),
}

pub enum FeedForwardWeights {
    Dense {
        gate: Box<ProjectionWeights>,
        up: Box<ProjectionWeights>,
        down: Box<ProjectionWeights>,
    },
    Moe {
        router: Box<ProjectionWeights>,
        experts: Box<ExpertStack>,
        shared: Box<SharedExpertWeights>,
    },
}

pub struct LayerWeights {
    pub input_norm: Tensor,
    pub post_attention_norm: Tensor,
    pub feed_forward: FeedForwardWeights,
    pub mixer: MixerWeights,
}

impl LayerWeights {
    pub fn resolve<S: WeightSource + ?Sized>(
        source: &S,
        spec: &FamilySpec,
        layer: u32,
        plan: &WeightPlan,
    ) -> Result<Self, EngError> {
        let kind = spec
            .layers_attention
            .get(layer as usize)
            .copied()
            .ok_or_else(|| EngError::Checkpoint(format!("layer {layer} is out of range")))?;
        let loader = Loader::new(source, spec, layer, plan);
        let load_mixer: fn(&Loader<'_, S>) -> Result<MixerWeights, EngError> = match kind {
            AttentionKind::Full => |l| Ok(MixerWeights::Attention(Box::new(l.attention()?))),
            AttentionKind::DeltaNet => |l| Ok(MixerWeights::DeltaNet(Box::new(l.delta()?))),
            AttentionKind::Qsa => {
                return Err(EngError::Checkpoint(format!(
                    "layer {layer} uses unsupported qsa attention"
                )));
            }
            AttentionKind::Sliding => {
                return Err(EngError::Checkpoint(format!(
                    "layer {layer} uses unsupported sliding attention"
                )));
            }
        };
        let feed_forward = if let Some(dense) = spec.feed_forward {
            FeedForwardWeights::Dense {
                gate: Box::new(loader.projection(
                    "mlp.gate_proj",
                    dense.intermediate,
                    spec.hidden,
                )?),
                up: Box::new(loader.projection("mlp.up_proj", dense.intermediate, spec.hidden)?),
                down: Box::new(loader.projection(
                    "mlp.down_proj",
                    spec.hidden,
                    dense.intermediate,
                )?),
            }
        } else {
            let (router, experts, shared) = loader.moe()?;
            FeedForwardWeights::Moe {
                router: Box::new(router),
                experts: Box::new(experts),
                shared: Box::new(shared),
            }
        };
        let mixer = load_mixer(&loader)?;
        Ok(Self {
            input_norm: loader.vector("input_layernorm.weight", spec.hidden)?,
            post_attention_norm: loader.vector("post_attention_layernorm.weight", spec.hidden)?,
            feed_forward,
            mixer,
        })
    }
}

struct Loader<'a, S: WeightSource + ?Sized> {
    source: &'a S,
    spec: &'a FamilySpec,
    plan: &'a WeightPlan,
    stem: String,
}

impl<'a, S: WeightSource + ?Sized> Loader<'a, S> {
    fn new(source: &'a S, spec: &'a FamilySpec, layer: u32, plan: &'a WeightPlan) -> Self {
        Self {
            source,
            spec,
            plan,
            stem: format!("language_model.model.layers.{layer}."),
        }
    }

    fn tensor(&self, name: &str, shape: &[u32]) -> Result<Tensor, EngError> {
        let key = format!("{}{name}", self.stem);
        let tensor = self
            .source
            .tensor(&key)
            .ok_or_else(|| EngError::Checkpoint(format!("missing tensor {key}")))?;
        if tensor.shape() != shape {
            return Err(EngError::Checkpoint(format!(
                "tensor {key} has shape {:?}, expected {shape:?}",
                tensor.shape()
            )));
        }
        Ok(tensor)
    }

    fn dense_tensor(&self, name: &str, shape: &[u32]) -> Result<Tensor, EngError> {
        let tensor = self.tensor(name, shape)?;
        check_floating(&format!("{}{name}", self.stem), &tensor)?;
        Ok(tensor)
    }

    fn vector(&self, name: &str, len: u32) -> Result<Tensor, EngError> {
        self.dense_tensor(name, &[len])
    }

    fn projection_quantization(&self, name: &str) -> Result<QuantizationSpec, EngError> {
        let key = format!("{}{name}.weight", self.stem);
        let ModuleQuantization::Quantized(quantization) = self
            .plan
            .quantization(&key)
            .ok_or_else(|| EngError::Checkpoint(format!("weight plan lacks {key}")))?
        else {
            return Err(EngError::Checkpoint(format!(
                "weight key {key} is dense; a packed projection requires quantization"
            )));
        };
        if quantization.mode != QuantizationMode::Affine {
            return Err(EngError::Checkpoint(format!(
                "weight key {key} uses unsupported {:?} quantization; affine weights are required",
                quantization.mode
            )));
        }
        Ok(quantization)
    }

    fn projection(
        &self,
        name: &str,
        rows: u32,
        in_dim: u32,
    ) -> Result<ProjectionWeights, EngError> {
        let quantization = self.projection_quantization(name)?;
        let weight_cols = packed_width(in_dim, quantization.bits)?;
        let scale_cols = scale_width(in_dim, quantization.group_size)?;
        let weight = self.tensor(&format!("{name}.weight"), &[rows, weight_cols])?;
        let scales = self.tensor(&format!("{name}.scales"), &[rows, scale_cols])?;
        let biases = self.tensor(&format!("{name}.biases"), &[rows, scale_cols])?;
        checked_packed(
            &format!("{}{name}.weight", self.stem),
            weight,
            scales,
            biases,
            vec![rows, in_dim],
            quantization,
        )
    }

    fn expert_stack(
        &self,
        name: &str,
        rows: u32,
        in_dim: u32,
    ) -> Result<ProjectionWeights, EngError> {
        let experts = self.spec.experts;
        let quantization = self.projection_quantization(name)?;
        let weight_cols = packed_width(in_dim, quantization.bits)?;
        let scale_cols = scale_width(in_dim, quantization.group_size)?;
        let weight = self.tensor(&format!("{name}.weight"), &[experts, rows, weight_cols])?;
        let scales = self.tensor(&format!("{name}.scales"), &[experts, rows, scale_cols])?;
        let biases = self.tensor(&format!("{name}.biases"), &[experts, rows, scale_cols])?;
        checked_packed(
            &format!("{}{name}.weight", self.stem),
            weight,
            scales,
            biases,
            vec![experts, rows, in_dim],
            quantization,
        )
    }

    fn moe(&self) -> Result<(ProjectionWeights, ExpertStack, SharedExpertWeights), EngError> {
        let spec = self.spec;
        let router = self.projection("mlp.gate", spec.experts, spec.hidden)?;
        let experts = ExpertStack {
            gate: self.expert_stack("mlp.switch_mlp.gate_proj", spec.moe_inter, spec.hidden)?,
            up: self.expert_stack("mlp.switch_mlp.up_proj", spec.moe_inter, spec.hidden)?,
            down: self.expert_stack("mlp.switch_mlp.down_proj", spec.hidden, spec.moe_inter)?,
        };
        let shared = SharedExpertWeights {
            shared_gate: self.projection("mlp.shared_expert_gate", 1, spec.hidden)?,
            gate: self.projection(
                "mlp.shared_expert.gate_proj",
                spec.shared_inter,
                spec.hidden,
            )?,
            up: self.projection("mlp.shared_expert.up_proj", spec.shared_inter, spec.hidden)?,
            down: self.projection(
                "mlp.shared_expert.down_proj",
                spec.hidden,
                spec.shared_inter,
            )?,
        };
        Ok((router, experts, shared))
    }

    fn attention(&self) -> Result<AttentionWeights, EngError> {
        let spec = self.spec;
        let kv_rows = mul_dims(spec.heads_kv, spec.head_dim)?;
        // The query projection also carries the output gate rows.
        let q_rows = mul_dims(mul_dims(spec.heads_q, spec.head_dim)?, 2)?;
        let o_in = mul_dims(spec.heads_q, spec.head_dim)?;
        Ok(AttentionWeights {
            q: self.projection("self_attn.q_proj", q_rows, spec.hidden)?,
            k: self.projection("self_attn.k_proj", kv_rows, spec.hidden)?,
            v: self.projection("self_attn.v_proj", kv_rows, spec.hidden)?,
            o: self.projection("self_attn.o_proj", spec.hidden, o_in)?,
            q_norm: self.vector("self_attn.q_norm.weight", spec.head_dim)?,
            k_norm: self.vector("self_attn.k_norm.weight", spec.head_dim)?,
        })
    }

    fn delta(&self) -> Result<DeltaWeights, EngError> {
        let spec = self.spec;
        let hidden = spec.hidden;
        let linear = spec.linear.ok_or_else(|| {
            EngError::Checkpoint(format!(
                "family {} declares DeltaNet layers without linear attention dimensions",
                spec.name
            ))
        })?;
        linear.validate()?;
        let heads = linear.value_heads;
        let value_dim = linear.value_dim()?;
        let conv_dim = linear.conv_dim()?;
        Ok(DeltaWeights {
            in_proj_qkv: self.projection("linear_attn.in_proj_qkv", conv_dim, hidden)?,
            in_proj_z: self.projection("linear_attn.in_proj_z", value_dim, hidden)?,
            in_proj_a: self.projection("linear_attn.in_proj_a", heads, hidden)?,
            in_proj_b: self.projection("linear_attn.in_proj_b", heads, hidden)?,
            out_proj: self.projection("linear_attn.out_proj", hidden, value_dim)?,
            conv1d: self.dense_tensor(
                "linear_attn.conv1d.weight",
                &[conv_dim, linear.conv_kernel, 1],
            )?,
            a_log: self.vector("linear_attn.A_log", heads)?,
            dt_bias: self.vector("linear_attn.dt_bias", heads)?,
            norm: self.vector("linear_attn.norm.weight", linear.value_head_dim)?,
        })
    }
}

fn checked_packed(
    key: &str,
    weight: Tensor,
    scales: Tensor,
    biases: Tensor,
    logical_shape: Vec<u32>,
    quantization: QuantizationSpec,
) -> Result<ProjectionWeights, EngError> {
    let packed = PackedWeight::try_new(weight, scales, Some(biases), logical_shape, quantization)
        .map_err(|err| match err {
        EngError::Checkpoint(message) => EngError::Checkpoint(format!("{key}: {message}")),
        err => err,
    })?;
    Ok(ProjectionWeights { packed })
}

fn check_floating(key: &str, tensor: &Tensor) -> Result<(), EngError> {
    if !matches!(tensor.dtype(), Dtype::F16 | Dtype::Bf16 | Dtype::F32) {
        return Err(EngError::Checkpoint(format!(
            "tensor {key} has dtype {:?}, expected a floating dtype",
            tensor.dtype()
        )));
    }
    Ok(())
}

fn mul_dims(a: u32, b: u32) -> Result<u32, EngError> {
    a.checked_mul(b)
        .ok_or_else(|| EngError::Checkpoint("tensor dimensions overflow".to_string()))
}

fn packed_width(in_dim: u32, bits: u32) -> Result<u32, EngError> {
    let total = mul_dims(in_dim, bits)?;
    if !total.is_multiple_of(32) {
        return Err(EngError::Checkpoint(format!(
            "{in_dim} inputs at {bits} bits do not pack into u32 words"
        )));
    }
    Ok(total / 32)
}

fn scale_width(in_dim: u32, group: u32) -> Result<u32, EngError> {
    if group == 0 || !in_dim.is_multiple_of(group) {
        return Err(EngError::Checkpoint(format!(
            "{in_dim} inputs do not divide into groups of {group}"
        )));
    }
    Ok(in_dim / group)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::{DenseMlp, QWEN3_8_27B_DENSE, quantization::QuantizationMap};
    use crate::weights::{ResidentWeights, ShardHeader};
    use serde_json::{Map, Value, json};
    use std::{io::Cursor, sync::Arc};

    // Independent small geometry, deliberately not any family's dimensions.
    fn dense_fixture() -> Vec<u8> {
        let mut header = Map::new();
        let mut body = Vec::new();
        let mut add = |name: &str, dtype: &str, shape: &[u32]| {
            let start = body.len();
            body.resize(start + shape.iter().product::<u32>() as usize * 4, 0);
            header.insert(
                format!("language_model.model.layers.0.{name}"),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, body.len()]}),
            );
        };
        for (module, rows, words, groups) in [
            ("mlp.gate_proj", 128, 12, 1),
            ("mlp.up_proj", 128, 12, 1),
            ("mlp.down_proj", 64, 24, 2),
            ("self_attn.q_proj", 128, 12, 1),
            ("self_attn.k_proj", 32, 12, 1),
            ("self_attn.v_proj", 32, 12, 1),
            ("self_attn.o_proj", 64, 12, 1),
        ] {
            add(&format!("{module}.weight"), "U32", &[rows, words]);
            add(&format!("{module}.scales"), "F32", &[rows, groups]);
            add(&format!("{module}.biases"), "F32", &[rows, groups]);
        }
        for (name, len) in [
            ("input_layernorm.weight", 64),
            ("post_attention_layernorm.weight", 64),
            ("self_attn.q_norm.weight", 16),
            ("self_attn.k_norm.weight", 16),
        ] {
            add(name, "F32", &[len]);
        }
        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(body);
        bytes
    }

    #[test]
    fn dense_layer_resolves_three_six_bit_projections_without_experts() {
        let spec = FamilySpec {
            layers: 1,
            hidden: 64,
            heads_q: 4,
            heads_kv: 2,
            head_dim: 16,
            global_head_dim: 0,
            global_heads_kv: 0,
            layers_attention: &[AttentionKind::Full],
            sliding_window: 0,
            kv_shared_layers: 0,
            kv_donor: None,
            linear: None,
            feed_forward: Some(DenseMlp {
                intermediate: 128,
                context_limit: 262_144,
            }),
            ..QWEN3_8_27B_DENSE
        };
        let bytes = dense_fixture();
        let header =
            ShardHeader::read(&mut Cursor::new(&bytes), bytes.len() as u64, 1 << 20).unwrap();
        let source = ResidentWeights::from_bytes(Arc::from(bytes)).unwrap();
        let quant = QuantizationMap::from_json(
            br#"{"quantization":{"mode":"affine","bits":6,"group_size":64}}"#,
        )
        .unwrap();
        let plan = WeightPlan::build(&spec, &quant, &[header]).unwrap();
        let layer = LayerWeights::resolve(&source, &spec, 0, &plan).unwrap();
        let FeedForwardWeights::Dense { gate, up, down } = layer.feed_forward else {
            panic!("dense layer must not resolve MoE roles");
        };
        for (projection, logical, payload, sidecar) in [
            (gate, [128, 64], [128, 12], [128, 1]),
            (up, [128, 64], [128, 12], [128, 1]),
            (down, [64, 128], [64, 24], [64, 2]),
        ] {
            let packed = projection.packed();
            assert_eq!(packed.logical_shape(), logical);
            assert_eq!(packed.payload().shape(), payload);
            assert_eq!(packed.scales().shape(), sidecar);
            assert_eq!(packed.biases().unwrap().shape(), sidecar);
            assert_eq!(
                (packed.quantization().bits, packed.quantization().group_size),
                (6, 64)
            );
        }
        assert!(matches!(layer.mixer, MixerWeights::Attention(_)));
        assert_eq!(layer.input_norm.shape(), [64]);
        assert_eq!(layer.post_attention_norm.shape(), [64]);
    }
}
