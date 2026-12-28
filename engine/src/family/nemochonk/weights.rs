//! Typed GGUF weights for the NemoChonk preview.
//!
//! This module checks every tensor role against the parsed hybrid geometry before a byte reaches
//! the forward pass. Dense matrices stay packed as [`TensorRef`] handles projected on demand
//! through the shared [`GgufProjector`]. The shared [`GgufExpertIndex`] indexes the routed experts.
//! The small norm, residual-stream and convolution vectors load into host F32.

use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex},
};

use crate::{
    EngError,
    weights::{
        ExpertTensorNames, GgufExpertIndex, GgufHeader, GgufLimits, GgufWeights, LocatorError,
        MetaValue, dequantize_into,
    },
};

use super::{
    ARCHITECTURE, FfnKind, MixerKind,
    checkpoint::CheckpointManifest,
    preview_blocks,
    project::{NemoExpertIndex, NemoMatrix as TensorRef, NemoProjector},
};

/// Maximum accepted GGUF header and single-tensor payload bounds.
pub(crate) const LIMITS: GgufLimits = GgufLimits {
    max_header_bytes: 64 << 20,
    max_tensor_bytes: 8 << 30,
};

/// Householder updates per GDP token (the preview fixes three).
pub(crate) const HOUSEHOLDERS: usize = 3;
/// Causal convolution width of the GDP mixer.
pub(crate) const CONV_KERNEL: usize = 4;
/// `squared_relu_tanh_clamp_scale` fixed by the architecture.
pub(crate) const ACTIVATION_CLAMP: f32 = 16.0;

/// One block's mixer and feed-forward kind in GGUF block order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockPlan {
    pub(crate) mixer: MixerKind,
    pub(crate) ffn: FfnKind,
}

/// Complete model geometry parsed from the GGUF metadata keys.
#[derive(Debug, Clone)]
pub(crate) struct Geometry {
    pub(crate) dim: usize,
    pub(crate) dense_ff: usize,
    pub(crate) expert_ff: usize,
    pub(crate) latent: usize,
    pub(crate) vocab: usize,
    pub(crate) context: usize,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) kv_heads: usize,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    pub(crate) routed_scale: f32,
    pub(crate) eps: f32,
    pub(crate) dsa_eps: f32,
    pub(crate) dsa_heads: usize,
    pub(crate) dsa_head_dim: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) qk_heads: usize,
    pub(crate) qk_head_dim: usize,
    pub(crate) v_heads: usize,
    pub(crate) v_head_dim: usize,
    pub(crate) hyper: usize,
    pub(crate) router_bias_on_logits: bool,
    pub(crate) decay_min: Option<f32>,
    pub(crate) blocks: Vec<BlockPlan>,
}

impl Geometry {
    pub(crate) fn q_dim(&self) -> usize {
        self.qk_heads * self.qk_head_dim
    }

    pub(crate) fn k_dim(&self) -> usize {
        self.q_dim() * HOUSEHOLDERS
    }

    pub(crate) fn v_dim(&self) -> usize {
        self.v_heads * self.v_head_dim * HOUSEHOLDERS
    }

    pub(crate) fn inner(&self) -> usize {
        self.v_heads * self.v_head_dim
    }

    pub(crate) fn conv_dim(&self) -> usize {
        self.q_dim() + self.k_dim() + self.v_dim()
    }

    pub(crate) fn preview_like(&self) -> bool {
        self.dim == 3072
            && self.context == 1_048_576
            && self.vocab == 262_144
            && self.experts == 512
            && self.dense_ff == 12_288
            && self.expert_ff == 4_096
            && self.latent == 768
            && self.hyper == 3
            && self.blocks.len() == 40
    }

    pub(super) fn validate_block_kinds(blocks: &[BlockPlan]) -> Result<(), EngError> {
        if !blocks.iter().any(|b| b.mixer == MixerKind::SparseAttention) {
            return Err(reject(
                "the architecture requires at least one sparse-attention block",
            ));
        }
        if !blocks.iter().any(|b| b.ffn == FfnKind::Dense) {
            return Err(reject(
                "the architecture requires at least one dense FFN block",
            ));
        }
        if !blocks.iter().any(|b| b.ffn == FfnKind::Moe) {
            return Err(reject("the architecture requires at least one MoE block"));
        }
        Ok(())
    }

    pub(super) fn core_bounds_exceeded(&self) -> bool {
        [
            (self.dim, 65_536),
            (self.vocab, 4_194_304),
            (self.experts, 65_536),
            (self.latent, 65_536),
            (self.heads, 1_024),
            (self.head_dim, 8_192),
            (self.dsa_heads, 1_024),
            (self.dsa_head_dim, 8_192),
            (self.qk_heads, 1_024),
            (self.qk_head_dim, 8_192),
            (self.v_heads, 1_024),
            (self.hyper, 128),
        ]
        .into_iter()
        .any(|(value, max)| value > max)
    }
}

/// One wide-residual connection's pre-activated stream vectors and mixing matrix.
#[derive(Debug, Clone)]
pub(crate) struct WideConnection {
    /// Row-major `hyper x hyper` matrix as GGUF stores it (`ne0` columns).
    pub(crate) mix: Vec<f32>,
    /// Already-sigmoid read weights.
    pub(crate) read: Vec<f32>,
    /// Already `2 * sigmoid` write weights.
    pub(crate) write: Vec<f32>,
}

/// Gated DeltaProduct mixer weights.
#[derive(Debug)]
pub(crate) struct GdpWeights {
    pub(crate) q: TensorRef,
    pub(crate) k: TensorRef,
    pub(crate) v: TensorRef,
    pub(crate) output: TensorRef,
    pub(crate) gate: TensorRef,
    pub(crate) alpha: TensorRef,
    pub(crate) beta: TensorRef,
    pub(crate) a: Vec<f32>,
    pub(crate) dt_bias: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    /// `[channel * CONV_KERNEL + tap]`, oldest tap first.
    pub(crate) conv: Vec<f32>,
}

/// DSA indexer weights of a sparse-attention block.
#[derive(Debug)]
pub(crate) struct IndexerWeights {
    pub(crate) attn_k: TensorRef,
    pub(crate) attn_q_b: TensorRef,
    pub(crate) proj: TensorRef,
    pub(crate) q_norm_weight: Vec<f32>,
    pub(crate) q_norm_bias: Vec<f32>,
    pub(crate) k_norm_weight: Vec<f32>,
    pub(crate) k_norm_bias: Vec<f32>,
}

/// Sparse multi-query attention with its own indexer.
#[derive(Debug)]
pub(crate) struct SparseWeights {
    pub(crate) q: TensorRef,
    pub(crate) k: TensorRef,
    pub(crate) v: TensorRef,
    pub(crate) output: TensorRef,
    pub(crate) indexer: IndexerWeights,
}

#[derive(Debug)]
pub(crate) enum MixerWeights {
    Gdp(GdpWeights),
    Sparse(SparseWeights),
}

#[derive(Debug)]
pub(crate) struct DenseFfn {
    pub(crate) up: TensorRef,
    pub(crate) down: TensorRef,
}

#[derive(Debug)]
pub(crate) struct MoeFfn {
    pub(crate) gate: TensorRef,
    pub(crate) exp_bias: Vec<f32>,
    pub(crate) latent_down: TensorRef,
    pub(crate) latent_up: TensorRef,
    pub(crate) routed_norm: Vec<f32>,
    pub(crate) shared_up: TensorRef,
    pub(crate) shared_down: TensorRef,
    /// Dense index into `GgufExpertIndex` (0..number of MoE blocks).
    pub(crate) expert_slot: usize,
}

#[derive(Debug)]
pub(crate) enum FfnWeights {
    None,
    Dense(Box<DenseFfn>),
    Moe(Box<MoeFfn>),
}

/// One decoder block's typed weights.
#[derive(Debug)]
pub(crate) struct Layer {
    pub(crate) attn_connection: WideConnection,
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) mixer: MixerWeights,
    pub(crate) ffn_norm: Option<Vec<f32>>,
    /// `shortcut_moe_reader` stream weights and `shortcut_norm` weights.
    pub(crate) shortcut: Option<(Vec<f32>, Vec<f32>)>,
    pub(crate) ffn_connection: Option<WideConnection>,
    pub(crate) ffn: FfnWeights,
}

/// All typed weights of one NemoChonk GGUF checkpoint.
pub(crate) struct Weights {
    gguf: Option<Arc<GgufWeights>>,
    checkpoint: Option<Arc<Mutex<CheckpointManifest>>>,
    geometry: Geometry,
    layers: Vec<Layer>,
    token_embd: TensorRef,
    output_norm: Vec<f32>,
    head_read: Vec<f32>,
    output: TensorRef,
    /// Dense-indexed routed expert stacks: slot -> `layers[block].ffn` slot.
    expert_index: NemoExpertIndex,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "MoE block inventory is asserted by loader tests")
    )]
    moe_blocks: Vec<usize>,
}

impl Weights {
    /// Checks the header metadata and every tensor role, retaining only typed handles, packed
    /// expert placement and small host F32 vectors.
    pub(crate) fn open(gguf: Arc<GgufWeights>) -> Result<Self, EngError> {
        let geometry = validate_metadata(&gguf)?;
        let header = gguf.header();
        let mut expected = BTreeSet::new();
        let mut take = |name: String| -> Result<(), EngError> {
            if !expected.insert(name.clone()) {
                return Err(reject(format!("duplicate tensor role {name}")));
            }
            Ok(())
        };

        let token_embd = matrix(header, "token_embd.weight", geometry.vocab, geometry.dim)?;
        take("token_embd.weight".into())?;
        let output = matrix(header, "output.weight", geometry.vocab, geometry.dim)?;
        take("output.weight".into())?;
        let output_norm = vector(&gguf, header, "output_norm.weight", geometry.dim)?;
        take("output_norm.weight".into())?;
        let head_read = vector(&gguf, header, "hc_head_read.weight", geometry.hyper)?;
        take("hc_head_read.weight".into())?;

        let mut layers = Vec::with_capacity(geometry.blocks.len());
        let mut moe_blocks = Vec::new();
        for (block, plan) in geometry.blocks.iter().enumerate() {
            let p = format!("blk.{block}");
            let mut name = |suffix: &str| -> String {
                take(format!("{p}.{suffix}")).expect("fresh expected name");
                format!("{p}.{suffix}")
            };
            let attn_norm_name = name("attn_norm.weight");
            let attn_norm = vector(&gguf, header, &attn_norm_name, geometry.dim)?;
            let mix_name = name("hc_attn_mix.weight");
            let read_name = name("hc_attn_read.weight");
            let write_name = name("hc_attn_write.weight");
            let attn_connection = WideConnection {
                mix: f32_matrix(&gguf, header, &mix_name, geometry.hyper, geometry.hyper)?,
                read: vector(&gguf, header, &read_name, geometry.hyper)?,
                write: vector(&gguf, header, &write_name, geometry.hyper)?,
            };
            let mixer = match plan.mixer {
                MixerKind::Gdp => {
                    let q_name = name("attn_q.weight");
                    let k_name = name("attn_k.weight");
                    let v_name = name("attn_v.weight");
                    let o_name = name("attn_output.weight");
                    let gate_name = name("attn_gate.weight");
                    let alpha_name = name("ssm_alpha.weight");
                    let beta_name = name("ssm_beta.weight");
                    let a_name = name("ssm_a.weight");
                    let dt_name = name("ssm_dt.bias");
                    let norm_name = name("ssm_norm.weight");
                    let conv_name = name("ssm_conv1d.weight");
                    MixerWeights::Gdp(GdpWeights {
                        q: matrix(header, &q_name, geometry.q_dim(), geometry.dim)?,
                        k: matrix(header, &k_name, geometry.k_dim(), geometry.dim)?,
                        v: matrix(header, &v_name, geometry.v_dim(), geometry.dim)?,
                        output: matrix(header, &o_name, geometry.dim, geometry.inner())?,
                        gate: matrix(header, &gate_name, geometry.inner(), geometry.dim)?,
                        alpha: matrix(header, &alpha_name, geometry.qk_heads, geometry.dim)?,
                        beta: matrix(
                            header,
                            &beta_name,
                            geometry.v_heads * HOUSEHOLDERS,
                            geometry.dim,
                        )?,
                        a: vector(&gguf, header, &a_name, geometry.qk_heads)?,
                        dt_bias: vector(&gguf, header, &dt_name, geometry.v_heads)?,
                        norm: vector(&gguf, header, &norm_name, geometry.inner())?,
                        conv: f32_tensor(
                            &gguf,
                            header,
                            &conv_name,
                            &[CONV_KERNEL as u64, geometry.conv_dim() as u64],
                        )?,
                    })
                }
                MixerKind::SparseAttention => {
                    let q_name = name("attn_q.weight");
                    let k_name = name("attn_k.weight");
                    let v_name = name("attn_v.weight");
                    let o_name = name("attn_output.weight");
                    let iq_name = name("indexer.attn_q_b.weight");
                    let ik_name = name("indexer.attn_k.weight");
                    let ip_name = name("indexer.proj.weight");
                    let qn_name = name("indexer.q_norm.weight");
                    let qb_name = name("indexer.q_norm.bias");
                    let kn_name = name("indexer.k_norm.weight");
                    let kb_name = name("indexer.k_norm.bias");
                    let q = geometry.heads * geometry.head_dim;
                    let kv = geometry.kv_heads * geometry.head_dim;
                    MixerWeights::Sparse(SparseWeights {
                        q: matrix(header, &q_name, q, geometry.dim)?,
                        k: matrix(header, &k_name, kv, geometry.dim)?,
                        v: matrix(header, &v_name, kv, geometry.dim)?,
                        output: matrix(header, &o_name, geometry.dim, q)?,
                        indexer: IndexerWeights {
                            attn_k: matrix(header, &ik_name, geometry.dsa_head_dim, geometry.dim)?,
                            attn_q_b: matrix(
                                header,
                                &iq_name,
                                geometry.dsa_heads * geometry.dsa_head_dim,
                                geometry.dim,
                            )?,
                            proj: matrix(header, &ip_name, geometry.dsa_heads, geometry.dim)?,
                            q_norm_weight: vector(&gguf, header, &qn_name, geometry.dim)?,
                            q_norm_bias: vector(&gguf, header, &qb_name, geometry.dim)?,
                            k_norm_weight: vector(&gguf, header, &kn_name, geometry.dsa_head_dim)?,
                            k_norm_bias: vector(&gguf, header, &kb_name, geometry.dsa_head_dim)?,
                        },
                    })
                }
            };

            let (ffn_norm, shortcut, ffn_connection, ffn) = match plan.ffn {
                FfnKind::None => (None, None, None, FfnWeights::None),
                FfnKind::Dense => {
                    let norm_name = name("ffn_norm.weight");
                    let up_name = name("ffn_up.weight");
                    let down_name = name("ffn_down.weight");
                    let mix_name = name("hc_ffn_mix.weight");
                    let read_name = name("hc_ffn_read.weight");
                    let write_name = name("hc_ffn_write.weight");
                    let ffn_norm = vector(&gguf, header, &norm_name, geometry.dim)?;
                    let connection = WideConnection {
                        mix: f32_matrix(&gguf, header, &mix_name, geometry.hyper, geometry.hyper)?,
                        read: vector(&gguf, header, &read_name, geometry.hyper)?,
                        write: vector(&gguf, header, &write_name, geometry.hyper)?,
                    };
                    (
                        Some(ffn_norm),
                        None,
                        Some(connection),
                        FfnWeights::Dense(Box::new(DenseFfn {
                            up: matrix(header, &up_name, geometry.dense_ff, geometry.dim)?,
                            down: matrix(header, &down_name, geometry.dim, geometry.dense_ff)?,
                        })),
                    )
                }
                FfnKind::Moe => {
                    let slot = moe_blocks.len();
                    moe_blocks.push(block);
                    let norm_name = name("ffn_norm.weight");
                    let pre_name = name("ffn_pre_exp_norm.weight");
                    let src_name = name("hc_moe_read.weight");
                    let bias_name = name("exp_probs_b.bias");
                    let latent_down_name = name("ffn_latent_down.weight");
                    let latent_up_name = name("ffn_latent_up.weight");
                    let routed_norm_name = name("ffn_routed_norm.weight");
                    let sup_name = name("ffn_up_shexp.weight");
                    let sdown_name = name("ffn_down_shexp.weight");
                    let gate_name = name("ffn_gate_inp.weight");
                    let mix_name = name("hc_ffn_mix.weight");
                    let read_name = name("hc_ffn_read.weight");
                    let write_name = name("hc_ffn_write.weight");
                    let ffn_norm = vector(&gguf, header, &norm_name, geometry.dim)?;
                    let shortcut = (
                        vector(&gguf, header, &src_name, geometry.hyper)?,
                        vector(&gguf, header, &pre_name, geometry.dim)?,
                    );
                    let connection = WideConnection {
                        mix: f32_matrix(&gguf, header, &mix_name, geometry.hyper, geometry.hyper)?,
                        read: vector(&gguf, header, &read_name, geometry.hyper)?,
                        write: vector(&gguf, header, &write_name, geometry.hyper)?,
                    };
                    (
                        Some(ffn_norm),
                        Some(shortcut),
                        Some(connection),
                        FfnWeights::Moe(Box::new(MoeFfn {
                            gate: matrix(header, &gate_name, geometry.experts, geometry.dim)?,
                            exp_bias: vector(&gguf, header, &bias_name, geometry.experts)?,
                            latent_down: matrix(
                                header,
                                &latent_down_name,
                                geometry.latent,
                                geometry.dim,
                            )?,
                            latent_up: matrix(
                                header,
                                &latent_up_name,
                                geometry.dim,
                                geometry.latent,
                            )?,
                            routed_norm: vector(&gguf, header, &routed_norm_name, geometry.latent)?,
                            shared_up: matrix(header, &sup_name, geometry.expert_ff, geometry.dim)?,
                            shared_down: matrix(
                                header,
                                &sdown_name,
                                geometry.dim,
                                geometry.expert_ff,
                            )?,
                            expert_slot: slot,
                        })),
                    )
                }
            };
            layers.push(Layer {
                attn_connection,
                attn_norm,
                mixer,
                ffn_norm,
                shortcut,
                ffn_connection,
                ffn,
            });
        }

        if moe_blocks.is_empty() {
            return Err(reject("the architecture requires at least one MoE block"));
        }
        let names = ExpertTensorNames {
            gate: None,
            up: "blk.{layer}.ffn_up_exps.weight".to_owned(),
            down: "blk.{layer}.ffn_down_exps.weight".to_owned(),
        };
        for block in &moe_blocks {
            take(format!("blk.{block}.ffn_up_exps.weight"))?;
            take(format!("blk.{block}.ffn_down_exps.weight"))?;
        }
        let expert_index = GgufExpertIndex::new_for_layers(
            header,
            gguf.shard_lens(),
            &names,
            &moe_blocks,
            geometry.experts,
            (geometry.latent, geometry.expert_ff),
            None,
        )?;
        for layer in 0..moe_blocks.len() {
            let slices = expert_index.slices(layer, 0)?;
            for s in [&slices.up, &slices.down] {
                if !s.ty.has_native_kernel() {
                    return Err(LocatorError::BadTensor {
                        name: s.name.to_owned(),
                        why: format!("type {} has no native kernel", s.ty.name()),
                    }
                    .into());
                }
            }
        }
        for tensor in header.tensors() {
            if !expected.contains(tensor.name()) {
                return Err(reject(format!(
                    "tensor {} is not in the NemoChonk inventory",
                    tensor.name()
                )));
            }
        }
        if header.tensors().len() != expected.len() {
            return Err(reject(format!(
                "tensor inventory has {} entries, expected {}",
                header.tensors().len(),
                expected.len()
            )));
        }
        Ok(Self {
            gguf: Some(gguf),
            checkpoint: None,
            geometry,
            layers,
            token_embd,
            output_norm,
            head_read,
            output,
            expert_index: NemoExpertIndex::Gguf(expert_index),
            moe_blocks,
        })
    }

    /// Checks the consolidated checkpoint manifest and builds the typed host weights without
    /// reading matrix payloads.
    pub(crate) fn open_checkpoint(manifest: CheckpointManifest) -> Result<Self, EngError> {
        super::checkpoint_weights::open(manifest)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_checkpoint(
        checkpoint: Arc<Mutex<CheckpointManifest>>,
        geometry: Geometry,
        layers: Vec<Layer>,
        token_embd: TensorRef,
        output_norm: Vec<f32>,
        head_read: Vec<f32>,
        output: TensorRef,
        expert_index: NemoExpertIndex,
        moe_blocks: Vec<usize>,
    ) -> Self {
        Self {
            gguf: None,
            checkpoint: Some(checkpoint),
            geometry,
            layers,
            token_embd,
            output_norm,
            head_read,
            output,
            expert_index,
            moe_blocks,
        }
    }

    pub(crate) fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn gguf(&self) -> Option<&Arc<GgufWeights>> {
        self.gguf.as_ref()
    }

    pub(crate) fn layers(&self) -> &[Layer] {
        &self.layers
    }

    pub(crate) fn token_embd(&self) -> &TensorRef {
        &self.token_embd
    }

    pub(crate) fn output_norm(&self) -> &[f32] {
        &self.output_norm
    }

    pub(crate) fn head_read(&self) -> &[f32] {
        &self.head_read
    }

    pub(crate) fn output(&self) -> &TensorRef {
        &self.output
    }

    pub(crate) fn expert_index(&self) -> &NemoExpertIndex {
        &self.expert_index
    }

    #[cfg(test)]
    pub(crate) fn moe_blocks(&self) -> &[usize] {
        &self.moe_blocks
    }

    /// A projector whose scratch buffers outlive one token.
    pub(crate) fn projector(&self) -> NemoProjector {
        NemoProjector::new(self.gguf.clone(), self.checkpoint.clone())
    }
}

/// Checks everything admission needs without reading tensor payloads or building typed weights. The
/// preview inventory is checked header-only by the strict manifest validator. Full role validation
/// happens once in [`Weights::open`].
pub(crate) fn validate_metadata(gguf: &GgufWeights) -> Result<Geometry, EngError> {
    let header = gguf.header();
    crate::family::gguf_model::expect_architecture(header, ARCHITECTURE, reject)?;
    let geometry = geometry_from_header(gguf)?;
    if geometry.preview_like() {
        // The released conversion has one exact metadata and tensor inventory;
        // re-run its strict validator and the preview block plan before any
        // typed view is built.
        let path = gguf
            .paths()
            .first()
            .ok_or_else(|| reject("GGUF has no file path"))?;
        let _ = super::GgufManifest::open(path, None)?;
        let preview = preview_blocks()?;
        if preview.len() != geometry.blocks.len()
            || preview
                .iter()
                .zip(&geometry.blocks)
                .any(|(spec, plan)| spec.mixer != plan.mixer || spec.ffn != plan.ffn)
        {
            return Err(reject(
                "block plan differs from the preview architecture descriptor",
            ));
        }
    }
    // Validate the fixed architecture relations before using them in any
    // dimension product.
    if geometry.kv_heads == 0
        || geometry.heads == 0
        || geometry.head_dim == 0
        || geometry.hyper == 0
        || geometry.inner() == 0
        || geometry.conv_dim() == 0
    {
        return Err(reject("model geometry has a zero dimension"));
    }
    if geometry.dim == 0
        || geometry.vocab == 0
        || geometry.experts == 0
        || geometry.top_k == 0
        || geometry.top_k > geometry.experts
        || geometry.latent == 0
    {
        return Err(reject("invalid hidden, vocabulary or expert geometry"));
    }
    Ok(geometry)
}

pub(super) fn geometry_from_header(weights: &GgufWeights) -> Result<Geometry, EngError> {
    let header = weights.header();
    let block_count = u32_of(header, "nemochonk.block_count")?;
    if block_count == 0 || block_count > 512 {
        return Err(reject(format!("invalid block_count {block_count}")));
    }
    let dim = nonzero(
        u32_of(header, "nemochonk.embedding_length")?,
        "embedding_length",
    )?;
    let context = nonzero(
        u32_of(header, "nemochonk.context_length")?,
        "context_length",
    )?;
    let vocab = nonzero(u32_of(header, "nemochonk.vocab_size")?, "vocab_size")?;
    let heads = nonzero(
        u32_of(header, "nemochonk.attention.head_count")?,
        "head_count",
    )?;
    let head_dim = nonzero(
        u32_of(header, "nemochonk.attention.key_length")?,
        "key_length",
    )?;
    let value_length = nonzero(
        u32_of(header, "nemochonk.attention.value_length")?,
        "value_length",
    )?;
    if head_dim != value_length {
        return Err(reject("key_length and value_length differ"));
    }
    let experts = nonzero(u32_of(header, "nemochonk.expert_count")?, "expert_count")?;
    let top_k = nonzero(
        u32_of(header, "nemochonk.expert_used_count")?,
        "expert_used_count",
    )?;
    let shared = u32_of(header, "nemochonk.expert_shared_count")?;
    if shared != 1 {
        return Err(reject(format!(
            "expert_shared_count {shared} is unsupported (expected 1)"
        )));
    }
    let latent = nonzero(
        u32_of(header, "nemochonk.moe_latent_size")?,
        "moe_latent_size",
    )?;
    let routed_scale = f32_of(header, "nemochonk.expert_weights_scale")?;
    if !routed_scale.is_finite() || routed_scale <= 0.0 {
        return Err(reject("invalid expert_weights_scale"));
    }
    if header.meta_bool("nemochonk.expert_weights_norm") != Some(true) {
        return Err(reject("expert_weights_norm must be true"));
    }
    if u32_of(header, "nemochonk.expert_gating_func")? != 2 {
        return Err(reject("expert_gating_func must be sigmoid (2)"));
    }
    let router_bias_on_logits = match str_of(header, "nemochonk.router_bias_space")? {
        "score" => false,
        "logit" => true,
        other => {
            return Err(reject(format!(
                "nemochonk.router_bias_space {other:?} is not score or logit"
            )));
        }
    };
    let eps = finite_positive(
        f32_of(header, "nemochonk.attention.layer_norm_rms_epsilon")?,
        "rms epsilon",
    )?;
    let dsa_eps = finite_positive(
        f32_of(header, "nemochonk.attention.layer_norm_epsilon")?,
        "layer norm epsilon",
    )?;
    let dsa_heads = nonzero(
        u32_of(header, "nemochonk.attention.indexer.head_count")?,
        "indexer.head_count",
    )?;
    let dsa_head_dim = nonzero(
        u32_of(header, "nemochonk.attention.indexer.key_length")?,
        "indexer.key_length",
    )?;
    let dsa_topk = nonzero(
        u32_of(header, "nemochonk.attention.indexer.top_k")?,
        "indexer.top_k",
    )?;
    let qk_heads = nonzero(
        u32_of(header, "nemochonk.ssm.group_count")?,
        "ssm.group_count",
    )?;
    let qk_head_dim = nonzero(
        u32_of(header, "nemochonk.ssm.state_size")?,
        "ssm.state_size",
    )?;
    let v_heads = nonzero(
        u32_of(header, "nemochonk.ssm.time_step_rank")?,
        "ssm.time_step_rank",
    )?;
    let inner = nonzero(
        u32_of(header, "nemochonk.ssm.inner_size")?,
        "ssm.inner_size",
    )?;
    let conv_kernel = nonzero(
        u32_of(header, "nemochonk.ssm.conv_kernel")?,
        "ssm.conv_kernel",
    )?;
    if conv_kernel != CONV_KERNEL {
        return Err(reject(format!(
            "ssm.conv_kernel {conv_kernel} is unsupported (expected {CONV_KERNEL})"
        )));
    }
    if qk_heads != v_heads {
        return Err(reject("ssm.group_count and ssm.time_step_rank differ"));
    }
    if inner % v_heads != 0 {
        return Err(reject(
            "ssm.inner_size is not divisible by ssm.time_step_rank",
        ));
    }
    let hyper = nonzero(
        u32_of(header, "nemochonk.hyper_connection.count")?,
        "hyper_connection.count",
    )?;
    let _rope_theta = finite_positive(
        f32_of(header, "nemochonk.rope.freq_base")?,
        "rope.freq_base",
    )?;
    let decay_min = match header.meta("nemochonk.ssm.decay_min") {
        Some(MetaValue::F32(value)) if value.is_finite() => Some(*value),
        Some(_) => return Err(reject("ssm.decay_min is not a finite f32")),
        None => None,
    };

    let (blocks, kv_heads, dense_ff, expert_ff) = parse_block_plans(weights, header, block_count)?;
    let geometry = Geometry {
        dim,
        dense_ff,
        expert_ff,
        latent,
        vocab,
        context,
        heads,
        head_dim,
        kv_heads,
        experts,
        top_k,
        routed_scale,
        eps,
        dsa_eps,
        dsa_heads,
        dsa_head_dim,
        dsa_topk,
        qk_heads,
        qk_head_dim,
        v_heads,
        v_head_dim: inner / v_heads,
        hyper,
        router_bias_on_logits,
        decay_min,
        blocks,
    };
    if geometry.core_bounds_exceeded() {
        return Err(reject("model geometry exceeds the supported host bounds"));
    }
    if dense_ff > 262_144 || expert_ff > 262_144 {
        return Err(reject(
            "feed-forward width exceeds the supported host bounds",
        ));
    }
    if heads % kv_heads != 0 {
        return Err(reject(
            "attention.head_count is not divisible by the sparse KV head count",
        ));
    }
    Ok(geometry)
}

fn parse_block_plans(
    weights: &GgufWeights,
    header: &GgufHeader,
    block_count: usize,
) -> Result<(Vec<BlockPlan>, usize, usize, usize), EngError> {
    let ffn_arr = i32_array(
        weights,
        header,
        "nemochonk.feed_forward_length",
        block_count,
    )?;
    let exp_arr = i32_array(
        weights,
        header,
        "nemochonk.expert_feed_forward_length",
        block_count,
    )?;
    let kv_arr = i32_array(
        weights,
        header,
        "nemochonk.attention.head_count_kv",
        block_count,
    )?;
    let (mut kv_heads, mut dense_ff, mut expert_ff) = (None, None, None);
    let mut blocks = Vec::with_capacity(block_count);
    for index in 0..block_count {
        let kv = kv_arr[index];
        let mixer = if kv == 0 {
            MixerKind::Gdp
        } else {
            if kv > 1024 {
                return Err(reject(format!("block {index} has invalid kv heads {kv}")));
            }
            record_uniform(&mut kv_heads, kv, index, "kv heads")?;
            MixerKind::SparseAttention
        };
        let (dense, routed) = (ffn_arr[index], exp_arr[index]);
        let ffn = if dense > 0 && routed > 0 {
            return Err(reject(format!(
                "block {index} carries both dense and routed FFN widths"
            )));
        } else if dense > 0 {
            record_uniform(&mut dense_ff, dense, index, "dense width")?;
            FfnKind::Dense
        } else if routed > 0 {
            record_uniform(&mut expert_ff, routed, index, "expert width")?;
            FfnKind::Moe
        } else {
            FfnKind::None
        };
        blocks.push(BlockPlan { mixer, ffn });
    }
    Geometry::validate_block_kinds(&blocks)?;
    Ok((
        blocks,
        kv_heads.expect("sparse block checked"),
        dense_ff.expect("dense block checked"),
        expert_ff.expect("MoE block checked"),
    ))
}

fn record_uniform(
    slot: &mut Option<usize>,
    value: usize,
    index: usize,
    what: &str,
) -> Result<(), EngError> {
    match *slot {
        Some(want) if want != value => {
            let msg = if what == "kv heads" {
                format!("block {index} has {value} kv heads, expected {want}")
            } else {
                format!("block {index} {what} {value} differs from {want}")
            };
            Err(reject(msg))
        }
        None => {
            *slot = Some(value);
            Ok(())
        }
        _ => Ok(()),
    }
}

fn u32_of(header: &GgufHeader, key: &str) -> Result<usize, EngError> {
    match header.meta(key) {
        Some(MetaValue::U32(value)) => {
            usize::try_from(*value).map_err(|_| reject(format!("metadata key {key} exceeds usize")))
        }
        Some(_) => Err(reject(format!("metadata key {key} is not a u32"))),
        None => Err(reject(format!("metadata key {key} is missing"))),
    }
}

fn f32_of(header: &GgufHeader, key: &str) -> Result<f32, EngError> {
    match header.meta(key) {
        Some(MetaValue::F32(value)) => Ok(*value),
        Some(_) => Err(reject(format!("metadata key {key} is not an f32"))),
        None => Err(reject(format!("metadata key {key} is missing"))),
    }
}

fn str_of<'a>(header: &'a GgufHeader, key: &str) -> Result<&'a str, EngError> {
    match header.meta(key) {
        Some(MetaValue::String(value)) => Ok(value),
        Some(_) => Err(reject(format!("metadata key {key} is not a string"))),
        None => Err(reject(format!("metadata key {key} is missing"))),
    }
}

fn nonzero(value: usize, what: &str) -> Result<usize, EngError> {
    if value == 0 {
        Err(reject(format!("metadata key {what} is zero")))
    } else {
        Ok(value)
    }
}

fn finite_positive(value: f32, what: &str) -> Result<f32, EngError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(reject(format!("{what} must be finite and positive")))
    }
}

fn i32_array(
    weights: &GgufWeights,
    header: &GgufHeader,
    key: &str,
    expected: usize,
) -> Result<Vec<usize>, EngError> {
    let array = match header.meta(key) {
        Some(MetaValue::Array(array)) => array,
        Some(_) => return Err(reject(format!("metadata key {key} is not an array"))),
        None => return Err(reject(format!("metadata key {key} is missing"))),
    };
    if array.elem_type != 5 {
        return Err(reject(format!("metadata key {key} is not an i32 array")));
    }
    if array.len != expected as u64 {
        return Err(reject(format!(
            "metadata key {key} has {} entries, expected {expected}",
            array.len
        )));
    }
    let len = usize::try_from(array.byte_range.end - array.byte_range.start)
        .map_err(|_| reject(format!("metadata key {key} is too large")))?;
    if len != expected * 4 {
        return Err(reject(format!(
            "metadata key {key} has a malformed byte length"
        )));
    }
    let mut bytes = vec![0u8; len];
    weights.read_header_range(array.byte_range.start, &mut bytes)?;
    let mut out = Vec::with_capacity(expected);
    for raw in bytes.as_chunks::<4>().0 {
        let value = i32::from_le_bytes(*raw);
        if value < 0 {
            return Err(reject(format!("metadata key {key} has a negative entry")));
        }
        out.push(value as usize);
    }
    Ok(out)
}

fn matrix(
    header: &GgufHeader,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<TensorRef, EngError> {
    let tensor = header
        .tensor(name)
        .ok_or_else(|| reject(format!("tensor {name} is missing")))?;
    if !(tensor.ggml_type().is_plain_float() || tensor.ggml_type().has_native_kernel()) {
        return Err(reject(format!(
            "tensor {name} has unsupported matrix type {}",
            tensor.ggml_type().name()
        )));
    }
    TensorRef::new(header, name, rows, cols)
}

fn vector(
    weights: &GgufWeights,
    header: &GgufHeader,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, EngError> {
    f32_tensor(weights, header, name, &[len as u64])
}

fn f32_matrix(
    weights: &GgufWeights,
    header: &GgufHeader,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, EngError> {
    f32_tensor(weights, header, name, &[cols as u64, rows as u64])
}

fn f32_tensor(
    weights: &GgufWeights,
    header: &GgufHeader,
    name: &str,
    dims: &[u64],
) -> Result<Vec<f32>, EngError> {
    let tensor = header
        .tensor(name)
        .ok_or_else(|| reject(format!("tensor {name} is missing")))?;
    if logical_dims(tensor.dims()) != logical_dims(dims) {
        return Err(reject(format!(
            "tensor {name} must have dimensions {dims:?}, found {:?}",
            tensor.dims()
        )));
    }
    if !tensor.ggml_type().is_plain_float() {
        return Err(reject(format!(
            "tensor {name} must use floating-point storage"
        )));
    }
    let count = usize::try_from(tensor.element_count())
        .map_err(|_| reject(format!("tensor {name} is too large")))?;
    let (ty, bytes) = weights.read_tensor(name)?;
    let mut out = vec![0.0; count];
    dequantize_into(ty, &bytes, &mut out)?;
    Ok(out)
}

/// Drops GGML's trailing unit extents without collapsing a real unit axis.
fn logical_dims(dims: &[u64]) -> &[u64] {
    let mut end = dims.len();
    while end > 1 && dims[end - 1] == 1 {
        end -= 1;
    }
    &dims[..end]
}

fn reject(message: impl Into<String>) -> EngError {
    EngError::Checkpoint(format!("nemochonk: {}", message.into()))
}

#[cfg(test)]
mod tests {
    use super::{LIMITS, matrix};
    use crate::weights::{GgufHeader, GgufType};

    fn header_with_matrix(name: &str, rows: u64, cols: u64, ty: GgufType) -> GgufHeader {
        let mut buf = b"GGUF".to_vec();
        buf.extend(3_u32.to_le_bytes());
        buf.extend(1_u64.to_le_bytes());
        buf.extend(0_u64.to_le_bytes());
        buf.extend((name.len() as u64).to_le_bytes());
        buf.extend(name.as_bytes());
        buf.extend(2_u32.to_le_bytes());
        buf.extend(cols.to_le_bytes());
        buf.extend(rows.to_le_bytes());
        buf.extend(ty.id().to_le_bytes());
        buf.extend(0_u64.to_le_bytes());
        buf.resize(buf.len().next_multiple_of(32), 0);
        let elems = rows.checked_mul(cols).expect("element count");
        let block_elems = ty.block_elems();
        assert_eq!(elems % block_elems, 0, "{} block alignment", ty.name());
        let data_bytes = (elems / block_elems)
            .checked_mul(ty.block_bytes())
            .expect("tensor byte length");
        let file_len = (buf.len() as u64)
            .checked_add(data_bytes)
            .expect("file length");
        GgufHeader::parse(
            &mut std::io::Cursor::new(&buf),
            file_len,
            LIMITS.max_header_bytes,
        )
        .expect("parse synthetic GGUF header")
    }

    #[test]
    fn matrix_accepts_plain_float_and_native_quants_and_rejects_unsupported() {
        let name = "blk.0.attn_q.weight";
        let (rows, cols) = (2, 256);
        let supported: Vec<_> = GgufType::PLAIN_FLOATS
            .into_iter()
            .chain(GgufType::native_types())
            .collect();
        for ty in supported {
            let header = header_with_matrix(name, rows as u64, cols as u64, ty);
            matrix(&header, name, rows, cols)
                .unwrap_or_else(|err| panic!("matrix rejected {}: {err}", ty.name()));
        }
        for ty in [GgufType::Q41, GgufType::Nvfp4] {
            let header = header_with_matrix(name, rows as u64, cols as u64, ty);
            let err = matrix(&header, name, rows, cols)
                .expect_err("matrix must reject unsupported type")
                .to_string();
            assert!(
                err.contains("has unsupported matrix type"),
                "unexpected error for {}: {err}",
                ty.name()
            );
        }
    }
}
