//! Checkpoint geometry, text memory planning, and packed expert reads for Inkling 2 Mini.

use std::{collections::BTreeMap, ffi::OsStr, fs::File, ops::Range, path::Path};

use safetensors::{Dtype, tensor::TensorInfo};
use serde::Deserialize;

use super::super::{
    kv_format::{KvFormat, KvRowShape},
    plan_decision::{PlanDecision, PlanFixity},
};
use crate::{EngError, checkpoint_json::UniqueValue, weights::read_stored_header};

pub mod attention;
pub mod dense;
pub(crate) mod factory;
pub mod gguf;
mod gguf_dense;
pub mod gguf_metadata;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
mod gguf_mlx;
#[cfg(test)]
mod metal_selection_tests;
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "Inkling 2 Mini native Metal launcher is only called on Apple Silicon native-metal builds"
    )
)]
pub(crate) mod metal_serve;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod mlx;
mod routes;
pub mod sconv;
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
pub mod text;
mod timing;
pub use routes::InklingRoutes;

pub(crate) const FAMILY: &str = "inkling2_mini";
pub(crate) const MODEL_TYPE: &str = "inkling2_loop";
const ARCHITECTURE: &str = "Inkling2LoopForConditionalGeneration";
const TEXT_MODEL_TYPE: &str = "inkling2_loop_text";
const D_REL: u64 = 16;
pub(crate) const DEFAULT_CONTEXT: u32 = 1024;
const UNPADDED_VOCAB: usize = 200_058;
const SHARD: &str = "model-00001-of-00001.safetensors";
const LAYERS: usize = 24;
const VISITS: usize = 48;
const CORE_START: usize = 6;
const CORE_END: usize = 18;
const PASSES: usize = 3;
const EXPERTS: usize = 128;
const TOP_K: usize = 8;
const MAX_PREFILL_ROWS: usize = 16;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
const PREFILL_WORKSPACE_PER_ROW: usize = 1 << 20;
const PREFILL_ROWS_ENV: &str = "FIFI_INKLING_PREFILL_ROWS";
#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
const FILE_CACHE_ONLY_ENV: &str = "FIFI_INKLING_FILE_CACHE_ONLY";
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
const SAFETENSORS_SMALL_WORKING_SET: u64 = 5 << 30;
#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
const GGUF_SMALL_WORKING_SET: u64 = 6 << 30;

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
fn file_cache_only() -> bool {
    std::env::var_os(FILE_CACHE_ONLY_ENV).as_deref() == Some(OsStr::new("1"))
}
const ROUTE_SCALE: f32 = 8.0;
const GATE_CAP: f32 = 4.0;
const UP_CAP: f32 = 25.0;
const HIDDEN: usize = 2304;
const INTERMEDIATE: usize = 1152;
const QUERY_HEADS: usize = 24;
const KV_HEADS: u64 = 8;
const HEAD_DIM: u64 = 128;
const WINDOW: u32 = 1024;
const MAX_CONTEXT: u32 = 1_048_576;
const CONV_TAPS: u64 = 4;
const HEADER_LIMIT: u64 = 64 << 20;

#[derive(Deserialize)]
struct ModelConfig {
    model_type: String,
    architectures: Vec<String>,
    text_config: TextConfig,
    quantization_config: QuantizationConfig,
}

#[derive(Deserialize)]
struct CoreTextGeometry {
    model_type: String,
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: u64,
    head_dim: u64,
    d_rel: u64,
    rel_extent: u32,
    swa_num_attention_heads: usize,
    swa_num_key_value_heads: u64,
    swa_head_dim: u64,
    sliding_window_size: u32,
    sconv_kernel_size: u64,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
}

impl CoreTextGeometry {
    fn matches(&self) -> bool {
        let s = self;
        s.model_type == TEXT_MODEL_TYPE
            && [s.num_hidden_layers, s.hidden_size, s.intermediate_size]
                == [LAYERS, HIDDEN, INTERMEDIATE]
            && [s.num_attention_heads, s.swa_num_attention_heads] == [QUERY_HEADS, QUERY_HEADS]
            && [s.n_routed_experts, s.num_experts_per_tok] == [EXPERTS, TOP_K]
            && [s.num_key_value_heads, s.head_dim, s.d_rel] == [KV_HEADS, HEAD_DIM, D_REL]
            && [s.swa_num_key_value_heads, s.swa_head_dim] == [KV_HEADS, HEAD_DIM]
            && s.sconv_kernel_size == CONV_TAPS
            && [s.rel_extent, s.sliding_window_size] == [WINDOW, WINDOW]
    }
}

#[derive(Deserialize)]
struct TextConfig {
    #[serde(flatten)]
    core: CoreTextGeometry,
    q_bias: bool,
    o_bias: bool,
    log_scaling_n_floor: u32,
    log_scaling_alpha: f32,
    rms_norm_eps: f32,
    use_value_norm_no_gamma: bool,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    final_logit_softcapping: f32,
    attn_res_normalize_values: bool,
    vocab_size: usize,
    unpadded_vocab_size: usize,
    model_max_length: u32,
    local_layer_ids: Vec<usize>,
    n_layers_per_attn_res_block: usize,
    n_shared_experts: usize,
    mlp_gate_softcap: f32,
    mlp_up_softcap: f32,
    route_scale: f32,
    use_gate_bias: bool,
    loop_config: LoopConfig,
}

#[derive(Deserialize)]
struct LoopConfig {
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    #[serde(default)]
    gate_rank: Option<usize>,
    is_varloop: bool,
}

impl LoopConfig {
    fn matches_fixed(&self) -> bool {
        [self.core_start, self.core_end, self.num_passes] == [CORE_START, CORE_END, PASSES]
            && !self.is_varloop
    }
}

#[derive(Deserialize)]
struct QuantizationConfig {
    quant_method: String,
    quant_algo: String,
}

fn checkpoint_error(detail: impl std::fmt::Display) -> EngError {
    EngError::Checkpoint(format!("Inkling 2 Mini: {detail}"))
}

fn parse_json<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, EngError> {
    let value = serde_json::from_slice::<UniqueValue>(bytes)
        .map_err(checkpoint_error)?
        .0;
    serde_json::from_value(value).map_err(checkpoint_error)
}

fn matches_text_details(t: &TextConfig, q: &QuantizationConfig) -> bool {
    [t.q_bias, t.o_bias, t.use_gate_bias] == [false, false, true]
        && [t.use_value_norm_no_gamma, t.attn_res_normalize_values] == [true, true]
        && [t.vocab_size, t.unpadded_vocab_size] == [201_024, UNPADDED_VOCAB]
        && [t.n_layers_per_attn_res_block, t.n_shared_experts] == [6, 0]
        && [t.log_scaling_n_floor, t.model_max_length] == [8192, MAX_CONTEXT]
        && [t.log_scaling_alpha, t.rms_norm_eps] == [0.1, 1e-6]
        && [t.qk_l2_clip_threshold, t.rel_l2_clip_threshold] == [22.627_417, 8.0]
        && [t.final_logit_softcapping, t.route_scale] == [30.0, ROUTE_SCALE]
        && [t.mlp_gate_softcap, t.mlp_up_softcap] == [GATE_CAP, UP_CAP]
        && [q.quant_method.as_str(), q.quant_algo.as_str()] == ["modelopt", "NVFP4"]
        && t.local_layer_ids
            .iter()
            .copied()
            .eq((0..LAYERS).filter(|l| is_local(*l)))
}

fn validate_config(bytes: &[u8]) -> Result<(), EngError> {
    let config: ModelConfig = parse_json(bytes)?;
    let (text, lc) = (&config.text_config, &config.text_config.loop_config);
    if config.model_type != MODEL_TYPE
        || config.architectures != [ARCHITECTURE]
        || text.core.model_type != TEXT_MODEL_TYPE
        || !lc.matches_fixed()
        || lc.gate_rank != Some(64)
    {
        return Err(checkpoint_error("expected the fixed three-pass Mini loop"));
    }
    if !text.core.matches() || !matches_text_details(text, &config.quantization_config) {
        return Err(checkpoint_error(
            "checkpoint geometry differs from the released Mini",
        ));
    }
    Ok(())
}

fn is_local(layer: usize) -> bool {
    layer % 6 != 5
}

/// The weight index can repeat. KV and short-convolution buffers use the unique visit index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LayerVisit {
    weight_layer: usize,
    state_slot: usize,
    pass: Option<usize>,
}

fn visits() -> [LayerVisit; VISITS] {
    let width = CORE_END - CORE_START;
    std::array::from_fn(|state_slot| {
        let (weight_layer, pass) = if state_slot < CORE_START {
            (state_slot, None)
        } else if state_slot < CORE_START + width * PASSES {
            let core_visit = state_slot - CORE_START;
            (CORE_START + core_visit % width, Some(core_visit / width))
        } else {
            (state_slot - width * (PASSES - 1), None)
        };
        LayerVisit {
            weight_layer,
            state_slot,
            pass,
        }
    })
}

#[derive(Deserialize)]
struct WeightIndex {
    metadata: IndexMetadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct IndexMetadata {
    total_size: u64,
}

#[derive(Default)]
struct WeightPlan {
    text_bytes: u64,
    embedding_bytes: u64,
    vision: u64,
    expert_storage: [u64; LAYERS],
}

fn tensor_bytes(tensor: &TensorInfo) -> u64 {
    (tensor.data_offsets.1 - tensor.data_offsets.0) as u64
}

enum ExpertRegion {
    Slices { start: u64, stride: u64 },
    Shared(Range<u64>),
}

struct ProjectionRegions {
    rows: usize,
    cols: usize,
    weight: ExpertRegion,
    scale: ExpertRegion,
    amax: Option<ExpertRegion>,
    denominator: Option<ExpertRegion>,
}

struct RouterRegions {
    weight_offset: u64,
    bias_offset: u64,
}

/// One stored layer's router parameters.
pub struct InklingRouterWeights {
    /// Row-major little-endian BF16 matrix in expert, hidden column order.
    pub weight: Vec<u8>,
    /// Finite F32 routing bias, in expert order.
    pub bias: [f32; EXPERTS],
}

/// A validated Inkling 2 Mini checkpoint and its router and packed expert tensor locations.
pub struct InklingExpertSource {
    shard: File,
    len: u64,
    layers: Vec<[ProjectionRegions; 2]>,
    routers: Vec<RouterRegions>,
    weights: WeightPlan,
}

/// Byte ranges in caller staging for one packed projection.
#[derive(Debug, PartialEq, Eq)]
pub struct InklingExpertProjection {
    /// Logical dimensions in compact expert, output row, input column order.
    pub shape: [usize; 3],
    /// Raw NVFP4 bytes or MXFP8 E4M3 bytes.
    pub weight: Range<usize>,
    /// Raw E4M3 scales for NVFP4 or E8M0 scales for MXFP8.
    pub scale: Range<usize>,
    /// Per-expert little-endian F32 values for NVFP4.
    pub amax: Option<Range<usize>>,
    /// One shared little-endian F32 value for NVFP4.
    pub denominator: Option<Range<usize>>,
}

struct ExpertRead {
    offset: u64,
    destination: Range<usize>,
}

/// A compact expert selection that can be read into caller-owned staging.
pub struct InklingExpertPlan<'a> {
    source: &'a InklingExpertSource,
    compact_slots: Vec<u32>,
    gate_up: InklingExpertProjection,
    down: InklingExpertProjection,
    reads: Vec<ExpertRead>,
    read_bytes: usize,
    staging_bytes: usize,
    alignment: usize,
}

impl InklingExpertSource {
    /// Opens and validates the config, index and shard header without reading tensor payloads.
    pub fn open(dir: &Path) -> Result<Self, EngError> {
        let guard = crate::storage_guard::LocalGuard::new()?;
        let config_path = dir.join("config.json");
        let index_path = dir.join("model.safetensors.index.json");
        let shard_path = dir.join(SHARD);
        for path in [&config_path, &index_path, &shard_path] {
            guard.check(path, "model weights")?;
        }
        validate_config(&std::fs::read(config_path).map_err(checkpoint_error)?)?;
        let index = parse_json(&std::fs::read(index_path).map_err(checkpoint_error)?)?;
        let mut shard = File::open(shard_path).map_err(checkpoint_error)?;
        let len = shard.metadata().map_err(checkpoint_error)?.len();
        let (data_start, entries) = read_stored_header(&mut shard, len, HEADER_LIMIT)?;
        let entries = entries.into_iter().collect();
        let weights = weight_plan(&index, &entries)?;
        let layers = (0..LAYERS)
            .map(|layer| expert_regions(&entries, data_start, layer))
            .collect::<Result<_, _>>()?;
        let routers = (0..LAYERS)
            .map(|layer| router_regions(&entries, data_start, layer))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            shard,
            len,
            layers,
            routers,
            weights,
        })
    }

    /// Reads the BF16 router matrix and F32 bias for a stored weight layer.
    pub fn read_router(&self, layer: usize) -> Result<InklingRouterWeights, EngError> {
        let router = self.routers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("Inkling router layer {layer} is out of range"))
        })?;
        self.check_shard_len()?;
        let mut weight = vec![0; EXPERTS * HIDDEN * size_of::<u16>()];
        let mut bias_bytes = [[0; size_of::<f32>()]; EXPERTS];
        for (name, bytes, offset) in [
            ("weight", weight.as_mut_slice(), router.weight_offset),
            ("bias", bias_bytes.as_flattened_mut(), router.bias_offset),
        ] {
            read_exact_at(&self.shard, bytes, offset).map_err(|error| {
                checkpoint_error(format!(
                    "layer {layer} router {name} read at {offset}: {error}"
                ))
            })?;
        }
        self.check_shard_len()?;
        let bias = bias_bytes.map(f32::from_le_bytes);
        if let Some(expert) = bias.iter().position(|value| !value.is_finite()) {
            return Err(checkpoint_error(format!(
                "layer {layer} router bias for expert {expert} is not finite"
            )));
        }
        Ok(InklingRouterWeights { weight, bias })
    }

    fn check_shard_len(&self) -> Result<(), EngError> {
        let observed = self.shard.metadata().map_err(checkpoint_error)?.len();
        if observed != self.len {
            return Err(checkpoint_error(format!(
                "shard length changed from {} to {observed}",
                self.len
            )));
        }
        Ok(())
    }

    /// Plans selected expert reads for a stored layer. Each tensor begins at a
    /// multiple of the power-of-two alignment in the caller's staging slice.
    pub fn plan(
        &self,
        layer: usize,
        experts: &[usize],
        alignment: usize,
    ) -> Result<InklingExpertPlan<'_>, EngError> {
        self.plan_with_missing(layer, experts, alignment, |_| true, true)
    }

    fn plan_with_missing(
        &self,
        layer: usize,
        experts: &[usize],
        alignment: usize,
        is_missing: impl Fn(usize) -> bool,
        read_shared: bool,
    ) -> Result<InklingExpertPlan<'_>, EngError> {
        let [gate_up, down] = self.layers.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("Inkling expert layer {layer} is out of range"))
        })?;
        if !alignment.is_power_of_two() {
            return Err(EngError::BadRequest(
                "Inkling expert staging alignment must be a power of two".into(),
            ));
        }
        if experts.is_empty() || experts.iter().any(|&expert| expert >= EXPERTS) {
            return Err(EngError::BadRequest(
                "Inkling expert selection is empty or out of range".into(),
            ));
        }
        let mut selected = [false; EXPERTS];
        for &expert in experts {
            selected[expert] = true;
        }
        let mut slots = [0; EXPERTS];
        let mut sorted = Vec::new();
        for (expert, selected) in selected.into_iter().enumerate() {
            if selected {
                slots[expert] = sorted.len() as u32;
                sorted.push(expert);
            }
        }
        let compact_slots = experts.iter().map(|&expert| slots[expert]).collect();
        let mut reads = Vec::new();
        let mut staging_bytes = 0usize;
        let mut plan_region = |region: &ExpertRegion| -> Result<Range<usize>, EngError> {
            let start = staging_bytes
                .checked_next_multiple_of(alignment)
                .ok_or_else(staging_overflow)?;
            staging_bytes = start;
            let mut place = |source: Range<u64>, read: bool| -> Result<(), EngError> {
                let bytes =
                    usize::try_from(source.end - source.start).map_err(|_| staging_overflow())?;
                let end = staging_bytes
                    .checked_add(bytes)
                    .ok_or_else(staging_overflow)?;
                if read {
                    reads.push(ExpertRead {
                        offset: source.start,
                        destination: staging_bytes..end,
                    });
                }
                staging_bytes = end;
                Ok(())
            };
            match region {
                ExpertRegion::Slices { start, stride } => {
                    for run in sorted.chunk_by(|&left, &right| {
                        left + 1 == right && is_missing(left) == is_missing(right)
                    }) {
                        let first = run[0] as u64;
                        let end = first + run.len() as u64;
                        place(
                            (start + first * stride)..(start + end * stride),
                            is_missing(run[0]),
                        )?;
                    }
                }
                ExpertRegion::Shared(range) => place(range.clone(), read_shared)?,
            }
            Ok(start..staging_bytes)
        };
        let mut projection = |regions: &ProjectionRegions| -> Result<_, EngError> {
            Ok(InklingExpertProjection {
                shape: [sorted.len(), regions.rows, regions.cols],
                weight: plan_region(&regions.weight)?,
                scale: plan_region(&regions.scale)?,
                amax: regions.amax.as_ref().map(&mut plan_region).transpose()?,
                denominator: regions
                    .denominator
                    .as_ref()
                    .map(&mut plan_region)
                    .transpose()?,
            })
        };
        let gate_up = projection(gate_up)?;
        let down = projection(down)?;
        let read_bytes = reads.iter().map(|read| read.destination.len()).sum();
        Ok(InklingExpertPlan {
            source: self,
            compact_slots,
            gate_up,
            down,
            reads,
            read_bytes,
            staging_bytes,
            alignment,
        })
    }
}

/// Offsets and unrounded length of the compact U32 expert IDs and F32 gates.
fn route_page_offsets(
    weights_end: usize,
    routes: usize,
    page_size: usize,
) -> Result<[usize; 3], EngError> {
    if !page_size.is_power_of_two() {
        return Err(EngError::BadRequest(
            "Inkling route staging requires a power-of-two page size".into(),
        ));
    }
    let route_bytes = routes.checked_mul(4).ok_or_else(staging_overflow)?;
    let ids = weights_end
        .checked_next_multiple_of(page_size)
        .ok_or_else(staging_overflow)?;
    let gates = ids
        .checked_add(route_bytes)
        .and_then(|end| end.checked_next_multiple_of(page_size))
        .ok_or_else(staging_overflow)?;
    let end = gates
        .checked_add(route_bytes)
        .ok_or_else(staging_overflow)?;
    Ok([ids, gates, end])
}

fn staging_overflow() -> EngError {
    EngError::MemoryPlan("Inkling expert staging size exceeds host limits".into())
}

impl InklingExpertPlan<'_> {
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Minimum staging length, including alignment gaps.
    pub fn staging_bytes(&self) -> usize {
        self.staging_bytes
    }

    /// Total payload bytes transferred from the shard.
    pub fn read_bytes(&self) -> usize {
        self.read_bytes
    }

    pub fn read_count(&self) -> usize {
        self.reads.len()
    }

    /// One compact slot per requested expert, in request order including duplicates.
    pub fn compact_slots(&self) -> &[u32] {
        &self.compact_slots
    }

    /// Packed gate and up projection (w13).
    pub fn gate_up(&self) -> &InklingExpertProjection {
        &self.gate_up
    }

    /// Packed down projection (w2).
    pub fn down(&self) -> &InklingExpertProjection {
        &self.down
    }

    /// Reads packed bytes directly into staging, leaving alignment gaps untouched.
    /// An undersized slice is rejected before I/O. A failed read may partially
    /// overwrite staging, which the caller must discard.
    pub fn read_into(&self, scratch: &mut [u8]) -> Result<(), EngError> {
        if scratch.len() < self.staging_bytes {
            return Err(EngError::BadRequest(format!(
                "Inkling expert staging needs {} bytes, received {}",
                self.staging_bytes,
                scratch.len()
            )));
        }
        self.source.check_shard_len()?;
        for read in &self.reads {
            read_exact_at(
                &self.source.shard,
                &mut scratch[read.destination.clone()],
                read.offset,
            )
            .map_err(|error| {
                checkpoint_error(format!("expert read at {}: {error}", read.offset))
            })?;
        }
        self.source.check_shard_len()
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(dst, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut dst: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::{
        io::{Error, ErrorKind},
        os::windows::fs::FileExt,
    };

    while !dst.is_empty() {
        match file.seek_read(dst, offset) {
            Ok(0) => return Err(Error::from(ErrorKind::UnexpectedEof)),
            Ok(bytes) => {
                offset += bytes as u64;
                dst = &mut dst[bytes..];
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn router_regions(
    entries: &BTreeMap<String, TensorInfo>,
    data_start: u64,
    layer: usize,
) -> Result<RouterRegions, EngError> {
    let stem = format!("model.llm.layers.{layer}.mlp.gate");
    let offset = |name: &str, dtype: Dtype, shape: &[usize]| {
        let key = format!("{stem}.{name}");
        let info = entries
            .get(&key)
            .ok_or_else(|| checkpoint_error(format!("missing {key}")))?;
        if info.dtype != dtype || info.shape != shape {
            return Err(checkpoint_error(format!(
                "unexpected storage layout for {key}"
            )));
        }
        Ok(data_start + info.data_offsets.0 as u64)
    };
    Ok(RouterRegions {
        weight_offset: offset("weight", Dtype::BF16, &[EXPERTS, HIDDEN])?,
        bias_offset: offset("bias", Dtype::F32, &[EXPERTS])?,
    })
}

fn expert_regions(
    entries: &BTreeMap<String, TensorInfo>,
    data_start: u64,
    layer: usize,
) -> Result<[ProjectionRegions; 2], EngError> {
    let nvfp4 = layer < 20;
    let group = if nvfp4 { 16 } else { 32 };
    let projection = |name, rows, cols| -> Result<ProjectionRegions, EngError> {
        let stem = format!("model.llm.layers.{layer}.mlp.experts.{name}_weight");
        let get = |suffix: &str,
                   dtype: Dtype,
                   shape: &[usize],
                   per_expert: bool|
         -> Result<_, EngError> {
            let key = format!("{stem}{suffix}");
            let info = entries
                .get(&key)
                .ok_or_else(|| checkpoint_error(format!("missing {key}")))?;
            if info.dtype != dtype || info.shape != shape {
                return Err(checkpoint_error(format!(
                    "unexpected storage layout for {key}"
                )));
            }
            let start = data_start + info.data_offsets.0 as u64;
            let stored = tensor_bytes(info);
            Ok(if per_expert {
                ExpertRegion::Slices {
                    start,
                    stride: stored / EXPERTS as u64,
                }
            } else {
                ExpertRegion::Shared(start..start + stored)
            })
        };
        let (weight_dtype, packed_cols, scale_dtype) = if nvfp4 {
            (Dtype::U8, cols / 2, Dtype::F8_E4M3)
        } else {
            (Dtype::F8_E4M3, cols, Dtype::U8)
        };
        Ok(ProjectionRegions {
            rows,
            cols,
            weight: get("", weight_dtype, &[EXPERTS, rows, packed_cols], true)?,
            scale: get("_scale", scale_dtype, &[EXPERTS, rows, cols / group], true)?,
            amax: nvfp4
                .then(|| get("_amax", Dtype::F32, &[EXPERTS], true))
                .transpose()?,
            denominator: nvfp4
                .then(|| get("_outer_scale_denominator", Dtype::F32, &[1], false))
                .transpose()?,
        })
    };
    Ok([
        projection("w13", INTERMEDIATE * 2, HIDDEN)?,
        projection("w2", HIDDEN, INTERMEDIATE)?,
    ])
}

fn weight_plan(
    index: &WeightIndex,
    entries: &BTreeMap<String, TensorInfo>,
) -> Result<WeightPlan, EngError> {
    if index.weight_map.len() != entries.len()
        || index
            .weight_map
            .iter()
            .any(|(key, file)| file != SHARD || !entries.contains_key(key))
        || index.metadata.total_size != entries.values().map(tensor_bytes).sum::<u64>()
    {
        return Err(checkpoint_error("index and shard inventory disagree"));
    }
    let mut plan = WeightPlan::default();
    let mut expert_tensors = 0;
    for (key, tensor) in entries {
        let bytes = tensor_bytes(tensor);
        if key.starts_with("model.visual.") {
            plan.vision += bytes;
        } else if key.starts_with("model.llm.") {
            if key.contains(".mlp.experts.") {
                let layer = key
                    .strip_prefix("model.llm.layers.")
                    .and_then(|name| name.split_once(".mlp.experts."))
                    .and_then(|(layer, _)| layer.parse::<usize>().ok())
                    .filter(|&layer| layer < LAYERS)
                    .ok_or_else(|| checkpoint_error(format!("unknown expert layer in {key}")))?;
                plan.expert_storage[layer] += bytes;
                expert_tensors += 1;
            } else {
                plan.text_bytes += bytes;
                if key == "model.llm.embed.weight" {
                    plan.embedding_bytes = bytes;
                }
            }
        } else {
            return Err(checkpoint_error(format!(
                "unknown tensor namespace in {key}"
            )));
        }
    }
    if expert_tensors != 20 * 8 + 4 * 4 {
        return Err(checkpoint_error("unexpected number of expert tensors"));
    }
    Ok(plan)
}

#[derive(Debug, PartialEq, Eq)]
struct StatePlan {
    kv: u64,
    kv_index: u64,
    convolution: u64,
    local: usize,
    full: usize,
}

fn state_plan(context: u32) -> Result<StatePlan, EngError> {
    if !(2..=MAX_CONTEXT).contains(&context) {
        return Err(EngError::BadRequest(format!(
            "Inkling 2 Mini context must be between 2 and {MAX_CONTEXT} tokens"
        )));
    }
    let local = visits()
        .iter()
        .filter(|visit| is_local(visit.weight_layer))
        .count();
    let full = VISITS - local;
    let row = KvRowShape {
        heads_kv: KV_HEADS,
        head_dim: HEAD_DIM,
    };
    let layer_bytes = KvFormat::Bf16.layer_position_bytes(row)?;
    let kv = layer_bytes
        * (local as u64 * u64::from(context.min(WINDOW)) + full as u64 * u64::from(context));
    // The K/V convolutions each keep a KV plane's channels. The attention and MLP
    // output convolutions each keep hidden channels. All four retain taps - 1 rows.
    let channels = 2 * (KV_HEADS * HEAD_DIM + HIDDEN as u64);
    let convolution = VISITS as u64 * channels * (CONV_TAPS - 1) * 2;
    let pointer = std::mem::size_of::<usize>() as u64;
    let kv_index = pointer
        * (local as u64 * u64::from(context.min(WINDOW).next_power_of_two())
            + full as u64 * u64::from(context.next_power_of_two()));
    Ok(StatePlan {
        kv,
        kv_index,
        convolution,
        local,
        full,
    })
}

pub(crate) struct HeaderPlan {
    pub(crate) decisions: Vec<PlanDecision>,
    pub(crate) budget_fit: Option<bool>,
}

fn requested_prefill_rows(setting: Option<&OsStr>, context: u32) -> usize {
    setting
        .and_then(OsStr::to_str)
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, MAX_PREFILL_ROWS.min(context as usize))
}

pub(crate) fn inspect(
    dir: &Path,
    context: Option<u32>,
    requested_rows: Option<u32>,
) -> Result<HeaderPlan, EngError> {
    let source = InklingExpertSource::open(dir)?;
    let mut routed_per_layer = [0; LAYERS];
    let mut coalesced_reads = [0; LAYERS];
    let mut scattered_reads = [0; LAYERS];
    let adjacent: [usize; TOP_K] = std::array::from_fn(|i| i);
    let spread: [usize; TOP_K] = std::array::from_fn(|i| 2 * i);
    for layer in 0..LAYERS {
        let grouped = source.plan(layer, &adjacent, 1)?;
        routed_per_layer[layer] = grouped.read_bytes() as u64;
        coalesced_reads[layer] = grouped.read_count();
        scattered_reads[layer] = source.plan(layer, &spread, 1)?.read_count();
    }
    let weights = &source.weights;
    let context = context.unwrap_or(DEFAULT_CONTEXT);
    let state = state_plan(context)?;
    let routed_peak = routed_per_layer.into_iter().max().expect("24 layers");
    let schedule = visits();
    let state_slots = schedule[VISITS - 1].state_slot + 1;
    let core_visits = schedule.iter().filter(|visit| visit.pass.is_some()).count();
    let routed_uncached: u64 = schedule
        .iter()
        .map(|visit| routed_per_layer[visit.weight_layer])
        .sum();
    let core_resident: u64 = weights.expert_storage[CORE_START..CORE_END].iter().sum();
    let outside_core: u64 = schedule
        .iter()
        .filter(|visit| visit.pass.is_none())
        .map(|visit| routed_per_layer[visit.weight_layer])
        .sum();
    let expert_storage: u64 = weights.expert_storage.iter().sum();
    let row = |name: &str, chosen: String, fixed_at| PlanDecision {
        name: name.into(),
        chosen,
        alternatives: Vec::new(),
        fixed_at,
        ..Default::default()
    };
    let page_size = mac_stage_page_size();
    let staging_bytes = source.one_token_staging_bytes(page_size)?;
    let requested = if let Some(rows) = requested_rows {
        if !(1..=MAX_PREFILL_ROWS as u32).contains(&rows) {
            return Err(EngError::BadRequest(format!(
                "Inkling prefill rows must be between 1 and {MAX_PREFILL_ROWS}"
            )));
        }
        rows.min(context) as usize
    } else {
        requested_prefill_rows(std::env::var_os(PREFILL_ROWS_ENV).as_deref(), context)
    };
    let resident = source.projected_resident_bytes();
    let mut rows = vec![
        row(
            "decoder loop",
            format!(
                "{LAYERS} stored layers, {VISITS} visits ({core_visits} in the core), {state_slots} state slots"
            ),
            PlanFixity::Load,
        ),
        row(
            "text weight inventory",
            format!(
                "{} B non-expert text, {} B routed experts (20 NVFP4 layers, 4 MXFP8)",
                weights.text_bytes, expert_storage
            ),
            PlanFixity::Load,
        ),
        row(
            "vision weights",
            format!("{} B outside the text memory plan", weights.vision),
            PlanFixity::Load,
        ),
        row(
            "text state",
            format!(
                "{} B BF16 KV at {context} tokens ({} full, {} local visits), {} B KV row indices, {} B BF16 convolution history",
                state.kv, state.full, state.local, state.kv_index, state.convolution
            ),
            PlanFixity::Start,
        ),
        row(
            "exact expert read ranges",
            format!(
                "adjacent versus scattered top-8 IDs need {} vs {} ranges for NVFP4 and {} vs {} for MXFP8",
                coalesced_reads[0], scattered_reads[0], coalesced_reads[20], scattered_reads[20],
            ),
            PlanFixity::Load,
        ),
        row(
            "loop-core residency",
            format!(
                "{core_resident} B of stored core experts once, {outside_core} B raw expert demand per token at uncached outer visits"
            ),
            PlanFixity::Load,
        ),
        row(
            "routed expert reads",
            format!(
                "{routed_peak} B peak raw top-8 layer stage, {routed_uncached} B per token if every visit misses"
            ),
            PlanFixity::Load,
        ),
        row(
            "Apple Silicon streamed text plan",
            format!(
                "{resident} B upper bound for host-resident non-expert weights, {staging_bytes} B for one Metal-accessible host staging arena, {expert_storage} B of local checkpoint-backed expert payload"
            ),
            PlanFixity::Load,
        ),
    ];
    let requested_staging = source.prefill_staging_bytes(requested, page_size)?;
    rows.push(row(
        "Inkling prefill request",
        format!(
            "{requested} requested rows after context limit; {requested_staging} B peak staging for up to {} unique experts per visit; observed expert union depends on prompt routing",
            (requested * TOP_K).min(EXPERTS),
        ),
        PlanFixity::Load,
    ));
    let (budget, budget_fit) =
        mlx_budget_row(&source, staging_bytes, page_size, &state, requested)?;
    rows.push(budget);
    Ok(HeaderPlan {
        decisions: rows,
        budget_fit,
    })
}

impl InklingExpertSource {
    /// Peak one-token staging arena for all physical layers. Expert choice
    /// changes the disk ranges; each layer’s selected tensor widths are fixed.
    pub fn one_token_staging_bytes(&self, page_size: usize) -> Result<u64, EngError> {
        Ok(self.prefill_staging_bytes(1, page_size)? as u64)
    }

    fn prefill_staging_bytes(&self, rows: usize, page_size: usize) -> Result<usize, EngError> {
        (0..self.layers.len()).try_fold(0, |peak, layer| {
            let bytes =
                self.group_staging_bytes(layer, rows, (rows * TOP_K).min(EXPERTS), page_size)?;
            Ok(peak.max(bytes))
        })
    }

    fn group_staging_bytes(
        &self,
        layer: usize,
        rows: usize,
        unique: usize,
        page_size: usize,
    ) -> Result<usize, EngError> {
        // Every expert has the same stride within a layer. Identity changes the
        // read runs, while the packed layout depends only on the unique count.
        let experts: [usize; EXPERTS] = std::array::from_fn(|id| id);
        let plan = self.plan(layer, &experts[..unique], page_size)?;
        let [_, _, end] = route_page_offsets(plan.staging_bytes(), rows * TOP_K, page_size)?;
        end.checked_next_multiple_of(page_size)
            .ok_or_else(staging_overflow)
    }

    #[cfg(any(
        test,
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
    ))]
    fn routed_group_len(
        &self,
        layer: usize,
        ids: &[usize],
        page_size: usize,
        stage_bytes: usize,
    ) -> Result<usize, EngError> {
        if !ids.len().is_multiple_of(TOP_K) {
            return Err(EngError::BadRequest(
                "Inkling routed groups require complete top-k rows".into(),
            ));
        }
        let mut selected = 0_u128;
        let mut fits = 0;
        for (index, row) in ids.as_chunks::<TOP_K>().0.iter().enumerate() {
            for &expert in row {
                selected |= 1_u128 << expert;
            }
            let rows = index + 1;
            let bytes =
                self.group_staging_bytes(layer, rows, selected.count_ones() as usize, page_size)?;
            if bytes > stage_bytes {
                break;
            }
            fits = rows;
        }
        if fits == 0 {
            return Err(EngError::MemoryPlan(
                "Inkling staging cannot hold one routed token".into(),
            ));
        }
        Ok(fits)
    }

    #[cfg(any(
        test,
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
    ))]
    fn reserve_prefill_window(
        &self,
        requested: usize,
        page_size: usize,
        headroom: usize,
        mut reserve: impl FnMut(usize) -> Result<bool, EngError>,
    ) -> Result<PrefillReservation, EngError> {
        let solo_bytes = self.prefill_staging_bytes(1, page_size)?;
        let max_rows = requested.min(headroom / PREFILL_WORKSPACE_PER_ROW);
        let mut failed_stage = None;
        for rows in (2..=max_rows).rev() {
            let workspace = rows * PREFILL_WORKSPACE_PER_ROW;
            let worst_case = self.prefill_staging_bytes(rows, page_size)?;
            let budgeted_pages = (headroom - workspace) / page_size;
            let extra_stage = (worst_case - solo_bytes).min(budgeted_pages * page_size);
            let stage_bytes = solo_bytes + extra_stage;
            if failed_stage.is_some_and(|failed| stage_bytes >= failed) {
                continue;
            }
            if reserve(stage_bytes)? {
                return Ok(PrefillReservation {
                    rows,
                    stage_bytes,
                    extra_bytes: extra_stage + workspace,
                    split_visits: stage_bytes < worst_case,
                });
            }
            failed_stage = Some(stage_bytes);
        }
        Ok(PrefillReservation {
            rows: 1,
            stage_bytes: solo_bytes,
            extra_bytes: 0,
            split_visits: false,
        })
    }
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
#[derive(Debug, PartialEq, Eq)]
struct PrefillReservation {
    rows: usize,
    stage_bytes: usize,
    extra_bytes: usize,
    split_visits: bool,
}

fn mac_stage_page_size() -> usize {
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    return crate::kernels::HostPages::page_size();

    #[cfg(not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")))]
    return 16_384; // Apple Silicon staging projection without a Metal runtime.
}

fn base_charges(resident: u64, staging: u64, state: &StatePlan) -> [(&'static str, u64); 5] {
    [
        ("projected_resident_text_bytes", resident),
        ("bf16_kv_bytes", state.kv),
        ("kv_row_index_bytes", state.kv_index),
        ("bf16_convolution_history_bytes", state.convolution),
        ("one_token_shared_staging_bytes", staging),
    ]
}

impl InklingExpertSource {
    fn projected_resident_bytes(&self) -> u64 {
        // Dense matrices and routers retain their checkpoint dtype on the host.
        // The embedding reads one row per token and retains no full matrix.
        self.weights.text_bytes - self.weights.embedding_bytes
    }
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
fn working_set_remaining(
    device: crate::family::mlx_budget::DeviceBudget,
    charges: &[(&'static str, u64)],
) -> Result<u64, EngError> {
    let mut charges = charges.to_vec();
    charges.push((
        "pressure_margin_bytes",
        crate::family::mlx_budget::PRESSURE_MARGIN,
    ));
    device.remaining("Inkling 2 Mini", &charges)
}

#[cfg(any(
    test,
    all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
))]
fn small_device_default(
    device: crate::family::mlx_budget::DeviceBudget,
    preferred: u64,
    charges: &[(&'static str, u64)],
) -> crate::family::mlx_budget::DeviceBudget {
    if device.bytes() > 16 << 30 {
        return device;
    }
    // Limit disposable retention on small Macs while still admitting every
    // context whose resident charges fit the hardware's working set.
    let required = charges.iter().fold(
        crate::family::mlx_budget::PRESSURE_MARGIN,
        |total, &(_, bytes)| total.saturating_add(bytes),
    );
    device.with_default_ceiling(preferred.max(required))
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
fn device_budget(
    auto_default: bool,
    preferred: u64,
    charges: &[(&'static str, u64)],
) -> Result<Option<crate::family::mlx_budget::DeviceBudget>, EngError> {
    use crate::family::mlx_budget::{DeviceBudget, auto_budget_is_explicit};

    let budget = DeviceBudget::detect_with_default(auto_default)?;
    if auto_budget_is_explicit() {
        return Ok(budget);
    }
    Ok(budget.map(|device| small_device_default(device, preferred, charges)))
}

#[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
fn cache_budget(dir: &Path, context: u32) -> Result<usize, EngError> {
    let source = InklingExpertSource::open(dir)?;
    let staging = source.one_token_staging_bytes(mac_stage_page_size())?;
    let state = state_plan(context)?;
    let charges = base_charges(source.projected_resident_bytes(), staging, &state);
    let Some(device) = device_budget(true, SAFETENSORS_SMALL_WORKING_SET, &charges)? else {
        eprintln!(
            "Inkling 2 Mini: automatic Metal budget disabled; base allocations unchecked; expert_prefill_headroom_bytes=0"
        );
        return Ok(0);
    };
    let remaining = working_set_remaining(device, &charges)?;
    eprintln!("Inkling 2 Mini: {device} {charges:?} expert_prefill_headroom_bytes={remaining}");
    usize::try_from(remaining).map_err(|_| staging_overflow())
}

fn mlx_budget_row(
    source: &InklingExpertSource,
    staging: u64,
    page_size: usize,
    state: &StatePlan,
    requested: usize,
) -> Result<(PlanDecision, Option<bool>), EngError> {
    let charges = base_charges(source.projected_resident_bytes(), staging, state);
    let plan = format!(
        "{} B projected working set for the listed tensor and staging charges",
        charges.iter().map(|&(_, bytes)| bytes).sum::<u64>(),
    );
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    let (chosen, fit) = if let Some(device) = device_budget(
        factory::check_backend().is_ok(),
        SAFETENSORS_SMALL_WORKING_SET,
        &charges,
    )? {
        match working_set_remaining(device, &charges) {
            Ok(remaining) => {
                let remaining = usize::try_from(remaining).map_err(|_| staging_overflow())?;
                let PrefillReservation {
                    rows,
                    stage_bytes,
                    extra_bytes,
                    split_visits,
                } = source.reserve_prefill_window(requested, page_size, remaining, |_| Ok(true))?;
                let (cache, policy) = if file_cache_only() {
                    (0, "file_cache_only")
                } else {
                    (remaining - extra_bytes, "packed_host_lru")
                };
                (
                    format!(
                        "{plan}; {device}; up to {rows} prefill rows by budget, with {extra_bytes} B extra stage/workspace, a {stage_bytes} B staging arena and {cache} B packed expert retention ({policy}); route-dependent split={split_visits}; arena allocation may lower the width"
                    ),
                    Some(true),
                )
            }
            Err(error) => (format!("{plan}; {}", error.describe()), Some(false)),
        }
    } else {
        (
            format!(
                "{plan}; automatic Metal budget disabled; base allocations unchecked, one prefill row and 0 B expert cache"
            ),
            None,
        )
    };
    #[cfg(not(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")))]
    let (chosen, fit) = {
        let _ = (page_size, requested);
        (
            format!(
                "{plan}; Metal budget unavailable in this build; prefill rows admitted by budget are unknown"
            ),
            None,
        )
    };
    Ok((
        PlanDecision {
            name: "Apple Silicon working set".into(),
            chosen,
            alternatives: Vec::new(),
            fixed_at: PlanFixity::Load,
            ..Default::default()
        },
        fit,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_mac_defaults_bound_retention_without_refusing_fitting_contexts() {
        use crate::family::mlx_budget::DeviceBudget;

        let mini = DeviceBudget::new(12 << 30).unwrap();
        let large = DeviceBudget::new(24 << 30).unwrap();
        let short = [("base", 3 << 30)];
        let long = [("base", 7 << 30)];
        let model = small_device_default(mini, SAFETENSORS_SMALL_WORKING_SET, &short);
        assert_eq!(model.bytes(), 5 << 30);
        assert_eq!(working_set_remaining(model, &short).unwrap(), 1 << 30);
        assert_eq!(
            small_device_default(mini, GGUF_SMALL_WORKING_SET, &short).bytes(),
            6 << 30
        );
        assert_eq!(
            small_device_default(large, GGUF_SMALL_WORKING_SET, &short),
            large
        );
        let expanded = small_device_default(mini, SAFETENSORS_SMALL_WORKING_SET, &long);
        assert_eq!(working_set_remaining(expanded, &long).unwrap(), 0);
        assert!(working_set_remaining(expanded, &[("base", 8 << 30)]).is_err());
        assert_eq!(
            small_device_default(
                mini.with_default_ceiling(7 << 30),
                SAFETENSORS_SMALL_WORKING_SET,
                &short
            )
            .bytes(),
            7 << 30
        );
    }

    #[test]
    fn each_core_pass_has_private_state_and_shared_weight_indices() {
        let schedule = visits();
        let expected = (0..6).chain((6..18).cycle().take(36)).chain(18..24);
        assert!(schedule.iter().map(|visit| visit.weight_layer).eq(expected));
        for (i, visit) in schedule.iter().enumerate() {
            assert_eq!(visit.state_slot, i);
            assert_eq!(visit.pass, (6..42).contains(&i).then(|| (i - 6) / 12));
        }
    }

    #[test]
    fn cache_charges_repeat_state_but_bound_local_context() {
        let short = state_plan(512).unwrap();
        assert_eq!(short.kv, 48 * 512 * 4096);
        let just_over_window = state_plan(1025).unwrap();
        assert_eq!(just_over_window.kv, 201_359_360);
        assert_eq!(
            just_over_window.kv_index,
            57_344 * size_of::<usize>() as u64
        );
        let long = state_plan(4096).unwrap();
        assert_eq!(long.kv, 40 * 1024 * 4096 + 8 * 4096 * 4096);
        assert_eq!(long.convolution, 1_916_928);
        assert_eq!((long.local, long.full), (40, 8));
        assert!(state_plan(MAX_CONTEXT + 1).is_err());
    }

    #[test]
    fn working_set_plans_exact_bounds_on_simulated_macs() {
        use crate::family::mlx_budget::DeviceBudget;

        // Released safetensors inventory, with the embedding streamed one row
        // at a time. The aligned staging bound is checked by the fixture below.
        const RESIDENT: u64 = 2_292_575_232;
        const STAGING: u64 = 65_732_608;
        let state = state_plan(4096).unwrap();
        let charges = base_charges(RESIDENT, STAGING, &state);
        assert_eq!(
            charges,
            [
                ("projected_resident_text_bytes", RESIDENT),
                ("bf16_kv_bytes", 301_989_888),
                ("kv_row_index_bytes", 73_728 * size_of::<usize>() as u64),
                ("bf16_convolution_history_bytes", 1_916_928),
                ("one_token_shared_staging_bytes", STAGING),
            ]
        );
        // The reference totals use Apple Silicon's eight-byte pointers. A
        // portable 32-bit test projects its own index cost instead.
        let pointer_adjustment = 73_728 * (8 - size_of::<usize>() as u64);
        let exact_minimum = 3_736_546_304 - pointer_adjustment;
        let remaining = |bytes| working_set_remaining(DeviceBudget::new(bytes).unwrap(), &charges);
        let error = remaining(exact_minimum - 1).unwrap_err();
        assert!(matches!(error, EngError::MemoryPlan(_)));
        assert!(
            error
                .describe()
                .contains("pressure_margin_bytes=1073741824")
        );
        assert_eq!(remaining(exact_minimum).unwrap(), 0);
        assert_eq!(remaining(exact_minimum + 1).unwrap(), 1);
        assert_eq!(
            remaining(24 << 30).unwrap(),
            22_033_257_472 + pointer_adjustment
        );
        assert_eq!(
            remaining(48 << 30).unwrap(),
            47_803_061_248 + pointer_adjustment
        );
        assert_eq!(
            remaining(96 << 30).unwrap(),
            99_342_668_800 + pointer_adjustment
        );

        let max_context = state_plan(MAX_CONTEXT).unwrap();
        let max_charges = base_charges(RESIDENT, STAGING, &max_context);
        let remaining_at_max =
            |bytes| working_set_remaining(DeviceBudget::new(bytes).unwrap(), &max_charges);
        assert!(matches!(
            remaining_at_max(24 << 30),
            Err(EngError::MemoryPlan(_))
        ));
        assert_eq!(
            remaining_at_max(48 << 30).unwrap(),
            13_510_693_888 + 8_429_568 * (8 - size_of::<usize>() as u64)
        );
    }

    #[test]
    fn expert_stage_prices_nvfp4_and_mxfp8_without_repeating_weight_storage() {
        let mut nv = BTreeMap::new();
        let mut mx = BTreeMap::new();
        for (projection, cols) in [("w13", HIDDEN), ("w2", INTERMEDIATE)] {
            let rows = HIDDEN;
            let mut add = |layer, suffix, dtype, shape: Vec<usize>, bytes_per_element| {
                let bytes = shape.iter().product::<usize>() * bytes_per_element;
                let table = if layer == 0 { &mut nv } else { &mut mx };
                table.insert(
                    format!("model.llm.layers.{layer}.mlp.experts.{projection}_weight{suffix}"),
                    TensorInfo {
                        dtype,
                        shape,
                        data_offsets: (0, bytes),
                    },
                );
            };
            add(0, "", Dtype::U8, vec![EXPERTS, rows, cols / 2], 1);
            add(
                0,
                "_scale",
                Dtype::F8_E4M3,
                vec![EXPERTS, rows, cols / 16],
                1,
            );
            add(0, "_amax", Dtype::F32, vec![EXPERTS], 4);
            add(0, "_outer_scale_denominator", Dtype::F32, vec![1], 4);
            add(20, "", Dtype::F8_E4M3, vec![EXPERTS, rows, cols], 1);
            add(20, "_scale", Dtype::U8, vec![EXPERTS, rows, cols / 32], 1);
        }
        let adjacent = [7, 6, 5, 4, 3, 2, 1, 0, 0];
        let scattered = [0, 2, 4, 6, 8, 10, 12, 127];
        for (table, layer, bytes, grouped, individual) in
            [(&nv, 0, 35_831_880, 8, 50), (&mx, 20, 65_691_648, 4, 32)]
        {
            let source = InklingExpertSource {
                shard: tempfile::tempfile().unwrap(),
                len: 0,
                layers: vec![expert_regions(table, 1024, layer).unwrap()],
                routers: Vec::new(),
                weights: WeightPlan::default(),
            };
            for (ids, count) in [
                (adjacent.as_slice(), grouped),
                (scattered.as_slice(), individual),
            ] {
                let plan = source.plan(0, ids, 1).unwrap();
                assert_eq!(plan.read_count(), count);
                assert_eq!(plan.read_bytes(), bytes);
                assert_eq!(plan.staging_bytes(), bytes);
                assert!(plan.reads.iter().all(|run| run.offset >= 1024));
                assert_eq!(plan.gate_up().shape, [8, INTERMEDIATE * 2, HIDDEN]);
                assert_eq!(plan.down().shape, [8, HIDDEN, INTERMEDIATE]);
                assert_eq!(plan.gate_up().amax.is_some(), layer == 0);
                assert_eq!(plan.down().denominator.is_some(), layer == 0);
            }
            if layer == 20 {
                let page = 16_384;
                assert_eq!(source.one_token_staging_bytes(page).unwrap(), 65_732_608);
                assert_eq!(source.prefill_staging_bytes(2, page).unwrap(), 131_416_064);
                assert_eq!(
                    source.prefill_staging_bytes(16, page).unwrap(),
                    1_051_099_136
                );
                let exact_extra = 67_780_608;
                let reserve = |headroom| {
                    source
                        .reserve_prefill_window(2, page, headroom, |_| Ok(true))
                        .unwrap()
                };
                let solo = reserve(0);
                assert_eq!(solo.rows, 1);
                assert_eq!(solo.extra_bytes, 0);
                let constrained = reserve(2 * PREFILL_WORKSPACE_PER_ROW);
                assert_eq!(constrained.rows, 2);
                assert_eq!(constrained.stage_bytes, solo.stage_bytes);
                assert!(constrained.split_visits);
                assert_eq!(constrained.extra_bytes, 2 * PREFILL_WORKSPACE_PER_ROW);
                let exact = reserve(exact_extra);
                assert_eq!(exact.rows, 2);
                assert_eq!(exact.extra_bytes, exact_extra);
                assert!(!exact.split_visits);

                let row = &adjacent[..TOP_K];
                assert!(
                    source
                        .routed_group_len(0, &adjacent, page, solo.stage_bytes)
                        .is_err()
                );
                let shared = row.repeat(2);
                let disjoint: Vec<_> = (0..2 * TOP_K).collect();
                assert_eq!(
                    source
                        .routed_group_len(0, &shared, page, constrained.stage_bytes)
                        .unwrap(),
                    2
                );
                assert_eq!(
                    source
                        .routed_group_len(0, &disjoint, page, constrained.stage_bytes)
                        .unwrap(),
                    1
                );
                assert!(
                    source
                        .routed_group_len(0, &shared, page, solo.stage_bytes - page)
                        .is_err()
                );
                let other = &disjoint[TOP_K..];
                let ordered = [row, row, other, other, other].concat();
                let mut remaining = ordered.as_slice();
                for expected in [2, 3] {
                    let rows = source
                        .routed_group_len(0, remaining, page, solo.stage_bytes)
                        .unwrap();
                    assert_eq!(rows, expected);
                    let (chosen, rest) = remaining.split_at(rows * TOP_K);
                    let plan = source.plan(0, chosen, page).unwrap();
                    let [_, _, end] =
                        route_page_offsets(plan.staging_bytes(), chosen.len(), page).unwrap();
                    assert!(end <= solo.stage_bytes);
                    remaining = rest;
                }
                assert!(remaining.is_empty());

                // The payload alone fits, while the route metadata for two rows does not.
                let small_page = 32;
                let one_row = source.prefill_staging_bytes(1, small_page).unwrap();
                assert_eq!(
                    source
                        .routed_group_len(0, &shared, small_page, one_row)
                        .unwrap(),
                    1
                );
                assert_eq!(
                    source
                        .reserve_prefill_window(2, page, exact_extra, |_| Ok(false))
                        .unwrap(),
                    solo,
                );
            }
            assert!(source.plan(0, &[128], 1).is_err());
        }
        assert!(expert_regions(&mx, 0, 0).is_err());
        nv.remove("model.llm.layers.0.mlp.experts.w2_weight_amax");
        assert!(expert_regions(&nv, 0, 0).is_err());
    }

    #[test]
    fn router_layout_requires_official_shapes_and_dtypes() {
        const WEIGHT: &str = "model.llm.layers.3.mlp.gate.weight";
        const BIAS: &str = "model.llm.layers.3.mlp.gate.bias";
        let mut entries = BTreeMap::from([
            (
                WEIGHT.to_string(),
                TensorInfo {
                    dtype: Dtype::BF16,
                    shape: vec![EXPERTS, HIDDEN],
                    data_offsets: (0, EXPERTS * HIDDEN * size_of::<u16>()),
                },
            ),
            (
                BIAS.to_string(),
                TensorInfo {
                    dtype: Dtype::F32,
                    shape: vec![EXPERTS],
                    data_offsets: (0, EXPERTS * size_of::<f32>()),
                },
            ),
        ]);
        for (key, dtype, shape) in [
            (WEIGHT, Dtype::F16, vec![EXPERTS, HIDDEN]),
            (WEIGHT, Dtype::BF16, vec![HIDDEN, EXPERTS]),
            (BIAS, Dtype::BF16, vec![EXPERTS]),
            (BIAS, Dtype::F32, vec![EXPERTS, 1]),
        ] {
            let original = entries[key].clone();
            let changed = entries.get_mut(key).unwrap();
            changed.dtype = dtype;
            changed.shape = shape;
            assert!(matches!(
                router_regions(&entries, 1024, 3),
                Err(EngError::Checkpoint(message)) if message.contains(key)
            ));
            entries.insert(key.to_string(), original);
        }
        entries.remove(BIAS);
        assert!(matches!(
            router_regions(&entries, 1024, 3),
            Err(EngError::Checkpoint(message)) if message.contains(BIAS)
        ));
    }

    #[test]
    fn router_reads_exact_payloads_from_the_validated_shard() {
        use std::io::{Seek, SeekFrom, Write};

        let bias = std::array::from_fn::<_, EXPERTS, _>(|i| i as f32 - 64.0);
        let weight: Vec<u8> = (0..EXPERTS * HIDDEN)
            .flat_map(|i| (0x3f00u16 | (i % 128) as u16).to_le_bytes())
            .collect();
        let bias_len = EXPERTS * size_of::<f32>();
        let header = serde_json::json!({
            "model.llm.layers.0.mlp.gate.bias": {
                "dtype": "F32",
                "shape": [EXPERTS],
                "data_offsets": [0, bias_len],
            },
            "model.llm.layers.0.mlp.gate.weight": {
                "dtype": "BF16",
                "shape": [EXPERTS, HIDDEN],
                "data_offsets": [bias_len, bias_len + weight.len()],
            },
        })
        .to_string();
        let mut shard = tempfile::tempfile().unwrap();
        shard
            .write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        shard.write_all(header.as_bytes()).unwrap();
        for value in bias {
            shard.write_all(&value.to_le_bytes()).unwrap();
        }
        shard.write_all(&weight).unwrap();
        let len = shard.metadata().unwrap().len();
        shard.rewind().unwrap();
        let (data_start, entries) = read_stored_header(&mut shard, len, HEADER_LIMIT).unwrap();
        let routers = vec![router_regions(&entries.into_iter().collect(), data_start, 0).unwrap()];
        let mut source = InklingExpertSource {
            shard,
            len,
            layers: Vec::new(),
            routers,
            weights: WeightPlan::default(),
        };
        let actual = source.read_router(0).unwrap();
        assert_eq!(actual.weight, weight);
        assert_eq!(actual.bias, bias);
        assert!(matches!(
            source.read_router(1),
            Err(EngError::BadRequest(_))
        ));

        let bias_offset = data_start + 5 * size_of::<f32>() as u64;
        source.shard.seek(SeekFrom::Start(bias_offset)).unwrap();
        source.shard.write_all(&f32::NAN.to_le_bytes()).unwrap();
        assert!(matches!(
            source.read_router(0),
            Err(EngError::Checkpoint(message)) if message.contains("bias for expert 5")
        ));
        source.shard.set_len(len - 1).unwrap();
        assert!(matches!(
            source.read_router(0),
            Err(EngError::Checkpoint(message)) if message.contains("shard length changed")
        ));
    }

    #[test]
    fn selected_experts_read_packed_regions_into_aligned_compact_staging() {
        use std::io::Write;

        let mut shard = tempfile::tempfile().unwrap();
        let mut contents = vec![255; 32];
        let mut slices = |stride: usize, tag: u8| {
            let start = contents.len() as u64;
            for expert in 0..EXPERTS {
                contents.extend(std::iter::repeat_n(tag + expert as u8, stride));
            }
            ExpertRegion::Slices {
                start,
                stride: stride as u64,
            }
        };
        let mut gate_up = ProjectionRegions {
            rows: 4,
            cols: 4,
            weight: slices(3, 1),
            scale: slices(2, 10),
            amax: Some(slices(4, 20)),
            denominator: None,
        };
        let mut down = ProjectionRegions {
            rows: 4,
            cols: 2,
            weight: slices(2, 30),
            scale: slices(1, 40),
            amax: Some(slices(4, 50)),
            denominator: None,
        };
        let mut shared = |tag| {
            let start = contents.len() as u64;
            contents.extend([tag; 4]);
            Some(ExpertRegion::Shared(start..start + 4))
        };
        gate_up.denominator = shared(60);
        down.denominator = shared(70);
        shard.write_all(&contents).unwrap();
        let source = InklingExpertSource {
            shard,
            len: contents.len() as u64,
            layers: vec![[gate_up, down]],
            routers: Vec::new(),
            weights: WeightPlan::default(),
        };

        let alignment = 16_384;
        let plan = source.plan(0, &[7, 2, 3, 7], alignment).unwrap();
        assert_eq!(plan.alignment(), alignment);
        assert_eq!(plan.compact_slots(), &[2, 0, 1, 2]);
        assert_eq!(plan.read_count(), 14);
        assert_eq!(plan.read_bytes(), 56);
        assert_eq!(plan.gate_up().shape, [3, 4, 4]);
        assert_eq!(plan.down().shape, [3, 4, 2]);
        assert_eq!(plan.staging_bytes(), 7 * alignment + 4);
        let mut staging = vec![255; plan.staging_bytes() + 1];
        plan.read_into(&mut staging).unwrap();

        for (ordinal, (range, expected)) in [
            (&plan.gate_up().weight, vec![3, 3, 3, 4, 4, 4, 8, 8, 8]),
            (&plan.gate_up().scale, vec![12, 12, 13, 13, 17, 17]),
            (
                plan.gate_up().amax.as_ref().unwrap(),
                [[22; 4], [23; 4], [27; 4]].concat(),
            ),
            (plan.gate_up().denominator.as_ref().unwrap(), vec![60; 4]),
            (&plan.down().weight, vec![32, 32, 33, 33, 37, 37]),
            (&plan.down().scale, vec![42, 43, 47]),
            (
                plan.down().amax.as_ref().unwrap(),
                [[52; 4], [53; 4], [57; 4]].concat(),
            ),
            (plan.down().denominator.as_ref().unwrap(), vec![70; 4]),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(range.start, ordinal * alignment);
            assert_eq!(staging[range.clone()], expected);
            assert_eq!(staging[range.end], 255);
        }

        source.shard.set_len(source.len - 1).unwrap();
        let mut too_small = vec![255; plan.staging_bytes() - 1];
        assert!(matches!(
            plan.read_into(&mut too_small),
            Err(EngError::BadRequest(_))
        ));
        assert!(too_small.iter().all(|&byte| byte == 255));
        assert!(matches!(
            plan.read_into(&mut staging),
            Err(EngError::Checkpoint(_))
        ));
        assert!(source.plan(0, &[], alignment).is_err());
        assert!(source.plan(0, &[1], 3).is_err());
        assert!(source.plan(1, &[1], alignment).is_err());
        assert!(source.plan(0, &[1], 1usize << (usize::BITS - 1)).is_err());
    }

    #[test]
    fn validate_config_checks_gate_rank_and_rejects_duplicate_keys() {
        let local_ids: Vec<usize> = (0..LAYERS).filter(|&l| is_local(l)).collect();
        let make = |loop_extra: &str, text_extra: &str| {
            format!(
                r#"{{"model_type":"{MODEL_TYPE}","architectures":["{ARCHITECTURE}"],"text_config":{{"model_type":"{TEXT_MODEL_TYPE}","num_hidden_layers":{LAYERS},"hidden_size":{HIDDEN},"intermediate_size":{INTERMEDIATE},"num_attention_heads":{QUERY_HEADS},"num_key_value_heads":{KV_HEADS},"head_dim":{HEAD_DIM},"d_rel":{D_REL},"rel_extent":{WINDOW},"swa_num_attention_heads":{QUERY_HEADS},"swa_num_key_value_heads":{KV_HEADS},"swa_head_dim":{HEAD_DIM},"sliding_window_size":{WINDOW},"sconv_kernel_size":{CONV_TAPS},"n_routed_experts":{EXPERTS},"num_experts_per_tok":{TOP_K},"q_bias":false,"o_bias":false,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,"rms_norm_eps":1e-6,"use_value_norm_no_gamma":true,"qk_l2_clip_threshold":22.627417,"rel_l2_clip_threshold":8.0,"final_logit_softcapping":30.0,"attn_res_normalize_values":true,"vocab_size":201024,"unpadded_vocab_size":{UNPADDED_VOCAB},"model_max_length":{MAX_CONTEXT},"local_layer_ids":{local_ids:?},"n_layers_per_attn_res_block":6,"n_shared_experts":0,"mlp_gate_softcap":{GATE_CAP},"mlp_up_softcap":{UP_CAP},"route_scale":{ROUTE_SCALE},"use_gate_bias":true,{text_extra}"loop_config":{{"core_start":{CORE_START},"core_end":{CORE_END},"num_passes":{PASSES},"is_varloop":false{loop_extra}}}}},"quantization_config":{{"quant_method":"modelopt","quant_algo":"NVFP4"}}}}"#
            )
        };
        assert!(validate_config(make(r#","gate_rank":64"#, "").as_bytes()).is_ok());
        for (loop_extra, text_extra, needle) in [
            ("", "", "expected the fixed three-pass Mini loop"),
            (
                r#","gate_rank":32"#,
                "",
                "expected the fixed three-pass Mini loop",
            ),
            (
                r#","gate_rank":32,"gate_rank":64"#,
                "",
                r#"duplicate JSON member "gate_rank""#,
            ),
            (
                r#","gate_rank":64"#,
                r#""hidden_size":1,"#,
                r#"duplicate JSON member "hidden_size""#,
            ),
        ] {
            let err = validate_config(make(loop_extra, text_extra).as_bytes()).unwrap_err();
            assert!(
                err.describe().contains(needle),
                "expected {needle:?}, got {}",
                err.describe()
            );
        }
    }
}
