//! Bind both fixed-loop Inkling 2 Mini GGUF layouts to the Inkling text graph.

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::inkling::inkling2::switches::Switch;
use std::{
    borrow::Cow,
    collections::BTreeMap,
    fs::{self, File},
    io::BufReader,
    ops::Range,
    path::{Path, PathBuf},
};

use super::{LoopConfig, TextSpec, bad};
use crate::{
    EngError,
    expert_tier::ExpertId,
    family::{inkling::gguf_layout::Layout, mapped_file::MappedFile},
    weights::{GgufHeader, GgufType, MetaValue, dequantize_into, project_f32_rows},
};

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use super::{
    cpu_weights::Projection,
    cuda_projection::{
        DenseUpload, expert_layer_order, expert_mib_budget, expert_residency_budget,
        gguf::{
            ExpertLayer, ExpertStack, ExpertView, GgufCuda, GgufDenseUpload, attention, can_repack,
        },
    },
};

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::kernels::cuda::resident::dense_gemv::DenseDtype;

mod cassette;
mod host_cache;

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod device_route;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod ram;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod streaming;

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(super) struct CudaConfig {
    pub(super) attention: attention::Config,
    pub(super) draft_target: bool,
}

const HEADER_LIMIT: u64 = 32 * 1024 * 1024;

pub(crate) fn gguf_path(path: &Path) -> Result<Option<PathBuf>, EngError> {
    if path.extension().is_some_and(|ext| ext == "gguf") && !path.is_dir() {
        return Ok(Some(path.to_path_buf()));
    }
    if path.join("model.safetensors.index.json").is_file() {
        return Ok(None);
    }
    let entries =
        fs::read_dir(path).map_err(|error| bad(format!("scan model directory: {error}")))?;
    let mut text = None;
    for entry in entries {
        let entry = entry.map_err(|error| bad(format!("read model directory: {error}")))?;
        let file = entry.path();
        if !file.extension().is_some_and(|ext| ext == "gguf") {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("mmproj") || name.starts_with("dspark-") {
            continue;
        }
        if text.replace(file).is_some() {
            return Err(bad(
                "multiple Inkling GGUFs in model_dir; name the GGUF file explicitly",
            ));
        }
    }
    Ok(text)
}

pub(super) struct Metadata<'a>(&'a GgufHeader);

impl<'a> Metadata<'a> {
    pub(super) fn new(header: &'a GgufHeader) -> Self {
        Self(header)
    }

    pub(super) fn integer(&self, key: &str) -> Result<u64, EngError> {
        match self.0.meta(key) {
            Some(MetaValue::U32(value)) => Ok(u64::from(*value)),
            Some(MetaValue::U64(value)) => Ok(*value),
            _ => Err(bad(format!("GGUF is missing integer {key}"))),
        }
    }

    pub(super) fn float(&self, key: &str) -> Result<f32, EngError> {
        self.0
            .meta_f32(key)
            .filter(|value| value.is_finite())
            .ok_or_else(|| bad(format!("GGUF is missing finite {key}")))
    }
}

fn layout(header: &GgufHeader) -> Result<Layout, EngError> {
    match Layout::from_header(header) {
        Some(layout) if !header.split().is_some_and(|split| split.count > 1) => Ok(layout),
        _ => Err(bad("expected a single-file Inkling 2 Mini loop GGUF")),
    }
}

fn text_spec(header: &GgufHeader, layout: Layout) -> Result<TextSpec, EngError> {
    let meta = Metadata::new(header);
    let arch = layout.architecture();
    let int = |key| meta.integer(&format!("{arch}.{key}"));
    let [start, end, count] = layout.loop_keys();
    let core_start = int(start)? as usize;
    let core_end = int(end)? as usize;
    let num_passes = int(count)? as usize;
    let blocks = int("block_count")? as usize;
    let added = core_end
        .checked_sub(core_start)
        .and_then(|width| width.checked_mul(num_passes.saturating_sub(1)))
        .ok_or_else(|| bad("invalid GGUF loop geometry"))?;
    let repeated = match layout {
        Layout::Mainline => Some(blocks),
        Layout::Fork => blocks.checked_sub(added),
    }
    .ok_or_else(|| bad("invalid GGUF loop geometry"))?;
    if repeated != 24 || repeated.checked_add(added) != Some(48) {
        return Err(bad(
            "expected 24 stored layers and 48 visits in the Mini GGUF",
        ));
    }
    let u32_int =
        |key| u32::try_from(int(key)?).map_err(|_| bad(format!("GGUF {key} overflows u32")));
    let spec = TextSpec {
        model_type: "inkling2_loop_text".into(),
        model_max_length: u32_int("context_length")?,
        hidden_size: int("embedding_length")?,
        num_hidden_layers: repeated,
        vocab_size: int("vocab_size")?,
        unpadded_vocab_size: int("vocab_size_unpadded")?,
        num_attention_heads: 24,
        num_key_value_heads: 8,
        head_dim: int("attention.key_length")?,
        swa_num_attention_heads: 24,
        swa_num_key_value_heads: 8,
        swa_head_dim: int("attention.key_length_swa")?,
        sliding_window_size: u32_int("attention.sliding_window")?,
        local_layer_ids: (0..repeated)
            .filter(|layer| {
                header
                    .tensor(&format!("blk.{layer}.attn_norm.weight"))
                    .is_some()
            })
            .collect(),
        n_layers_per_attn_res_block: int("attn_res.block_size")? as usize,
        n_routed_experts: int("expert_count")?,
        num_experts_per_tok: int("expert_used_count")?,
        n_shared_experts: 0,
        intermediate_size: int("expert_feed_forward_length")?,
        core: LoopConfig {
            core_start,
            core_end,
            num_passes,
            gate_rank: int("loop.gate_rank")?,
            is_varloop: false,
        },
    };
    spec.validate()?;
    if int("rope.dimension_count")? != 0
        || int("attention.value_length")? != spec.head_dim
        || int("attention.value_length_swa")? != spec.swa_head_dim
    {
        return Err(bad("unsupported GGUF attention dimensions"));
    }
    Ok(spec)
}

#[derive(Clone, Copy)]
enum VectorOrder {
    Stored,
    Transpose,
    ConvTaps,
}

struct Tensor {
    kind: GgufType,
    bytes: Range<usize>,
    columns: usize,
    rows: usize,
    planes: usize,
    vector_order: VectorOrder,
    decoded: Option<Box<[f32]>>,
}

type Tensors = BTreeMap<String, Tensor>;

/// A native F32 tensor assembled at map time from whole rows of other tensors,
/// for weights the GGUF layout stores split.
struct Gather {
    native: String,
    rows: Vec<Range<usize>>,
}

struct Bindings<'a> {
    header: &'a GgufHeader,
    layout: Layout,
    tensors: Tensors,
    gathers: Vec<Gather>,
}

impl Bindings<'_> {
    fn bind(&mut self, native: String, gguf: &str, dims: &[u64]) -> Result<(), EngError> {
        let tensor = self
            .header
            .tensor(gguf)
            .ok_or_else(|| bad(format!("GGUF is missing {gguf}")))?;
        if tensor.dims() != dims {
            return Err(bad(format!(
                "GGUF tensor {gguf} has shape {:?}, expected {dims:?}",
                tensor.dims()
            )));
        }
        // An empty decode checks whether the backend supports this block type.
        dequantize_into(tensor.ggml_type(), &[], &mut [])?;
        let bytes = tensor.abs_range();
        self.tensors.insert(
            native,
            Tensor {
                kind: tensor.ggml_type(),
                bytes: bytes.start as usize..bytes.end as usize,
                columns: dims[0] as usize,
                rows: dims.get(1).copied().unwrap_or(1) as usize,
                planes: dims.get(2).copied().unwrap_or(1) as usize,
                vector_order: VectorOrder::Stored,
                decoded: None,
            },
        );
        Ok(())
    }

    fn reorder(&mut self, native: &str, order: VectorOrder) {
        self.tensors
            .get_mut(native)
            .expect("new binding")
            .vector_order = order;
    }

    fn globals(&mut self, spec: &TextSpec) -> Result<(), EngError> {
        let hidden = spec.hidden_size;
        let vocab = spec.vocab_size;
        for (native, gguf, dims) in [
            ("embed.weight", "token_embd.weight", &[hidden, vocab][..]),
            ("unembed.weight", "output.weight", &[hidden, vocab]),
            ("embed_norm.weight", "token_embd_norm.weight", &[hidden]),
            ("norm.weight", "output_norm.weight", &[hidden]),
            (
                "attn_res.output_query",
                "output_res_query.weight",
                &[hidden],
            ),
        ] {
            self.bind(format!("model.llm.{native}"), gguf, dims)?;
        }
        self.loop_queries(spec)
    }

    /// Assemble the two cross-pass query tensors, one row per core layer and stream. One tensor
    /// holds the query and MLP rows, and the other holds the key and value rows.
    fn loop_queries(&mut self, spec: &TextSpec) -> Result<(), EngError> {
        let hidden = spec.hidden_size as usize;
        let (core_start, core_end) = (spec.core.core_start, spec.core.core_end);
        let row_bytes = hidden * size_of::<f32>();
        let query_rows = self.layout.loop_query_rows(core_end - core_start) as u64;
        for (native, streams) in [
            ("middle_cycle_cross_pass_queries", [0, 3]),
            ("middle_cycle_cross_pass_kv_queries", [1, 2]),
        ] {
            let mut rows = Vec::with_capacity(2 * (core_end - core_start));
            for layer in core_start..core_end {
                for stream in streams {
                    let (name, row) = self.layout.loop_query(layer, core_start, stream);
                    let tensor = self
                        .header
                        .tensor(&name)
                        .ok_or_else(|| bad(format!("GGUF is missing {name}")))?;
                    let dims = tensor.dims();
                    if tensor.ggml_type() != GgufType::F32 || dims != [hidden as u64, query_rows] {
                        return Err(bad(format!(
                            "GGUF loop query {name} must be F32 with shape [{hidden}, {query_rows}]"
                        )));
                    }
                    let start = tensor.abs_range().start as usize + row * row_bytes;
                    rows.push(start..start + row_bytes);
                }
            }
            self.tensors.insert(
                format!("model.llm.{native}"),
                Tensor {
                    kind: GgufType::F32,
                    bytes: 0..0,
                    columns: hidden,
                    rows: rows.len(),
                    planes: 1,
                    vector_order: VectorOrder::Stored,
                    decoded: None,
                },
            );
            self.gathers.push(Gather {
                native: format!("model.llm.{native}"),
                rows,
            });
        }
        Ok(())
    }

    fn attention(
        &mut self,
        spec: &TextSpec,
        layer: usize,
        local: bool,
        taps: u64,
        rel: [u64; 2],
    ) -> Result<(), EngError> {
        let hidden = spec.hidden_size;
        let (query, kv, width) = if local {
            (
                spec.swa_num_attention_heads,
                spec.swa_num_key_value_heads,
                spec.swa_head_dim,
            )
        } else {
            (
                spec.num_attention_heads,
                spec.num_key_value_heads,
                spec.head_dim,
            )
        };
        let [rel_dim, extent] = rel;
        let native = format!("model.llm.layers.{layer}");
        let gguf = format!("blk.{layer}");
        for (name, source, dims) in [
            (
                "wq_du.weight",
                "attn_q.weight",
                &[hidden, query * width][..],
            ),
            ("wk_dv.weight", "attn_k.weight", &[hidden, kv * width]),
            ("wv_dv.weight", "attn_v.weight", &[hidden, kv * width]),
            (
                "wo_ud.weight",
                "attn_output.weight",
                &[query * width, hidden],
            ),
            (
                "wr_du.weight",
                "attn_rel.weight",
                &[hidden, query * rel_dim],
            ),
            (
                "gate_attn.weight",
                "attn_gate.weight",
                &[hidden, query * width],
            ),
            (
                "attn_sink_proj.weight",
                "attn_sink_proj.weight",
                &[hidden, query],
            ),
            ("q_l2_clip.scale", "attn_q_clip.weight", &[width, query]),
            (
                "rel_l2_clip.scale",
                "attn_rel_clip.weight",
                &[rel_dim, query],
            ),
            (
                "rel_logits_proj.proj",
                "attn_rel_bias.weight",
                &[rel_dim, extent],
            ),
        ] {
            self.bind(
                format!("{native}.attn.{name}"),
                &format!("{gguf}.{source}"),
                dims,
            )?;
        }
        self.reorder(
            &format!("{native}.attn.rel_logits_proj.proj"),
            VectorOrder::Transpose,
        );
        for plane in ["k", "v"] {
            let conv = format!("{native}.attn.{plane}_sconv");
            let name = if local {
                format!("{conv}.weight")
            } else {
                format!("{conv}.static_w")
            };
            self.bind(
                name.clone(),
                &format!("{gguf}.attn_{plane}_conv.weight"),
                &[taps, kv * width],
            )?;
            if !local {
                self.reorder(&name, VectorOrder::ConvTaps);
                self.bind(
                    format!("{conv}.weight_proj"),
                    &format!("{gguf}.attn_{plane}_conv_proj.weight"),
                    &[hidden, taps * kv],
                )?;
            }
        }
        if local {
            self.bind(
                format!("{native}.attn_norm.weight"),
                &format!("{gguf}.attn_norm.weight"),
                &[hidden],
            )?;
        } else {
            for plane in ["q", "k", "v"] {
                self.bind(
                    format!("{native}.{plane}_input_norm.weight"),
                    &format!("{gguf}.attn_{plane}_inp_norm.weight"),
                    &[hidden],
                )?;
            }
        }
        if layer > 0 {
            let dims = if local { vec![hidden] } else { vec![hidden, 3] };
            self.bind(
                format!("model.llm.attn_res.attn_queries.{}", layer - 1),
                &format!("{gguf}.attn_res_query.weight"),
                &dims,
            )?;
        }
        Ok(())
    }

    fn feed_forward(&mut self, spec: &TextSpec, layer: usize, taps: u64) -> Result<(), EngError> {
        let hidden = spec.hidden_size;
        let experts = spec.n_routed_experts;
        let intermediate = spec.intermediate_size;
        let native = format!("model.llm.layers.{layer}");
        let gguf = format!("blk.{layer}");
        for (name, source, dims) in [
            (
                "mlp.gate.weight",
                "ffn_gate_inp.weight",
                &[hidden, experts][..],
            ),
            ("mlp.gate.bias", "exp_probs_b.bias", &[experts]),
            ("mlp_norm.weight", "ffn_norm.weight", &[hidden]),
            (
                "attn_sconv.weight",
                "attn_post_conv.weight",
                &[taps, hidden],
            ),
            ("mlp_sconv.weight", "ffn_post_conv.weight", &[taps, hidden]),
            (
                "mlp.experts.w13_weight",
                "ffn_gate_up_exps.weight",
                &[hidden, 2 * intermediate, experts],
            ),
            (
                "mlp.experts.w2_weight",
                "ffn_down_exps.weight",
                &[intermediate, hidden, experts],
            ),
        ] {
            self.bind(
                format!("{native}.{name}"),
                &format!("{gguf}.{source}"),
                dims,
            )?;
        }
        for (name, stack) in [
            ("w13_weight", "ffn_gate_up_exps"),
            ("w2_weight", "ffn_down_exps"),
        ] {
            let scale = format!("{gguf}.{stack}.scale");
            if let Some(tensor) = self.header.tensor(&scale) {
                if tensor.ggml_type() != GgufType::F32 {
                    return Err(bad(format!("GGUF expert scale {scale} must be F32")));
                }
                self.bind(
                    format!("{native}.mlp.experts.{name}_scale"),
                    &scale,
                    &[experts],
                )?;
            }
        }
        self.bind(
            format!("model.llm.attn_res.mlp_queries.{layer}"),
            &format!("{gguf}.ffn_res_query.weight"),
            &[hidden],
        )?;
        Ok(())
    }

    fn controllers(&mut self, spec: &TextSpec, layer: usize) -> Result<(), EngError> {
        let hidden = spec.hidden_size;
        let rank = spec.core.gate_rank;
        for (stream, role) in ["attn", "k", "v", "mlp"].into_iter().enumerate() {
            let source = self.layout.controller_stream(stream);
            for (part, dims) in [
                ("down", [2 * hidden, rank]),
                ("gain", [rank, hidden]),
                ("forget", [rank, hidden]),
            ] {
                self.bind(
                    format!("model.llm.layers.{layer}.controllers.{role}.{part}_weight"),
                    &format!("blk.{layer}.loop_{source}_{part}.weight"),
                    &dims,
                )?;
            }
        }
        Ok(())
    }
}

pub(crate) struct GgufPlan {
    pub(crate) header: GgufHeader,
    pub(crate) layout: Layout,
    pub(crate) spec: TextSpec,
    tensors: Tensors,
    gathers: Vec<Gather>,
}

impl GgufPlan {
    pub(crate) fn open(path: &Path) -> Result<Self, EngError> {
        crate::storage_guard::require_local(path, "model weights")?;
        let file = File::open(path).map_err(|error| bad(format!("open GGUF: {error}")))?;
        let len = file
            .metadata()
            .map_err(|error| bad(format!("stat GGUF: {error}")))?
            .len();
        let header = GgufHeader::parse(&mut BufReader::new(file), len, HEADER_LIMIT)?;
        let layout = layout(&header)?;
        let spec = text_spec(&header, layout)?;
        let meta = Metadata::new(&header);
        let arch = layout.architecture();
        let taps = meta.integer(&format!("{arch}.shortconv.l_cache"))?;
        let rel = [
            meta.integer(&format!("{arch}.attention.relative_length"))?,
            meta.integer(&format!("{arch}.attention.relative_extent"))?,
        ];
        // These dimensions bound all shape products in the text binder.
        if spec.hidden_size != 2304
            || spec.intermediate_size != 1152
            || spec.core.gate_rank != 64
            || spec.head_dim != 128
            || spec.swa_head_dim != 128
            || spec.n_routed_experts != 128
            || spec.vocab_size != 201_024
            || spec.unpadded_vocab_size != 200_058
            || taps != 4
            || rel != [16, 1024]
        {
            return Err(bad(
                "GGUF geometry differs from the Inkling 2 Mini text backbone",
            ));
        }
        let mut bind = Bindings {
            header: &header,
            layout,
            tensors: BTreeMap::new(),
            gathers: Vec::new(),
        };
        bind.globals(&spec)?;
        for layer in 0..spec.stored_layers() {
            let local = spec.local_layer_ids.contains(&layer);
            bind.attention(&spec, layer, local, taps, rel)?;
            bind.feed_forward(&spec, layer, taps)?;
            if (spec.core.core_start..spec.core.core_end).contains(&layer) {
                bind.controllers(&spec, layer)?;
            }
        }
        let Bindings {
            tensors, gathers, ..
        } = bind;
        Ok(Self {
            header,
            layout,
            spec,
            tensors,
            gathers,
        })
    }

    pub(super) fn map(self, path: &Path) -> Result<(TextSpec, GgufTextWeights), EngError> {
        let mapping = MappedFile::open(path, self.header.file_len())
            .map_err(|error| bad(format!("map GGUF: {error}")))?;
        let mut tensors = self.tensors;
        for gather in self.gathers {
            let mut values = Vec::new();
            for range in gather.rows {
                let bytes = mapping
                    .as_ref()
                    .get(range)
                    .ok_or_else(|| bad(format!("{} escapes the mapping", gather.native)))?;
                values.extend(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| f32::from_le_bytes(*word)),
                );
            }
            tensors
                .get_mut(&gather.native)
                .expect("gathered tensor is bound")
                .decoded = Some(values.into_boxed_slice());
        }
        let mut weights = GgufTextWeights {
            mapping,
            tensors,
            arch: self.layout.architecture(),
            expert_count: self.spec.n_routed_experts as usize,
            cassette_overrides: BTreeMap::new(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            cuda: None,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            ram: None,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            cold_nvme_backing: true,
        };
        if std::env::var("FIFI_INKLING_GGUF_CACHE_HOST_WEIGHTS").as_deref() == Ok("1") {
            let (tensors, bytes) = host_cache::populate(&mut weights)?;
            if tensors != 0 {
                eprintln!("Inkling GGUF cached host weight rows: {tensors} tensors, {bytes} bytes");
            }
        }
        Ok((self.spec, weights))
    }
}

pub(super) struct GgufTextWeights {
    mapping: MappedFile,
    tensors: Tensors,
    arch: &'static str,
    expert_count: usize,
    cassette_overrides: BTreeMap<(u32, usize, usize), Vec<u8>>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    cuda: Option<GgufCuda>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    ram: Option<ram::RamExperts>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    cold_nvme_backing: bool,
}

impl GgufTextWeights {
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn enable_cuda_draft_head(&mut self, cap: f32) -> Result<(), EngError> {
        self.cuda
            .as_mut()
            .ok_or_else(|| bad("CUDA draft head requires resident GGUF projections"))?
            .enable_draft_head(cap)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn draft_greedy(
        &self,
        rows: [&[f32]; 2],
        vocab: usize,
        cap: f32,
    ) -> Result<Option<u32>, EngError> {
        self.cuda
            .as_ref()
            .map_or(Ok(None), |cuda| cuda.draft_greedy(rows, vocab, cap))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn cuda_context(&self) -> Option<&crate::kernels::cuda::CudaContext> {
        self.cuda.as_ref().map(GgufCuda::context)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn enable_cuda(
        &mut self,
        spec: &TextSpec,
        eps: f32,
        host_reserve: u64,
        CudaConfig {
            attention,
            draft_target,
        }: CudaConfig,
    ) -> Result<(), EngError> {
        let resident_attention = if Switch::ResidentAttention.on() {
            Some(attention)
        } else {
            None
        };
        let packed = Switch::PackedGguf.on();
        let group_projections = Switch::GroupProjections.on();
        let mut uploads = Vec::new();
        for (name, tensor) in &self.tensors {
            let dtype = if group_projections
                && tensor.kind == GgufType::F32
                && (name.ends_with(".mlp.gate.weight") || name.contains(".controllers."))
            {
                Some(DenseDtype::F32)
            } else {
                dense_dtype(tensor.kind, packed)
            };
            let Some(dtype) = dtype else {
                continue;
            };
            if tensor.planes != 1
                || tensor.rows == 1
                || tensor.bytes.is_empty()
                || name == "model.llm.embed.weight"
                || !matches!(tensor.vector_order, VectorOrder::Stored)
            {
                continue;
            }
            let rows = if name == super::OUTPUT_HEAD {
                spec.unpadded_vocab_size as usize
            } else {
                tensor.rows
            };
            let (_, payload) = self.tensor(name)?;
            let row_bytes = payload.len() / tensor.rows;
            uploads.push(GgufDenseUpload {
                matrix: DenseUpload {
                    name,
                    codes: &payload[..rows * row_bytes],
                    shape: [rows, tensor.columns],
                },
                dtype,
            });
        }
        let ram_limit = ram::requested_limit()?;
        let reuse = Switch::CacheExperts.on();
        let tiered = reuse || ram_limit.is_some_and(|limit| limit > 0);
        let budget =
            if tiered && std::env::var_os("FIFI_INKLING_CUDA_RESIDENT_EXPERT_MIB").is_none() {
                u64::MAX
            } else {
                expert_residency_budget()?
            };
        let direct = Switch::DirectResident.on();
        let cache_reserve = if packed && reuse {
            expert_mib_budget("FIFI_INKLING_CUDA_EXPERT_CACHE_RESERVE_MIB")?
        } else {
            Some(0)
        };
        let layers = self.expert_layers(spec, budget, direct, packed)?;
        let stream = packed || tiered || Switch::StreamExperts.on();
        let resident_attention = match resident_attention {
            Some(config) if packed => attention::Plan::new(self, spec, config)?,
            Some(_) => {
                eprintln!("Inkling CUDA relative attention requires packed GGUF weights");
                None
            }
            None => None,
        };
        let mut cuda = GgufCuda::load(
            uploads,
            spec,
            layers,
            &self.mapping,
            super::cuda_projection::gguf::Options {
                direct,
                packed,
                group_projections,
                stream,
                budget,
                cache_reserve,
                resident_attention,
                allow_device_routing: !draft_target,
                context_limit: attention.context,
            },
        )?;
        if reuse {
            // Keep geometry even for currently resident layers: KV growth can evict them.
            let layout = ram::expert_stacks(self, &cuda, spec)?
                .into_iter()
                .map(|stack| (stack.layer as u32, stack.ranges(0).map(|part| part.len())))
                .collect();
            cuda.enable_cache(layout, spec, budget)?;
        }
        (self.ram, self.cold_nvme_backing) =
            ram::RamExperts::plan(self, &cuda, spec, eps, ram_limit, host_reserve)?;
        self.cuda = Some(cuda);
        Ok(())
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn cuda(&self) -> Option<&GgufCuda> {
        self.cuda.as_ref()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn resident_attention(
        &self,
    ) -> Option<(
        &crate::kernels::cuda::CudaContext,
        &attention::ResidentAttention,
    )> {
        self.cuda.as_ref()?.resident_attention()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn relative_attention_projection(
        &self,
        name: &str,
        shape: [usize; 2],
    ) -> Result<Option<attention::OutputProjection<'_>>, EngError> {
        match &self.cuda {
            Some(cuda) => cuda.relative_attention_projection(name, shape),
            None => Ok(None),
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn predict_experts(&self, layer: usize, hidden: impl FnOnce() -> Vec<f32>) {
        if let Some(ram) = &self.ram {
            ram.predict(layer, hidden, &self.mapping, |id| {
                self.cuda
                    .as_ref()
                    .is_some_and(|cuda| cuda.cached(layer, id))
            });
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn expert_layers(
        &self,
        spec: &TextSpec,
        budget: u64,
        direct: bool,
        packed: bool,
    ) -> Result<Vec<ExpertLayer<'_>>, EngError> {
        let mut layers = Vec::new();
        let mut remaining = budget;
        for layer in expert_layer_order(spec) {
            if remaining == 0 {
                break;
            }
            let prefix = format!("model.llm.layers.{layer}.mlp.experts");
            let (gate, gate_bytes) = self.tensor(&format!("{prefix}.w13_weight"))?;
            let (down, down_bytes) = self.tensor(&format!("{prefix}.w2_weight"))?;
            let bytes = (gate_bytes.len() + down_bytes.len()) as u64;
            let supported = if packed {
                DenseDtype::from_gguf(gate.kind).is_some()
                    && DenseDtype::from_gguf(down.kind).is_some()
            } else {
                gate.kind == GgufType::Nvfp4 && down.kind == GgufType::Nvfp4
            };
            if !supported || (!packed && bytes > remaining) {
                continue;
            }
            if !packed && !direct && (!can_repack(gate_bytes) || !can_repack(down_bytes)) {
                continue;
            }
            let stack = |t: &Tensor, bytes, suffix| -> Result<ExpertStack<'_>, EngError> {
                let tensor_scales = self.scale_bytes(&format!("{prefix}.{suffix}"))?;
                Ok(ExpertStack {
                    bytes,
                    file_range: t.bytes.clone(),
                    tensor_scales,
                    shape: [t.rows as u32, t.columns as u32],
                })
            };
            layers.push(ExpertLayer {
                layer: layer as u32,
                parts: [
                    stack(gate, gate_bytes, "w13_weight")?,
                    stack(down, down_bytes, "w2_weight")?,
                ],
            });
            if !packed {
                remaining -= bytes;
            }
        }
        Ok(layers)
    }

    fn tensor(&self, name: &str) -> Result<(&Tensor, &[u8]), EngError> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("no GGUF binding for {name}")))?;
        let bytes = self
            .mapping
            .as_ref()
            .get(tensor.bytes.clone())
            .ok_or_else(|| bad(format!("GGUF tensor {name} escapes the mapping")))?;
        Ok((tensor, bytes))
    }

    /// The embedding table and its bytes for a device gather that reads it as stored.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn gathered_embedding(&self) -> Result<Option<(&Tensor, &[u8])>, EngError> {
        use crate::kernels::cuda::resident::embed::EmbedTable;
        let (t, bytes) = self.tensor("model.llm.embed.weight")?;
        let stored = t.planes == 1 && matches!(t.vector_order, VectorOrder::Stored);
        Ok((stored && EmbedTable::gathers(t.kind)).then_some((t, bytes)))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn resident_embedding_bytes(
        &self,
        h: usize,
        rows: usize,
    ) -> Result<Option<usize>, EngError> {
        Ok(self
            .gathered_embedding()?
            .filter(|(t, _)| t.columns == h && t.rows == rows)
            .map(|(_, bytes)| bytes.len()))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn resident_embedding(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
    ) -> Result<Option<crate::kernels::cuda::resident::embed::EmbedTable>, EngError> {
        use crate::kernels::cuda::resident::embed::EmbedTable;
        let Some((t, bytes)) = self.gathered_embedding()? else {
            return Ok(None);
        };
        // Leave the normal device reserve intact even during lazy admission.
        if !crate::family::step::tail::embedding_fits(ctx, bytes.len() as u64, 0)? {
            return Ok(None);
        }
        let shape = (t.kind, t.rows, t.columns);
        EmbedTable::upload(ctx, "model.llm.embed.weight", shape, bytes).map(Some)
    }

    pub(super) fn vec(&self, name: &str, len: usize) -> Result<Cow<'_, [f32]>, EngError> {
        let (tensor, bytes) = self.tensor(name)?;
        if tensor.columns * tensor.rows != len || tensor.planes != 1 {
            return Err(bad(format!("GGUF vector {name} has the wrong length")));
        }
        if let Some(values) = tensor.decoded.as_deref() {
            return Ok(Cow::Borrowed(values));
        }
        host_cache::decode_vec(tensor, bytes).map(Cow::Owned)
    }

    pub(super) fn row(
        &self,
        name: &str,
        row: usize,
        cols: usize,
    ) -> Result<Cow<'_, [f32]>, EngError> {
        let (tensor, bytes) = self.tensor(name)?;
        if tensor.columns != cols || row >= tensor.rows || tensor.planes != 1 {
            return Err(bad(format!("GGUF row {row} escapes {name}")));
        }
        if matches!(tensor.vector_order, VectorOrder::Stored)
            && let Some(values) = tensor.decoded.as_deref()
        {
            return Ok(Cow::Borrowed(&values[row * cols..][..cols]));
        }
        let stride = bytes.len() / tensor.rows;
        let mut values = vec![0.0; cols];
        dequantize_into(tensor.kind, &bytes[row * stride..][..stride], &mut values)?;
        Ok(Cow::Owned(values))
    }

    pub(super) fn project(&self, name: &str, x: &[f32], rows: usize) -> Result<Vec<f32>, EngError> {
        let (tensor, bytes) = self.tensor(name)?;
        if tensor.columns != x.len() || rows > tensor.rows || tensor.planes != 1 {
            return Err(bad(format!("bad GGUF projection shape for {name}")));
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(cuda) = &self.cuda
            && let Some(output) = cuda.project(name, rows, x)
        {
            return output;
        }
        project_rows(tensor, bytes, x, rows)
    }

    /// This is `project` with the sum of each row in f64 over the same f32 values. The function is
    /// the router's decision reference of the numerical trace, for the test builds only.
    #[cfg(test)]
    pub(super) fn project_f64(
        &self,
        name: &str,
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<f64>, EngError> {
        let (tensor, bytes) = self.tensor(name)?;
        if tensor.columns != x.len() || rows > tensor.rows || tensor.planes != 1 {
            return Err(bad(format!("bad GGUF projection shape for {name}")));
        }
        project_rows_f64(tensor, bytes, x, rows)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn attention_projections<const N: usize>(
        &self,
        inputs: [&[f32]; 3],
        requests: [Option<Projection<'_>>; N],
    ) -> Option<Result<[Vec<f32>; N], EngError>> {
        self.cuda.as_ref()?.attention_projections(inputs, requests)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn attention_projections_rows<const N: usize>(
        &self,
        inputs: &[[&[f32]; 3]],
        requests: [Option<Projection<'_>>; N],
        allow_q8_row_reuse: bool,
    ) -> Result<Option<Vec<[Vec<f32>; N]>>, EngError> {
        self.cuda.as_ref().map_or(Ok(None), |cuda| {
            cuda.attention_projections_rows(inputs, requests, allow_q8_row_reuse)
        })
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn prefill_projection(
        &self,
        widths: [usize; 3],
        requests: [Option<Projection<'_>>; 8],
    ) -> Result<Option<super::cuda_projection::gguf::PrefillProjection<'_>>, EngError> {
        self.cuda
            .as_ref()
            .map_or(Ok(None), |cuda| cuda.prefill_projection(widths, requests))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn controller(
        &self,
        names: [&str; 3],
        x: &[f32],
        shape: [usize; 2],
    ) -> Option<Result<[Vec<f32>; 2], EngError>> {
        self.cuda.as_ref()?.controller(names, x, shape)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn batch_controller(
        &self,
        names: [&str; 3],
        shape: [usize; 2],
        rows: usize,
        allow_cold: bool,
    ) -> Result<Option<super::cuda_projection::gguf::BatchController<'_>>, EngError> {
        self.cuda.as_ref().map_or(Ok(None), |cuda| {
            cuda.batch_controller(names, shape, rows, || {
                if !allow_cold {
                    return Ok(None);
                }
                let [rank, hidden] = shape;
                let mut payload = [&[][..]; 3];
                let shapes = [[rank, 2 * hidden], [hidden, rank], [hidden, rank]];
                for ((name, [expected_rows, expected_cols]), dst) in
                    names.into_iter().zip(shapes).zip(&mut payload)
                {
                    let (tensor, bytes) = self.tensor(name)?;
                    if tensor.kind != GgufType::F32
                        || tensor.planes != 1
                        || [tensor.rows, tensor.columns] != [expected_rows, expected_cols]
                    {
                        return Ok(None);
                    }
                    *dst = bytes;
                }
                Ok(Some(payload))
            })
        })
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn stages_prefill_controllers(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.stages_prefill_controllers())
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn attention_controllers(
        &self,
        names: [[&str; 3]; 3],
        shape: [usize; 2],
        rows: usize,
    ) -> Result<Option<super::cuda_projection::gguf::AttentionControllers<'_>>, EngError> {
        self.cuda.as_ref().map_or(Ok(None), |cuda| {
            cuda.attention_controllers(names, shape, rows)
        })
    }

    pub(super) fn expert(&self, name: &str, id: ExpertId, x: &[f32]) -> Result<Vec<f32>, EngError> {
        let (tensor, bytes) = self.tensor(name)?;
        let index = id.expert as usize;
        if index >= tensor.planes || tensor.columns != x.len() {
            return Err(bad(format!("bad GGUF expert {index} shape for {name}")));
        }
        let plane = bytes.len() / tensor.planes;
        let gate_up = name.ends_with(".w13_weight");
        let part = usize::from(!gate_up);
        let payload = self
            .cassette_overrides
            .get(&(id.layer, part, index))
            .map(Vec::as_slice)
            .unwrap_or(&bytes[index * plane..][..plane]);
        let factor = expert_scale(self.scale_bytes(name)?, index)?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let cuda_output = self.cuda.as_ref().and_then(|cuda| {
            cuda.expert(
                &ExpertView {
                    id,
                    part,
                    kind: tensor.kind,
                    shape: [tensor.rows, tensor.columns],
                    bytes: payload,
                    factor,
                },
                x,
            )
        });
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let mut output = match cuda_output {
            Some(output) => output?,
            None => self.expert_project(tensor, payload, factor, x)?,
        };
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let mut output = self.expert_project(tensor, payload, factor, x)?;
        if gate_up {
            let mid = output.len() / 2;
            output = (0..mid)
                .flat_map(|row| [output[row], output[row + mid]])
                .collect();
        }
        Ok(output)
    }
    fn scale_bytes(&self, name: &str) -> Result<Option<&[u8]>, EngError> {
        let key = format!("{name}_scale");
        self.tensors
            .get(&key)
            .map(|_| self.tensor(&key).map(|(_, raw)| raw))
            .transpose()
    }

    /// Per-expert tensor scales for `[w13_weight, w2_weight]` of one MLP prefix.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(in crate::family::inkling::inkling2) fn layer_expert_scales(
        &self,
        prefix: &str,
        experts: usize,
    ) -> Result<[Vec<f32>; 2], EngError> {
        let load = |suffix: &str| -> Result<Vec<f32>, EngError> {
            let name = format!("{prefix}.experts.{suffix}");
            let raw = self.scale_bytes(&name)?;
            (0..experts).map(|id| expert_scale(raw, id)).collect()
        };
        Ok([load("w13_weight")?, load("w2_weight")?])
    }

    fn expert_project(
        &self,
        tensor: &Tensor,
        bytes: &[u8],
        factor: f32,
        x: &[f32],
    ) -> Result<Vec<f32>, EngError> {
        let mut output = project_rows(tensor, bytes, x, tensor.rows)?;
        if factor != 1.0 {
            for value in &mut output {
                *value *= factor;
            }
        }
        Ok(output)
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn dense_dtype(kind: GgufType, packed: bool) -> Option<DenseDtype> {
    if packed || kind == GgufType::Bf16 {
        DenseDtype::from_gguf(kind)
    } else {
        None
    }
}

pub(super) fn expert_scale(scales: Option<&[u8]>, id: usize) -> Result<f32, EngError> {
    let Some(raw) = scales else { return Ok(1.0) };
    let bytes = raw
        .as_chunks::<4>()
        .0
        .get(id)
        .ok_or_else(|| bad("GGUF expert scale index is outside its tensor"))?;
    let factor = f32::from_le_bytes(*bytes);
    if !factor.is_finite() || factor < 0.0 {
        return Err(bad(
            "GGUF expert tensor scale must be finite and nonnegative",
        ));
    }
    Ok(factor)
}

fn project_rows(
    tensor: &Tensor,
    bytes: &[u8],
    x: &[f32],
    rows: usize,
) -> Result<Vec<f32>, EngError> {
    if tensor.kind == GgufType::F32 {
        return project_f32_rows(bytes, x, rows);
    }
    let stride = bytes.len() / tensor.rows;
    let mut w = vec![0.0; x.len()];
    bytes
        .chunks_exact(stride)
        .take(rows)
        .map(|row| {
            dequantize_into(tensor.kind, row, &mut w)?;
            Ok(super::cpu_forward::dot(&w, x))
        })
        .collect()
}

/// An f32 product is exact in f64, so this sum carries the rounding of the order alone.
#[cfg(test)]
fn project_rows_f64(
    tensor: &Tensor,
    bytes: &[u8],
    x: &[f32],
    rows: usize,
) -> Result<Vec<f64>, EngError> {
    let stride = bytes.len() / tensor.rows;
    let mut w = vec![0.0; x.len()];
    bytes
        .chunks_exact(stride)
        .take(rows)
        .map(|row| {
            dequantize_into(tensor.kind, row, &mut w)?;
            Ok(w.iter()
                .zip(x)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
                .sum())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{EngError, GgufHeader, HEADER_LIMIT, layout, text_spec};

    fn str_kv(key: &str, value: &str) -> Vec<u8> {
        // GGUF v3 stores string lengths as u64.
        let mut out = (key.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
        out
    }

    fn u32_kv(key: &str, value: u32) -> Vec<u8> {
        let mut out = (key.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
        out
    }

    /// The f64 projection keeps what the sequential f32 dot of the same f32 values loses: a
    /// unit beside 1e8.
    #[test]
    fn f64_projection_keeps_the_unit_the_f32_dot_loses() {
        use super::{GgufType, Tensor, VectorOrder, project_rows_f64};

        let row = [1.0f32, 1.0, 1.0];
        let x = [1e8f32, 1.0, -1e8];
        let bytes: Vec<u8> = row
            .iter()
            .chain(&[0.0f32; 3])
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let tensor = Tensor {
            kind: GgufType::F32,
            bytes: 0..bytes.len(),
            columns: 3,
            rows: 2,
            planes: 1,
            vector_order: VectorOrder::Stored,
            decoded: None,
        };
        assert_eq!(super::super::cpu_forward::dot(&row, &x), 0.0);
        assert_eq!(
            project_rows_f64(&tensor, &bytes, &x, 1).unwrap(),
            [1.0],
            "the products are exact in f64"
        );
    }

    /// A version-3 GGUF with no tensors, so the loop geometry is all it carries.
    fn header(kvs: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            out.extend_from_slice(kv);
        }
        out
    }

    /// The fork loop keys under the arch `inkling2`, with `block_count` to vary.
    fn loop_keys(block_count: u32) -> Vec<Vec<u8>> {
        [
            str_kv("general.architecture", "inkling2"),
            u32_kv("inkling2.block_count", block_count),
            u32_kv("inkling2.loop.core_start", 4),
            u32_kv("inkling2.loop.core_end", 28),
            u32_kv("inkling2.num_loops", 2),
        ]
        .into()
    }

    /// The refusal's message; panics on an accepted header or another error kind.
    fn refusal_message(kvs: &[Vec<u8>]) -> String {
        let bytes = header(kvs);
        let mut reader = bytes.as_slice();
        let parsed = GgufHeader::parse(&mut reader, bytes.len() as u64, HEADER_LIMIT);
        let parsed = parsed.expect("the header parses");
        match layout(&parsed).and_then(|layout| text_spec(&parsed, layout)) {
            Err(EngError::Checkpoint(message)) => message,
            Err(other) => panic!("refused with another kind: {other:?}"),
            Ok(_) => panic!("accepted"),
        }
    }

    #[test]
    fn a_header_without_the_loop_keys_is_refused_by_name() {
        let message = refusal_message(&[str_kv("general.architecture", "inkling2")]);
        assert!(message.contains("inkling2.loop.core_start"), "{message}");
    }

    /// The mainline loop keys under the arch `inkling2_loop`, which counts
    /// stored layers, with `block_count` to vary.
    fn mainline_loop_keys(block_count: u32) -> Vec<Vec<u8>> {
        [
            str_kv("general.architecture", "inkling2_loop"),
            u32_kv("inkling2_loop.block_count", block_count),
            u32_kv("inkling2_loop.loop.start", 6),
            u32_kv("inkling2_loop.loop.end", 18),
            u32_kv("inkling2_loop.loop.count", 3),
        ]
        .into()
    }

    #[test]
    fn another_architecture_is_refused() {
        let message = refusal_message(&[str_kv("general.architecture", "llama")]);
        assert!(message.contains("single-file Inkling 2 Mini"), "{message}");
    }

    #[test]
    fn the_mainline_layout_counts_stored_layers() {
        let message = refusal_message(&mainline_loop_keys(48));
        assert!(
            message.contains("24 stored layers and 48 visits"),
            "{message}"
        );
        let next = refusal_message(&mainline_loop_keys(24));
        assert!(next.contains("inkling2_loop.context_length"), "{next}");
    }

    #[test]
    fn the_loop_geometry_is_pinned_to_24_stored_layers_and_48_visits() {
        let message = refusal_message(&loop_keys(47));
        assert!(
            message.contains("24 stored layers and 48 visits"),
            "{message}"
        );
        let next = refusal_message(&loop_keys(48));
        assert!(next.contains("inkling2.context_length"), "{next}");
    }
}
