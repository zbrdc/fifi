//! Synthetic Flash-Next GGUF files for the tests. They contain the metadata and the tensor table of
//! the real model at full size. The files are written sparse (a tensor of 28 GB costs a hole in the
//! file). They are optionally split over several shard files in the layout of published split
//! models. Shard 1 holds the metadata and no tensors.

use std::{
    fs::File,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

use super::{
    config::{GgufConfig, NgramHash},
    tensors::{Convention, Form, Mapped, Place, Slot},
};
use crate::{
    family::recipe::{Global, Role as Wanted, SiteTensor},
    weights::{GgufLimits, GgufType, GgufWeights},
};

const ALIGN: u64 = 32;

pub(super) fn string(text: &str) -> Vec<u8> {
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    out
}

pub(super) fn kv_u32(key: &str, value: u32) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
    out
}

pub(super) fn kv_f32(key: &str, value: f32) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
    out
}

pub(super) fn kv_str(key: &str, value: &str) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&string(value));
    out
}

/// An array of unsigned 32-bit values (GGUF element type 4).
pub(super) fn kv_u32s(key: &str, values: &[u32]) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// An array of unsigned 64-bit values (GGUF element type 10).
pub(super) fn kv_u64s(key: &str, values: &[u64]) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&10u32.to_le_bytes());
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// An array of booleans (GGUF element type 7).
pub(super) fn kv_bools(key: &str, values: &[bool]) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&7u32.to_le_bytes());
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        out.push(u8::from(*value));
    }
    out
}

/// One tensor to write. A `None` payload is a hole of the right size.
pub(super) struct TensorSpec {
    pub(super) name: String,
    pub(super) dims: Vec<u64>,
    pub(super) ty: GgufType,
    pub(super) payload: Option<Vec<u8>>,
}

impl TensorSpec {
    pub(super) fn bytes(&self) -> u64 {
        let elements: u64 = self.dims.iter().product();
        elements / self.ty.block_elems() * self.ty.block_bytes()
    }
}

/// Writes one GGUF file and returns its length.
pub(super) fn write_gguf(path: &Path, kvs: &[Vec<u8>], tensors: &[TensorSpec]) -> u64 {
    let mut head = b"GGUF".to_vec();
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        head.extend_from_slice(kv);
    }
    let mut offsets = Vec::new();
    let mut at = 0u64;
    for tensor in tensors {
        head.extend_from_slice(&string(&tensor.name));
        head.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for dim in &tensor.dims {
            head.extend_from_slice(&dim.to_le_bytes());
        }
        head.extend_from_slice(&tensor.ty.id().to_le_bytes());
        head.extend_from_slice(&at.to_le_bytes());
        offsets.push(at);
        at = (at + tensor.bytes()).div_ceil(ALIGN) * ALIGN;
    }
    let data_start = (head.len() as u64).div_ceil(ALIGN) * ALIGN;
    head.resize(data_start as usize, 0);
    let file = File::create(path).expect("create gguf");
    file.write_all_at(&head, 0).expect("write header");
    for (tensor, offset) in tensors.iter().zip(&offsets) {
        if let Some(payload) = &tensor.payload {
            assert_eq!(payload.len() as u64, tensor.bytes(), "{}", tensor.name);
            file.write_all_at(payload, data_start + offset)
                .expect("write payload");
        }
    }
    let len = data_start + at;
    file.set_len(len).expect("size the file");
    len
}

pub(super) const LIMITS: GgufLimits = GgufLimits {
    max_header_bytes: 1 << 26,
    max_tensor_bytes: 1 << 36,
};

/// The routed-expert types of each layer of the 3-bit mixed-quant file: gate and up share a type,
/// down has its own.
pub(super) const REAL_EXPERT_TYPES: [(GgufType, GgufType); 48] = {
    use GgufType::{Iq2S as S, Iq3Xxs as X, Iq4Nl as N, Iq4Xs as XS, Q20 as Q};
    [
        (S, N),
        (S, N),
        (S, N),
        (S, N),
        (S, N),
        (S, N),
        (S, N),
        (S, N),
        (S, Q),
        (S, N),
        (S, Q),
        (S, N),
        (S, N),
        (S, Q),
        (X, N),
        (S, N),
        (X, N),
        (X, N),
        (X, N),
        (S, N),
        (X, N),
        (S, N),
        (X, N),
        (S, N),
        (S, N),
        (X, N),
        (S, N),
        (X, N),
        (X, N),
        (X, N),
        (X, N),
        (X, N),
        (S, N),
        (X, N),
        (S, N),
        (X, N),
        (S, N),
        (X, N),
        (X, N),
        (S, N),
        (X, N),
        (X, N),
        (X, N),
        (S, N),
        (S, N),
        (X, N),
        (X, N),
        (XS, N),
    ]
};

/// What to write.
#[derive(Clone)]
pub(crate) struct Spec {
    /// Shard files to split the tensors over (one writes a single file).
    pub(super) shards: usize,
    /// Per-layer routed-expert types: gate and up, then down.
    pub(super) expert_types: Vec<(GgufType, GgufType)>,
    /// Tensors to leave out.
    pub(super) omit: Vec<String>,
    /// Tensors to write with other dimensions.
    pub(super) reshape: Vec<(String, Vec<u64>)>,
    /// Tensors to write with another type.
    pub(in crate::family::qwen::flash_next) retype: Vec<(String, GgufType)>,
    /// Tensors no role claims.
    pub(super) extra: Vec<String>,
    /// Rows of the n-gram table.
    pub(super) ngram_rows: u64,
    /// Whether the file carries its own output matrix.
    pub(super) output: bool,
    /// Whether the four pairs are written fused (`Geometry::fused`) or apart.
    pub(super) fused: bool,
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            shards: 1,
            expert_types: REAL_EXPERT_TYPES.to_vec(),
            omit: Vec::new(),
            reshape: Vec::new(),
            retype: Vec::new(),
            extra: Vec::new(),
            ngram_rows: 320_001_536,
            output: true,
            fused: false,
        }
    }
}

impl Spec {
    /// The default spec of a geometry: its expert types and its n-gram table rows.
    pub(in crate::family::qwen::flash_next) fn for_geometry(geometry: &Geometry) -> Self {
        Self {
            expert_types: geometry.expert_types.clone(),
            ngram_rows: geometry.ngram_rows,
            fused: geometry.fused,
            ..Self::default()
        }
    }
}

/// The geometry a synthetic file is written for. It holds every value of the `qwen4exp` metadata
/// that differs between the models. The constants shared by the real models stay constants here.
/// These are convolution kernels of 4, a state of 128, and a QSA layer closing every group of four.
/// They also include 64 rotary values in sections 11/11/10 at base 10^7 and four hyper-connection
/// streams. Finally, they include an indexer of 128 values and ratio 4, and n-grams of 3 tokens
/// over 8 heads.
#[derive(Clone)]
pub(in crate::family::qwen::flash_next) struct Geometry {
    /// The stem of the file names the full-size writer uses.
    pub(in crate::family::qwen::flash_next) file_stem: &'static str,
    pub(in crate::family::qwen::flash_next) layers: u32,
    pub(in crate::family::qwen::flash_next) context_length: u32,
    pub(in crate::family::qwen::flash_next) hidden: u32,
    pub(in crate::family::qwen::flash_next) vocab: u32,
    pub(in crate::family::qwen::flash_next) heads: u32,
    pub(in crate::family::qwen::flash_next) kv_heads: u32,
    pub(in crate::family::qwen::flash_next) experts: u32,
    pub(in crate::family::qwen::flash_next) used_experts: u32,
    pub(in crate::family::qwen::flash_next) expert_ffn: u32,
    pub(in crate::family::qwen::flash_next) shared_ffn: u32,
    /// DeltaNet key heads (`ssm.group_count`), the rank of the time step, the value width.
    pub(in crate::family::qwen::flash_next) ssm_heads: u32,
    pub(in crate::family::qwen::flash_next) ssm_rank: u32,
    pub(in crate::family::qwen::flash_next) ssm_inner: u32,
    pub(in crate::family::qwen::flash_next) hc_low_rank: u32,
    pub(in crate::family::qwen::flash_next) indexer_heads: u32,
    pub(in crate::family::qwen::flash_next) indexer_top_k: u32,
    /// Zero-based, as the file carries it (the HF `ple_layer_ids` entry less one).
    pub(in crate::family::qwen::flash_next) ple_layer: u32,
    pub(in crate::family::qwen::flash_next) ple_eos: u32,
    /// `embedding_length_per_layer_input`: the hidden size over two n-gram sizes times eight
    /// heads (Flash-Next 160, Qwen4 128).
    pub(in crate::family::qwen::flash_next) ple_dim: u32,
    pub(in crate::family::qwen::flash_next) multipliers: [u64; 3],
    /// The vocabulary size of each n-gram head.
    pub(in crate::family::qwen::flash_next) primes: Vec<u64>,
    /// The rows of the n-gram table: the heads' sizes summed, or that sum padded.
    pub(in crate::family::qwen::flash_next) ngram_rows: u64,
    /// The keys llama.cpp writes for Qwen4 and not for Flash-Next.
    pub(in crate::family::qwen::flash_next) recurrent_layers_key: bool,
    pub(in crate::family::qwen::flash_next) image_token: Option<u32>,
    /// The routed-expert types of each layer of the real file: gate and up, then down.
    pub(in crate::family::qwen::flash_next) expert_types: Vec<(GgufType, GgufType)>,
    /// Whether the real file stores the four pairs fused, as the published Qwen4 file does
    /// (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), or apart, as Flash-Next's does.
    pub(in crate::family::qwen::flash_next) fused: bool,
}

impl Geometry {
    /// Flash-Next, the real 3-bit mixed-quant file.
    pub(in crate::family::qwen::flash_next) fn flash_next() -> Self {
        Self {
            file_stem: "flash",
            layers: 48,
            context_length: 262_144,
            hidden: 2560,
            vocab: 248_320,
            heads: 24,
            kv_heads: 2,
            experts: 512,
            used_experts: 10,
            expert_ffn: 640,
            shared_ffn: 640,
            ssm_heads: 16,
            ssm_rank: 48,
            ssm_inner: 6144,
            hc_low_rank: 320,
            indexer_heads: 4,
            indexer_top_k: 2048,
            ple_layer: 1,
            ple_eos: 248_044,
            ple_dim: 160,
            multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            primes: vec![
                20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
                20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
                20_000_161, 20_000_171,
            ],
            ngram_rows: 320_001_536,
            recurrent_layers_key: false,
            image_token: None,
            expert_types: REAL_EXPERT_TYPES.to_vec(),
            fused: false,
        }
    }

    /// Qwen4-35B-A3B as the published Q4_K file carries it (`hf/gguf_header.py` over
    /// `ggml-org/Qwen4-35B-A3B-GGUF`, sha `5582a44e`). Every expert tensor of every layer is Q4_K.
    /// The header script's type table had BF16 at code 2 until 2026-12-04. The expert code 12 is
    /// Q4_K, as the engine's `GgufType` and the file's name say.
    pub(in crate::family::qwen::flash_next) fn qwen4() -> Self {
        Self {
            file_stem: "qwen4",
            layers: 40,
            context_length: 1_048_576,
            hidden: 2048,
            vocab: 248_320,
            heads: 16,
            kv_heads: 2,
            experts: 256,
            used_experts: 8,
            expert_ffn: 512,
            shared_ffn: 512,
            ssm_heads: 16,
            ssm_rank: 32,
            ssm_inner: 4096,
            hc_low_rank: 256,
            indexer_heads: 4,
            indexer_top_k: 2048,
            ple_layer: 1,
            ple_eos: 248_044,
            ple_dim: 128,
            multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            primes: vec![
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339,
            ],
            ngram_rows: 160_003_584,
            recurrent_layers_key: true,
            image_token: Some(248_056),
            expert_types: vec![(GgufType::Q4K, GgufType::Q4K); 40],
            fused: true,
        }
    }

    /// The head offsets and vocabulary sizes of the n-gram heads.
    pub(in crate::family::qwen::flash_next) fn head_ranges(&self) -> (Vec<u64>, Vec<u64>) {
        let mut offsets = Vec::new();
        let mut at = 0;
        for prime in &self.primes {
            offsets.push(at);
            at += prime;
        }
        (offsets, self.primes.clone())
    }

    /// The model's metadata, without the tokenizer arrays, in llama.cpp's order.
    pub(in crate::family::qwen::flash_next) fn kvs(&self) -> Vec<Vec<u8>> {
        let (offsets, vocab) = self.head_ranges();
        let ratios: Vec<u32> = (0..self.layers)
            .map(|layer| if (layer + 1) % 4 == 0 { 4 } else { 0 })
            .collect();
        let mut kvs = vec![
            kv_str("general.architecture", "qwen4exp"),
            kv_u32("qwen4exp.block_count", self.layers),
            kv_u32("qwen4exp.context_length", self.context_length),
            kv_u32("qwen4exp.embedding_length", self.hidden),
            kv_u32("qwen4exp.attention.head_count", self.heads),
            kv_u32("qwen4exp.attention.head_count_kv", self.kv_heads),
            kv_u32s("qwen4exp.rope.dimension_sections", &[11, 11, 10, 0]),
            kv_f32("qwen4exp.rope.freq_base", 10_000_000.0),
            kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
            kv_u32("qwen4exp.expert_count", self.experts),
            kv_u32("qwen4exp.expert_used_count", self.used_experts),
            kv_u32("qwen4exp.attention.key_length", 256),
            kv_u32("qwen4exp.attention.value_length", 256),
            kv_u32("qwen4exp.expert_feed_forward_length", self.expert_ffn),
            kv_u32(
                "qwen4exp.expert_shared_feed_forward_length",
                self.shared_ffn,
            ),
            kv_u32("qwen4exp.ssm.conv_kernel", 4),
            kv_u32("qwen4exp.ssm.state_size", 128),
            kv_u32("qwen4exp.ssm.group_count", self.ssm_heads),
            kv_u32("qwen4exp.ssm.time_step_rank", self.ssm_rank),
            kv_u32("qwen4exp.ssm.inner_size", self.ssm_inner),
            kv_u32("qwen4exp.full_attention_interval", 4),
            kv_u32("qwen4exp.rope.dimension_count", 64),
            kv_u32("qwen4exp.hyper_connection.count", 4),
            kv_u32("qwen4exp.hyper_connection.low_rank", self.hc_low_rank),
            kv_u32("qwen4exp.attention.indexer.head_count", self.indexer_heads),
            kv_u32("qwen4exp.attention.indexer.key_length", 128),
            kv_u32("qwen4exp.attention.indexer.top_k", self.indexer_top_k),
            kv_u32s("qwen4exp.attention.compress_ratios", &ratios),
        ];
        if self.recurrent_layers_key {
            let recurrent: Vec<bool> = (0..self.layers).map(|layer| (layer + 1) % 4 != 0).collect();
            kvs.push(kv_bools("qwen4exp.attention.recurrent_layers", &recurrent));
        }
        kvs.extend([
            kv_u32s("qwen4exp.ple.layers", &[self.ple_layer]),
            kv_u32("qwen4exp.ple.ngram_size", 3),
            kv_u32("qwen4exp.ple.heads_per_ngram", 8),
            kv_u32("qwen4exp.ple.conv_kernel", 4),
            kv_u32("qwen4exp.ple.eos_token_id", self.ple_eos),
        ]);
        if let Some(token) = self.image_token {
            kvs.push(kv_u32("qwen4exp.ple.image_token_id", token));
        }
        kvs.extend([
            kv_u32("qwen4exp.embedding_length_per_layer_input", self.ple_dim),
            kv_u64s("qwen4exp.ple.layer_multipliers", &self.multipliers),
            kv_u64s("qwen4exp.ple.head_offsets", &offsets),
            kv_u64s("qwen4exp.ple.head_vocab_sizes", &vocab),
        ]);
        kvs
    }
}

/// The metadata of Flash-Next, the real file.
pub(super) fn flash_kvs() -> Vec<Vec<u8>> {
    Geometry::flash_next().kvs()
}

pub(super) fn split_kvs(shard: usize, shards: usize, total: usize) -> Vec<Vec<u8>> {
    if shards <= 1 {
        return Vec::new();
    }
    let u16kv = |key: &str, value: u16| {
        let mut out = string(key);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
        out
    };
    let _ = shard;
    vec![
        u16kv("split.no", shard as u16),
        u16kv("split.count", shards as u16),
        {
            let mut out = string("split.tensors.count");
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(total as i32).to_le_bytes());
            out
        },
    ]
}

/// The whole tensor list of the model for `spec`, in the order the executor reads them.
pub(super) fn flash_tensors(spec: &Spec, config: &GgufConfig) -> Vec<TensorSpec> {
    let mut out = Vec::new();
    for item in super::tensors::inventory(config) {
        let name = item.name;
        if spec.omit.contains(&name) || (!spec.output && name == "output.weight") {
            continue;
        }
        let mut dims = item.dims;
        let mut ty = match item.role {
            Slot::Layer(Wanted::ExpertGate) | Slot::Layer(Wanted::ExpertUp) => {
                spec.expert_types[item.layer.unwrap()].0
            }
            Slot::Layer(Wanted::ExpertDown) => spec.expert_types[item.layer.unwrap()].1,
            // A fused pair has one type: the inject rows take the down matrix's Q8_0.
            Slot::Layer(Wanted::Hyper(_, SiteTensor::Inject)) if spec.fused => GgufType::Q80,
            Slot::Layer(Wanted::Hyper(_, SiteTensor::Down | SiteTensor::Up))
            | Slot::Global(Global::HeadSite(SiteTensor::Down | SiteTensor::Up))
            | Slot::Layer(Wanted::PleKey)
            | Slot::Layer(Wanted::PleValue)
            | Slot::Layer(Wanted::SharedDown) => GgufType::Q80,
            Slot::Layer(Wanted::Hyper(_, SiteTensor::Inject)) => GgufType::F32,
            Slot::Layer(Wanted::IndexProj) | Slot::Layer(Wanted::IndexKey) => GgufType::Bf16,
            Slot::Global(Global::NgramTable) => GgufType::Iq4Nl,
            _ if item.vector => GgufType::F32,
            _ => GgufType::Q6K,
        };
        if item.role == Slot::Global(Global::NgramTable) {
            dims[1] = spec.ngram_rows;
        }
        if let Some((_, other)) = spec.reshape.iter().find(|(n, _)| *n == name) {
            dims = other.clone();
        }
        if let Some((_, other)) = spec.retype.iter().find(|(n, _)| *n == name) {
            ty = *other;
        }
        out.push(TensorSpec {
            name,
            dims,
            ty,
            payload: None,
        });
    }
    for name in &spec.extra {
        out.push(TensorSpec {
            name: name.clone(),
            dims: vec![64],
            ty: GgufType::F32,
            payload: None,
        });
    }
    if spec.fused {
        out = fuse(out, config);
    }
    out
}

/// The tensor list of an apart layout as the fused layout writes it. Every pair that the inventory
/// gives a fused tensor for (`tensors::fused_of`) becomes one tensor. That tensor takes the fused
/// name and shape `[inputs, the rows of both]`. It uses the first member's type for both and puts
/// the second member's rows after the first's. A pair left incomplete by `omit` panics. A pair
/// whose members have different types also panics. Tensors outside a pair keep their place
/// and order.
pub(super) fn fuse(tensors: Vec<TensorSpec>, config: &GgufConfig) -> Vec<TensorSpec> {
    use std::collections::{BTreeMap, BTreeSet};
    // The fused tensor's name -> its members in row order (the apart name, the first row).
    let mut pairs: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
    for item in super::tensors::inventory(config) {
        if let Some((fused, first)) = item.fused {
            pairs.entry(fused).or_default().push((item.name, first));
        }
    }
    let member: BTreeMap<&str, (&str, u64)> = pairs
        .iter()
        .flat_map(|(fused, members)| {
            members
                .iter()
                .map(move |(name, first)| (name.as_str(), (fused.as_str(), *first)))
        })
        .collect();
    let order: Vec<String> = tensors.iter().map(|t| t.name.clone()).collect();
    let mut apart: BTreeMap<String, TensorSpec> =
        tensors.into_iter().map(|t| (t.name.clone(), t)).collect();
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(apart.len());
    for name in &order {
        match member.get(name.as_str()) {
            None => out.push(apart.remove(name).expect("the tensor")),
            Some((_, first)) if *first != 0 => {}
            Some((fused, _)) => {
                assert!(seen.insert(*fused), "{fused} has two first members");
                let members = &pairs[*fused];
                let leader = &apart[name];
                let inputs = leader.dims[0];
                let mut rows = 0;
                for (part, first) in members {
                    let spec = apart
                        .get(part)
                        .unwrap_or_else(|| panic!("{part} is left out of {fused}"));
                    assert_eq!(spec.dims[0], inputs, "{part} of {fused}");
                    assert_eq!(spec.ty, leader.ty, "{part} of {fused} has one type");
                    rows = rows.max(first + spec.dims[1]);
                }
                let block = leader.ty.block_elems();
                assert!(
                    inputs.is_multiple_of(block),
                    "{fused}: rows are whole blocks"
                );
                let row_bytes = (inputs / block * leader.ty.block_bytes()) as usize;
                let payload = leader.payload.as_ref().map(|_| {
                    let mut bytes = vec![0u8; rows as usize * row_bytes];
                    for (part, first) in members {
                        let part = &apart[part];
                        let data = part.payload.as_ref().expect("every member has data");
                        assert_eq!(
                            data.len(),
                            part.dims[1] as usize * row_bytes,
                            "{}",
                            part.name
                        );
                        bytes[*first as usize * row_bytes..][..data.len()].copy_from_slice(data);
                    }
                    bytes
                });
                out.push(TensorSpec {
                    name: (*fused).to_owned(),
                    dims: vec![inputs, rows],
                    ty: leader.ty,
                    payload,
                });
            }
        }
    }
    assert_eq!(seen.len(), pairs.len(), "every pair written");
    out
}

/// A written model: the directory, the path of shard 1 and the open checkpoint.
pub(crate) struct Written {
    pub(crate) dir: tempfile::TempDir,
    pub(crate) first: PathBuf,
}

impl Written {
    pub(super) fn open(&self) -> GgufWeights {
        GgufWeights::open_any_type(&self.first, LIMITS, None).expect("open the synthetic model")
    }

    /// Writes `bytes` at `offset` into the data of tensor `name`, in whichever shard holds it.
    pub(super) fn patch(&self, name: &str, offset: u64, bytes: &[u8]) {
        let weights = self.open();
        let tensor = weights.header().tensor(name).expect("tensor to patch");
        assert!(offset + bytes.len() as u64 <= tensor.byte_len());
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&weights.paths()[tensor.shard()])
            .expect("open the shard for writing");
        file.write_all_at(bytes, tensor.abs_offset() + offset)
            .expect("patch");
    }
}

/// Writes the model of `spec` into a fresh directory. With several shards, shard 1 holds the
/// metadata and no tensors and the rest share the tensors in table order.
pub(crate) fn write_flash(spec: &Spec) -> Written {
    write_full(spec, &Geometry::flash_next())
}

/// [`write_flash`] for any geometry. The files carry the geometry's stem.
pub(in crate::family::qwen::flash_next) fn write_full(spec: &Spec, geometry: &Geometry) -> Written {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = {
        // The shapes come from the metadata alone, so a header-only file gives the config.
        let probe = dir.path().join("probe.gguf");
        let kvs = geometry.kvs();
        let embed = TensorSpec {
            name: "token_embd.weight".into(),
            dims: vec![geometry.hidden as u64, geometry.vocab as u64],
            ty: GgufType::Q6K,
            payload: None,
        };
        write_gguf(&probe, &kvs, &[embed]);
        let weights = GgufWeights::open_any_type(&probe, LIMITS, None).expect("probe");
        let config = GgufConfig::read(&weights).expect("config");
        std::fs::remove_file(&probe).expect("remove probe");
        config
    };
    let tensors = flash_tensors(spec, &config);
    let total = tensors.len();
    let first = if spec.shards <= 1 {
        let path = dir.path().join(format!("{}.gguf", geometry.file_stem));
        write_gguf(&path, &geometry.kvs(), &tensors);
        path
    } else {
        let per_shard = total.div_ceil(spec.shards - 1);
        let mut rest = tensors;
        let name = |n: usize| {
            dir.path().join(format!(
                "{}-{n:05}-of-{:05}.gguf",
                geometry.file_stem, spec.shards
            ))
        };
        let mut kvs = geometry.kvs();
        kvs.extend(split_kvs(0, spec.shards, total));
        write_gguf(&name(1), &kvs, &[]);
        for shard in 1..spec.shards {
            let take = per_shard.min(rest.len());
            let part: Vec<TensorSpec> = rest.drain(..take).collect();
            write_gguf(
                &name(shard + 1),
                &split_kvs(shard, spec.shards, total),
                &part,
            );
        }
        name(1)
    };
    Written { dir, first }
}

/// A one-tensor file holding only an n-gram table of `rows` rows of 160 values in `ty`, and
/// the mapped tensor and hash constants that describe it.
pub(super) struct TinyTable {
    pub(super) _dir: tempfile::TempDir,
    pub(super) weights: GgufWeights,
    pub(super) table: Mapped,
    pub(super) hash: NgramHash,
}

pub(super) fn tiny_table(ty: GgufType, rows: u64, payload: Vec<u8>) -> TinyTable {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("table.gguf");
    let tensor = TensorSpec {
        name: "per_layer_token_embd.weight".into(),
        dims: vec![160, rows],
        ty,
        payload: Some(payload),
    };
    let bytes = tensor.bytes();
    write_gguf(
        &path,
        &[kv_str("general.architecture", "qwen4exp")],
        &[tensor],
    );
    let weights = GgufWeights::open_any_type(&path, LIMITS, None).expect("open the table");
    let table = Mapped {
        role: Slot::Global(Global::NgramTable),
        layer: None,
        name: "per_layer_token_embd.weight".into(),
        ty,
        dims: vec![160, rows],
        bytes,
        first_row: 0,
        shard: 0,
        place: Place::Ngram,
        form: Form::None,
        convention: Convention::AsStored,
    };
    TinyTable {
        _dir: dir,
        weights,
        table,
        hash: NgramHash {
            multipliers: vec![1, 2, 3],
            offsets: vec![0],
            vocab: vec![rows as i64],
        },
    }
}
