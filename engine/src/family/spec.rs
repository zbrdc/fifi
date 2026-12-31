use crate::EngError;
use crate::family::minicpm::minicpm5::{ARCHITECTURE as MINICPM5_ARCHITECTURE, MINICPM5_15B_A2B5};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Silu,
    GeluApprox,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Router {
    SoftmaxTopK {
        renorm: bool,
    },
    /// Ungrouped sigmoid scores, normalized over the selected experts and then scaled by
    /// `scale`. With `bias`, a per-expert correction joins every score for the choice only.
    SigmoidTopK {
        bias: bool,
        scale: f32,
    },
    SigmoidGroup {
        groups: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    Full,
    /// Windowed attention over the last `FamilySpec::sliding_window` tokens. The layer stores its
    /// own K/V, like `Full`. Only the reachable context differs.
    Sliding,
    DeltaNet,
    Qsa,
}

/// Gated delta recurrence dimensions read from the checkpoint configuration.
///
/// The fields mirror `linear_num_key_heads`, `linear_key_head_dim`,
/// `linear_num_value_heads`, `linear_value_head_dim`, and `linear_conv_kernel_dim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearAttention {
    pub key_heads: u32,
    pub key_head_dim: u32,
    pub value_heads: u32,
    pub value_head_dim: u32,
    pub conv_kernel: u32,
}

impl LinearAttention {
    pub fn key_dim(&self) -> Result<u32, EngError> {
        checked_product(self.key_heads, self.key_head_dim, "key dimension")
    }

    pub fn value_dim(&self) -> Result<u32, EngError> {
        checked_product(self.value_heads, self.value_head_dim, "value dimension")
    }

    /// Channel count of the fused query, key, and value projection and its convolution.
    pub fn conv_dim(&self) -> Result<u32, EngError> {
        let keys = checked_product(self.key_dim()?, 2, "convolution dimension")?;
        keys.checked_add(self.value_dim()?)
            .ok_or_else(|| overflow("convolution dimension"))
    }

    pub(crate) fn validate(&self) -> Result<(), EngError> {
        for (field, value) in [
            ("key heads", self.key_heads),
            ("key head dimension", self.key_head_dim),
            ("value heads", self.value_heads),
            ("value head dimension", self.value_head_dim),
        ] {
            if value == 0 {
                return Err(EngError::Checkpoint(format!(
                    "linear attention {field} must exceed zero"
                )));
            }
        }
        // The convolution state keeps kernel - 1 positions. A kernel of 1 would make it empty.
        if self.conv_kernel < 2 {
            return Err(EngError::Checkpoint(format!(
                "linear attention convolution kernel {} must be at least 2",
                self.conv_kernel
            )));
        }
        if !self.value_heads.is_multiple_of(self.key_heads) {
            return Err(EngError::Checkpoint(format!(
                "linear attention value heads {} must divide by key heads {}",
                self.value_heads, self.key_heads
            )));
        }
        self.conv_dim().map(|_| ())
    }
}

fn checked_product(a: u32, b: u32, what: &str) -> Result<u32, EngError> {
    a.checked_mul(b).ok_or_else(|| overflow(what))
}

fn overflow(what: &str) -> EngError {
    EngError::Checkpoint(format!("linear attention {what} overflows u32"))
}

/// Hyper-connection widening of the residual stream.
///
/// The fields mirror `hc_count` and `hc_lowrank` in the checkpoint configuration.
/// The widened residual holds `branches` streams of `hidden` values each, so its
/// width is `branches * hidden`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyperConnection {
    pub branches: u32,
    pub rank: u32,
}

impl HyperConnection {
    pub fn width(&self, hidden: u32) -> Result<u32, EngError> {
        self.branches
            .checked_mul(hidden)
            .ok_or_else(|| EngError::Checkpoint("hyper-connection width overflows u32".into()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseMlp {
    pub intermediate: u32,
    pub context_limit: u32,
}

/// The geometry of an indexer-scored sparse attention's indexer. It is read from the checkpoint
/// configuration (`indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`,
/// `indexer_compress_ratio`, `indexer_budget`). The indexer pools the keys of every `ratio`
/// positions and scores the pools against its `heads` normed and roped queries. It keeps the
/// positions of the best `budget / ratio` pools. A `Qsa` visit then attends over those positions
/// and the open tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerGeometry {
    /// Query heads of the indexer.
    pub heads: u32,
    /// Key heads of the indexer. The reference pools one key head. More key heads are refused.
    pub key_heads: u32,
    /// Width of one indexer head.
    pub head_dim: u32,
    /// Positions per pooled group.
    pub ratio: u32,
    /// Positions the selection keeps, at least `ratio`.
    pub budget: u32,
}

impl IndexerGeometry {
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        for (field, value) in [
            ("heads", self.heads),
            ("key heads", self.key_heads),
            ("head dimension", self.head_dim),
            ("pool ratio", self.ratio),
            ("budget", self.budget),
        ] {
            if value == 0 {
                return Err(EngError::Checkpoint(format!(
                    "indexer {field} must exceed zero"
                )));
            }
        }
        if self.key_heads != 1 {
            return Err(EngError::Checkpoint(format!(
                "indexer key heads {}: the reference pools one key head",
                self.key_heads
            )));
        }
        if self.budget < self.ratio {
            return Err(EngError::Checkpoint(format!(
                "indexer budget {} is below the pool ratio {}",
                self.budget, self.ratio
            )));
        }
        Ok(())
    }
}

/// A donor/consumer KV topology. A donor layer keeps the full K/V history. Each consumer layer
/// keeps a bounded window of its own K/V plus `sink` leading positions. It reads long-range
/// history from the donor.
///
/// This is the topology of a model whose attention layers share one long-range history. The
/// descriptor declares it, [`FamilySpec::validate_kv_donor`] checks it, and the step layout prices
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvDonorTopology {
    /// `(consumer layer, donor layer)` pairs, strictly ascending by consumer layer.
    pub consumers: &'static [(u32, u32)],
    /// Positions a consumer keeps in its own K/V window, excluding `sink`.
    pub window: u32,
    /// Leading positions every consumer keeps in addition to its window.
    pub sink: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamilySpec {
    pub name: &'static str,
    pub layers: u32,
    pub hidden: u32,
    pub heads_q: u32,
    pub heads_kv: u32,
    pub head_dim: u32,
    /// Head dimension of `AttentionKind::Full` layers. Zero selects `head_dim`.
    pub global_head_dim: u32,
    /// Key/value head count of `AttentionKind::Full` layers. Zero selects `heads_kv`.
    pub global_heads_kv: u32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Accepted `model_type` values of the configuration, at the root and in `text_config`.
    pub model_types: &'static [&'static str],
    pub vocab: u32,
    /// `Some` selects dense feed-forward layers and requires all four MoE dimensions to be zero.
    /// `None` preserves the MoE layout and its existing dimensions.
    pub feed_forward: Option<DenseMlp>,
    pub experts: u32,
    pub top_k: u32,
    pub moe_inter: u32,
    pub shared_inter: u32,
    /// Leading layers with a dense feed-forward of width `leading_dense_inter`, before the routed
    /// layers. Zero for a family whose layers all share one feed-forward.
    pub leading_dense: u32,
    pub leading_dense_inter: u32,
    /// Affine bit width the checkpoint must declare. Zero, with `quant_group` zero, means the
    /// family fixes no width and takes it from the pack's `quantization` block.
    pub quant_bits: u32,
    /// Affine group size the checkpoint must declare. Zero, with `quant_bits` zero, means the
    /// pack declares it.
    pub quant_group: u32,
    pub act: Act,
    pub router: Router,
    pub mtp: bool,
    pub layers_attention: &'static [AttentionKind],
    /// Reachable context of `AttentionKind::Sliding` layers. Zero for a family with no
    /// sliding layers.
    pub sliding_window: u32,
    /// Count of trailing layers that store no K/V of their own. They instead attend into the cache
    /// slot of the last physical layer of the same attention kind. Zero for every layer storing its
    /// own K/V.
    pub kv_shared_layers: u32,
    /// Donor/consumer KV topology of the family. `None` for every family whose layers store their
    /// own K/V or share it through `kv_shared_layers`.
    pub kv_donor: Option<KvDonorTopology>,
    /// Required for any layer using `AttentionKind::DeltaNet`.
    pub linear: Option<LinearAttention>,
    pub hyper: Option<HyperConnection>,
    /// The geometry of the indexer of `AttentionKind::Qsa` layers, as a family-fixed value.
    /// `None` for a family that reads it from its checkpoint.
    pub indexer: Option<IndexerGeometry>,
}

impl FamilySpec {
    /// Whether the family leaves the affine bit width and group size to the pack
    /// (`quant_bits` and `quant_group` both zero).
    pub fn reads_quantization_from_pack(&self) -> bool {
        self.quant_bits == 0 && self.quant_group == 0
    }

    /// Index of the first layer that stores no K/V of its own. Layers at or above
    /// it attend into the cache slot a physical source layer wrote. Saturating so
    /// an unvalidated descriptor (more shared layers than layers) cannot underflow.
    pub fn first_shared_layer(&self) -> u32 {
        self.layers.saturating_sub(self.kv_shared_layers)
    }

    /// The head dimension of a `Full` layer: non-zero `global_head_dim`, otherwise `head_dim`. The
    /// single resolver of the zero-selects-head_dim rule.
    pub fn full_head_dim(&self) -> u32 {
        if self.global_head_dim != 0 {
            self.global_head_dim
        } else {
            self.head_dim
        }
    }

    /// The key/value head count of a `Full` layer: non-zero `global_heads_kv`, otherwise
    /// `heads_kv`. The single resolver of the zero-selects-heads_kv rule.
    pub fn full_heads_kv(&self) -> u32 {
        if self.global_heads_kv != 0 {
            self.global_heads_kv
        } else {
            self.heads_kv
        }
    }

    /// Whether a configuration names this model: one of `seen` (the `model_type` values at
    /// the root and in `text_config`) is one of `model_types`.
    pub fn matches_model_type(&self, seen: &[String]) -> bool {
        seen.iter()
            .any(|value| self.model_types.contains(&value.as_str()))
    }

    /// The physical layer whose K/V a shared layer attends into: the last layer
    /// before `first_shared_layer` with the same attention kind. Safe on an
    /// unvalidated descriptor: every index is bounds-checked.
    pub fn shared_kv_source(&self, layer: u32) -> Result<u32, EngError> {
        let first_shared = self.first_shared_layer();
        if layer < first_shared || layer >= self.layers {
            return Err(EngError::Checkpoint(format!(
                "family {} layer {layer} is not a shared-K/V layer",
                self.name
            )));
        }
        let kind = *self.layers_attention.get(layer as usize).ok_or_else(|| {
            EngError::Checkpoint(format!(
                "family {} layer {layer} is outside the attention table",
                self.name
            ))
        })?;
        self.layers_attention
            .get(..first_shared as usize)
            .unwrap_or_default()
            .iter()
            .rposition(|candidate| *candidate == kind)
            .map(|index| index as u32)
            .ok_or_else(|| {
                EngError::Checkpoint(format!(
                    "family {} shared layer {layer} has no physical {kind:?} source",
                    self.name
                ))
            })
    }

    /// The donor layer whose long-range K/V `layer` reads. The result is `None` for a layer that
    /// is not a consumer. A donor may sit after its consumers.
    pub(crate) fn kv_donor_source(&self, layer: u32) -> Option<u32> {
        let topology = self.kv_donor.as_ref()?;
        topology
            .consumers
            .iter()
            .find(|(consumer, _)| *consumer == layer)
            .map(|(_, donor)| *donor)
    }

    /// Checks the donor topology against the layer count and the layer table. The topology names
    /// at least one consumer. Every consumer and donor stores its own K/V. Both ends of a pair
    /// share one attention kind. A donor is never a consumer or a sliding layer. No end is a
    /// shared-K/V layer. One kind at both ends also fixes one K/V geometry. A `Full` layer
    /// resolves the global head count and width. Every other kind resolves the base ones.
    pub(crate) fn validate_kv_donor(&self) -> Result<(), EngError> {
        let Some(topology) = self.kv_donor.as_ref() else {
            return Ok(());
        };
        if topology.consumers.is_empty() {
            return Err(EngError::Checkpoint(format!(
                "family {} declares a donor KV topology with no consumers",
                self.name
            )));
        }
        if topology.window == 0 {
            return Err(EngError::Checkpoint(format!(
                "family {} declares a donor KV topology with a zero window",
                self.name
            )));
        }
        if !topology
            .consumers
            .windows(2)
            .all(|pair| pair[0].0 < pair[1].0)
        {
            return Err(EngError::Checkpoint(format!(
                "family {} lists donor KV consumers out of order or twice",
                self.name
            )));
        }
        for &(consumer, donor) in topology.consumers {
            self.validate_kv_donor_pair(consumer, donor)?;
        }
        Ok(())
    }

    /// Checks one `(consumer, donor)` pair of the donor topology.
    fn validate_kv_donor_pair(&self, consumer: u32, donor: u32) -> Result<(), EngError> {
        let consumer_kind = self.kv_donor_kind(consumer)?;
        let donor_kind = self.kv_donor_kind(donor)?;
        if consumer == donor {
            return Err(EngError::Checkpoint(format!(
                "family {} names layer {consumer} as its own KV donor",
                self.name
            )));
        }
        if consumer_kind != donor_kind {
            return Err(EngError::Checkpoint(format!(
                "family {} consumer layer {consumer} of kind {consumer_kind:?} reads donor layer {donor} of kind {donor_kind:?}",
                self.name
            )));
        }
        if consumer_kind == AttentionKind::DeltaNet {
            return Err(EngError::Checkpoint(format!(
                "family {} donor KV layer {consumer} of kind {consumer_kind:?} stores no K/V",
                self.name
            )));
        }
        if donor_kind == AttentionKind::Sliding {
            return Err(EngError::Checkpoint(format!(
                "family {} donor layer {donor} is sliding and keeps no long-range K/V",
                self.name
            )));
        }
        let first_shared = self.first_shared_layer();
        if consumer >= first_shared || donor >= first_shared {
            return Err(EngError::Checkpoint(format!(
                "family {} donor KV pair ({consumer}, {donor}) names a shared-K/V layer at or above {first_shared}",
                self.name
            )));
        }
        if self.kv_donor_source(donor).is_some() {
            return Err(EngError::Checkpoint(format!(
                "family {} donor layer {donor} is itself a KV consumer",
                self.name
            )));
        }
        Ok(())
    }

    /// The attention kind of a donor-topology layer, bounds-checked against the layer count and
    /// the layer table.
    fn kv_donor_kind(&self, layer: u32) -> Result<AttentionKind, EngError> {
        if layer >= self.layers {
            return Err(EngError::Checkpoint(format!(
                "family {} donor KV layer {layer} is outside the layer count {}",
                self.name, self.layers
            )));
        }
        self.layers_attention
            .get(layer as usize)
            .copied()
            .ok_or_else(|| {
                EngError::Checkpoint(format!(
                    "family {} donor KV layer {layer} is outside the attention table",
                    self.name
                ))
            })
    }
}

const QWEN3_6_35B_A3B_LAYERS: [AttentionKind; 40] = [
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Full,
];

pub const QWEN3_6_35B_A3B: FamilySpec = FamilySpec {
    name: "qwen3_6_35b_a3b",
    layers: 40,
    hidden: 2048,
    heads_q: 16,
    heads_kv: 2,
    head_dim: 256,
    global_head_dim: 0,
    global_heads_kv: 0,
    rope_theta: 10_000_000.0,
    rms_norm_eps: 1e-6,
    model_types: &["qwen3_5_moe", "qwen3_5_moe_text"],
    vocab: 248_320,
    feed_forward: None,
    experts: 256,
    top_k: 8,
    moe_inter: 512,
    shared_inter: 512,
    leading_dense: 0,
    leading_dense_inter: 0,
    quant_bits: 4,
    quant_group: 64,
    act: Act::Silu,
    router: Router::SoftmaxTopK { renorm: true },
    mtp: false,
    layers_attention: &QWEN3_6_35B_A3B_LAYERS,
    sliding_window: 0,
    kv_shared_layers: 0,
    kv_donor: None,
    linear: Some(LinearAttention {
        key_heads: 16,
        key_head_dim: 128,
        value_heads: 32,
        value_head_dim: 128,
        conv_kernel: 4,
    }),
    hyper: None,
    indexer: None,
};

const fn dense_27b_attention() -> [AttentionKind; 64] {
    let mut kinds = [AttentionKind::DeltaNet; 64];
    let mut index = 3;
    while index < kinds.len() {
        kinds[index] = AttentionKind::Full;
        index += 4;
    }
    kinds
}

const QWEN3_8_27B_DENSE_LAYERS: [AttentionKind; 64] = dense_27b_attention();

/// Portable descriptor for the Qwen3.8-27B checkpoint at any affine bit width and group size
/// supported by the shared quantized matmul. The pack's `quantization` block declares them.
///
/// Attention uses output gating and untied embeddings, as checked by `check_config`.
/// The checkpoint also declares RoPE partial factor 0.25, `mrope_interleaved: true`,
/// and `mrope_section: [11, 11, 10]`. This descriptor does not implement multimodal RoPE.
pub const QWEN3_8_27B_DENSE: FamilySpec = FamilySpec {
    name: "qwen3_8_27b_dense",
    layers: 64,
    hidden: 5120,
    heads_q: 24,
    heads_kv: 4,
    head_dim: 256,
    global_head_dim: 0,
    global_heads_kv: 0,
    rope_theta: 10_000_000.0,
    rms_norm_eps: 1e-6,
    model_types: &["qwen3_5", "qwen3_5_text"],
    vocab: 248_320,
    feed_forward: Some(DenseMlp {
        intermediate: 17_408,
        context_limit: 262_144,
    }),
    experts: 0,
    top_k: 0,
    moe_inter: 0,
    shared_inter: 0,
    leading_dense: 0,
    leading_dense_inter: 0,
    quant_bits: 0,
    quant_group: 0,
    act: Act::Silu,
    // Dense layers do not use a router.
    router: Router::SoftmaxTopK { renorm: true },
    mtp: false,
    layers_attention: &QWEN3_8_27B_DENSE_LAYERS,
    sliding_window: 0,
    kv_shared_layers: 0,
    kv_donor: None,
    linear: Some(LinearAttention {
        key_heads: 16,
        key_head_dim: 128,
        value_heads: 48,
        value_head_dim: 128,
        conv_kernel: 4,
    }),
    hyper: None,
    indexer: None,
};

/// The twelve QSA (sparse full-attention) layers sit at indices 3, 7, ..., 47.
const QWEN3_8_FLASH_NEXT_LAYERS: [AttentionKind; 48] = [
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::DeltaNet,
    AttentionKind::Qsa,
];

/// The Flash-Next family: `Qwen/Qwen3.8-Flash-Next`, model type `qwen4_exp`.
///
/// The values come from the pinned artifact `config.json` (see
/// the Flash-Next executor design and the environment record).
/// The configuration names the root model type `qwen4_exp` and the `text_config`
/// model type `qwen4_exp_text`, so both belong to the family.
pub const QWEN3_8_FLASH_NEXT: FamilySpec = FamilySpec {
    name: "qwen3_8_flash_next",
    layers: 48,
    hidden: 2560,
    heads_q: 24,
    heads_kv: 2,
    head_dim: 256,
    global_head_dim: 0,
    global_heads_kv: 0,
    rope_theta: 10_000_000.0,
    rms_norm_eps: 1e-6,
    model_types: &["qwen4_exp", "qwen4_exp_text"],
    vocab: 248_320,
    feed_forward: None,
    experts: 512,
    top_k: 10,
    moe_inter: 640,
    shared_inter: 640,
    leading_dense: 0,
    leading_dense_inter: 0,
    quant_bits: 4,
    quant_group: 64,
    act: Act::Silu,
    router: Router::SoftmaxTopK { renorm: true },
    mtp: true,
    layers_attention: &QWEN3_8_FLASH_NEXT_LAYERS,
    sliding_window: 0,
    kv_shared_layers: 0,
    kv_donor: None,
    linear: Some(LinearAttention {
        key_heads: 16,
        key_head_dim: 128,
        value_heads: 48,
        value_head_dim: 128,
        conv_kernel: 4,
    }),
    hyper: Some(HyperConnection {
        branches: 4,
        rank: 320,
    }),
    indexer: Some(IndexerGeometry {
        heads: 4,
        key_heads: 1,
        head_dim: 128,
        ratio: 4,
        budget: 2048,
    }),
};

pub fn qwen3_8_flash_next() -> FamilySpec {
    QWEN3_8_FLASH_NEXT
}

/// Ten QSA (sparse full-attention) layers at indices 3, 7, ..., 39. The rest are DeltaNet.
const QWEN4_35B_A3B_LAYERS: [AttentionKind; 40] = qwen4_attention();

const fn qwen4_attention() -> [AttentionKind; 40] {
    let mut kinds = [AttentionKind::DeltaNet; 40];
    let mut index = 3;
    while index < kinds.len() {
        kinds[index] = AttentionKind::Qsa;
        index += 4;
    }
    kinds
}

/// Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`), model type `qwen4_moe`: the Flash-Next shape in Qwen3.6's
/// dimensions, pinned by `tests/fixtures/qwen4_35b_a3b_config.json`. It has forty layers of
/// DeltaNet with a QSA layer every fourth, and four hyper-connection branches of rank 256. It has a
/// 3-gram embedding at layer index 1, and MoE of 256 experts (top 8, intermediate 512) beside one
/// shared expert. It has 16 query and 2 key/value heads of width 256. DeltaNet has 16 key
/// and 32 value heads of width 128. The configuration names the root model type `qwen4_moe` and the
/// `text_config` type `qwen4_moe_text`. Its GGUF carries the Flash-Next architecture `qwen4exp`.
///
/// The quantization fields are zero: no pack of this model exists yet, so the family fixes no
/// width. Trained to 1,048,576 positions. The served context is the executor's limit.
pub const QWEN4_35B_A3B: FamilySpec = FamilySpec {
    name: "qwen4_35b_a3b",
    layers: 40,
    hidden: 2048,
    heads_q: 16,
    heads_kv: 2,
    head_dim: 256,
    global_head_dim: 0,
    global_heads_kv: 0,
    rope_theta: 10_000_000.0,
    rms_norm_eps: 1e-6,
    model_types: &["qwen4_moe", "qwen4_moe_text"],
    vocab: 248_320,
    feed_forward: None,
    experts: 256,
    top_k: 8,
    moe_inter: 512,
    shared_inter: 512,
    leading_dense: 0,
    leading_dense_inter: 0,
    quant_bits: 0,
    quant_group: 0,
    act: Act::Silu,
    router: Router::SoftmaxTopK { renorm: true },
    mtp: true,
    layers_attention: &QWEN4_35B_A3B_LAYERS,
    sliding_window: 0,
    kv_shared_layers: 0,
    kv_donor: None,
    linear: Some(LinearAttention {
        key_heads: 16,
        key_head_dim: 128,
        value_heads: 32,
        value_head_dim: 128,
        conv_kernel: 4,
    }),
    hyper: Some(HyperConnection {
        branches: 4,
        rank: 256,
    }),
    indexer: Some(IndexerGeometry {
        heads: 4,
        key_heads: 1,
        head_dim: 128,
        ratio: 4,
        budget: 2048,
    }),
};

/// The family name of the Qwen lineage. Its models are identified from their checkpoints
/// (`family::qwen::identity`), never named by the operator.
pub const QWEN_FAMILY: &str = "qwen";

/// Every model of the Qwen lineage, each a spec over the shared engine. The model types of the
/// specs are disjoint, so a checkpoint's `model_type` names at most one of them.
pub const QWEN_VARIANTS: &[FamilySpec] = &[
    QWEN3_6_35B_A3B,
    QWEN3_8_27B_DENSE,
    QWEN3_8_FLASH_NEXT,
    QWEN4_35B_A3B,
];

const fn gemma4_attention<const N: usize>() -> [AttentionKind; N] {
    let mut kinds = [AttentionKind::Sliding; N];
    let mut index = 5;
    while index < kinds.len() {
        kinds[index] = AttentionKind::Full;
        index += 6;
    }
    kinds
}

const NEMOTRON_BOLT_E4B_LAYERS: [AttentionKind; 42] = gemma4_attention::<42>();
const GEMMA4_31B_IT_LAYERS: [AttentionKind; 60] = gemma4_attention::<60>();

/// A chat template that a spec names for a weights file whose header carries none, found by the
/// file's `general.architecture`. A family adds a row here, not code: the GGUF tokenizer reader
/// takes the template from the row and logs which spec supplied it.
pub struct TemplateFallback {
    /// The name of the spec that supplies the template.
    pub spec: &'static str,
    pub architecture: &'static str,
    pub template: &'static str,
}

/// The templates of the specs that name one.
pub const CHAT_TEMPLATE_FALLBACKS: &[TemplateFallback] = &[TemplateFallback {
    spec: NEMOTRON_BOLT_E4B.name,
    architecture: "gemma4",
    template: include_str!("../../testdata/gemma4/chat_template.jinja"),
}];

/// The row for a `general.architecture` with a spec template.
pub fn chat_template_fallback(architecture: &str) -> Option<&'static TemplateFallback> {
    CHAT_TEMPLATE_FALLBACKS
        .iter()
        .find(|row| row.architecture == architecture)
}

/// The Nemotron 3.5 Bolt E4B family:
/// `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`, model type `gemma4` (text
/// `gemma4_text`), served through the base Gemma 4 architecture.
///
/// The first 24 layers are physical attention layers that store their own K/V. The last 18
/// (`kv_shared_layers`) have no K/V projections. They attend into the cache slot of the last
/// physical layer of the same kind: layer 22 for sliding layers, layer 23 for full-attention
/// layers. Sliding layers use a 512-token window and 256-dim heads. Full-attention layers use
/// 512-dim heads (`global_head_dim`).
///
/// The descriptor does not carry these checkpoint properties: Sliding rope uses full rotary, theta
/// 10,000, carried by `rope_theta`. Full-attention rope uses proportional rotary, partial
/// factor 0.25, theta 1,000,000. Other missing properties are final logit softcapping 30.0 and a
/// per-layer input projection (vocabulary 262,144 to hidden 256). The descriptor also omits
/// query/key/value RMS norms, attention without 1/sqrt(d) scaling, tied embeddings,
/// and `use_double_wide_mlp: false`. The quantization fields are zero: the BF16 source carries no
/// affine quantization.
pub const NEMOTRON_BOLT_E4B: FamilySpec = FamilySpec {
    name: "nemotron_bolt_e4b",
    layers: 42,
    hidden: 2560,
    heads_q: 8,
    heads_kv: 2,
    head_dim: 256,
    global_head_dim: 512,
    global_heads_kv: 0,
    rope_theta: 10_000.0,
    rms_norm_eps: 1e-6,
    model_types: &["gemma4", "gemma4_text"],
    vocab: 262_144,
    feed_forward: Some(DenseMlp {
        intermediate: 10_240,
        context_limit: 65_536,
    }),
    experts: 0,
    top_k: 0,
    moe_inter: 0,
    shared_inter: 0,
    leading_dense: 0,
    leading_dense_inter: 0,
    quant_bits: 0,
    quant_group: 0,
    act: Act::GeluApprox,
    // Dense layers do not use a router.
    router: Router::SoftmaxTopK { renorm: true },
    mtp: false,
    layers_attention: &NEMOTRON_BOLT_E4B_LAYERS,
    sliding_window: 512,
    kv_shared_layers: 18,
    kv_donor: None,
    linear: None,
    hyper: None,
    indexer: None,
};

/// Google's Gemma 4 31B-it text stack. The fifty sliding layers have sixteen KV heads of width 256
/// (`heads_kv`, `head_dim`). The ten full layers have four KV heads of width 512
/// (`global_heads_kv`, `global_head_dim`). The planner and the admission formulas read both
/// geometries through `full_heads_kv` and `full_head_dim`.
pub const GEMMA4_31B_IT: FamilySpec = FamilySpec {
    name: "gemma4_31b_it",
    layers: 60,
    hidden: 5376,
    heads_q: 32,
    heads_kv: 16,
    head_dim: 256,
    global_head_dim: 512,
    global_heads_kv: 4,
    rope_theta: 10_000.0,
    rms_norm_eps: 1e-6,
    model_types: &["gemma4", "gemma4_text"],
    vocab: 262_144,
    feed_forward: Some(DenseMlp {
        intermediate: 21_504,
        context_limit: 262_144,
    }),
    experts: 0,
    top_k: 0,
    moe_inter: 0,
    shared_inter: 0,
    leading_dense: 0,
    leading_dense_inter: 0,
    quant_bits: 0,
    quant_group: 0,
    act: Act::GeluApprox,
    router: Router::SoftmaxTopK { renorm: true },
    mtp: false,
    layers_attention: &GEMMA4_31B_IT_LAYERS,
    sliding_window: 1024,
    kv_shared_layers: 0,
    kv_donor: None,
    linear: None,
    hyper: None,
    indexer: None,
};

const MINICPM5_LAYERS: [AttentionKind; 28] = [AttentionKind::Full; 28];

/// MiniCPM5-15B-A2.5B: every layer attends with an output gate. Layer 0 is dense, and the 27 routed
/// layers score 160 experts by sigmoid plus a correction bias. The architecture values are the
/// published Q4_K_M record's ([`MINICPM5_15B_A2B5`]), which the GGUF reader checks a file against.
pub const MINICPM5_15B_A2_5B: FamilySpec = FamilySpec {
    name: "minicpm5_15b_a2_5b",
    layers: MINICPM5_15B_A2B5.layers as u32,
    hidden: MINICPM5_15B_A2B5.hidden as u32,
    heads_q: MINICPM5_15B_A2B5.heads as u32,
    heads_kv: MINICPM5_15B_A2B5.kv_heads as u32,
    head_dim: MINICPM5_15B_A2B5.head_dim as u32,
    global_head_dim: 0,
    global_heads_kv: 0,
    rope_theta: MINICPM5_15B_A2B5.rope_theta,
    rms_norm_eps: MINICPM5_15B_A2B5.rms_eps,
    model_types: &[MINICPM5_ARCHITECTURE],
    vocab: MINICPM5_15B_A2B5.vocab as u32,
    feed_forward: None,
    experts: MINICPM5_15B_A2B5.experts as u32,
    top_k: MINICPM5_15B_A2B5.experts_used as u32,
    moe_inter: MINICPM5_15B_A2B5.moe_inter as u32,
    shared_inter: (MINICPM5_15B_A2B5.moe_inter * MINICPM5_15B_A2B5.shared_experts) as u32,
    leading_dense: MINICPM5_15B_A2B5.leading_dense as u32,
    leading_dense_inter: MINICPM5_15B_A2B5.dense_inter as u32,
    quant_bits: 0,
    quant_group: 0,
    act: Act::Silu,
    router: Router::SigmoidTopK {
        bias: true,
        scale: MINICPM5_15B_A2B5.routed_scale,
    },
    mtp: false,
    layers_attention: &MINICPM5_LAYERS,
    sliding_window: 0,
    kv_shared_layers: 0,
    kv_donor: None,
    linear: None,
    hyper: None,
    indexer: None,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::keys::TierAssignment;
    use crate::family::keys::validate_family;

    #[test]
    fn qwen4_descriptor_matches_the_pinned_checkpoint() {
        let config: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/qwen4_35b_a3b_config.json"
        ))
        .expect("the pinned config.json parses");
        let text = &config["text_config"];
        let n = |path: &str| text[path].as_u64().expect("an integer field") as u32;
        let spec = QWEN4_35B_A3B;
        assert_eq!(spec.layers, n("num_hidden_layers"));
        assert_eq!(spec.hidden, n("hidden_size"));
        assert_eq!(spec.heads_q, n("num_attention_heads"));
        assert_eq!(spec.heads_kv, n("num_key_value_heads"));
        assert_eq!(spec.head_dim, n("head_dim"));
        assert_eq!(spec.vocab, n("vocab_size"));
        assert_eq!(spec.experts, n("num_experts"));
        assert_eq!(spec.top_k, n("num_experts_per_tok"));
        assert_eq!(spec.moe_inter, n("moe_intermediate_size"));
        assert_eq!(spec.shared_inter, n("shared_expert_intermediate_size"));
        assert_eq!(
            spec.rope_theta,
            text["rope_parameters"]["rope_theta"]
                .as_f64()
                .expect("theta") as f32
        );
        assert_eq!(
            spec.rms_norm_eps,
            text["rms_norm_eps"].as_f64().expect("eps") as f32
        );
        let hyper = spec.hyper.expect("hyper-connections");
        assert_eq!(
            (hyper.branches, hyper.rank),
            (n("hc_count"), n("hc_lowrank"))
        );
        let linear = spec.linear.expect("DeltaNet");
        assert_eq!(
            (
                linear.key_heads,
                linear.key_head_dim,
                linear.value_heads,
                linear.value_head_dim,
                linear.conv_kernel
            ),
            (
                n("linear_num_key_heads"),
                n("linear_key_head_dim"),
                n("linear_num_value_heads"),
                n("linear_value_head_dim"),
                n("linear_conv_kernel_dim")
            )
        );
        let indexer = spec.indexer.expect("the QSA indexer");
        assert_eq!(
            (
                indexer.heads,
                indexer.key_heads,
                indexer.head_dim,
                indexer.ratio,
                indexer.budget
            ),
            (
                n("indexer_n_heads"),
                n("indexer_kv_heads"),
                n("indexer_head_dim"),
                n("indexer_compress_ratio"),
                n("indexer_budget")
            )
        );
        indexer
            .validate()
            .expect("the pinned indexer geometry validates");
        // The descriptor's attention table is the configuration's `layer_types`: a QSA layer
        // where the file says full attention, DeltaNet where it says linear attention.
        let full: Vec<bool> = text["layer_types"]
            .as_array()
            .expect("layer_types")
            .iter()
            .map(|kind| kind.as_str() == Some("full_attention"))
            .collect();
        assert_eq!(full.len(), spec.layers as usize);
        assert!(
            full.iter()
                .zip(spec.layers_attention.iter())
                .all(|(full, kind)| *full == (*kind == AttentionKind::Qsa))
        );
        let qsa: Vec<usize> = spec
            .layers_attention
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == AttentionKind::Qsa)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(qsa, (3..40).step_by(4).collect::<Vec<_>>());
        assert!(spec.mtp);
        assert!(spec.reads_quantization_from_pack(), "no pack exists yet");
        assert_eq!(spec.model_types, ["qwen4_moe", "qwen4_moe_text"]);
        assert!(
            config["model_type"]
                .as_str()
                .is_some_and(|t| spec.model_types.contains(&t))
        );
        assert!(
            text["model_type"]
                .as_str()
                .is_some_and(|t| spec.model_types.contains(&t))
        );
        TierAssignment::from_keys(&[], &spec).expect("a valid descriptor");
    }

    #[test]
    fn qwen_variants_have_disjoint_model_types_so_a_checkpoint_names_one_model() {
        for (index, one) in QWEN_VARIANTS.iter().enumerate() {
            for other in &QWEN_VARIANTS[index + 1..] {
                assert!(
                    one.model_types
                        .iter()
                        .all(|t| !other.model_types.contains(t)),
                    "{} and {} share a model type",
                    one.name,
                    other.name
                );
            }
        }
        assert_eq!(QWEN_VARIANTS.len(), 4);
        let seen = |types: &[&str]| types.iter().map(|t| t.to_string()).collect::<Vec<_>>();
        assert!(QWEN4_35B_A3B.matches_model_type(&seen(&["qwen4_exp", "qwen4_moe"])));
        assert!(QWEN4_35B_A3B.matches_model_type(&seen(&["qwen4_moe_text"])));
        assert!(!QWEN4_35B_A3B.matches_model_type(&seen(&["qwen4_exp", "qwen4_moe_vision"])));
        assert!(!QWEN4_35B_A3B.matches_model_type(&[]));
    }

    #[test]
    fn dense_27b_descriptor_matches_checkpoint_dimensions() {
        let spec = QWEN3_8_27B_DENSE;
        TierAssignment::from_keys(&[], &spec).expect("valid dense family");
        assert_eq!((spec.layers, spec.hidden, spec.vocab), (64, 5120, 248_320));
        assert_eq!((spec.heads_q, spec.heads_kv, spec.head_dim), (24, 4, 256));
        assert_eq!(
            spec.feed_forward,
            Some(DenseMlp {
                intermediate: 17_408,
                context_limit: 262_144,
            })
        );
        assert!(spec.reads_quantization_from_pack());
        let full: Vec<_> = spec
            .layers_attention
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == AttentionKind::Full)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(full, (3..64).step_by(4).collect::<Vec<_>>());
        assert_eq!(spec.linear, QWEN3_8_FLASH_NEXT.linear);
        assert!(!spec.mtp);
        assert_eq!(spec.hyper, None);
    }

    #[test]
    fn q36_keeps_its_moe_descriptor() {
        let spec = QWEN3_6_35B_A3B;
        TierAssignment::from_keys(&[], &spec).expect("valid MoE family");
        assert_eq!(spec.feed_forward, None);
        assert_eq!((spec.experts, spec.top_k), (256, 8));
        assert_eq!((spec.moe_inter, spec.shared_inter), (512, 512));
    }

    #[test]
    fn flash_next_layer_attention_has_48_entries() {
        let spec = qwen3_8_flash_next();
        assert_eq!(spec.name, "qwen3_8_flash_next");
        assert_eq!(spec.layers, 48);
        assert_eq!(spec.layers_attention.len(), 48);
    }

    #[test]
    fn flash_next_places_twelve_qsa_layers_at_the_documented_indices() {
        let spec = qwen3_8_flash_next();
        let qsa: Vec<usize> = spec
            .layers_attention
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == AttentionKind::Qsa)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(qsa.len(), 12);
        assert_eq!(qsa, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]);
    }

    #[test]
    fn flash_next_has_thirty_six_delta_net_layers() {
        let spec = qwen3_8_flash_next();
        let delta = spec
            .layers_attention
            .iter()
            .filter(|kind| **kind == AttentionKind::DeltaNet)
            .count();
        assert_eq!(delta, 36);
    }

    #[test]
    fn flash_next_linear_attention_geometry_matches_the_pinned_dimensions() {
        let linear = qwen3_8_flash_next()
            .linear
            .expect("flash-next delta layers have linear attention dimensions");
        assert_eq!((linear.key_heads, linear.key_head_dim), (16, 128));
        assert_eq!((linear.value_heads, linear.value_head_dim), (48, 128));
        assert_eq!(linear.conv_kernel, 4);
        assert_eq!(linear.key_dim().expect("key width"), 2048);
        assert_eq!(linear.value_dim().expect("value width"), 6144);
        assert_eq!(linear.conv_dim().expect("fused width"), 10_240);
    }

    #[test]
    fn flash_next_expert_count_and_top_k_match() {
        let spec = qwen3_8_flash_next();
        assert_eq!(spec.experts, 512);
        assert_eq!(spec.top_k, 10);
        assert_eq!(spec.moe_inter, 640);
        assert_eq!(spec.shared_inter, 640);
    }

    #[test]
    fn flash_next_hyper_connection_width_is_four_times_hidden() {
        let spec = qwen3_8_flash_next();
        let hyper = spec.hyper.expect("flash-next widens the residual stream");
        assert_eq!(hyper.branches, 4);
        assert_eq!(hyper.rank, 320);
        let width = hyper.width(spec.hidden).expect("hyper width");
        assert_eq!(width, 4 * 2560);
        assert_eq!(width, 10_240);
    }

    #[test]
    fn flash_next_passes_family_validation() {
        TierAssignment::from_keys(&[], &qwen3_8_flash_next()).expect("valid family");
    }

    fn leading(spec: &FamilySpec, layers: u32, width: u32) -> FamilySpec {
        FamilySpec {
            leading_dense: layers,
            leading_dense_inter: width,
            ..*spec
        }
    }

    #[test]
    fn minicpm5_declares_one_leading_dense_layer_and_passes_validation() {
        let spec = MINICPM5_15B_A2_5B;
        TierAssignment::from_keys(&[], &spec).expect("valid family");
        assert_eq!(
            (spec.layers, spec.leading_dense, spec.leading_dense_inter),
            (28, 1, 8192)
        );
        assert_eq!(
            (spec.experts, spec.top_k, spec.moe_inter, spec.shared_inter),
            (160, 16, 512, 512)
        );
        assert_eq!(spec.model_types, &["minicpm5_moe"]);
        assert_eq!(
            spec.router,
            Router::SigmoidTopK {
                bias: true,
                scale: 3.66
            }
        );
    }

    #[test]
    fn a_sigmoid_router_needs_a_positive_scale() {
        for scale in [0.0, -1.0, f32::NAN] {
            let spec = FamilySpec {
                router: Router::SigmoidTopK { bias: true, scale },
                ..MINICPM5_15B_A2_5B
            };
            assert!(validate_family(&spec).is_err(), "scale {scale}");
        }
    }

    #[test]
    fn leading_dense_layers_are_bounded_and_come_with_a_width() {
        let dense_family = leading(&QWEN3_8_27B_DENSE, 1, 8192);
        assert!(validate_family(&dense_family).is_err());
        let too_many = leading(&MINICPM5_15B_A2_5B, 29, 8192);
        assert!(validate_family(&too_many).is_err());
        let no_width = leading(&MINICPM5_15B_A2_5B, 1, 0);
        assert!(validate_family(&no_width).is_err());
        let no_count = leading(&MINICPM5_15B_A2_5B, 0, 8192);
        assert!(validate_family(&no_count).is_err());
        validate_family(&leading(&MINICPM5_15B_A2_5B, 28, 8192)).expect("every layer dense");
    }

    fn shared_test_spec(
        layers_attention: &'static [AttentionKind],
        sliding_window: u32,
        kv_shared_layers: u32,
    ) -> FamilySpec {
        FamilySpec {
            name: "shared_test",
            layers: layers_attention.len() as u32,
            hidden: 8,
            heads_q: 2,
            heads_kv: 1,
            head_dim: 4,
            global_head_dim: 0,
            global_heads_kv: 0,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            model_types: &["shared_test"],
            vocab: 16,
            feed_forward: Some(DenseMlp {
                intermediate: 8,
                context_limit: 128,
            }),
            experts: 0,
            top_k: 0,
            moe_inter: 0,
            shared_inter: 0,
            leading_dense: 0,
            leading_dense_inter: 0,
            quant_bits: 4,
            quant_group: 64,
            act: Act::Silu,
            router: Router::SoftmaxTopK { renorm: true },
            mtp: false,
            layers_attention,
            sliding_window,
            kv_shared_layers,
            kv_donor: None,
            linear: None,
            hyper: None,
            indexer: None,
        }
    }

    #[test]
    fn bolt_layer_attention_has_42_entries() {
        let spec = NEMOTRON_BOLT_E4B;
        assert_eq!(spec.layers, 42);
        assert_eq!(spec.layers_attention.len(), 42);
    }

    #[test]
    fn bolt_places_seven_full_layers_at_the_documented_indices() {
        let full: Vec<usize> = NEMOTRON_BOLT_E4B
            .layers_attention
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == AttentionKind::Full)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(full.len(), 7);
        assert_eq!(full, [5, 11, 17, 23, 29, 35, 41]);
    }

    #[test]
    fn bolt_shares_k_v_across_the_last_eighteen_layers() {
        let spec = NEMOTRON_BOLT_E4B;
        assert_eq!(spec.kv_shared_layers, 18);
        assert_eq!(spec.first_shared_layer(), 24);
        for layer in [24, 25, 28, 30, 40] {
            assert_eq!(spec.shared_kv_source(layer).expect("sliding source"), 22);
        }
        for layer in [29, 35, 41] {
            assert_eq!(spec.shared_kv_source(layer).expect("full source"), 23);
        }
        assert!(spec.shared_kv_source(23).is_err());
    }

    #[test]
    fn bolt_geometry_matches_the_pinned_dimensions() {
        let spec = NEMOTRON_BOLT_E4B;
        assert_eq!((spec.layers, spec.hidden, spec.vocab), (42, 2560, 262_144));
        assert_eq!((spec.heads_q, spec.heads_kv), (8, 2));
        assert_eq!(
            (spec.head_dim, spec.global_head_dim, spec.sliding_window),
            (256, 512, 512)
        );
        assert_eq!(
            spec.feed_forward,
            Some(DenseMlp {
                intermediate: 10_240,
                context_limit: 65_536,
            })
        );
        assert_eq!(spec.act, Act::GeluApprox);
        assert_eq!((spec.linear, spec.hyper, spec.mtp), (None, None, false));
    }

    #[test]
    fn bolt_passes_family_validation() {
        TierAssignment::from_keys(&[], &NEMOTRON_BOLT_E4B).expect("valid family");
    }

    const SHARED_SOURCE_LAYERS: [AttentionKind; 3] = [
        AttentionKind::Sliding,
        AttentionKind::Sliding,
        AttentionKind::Full,
    ];

    #[test]
    fn shared_k_v_without_a_physical_source_is_rejected() {
        // Layer 2 is a shared full-attention layer, but both physical layers are sliding.
        let spec = shared_test_spec(&SHARED_SOURCE_LAYERS, 64, 1);
        let error = TierAssignment::from_keys(&[], &spec).expect_err("no physical source");
        assert!(format!("{error:?}").contains("no physical Full source"));
    }

    #[test]
    fn sliding_layers_and_the_window_are_declared_together() {
        const SLIDING: [AttentionKind; 1] = [AttentionKind::Sliding];
        let without_window = shared_test_spec(&SLIDING, 0, 0);
        assert!(TierAssignment::from_keys(&[], &without_window).is_err());
        const FULL: [AttentionKind; 1] = [AttentionKind::Full];
        let unused_window = shared_test_spec(&FULL, 64, 0);
        assert!(TierAssignment::from_keys(&[], &unused_window).is_err());
    }

    #[test]
    fn shared_helpers_are_safe_on_an_unvalidated_descriptor() {
        // More shared layers than layers: first_shared_layer saturates to 0 and
        // shared_kv_source refuses without underflowing or indexing out of bounds.
        let spec = shared_test_spec(&SHARED_SOURCE_LAYERS, 64, 5);
        assert_eq!(spec.first_shared_layer(), 0);
        for layer in 0..spec.layers {
            assert!(spec.shared_kv_source(layer).is_err());
        }
        assert!(spec.shared_kv_source(spec.layers).is_err());
    }

    #[test]
    fn full_head_dim_resolves_the_zero_selects_head_dim_rule() {
        assert_eq!(NEMOTRON_BOLT_E4B.full_head_dim(), 512);
        let inherited = shared_test_spec(&SHARED_SOURCE_LAYERS, 64, 0);
        assert_eq!(inherited.global_head_dim, 0);
        assert_eq!(inherited.full_head_dim(), inherited.head_dim);
    }

    #[test]
    fn full_heads_kv_resolves_the_zero_selects_rule() {
        assert_eq!(GEMMA4_31B_IT.full_heads_kv(), 4);
        assert_eq!(GEMMA4_31B_IT.heads_kv, 16);
        assert_eq!(
            NEMOTRON_BOLT_E4B.full_heads_kv(),
            NEMOTRON_BOLT_E4B.heads_kv
        );
        let inherited = shared_test_spec(&SHARED_SOURCE_LAYERS, 64, 0);
        assert_eq!(inherited.global_heads_kv, 0);
        assert_eq!(inherited.full_heads_kv(), inherited.heads_kv);
    }

    #[test]
    fn a_global_geometry_needs_a_full_attention_layer() {
        let mut spec = shared_test_spec(&[AttentionKind::Sliding], 64, 0);
        TierAssignment::from_keys(&[], &spec).expect("a sliding-only family is valid");
        spec.global_head_dim = 512;
        assert!(TierAssignment::from_keys(&[], &spec).is_err());
        spec.global_head_dim = 0;
        spec.global_heads_kv = 2;
        let error = TierAssignment::from_keys(&[], &spec).unwrap_err();
        assert!(
            format!("{error:?}").contains("global key/value head count"),
            "{error:?}"
        );
    }

    #[test]
    fn shared_k_v_boundaries_are_validated() {
        const THREE: [AttentionKind; 3] = [
            AttentionKind::Sliding,
            AttentionKind::Sliding,
            AttentionKind::Sliding,
        ];
        // Zero shared layers: every layer stores its own K/V.
        let none_shared = shared_test_spec(&THREE, 64, 0);
        TierAssignment::from_keys(&[], &none_shared).expect("zero shared is valid");
        // All-but-one shared: the single physical sliding layer serves the rest.
        let all_but_one = shared_test_spec(&THREE, 64, 2);
        TierAssignment::from_keys(&[], &all_but_one).expect("all-but-one shared is valid");
        assert_eq!(all_but_one.first_shared_layer(), 1);
        assert_eq!(all_but_one.shared_kv_source(2).expect("source"), 0);
        // Shared across every layer (and beyond) is refused: no physical source.
        for shared in [3, 5] {
            let over = shared_test_spec(&THREE, 64, shared);
            let error = TierAssignment::from_keys(&[], &over).expect_err("shared >= layers");
            assert!(format!("{error:?}").contains("shares K/V across"));
        }
        // All-but-one shared over a kind the physical layer cannot serve is refused.
        let mixed = shared_test_spec(&SHARED_SOURCE_LAYERS, 64, 2);
        let error = TierAssignment::from_keys(&[], &mixed).expect_err("no physical Full source");
        assert!(format!("{error:?}").contains("no physical Full source"));
    }

    #[test]
    fn shared_k_v_over_a_non_attention_layer_is_rejected() {
        // A shared Qsa layer stores no K/V, even with a same-kind physical source.
        const QSA: [AttentionKind; 2] = [AttentionKind::Qsa, AttentionKind::Qsa];
        let spec = shared_test_spec(&QSA, 0, 1);
        let error = TierAssignment::from_keys(&[], &spec).expect_err("Qsa shares no K/V");
        assert!(format!("{error:?}").contains("stores no K/V"));
        // DeltaNet state is not a shareable K/V cache; the kind check precedes the
        // linear-dimension check, so this refuses even without linear dimensions.
        const DELTA: [AttentionKind; 2] = [AttentionKind::DeltaNet, AttentionKind::DeltaNet];
        let spec = shared_test_spec(&DELTA, 0, 1);
        let error = TierAssignment::from_keys(&[], &spec).expect_err("DeltaNet shares no K/V");
        assert!(format!("{error:?}").contains("stores no K/V"));
    }

    const DONOR_LAYERS: [AttentionKind; 5] = [
        AttentionKind::Qsa,
        AttentionKind::Qsa,
        AttentionKind::Full,
        AttentionKind::Qsa,
        AttentionKind::Qsa,
    ];

    static FORWARD_CONSUMERS: [(u32, u32); 1] = [(0, 3)];
    static SELF_CONSUMERS: [(u32, u32); 1] = [(2, 2)];
    static CHAIN_CONSUMERS: [(u32, u32); 2] = [(0, 3), (3, 4)];
    static MISMATCH_CONSUMERS: [(u32, u32); 1] = [(0, 2)];
    static UNORDERED_CONSUMERS: [(u32, u32); 2] = [(3, 4), (0, 3)];
    static OUTSIDE_CONSUMERS: [(u32, u32); 1] = [(0, 9)];
    static DELTA_CONSUMERS: [(u32, u32); 1] = [(0, 1)];
    static SLIDING_CONSUMERS: [(u32, u32); 1] = [(0, 1)];

    /// A five-layer family whose layer 0 reads layer 3 as its donor, so the donor sits after its
    /// consumer.
    fn donor_spec(consumers: &'static [(u32, u32)], window: u32, sink: u32) -> FamilySpec {
        let mut spec = shared_test_spec(&DONOR_LAYERS, 0, 0);
        spec.kv_donor = Some(KvDonorTopology {
            consumers,
            window,
            sink,
        });
        spec
    }

    #[test]
    fn a_forward_donor_reference_validates() {
        let spec = donor_spec(&FORWARD_CONSUMERS, 2_048, 1_024);
        spec.validate_kv_donor().expect("a forward reference");
        assert_eq!(spec.kv_donor_source(0), Some(3));
        assert_eq!(spec.kv_donor_source(3), None);
        TierAssignment::from_keys(&[], &spec).expect("the checkpoint validator accepts it");
    }

    #[test]
    fn a_donor_topology_refuses_a_self_reference() {
        let error = donor_spec(&SELF_CONSUMERS, 2_048, 1_024)
            .validate_kv_donor()
            .expect_err("a self reference");
        assert!(
            format!("{error:?}").contains("its own KV donor"),
            "{error:?}"
        );
    }

    #[test]
    fn a_donor_topology_refuses_a_consumer_donor_chain() {
        let error = donor_spec(&CHAIN_CONSUMERS, 2_048, 1_024)
            .validate_kv_donor()
            .expect_err("a donor that is itself a consumer");
        assert!(
            format!("{error:?}").contains("is itself a KV consumer"),
            "{error:?}"
        );
    }

    #[test]
    fn a_donor_topology_refuses_a_kind_mismatch() {
        let error = donor_spec(&MISMATCH_CONSUMERS, 2_048, 1_024)
            .validate_kv_donor()
            .expect_err("a Qsa consumer over a Full donor");
        assert!(
            format!("{error:?}").contains("of kind Qsa reads donor layer 2 of kind Full"),
            "{error:?}"
        );
    }

    #[test]
    fn a_donor_topology_refuses_a_layer_without_k_v() {
        const DELTA: [AttentionKind; 2] = [AttentionKind::DeltaNet, AttentionKind::DeltaNet];
        let mut spec = shared_test_spec(&DELTA, 0, 0);
        spec.kv_donor = Some(KvDonorTopology {
            consumers: &DELTA_CONSUMERS,
            window: 2_048,
            sink: 1_024,
        });
        let error = spec
            .validate_kv_donor()
            .expect_err("DeltaNet stores no K/V");
        assert!(format!("{error:?}").contains("stores no K/V"), "{error:?}");
    }

    #[test]
    fn a_donor_topology_refuses_a_shared_k_v_layer() {
        // Layers 3 and 4 are shared-K/V layers, so they store no K/V of their own.
        let mut spec = shared_test_spec(&DONOR_LAYERS, 0, 2);
        spec.kv_donor = Some(KvDonorTopology {
            consumers: &FORWARD_CONSUMERS,
            window: 2_048,
            sink: 1_024,
        });
        let error = spec
            .validate_kv_donor()
            .expect_err("a shared layer stores no K/V of its own");
        assert!(
            format!("{error:?}").contains("shared-K/V layer"),
            "{error:?}"
        );
    }

    #[test]
    fn a_donor_topology_refuses_a_zero_window() {
        let error = donor_spec(&FORWARD_CONSUMERS, 0, 1_024)
            .validate_kv_donor()
            .expect_err("a zero window");
        assert!(format!("{error:?}").contains("zero window"), "{error:?}");
    }

    #[test]
    fn a_donor_topology_refuses_an_empty_consumer_list() {
        let error = donor_spec(&[], 2_048, 1_024)
            .validate_kv_donor()
            .expect_err("no consumers");
        assert!(format!("{error:?}").contains("no consumers"), "{error:?}");
    }

    #[test]
    fn a_donor_topology_refuses_a_sliding_donor() {
        const SLIDING: [AttentionKind; 2] = [AttentionKind::Sliding, AttentionKind::Sliding];
        let mut spec = shared_test_spec(&SLIDING, 64, 0);
        spec.kv_donor = Some(KvDonorTopology {
            consumers: &SLIDING_CONSUMERS,
            window: 2_048,
            sink: 1_024,
        });
        let error = spec
            .validate_kv_donor()
            .expect_err("a sliding layer keeps no long-range K/V");
        assert!(
            format!("{error:?}").contains("keeps no long-range K/V"),
            "{error:?}"
        );
    }

    #[test]
    fn a_donor_topology_refuses_unordered_consumers() {
        let error = donor_spec(&UNORDERED_CONSUMERS, 2_048, 1_024)
            .validate_kv_donor()
            .expect_err("consumers out of order");
        assert!(
            format!("{error:?}").contains("out of order or twice"),
            "{error:?}"
        );
    }

    #[test]
    fn a_donor_topology_refuses_a_layer_outside_the_layer_count() {
        let error = donor_spec(&OUTSIDE_CONSUMERS, 2_048, 1_024)
            .validate_kv_donor()
            .expect_err("a layer outside the layer count");
        assert!(
            format!("{error:?}").contains("outside the layer count"),
            "{error:?}"
        );
    }

    #[test]
    fn the_checkpoint_validator_refuses_a_broken_donor_topology() {
        let spec = donor_spec(&SELF_CONSUMERS, 2_048, 1_024);
        assert!(TierAssignment::from_keys(&[], &spec).is_err());
    }

    #[test]
    fn a_family_without_a_donor_topology_is_unchanged() {
        assert!(NEMOTRON_BOLT_E4B.kv_donor.is_none());
        NEMOTRON_BOLT_E4B
            .validate_kv_donor()
            .expect("no topology is valid");
        assert_eq!(NEMOTRON_BOLT_E4B.kv_donor_source(24), None);
    }

    #[test]
    fn global_head_dim_requires_a_full_attention_layer() {
        const SLIDING: [AttentionKind; 2] = [AttentionKind::Sliding, AttentionKind::Sliding];
        let mut spec = shared_test_spec(&SLIDING, 64, 0);
        spec.global_head_dim = 512;
        let error = TierAssignment::from_keys(&[], &spec).expect_err("no full layer");
        assert!(format!("{error:?}").contains("without a full-attention layer"));
        // A full-attention layer carries the global head dimension.
        const MIXED: [AttentionKind; 2] = [AttentionKind::Sliding, AttentionKind::Full];
        let mut spec = shared_test_spec(&MIXED, 64, 0);
        spec.global_head_dim = 512;
        TierAssignment::from_keys(&[], &spec).expect("full layer carries the global head dim");
    }
}
