//! Causal rolling-prefix KV chunk identity and per-block dirty-version tracking.
//!
//! Binds every parked or peer-cached KV block to its full causal prefix,
//! model/tokenizer/adapter/layout/tenant namespace, and recurrent basis. This module maintains a
//! monotonic per-block version so modified, appended, overwritten, or truncated hot blocks never
//! match stale cached copies.

use sha2::{Digest, Sha256};

use super::dormant_stage::ChunkId;
use crate::EngError;
use crate::family::kv_format::{KvFormat, KvTransformMeta};
use crate::weights::{GgufHeader, MetaValue};

const NS_DOMAIN: &[u8] = b"fifi-causal-kv-ns-v1";
const ROPE_LAYOUT_DOMAIN: &[u8] = b"fifi-rope-layout-v1";
const PREFIX_CHAIN_DOMAIN: &[u8] = b"fifi-prefix-chain-v1";
const LAYER_CHUNK_DOMAIN: &[u8] = b"fifi-layer-chunk-v1";
const RAW_EMBED_ROW_DOMAIN: &[u8] = b"fifi-raw-embed-row-v1";
const GDN_ZERO_BASIS_DOMAIN: &[u8] = b"fifi-gdn-zero-basis-v1";
const GDN_STEP_BASIS_DOMAIN: &[u8] = b"fifi-gdn-step-basis-v1";
const GGUF_MODEL_DOMAIN: &[u8] = b"fifi-gguf-model-v1";
const GGUF_TOKENIZER_DOMAIN: &[u8] = b"fifi-gguf-tokenizer-v1";
const TENANT_SCOPE_DOMAIN: &[u8] = b"fifi-tenant-scope-v1\0";
const CASSETTE_GEN_DOMAIN: &[u8] = b"fifi-cassette-gen-v1\0";
const PARK_TEMPLATE_DOMAIN: &[u8] = b"fifi-park-template-v1\0";
const STEP_TEXT_TOK_DOMAIN: &[u8] = b"fifi-step-state-tok-v1";
const STEP_TEXT_TMPL_DOMAIN: &[u8] = b"fifi-step-state-tmpl-v1";
const OPAQUE_MODEL_DOMAIN: &[u8] = b"fifi-opaque-model-v1\0";
const BOLT_COW_LAYOUT_DOMAIN: &[u8] = b"fifi-bolt-cow-layout-v1\0";

/// Domain-separated 32-byte digest for a canonical tenant or trusted shared-namespace label.
pub(crate) fn tenant_scope_digest(scope: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(TENANT_SCOPE_DOMAIN);
    h.update(scope.as_bytes());
    h.finalize().into()
}

/// Returns `[0u8; 32]` for unscoped input (`None` or empty). Otherwise returns
/// [`tenant_scope_digest`].
pub(crate) fn optional_tenant_scope_digest(scope: Option<&str>) -> [u8; 32] {
    scope
        .filter(|s| !s.is_empty())
        .map(tenant_scope_digest)
        .unwrap_or([0u8; 32])
}

/// Domain-separated 32-byte digest binding both tokenizer and chat-template/adapter identities
/// for [`crate::family::parking::ParkIdentity::template`].
pub(crate) fn park_template_digest(
    tokenizer_digest: [u8; 32],
    adapter_digest: [u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(PARK_TEMPLATE_DOMAIN);
    h.update(tokenizer_digest);
    h.update(adapter_digest);
    h.finalize().into()
}

/// Domain-separated `(tokenizer_digest, adapter_digest)` derived from
/// [`crate::tokenizer::TokenizerIdentity`] and an optional GGUF tokenizer header digest
/// (`[0u8; 32]` for an absent header).
pub(crate) fn step_text_digests(
    gguf_tok_digest: [u8; 32],
    text_identity: &crate::tokenizer::TokenizerIdentity,
) -> ([u8; 32], [u8; 32]) {
    let mut tok_h = Sha256::new();
    tok_h.update(STEP_TEXT_TOK_DOMAIN);
    tok_h.update(gguf_tok_digest);
    tok_h.update(text_identity.tokenizer_json);
    tok_h.update(text_identity.tokenizer_config_json);

    let mut tmpl_h = Sha256::new();
    tmpl_h.update(STEP_TEXT_TMPL_DOMAIN);
    tmpl_h.update(text_identity.chat_template_jinja);
    tmpl_h.update(text_identity.generation_config_json);

    (tok_h.finalize().into(), tmpl_h.finalize().into())
}

/// Domain-separated SHA-256 digest of an opaque weights/model identity string (no XOR folding).
pub(crate) fn opaque_model_digest(family_tag: &str, identity: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(OPAQUE_MODEL_DOMAIN);
    h.update((family_tag.len() as u64).to_le_bytes());
    h.update(family_tag.as_bytes());
    h.update((identity.len() as u64).to_le_bytes());
    h.update(identity.as_bytes());
    h.finalize().into()
}

/// Structural and active-arithmetic inputs defining a GPU CoW [`CausalNamespaceSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GpuCowLayoutTerms {
    pub(crate) global_layers: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) block_tokens: usize,
    pub(crate) attn_split: bool,
    pub(crate) attn_splits: usize,
    pub(crate) wide_prefill: bool,
    pub(crate) fp_tc: bool,
    pub(crate) codebook_prefill: bool,
    pub(crate) sub256_prefill: bool,
    pub(crate) kv_format: KvFormat,
    pub(crate) kv_transform: KvTransformMeta,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) type BoltCowLayoutTerms = GpuCowLayoutTerms;

impl GpuCowLayoutTerms {
    pub(crate) fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(BOLT_COW_LAYOUT_DOMAIN);
        h.update((self.global_layers as u64).to_le_bytes());
        h.update((self.kv_heads as u64).to_le_bytes());
        h.update((self.head_dim as u64).to_le_bytes());
        h.update((self.block_tokens as u64).to_le_bytes());
        h.update([u8::from(self.attn_split)]);
        h.update((self.attn_splits as u64).to_le_bytes());
        h.update([
            u8::from(self.wide_prefill),
            u8::from(self.fp_tc),
            u8::from(self.codebook_prefill),
            u8::from(self.sub256_prefill),
        ]);
        // Pools projected at two KV precisions on one weights identity, or shared pools, must not alias.
        h.update(encode_kv_format_tag(self.kv_format));
        h.update(encode_kv_transform_tag(self.kv_transform));
        h.finalize().into()
    }
}

/// Builds a cryptographically domain-separated [`ScopedCausalNamespace`] for any shared GPU CoW
/// physical KV block pool under `family_domain` (e.g. `"gemma4.bolt"`).
pub(crate) fn gpu_cow_scoped_namespace(
    family_domain: &str,
    weights_identity: &str,
    text: Option<&crate::tokenizer::TokenizerIdentity>,
    terms: GpuCowLayoutTerms,
    tenant_scope: Option<&str>,
) -> ScopedCausalNamespace {
    ScopedCausalNamespace::new(gpu_cow_namespace_spec(
        family_domain,
        weights_identity,
        text,
        terms,
        tenant_scope,
    ))
}

/// Builds a cryptographically domain-separated [`ScopedCausalNamespace`] for Bolt's GPU CoW pool.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn bolt_cow_scoped_namespace(
    weights_identity: &str,
    text: Option<&crate::tokenizer::TokenizerIdentity>,
    terms: GpuCowLayoutTerms,
    tenant_scope: Option<&str>,
) -> ScopedCausalNamespace {
    gpu_cow_scoped_namespace("gemma4.bolt", weights_identity, text, terms, tenant_scope)
}

/// Dynamic [`CausalNamespaceSpec`] pairing cached digest with text/tenant rebinding helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScopedCausalNamespace {
    spec: CausalNamespaceSpec,
    cassette_generation: u64,
    digest: [u8; 32],
}

impl ScopedCausalNamespace {
    pub(crate) fn new(spec: CausalNamespaceSpec) -> Self {
        let digest = *CausalChunkNamespace::from_spec(&spec).as_bytes();
        Self {
            spec,
            cassette_generation: 0,
            digest,
        }
    }

    pub(crate) fn digest(&self) -> [u8; 32] {
        self.digest
    }

    fn recompute_digest(&mut self) {
        let base = *CausalChunkNamespace::from_spec(&self.spec).as_bytes();
        if self.cassette_generation == 0 {
            self.digest = base;
            return;
        }
        let mut h = Sha256::new();
        h.update(CASSETTE_GEN_DOMAIN);
        h.update(base);
        h.update(self.cassette_generation.to_le_bytes());
        self.digest = h.finalize().into();
    }

    pub(crate) fn bind_text(&mut self, text: &crate::tokenizer::TokenizerIdentity) {
        let (tok, adapter) = step_text_digests([0u8; 32], text);
        self.spec.tokenizer_digest = tok;
        self.spec.adapter_digest = adapter;
        self.recompute_digest();
    }

    pub(crate) fn set_tenant_scope(&mut self, scope: Option<&str>) {
        self.spec.tenant_scope = optional_tenant_scope_digest(scope);
        self.recompute_digest();
    }

    pub(crate) fn set_cassette_generation(&mut self, generation: u64) {
        self.cassette_generation = generation;
        self.recompute_digest();
    }
}

/// Builds a cryptographically domain-separated [`CausalNamespaceSpec`] for a shared GPU CoW pool.
pub(crate) fn gpu_cow_namespace_spec(
    family_domain: &str,
    weights_identity: &str,
    text: Option<&crate::tokenizer::TokenizerIdentity>,
    terms: GpuCowLayoutTerms,
    tenant_scope: Option<&str>,
) -> CausalNamespaceSpec {
    let (tokenizer_digest, adapter_digest) = text
        .map(|t| step_text_digests([0u8; 32], t))
        .unwrap_or(([0u8; 32], [0u8; 32]));
    CausalNamespaceSpec {
        model_digest: opaque_model_digest(family_domain, weights_identity),
        tokenizer_digest,
        adapter_digest,
        rope_and_layout_digest: terms.digest(),
        tenant_scope: optional_tenant_scope_digest(tenant_scope),
    }
}

/// Builds a cryptographically domain-separated [`CausalNamespaceSpec`] for Bolt's GPU CoW pool.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn bolt_cow_namespace_spec(
    weights_identity: &str,
    text: Option<&crate::tokenizer::TokenizerIdentity>,
    terms: GpuCowLayoutTerms,
    tenant_scope: Option<&str>,
) -> CausalNamespaceSpec {
    gpu_cow_namespace_spec("gemma4.bolt", weights_identity, text, terms, tenant_scope)
}

/// One sequence element in [`RollingPrefixChain`]. Real token IDs and raw-embedding digests live
/// in separate domain-tagged channels so raw-embedding rows can never collide with `u32` token IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SequenceAtom {
    TokenId(u32),
    RawEmbedDigest([u8; 32]),
}

/// Full SHA-256 digest of a raw embedding row (`"fifi-raw-embed-row-v1"`).
pub(crate) fn raw_embed_digest(embed_row: &[f32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(RAW_EMBED_ROW_DOMAIN);
    h.update((embed_row.len() as u64).to_le_bytes());
    for &val in embed_row {
        h.update(val.to_bits().to_le_bytes());
    }
    h.finalize().into()
}

/// Domain-separated initial recurrent-state basis for zeroed initial GDN/conv state.
pub(crate) fn gdn_zero_basis() -> [u8; 32] {
    Sha256::digest(GDN_ZERO_BASIS_DOMAIN).into()
}

/// Advances `prev_basis` across a full committed block for `delta_slots > 0`.
pub(crate) fn advance_recurrent_basis(
    prev_basis: [u8; 32],
    block_rolling_digest: [u8; 32],
    delta_slots: usize,
) -> [u8; 32] {
    if delta_slots == 0 {
        return prev_basis;
    }
    let mut h = Sha256::new();
    h.update(GDN_STEP_BASIS_DOMAIN);
    h.update(prev_basis);
    h.update(block_rolling_digest);
    h.update((delta_slots as u64).to_le_bytes());
    h.finalize().into()
}

/// Extracts distinct domain-separated `(model_digest, tokenizer_digest)` from a parsed GGUF header.
pub(crate) fn gguf_model_and_tokenizer_digests(header: &GgufHeader) -> ([u8; 32], [u8; 32]) {
    let hdr_sha = header.header_sha256();
    let mut model_h = Sha256::new();
    model_h.update(GGUF_MODEL_DOMAIN);
    model_h.update(hdr_sha);
    model_h.update(header.file_len().to_le_bytes());
    model_h.update(header.header_len().to_le_bytes());
    let model_digest = model_h.finalize().into();

    let mut tok_h = Sha256::new();
    tok_h.update(GGUF_TOKENIZER_DOMAIN);
    let mut saw_tok_meta = false;
    for (key, value) in header.metadata() {
        if !key.starts_with("tokenizer.") {
            continue;
        }
        saw_tok_meta = true;
        tok_h.update((key.len() as u64).to_le_bytes());
        tok_h.update(key.as_bytes());
        match value {
            MetaValue::U8(v) => tok_h.update([1, *v]),
            MetaValue::I8(v) => tok_h.update([2, *v as u8]),
            MetaValue::U16(v) => {
                tok_h.update([3]);
                tok_h.update(v.to_le_bytes());
            }
            MetaValue::I16(v) => {
                tok_h.update([4]);
                tok_h.update(v.to_le_bytes());
            }
            MetaValue::U32(v) => {
                tok_h.update([5]);
                tok_h.update(v.to_le_bytes());
            }
            MetaValue::I32(v) => {
                tok_h.update([6]);
                tok_h.update(v.to_le_bytes());
            }
            MetaValue::F32(v) => {
                tok_h.update([7]);
                tok_h.update(v.to_bits().to_le_bytes());
            }
            MetaValue::Bool(v) => tok_h.update([8, u8::from(*v)]),
            MetaValue::String(s) => {
                tok_h.update([9]);
                tok_h.update((s.len() as u64).to_le_bytes());
                tok_h.update(s.as_bytes());
            }
            MetaValue::U64(v) => {
                tok_h.update([10]);
                tok_h.update(v.to_le_bytes());
            }
            MetaValue::I64(v) => {
                tok_h.update([11]);
                tok_h.update(v.to_le_bytes());
            }
            MetaValue::F64(v) => {
                tok_h.update([12]);
                tok_h.update(v.to_bits().to_le_bytes());
            }
            MetaValue::Array(arr) => {
                tok_h.update([13]);
                tok_h.update(arr.elem_type.to_le_bytes());
                tok_h.update(arr.len.to_le_bytes());
                tok_h.update(arr.byte_range.start.to_le_bytes());
                tok_h.update(arr.byte_range.end.to_le_bytes());
                tok_h.update(hdr_sha);
            }
        }
    }
    if !saw_tok_meta {
        tok_h.update(b"no-tokenizer-metadata");
    }
    let tokenizer_digest = tok_h.finalize().into();
    (model_digest, tokenizer_digest)
}

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("chunk_identity: {}", detail.into()))
}

pub(crate) fn encode_kv_format_tag(fmt: KvFormat) -> [u8; 9] {
    let mut out = [0u8; 9];
    match fmt {
        KvFormat::F16 => out[0] = 1,
        KvFormat::F32 => out[0] = 2,
        KvFormat::Bf16 => out[0] = 3,
        KvFormat::Int8 { group, scale_bytes } => {
            out[0] = 4;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&scale_bytes.to_le_bytes());
        }
        KvFormat::Int4 { group, scale_bytes } => {
            out[0] = 5;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&scale_bytes.to_le_bytes());
        }
        KvFormat::Affine8 { group, param_bytes } => {
            out[0] = 6;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&param_bytes.to_le_bytes());
        }
        KvFormat::Int4Asym { group, param_bytes } => {
            out[0] = 7;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&param_bytes.to_le_bytes());
        }
        KvFormat::Int6 { group, scale_bytes } => {
            out[0] = 8;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&scale_bytes.to_le_bytes());
        }
        KvFormat::Int5 { group, scale_bytes } => {
            out[0] = 9;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&scale_bytes.to_le_bytes());
        }
        KvFormat::Fp8E4m3 { group, scale_bytes } => {
            out[0] = 10;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&scale_bytes.to_le_bytes());
        }
        KvFormat::MxFp8 { group } => {
            out[0] = 11;
            out[1..5].copy_from_slice(&group.to_le_bytes());
        }
        KvFormat::MxFp4 { group } => {
            out[0] = 12;
            out[1..5].copy_from_slice(&group.to_le_bytes());
        }
        KvFormat::NvFp4 {
            group,
            global_scale_bytes,
        } => {
            out[0] = 13;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&global_scale_bytes.to_le_bytes());
        }
        KvFormat::Int3Qjl {
            group,
            scale_bytes,
            qjl_bits,
        } => {
            out[0] = 14;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..7].copy_from_slice(&(scale_bytes as u16).to_le_bytes());
            out[7..9].copy_from_slice(&(qjl_bits as u16).to_le_bytes());
        }
    }
    out
}

/// Fixed 16-byte canonical encoding of KV basis, diagonal sign configuration, sink policy, and
/// stored representation.
#[allow(
    dead_code,
    reason = "used by transformed KV chunk namespace builders and compatibility tests"
)]
pub(crate) fn encode_kv_transform_tag(meta: crate::family::kv_format::KvTransformMeta) -> [u8; 16] {
    meta.encode_bytes()
}

pub(crate) fn encode_optional_kv_format_tag(fmt: Option<KvFormat>) -> [u8; 9] {
    match fmt {
        Some(f) => encode_kv_format_tag(f),
        None => [0u8; 9],
    }
}

/// Geometry and RoPE parameters hashed into `rope_and_layout_digest`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RopeAndLayoutSpec {
    pub(crate) k_format: KvFormat,
    pub(crate) v_format: KvFormat,
    pub(crate) heads_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) block_tokens: usize,
    pub(crate) attend_slots: usize,
    pub(crate) delta_slots: usize,
    pub(crate) rot_dims: usize,
    pub(crate) rope_sections: [usize; 4],
    pub(crate) freq_base: f32,
    pub(crate) rope_factor: f32,
    pub(crate) original_context: usize,
}

impl RopeAndLayoutSpec {
    pub(crate) fn digest(&self) -> [u8; 32] {
        self.digest_optional_v(true)
    }

    /// Computes a domain-separated layout digest for single-plane attention (`value_buffer == None`).
    pub(crate) fn digest_single_plane(&self) -> [u8; 32] {
        self.digest_optional_v(false)
    }

    pub(crate) fn digest_optional_v(&self, include_v: bool) -> [u8; 32] {
        self.digest_with_transform(include_v, crate::family::kv_format::KvTransformMeta::NONE)
    }

    /// Computes a Honeycomb layout digest incorporating basis, sign configuration, quantization
    /// format, sink-preservation policy, and stored representation. For `transform` equal to
    /// [`KvTransformMeta::NONE`], matches [`Self::digest_optional_v`] and preserves existing
    /// unrotated chunk namespaces.
    pub(crate) fn digest_with_transform(
        &self,
        include_v: bool,
        transform: crate::family::kv_format::KvTransformMeta,
    ) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(ROPE_LAYOUT_DOMAIN);
        h.update(encode_kv_format_tag(self.k_format));
        h.update(encode_optional_kv_format_tag(
            include_v.then_some(self.v_format),
        ));
        h.update((self.heads_kv as u64).to_le_bytes());
        h.update((self.head_dim as u64).to_le_bytes());
        h.update((self.block_tokens as u64).to_le_bytes());
        h.update((self.attend_slots as u64).to_le_bytes());
        h.update((self.delta_slots as u64).to_le_bytes());
        h.update((self.rot_dims as u64).to_le_bytes());
        for s in self.rope_sections {
            h.update((s as u64).to_le_bytes());
        }
        h.update(self.freq_base.to_bits().to_le_bytes());
        h.update(self.rope_factor.to_bits().to_le_bytes());
        h.update((self.original_context as u64).to_le_bytes());
        if !transform.is_none() {
            h.update(b"fifi-kv-transform-v1");
            h.update(encode_kv_transform_tag(transform));
        }
        h.finalize().into()
    }
}

/// Five domain-separating digests defining a [`CausalChunkNamespace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CausalNamespaceSpec {
    pub(crate) model_digest: [u8; 32],
    pub(crate) tokenizer_digest: [u8; 32],
    pub(crate) adapter_digest: [u8; 32],
    pub(crate) rope_and_layout_digest: [u8; 32],
    pub(crate) tenant_scope: [u8; 32],
}

impl CausalNamespaceSpec {
    /// Returns a copy of this namespace spec bound to canonical tenant/namespace `scope`.
    pub(crate) fn with_tenant_scope(mut self, scope: &str) -> Self {
        self.tenant_scope = tenant_scope_digest(scope);
        self
    }
}

/// Domain-separated SHA-256 namespace binding causal KV chunks to model, tokenizer, adapter,
/// RoPE/layout geometry, and tenant scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CausalChunkNamespace {
    digest: [u8; 32],
}

impl CausalChunkNamespace {
    pub(crate) fn from_spec(spec: &CausalNamespaceSpec) -> Self {
        let mut h = Sha256::new();
        h.update(NS_DOMAIN);
        h.update(spec.model_digest);
        h.update(spec.tokenizer_digest);
        h.update(spec.adapter_digest);
        h.update(spec.rope_and_layout_digest);
        h.update(spec.tenant_scope);
        Self {
            digest: h.finalize().into(),
        }
    }

    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.digest
    }
}

/// Causal identity and dirty-version state for a single logical token block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockChainEntry {
    pub(crate) block_idx: usize,
    pub(crate) valid_tokens: usize,
    pub(crate) recurrent_basis: [u8; 32],
    pub(crate) rolling_digest: [u8; 32],
    pub(crate) version: u64,
}

impl BlockChainEntry {
    /// Derives the layer-specific [`ChunkId`] for `layer_slot`.
    pub(crate) fn chunk_id(&self, layer_slot: usize) -> ChunkId {
        let mut h = Sha256::new();
        h.update(LAYER_CHUNK_DOMAIN);
        h.update(self.rolling_digest);
        h.update((layer_slot as u64).to_le_bytes());
        h.finalize().into()
    }
}

fn compute_block_digest(
    prev_or_namespace: &[u8; 32],
    block_idx: usize,
    valid_tokens: usize,
    recurrent_basis: &[u8; 32],
    atoms: &[SequenceAtom],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(PREFIX_CHAIN_DOMAIN);
    h.update(prev_or_namespace);
    h.update((block_idx as u64).to_le_bytes());
    h.update((valid_tokens as u32).to_le_bytes());
    h.update(recurrent_basis);
    for &atom in atoms {
        match atom {
            SequenceAtom::TokenId(tok) => {
                h.update([0x01]);
                h.update(tok.to_le_bytes());
            }
            SequenceAtom::RawEmbedDigest(raw_digest) => {
                h.update([0x02]);
                h.update(raw_digest);
            }
        }
    }
    h.finalize().into()
}

/// Tracks causal rolling-prefix digests and per-block dirty versions across token blocks of
/// uniform width `block_tokens`.
#[derive(Clone, Debug)]
pub(crate) struct RollingPrefixChain {
    namespace: CausalChunkNamespace,
    block_tokens: usize,
    atoms: Vec<SequenceAtom>,
    blocks: Vec<BlockChainEntry>,
    // Monotonic ceiling per logical block index so dropped/rewound blocks never reuse an older
    // version number if written again.
    high_water_versions: Vec<u64>,
}

impl RollingPrefixChain {
    pub(crate) fn new(
        namespace: CausalChunkNamespace,
        block_tokens: usize,
    ) -> Result<Self, EngError> {
        if block_tokens == 0 || !block_tokens.is_power_of_two() {
            return Err(bad_request(format!(
                "block_tokens ({block_tokens}) must be a positive power of two"
            )));
        }
        Ok(Self {
            namespace,
            block_tokens,
            atoms: Vec::new(),
            blocks: Vec::new(),
            high_water_versions: Vec::new(),
        })
    }

    pub(crate) fn namespace(&self) -> CausalChunkNamespace {
        self.namespace
    }

    pub(crate) fn set_namespace(&mut self, namespace: CausalChunkNamespace) {
        if self.namespace != namespace {
            self.namespace = namespace;
            self.reset();
        }
    }

    pub(crate) fn committed_tokens(&self) -> usize {
        self.atoms.len()
    }

    #[cfg(test)]
    pub(crate) fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub(crate) fn block(&self, block_idx: usize) -> Option<&BlockChainEntry> {
        self.blocks.get(block_idx)
    }

    pub(crate) fn chunk_id(&self, block_idx: usize, layer_slot: usize) -> Option<ChunkId> {
        self.blocks
            .get(block_idx)
            .map(|entry| entry.chunk_id(layer_slot))
    }

    pub(crate) fn id_and_version(
        &self,
        block_idx: usize,
        layer_slot: usize,
    ) -> Option<(ChunkId, u64)> {
        self.blocks
            .get(block_idx)
            .map(|entry| (entry.chunk_id(layer_slot), entry.version))
    }

    pub(crate) fn valid_tokens(&self, block_idx: usize) -> Option<usize> {
        self.blocks.get(block_idx).map(|entry| entry.valid_tokens)
    }

    /// Clears all active tokens and block entries while preserving per-block high-water versions.
    pub(crate) fn reset(&mut self) {
        self.atoms.clear();
        self.blocks.clear();
    }

    /// Increments the dirty version for an active `block_idx`, invalidating any parked entry.
    pub(crate) fn invalidate_block(&mut self, block_idx: usize) -> Option<u64> {
        if block_idx >= self.blocks.len() {
            return None;
        }
        let next_v = self.next_version_for(block_idx);
        self.blocks[block_idx].version = next_v;
        Some(next_v)
    }

    /// Rewinds committed sequence to `kept_tokens`.
    ///
    /// Full blocks `< kept_tokens / block_tokens` keep their exact `(ChunkId, version)`. For
    /// `kept_tokens` inside a block (`kept_tokens % block_tokens != 0`), increments that block's
    /// `version` and refreshes its `recurrent_basis` via `partial_basis_for(b, prev_digest)`. This
    /// never preserves a stale pre-truncation basis. Blocks strictly past that block drop. Returns
    /// all invalidated or dropped block indices.
    pub(crate) fn rewind_to(
        &mut self,
        kept_tokens: usize,
        mut partial_basis_for: impl FnMut(usize, Option<&BlockChainEntry>) -> [u8; 32],
    ) -> Vec<usize> {
        if kept_tokens >= self.atoms.len() {
            return Vec::new();
        }
        let old_blocks = self.blocks.len();
        self.atoms.truncate(kept_tokens);
        let full_blocks = kept_tokens / self.block_tokens;
        let rem = kept_tokens % self.block_tokens;
        if rem > 0 {
            let b = full_blocks;
            let version = self.next_version_for(b);
            let start = b * self.block_tokens;
            let prev = self.prev_digest(b);
            let prev_entry = if b == 0 { None } else { self.blocks.get(b - 1) };
            let basis = partial_basis_for(b, prev_entry);
            let rolling_digest =
                compute_block_digest(&prev, b, rem, &basis, &self.atoms[start..start + rem]);
            let entry = &mut self.blocks[b];
            entry.valid_tokens = rem;
            entry.recurrent_basis = basis;
            entry.rolling_digest = rolling_digest;
            entry.version = version;
            self.blocks.truncate(b + 1);
            (b..old_blocks).collect()
        } else {
            self.blocks.truncate(full_blocks);
            (full_blocks..old_blocks).collect()
        }
    }

    /// Writes `new_atoms` starting at `p0 <= committed_tokens`.
    ///
    /// Returns block indices that already existed and were overwritten, truncated, or appended to
    /// (dirty blocks whose previously parked cache entries must be invalidated).
    pub(crate) fn write_atoms_at(
        &mut self,
        p0: usize,
        new_atoms: &[SequenceAtom],
        mut recurrent_basis_of: impl FnMut(usize, Option<&BlockChainEntry>) -> [u8; 32],
    ) -> Result<Vec<usize>, EngError> {
        if p0 > self.atoms.len() {
            return Err(bad_request(format!(
                "causal prefix gap: write at p0={p0} exceeds committed_tokens={}",
                self.atoms.len()
            )));
        }
        if new_atoms.is_empty() {
            return Ok(Vec::new());
        }
        let mut dirty = if p0 < self.atoms.len() {
            self.rewind_to(p0, &mut recurrent_basis_of)
        } else {
            Vec::new()
        };

        self.atoms.extend_from_slice(new_atoms);
        let mut pos = p0;
        while pos < self.atoms.len() {
            let b = pos / self.block_tokens;
            let block_start = b * self.block_tokens;
            let block_end = ((b + 1) * self.block_tokens).min(self.atoms.len());
            let valid = block_end - block_start;
            let basis = {
                let prev_entry = if b == 0 { None } else { self.blocks.get(b - 1) };
                recurrent_basis_of(b, prev_entry)
            };

            if b < self.blocks.len() {
                // Growing an existing partial block invalidates any parked entry for it.
                if self.blocks[b].valid_tokens >= self.block_tokens {
                    return Err(bad_request(format!(
                        "internal invariant broken: block {b} already full on append"
                    )));
                }
                let version = self.next_version_for(b);
                let prev = self.prev_digest(b);
                let rolling_digest = compute_block_digest(
                    &prev,
                    b,
                    valid,
                    &basis,
                    &self.atoms[block_start..block_end],
                );
                let entry = &mut self.blocks[b];
                entry.valid_tokens = valid;
                entry.recurrent_basis = basis;
                entry.rolling_digest = rolling_digest;
                entry.version = version;
                if !dirty.contains(&b) {
                    dirty.push(b);
                }
            } else {
                if b > 0 {
                    let prev_valid = self.blocks.get(b - 1).map_or(0, |entry| entry.valid_tokens);
                    if prev_valid != self.block_tokens {
                        return Err(bad_request(format!(
                            "block {b} requires full block {} (got {prev_valid} tokens)",
                            b - 1
                        )));
                    }
                }
                let version = self.next_version_for(b);
                let prev = self.prev_digest(b);
                let rolling_digest = compute_block_digest(
                    &prev,
                    b,
                    valid,
                    &basis,
                    &self.atoms[block_start..block_end],
                );
                self.blocks.push(BlockChainEntry {
                    block_idx: b,
                    valid_tokens: valid,
                    recurrent_basis: basis,
                    rolling_digest,
                    version,
                });
            }
            pos = block_end;
        }
        Ok(dirty)
    }

    /// Convenience wrapper for token-ID sequences starting at `p0`.
    pub(crate) fn write_tokens_at(
        &mut self,
        p0: usize,
        new_tokens: &[u32],
        mut recurrent_basis_of: impl FnMut(usize) -> [u8; 32],
    ) -> Result<Vec<usize>, EngError> {
        let atoms: Vec<SequenceAtom> = new_tokens
            .iter()
            .copied()
            .map(SequenceAtom::TokenId)
            .collect();
        self.write_atoms_at(p0, &atoms, |b, _| recurrent_basis_of(b))
    }

    /// Appends one token at `committed_tokens` with `recurrent_basis`.
    #[cfg(test)]
    pub(crate) fn append_token(
        &mut self,
        token: u32,
        recurrent_basis: [u8; 32],
    ) -> Result<Vec<usize>, EngError> {
        let p0 = self.atoms.len();
        self.write_tokens_at(p0, &[token], |_| recurrent_basis)
    }

    fn prev_digest(&self, block_idx: usize) -> [u8; 32] {
        if block_idx == 0 {
            *self.namespace.as_bytes()
        } else {
            self.blocks[block_idx - 1].rolling_digest
        }
    }

    fn next_version_for(&mut self, block_idx: usize) -> u64 {
        if self.high_water_versions.len() <= block_idx {
            self.high_water_versions.resize(block_idx + 1, 0);
        }
        self.high_water_versions[block_idx] += 1;
        self.high_water_versions[block_idx]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_rope_layout() -> RopeAndLayoutSpec {
        RopeAndLayoutSpec {
            k_format: KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            v_format: KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            heads_kv: 2,
            head_dim: 256,
            block_tokens: 128,
            attend_slots: 10,
            delta_slots: 30,
            rot_dims: 64,
            rope_sections: [32, 0, 0, 0],
            freq_base: 10000.0,
            rope_factor: 1.0,
            original_context: 32768,
        }
    }

    fn base_ns_spec() -> CausalNamespaceSpec {
        CausalNamespaceSpec {
            model_digest: [1; 32],
            tokenizer_digest: [2; 32],
            adapter_digest: [3; 32],
            rope_and_layout_digest: base_rope_layout().digest(),
            tenant_scope: [4; 32],
        }
    }

    #[test]
    fn causal_prefix_chain_changes_chunk_id_when_preceding_block_differs() {
        let ns = CausalChunkNamespace::from_spec(&base_ns_spec());
        let mut chain_a = RollingPrefixChain::new(ns, 128).unwrap();
        let mut chain_b = RollingPrefixChain::new(ns, 128).unwrap();

        let prefix_a: Vec<u32> = (0..128).collect();
        let prefix_b: Vec<u32> = (1000..1128).collect();
        let shared_block1: Vec<u32> = (5000..5128).collect();

        chain_a.write_tokens_at(0, &prefix_a, |_| [0; 32]).unwrap();
        chain_a
            .write_tokens_at(128, &shared_block1, |_| [0; 32])
            .unwrap();

        chain_b.write_tokens_at(0, &prefix_b, |_| [0; 32]).unwrap();
        chain_b
            .write_tokens_at(128, &shared_block1, |_| [0; 32])
            .unwrap();

        assert_ne!(
            chain_a.chunk_id(1, 0).unwrap(),
            chain_b.chunk_id(1, 0).unwrap(),
            "identical block 1 tokens after different block 0 prefixes must produce distinct ChunkIds"
        );
        assert_ne!(
            chain_a.chunk_id(1, 0).unwrap(),
            chain_a.chunk_id(1, 1).unwrap(),
            "different layer slots must produce distinct ChunkIds"
        );
    }

    #[test]
    fn namespace_and_recurrent_basis_isolate_chunk_ids() {
        let tokens: Vec<u32> = (0..128).collect();
        let base_spec = base_ns_spec();
        let base_ns = CausalChunkNamespace::from_spec(&base_spec);
        let mut base_chain = RollingPrefixChain::new(base_ns, 128).unwrap();
        base_chain
            .write_tokens_at(0, &tokens, |_| [0x11; 32])
            .unwrap();
        let base_id = base_chain.chunk_id(0, 0).unwrap();

        let mut alt_specs = [base_spec; 4];
        alt_specs[0].tenant_scope = [99; 32];
        alt_specs[1].model_digest = [88; 32];
        alt_specs[2].adapter_digest = [77; 32];
        let mut alt_layout = base_rope_layout();
        alt_layout.freq_base = 500_000.0;
        alt_specs[3].rope_and_layout_digest = alt_layout.digest();

        for (idx, spec) in alt_specs.iter().enumerate() {
            let ns = CausalChunkNamespace::from_spec(spec);
            let mut chain = RollingPrefixChain::new(ns, 128).unwrap();
            chain.write_tokens_at(0, &tokens, |_| [0x11; 32]).unwrap();
            assert_ne!(
                chain.chunk_id(0, 0).unwrap(),
                base_id,
                "namespace field {idx} must isolate ChunkId"
            );
        }

        let mut alt_basis_chain = RollingPrefixChain::new(base_ns, 128).unwrap();
        alt_basis_chain
            .write_tokens_at(0, &tokens, |_| [0x22; 32])
            .unwrap();
        assert_ne!(
            alt_basis_chain.chunk_id(0, 0).unwrap(),
            base_id,
            "different recurrent_basis must produce distinct ChunkId"
        );
    }

    #[test]
    fn rewind_preserves_full_prefix_blocks_and_bumps_version_on_dirty_block() {
        let ns = CausalChunkNamespace::from_spec(&base_ns_spec());
        let mut chain = RollingPrefixChain::new(ns, 128).unwrap();
        let initial: Vec<u32> = (0..320).collect(); // 2 full blocks (0, 1) + partial block 2 (64 tokens)
        chain.write_tokens_at(0, &initial, |_| [0; 32]).unwrap();

        let b0_before = chain.id_and_version(0, 3).unwrap();
        let b1_before = chain.id_and_version(1, 3).unwrap();
        let b2_before = chain.id_and_version(2, 3).unwrap();
        assert_eq!(b0_before.1, 1);
        assert_eq!(b1_before.1, 1);
        assert_eq!(b2_before.1, 1);

        // Appending one token to partial block 2 increments version on block 2 only.
        let dirty_append = chain.append_token(999, [0; 32]).unwrap();
        assert_eq!(dirty_append, vec![2]);
        assert_eq!(chain.id_and_version(0, 3).unwrap(), b0_before);
        assert_eq!(chain.id_and_version(1, 3).unwrap(), b1_before);
        let b2_after_append = chain.id_and_version(2, 3).unwrap();
        assert_eq!(b2_after_append.1, 2);
        assert_ne!(b2_after_append.0, b2_before.0);

        // Rewinding inside block 2 (321 -> 280) preserves full blocks 0 and 1 verbatim,
        // bumps version on block 2, refreshes its recurrent_basis, and changes block 2's ChunkId.
        let dirty_rewind = chain.rewind_to(280, |_, _| [0x5a; 32]);
        assert_eq!(dirty_rewind, vec![2]);
        assert_eq!(chain.num_blocks(), 3);
        assert_eq!(chain.committed_tokens(), 280);
        assert_eq!(chain.block(2).unwrap().recurrent_basis, [0x5a; 32]);
        assert_eq!(chain.id_and_version(0, 3).unwrap(), b0_before);
        assert_eq!(chain.id_and_version(1, 3).unwrap(), b1_before);
        let b2_after_rewind = chain.id_and_version(2, 3).unwrap();
        assert_eq!(b2_after_rewind.1, 3);
        assert_ne!(b2_after_rewind.0, b2_after_append.0);

        // Rewinding to exact block boundary (128) preserves block 0 and drops blocks 1..=2.
        let dirty_exact = chain.rewind_to(128, |_, _| [0; 32]);
        assert_eq!(dirty_exact, vec![1, 2]);
        assert_eq!(chain.num_blocks(), 1);
        assert_eq!(chain.id_and_version(0, 3).unwrap(), b0_before);

        // Re-writing block 1 assigns version strictly > 1 (monotonic high-water per logical block).
        chain
            .write_tokens_at(128, &(128..256).collect::<Vec<_>>(), |_| [0; 32])
            .unwrap();
        let b1_rebuilt = chain.id_and_version(1, 3).unwrap();
        assert_eq!(b1_rebuilt.0, b1_before.0);
        assert!(b1_rebuilt.1 > b1_before.1);

        // Fresh chain instance with identical causal prefix yields the exact same ChunkId
        // even though its dirty version starts at 1 (version is never hashed into ChunkId).
        let mut fresh = RollingPrefixChain::new(ns, 128).unwrap();
        fresh
            .write_tokens_at(0, &(0..256).collect::<Vec<_>>(), |_| [0; 32])
            .unwrap();
        let b1_fresh = fresh.id_and_version(1, 3).unwrap();
        assert_eq!(b1_fresh.0, b1_rebuilt.0);
        assert_ne!(b1_fresh.1, b1_rebuilt.1);
    }

    #[test]
    fn raw_embed_digest_never_collides_with_token_ids_and_basis_advances_per_block() {
        let ns = CausalChunkNamespace::from_spec(&base_ns_spec());
        let mut tok_chain = RollingPrefixChain::new(ns, 4).unwrap();
        let mut emb_chain = RollingPrefixChain::new(ns, 4).unwrap();

        let embed_a = vec![0.25f32, -0.5, 1.0, 2.0];
        let embed_b = vec![0.25f32, -0.5, 1.0, 2.000_001];
        let digest_a = raw_embed_digest(&embed_a);
        let first_word = u32::from_le_bytes(digest_a[..4].try_into().unwrap());

        tok_chain
            .write_tokens_at(0, &[first_word, 1, 2, 3], |_| gdn_zero_basis())
            .unwrap();
        emb_chain
            .write_atoms_at(
                0,
                &[
                    SequenceAtom::RawEmbedDigest(digest_a),
                    SequenceAtom::TokenId(1),
                    SequenceAtom::TokenId(2),
                    SequenceAtom::TokenId(3),
                ],
                |_, _| gdn_zero_basis(),
            )
            .unwrap();
        assert_ne!(
            tok_chain.chunk_id(0, 0).unwrap(),
            emb_chain.chunk_id(0, 0).unwrap(),
            "domain separation prevents RawEmbedDigest from colliding with any u32 token id"
        );

        let mut emb_chain_b = RollingPrefixChain::new(ns, 4).unwrap();
        emb_chain_b
            .write_atoms_at(
                0,
                &[
                    SequenceAtom::RawEmbedDigest(raw_embed_digest(&embed_b)),
                    SequenceAtom::TokenId(1),
                    SequenceAtom::TokenId(2),
                    SequenceAtom::TokenId(3),
                ],
                |_, _| gdn_zero_basis(),
            )
            .unwrap();
        assert_ne!(
            emb_chain.chunk_id(0, 0).unwrap(),
            emb_chain_b.chunk_id(0, 0).unwrap(),
            "distinct raw embedding rows must produce distinct ChunkIds"
        );

        let b0 = advance_recurrent_basis(
            gdn_zero_basis(),
            tok_chain.block(0).unwrap().rolling_digest,
            2,
        );
        assert_ne!(b0, gdn_zero_basis());
        assert_eq!(
            advance_recurrent_basis(
                gdn_zero_basis(),
                tok_chain.block(0).unwrap().rolling_digest,
                0
            ),
            gdn_zero_basis()
        );
    }

    #[test]
    fn single_plane_rope_layout_digest_is_domain_separated_from_two_plane() {
        assert_eq!(encode_optional_kv_format_tag(None), [0u8; 9]);
        assert_ne!(encode_optional_kv_format_tag(Some(KvFormat::F16)), [0u8; 9]);
        let spec = RopeAndLayoutSpec {
            k_format: KvFormat::F16,
            v_format: KvFormat::F16,
            heads_kv: 1,
            head_dim: 576,
            block_tokens: 128,
            attend_slots: 7,
            delta_slots: 18,
            rot_dims: 64,
            rope_sections: [0; 4],
            freq_base: 10_000.0,
            rope_factor: 1.0,
            original_context: 0,
        };
        assert_eq!(spec.digest(), spec.digest_optional_v(true));
        assert_eq!(spec.digest_single_plane(), spec.digest_optional_v(false));
        assert_ne!(spec.digest(), spec.digest_single_plane());
    }

    #[test]
    fn park_template_digest_binds_both_tokenizer_and_adapter() {
        let tok_a = [0x11u8; 32];
        let tok_b = [0x12u8; 32];
        let tmpl_a = [0x21u8; 32];
        let tmpl_b = [0x22u8; 32];
        let d_aa = park_template_digest(tok_a, tmpl_a);
        assert_eq!(d_aa, park_template_digest(tok_a, tmpl_a));
        assert_ne!(d_aa, park_template_digest(tok_b, tmpl_a));
        assert_ne!(d_aa, park_template_digest(tok_a, tmpl_b));
        assert_ne!(d_aa, tok_a);
        assert_ne!(d_aa, tmpl_a);
        assert_ne!(
            park_template_digest(tok_a, tmpl_b),
            park_template_digest(tmpl_b, tok_a),
            "tokenizer and adapter arguments must be ordered"
        );
    }

    #[test]
    fn bolt_cow_namespace_spec_eliminates_xor_and_isolates_tenants_text_and_numerics() {
        let base_terms = BoltCowLayoutTerms {
            global_layers: 4,
            kv_heads: 4,
            head_dim: 512,
            block_tokens: 128,
            attn_split: true,
            attn_splits: 32,
            wide_prefill: true,
            fp_tc: true,
            codebook_prefill: true,
            sub256_prefill: false,
            kv_format: KvFormat::INT8_G32,
            kv_transform: KvTransformMeta::NONE,
        };
        let tok_a = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            chat_template_jinja: [3u8; 32],
            generation_config_json: [4u8; 32],
        };
        let ns = |w: &str, t: Option<&crate::tokenizer::TokenizerIdentity>, tm, sc| {
            CausalChunkNamespace::from_spec(&bolt_cow_namespace_spec(w, t, tm, sc))
        };

        // Arbitrary strings (non-64-hex, XOR-symmetric patterns, length shifts) stay distinct.
        let ns_a = ns("weights-a", Some(&tok_a), base_terms, None);
        assert_ne!(
            ns_a,
            ns("weights-a\0\0", Some(&tok_a), base_terms, None),
            "length-prefixed SHA-256 must never collapse NUL-padded identities"
        );
        let xor_pair = format!("{}{}", "A".repeat(32), "A".repeat(32));
        let xor_zero = "\0".repeat(64);
        assert_ne!(
            ns(&xor_pair, Some(&tok_a), base_terms, None),
            ns(&xor_zero, Some(&tok_a), base_terms, None),
            "no XOR folding collision between repeated bytes and zeros"
        );

        // Tenant isolation separates None vs alpha vs beta, while matching identical scopes.
        let ns_alpha = ns("weights-a", Some(&tok_a), base_terms, Some("tenant:alpha"));
        let ns_beta = ns("weights-a", Some(&tok_a), base_terms, Some("tenant:beta"));
        let ns_shared_1 = ns("weights-a", Some(&tok_a), base_terms, Some("shared:team"));
        let ns_shared_2 = ns("weights-a", Some(&tok_a), base_terms, Some("shared:team"));
        assert_ne!(ns_a, ns_alpha);
        assert_ne!(ns_alpha, ns_beta);
        assert_ne!(ns_alpha, ns_shared_1);
        assert_eq!(ns_shared_1, ns_shared_2);
        assert_eq!(
            ns_a,
            ns("weights-a", Some(&tok_a), base_terms, Some("")),
            "empty tenant scope normalizes to unscoped"
        );

        // Tokenizer/template sensitivity.
        let mut tok_diff_tmpl = tok_a;
        tok_diff_tmpl.chat_template_jinja = [99u8; 32];
        assert_ne!(
            ns_alpha,
            ns(
                "weights-a",
                Some(&tok_diff_tmpl),
                base_terms,
                Some("tenant:alpha")
            )
        );

        // Arithmetic/layout sensitivity.
        let mut alt_terms = base_terms;
        alt_terms.wide_prefill = false;
        assert_ne!(
            ns_alpha,
            ns("weights-a", Some(&tok_a), alt_terms, Some("tenant:alpha"))
        );
        alt_terms = base_terms;
        alt_terms.attn_splits = 16;
        assert_ne!(
            ns_alpha,
            ns("weights-a", Some(&tok_a), alt_terms, Some("tenant:alpha"))
        );

        // Generalized GPU CoW namespace keeps Bolt's exact `"gemma4.bolt"` digest and isolates
        // distinct family domains even when weights and layout terms match.
        let bolt_compat =
            gpu_cow_scoped_namespace("gemma4.bolt", "weights-a", Some(&tok_a), base_terms, None);
        let bolt_legacy = bolt_cow_scoped_namespace("weights-a", Some(&tok_a), base_terms, None);
        assert_eq!(bolt_compat.digest(), bolt_legacy.digest());
        let other_family =
            gpu_cow_scoped_namespace("step.qwen36", "weights-a", Some(&tok_a), base_terms, None);
        assert_ne!(bolt_compat.digest(), other_family.digest());
    }

    fn gpu_cow_terms() -> GpuCowLayoutTerms {
        GpuCowLayoutTerms {
            global_layers: 4,
            kv_heads: 4,
            head_dim: 256,
            block_tokens: 128,
            attn_split: true,
            attn_splits: 32,
            wide_prefill: false,
            fp_tc: true,
            codebook_prefill: true,
            sub256_prefill: false,
            kv_format: KvFormat::INT8_G32,
            kv_transform: KvTransformMeta::NONE,
        }
    }

    #[test]
    fn gpu_cow_layout_digest_separates_kv_format() {
        let base = gpu_cow_terms();
        let mut alt = base;
        alt.kv_format = KvFormat::F16;
        assert_ne!(base.digest(), alt.digest());
        alt.kv_format = KvFormat::Int8 {
            group: 64,
            scale_bytes: 2,
        };
        assert_ne!(base.digest(), alt.digest());
    }

    #[test]
    fn gpu_cow_layout_digest_separates_kv_transform() {
        let base = gpu_cow_terms();
        let mut alt = base;
        alt.kv_transform = KvTransformMeta::FWHT_Q8_D256;
        assert_ne!(base.digest(), alt.digest());
    }

    #[test]
    fn gpu_cow_layout_digest_stable_for_identical_terms() {
        assert_eq!(gpu_cow_terms().digest(), gpu_cow_terms().digest());
    }
}
