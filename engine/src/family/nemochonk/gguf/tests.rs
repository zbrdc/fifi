use super::*;
use crate::family::nemochonk::{DsaSharing, GGUF_REVISION};
use std::{
    fs::File,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

const ALIGN: u64 = 32;

#[derive(Clone, Debug)]
enum Value {
    U16(u16),
    U32(u32),
    U64(u64),
    I32(i32),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    U32s(Vec<u32>),
    I32s(Vec<i32>),
    F32s(Vec<f32>),
    Strings(Vec<String>),
}

#[derive(Clone, Debug)]
struct FixtureTensor {
    name: String,
    dims: Vec<u64>,
    ty: GgufType,
}

impl FixtureTensor {
    fn byte_len(&self) -> u64 {
        stored_byte_len(&self.dims, self.ty).expect("valid fixture tensor geometry")
    }
}

fn align(value: u64) -> u64 {
    value.div_ceil(ALIGN) * ALIGN
}

fn push_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn push_kv(out: &mut Vec<u8>, key: &str, value: &Value) {
    push_string(out, key);
    match value {
        Value::U16(value) => {
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        Value::U32(value) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        Value::U64(value) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        Value::I32(value) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        Value::F32(value) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        Value::F64(value) => {
            out.extend_from_slice(&12u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        Value::Bool(value) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*value));
        }
        Value::String(value) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            push_string(out, value);
        }
        Value::U32s(values) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        Value::I32s(values) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        Value::F32s(values) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        Value::Strings(values) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                push_string(out, value);
            }
        }
    }
}

fn tiny_block(index: usize, mixer: MixerKind, ffn: FfnKind, dsa: DsaSharing) -> BlockSpec {
    let has_ffn = ffn != FfnKind::None;
    BlockSpec {
        block: index,
        mixer_sublayer: index * 2,
        ffn_sublayer: has_ffn.then_some(index * 2 + 1),
        mixer_tensor_layer: index * 2,
        ffn_tensor_layer: has_ffn.then_some(index * 2),
        mixer,
        ffn,
        dsa,
        dsa_source: (dsa == DsaSharing::Shared).then_some(0),
    }
}

fn tiny_geometry() -> GgufGeometry {
    GgufGeometry {
        name: "NemoChonk Nano 95B A7B Preview",
        blocks: vec![
            tiny_block(
                0,
                MixerKind::SparseAttention,
                FfnKind::Moe,
                DsaSharing::Full,
            ),
            tiny_block(1, MixerKind::Gdp, FfnKind::Dense, DsaSharing::Off),
            tiny_block(
                2,
                MixerKind::SparseAttention,
                FfnKind::None,
                DsaSharing::Shared,
            ),
        ],
        dim: 32,
        dense_ff: 64,
        heads: 2,
        kv_heads: 1,
        head_dim: 32,
        vocab: 32,
        context: DECLARED_PREVIEW_CONTEXT_TOKENS,
        documented_sequence_tokens: DOCUMENTED_GGUF_SEQUENCE_TOKENS,
        experts: 32,
        top_k: 2,
        expert_ff: 32,
        latent: 32,
        shared_experts: 1,
        routed_scale: 3.16,
        norm_eps: 1.0e-5,
        rope_theta: 10_000.0,
        dsa_heads: 2,
        dsa_head_dim: 32,
        dsa_topk: 4,
        dsa_norm_eps: 1.0e-6,
        qk_heads: 2,
        v_heads: 2,
        qk_head_dim: 32,
        v_head_dim: 32,
        dt_rank: 2,
        conv_kernel: 4,
        householders: 3,
        hyper: 3,
        tokenizer_merges: 2,
    }
}

fn fixture_metadata(geometry: &GgufGeometry) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    for (key, want) in expected_scalars(geometry) {
        let value = match want {
            Scalar::UInt(value) if value <= u64::from(u32::MAX) => Value::U32(value as u32),
            Scalar::UInt(value) => Value::U64(value),
            Scalar::Float(value) => Value::F32(value as f32),
            Scalar::Bool(value) => Value::Bool(value),
            Scalar::Text(value) => Value::String(value.to_owned()),
        };
        out.push((key.to_owned(), value));
    }
    for (key, want) in expected_arrays(geometry) {
        let value = Value::I32s(want.into_iter().map(|value| value as i32).collect());
        out.push((key.to_owned(), value));
    }
    let vocab = geometry.vocab as usize;
    out.push((
        "tokenizer.ggml.tokens".into(),
        Value::Strings(vec!["token".into(); vocab]),
    ));
    out.push(("tokenizer.ggml.scores".into(), Value::I32s(vec![0; vocab])));
    out.push((
        "tokenizer.ggml.token_type".into(),
        Value::I32s(vec![3; vocab]),
    ));
    out.push((
        "tokenizer.ggml.merges".into(),
        Value::Strings(vec!["a b".into(); geometry.tokenizer_merges as usize]),
    ));
    // Descriptive fields are not geometry inputs, but their representation is
    // checked so an unknown feature cannot hide behind a known key.
    out.extend([
        (
            "general.size_label".into(),
            Value::String("512x5.2B".into()),
        ),
        ("general.license".into(), Value::String("other".into())),
        (
            "general.license.name".into(),
            Value::String("mistral-5-ecosystem-open-weight-license".into()),
        ),
        (
            "general.license.link".into(),
            Value::String("LICENSE.md".into()),
        ),
        ("general.tags".into(), Value::Strings(vec!["vLLM".into()])),
        (
            "general.languages".into(),
            Value::Strings(vec!["en".into()]),
        ),
        (
            "tokenizer.chat_template".into(),
            Value::String("{{ messages }}".into()),
        ),
    ]);
    out
}

fn fixture_tensors(geometry: &GgufGeometry) -> Vec<FixtureTensor> {
    expected_inventory(geometry)
        .expect("valid tiny inventory")
        .into_iter()
        .map(|(name, want)| FixtureTensor {
            name,
            dims: want.dims,
            ty: want.ty,
        })
        .collect()
}

fn write_gguf(path: &Path, metadata: &[(String, Value)], tensors: &[FixtureTensor]) {
    let mut head = b"GGUF".to_vec();
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        push_kv(&mut head, key, value);
    }
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut at = 0u64;
    for tensor in tensors {
        push_string(&mut head, &tensor.name);
        head.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for dim in &tensor.dims {
            head.extend_from_slice(&dim.to_le_bytes());
        }
        head.extend_from_slice(&tensor.ty.id().to_le_bytes());
        head.extend_from_slice(&at.to_le_bytes());
        offsets.push(at);
        at = align(at + tensor.byte_len());
    }
    let data_start = align(head.len() as u64);
    head.resize(data_start as usize, 0);
    let file = File::create(path).expect("create fixture");
    file.write_all_at(&head, 0).expect("write fixture header");
    // The payload is a sparse hole. The validator must need only the header;
    // the shared parser checks these ranges but no test writes tensor data.
    file.set_len(data_start + at).expect("size fixture");
    assert_eq!(offsets.len(), tensors.len());
}

/// Writes a tiny valid NemoChonk GGUF for admission planner tests.
pub(crate) fn write_admission_fixture(dir: &Path) -> PathBuf {
    write_admission_fixture_with(dir, &tiny_geometry())
}

/// Writes a tiny GGUF with one dense block and four MoE blocks (`experts=32`,
/// `stage_slots=32`) so staging VRAM (`2 * layer_bytes`) leaves cold layers for
/// pinned/disk admission tests.
pub(crate) fn write_admission_four_moe_fixture(dir: &Path) -> PathBuf {
    let mut geometry = tiny_geometry();
    geometry.blocks = vec![
        tiny_block(
            0,
            MixerKind::SparseAttention,
            FfnKind::Moe,
            DsaSharing::Full,
        ),
        tiny_block(1, MixerKind::Gdp, FfnKind::Dense, DsaSharing::Off),
        tiny_block(2, MixerKind::Gdp, FfnKind::Moe, DsaSharing::Off),
        tiny_block(3, MixerKind::Gdp, FfnKind::Moe, DsaSharing::Off),
        tiny_block(4, MixerKind::Gdp, FfnKind::Moe, DsaSharing::Off),
    ];
    write_admission_fixture_with(dir, &geometry)
}

fn four_moe_mixed_quant_geometry() -> GgufGeometry {
    let mut geometry = tiny_geometry();
    geometry.dim = 64;
    geometry.latent = 256;
    geometry.expert_ff = 256;
    geometry.experts = 32;
    geometry.top_k = 2;
    geometry.blocks = vec![
        tiny_block(
            0,
            MixerKind::SparseAttention,
            FfnKind::Moe,
            DsaSharing::Full,
        ),
        tiny_block(1, MixerKind::Gdp, FfnKind::Dense, DsaSharing::Off),
        tiny_block(2, MixerKind::Gdp, FfnKind::Moe, DsaSharing::Off),
        tiny_block(3, MixerKind::Gdp, FfnKind::Moe, DsaSharing::Off),
        tiny_block(4, MixerKind::Gdp, FfnKind::Moe, DsaSharing::Off),
    ];
    geometry
}

fn write_four_moe_with_expert_types(
    dir: &Path,
    overrides: &[(usize, GgufType, GgufType)],
) -> PathBuf {
    let geometry = four_moe_mixed_quant_geometry();
    let mut tensors = fixture_tensors(&geometry);
    for &(block, up_ty, down_ty) in overrides {
        let up_name = format!("blk.{block}.ffn_up_exps.weight");
        let down_name = format!("blk.{block}.ffn_down_exps.weight");
        for tensor in &mut tensors {
            if tensor.name == up_name {
                tensor.ty = up_ty;
            } else if tensor.name == down_name {
                tensor.ty = down_ty;
            }
        }
    }
    let path = dir.join("tiny.gguf");
    write_gguf(&path, &fixture_metadata(&geometry), &tensors);
    path
}

/// Writes a four-MoE GGUF (`latent=256`, `expert_ff=256`, `experts=32`) with mixed GSQ-RCO
/// expert quantizations across layers and up/down stacks.
pub(crate) fn write_admission_four_moe_mixed_quant_fixture(dir: &Path) -> PathBuf {
    write_four_moe_with_expert_types(
        dir,
        &[
            (0, GgufType::Iq2Xxs, GgufType::Iq3S),
            (2, GgufType::Q2K, GgufType::Iq4Xs),
            (3, GgufType::Q6K, GgufType::Q4K),
            (4, GgufType::Q80, GgufType::Mxfp4),
        ],
    )
}

/// Writes a four-MoE GGUF with a non-native `F32` `blk.0.ffn_up_exps.weight` tensor for
/// rejection tests.
pub(crate) fn write_admission_f32_expert_fixture(dir: &Path) -> PathBuf {
    write_four_moe_with_expert_types(dir, &[(0, GgufType::F32, GgufType::Mxfp4)])
}

fn write_admission_fixture_with(dir: &Path, geometry: &GgufGeometry) -> PathBuf {
    let path = dir.join("tiny.gguf");
    write_gguf(
        &path,
        &fixture_metadata(geometry),
        &fixture_tensors(geometry),
    );
    path
}

fn write_single_with(
    dir: &Path,
    metadata: &[(String, Value)],
    tensors: &[FixtureTensor],
) -> PathBuf {
    let path = dir.join("tiny.gguf");
    write_gguf(&path, metadata, tensors);
    path
}

fn split_metadata(no: u64, count: u64, total: u64) -> Vec<(String, Value)> {
    vec![
        ("split.no".into(), Value::U16(no as u16)),
        ("split.count".into(), Value::U16(count as u16)),
        ("split.tensors.count".into(), Value::I32(total as i32)),
    ]
}

fn write_pair_with(
    dir: &Path,
    first_metadata: &[(String, Value)],
    second_metadata: &[(String, Value)],
    tensors: &[FixtureTensor],
) -> (PathBuf, PathBuf) {
    let first_tensors: Vec<FixtureTensor> = tensors
        .iter()
        .enumerate()
        .filter(|(index, _)| index % 2 == 0)
        .map(|(_, tensor)| tensor.clone())
        .collect();
    let second_tensors: Vec<FixtureTensor> = tensors
        .iter()
        .enumerate()
        .filter(|(index, _)| index % 2 == 1)
        .map(|(_, tensor)| tensor.clone())
        .collect();
    let first = dir.join("tiny-00001-of-00002.gguf");
    let second = dir.join("tiny-00002-of-00002.gguf");
    write_gguf(&first, first_metadata, &first_tensors);
    write_gguf(&second, second_metadata, &second_tensors);
    (first, second)
}

fn write_pair(dir: &Path, geometry: &GgufGeometry) -> (PathBuf, PathBuf) {
    let tensors = fixture_tensors(geometry);
    let mut first_metadata = fixture_metadata(geometry);
    first_metadata.extend(split_metadata(0, 2, tensors.len() as u64));
    let second_metadata = split_metadata(1, 2, tensors.len() as u64);
    write_pair_with(dir, &first_metadata, &second_metadata, &tensors)
}

fn expect_rejection(result: Result<GgufManifest, EngError>, needle: &str) {
    let error = result.expect_err("malformed fixture was accepted");
    let message = error.describe();
    assert!(
        message.contains(needle),
        "error {message:?} does not contain {needle:?}"
    );
}

fn reject_single(
    geometry: &GgufGeometry,
    metadata: &[(String, Value)],
    tensors: &[FixtureTensor],
    needle: &str,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_single_with(dir.path(), metadata, tensors);
    expect_rejection(
        GgufManifest::open_with_geometry(&path, geometry, None),
        needle,
    );
}

#[test]
fn synthetic_binary_manifest_accepts_exact_geometry_without_payload_reads() {
    let geometry = tiny_geometry();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_single_with(
        dir.path(),
        &fixture_metadata(&geometry),
        &fixture_tensors(&geometry),
    );
    let manifest = GgufManifest::open_with_geometry(&path, &geometry, None).expect("valid fixture");
    // The payload is a sparse zero hole, so success alone cannot distinguish a
    // payload read. Exercise the shared header-range guard at the boundary:
    // reading inside the header succeeds, reading one byte after it is refused.
    let opened = crate::weights::GgufWeights::open_any_type(&path, LIMITS, None).expect("open");
    let mut byte = [0u8; 1];
    opened
        .read_header_range(0, &mut byte)
        .expect("header byte is readable");
    let data_start = opened.header().data_start();
    let error = opened.read_header_range(data_start, &mut byte).unwrap_err();
    assert!(
        error.describe().contains("outside the header"),
        "{}",
        error.describe()
    );
    let expected = expected_inventory(&geometry).expect("expected inventory");
    assert_eq!(manifest.tensor_count(), expected.len());
    assert_eq!(manifest.shard_count(), 1);
    assert_eq!(manifest.declared_context_tokens, 1_048_576);
    assert_eq!(manifest.documented_sequence_tokens, 2_048);
    let expected_bytes = expected.values().try_fold(0u64, |total, tensor| {
        total.checked_add(stored_byte_len(&tensor.dims, tensor.ty).unwrap())
    });
    assert_eq!(manifest.payload_bytes, expected_bytes.unwrap());
    for (name, fact) in &manifest.tensors {
        let want = &expected[name];
        assert_eq!(fact.shard, 0, "{name}");
        assert_eq!(&fact.dims, &want.dims, "{name}");
        assert_eq!(fact.storage, want.ty, "{name}");
        assert_eq!(fact.byte_len, stored_byte_len(&want.dims, want.ty).unwrap());
        assert_eq!(fact.data_offset % ALIGN, 0, "{name}");
    }
}

#[test]
fn synthetic_split_manifest_merges_shard_one_metadata_and_tensor_ownership() {
    let geometry = tiny_geometry();
    let dir = tempfile::tempdir().expect("tempdir");
    let (first, second) = write_pair(dir.path(), &geometry);
    for path in [&first, &second] {
        let manifest = GgufManifest::open_split_with_geometry(path, &geometry, None, 2)
            .expect("valid split fixture");
        assert_eq!(manifest.shard_count(), 2);
        assert_eq!(manifest.tensor_count(), fixture_tensors(&geometry).len());
        assert_eq!(manifest.split.expect("split").no, 0);
        for (index, fact) in manifest.tensors.values().enumerate() {
            assert!(fact.shard < 2);
            assert_eq!(fact.data_offset % ALIGN, 0, "tensor {index}");
        }
    }
    let manifest = GgufManifest::open_split_with_geometry(&first, &geometry, None, 2).unwrap();
    let digest = crate::weights::sha256_hex(&manifest.header_sha256());
    GgufManifest::open_split_with_geometry(&first, &geometry, Some(&digest), 2)
        .expect("matching header hash");
    let wrong_digest = "00".repeat(32);
    expect_rejection(
        GgufManifest::open_split_with_geometry(&first, &geometry, Some(wrong_digest.as_str()), 2),
        "header sha256",
    );
}

#[test]
fn metadata_scalar_array_and_unknown_key_mutations_fail_closed() {
    let geometry = tiny_geometry();
    let base = fixture_metadata(&geometry);
    let tensors = fixture_tensors(&geometry);
    let mut cases = Vec::new();

    let mut metadata = base.clone();
    metadata.retain(|(key, _)| key != "nemochonk.context_length");
    metadata.push(("nemochonk.context_length".into(), Value::U32(2_048)));
    cases.push((metadata, "nemochonk.context_length"));

    let mut metadata = base.clone();
    metadata.retain(|(key, _)| key != "nemochonk.expert_weights_scale");
    metadata.push(("nemochonk.expert_weights_scale".into(), Value::F32(3.15)));
    cases.push((metadata, "nemochonk.expert_weights_scale"));

    let mut metadata = base.clone();
    metadata.retain(|(key, _)| key != "nemochonk.feed_forward_length");
    metadata.push((
        "nemochonk.feed_forward_length".into(),
        Value::U32s(vec![64, 0, 0]),
    ));
    cases.push((metadata, "nemochonk.feed_forward_length"));

    let mut metadata = base.clone();
    metadata.retain(|(key, _)| key != "nemochonk.attention.head_count_kv");
    metadata.push((
        "nemochonk.attention.head_count_kv".into(),
        Value::U32s(vec![0, 0, 1]),
    ));
    cases.push((metadata, "nemochonk.attention.head_count_kv"));

    let mut metadata = base.clone();
    metadata.retain(|(key, _)| key != "nemochonk.attention.head_count_kv");
    metadata.push((
        "nemochonk.attention.head_count_kv".into(),
        Value::F32s(vec![0.0, 0.0, 1.0]),
    ));
    cases.push((metadata, "nemochonk.attention.head_count_kv"));

    let mut metadata = base.clone();
    metadata.push(("nemochonk.unapproved_feature".into(), Value::Bool(true)));
    cases.push((metadata, "unsupported metadata key"));

    let mut metadata = base.clone();
    metadata.retain(|(key, _)| key != "general.tags");
    metadata.push(("general.tags".into(), Value::U32s(vec![1])));
    cases.push((metadata, "general.tags"));

    for (metadata, needle) in cases {
        reject_single(&geometry, &metadata, &tensors, needle);
    }
}

#[test]
fn scalar_type_substitutions_fail_closed() {
    let geometry = tiny_geometry();
    let tensors = fixture_tensors(&geometry);
    for (key, value) in [
        ("nemochonk.block_count", Value::U64(3)),
        ("nemochonk.rope.freq_base", Value::F64(10_000.0)),
        ("nemochonk.block_count", Value::I32(3)),
    ] {
        let mut metadata = fixture_metadata(&geometry);
        metadata.retain(|(candidate, _)| candidate != key);
        metadata.push((key.to_owned(), value));
        reject_single(&geometry, &metadata, &tensors, key);
    }
}

#[test]
fn inventory_missing_extra_shape_and_storage_mutations_fail_closed() {
    let geometry = tiny_geometry();
    let metadata = fixture_metadata(&geometry);
    let base = fixture_tensors(&geometry);

    let mut tensors = base.clone();
    tensors.retain(|tensor| tensor.name != "blk.0.attn_norm.weight");
    reject_single(&geometry, &metadata, &tensors, "is missing");

    let mut tensors = base.clone();
    tensors.push(FixtureTensor {
        name: "blk.0.unapproved.weight".into(),
        dims: vec![32, 1, 1, 1],
        ty: GgufType::F32,
    });
    reject_single(
        &geometry,
        &metadata,
        &tensors,
        "not in the NemoChonk GGUF inventory",
    );

    let mut tensors = base.clone();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "token_embd.weight")
        .unwrap()
        .dims[1] = 64;
    reject_single(&geometry, &metadata, &tensors, "has dims");

    let mut tensors = base.clone();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "output_norm.weight")
        .unwrap()
        .ty = GgufType::F16;
    reject_single(&geometry, &metadata, &tensors, "has type F16");

    let mut tensors = base.clone();
    tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.0.ffn_down_exps.weight")
        .unwrap()
        .ty = GgufType::Bf16;
    reject_single(&geometry, &metadata, &tensors, "has type BF16");
}

#[test]
fn split_disagreement_missing_shards_and_wrong_policy_fail_closed() {
    let geometry = tiny_geometry();
    let tensors = fixture_tensors(&geometry);
    let dir = tempfile::tempdir().expect("tempdir");
    let (first, _) = write_pair(dir.path(), &geometry);
    expect_rejection(
        GgufManifest::open_split_with_geometry(&first, &geometry, None, 3),
        "wrong shard count",
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let mut first_metadata = fixture_metadata(&geometry);
    first_metadata.extend(split_metadata(0, 2, tensors.len() as u64));
    let mut second_metadata = split_metadata(1, 2, tensors.len() as u64);
    second_metadata.push(("general.name".into(), Value::String("different".into())));
    let (first, _) = write_pair_with(dir.path(), &first_metadata, &second_metadata, &tensors);
    expect_rejection(
        GgufManifest::open_split_with_geometry(&first, &geometry, None, 2),
        "disagrees with shard 1",
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let mut first_metadata = fixture_metadata(&geometry);
    first_metadata.extend(split_metadata(0, 2, tensors.len() as u64));
    first_metadata.retain(|(key, _)| key != "split.no");
    first_metadata.push(("split.no".into(), Value::U32(0)));
    let second_metadata = split_metadata(1, 2, tensors.len() as u64);
    let (first, _) = write_pair_with(dir.path(), &first_metadata, &second_metadata, &tensors);
    expect_rejection(
        GgufManifest::open_split_with_geometry(&first, &geometry, None, 2),
        "split.no",
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let (first, second) = write_pair(dir.path(), &geometry);
    std::fs::remove_file(second).expect("remove second shard");
    expect_rejection(
        GgufManifest::open_split_with_geometry(&first, &geometry, None, 2),
        "incomplete",
    );
}

#[test]
fn header_and_tensor_limits_are_enforced_before_family_validation() {
    let geometry = tiny_geometry();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_single_with(
        dir.path(),
        &fixture_metadata(&geometry),
        &fixture_tensors(&geometry),
    );
    let header_limited = GgufLimits {
        max_header_bytes: 16,
        max_tensor_bytes: u64::MAX,
    };
    expect_rejection(
        GgufManifest::open_with_limits(&path, &geometry, None, header_limited),
        "header",
    );
    let tensor_limited = GgufLimits {
        max_header_bytes: 64 << 20,
        max_tensor_bytes: 1,
    };
    match GgufManifest::open_with_limits(&path, &geometry, None, tensor_limited) {
        Err(EngError::MemoryPlan(message)) => assert!(message.contains("above the limit")),
        other => panic!("expected MemoryPlan, got {other:?}"),
    }
}

#[test]
fn stored_byte_len_rejects_invalid_and_overflowing_geometry() {
    assert!(stored_byte_len(&[32, 1, 1], GgufType::F32).is_err());
    assert!(stored_byte_len(&[31, 1, 1, 1], GgufType::Q80).is_err());
    assert!(stored_byte_len(&[32, 0, 1, 1], GgufType::F32).is_err());
    assert!(stored_byte_len(&[32, u64::MAX, u64::MAX, 1], GgufType::F32).is_err());
}

/// The original JSON capture preserves tensor type IDs, but not metadata
/// scalar type IDs. Metadata representations are checked separately by the
/// hash-verified bounded binary-header receipt and the native-parser test.
/// This JSON test remains an independent inventory comparison.
#[test]
fn pinned_captured_inventory_matches_every_generated_expectation() {
    let Some(root) = crate::test_paths::or_skip("NEMOCHONK_GGUF_HEADER_DIR") else {
        return;
    };
    let names = [
        "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE__NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf.json",
        "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE__NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00002-of-00002.gguf.json",
    ];
    // Read both before deciding to skip, so one absent capture cannot hide the
    // other one. FIFI_TEST_REQUIRE_DATA=1 turns either absence into a panic.
    let first = crate::family::nemochonk::pinned_bytes(&root.join(names[0]));
    let second = crate::family::nemochonk::pinned_bytes(&root.join(names[1]));
    let (Some(first), Some(second)) = (first, second) else {
        return;
    };
    let mut actual = BTreeMap::new();
    for bytes in [first, second] {
        let capture: serde_json::Value = serde_json::from_slice(&bytes).expect("capture JSON");
        assert_eq!(capture["revision"].as_str(), Some(GGUF_REVISION));
        for row in capture["tensors"].as_array().expect("tensor rows") {
            let name = row["name"].as_str().expect("tensor name").to_owned();
            let dims = row["dims"]
                .as_array()
                .expect("tensor dimensions")
                .iter()
                .map(|dim| dim.as_u64().expect("dimension"))
                .collect::<Vec<_>>();
            let ty = GgufType::from_id(row["type"].as_u64().expect("type ID") as u32)
                .expect("captured storage type");
            assert!(actual.insert(name.clone(), (dims, ty)).is_none(), "{name}");
        }
    }
    let expected = expected_inventory(&preview_geometry().expect("preview geometry"))
        .expect("preview inventory");
    assert_eq!(actual.len(), 1_048);
    assert_eq!(expected.len(), actual.len());
    for (name, want) in &expected {
        let found = actual.get(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(&found.0, &want.dims, "{name}");
        assert_eq!(found.1, want.ty, "{name}");
    }
    for name in actual.keys() {
        assert!(expected.contains_key(name), "extra {name}");
    }
}

struct SliceHeaderReader<'a> {
    bytes: &'a [u8],
    header_end: u64,
}

impl HeaderRangeReader for SliceHeaderReader<'_> {
    fn read_header_range(&self, offset: u64, buf: &mut [u8]) -> Result<(), EngError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| EngError::BadRequest("header range overflows u64".into()))?;
        if end > self.header_end || end > self.bytes.len() as u64 {
            return Err(EngError::BadRequest(
                "header-only fixture attempted to read beyond the header".into(),
            ));
        }
        let start = usize::try_from(offset)
            .map_err(|_| EngError::BadRequest("header range does not fit usize".into()))?;
        let end = usize::try_from(end)
            .map_err(|_| EngError::BadRequest("header range does not fit usize".into()))?;
        buf.copy_from_slice(&self.bytes[start..end]);
        Ok(())
    }
}

/// Native binary-parser evidence, separate from JSON reconnaissance and from
/// opening a full GGUF file. The inputs end at the tensor table, so this test
/// cannot silently read a tensor payload. Advertised file lengths are used only
/// by the shared parser's range checks.
#[test]
fn pinned_binary_headers_pass_native_parser_and_family_validation() {
    let Some(root) = crate::test_paths::or_skip("NEMOCHONK_RECEIPT_DIR") else {
        return;
    };
    // Read every required input before deciding to skip optional local tests.
    let first_receipt =
        crate::family::nemochonk::pinned_bytes(&root.join("gguf-header-typeids.json"));
    let second_receipt =
        crate::family::nemochonk::pinned_bytes(&root.join("gguf-header-typeids-shard2.json"));
    let first_bytes = crate::family::nemochonk::pinned_bytes(&root.join("gguf-header-shard1.bin"));
    let second_bytes = crate::family::nemochonk::pinned_bytes(&root.join("gguf-header-shard2.bin"));
    let (Some(first_receipt), Some(second_receipt), Some(first_bytes), Some(second_bytes)) =
        (first_receipt, second_receipt, first_bytes, second_bytes)
    else {
        return;
    };
    let receipts = [first_receipt, second_receipt];
    let bytes = [first_bytes, second_bytes];
    let mut parsed_receipts = Vec::new();
    let mut headers = Vec::new();
    let mut captured = BTreeMap::new();

    for shard in 0..2 {
        let receipt: serde_json::Value =
            serde_json::from_slice(&receipts[shard]).expect("header receipt JSON");
        assert_eq!(receipt["revision"].as_str(), Some(GGUF_REVISION));
        assert_eq!(receipt["payload_read"].as_bool(), Some(false));
        assert_eq!(receipt["capture_sha256_verified"].as_bool(), Some(true));
        let mut slice = &bytes[shard][..];
        let header = GgufHeader::parse(
            &mut slice,
            receipt["size"].as_u64().expect("advertised file length"),
            LIMITS.max_header_bytes,
        )
        .expect("native GGUF header parsing");
        assert!(slice.is_empty(), "parser read beyond the saved header");
        assert_eq!(
            header.header_len(),
            receipt["header_end"].as_u64().expect("header length")
        );
        assert_eq!(
            header.data_start(),
            receipt["data_start"].as_u64().expect("data start")
        );
        assert_eq!(
            crate::weights::sha256_hex(&header.header_sha256()),
            receipt["header_sha256"].as_str().expect("header digest")
        );
        check_split_types(&header).expect("measured split integer representations");
        for row in receipt["tensors"].as_array().expect("header tensor rows") {
            let name = row["name"].as_str().expect("tensor name").to_owned();
            let dims = row["dims"]
                .as_array()
                .expect("tensor dimensions")
                .iter()
                .map(|dim| dim.as_u64().expect("dimension"))
                .collect::<Vec<_>>();
            let storage = GgufType::from_id(row["type"].as_u64().expect("type ID") as u32)
                .expect("captured storage type");
            let offset = row["offset"].as_u64().expect("tensor offset");
            assert!(
                captured
                    .insert(name.clone(), (shard, dims, storage, offset))
                    .is_none(),
                "duplicate {name}"
            );
        }
        parsed_receipts.push(receipt);
        headers.push(header);
    }
    assert_eq!(parsed_receipts[0]["tensor_count"].as_u64(), Some(608));
    assert_eq!(parsed_receipts[1]["tensor_count"].as_u64(), Some(440));
    let refs = headers.iter().collect::<Vec<_>>();
    crate::weights::check_split_set(&refs).expect("native split consistency");
    let merged = GgufHeader::merge_split(headers).expect("native split merge");
    let geometry = preview_geometry().expect("preview geometry");
    let reader = SliceHeaderReader {
        bytes: &bytes[0],
        header_end: merged.header_len(),
    };
    check_metadata(&reader, &merged, &geometry).expect("native metadata validation");
    let facts = check_inventory(&merged, &geometry).expect("native inventory validation");
    assert_eq!(facts.len(), 1_048);
    assert_eq!(captured.len(), facts.len());
    for (name, fact) in &facts {
        let (shard, dims, storage, offset) = captured
            .remove(name)
            .unwrap_or_else(|| panic!("missing captured row {name}"));
        assert_eq!(fact.shard, shard, "{name}");
        assert_eq!(fact.dims, dims, "{name}");
        assert_eq!(fact.storage, storage, "{name}");
        assert_eq!(fact.data_offset, offset, "{name}");
        assert_eq!(
            fact.byte_len,
            stored_byte_len(&dims, storage).expect("captured encoded length"),
            "{name}"
        );
    }
    assert!(captured.is_empty(), "extra captured rows: {captured:?}");
}
