//! Tests for the minicpm5 opener. A tiny spec with a distinct value in every field
//! exercises every rejection path on synthetic files; an always-run golden table pins
//! the real spec to the published Q4_K_M file role by role; the env-gated test opens
//! the real artifact.

use std::path::PathBuf;

use super::*;

const ALIGN: usize = 32;

/// All scalar fields mutually distinct, so a generator that reads the wrong field
/// fails some assertion. Block rules kept: 256 for Q4_K and Q6_K rows (hidden 512,
/// query width 256, key width 128, moe_inter 256, dense_inter 768, shared 512).
fn tiny_spec() -> MiniCPM5Spec {
    MiniCPM5Spec {
        layers: 3,
        leading_dense: 1,
        hidden: 512,
        vocab: 640,
        heads: 4,
        kv_heads: 2,
        head_dim: 64,
        context: 1024,
        experts: 6,
        experts_used: 3,
        moe_inter: 256,
        dense_inter: 768,
        shared_experts: 2,
        routed_scale: 2.5,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        v_q6k_layers: &[0, 2],
        down_q6k_layers: &[2],
    }
}

/// A unique temporary file path per call, so parallel tests never share one.
fn temp_path(tag: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "minicpm5-{tag}-{:x}-{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

fn string(text: &str) -> Vec<u8> {
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    out
}

fn kv_string(key: &str, value: &str) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&8u32.to_le_bytes()); // string
    out.extend_from_slice(&string(value));
    out
}

fn kv_u32(key: &str, value: u32) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&4u32.to_le_bytes()); // u32
    out.extend_from_slice(&value.to_le_bytes());
    out
}

fn kv_f32(key: &str, value: f32) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&6u32.to_le_bytes()); // f32
    out.extend_from_slice(&value.to_le_bytes());
    out
}

fn kv_bool(key: &str, value: bool) -> Vec<u8> {
    let mut out = string(key);
    out.extend_from_slice(&7u32.to_le_bytes()); // bool
    out.push(u8::from(value));
    out
}

/// A spec field by key, as the opener pins it: an integer or a float.
type SpecInt = fn(MiniCPM5Spec) -> u64;
type SpecFloat = fn(MiniCPM5Spec) -> f32;

/// The 15 integer keys the opener pins, as the converter writes them (u32).
const PINNED_KEYS: [(&str, SpecInt); 15] = [
    ("minicpm5_moe.block_count", |s| s.layers as u64),
    ("minicpm5_moe.context_length", |s| s.context),
    ("minicpm5_moe.embedding_length", |s| s.hidden),
    ("minicpm5_moe.attention.head_count", |s| s.heads),
    ("minicpm5_moe.attention.head_count_kv", |s| s.kv_heads),
    ("minicpm5_moe.attention.key_length", |s| s.head_dim),
    ("minicpm5_moe.attention.value_length", |s| s.head_dim),
    ("minicpm5_moe.rope.dimension_count", |s| s.head_dim),
    ("minicpm5_moe.feed_forward_length", |s| s.dense_inter),
    ("minicpm5_moe.leading_dense_block_count", |s| {
        s.leading_dense as u64
    }),
    ("minicpm5_moe.expert_count", |s| s.experts),
    ("minicpm5_moe.expert_used_count", |s| s.experts_used),
    ("minicpm5_moe.expert_shared_count", |s| s.shared_experts),
    ("minicpm5_moe.expert_feed_forward_length", |s| s.moe_inter),
    ("minicpm5_moe.expert_gating_func", |_| 2),
];

const PINNED_FLOAT_KEYS: [(&str, SpecFloat); 3] = [
    ("minicpm5_moe.expert_weights_scale", |s| s.routed_scale),
    ("minicpm5_moe.rope.freq_base", |s| s.rope_theta),
    ("minicpm5_moe.attention.layer_norm_rms_epsilon", |s| {
        s.rms_eps
    }),
];

/// The pinned metadata of one spec, as the converter writes it.
fn metadata(spec: MiniCPM5Spec) -> Vec<Vec<u8>> {
    let mut kvs = vec![kv_string("general.architecture", ARCHITECTURE)];
    kvs.extend(
        PINNED_KEYS
            .iter()
            .map(|(key, value)| kv_u32(key, value(spec) as u32)),
    );
    kvs.extend(
        PINNED_FLOAT_KEYS
            .iter()
            .map(|(key, value)| kv_f32(key, value(spec))),
    );
    kvs.push(kv_bool("minicpm5_moe.expert_weights_norm", true));
    kvs
}

#[derive(Clone)]
struct FileTensor {
    name: String,
    ty: GgufType,
    dims: Vec<u64>,
}

impl FileTensor {
    fn byte_len(&self) -> usize {
        let elements = self.dims.iter().product::<u64>();
        let blocks = elements / self.ty.block_elems();
        (blocks * self.ty.block_bytes()) as usize
    }
}

/// The file tensors of a spec, in inventory order, with the per-layer types the
/// spec's own tables name.
fn file_tensors(spec: MiniCPM5Spec) -> Vec<FileTensor> {
    spec.inventory()
        .into_iter()
        .map(|expected| FileTensor {
            name: expected.name,
            ty: expected.ty,
            dims: expected.dims,
        })
        .collect()
}

/// One deterministic byte per position; the content is dequantizable junk, only the
/// block structure must be valid.
fn gguf_file(kvs: &[Vec<u8>], tensors: &[FileTensor]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        out.extend_from_slice(kv);
    }
    let mut offsets = Vec::new();
    let mut offset = 0u64;
    for tensor in tensors {
        offsets.push(offset);
        offset += tensor.byte_len() as u64;
        offset = offset.div_ceil(ALIGN as u64) * ALIGN as u64;
    }
    for (tensor, offset) in tensors.iter().zip(&offsets) {
        out.extend_from_slice(&string(&tensor.name));
        out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for dim in &tensor.dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&tensor.ty.id().to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    while !out.len().is_multiple_of(ALIGN) {
        out.push(0);
    }
    for tensor in tensors {
        let start = out.len();
        out.resize(start + tensor.byte_len(), 0);
        for (index, byte) in out[start..].iter_mut().enumerate() {
            // bytes stay <= 0x3E so no F16/F32 halfword lands in the NaN/Inf
            // exponent range while still varying across every quant block
            *byte = (index % 63) as u8;
        }
        while !out.len().is_multiple_of(ALIGN) {
            out.push(0);
        }
    }
    out
}

fn write(kvs: &[Vec<u8>], tensors: &[FileTensor], tag: &str) -> PathBuf {
    let path = temp_path(tag);
    std::fs::write(&path, gguf_file(kvs, tensors)).unwrap();
    path
}

fn open(kvs: &[Vec<u8>], tensors: &[FileTensor], spec: MiniCPM5Spec) -> Result<(), EngError> {
    let path = write(kvs, tensors, "open");
    let result = open_with_spec(&path, None, spec).map(|_| ());
    let _ = std::fs::remove_file(&path);
    result
}

/// The error text of a rejection, or the panic that there was none.
fn rejection(result: Result<(), EngError>) -> String {
    match result {
        Ok(()) => panic!("the open must fail"),
        Err(EngError::Checkpoint(text)) => text,
        Err(other) => panic!("expected a Checkpoint rejection, got {other:?}"),
    }
}

fn position(kvs: &[Vec<u8>], key: &str) -> usize {
    kvs.iter()
        .position(|kv| kv.starts_with(&string(key)))
        .unwrap_or_else(|| panic!("key {key} not written by the builder"))
}

fn replace(tensors: &mut [FileTensor], name: &str, ty: GgufType, dims: Vec<u64>) {
    let tensor = tensors
        .iter_mut()
        .find(|tensor| tensor.name == name)
        .unwrap_or_else(|| panic!("no tensor {name} in the file"));
    tensor.ty = ty;
    tensor.dims = dims;
}

#[test]
fn the_tiny_spec_opens() {
    let spec = tiny_spec();
    open(&metadata(spec), &file_tensors(spec), spec).unwrap();
}

#[test]
fn a_truncated_file_fails() {
    let spec = tiny_spec();
    let file = gguf_file(&metadata(spec), &file_tensors(spec));
    let path = temp_path("truncated");
    std::fs::write(&path, &file[..file.len() / 2]).unwrap();
    let error = match open_with_spec(&path, None, spec) {
        Ok(_) => panic!("a truncated file must fail"),
        Err(EngError::Checkpoint(text)) => text,
        Err(other) => panic!("expected a Checkpoint rejection, got {other:?}"),
    };
    let _ = std::fs::remove_file(&path);
    assert!(
        error.contains("beyond the end of the file") || error.contains("truncated"),
        "{error}"
    );
}

#[test]
fn a_wrong_header_hash_is_refused() {
    let spec = tiny_spec();
    let path = write(&metadata(spec), &file_tensors(spec), "hash");
    let error = match open_with_spec(&path, Some(&"0".repeat(64)), spec) {
        Ok(_) => panic!("a wrong header hash must fail"),
        Err(EngError::Checkpoint(text)) => text,
        Err(other) => panic!("expected a Checkpoint rejection, got {other:?}"),
    };
    let _ = std::fs::remove_file(&path);
    assert!(error.contains("header sha256"), "{error}");
}

#[test]
fn a_missing_architecture_key_fails() {
    let spec = tiny_spec();
    let mut kvs = metadata(spec);
    kvs.remove(0);
    let error = rejection(open(&kvs, &file_tensors(spec), spec));
    assert!(error.contains("architecture"), "{error}");
}

#[test]
fn a_wrong_architecture_fails_naming_both() {
    let spec = tiny_spec();
    let error = rejection(open(
        &[kv_string("general.architecture", "llama")],
        &file_tensors(spec),
        spec,
    ));
    assert!(error.contains("llama"), "{error}");
    assert!(error.contains(ARCHITECTURE), "{error}");
}

#[test]
fn every_pinned_integer_key_is_required_with_its_value() {
    let spec = tiny_spec();
    let tensors = file_tensors(spec);
    for (key, _) in PINNED_KEYS {
        let mut kvs = metadata(spec);
        let pos = position(&kvs, key);
        let old = kvs.remove(pos);
        // missing: named as missing
        let error = rejection(open(&kvs, &tensors, spec));
        assert!(
            error.contains(key) && error.contains("missing"),
            "{key}: {error}"
        );
        // wrong value: named with both values
        let mut wrong = old.clone();
        let last = wrong.len();
        let value = u32::from_le_bytes(wrong[last - 4..].try_into().unwrap());
        wrong[last - 4..].copy_from_slice(&(value + 1).to_le_bytes());
        kvs.insert(pos, wrong);
        let error = rejection(open(&kvs, &tensors, spec));
        assert!(error.contains(key), "{key}: {error}");
        assert!(error.contains("expected"), "{key}: {error}");
    }
}

#[test]
fn every_pinned_float_key_is_required_with_its_value() {
    let spec = tiny_spec();
    let tensors = file_tensors(spec);
    for (key, _) in PINNED_FLOAT_KEYS {
        let mut kvs = metadata(spec);
        let pos = position(&kvs, key);
        let old = kvs.remove(pos);
        let error = rejection(open(&kvs, &tensors, spec));
        assert!(
            error.contains(key) && error.contains("missing"),
            "{key}: {error}"
        );
        let mut wrong = old.clone();
        let last = wrong.len();
        let value = f32::from_le_bytes(wrong[last - 4..].try_into().unwrap());
        wrong[last - 4..].copy_from_slice(&(value * 2.0).to_le_bytes());
        kvs.insert(pos, wrong);
        let error = rejection(open(&kvs, &tensors, spec));
        assert!(error.contains(key), "{key}: {error}");
        assert!(error.contains("expected"), "{key}: {error}");
    }
}

#[test]
fn an_unnormalized_router_is_refused() {
    let spec = tiny_spec();
    let mut kvs = metadata(spec);
    let pos = position(&kvs, "minicpm5_moe.expert_weights_norm");
    kvs[pos] = kv_bool("minicpm5_moe.expert_weights_norm", false);
    let error = rejection(open(&kvs, &file_tensors(spec), spec));
    assert!(error.contains("expert_weights_norm"), "{error}");
    assert!(error.contains("expected true"), "{error}");
    kvs.remove(pos);
    let error = rejection(open(&kvs, &file_tensors(spec), spec));
    assert!(error.contains("expert_weights_norm is missing"), "{error}");
}

#[test]
fn a_missing_tensor_fails_naming_it() {
    let spec = tiny_spec();
    let mut tensors = file_tensors(spec);
    let pos = tensors
        .iter()
        .position(|tensor| tensor.name == "blk.1.exp_probs_b.bias")
        .unwrap();
    tensors.remove(pos);
    let error = rejection(open(&metadata(spec), &tensors, spec));
    assert!(
        error.contains("blk.1.exp_probs_b.bias is missing"),
        "{error}"
    );
}

#[test]
fn an_extra_tensor_fails_naming_it() {
    let spec = tiny_spec();
    let mut tensors = file_tensors(spec);
    tensors.push(FileTensor {
        name: "blk.1.attn_output_norm.weight".to_owned(),
        ty: GgufType::F32,
        dims: vec![spec.hidden],
    });
    let error = rejection(open(&metadata(spec), &tensors, spec));
    assert!(
        error.contains("blk.1.attn_output_norm.weight is not in the minicpm5 inventory"),
        "{error}"
    );
}

#[test]
fn a_wrong_type_fails_naming_the_tensor_and_both_types() {
    let spec = tiny_spec();
    let mut tensors = file_tensors(spec);
    replace(
        &mut tensors,
        "blk.2.ffn_gate_exps.weight",
        GgufType::F32,
        vec![spec.hidden, spec.moe_inter, spec.experts],
    );
    let error = rejection(open(&metadata(spec), &tensors, spec));
    assert!(error.contains("blk.2.ffn_gate_exps.weight"), "{error}");
    assert!(error.contains("F32"), "{error}");
    assert!(error.contains("Q4_K"), "{error}");
    // A float role takes only its own type: a quantized router is refused too.
    let mut tensors = file_tensors(spec);
    replace(
        &mut tensors,
        "blk.1.ffn_gate_inp.weight",
        GgufType::Q4K,
        vec![spec.hidden, spec.experts],
    );
    let error = rejection(open(&metadata(spec), &tensors, spec));
    assert!(error.contains("blk.1.ffn_gate_inp.weight"), "{error}");
}

#[test]
fn a_swapped_dim_pair_fails_naming_both_shapes() {
    let spec = tiny_spec();
    let mut tensors = file_tensors(spec);
    replace(
        &mut tensors,
        "blk.0.attn_output.weight",
        GgufType::Q4K,
        vec![spec.hidden, spec.q_width()],
    );
    let error = rejection(open(&metadata(spec), &tensors, spec));
    assert!(error.contains("blk.0.attn_output.weight"), "{error}");
    assert!(
        error.contains(&format!("[{}, {}]", spec.hidden, spec.q_width())),
        "{error}"
    );
    assert!(
        error.contains(&format!("[{}, {}]", spec.q_width(), spec.hidden)),
        "{error}"
    );
}

#[test]
fn a_v_type_other_than_the_published_one_opens_when_a_kernel_reads_it() {
    let spec = tiny_spec();
    // Layer 1's attn_v is Q4_K in the spec; a Q8_0 file opens, an F32 file does not.
    let mut tensors = file_tensors(spec);
    replace(
        &mut tensors,
        "blk.1.attn_v.weight",
        GgufType::Q80,
        vec![spec.hidden, spec.kv_width()],
    );
    open(&metadata(spec), &tensors, spec).unwrap();
    replace(
        &mut tensors,
        "blk.1.attn_v.weight",
        GgufType::F32,
        vec![spec.hidden, spec.kv_width()],
    );
    let error = rejection(open(&metadata(spec), &tensors, spec));
    assert!(error.contains("Q8_0"), "{error}");
}

#[test]
fn read_f32_of_an_unknown_name_fails() {
    let spec = tiny_spec();
    let path = write(&metadata(spec), &file_tensors(spec), "read");
    let model = open_with_spec(&path, None, spec).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(model.read_f32("blk.0.attn_q.weight").is_ok());
    assert!(model.read_f32("blk.0.attn_q").is_err());
    assert_eq!(model.spec(), spec);
    assert_eq!(model.path(), path);
    assert_eq!(
        model.header().tensor("output.weight").unwrap().dims(),
        &[512, 640]
    );
}

#[test]
fn the_real_spec_matches_the_published_q4_km_role_table() {
    let spec = MINICPM5_15B_A2B5;
    assert_eq!(
        (spec.q_width(), spec.kv_width(), spec.shared_inter()),
        (4096, 256, 512)
    );
    assert_eq!(
        spec.inventory().len(),
        418,
        "the published file holds 418 tensors"
    );
    let inventory = spec.inventory();
    let row = |name: &str, ty: GgufType, dims: &[u64]| {
        let expected = inventory
            .iter()
            .find(|expected| expected.name == name)
            .unwrap_or_else(|| panic!("no {name} in the inventory"));
        assert_eq!(expected.ty, ty, "{name}");
        assert_eq!(expected.dims, dims, "{name}");
    };
    let absent = |name: &str| assert!(!inventory.iter().any(|e| e.name == name), "{name}");
    let h = 2048;
    row("token_embd.weight", GgufType::Q4K, &[h, 130_560]);
    row("output_norm.weight", GgufType::F32, &[h]);
    row("output.weight", GgufType::Q6K, &[h, 130_560]);
    for layer in 0..28 {
        let blk = |name: &str| format!("blk.{layer}.{name}");
        row(&blk("attn_norm.weight"), GgufType::F32, &[h]);
        row(&blk("attn_q.weight"), GgufType::Q4K, &[h, 4096]);
        row(&blk("attn_k.weight"), GgufType::Q4K, &[h, 256]);
        row(&blk("attn_v.weight"), spec.v_type(layer), &[h, 256]);
        row(&blk("attn_gate.weight"), GgufType::Q4K, &[h, 4096]);
        row(&blk("attn_output.weight"), GgufType::Q4K, &[4096, h]);
        row(&blk("ffn_norm.weight"), GgufType::F32, &[h]);
        if layer == 0 {
            row(&blk("ffn_gate.weight"), GgufType::Q4K, &[h, 8192]);
            row(&blk("ffn_up.weight"), GgufType::Q4K, &[h, 8192]);
            row(&blk("ffn_down.weight"), GgufType::Q6K, &[8192, h]);
            absent(&blk("ffn_gate_inp.weight"));
            continue;
        }
        let down = spec.down_type(layer);
        row(&blk("ffn_gate_inp.weight"), GgufType::F32, &[h, 160]);
        row(&blk("exp_probs_b.bias"), GgufType::F32, &[160]);
        row(&blk("ffn_gate_exps.weight"), GgufType::Q4K, &[h, 512, 160]);
        row(&blk("ffn_up_exps.weight"), GgufType::Q4K, &[h, 512, 160]);
        row(&blk("ffn_down_exps.weight"), down, &[512, h, 160]);
        row(&blk("ffn_gate_shexp.weight"), GgufType::Q4K, &[h, 512]);
        row(&blk("ffn_up_shexp.weight"), GgufType::Q4K, &[h, 512]);
        row(&blk("ffn_down_shexp.weight"), down, &[512, h]);
        absent(&blk("ffn_down.weight"));
    }
    // The published per-layer type split: Q6_K on the same layers for the value
    // projection, and on those minus the dense layer 0 for the down experts.
    let q6k_v: Vec<usize> = (0..28)
        .filter(|&l| spec.v_type(l) == GgufType::Q6K)
        .collect();
    let q6k_down: Vec<usize> = (1..28)
        .filter(|&l| spec.down_type(l) == GgufType::Q6K)
        .collect();
    assert_eq!(
        q6k_v,
        vec![0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27]
    );
    assert_eq!(
        q6k_down,
        vec![1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27]
    );
}

/// The sha256 of the published Q4_K_M header (the 5,150,218 bytes up to the tensor data,
/// alignment padding excluded): the exact artifact the opener was written against.
const PUBLISHED_HEADER_SHA256: &str =
    "51501f38edaed27ead74b4d5ac5b861c696a69642812234bc00539b36556ea2c";

/// The published Q4_K_M file opens strictly under its header pin, and a wrong header hash is
/// refused. `MINICPM5_Q4_KM` names the file (9,115,883,936 bytes, sha256
/// 658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523).
#[test]
fn the_published_q4_k_m_file_opens_strictly() {
    let Ok(path) = std::env::var("MINICPM5_Q4_KM") else {
        // The artifact is not on every host; the golden table above always runs.
        return;
    };
    let model = open_minicpm5_15b_a2b5(Path::new(&path), Some(PUBLISHED_HEADER_SHA256))
        .expect("the published file opens under its header pin");
    assert_eq!(model.spec(), MINICPM5_15B_A2B5);
    assert_eq!(model.header().tensors().len(), 418);
    assert_eq!(
        model.header().tensor("token_embd.weight").unwrap().dims(),
        &[2048, 130_560]
    );
    let error = match open_minicpm5_15b_a2b5(Path::new(&path), Some(&"0".repeat(64))) {
        Ok(_) => panic!("a wrong header hash must fail"),
        Err(EngError::Checkpoint(text)) => text,
        Err(other) => panic!("expected a Checkpoint rejection, got {other:?}"),
    };
    assert!(error.contains("header sha256"), "{error}");
}
