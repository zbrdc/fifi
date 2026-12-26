//! Tests for the minicpm5 opener. A tiny spec with a distinct value in every field exercises every
//! rejection path on synthetic files. An always-run golden table pins the real spec to the
//! published Q4_K_M file role by role. The env-gated test opens the real artifact.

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

/// One deterministic byte per position. The content is dequantizable junk, so only the block
/// structure must be valid.
fn gguf_file(kvs: &[Vec<u8>], tensors: &[FileTensor]) -> Vec<u8> {
    gguf_file_with(kvs, tensors, |_, data| {
        for (index, byte) in data.iter_mut().enumerate() {
            // bytes stay <= 0x3E so no F16/F32 halfword lands in the NaN/Inf
            // exponent range while still varying across every quant block
            *byte = (index % 63) as u8;
        }
    })
}

/// The file of `kvs` and `tensors`, with `fill` writing each tensor's bytes.
fn gguf_file_with(
    kvs: &[Vec<u8>],
    tensors: &[FileTensor],
    mut fill: impl FnMut(&FileTensor, &mut [u8]),
) -> Vec<u8> {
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
        fill(tensor, &mut out[start..]);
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

/// The sha256 of the published Q4_K_M header: the exact artifact the opener was written against.
/// The header is the 5,150,218 bytes up to the tensor data, alignment padding excluded.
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

// ---- host reference (the qualification oracle) ----

/// The stage names the reference emits for a spec, in order: every layer's
/// attention stages, the router stages for a routed layer, then the head.
fn reference_stage_names(spec: &MiniCPM5Spec) -> Vec<String> {
    let mut names = vec!["embd".to_owned()];
    for layer in 0..spec.layers {
        for stage in [
            "attn_norm",
            "q_gate",
            "k",
            "v",
            "attn_out",
            "attn_proj",
            "resid_attn",
            "ffn_norm",
        ] {
            names.push(format!("l{layer}.{stage}"));
        }
        if layer >= spec.leading_dense {
            for stage in [
                "router_logits",
                "topk_ids",
                "topk_weights",
                "experts_out",
                "shexp_out",
            ] {
                names.push(format!("l{layer}.{stage}"));
            }
        }
        names.push(format!("l{layer}.ffn_out"));
        names.push(format!("l{layer}.out"));
    }
    names.extend(["final_norm".to_owned(), "logits".to_owned()]);
    names
}

/// One row width per stage name for a spec.
fn reference_stage_width(name: &str, spec: &MiniCPM5Spec) -> usize {
    let (base, last) = name.rsplit_once('.').unwrap_or((name, ""));
    match base {
        "embd" | "final_norm" => spec.hidden as usize,
        "logits" => spec.vocab as usize,
        _ => match last {
            "q_gate" => spec.heads as usize * 2 * spec.head_dim as usize,
            "k" | "v" => spec.kv_heads as usize * spec.head_dim as usize,
            "attn_out" => spec.heads as usize * spec.head_dim as usize,
            "router_logits" => spec.experts as usize,
            "topk_ids" | "topk_weights" => spec.experts_used as usize,
            _ => spec.hidden as usize,
        },
    }
}

fn reference_stage<'a>(stages: &'a [(String, Vec<f32>)], name: &str) -> &'a [f32] {
    stages
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("stage {name} was not emitted"))
        .1
        .as_slice()
}

fn run_reference(
    model: &MiniCPM5Model,
    tokens: &[u32],
    hf_routes: reference::Routes,
) -> Vec<(String, Vec<f32>)> {
    let mut stages = Vec::new();
    reference::forward(
        model,
        tokens,
        &mut |name, data| {
            stages.push((name.to_owned(), data.to_vec()));
        },
        hf_routes,
    )
    .expect("the reference forward succeeds");
    stages
}

/// The dump's kept sets, one slice per layer, as the reference's tie oracle.
fn hf_routes_of(sequence: &HfSequence, spec: MiniCPM5Spec) -> Vec<Vec<Vec<usize>>> {
    (0..spec.layers)
        .map(|layer| {
            let path = sequence.dir.join(format!("l{layer}.topk_ids.f32"));
            if !path.exists() {
                return Vec::new();
            }
            rows_of(&read_f32_file(&path), spec.experts_used as usize)
                .iter()
                .map(|row| row.iter().map(|&e| e as usize).collect())
                .collect()
        })
        .collect()
}

/// The reference's incremental decode reproduces its full forward bit for bit on every stage. The
/// decode emits the modeling code's stage order with finite values of the pinned widths. The router
/// keeps its invariants. The tiny member carries dequantizable junk, so this pins structure
/// and self-consistency. The numerical oracle is the Hugging Face test below.
#[test]
fn the_reference_decodes_bit_for_bit_against_its_full_forward() {
    let spec = tiny_spec();
    let path = write(&metadata(spec), &file_tensors(spec), "reference");
    let model = open_with_spec(&path, None, spec).expect("the tiny member opens");
    let tokens: Vec<u32> = (0..7u32).map(|i| i * 71 % spec.vocab as u32).collect();
    let positions = tokens.len();

    let full = run_reference(&model, &tokens, None);
    let names: Vec<&str> = full.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, reference_stage_names(&spec));
    for (name, data) in &full {
        assert!(
            data.iter().all(|v| v.is_finite()),
            "{name} has non-finite values"
        );
        assert_eq!(
            data.len(),
            positions * reference_stage_width(name, &spec),
            "{name}"
        );
    }
    // Handing the reference its own kept sets, and none for the dense layer,
    // changes nothing and forces no tie.
    let used = spec.experts_used as usize;
    let routes: Vec<Vec<Vec<usize>>> = (0..spec.layers)
        .map(|layer| {
            let name = format!("l{layer}.topk_ids");
            full.iter()
                .find(|(n, _)| n == &name)
                .map(|(_, data)| {
                    data.chunks(used)
                        .map(|c| c.iter().map(|&e| e as usize).collect())
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect();
    assert!(run_reference(&model, &tokens, Some(&routes)) == full);
    for layer in spec.leading_dense..spec.layers {
        let ids = reference_stage(&full, &format!("l{layer}.topk_ids"));
        let weights = reference_stage(&full, &format!("l{layer}.topk_weights"));
        for pos in 0..positions {
            let ids = &ids[pos * used..(pos + 1) * used];
            assert!(
                ids.windows(2).all(|w| w[0] < w[1])
                    && ids.last().is_some_and(|&e| e < spec.experts as f32),
                "layer {layer} position {pos}: expert ids {ids:?} must ascend within the roster"
            );
            let sum: f32 = weights[pos * used..(pos + 1) * used].iter().sum();
            assert!(
                (sum - spec.routed_scale).abs() < 1e-3,
                "layer {layer} position {pos}: weights sum to {sum}"
            );
        }
    }

    let mut decode = reference::Decode::new(&model).expect("the decoder opens");
    for (pos, &token) in tokens.iter().enumerate() {
        let mut step = Vec::new();
        let logits = decode
            .push(
                token,
                &mut |name, data| step.push((name.to_owned(), data.to_vec())),
                None,
            )
            .expect("the decode step succeeds");
        assert_eq!(decode.position(), pos + 1);
        assert_eq!(step.len(), full.len(), "step {pos} emits every stage");
        for ((name, data), (full_name, full_data)) in step.iter().zip(&full) {
            assert_eq!(name, full_name);
            let width = data.len();
            assert_eq!(width, reference_stage_width(name, &spec));
            assert_eq!(
                data.as_slice(),
                &full_data[pos * width..(pos + 1) * width],
                "{name} at step {pos}"
            );
        }
        let vocab = spec.vocab as usize;
        assert_eq!(
            logits.as_slice(),
            &reference_stage(&full, "logits")[pos * vocab..(pos + 1) * vocab]
        );
    }
    let _ = std::fs::remove_file(path);
}

/// Writes one layer's tensors dequantized to `<MINICPM5_ORACLE_DUMP>/<name>.f32`: little-endian F32
/// in GGUF order. For `global`, the test writes every non-layer tensor, and for `all`, every
/// tensor. These dumped tensors are the exact numbers the reference reads, so the Hugging Face
/// oracle can run on them. `MINICPM5_ORACLE_ROLE` narrows this to `exps` (the routed experts, about
/// 2 GB per layer) or `dense` (everything else). Thus the oracle can stream one layer's experts at
/// a time. This test needs `MINICPM5_Q4_KM`, `MINICPM5_ORACLE_DUMP` and `MINICPM5_ORACLE_LAYER`
/// (`<layer>`, `global` or `all`). It skips for a missing variable.
#[test]
fn the_reference_dumps_tensors_for_the_hf_oracle() {
    let vars = (
        std::env::var("MINICPM5_Q4_KM"),
        std::env::var("MINICPM5_ORACLE_DUMP"),
        std::env::var("MINICPM5_ORACLE_LAYER"),
    );
    let (Ok(model_path), Ok(dir), Ok(layer)) = vars else {
        eprintln!(
            "skipped: MINICPM5_Q4_KM, MINICPM5_ORACLE_DUMP and MINICPM5_ORACLE_LAYER are needed"
        );
        return;
    };
    let role = std::env::var("MINICPM5_ORACLE_ROLE").unwrap_or_default();
    assert!(
        matches!(role.as_str(), "" | "exps" | "dense"),
        "MINICPM5_ORACLE_ROLE is one of exps or dense, got {role:?}"
    );
    let model =
        open_minicpm5_15b_a2b5(Path::new(&model_path), None).expect("the published file opens");
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prefix = if matches!(layer.as_str(), "global" | "all") {
        String::new()
    } else {
        format!("blk.{layer}.")
    };
    let in_scope = |name: &str| match layer.as_str() {
        "global" => !name.starts_with("blk."),
        "all" => true,
        _ => name.starts_with(&prefix),
    };
    let in_role = |name: &str| match role.as_str() {
        "exps" => name.starts_with("blk.") && name.contains("_exps."),
        "dense" => !(name.starts_with("blk.") && name.contains("_exps.")),
        _ => true,
    };
    let names: Vec<String> = MINICPM5_15B_A2B5
        .inventory()
        .into_iter()
        .map(|expected| expected.name)
        .filter(|name| in_scope(name) && in_role(name))
        .collect();
    assert!(
        !names.is_empty(),
        "no tensors match layer {layer:?} role {role:?}"
    );
    for name in names {
        let data = model.read_f32(&name).expect("the tensor reads");
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{name}.f32")), bytes).unwrap();
        eprintln!("dump {name} {}", data.len());
    }
}

/// A Hugging Face dump set: one directory per sequence, holding `tokens.txt`
/// and one `<stage>.f32` per recorded stage.
struct HfSequence {
    name: String,
    dir: PathBuf,
    tokens: Vec<u32>,
}

fn hf_sequences(root: &std::path::Path) -> Vec<HfSequence> {
    let mut sequences: Vec<HfSequence> = std::fs::read_dir(root)
        .unwrap_or_else(|e| panic!("read {}: {e}", root.display()))
        .filter_map(|entry| {
            let dir = entry.ok()?.path();
            let tokens_file = dir.join("tokens.txt");
            let text = std::fs::read_to_string(tokens_file).ok()?;
            let tokens = text
                .split_whitespace()
                .map(|t| t.parse::<u32>().expect("a token id"))
                .collect();
            Some(HfSequence {
                name: dir.file_name()?.to_str()?.to_owned(),
                dir,
                tokens,
            })
        })
        .collect();
    sequences.sort_by(|a, b| a.name.cmp(&b.name));
    if let Ok(names) = std::env::var("MINICPM5_SEQUENCES") {
        // Named sequences only, so a 143-position prompt fits a runner cap.
        let wanted: Vec<&str> = names.split(',').map(str::trim).collect();
        sequences.retain(|s| wanted.contains(&s.name.as_str()));
    }
    assert!(
        !sequences.is_empty(),
        "no sequence directories under {}",
        root.display()
    );
    sequences
}

fn read_f32_file(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn rows_of(data: &[f32], width: usize) -> Vec<Vec<f32>> {
    data.chunks_exact(width).map(<[f32]>::to_vec).collect()
}

/// The arms a dump set can hold: `dequant` runs Hugging Face on the tensors the reference reads,
/// so the deltas are execution arithmetic alone. The `bf16` arm runs it on the checkpoint's own
/// bf16 weights, so the deltas add the weight conversion.
fn hf_arm(root: &std::path::Path) -> String {
    std::fs::read_to_string(root.join("arm.txt"))
        .unwrap_or_else(|e| panic!("read {}/arm.txt: {e}", root.display()))
        .trim()
        .to_owned()
}

/// Prints the worst difference as a fraction of the dump's range, and asserts on an arm
/// that asserts values. A set `MINICPM5_MEASURE` drops the assertion. Returns the fraction.
fn compare_stage(
    sequence: &str,
    name: &str,
    mine: &[f32],
    hf: &[f32],
    tol: f32,
    assert_values: bool,
) -> f32 {
    assert_eq!(mine.len(), hf.len(), "{sequence} {name}: lengths differ");
    assert!(
        mine.iter().all(|v| v.is_finite()),
        "{sequence} {name}: non-finite reference values"
    );
    let (mut worst, mut worst_at) = (0f32, 0usize);
    for (i, (&a, &b)) in mine.iter().zip(hf).enumerate() {
        let diff = (a - b).abs();
        if diff > worst {
            worst = diff;
            worst_at = i;
        }
    }
    let range = hf.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    eprintln!(
        "measure {sequence} {name}: worst/range {:+.3e} (tol {:.0e})",
        worst / range,
        tol
    );
    if assert_values && std::env::var("MINICPM5_MEASURE").is_err() {
        assert!(
            worst <= tol * range,
            "{sequence} stage {name} diverged: abs diff {worst:.3e} vs tol {:.3e} at [{worst_at}] (reference {}, hf {})",
            tol * range,
            mine[worst_at],
            hf[worst_at],
        );
    }
    worst / range
}

/// Fraction of positions where the two rows agree on the argmax, and the positions where they do
/// not. The diagnostic arm's floor on the top-token agreement: the conversion's own disagreements
/// between the two Hugging Face runs, plus one position. `MINICPM5_HF_OTHER` names the other arm's
/// root. Without the variable, the floor is 0.90.
fn diagnostic_floor(sequence: &HfSequence, vocab: usize) -> f64 {
    let Ok(other) = std::env::var("MINICPM5_HF_OTHER") else {
        return 0.90;
    };
    let rows = |path: &std::path::Path| rows_of(&read_f32_file(path), vocab);
    let dequant = std::path::Path::new(&other)
        .join(&sequence.name)
        .join("logits.f32");
    let bf16 = sequence.dir.join("logits.f32");
    let (conversion_agreement, _) = top_token_agreement(&rows(&dequant), &rows(&bf16));
    let n = sequence.tokens.len() as f64;
    ((conversion_agreement * n - 1.0) / n).max(0.0)
}

fn top_token_agreement(mine: &[Vec<f32>], hf: &[Vec<f32>]) -> (f64, Vec<usize>) {
    let disagreements: Vec<usize> = mine
        .iter()
        .zip(hf)
        .enumerate()
        .filter_map(|(pos, (m, h))| {
            let argmax = |r: &[f32]| (0..r.len()).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
            (argmax(m) != argmax(h)).then_some(pos)
        })
        .collect();
    (
        1.0 - disagreements.len() as f64 / mine.len() as f64,
        disagreements,
    )
}

/// Positions where the kept expert sets differ, with the gap between the last
/// kept and the first dropped choice score at each.
fn router_disagreements(
    mine_ids: &[Vec<f32>],
    hf_ids: &[Vec<f32>],
    logits: &[Vec<f32>],
    bias: &[f32],
) -> Vec<(usize, f32)> {
    mine_ids
        .iter()
        .zip(hf_ids)
        .enumerate()
        .filter_map(|(pos, (m, h))| {
            if m == h {
                return None;
            }
            let mut choice: Vec<f32> = logits[pos]
                .iter()
                .zip(bias)
                .map(|(&l, &b)| (1.0 / (1.0 + (-f64::from(l)).exp())) as f32 + b)
                .collect();
            choice.sort_by(|a, b| b.total_cmp(a));
            let kept = m.len();
            Some((pos, choice[kept - 1] - choice[kept]))
        })
        .collect()
}

/// The published Q4_K_M file against the Hugging Face dumps in two stages.
///
/// Stage A runs the whole graph unforced. It compares every recorded stage at a loose fraction of
/// its range, the router's kept sets, and the top token at every position. Stage B teacher-forces
/// every layer from the dump's own input rows at a tight fraction, so the measurement covers one
/// layer's arithmetic alone. Then the test compares the incremental decoder with the dump's logits
/// at every position of the first sequence. The `dequant` arm asserts. The `bf16` arm measures
/// and asserts only the top-token agreement, because it also carries the weight conversion.
/// The test needs `MINICPM5_Q4_KM` and `MINICPM5_HF_DUMPS`. It skips for a missing variable.
/// Every stage prints its measurement. `MINICPM5_MEASURE` drops the assertions. `MINICPM5_JOURNAL`
/// names a directory. With it set, the test writes the full forward's logits and the stage lines
/// under `<arm>-<sequence>/` after a sequence's stages. A rerun that finds them skips both stage
/// passes and decodes against the file. The decode prints one line per position, so a runner cap
/// leaves the positions verified so far in the log. The router adopts the dump's kept set only for
/// an exact f32 tie between the differing experts. Every other difference stands. The fixture is
/// the published layer 8 at chat row 24. Biases 264.593933 and 264.526459 with sigmoids 0.145598
/// and 0.213062 differ by 1e-5 exactly and round to one f32 score, 264.739532.
#[test]
fn route_adopts_the_dump_choice_only_within_an_exact_tie() {
    let spec = tiny_spec();
    let hidden = spec.hidden as usize;
    let logits = [-1.769_550_7, -1.306_563_6, 0.5, 0.25, -0.25, -4.0];
    let bias = [264.593_93, 264.526_46, 264.9, 264.8, 264.1, 264.0];
    let mut router = vec![0.0; logits.len() * hidden];
    for (e, &l) in logits.iter().enumerate() {
        router[e * hidden] = l;
    }
    let mut x = vec![0.0; hidden];
    x[0] = 1.0;
    let run = |hf: Option<&[usize]>| reference::route(spec, &router, &bias, &x, hf);

    let (_, own, weights, forced) = run(None);
    assert_eq!((own.as_slice(), forced), (&[0, 2, 3][..], false));

    let (_, adopted, _, forced) = run(Some(&[1, 2, 3]));
    assert_eq!((adopted.as_slice(), forced), (&[1, 2, 3][..], true));

    let (_, kept, _, forced) = run(Some(&[1, 2, 5]));
    assert_eq!((kept.as_slice(), forced), (&[0, 2, 3][..], false));

    let (_, same, _, forced) = run(Some(&[0, 2, 3]));
    assert_eq!((same.as_slice(), forced), (&[0, 2, 3][..], false));
    let total: f32 = weights.iter().sum();
    assert!((total - spec.routed_scale).abs() < 1e-5);
}

#[test]
fn the_host_reference_matches_the_hugging_face_dumps() {
    let (Ok(model_path), Ok(dumps)) = (
        std::env::var("MINICPM5_Q4_KM"),
        std::env::var("MINICPM5_HF_DUMPS"),
    ) else {
        eprintln!("skipped: MINICPM5_Q4_KM and MINICPM5_HF_DUMPS are unset");
        return;
    };
    let root = std::path::PathBuf::from(dumps);
    let arm = hf_arm(&root);
    let (loose, tight, assert_values) = match arm.as_str() {
        "dequant" => (2e-2, 1e-3, true),
        "bf16" => (1.0, 1.0, false),
        other => panic!("unknown dump arm {other:?}"),
    };
    let model =
        open_minicpm5_15b_a2b5(Path::new(&model_path), None).expect("the published file opens");
    let spec = model.spec();
    let hidden = spec.hidden as usize;
    let used = spec.experts_used as usize;
    let vocab = spec.vocab as usize;
    let measure = std::env::var("MINICPM5_MEASURE").is_ok();

    let journal = std::env::var("MINICPM5_JOURNAL")
        .ok()
        .map(std::path::PathBuf::from);
    for (index, sequence) in hf_sequences(&root).into_iter().enumerate() {
        let routes = assert_values.then(|| hf_routes_of(&sequence, spec));
        let journal_dir = journal
            .as_ref()
            .map(|root| root.join(format!("{arm}-{}", sequence.name)));
        let full_logits_path = journal_dir.as_ref().map(|dir| dir.join("full-logits.f32"));
        if let Some(path) = full_logits_path.as_ref().filter(|path| path.exists()) {
            // The stages are journaled: their lines are in the sidecar, and the
            // decode runs against the file without the two stage passes.
            let sidecar = journal_dir.as_ref().expect("a journal directory");
            eprint!(
                "{}",
                std::fs::read_to_string(sidecar.join("stages.txt"))
                    .expect("the journaled stage lines")
            );
            eprintln!(
                "measure {} stages journaled at {}",
                sequence.name,
                path.display()
            );
            if index == 0 {
                let hf = rows_of(&read_f32_file(&sequence.dir.join("logits.f32")), vocab);
                decode_positions(
                    &model,
                    &sequence,
                    &read_f32_file(path),
                    &hf,
                    routes.as_deref(),
                    loose,
                    measure,
                    assert_values,
                );
            }
            continue;
        }
        let mut stages = String::new();
        let full = run_reference(&model, &sequence.tokens, routes.as_deref());
        let recorded: Vec<String> = full
            .iter()
            .filter(|(name, _)| sequence.dir.join(format!("{name}.f32")).exists())
            .map(|(name, _)| name.clone())
            .collect();
        assert!(
            recorded.len() >= 4,
            "{}: too few recorded stages",
            sequence.name
        );

        // Stage A: the whole graph, unforced.
        let mut worst_a = (0f32, "");
        for name in &recorded {
            let hf = read_f32_file(&sequence.dir.join(format!("{name}.f32")));
            let fraction = compare_stage(
                &sequence.name,
                name,
                reference_stage(&full, name),
                &hf,
                loose,
                assert_values,
            );
            if fraction > worst_a.0 {
                worst_a = (fraction, name);
            }
        }
        say(
            &mut stages,
            format_args!(
                "{}: stage A worst {}/range {:+.3e} (tol {:.0e})",
                sequence.name, worst_a.1, worst_a.0, loose
            ),
        );
        let hf_logits = rows_of(&read_f32_file(&sequence.dir.join("logits.f32")), vocab);
        let mine_logits = rows_of(reference_stage(&full, "logits"), vocab);
        let (agreement, disagreements) = top_token_agreement(&mine_logits, &hf_logits);
        say(
            &mut stages,
            format_args!(
                "measure {} top-token agreement {agreement:.4} at {:?}",
                sequence.name, disagreements
            ),
        );
        if !measure {
            let floor = if assert_values {
                0.99
            } else {
                diagnostic_floor(&sequence, vocab)
            };
            say(
                &mut stages,
                format_args!("measure {} top-token floor {floor:.4}", sequence.name),
            );
            assert!(
                agreement >= floor,
                "{}: top-token agreement {agreement:.4} below {floor}",
                sequence.name
            );
        }
        let mut router_mismatches = 0usize;
        for layer in spec.leading_dense..spec.layers {
            let ids_name = format!("l{layer}.topk_ids");
            if !sequence.dir.join(format!("{ids_name}.f32")).exists() {
                continue;
            }
            let bias = model
                .read_f32(&format!("blk.{layer}.exp_probs_b.bias"))
                .unwrap();
            let mine_ids = rows_of(reference_stage(&full, &ids_name), used);
            let hf_ids = rows_of(
                &read_f32_file(&sequence.dir.join(format!("{ids_name}.f32"))),
                used,
            );
            let logits = rows_of(
                reference_stage(&full, &format!("l{layer}.router_logits")),
                spec.experts as usize,
            );
            let diffs = router_disagreements(&mine_ids, &hf_ids, &logits, &bias);
            router_mismatches += diffs.len();
            if !diffs.is_empty() {
                let gaps: Vec<String> = diffs.iter().map(|(p, g)| format!("{p}:{g:.2e}")).collect();
                say(
                    &mut stages,
                    format_args!(
                        "measure {} l{layer} router kept sets differ at (position:gap) {}",
                        sequence.name,
                        gaps.join(" ")
                    ),
                );
            }
        }
        say(
            &mut stages,
            format_args!(
                "measure {} router kept-set mismatches {router_mismatches}",
                sequence.name
            ),
        );
        let swaps: Vec<(usize, usize)> = (spec.leading_dense..spec.layers)
            .filter_map(|layer| {
                full.iter()
                    .find(|(name, _)| name == &format!("l{layer}.tie_swaps"))
                    .map(|(_, data)| (layer, data[0] as usize))
            })
            .collect();
        let forced: usize = swaps.iter().map(|(_, n)| n).sum();
        let listed: Vec<String> = swaps.iter().map(|(l, n)| format!("l{l}:{n}")).collect();
        say(
            &mut stages,
            format_args!(
                "measure {} router exact-tie swaps forced {forced} ({})",
                sequence.name,
                listed.join(" ")
            ),
        );
        if !measure && assert_values {
            assert_eq!(
                router_mismatches, 0,
                "{}: router kept sets differ",
                sequence.name
            );
        }

        // Stage B: every layer from the dump's own input rows, then the head.
        let mut worst_b = (0f32, String::new());
        for layer in 0..spec.layers {
            let input_name: String = if layer == 0 {
                "embd".to_owned()
            } else {
                format!("l{}.out", layer - 1)
            };
            let input_path = sequence.dir.join(format!("{input_name}.f32"));
            if !input_path.exists() {
                continue;
            }
            let input = rows_of(&read_f32_file(&input_path), hidden);
            let mut forced = Vec::new();
            let mut kv = reference::KV::new(spec);
            reference::layer_forward(
                &model,
                spec,
                layer,
                &input,
                &mut kv,
                &mut |name, data| forced.push((name.to_owned(), data.to_vec())),
                routes.as_deref().map(|r| r[layer].as_slice()),
            )
            .expect("the teacher-forced layer succeeds");
            for (name, data) in &forced {
                let path = sequence.dir.join(format!("{name}.f32"));
                if path.exists() {
                    let fraction = compare_stage(
                        &sequence.name,
                        name,
                        data,
                        &read_f32_file(&path),
                        tight,
                        assert_values,
                    );
                    if fraction > worst_b.0 {
                        worst_b = (fraction, name.clone());
                    }
                }
            }
            if layer + 1 == spec.layers {
                let norm_w = model.read_f32("output_norm.weight").unwrap();
                let out_w = model.read_f32("output.weight").unwrap();
                let mut head = Vec::new();
                let final_rows = reference_stage(&forced, &format!("l{layer}.out")).to_vec();
                reference::head(
                    spec,
                    &rows_of(&final_rows, hidden),
                    &norm_w,
                    &out_w,
                    &mut |name, data| {
                        head.push((name.to_owned(), data.to_vec()));
                    },
                )
                .unwrap();
                for (name, data) in &head {
                    let fraction = compare_stage(
                        &sequence.name,
                        name,
                        data,
                        &read_f32_file(&sequence.dir.join(format!("{name}.f32"))),
                        tight,
                        assert_values,
                    );
                    if fraction > worst_b.0 {
                        worst_b = (fraction, name.clone());
                    }
                }
            }
        }
        say(
            &mut stages,
            format_args!(
                "{}: stage B worst {}/range {:+.3e} (tol {:.0e})",
                sequence.name, worst_b.1, worst_b.0, tight
            ),
        );

        if let Some(dir) = &journal_dir {
            std::fs::create_dir_all(dir).expect("the journal directory");
            let logits: Vec<u8> = reference_stage(&full, "logits")
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(dir.join("full-logits.f32"), logits).expect("the logits journal");
            std::fs::write(dir.join("stages.txt"), &stages).expect("the stage lines journal");
        }

        // Incremental decode against the dump's logits, one sequence.
        if index == 0 {
            decode_positions(
                &model,
                &sequence,
                reference_stage(&full, "logits"),
                &hf_logits,
                routes.as_deref(),
                loose,
                measure,
                assert_values,
            );
        }
    }
}

/// Prints a stage line and keeps it for the journal's sidecar.
fn say(stages: &mut String, args: std::fmt::Arguments<'_>) {
    eprintln!("{args}");
    stages.push_str(&args.to_string());
    stages.push('\n');
}

/// The incremental decode of one sequence: every position bit-exact with the
/// full forward's logits (`full_logits`, row-major), and within tolerance of the
/// dump's. One line per position, so a runner cap leaves the verified positions
/// in the log.
#[allow(clippy::too_many_arguments)]
fn decode_positions(
    model: &MiniCPM5Model,
    sequence: &HfSequence,
    full_logits: &[f32],
    hf_logits: &[Vec<f32>],
    routes: reference::Routes<'_>,
    loose: f32,
    measure: bool,
    assert_values: bool,
) {
    let vocab = model.spec().vocab as usize;
    let mut decode = reference::Decode::new(model).expect("the decoder opens");
    let mut positions_ok = 0usize;
    for (pos, &token) in sequence.tokens.iter().enumerate() {
        let logits = decode
            .push(token, &mut |_, _| {}, routes)
            .expect("the decode step succeeds");
        let row = &full_logits[pos * vocab..(pos + 1) * vocab];
        if logits.as_slice() == row {
            positions_ok += 1;
        } else {
            panic!(
                "{}: decode step {pos} differs from the full forward bit for bit",
                sequence.name
            );
        }
        assert!(logits.iter().all(|v| v.is_finite()));
        let tol = loose * hf_logits[pos].iter().fold(0f32, |m, v| m.max(v.abs()));
        if !measure && assert_values {
            let worst = logits
                .iter()
                .zip(&hf_logits[pos])
                .fold(0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                worst <= tol,
                "{}: decode step {pos} logits differ by {worst:.3e}",
                sequence.name
            );
        }
        eprintln!("measure {} decode step {pos} bit-exact", sequence.name);
    }
    eprintln!(
        "measure {} incremental decode positions {positions_ok} bit-exact with the full forward",
        sequence.name
    );
}

#[derive(Debug, Clone, Copy)]
struct VocabParityMetrics {
    top1_ref: usize,
    top1_cand: usize,
    top1_eq: bool,
    top5_hit: usize,
    kld: f64,
    cos: f64,
    max_abs_diff: f64,
}

/// Fail-closed full-vocabulary logit comparison shared across `MiniCPM5` F16 vs Int8G32
/// parity suites. Rejects any non-finite logit, softmax denominator, norm, or reduction
/// (`NaN`/`±Inf`) before computing top-k agreement, KLD, or cosine similarity, delegating
/// cosine similarity and max-abs error reductions to `crate::test_parity`.
fn compare_vocab_logits_step(
    ref_logits: &[f32],
    cand_logits: &[f32],
) -> Result<VocabParityMetrics, &'static str> {
    if ref_logits.is_empty() || ref_logits.len() != cand_logits.len() {
        return Err("mismatched or empty logit slice");
    }
    if ref_logits.iter().any(|v| !v.is_finite()) {
        return Err("non-finite reference logit");
    }
    if cand_logits.iter().any(|v| !v.is_finite()) {
        return Err("non-finite candidate logit");
    }

    let cos = crate::test_parity::strict_cosine(ref_logits, cand_logits, 1e-12);
    if !cos.is_finite() {
        return Err("zero or non-finite logit norm");
    }
    let max_abs_diff = f64::from(crate::test_parity::strict_max_abs_diff(
        ref_logits,
        cand_logits,
    ));
    if !max_abs_diff.is_finite() {
        return Err("non-finite parity reduction");
    }

    let max_a = ref_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_b = cand_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_a.is_finite() || !max_b.is_finite() {
        return Err("non-finite logit maximum");
    }

    let sum_a: f64 = ref_logits.iter().map(|&x| f64::from(x - max_a).exp()).sum();
    let sum_b: f64 = cand_logits
        .iter()
        .map(|&x| f64::from(x - max_b).exp())
        .sum();
    if !sum_a.is_finite() || sum_a <= 0.0 || !sum_b.is_finite() || sum_b <= 0.0 {
        return Err("non-finite or non-positive softmax denominator");
    }

    let mut kld = 0.0f64;
    for (&va, &vb) in ref_logits.iter().zip(cand_logits.iter()) {
        let pa = f64::from(va - max_a).exp() / sum_a;
        let pb = f64::from(vb - max_b).exp() / sum_b;
        if pa > 1e-30 {
            kld += pa * (pa.ln() - pb.max(1e-30).ln());
        }
    }
    if !kld.is_finite() {
        return Err("non-finite parity reduction");
    }

    let mut oa: Vec<(usize, f32)> = ref_logits.iter().copied().enumerate().collect();
    let mut ob: Vec<(usize, f32)> = cand_logits.iter().copied().enumerate().collect();
    oa.sort_by(|x, y| y.1.total_cmp(&x.1));
    ob.sort_by(|x, y| y.1.total_cmp(&x.1));
    let top1_eq = oa[0].0 == ob[0].0;
    let top5_b: std::collections::HashSet<usize> =
        ob[..5.min(ob.len())].iter().map(|x| x.0).collect();
    let top5_hit = oa[..5.min(oa.len())]
        .iter()
        .filter(|x| top5_b.contains(&x.0))
        .count();

    Ok(VocabParityMetrics {
        top1_ref: oa[0].0,
        top1_cand: ob[0].0,
        top1_eq,
        top5_hit,
        kld,
        cos,
        max_abs_diff,
    })
}

#[test]
fn vocab_parity_rejects_non_finite_reference_or_candidate_logits() {
    let valid_a = [3.0f32, 1.0, -0.5, 0.25, -2.0, 0.5];
    let valid_b = [2.95f32, 1.02, -0.45, 0.20, -1.9, 0.48];
    let ok = compare_vocab_logits_step(&valid_a, &valid_b).expect("finite logits pass");
    assert_eq!(ok.top1_ref, 0);
    assert_eq!(ok.top1_cand, 0);
    assert!(ok.top1_eq);
    assert_eq!(ok.top5_hit, 5);
    assert!(ok.kld.is_finite() && ok.kld < 1e-2);
    assert!(ok.cos.is_finite() && ok.cos > 0.99);
    assert!(ok.max_abs_diff.is_finite() && ok.max_abs_diff < 0.2);

    let mut nan_ref = valid_a;
    nan_ref[3] = f32::NAN;
    assert_eq!(
        compare_vocab_logits_step(&nan_ref, &valid_b).unwrap_err(),
        "non-finite reference logit"
    );

    let mut nan_cand = valid_b;
    nan_cand[4] = f32::NAN;
    assert_eq!(
        compare_vocab_logits_step(&valid_a, &nan_cand).unwrap_err(),
        "non-finite candidate logit"
    );
    // Identical NaNs in both buffers must still fail closed rather than canceling out.
    assert!(compare_vocab_logits_step(&nan_ref, &nan_ref).is_err());

    let mut pos_inf = valid_b;
    pos_inf[0] = f32::INFINITY;
    assert_eq!(
        compare_vocab_logits_step(&valid_a, &pos_inf).unwrap_err(),
        "non-finite candidate logit"
    );

    let mut neg_inf = valid_a;
    neg_inf[5] = f32::NEG_INFINITY;
    assert_eq!(
        compare_vocab_logits_step(&neg_inf, &valid_b).unwrap_err(),
        "non-finite reference logit"
    );

    let zeros = [0.0f32; 6];
    assert_eq!(
        compare_vocab_logits_step(&zeros, &valid_b).unwrap_err(),
        "zero or non-finite logit norm"
    );
}

/// The step on a CUDA device. Each test skips without a visible device.
#[cfg(feature = "native-cuda")]
mod device {
    use std::path::Path;
    use std::rc::Rc;
    use std::sync::atomic::Ordering;

    mod paired;

    use super::super::cuda::open_minicpm5_model;
    use super::*;
    use crate::family::executor::GenerationState;
    use crate::family::project::cuda::CudaWeights;
    use crate::family::session::{DecodeSession, Limits, TokenStepper};
    use crate::family::step::loop_step::step::LoopStep;
    use crate::family::step::moe::scratch_word_error;
    use crate::family::step::recipe::Layer;
    use crate::family::step::tail::f32_values;
    use crate::kernels::cuda::resident::step_params::StepStatus;
    use crate::kernels::cuda::{CudaContext, device_present};
    use crate::tokenizer::{DecodeBatch, DecodeFinish, IncrementalDecoder, Tokenizer};
    use crate::weights::GgufWeights;

    #[test]
    #[ignore = "requires a leased CUDA device and MINICPM5_Q4_KM"]
    fn minicpm5_full_greedy_replay() -> Result<(), EngError> {
        let path = PathBuf::from(std::env::var_os("MINICPM5_Q4_KM").unwrap());
        crate::family::step::card_device::check_greedy_replay(
            "minicpm5_full_greedy_replay",
            &path,
            |rows| {
                let model = open_minicpm5_15b_a2b5(&path, Some(PUBLISHED_HEADER_SHA256))?;
                model.device_step(Rc::new(CudaContext::new()?), rows)
            },
        )
    }

    /// A logit row on exact f32 routes may differ from the reference by this fraction of its range.
    const EXACT_TOL: f32 = 1e-2;
    /// Quantized q8_1 / F16 & Int8G32 tensor-core routes tolerance across multi-row chunks.
    const QUANTIZED_TOL: f32 = 5e-2;

    /// The tiny member on a device: head size 128 with 16 query heads over one key head
    /// (GQA = 16, head_dim = 128).
    fn device_spec() -> MiniCPM5Spec {
        MiniCPM5Spec {
            head_dim: 128,
            heads: 16,
            kv_heads: 1,
            ..tiny_spec()
        }
    }

    /// The tiny member with mild weights: every quant block's scale is 1/8192 and plain floats lie
    /// in -2..2, keeping attention scores inside F16 / Int8G32 range.
    fn mild_file(spec: MiniCPM5Spec) -> Vec<u8> {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let f16 = |x: f32| half::f16::from_f32(x).to_le_bytes();
        gguf_file_with(&metadata(spec), &file_tensors(spec), |tensor, data| {
            if tensor.ty == GgufType::F32 {
                for value in data.as_chunks_mut::<4>().0 {
                    *value = ((next() as i32 - 128) as f32 / 64.0).to_le_bytes();
                }
                return;
            }
            for byte in data.iter_mut() {
                *byte = next();
            }
            let (block, scale_at) = match tensor.ty {
                GgufType::Q4K => (144, 0),
                GgufType::Q6K => (210, 208),
                _ => unreachable!("the tiny member has only Q4_K, Q6_K and F32 tensors"),
            };
            for bytes in data.chunks_exact_mut(block) {
                bytes[scale_at..scale_at + 2].copy_from_slice(&f16(1.0 / 8192.0));
                if tensor.ty == GgufType::Q4K {
                    bytes[2..4].copy_from_slice(&f16(0.0));
                }
            }
        })
    }

    fn context() -> Option<Rc<CudaContext>> {
        if !device_present("the MiniCPM5 step gate") {
            println!("SKIPPED minicpm5 step gate: no CUDA device");
            return None;
        }
        Some(Rc::new(CudaContext::new().expect("CUDA context")))
    }

    fn load_device_weights(
        ctx: &Rc<CudaContext>,
        file: &GgufWeights,
        spec: MiniCPM5Spec,
    ) -> CudaWeights {
        let model_layers = crate::family::minicpm::minicpm5::recipe::layers(spec);
        let mut names: Vec<String> = model_layers.iter().flat_map(Layer::tensors).collect();
        names.extend(["output_norm.weight".to_owned(), "output.weight".to_owned()]);
        let dense =
            crate::family::step::recipe::dense_tensors(&model_layers, Some("output.weight"));
        let fuses = crate::family::step::recipe::gate_fuses(&model_layers, spec.head_dim as usize);
        crate::family::step::expert_store::load_planned_native_dense(
            "minicpm5",
            ctx,
            file,
            &model_layers,
            &names,
            &dense,
            &fuses,
            crate::family::mem::DEVICE.runtime_overhead_floor,
            &["FIFI_HOST_EXPERT_BYTES"],
        )
        .expect("device load")
        .0
    }

    fn read_logits(step: &LoopStep<'_>, vocab: usize) -> Vec<f32> {
        step.stream().synchronize().expect("sync logits");
        let mut bytes = vec![0u8; vocab * 4];
        step.logits_row()
            .read_at(step.stream(), 0, &mut bytes)
            .expect("read logits");
        f32_values(&bytes)
    }

    /// The worst difference between two equal-length rows over the reference's range.
    fn gap(mine: &[f32], theirs: &[f32]) -> (f32, usize) {
        assert_eq!(mine.len(), theirs.len());
        assert!(
            mine.iter().all(|v| v.is_finite()),
            "a device value is not finite"
        );
        let range = theirs.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        let (mut worst, mut at) = (0f32, 0);
        for (i, (a, b)) in mine.iter().zip(theirs).enumerate() {
            let difference = (a - b).abs() / range;
            if difference > worst {
                (worst, at) = (difference, i);
            }
        }
        (worst, at)
    }

    /// Verifies shared `LoopStep` (multi-row tensor-core `attn_prefill` + 1-row `attn_decode` /
    /// `attn_decode_q8`) on both F16 and Int8G32 KV formats and exact vs quantized GEMMs against
    /// the host reference.
    #[test]
    fn the_step_matches_the_reference_on_a_tiny_member() {
        let Some(ctx) = context() else {
            return;
        };
        let spec = device_spec();
        let path = temp_path("step-device");
        std::fs::write(&path, mild_file(spec)).unwrap();
        let model = open_with_spec(&path, None, spec).expect("the tiny member opens");
        let tokens: Vec<u32> = (0..37u32).map(|i| i * 71 % spec.vocab as u32).collect();
        let embd = model.read_f32("token_embd.weight").expect("the embedding");
        let reference = run_reference(&model, &tokens, None);
        let theirs_logits = reference_stage(&reference, "logits");
        let h = spec.hidden as usize;
        let v = spec.vocab as usize;
        let prefill_n = tokens.len() - 1; // 36 rows (> 16) exercises FA2 d128_g16 chunk prefill
        let embed_rows: Vec<f32> = tokens[..prefill_n]
            .iter()
            .flat_map(|&t| embd[t as usize * h..(t as usize + 1) * h].iter().copied())
            .collect();
        let decode_token = tokens[prefill_n];
        let decode_row = &embd[decode_token as usize * h..(decode_token as usize + 1) * h];

        let file = GgufWeights::open(&path, LIMITS, None).expect("the file opens");
        let weights = load_device_weights(&ctx, &file, spec);

        for (q8_kv, kv_label) in [(false, "f16"), (true, "int8-g32")] {
            for (exact, tol) in [(true, EXACT_TOL), (false, QUANTIZED_TOL)] {
                let mut step =
                    open_minicpm5_model(Rc::clone(&ctx), &weights, spec, tokens.len(), q8_kv, 64)
                        .expect("the step admits the member");
                step.set_exact(exact);
                // `set_exact(true)` routes through 16-row F32 attention pieces, so walk 16 rows
                // at a time when reading per-chunk residuals; `exact=false` runs all 36 rows in
                // one tensor-core `d128_g16` prefill piece.
                let chunk_rows = if exact { 16 } else { prefill_n };
                for (chunk_idx, chunk_embed) in embed_rows.chunks(chunk_rows * h).enumerate() {
                    let chunk_p0 = chunk_idx * chunk_rows;
                    let chunk_len = chunk_embed.len() / h;
                    step.prefill(chunk_embed, chunk_p0).expect("prefill chunk");
                    for row in [0, 15, 16, prefill_n - 1] {
                        if (chunk_p0..chunk_p0 + chunk_len).contains(&row) {
                            step.head_of_row(row - chunk_p0).expect("head of row");
                            let got = read_logits(&step, v);
                            let (fraction, at) = gap(&got, &theirs_logits[row * v..(row + 1) * v]);
                            assert!(
                                fraction <= tol,
                                "kv={kv_label} exact={exact} prefill row {row}: diff {fraction:.3e} > {tol:.3e} at {at}"
                            );
                        }
                    }
                }
                step.decode(decode_row, prefill_n).expect("decode row");
                let got_decode = read_logits(&step, v);
                let (fraction, at) = gap(
                    &got_decode,
                    &theirs_logits[prefill_n * v..(prefill_n + 1) * v],
                );
                assert!(
                    fraction <= tol,
                    "kv={kv_label} exact={exact} decode row {prefill_n}: diff {fraction:.3e} > {tol:.3e} at {at}"
                );
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    /// The ByteLevel test tokenizer of `family/session.rs`: eight byte ids, the ids the sampler
    /// may choose from a model head that is wider.
    const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"post_processor":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},"merges":[]}}"#;

    /// A decode over `cells` positions that draws from the tokenizer's eight ids.
    fn limits(cells: usize) -> Limits<'static> {
        Limits {
            eos: &[],
            sampler_vocab: 8,
            context_limit: cells,
        }
    }

    /// Production executor parity via `MiniCPM5Model::device_step` (`LoopStep` + `CardStep`):
    /// feeds a 150-token prompt and decodes at multi-chunk boundaries without leaking device owners.
    #[test]
    fn the_loader_s_step_feeds_through_the_shared_executor() {
        let Some(ctx) = context() else {
            return;
        };
        let spec = device_spec();
        let path = temp_path("step-loader");
        std::fs::write(&path, mild_file(spec)).unwrap();
        let model = open_with_spec(&path, None, spec).expect("the tiny member opens");
        let tokens: Vec<u32> = (0..150u32)
            .map(|i| i.wrapping_mul(60_001) % spec.vocab as u32)
            .collect();
        let reference = run_reference(&model, &tokens, None);
        let theirs = reference_stage(&reference, "logits");
        let (v, cells) = (spec.vocab as usize, tokens.len());
        let mut stepper = model
            .device_step(Rc::clone(&ctx), cells)
            .expect("the device step");
        let owners = ctx.live_owners();
        stepper.feed_rows(&tokens).expect("the prompt");
        assert_eq!(stepper.fed(), 150, "fed the whole prompt");
        assert_eq!(ctx.live_owners(), owners, "after the success");
        for p in [15, 16, 31, 32, 149] {
            stepper.reset().expect("a new sequence");
            stepper.feed_rows(&tokens[..p]).expect("the prefix");
            let mine = stepper.logits(tokens[p]).expect("the logits row");
            let (fraction, at) = gap(&mine, &theirs[p * v..(p + 1) * v]);
            assert!(
                fraction <= QUANTIZED_TOL,
                "row {p} differs by {fraction:.3e} of its range at {at}"
            );
        }
        stepper.reset().expect("a new sequence");
        assert_eq!(ctx.live_owners(), owners, "after the reset");
        let _ = std::fs::remove_file(&path);
    }

    /// A chunk whose router sees a non-finite row flags a router fault on
    /// `LoopStep::take_router_fault` and recovers cleanly across reset with zero leaked owners.
    #[test]
    fn a_non_finite_row_ends_the_feed_with_the_router_fault() {
        let Some(ctx) = context() else {
            return;
        };
        let spec = device_spec();
        let path = temp_path("step-fault");
        std::fs::write(&path, mild_file(spec)).unwrap();
        let model = open_with_spec(&path, None, spec).expect("the tiny member opens");
        let embd = model.read_f32("token_embd.weight").expect("the embedding");
        let file = GgufWeights::open(&path, LIMITS, None).expect("the file opens");
        let weights = load_device_weights(&ctx, &file, spec);
        let mut step = open_minicpm5_model(Rc::clone(&ctx), &weights, spec, 8, false, 16)
            .expect("the step admits the member");
        // The f32 routes: the quantized route turns a NaN row into zeros before the router.
        step.set_exact(true);
        let h = spec.hidden as usize;
        let clean: Vec<f32> = [1usize, 2, 3]
            .into_iter()
            .flat_map(|t| embd[t * h..(t + 1) * h].iter().copied())
            .collect();
        let mut bad_rows = embd[4 * h..6 * h].to_vec();
        bad_rows[h..2 * h].fill(f32::NAN);

        let owners = ctx.live_owners();
        step.prefill(&clean, 0).expect("clean chunk enqueues");
        step.take_router_fault()
            .expect("a clean chunk records no fault");
        step.prefill(&bad_rows, 3).expect("faulting chunk enqueues");
        let error = step
            .take_router_fault()
            .expect_err("the fault is the feed's error");
        assert_eq!(
            error,
            EngError::Backend {
                operation: "route_experts",
                message: "the router reported a fault".to_owned(),
            }
        );
        assert_eq!(
            ctx.live_owners(),
            owners,
            "after the error, before any reset"
        );
        step.reset().expect("the reset after the fault");
        assert_eq!(ctx.live_owners(), owners, "after the reset");
        let _ = std::fs::remove_file(&path);
    }

    /// A NaN in the file's final norm: the logits of every row are then not finite while the
    /// router, upstream of the norm, stays healthy.
    fn poison_final_norm(path: &Path, spec: MiniCPM5Spec) {
        let model = open_with_spec(path, None, spec).expect("the tiny member opens");
        let at = model
            .header()
            .tensor("output_norm.weight")
            .expect("the final norm")
            .abs_offset() as usize;
        drop(model);
        let mut bytes = std::fs::read(path).unwrap();
        bytes[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn non_finite_logits_are_refused_at_the_sampler() {
        for (mask, operation, message) in [
            (1, "route_experts", "the router reported a fault"),
            (2, "sample", "logits hold a non-finite value"),
            (
                4,
                "step_params",
                "invalid step params or an out-of-range token id",
            ),
        ] {
            assert_eq!(
                StepStatus(mask).error(),
                Some(EngError::Backend {
                    operation,
                    message: message.to_owned(),
                })
            );
        }
        assert_eq!(
            scratch_word_error(StepStatus(4)),
            Err(EngError::Backend {
                operation: "step_params",
                message: "invalid step params or an out-of-range token id".to_owned(),
            })
        );
        assert_eq!(
            scratch_word_error(StepStatus(16)),
            Err(EngError::Backend {
                operation: "route_experts",
                message: "the routed block's status word holds an unmapped mask 0x10".to_owned(),
            })
        );
        assert_eq!(scratch_word_error(StepStatus(0)), Ok(()));
        let Some(ctx) = context() else {
            return;
        };
        let spec = device_spec();
        let path = temp_path("step-logits");
        std::fs::write(&path, mild_file(spec)).unwrap();
        poison_final_norm(&path, spec);
        let model = open_with_spec(&path, None, spec).expect("the tiny member opens");
        let mut stepper = model
            .device_step(Rc::clone(&ctx), 16)
            .expect("the device step");
        stepper.loop_step_mut().set_exact(true);
        let owners = ctx.live_owners();
        let tokenizer = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("the tokenizer");
        let mut job = GenerationState::new(IncrementalDecoder::new(&tokenizer)).with_max_tokens(8);
        let mut session = DecodeSession::default();
        session
            .prefill(&mut stepper, &[1, 2, 3], 16)
            .expect("the prompt");
        let error = session
            .decode(&mut stepper, &mut job, &limits(16))
            .expect_err("the logits row is not finite");
        assert_eq!(
            error,
            EngError::Backend {
                operation: "sample",
                message: "logits hold a non-finite value".to_owned(),
            }
        );
        assert_eq!(
            ctx.live_owners(),
            owners,
            "after the error, before any reset"
        );
        stepper.reset().expect("the reset after the fault");
        assert_eq!(ctx.live_owners(), owners, "after the reset");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_cancelled_generation_stops_before_the_next_chunk() {
        let Some(ctx) = context() else {
            return;
        };
        let spec = device_spec();
        let path = temp_path("step-cancel");
        std::fs::write(&path, mild_file(spec)).unwrap();
        let model = open_with_spec(&path, None, spec).expect("the tiny member opens");
        let mut stepper = model
            .device_step(Rc::clone(&ctx), 16)
            .expect("the device step");
        let tokenizer = Tokenizer::from_bytes(TOKENIZER_JSON.as_bytes()).expect("the tokenizer");
        let mut job = GenerationState::new(IncrementalDecoder::new(&tokenizer)).with_max_tokens(8);
        let mut session = DecodeSession::default();
        session
            .prefill(&mut stepper, &[1, 2, 3], 16)
            .expect("the prompt");
        let first = session
            .decode(&mut stepper, &mut job, &limits(16))
            .expect("one chunk decodes");
        assert_eq!(first.tokens.len(), 1, "one decoded token");
        assert_eq!(
            stepper.fed(),
            3,
            "the prompt's three rows; the decoded token is pending"
        );
        let owners = ctx.live_owners();
        job.cancel.store(true, Ordering::SeqCst);
        let result = session.decode(&mut stepper, &mut job, &limits(16));
        assert_eq!(
            result,
            Ok(DecodeBatch {
                tokens: Vec::new(),
                text: String::new(),
                finish: Some(DecodeFinish::Cancelled),
            })
        );
        assert_eq!(stepper.fed(), 0, "the cancelled job reset the step");
        assert_eq!(ctx.live_owners(), owners, "after the cancellation");
        let _ = std::fs::remove_file(&path);
    }

    /// The shared solo-start window-parity arm on the served MiniCPM5 step
    /// (`family::step::window_parity`). The arm runs the same hashed stream one row at a time to
    /// `start`. It then runs windows of `k` through the multi-row trunk and each row's decode
    /// head. With `FIFI_WINDOW_PARITY_OUT` set, the arm writes `<prefix>.k{k}` and `.ids` for the
    /// cross-family matched-seed comparison. `FIFI_WINDOW_PARITY_SOLO_K` / `_SOLO_START`
    /// select the window.
    #[test]
    fn the_minicpm5_step_windows_from_a_solo_start() {
        use crate::family::step::card_device::CardDevice;
        use crate::family::step::window_parity;
        use std::sync::Arc;

        let Some(ctx) = context() else {
            return;
        };
        let k: usize = std::env::var("FIFI_WINDOW_PARITY_SOLO_K").map_or(2, |v| v.parse().unwrap());
        let start: usize =
            std::env::var("FIFI_WINDOW_PARITY_SOLO_START").map_or(8, |v| v.parse().unwrap());
        let spec = device_spec();
        let (vocab, hidden) = (spec.vocab as usize, spec.hidden as usize);
        let path = temp_path("minicpm5-window-parity");
        std::fs::write(&path, mild_file(spec)).unwrap();
        let gguf = Arc::new(GgufWeights::open(&path, LIMITS, None).expect("the file opens"));
        let weights = load_device_weights(&ctx, &gguf, spec);
        // The card owns a 'static step; leak the weights as the production starter does.
        let weights: &'static CudaWeights = Box::leak(Box::new(weights));
        let step = open_minicpm5_model(Rc::clone(&ctx), weights, spec, 64, false, 64)
            .expect("the step admits the member");
        let mut card =
            CardDevice::new_for_shape(step, &gguf, vocab, hidden, 0).expect("the card device");
        let ids = window_parity::hashed_ids(48, vocab, 16);
        let rows = window_parity::arm_from(&mut card, &mut CardDevice::window_rows, &ids, k, start)
            .expect("the solo-start arm");
        eprintln!(
            "minicpm5 window parity k={k} from {start}: {} rows",
            rows.len()
        );
        if let Ok(prefix) = std::env::var("FIFI_WINDOW_PARITY_OUT") {
            let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            std::fs::write(format!("{prefix}.ids"), bytes).expect("the ids");
            let bytes: Vec<u8> = rows
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(format!("{prefix}.k{k}"), bytes).expect("the rows");
        }
        let _ = std::fs::remove_file(&path);
    }

    /// MiniCPM5's geometry (head_dim=128, GQA=16) is outside the head_dim==256 batched-window class
    /// (`step_can_batch_window_caps`, `step/cow_kv.rs`), so `CardDevice::batched()` is false
    /// and every decode takes the solo path. The pooled-window numerical divergence therefore
    /// cannot apply to this family. Pins the capability boundary. Extending the batched window to
    /// head_dim=128 (Phase C) must update this ratchet and add a pooled parity arm.
    #[test]
    fn minicpm5_geometry_stays_outside_the_batched_window_class() {
        use crate::family::step::card_device::CardDevice;
        use crate::family::step::pooled_host::PooledDeviceStep;
        use std::sync::Arc;

        let Some(ctx) = context() else {
            return;
        };
        let spec = device_spec();
        let (vocab, hidden) = (spec.vocab as usize, spec.hidden as usize);
        let path = temp_path("minicpm5-batched-window-class");
        std::fs::write(&path, mild_file(spec)).unwrap();
        let gguf = Arc::new(GgufWeights::open(&path, LIMITS, None).expect("the file opens"));
        let weights = load_device_weights(&ctx, &gguf, spec);
        let weights: &'static CudaWeights = Box::leak(Box::new(weights));
        let step = open_minicpm5_model(Rc::clone(&ctx), weights, spec, 64, false, 64)
            .expect("the step admits the member");
        let card =
            CardDevice::new_for_shape(step, &gguf, vocab, hidden, 0).expect("the card device");
        assert!(
            !card.batched(),
            "MiniCPM5 head_dim=128/GQA=16 must stay outside the batched-window class"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// Opt-in `FIFI_STEP_BATCHED_WINDOW_UNNORMED` enables batched multi-sequence decode windows on
    /// MiniCPM5 (`head_dim=128, GQA=16, has_gate=true, norms=false`). Verifies two live sessions
    /// match solo sequential decode for both F16 and Int8G32 KV caches.
    #[test]
    fn minicpm5_unnormed_batched_window_matches_solo_decode() {
        use crate::family::sampler::{Sampler, SamplingParams};
        let Some(ctx) = context() else {
            return;
        };
        let spec = device_spec();
        let (vocab, hidden) = (spec.vocab as usize, spec.hidden as usize);
        let path = temp_path("minicpm5-unnormed-window-parity");
        std::fs::write(&path, mild_file(spec)).unwrap();
        let model = open_with_spec(&path, None, spec).expect("the tiny member opens");
        let embd = model.read_f32("token_embd.weight").expect("the embedding");
        let gather = |ids: &[u32]| -> Vec<f32> {
            ids.iter()
                .flat_map(|&t| {
                    embd[t as usize * hidden..(t as usize + 1) * hidden]
                        .iter()
                        .copied()
                })
                .collect()
        };
        let argmax = |logits: &[f32]| -> u32 {
            logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                })
                .0 as u32
        };
        let file = GgufWeights::open(&path, LIMITS, None).expect("the file opens");
        let weights = load_device_weights(&ctx, &file, spec);
        let prompts: [Vec<u32>; 2] = [
            (0..5u32).map(|i| (i * 7 + 3) % (vocab as u32)).collect(),
            (0..19u32).map(|i| (i * 11 + 5) % (vocab as u32)).collect(),
        ];
        let greedy = Sampler::new(SamplingParams::greedy(), 0);
        for (q8_kv, label) in [(false, "f16"), (true, "int8-g32")] {
            let mut batched = open_minicpm5_model(Rc::clone(&ctx), &weights, spec, 64, q8_kv, 64)
                .expect("open batched step");
            batched.set_batched_window_unnormed(false);
            assert!(
                !batched.can_batch_window(),
                "kv={label}: unnormed batched window must stay disabled when off"
            );
            batched.set_batched_window_unnormed(true);
            assert!(
                batched.can_batch_window(),
                "kv={label}: opt-in unnormed flag must enable MiniCPM5 batched window"
            );
            let mut seq = open_minicpm5_model(Rc::clone(&ctx), &weights, spec, 64, q8_kv, 64)
                .expect("open solo step");
            let mut parts_b = [
                batched.new_part(64).expect("batched part 0"),
                batched.new_part(64).expect("batched part 1"),
            ];
            let mut parts_s = [
                seq.new_part(64).expect("solo part 0"),
                seq.new_part(64).expect("solo part 1"),
            ];
            for i in 0..2 {
                let emb = gather(&prompts[i]);
                batched.swap_part(&mut parts_b[i]);
                batched.prefill(&emb, 0).expect("batched prefill");
                batched.swap_part(&mut parts_b[i]);
                parts_b[i].fed = prompts[i].len();

                seq.swap_part(&mut parts_s[i]);
                seq.prefill(&emb, 0).expect("solo prefill");
                seq.swap_part(&mut parts_s[i]);
                parts_s[i].fed = prompts[i].len();
            }
            let mut cur = [17u32 % vocab as u32, 42u32 % vocab as u32];
            for step_idx in 0..6usize {
                let [p0, p1] = &mut parts_b;
                let drawn_b = batched
                    .step_parts_drawn(&mut [p0, p1], &cur, &[&greedy, &greedy], vocab, |t| {
                        Ok(gather(t))
                    })
                    .expect("unnormed batched step_parts_drawn");
                let mut drawn_s = Vec::with_capacity(2);
                for i in 0..2 {
                    let emb = gather(&[cur[i]]);
                    let pos = parts_s[i].fed;
                    seq.swap_part(&mut parts_s[i]);
                    seq.decode(&emb, pos).expect("solo decode");
                    let logits = read_logits(&seq, vocab);
                    seq.swap_part(&mut parts_s[i]);
                    parts_s[i].fed = pos + 1;
                    drawn_s.push(argmax(&logits));
                }
                assert_eq!(
                    drawn_b, drawn_s,
                    "kv={label}: unnormed batched WindowWalk diverged from solo decode at step {step_idx}"
                );
                cur = [drawn_b[0], drawn_b[1]];
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    /// Full-130,560-vocab F16 vs Int8G32 logit parity on the real `MiniCPM5-15B-A2.5B-Q4_K_M`
    /// checkpoint. The test covers both short (`512` tok) and multi-chunk (`2048` tok)
    /// prompts, plus `16` teacher-forced decode steps per span (`34` scored positions total).
    /// The test requires `MINICPM5_Q4_KM`.
    #[test]
    #[ignore = "real 9.1 GB GGUF checkpoint test; run with MINICPM5_Q4_KM set"]
    fn real_checkpoint_full_vocab_f16_vs_q8_parity() {
        use crate::family::project::Projector;
        use crate::family::project::gguf::{GgufMatrix, GgufProjector};
        use crate::family::step::recipe::{Layer, dense_tensors, gate_fuses};
        use std::sync::Arc;

        let Some(ctx) = context() else {
            return;
        };
        let path = PathBuf::from(
            std::env::var("MINICPM5_Q4_KM").expect("MINICPM5_Q4_KM must point to MiniCPM5 GGUF"),
        );
        let spec = MINICPM5_15B_A2B5;
        let gguf = Arc::new(GgufWeights::open_any_type(&path, LIMITS, None).expect("open gguf"));
        let model_layers = crate::family::minicpm::minicpm5::recipe::layers(spec);
        let mut names: Vec<String> = model_layers.iter().flat_map(Layer::tensors).collect();
        names.extend(["output_norm.weight".to_owned(), "output.weight".to_owned()]);
        let dense = dense_tensors(&model_layers, Some("output.weight"));
        let fuses = gate_fuses(&model_layers, spec.head_dim as usize);
        let (weights, _plan) = crate::family::step::expert_store::load_planned_native_dense(
            "minicpm5",
            &ctx,
            &gguf,
            &model_layers,
            &names,
            &dense,
            &fuses,
            512 << 20,
            &["FIFI_HOST_EXPERT_BYTES"],
        )
        .expect("load MiniCPM5 CUDA weights");

        let vocab = spec.vocab as usize;
        let hidden = spec.hidden as usize;
        let embd = GgufMatrix::new(gguf.header(), "token_embd.weight", vocab, hidden).unwrap();
        let mut projector = GgufProjector::new(Arc::clone(&gguf));

        let bundle = crate::tokenizer::gguf::bundle_from_gguf(&path).expect("gguf tokenizer");
        let prose = "Large language model inference systems execute multi-head grouped-query attention over persistent key-value caches stored across hierarchical GPU, host, and storage tiers. During prompt processing, tiled FlashAttention kernels accumulate unnormalized matrix products and online softmax statistics inside shared memory, whereas autoregressive decoding reads compressed eight-bit key and value planes with per-block thirty-two-element half-precision scales through non-polluting streaming loads so device memory bandwidth sustains high token throughput across long contexts. ".repeat(36);
        let full_prompt = bundle
            .tokenizer()
            .encode(&prose)
            .expect("encode coherent prompt");
        assert!(
            full_prompt.len() >= 2048,
            "expected >= 2048 prompt tokens, got {}",
            full_prompt.len()
        );

        let read_logits = |step: &crate::family::step::loop_step::step::LoopStep<'_>| -> Vec<f32> {
            let buf = step.logits_row();
            let mut bytes = vec![0u8; buf.bytes()];
            buf.read_at(step.stream(), 0, &mut bytes).unwrap();
            let logits: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            assert_eq!(logits.len(), vocab);
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "non-finite logits read back from device"
            );
            logits
        };

        let decode_steps = 16usize;
        for &prompt_len in &[512usize, 2048usize] {
            let prompt = &full_prompt[..prompt_len];
            let mut f16_steps = Vec::with_capacity(decode_steps + 1);
            let mut tf_tokens = Vec::with_capacity(decode_steps);
            {
                let mut step = open_minicpm5_model(
                    Rc::clone(&ctx),
                    &weights,
                    spec,
                    prompt.len() + decode_steps + 16,
                    false,
                    1024,
                )
                .expect("open f16 step");
                let rows = projector.rows(&embd, prompt).unwrap();
                step.prefill(&rows, 0).unwrap();
                let logits = read_logits(&step);
                let mut next_tok = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                f16_steps.push(logits);
                for i in 0..decode_steps {
                    tf_tokens.push(next_tok);
                    let row = projector.rows(&embd, &[next_tok]).unwrap();
                    step.decode(&row, prompt.len() + i).unwrap();
                    let logits = read_logits(&step);
                    next_tok = logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0 as u32;
                    f16_steps.push(logits);
                }
            }

            let mut q8_steps = Vec::with_capacity(decode_steps + 1);
            {
                let mut step = open_minicpm5_model(
                    Rc::clone(&ctx),
                    &weights,
                    spec,
                    prompt.len() + decode_steps + 16,
                    true,
                    1024,
                )
                .expect("open q8 step");
                let rows = projector.rows(&embd, prompt).unwrap();
                step.prefill(&rows, 0).unwrap();
                q8_steps.push(read_logits(&step));
                for (i, &tok) in tf_tokens.iter().enumerate() {
                    let row = projector.rows(&embd, &[tok]).unwrap();
                    step.decode(&row, prompt.len() + i).unwrap();
                    q8_steps.push(read_logits(&step));
                }
            }

            let mut worst_kld = 0.0f64;
            let mut sum_kld = 0.0f64;
            let mut min_cos = 1.0f64;
            let mut worst_max_abs = 0.0f64;
            let mut top1_matches = 0usize;
            let mut top5_overlaps = 0usize;
            for (idx, (a, b)) in f16_steps.iter().zip(q8_steps.iter()).enumerate() {
                let m = compare_vocab_logits_step(a, b)
                    .unwrap_or_else(|e| panic!("span={prompt_len} step={idx} parity failed: {e}"));
                top1_matches += usize::from(m.top1_eq);
                top5_overlaps += m.top5_hit;
                worst_kld = worst_kld.max(m.kld);
                sum_kld += m.kld;
                min_cos = min_cos.min(m.cos);
                worst_max_abs = worst_max_abs.max(m.max_abs_diff);
                eprintln!(
                    "MINICPM5_VOCAB_PARITY span={prompt_len} step={idx} top1_f16={} top1_q8={} top1_eq={} top5_overlap={}/5 kld={:.6e} cos={:.6} max_abs={:.4e}",
                    m.top1_ref, m.top1_cand, m.top1_eq, m.top5_hit, m.kld, m.cos, m.max_abs_diff
                );
            }
            let mean_kld = sum_kld / f16_steps.len() as f64;
            assert!(worst_kld.is_finite() && mean_kld.is_finite() && min_cos.is_finite());
            eprintln!(
                "MINICPM5_VOCAB_SUMMARY span={prompt_len} steps={} top1_matches={}/{} mean_kld={mean_kld:.6e} worst_kld={worst_kld:.6e} min_cos={min_cos:.6} worst_max_abs={worst_max_abs:.4e} mean_top5={:.2}/5",
                f16_steps.len(),
                top1_matches,
                f16_steps.len(),
                top5_overlaps as f64 / f16_steps.len() as f64
            );
            assert!(
                worst_kld < 5e-2,
                "span={prompt_len} worst KLD {worst_kld} too high"
            );
            assert!(
                mean_kld < 2e-2,
                "span={prompt_len} mean KLD {mean_kld} too high"
            );
            assert!(
                min_cos > 0.99,
                "span={prompt_len} min cosine {min_cos} too low"
            );
            assert!(
                top1_matches * 10 >= f16_steps.len() * 8,
                "span={prompt_len} top-1 tokens diverged too often: {top1_matches}/{}",
                f16_steps.len()
            );
        }
    }
}
