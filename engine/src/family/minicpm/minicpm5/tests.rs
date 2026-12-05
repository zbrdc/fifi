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

/// The reference's incremental decode reproduces its full forward bit for bit on
/// every stage, it emits the modeling code's stage order with finite values of the
/// pinned widths, and the router keeps its invariants. The tiny member carries
/// dequantizable junk, so this pins structure and self-consistency; the
/// numerical oracle is the Hugging Face test below.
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

/// Writes one layer's (or, for `global`, every non-layer, for `all`, every)
/// tensors dequantized to `<MINICPM5_ORACLE_DUMP>/<name>.f32`: little-endian F32
/// in GGUF order, the exact numbers the reference reads, so the Hugging Face
/// oracle can run on them. `MINICPM5_ORACLE_ROLE` narrows this to `exps` (the
/// routed experts, about 2 GB per layer) or `dense` (everything else), so the
/// oracle can stream one layer's experts at a time. Skipped unless
/// `MINICPM5_Q4_KM`, `MINICPM5_ORACLE_DUMP` and `MINICPM5_ORACLE_LAYER`
/// (`<layer>`, `global` or `all`) are set.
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

/// The arms a dump set can hold: `dequant` runs Hugging Face on the tensors the
/// reference reads (the deltas are execution arithmetic alone); `bf16` runs it on
/// the checkpoint's own bf16 weights (the deltas add the weight conversion).
fn hf_arm(root: &std::path::Path) -> String {
    std::fs::read_to_string(root.join("arm.txt"))
        .unwrap_or_else(|e| panic!("read {}/arm.txt: {e}", root.display()))
        .trim()
        .to_owned()
}

/// Prints the worst difference as a fraction of the dump's range, and asserts
/// on an arm that asserts values unless `MINICPM5_MEASURE` is set. Returns the
/// fraction.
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

/// Fraction of positions where the two rows agree on the argmax, and the
/// positions where they do not.
/// The diagnostic arm's floor on the top-token agreement: the conversion's
/// own disagreements between the two Hugging Face runs (`MINICPM5_HF_OTHER`
/// names the other arm's root), plus one position. Without it, 0.90.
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
/// Stage A runs the whole graph unforced: every recorded stage at a loose
/// fraction of its range, the router's kept sets, and the top token at every
/// position. Stage B teacher-forces every layer from the dump's own input rows
/// at a tight fraction, so one layer's arithmetic is measured alone. Then the
/// incremental decoder is compared with the dump's logits at every position of
/// the first sequence. The `dequant` arm asserts; the `bf16` arm measures and
/// asserts only the top-token agreement, because it also carries the weight
/// conversion. Skipped unless `MINICPM5_Q4_KM` and `MINICPM5_HF_DUMPS` are set.
/// Every stage prints its measurement; `MINICPM5_MEASURE` drops the assertions.
/// `MINICPM5_JOURNAL` names a directory: after a sequence's stages, the full
/// forward's logits and the stage lines are written under `<arm>-<sequence>/`,
/// and a rerun that finds them skips both stage passes and decodes against the
/// file. The decode prints one line per position, so a runner cap leaves the
/// positions verified so far in the log.
/// The dump's kept set is adopted only when the differing experts tie exactly
/// in f32; every other difference stands. The fixture is the published layer 8
/// at chat row 24: biases 264.593933 and 264.526459 with sigmoids 0.145598 and
/// 0.213062 differ by 1e-5 exactly and round to one f32 score, 264.739532.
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

/// The step on a CUDA device. Each test skips when no device is visible.
#[cfg(feature = "native-cuda")]
mod device {
    use std::path::Path;
    use std::rc::Rc;
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::family::executor::GenerationState;
    use crate::family::minicpm::minicpm5::step::{self, CHUNK, MiniCPM5Step};
    use crate::family::session::{DecodeSession, Limits, TokenStepper};
    use crate::family::step::device_step::{Embedding, FileEmbedding, RowsDeviceStep};
    use crate::family::step::moe::scratch_word_error;
    use crate::family::step::stepper::DeviceStepper;
    use crate::kernels::cuda::resident::step_params::StepStatus;
    use crate::kernels::cuda::{CudaContext, device_present};
    use crate::tokenizer::{DecodeBatch, DecodeFinish, IncrementalDecoder, Tokenizer};
    use crate::weights::GgufWeights;

    /// A stage of the f32 routes may differ from the reference by this fraction of its range.
    const EXACT_TOL: f32 = 1e-2;
    /// The same for the quantized routes, on the chunk of one row: a quantized row errs by a
    /// few percent of its own scale, and a norm or an expert amplifies that on the rows of a
    /// multi-row chunk that are smaller than the chunk's largest, where the bound is the
    /// chunk's range. Measured on the RTX 3090: that chunk's worst stage is at 1.5e-2.
    const QUANTIZED_TOL: f32 = 5e-2;

    /// The tiny member on a device: head size 128 with 16 query heads over one key head, the
    /// geometry the row attention admits. The rest is [`tiny_spec`].
    fn device_spec() -> MiniCPM5Spec {
        MiniCPM5Spec {
            head_dim: 128,
            heads: 16,
            kv_heads: 1,
            ..tiny_spec()
        }
    }

    /// The tiny member with mild weights: every quant block's scale is 1/8192 (a Q4_K block's
    /// minimum is zero) and every plain float lies in -2..2, so no stage leaves f16 range.
    /// The scale keeps the attention scores of order one, as a trained model's are. At 1/256
    /// the query and key rows reach 100 and the scores thousands: the softmax is then a near
    /// argmax, and a near tie turns the binary16 rounding of a key row into another winning
    /// key, which no f32 reference can reproduce.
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
            // Q4_K: `d` then `dmin` lead a 144-byte block. Q6_K: `d` ends a 210-byte block.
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

    /// The step's trace of `tokens`, chunk by chunk: full chunks, a short chunk, then the last
    /// token alone, so the one-row route runs too. Each chunk holds its stages in the walk's
    /// order; a layer stage holds that chunk's rows, the head's two stages the last row.
    fn device_chunks(
        ctx: &Rc<CudaContext>,
        path: &Path,
        spec: MiniCPM5Spec,
        tokens: &[u32],
        embd: &[f32],
        exact: bool,
    ) -> Vec<(usize, step::Trace)> {
        let file = GgufWeights::open(path, LIMITS, None).expect("the file opens");
        let weights = step::load(ctx, &file, spec).expect("the device load");
        let mut step = MiniCPM5Step::new(Rc::clone(ctx), weights, spec, tokens.len())
            .expect("the step admits the member");
        step.set_exact(exact);
        let h = spec.hidden as usize;
        let last = tokens.len() - 1;
        let mut counts: Vec<usize> = vec![CHUNK; last / CHUNK];
        if !last.is_multiple_of(CHUNK) {
            counts.push(last % CHUNK);
        }
        counts.push(1);
        let mut chunks = Vec::new();
        let mut pos0 = 0;
        for n in counts {
            let rows: Vec<f32> = tokens[pos0..pos0 + n]
                .iter()
                .flat_map(|&t| embd[t as usize * h..(t as usize + 1) * h].iter().copied())
                .collect();
            step.trace_next();
            step.run(&rows, pos0).expect("the chunk runs");
            if pos0 + n == tokens.len() {
                step.logits_row(n - 1).expect("the logits row");
            }
            chunks.push((pos0, step.take_trace().expect("the trace")));
            pos0 += n;
        }
        chunks
    }

    /// The worst difference between two equal-length stages over the reference's range, and
    /// where it is.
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
        let assert_values = std::env::var("MINICPM5_MEASURE").is_err();
        let last = tokens.len() - 1;

        for (exact, tol) in [(true, EXACT_TOL), (false, QUANTIZED_TOL)] {
            let chunks = device_chunks(&ctx, &path, spec, &tokens, &embd, exact);
            // The walk leaves no row for the stages inside its kernels.
            const INSIDE: [&str; 5] = [
                "router_logits",
                "topk_ids",
                "topk_weights",
                "experts_out",
                "shexp_out",
            ];
            // The head's two stages close the last chunk, the chunk of one row.
            const HEAD: [&str; 2] = ["final_norm", "logits"];
            let expected: Vec<String> = reference_stage_names(&spec)
                .into_iter()
                .filter(|name| {
                    !HEAD.contains(&name.as_str())
                        && !name
                            .rsplit_once('.')
                            .is_some_and(|(_, stage)| INSIDE.contains(&stage))
                })
                .collect();
            let expected_last: Vec<String> = expected
                .iter()
                .cloned()
                .chain(HEAD.iter().map(|stage| stage.to_string()))
                .collect();
            let mut worst = (0f32, "", 0usize);
            for (ci, (pos0, stages)) in chunks.iter().enumerate() {
                let names: Vec<String> = stages.iter().map(|(name, _)| name.clone()).collect();
                let want = if ci + 1 == chunks.len() {
                    &expected_last
                } else {
                    &expected
                };
                assert_eq!(
                    &names, want,
                    "exact = {exact}: chunk {ci} records the reference's stages"
                );
                for (name, mine) in stages {
                    let width = reference_stage_width(name, &spec);
                    assert_eq!(
                        mine.len() % width,
                        0,
                        "exact = {exact}: {name} holds whole rows"
                    );
                    let rows = mine.len() / width;
                    let base = if HEAD.contains(&name.as_str()) {
                        last
                    } else {
                        *pos0
                    };
                    let theirs =
                        &reference_stage(&reference, name)[base * width..(base + rows) * width];
                    let (fraction, _) = gap(mine, theirs);
                    if (exact || rows == 1) && fraction > worst.0 {
                        worst = (fraction, name, ci);
                    }
                }
            }
            if assert_values {
                assert!(
                    worst.0 <= tol,
                    "exact = {exact}: chunk {} stage {} differs by {:.3e} of its range",
                    worst.2,
                    worst.1,
                    worst.0
                );
            } else {
                eprintln!(
                    "measure exact={exact}: worst/range {:.3e} at chunk {} stage {}",
                    worst.0, worst.2, worst.1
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

    /// The production path: the loader opens the step in the shared stepper, the walk cuts a
    /// prompt of 150 rows into chunks of 16, nine full and one of six, and reads every chunk's
    /// status word (the walk's own test pins the read; the router-fault test pins one on a device),
    /// and a row decoded alone over that chunked prefix lands on the reference's logits, within the
    /// one-row bound. The exit leaks no stream, event, pinned buffer or graph to the context, and
    /// the reset brings the step back to its pre-step counts.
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
        let before = stepper.device().counts();
        stepper.feed_rows(&tokens).expect("the prompt");
        assert_eq!(stepper.fed(), 150, "ten chunks fed the whole prompt");
        assert_eq!(ctx.live_owners(), owners, "after the success");
        for p in [CHUNK - 1, CHUNK, 2 * CHUNK - 1, 2 * CHUNK, 149] {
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
        assert_eq!(stepper.device().counts(), before, "after the reset");
        let _ = std::fs::remove_file(&path);
    }

    /// An embedding whose row of one token is not finite.
    struct NotFiniteRow<E>(E, usize, u32);

    impl<E: Embedding> Embedding for NotFiniteRow<E> {
        fn vocab(&self) -> usize {
            self.0.vocab()
        }

        fn extend_rows(&self, tokens: &[u32], rows: &mut Vec<f32>) -> Result<(), EngError> {
            self.0.extend_rows(tokens, rows)?;
            for (i, &token) in tokens.iter().enumerate() {
                if token == self.2 {
                    rows[i * self.1..(i + 1) * self.1].fill(f32::NAN);
                }
            }
            Ok(())
        }
    }

    /// A chunk whose router sees a non-finite row ends the feed: the routed block's kernels OR
    /// the router fault into their own status word, the step's parameter block stays clean, the
    /// walk reads the words after the chunk and the feed returns the mapped error. A clean chunk
    /// records no fault; the exit leaks no stream, event, pinned
    /// buffer or graph to the context, and the reset after the fault brings the step back to its
    /// pre-step counts.
    #[test]
    fn a_non_finite_row_ends_the_feed_with_the_router_fault() {
        let Some(ctx) = context() else {
            return;
        };
        let spec = device_spec();
        let path = temp_path("step-fault");
        std::fs::write(&path, mild_file(spec)).unwrap();
        let file = GgufWeights::open(&path, LIMITS, None).expect("the file opens");
        let weights = step::load(&ctx, &file, spec).expect("the device load");
        let step = MiniCPM5Step::new(Rc::clone(&ctx), weights, spec, 8)
            .expect("the step admits the member");
        // The f32 routes: the quantized route turns a NaN row into zeros before the router.
        step.set_exact(true);
        let (h, v) = (spec.hidden as usize, spec.vocab as usize);
        let table = FileEmbedding::load(&file, "token_embd.weight", v, h).expect("the embedding");
        let bad = 5;
        let step = RowsDeviceStep::new(step, NotFiniteRow(table, h, bad)).expect("the rows step");
        let mut stepper = DeviceStepper::over(step);
        let owners = ctx.live_owners();
        let before = stepper.device().counts();
        stepper
            .feed_rows(&[1, 2, 3])
            .expect("a clean chunk records no fault");
        let error = stepper
            .feed_rows(&[4, bad])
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
        stepper.reset().expect("the reset after the fault");
        assert_eq!(stepper.device().counts(), before, "after the reset");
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

    /// By construction, with no device needed, `StepStatus::error` maps each recorded mask to its
    /// error. On a device this step samples from its logits row and runs no `argmax`, so a chunk
    /// whose logits are not finite is refused by the shared sampler with the error the second mask
    /// maps to. Only `argmax` would OR that mask into the parameter block, so on this path the
    /// block's word carries the invalid step state alone. That third mask has no source in this
    /// family's chunk: `step_begin` records it only after a refused advance, and the token-id
    /// `embed` is not in the path. A bit no mask names in the routed block's word is refused too,
    /// by construction. The exit leaks no stream, event, pinned buffer or graph to the
    /// context, and the reset after the refusal brings the step back to its pre-step counts.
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
        // The routed block's own word: a mapped fault first, a bit no mask names refused as well
        // since every read of that word clears it, and a clean word read clean.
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
        let file = GgufWeights::open(&path, LIMITS, None).expect("the file opens");
        let weights = step::load(&ctx, &file, spec).expect("the device load");
        let step = MiniCPM5Step::new(Rc::clone(&ctx), weights, spec, 16)
            .expect("the step admits the member");
        // The f32 route: the quantized route turns a NaN activation into zeros.
        step.set_exact(true);
        let (h, v) = (spec.hidden as usize, spec.vocab as usize);
        let table = FileEmbedding::load(&file, "token_embd.weight", v, h).expect("the embedding");
        let step = RowsDeviceStep::new(step, table).expect("the rows step");
        let mut stepper = DeviceStepper::over(step);
        let owners = ctx.live_owners();
        let before = stepper.device().counts();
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
        assert_eq!(stepper.device().counts(), before, "after the reset");
        let _ = std::fs::remove_file(&path);
    }

    /// An embedding that counts the chunks it gave rows for.
    struct CountingRows<E>(E, Rc<std::cell::Cell<usize>>);

    impl<E: Embedding> Embedding for CountingRows<E> {
        fn vocab(&self) -> usize {
            self.0.vocab()
        }

        fn extend_rows(&self, tokens: &[u32], rows: &mut Vec<f32>) -> Result<(), EngError> {
            self.1.set(self.1.get() + 1);
            self.0.extend_rows(tokens, rows)
        }
    }

    /// A generation cancelled after one decoded chunk stops before the next: `decode` returns the
    /// shared cancelled outcome and runs no chunk, its reset brings the step back to its pre-step
    /// counts, and the exit leaks no stream, event, pinned buffer or graph to the context.
    #[test]
    fn a_cancelled_generation_stops_before_the_next_chunk() {
        let Some(ctx) = context() else {
            return;
        };
        let spec = device_spec();
        let path = temp_path("step-cancel");
        std::fs::write(&path, mild_file(spec)).unwrap();
        let file = GgufWeights::open(&path, LIMITS, None).expect("the file opens");
        let weights = step::load(&ctx, &file, spec).expect("the device load");
        let step = MiniCPM5Step::new(Rc::clone(&ctx), weights, spec, 16)
            .expect("the step admits the member");
        let (h, v) = (spec.hidden as usize, spec.vocab as usize);
        let table = FileEmbedding::load(&file, "token_embd.weight", v, h).expect("the embedding");
        let chunks = Rc::new(std::cell::Cell::new(0));
        let step = RowsDeviceStep::new(step, CountingRows(table, Rc::clone(&chunks)))
            .expect("the rows step");
        let mut stepper = DeviceStepper::over(step);
        let before = stepper.device().counts();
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
        let ran = chunks.get();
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
        assert_eq!(chunks.get(), ran, "no chunk ran after the cancel");
        assert_eq!(stepper.fed(), 0, "the cancelled job reset the step");
        assert_eq!(ctx.live_owners(), owners, "after the cancellation");
        assert_eq!(stepper.device().counts(), before, "after the cancellation");
        let _ = std::fs::remove_file(&path);
    }
}
