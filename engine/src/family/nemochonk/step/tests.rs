use std::{
    fs::File,
    io::{Seek, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::{
    family::{
        nemochonk::weights::{LIMITS, Weights},
        session::TokenStepper,
    },
    weights::{GgufType, GgufWeights},
};

use super::*;

const ALIGN: usize = 32;

struct Tensor {
    name: String,
    dims: Vec<u64>,
    ty: GgufType,
    data: Vec<u8>,
}

fn align(value: usize) -> usize {
    value.div_ceil(ALIGN) * ALIGN
}

fn push_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn kv_u32(metadata: &mut Vec<(String, Vec<u8>)>, key: &str, value: u32) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&value.to_le_bytes());
    metadata.push((key.into(), bytes));
}

fn kv_f32(metadata: &mut Vec<(String, Vec<u8>)>, key: &str, value: f32) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&6u32.to_le_bytes());
    bytes.extend_from_slice(&value.to_le_bytes());
    metadata.push((key.into(), bytes));
}

fn kv_bool(metadata: &mut Vec<(String, Vec<u8>)>, key: &str, value: bool) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&7u32.to_le_bytes());
    bytes.push(u8::from(value));
    metadata.push((key.into(), bytes));
}

fn kv_str(metadata: &mut Vec<(String, Vec<u8>)>, key: &str, value: &str) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_string(&mut bytes, value);
    metadata.push((key.into(), bytes));
}

fn kv_i32s(metadata: &mut Vec<(String, Vec<u8>)>, key: &str, values: &[i32]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&5u32.to_le_bytes());
    bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    metadata.push((key.into(), bytes));
}

fn values(seed: u64, len: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let raw = ((index as u64 * 37 + seed * 101 + 11) % 19) as f32;
            bias + scale * (raw - 9.0) / 9.0
        })
        .collect()
}

fn f32_tensor(name: &str, dims: &[u64], data: &[f32]) -> Tensor {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for value in data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let count: u64 = dims.iter().product();
    assert_eq!(count as usize, data.len(), "{name}");
    Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        ty: GgufType::F32,
        data: bytes,
    }
}

fn matrix(name: &str, rows: usize, cols: usize, seed: u64, scale: f32) -> Tensor {
    f32_tensor(
        name,
        &[cols as u64, rows as u64],
        &values(seed, rows * cols, scale, 0.0),
    )
}

fn vector(name: &str, len: usize, seed: u64, scale: f32, bias: f32) -> Tensor {
    f32_tensor(name, &[len as u64], &values(seed, len, scale, bias))
}

fn norm(name: &str, len: usize, seed: u64) -> Tensor {
    vector(name, len, seed, 0.1, 1.0)
}

fn connection(tensors: &mut Vec<Tensor>, prefix: &str, seed: u64) {
    tensors.push(f32_tensor(
        &format!("{prefix}.hc_attn_mix.weight"),
        &[3, 3],
        &[0.9, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0, 0.95],
    ));
    tensors.push(f32_tensor(
        &format!("{prefix}.hc_attn_read.weight"),
        &[3],
        &[0.4, 0.3, 0.3],
    ));
    tensors.push(f32_tensor(
        &format!("{prefix}.hc_attn_write.weight"),
        &[3],
        &[0.8, 1.0, 0.9],
    ));
    if seed == 0 {
        return;
    }
    tensors.push(f32_tensor(
        &format!("{prefix}.hc_ffn_mix.weight"),
        &[3, 3],
        &[0.88, 0.0, 0.0, 0.0, 0.84, 0.0, 0.0, 0.0, 0.93],
    ));
    tensors.push(f32_tensor(
        &format!("{prefix}.hc_ffn_read.weight"),
        &[3],
        &[0.35, 0.35, 0.3],
    ));
    tensors.push(f32_tensor(
        &format!("{prefix}.hc_ffn_write.weight"),
        &[3],
        &[0.9, 0.85, 1.0],
    ));
}

fn mxfp4_stack(
    name: &str,
    experts: usize,
    rows: usize,
    cols: usize,
    code: impl Fn(usize, usize, usize) -> u8,
) -> Tensor {
    assert_eq!(cols % 32, 0);
    let blocks = cols / 32;
    let mut data = Vec::new();
    for expert in 0..experts {
        for row in 0..rows {
            for block in 0..blocks {
                data.push(128u8); // E8M0 exponent giving scale 1.0
                let mut packed = [0u8; 16];
                for (j, slot) in packed.iter_mut().enumerate() {
                    let col = block * 32 + j;
                    let low = code(expert, row, col);
                    let high = code(expert, row, col + 16);
                    *slot = low | (high << 4);
                }
                data.extend_from_slice(&packed);
            }
        }
    }
    Tensor {
        name: name.into(),
        dims: vec![cols as u64, rows as u64, experts as u64],
        ty: GgufType::Mxfp4,
        data,
    }
}

fn model_metadata() -> Vec<(String, Vec<u8>)> {
    let mut metadata = Vec::new();
    kv_str(&mut metadata, "general.architecture", "nemochonk");
    kv_u32(&mut metadata, "nemochonk.block_count", 2);
    kv_u32(&mut metadata, "nemochonk.context_length", 8);
    kv_u32(&mut metadata, "nemochonk.embedding_length", 8);
    kv_u32(&mut metadata, "nemochonk.vocab_size", 8);
    kv_u32(&mut metadata, "nemochonk.attention.head_count", 2);
    kv_u32(&mut metadata, "nemochonk.attention.key_length", 4);
    kv_u32(&mut metadata, "nemochonk.attention.value_length", 4);
    kv_f32(
        &mut metadata,
        "nemochonk.attention.layer_norm_rms_epsilon",
        1e-5,
    );
    kv_f32(
        &mut metadata,
        "nemochonk.attention.layer_norm_epsilon",
        1e-6,
    );
    kv_u32(&mut metadata, "nemochonk.attention.indexer.head_count", 2);
    kv_u32(&mut metadata, "nemochonk.attention.indexer.key_length", 4);
    kv_u32(&mut metadata, "nemochonk.attention.indexer.top_k", 2);
    kv_u32(&mut metadata, "nemochonk.expert_count", 4);
    kv_u32(&mut metadata, "nemochonk.expert_used_count", 2);
    kv_u32(&mut metadata, "nemochonk.expert_shared_count", 1);
    kv_f32(&mut metadata, "nemochonk.expert_weights_scale", 2.0);
    kv_bool(&mut metadata, "nemochonk.expert_weights_norm", true);
    kv_u32(&mut metadata, "nemochonk.expert_gating_func", 2);
    kv_str(&mut metadata, "nemochonk.router_bias_space", "score");
    kv_u32(&mut metadata, "nemochonk.moe_latent_size", 32);
    kv_u32(&mut metadata, "nemochonk.ssm.group_count", 2);
    kv_u32(&mut metadata, "nemochonk.ssm.state_size", 4);
    kv_u32(&mut metadata, "nemochonk.ssm.time_step_rank", 2);
    kv_u32(&mut metadata, "nemochonk.ssm.inner_size", 4);
    kv_u32(&mut metadata, "nemochonk.ssm.conv_kernel", 4);
    kv_u32(&mut metadata, "nemochonk.hyper_connection.count", 3);
    kv_f32(&mut metadata, "nemochonk.rope.freq_base", 10_000.0);
    kv_i32s(&mut metadata, "nemochonk.feed_forward_length", &[0, 6]);
    kv_i32s(
        &mut metadata,
        "nemochonk.expert_feed_forward_length",
        &[32, 0],
    );
    kv_i32s(&mut metadata, "nemochonk.attention.head_count_kv", &[1, 0]);
    metadata
}

fn model_tensors() -> Vec<Tensor> {
    let mut tensors = vec![
        matrix("token_embd.weight", 8, 8, 1, 0.2),
        matrix("output.weight", 8, 8, 2, 0.2),
        norm("output_norm.weight", 8, 3),
        f32_tensor("hc_head_read.weight", &[3], &[0.5, 0.3, 0.2]),
    ];

    // Block 0: sparse MQA + full DSA indexer + latent MoE.
    tensors.push(norm("blk.0.attn_norm.weight", 8, 4));
    connection(&mut tensors, "blk.0", 8);
    tensors.push(matrix("blk.0.attn_q.weight", 8, 8, 5, 0.08));
    tensors.push(matrix("blk.0.attn_k.weight", 4, 8, 6, 0.08));
    tensors.push(matrix("blk.0.attn_v.weight", 4, 8, 7, 0.08));
    tensors.push(matrix("blk.0.attn_output.weight", 8, 8, 8, 0.08));
    tensors.push(matrix("blk.0.indexer.attn_k.weight", 4, 8, 9, 0.08));
    tensors.push(matrix("blk.0.indexer.attn_q_b.weight", 8, 8, 10, 0.08));
    tensors.push(matrix("blk.0.indexer.proj.weight", 2, 8, 11, 0.08));
    tensors.push(norm("blk.0.indexer.q_norm.weight", 8, 12));
    tensors.push(vector("blk.0.indexer.q_norm.bias", 8, 13, 0.02, 0.0));
    tensors.push(norm("blk.0.indexer.k_norm.weight", 4, 14));
    tensors.push(vector("blk.0.indexer.k_norm.bias", 4, 15, 0.02, 0.0));
    tensors.push(norm("blk.0.ffn_norm.weight", 8, 16));
    tensors.push(norm("blk.0.ffn_pre_exp_norm.weight", 8, 17));
    tensors.push(f32_tensor(
        "blk.0.hc_moe_read.weight",
        &[3],
        &[0.35, 0.35, 0.3],
    ));
    tensors.push(matrix("blk.0.ffn_gate_inp.weight", 4, 8, 18, 0.08));
    tensors.push(vector("blk.0.exp_probs_b.bias", 4, 19, 0.02, 0.0));
    tensors.push(matrix("blk.0.ffn_latent_down.weight", 32, 8, 20, 0.05));
    tensors.push(matrix("blk.0.ffn_latent_up.weight", 8, 32, 21, 0.05));
    tensors.push(norm("blk.0.ffn_routed_norm.weight", 32, 22));
    tensors.push(matrix("blk.0.ffn_up_shexp.weight", 32, 8, 23, 0.05));
    tensors.push(matrix("blk.0.ffn_down_shexp.weight", 8, 32, 24, 0.05));
    tensors.push(mxfp4_stack(
        "blk.0.ffn_up_exps.weight",
        4,
        32,
        32,
        |expert, _row, col| match expert {
            1 => 2,
            2 => 9,
            3 => u8::from(col % 2 == 0),
            _ => u8::from(col % 3 == 0),
        },
    ));
    tensors.push(mxfp4_stack(
        "blk.0.ffn_down_exps.weight",
        4,
        32,
        32,
        |expert, row, col| {
            if (expert + row + col) % 5 == 0 {
                2
            } else if expert == 0 && row == 0 {
                0
            } else {
                1
            }
        },
    ));

    // Block 1: GDP + dense clamped-relu2 FFN.
    tensors.push(norm("blk.1.attn_norm.weight", 8, 25));
    connection(&mut tensors, "blk.1", 8);
    tensors.push(matrix("blk.1.attn_q.weight", 8, 8, 26, 0.06));
    tensors.push(matrix("blk.1.attn_k.weight", 24, 8, 27, 0.06));
    tensors.push(matrix("blk.1.attn_v.weight", 12, 8, 28, 0.06));
    tensors.push(matrix("blk.1.attn_output.weight", 8, 4, 29, 0.06));
    tensors.push(matrix("blk.1.attn_gate.weight", 4, 8, 30, 0.06));
    tensors.push(matrix("blk.1.ssm_alpha.weight", 2, 8, 31, 0.05));
    tensors.push(matrix("blk.1.ssm_beta.weight", 6, 8, 32, 0.05));
    tensors.push(f32_tensor("blk.1.ssm_a.weight", &[2], &[-0.6, -0.8]));
    tensors.push(f32_tensor("blk.1.ssm_dt.bias", &[2], &[0.1, -0.1]));
    tensors.push(norm("blk.1.ssm_norm.weight", 4, 33));
    tensors.push(f32_tensor(
        "blk.1.ssm_conv1d.weight",
        &[4, 44],
        &values(34, 4 * 44, 0.03, 0.0),
    ));
    tensors.push(norm("blk.1.ffn_norm.weight", 8, 35));
    tensors.push(matrix("blk.1.ffn_up.weight", 6, 8, 36, 0.05));
    tensors.push(matrix("blk.1.ffn_down.weight", 8, 6, 37, 0.05));
    tensors
}

fn write_model(path: &Path, tensors: &[Tensor]) {
    write_model_with_metadata(path, &model_metadata(), tensors);
}

fn write_model_with_metadata(path: &Path, metadata: &[(String, Vec<u8>)], tensors: &[Tensor]) {
    let mut head = b"GGUF".to_vec();
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        push_string(&mut head, key);
        head.extend_from_slice(value);
    }
    let mut offset = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        push_string(&mut head, &tensor.name);
        head.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for dim in &tensor.dims {
            head.extend_from_slice(&dim.to_le_bytes());
        }
        head.extend_from_slice(&tensor.ty.id().to_le_bytes());
        head.extend_from_slice(&(offset as u64).to_le_bytes());
        offsets.push(offset);
        offset = align(offset + tensor.data.len());
    }
    let data_start = align(head.len());
    head.resize(data_start, 0);
    let mut file = File::create(path).expect("create fixture");
    file.write_all(&head).expect("write header");
    for (tensor, offset) in tensors.iter().zip(offsets) {
        file.seek(std::io::SeekFrom::Start((data_start + offset) as u64))
            .expect("seek payload");
        file.write_all(&tensor.data).expect("write payload");
    }
}

fn fixture() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tiny-nemochonk.gguf");
    write_model(&path, &model_tensors());
    (dir, path)
}

fn open_step(path: &Path) -> Step {
    let gguf = Arc::new(
        GgufWeights::open_any_type(path, LIMITS, None).expect("open strict fixture header"),
    );
    Step::open(Weights::open(gguf).expect("typed NemoChonk weights"))
}

#[test]
fn header_only_validation_matches_typed_loader_geometry() {
    let (_dir, path) = fixture();
    let gguf = GgufWeights::open_any_type(&path, LIMITS, None).unwrap();
    let validated = super::super::weights::validate_metadata(&gguf).unwrap();
    let typed = Weights::open(Arc::new(gguf)).unwrap();
    let geometry = typed.geometry();
    assert_eq!(
        (
            validated.dim,
            validated.vocab,
            validated.experts,
            validated.top_k,
            validated.blocks.len()
        ),
        (
            geometry.dim,
            geometry.vocab,
            geometry.experts,
            geometry.top_k,
            geometry.blocks.len()
        )
    );
}

#[test]
fn typed_loader_accepts_exact_inventory_and_rejects_extras() {
    let (_dir, path) = fixture();
    let gguf = Arc::new(GgufWeights::open_any_type(&path, LIMITS, None).unwrap());
    let weights = Weights::open(gguf).unwrap();
    let geometry = weights.geometry();
    assert_eq!(
        (
            geometry.dim,
            geometry.vocab,
            geometry.experts,
            geometry.top_k
        ),
        (8, 8, 4, 2)
    );
    assert_eq!(
        (geometry.hyper, geometry.qk_heads, geometry.v_heads),
        (3, 2, 2)
    );
    assert_eq!(
        (geometry.qk_head_dim, geometry.v_head_dim, geometry.inner()),
        (4, 2, 4)
    );
    assert_eq!(geometry.kv_heads, 1);
    assert_eq!(geometry.dsa_topk, 2);
    assert_eq!(geometry.blocks.len(), 2);
    assert_eq!(
        geometry.blocks[0].mixer,
        crate::family::nemochonk::MixerKind::SparseAttention
    );
    assert_eq!(
        geometry.blocks[0].ffn,
        crate::family::nemochonk::FfnKind::Moe
    );
    assert_eq!(
        geometry.blocks[1].mixer,
        crate::family::nemochonk::MixerKind::Gdp
    );
    assert_eq!(
        geometry.blocks[1].ffn,
        crate::family::nemochonk::FfnKind::Dense
    );
    assert_eq!(weights.moe_blocks(), &[0]);

    let mut tensors = model_tensors();
    tensors.push(vector("blk.0.unexpected.weight", 4, 99, 0.1, 0.0));
    let dir = tempfile::tempdir().unwrap();
    let extra = dir.path().join("extra.gguf");
    write_model(&extra, &tensors);
    let gguf = Arc::new(GgufWeights::open_any_type(&extra, LIMITS, None).unwrap());
    let error = Weights::open(gguf)
        .err()
        .expect("extra tensor must be refused");
    assert!(
        error.describe().contains("not in the NemoChonk inventory"),
        "{error:?}"
    );
}

#[test]
fn prefill_decode_and_snapshot_restore_are_exact() {
    let (_dir, path) = fixture();
    let mut step = open_step(&path);
    let a = step.logits(1).unwrap();
    assert_eq!(a.len(), 8);
    assert!(a.iter().all(|value| value.is_finite()));
    let b = step.logits(2).unwrap();
    assert_eq!(step.fed(), 2);
    let kept = step.keep().unwrap();
    assert_eq!(kept.rows, 2);
    assert_eq!(kept.parts.len(), 1);
    assert!(step.kept_bytes().unwrap() > 0);

    let c = step.logits(3).unwrap();
    step.put_back(&kept).unwrap();
    assert_eq!(step.fed(), 2);
    assert_eq!(step.logits(3).unwrap(), c);

    let generation = step.kept_generation();
    step.reset().unwrap();
    assert_eq!(step.fed(), 0);
    assert_eq!(step.kept_generation(), generation);
    assert_eq!(step.logits(1).unwrap(), a);
    assert_eq!(step.logits(2).unwrap(), b);
}

#[test]
fn serial_decode_prefill_save_and_restore_keep_step_state() {
    use crate::family::{
        executor::{ExecutorOps, SerialDecode},
        session::{DecodeSession, SaveKind},
    };

    let (_dir, path) = fixture();
    let prompt = [1u32, 0, 1, 2, 3, 4];
    let mut expected = open_step(&path);
    for &token in &prompt[..3] {
        expected.feed(token).unwrap();
    }
    let next = expected.logits(prompt[3]).unwrap();

    let mut exec =
        SerialDecode::new(open_step(&path), vec![2], 8, 8).with_reuse(2, None, |_| Ok(()));
    let mut session = DecodeSession::default();
    exec.reset(&mut session).unwrap();
    exec.prefill(&mut session, &prompt[..4]).unwrap();
    assert_eq!(exec.step().fed(), 3);
    assert!(
        exec.save_prefix(&session, &prompt[..4], SaveKind::Tip)
            .unwrap()
    );

    exec.reset(&mut session).unwrap();
    assert_eq!(
        exec.restore_prefix_under(&mut session, &prompt, prompt.len())
            .unwrap(),
        4
    );
    assert_eq!(exec.step().fed(), 3);
    assert_eq!(exec.step_mut().logits(prompt[3]).unwrap(), next);
}

#[test]
fn feed_evolves_the_same_state_as_logits() {
    let (_dir, path) = fixture();
    let mut logged = open_step(&path);
    logged.logits(1).unwrap();
    logged.logits(2).unwrap();
    let direct = logged.logits(3).unwrap();

    let mut fed = open_step(&path);
    fed.feed(1).unwrap();
    fed.feed(2).unwrap();
    assert_eq!(fed.fed(), 2);
    assert_eq!(fed.logits(3).unwrap(), direct);
}

#[test]
fn feed_rows_matches_serial_feed_and_final_logits() {
    let (_dir, path) = fixture();
    let prompt = [1u32, 0, 2, 1, 3];

    let mut serial = open_step(&path);
    for &token in &prompt {
        serial.feed(token).unwrap();
    }
    let expected_kept = serial.keep().unwrap();
    let expected_logits = serial.logits(4).unwrap();

    let mut batched = open_step(&path);
    batched.feed_rows(&prompt).unwrap();
    assert_eq!(batched.fed(), prompt.len());
    assert_eq!(batched.keep().unwrap().parts, expected_kept.parts);
    assert_eq!(batched.logits(4).unwrap(), expected_logits);
}

#[test]
fn sparse_and_recurrent_state_advance_and_snapshot_complete() {
    let (_dir, path) = fixture();
    let mut step = open_step(&path);
    for token in 0..4u32 {
        step.feed(token).unwrap();
    }
    assert_eq!(step.fed(), 4);
    match &step.state.blocks[0] {
        BlockState::Sparse(state) => {
            assert_eq!(state.keys.len(), 4 * 4);
            assert_eq!(state.values.len(), 4 * 4);
            assert_eq!(state.indexer_keys.len(), 4 * 4);
        }
        other => panic!("expected sparse state, got {other:?}"),
    }
    match &step.state.blocks[1] {
        BlockState::Gdp(state) => {
            assert_eq!(state.conv.len(), 44 * 3);
            assert_eq!(state.recurrent.len(), 4 * 4);
            assert!(state.recurrent.iter().any(|value| *value != 0.0));
        }
        other => panic!("expected GDP state, got {other:?}"),
    }
    let kept = step.keep().unwrap();
    let expected = step.logits(5).unwrap();
    step.put_back(&kept).unwrap();
    assert_eq!(step.logits(5).unwrap(), expected);
}

#[test]
fn state_bytes_charge_fixed_recurrent_and_per_position_sparse_state() {
    let (_dir, path) = fixture();
    let mut step = open_step(&path);
    let geometry = step.weights.geometry();
    // Fixture: block 0 sparse (kv_heads 1, head_dim 4, dsa_head_dim 4), block 1 GDP.
    let fixed = ((44 * 3) + (4 * 4)) as u64 * 4;
    let sparse_row = (2 * 4 + 4) as u64 * 4;
    assert_eq!(super::state_bytes_at(geometry, 0), fixed);
    assert_eq!(super::state_bytes_at(geometry, 3), fixed + 3 * sparse_row);
    assert_eq!(
        super::state_bytes_at(geometry, geometry.context),
        fixed + geometry.context as u64 * sparse_row
    );
    assert_eq!(step.state_bytes(), fixed);
    step.feed(1).unwrap();
    assert_eq!(step.state_bytes(), fixed + sparse_row);
    assert_eq!(step.kept_bytes().unwrap(), fixed + sparse_row);
}

#[test]
fn out_of_vocabulary_token_is_refused_without_advancing() {
    let (_dir, path) = fixture();
    let mut step = open_step(&path);
    let error = step.logits(8).unwrap_err();
    assert!(
        error.describe().contains("outside the vocabulary"),
        "{error:?}"
    );
    assert_eq!(step.fed(), 0);
}

#[test]
fn clamped_relu2_propagates_nan_and_clamps_positive_values() {
    let mut values = [f32::NAN, -1.0, 0.0, 1.0];
    clamped_relu2(&mut values);
    assert!(values[0].is_nan());
    assert_eq!(values[1], 0.0);
    assert_eq!(values[2], 0.0);
    let clamped = ACTIVATION_CLAMP * (1.0f32 / ACTIVATION_CLAMP).tanh();
    assert_eq!(values[3], clamped * clamped);
}

#[test]
fn expert_routing_follows_bias_space_nan_and_tie_order() {
    let logits = [0.0f32; 4];
    let bias = [0.0, 0.1, 0.2, 0.3];
    let selected = select_experts(&logits, &bias, 2, 2.0, false);
    assert_eq!(
        selected.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
        vec![3, 2]
    );
    assert!(
        selected
            .iter()
            .all(|&(_, weight)| (weight - 1.0).abs() < 1e-6)
    );

    let selected = select_experts(&logits, &[0.0, 1.0, 0.0, 2.0], 2, 2.0, true);
    assert_eq!(
        selected.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
        vec![3, 1]
    );
    assert!(
        selected
            .iter()
            .all(|&(_, weight)| (weight - 1.0).abs() < 1e-6)
    );

    // A NaN logit makes a NaN key, which the reference raises to +inf so it
    // wins selection; the raw sigmoid score then stays NaN and poisons the
    // plain normalization sum.
    let logits = [f32::from_bits(0xffc0_0000), 1.0, 0.0, 0.0];
    let selected = select_experts(&logits, &[0.0; 4], 1, 3.16, false);
    assert_eq!(selected[0].0, 0);
    assert!(selected[0].1.is_nan());

    // A NaN bias raises the key to +inf too, but the weight comes from the
    // finite raw logit and normalizes to routed_scale.
    let logits = [1.0, 0.0, 0.0, 0.0];
    let bias = [0.0, f32::NAN, 0.0, 0.0];
    let selected = select_experts(&logits, &bias, 1, 3.16, false);
    assert_eq!(selected[0].0, 1);
    assert!((selected[0].1 - 3.16).abs() < 1e-5);

    let logits = [0.0, 0.0, 0.0];
    let selected = select_experts(&logits, &[0.0; 3], 3, 1.0, false);
    assert_eq!(
        selected.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    // The radix key orders +0 above -0, while equal keys tie to lower ids.
    let logits = [-0.0f32, -0.0];
    let selected = select_experts(&logits, &[-0.0, 0.0], 1, 1.0, true);
    assert_eq!(selected[0].0, 1);

    // Plain normalization has no zero-sum guard: an underflowed zero sum
    // propagates NaN, as in the reference.
    let logits = [f32::NEG_INFINITY; 3];
    let selected = select_experts(&logits, &[0.0, 1.0, 2.0], 2, 1.0, false);
    assert_eq!(
        selected.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
        vec![2, 1]
    );
    assert!(selected.iter().all(|&(_, weight)| weight.is_nan()));

    // Both bias spaces normalize tiny sigmoid scores by their plain sum (no
    // +1e-20 epsilon).
    let logits = [-46.0f32; 2];
    for bias_on_logits in [false, true] {
        let selected = select_experts(&logits, &[0.0; 2], 2, 1.0, bias_on_logits);
        assert!(
            selected
                .iter()
                .all(|&(_, weight)| (weight - 0.5).abs() < 1e-4),
            "{bias_on_logits}: {selected:?}"
        );
    }
}

#[test]
fn snapshot_shape_matches_state_bytes_and_multipart_put_back_preserves_logits() {
    use crate::family::step::snapshot::StateSnapshot;

    let (_dir, path) = fixture();
    let mut step = open_step(&path);
    let geometry = step.weights.geometry().clone();
    let shape = super::snapshot_shape(&geometry).expect("snapshot_shape");
    assert_eq!(
        shape.recurrent_kind,
        Some(crate::family::step::layout::RecurrentKind::DeltaProduct)
    );
    for pos in [0, 1, 5, geometry.context] {
        assert_eq!(
            shape.bytes(pos).expect("shape bytes") as u64,
            super::state_bytes_at(&geometry, pos),
            "pos={pos}"
        );
    }

    for token in [1, 2, 3, 4] {
        step.feed(token).unwrap();
    }
    let kept = step.keep().unwrap();
    let expected = step.logits(5).unwrap();
    let snapshot = StateSnapshot::from_kept(shape.clone(), &kept).expect("from_kept");
    let mut multipart = snapshot
        .into_kept_with_lengths(&[])
        .expect("into_kept_with_lengths");
    assert!(multipart.parts.len() > 1, "canonical split yields >1 part");
    step.put_back(&multipart).unwrap();
    assert_eq!(step.logits(5).unwrap(), expected);

    // A mid-f32 split with an empty part must decode identically to the contiguous fast path.
    let flat = kept.parts[0].clone();
    let split = crate::family::session::Kept {
        rows: kept.rows,
        parts: vec![
            flat[..3].to_vec(),
            Vec::new(),
            flat[3..19].to_vec(),
            flat[19..].to_vec(),
        ],
    };
    step.put_back(&split).unwrap();
    assert_eq!(step.logits(5).unwrap(), expected);

    // A truncated buffer must fail cleanly without mutating step state.
    let fed_before = step.fed();
    multipart.parts.last_mut().unwrap().pop();
    assert!(step.put_back(&multipart).is_err());
    assert_eq!(step.fed(), fed_before);
}

#[test]
fn nemochonk_serial_disk_tier_restarts_with_parity_and_isolates_tenants() {
    use crate::family::{
        executor::{ExecutorOps, SerialDecode},
        kv_disk::{KvCacheSettings, MIN_POSITIONS},
        session::{DecodeSession, POOLED_PREFIX_LIMITS, SaveKind},
        step::{layout::PositionEncoding, state_disk::open_serial_disk_tier},
    };
    use crate::sched::job::PrefixSource;
    use crate::tokenizer::TokenizerIdentity;

    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("nemochonk-long.gguf");
    let mut metadata = model_metadata();
    for (key, value) in &mut metadata {
        if key == "nemochonk.context_length" {
            value.clear();
            value.extend_from_slice(&4u32.to_le_bytes());
            value.extend_from_slice(&((MIN_POSITIONS + 4) as u32).to_le_bytes());
        }
    }
    write_model_with_metadata(&model, &metadata, &model_tensors());

    let kv_dir = dir.path().join("kv");
    let kv_cfg = KvCacheSettings {
        enabled: Some(true),
        dir: Some(kv_dir.clone()),
        quota_bytes: Some(64 << 20),
    };
    let text_id = TokenizerIdentity {
        tokenizer_json: [1u8; 32],
        tokenizer_config_json: [2u8; 32],
        chat_template_jinja: [3u8; 32],
        generation_config_json: [4u8; 32],
    };
    let key: Vec<u32> = (0..=MIN_POSITIONS)
        .map(|i| ((i * 3 + 1) % 8) as u32)
        .collect();
    let next_tok = key[MIN_POSITIONS];

    let make_exec = || {
        let step = open_step(&model);
        let shape = super::snapshot_shape(step.weights.geometry()).expect("shape");
        let tier = open_serial_disk_tier(
            "nemochonk test",
            super::super::FAMILY,
            "nemochonk.cpu",
            "cpu.host",
            Some(&kv_cfg),
            true,
            "0".repeat(64),
            &text_id,
            &shape,
            MIN_POSITIONS + 4,
            &PositionEncoding::None,
            1,
            "nemochonk-cpu-f32-state-v1".to_owned(),
            false,
        )
        .expect("open_serial_disk_tier")
        .expect("disk tier armed");
        SerialDecode::new(step, Vec::new(), 8, MIN_POSITIONS + 4)
            .with_reuse_limits(1, None, |_| Ok(()), POOLED_PREFIX_LIMITS)
            .with_disk_tier(tier)
    };

    let mut exec = make_exec();
    exec.set_tenant_scope(Some("tenant-a"));
    let mut sess = DecodeSession::default();
    exec.prefill(&mut sess, &key).unwrap();
    assert!(exec.save_prefix(&sess, &key, SaveKind::Tip).unwrap());
    let expected = exec.step_mut().logits(next_tok).unwrap();
    exec.disk_tier_mut().unwrap().drain_pending();
    drop(exec);
    assert!(kv_dir.exists());

    let mut longer = key.clone();
    longer.push(next_tok);

    let mut reopened = make_exec();
    reopened.set_tenant_scope(Some("tenant-b"));
    let mut sess_b = DecodeSession::default();
    assert_eq!(reopened.restore_prefix(&mut sess_b, &longer).unwrap(), 0);

    reopened.set_tenant_scope(Some("tenant-a"));
    let mut sess_a = DecodeSession::default();
    let restored = reopened.restore_prefix(&mut sess_a, &longer).unwrap();
    assert_eq!(restored, key.len());
    assert_eq!(
        reopened.prefix_report().unwrap().tier.source,
        PrefixSource::Disk
    );
    assert_eq!(reopened.step_mut().logits(next_tok).unwrap(), expected);
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod cuda_compact_decode_tests {
    use std::{
        rc::Rc,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use super::{
        Tensor, connection, f32_tensor, kv_bool, kv_f32, kv_i32s, kv_str, kv_u32, matrix,
        mxfp4_stack, norm, values, vector, write_model_with_metadata,
    };
    use crate::family::{
        nemochonk::{
            step::ServeStep,
            weights::{LIMITS, Weights},
        },
        sampler::{Sampler, SamplingParams},
        scoring::{assert_token_scores_close, score_row},
        session::{TokenStepper, sample_logits},
    };
    use crate::tokenizer::lazy_grammar::{
        ConstraintError, ConstraintMatcher, LazyGrammarConfig, LazyGrammarController, LogitBitmask,
    };
    use crate::weights::{GgufType, GgufWeights, encode_q8_0};

    fn q8_matrix(name: &str, rows: usize, cols: usize, seed: u64, scale: f32) -> Tensor {
        assert_eq!(cols % 32, 0, "{name}");
        let data = encode_q8_0(&values(seed, rows * cols, scale, 0.0)).expect("encode_q8_0");
        Tensor {
            name: name.into(),
            dims: vec![cols as u64, rows as u64],
            ty: GgufType::Q80,
            data,
        }
    }

    fn cuda_metadata() -> Vec<(String, Vec<u8>)> {
        let mut metadata = Vec::new();
        kv_str(&mut metadata, "general.architecture", "nemochonk");
        kv_u32(&mut metadata, "nemochonk.block_count", 2);
        kv_u32(&mut metadata, "nemochonk.context_length", 8);
        kv_u32(&mut metadata, "nemochonk.embedding_length", 64);
        kv_u32(&mut metadata, "nemochonk.vocab_size", 32);
        kv_u32(&mut metadata, "nemochonk.attention.head_count", 4);
        kv_u32(&mut metadata, "nemochonk.attention.key_length", 16);
        kv_u32(&mut metadata, "nemochonk.attention.value_length", 16);
        kv_f32(
            &mut metadata,
            "nemochonk.attention.layer_norm_rms_epsilon",
            1e-5,
        );
        kv_f32(
            &mut metadata,
            "nemochonk.attention.layer_norm_epsilon",
            1e-6,
        );
        kv_u32(&mut metadata, "nemochonk.attention.indexer.head_count", 2);
        kv_u32(&mut metadata, "nemochonk.attention.indexer.key_length", 8);
        kv_u32(&mut metadata, "nemochonk.attention.indexer.top_k", 2);
        kv_u32(&mut metadata, "nemochonk.expert_count", 4);
        kv_u32(&mut metadata, "nemochonk.expert_used_count", 2);
        kv_u32(&mut metadata, "nemochonk.expert_shared_count", 1);
        kv_f32(&mut metadata, "nemochonk.expert_weights_scale", 2.0);
        kv_bool(&mut metadata, "nemochonk.expert_weights_norm", true);
        kv_u32(&mut metadata, "nemochonk.expert_gating_func", 2);
        kv_str(&mut metadata, "nemochonk.router_bias_space", "score");
        kv_u32(&mut metadata, "nemochonk.moe_latent_size", 64);
        kv_u32(&mut metadata, "nemochonk.ssm.group_count", 2);
        kv_u32(&mut metadata, "nemochonk.ssm.state_size", 32);
        kv_u32(&mut metadata, "nemochonk.ssm.time_step_rank", 2);
        kv_u32(&mut metadata, "nemochonk.ssm.inner_size", 64);
        kv_u32(&mut metadata, "nemochonk.ssm.conv_kernel", 4);
        kv_u32(&mut metadata, "nemochonk.hyper_connection.count", 3);
        kv_f32(&mut metadata, "nemochonk.rope.freq_base", 10_000.0);
        kv_i32s(&mut metadata, "nemochonk.feed_forward_length", &[0, 64]);
        kv_i32s(
            &mut metadata,
            "nemochonk.expert_feed_forward_length",
            &[64, 0],
        );
        kv_i32s(&mut metadata, "nemochonk.attention.head_count_kv", &[1, 0]);
        metadata
    }

    fn cuda_tensors() -> Vec<Tensor> {
        let mut tensors = vec![
            q8_matrix("token_embd.weight", 32, 64, 1, 0.2),
            q8_matrix("output.weight", 32, 64, 2, 0.2),
            norm("output_norm.weight", 64, 3),
            f32_tensor("hc_head_read.weight", &[3], &[0.5, 0.3, 0.2]),
        ];
        // Block 0: sparse MQA + DSA indexer + latent MoE.
        tensors.push(norm("blk.0.attn_norm.weight", 64, 4));
        connection(&mut tensors, "blk.0", 8);
        tensors.push(q8_matrix("blk.0.attn_q.weight", 64, 64, 5, 0.08));
        tensors.push(q8_matrix("blk.0.attn_k.weight", 16, 64, 6, 0.08));
        tensors.push(q8_matrix("blk.0.attn_v.weight", 16, 64, 7, 0.08));
        tensors.push(q8_matrix("blk.0.attn_output.weight", 64, 64, 8, 0.08));
        tensors.push(q8_matrix("blk.0.indexer.attn_k.weight", 8, 64, 9, 0.08));
        tensors.push(q8_matrix("blk.0.indexer.attn_q_b.weight", 16, 64, 10, 0.08));
        tensors.push(q8_matrix("blk.0.indexer.proj.weight", 2, 64, 11, 0.08));
        tensors.push(norm("blk.0.indexer.q_norm.weight", 64, 12));
        tensors.push(vector("blk.0.indexer.q_norm.bias", 64, 13, 0.02, 0.0));
        tensors.push(norm("blk.0.indexer.k_norm.weight", 8, 14));
        tensors.push(vector("blk.0.indexer.k_norm.bias", 8, 15, 0.02, 0.0));
        tensors.push(norm("blk.0.ffn_norm.weight", 64, 16));
        tensors.push(norm("blk.0.ffn_pre_exp_norm.weight", 64, 17));
        tensors.push(f32_tensor(
            "blk.0.hc_moe_read.weight",
            &[3],
            &[0.35, 0.35, 0.3],
        ));
        tensors.push(matrix("blk.0.ffn_gate_inp.weight", 4, 64, 18, 0.08));
        tensors.push(vector("blk.0.exp_probs_b.bias", 4, 19, 0.02, 0.0));
        tensors.push(q8_matrix("blk.0.ffn_latent_down.weight", 64, 64, 20, 0.05));
        tensors.push(q8_matrix("blk.0.ffn_latent_up.weight", 64, 64, 21, 0.05));
        tensors.push(norm("blk.0.ffn_routed_norm.weight", 64, 22));
        tensors.push(q8_matrix("blk.0.ffn_up_shexp.weight", 64, 64, 23, 0.05));
        tensors.push(q8_matrix("blk.0.ffn_down_shexp.weight", 64, 64, 24, 0.05));
        tensors.push(mxfp4_stack(
            "blk.0.ffn_up_exps.weight",
            4,
            64,
            64,
            |expert, _row, col| match expert {
                1 => 2,
                2 => 9,
                3 => u8::from(col % 2 == 0),
                _ => u8::from(col % 3 == 0),
            },
        ));
        tensors.push(mxfp4_stack(
            "blk.0.ffn_down_exps.weight",
            4,
            64,
            64,
            |expert, row, col| {
                if (expert + row + col) % 5 == 0 {
                    2
                } else if expert == 0 && row == 0 {
                    0
                } else {
                    1
                }
            },
        ));
        // Block 1: GDP + dense clamped-relu2 FFN.
        tensors.push(norm("blk.1.attn_norm.weight", 64, 25));
        connection(&mut tensors, "blk.1", 8);
        tensors.push(q8_matrix("blk.1.attn_q.weight", 64, 64, 26, 0.06));
        tensors.push(q8_matrix("blk.1.attn_k.weight", 192, 64, 27, 0.06));
        tensors.push(q8_matrix("blk.1.attn_v.weight", 192, 64, 28, 0.06));
        tensors.push(q8_matrix("blk.1.attn_output.weight", 64, 64, 29, 0.06));
        tensors.push(q8_matrix("blk.1.attn_gate.weight", 64, 64, 30, 0.06));
        tensors.push(q8_matrix("blk.1.ssm_alpha.weight", 2, 64, 31, 0.05));
        tensors.push(q8_matrix("blk.1.ssm_beta.weight", 6, 64, 32, 0.05));
        tensors.push(f32_tensor("blk.1.ssm_a.weight", &[2], &[-0.6, -0.8]));
        tensors.push(f32_tensor("blk.1.ssm_dt.bias", &[2], &[0.1, -0.1]));
        tensors.push(norm("blk.1.ssm_norm.weight", 64, 33));
        tensors.push(f32_tensor(
            "blk.1.ssm_conv1d.weight",
            &[4, 448],
            &values(34, 4 * 448, 0.03, 0.0),
        ));
        tensors.push(norm("blk.1.ffn_norm.weight", 64, 35));
        tensors.push(q8_matrix("blk.1.ffn_up.weight", 64, 64, 36, 0.05));
        tensors.push(q8_matrix("blk.1.ffn_down.weight", 64, 64, 37, 0.05));
        tensors
    }

    struct SingleTokenMatcher {
        allowed: u32,
        accepted: Arc<AtomicUsize>,
    }

    impl ConstraintMatcher for SingleTokenMatcher {
        fn fill_bitmask(&mut self, mask: &mut LogitBitmask) -> Result<(), ConstraintError> {
            mask.set(self.allowed, true);
            Ok(())
        }
        fn accept_token(&mut self, id: u32) -> Result<bool, ConstraintError> {
            assert_eq!(id, self.allowed);
            self.accepted.fetch_add(1, Ordering::SeqCst);
            Ok(false)
        }
        fn checkpoint(&mut self) -> Result<(), ConstraintError> {
            Ok(())
        }
        fn rollback(&mut self, _: usize) -> Result<(), ConstraintError> {
            Ok(())
        }
        fn reset(&mut self) {}
    }

    #[test]
    #[ignore = "requires a CUDA device; run with --ignored --test-threads=1"]
    fn nemochonk_cuda_compact_row_and_next_token_parity() {
        if !crate::kernels::cuda::device_present("nemochonk_cuda_compact_row_and_next_token_parity")
        {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-nemochonk-cuda.gguf");
        write_model_with_metadata(&path, &cuda_metadata(), &cuda_tensors());
        let gguf = Arc::new(GgufWeights::open_any_type(&path, LIMITS, None).expect("open gguf"));
        let weights = Weights::open(gguf).expect("weights");
        let mut step = ServeStep::open(weights, true, false, 8).expect("open ServeStep::Cuda");
        assert!(step.supports_compact_scoring());

        // Reference full logits row after one prefix token.
        step.reset().unwrap();
        step.feed(1).unwrap();
        let ref_logits = step.logits(3).unwrap();

        // Full-vocab and narrowed compact_row parity.
        for (sv, selected) in [(32usize, 5u32), (16usize, 3u32)] {
            step.reset().unwrap();
            step.feed(1).unwrap();
            let row = step
                .compact_row(3, selected, sv)
                .unwrap()
                .expect("compact row");
            let got = row.into_token_score(0, selected, 5).unwrap();
            let want = score_row(0, &ref_logits, sv, selected, 5).unwrap();
            assert_token_scores_close(&[got], &[want]);
        }

        // Out-of-range input token fails before advancing cursor.
        step.reset().unwrap();
        step.feed(1).unwrap();
        assert!(step.compact_row(32, 0, 32).is_err());
        assert_eq!(step.fed(), 1);

        // Device greedy matches host sample_logits for full and narrowed sampler_vocab.
        let mut full_greedy = 0u32;
        for sv in [32usize, 16usize] {
            step.reset().unwrap();
            step.feed(1).unwrap();
            let mut s_dev = Sampler::greedy();
            s_dev.sample(&ref_logits[..sv]).unwrap();
            assert!(s_dev.first_top2_margin().is_some());
            assert!(s_dev.can_take_device_greedy_vocab(sv, 32));
            let got = step.next_token(3, &mut s_dev, sv).unwrap();
            let mut s_ref = Sampler::greedy();
            let want = sample_logits("nemochonk_ref", &ref_logits, &mut s_ref, sv).unwrap();
            assert_eq!(got, want, "greedy sv={sv}");
            if sv == 32 {
                full_greedy = got;
            }
        }

        // Unmasked shortlist draw returns an in-range token and advances cursor.
        step.reset().unwrap();
        step.feed(1).unwrap();
        let params = SamplingParams::new(0.8, 0.9, 8).unwrap();
        let mut s_short = Sampler::new(params, 42);
        assert!(s_short.can_take_device_shortlist(8));
        let picked = step.next_token(3, &mut s_short, 32).unwrap();
        assert!(picked < 32);
        assert_eq!(step.fed(), 2);

        // Grammar-masked draw forces a non-argmax token and observes acceptance exactly once.
        let allowed = (full_greedy + 1) % 31;
        let accepted = Arc::new(AtomicUsize::new(0));
        let mut s_masked = Sampler::greedy().with_lazy_grammar(LazyGrammarController::new(
            LazyGrammarConfig::new(32, 31, vec![]),
            Box::new(SingleTokenMatcher {
                allowed,
                accepted: accepted.clone(),
            }) as Box<dyn ConstraintMatcher>,
        ));
        let mut warm = [0.0_f32; 32];
        warm[allowed as usize] = 10.0;
        s_masked.sample(&warm).expect("latch grammar margin");
        let before = accepted.load(Ordering::SeqCst);
        step.reset().unwrap();
        step.feed(1).unwrap();
        let masked_pick = step.next_token(3, &mut s_masked, 32).unwrap();
        assert_eq!(masked_pick, allowed);
        assert_eq!(accepted.load(Ordering::SeqCst), before + 1);

        // Host fallback paths (sampler_vocab == 0 rejects empty logits; wants_logprobs stays host).
        step.reset().unwrap();
        step.feed(1).unwrap();
        let mut s_fb = Sampler::greedy();
        assert!(step.next_token(3, &mut s_fb, 0).is_err());
        let mut s_ref = Sampler::greedy();
        assert!(sample_logits("nemochonk_ref", &ref_logits, &mut s_ref, 0).is_err());
        step.reset().unwrap();
        step.feed(1).unwrap();
        let mut s_lp = Sampler::greedy().with_logprobs(Some(3)).unwrap();
        let lp = step.next_token(3, &mut s_lp, 32).unwrap();
        assert_eq!(lp, full_greedy);
    }

    #[test]
    #[ignore = "requires a CUDA device; run with --ignored --test-threads=1"]
    fn nemochonk_loop_step_matches_cuda_step_parity() {
        if !crate::kernels::cuda::device_present("nemochonk_loop_step_matches_cuda_step_parity") {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-nemochonk-loop-step.gguf");
        write_model_with_metadata(&path, &cuda_metadata(), &cuda_tensors());
        let gguf_cuda =
            Arc::new(GgufWeights::open_any_type(&path, LIMITS, None).expect("open gguf cuda"));
        let gguf_loop =
            Arc::new(GgufWeights::open_any_type(&path, LIMITS, None).expect("open gguf loop"));
        let mut cuda_step =
            ServeStep::open(Weights::open(gguf_cuda).expect("weights"), true, false, 8)
                .expect("open CudaStep");
        let mut loop_step =
            ServeStep::open(Weights::open(gguf_loop).expect("weights"), true, true, 8)
                .expect("open LoopServeStep");

        cuda_step.feed_rows(&[1, 2, 3]).expect("cuda feed_rows");
        loop_step.feed_rows(&[1, 2, 3]).expect("loop feed_rows");
        let kept_cuda = cuda_step.keep().expect("cuda keep");
        let kept_loop = loop_step.keep().expect("loop keep");
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(i, _)| i)
                .unwrap()
        };
        for tok in [4u32, 5u32] {
            let want = cuda_step.logits(tok).expect("cuda logits");
            let got = loop_step.logits(tok).expect("loop logits");
            assert_eq!(want.len(), got.len());
            let max_diff = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "tok={tok} max_diff={max_diff}");
            assert_eq!(argmax(&want), argmax(&got), "tok={tok} argmax");
        }
        cuda_step.put_back(&kept_cuda).expect("cuda put_back");
        loop_step.put_back(&kept_loop).expect("loop put_back");
        let want_restored = cuda_step.logits(6).expect("cuda restored logits");
        let got_restored = loop_step.logits(6).expect("loop restored logits");
        assert_eq!(want_restored.len(), got_restored.len());
        let restored_diff = want_restored
            .iter()
            .zip(&got_restored)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(restored_diff < 1e-4, "restored max_diff={restored_diff}");
        assert_eq!(
            argmax(&want_restored),
            argmax(&got_restored),
            "restored argmax"
        );
        cuda_step.reset().expect("cuda reset");
        loop_step.reset().expect("loop reset");
        cuda_step.feed(1).expect("cuda feed");
        loop_step.feed(1).expect("loop feed");
        let ref_logits = cuda_step.logits(3).expect("cuda ref");
        let got_row = loop_step
            .compact_row(3, 5, 32)
            .expect("loop compact_row")
            .expect("present");
        let got_score = got_row.into_token_score(0, 5, 5).expect("score");
        let want_score = score_row(0, &ref_logits, 32, 5, 5).expect("want score");
        assert_token_scores_close(&[got_score], &[want_score]);
    }

    /// The fixture's GDP block alone on a plain site, verify graphs ready. The production recipe
    /// sets DSA, static-hyper and the ungated store. `enable_verify_spec` refuses all three
    /// (#751). The block keeps the recipe's `RuleNames::Householder` tensors, its FFN and the
    /// `DeltaProduct` kind. It drops the rest. `limit` is the rows the step takes.
    fn open_householder_step(
        ctx: &Rc<CudaContext>,
        gguf: &Arc<GgufWeights>,
        g: &Geometry,
        limit: usize,
        drafts: usize,
    ) -> LoopStep<'static> {
        use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
        use crate::family::nemochonk::{
            FAMILY,
            recipe::{MAX_PIECE, build_layers_and_names},
            weights::{CONV_KERNEL, Geometry},
        };
        use crate::family::project::cuda::BorrowedLoader;
        use crate::family::step::{
            attend, delta,
            dormant_exec::StepPlanSpec,
            layout::RecurrentKind,
            loop_shape::LoopShape,
            loop_step::step::{LoopStep, Routing, StepExtensions, StepSpec},
            recipe::{Layer, Mixer, Site},
        };
        use crate::kernels::cuda::CudaContext;

        let mut layers: Vec<Layer> = build_layers_and_names(g)
            .layers
            .into_iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Delta { .. }))
            .collect();
        let [layer] = layers.as_mut_slice() else {
            panic!("the fixture has one GDP block")
        };
        let Mixer::Delta { names: rule, .. } = &layer.mixer else {
            unreachable!("filtered to Delta")
        };
        let stem = rule.out.trim_end_matches(".attn_output.weight");
        let norms = [
            Some(format!("{stem}.attn_norm.weight")),
            Some(format!("{stem}.ffn_norm.weight")),
        ];
        layer.site = Site::Plain;
        layer.norms = norms;
        let mut names = vec!["output_norm.weight".to_owned()];
        names.extend(layers.iter().flat_map(Layer::tensors));
        let mut dense = vec!["output.weight".to_owned()];
        dense.extend(layers.iter().flat_map(Layer::dense_tensors));
        let (ring, record) = (g.conv_dim() * (CONV_KERNEL - 1), g.inner() * g.qk_head_dim);
        let plan_spec = StepPlanSpec::from_parts(
            FAMILY,
            [1, ring, record, 0],
            [g.heads, g.kv_heads, g.head_dim],
            false,
            (0, [0; 4], 10_000.0, 1.0, g.context),
        )
        .with_kv_pair(KvPlanePair::uniform(KvFormat::F32, KvTransformMeta::NONE))
        .with_recurrent_kind(RecurrentKind::DeltaProduct)
        .with_layers_of(&layers)
        .expect("layers plan");
        #[rustfmt::skip]
        let spec = StepSpec {
            family: FAMILY, routing: Routing::PLAIN, layers, experts: None, gated_shared: false,
            dense_ff: g.dense_ff, shared_ff: g.expert_ff, has_gate: false, inv_freq: vec![1.0],
            softcap: None, embed_norm_eps: None, mamba_dims: None, ungated_moe_rule: None,
            shape: LoopShape {
                hidden: g.dim, feed_forward: g.expert_ff, heads_q: g.heads, heads_kv: g.kv_heads,
                head_dim: g.head_dim, delta_key_heads: g.qk_heads, delta_key_dim: g.qk_head_dim,
                delta_value_heads: g.v_heads, delta_value_dim: g.v_head_dim,
                conv_kernel: CONV_KERNEL, vocab: g.vocab, context: g.context, eps: g.eps,
            },
            delta_dims: delta::Dims {
                key_heads: g.qk_heads, key_dim: g.qk_head_dim, value_heads: g.v_heads,
                value_dim: g.v_head_dim, conv_kernel: CONV_KERNEL, conv_dim: g.conv_dim(),
            },
            attn_dims: attend::Dims {
                heads: g.heads, kv_heads: g.kv_heads, head_dim: g.head_dim,
                scale: 1.0 / (g.head_dim as f32).sqrt(), eps: g.eps, rot_dims: 0,
                freq_base: 10_000.0, row_splits: 1,
            },
            attn_slot_dims: Vec::new(), attn_slot_window: Vec::new(),
            extensions: StepExtensions::default(), plan_spec,
        };
        let loaded = BorrowedLoader::load_native_dense(ctx, gguf, &names, &dense, &[])
            .expect("load the block");
        let mut none_store = None;
        #[rustfmt::skip]
        let mut step = LoopStep::open_spec_with(
            ctx.clone(), Rc::new(loaded), spec, limit, false, None, &mut none_store, false,
            g.context, MAX_PIECE, None, (0, 0),
        )
        .expect("open the Householder LoopStep");
        step.enable_verify_spec(drafts).expect("verify spec");
        step
    }

    /// The subject is a verify window that drops its last row on the Householder (GDP) step
    /// (#751). It must leave the step where sequential one-row decodes of the accepted rows leave
    /// it. Three windows chain as a speculative session runs them. The first and the last drop a
    /// row. A later window replays the graph an earlier one captured, so the rollback also runs
    /// through the graph path. The test compares every row bit for bit with the steps' row.
    #[test]
    #[ignore = "requires a CUDA device; run with --ignored --test-threads=1"]
    fn nemochonk_householder_partial_verify_rollback_matches_sequential_decodes() {
        use crate::family::speculate::driver::WindowModel;
        use crate::family::speculate::taps::{
            FINAL_NORM_TAP_SENTINEL, FeatureTapBuffer, GgufEmbedding, TargetTapSpec,
        };
        use crate::family::speculate::window::Commit;
        use crate::family::step::loop_step::step::LoopStep;
        use crate::family::step::spec_host::{StepModelHost, take_verify_graph_counts};
        use crate::family::step::tapped_spec::TappedSpecBackend;
        use crate::family::step::verify::{StepVerifyBackend, StepWindowModel};
        use crate::family::step::window_parity;
        use crate::kernels::cuda::CudaContext;

        if !crate::kernels::cuda::device_present(
            "nemochonk_householder_partial_verify_rollback_matches_sequential_decodes",
        ) {
            return;
        }
        // The fixture's context: three windows of three rows, then the row after the last rollback.
        const LIMIT: usize = 8;
        const DRAFTS: usize = 2;
        const IDS: [u32; 8] = [1, 2, 3, 5, 7, 11, 13, 17];
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("tiny-nemochonk-householder-window.gguf");
        write_model_with_metadata(&path, &cuda_metadata(), &cuda_tensors());
        let gguf = Arc::new(GgufWeights::open_any_type(&path, LIMITS, None).expect("open gguf"));
        let g = Weights::open(Arc::clone(&gguf))
            .expect("weights")
            .geometry()
            .clone();
        let ctx = Rc::new(CudaContext::new().expect("cuda ctx"));
        let model = |step: LoopStep<'static>| {
            let taps = FeatureTapBuffer::new(
                TargetTapSpec::new(vec![FINAL_NORM_TAP_SENTINEL], g.dim, step.visit_count())
                    .expect("tap spec"),
            );
            StepWindowModel::over(TappedSpecBackend::over(
                step,
                taps,
                GgufEmbedding::new(&gguf, g.vocab, g.dim).expect("token_embd"),
            ))
        };
        let steps = {
            let mut step = open_householder_step(&ctx, &gguf, &g, LIMIT, DRAFTS);
            step.host_set_verify_graphs_enabled(false);
            let mut steps = model(step);
            IDS.iter()
                .map(|&token| steps.logits(token).expect("one-row step"))
                .collect::<Vec<_>>()
        };
        for graphs in [false, true] {
            let mut step = open_householder_step(&ctx, &gguf, &g, LIMIT, DRAFTS);
            step.host_set_verify_graphs_enabled(graphs);
            let mut windows = model(step);
            assert!(
                windows.backend().handles_window_rollback(),
                "the Householder step keeps no per-row checkpoints"
            );
            let _ = take_verify_graph_counts();
            let mut rows = Vec::with_capacity(IDS.len());
            let (mut committed, mut turn) = (0, 0);
            while committed + 1 < IDS.len() {
                let tokens = &IDS[committed..(committed + DRAFTS + 1).min(IDS.len())];
                windows.run_window(tokens).expect("the window");
                turn += 1;
                // Every other window drops its last row, as a rejected draft does.
                let dropped = usize::from(turn % 2 == 1 && tokens.len() > 1);
                let kept = tokens.len() - dropped;
                for row in 0..kept {
                    let logits = WindowModel::row_logits(&mut windows, row, g.vocab)
                        .expect("window row")
                        .expect("a logits row");
                    rows.push(logits);
                }
                windows
                    .commit_window(&Commit {
                        committed_rows: committed + kept,
                        kept_rows: kept,
                        discarded_rows: dropped,
                        state_slot: kept - 1,
                    })
                    .expect("the commit");
                committed += kept;
            }
            let (captures, replays) = take_verify_graph_counts();
            let last = IDS[IDS.len() - 1];
            let after = windows.logits(last).expect("the row after the rollback");
            rows.push(after);
            assert_eq!(rows.len(), steps.len(), "a window lost a row");
            let difference = window_parity::differing(&rows, &steps);
            eprintln!(
                "nemochonk householder windows (graphs {graphs}): captures={captures} replays={replays} {difference:?}"
            );
            assert!(
                rows.iter().flatten().all(|v| v.is_finite()),
                "a logit is not finite"
            );
            assert!(
                difference.is_none(),
                "a partial window left the step elsewhere (graphs {graphs}): {difference:?}"
            );
            let counted = if graphs {
                captures >= 1 && replays >= 1
            } else {
                captures == 0 && replays == 0
            };
            assert!(
                counted,
                "graphs {graphs}: captures={captures} replays={replays} do not match the arm"
            );
        }
    }
}
