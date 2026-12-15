//! First-position development probe for bias-free, pre-RMS, GQA/SwiGLU checkpoints.
//! Only the BF16-source branch feeds the next projection. No candidate steers its own inputs.
use crate::{
    eval::metrics::projection::{activation_grid, error},
    family::math::{dot64, rms_plain, silu},
    kernels::{
        expert_cpu::Q4K_BLOCK_VALUES,
        expert_cpu_q8g::{Q8QuantPolicy, Q8gRow, quantize_q8g_with_policy},
    },
    storage_guard::require_local,
    tensor::{Dtype, Tensor},
    tokenizer::Tokenizer,
    weights::{
        AcquireRequest, CancelHandle, Completion, GgufType, Priority, Selection, StreamedWeights,
        dequantize, dot_q8_0, encode_q8_0,
    },
};
use half::{bf16, f16};
use serde_json::json;
use std::fs::{self, File};

fn read(store: &StreamedWeights, name: &str, selection: Selection, shape: &[u32]) -> Tensor {
    let request = AcquireRequest::new(
        name.into(),
        selection,
        Priority::Demand,
        CancelHandle::new(),
    );
    let ticket = store.acquire(request).unwrap();
    let Completion::Ready(tensor) = store.wait(ticket).unwrap() else {
        panic!("missing {name}")
    };
    assert_eq!(tensor.dtype(), Dtype::Bf16, "{name}");
    assert_eq!(tensor.shape(), shape, "{name}");
    tensor
}

fn activation(x: &[f32]) -> Q8gRow {
    // Q8G requires whole Q4_K blocks; zero extension cannot change a complete 32-value group.
    let mut padded = x.to_vec();
    padded.resize(x.len().next_multiple_of(Q4K_BLOCK_VALUES), 0.0);
    let mut q = Q8gRow::zeros(padded.len()).unwrap();
    quantize_q8g_with_policy(&padded, &mut q, Q8QuantPolicy::RoundedFp16Scale).unwrap();
    q
}

#[test]
fn padding_preserves_the_last_real_activation_group() {
    let mut x = vec![0.0; 576];
    x[575] = -127.0;
    let (grid, stored, metrics) = activation_grid(&x, &activation(&x));
    assert_eq!(grid.len(), x.len());
    assert_eq!(stored, grid);
    assert_eq!(stored[575], -127.0);
    assert_eq!(metrics["endpoint_codes"], 1);
    assert_eq!(metrics["residual_sse"], 0.0);
    assert_eq!(metrics["rms"], 127.0 / 24.0);
}

fn project(store: &StreamedWeights, token: u32, role: &str, n: u32, x: &[f32]) -> Vec<f32> {
    let name = format!("model.layers.0.{role}_proj.weight");
    let k = x.len();
    let matrix = read(store, &name, Selection::Whole, &[n, k as u32]);
    let (grid, stored, telemetry) = activation_grid(x, &activation(x));
    let half: Vec<_> = x.iter().map(|&v| f16::from_f32(v).to_f64()).collect();
    let bf16_input: Vec<_> = x.iter().map(|&v| bf16::from_f32(v).to_f64()).collect();
    let mut original = Vec::new();
    let mut reference = Vec::new();
    let mut fp16 = Vec::new();
    let mut bfloat = Vec::new();
    let mut codes = Vec::new();
    let mut rounded = Vec::new();
    let mut float = Vec::new();
    for row in matrix.host_bytes().unwrap().chunks_exact(2 * k) {
        let w = dequantize(GgufType::Bf16, row).unwrap();
        original.push(dot64(&w, x));
        let packed = encode_q8_0(&w).unwrap();
        let decoded = dequantize(GgufType::Q80, &packed).unwrap();
        let dot = |a: &[f64]| {
            decoded
                .iter()
                .zip(a)
                .map(|(&v, &b)| f64::from(v) * b)
                .sum::<f64>()
        };
        reference.push(dot64(&decoded, x));
        fp16.push(dot(&half));
        bfloat.push(dot(&bf16_input));
        codes.push(dot(&grid));
        rounded.push(dot(&stored));
        float.push(f64::from(dot_q8_0(&packed, x)));
    }
    let cast: Vec<_> = reference.iter().map(|&v| f64::from(v as f32)).collect();
    let norm = reference.iter().map(|v| v * v).sum::<f64>();
    assert!(norm.is_finite() && norm > 0.0);
    let mut report = json!({
        "token":token, "role":role, "layer":0, "position":0, "k":k, "n":n,
        "weight":"Q8_0", "source_weight":"BF16", "policy":"RoundedFp16Scale",
        "reference_energy":norm, "weight_sse":error(&original,&reference),
        "codes_sse":error(&reference,&codes), "scale_sse":error(&codes,&rounded),
        "q8_input_sse":error(&reference,&rounded), "fp16_input_sse":error(&reference,&fp16),
        "bf16_input_sse":error(&reference,&bfloat),
        "f32_math_sse":error(&reference,&float), "f32_cast_only_sse":error(&reference,&cast),
    });
    report.as_object_mut().unwrap().extend(telemetry);
    println!("{report}");
    original.into_iter().map(|v| v as f32).collect()
}

#[derive(serde::Deserialize)]
struct Config {
    hidden_size: u32,
    intermediate_size: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: Option<u32>,
    rms_norm_eps: f32,
    hidden_act: String,
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
}

#[test]
#[ignore = "development only: set FIFI_PROJECTION_MODEL_DIR to a pinned local BF16 fixture"]
fn first_position_projections_against_fp64() {
    let dir = crate::test_paths::required("FIFI_PROJECTION_MODEL_DIR");
    let local = |name: &str| {
        let path = dir.join(name);
        require_local(&path, "projection fixture").unwrap();
        path
    };
    let cfg: Config = serde_json::from_slice(&fs::read(local("config.json")).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_bytes(&fs::read(local("tokenizer.json")).unwrap()).unwrap();
    let file = File::open(local("model.safetensors")).unwrap();
    let len = file.metadata().unwrap().len();
    let store = StreamedWeights::open(Box::new(file), len, 16 << 20).unwrap();
    let h = cfg.hidden_size;
    let heads = cfg.num_attention_heads;
    let kv = cfg.num_key_value_heads;
    assert!(kv > 0 && heads >= kv && heads.is_multiple_of(kv));
    let dim = cfg.head_dim.unwrap_or_else(|| {
        assert!(h.is_multiple_of(heads));
        h / heads
    });
    assert_eq!(cfg.hidden_act, "silu");
    assert!(!cfg.attention_bias && !cfg.mlp_bias);
    let norm = |name| {
        let tensor = read(&store, name, Selection::Whole, &[h]);
        dequantize(GgufType::Bf16, tensor.host_bytes().unwrap()).unwrap()
    };
    let input = norm("model.layers.0.input_layernorm.weight");
    let post = norm("model.layers.0.post_attention_layernorm.weight");
    for prefix in ["The", "def", "42", "東京"] {
        let token = tokenizer.encode_ordinary(prefix).unwrap()[0];
        let row = read(
            &store,
            "model.embed_tokens.weight",
            Selection::LeadingSlice { index: token },
            &[h],
        );
        let embedding = dequantize(GgufType::Bf16, row.host_bytes().unwrap()).unwrap();
        let x = rms_plain(&embedding, &input, cfg.rms_norm_eps).unwrap();
        let probe = |role, n, x: &[f32]| project(&store, token, role, n, x);
        probe("self_attn.q", heads * dim, &x);
        probe("self_attn.k", kv * dim, &x);
        let v = probe("self_attn.v", kv * dim, &x);
        // One visible key has unit probability regardless of Q/K normalization or RoPE.
        let attended: Vec<_> = v
            .chunks_exact(dim as usize)
            .flat_map(|head| head.repeat((heads / kv) as usize))
            .collect();
        let out = probe("self_attn.o", h, &attended);
        let residual: Vec<_> = embedding.iter().zip(out).map(|(a, b)| a + b).collect();
        let x = rms_plain(&residual, &post, cfg.rms_norm_eps).unwrap();
        let gate = probe("mlp.gate", cfg.intermediate_size, &x);
        let up = probe("mlp.up", cfg.intermediate_size, &x);
        let joined: Vec<_> = gate.into_iter().zip(up).map(|(a, b)| silu(a) * b).collect();
        probe("mlp.down", h, &joined);
    }
}
