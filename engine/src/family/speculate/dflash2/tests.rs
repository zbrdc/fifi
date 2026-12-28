//! Unit tests for the shared DFlash2 drafter (offline synthetic GGUF + optional oracle).

use std::path::Path;
use std::sync::Arc;

use super::{
    Dflash2Drafter,
    block::{Block, Rows, dot},
};
use crate::{
    EngError,
    family::speculate::driver::{DraftOutput, Drafter, TargetConditioning, TopKRow},
};

struct GgufBuilder {
    kv: Vec<(String, Vec<u8>)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn kv_str(&mut self, key: &str, val: &str) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val.as_bytes());
        self.kv.push((key.to_string(), buf));
    }

    fn kv_u32(&mut self, key: &str, val: u32) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
        buf.extend_from_slice(&val.to_le_bytes());
        self.kv.push((key.to_string(), buf));
    }

    fn kv_f32(&mut self, key: &str, val: f32) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
        buf.extend_from_slice(&val.to_le_bytes());
        self.kv.push((key.to_string(), buf));
    }

    fn kv_bool(&mut self, key: &str, val: bool) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&7u32.to_le_bytes()); // GGUF_TYPE_BOOL
        buf.push(u8::from(val));
        self.kv.push((key.to_string(), buf));
    }

    fn kv_bool_array(&mut self, key: &str, vals: &[bool]) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
        buf.extend_from_slice(&7u32.to_le_bytes()); // elem=BOOL
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.push(u8::from(v));
        }
        self.kv.push((key.to_string(), buf));
    }

    fn kv_i32_array(&mut self, key: &str, vals: &[i32]) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&9u32.to_le_bytes()); // GGUF_TYPE_ARRAY
        buf.extend_from_slice(&5u32.to_le_bytes()); // elem=INT32
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.kv.push((key.to_string(), buf));
    }

    fn tensor_f32(&mut self, name: &str, dims: &[u64], values: &[f32]) {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name.to_string(), dims.to_vec(), 0, raw)); // GGML_TYPE_F32 = 0
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(v);
        }
        let mut offset = 0u64;
        let mut aligned_payloads = Vec::new();
        for (name, dims, ty, data) in &self.tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            let padded = data.len().div_ceil(32) * 32;
            aligned_payloads.push((data.as_slice(), padded));
            offset += padded as u64;
        }
        let header_pad = out.len().div_ceil(32) * 32;
        out.resize(header_pad, 0);
        for (data, padded) in aligned_payloads {
            out.extend_from_slice(data);
            out.resize(out.len() + (padded - data.len()), 0);
        }
        out
    }
}

pub(in crate::family::speculate) fn synthetic_dflash2_gguf(target_key: &str) -> Vec<u8> {
    synthetic_dflash2_gguf_with(target_key, Some(30.0), None)
}

pub(crate) fn synthetic_dflash2_gguf_for(
    target_key: &str,
    target_visits: &[i32],
    draft_hidden: usize,
    target_hidden: usize,
    vocab: usize,
    softcap: Option<f32>,
) -> Vec<u8> {
    assert!(
        draft_hidden >= 8 && draft_hidden.is_multiple_of(8),
        "draft_hidden ({draft_hidden}) must be a positive multiple of 8"
    );
    let mut b = GgufBuilder::new();
    let (hid, ffn, hq, hkv, hd, rank, ck, cg) = (
        draft_hidden,
        draft_hidden * 2,
        4usize,
        2,
        draft_hidden / 4,
        8,
        2,
        4,
    );
    let target_hid = target_hidden;
    let q = hq * hd;
    let kv = hkv * hd;
    let cp = 2 * ck * (hid / cg);
    let tap = target_visits.len() * target_hid;

    b.kv_str("general.architecture", "dflash");
    if softcap.is_some() {
        b.kv_bool("dflash.selector_softcap_after_correction", true);
    }
    b.kv_u32("dflash.block_count", 1);
    b.kv_u32("dflash.embedding_length", hid as u32);
    if target_hidden != hid {
        b.kv_u32("dflash.target_hidden_size", target_hidden as u32);
    }
    b.kv_u32("dflash.feed_forward_length", ffn as u32);
    b.kv_u32("dflash.attention.head_count", hq as u32);
    b.kv_u32("dflash.attention.head_count_kv", hkv as u32);
    b.kv_u32("dflash.attention.key_length", hd as u32);
    b.kv_u32("dflash.attention.value_length", hd as u32);
    b.kv_u32("dflash.attention.sliding_window", 16);
    b.kv_u32("tokenizer.ggml.mask_token_id", (vocab - 2) as u32);
    b.kv_u32("dflash.block_size", 4);
    b.kv_u32("dflash.selector_top_k", 8);
    b.kv_u32("dflash.selector_rank", rank as u32);
    b.kv_u32("dflash.conv_kernel_size", ck as u32);
    b.kv_u32("dflash.conv_group_size", cg as u32);
    if let Some(cap) = softcap {
        b.kv_f32("dflash.final_logit_softcapping", cap);
    }
    b.kv_f32("dflash.rope.freq_base", 10000.0);
    b.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    b.kv_bool("dflash.attention.causal", false);
    b.kv_bool_array("dflash.attention.sliding_window_pattern", &[true]);
    b.kv_i32_array(target_key, target_visits);

    let fill = |n: usize, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * 0.13 + seed).sin()) * 0.05)
            .collect()
    };
    b.tensor_f32(
        "fc.weight",
        &[tap as u64, hid as u64],
        &fill(tap * hid, 1.0),
    );
    b.tensor_f32(
        "selector_hidden.weight",
        &[hid as u64, rank as u64],
        &fill(hid * rank, 2.0),
    );
    b.tensor_f32(
        "selector_predecessor.weight",
        &[rank as u64, vocab as u64],
        &fill(rank * vocab, 3.0),
    );
    b.tensor_f32(
        "selector_successor.weight",
        &[rank as u64, vocab as u64],
        &fill(rank * vocab, 4.0),
    );
    b.tensor_f32("enc.output_norm.weight", &[hid as u64], &vec![1.0; hid]);
    b.tensor_f32("output_norm.weight", &[hid as u64], &vec![1.0; hid]);

    for (name, dims, seed) in [
        ("blk.0.attn_q.weight", [hid, q], 5.0),
        ("blk.0.attn_k.weight", [hid, kv], 6.0),
        ("blk.0.attn_v.weight", [hid, kv], 7.0),
        ("blk.0.attn_output.weight", [q, hid], 8.0),
        ("blk.0.ffn_gate.weight", [hid, ffn], 9.0),
        ("blk.0.ffn_up.weight", [hid, ffn], 10.0),
        ("blk.0.ffn_down.weight", [ffn, hid], 11.0),
        ("blk.0.attn_conv_proj.weight", [hid, cp], 12.0),
        ("blk.0.ffn_conv_proj.weight", [hid, cp], 13.0),
    ] {
        b.tensor_f32(
            name,
            &[dims[0] as u64, dims[1] as u64],
            &fill(dims[0] * dims[1], seed),
        );
    }
    for (name, dim) in [
        ("blk.0.attn_norm.weight", hid),
        ("blk.0.ffn_norm.weight", hid),
        ("blk.0.attn_q_norm.weight", hd),
        ("blk.0.attn_k_norm.weight", hd),
    ] {
        b.tensor_f32(name, &[dim as u64], &vec![1.0; dim]);
    }
    for name in ["blk.0.attn_conv_base", "blk.0.ffn_conv_base"] {
        b.tensor_f32(name, &[hid as u64, ck as u64, 2], &vec![0.5; hid * ck * 2]);
    }
    b.finish()
}

pub(crate) fn synthetic_dflash2_gguf_with(
    target_key: &str,
    softcap: Option<f32>,
    target_hidden_size: Option<usize>,
) -> Vec<u8> {
    synthetic_dflash2_gguf_for(
        target_key,
        &[1, 3],
        16,
        target_hidden_size.unwrap_or(16),
        32,
        softcap,
    )
}

struct MockOutput {
    hidden: usize,
    vocab: usize,
}

impl DraftOutput for MockOutput {
    fn embedding(&self, token: u32) -> Result<Vec<f32>, EngError> {
        Ok((0..self.hidden)
            .map(|i| ((token as f32 * 0.37 + i as f32 * 0.11).cos()) * 0.2)
            .collect())
    }

    fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
        let sum: f32 = hidden.iter().sum();
        Ok((0..self.vocab)
            .map(|v| (v as f32 * 0.19 + sum).sin())
            .collect())
    }
}

#[test]
fn opens_model_agnostic_dflash2_and_proposes_conditioned_drafts() {
    let dir = tempfile::tempdir().unwrap();
    for key in ["dflash.target_visits", "dflash.target_layers"] {
        let path = dir.path().join(format!("{key}.gguf"));
        std::fs::write(&path, synthetic_dflash2_gguf(key)).unwrap();
        let mut drafter = Dflash2Drafter::open(&path).unwrap();
        assert_eq!(drafter.config().block_count, 1);
        assert_eq!(drafter.config().hidden, 16);
        assert_eq!(drafter.config().vocab_size, 32);
        assert_eq!(drafter.target_visits(), &[1, 3]);
        assert_eq!(drafter.draft_count(), 3);

        let features: Vec<Arc<[f32]>> = (0..3)
            .map(|t| {
                Arc::<[f32]>::from(
                    (0..32)
                        .map(|i| ((t * 32 + i) as f32 * 0.07).sin())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let output = MockOutput {
            hidden: 16,
            vocab: 32,
        };
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let lineage = Arc::new(());
        let cond = TargetConditioning {
            features: &features,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            lineage: &lineage,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            device_taps: None,
            output: &output,
        };
        let prop = drafter
            .propose_conditioned(&[1, 2, 3, 5], 3, Some(cond))
            .unwrap();
        assert_eq!(prop.tokens.len(), 3);
        assert!(prop.tokens.iter().all(|&t| (t as usize) < 32));

        // Respects room cap.
        let cond2 = TargetConditioning {
            features: &features,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            lineage: &lineage,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            device_taps: None,
            output: &output,
        };
        let capped = drafter
            .propose_conditioned(&[1, 2, 3, 5], 2, Some(cond2))
            .unwrap();
        assert_eq!(capped.tokens.len(), 2);
        assert_eq!(capped.tokens, prop.tokens[..2]);

        // Refuses mismatched feature length.
        let cond3 = TargetConditioning {
            features: &features[..2],
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            lineage: &lineage,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            device_taps: None,
            output: &output,
        };
        assert!(
            drafter
                .propose_conditioned(&[1, 2, 3, 5], 3, Some(cond3))
                .is_err()
        );
    }
}

#[test]
#[ignore = "requires real DFlash2 GGUF supplied via FIFI_DFLASH2_GGUF or FIFI_INKLING_SPEC_DRAFT"]
fn block_oracle() {
    let path = std::env::var_os("FIFI_DFLASH2_GGUF")
        .or_else(|| std::env::var_os("FIFI_INKLING_SPEC_DRAFT"))
        .expect("set FIFI_DFLASH2_GGUF or FIFI_INKLING_SPEC_DRAFT");
    let drafter = Dflash2Drafter::open(Path::new(&path)).unwrap();
    let mut model = Block::host(&drafter.weights, &drafter.config);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/dflash2");
    let rows = |n: &str, width: usize| -> Rows {
        let b = std::fs::read(root.join(n)).unwrap();
        b.chunks_exact(width * 4)
            .map(|r| {
                r.as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect()
            })
            .collect()
    };
    let c = drafter.config();
    let x = model
        .hidden(
            &rows("taps.f32le", c.tap_width()),
            &rows("noise.f32le", c.hidden),
            0,
        )
        .unwrap();
    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("expected.json")).unwrap()).unwrap();
    let head = rows("head.f32le", c.hidden);
    let selected = model
        .select(&x, 33, |r| Ok(head.iter().map(|w| dot(w, r)).collect()))
        .unwrap();
    let mut delta = 0.0f32;
    for (i, (anchor, scores)) in selected.into_iter().enumerate() {
        for (j, (id, s)) in scores.into_iter().enumerate() {
            assert_eq!(id, expected["candidates"][i][j].as_u64().unwrap() as usize);
            delta = delta.max((s - expected["scores"][i][j].as_f64().unwrap() as f32).abs());
        }
        assert_eq!(anchor, expected["tokens"][i].as_u64().unwrap() as usize);
    }
    println!("max selector error {delta}");
    assert!(delta < 1e-3);
}

#[test]
fn opens_unsoftcapped_and_wider_target_hidden_dflash2() {
    let dir = tempfile::tempdir().unwrap();
    // Mimics Raon-1 / SenseNova-Loop DFlash2 checkpoints: no softcap metadata, and
    // target_hidden_size wider than drafter embedding_length (e.g. 4-stream mHC).
    let path = dir.path().join("mhc_dflash2.gguf");
    std::fs::write(
        &path,
        synthetic_dflash2_gguf_with("dflash.target_layers", None, Some(32)),
    )
    .unwrap();
    let mut drafter = Dflash2Drafter::open(&path).unwrap();
    assert_eq!(drafter.config().softcap, None);
    assert_eq!(drafter.config().hidden, 16);
    assert_eq!(drafter.config().target_hidden_size, 32);
    assert_eq!(drafter.config().tap_width(), 64);

    let features: Vec<Arc<[f32]>> = (0..2)
        .map(|t| {
            Arc::<[f32]>::from(
                (0..64)
                    .map(|i| ((t * 64 + i) as f32 * 0.05).sin())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let output = MockOutput {
        hidden: 16,
        vocab: 32,
    };
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let lineage = Arc::new(());
    let cond = TargetConditioning {
        features: &features,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        lineage: &lineage,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        device_taps: None,
        output: &output,
    };
    let prop = drafter
        .propose_conditioned(&[1, 2, 7], 3, Some(cond))
        .unwrap();
    assert_eq!(prop.tokens.len(), 3);
    assert!(prop.tokens.iter().all(|&t| (t as usize) < 32));
}

#[test]
fn propose_conditioned_rejects_mismatched_embedding_width() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mismatch_dflash2.gguf");
    std::fs::write(
        &path,
        synthetic_dflash2_gguf_for("dflash.target_visits", &[0, 1], 16, 32, 32, Some(1.0)),
    )
    .unwrap();
    let mut drafter = Dflash2Drafter::open(&path).unwrap();
    let features: Vec<Arc<[f32]>> = (0..2)
        .map(|t| {
            Arc::<[f32]>::from(
                (0..64)
                    .map(|i| ((t * 64 + i) as f32 * 0.05).sin())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let output = MockOutput {
        hidden: 32,
        vocab: 32,
    };
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let lineage = Arc::new(());
    let cond = TargetConditioning {
        features: &features,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        lineage: &lineage,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        device_taps: None,
        output: &output,
    };
    let err = drafter
        .propose_conditioned(&[1, 2, 7], 3, Some(cond))
        .unwrap_err();
    assert!(
        matches!(err, EngError::BadRequest(ref msg) if msg.contains("target embedding width mismatch")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn top_k_logits_matches_stable_descending_sort() {
    let logits = [
        -1.0f32,
        2.5,
        2.5,
        0.0,
        f32::NEG_INFINITY,
        3.0,
        2.5,
        -0.0,
        3.0,
        1.25,
    ];
    for k in [0, 1, 2, 4, 7, logits.len(), logits.len() + 5] {
        let mut expected: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1));
        expected.truncate(k);
        let got = super::block::top_k_logits(&logits, k);
        assert_eq!(got.len(), expected.len(), "len mismatch for k={k}");
        for ((gi, gv), (ei, ev)) in got.into_iter().zip(expected) {
            assert_eq!(gi, ei, "index mismatch for k={k}");
            assert_eq!(gv.to_bits(), ev.to_bits(), "value mismatch for k={k}");
        }
    }
}

#[test]
fn propose_conditioned_batches_only_requested_room_rows() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct CountingOutput {
        inner: MockOutput,
        batch_calls: AtomicUsize,
        batch_rows: AtomicUsize,
    }
    impl DraftOutput for CountingOutput {
        fn embedding(&self, id: u32) -> Result<Vec<f32>, EngError> {
            self.inner.embedding(id)
        }
        fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
            self.inner.project(hidden)
        }
        fn project_batch(&self, hidden: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngError> {
            self.batch_calls.fetch_add(1, Ordering::Relaxed);
            self.batch_rows.fetch_add(hidden.len(), Ordering::Relaxed);
            hidden.iter().map(|r| self.inner.project(r)).collect()
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("batch_count.gguf");
    std::fs::write(&path, synthetic_dflash2_gguf("dflash.target_layers")).unwrap();
    let mut drafter = Dflash2Drafter::open(&path).unwrap();
    let features: Vec<Arc<[f32]>> = (0..2)
        .map(|t| {
            Arc::<[f32]>::from(
                (0..32)
                    .map(|i| ((t * 32 + i) as f32 * 0.05).sin())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let out = CountingOutput {
        inner: MockOutput {
            hidden: 16,
            vocab: 32,
        },
        batch_calls: AtomicUsize::new(0),
        batch_rows: AtomicUsize::new(0),
    };
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let lineage = Arc::new(());
    let cond = TargetConditioning {
        features: &features,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        lineage: &lineage,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        device_taps: None,
        output: &out,
    };
    let prop = drafter
        .propose_conditioned(&[1, 2, 7], 2, Some(cond))
        .unwrap();
    assert_eq!(prop.tokens.len(), 2);
    assert_eq!(out.batch_calls.load(Ordering::Relaxed), 1);
    assert_eq!(out.batch_rows.load(Ordering::Relaxed), 2);
}

#[test]
#[ignore = "requires FIFI_TEST_SENSENOVA_DFLASH2_GGUF and/or FIFI_TEST_RAON1_DFLASH2_GGUF"]
fn opens_real_local_dflash2_checkpoints() {
    let sensenova = std::env::var_os("FIFI_TEST_SENSENOVA_DFLASH2_GGUF");
    let raon = std::env::var_os("FIFI_TEST_RAON1_DFLASH2_GGUF");
    assert!(
        sensenova.is_some() || raon.is_some(),
        "set FIFI_TEST_SENSENOVA_DFLASH2_GGUF and/or FIFI_TEST_RAON1_DFLASH2_GGUF"
    );
    if let Some(path) = sensenova {
        let d = Dflash2Drafter::open(Path::new(&path)).expect("open SenseNova-Loop DFlash2");
        assert_eq!(d.config().block_count, 5);
        assert_eq!(d.config().hidden, 4096);
        assert_eq!(d.config().target_hidden_size, 4096);
        assert_eq!(d.config().softcap, None);
        assert_eq!(d.target_visits(), &[4, 28, 52, 55, 1000]);
        assert_eq!(d.draft_count(), 7);
    }

    if let Some(path) = raon {
        let d = Dflash2Drafter::open(Path::new(&path)).expect("open Raon-1 DFlash2");
        assert_eq!(d.config().block_count, 5);
        assert_eq!(d.config().hidden, 2560);
        assert_eq!(d.config().target_hidden_size, 10240);
        assert_eq!(d.config().tap_width(), 51200);
        assert_eq!(d.config().softcap, None);
        assert_eq!(d.target_visits(), &[2, 7, 12, 17, 22]);
        assert_eq!(d.draft_count(), 7);
    }
}

#[test]
fn incremental_kv_cache_matches_cold_forward_across_sliding_window_and_rollback() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingHostAccel {
        weights: crate::weights::GgufWeights,
        fc_rows: Arc<AtomicUsize>,
    }

    impl super::Dflash2Accelerator for CountingHostAccel {
        fn project(&mut self, name: &str, rows: &Rows) -> Result<Rows, EngError> {
            if name == "fc.weight" {
                self.fc_rows.fetch_add(rows.len(), Ordering::Relaxed);
            }
            let (ty, bytes) = self.weights.read_tensor(name)?;
            let w = crate::weights::dequantize(ty, &bytes)?;
            Ok(rows
                .iter()
                .map(|r| w.chunks_exact(r.len()).map(|row| dot(row, r)).collect())
                .collect())
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inc.gguf");
    std::fs::write(&path, synthetic_dflash2_gguf("dflash.target_layers")).unwrap();

    let fc_rows = Arc::new(AtomicUsize::new(0));
    let w_accel = crate::weights::GgufWeights::open_any_type(
        &path,
        crate::weights::GgufLimits {
            max_header_bytes: 32 << 20,
            max_tensor_bytes: 1 << 30,
        },
        None,
    )
    .unwrap();
    let mut warm = Dflash2Drafter::open(&path)
        .unwrap()
        .with_accelerator(Box::new(CountingHostAccel {
            weights: w_accel,
            fc_rows: Arc::clone(&fc_rows),
        }));
    let output = MockOutput {
        hidden: 16,
        vocab: 32,
    };

    let make_row = |t: usize, salt: f32| -> Arc<[f32]> {
        Arc::<[f32]>::from(
            (0..32)
                .map(|i| ((t * 32 + i) as f32 * 0.09 + salt).sin())
                .collect::<Vec<_>>(),
        )
    };
    let mut features: Vec<Arc<[f32]>> = (0..4).map(|t| make_row(t, 0.0)).collect();
    let mut history: Vec<u32> = vec![1, 2, 3, 4, 5];

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let lineage = Arc::new(());

    let run_cold = |hist: &[u32], feats: &[Arc<[f32]>]| -> Vec<u32> {
        let mut cold = Dflash2Drafter::open(&path).unwrap();
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let lin = Arc::new(());
        let cond = TargetConditioning {
            features: feats,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            lineage: &lin,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            device_taps: None,
            output: &output,
        };
        cold.propose_conditioned(hist, 3, Some(cond))
            .unwrap()
            .tokens
    };

    // Step 1: cold populate (4 committed rows).
    let cond = TargetConditioning {
        features: &features,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        lineage: &lineage,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        device_taps: None,
        output: &output,
    };
    let p1 = warm.propose_conditioned(&history, 3, Some(cond)).unwrap();
    assert_eq!(fc_rows.load(Ordering::Relaxed), 4);
    assert_eq!(warm.kv_cache.cached_range(), (0, 4));
    assert_eq!(p1.tokens, run_cold(&history, &features));

    // Step 2: append 2 committed rows -> only 2 new rows projected through fc.weight!
    for t in 4..6 {
        features.push(make_row(t, 0.0));
        history.push((t as u32 + 2) % 30);
    }
    let cond = TargetConditioning {
        features: &features,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        lineage: &lineage,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        device_taps: None,
        output: &output,
    };
    let p2 = warm.propose_conditioned(&history, 3, Some(cond)).unwrap();
    assert_eq!(fc_rows.load(Ordering::Relaxed), 6);
    assert_eq!(warm.kv_cache.cached_range(), (0, 6));
    assert_eq!(p2.tokens, run_cold(&history, &features));

    // Step 3: grow past sliding_window=16 (max_ctx=15) -> trims old rows and stays exact!
    for t in 6..20 {
        features.push(make_row(t, 0.0));
        history.push((t as u32 + 3) % 30);
    }
    let cond = TargetConditioning {
        features: &features,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        lineage: &lineage,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        device_taps: None,
        output: &output,
    };
    let p3 = warm.propose_conditioned(&history, 3, Some(cond)).unwrap();
    assert_eq!(fc_rows.load(Ordering::Relaxed), 20);
    assert_eq!(warm.kv_cache.cached_range(), (5, 20));
    assert_eq!(p3.tokens, run_cold(&history, &features));

    // Step 4: rollback / mutated tail triggers clean cache invalidation and stays exact!
    features.truncate(10);
    history.truncate(11);
    features[9] = make_row(9, 1.5);
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let new_lineage = Arc::new(());
    let cond = TargetConditioning {
        features: &features,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        lineage: &new_lineage,
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        device_taps: None,
        output: &output,
    };
    let p4 = warm.propose_conditioned(&history, 3, Some(cond)).unwrap();
    assert_eq!(warm.kv_cache.cached_range(), (0, 10));
    assert_eq!(p4.tokens, run_cold(&history, &features));
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
#[ignore = "requires CUDA GPU"]
fn cuda_dflash2_matches_cpu_parity() {
    struct CudaMockOutput<'a> {
        hidden: usize,
        vocab: usize,
        cuda: &'a crate::kernels::cuda::CudaContext,
    }

    impl DraftOutput for CudaMockOutput<'_> {
        fn embedding(&self, token: u32) -> Result<Vec<f32>, EngError> {
            Ok((0..self.hidden)
                .map(|i| ((token as f32 * 0.37 + i as f32 * 0.11).cos()) * 0.2)
                .collect())
        }

        fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
            let sum: f32 = hidden.iter().sum();
            Ok((0..self.vocab)
                .map(|v| (v as f32 * 0.19 + sum).sin())
                .collect())
        }

        fn cuda_context(&self) -> Option<&crate::kernels::cuda::CudaContext> {
            Some(self.cuda)
        }
    }

    let cuda = crate::kernels::cuda::CudaContext::new().expect("cuda context");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cuda_parity.gguf");
    std::fs::write(&path, synthetic_dflash2_gguf("dflash.target_layers")).unwrap();

    let mut cpu = Dflash2Drafter::open(&path).unwrap();
    let mut gpu = Dflash2Drafter::open(&path).unwrap();
    gpu.enable_cuda(&cuda, |_| 64 << 20).expect("enable cuda");
    assert!(gpu.cuda_resident_bytes().unwrap() > 0);

    let output = CudaMockOutput {
        hidden: 16,
        vocab: 32,
        cuda: &cuda,
    };
    let lineage = Arc::new(());
    let make_feat = |t: usize, salt: f32| -> Arc<[f32]> {
        Arc::<[f32]>::from(
            (0..32)
                .map(|i| ((t * 32 + i) as f32 * 0.07 + salt).sin())
                .collect::<Vec<_>>(),
        )
    };
    let mut features: Vec<Arc<[f32]>> = (0..5).map(|t| make_feat(t, 0.0)).collect();
    let mut history = vec![1, 2, 3, 4, 5, 6];
    for (stage, extra, rollback) in [
        ("cold", 0usize, false),
        ("incremental", 3, false),
        ("ring_wrap", 16, false),
        ("rollback", 0, true),
    ] {
        let lin = if rollback {
            features.truncate(7);
            history.truncate(8);
            features[6] = make_feat(6, 1.3);
            Arc::new(())
        } else {
            let base = features.len();
            for dt in 0..extra {
                features.push(make_feat(base + dt, 0.0));
                history.push(((base + dt + 2) % 30) as u32);
            }
            Arc::clone(&lineage)
        };
        let cpu_prop = cpu
            .propose_conditioned(
                &history,
                3,
                Some(TargetConditioning {
                    features: &features,
                    lineage: &lin,
                    device_taps: None,
                    output: &output,
                }),
            )
            .unwrap();
        let gpu_prop = gpu
            .propose_conditioned(
                &history,
                3,
                Some(TargetConditioning {
                    features: &features,
                    lineage: &lin,
                    device_taps: None,
                    output: &output,
                }),
            )
            .unwrap();
        assert_eq!(
            cpu_prop.tokens, gpu_prop.tokens,
            "CUDA vs CPU mismatch at {stage}"
        );
    }

    // Optional real-checkpoint CUDA vs CPU parity + latency check when env var is supplied.
    for (label, env_key) in [
        ("sensenova-dflash2", "FIFI_TEST_SENSENOVA_DFLASH2_GGUF"),
        ("raon1-dflash2", "FIFI_TEST_RAON1_DFLASH2_GGUF"),
    ] {
        let Some(real_path) = std::env::var_os(env_key) else {
            continue;
        };
        let mut cpu_real = Dflash2Drafter::open(Path::new(&real_path)).expect(label);
        let mut gpu_real = Dflash2Drafter::open(Path::new(&real_path)).expect(label);
        let cfg = cpu_real.config().clone();
        let t_load = std::time::Instant::now();
        gpu_real
            .enable_cuda(&cuda, |_| 256 << 20)
            .expect("enable cuda on real checkpoint");
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let out_real = CudaMockOutput {
            hidden: cfg.hidden,
            vocab: cfg.vocab_size.min(4096),
            cuda: &cuda,
        };
        let real_feats: Vec<Arc<[f32]>> = (0..4)
            .map(|t| {
                Arc::<[f32]>::from(
                    (0..cfg.tap_width())
                        .map(|i| ((t * 131 + i) as f32 * 0.013).sin() * 0.1)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let real_hist = [1u32, 2, 3, 4, 5];
        let t_cpu = std::time::Instant::now();
        let p_cpu = cpu_real
            .propose_conditioned(
                &real_hist,
                cfg.draft_count(),
                Some(TargetConditioning {
                    features: &real_feats,
                    lineage: &lineage,
                    device_taps: None,
                    output: &out_real,
                }),
            )
            .expect("cpu real draft");
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

        let t_gpu_cold = std::time::Instant::now();
        let p_gpu = gpu_real
            .propose_conditioned(
                &real_hist,
                cfg.draft_count(),
                Some(TargetConditioning {
                    features: &real_feats,
                    lineage: &lineage,
                    device_taps: None,
                    output: &out_real,
                }),
            )
            .expect("gpu real draft");
        let gpu_cold_ms = t_gpu_cold.elapsed().as_secs_f64() * 1000.0;

        // Incremental cached step (+1 new committed row)
        let mut feats2 = real_feats.clone();
        feats2.push(Arc::<[f32]>::from(
            (0..cfg.tap_width())
                .map(|i| ((4 * 131 + i) as f32 * 0.013).sin() * 0.1)
                .collect::<Vec<_>>(),
        ));
        let hist2 = [1u32, 2, 3, 4, 5, 6];
        let t_gpu_inc = std::time::Instant::now();
        let _p_gpu2 = gpu_real
            .propose_conditioned(
                &hist2,
                cfg.draft_count(),
                Some(TargetConditioning {
                    features: &feats2,
                    lineage: &lineage,
                    device_taps: None,
                    output: &out_real,
                }),
            )
            .expect("gpu real incremental draft");
        let gpu_inc_ms = t_gpu_inc.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "{label}: resident_mb={:.1} load_ms={load_ms:.1} cpu_ms={cpu_ms:.1} gpu_cold_ms={gpu_cold_ms:.1} gpu_inc_ms={gpu_inc_ms:.1} cpu_tokens={:?} gpu_tokens={:?}",
            gpu_real.cuda_resident_bytes().unwrap() as f64 / (1024.0 * 1024.0),
            p_cpu.tokens,
            p_gpu.tokens
        );
        // Real Q8_0 checkpoints dispatch through Q8_1 DP4A (`matvec_q_invariant`), whose ~1e-3
        // activation quantization can perturb argmax on near-tied synthetic sinusoidal `MockOutput`
        // rows; exact end-to-end target parity and real acceptance rates are gated by
        // `sensenova_dflash2_depth_sweep`.
        assert_eq!(
            p_gpu.tokens.len(),
            cfg.draft_count(),
            "{label} draft length mismatch"
        );
        assert!(
            p_gpu.tokens.iter().all(|&t| (t as usize) < out_real.vocab),
            "{label} produced out-of-vocab draft token"
        );
    }
}

#[test]
fn dflash2_prefers_project_batch_top_k_and_falls_back_on_none() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct TopKOutput {
        inner: MockOutput,
        use_top_k: bool,
        top_k_calls: AtomicUsize,
        batch_calls: AtomicUsize,
    }
    impl DraftOutput for TopKOutput {
        fn embedding(&self, id: u32) -> Result<Vec<f32>, EngError> {
            self.inner.embedding(id)
        }
        fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
            self.inner.project(hidden)
        }
        fn project_batch(&self, hidden: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngError> {
            self.batch_calls.fetch_add(1, Ordering::Relaxed);
            hidden.iter().map(|r| self.inner.project(r)).collect()
        }
        fn project_batch_top_k(
            &self,
            hidden: &[Vec<f32>],
            k: usize,
        ) -> Result<Option<Vec<TopKRow>>, EngError> {
            self.top_k_calls.fetch_add(1, Ordering::Relaxed);
            if !self.use_top_k {
                return Ok(None);
            }
            let rows = hidden
                .iter()
                .map(|r| Ok(super::block::top_k_logits(&self.inner.project(r)?, k)))
                .collect::<Result<Vec<_>, EngError>>()?;
            Ok(Some(rows))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("topk_fast.gguf");
    std::fs::write(&path, synthetic_dflash2_gguf("dflash.target_layers")).unwrap();
    let features: Vec<Arc<[f32]>> = (0..2)
        .map(|t| {
            Arc::<[f32]>::from(
                (0..32)
                    .map(|i| ((t * 32 + i) as f32 * 0.05).sin())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    let lineage = Arc::new(());

    let fast = TopKOutput {
        inner: MockOutput {
            hidden: 16,
            vocab: 32,
        },
        use_top_k: true,
        top_k_calls: AtomicUsize::new(0),
        batch_calls: AtomicUsize::new(0),
    };
    let mut d_fast = Dflash2Drafter::open(&path).unwrap();
    let p_fast = d_fast
        .propose_conditioned(
            &[1, 2, 3],
            2,
            Some(TargetConditioning {
                features: &features,
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                lineage: &lineage,
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                device_taps: None,
                output: &fast,
            }),
        )
        .unwrap();
    assert_eq!(fast.top_k_calls.load(Ordering::Relaxed), 1);
    assert_eq!(fast.batch_calls.load(Ordering::Relaxed), 0);

    let fallback = TopKOutput {
        inner: MockOutput {
            hidden: 16,
            vocab: 32,
        },
        use_top_k: false,
        top_k_calls: AtomicUsize::new(0),
        batch_calls: AtomicUsize::new(0),
    };
    let mut d_fb = Dflash2Drafter::open(&path).unwrap();
    let p_fb = d_fb
        .propose_conditioned(
            &[1, 2, 3],
            2,
            Some(TargetConditioning {
                features: &features,
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                lineage: &lineage,
                #[cfg(all(feature = "native-cuda", target_os = "linux"))]
                device_taps: None,
                output: &fallback,
            }),
        )
        .unwrap();
    assert_eq!(fallback.top_k_calls.load(Ordering::Relaxed), 1);
    assert_eq!(fallback.batch_calls.load(Ordering::Relaxed), 1);
    assert_eq!(p_fast.tokens, p_fb.tokens);
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_dflash2_device_event_handoff_skips_hidden_d2h() {
    use std::cell::RefCell;

    const NAME: &str =
        "family::speculate::dflash2::tests::cuda_dflash2_device_event_handoff_skips_hidden_d2h";
    if !crate::kernels::cuda::device_present(NAME) {
        return;
    }

    struct DeviceCaptureOutput<'a> {
        hidden: usize,
        vocab: usize,
        cuda: &'a crate::kernels::cuda::CudaContext,
        stream: crate::kernels::cuda::DeviceStream,
        captured: RefCell<Vec<Vec<f32>>>,
        device_calls: std::sync::atomic::AtomicUsize,
        batch_calls: std::sync::atomic::AtomicUsize,
    }

    impl DraftOutput for DeviceCaptureOutput<'_> {
        fn embedding(&self, token: u32) -> Result<Vec<f32>, EngError> {
            Ok((0..self.hidden)
                .map(|i| ((token as f32 * 0.37 + i as f32 * 0.11).cos()) * 0.2)
                .collect())
        }

        fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
            let sum: f32 = hidden.iter().sum();
            Ok((0..self.vocab)
                .map(|v| (v as f32 * 0.19 + sum).sin())
                .collect())
        }

        fn project_batch(&self, hidden: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, EngError> {
            self.batch_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            hidden.iter().map(|r| self.project(r)).collect()
        }

        fn project_device_top_k(
            &self,
            hidden: crate::kernels::cuda::DeviceRange<'_>,
            ready: &crate::kernels::cuda::DeviceEvent,
            rows: usize,
            k: usize,
        ) -> Result<Option<Vec<TopKRow>>, EngError> {
            self.device_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.stream.wait(ready)?;
            let row_bytes = self.hidden * size_of::<f32>();
            assert_eq!(hidden.bytes(), rows * row_bytes);
            // Read row-by-row so `ranged_d2h[rows * row_bytes]` strictly measures Dflash2Cuda's
            // own full-hidden download (must remain 0 on the fast path).
            let mut decoded = Vec::with_capacity(rows);
            let mut out = Vec::with_capacity(rows);
            for r in 0..rows {
                let mut raw = vec![0u8; row_bytes];
                hidden
                    .buffer()
                    .read_at(&self.stream, hidden.offset() + r * row_bytes, &mut raw)?;
                let row: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
                let logits = self.project(&row)?;
                out.push(super::block::top_k_logits(&logits, k));
                decoded.push(row);
            }
            *self.captured.borrow_mut() = decoded;
            Ok(Some(out))
        }

        fn cuda_context(&self) -> Option<&crate::kernels::cuda::CudaContext> {
            Some(self.cuda)
        }
    }

    let cuda = crate::kernels::cuda::CudaContext::new().expect("cuda context");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cuda_handoff.gguf");
    std::fs::write(&path, synthetic_dflash2_gguf("dflash.target_layers")).unwrap();

    let mut gpu = Dflash2Drafter::open(&path).unwrap();
    gpu.enable_cuda(&cuda, |_| 64 << 20).expect("enable cuda");

    let output = DeviceCaptureOutput {
        hidden: 16,
        vocab: 32,
        cuda: &cuda,
        stream: cuda.stream().expect("consumer stream"),
        captured: RefCell::new(Vec::new()),
        device_calls: std::sync::atomic::AtomicUsize::new(0),
        batch_calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let lineage = Arc::new(());
    let features: Vec<Arc<[f32]>> = (0..5)
        .map(|t| {
            Arc::<[f32]>::from(
                (0..32)
                    .map(|i| ((t * 32 + i) as f32 * 0.07).sin())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let history = vec![1, 2, 3, 4, 5, 6];
    let count = 3usize;
    let hidden_bytes = count * 16 * size_of::<f32>();

    let before = cuda.buffer_requests();
    let fast = gpu
        .propose_conditioned(
            &history,
            count,
            Some(TargetConditioning {
                features: &features,
                lineage: &lineage,
                device_taps: None,
                output: &output,
            }),
        )
        .unwrap();
    let after = cuda.buffer_requests();
    assert_eq!(
        output
            .device_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
    assert_eq!(
        output
            .batch_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    assert_eq!(
        after.ranged_d2h.get(&hidden_bytes).copied().unwrap_or(0)
            - before.ranged_d2h.get(&hidden_bytes).copied().unwrap_or(0),
        0,
        "fast path must not download full draft hidden buffer ({hidden_bytes} B)"
    );

    // Reference direct forward readback must match the cross-stream event handoff bit-for-bit.
    let noise: Vec<Vec<f32>> = vec![
        output.embedding(6).unwrap(),
        output.embedding(30).unwrap(),
        output.embedding(30).unwrap(),
        output.embedding(30).unwrap(),
    ];
    let (ref_hidden, _) = gpu
        .device
        .as_mut()
        .unwrap()
        .forward_hidden_and_selector_cached(
            &cuda,
            &gpu.config,
            &TargetConditioning {
                features: &features,
                lineage: &lineage,
                device_taps: None,
                output: &output,
            },
            &noise,
            0,
            count,
        )
        .unwrap();
    assert_eq!(*output.captured.borrow(), ref_hidden);

    // Same tokens as CPU reference.
    let mut cpu = Dflash2Drafter::open(&path).unwrap();
    let want = cpu
        .propose_conditioned(
            &history,
            count,
            Some(TargetConditioning {
                features: &features,
                lineage: &lineage,
                device_taps: None,
                output: &output,
            }),
        )
        .unwrap();
    assert_eq!(fast.tokens, want.tokens);
    crate::kernels::cuda::record_device_test_passed(NAME);
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn cuda_dflash2_device_taps_handoff_skips_h2d_and_matches_host() {
    use crate::family::speculate::driver::DeviceTaps;
    use std::cell::Cell;

    const NAME: &str = "cuda_dflash2_device_taps_handoff_skips_h2d_and_matches_host";
    if !crate::kernels::cuda::device_present(NAME) {
        return;
    }
    struct CudaTapsOutput<'a> {
        hidden: usize,
        vocab: usize,
        cuda: &'a crate::kernels::cuda::CudaContext,
    }
    impl DraftOutput for CudaTapsOutput<'_> {
        fn embedding(&self, id: u32) -> Result<Vec<f32>, EngError> {
            Ok((0..self.hidden)
                .map(|i| ((id as f32) * 0.17 + (i as f32) * 0.03).sin())
                .collect())
        }
        fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
            let sum: f32 = hidden.iter().sum();
            Ok((0..self.vocab)
                .map(|v| (v as f32 * 0.19 + sum).sin())
                .collect())
        }
        fn cuda_context(&self) -> Option<&crate::kernels::cuda::CudaContext> {
            Some(self.cuda)
        }
    }

    let cuda = crate::kernels::cuda::CudaContext::new().expect("cuda context");
    let prod = cuda.stream().expect("producer stream");
    let ready = cuda.event().expect("ready event");
    let consumed = cuda.event().expect("consumed event");
    let consumed_pending = Cell::new(false);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cuda_dev_taps.gguf");
    std::fs::write(&path, synthetic_dflash2_gguf("dflash.target_layers")).unwrap();
    let mut gpu = Dflash2Drafter::open(&path).unwrap();
    gpu.enable_cuda(&cuda, |_| 64 << 20).expect("enable cuda");

    let n_taps = gpu.config.target_visits.len();
    let per_tap = gpu.config.target_hidden_size;
    let tap_width = n_taps * per_tap;
    let features: Vec<Arc<[f32]>> = (0..5)
        .map(|t| {
            Arc::<[f32]>::from(
                (0..tap_width)
                    .map(|i| ((t * 37 + i) as f32 * 0.07).sin())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    // Stage rows 2..5 (valid_rows=3) inside a window_rows=4 tap-major buffer [n_taps][4][per_tap].
    let start_pos = 2usize;
    let window_rows = 4usize;
    let valid_rows = 3usize;
    let mut slab = vec![0.0f32; n_taps * window_rows * per_tap];
    for slot in 0..n_taps {
        for r in 0..valid_rows {
            let src = &features[start_pos + r][slot * per_tap..(slot + 1) * per_tap];
            let dst_off = (slot * window_rows + r) * per_tap;
            slab[dst_off..dst_off + per_tap].copy_from_slice(src);
        }
    }
    let bytes: Vec<u8> = slab.iter().flat_map(|v| v.to_le_bytes()).collect();
    let taps_buf = cuda.allocate(bytes.len()).expect("taps buf");
    taps_buf
        .write_at_enqueue(&prod, 0, &bytes)
        .expect("upload taps slab");
    prod.record(&ready).expect("record ready");

    let output = CudaTapsOutput {
        hidden: gpu.config.hidden,
        vocab: gpu.config.vocab_size,
        cuda: &cuda,
    };
    let lineage = Arc::new(());
    let history = vec![1, 2, 3, 4, 5, 6];
    let count = 3usize;
    let dev_tile_bytes = valid_rows * tap_width * size_of::<f32>();

    // Exercise default `Dflash2TapMode::Pre` resolution (non-sentinel entries decremented by 1).
    let pre_visits: Vec<usize> = gpu
        .config
        .target_visits
        .iter()
        .map(|&v| {
            if v == crate::family::speculate::taps::FINAL_NORM_TAP_SENTINEL {
                v
            } else {
                v.saturating_sub(1)
            }
        })
        .collect();
    let before = cuda.buffer_requests();
    let fast = gpu
        .propose_conditioned(
            &history,
            count,
            Some(TargetConditioning {
                features: &features,
                lineage: &lineage,
                device_taps: Some(DeviceTaps {
                    buf: &taps_buf,
                    ready: &ready,
                    consumed: &consumed,
                    consumed_pending: &consumed_pending,
                    start_pos,
                    window_rows,
                    valid_rows,
                    visits: &pre_visits,
                    per_tap_width: per_tap,
                }),
                output: &output,
            }),
        )
        .expect("device taps propose");
    let after = cuda.buffer_requests();
    assert!(
        consumed_pending.get(),
        "drafter must mark device taps consumed for target-stream fencing"
    );
    assert_eq!(
        after.ranged_h2d.get(&dev_tile_bytes).copied().unwrap_or(0)
            - before.ranged_h2d.get(&dev_tile_bytes).copied().unwrap_or(0),
        0,
        "device-taps handoff must not H2D upload the {dev_tile_bytes} B device suffix"
    );
    prod.wait(&consumed).expect("wait consumed");
    prod.synchronize().expect("drain producer");

    // Reordered visits (with fresh lineage to force re-encoding) must fall back to host taps.
    let mut swapped_visits = pre_visits.clone();
    if swapped_visits.len() >= 2 {
        swapped_visits.swap(0, 1);
    }
    let swapped_lineage = Arc::new(());
    consumed_pending.set(false);
    let _ = gpu
        .propose_conditioned(
            &history,
            count,
            Some(TargetConditioning {
                features: &features,
                lineage: &swapped_lineage,
                device_taps: Some(DeviceTaps {
                    buf: &taps_buf,
                    ready: &ready,
                    consumed: &consumed,
                    consumed_pending: &consumed_pending,
                    start_pos,
                    window_rows,
                    valid_rows,
                    visits: &swapped_visits,
                    per_tap_width: per_tap,
                }),
                output: &output,
            }),
        )
        .expect("reordered visits fallback");
    assert!(
        !consumed_pending.get(),
        "reordered visit schedule must fall back to host taps"
    );

    let mut cpu = Dflash2Drafter::open(&path).unwrap();
    let want = cpu
        .propose_conditioned(
            &history,
            count,
            Some(TargetConditioning {
                features: &features,
                lineage: &lineage,
                device_taps: None,
                output: &output,
            }),
        )
        .expect("cpu reference propose");
    assert_eq!(fast.tokens, want.tokens);
    crate::kernels::cuda::record_device_test_passed(NAME);
}
