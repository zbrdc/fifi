//! Real LoopStep inputs. Capture is blocking and eager; replay alone times arithmetic.
use super::*;
use crate::family::step::rows::{native, projection_capture};
use crate::kernels::cuda::prefill::gemm_q::measure_projection;
use crate::storage_guard::require_local;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn checkpoint_hash(model: &Path) -> String {
    let mut file = std::fs::File::open(model).unwrap();
    let expected = file.metadata().unwrap().len();
    let (hash, bytes) = crate::weights::sha256_stream(&mut file).unwrap();
    assert_eq!(bytes, expected, "short or extended checkpoint read");
    let digest = crate::weights::sha256_hex(&hash);
    println!("checkpoint bytes={bytes} sha256={digest}");
    digest
}

const ROLES: [&str; 10] = [
    "blk.4.attn_qkv_gate.weight",
    "blk.4.ssm_beta_alpha.weight",
    "blk.4.ssm_out.weight",
    "blk.7.attn_q.weight",
    "blk.7.attn_k.weight",
    "blk.7.attn_v.weight",
    "blk.7.attn_output.weight",
    "blk.7.ffn_gate.weight",
    "blk.7.ffn_up.weight",
    "blk.7.ffn_down.weight",
];
const HEAD: &str = "output.weight";

fn roles(small: bool) -> impl Iterator<Item = &'static str> {
    // At small M the fused attention and SwiGLU paths may only materialize packed inputs.
    ROLES
        .into_iter()
        .filter(move |name| {
            !small || !matches!(*name, "blk.7.ffn_down.weight" | "blk.7.attn_output.weight")
        })
        .chain(small.then_some("blk.6.attn_qkv_gate.weight"))
        .chain([HEAD])
}

fn paths() -> (PathBuf, PathBuf) {
    let model =
        PathBuf::from(std::env::var("SENSENOVA_GGUF").expect("set SENSENOVA_GGUF for open_rig"));
    let root = crate::test_paths::required("SENSENOVA_PROBE_ROWS").join("projection-inputs");
    require_local(&model, "checkpoint").unwrap();
    require_local(&root, "activation captures").unwrap();
    (model, root)
}

fn prompts(model: &std::path::Path) -> [(&'static str, Vec<u32>); 2] {
    let bundle = crate::tokenizer::gguf::bundle_from_lone_gguf(model).unwrap();
    let code = bundle
        .tokenizer()
        .encode("def squares(values):\n    return [x * x for x in values]\n")
        .unwrap();
    assert!(code.len() > 8 && code.len() <= CACHE_ROWS);
    [("geography", PROMPT.to_vec()), ("code", code)]
}

fn windows(model: &Path, small: bool) -> Vec<(String, Vec<u32>, usize)> {
    let mut cases = Vec::new();
    for (case, ids) in prompts(model) {
        if small {
            for (pos, n) in [(1, 1), (8, 1), (8, 8)] {
                cases.push((format!("{case}-p{pos}-m{n}"), ids[..pos + n].to_vec(), pos));
            }
        } else {
            cases.push((case.to_owned(), ids, 0));
        }
    }
    cases
}

#[test]
#[ignore = "eager true decode and small-batch captures; fresh local SENSENOVA_PROBE_ROWS"]
fn capture_loop_small_inputs() {
    capture(true);
}

#[test]
#[ignore = "eager CUDA capture: SENSENOVA_GGUF and a fresh local SENSENOVA_PROBE_ROWS"]
fn capture_loop_projection_inputs() {
    capture(false);
}

fn capture(small: bool) {
    let (model, root) = paths();
    let (ctx, loaded, weights, mut projector) =
        open_rig("projection inputs").expect("device and model");
    let targets: Vec<_> = roles(small)
        .map(|name| native(&loaded, "capture", name).unwrap())
        .collect();
    std::fs::create_dir(&root).unwrap();
    let mut hashes = BTreeMap::from([("checkpoint".to_owned(), checkpoint_hash(&model))]);
    for (case, ids, pos) in windows(&model, small) {
        let n = ids.len() - pos;
        let embed = projector.rows(weights.token_embd(), &ids).unwrap();
        let (prefix, input) = embed.split_at(pos * weights.shape().hidden);
        let run = |capture: bool| {
            let mut card = open_card(&ctx, &loaded, &weights, CACHE_ROWS);
            for (p, row) in prefix.chunks_exact(weights.shape().hidden).enumerate() {
                card.decode(row, p).unwrap();
            }
            let mut trace = Vec::new();
            let mut walk = || {
                if n == 1 {
                    card.decode_traced(input, pos, &mut trace).unwrap();
                } else {
                    card.chunk_traced(input, pos, &mut trace).unwrap();
                    card.head_of_row(n - 1).unwrap();
                }
            };
            let visits = if capture {
                projection_capture::during(&targets, walk)
            } else {
                walk();
                Vec::new()
            };
            let logits = drain_row(&ctx, &card);
            assert!(!trace.is_empty() && trace.iter().flatten().all(|v| v.is_finite()));
            (visits, logits, trace)
        };
        let (_, baseline, expected) = run(false);
        let (visits, logits, trace) = run(true);
        assert_eq!(trace, expected, "capture changed visit snapshots");
        if small {
            for (kind, rows) in [("visits", trace.as_slice()), ("logits", one(&logits))] {
                let label = format!("{case}-{kind}");
                save_rows(root.to_str().unwrap(), &label, rows);
                let saved = std::fs::read(root.join(format!("{label}.bin"))).unwrap();
                hashes.insert(label, crate::eval::corpus::sha256_hex(&saved));
            }
        }
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(logits, baseline, "capture changed the traced logits");
        println!(
            "capture {case} {ids:?} physical_weights={} logits_sha256={}",
            loaded.physical_device_bytes(),
            crate::eval::corpus::sha256_hex(&le_f32(&logits))
        );
        for ((name, weight), inputs) in roles(small).zip(&targets).zip(visits) {
            let head = name == HEAD;
            assert_eq!(
                inputs.len(),
                if head { 1 } else { weights.plan().loop_count },
                "{name}"
            );
            for (pass, x) in inputs.iter().enumerate() {
                assert_eq!(x.len(), weight.k() * if head { 1 } else { n });
                assert!(x.iter().all(|v| v.is_finite()));
                let label = format!("{case}-{pass}-{name}");
                save_rows(root.to_str().unwrap(), &label, one(x));
                hashes.insert(label, crate::eval::corpus::sha256_hex(&le_f32(x)));
            }
        }
    }
    std::fs::write(
        root.join("sha256.json"),
        serde_json::to_vec_pretty(&hashes).unwrap(),
    )
    .unwrap();
}

#[test]
#[ignore = "replay the same frozen SENSENOVA_PROBE_ROWS and SENSENOVA_GGUF on each device"]
fn replay_loop_projection_inputs() {
    replay(false);
}

#[test]
#[ignore = "replay true decode and small-batch captures against FP64"]
fn replay_loop_small_inputs() {
    replay(true);
}

fn replay(small: bool) {
    let (model, root) = paths();
    let manifest = root.join("sha256.json");
    require_local(&manifest, "capture hashes").unwrap();
    let hashes: BTreeMap<String, String> =
        serde_json::from_slice(&std::fs::read(manifest).unwrap()).unwrap();
    assert_eq!(
        hashes["checkpoint"],
        checkpoint_hash(&model),
        "wrong checkpoint"
    );
    let (ctx, loaded, weights, _) = open_rig("projection replay").expect("device and model");
    let stream = ctx.stream().unwrap();
    for (case, ids, pos) in windows(&model, small) {
        for name in roles(small) {
            let weight = native(&loaded, "replay", name).unwrap();
            let head = name == HEAD;
            let k = weight.k();
            let rows = if head { 1 } else { ids.len() - pos };
            for pass in 0..if head { 1 } else { weights.plan().loop_count } {
                let label = format!("{case}-{pass}-{name}");
                let path = root.join(format!("{label}.bin"));
                require_local(&path, "activation capture").unwrap();
                assert_eq!(
                    std::fs::metadata(&path).unwrap().len(),
                    (rows * k * 4) as u64
                );
                let bytes = std::fs::read(path).unwrap();
                assert_eq!(
                    hashes[&label],
                    crate::eval::corpus::sha256_hex(&bytes),
                    "wrong capture: {label}"
                );
                let x = le_f32_vec(&bytes);
                let sizes = [1, 8, 9, rows];
                let sizes = if small { one(&rows) } else { &sizes[..] };
                for &m in sizes {
                    measure_projection(
                        &ctx,
                        &stream,
                        weight,
                        &x[(rows - m) * k..],
                        name,
                        Some(&label),
                    );
                    if m == rows {
                        break;
                    }
                }
            }
        }
    }
}
