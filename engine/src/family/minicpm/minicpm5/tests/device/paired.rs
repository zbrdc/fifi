//! A dense or routed prefix, with only attention sharded. Both paths cut the same source
//! tensors; generating fresh weights per rank would not exercise the split.

use super::*;
use crate::family::minicpm::minicpm5::cuda::minicpm5_step_spec;
use crate::kernels::cuda::plan::{assemble_slice, plan_slice_rows};

mod physical;

fn pair_spec() -> MiniCPM5Spec {
    MiniCPM5Spec {
        layers: 1,
        heads: 32,
        kv_heads: 2,
        ..device_spec()
    }
}

fn fixture(dir: &Path) -> MiniCPM5Model {
    let spec = pair_spec();
    let path = dir.join("full.gguf");
    std::fs::write(&path, mild_file(spec)).unwrap();
    open_with_spec(&path, None, spec).unwrap()
}

fn local(spec: MiniCPM5Spec) -> MiniCPM5Spec {
    assert_eq!((spec.leading_dense, spec.kv_heads), (1, 2));
    MiniCPM5Spec {
        heads: spec.heads / 2,
        kv_heads: 1,
        ..spec
    }
}

fn parity(stage: &str, actual: &[f32], expected: &[f32], tol: f32) {
    assert!(
        expected.iter().all(|x| x.is_finite()),
        "{stage}: bad oracle"
    );
    let (diff, at) = gap(actual, expected);
    assert!(diff <= tol, "{stage}: diff {diff} at {at}, tolerance {tol}");
}

#[test]
fn paired_upload_cuts_each_physical_gate_once() {
    use crate::family::step::recipe::{Mixer, Scoring};
    let spec = pair_spec();
    let mut desc = minicpm5_step_spec(spec, false, false).unwrap();
    desc.layers
        .extend(crate::family::minicpm::minicpm5::recipe::layers(spec));
    let (separate, fuses) = desc.paired_upload(1).unwrap();
    assert_eq!(fuses.len(), 1);
    assert_eq!(separate.slices.len(), 5);
    let query = |plan: &crate::family::project::cuda::CardUploadPlan| {
        let (_, cut) = plan
            .slices
            .iter()
            .find(|(n, _)| *n == fuses[0].query)
            .unwrap();
        cut.rows[0].clone()
    };
    let q = query(&separate);
    assert_eq!(q, spec.q_width() / 2..spec.q_width());
    for i in 0..2 {
        let Mixer::Attend {
            scoring: Scoring::Rotary { gate, .. },
            ..
        } = &mut desc.layers[i].mixer
        else {
            panic!("expected rotary attention")
        };
        *gate = None;
        if i == 0 {
            assert!(desc.paired_upload(1).is_err());
        }
    }
    let (merged, pairs) = desc.paired_upload(1).unwrap();
    assert!(pairs.is_empty());
    assert_eq!(merged.slices.len(), 4);
    assert_eq!(query(&merged), 2 * q.start..2 * q.end);
    assert!(desc.paired_upload(2).is_err());
    desc.shape.heads_kv = 1;
    assert!(desc.paired_upload(0).is_err());
}

#[test]
fn paired_upload_replicates_expert_stacks_and_requires_router_geometry() {
    let spec = MiniCPM5Spec {
        layers: 2,
        ..pair_spec()
    };
    let mut desc = minicpm5_step_spec(spec, false, false).unwrap();
    let (plan, _) = desc.paired_upload(0).unwrap();
    assert_eq!(plan.host_expert_bytes, 0);
    for name in desc.layers[1]
        .tensors()
        .iter()
        .filter(|n| !n.contains("attn"))
    {
        assert!(plan.names.contains(name));
        assert!(!plan.slices.iter().any(|(cut, _)| cut == name));
    }
    assert!(plan.names.iter().any(|n| n == "blk.1.ffn_down_exps.weight"));
    desc.experts = None;
    assert!(desc.paired_upload(0).is_err());
    desc.experts = Some((2, 3));
    assert!(desc.paired_upload(0).is_err());
}

#[test]
fn host_attention_shards_sum_to_the_unsplit_projection() {
    let dir = tempfile::tempdir().unwrap();
    let full = fixture(dir.path());
    let desc = minicpm5_step_spec(full.spec(), false, false).unwrap();
    let spec = local(full.spec());
    let tokens = [7, 29, 3, 7];
    let oracle = run_reference(&full, &tokens, None);
    let expected = reference_stage(&oracle, "l0.attn_proj");
    let mut sum = vec![0.0; expected.len()];
    for rank in 0..2 {
        let (upload, _) = desc.paired_upload(rank).unwrap();
        let (_, slices) = upload.refs();
        let bytes = gguf_file_with(&metadata(spec), &file_tensors(spec), |t, dst| {
            let (ty, bytes) = full.read_raw(&t.name).unwrap();
            if let Some((name, cut)) = slices.iter().find(|(name, _)| *name == t.name) {
                let dims = full.header().tensor(name).unwrap().dims();
                let plan = plan_slice_rows(name, ty, dims, cut.cols.clone(), &cut.rows).unwrap();
                assert_eq!(plan.dims, t.dims);
                dst.copy_from_slice(&assemble_slice(&bytes, &plan).unwrap());
            } else {
                dst.copy_from_slice(&bytes);
            }
        });
        let path = dir.path().join(format!("rank-{rank}.gguf"));
        std::fs::write(&path, bytes).unwrap();
        let member = open_with_spec(&path, None, spec).unwrap();
        let stages = run_reference(&member, &tokens, None);
        let partial = reference_stage(&stages, "l0.attn_proj");
        assert_eq!(partial.len(), sum.len());
        assert!(partial.iter().any(|&x| x != 0.0));
        for (total, value) in sum.iter_mut().zip(partial) {
            *total += value;
        }
    }
    parity("summed O", &sum, expected, 1e-5);
}
