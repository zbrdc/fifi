//! One dense block, with only attention sharded. Both paths cut the same source
//! tensors; generating fresh weights per rank would not exercise the split.

use super::*;
use crate::family::mem::tp_placement::AttentionGeometry;
use crate::family::project::cuda::SliceSpec;
use crate::kernels::cuda::plan::{assemble_slice, plan_slice_rows};

mod physical;

fn fixture(dir: &Path) -> MiniCPM5Model {
    let spec = MiniCPM5Spec {
        layers: 1,
        heads: 32,
        kv_heads: 2,
        ..device_spec()
    };
    let path = dir.join("full.gguf");
    std::fs::write(&path, mild_file(spec)).unwrap();
    open_with_spec(&path, None, spec).unwrap()
}

fn local(spec: MiniCPM5Spec) -> MiniCPM5Spec {
    assert_eq!((spec.layers, spec.leading_dense, spec.kv_heads), (1, 1, 2));
    MiniCPM5Spec {
        heads: spec.heads / 2,
        kv_heads: 1,
        ..spec
    }
}

fn cuts(spec: MiniCPM5Spec, rank: usize) -> [(&'static str, SliceSpec); 5] {
    let geometry = AttentionGeometry::new(
        spec.heads as usize,
        spec.kv_heads as usize,
        spec.head_dim as usize,
    )
    .unwrap();
    let width = local(spec).heads as usize;
    let (q, kv) = geometry
        .projection_ranges(rank * width..(rank + 1) * width)
        .unwrap();
    let q = q.start as u64..q.end as u64;
    let kv = kv.start as u64..kv.end as u64;
    let cut = |cols, rows| SliceSpec {
        cols,
        rows: std::iter::once(rows).collect(),
    };
    let hidden = 0..spec.hidden;
    [
        ("blk.0.attn_q.weight", cut(hidden.clone(), q.clone())),
        ("blk.0.attn_gate.weight", cut(hidden.clone(), q.clone())),
        ("blk.0.attn_k.weight", cut(hidden.clone(), kv.clone())),
        ("blk.0.attn_v.weight", cut(hidden.clone(), kv)),
        ("blk.0.attn_output.weight", cut(q, hidden)),
    ]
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
fn host_attention_shards_sum_to_the_unsplit_projection() {
    let dir = tempfile::tempdir().unwrap();
    let full = fixture(dir.path());
    let spec = local(full.spec());
    let tokens = [7, 29, 3, 7];
    let oracle = run_reference(&full, &tokens, None);
    let expected = reference_stage(&oracle, "l0.attn_proj");
    let mut sum = vec![0.0; expected.len()];
    for rank in 0..2 {
        let slices = cuts(full.spec(), rank);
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
