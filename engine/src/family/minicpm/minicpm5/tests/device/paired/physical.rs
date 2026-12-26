//! Physical-device gates. No device or a missing checkpoint is a failure, not a skip.
use super::*;
use crate::family::step::loop_step::step::paired::open_pair;
use crate::family::step::recipe::Model;
use crate::family::step::spec_host::read_f32_rows;
use crate::kernels::cuda::record_device_test_passed;

fn kv_row(step: &LoopStep<'_>, pos: usize) -> Result<Vec<Vec<u8>>, EngError> {
    let mut planes = Vec::new();
    for (_, buf, start, bytes) in step
        .carried(pos + 1)?
        .into_iter()
        .take(2 * step.visit_count())
    {
        let mut row = vec![0; bytes / (pos + 1)];
        buf.read_at(step.stream(), start + pos * row.len(), &mut row)?;
        planes.push(row);
    }
    assert_eq!(planes.len(), 2 * step.visit_count());
    Ok(planes)
}

fn f16_row(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| half::f16::from_le_bytes(b).to_f32())
        .collect()
}

fn run(name: &str, model: &MiniCPM5Model, layers: usize) -> Result<(), EngError> {
    assert!(device_present(name));
    let spec = MiniCPM5Spec {
        layers,
        ..model.spec()
    };
    assert!(layers <= model.spec().layers);
    let (h, vocab) = (spec.hidden as usize, spec.vocab as usize);
    let group = open_pair("minicpm5", h)?;
    let contexts: Vec<_> = group.contexts.into_iter().map(Rc::new).collect();
    let file = &model.weights;
    let whole = load_device_weights(&contexts[0], file, spec);
    let mut oracle = open_minicpm5_model(contexts[0].clone(), &whole, spec, 8, false, 16)?;
    oracle.set_exact(true);
    let desc = minicpm5_step_spec(spec, false, false)?;
    let load = |rank: usize| desc.load_rank(&contexts[rank], file, rank);
    let weights = [load(0)?, load(1)?];
    let open =
        |i: usize| open_minicpm5_model(contexts[i].clone(), &weights[i], local(spec), 8, false, 16);
    let mut ranks = [open(0)?, open(1)?];
    for rank in &mut ranks {
        rank.set_exact(true);
    }
    let emb = model.header().tensor("token_embd.weight").unwrap();
    let row_bytes = emb.byte_len() / spec.vocab;
    let mut bytes = vec![0; row_bytes as usize];
    for sequence in [[7, 29, 3, 7], [3, 7, 29, 3]] {
        oracle.reset()?;
        for rank in &mut ranks {
            rank.reset()?;
        }
        group
            .ring
            .reset(&contexts, &ranks.each_ref().map(LoopStep::stream))?;
        for (pos, token) in sequence.into_iter().enumerate() {
            file.read_range(emb.name(), token * row_bytes, &mut bytes)?;
            let row = dequantize(emb.ggml_type(), &bytes)?;
            let mut trace = Vec::new();
            oracle.decode_traced(&row, pos, &mut trace)?;
            assert_eq!(oracle.rank_status()?, 0);
            oracle.take_router_fault()?;
            assert_eq!(trace.len(), 2 * layers);
            let logits = read_logits(&oracle, vocab);
            let kv = kv_row(&oracle, pos)?;
            let sums = LoopStep::decode_pair_traced(&mut ranks, &group.ring, &row, pos)?;
            assert_eq!(sums.len(), layers);
            for (i, step) in ranks.iter().enumerate() {
                for (visit, sum) in sums.iter().enumerate() {
                    let partial = &sum.partials[i];
                    assert!(
                        partial.iter().all(|x| x.is_finite()) && partial.iter().any(|&x| x != 0.0)
                    );
                    parity("mixer", &sum.merged[i], &trace[2 * visit], EXACT_TOL);
                }
                let core = step.core();
                let residual = read_f32_rows(step.stream(), &core.resid[core.cur.get()], h)?;
                parity("residual", &residual, trace.last().unwrap(), EXACT_TOL);
                for (plane, (part, full)) in kv_row(step, pos)?.iter().zip(&kv).enumerate() {
                    assert_eq!(2 * part.len(), full.len());
                    let expected = &full[i * part.len()..(i + 1) * part.len()];
                    if plane < 2 {
                        assert_eq!(part, expected);
                    } else {
                        // Later K/V consume a residual rounded by the previous all-reduce.
                        parity("KV", &f16_row(part), &f16_row(expected), EXACT_TOL);
                    }
                }
                parity("logits", &read_logits(step, vocab), &logits, EXACT_TOL);
            }
        }
        if spec.moe(layers - 1) {
            let row = dequantize(emb.ggml_type(), &bytes)?;
            LoopStep::check_paired_router_faults(&mut ranks, &group.ring, &row, sequence.len())?;
        }
    }
    record_device_test_passed(name);
    Ok(())
}

#[test]
#[ignore = "requires two physical CUDA devices under a GPU lease"]
fn two_gpu_minicpm5_loop_step_matches_unsplit_dense_block() {
    let dir = tempfile::tempdir().unwrap();
    run(
        "two_gpu_minicpm5_loop_step_matches_unsplit_dense_block",
        &fixture(dir.path()),
        1,
    )
    .unwrap();
}

#[test]
#[ignore = "requires two physical CUDA devices under a GPU lease and MINICPM5_Q4_KM"]
fn two_gpu_minicpm5_published_block_matches_unsplit() {
    let file = std::env::var("MINICPM5_Q4_KM").unwrap();
    let model = open_minicpm5_15b_a2b5(Path::new(&file), Some(PUBLISHED_HEADER_SHA256)).unwrap();
    run(
        "two_gpu_minicpm5_published_block_matches_unsplit",
        &model,
        1,
    )
    .unwrap();
}

#[test]
#[ignore = "requires two physical CUDA devices under a GPU lease and MINICPM5_Q4_KM"]
fn two_gpu_minicpm5_replicated_experts_match_unsplit() -> Result<(), EngError> {
    let file = std::env::var("MINICPM5_Q4_KM").unwrap();
    let model = open_minicpm5_15b_a2b5(Path::new(&file), Some(PUBLISHED_HEADER_SHA256))?;
    let layers = model.spec().leading_dense + 1;
    assert!(model.spec().moe(layers - 1));
    run(
        "two_gpu_minicpm5_replicated_experts_match_unsplit",
        &model,
        layers,
    )
}
