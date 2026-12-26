//! Physical-device gates. No device or a missing checkpoint is a failure, not a skip.
use super::*;
use crate::family::step::loop_step::step::paired::open_pair;
use crate::family::step::recipe::Model;
use crate::family::step::spec_host::read_f32_rows;
use crate::kernels::cuda::record_device_test_passed;

fn kv_row(step: &LoopStep<'_>, pos: usize) -> Result<Vec<Vec<u8>>, EngError> {
    let mut planes = Vec::new();
    for (_, buf, start, bytes) in step.carried(pos + 1)?.into_iter().take(2) {
        let mut row = vec![0; bytes / (pos + 1)];
        buf.read_at(step.stream(), start + pos * row.len(), &mut row)?;
        planes.push(row);
    }
    assert_eq!(planes.len(), 2);
    Ok(planes)
}

fn run(name: &str, model: &MiniCPM5Model) -> Result<(), EngError> {
    assert!(device_present(name));
    let spec = MiniCPM5Spec {
        layers: 1,
        ..model.spec()
    };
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
            assert_eq!(trace.len(), 2);
            let logits = read_logits(&oracle, vocab);
            let kv = kv_row(&oracle, pos)?;
            let sums = LoopStep::decode_pair_traced(&mut ranks, &group.ring, &row, pos)?;
            assert_eq!(sums.len(), 1);
            for (i, step) in ranks.iter().enumerate() {
                let partial = &sums[0].partials[i];
                assert!(partial.iter().all(|x| x.is_finite()) && partial.iter().any(|&x| x != 0.0));
                parity("mixer", &sums[0].merged[i], &trace[0], EXACT_TOL);
                let core = step.core();
                let residual = read_f32_rows(step.stream(), &core.resid[core.cur.get()], h)?;
                parity("residual", &residual, &trace[1], EXACT_TOL);
                for (part, full) in kv_row(step, pos)?.iter().zip(&kv) {
                    assert_eq!(2 * part.len(), full.len());
                    assert_eq!(part, &full[i * part.len()..(i + 1) * part.len()]);
                }
                parity("logits", &read_logits(step, vocab), &logits, EXACT_TOL);
            }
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
    )
    .unwrap();
}

#[test]
#[ignore = "requires two physical CUDA devices under a GPU lease and MINICPM5_Q4_KM"]
fn two_gpu_minicpm5_published_block_matches_unsplit() {
    let file = std::env::var("MINICPM5_Q4_KM").unwrap();
    let model = open_minicpm5_15b_a2b5(Path::new(&file), Some(PUBLISHED_HEADER_SHA256)).unwrap();
    run("two_gpu_minicpm5_published_block_matches_unsplit", &model).unwrap();
}
