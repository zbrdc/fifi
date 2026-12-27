//! Physical attention sharding through the repeated trunk. DeltaNet, mHC,
//! dense FFNs and the output head run in full on each rank.
use super::PROMPT as SMOKE_TOKENS;
use super::*;
use crate::family::step::loop_step::step::{StepSpec, paired::open_pair};
use crate::family::step::trunk_recipe::Streams;
use crate::kernels::cuda::record_device_test_passed;
use std::collections::BTreeSet;

fn parity(stage: &str, row: &[f32], expected: &[f32]) {
    assert_eq!(row.len(), expected.len());
    let scale = worst_abs(expected);
    let diff = max_abs_diff(row, expected);
    assert!(
        scale.is_finite() && scale > 0.0 && diff <= 1e-2 * scale,
        "{stage} diff={diff} scale={scale}"
    );
}

#[test]
#[ignore = "requires two physical CUDA devices under a GPU lease and SENSENOVA_GGUF"]
fn two_gpu_sensenova_repeated_visits_match_unsplit() -> Result<(), EngError> {
    const NAME: &str = "two_gpu_sensenova_repeated_visits_match_unsplit";
    assert!(device_present(NAME));
    let (file, host) = open_host().expect("set SENSENOVA_GGUF");
    let mut model = looped(
        host.shape(),
        host.plan().visits(),
        host.rope(),
        crate::family::kv_format::policy::CheckpointIdentity::fixture(),
    );
    let routing = host.plan().routing();
    let visits = &model.visits;
    let attentions: Vec<_> = visits
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.recurrent)
        .map(|(i, _)| i)
        .collect();
    assert!(!attentions.is_empty() && attentions.len() < visits.len());
    assert!(
        visits
            .iter()
            .any(|v| matches!(v.streams, Streams::Two { .. }))
    );
    assert!(
        visits
            .iter()
            .map(|v| v.block)
            .collect::<BTreeSet<_>>()
            .len()
            < visits.len()
    );
    let h = model.shape.hidden;
    let group = open_pair(model.family, h)?;
    let ctx: Vec<_> = group.contexts.into_iter().map(Rc::new).collect();
    let input = host
        .projector()
        .rows(host.token_embd(), &SMOKE_TOKENS[..8])?;
    assert_eq!(input.len(), 8 * h);
    // Drop the reference load before the shards: one model per device.
    let mut oracle = Vec::new();
    {
        let whole = crate::family::step::loop_step::serve::load_model(&ctx[0], &file, &model)?;
        let mut step = open_card(&ctx[0], &whole, &host, CACHE_ROWS);
        step.set_exact(true);
        for request in input.chunks_exact(4 * h) {
            step.reset()?;
            for (pos, row) in request.chunks_exact(h).enumerate() {
                let mut trace = Vec::new();
                step.decode_traced(row, pos, &mut trace)?;
                assert_eq!(step.rank_status()?, 0);
                assert_eq!(trace.len(), 2 * visits.len());
                oracle.push((trace, drain_row(&ctx[0], &step)));
            }
        }
    }
    let desc = StepSpec::trunk(&model, routing, false)?;
    let shards = [
        desc.load_rank(&ctx[0], &file, 0)?,
        desc.load_rank(&ctx[1], &file, 1)?,
    ];
    model.shape.heads_q /= 2;
    model.shape.heads_kv /= 2;
    let open = |i: usize| {
        LoopStep::open_model_with_kv(
            ctx[i].clone(),
            &shards[i],
            &model,
            routing,
            CACHE_ROWS,
            false,
        )
    };
    let mut ranks = [open(0)?, open(1)?];
    assert_eq!(oracle.len(), 8);
    for (request, expected) in input.chunks_exact(4 * h).zip(oracle.as_chunks::<4>().0) {
        for step in &mut ranks {
            step.set_exact(true);
            step.reset()?;
        }
        group
            .ring
            .reset(&ctx, &ranks.each_ref().map(LoopStep::stream))?;
        for (pos, row) in request.chunks_exact(h).enumerate() {
            let (trace, logits) = &expected[pos];
            let sums = LoopStep::decode_pair_traced(&mut ranks, &group.ring, row, pos)?;
            assert_eq!(sums.len(), attentions.len());
            for (sum, &visit) in sums.iter().zip(&attentions) {
                for merged in &sum.merged {
                    parity(&format!("visit {visit}"), merged, &trace[2 * visit]);
                }
            }
            for (i, rank) in ranks.iter().enumerate() {
                let actual = drain_row(&ctx[i], rank);
                parity("logits", &actual, logits);
                assert_eq!(argmax(&actual), argmax(logits));
            }
        }
    }
    record_device_test_passed(NAME);
    Ok(())
}
