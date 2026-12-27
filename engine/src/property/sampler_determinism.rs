//! Property tests for `family::sampler::Sampler` determinism and greedy invariance.

use std::cell::Cell;
use std::time::Instant;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestRunner};

use crate::family::sampler::{Sampler, SamplingParams};
use crate::property::report::{PropertyRun, bounded_cases, seed_for};

fn logit_row_strategy(vocab: usize) -> impl Strategy<Value = Vec<f32>> {
    // Choose discrete vs continuous at row level so all-discrete rows yield frequent exact
    // (including cross-block) max-logit ties even at vocab >= 256.
    prop_oneof![
        1 => proptest::collection::vec((-4i8..=4i8).prop_map(f32::from), vocab),
        1 => proptest::collection::vec(-20.0f32..20.0f32, vocab),
    ]
}

fn draw_case_strategy() -> impl Strategy<Value = (f64, f64, u32, u64, u64, Vec<Vec<f32>>)> {
    let vocab_strat = prop_oneof![
        3 => 1usize..=48,
        1 => 256usize..=272, // Covers checked_block_argmax (GREEDY_BLOCK_SIZE = 256).
    ];
    (
        0.0f64..=2.0f64,
        0.05f64..=1.0f64,
        0u32..=16u32,
        any::<u64>(),
        any::<u64>(),
        vocab_strat,
        1usize..=4,
    )
        .prop_flat_map(|(temp, top_p, top_k, seed_a, seed_b, vocab, steps)| {
            let logits = proptest::collection::vec(logit_row_strategy(vocab), steps);
            (Just((temp, top_p, top_k, seed_a, seed_b)), logits)
        })
        .prop_map(|((temp, top_p, top_k, seed_a, seed_b), logits)| {
            (temp, top_p, top_k, seed_a, seed_b, logits)
        })
}

#[test]
fn sampler_same_inputs_and_seed_produce_identical_draws_and_greedy_ignores_seed() {
    let name = "sampler_determinism";
    let seed = seed_for(name);
    let cases = bounded_cases();
    let started = Instant::now();
    let mut runner = TestRunner::new(Config {
        cases,
        failure_persistence: None,
        rng_seed: RngSeed::Fixed(seed),
        ..Config::default()
    });
    let draws = Cell::new(0u64);
    runner
        .run(
            &draw_case_strategy(),
            |(temp, top_p, top_k, seed_a, seed_b, steps)| {
                let params =
                    SamplingParams::new(temp, top_p, top_k).expect("valid sampling params");
                let mut s1 = Sampler::new(params, seed_a);
                let mut s2 = Sampler::new(params, seed_a);
                let mut g1 = Sampler::new(SamplingParams::greedy(), seed_a);
                let mut g2 = Sampler::new(SamplingParams::greedy(), seed_b);
                let g1_init = g1.rng_state();
                let g2_init = g2.rng_state();

                for logits in &steps {
                    let t1 = s1.sample(logits).expect("sample s1");
                    let t2 = s2.sample(logits).expect("sample s2");
                    prop_assert_eq!(t1, t2);
                    prop_assert_eq!(s1.rng_state(), s2.rng_state());
                    prop_assert!((t1 as usize) < logits.len());

                    let gt1 = g1.sample(logits).expect("greedy g1");
                    let gt2 = g2.sample(logits).expect("greedy g2");
                    prop_assert_eq!(gt1, gt2);
                    prop_assert_eq!(g1.rng_state(), g1_init);
                    prop_assert_eq!(g2.rng_state(), g2_init);
                    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let first_max = logits
                        .iter()
                        .position(|&v| v == max_logit)
                        .expect("non-empty logits") as u32;
                    prop_assert_eq!(gt1, first_max);
                    draws.set(draws.get() + 1);
                }
                Ok(())
            },
        )
        .expect("Sampler determinism property failed");
    PropertyRun::new(
        name,
        seed,
        cases,
        started.elapsed(),
        vec![("draws", draws.get())],
    )
    .finish();
}
