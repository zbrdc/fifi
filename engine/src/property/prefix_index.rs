//! Stateful property tests comparing `family::prefix_index::TokenPrefixIndex` with a list oracle.

use std::cell::Cell;
use std::cmp::Reverse;
use std::sync::Arc;
use std::time::Instant;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestRunner};

use crate::family::prefix_index::TokenPrefixIndex;
use crate::property::report::{PropertyRun, bounded_cases, seed_for};

#[derive(Clone, Debug)]
enum Op {
    Insert(Vec<u32>),
    Remove(Vec<u32>, u64),
    Get(Vec<u32>),
    LongestPrefix(Vec<u32>, usize),
    CollectDescending(Vec<u32>, usize),
    BestLcp(Vec<u32>, usize, usize),
}

fn key_strategy() -> impl Strategy<Value = Vec<u32>> {
    // Small alphabet maximizes trie splits, shared prefixes, collapses, and slot reuse.
    proptest::collection::vec(0u32..3, 0..=8)
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        3 => key_strategy().prop_map(Op::Insert),
        2 => (key_strategy(), 0u64..48).prop_map(|(k, v)| Op::Remove(k, v)),
        2 => key_strategy().prop_map(Op::Get),
        2 => (key_strategy(), 0usize..=9).prop_map(|(k, m)| Op::LongestPrefix(k, m)),
        1 => (key_strategy(), 0usize..=9).prop_map(|(k, m)| Op::CollectDescending(k, m)),
        2 => (proptest::collection::vec(0u32..3, 2..=8), 2usize..=5, 0usize..=5)
            .prop_map(|(k, min_k, min_s)| Op::BestLcp(k, min_k, min_s)),
    ]
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn oracle_entries_for<'a>(
    entries: &'a [(Vec<u32>, Vec<u64>)],
    key: &[u32],
) -> Option<&'a Vec<u64>> {
    entries
        .iter()
        .find(|(k, _)| k.as_slice() == key)
        .map(|(_, v)| v)
}

fn oracle_remove(oracle: &mut Vec<(Vec<u32>, Vec<u64>)>, key: &[u32], target: u64) -> Option<u64> {
    let pos = oracle.iter().position(|(k, _)| k.as_slice() == key)?;
    let vals = &mut oracle[pos].1;
    let vp = vals.iter().position(|&v| v == target)?;
    let removed = vals.swap_remove(vp);
    if vals.is_empty() {
        oracle.swap_remove(pos);
    }
    Some(removed)
}

fn apply_op(
    index: &mut TokenPrefixIndex<u64>,
    oracle: &mut Vec<(Vec<u32>, Vec<u64>)>,
    next_val: &mut u64,
    op: Op,
) -> Result<(), TestCaseError> {
    match op {
        Op::Insert(key) => {
            let val = *next_val;
            *next_val += 1;
            index.insert(Arc::from(key.clone()), val);
            if let Some((_, vals)) = oracle.iter_mut().find(|(k, _)| *k == key) {
                vals.push(val);
            } else {
                oracle.push((key, vec![val]));
            }
        }
        Op::Remove(key, target) => {
            let got = index.remove_matching(&key, |&v| v == target);
            prop_assert_eq!(got, oracle_remove(oracle, &key, target));
        }
        Op::Get(key) => {
            let expected = oracle_entries_for(oracle, &key)
                .and_then(|v| v.first())
                .copied();
            prop_assert_eq!(index.get(&key).copied(), expected);
        }
        Op::LongestPrefix(prompt, max_len) => {
            let limit = prompt.len().min(max_len);
            let expected = oracle
                .iter()
                .filter(|(k, _)| k.len() <= limit && prompt.starts_with(k.as_slice()))
                .max_by_key(|(k, _)| k.len())
                .and_then(|(k, v)| v.first().copied().map(|val| (k.len(), val)));
            prop_assert_eq!(
                index.longest_prefix(&prompt, max_len).map(|(l, &v)| (l, v)),
                expected
            );
        }
        Op::CollectDescending(prompt, max_len) => {
            let limit = prompt.len().min(max_len);
            let mut expected: Vec<(Reverse<usize>, u64)> = oracle
                .iter()
                .filter(|(k, _)| k.len() <= limit && prompt.starts_with(k.as_slice()))
                .flat_map(|(k, v)| v.iter().copied().map(move |val| (Reverse(k.len()), val)))
                .collect();
            let mut actual: Vec<(Reverse<usize>, u64)> = index
                .collect_prefixes_descending(&prompt, max_len)
                .into_iter()
                .map(|(l, &v)| (Reverse(l), v))
                .collect();
            for pair in actual.windows(2) {
                prop_assert!(pair[0].0.0 >= pair[1].0.0);
            }
            expected.sort_unstable();
            actual.sort_unstable();
            prop_assert_eq!(actual, expected);
        }
        Op::BestLcp(tokens, min_key_len, min_shared) => {
            let target_positions = tokens.len() - 1;
            let min_kl = min_key_len.max(2);
            let best_score = oracle
                .iter()
                .filter(|(k, _)| k.len() >= min_kl)
                .map(|(k, _)| {
                    let sp = common_prefix(&tokens, k).min(target_positions.min(k.len() - 1));
                    (sp, k.len())
                })
                .filter(|&(sp, _)| sp >= min_shared)
                .max();
            match (index.best_lcp(&tokens, min_key_len, min_shared), best_score) {
                (None, None) => {}
                (Some((sp, kl, &val)), Some((exp_sp, exp_kl))) => {
                    prop_assert_eq!((sp, kl), (exp_sp, exp_kl));
                    let exists = oracle.iter().any(|(k, vals)| {
                        k.len() == kl
                            && common_prefix(&tokens, k).min(target_positions.min(k.len() - 1))
                                == sp
                            && vals.last() == Some(&val)
                    });
                    prop_assert!(
                        exists,
                        "best_lcp returned value {val} not matching last() of an optimal key"
                    );
                }
                (a, e) => prop_assert!(
                    false,
                    "best_lcp mismatch: actual={a:?} expected_score={e:?}"
                ),
            }
        }
    }
    let oracle_len: usize = oracle.iter().map(|(_, v)| v.len()).sum();
    prop_assert_eq!(index.len(), oracle_len);
    prop_assert_eq!(index.is_empty(), oracle_len == 0);
    Ok(())
}

#[test]
fn prefix_index_matches_reference_oracle_across_splits_and_removals() {
    let name = "prefix_index_reference_oracle";
    let seed = seed_for(name);
    let cases = bounded_cases();
    let started = Instant::now();
    let mut runner = TestRunner::new(Config {
        cases,
        failure_persistence: None,
        rng_seed: RngSeed::Fixed(seed),
        ..Config::default()
    });
    let total_ops = Cell::new(0u64);
    runner
        .run(&proptest::collection::vec(op_strategy(), 1..48), |ops| {
            let mut index = TokenPrefixIndex::<u64>::new();
            let mut oracle: Vec<(Vec<u32>, Vec<u64>)> = Vec::new();
            let mut next_val = 0u64;
            for op in ops {
                total_ops.set(total_ops.get() + 1);
                apply_op(&mut index, &mut oracle, &mut next_val, op)?;
            }
            Ok(())
        })
        .expect("TokenPrefixIndex stateful property failed");
    PropertyRun::new(
        name,
        seed,
        cases,
        started.elapsed(),
        vec![("ops", total_ops.get())],
    )
    .finish();
}
