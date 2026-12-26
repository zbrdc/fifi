//! Stateful property tests comparing `family::prefix_index::TokenPrefixIndex` with a list oracle.

use std::cell::Cell;
use std::sync::Arc;
use std::time::Instant;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestRunner};

use crate::family::prefix_index::TokenPrefixIndex;
use crate::property::report::{DEFAULT_BOUNDED_CASES, PropertyRun};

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
        2 => (key_strategy(), 0u64..16).prop_map(|(k, v)| Op::Remove(k, v)),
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

#[test]
fn prefix_index_matches_reference_oracle_across_splits_and_removals() {
    let seed = 0x5052_4546_4958_5f31u64;
    let started = Instant::now();
    let mut runner = TestRunner::new(Config {
        cases: DEFAULT_BOUNDED_CASES,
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
                match op {
                    Op::Insert(key) => {
                        let val = next_val;
                        next_val += 1;
                        index.insert(Arc::from(key.clone()), val);
                        if let Some((_, vals)) = oracle.iter_mut().find(|(k, _)| *k == key) {
                            vals.push(val);
                        } else {
                            oracle.push((key, vec![val]));
                        }
                    }
                    Op::Remove(key, target) => {
                        let got = index.remove_matching(&key, |&v| v == target);
                        let expected = if let Some(pos) = oracle.iter().position(|(k, _)| *k == key)
                        {
                            let vals = &mut oracle[pos].1;
                            if let Some(vp) = vals.iter().position(|&v| v == target) {
                                let removed = vals.swap_remove(vp);
                                if vals.is_empty() {
                                    oracle.swap_remove(pos);
                                }
                                Some(removed)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        prop_assert_eq!(got, expected);
                    }
                    Op::Get(key) => {
                        let expected = oracle_entries_for(&oracle, &key).and_then(|v| v.first()).copied();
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
                        let mut expected: Vec<(usize, u64)> = oracle
                            .iter()
                            .filter(|(k, _)| k.len() <= limit && prompt.starts_with(k.as_slice()))
                            .flat_map(|(k, v)| v.iter().copied().map(move |val| (k.len(), val)))
                            .collect();
                        expected.sort_by_key(|a| std::cmp::Reverse(a.0));
                        let actual: Vec<(usize, u64)> = index
                            .collect_prefixes_descending(&prompt, max_len)
                            .into_iter()
                            .map(|(l, &v)| (l, v))
                            .collect();
                        prop_assert_eq!(actual.len(), expected.len());
                        for (len_a, len_e) in actual.iter().map(|x| x.0).zip(expected.iter().map(|x| x.0)) {
                            prop_assert_eq!(len_a, len_e);
                        }
                        for (len, val) in actual {
                            prop_assert!(expected.contains(&(len, val)));
                        }
                    }
                    Op::BestLcp(tokens, min_key_len, min_shared) => {
                        let target_positions = tokens.len() - 1;
                        let min_kl = min_key_len.max(2);
                        let best_score = oracle
                            .iter()
                            .filter(|(k, _)| k.len() >= min_kl)
                            .map(|(k, _)| {
                                let sp = common_prefix(&tokens, k)
                                    .min(target_positions.min(k.len() - 1));
                                (sp, k.len())
                            })
                            .filter(|&(sp, _)| sp >= min_shared)
                            .max();
                        let actual = index.best_lcp(&tokens, min_key_len, min_shared);
                        match (actual, best_score) {
                            (None, None) => {}
                            (Some((sp, kl, &val)), Some((exp_sp, exp_kl))) => {
                                prop_assert_eq!((sp, kl), (exp_sp, exp_kl));
                                let exists = oracle.iter().any(|(k, vals)| {
                                    k.len() == kl
                                        && common_prefix(&tokens, k)
                                            .min(target_positions.min(k.len() - 1))
                                            == sp
                                        && vals.last() == Some(&val)
                                });
                                prop_assert!(exists, "best_lcp returned value {val} not matching last() of an optimal key");
                            }
                            (a, e) => prop_assert!(false, "best_lcp mismatch: actual={a:?} expected_score={e:?}"),
                        }
                    }
                }
                let oracle_len: usize = oracle.iter().map(|(_, v)| v.len()).sum();
                prop_assert_eq!(index.len(), oracle_len);
                prop_assert_eq!(index.is_empty(), oracle_len == 0);
            }
            Ok(())
        })
        .expect("TokenPrefixIndex stateful property failed");
    PropertyRun::new(
        "prefix_index_reference_oracle",
        seed,
        DEFAULT_BOUNDED_CASES,
        started.elapsed(),
        vec![("ops", total_ops.get())],
    )
    .finish();
}
