//! Pure-host property tests for `family::step::cow_kv` prefix sharing and pool sizing invariants.
//!
//! GPU physical-block `GpuKvBlockPool::fork_sequence` mutation isolation remains covered by the
//! `native-cuda` device tests because slab allocation requires a CUDA device context.

use std::cell::Cell;
use std::time::Instant;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestRunner};

use crate::family::step::cow_kv::{
    COW_KV_BLOCK_TOKENS, CowBlockAccounting, common_shared_prefix_blocks_from_tables,
    plan_cow_pool_blocks_with_reserved,
};
use crate::property::report::{PropertyRun, bounded_cases, seed_for};

#[test]
fn cow_shared_prefix_is_invariant_to_suffix_writes_and_zero_blocks_stop_prefix() {
    let name = "cow_shared_prefix_isolation";
    let seed = seed_for(name);
    let cases = bounded_cases();
    let started = Instant::now();
    let mut runner = TestRunner::new(Config {
        cases,
        failure_persistence: None,
        rng_seed: RngSeed::Fixed(seed),
        ..Config::default()
    });
    let strat = (
        proptest::collection::vec(1u32..64, 0..=8),
        proptest::collection::vec(0u32..64, 0..=6),
        proptest::collection::vec(0u32..64, 0..=6),
        proptest::collection::vec(0u32..64, 0..=6),
        0usize..=10,
        0usize..=10,
        0usize..=10,
        0usize..COW_KV_BLOCK_TOKENS,
        0usize..COW_KV_BLOCK_TOKENS,
        0usize..COW_KV_BLOCK_TOKENS,
    );
    let checks = Cell::new(0u64);
    runner
        .run(
            &strat,
            |(
                shared,
                mut suffix_a,
                mut suffix_b,
                mut suffix_c,
                extra_a,
                extra_b,
                extra_c,
                rem_a,
                rem_b,
                rem_c,
            )| {
                let shared_len = shared.len();
                let mut bt_a = shared.clone();
                bt_a.append(&mut suffix_a);
                let mut bt_b = shared.clone();
                bt_b.append(&mut suffix_b);
                let mut bt_c = shared.clone();
                bt_c.append(&mut suffix_c);
                let pos_a = (shared_len + extra_a)
                    .saturating_mul(COW_KV_BLOCK_TOKENS)
                    .saturating_add(rem_a);
                let pos_b = (shared_len + extra_b)
                    .saturating_mul(COW_KV_BLOCK_TOKENS)
                    .saturating_add(rem_b);
                let pos_c = (shared_len + extra_c)
                    .saturating_mul(COW_KV_BLOCK_TOKENS)
                    .saturating_add(rem_c);

                // Arities < 2 always return 0 shared prefix blocks.
                prop_assert_eq!(common_shared_prefix_blocks_from_tables(&[]), 0);
                prop_assert_eq!(
                    common_shared_prefix_blocks_from_tables(&[(&bt_a, pos_a)]),
                    0
                );

                let before_2 =
                    common_shared_prefix_blocks_from_tables(&[(&bt_a, pos_a), (&bt_b, pos_b)]);
                let before_3 = common_shared_prefix_blocks_from_tables(&[
                    (&bt_a, pos_a),
                    (&bt_b, pos_b),
                    (&bt_c, pos_c),
                ]);
                let min_full_2 = (pos_a / COW_KV_BLOCK_TOKENS)
                    .min(bt_a.len())
                    .min((pos_b / COW_KV_BLOCK_TOKENS).min(bt_b.len()));
                let min_full_3 = min_full_2.min((pos_c / COW_KV_BLOCK_TOKENS).min(bt_c.len()));
                prop_assert!(before_2 <= min_full_2);
                prop_assert!(before_2 >= shared_len.min(min_full_2));
                prop_assert!(before_3 <= before_2);
                prop_assert!(before_3 >= shared_len.min(min_full_3));

                // Mutating suffix block `shared_len` on sequence A leaves the shared prefix unchanged.
                if bt_a.len() > shared_len {
                    let mut mutated_a = bt_a.clone();
                    mutated_a[shared_len] = mutated_a[shared_len].wrapping_add(1).max(1);
                    let after = common_shared_prefix_blocks_from_tables(&[
                        (&mutated_a, pos_a),
                        (&bt_b, pos_b),
                    ]);
                    prop_assert_eq!(after.min(shared_len), before_2.min(shared_len));
                }
                // A NULL block (0) at index 0 always stops shared-prefix detection.
                if !bt_a.is_empty() {
                    let mut zeroed = bt_a.clone();
                    zeroed[0] = 0;
                    prop_assert_eq!(
                        common_shared_prefix_blocks_from_tables(&[
                            (&zeroed, pos_a),
                            (&bt_b, pos_b)
                        ]),
                        0
                    );
                }
                // An interior NULL block on table A or C stops shared-prefix detection at that index.
                if shared_len >= 2 {
                    let mid = shared_len / 2;
                    let mut interior_zero = bt_a.clone();
                    interior_zero[mid] = 0;
                    let got = common_shared_prefix_blocks_from_tables(&[
                        (&interior_zero, pos_a),
                        (&bt_b, pos_b),
                    ]);
                    prop_assert_eq!(got, mid.min(min_full_2));
                    let mut interior_zero_c = bt_c.clone();
                    interior_zero_c[mid] = 0;
                    let got_3 = common_shared_prefix_blocks_from_tables(&[
                        (&bt_a, pos_a),
                        (&bt_b, pos_b),
                        (&interior_zero_c, pos_c),
                    ]);
                    prop_assert_eq!(got_3, mid.min(min_full_3));
                }
                checks.set(checks.get() + 1);
                Ok(())
            },
        )
        .expect("cow shared-prefix property failed");
    PropertyRun::new(
        name,
        seed,
        cases,
        started.elapsed(),
        vec![("checks", checks.get())],
    )
    .finish();
}

#[test]
fn cow_pool_sizing_and_admission_never_exceed_budget_or_logical_ceiling() {
    let name = "cow_pool_budget_and_admission";
    let seed = seed_for(name);
    let cases = bounded_cases();
    let started = Instant::now();
    let mut runner = TestRunner::new(Config {
        cases,
        failure_persistence: None,
        rng_seed: RngSeed::Fixed(seed),
        ..Config::default()
    });
    let strat = (
        0u64..(16 * 1024 * 1024 * 1024),
        0u64..(4 * 1024 * 1024 * 1024),
        0u64..(512 * 1024 * 1024),
        0usize..=16,
        0usize..=32_768,
        0usize..=(64 * 1024 * 1024),
        0usize..=32,
        0usize..=64,
        0usize..=64,
        0usize..=16,
    );
    let checks = Cell::new(0u64);
    runner
        .run(
            &strat,
            |(
                free_bytes,
                keep_free,
                delta_per_session,
                sessions,
                ceiling_cells,
                bytes_per_block,
                reserved_blocks,
                in_use,
                extra,
                transient,
            )| {
                let total = plan_cow_pool_blocks_with_reserved(
                    free_bytes,
                    keep_free,
                    delta_per_session,
                    sessions,
                    ceiling_cells,
                    bytes_per_block,
                    reserved_blocks,
                );
                let s = sessions.max(1);
                let avail = free_bytes.saturating_sub(
                    keep_free.saturating_add(delta_per_session.saturating_mul(s as u64)),
                );
                let min_blocks = 2usize.saturating_add(reserved_blocks);
                if total == 0 {
                    let cannot_afford = bytes_per_block == 0
                        || (avail / bytes_per_block as u64) < min_blocks as u64;
                    prop_assert!(ceiling_cells == 0 || cannot_afford);
                } else {
                    prop_assert!(ceiling_cells > 0);
                    prop_assert!(bytes_per_block > 0);
                    let max_blocks = ceiling_cells.div_ceil(COW_KV_BLOCK_TOKENS).max(1);
                    let logical_cap = s
                        .saturating_mul(max_blocks)
                        .saturating_add(1)
                        .saturating_add(reserved_blocks);
                    prop_assert!(total <= logical_cap);
                    prop_assert!(total >= min_blocks);
                    prop_assert!((total as u128) * (bytes_per_block as u128) <= avail as u128);
                }

                let usable = total.saturating_sub(1);
                let base_acct = CowBlockAccounting {
                    total_blocks: total,
                    usable_blocks: usable,
                    logical_committed_blocks: in_use.saturating_add(extra),
                    physical_in_use_blocks: in_use,
                    reserved_private_blocks: 0,
                    cow_transient_peak_blocks: transient,
                    bytes_per_block,
                };
                // Monotonicity: larger mutation requests never become admissible once rejected.
                let admit_now = base_acct.can_admit_cow_mutation(extra);
                let admit_more = base_acct.can_admit_cow_mutation(extra.saturating_add(1));
                prop_assert!(!(admit_more && !admit_now));
                // Exact boundary: fitting precisely `usable_blocks` succeeds; one more fails.
                if usable >= transient {
                    let room = usable - transient;
                    let boundary_acct = CowBlockAccounting {
                        physical_in_use_blocks: room,
                        ..base_acct
                    };
                    prop_assert!(boundary_acct.can_admit_cow_mutation(0));
                    prop_assert!(!boundary_acct.can_admit_cow_mutation(1));
                }
                // Sharing invariant: extra logical copies over physical blocks increase savings by exact bytes_per_block.
                let no_share = CowBlockAccounting {
                    logical_committed_blocks: in_use,
                    ..base_acct
                };
                prop_assert_eq!(no_share.deduplicated_blocks(), 0);
                prop_assert_eq!(no_share.physical_vram_saved_bytes(), 0);
                let one_shared = CowBlockAccounting {
                    logical_committed_blocks: in_use.saturating_add(1),
                    ..base_acct
                };
                if in_use < usize::MAX {
                    prop_assert_eq!(one_shared.deduplicated_blocks(), 1);
                    prop_assert_eq!(
                        one_shared.physical_vram_saved_bytes(),
                        bytes_per_block as u64
                    );
                }
                checks.set(checks.get() + 1);
                Ok(())
            },
        )
        .expect("cow pool sizing and admission property failed");
    PropertyRun::new(
        name,
        seed,
        cases,
        started.elapsed(),
        vec![("checks", checks.get())],
    )
    .finish();
}
