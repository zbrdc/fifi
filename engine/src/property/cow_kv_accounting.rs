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
use crate::property::report::{DEFAULT_BOUNDED_CASES, PropertyRun};

#[test]
fn cow_shared_prefix_is_invariant_to_suffix_writes_and_zero_blocks_stop_prefix() {
    let seed = 0x434f_5750_5245_4658u64;
    let started = Instant::now();
    let mut runner = TestRunner::new(Config {
        cases: DEFAULT_BOUNDED_CASES,
        failure_persistence: None,
        rng_seed: RngSeed::Fixed(seed),
        ..Config::default()
    });
    let strat = (
        proptest::collection::vec(1u32..64, 0..=8),
        proptest::collection::vec(0u32..64, 0..=6),
        proptest::collection::vec(0u32..64, 0..=6),
        0usize..=10,
        0usize..=10,
    );
    let checks = Cell::new(0u64);
    runner
        .run(
            &strat,
            |(shared, mut suffix_a, mut suffix_b, extra_a, extra_b)| {
                let shared_len = shared.len();
                let mut bt_a = shared.clone();
                bt_a.append(&mut suffix_a);
                let mut bt_b = shared.clone();
                bt_b.append(&mut suffix_b);
                let pos_a = (shared_len + extra_a).saturating_mul(COW_KV_BLOCK_TOKENS);
                let pos_b = (shared_len + extra_b).saturating_mul(COW_KV_BLOCK_TOKENS);

                let before =
                    common_shared_prefix_blocks_from_tables(&[(&bt_a, pos_a), (&bt_b, pos_b)]);
                let min_full = (pos_a / COW_KV_BLOCK_TOKENS)
                    .min(bt_a.len())
                    .min((pos_b / COW_KV_BLOCK_TOKENS).min(bt_b.len()));
                prop_assert!(before <= min_full);
                prop_assert!(before >= shared_len.min(min_full));

                // Mutating suffix block `shared_len` on sequence A must leave the shared prefix unchanged.
                if bt_a.len() > shared_len {
                    let mut mutated_a = bt_a.clone();
                    mutated_a[shared_len] = mutated_a[shared_len].wrapping_add(1).max(1);
                    let after = common_shared_prefix_blocks_from_tables(&[
                        (&mutated_a, pos_a),
                        (&bt_b, pos_b),
                    ]);
                    prop_assert_eq!(after.min(shared_len), before.min(shared_len));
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
                checks.set(checks.get() + 1);
                Ok(())
            },
        )
        .expect("cow shared-prefix property failed");
    PropertyRun::new(
        "cow_shared_prefix_isolation",
        seed,
        DEFAULT_BOUNDED_CASES,
        started.elapsed(),
        vec![("checks", checks.get())],
    )
    .finish();
}

#[test]
fn cow_pool_sizing_and_admission_never_exceed_budget_or_logical_ceiling() {
    let seed = 0x434f_5742_5544_4754u64;
    let started = Instant::now();
    let mut runner = TestRunner::new(Config {
        cases: DEFAULT_BOUNDED_CASES,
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
        1usize..=(64 * 1024 * 1024),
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
                if total > 0 {
                    let s = sessions.max(1);
                    let max_blocks = ceiling_cells.div_ceil(COW_KV_BLOCK_TOKENS).max(1);
                    let logical_cap = s
                        .saturating_mul(max_blocks)
                        .saturating_add(1)
                        .saturating_add(reserved_blocks);
                    prop_assert!(total <= logical_cap);
                    prop_assert!(total >= 2usize.saturating_add(reserved_blocks));
                    let avail = free_bytes.saturating_sub(
                        keep_free.saturating_add(delta_per_session.saturating_mul(s as u64)),
                    );
                    prop_assert!((total as u128) * (bytes_per_block as u128) <= avail as u128);
                }

                let usable = total.saturating_sub(1);
                let acct = CowBlockAccounting {
                    total_blocks: total,
                    usable_blocks: usable,
                    logical_committed_blocks: in_use.saturating_add(extra),
                    physical_in_use_blocks: in_use,
                    reserved_private_blocks: 0,
                    cow_transient_peak_blocks: transient,
                    bytes_per_block,
                };
                prop_assert_eq!(
                    acct.can_admit_cow_mutation(extra),
                    in_use.saturating_add(extra).saturating_add(transient) <= usable
                );
                prop_assert_eq!(
                    acct.physical_vram_saved_bytes(),
                    (acct.deduplicated_blocks() as u64).saturating_mul(bytes_per_block as u64)
                );
                checks.set(checks.get() + 1);
                Ok(())
            },
        )
        .expect("cow pool sizing and admission property failed");
    PropertyRun::new(
        "cow_pool_budget_and_admission",
        seed,
        DEFAULT_BOUNDED_CASES,
        started.elapsed(),
        vec![("checks", checks.get())],
    )
    .finish();
}
