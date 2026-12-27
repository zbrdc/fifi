//! Property tests for `family::kvq_codec` bit-packing and unpacking round-trips.

use std::cell::Cell;
use std::time::Instant;

use half::f16;
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed, TestRunner};

use crate::family::kvq_codec::{Table, pack_rows, pack_words, unpack_rows};
use crate::property::report::{PropertyRun, bounded_cases, seed_for};

fn gain_strategy() -> impl Strategy<Value = f32> {
    prop_oneof![
        8 => -32.0f32..32.0f32,
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(f16::from_bits(1).to_f32()),
        1 => Just(f16::from_bits(0x8001).to_f32()),
        1 => Just(f16::MIN_POSITIVE.to_f32()),
        1 => Just(f16::MAX.to_f32()),
        1 => Just(-f16::MAX.to_f32()),
    ]
}

fn table_and_payload_strategy() -> impl Strategy<Value = (Table, Vec<i8>, Vec<f32>)> {
    (1usize..=32, any::<bool>(), 1usize..=6).prop_flat_map(|(n, is_v, n_tok)| {
        let bits = proptest::collection::vec(0u8..=8, n);
        let gains = proptest::collection::vec(gain_strategy(), n_tok);
        let raw_codes = proptest::collection::vec(any::<u8>(), n * n_tok);
        (Just((n, is_v, n_tok)), bits, gains, raw_codes).prop_map(
            |((n, is_v, n_tok), bits, gains, raw_codes)| {
                let mut table = Table::new(n, is_v);
                table.bits = bits;
                let mut codes = Vec::with_capacity(n * n_tok);
                for r in 0..n_tok {
                    for c in 0..n {
                        let b = table.bits[c];
                        if b == 0 {
                            codes.push(0);
                        } else {
                            let half_span = 1i32 << (b - 1);
                            let raw = i32::from(raw_codes[r * n + c]);
                            let masked = raw & ((1i32 << b) - 1);
                            codes.push((masked - half_span) as i8);
                        }
                    }
                }
                (table, codes, gains)
            },
        )
    })
}

#[test]
fn kvq_pack_unpack_round_trips_exact_codes_and_f16_gains() {
    let name = "kvq_pack_unpack_round_trip";
    let seed = seed_for(name);
    let cases = bounded_cases();
    let started = Instant::now();
    let mut runner = TestRunner::new(Config {
        cases,
        failure_persistence: None,
        rng_seed: RngSeed::Fixed(seed),
        ..Config::default()
    });
    let rows_checked = Cell::new(0u64);
    runner
        .run(&table_and_payload_strategy(), |(table, codes, gains)| {
            let sum_bits: usize = table.bits.iter().map(|&b| usize::from(b)).sum();
            let n_words = pack_words(&table);
            prop_assert_eq!(n_words, sum_bits.div_ceil(32));

            let n_tok = gains.len();
            let row_words = n_words + usize::from(table.is_v);
            let mut packed = vec![0u32; n_tok * row_words];
            pack_rows(&table, &codes, &gains, &mut packed);

            let mut out_codes = vec![i8::MIN; codes.len()];
            let mut out_gains = vec![f32::NAN; n_tok];
            unpack_rows(&table, &packed, &mut out_codes, &mut out_gains);

            for r in 0..n_tok {
                for c in 0..table.n {
                    let idx = r * table.n + c;
                    let expected = if table.bits[c] == 0 { 0 } else { codes[idx] };
                    prop_assert_eq!(out_codes[idx], expected);
                }
                if table.is_v {
                    let expected_bits = f16::from_f32(gains[r]).to_bits();
                    let actual_bits = f16::from_f32(out_gains[r]).to_bits();
                    prop_assert_eq!(actual_bits, expected_bits);
                }
            }
            rows_checked.set(rows_checked.get() + n_tok as u64);
            Ok(())
        })
        .expect("kvq_codec pack/unpack round-trip property failed");
    PropertyRun::new(
        name,
        seed,
        cases,
        started.elapsed(),
        vec![("rows", rows_checked.get())],
    )
    .finish();
}

#[test]
fn kvq_pack_unpack_all_zero_k_table_does_not_panic() {
    for (n, n_tok) in [(1usize, 1usize), (4, 3)] {
        let mut table = Table::new(n, false);
        table.bits = vec![0u8; n];
        assert_eq!(pack_words(&table), 0);
        let codes = vec![0i8; n * n_tok];
        let gains = vec![0.0f32; n_tok];
        let mut packed = Vec::<u32>::new();
        pack_rows(&table, &codes, &gains, &mut packed);
        let mut out_codes = vec![i8::MIN; n * n_tok];
        let mut out_gains = Vec::<f32>::new();
        unpack_rows(&table, &packed, &mut out_codes, &mut out_gains);
        assert_eq!(out_codes, vec![0i8; n * n_tok]);
    }
}
