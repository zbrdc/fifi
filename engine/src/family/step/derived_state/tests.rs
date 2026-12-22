use std::{collections::HashSet, sync::Arc};

use half::f16;

use super::*;
use crate::family::kvq_codec;

const TENANT: [u8; 32] = [7; 32];
const N: usize = 16;
const ROOM: usize = 64 << 20;

/// Pseudo-random rows of width `N`: three uniforms minus 1.5, mean 0, flat variances.
fn rows(count: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..count * N)
        .map(|_| {
            let mut sum = 0.0;
            for _ in 0..3 {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                sum += (s >> 8) as f32 / 16_777_216.0;
            }
            sum - 1.5
        })
        .collect()
}

fn metric(n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

fn key(plane: Plane, first_row: u64, rows: usize) -> PageKey {
    PageKey {
        tenant: TENANT,
        slot: 0,
        visit: 0,
        kv_head: 0,
        plane,
        first_row,
        rows,
    }
}

fn view(floats: &[f32]) -> PlaneView<'_> {
    PlaneView {
        floats,
        stride: N,
        row_width: N,
    }
}

fn config(chunk_rows: usize) -> CodecConfig {
    CodecConfig {
        chunk_rows,
        ..CodecConfig::k2v1()
    }
}

fn store(limit: usize, config: CodecConfig) -> DerivedStore {
    DerivedStore::new(Arc::new(Quota::new(0, limit)), TENANT, config)
}

/// Reads the documented row layout through the page's accessors: codes by decreasing bit
/// count, offset binary, little-endian bits, the fp16 gain last.
fn unpack(page: &DerivedPage) -> (Vec<i8>, Vec<f32>) {
    let t = page.table();
    let (n, row_words) = (t.n, page.row_words());
    let n_rows = page.packed_rows().len() / row_words;
    let mut codes = vec![0i8; n_rows * n];
    let mut gain = vec![0.0; if t.is_v { n_rows } else { 0 }];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&c| std::cmp::Reverse(usize::from(t.bits[c])));
    for (r, row) in page.packed_rows().chunks_exact(row_words).enumerate() {
        let mut bit = 0usize;
        for &c in &order {
            let b = usize::from(t.bits[c]);
            if b == 0 {
                continue;
            }
            let mut u = row[bit / 32] >> (bit % 32);
            if bit % 32 + b > 32 {
                u |= row[bit / 32 + 1] << (32 - bit % 32);
            }
            codes[r * n + c] = (u & ((1 << b) - 1)) as i32 as i8 - (1 << (b - 1)) as i8;
            bit += b;
        }
        if t.is_v {
            gain[r] = f16::from_bits(row[row_words - 1] as u16).to_f32();
        }
    }
    (codes, gain)
}

/// Plain per-component quantization of the raw rows under a bit allocation: the residual
/// from the mean in the codec's quantizer (`GAUSS_STEP * sigma`, mid-rise bins).
fn plain_residual(x: &[f32], bits: &[u8]) -> Vec<f32> {
    let n = bits.len();
    let n_rows = x.len() / n;
    (0..n_rows)
        .flat_map(|r| {
            (0..n).map(move |i| {
                let b = bits[i];
                if b == 0 {
                    return 0.0;
                }
                let mean =
                    (0..n_rows).map(|q| f64::from(x[q * n + i])).sum::<f64>() / n_rows as f64;
                let var = (0..n_rows)
                    .map(|q| (f64::from(x[q * n + i]) - mean).powi(2))
                    .sum::<f64>()
                    / n_rows as f64;
                let step = f64::from(kvq_codec::GAUSS_STEP[b as usize]) * var.sqrt();
                let half = f64::from(1u32 << (b - 1));
                let code = ((f64::from(x[r * n + i]) - mean) / step)
                    .floor()
                    .clamp(-half, half - 1.0);
                ((code + 0.5) * step) as f32
            })
        })
        .collect()
}

fn energy(x: &[f32]) -> f64 {
    x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum()
}

#[test]
fn fit_refuses_rows_beyond_the_committed_count() {
    let x = rows(128, 1);
    let mut s = store(ROOM, config(64));
    let err = s
        .fit(key(Plane::Key, 64, 64), view(&x), 100, &metric(N))
        .unwrap_err();
    assert!(matches!(
        err,
        DerivedError::UnsealedRows {
            first_row: 64,
            rows: 64,
            committed: 100
        }
    ));
    assert!(s.is_empty());
    assert_eq!((s.bytes(), s.failures()), (0, 1));
    let err = s
        .fit(
            key(Plane::Key, 64, 64),
            view(&x[..100 * N]),
            128,
            &metric(N),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        DerivedError::Shape {
            expected: 2048,
            got: 1600
        }
    ));
}

#[test]
fn identity_covers_every_transformation_input() {
    let (x, m) = (rows(64, 1), metric(N));
    let mut moved = x.clone();
    moved[3 * N] += 1.0;
    // head 0 of each row is `x`, head 1 is `moved`
    let wide_rows: Vec<f32> = (0..64)
        .flat_map(|r| {
            x[r * N..r * N + N]
                .iter()
                .chain(&moved[r * N..r * N + N])
                .copied()
        })
        .collect();
    let wide = PlaneView {
        floats: &wide_rows,
        stride: 2 * N,
        row_width: N,
    };
    // the same 64 rows twice: only the row range tells the two pages apart
    let doubled: Vec<f32> = x.iter().chain(&x).copied().collect();
    let scaled: Vec<f64> = m.iter().map(|v| v * 2.0).collect();
    let mut s = store(ROOM, config(64));
    let mut other = store(
        ROOM,
        CodecConfig {
            key_bits: 3,
            ..config(64)
        },
    );
    let mut chunked = store(ROOM, config(32));
    let mut foreign = DerivedStore::new(Arc::new(Quota::new(0, ROOM)), [9; 32], config(64));
    let base = s.fit(key(Plane::Key, 0, 64), view(&x), 64, &m).unwrap();
    let k = key(Plane::Key, 0, 64);
    let mut ids = HashSet::new();
    for id in [
        base,
        s.fit(k, view(&moved), 64, &m).unwrap(),
        s.fit(k, view(&x), 64, &scaled).unwrap(),
        s.fit(key(Plane::Value, 0, 64), view(&x), 64, &m).unwrap(),
        s.fit(key(Plane::Key, 64, 64), view(&doubled), 128, &m)
            .unwrap(),
        s.fit(PageKey { kv_head: 1, ..k }, wide, 64, &m).unwrap(),
        s.fit(PageKey { visit: 1, ..k }, view(&x), 64, &m).unwrap(),
        s.fit(PageKey { slot: 1, ..k }, view(&x), 64, &m).unwrap(),
        foreign.fit(k, view(&x), 64, &m).unwrap(),
        other.fit(k, view(&x), 64, &m).unwrap(),
        chunked
            .fit(key(Plane::Key, 0, 32), view(&x), 64, &m)
            .unwrap(),
    ] {
        ids.insert(id);
    }
    assert_eq!(ids.len(), 11);
    // the other head of the plane does not enter a page
    assert_eq!(s.fit(k, wide, 64, &m).unwrap(), base);
    assert_eq!((s.len(), s.failures()), (8, 0));
}

#[test]
fn packed_rows_follow_the_k2v1_bit_layout() {
    let x = rows(64, 2);
    let mut s = store(ROOM, config(64));
    let m = metric(N);
    let k = s.fit(key(Plane::Key, 0, 64), view(&x), 64, &m).unwrap();
    let v = s.fit(key(Plane::Value, 0, 64), view(&x), 64, &m).unwrap();
    let (kp, vp) = (s.get(&k).unwrap(), s.get(&v).unwrap());
    // the allocation spreads the budget around the mean instead of a uniform bit count
    let bits = |p: &DerivedPage| {
        p.table()
            .bits
            .iter()
            .map(|&b| usize::from(b))
            .sum::<usize>()
    };
    // one bit count per dimension: the means are 2 (K) and 1 (V) at N = 16 dimensions
    assert!((bits(kp) as isize - 2 * N as isize).abs() <= 1);
    assert!((bits(vp) as isize - N as isize).abs() <= 1);
    assert_eq!((kp.row_words(), vp.row_words()), (1, 2));
    // K: 2 bits x 16 components fill one word; V: 1 bit x 16 leave the top half zero.
    assert!(
        vp.packed_rows()
            .as_chunks::<2>()
            .0
            .iter()
            .all(|row| row[0] >> 16 == 0)
    );

    let (kc, _) = unpack(kp);
    let (vc, vg) = unpack(vp);
    let mut codes = vec![0i8; 64 * N];
    kvq_codec::encode(kp.table(), &x, &mut codes, &mut []);
    assert_eq!(kc, codes);
    let mut gain = vec![0.0; 64];
    codes.fill(0);
    kvq_codec::encode(vp.table(), &x, &mut codes, &mut gain);
    assert_eq!(vc, codes);
    // the gain travels as fp16
    assert!(
        vg.iter()
            .zip(&gain)
            .all(|(g, w)| (g - w).abs() <= w.abs() / 1024.0 + 1e-7)
    );

    let (mut through_page, mut reference) = (vec![0.0; 64 * N], vec![0.0; 64 * N]);
    s.decode(vp, &mut through_page).unwrap();
    kvq_codec::decode(vp.table(), &vc, &vg, &mut reference);
    assert_eq!(through_page, reference);
}

#[test]
fn codes_are_a_fixed_point_of_decode_and_encode() {
    let x = rows(64, 6);
    let mut s = store(ROOM, config(64));
    let m = metric(N);
    for plane in [Plane::Key, Plane::Value] {
        let id = s.fit(key(plane, 0, 64), view(&x), 64, &m).unwrap();
        let page = s.get(&id).unwrap();
        let mut again = vec![0.0; 64 * N];
        s.decode(page, &mut again).unwrap();
        let mut codes = vec![0i8; 64 * N];
        let mut gain = vec![0.0; if plane.is_v() { 64 } else { 0 }];
        kvq_codec::encode(page.table(), &again, &mut codes, &mut gain);
        assert_eq!(unpack(page).0, codes);
    }
}

#[test]
fn transform_decorrelates_and_allocation_respects_cap_and_budget() {
    let (u, v, noise, a) = (rows(1, 11), rows(1, 13), rows(256, 17), rows(512, 19));
    let (u, v, noise) = (&u, &v, &noise);
    // rows of a two-dimensional subspace plus a small isotropic residue
    let x: Vec<f32> = (0..256)
        .flat_map(|r| {
            let (ar, br) = (a[2 * r * N], a[(2 * r + 1) * N]);
            (0..N)
                .map(move |i| ar * u[i] + br * v[i] + 1e-3 * noise[r * N + i])
                .collect::<Vec<_>>()
        })
        .collect();
    let x = &x[..];
    let m = metric(N);
    let mut s = store(ROOM, config(256));
    for plane in [Plane::Key, Plane::Value] {
        let id = s.fit(key(plane, 0, 256), view(x), 256, &m).unwrap();
        let page = s.get(&id).unwrap();
        let t = page.table();
        // two directions carry the rows: the cap and the average hold at once
        assert_eq!(t.bits.iter().max(), Some(&BIT_CAP));
        let avg = f32::from(if plane.is_v() {
            s.config().value_bits
        } else {
            s.config().key_bits
        });
        assert!((t.bits.iter().map(|&b| f32::from(b)).sum::<f32>() - avg * N as f32).abs() <= 1.0);
        // the transform diagonalizes the covariance of the centered rows (K, unit scale)
        if !plane.is_v() {
            let centered: Vec<f32> = (0..256)
                .flat_map(|r| (0..N).map(move |i| x[r * N + i] - t.mu[i]))
                .collect();
            let centered = &centered[..];
            let y: Vec<f64> = (0..256)
                .flat_map(|r| {
                    (0..N).map(move |c| {
                        (0..N)
                            .map(|i| f64::from(centered[r * N + i] * t.fwd[i * N + c]))
                            .sum()
                    })
                })
                .collect();
            let mut cov_y = vec![0.0f64; N * N];
            for row in y.as_chunks::<N>().0 {
                for i in 0..N {
                    for j in 0..N {
                        cov_y[i * N + j] += row[i] * row[j];
                    }
                }
            }
            let peak = (0..N).map(|i| cov_y[i * N + i]).fold(0.0, f64::max);
            assert!((0..N * N).all(|k| k % (N + 1) == 0 || cov_y[k].abs() <= 1e-3 * peak));
        }
        let mut y = vec![0.0; x.len()];
        s.decode(page, &mut y).unwrap();
        assert!(y.iter().all(|v| v.is_finite()));
        // no worse than plain quantization of the raw components under the same bits
        let plain: Vec<f32> = x
            .iter()
            .zip(&t.mu)
            .zip(plain_residual(x, &t.bits))
            .map(|((v, c), q)| v - c - q)
            .collect();
        let rotated: Vec<f32> = x.iter().zip(&y).map(|(v, r)| v - r).collect();
        assert!(energy(&rotated) <= energy(&plain), "{plane:?}");
    }
    assert_eq!(s.failures(), 0);
}

/// One page as the tests compare it across stores and runs.
type PageSnapshot = (DerivedIdentity, Vec<u32>, Vec<i8>, Vec<f32>, Vec<f32>);

#[test]
fn fits_are_deterministic_across_stores_and_runs() {
    let (x, m) = (rows(64, 8), metric(N));
    let mut first: Option<PageSnapshot> = None;
    for run in 0..3 {
        let mut s = store(ROOM, config(64));
        let id = s.fit(key(Plane::Value, 0, 64), view(&x), 64, &m).unwrap();
        let page = s.get(&id).unwrap();
        let (inv8, aux) = page.table_words();
        let snapshot = (
            id,
            page.packed_rows().to_vec(),
            inv8.to_vec(),
            aux.to_vec(),
            page.table().fwd.clone(),
        );
        match &first {
            None => first = Some(snapshot),
            Some(before) => assert_eq!(before, &snapshot, "run {run}"),
        }
    }
}

#[test]
fn bytes_are_charged_once_per_page_and_released_with_the_page() {
    let (x, m) = (rows(64, 3), metric(N));
    let mut probe = store(usize::MAX, config(64));
    let (k, v) = (
        probe.fit(key(Plane::Key, 0, 64), view(&x), 64, &m).unwrap(),
        probe
            .fit(key(Plane::Value, 0, 64), view(&x), 64, &m)
            .unwrap(),
    );
    let (kb, vb) = (
        probe.get(&k).unwrap().bytes(),
        probe.get(&v).unwrap().bytes(),
    );
    assert!(kb > 0 && vb > kb);

    let mut s = store(kb, config(64));
    assert_eq!(s.fit(key(Plane::Key, 0, 64), view(&x), 64, &m).unwrap(), k);
    assert_eq!(s.bytes(), kb);
    assert!(matches!(
        s.fit(key(Plane::Value, 0, 64), view(&x), 64, &m),
        Err(DerivedError::OverQuota { need, limit }) if need == vb && limit == kb
    ));
    assert_eq!((s.len(), s.failures()), (1, 1));
    // a refit of the same page charges nothing twice
    assert_eq!(s.fit(key(Plane::Key, 0, 64), view(&x), 64, &m).unwrap(), k);
    assert_eq!(s.bytes(), kb);

    assert_eq!(s.truncate(0), 1);
    assert_eq!((s.len(), s.bytes()), (0, 0));
    // the released bytes take a page again (V is larger than this quota)
    assert_eq!(s.fit(key(Plane::Key, 0, 64), view(&x), 64, &m).unwrap(), k);
    assert_eq!(s.bytes(), kb);
}

#[test]
fn truncate_and_revalidate_drop_pages_whose_inputs_stopped_holding() {
    let (mut x, m) = (rows(128, 9), metric(N));
    let mut s = store(ROOM, config(64));
    let first = s.fit(key(Plane::Key, 0, 64), view(&x), 128, &m).unwrap();
    s.fit(key(Plane::Key, 64, 64), view(&x), 128, &m).unwrap();
    s.set_offered_rows(128);
    assert_eq!(s.truncate(100), 1);
    assert_eq!((s.len(), s.offered_rows()), (1, 64));
    assert_eq!(s.get(&first).unwrap().inputs().key.first_row, 0);

    x[3 * N] += 0.5;
    let current = |inputs: &DerivedInputs| {
        let k = inputs.key;
        row_digest(&x[k.first_row as usize * N..(k.first_row as usize + k.rows) * N])
    };
    assert_eq!(s.revalidate(current), 1);
    assert!(s.is_empty());
    assert_eq!(s.revalidate(current), 0);
    assert_ne!(
        s.fit(key(Plane::Key, 0, 64), view(&x), 128, &m).unwrap(),
        first
    );
    s.clear();
    assert!(s.is_empty());
    assert_eq!(s.offered_rows(), 0);
}

#[test]
fn the_switch_is_off_unless_the_operator_sets_it() {
    assert!(!qualified_default());
    for (raw, on) in [
        ("1", true),
        (" true ", true),
        ("ON", true),
        ("0", false),
        ("off", false),
    ] {
        assert_eq!(override_from(Some(raw)), Some(on));
        assert_eq!(enabled_from(Some(raw)), on);
    }
    assert_eq!(override_from(Some("maybe")), None);
    assert_eq!(override_from(None), None);
    assert!(!enabled_from(Some("maybe")));
    assert!(!enabled_from(None), "the qualified default is off");
}

#[test]
fn derived_store_charges_and_truncates_through_bound_resource_ledger() {
    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, ResourceCategory, ResourceLedger,
    };

    let ledger = Arc::new(ResourceLedger::discrete(0, ROOM as u64));
    let mut s = store(ROOM, config(64));
    s.bind_resource_ledger(Arc::clone(&ledger), PhysicalMemoryDomain::HostRam);

    let x = rows(64, 9);
    let m = metric(N);
    let id = s.fit(key(Plane::Key, 0, 64), view(&x), 128, &m).unwrap();
    let expected = s.get(&id).unwrap().bytes() as u64;
    assert!(expected > 0);

    let snap1 = ledger.snapshot();
    let m1 = snap1.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv);
    assert_eq!(m1.logical_bytes, ROOM as u64);
    assert_eq!(m1.backed_bytes, expected);
    assert_eq!(m1.live_bytes, expected);

    s.truncate(0);
    assert!(s.is_empty());
    let snap2 = ledger.snapshot();
    let m2 = snap2.category(PhysicalMemoryDomain::HostRam, ResourceCategory::GlobalKv);
    assert_eq!(m2.backed_bytes, 0);
    assert_eq!(m2.live_bytes, 0);
    assert_eq!(m2.peak_live_bytes, expected);
}

#[test]
fn uniform_bits_switch_is_tristate_and_separates_page_identity() {
    assert!(!uniform_bits_default());
    assert!(!uniform_bits_from(None));
    assert!(!uniform_bits_from(Some("0")));
    assert!(!uniform_bits_from(Some("off")));
    assert!(!uniform_bits_from(Some("garbage")));
    assert!(uniform_bits_from(Some("1")));
    assert!(uniform_bits_from(Some("true")));
    assert!(uniform_bits_from(Some("on")));

    let x = rows(64, 11);
    let m = metric(N);
    let inputs = DerivedInputs {
        key: key(Plane::Key, 0, 64),
        row_width: N,
        row_digest: row_digest(&x),
        metric_digest: metric_digest(&m),
    };
    let cfg = config(64);
    let id_default = DerivedIdentity::of(&cfg, &inputs);
    let id_var = DerivedIdentity::of_mode(&cfg, &inputs, false);
    let id_uni = DerivedIdentity::of_mode(&cfg, &inputs, true);
    assert_eq!(id_default, id_var);
    assert_ne!(id_var, id_uni);
}
