//! Host tests of the two-zone plan of `qsa_attn.rs` (#644, S3a). They need no device: the plan is
//! arithmetic on shapes. The row mapping is checked against the stage-2 ring test's rule, the byte
//! needs against hand-computed values, and the packed value map against the stage-2 reference.

use super::{QSA_DONOR_MAX_RANK, QsaDonorShape, pack_m_v};
use crate::kernels::cuda::native::resident::qsa_attn::{
    QSA_ATTN_HEAD, QSA_ATTN_MAX_KV_HEADS, QSA_ATTN_MAX_ROWS,
};
use crate::kernels::donor_zone::reference::{self, Adapter, Geometry};

const HEAD: usize = QSA_ATTN_HEAD;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const GQA: usize = N_HEAD / N_KV;

fn shape() -> QsaDonorShape {
    QsaDonorShape {
        m: 3,
        n_head: N_HEAD,
        n_kv_head: N_KV,
        ratio: 2,
        budget_blocks: 12,
        max_splits: 4,
        window: 4,
        sink: 2,
        ring_capacity: 6,
        donor_rows: 24,
        rank: 0,
    }
}

fn refused(shape: QsaDonorShape) -> bool {
    shape.bytes(2).is_none()
}

#[test]
fn own_row_pins_the_sinks_and_rings_the_rest() {
    let s = shape();
    // Positions 0 and 1 are the sinks. Position 2 opens the ring at cell 0.
    assert_eq!(
        (0..8).map(|p| s.own_row(p)).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    // The ring has 6 cells, so position 8 shares the cell of position 2.
    assert_eq!(s.own_row(8), 2);
    assert_eq!(s.own_row(13), 7);
}

#[test]
fn own_row_holds_the_whole_window_across_a_wrap_for_every_token_of_a_chunk() {
    let s = shape();
    // Token 0 of a 3-token chunk at positions 21..=23 needs its window 18..=21 while rows 22 and
    // 23 were written after it. R = 6 = window + m - 1 admits exactly that.
    for row in 18..=23 {
        let zone = crate::kernels::donor_zone::rule::zones(row, s.window, s.sink);
        for &p in &zone.own {
            let row_of = s.own_row(p);
            assert!(
                row_of >= s.sink && row_of < s.sink + s.ring_capacity,
                "row {row}, pos {p}"
            );
            // No two own positions of one row share a cell: the window is readable.
            for &other in &zone.own {
                if other != p && other >= s.sink {
                    assert_ne!(
                        row_of,
                        s.own_row(other),
                        "row {row}: {p} and {other} collide"
                    );
                }
            }
        }
    }
}

// The property behind `ring_admits`: across the whole span a plane must hold, the window of
// the earliest token through the last row written, no two positions share a cell. A ring one
// cell short fails it, which is the bug the review found in the design record.
#[test]
fn the_ring_maps_the_whole_span_of_a_chunk_to_distinct_cells() {
    let s = shape();
    let m = s.m;
    let window = s.window;
    let fits = QsaDonorShape {
        ring_capacity: window + m - 1,
        ..s
    };
    assert!(fits.bytes(2).is_some());
    // pos0 = 21, so token 0 needs 18..=21 and the chunk writes 21..=23.
    let (first, last) = (21 + 1 - window, 21 + m - 1);
    let cells: Vec<usize> = (first..=last)
        .filter(|p| *p >= s.sink)
        .map(|p| fits.own_row(p))
        .collect();
    let distinct: std::collections::BTreeSet<usize> = cells.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        cells.len(),
        "span {first}..={last} collides: {cells:?}"
    );
    // One cell less: the span holds window + m positions over window + m - 1 cells, so two of
    // them must share a cell. The ring admits window + m - 1 positions for a chunk of m tokens.
    let tight = QsaDonorShape {
        ring_capacity: window + m - 2,
        ..s
    };
    assert!(refused(tight));
    let cells: Vec<usize> = (first..=last)
        .filter(|p| *p >= s.sink)
        .map(|p| s.sink + (p - s.sink) % tight.ring_capacity)
        .collect();
    let distinct: std::collections::BTreeSet<usize> = cells.iter().copied().collect();
    assert!(
        distinct.len() < cells.len(),
        "the short ring should collide: {cells:?}"
    );
}

#[test]
fn byte_needs_match_hand_computed_values() {
    let s = shape();
    let f16 = s.bytes(2).expect("admits");
    // q: m * n_head * 256 * 4 = 3 * 4 * 256 * 4
    assert_eq!(f16.q, 3 * 4 * 256 * 4);
    // own cache: (sink + R) * n_kv * 256 * elem = 8 * 2 * 256 * 2
    assert_eq!(f16.own_cache, 8 * 2 * 256 * 2);
    // donor cache: donor_rows * n_kv * 256 * elem
    assert_eq!(f16.donor_cache, 24 * 2 * 256 * 2);
    // part: m * n_head * max_splits * 258 * 4
    assert_eq!(f16.part, 3 * 4 * 4 * 258 * 4);
    assert_eq!(f16.donor_out, 3 * 4 * 258 * 4);
    // m_k: (n_kv * 256)^2 * 4; m_v: n_kv * (n_kv * 256) * 256 * 4
    assert_eq!(f16.m_k, 512 * 512 * 4);
    assert_eq!(f16.m_v, 2 * 512 * 256 * 4);
    // The f32 caches double the cache bytes and leave the rest.
    let f32 = s.bytes(4).expect("admits");
    assert_eq!(f32.own_cache, 2 * f16.own_cache);
    assert_eq!(f32.donor_cache, 2 * f16.donor_cache);
    assert_eq!(f32.q, f16.q);
    assert_eq!(f32.part, f16.part);
    // A rank of 3 sizes the residual weights: [n_head][256][rank] and [n_head][rank][256].
    let with_rank = QsaDonorShape { rank: 3, ..s };
    let r = with_rank.bytes(2).expect("admits");
    assert_eq!(r.residual, 4 * 256 * 3 * 4);
    assert_eq!(r.residual_t, 4 * 3 * 256 * 4);
    assert_eq!(f16.residual, 0);
}

#[test]
fn a_ring_too_small_for_the_chunk_is_refused() {
    // R = window holds the window for m = 1 but not while a 3-token chunk is written.
    let tight = QsaDonorShape {
        ring_capacity: 4,
        ..shape()
    };
    assert!(refused(tight));
    let decode = QsaDonorShape {
        m: 1,
        ring_capacity: 4,
        ..shape()
    };
    assert!(decode.bytes(2).is_some());
    // One more cell admits the chunk: R = window + m - 1.
    let fits = QsaDonorShape {
        ring_capacity: 6,
        ..shape()
    };
    assert!(fits.bytes(2).is_some());
}

#[test]
fn a_ratio_above_window_plus_one_is_refused() {
    // The last donor position r - window sits in block floor((r - window) / ratio). That block
    // is completed for the token at r when ratio <= window + 1.
    let s = shape();
    let ok = QsaDonorShape { ratio: 5, ..s };
    assert!(ok.bytes(2).is_some());
    let bad = QsaDonorShape { ratio: 6, ..s };
    assert!(refused(bad));
}

#[test]
fn a_rank_above_the_limit_is_refused() {
    let s = shape();
    let ok = QsaDonorShape {
        rank: QSA_DONOR_MAX_RANK,
        ..s
    };
    assert!(ok.bytes(2).is_some());
    let bad = QsaDonorShape {
        rank: QSA_DONOR_MAX_RANK + 1,
        ..s
    };
    assert!(refused(bad));
}

#[test]
fn a_zero_ring_is_refused_even_though_the_shared_rule_admits_a_linear_plane() {
    // `ring_admits` reads a ring of 0 cells as a linear plane that always fits. The two-zone
    // consumer plane has no linear mode: with R = 0, own_row has no cell for a ring position.
    let s = shape();
    let flat = QsaDonorShape {
        ring_capacity: 0,
        window: 0,
        ..s
    };
    assert!(
        crate::family::kv_ring::ring_admits(0, 1, s.m, 0),
        "the shared rule admits 0"
    );
    assert!(refused(flat), "the two-zone plan must not");
}

#[test]
fn a_zero_window_still_needs_a_ring_cell() {
    // The rule treats a window of zero as one position.
    let s = QsaDonorShape {
        window: 0,
        ring_capacity: 0,
        ratio: 1,
        ..shape()
    };
    assert!(refused(s));
    let one = QsaDonorShape {
        window: 0,
        ring_capacity: 3,
        ratio: 1,
        ..shape()
    };
    assert!(one.bytes(2).is_some());
}

#[test]
fn the_head_limits_and_the_plane_rows_are_enforced() {
    let s = shape();
    // 64 K/V heads of 2 query heads each is inside; 65 K/V heads exceeds the limit.
    let wide = QsaDonorShape {
        n_kv_head: 64,
        n_head: 128,
        ..s
    };
    assert!(wide.bytes(2).is_some());
    let too_many = QsaDonorShape {
        n_kv_head: QSA_ATTN_MAX_KV_HEADS + 1,
        n_head: 130,
        ..s
    };
    assert!(refused(too_many));
    // The donor plane alone is bounded by the row limit of the kernel.
    let deep = QsaDonorShape {
        donor_rows: QSA_ATTN_MAX_ROWS,
        ..s
    };
    assert!(deep.bytes(2).is_some());
    let past = QsaDonorShape {
        donor_rows: QSA_ATTN_MAX_ROWS + 1,
        ..s
    };
    assert!(refused(past));
    // The consumer plane `sink + R` has the same row limit.
    let tall = QsaDonorShape {
        sink: QSA_ATTN_MAX_ROWS - 6,
        ..s
    };
    assert!(refused(tall));
}

#[test]
fn the_packed_value_map_reproduces_the_reference_block() {
    // 2 K/V heads of 256 values: N = 512. `quarters` snaps the fixture, which is uniform over
    // [-1, 0), onto the 5 multiples of 1/4 in [-1/2, 1/2]. f32 holds them exactly, so the f32
    // copy equals the f64 reference term for term.
    let n = N_KV * HEAD;
    let m_v: Vec<f32> = reference::fixture(n * n, 11)
        .into_iter()
        .map(quarters)
        .collect();
    let distinct: std::collections::BTreeSet<i64> = m_v.iter().map(|x| (x * 4.0) as i64).collect();
    assert_eq!(
        distinct,
        [-2, -1, 0, 1, 2].into_iter().collect(),
        "every quarter is used"
    );
    let packed = pack_m_v(&m_v, N_KV);
    assert_eq!(packed.len(), N_KV * n * HEAD);
    for kv in 0..N_KV {
        for row in 0..n {
            let want = &m_v[row * n + kv * HEAD..row * n + (kv + 1) * HEAD];
            let got = &packed[(kv * n + row) * HEAD..(kv * n + row + 1) * HEAD];
            assert_eq!(got, want, "kv {kv} row {row}");
        }
    }
    // End to end against the reference: map one group output through the packed copy.
    let o_flat: Vec<f64> = reference::fixture(n, 5);
    for kv in 0..N_KV {
        let m_v = m_v_f64(&m_v);
        let want = reference::block(&o_flat, &m_v, kv, HEAD);
        let got: Vec<f64> = (0..HEAD)
            .map(|j| {
                (0..n)
                    .map(|i| o_flat[i] * packed[(kv * n + i) * HEAD + j] as f64)
                    .sum()
            })
            .collect();
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(worst <= 1e-12, "kv {kv}: worst {worst}");
    }
}

/// The nearest multiple of 1/4 to `x + 1/2`, for a fixture value `x` in [-1, 0). The result is
/// one of -1/2, -1/4, 0, 1/4 and 1/2, and a tie rounds away from zero.
fn quarters(x: f64) -> f32 {
    (((x + 0.5) * 4.0).round() / 4.0) as f32
}

fn m_v_f64(m_v: &[f32]) -> Vec<f64> {
    m_v.iter().map(|x| *x as f64).collect()
}

#[test]
fn the_packed_copy_keeps_the_reference_adapter_layout() {
    // The stage-2 Adapter with an identity m_v packs to the identity per K/V head: block `kv` of
    // the identity maps o_flat to the values of K/V head `kv` only.
    let g = Geometry {
        rows: 1,
        hq: N_HEAD,
        d: HEAD,
        gqa: GQA,
        scale: 1.0,
        window: 1,
        sink: 0,
    };
    let n = N_KV * HEAD;
    let mut eye = vec![0.0; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }
    let adapter = Adapter::linear(N_KV, GQA, HEAD, eye.clone(), eye.clone());
    let m_v: Vec<f32> = adapter.m_v.iter().map(|x| *x as f32).collect();
    let packed = pack_m_v(&m_v, N_KV);
    let o_flat: Vec<f64> = reference::fixture(n, 7);
    for kv in 0..N_KV {
        let want = reference::block(&o_flat, &adapter.m_v, kv, HEAD);
        let got: Vec<f64> = (0..HEAD)
            .map(|j| {
                (0..n)
                    .map(|i| o_flat[i] * packed[(kv * n + i) * HEAD + j] as f64)
                    .sum()
            })
            .collect();
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(worst <= 1e-12, "kv {kv}: worst {worst}");
    }
}
