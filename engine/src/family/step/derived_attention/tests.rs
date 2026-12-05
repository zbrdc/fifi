use std::sync::Arc;

use super::*;
use crate::family::kvq_codec;
use crate::family::mem::quota::Quota;
use crate::family::step::derived_state::{CodecConfig, DerivedStore, PageKey, Plane, PlaneView};

const N: usize = 128;
const KV_HEAD: usize = 3;
const TENANT: [u8; 32] = [11; 32];
const ROOM: usize = 256 << 20;

/// Pseudo-random floats in [-1, 1): three uniforms minus 1.5.
fn floats(count: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..count)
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

fn row(flat: &[f32], at: u64) -> &[f32] {
    &flat[at as usize * N..at as usize * N + N]
}

fn metric(n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

/// A mixed metric, `A^T A / n + I / 2` for a pseudo-random `A`: no inverse-table row is
/// sparse, so the kernel table's int8 rounding is exercised.
fn mixed_metric(n: usize, seed: u32) -> Vec<f64> {
    let a = floats(n * n, seed);
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let sum: f32 = (0..n).map(|k| a[k * n + i] * a[k * n + j]).sum();
            m[i * n + j] = f64::from(sum) / n as f64 + if i == j { 0.5 } else { 0.0 };
        }
    }
    m
}

/// A page of a single-head scene, whose rows hold one head: the first.
fn key(plane: Plane, first_row: u64, rows: usize) -> PageKey {
    PageKey {
        tenant: TENANT,
        slot: 0,
        visit: 5,
        kv_head: 0,
        plane,
        first_row,
        rows,
    }
}

fn view(flat: &[f32]) -> PlaneView<'_> {
    PlaneView {
        floats: flat,
        stride: N,
        row_width: N,
    }
}

fn store() -> DerivedStore {
    DerivedStore::new(
        Arc::new(Quota::new(0, ROOM)),
        TENANT,
        CodecConfig {
            chunk_rows: 32,
            ..CodecConfig::k2v1()
        },
    )
}

/// The rows a fitted page decodes to, in f64 from its codes, table and gain.
fn decoded(page: &DerivedPage) -> Vec<Vec<f64>> {
    let t = page.table();
    let (n, words) = (t.n, page.row_words());
    let rows = page.packed_rows().len() / words;
    let (mut codes, mut gain) = (
        vec![0i8; rows * n],
        vec![0.0; if t.is_v { rows } else { 0 }],
    );
    kvq_codec::unpack_rows(t, page.packed_rows(), &mut codes, &mut gain);
    (0..rows)
        .map(|r| {
            (0..n)
                .map(|i| {
                    let mut x = f64::from(t.mu[i]);
                    for c in 0..n {
                        if t.bits[c] != 0 {
                            let g = if t.is_v { f64::from(gain[r]) } else { 1.0 };
                            x += (f64::from(codes[r * n + c]) + 0.5)
                                * f64::from(t.step[c])
                                * g
                                * f64::from(t.inv[c * n + i]);
                        }
                    }
                    x
                })
                .collect()
        })
        .collect()
}

/// The plain definition: one softmax over the sink and every row, in f64.
fn dense(
    query: &[f32],
    scale: f64,
    bias: &Bias<'_>,
    sink: f64,
    position: u64,
    rows: &[(u64, Vec<f64>, Vec<f64>)],
) -> Vec<f64> {
    let logits: Vec<f64> = std::iter::once(sink)
        .chain(rows.iter().map(|(at, k, _)| {
            scale
                * query
                    .iter()
                    .zip(k)
                    .map(|(q, x)| f64::from(*q) * x)
                    .sum::<f64>()
                + bias.at(position - at)
        }))
        .collect();
    let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logits.iter().map(|l| (l - peak).exp()).collect();
    let total: f64 = weights.iter().sum();
    (0..query.len())
        .map(|i| {
            rows.iter()
                .zip(&weights[1..])
                .map(|((_, _, v), w)| w * v[i])
                .sum::<f64>()
                / total
        })
        .collect()
}

fn exact_rows(flat: &[f32]) -> Vec<Vec<f64>> {
    flat.chunks(N)
        .map(|r| r.iter().map(|x| f64::from(*x)).collect())
        .collect()
}

/// The rows the reference attends: decoded where a page stands, exact for the resident set
/// and from `tail_start` on; `exact` gives one exact row pair per position.
fn expected_rows(
    pages: &[(&DerivedPage, &DerivedPage)],
    resident: &[u64],
    tail_start: u64,
    count: u64,
    exact: impl Fn(u64) -> (Vec<f64>, Vec<f64>),
) -> Vec<(u64, Vec<f64>, Vec<f64>)> {
    let decoded: Vec<_> = pages
        .iter()
        .map(|(key, value)| (decoded(key), decoded(value)))
        .collect();
    (0..count)
        .filter_map(|at| {
            if resident.contains(&at) || at >= tail_start {
                let (key, value) = exact(at);
                return Some((at, key, value));
            }
            let p = pages.iter().position(|(key, _)| {
                let key = key.inputs().key;
                key.first_row <= at && at < key.first_row + key.rows as u64
            })?;
            let r = (at - pages[p].0.inputs().key.first_row) as usize;
            Some((at, decoded[p].0[r].clone(), decoded[p].1[r].clone()))
        })
        .collect()
}

fn close(got: &[f64], want: &[f64], tolerance: f64) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(a, b)| (a - b).abs() <= tolerance * (1.0 + b.abs()))
}

fn scene() -> (Vec<f32>, Vec<f32>, Vec<f32>, Bias<'static>) {
    // table entries in quarters stay exact when the stability test shifts them by 8000
    let table: &'static [f32] = Box::leak(
        floats(3 * 16, 7)
            .into_iter()
            .map(|x| (x * 4.0).round() / 4.0)
            .collect(),
    );
    let relative: &'static [f32] = Box::leak(vec![1.0, -0.5, 0.25].into_boxed_slice());
    (
        floats(80 * N, 3),
        floats(80 * N, 5),
        floats(N, 13),
        Bias {
            table,
            extent: 16,
            relative,
        },
    )
}

fn provider<'a>(
    keys: &'a [f32],
    values: &'a [f32],
) -> impl Fn(u64) -> Result<(Vec<f32>, Vec<f32>), EngError> + 'a {
    move |at| Ok((row(keys, at).to_vec(), row(values, at).to_vec()))
}

/// The query side of one call, in the order the tests name it.
fn q<'a>(vector: &'a [f32], scale: f64, bias: Bias<'a>, position: u64) -> Query<'a> {
    Query {
        vector,
        scale,
        bias,
        position,
    }
}

#[test]
fn without_pages_the_reference_is_the_exact_attention() {
    let (keys, values, query, bias) = scene();
    let (scale, sink, position) = ((N as f64).sqrt().recip(), 0.75, 24);
    // resident rows inside the tail are attended once, not twice
    let resident = [3u64, 20];
    let got = attend(
        &q(&query, scale, bias, position),
        sink,
        Partitions {
            pages: &[],
            resident: &resident,
            tail: 0..24,
            exact: provider(&keys, &values),
        },
    )
    .unwrap();
    let (ek, ev) = (exact_rows(&keys), exact_rows(&values));
    let rows: Vec<_> = (0..24u64)
        .map(|at| (at, ek[at as usize].clone(), ev[at as usize].clone()))
        .collect();
    let want = dense(&query, scale, &bias, sink, position, &rows);
    assert!(close(&got, &want, 1e-12), "{got:?} != {want:?}");
}

#[test]
fn compressed_domain_scores_match_the_decoded_rows_and_bound_the_kernel_table() {
    let (keys, _, query, _) = scene();
    let mut s = store();
    let m = mixed_metric(N, 41);
    let k = s.fit(key(Plane::Key, 0, 32), view(&keys), 32, &m).unwrap();
    let kp = s.get(&k).unwrap();
    let (t, w, decoded) = (kp.table(), transform(kp.table(), &query), decoded(kp));
    let (mut codes, mut kernel_error) = (vec![0i8; N], 0.0f64);
    for (r, decoded_row) in decoded.iter().enumerate() {
        unpack_row(kp, r, &mut codes, &mut []).unwrap();
        let reference = code_score(t, &w, &query, &codes);
        let through_rows = query
            .iter()
            .zip(decoded_row)
            .map(|(q, x)| f64::from(*q) * x)
            .sum::<f64>();
        assert!((reference - through_rows).abs() <= 1e-9 * (1.0 + through_rows.abs()));
        let kernel = kernel_score(kp, &query, &codes, &kvq_codec::pack_perm(kp.table())).unwrap();
        kernel_error = kernel_error.max((kernel - reference).abs() / (1.0 + reference.abs()));
    }
    // the int8 table kept every score within 2.1e-2 of the f64 reference under a mixed
    // metric (seed 41); three percent guards the emulation against a wrong table reading
    eprintln!("kernel table score error {kernel_error:.3e}");
    assert!(kernel_error <= 0.03, "kernel score error {kernel_error}");
}

#[test]
fn the_three_partitions_match_dense_attention_over_their_rows() {
    let (keys, values, query, bias) = scene();
    let (scale, sink, position) = ((N as f64).sqrt().recip(), -0.5, 80);
    let mut s = store();
    let m = metric(N);
    let mut ids = Vec::new();
    for first in [0u64, 32] {
        for (plane, flat) in [(Plane::Key, &keys), (Plane::Value, &values)] {
            let view = PlaneView {
                floats: flat,
                stride: N,
                row_width: N,
            };
            ids.push(s.fit(key(plane, first, 32), view, 64, &m).unwrap());
        }
    }
    let pages: Vec<(&DerivedPage, &DerivedPage)> = (0..2)
        .map(|i| (s.get(&ids[2 * i]).unwrap(), s.get(&ids[2 * i + 1]).unwrap()))
        .collect();
    let resident = [7u64, 40];
    let got = attend(
        &q(&query, scale, bias, position),
        sink,
        Partitions {
            pages: &pages,
            resident: &resident,
            tail: 64..80,
            exact: provider(&keys, &values),
        },
    )
    .unwrap();
    // the oracle: decoded rows where a page stands, exact rows for the resident set and the tail
    let (ek, ev) = (exact_rows(&keys), exact_rows(&values));
    let rows = expected_rows(&pages, &resident, 64, 80, |at| {
        (ek[at as usize].clone(), ev[at as usize].clone())
    });
    let want = dense(&query, scale, &bias, sink, position, &rows);
    // the codec decodes value rows in f32 and the oracle in f64, hence 1e-5 and not 1e-9
    assert!(close(&got, &want, 1e-5), "{got:?} != {want:?}");
    // the compressed rows carry real error: the output is not the all-exact one
    let exact: Vec<_> = (0..80u64)
        .map(|at| (at, ek[at as usize].clone(), ev[at as usize].clone()))
        .collect();
    let plain = dense(&query, scale, &bias, sink, position, &exact);
    assert!(!close(&got, &plain, 1e-5));
}

#[test]
fn every_query_head_of_a_group_reads_the_same_kv_head_pages() {
    // Inkling-2: 24 query heads over 8 KV heads; MiniCPM5: 32 over 2; D128 for both
    let kv_heads = KV_HEAD + 1;
    let (keys, values, _, bias) = scene();
    let (scale, position) = ((N as f64).sqrt().recip(), 80);
    // wide rows of `kv_heads` heads; the head under test is the last one
    let wide = |own: &[f32], seed: u32| -> Vec<f32> {
        let others = floats(80 * (kv_heads - 1) * N, seed);
        let mut w = Vec::with_capacity(80 * kv_heads * N);
        for r in 0..80 {
            w.extend_from_slice(&others[r * (kv_heads - 1) * N..(r + 1) * (kv_heads - 1) * N]);
            w.extend_from_slice(&own[r * N..(r + 1) * N]);
        }
        w
    };
    let (wide_keys, wide_values) = (wide(&keys, 17), wide(&values, 19));
    let mut s = store();
    let m = metric(N);
    let mut ids = Vec::new();
    for first in [0u64, 32] {
        for (plane, flat) in [(Plane::Key, &wide_keys), (Plane::Value, &wide_values)] {
            ids.push(
                s.fit(
                    PageKey {
                        kv_head: KV_HEAD,
                        ..key(plane, first, 32)
                    },
                    PlaneView {
                        floats: flat,
                        stride: kv_heads * N,
                        row_width: N,
                    },
                    64,
                    &m,
                )
                .unwrap(),
            );
        }
    }
    let pages: Vec<(&DerivedPage, &DerivedPage)> = (0..2)
        .map(|i| (s.get(&ids[2 * i]).unwrap(), s.get(&ids[2 * i + 1]).unwrap()))
        .collect();
    let row_of = |flat: &[f32], at: u64| -> Vec<f32> {
        let start = at as usize * kv_heads * N + KV_HEAD * N;
        flat[start..start + N].to_vec()
    };
    let exact = |at: u64| Ok((row_of(&wide_keys, at), row_of(&wide_values, at)));
    let resident = [7u64, 40];
    let rows = expected_rows(&pages, &resident, 64, 80, |at| {
        let (key, value) = exact(at).unwrap();
        (
            key.iter().map(|x| f64::from(*x)).collect(),
            value.iter().map(|x| f64::from(*x)).collect(),
        )
    });
    for group in [3usize, 16] {
        let (queries, relative, sinks) = (
            floats(group * N, 23 + group as u32),
            floats(group * 3, 29 + group as u32),
            floats(group, 31 + group as u32),
        );
        for head in 0..group {
            let query = &queries[head * N..][..N];
            let head_bias = Bias {
                table: bias.table,
                extent: bias.extent,
                relative: &relative[head * 3..][..3],
            };
            let got = attend(
                &q(query, scale, head_bias, position),
                f64::from(sinks[head]),
                Partitions {
                    pages: &pages,
                    resident: &resident,
                    tail: 64..80,
                    exact,
                },
            )
            .unwrap();
            let want = dense(
                query,
                scale,
                &head_bias,
                f64::from(sinks[head]),
                position,
                &rows,
            );
            assert!(
                close(&got, &want, 1e-5),
                "group {group} head {head}: {got:?} != {want:?}"
            );
        }
    }
}

#[test]
fn the_kernel_path_of_a_whole_call_stays_with_the_codec_path() {
    let (keys, values, query, bias) = scene();
    let (scale, sink, position) = ((N as f64).sqrt().recip(), -0.5, 80);
    let mut s = store();
    let m = metric(N);
    let mut ids = Vec::new();
    for first in [0u64, 32] {
        for (plane, flat) in [(Plane::Key, &keys), (Plane::Value, &values)] {
            ids.push(s.fit(key(plane, first, 32), view(flat), 64, &m).unwrap());
        }
    }
    let pages: Vec<(&DerivedPage, &DerivedPage)> = (0..2)
        .map(|i| (s.get(&ids[2 * i]).unwrap(), s.get(&ids[2 * i + 1]).unwrap()))
        .collect();
    let (resident, query) = ([7u64, 40], q(&query, scale, bias, position));
    let codec = attend(
        &query,
        sink,
        Partitions {
            pages: &pages,
            resident: &resident,
            tail: 64..80,
            exact: provider(&keys, &values),
        },
    )
    .unwrap();
    let kernel = attend_kernel(
        &query,
        sink,
        Partitions {
            pages: &pages,
            resident: &resident,
            tail: 64..80,
            exact: provider(&keys, &values),
        },
    )
    .unwrap();
    // the int8 inverse table rounds every coefficient of the fitted basis, so the two paths
    // differ by the kernel table's score error: 2.5e-4 on this scene. A wrong table reading
    // moved a score by nine tenths.
    let worst = kernel
        .iter()
        .zip(&codec)
        .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
        .fold(0.0, f64::max);
    eprintln!("kernel path of a whole call: worst output difference {worst:e}");
    assert!(worst <= 1e-2, "worst output difference {worst:e}");
}

#[test]
fn the_merge_is_stable_under_shifted_logits() {
    let (keys, values, query, _) = scene();
    // table entries in quarters stay exact when the stability test shifts them by 8000;
    // an extent of 64 covers every attended row, so the shift moves every logit alike
    let table: Vec<f32> = floats(3 * 64, 7)
        .into_iter()
        .map(|x| (x * 4.0).round() / 4.0)
        .collect();
    let relative: &[f32] = &[1.0, -0.5, 0.25];
    let bias = Bias {
        table: &table,
        extent: 64,
        relative,
    };
    let (scale, sink, position) = ((N as f64).sqrt().recip(), 0.75, 40);
    let mut s = store();
    let m = metric(N);
    let mut ids = Vec::new();
    for (plane, flat) in [(Plane::Key, &keys), (Plane::Value, &values)] {
        ids.push(s.fit(key(plane, 0, 32), view(flat), 40, &m).unwrap());
    }
    let pages = [(s.get(&ids[0]).unwrap(), s.get(&ids[1]).unwrap())];
    // one fitted page pair and an eight-row tail: both partials of the merge are non-empty
    let run = |bias: Bias<'_>, sink: f64| {
        attend(
            &q(&query, scale, bias, position),
            sink,
            Partitions {
                pages: &pages,
                resident: &[],
                tail: 32..40,
                exact: provider(&keys, &values),
            },
        )
        .unwrap()
    };
    let plain = run(bias, sink);
    // every table entry moves up by 8000 (6000 / the coefficient sum 0.75, exact in f32 for
    // entries in quarters), so every logit and the sink move up by 6000: exp() overflows
    // without rescaling
    let shift = 6000.0;
    let shifted_table: Vec<f32> = bias
        .table
        .iter()
        .map(|x| x + (shift / bias.relative.iter().map(|c| f64::from(*c)).sum::<f64>()) as f32)
        .collect();
    let shifted = run(
        Bias {
            table: &shifted_table,
            extent: bias.extent,
            relative: bias.relative,
        },
        sink + shift,
    );
    assert!(shifted.iter().all(|x| x.is_finite()));
    assert!(close(&shifted, &plain, 1e-9), "{shifted:?} != {plain:?}");
}

#[test]
fn pages_are_refused_ahead_of_the_query_and_over_the_tail() {
    let (keys, values, query, bias) = scene();
    let mut s = store();
    let m = metric(N);
    let mut ids = Vec::new();
    for (plane, flat) in [(Plane::Key, &keys), (Plane::Value, &values)] {
        ids.push(s.fit(key(plane, 0, 32), view(flat), 32, &m).unwrap());
    }
    let pages = [(s.get(&ids[0]).unwrap(), s.get(&ids[1]).unwrap())];
    let (scale, sink) = ((N as f64).sqrt().recip(), 0.0);
    let ahead = attend(
        &q(&query, scale, bias, 20),
        sink,
        Partitions {
            pages: &pages,
            resident: &[],
            // The tail starts at the page's end, so the overlap check passes and only the
            // page-ahead check can refuse.
            tail: 32..32,
            exact: provider(&keys, &values),
        },
    );
    assert_eq!(
        ahead.unwrap_err(),
        bad("a fitted page reaches ahead of the query")
    );
    let over = attend(
        &q(&query, scale, bias, 40),
        sink,
        Partitions {
            pages: &pages,
            resident: &[],
            tail: 24..40,
            exact: provider(&keys, &values),
        },
    );
    assert!(over.is_err());
}

#[test]
fn unsorted_or_repeated_resident_rows_are_refused() {
    let (keys, values, query, bias) = scene();
    for resident in [[20u64, 3], [3, 3]] {
        let got = attend(
            &q(&query, 1.0, bias, 24),
            0.0,
            Partitions {
                pages: &[],
                resident: &resident,
                tail: 0..24,
                exact: provider(&keys, &values),
            },
        );
        assert!(got.is_err(), "resident {resident:?}");
    }
}

#[test]
fn mismatched_page_pairs_are_refused() {
    let (keys, values, query, bias) = scene();
    let mut s = store();
    let m = metric(N);
    let (k, v, later) = (
        s.fit(key(Plane::Key, 0, 32), view(&keys), 64, &m).unwrap(),
        s.fit(key(Plane::Value, 0, 32), view(&values), 64, &m)
            .unwrap(),
        s.fit(key(Plane::Value, 32, 32), view(&values), 64, &m)
            .unwrap(),
    );
    let (k, v, later) = (
        s.get(&k).unwrap(),
        s.get(&v).unwrap(),
        s.get(&later).unwrap(),
    );
    for pages in [[(k, k)], [(k, later)], [(v, k)]] {
        let got = attend(
            &q(&query, 1.0, bias, 80),
            0.0,
            Partitions {
                pages: &pages,
                resident: &[],
                tail: 80..80,
                exact: provider(&keys, &values),
            },
        );
        assert!(got.is_err());
    }
}

#[test]
fn an_exact_row_ahead_of_the_query_is_refused() {
    let (keys, values, query, bias) = scene();
    let got = attend(
        &q(&query, 1.0, bias, 24),
        0.0,
        Partitions {
            pages: &[],
            resident: &[25],
            tail: 0..24,
            exact: provider(&keys, &values),
        },
    );
    assert!(got.is_err());
}

#[test]
fn a_non_finite_row_or_sink_is_refused() {
    let (_, values, query, bias) = scene();
    let mut keys = floats(80 * N, 3);
    keys[5 * N] = f32::NAN;
    let call = |sink: f64, keys: &[f32]| {
        attend(
            &q(&query, 1.0, bias, 24),
            sink,
            Partitions {
                pages: &[],
                resident: &[],
                tail: 0..24,
                exact: provider(keys, &values),
            },
        )
    };
    assert!(call(0.0, &keys).is_err());
    assert!(call(f64::NAN, &scene().0).is_err());
}

#[test]
fn the_sink_alone_gives_zero() {
    let (_, _, query, bias) = scene();
    let got = attend(
        &q(&query, 1.0, bias, 24),
        0.5,
        Partitions {
            pages: &[],
            resident: &[],
            tail: 24..24,
            exact: |at| -> Result<(Vec<f32>, Vec<f32>), EngError> {
                panic!("no exact row at {at}")
            },
        },
    )
    .unwrap();
    assert!(got.iter().all(|x| *x == 0.0));
}

#[test]
fn a_bias_without_extent_adds_nothing() {
    let bias = Bias {
        table: &[],
        extent: 0,
        relative: &[1.0],
    };
    assert_eq!(bias.at(0), 0.0);
    assert_eq!(bias.at(1000), 0.0);
}

#[test]
fn the_reference_is_deterministic() {
    let (keys, values, query, bias) = scene();
    let run = || {
        attend(
            &q(&query, (N as f64).sqrt().recip(), bias, 40),
            0.25,
            Partitions {
                pages: &[],
                resident: &[5, 9],
                tail: 0..40,
                exact: provider(&keys, &values),
            },
        )
        .unwrap()
    };
    assert_eq!(run(), run());
}
