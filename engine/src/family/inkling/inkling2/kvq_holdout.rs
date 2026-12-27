//! The derived attention reference on real tensors: the inputs and the exact output of one global
//! attention. Both were captured from a CPU forward of the release weights on recorded prompt ids.
//! Fitted pages are scored twice, through the codec's table and through the device kernel's int8
//! table. The test is ignored without both `FIFI_INKLING2_GGUF` (the weights)
//! and `FIFI_KVQ_HOLDOUT_IDS` (a comma-separated token id file) set. Optional
//! `FIFI_KVQ_HOLDOUT_CHUNK` overrides the default `32`-row page size.

use std::{fs, path::Path, sync::Arc};

use super::{attention_capture, cpu_forward::CpuForward};
use crate::EngError;
use crate::family::mem::quota::Quota;
use crate::family::step::derived_attention::{Bias, Partitions, Query, attend, attend_kernel};
use crate::family::step::derived_state::{CodecConfig, DerivedStore, PageKey, Plane, PlaneView};

const DEFAULT_CHUNK: usize = 32;
/// Rows kept exact behind the last fitted page.
const TAIL: usize = 16;
const ROOM: usize = 1 << 30;

fn bit_stats(bits: &[u8]) -> (usize, usize, usize) {
    let nz = bits.iter().filter(|&&b| b > 0).count();
    let sat = bits.iter().filter(|&&b| b == 8).count();
    let sum: usize = bits.iter().map(|&b| usize::from(b)).sum();
    (nz, sat, sum)
}

fn identity(n: usize) -> Vec<f64> {
    let mut metric = vec![0.0; n * n];
    for i in 0..n {
        metric[i * n + i] = 1.0;
    }
    metric
}

/// The largest difference from the exact f32 row, relative to its scale.
fn relative_error(got: &[f64], exact: &[f32]) -> f64 {
    got.iter()
        .zip(exact)
        .map(|(a, b)| (a - f64::from(*b)).abs() / (1.0 + f64::from(*b).abs()))
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "needs the release weights and recorded prompt ids: set FIFI_INKLING2_GGUF and FIFI_KVQ_HOLDOUT_IDS"]
fn real_attention_is_reproduced_and_the_fitted_pages_score() {
    let gguf =
        std::env::var("FIFI_INKLING2_GGUF").expect("set FIFI_INKLING2_GGUF to the GGUF path");
    let ids_path =
        std::env::var("FIFI_KVQ_HOLDOUT_IDS").expect("set FIFI_KVQ_HOLDOUT_IDS to a token id file");
    let ids: Vec<u32> = fs::read_to_string(&ids_path)
        .expect("read the prompt ids")
        .split(',')
        .map(|id| id.trim().parse().expect("a token id"))
        .collect();
    let chunk: usize = std::env::var("FIFI_KVQ_HOLDOUT_CHUNK")
        .ok()
        .map(|v| v.trim().parse().expect("positive chunk rows"))
        .unwrap_or(DEFAULT_CHUNK);
    assert!(
        chunk >= 16 && chunk.is_multiple_of(16),
        "chunk must be a multiple of 16 >= 16"
    );
    let min_pages = if chunk > DEFAULT_CHUNK { 1 } else { 4 };
    assert!(
        ids.len() > min_pages * chunk + TAIL,
        "{} ids: the prompt must hold more than {} rows, {min_pages} chunk(s) above the {}-row tail",
        ids.len(),
        min_pages * chunk + TAIL,
        TAIL
    );

    let mut model = CpuForward::open(Path::new(&gguf), ids.len() + 1).expect("open the weights");
    for id in &ids[..ids.len() - 1] {
        model.token(*id, false).expect("feed a row");
    }
    attention_capture::arm();
    model
        .token(ids[ids.len() - 1], false)
        .expect("feed the captured row");
    let captured = attention_capture::take().expect("a global attention was captured");

    let heads = captured.heads;
    let (width, group) = (heads.width, heads.query / heads.kv);
    let rows = captured.position;
    assert_eq!(captured.keys.len(), rows, "one row per position");
    assert_eq!(captured.values.len(), rows);
    assert_eq!(
        (captured.q.len(), captured.keys[0].len()),
        (heads.query * width, heads.kv * width),
        "the captured geometry"
    );
    assert_eq!(
        (
            captured.relative.len(),
            captured.sinks.len(),
            captured.table.len()
        ),
        (
            heads.query * captured.d_rel,
            heads.query,
            captured.d_rel * captured.rel_extent
        )
    );
    assert_eq!(captured.exact.len(), heads.query * width);

    // the current row is `position - 1`; the deques hold it first
    let position = (rows - 1) as u64;
    let sealed = (rows - TAIL) / chunk * chunk;
    let scale = (width as f64).sqrt().recip();
    let metric = identity(width);
    // the step state's plane layout: row `at` at `at * stride`, kv head `h` at `h * width`
    let stride = heads.kv * width;
    let (mut keys, mut values) = (vec![0.0f32; rows * stride], vec![0.0f32; rows * stride]);
    for (distance, (key, value)) in captured.keys.iter().zip(&captured.values).enumerate() {
        let at = rows - 1 - distance;
        keys[at * stride..][..stride].copy_from_slice(key);
        values[at * stride..][..stride].copy_from_slice(value);
    }
    let (mut worst_plain, mut worst_pages, mut worst_kernel, mut scored) =
        (0.0f64, 0.0f64, 0.0f64, 0usize);
    for kv_head in 0..heads.kv {
        let mut store = DerivedStore::new(
            Arc::new(Quota::new(0, ROOM)),
            [7; 32],
            CodecConfig {
                chunk_rows: chunk,
                ..CodecConfig::k2v1()
            },
        );
        let mut identities = Vec::new();
        for first in (0..sealed).step_by(chunk) {
            for (plane, plane_rows) in [(Plane::Key, &keys), (Plane::Value, &values)] {
                identities.push(
                    store
                        .fit(
                            PageKey {
                                tenant: [7; 32],
                                slot: 0,
                                visit: captured.visit.state_slot,
                                kv_head,
                                plane,
                                first_row: first as u64,
                                rows: chunk,
                            },
                            PlaneView {
                                floats: plane_rows.as_slice(),
                                stride,
                                row_width: width,
                            },
                            rows,
                            &metric,
                        )
                        .expect("fit a page"),
                );
            }
        }
        let pages: Vec<_> = identities
            .chunks(2)
            .map(|pair| {
                (
                    store.get(&pair[0]).expect("the key page"),
                    store.get(&pair[1]).expect("the value page"),
                )
            })
            .collect();
        assert_eq!(pages.len(), sealed / chunk);
        let exact = |at: u64| {
            let start = at as usize * stride + kv_head * width;
            Ok::<_, EngError>((
                keys[start..][..width].to_vec(),
                values[start..][..width].to_vec(),
            ))
        };
        for head in kv_head * group..(kv_head + 1) * group {
            let bias = Bias {
                table: &captured.table,
                extent: captured.rel_extent,
                relative: &captured.relative[head * captured.d_rel..][..captured.d_rel],
            };
            let query = Query {
                vector: &captured.q[head * width..][..width],
                scale,
                bias,
                position,
            };
            let sink = f64::from(captured.sinks[head]);
            let truth = &captured.exact[head * width..][..width];
            let plain = attend(
                &query,
                sink,
                Partitions {
                    pages: &[],
                    resident: &[],
                    tail: 0..rows as u64,
                    exact,
                },
            )
            .expect("the reference over exact rows");
            worst_plain = worst_plain.max(relative_error(&plain, truth));
            let tiered = || Partitions {
                pages: &pages,
                resident: &[],
                tail: sealed as u64..rows as u64,
                exact,
            };
            let pages_out = attend(&query, sink, tiered())
                .expect("the reference over fitted pages and the tail");
            worst_pages = worst_pages.max(relative_error(&pages_out, truth));
            let kernel_out = attend_kernel(&query, sink, tiered())
                .expect("the reference over fitted pages through the kernel table");
            worst_kernel = worst_kernel.max(relative_error(&kernel_out, truth));
            scored += 1;
        }
    }
    assert_eq!(scored, heads.query);
    eprintln!(
        "kvq holdout: visit {:?} rows {rows} pages {} x {} rows per KV head (kv={} width={width}), {} heads; \
         worst relative error exact rows {worst_plain:.3e}, fitted pages {worst_pages:.3e}, \
         fitted pages through the kernel table {worst_kernel:.3e}",
        captured.visit,
        sealed / chunk,
        chunk,
        heads.kv,
        scored
    );
    // exact rows: the f64 reference against the f32 path
    assert!(worst_plain <= 1e-4, "exact rows: {worst_plain:.3e}");
    // fitted pages: a wiring guard; the quality margin is registered before the device slice
    assert!(worst_pages <= 0.5, "fitted pages: {worst_pages:.3e}");
    assert!(worst_kernel <= 0.5, "kernel table: {worst_kernel:.3e}");

    // Precision Pareto sweep on the exact same captured real layer (K/V average bits per element).
    // Note: at CHUNK = 32 (rank <= 31) with BIT_CAP = 8, avg_bits >= 2.0 (256 > 248) saturates
    // every nonzero mode at 8 bits; pass FIFI_KVQ_HOLDOUT_CHUNK=256+ for full-rank separation.
    // Compares sink_exact = 0 (rows 0.. included in fit) vs sink_exact = 4 (first 4 rows exact).
    for sink_exact in [0usize, 4usize] {
        let sink_rows: Vec<u64> = (0..sink_exact as u64).collect();
        let avail = rows.saturating_sub(TAIL).saturating_sub(sink_exact);
        let sealed_s = avail / chunk * chunk;
        if sealed_s == 0 {
            continue;
        }
        let tail_start = sink_exact + sealed_s;
        for (kb, vb) in [(2u8, 1u8), (2, 2), (2, 4), (3, 4), (4, 4)] {
            let (mut wp, mut wk, mut total_bytes) = (0.0f64, 0.0f64, 0usize);
            let (mut k_nz, mut k_sat, mut k_sum) = (0usize, 0usize, 0usize);
            let (mut v_nz, mut v_sat, mut v_sum) = (0usize, 0usize, 0usize);
            let mut pages_total = 0usize;
            for kv_head in 0..heads.kv {
                let mut store = DerivedStore::new(
                    Arc::new(Quota::new(0, ROOM)),
                    [7; 32],
                    CodecConfig {
                        chunk_rows: chunk,
                        key_bits: kb,
                        value_bits: vb,
                    },
                );
                let mut ids_p = Vec::new();
                for first in (sink_exact..tail_start).step_by(chunk) {
                    for (plane, plane_rows) in [(Plane::Key, &keys), (Plane::Value, &values)] {
                        ids_p.push(
                            store
                                .fit(
                                    PageKey {
                                        tenant: [7; 32],
                                        slot: 0,
                                        visit: captured.visit.state_slot,
                                        kv_head,
                                        plane,
                                        first_row: first as u64,
                                        rows: chunk,
                                    },
                                    PlaneView {
                                        floats: plane_rows.as_slice(),
                                        stride,
                                        row_width: width,
                                    },
                                    rows,
                                    &metric,
                                )
                                .expect("fit sweep page"),
                        );
                    }
                }
                total_bytes += store.bytes();
                let pages_p: Vec<_> = ids_p
                    .chunks(2)
                    .map(|pair| {
                        let kp = store.get(&pair[0]).expect("key page");
                        let vp = store.get(&pair[1]).expect("value page");
                        let (kn, ks, ksm) = bit_stats(&kp.table().bits);
                        let (vn, vs, vsm) = bit_stats(&vp.table().bits);
                        k_nz += kn;
                        k_sat += ks;
                        k_sum += ksm;
                        v_nz += vn;
                        v_sat += vs;
                        v_sum += vsm;
                        pages_total += 1;
                        (kp, vp)
                    })
                    .collect();
                let exact = |at: u64| {
                    let start = at as usize * stride + kv_head * width;
                    Ok::<_, EngError>((
                        keys[start..][..width].to_vec(),
                        values[start..][..width].to_vec(),
                    ))
                };
                for head in kv_head * group..(kv_head + 1) * group {
                    let bias = Bias {
                        table: &captured.table,
                        extent: captured.rel_extent,
                        relative: &captured.relative[head * captured.d_rel..][..captured.d_rel],
                    };
                    let query = Query {
                        vector: &captured.q[head * width..][..width],
                        scale,
                        bias,
                        position,
                    };
                    let sink = f64::from(captured.sinks[head]);
                    let truth = &captured.exact[head * width..][..width];
                    let tiered = || Partitions {
                        pages: &pages_p,
                        resident: &sink_rows,
                        tail: tail_start as u64..rows as u64,
                        exact,
                    };
                    wp = wp.max(relative_error(
                        &attend(&query, sink, tiered()).expect("sweep attend"),
                        truth,
                    ));
                    wk = wk.max(relative_error(
                        &attend_kernel(&query, sink, tiered()).expect("sweep attend_kernel"),
                        truth,
                    ));
                }
            }
            let fp16_bytes = heads.kv * sealed_s * width * 4;
            let denom = pages_total.max(1) as f64;
            eprintln!(
                "KVQ_PARETO chunk={chunk} sink_exact={sink_exact} kb={kb} vb={vb} worst_pages={wp:.3e} worst_kernel={wk:.3e} \
                 k_nz={:.1} k_sat8={:.1} k_bits={:.1} v_nz={:.1} v_sat8={:.1} v_bits={:.1} \
                 bytes={total_bytes} ratio_vs_fp16={:.4}x",
                k_nz as f64 / denom,
                k_sat as f64 / denom,
                k_sum as f64 / denom,
                v_nz as f64 / denom,
                v_sat as f64 / denom,
                v_sum as f64 / denom,
                fp16_bytes as f64 / total_bytes as f64,
            );
        }
    }
}
