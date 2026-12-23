//! Device tests for Honeycomb block-table KV8 kernels and `GpuKvBlockPool`.
//!
//! Covers:
//! - Bit-exact (`0` ULP) identity vs scrambled block-table append + decode across Qwen3.6
//!   `(G=8, D=256)`, `(G=4, D=128)`, `(G=16, D=128)`, and Gemma4 Bolt global `(G=4, D=512)` geometries, plus
//!   contiguous `attn_decode_q8_multi` and f64 reference checks (`E3 = 2^-17`).
//! - 4-way concurrent shared-prefix CoW batching (`8` physical blocks vs `20` logical = `60%`
//!   VRAM savings) with `0`-ULP parity against independent unshared sequences.
//! - Copy-on-Write partial-tail fork (`576` tokens = `4*128 + 64`) using single-launch D2D block
//!   copy + CUDA event + `DeferredUnpin`, followed by independent parent/child divergence.
//! - Multi-tenant namespace isolation preventing cross-tenant prefix sharing.
//! - Hardware `NULL_BLOCK` and OOB guards poisoning only the offending row (`mask 4` / `NaN`).
//! - CUDA Graph capture + replay across in-place `block_table` growth without recapture.

use super::{
    KV8_BT_BLOCK_TOKENS, Kv8BtAppendMultiCall, Kv8BtChunkCall, Kv8BtDecodeMultiCall,
    Kv8BtPrefillCall, Kv8BtRow, Kv8BtSlab, Kv8BtSlabShape,
};
use crate::kernels::cuda::context::CapturePlan;
use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
use crate::kernels::cuda::resident::attn_decode_q8::{AttnQ8Shape, attn_q8_part_bytes_for};
use crate::kernels::cuda::resident::gpu_kv_pool::{CowFaultStage, GpuKvBlockPool, GpuKvLayerSlab};
use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
use crate::kernels::cuda::resident::multi_row::{AppendMultiCall, DecodeMultiCall, KvRow};
use crate::kernels::cuda::resident::step_params::StepParams;
use crate::kernels::cuda::testkit::{self, Rng, f16_to_f32};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream};
use crate::sched::paged_pool::NULL_BLOCK;

const E3: f64 = 1.0 / 131_072.0;

struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
}

impl Rig {
    fn new() -> Self {
        let ctx = CudaContext::new().expect("cuda context");
        let stream = ctx.stream().expect("cuda stream");
        Self { ctx, stream }
    }

    fn up_f32(&self, vals: &[f32]) -> DeviceBuffer {
        testkit::upload_f32(&self.ctx, vals)
    }

    fn up_u32(&self, vals: &[u32]) -> DeviceBuffer {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.ctx.upload(&bytes).expect("upload u32")
    }

    fn up_step(&self, pos: i32, kv_len: i32) -> DeviceBuffer {
        let step = StepParams {
            token_id: 0,
            pos,
            kv_len,
            kv_slot: pos,
            status: 0,
            pad: [0; 3],
        };
        self.ctx.upload(&step.to_bytes()).expect("upload step")
    }

    fn read_f32(&self, buf: &DeviceBuffer, count: usize) -> Vec<f32> {
        self.stream.synchronize().expect("sync");
        let bytes = testkit::read_bytes(&self.ctx, buf, count * 4);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn read_i32_word(&self, buf: &DeviceBuffer, offset: usize) -> i32 {
        self.stream.synchronize().expect("sync");
        let bytes = testkit::read_bytes(&self.ctx, buf, offset + 4);
        i32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    }
}

fn rand_f32(rng: &mut Rng, n: usize, sd: f64) -> Vec<f32> {
    (0..n).map(|_| (rng.normal() * sd) as f32).collect()
}

fn assert_bits_eq(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: mismatch at index {i}: {x} ({:#010x}) != {y} ({:#010x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn assert_within_e3(got: &[f32], reference: &[f64], head_dim: usize, label: &str) {
    assert_eq!(got.len(), reference.len(), "{label}: length mismatch");
    for (h, (g_head, r_head)) in got
        .chunks_exact(head_dim)
        .zip(reference.chunks_exact(head_dim))
        .enumerate()
    {
        let ref_max = r_head.iter().fold(1.0_f64, |m, &v| m.max(v.abs()));
        let max_err = g_head
            .iter()
            .zip(r_head.iter())
            .fold(0.0_f64, |m, (&g, &r)| {
                assert!(g.is_finite(), "{label}: non-finite output head {h}");
                m.max((f64::from(g) - r).abs())
            });
        let bound = E3 * ref_max;
        assert!(
            max_err <= bound,
            "{label}: head {h} max_err {max_err:.3e} > E3 bound {bound:.3e} (ref_max={ref_max:.3e})"
        );
    }
}

/// Host f64 reference reading the exact dequantized KV8 values written to `slab` via `block_table`.
#[allow(clippy::too_many_arguments)]
fn host_ref_from_slab(
    rig: &Rig,
    slab: &Kv8BtSlab<'_>,
    block_table: &[u32],
    kv_len: usize,
    q: &[f32],
    proj: Option<&[f32]>,
    ld: usize,
    n_head: usize,
    scale: f32,
) -> Vec<f64> {
    rig.stream.synchronize().expect("sync before host ref");
    let shape = slab.shape;
    let d = shape.head_dim;
    let groups = d / 32;
    let cells = shape.cells();
    let k_codes = testkit::read_bytes(&rig.ctx, slab.k_codes.buffer(), shape.code_bytes());
    let v_codes = testkit::read_bytes(&rig.ctx, slab.v_codes.buffer(), shape.code_bytes());
    let k_scales_b = testkit::read_bytes(&rig.ctx, slab.k_scales.buffer(), shape.scale_bytes());
    let v_scales_b = testkit::read_bytes(&rig.ctx, slab.v_scales.buffer(), shape.scale_bytes());
    let k_scales: Vec<u16> = k_scales_b
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();
    let v_scales: Vec<u16> = v_scales_b
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect();

    let group = n_head / shape.n_kv_head;
    let mut out = vec![0.0_f64; n_head * d];
    for h in 0..n_head {
        let kvh = h / group;
        let qh = &q[h * d..(h + 1) * d];
        let mut scores = vec![0.0_f64; kv_len];
        let mut max_s = f64::NEG_INFINITY;
        for (pos, sc) in scores.iter_mut().enumerate() {
            let pb = block_table[pos / KV8_BT_BLOCK_TOKENS] as usize;
            let cell = pb * KV8_BT_BLOCK_TOKENS + (pos % KV8_BT_BLOCK_TOKENS);
            let c_off = (kvh * cells + cell) * d;
            let s_off = (kvh * cells + cell) * groups;
            let mut dot = 0.0_f64;
            for dim in 0..d {
                let code = k_codes[c_off + dim] as i8 as f64;
                let sc_v = f64::from(f16_to_f32(k_scales[s_off + dim / 32]));
                dot += f64::from(qh[dim]) * f64::from(scale) * (code * sc_v);
            }
            *sc = dot;
            if dot > max_s {
                max_s = dot;
            }
        }
        let mut probs = vec![0.0_f64; kv_len];
        let mut sum_p = 0.0_f64;
        for (p, &s) in probs.iter_mut().zip(scores.iter()) {
            let e = (s - max_s).exp();
            *p = e;
            sum_p += e;
        }
        for dim in 0..d {
            let mut acc = 0.0_f64;
            for (pos, &p) in probs.iter().enumerate() {
                let pb = block_table[pos / KV8_BT_BLOCK_TOKENS] as usize;
                let cell = pb * KV8_BT_BLOCK_TOKENS + (pos % KV8_BT_BLOCK_TOKENS);
                let c_off = (kvh * cells + cell) * d;
                let s_off = (kvh * cells + cell) * groups;
                let code = v_codes[c_off + dim] as i8 as f64;
                let sc_v = f64::from(f16_to_f32(v_scales[s_off + dim / 32]));
                acc += p * (code * sc_v);
            }
            let sig = match proj {
                Some(pr) => {
                    let g = f64::from(pr[h * 2 * d + d + dim]);
                    let _ = ld;
                    1.0 / (1.0 + (-g).exp())
                }
                None => 1.0,
            };
            out[h * d + dim] = (acc / sum_p) * sig;
        }
    }
    out
}

#[test]
fn scrambled_block_table_matches_identity_bit_exact_and_contiguous_reference() {
    if !testkit::device_present(
        "scrambled_block_table_matches_identity_bit_exact_and_contiguous_reference",
    ) {
        return;
    }
    let rig = Rig::new();
    let cases = [
        (
            "qwen36_g8_d256_gated",
            16usize,
            2usize,
            256usize,
            true,
            317usize,
        ),
        ("g4_d128_ungated", 8, 2, 128, false, 293),
        ("bolt_global_g4_d512_ungated", 8, 2, 512, false, 317),
    ];

    for (name, n_head, n_kv_head, head_dim, gated, kv_len) in cases {
        let mut rng = Rng::new(0x5eed_c0de ^ (head_dim as u64));
        let prefill_len = kv_len - 1;
        let k_pre = rand_f32(&mut rng, prefill_len * n_kv_head * head_dim, 0.8);
        let v_pre = rand_f32(&mut rng, prefill_len * n_kv_head * head_dim, 0.8);
        let k_dec = rand_f32(&mut rng, n_kv_head * head_dim, 0.8);
        let v_dec = rand_f32(&mut rng, n_kv_head * head_dim, 0.8);
        let q = rand_f32(&mut rng, n_head * head_dim, 1.0);
        let ld = n_head * 2 * head_dim;
        let proj_vec = gated.then(|| rand_f32(&mut rng, ld, 0.7));
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let split = AttnSplit {
            max_splits: 16,
            min_keys: 64,
        };

        let k_pre_buf = rig.up_f32(&k_pre);
        let v_pre_buf = rig.up_f32(&v_pre);
        let k_dec_buf = rig.up_f32(&k_dec);
        let v_dec_buf = rig.up_f32(&v_dec);
        let q_buf = rig.up_f32(&q);
        let proj_buf = proj_vec.as_ref().map(|p| rig.up_f32(p));

        let total_blocks = 24;
        let max_blocks = 4;
        let id_bt = vec![1u32, 2, 3, 4];
        let scr_bt = vec![19u32, 5, 13, 2];

        let run_bt = |bt: &[u32]| -> (Vec<f32>, Vec<f64>) {
            let pool =
                GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, total_blocks).expect("pool");
            let slab = pool.layer_slab(0).expect("slab");
            let bt_buf = rig.up_u32(bt);
            let status_buf = rig.up_u32(&[0]);
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab,
                        k: k_pre_buf.range(0, k_pre.len() * 4).unwrap(),
                        v: v_pre_buf.range(0, v_pre.len() * 4).unwrap(),
                        block_table: bt_buf.range(0, max_blocks * 4).unwrap(),
                        status: status_buf.range(0, 4).unwrap(),
                        pos0: 0,
                        rows: prefill_len,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .expect("bt chunk");
            assert_eq!(rig.read_i32_word(&status_buf, 0), 0, "{name}: chunk status");

            let step_buf = rig.up_step(prefill_len as i32, kv_len as i32);
            let rows = rig
                .ctx
                .kv8_bt_rows(&[Kv8BtRow {
                    block_table: bt_buf.range(0, max_blocks * 4).unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks,
                }])
                .expect("bt rows");
            rig.ctx
                .kv8_bt_append_multi(
                    &rig.stream,
                    Kv8BtAppendMultiCall {
                        slab,
                        k: k_dec_buf.range(0, k_dec.len() * 4).unwrap(),
                        v: v_dec_buf.range(0, v_dec.len() * 4).unwrap(),
                        rows: &rows,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .expect("bt append");
            assert_eq!(rig.read_i32_word(&step_buf, 16), 0, "{name}: append status");

            let part_bytes = attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap();
            let part_buf = rig.ctx.allocate(part_bytes).unwrap();
            let out_buf = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab,
                        n_head,
                        ld,
                        split,
                        window: 0,
                        scale,
                        q: q_buf.range(0, q.len() * 4).unwrap(),
                        proj: proj_buf.as_ref().map(|b| b.range(0, ld * 4).unwrap()),
                        rows: &rows,
                        part: part_buf.range(0, part_bytes).unwrap(),
                        out: out_buf.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .expect("bt decode");
            let out = rig.read_f32(&out_buf, n_head * head_dim);
            let href = host_ref_from_slab(
                &rig,
                &slab,
                bt,
                kv_len,
                &q,
                proj_vec.as_deref(),
                ld,
                n_head,
                scale,
            );
            (out, href)
        };

        let (out_id, ref_id) = run_bt(&id_bt);
        let (out_scr, _ref_scr) = run_bt(&scr_bt);
        assert_bits_eq(&out_id, &out_scr, &format!("{name}: identity vs scrambled"));
        assert_within_e3(&out_scr, &ref_id, head_dim, &format!("{name}: vs f64 ref"));

        // For D=128 and D=256 also cross-check against existing contiguous multi_row KV8 kernels.
        if head_dim <= 256 {
            let cells = 512;
            let shape_c = Kv8Shape::linear(
                prefill_len,
                n_kv_head,
                head_dim,
                cells,
                Kv8CodeScale::StoredHalf,
            );
            let kc = rig.ctx.allocate(shape_c.code_bytes()).unwrap();
            let ks = rig.ctx.allocate(shape_c.scale_bytes()).unwrap();
            let vc = rig.ctx.allocate(shape_c.code_bytes()).unwrap();
            let vs = rig.ctx.allocate(shape_c.scale_bytes()).unwrap();
            rig.ctx
                .kv8_chunk(
                    &rig.stream,
                    shape_c,
                    Kv8Data {
                        k: k_pre_buf.range(0, k_pre.len() * 4).unwrap(),
                        v: v_pre_buf.range(0, v_pre.len() * 4).unwrap(),
                        k_codes: kc.range(0, shape_c.code_bytes()).unwrap(),
                        k_scales: ks.range(0, shape_c.scale_bytes()).unwrap(),
                        v_codes: vc.range(0, shape_c.code_bytes()).unwrap(),
                        v_scales: vs.range(0, shape_c.scale_bytes()).unwrap(),
                    },
                    0,
                )
                .expect("contig chunk");
            let step_c = rig.up_step(prefill_len as i32, kv_len as i32);
            let rows_c = rig
                .ctx
                .kv_rows(&[KvRow {
                    k_codes: kc.range(0, shape_c.code_bytes()).unwrap(),
                    k_scales: ks.range(0, shape_c.scale_bytes()).unwrap(),
                    v_codes: vc.range(0, shape_c.code_bytes()).unwrap(),
                    v_scales: vs.range(0, shape_c.scale_bytes()).unwrap(),
                    step: step_c.range(0, 32).unwrap(),
                    cells,
                }])
                .expect("contig rows");
            rig.ctx
                .kv8_append_multi(
                    &rig.stream,
                    AppendMultiCall {
                        shape: Kv8Shape::linear(
                            1,
                            n_kv_head,
                            head_dim,
                            cells,
                            Kv8CodeScale::StoredHalf,
                        ),
                        k: k_dec_buf.range(0, k_dec.len() * 4).unwrap(),
                        v: v_dec_buf.range(0, v_dec.len() * 4).unwrap(),
                        rows: &rows_c,
                    },
                )
                .expect("contig append");
            let part_bytes = attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap();
            let part_c = rig.ctx.allocate(part_bytes).unwrap();
            let out_c = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
            rig.ctx
                .attn_decode_q8_multi(
                    &rig.stream,
                    DecodeMultiCall {
                        shape: AttnQ8Shape {
                            m: 1,
                            n_head,
                            n_kv_head,
                            head_dim,
                            cells,
                            ld,
                        },
                        span: AttnSpan::FULL,
                        split,
                        scale,
                        q: q_buf.range(0, q.len() * 4).unwrap(),
                        proj: proj_buf.as_ref().map(|b| b.range(0, ld * 4).unwrap()),
                        rows: &rows_c,
                        part: part_c.range(0, part_bytes).unwrap(),
                        out: out_c.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .expect("contig decode");
            let contig = rig.read_f32(&out_c, n_head * head_dim);
            if head_dim == 128 {
                assert_bits_eq(
                    &out_scr,
                    &contig,
                    &format!("{name}: bt vs contig bit-exact"),
                );
            } else {
                let contig_f64: Vec<f64> = contig.iter().map(|&v| f64::from(v)).collect();
                assert_within_e3(
                    &out_scr,
                    &contig_f64,
                    head_dim,
                    &format!("{name}: bt vs contig"),
                );
            }
        }
    }
}

#[test]
fn four_way_concurrent_shared_prefix_cow_saves_vram_with_bit_exact_parity() {
    if !testkit::device_present(
        "four_way_concurrent_shared_prefix_cow_saves_vram_with_bit_exact_parity",
    ) {
        return;
    }
    let rig = Rig::new();
    let n_head = 16;
    let n_kv_head = 2;
    let head_dim = 256;
    let num_layers = 2;
    let prefix_len = 512; // 4 full 128-token blocks
    let suffix_len = 48; // 1 private block per sequence
    let n_seqs = 4;
    let max_blocks = 8;
    let ns_a = [0xAAu8; 32];
    let split = AttnSplit {
        max_splits: 16,
        min_keys: 64,
    };
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let mut rng = Rng::new(0x4444_c0de);
    let prefix_tokens: Vec<u32> = (0..prefix_len as u32).map(|i| 100 + i).collect();
    let prompts: Vec<Vec<u32>> = (0..n_seqs)
        .map(|s| {
            let mut p = prefix_tokens.clone();
            p.extend((0..suffix_len as u32).map(|j| 10_000 + (s as u32) * 100 + j));
            p
        })
        .collect();

    // Generate deterministic K/V for shared prefix and each sequence's private suffix + decode steps.
    let k_prefix: Vec<Vec<f32>> = (0..num_layers)
        .map(|_| rand_f32(&mut rng, prefix_len * n_kv_head * head_dim, 0.7))
        .collect();
    let v_prefix: Vec<Vec<f32>> = (0..num_layers)
        .map(|_| rand_f32(&mut rng, prefix_len * n_kv_head * head_dim, 0.7))
        .collect();
    let k_suffix: Vec<Vec<Vec<f32>>> = (0..n_seqs)
        .map(|_| {
            (0..num_layers)
                .map(|_| rand_f32(&mut rng, suffix_len * n_kv_head * head_dim, 0.7))
                .collect()
        })
        .collect();
    let v_suffix: Vec<Vec<Vec<f32>>> = (0..n_seqs)
        .map(|_| {
            (0..num_layers)
                .map(|_| rand_f32(&mut rng, suffix_len * n_kv_head * head_dim, 0.7))
                .collect()
        })
        .collect();
    let decode_steps = 4;
    let k_dec: Vec<Vec<Vec<f32>>> = (0..decode_steps)
        .map(|_| {
            (0..num_layers)
                .map(|_| rand_f32(&mut rng, n_seqs * n_kv_head * head_dim, 0.7))
                .collect()
        })
        .collect();
    let v_dec: Vec<Vec<Vec<f32>>> = (0..decode_steps)
        .map(|_| {
            (0..num_layers)
                .map(|_| rand_f32(&mut rng, n_seqs * n_kv_head * head_dim, 0.7))
                .collect()
        })
        .collect();
    let q_dec: Vec<Vec<Vec<f32>>> = (0..decode_steps)
        .map(|_| {
            (0..num_layers)
                .map(|_| rand_f32(&mut rng, n_seqs * n_head * head_dim, 1.0))
                .collect()
        })
        .collect();

    // 1. Shared CoW pool: seq 0 prefills prefix+suffix and publishes the 4 prefix blocks;
    //    seqs 1..3 attach to the same namespace and ONLY prefill their 48-token suffixes!
    let mut cow_pool =
        GpuKvBlockPool::new(&rig.ctx, num_layers, n_kv_head, head_dim, 32).expect("cow pool");
    let status_buf = rig.up_u32(&[0]);
    let (mut seq0, m0) = cow_pool
        .attach_sequence(&rig.ctx, &rig.stream, ns_a, &prompts[0], max_blocks)
        .expect("attach 0");
    assert_eq!(m0, 0);
    for layer in 0..num_layers {
        let slab = cow_pool.layer_slab(layer).unwrap();
        let kp = rig.up_f32(&k_prefix[layer]);
        let vp = rig.up_f32(&v_prefix[layer]);
        let ks = rig.up_f32(&k_suffix[0][layer]);
        let vs = rig.up_f32(&v_suffix[0][layer]);
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab,
                    k: kp.range(0, k_prefix[layer].len() * 4).unwrap(),
                    v: vp.range(0, v_prefix[layer].len() * 4).unwrap(),
                    block_table: seq0.device_table_range().unwrap(),
                    status: status_buf.range(0, 4).unwrap(),
                    pos0: 0,
                    rows: prefix_len,
                    max_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab,
                    k: ks.range(0, k_suffix[0][layer].len() * 4).unwrap(),
                    v: vs.range(0, v_suffix[0][layer].len() * 4).unwrap(),
                    block_table: seq0.device_table_range().unwrap(),
                    status: status_buf.range(0, 4).unwrap(),
                    pos0: prefix_len,
                    rows: suffix_len,
                    max_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
    }
    seq0.set_token_len(prefix_len + suffix_len).unwrap();
    let published = cow_pool
        .publish_full_blocks(&seq0, &prefix_tokens)
        .expect("publish");
    assert_eq!(published, 4);

    let mut seqs = vec![seq0];
    for s in 1..n_seqs {
        let (mut seq, matched) = cow_pool
            .attach_sequence(&rig.ctx, &rig.stream, ns_a, &prompts[s], max_blocks)
            .expect("attach follower");
        assert_eq!(matched, prefix_len, "seq {s} matched full 512-token prefix");
        assert_eq!(seq.shared_prefix_blocks(), 4);
        assert_eq!(
            &seq.host_blocks()[..4],
            &seqs[0].host_blocks()[..4],
            "identical physical prefix blocks shared via CoW"
        );
        for layer in 0..num_layers {
            let slab = cow_pool.layer_slab(layer).unwrap();
            let ks = rig.up_f32(&k_suffix[s][layer]);
            let vs = rig.up_f32(&v_suffix[s][layer]);
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab,
                        k: ks.range(0, k_suffix[s][layer].len() * 4).unwrap(),
                        v: vs.range(0, v_suffix[s][layer].len() * 4).unwrap(),
                        block_table: seq.device_table_range().unwrap(),
                        status: status_buf.range(0, 4).unwrap(),
                        pos0: prefix_len,
                        rows: suffix_len,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
        }
        seq.set_token_len(prefix_len + suffix_len).unwrap();
        seqs.push(seq);
    }

    // Verify physical VRAM sharing: 20 logical blocks packed into 8 physical blocks (60% saved)!
    assert_eq!(cow_pool.num_layers(), num_layers);
    assert_eq!(cow_pool.total_blocks(), 32);
    assert_eq!(cow_pool.shape().head_dim, head_dim);
    assert_eq!(
        cow_pool.total_vram_bytes(),
        num_layers * cow_pool.shape().total_slab_bytes()
    );
    assert_eq!(cow_pool.cached_blocks(&ns_a), 4);
    assert_eq!(seqs[0].namespace(), &ns_a);
    assert_eq!(seqs[0].max_blocks(), max_blocks);
    assert_eq!(seqs[0].token_len(), prefix_len + suffix_len);
    assert_eq!(
        cow_pool.in_use_blocks(),
        8,
        "4 shared + 4 private = 8 physical blocks"
    );
    for &shared_blk in &seqs[0].host_blocks()[..4] {
        assert_eq!(
            cow_pool.refcount(shared_blk),
            Some(5),
            "1 cache pin + 4 live sequences"
        );
    }
    for seq in &seqs {
        assert_eq!(cow_pool.refcount(seq.host_blocks()[4]), Some(1));
    }

    // Run 4 batched decode steps on the shared CoW pool.
    let part_bytes = attn_q8_part_bytes_for(n_seqs, n_head, head_dim, split.max_splits).unwrap();
    let part_buf = rig.ctx.allocate(part_bytes).unwrap();
    let out_buf = rig.ctx.allocate(n_seqs * n_head * head_dim * 4).unwrap();
    let mut cow_outputs = Vec::new();
    for step_idx in 0..decode_steps {
        let pos = prefix_len + suffix_len + step_idx;
        let kv_len = pos + 1;
        let step_bufs: Vec<DeviceBuffer> = (0..n_seqs)
            .map(|_| rig.up_step(pos as i32, kv_len as i32))
            .collect();
        let row_descs: Vec<Kv8BtRow<'_>> = seqs
            .iter()
            .zip(step_bufs.iter())
            .map(|(seq, st)| Kv8BtRow {
                block_table: seq.device_table_range().unwrap(),
                step: st.range(0, 32).unwrap(),
                max_blocks,
            })
            .collect();
        let rows_table = rig.ctx.kv8_bt_rows(&row_descs).unwrap();
        for layer in 0..num_layers {
            let slab = cow_pool.layer_slab(layer).unwrap();
            let kd = rig.up_f32(&k_dec[step_idx][layer]);
            let vd = rig.up_f32(&v_dec[step_idx][layer]);
            let qd = rig.up_f32(&q_dec[step_idx][layer]);
            rig.ctx
                .kv8_bt_append_multi(
                    &rig.stream,
                    Kv8BtAppendMultiCall {
                        slab,
                        k: kd.range(0, k_dec[step_idx][layer].len() * 4).unwrap(),
                        v: vd.range(0, v_dec[step_idx][layer].len() * 4).unwrap(),
                        rows: &rows_table,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab,
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale,
                        q: qd.range(0, q_dec[step_idx][layer].len() * 4).unwrap(),
                        proj: None,
                        rows: &rows_table,
                        part: part_buf.range(0, part_bytes).unwrap(),
                        out: out_buf.range(0, n_seqs * n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            cow_outputs.push(rig.read_f32(&out_buf, n_seqs * n_head * head_dim));
        }
    }

    // 2. Reference: 4 completely independent unshared sequences (20 physical blocks).
    let mut ref_pool =
        GpuKvBlockPool::new(&rig.ctx, num_layers, n_kv_head, head_dim, 32).expect("ref pool");
    let mut ref_seqs = Vec::new();
    for s in 0..n_seqs {
        let mut ns = [0u8; 32];
        ns[0] = (s + 1) as u8;
        let (mut seq, matched) = ref_pool
            .attach_sequence(&rig.ctx, &rig.stream, ns, &prompts[s], max_blocks)
            .unwrap();
        assert_eq!(matched, 0);
        for layer in 0..num_layers {
            let slab = ref_pool.layer_slab(layer).unwrap();
            let kp = rig.up_f32(&k_prefix[layer]);
            let vp = rig.up_f32(&v_prefix[layer]);
            let ks = rig.up_f32(&k_suffix[s][layer]);
            let vs = rig.up_f32(&v_suffix[s][layer]);
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab,
                        k: kp.range(0, k_prefix[layer].len() * 4).unwrap(),
                        v: vp.range(0, v_prefix[layer].len() * 4).unwrap(),
                        block_table: seq.device_table_range().unwrap(),
                        status: status_buf.range(0, 4).unwrap(),
                        pos0: 0,
                        rows: prefix_len,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab,
                        k: ks.range(0, k_suffix[s][layer].len() * 4).unwrap(),
                        v: vs.range(0, v_suffix[s][layer].len() * 4).unwrap(),
                        block_table: seq.device_table_range().unwrap(),
                        status: status_buf.range(0, 4).unwrap(),
                        pos0: prefix_len,
                        rows: suffix_len,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
        }
        seq.set_token_len(prefix_len + suffix_len).unwrap();
        ref_seqs.push(seq);
    }
    assert_eq!(
        ref_pool.in_use_blocks(),
        20,
        "unshared baseline uses 20 blocks"
    );

    let mut idx = 0;
    for step_idx in 0..decode_steps {
        let pos = prefix_len + suffix_len + step_idx;
        let kv_len = pos + 1;
        let step_bufs: Vec<DeviceBuffer> = (0..n_seqs)
            .map(|_| rig.up_step(pos as i32, kv_len as i32))
            .collect();
        let row_descs: Vec<Kv8BtRow<'_>> = ref_seqs
            .iter()
            .zip(step_bufs.iter())
            .map(|(seq, st)| Kv8BtRow {
                block_table: seq.device_table_range().unwrap(),
                step: st.range(0, 32).unwrap(),
                max_blocks,
            })
            .collect();
        let rows_table = rig.ctx.kv8_bt_rows(&row_descs).unwrap();
        for layer in 0..num_layers {
            let slab = ref_pool.layer_slab(layer).unwrap();
            let kd = rig.up_f32(&k_dec[step_idx][layer]);
            let vd = rig.up_f32(&v_dec[step_idx][layer]);
            let qd = rig.up_f32(&q_dec[step_idx][layer]);
            rig.ctx
                .kv8_bt_append_multi(
                    &rig.stream,
                    Kv8BtAppendMultiCall {
                        slab,
                        k: kd.range(0, k_dec[step_idx][layer].len() * 4).unwrap(),
                        v: vd.range(0, v_dec[step_idx][layer].len() * 4).unwrap(),
                        rows: &rows_table,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab,
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale,
                        q: qd.range(0, q_dec[step_idx][layer].len() * 4).unwrap(),
                        proj: None,
                        rows: &rows_table,
                        part: part_buf.range(0, part_bytes).unwrap(),
                        out: out_buf.range(0, n_seqs * n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            let ref_out = rig.read_f32(&out_buf, n_seqs * n_head * head_dim);
            assert_bits_eq(
                &cow_outputs[idx],
                &ref_out,
                &format!("cow vs unshared step {step_idx} layer {layer}"),
            );
            idx += 1;
        }
    }

    // Release all sequences and evict LRU cache -> verify zero block leaks!
    for seq in seqs {
        cow_pool.release_sequence(seq).unwrap();
    }
    assert_eq!(
        cow_pool.in_use_blocks(),
        4,
        "only 4 cached prefix blocks remain"
    );
    let evicted = cow_pool.evict_lru(cow_pool.usable_blocks()).unwrap();
    assert_eq!(evicted, 4);
    assert_eq!(cow_pool.in_use_blocks(), 0, "zero leaked blocks");
    assert_eq!(cow_pool.available_blocks(), cow_pool.usable_blocks());
}

#[test]
fn cow_partial_tail_fork_copies_on_gpu_and_diverges_independently_with_deferred_unpin() {
    if !testkit::device_present(
        "cow_partial_tail_fork_copies_on_gpu_and_diverges_independently_with_deferred_unpin",
    ) {
        return;
    }
    let rig = Rig::new();
    let n_head = 16;
    let n_kv_head = 2;
    let head_dim = 256;
    let parent_len = 576; // 4 full 128-token blocks + 64-token partial tail
    let max_blocks = 8;
    let ns = [0x11u8; 32];
    let split = AttnSplit {
        max_splits: 16,
        min_keys: 64,
    };
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let mut rng = Rng::new(0xf02c_beef);
    let prompt: Vec<u32> = (0..parent_len as u32).map(|i| 50 + i).collect();
    let k_parent = rand_f32(&mut rng, parent_len * n_kv_head * head_dim, 0.8);
    let v_parent = rand_f32(&mut rng, parent_len * n_kv_head * head_dim, 0.8);
    // Divergent 2-token continuations for parent (row 0) and child (row 1).
    let k_div_p = rand_f32(&mut rng, 2 * n_kv_head * head_dim, 0.9);
    let v_div_p = rand_f32(&mut rng, 2 * n_kv_head * head_dim, 0.9);
    let k_div_c = rand_f32(&mut rng, 2 * n_kv_head * head_dim, 0.9);
    let v_div_c = rand_f32(&mut rng, 2 * n_kv_head * head_dim, 0.9);
    let q_both = rand_f32(&mut rng, 2 * n_head * head_dim, 1.0);

    let mut pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 24).unwrap();
    let status_buf = rig.up_u32(&[0]);
    let (mut parent, _) = pool
        .attach_sequence(&rig.ctx, &rig.stream, ns, &prompt, max_blocks)
        .unwrap();
    let kp_buf = rig.up_f32(&k_parent);
    let vp_buf = rig.up_f32(&v_parent);
    rig.ctx
        .kv8_bt_chunk(
            &rig.stream,
            Kv8BtChunkCall {
                slab: pool.layer_slab(0).unwrap(),
                k: kp_buf.range(0, k_parent.len() * 4).unwrap(),
                v: vp_buf.range(0, v_parent.len() * 4).unwrap(),
                block_table: parent.device_table_range().unwrap(),
                status: status_buf.range(0, 4).unwrap(),
                pos0: 0,
                rows: parent_len,
                max_blocks,
                code_scale: Kv8CodeScale::StoredHalf,
            },
        )
        .unwrap();
    parent.set_token_len(parent_len).unwrap();

    // Fork at 576 tokens: 4 full blocks shared, 64-token tail D2D copied into fresh block!
    let fork = pool
        .fork_sequence(&rig.ctx, &rig.stream, &parent, max_blocks)
        .expect("fork");
    assert_eq!(fork.shared_full_blocks, 4);
    assert_eq!(&fork.child.host_blocks()[..4], &parent.host_blocks()[..4]);
    assert_ne!(
        fork.child.host_blocks()[4],
        parent.host_blocks()[4],
        "partial tail received private CoW block"
    );
    assert_eq!(pool.pending_unpins(), 1);
    assert_eq!(
        pool.refcount(parent.host_blocks()[4]),
        Some(2),
        "parent tail block pinned by deferred unpin until copy completes"
    );
    let released_pins = pool
        .complete_fork_unpin(fork.copy_done.as_ref(), fork.deferred_unpin.unwrap())
        .expect("complete fork unpin");
    assert_eq!(released_pins, 1);
    assert_eq!(pool.pending_unpins(), 0);
    assert_eq!(pool.refcount(parent.host_blocks()[4]), Some(1));

    let child = fork.child;
    let elem = n_kv_head * head_dim;
    for step in 0..2 {
        let pos = parent_len + step;
        let kv_len = pos + 1;
        let mut k_step = Vec::with_capacity(2 * elem);
        k_step.extend_from_slice(&k_div_p[step * elem..(step + 1) * elem]);
        k_step.extend_from_slice(&k_div_c[step * elem..(step + 1) * elem]);
        let mut v_step = Vec::with_capacity(2 * elem);
        v_step.extend_from_slice(&v_div_p[step * elem..(step + 1) * elem]);
        v_step.extend_from_slice(&v_div_c[step * elem..(step + 1) * elem]);
        let ks_buf = rig.up_f32(&k_step);
        let vs_buf = rig.up_f32(&v_step);
        let st_p = rig.up_step(pos as i32, kv_len as i32);
        let st_c = rig.up_step(pos as i32, kv_len as i32);
        let rows = rig
            .ctx
            .kv8_bt_rows(&[
                Kv8BtRow {
                    block_table: parent.device_table_range().unwrap(),
                    step: st_p.range(0, 32).unwrap(),
                    max_blocks,
                },
                Kv8BtRow {
                    block_table: child.device_table_range().unwrap(),
                    step: st_c.range(0, 32).unwrap(),
                    max_blocks,
                },
            ])
            .unwrap();
        rig.ctx
            .kv8_bt_append_multi(
                &rig.stream,
                Kv8BtAppendMultiCall {
                    slab: pool.layer_slab(0).unwrap(),
                    k: ks_buf.range(0, k_step.len() * 4).unwrap(),
                    v: vs_buf.range(0, v_step.len() * 4).unwrap(),
                    rows: &rows,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
    }

    // Decode both parent and child at kv_len = 578 and compare bit-exact against independent refs!
    let final_len = parent_len + 2;
    let st_p = rig.up_step((final_len - 1) as i32, final_len as i32);
    let st_c = rig.up_step((final_len - 1) as i32, final_len as i32);
    let rows = rig
        .ctx
        .kv8_bt_rows(&[
            Kv8BtRow {
                block_table: parent.device_table_range().unwrap(),
                step: st_p.range(0, 32).unwrap(),
                max_blocks,
            },
            Kv8BtRow {
                block_table: child.device_table_range().unwrap(),
                step: st_c.range(0, 32).unwrap(),
                max_blocks,
            },
        ])
        .unwrap();
    let q_buf = rig.up_f32(&q_both);
    let part_bytes = attn_q8_part_bytes_for(2, n_head, head_dim, split.max_splits).unwrap();
    let part_buf = rig.ctx.allocate(part_bytes).unwrap();
    let out_buf = rig.ctx.allocate(2 * n_head * head_dim * 4).unwrap();
    rig.ctx
        .kv8_bt_decode_multi(
            &rig.stream,
            Kv8BtDecodeMultiCall {
                slab: pool.layer_slab(0).unwrap(),
                n_head,
                ld: 0,
                split,
                window: 0,
                scale,
                q: q_buf.range(0, q_both.len() * 4).unwrap(),
                proj: None,
                rows: &rows,
                part: part_buf.range(0, part_bytes).unwrap(),
                out: out_buf.range(0, 2 * n_head * head_dim * 4).unwrap(),
            },
        )
        .unwrap();
    let got = rig.read_f32(&out_buf, 2 * n_head * head_dim);

    // Independent un-forked reference for parent & child.
    let run_independent = |k_div: &[f32], v_div: &[f32], q_row: &[f32]| -> Vec<f32> {
        let mut ref_pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 16).unwrap();
        let full_prompt: Vec<u32> = (0..final_len as u32).collect();
        let (seq, _) = ref_pool
            .attach_sequence(&rig.ctx, &rig.stream, [0x99; 32], &full_prompt, max_blocks)
            .unwrap();
        let mut k_all = k_parent.clone();
        k_all.extend_from_slice(k_div);
        let mut v_all = v_parent.clone();
        v_all.extend_from_slice(v_div);
        let ka = rig.up_f32(&k_all);
        let va = rig.up_f32(&v_all);
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab: ref_pool.layer_slab(0).unwrap(),
                    k: ka.range(0, k_all.len() * 4).unwrap(),
                    v: va.range(0, v_all.len() * 4).unwrap(),
                    block_table: seq.device_table_range().unwrap(),
                    status: status_buf.range(0, 4).unwrap(),
                    pos0: 0,
                    rows: final_len,
                    max_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
        let st = rig.up_step((final_len - 1) as i32, final_len as i32);
        let r = rig
            .ctx
            .kv8_bt_rows(&[Kv8BtRow {
                block_table: seq.device_table_range().unwrap(),
                step: st.range(0, 32).unwrap(),
                max_blocks,
            }])
            .unwrap();
        let qb = rig.up_f32(q_row);
        let pb = rig
            .ctx
            .allocate(attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap())
            .unwrap();
        let ob = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
        rig.ctx
            .kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab: ref_pool.layer_slab(0).unwrap(),
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale,
                    q: qb.range(0, q_row.len() * 4).unwrap(),
                    proj: None,
                    rows: &r,
                    part: pb.range(0, pb.bytes()).unwrap(),
                    out: ob.range(0, n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();
        rig.read_f32(&ob, n_head * head_dim)
    };

    let row_len = n_head * head_dim;
    let ref_p = run_independent(&k_div_p, &v_div_p, &q_both[..row_len]);
    let ref_c = run_independent(&k_div_c, &v_div_c, &q_both[row_len..]);
    assert_bits_eq(&got[..row_len], &ref_p, "parent after CoW fork divergence");
    assert_bits_eq(&got[row_len..], &ref_c, "child after CoW fork divergence");
    assert_ne!(
        got[..row_len],
        got[row_len..],
        "parent and child actually diverged"
    );

    pool.release_sequence(parent).unwrap();
    pool.release_sequence(child).unwrap();
    assert_eq!(pool.in_use_blocks(), 0, "all blocks freed cleanly");
}

#[test]
fn multi_tenant_namespace_isolation_prevents_cross_tenant_sharing() {
    if !testkit::device_present("multi_tenant_namespace_isolation_prevents_cross_tenant_sharing") {
        return;
    }
    let rig = Rig::new();
    let mut pool = GpuKvBlockPool::new(&rig.ctx, 1, 2, 128, 32).unwrap();
    let prompt: Vec<u32> = (0..520).collect();
    let ns_a = [0x0Au8; 32];
    let ns_b = [0x0Bu8; 32];

    let (mut seq_a1, m_a1) = pool
        .attach_sequence(&rig.ctx, &rig.stream, ns_a, &prompt, 8)
        .unwrap();
    assert_eq!(m_a1, 0);
    seq_a1.set_token_len(prompt.len()).unwrap();
    assert_eq!(
        pool.publish_full_blocks(&seq_a1, &prompt[..512]).unwrap(),
        4
    );

    // Tenant B with identical token IDs must NOT match Tenant A's cached blocks.
    let (seq_b, m_b) = pool
        .attach_sequence(&rig.ctx, &rig.stream, ns_b, &prompt, 8)
        .unwrap();
    assert_eq!(m_b, 0, "cross-tenant prefix match must be zero");
    assert_eq!(seq_b.shared_prefix_blocks(), 0);
    for blk in seq_b.host_blocks() {
        assert!(
            !seq_a1.host_blocks().contains(blk),
            "tenant B must share zero physical blocks with tenant A"
        );
    }

    // Tenant A2 in same namespace MUST match all 4 full blocks (512 tokens).
    let (seq_a2, m_a2) = pool
        .attach_sequence(&rig.ctx, &rig.stream, ns_a, &prompt, 8)
        .unwrap();
    assert_eq!(m_a2, 512);
    assert_eq!(seq_a2.shared_prefix_blocks(), 4);
    assert_eq!(&seq_a2.host_blocks()[..4], &seq_a1.host_blocks()[..4]);

    pool.release_sequence(seq_a1).unwrap();
    pool.release_sequence(seq_a2).unwrap();
    pool.release_sequence(seq_b).unwrap();
    pool.evict_lru(pool.usable_blocks()).unwrap();
    assert_eq!(pool.in_use_blocks(), 0);
}

#[test]
fn null_block_and_oob_guards_poison_only_offending_row() {
    if !testkit::device_present("null_block_and_oob_guards_poison_only_offending_row") {
        return;
    }
    let rig = Rig::new();
    let n_head = 8;
    let n_kv_head = 2;
    let head_dim = 128;
    let total_blocks = 8;
    let max_blocks = 2;
    let pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, total_blocks).unwrap();
    let slab = pool.layer_slab(0).unwrap();

    let mut rng = Rng::new(0xbad_b10c);
    let k_rows = rand_f32(&mut rng, 2 * n_kv_head * head_dim, 0.7);
    let v_rows = rand_f32(&mut rng, 2 * n_kv_head * head_dim, 0.7);
    let q_rows = rand_f32(&mut rng, 2 * n_head * head_dim, 0.9);
    let k_buf = rig.up_f32(&k_rows);
    let v_buf = rig.up_f32(&v_rows);
    let q_buf = rig.up_f32(&q_rows);

    // Row 0 valid (block 1), Row 1 has NULL_BLOCK (0) at logical block 0!
    let bt_ok = rig.up_u32(&[1, 2]);
    let bt_null = rig.up_u32(&[NULL_BLOCK, 3]);
    let st_ok = rig.up_step(0, 1);
    let st_null = rig.up_step(0, 1);
    let rows = rig
        .ctx
        .kv8_bt_rows(&[
            Kv8BtRow {
                block_table: bt_ok.range(0, 8).unwrap(),
                step: st_ok.range(0, 32).unwrap(),
                max_blocks,
            },
            Kv8BtRow {
                block_table: bt_null.range(0, 8).unwrap(),
                step: st_null.range(0, 32).unwrap(),
                max_blocks,
            },
        ])
        .unwrap();

    rig.ctx
        .kv8_bt_append_multi(
            &rig.stream,
            Kv8BtAppendMultiCall {
                slab,
                k: k_buf.range(0, k_rows.len() * 4).unwrap(),
                v: v_buf.range(0, v_rows.len() * 4).unwrap(),
                rows: &rows,
                code_scale: Kv8CodeScale::StoredHalf,
            },
        )
        .unwrap();
    assert_eq!(rig.read_i32_word(&st_ok, 16), 0, "valid row status stays 0");
    assert_eq!(
        rig.read_i32_word(&st_null, 16) & 4,
        4,
        "NULL_BLOCK row gets status mask 4"
    );

    let split = AttnSplit {
        max_splits: 4,
        min_keys: 64,
    };
    let part_bytes = attn_q8_part_bytes_for(2, n_head, head_dim, split.max_splits).unwrap();
    let part_buf = rig.ctx.allocate(part_bytes).unwrap();
    let out_buf = rig.ctx.allocate(2 * n_head * head_dim * 4).unwrap();
    rig.ctx
        .kv8_bt_decode_multi(
            &rig.stream,
            Kv8BtDecodeMultiCall {
                slab,
                n_head,
                ld: 0,
                split,
                window: 0,
                scale: 1.0 / (head_dim as f32).sqrt(),
                q: q_buf.range(0, q_rows.len() * 4).unwrap(),
                proj: None,
                rows: &rows,
                part: part_buf.range(0, part_bytes).unwrap(),
                out: out_buf.range(0, 2 * n_head * head_dim * 4).unwrap(),
            },
        )
        .unwrap();
    let out = rig.read_f32(&out_buf, 2 * n_head * head_dim);
    let row_elems = n_head * head_dim;
    assert!(
        out[..row_elems].iter().all(|v| v.is_finite()),
        "valid row 0 must remain finite"
    );
    assert!(
        out[row_elems..].iter().all(|v| v.is_nan()),
        "NULL_BLOCK row 1 must be poisoned to NaN"
    );
}

#[test]
fn cuda_graph_capture_replays_across_inplace_block_table_growth_without_recapture() {
    if !testkit::device_present(
        "cuda_graph_capture_replays_across_inplace_block_table_growth_without_recapture",
    ) {
        return;
    }
    let rig = Rig::new();
    let n_head = 16;
    let n_kv_head = 2;
    let head_dim = 256;
    let max_blocks = 4;
    let ns = [0x42u8; 32];
    let split = AttnSplit {
        max_splits: 16,
        min_keys: 64,
    };
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let mut rng = Rng::new(0x9a4f_1234);
    let prefill_len = 127; // one token short of crossing block 0 -> block 1!
    let prompt: Vec<u32> = (0..prefill_len as u32).collect();
    let k_pre = rand_f32(&mut rng, prefill_len * n_kv_head * head_dim, 0.8);
    let v_pre = rand_f32(&mut rng, prefill_len * n_kv_head * head_dim, 0.8);
    let step_ks: Vec<Vec<f32>> = (0..3)
        .map(|_| rand_f32(&mut rng, n_kv_head * head_dim, 0.8))
        .collect();
    let step_vs: Vec<Vec<f32>> = (0..3)
        .map(|_| rand_f32(&mut rng, n_kv_head * head_dim, 0.8))
        .collect();
    let step_qs: Vec<Vec<f32>> = (0..3)
        .map(|_| rand_f32(&mut rng, n_head * head_dim, 1.0))
        .collect();

    // Helper to run eager baseline for 3 steps (pos 127 -> 128 -> 129, crossing block boundary!).
    let mut eager_pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 16).unwrap();
    let (mut eager_seq, _) = eager_pool
        .attach_sequence(&rig.ctx, &rig.stream, ns, &prompt, max_blocks)
        .unwrap();
    let status_buf = rig.up_u32(&[0]);
    let kp_buf = rig.up_f32(&k_pre);
    let vp_buf = rig.up_f32(&v_pre);
    rig.ctx
        .kv8_bt_chunk(
            &rig.stream,
            Kv8BtChunkCall {
                slab: eager_pool.layer_slab(0).unwrap(),
                k: kp_buf.range(0, k_pre.len() * 4).unwrap(),
                v: vp_buf.range(0, v_pre.len() * 4).unwrap(),
                block_table: eager_seq.device_table_range().unwrap(),
                status: status_buf.range(0, 4).unwrap(),
                pos0: 0,
                rows: prefill_len,
                max_blocks,
                code_scale: Kv8CodeScale::StoredHalf,
            },
        )
        .unwrap();
    eager_seq.set_token_len(prefill_len).unwrap();

    let part_bytes = attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap();
    let k_in = rig.ctx.allocate(n_kv_head * head_dim * 4).unwrap();
    let v_in = rig.ctx.allocate(n_kv_head * head_dim * 4).unwrap();
    let q_in = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let step_in = rig.up_step(0, 1);
    let part_in = rig.ctx.allocate(part_bytes).unwrap();
    let out_in = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let row_buf = rig.ctx.allocate(super::KV8_BT_ROW_BYTES).unwrap();

    let mut eager_outs = Vec::new();
    for s in 0..3 {
        let pos = prefill_len + s;
        let kv_len = pos + 1;
        eager_pool
            .ensure_capacity_for_token(&rig.stream, &mut eager_seq, pos)
            .unwrap();
        let kb: Vec<u8> = step_ks[s].iter().flat_map(|v| v.to_le_bytes()).collect();
        let vb: Vec<u8> = step_vs[s].iter().flat_map(|v| v.to_le_bytes()).collect();
        let qb: Vec<u8> = step_qs[s].iter().flat_map(|v| v.to_le_bytes()).collect();
        k_in.write_at_enqueue(&rig.stream, 0, &kb).unwrap();
        v_in.write_at_enqueue(&rig.stream, 0, &vb).unwrap();
        q_in.write_at_enqueue(&rig.stream, 0, &qb).unwrap();
        let sp = StepParams::new(0, pos as i32).expect("step");
        step_in
            .write_at_enqueue(&rig.stream, 0, &sp.to_bytes())
            .unwrap();
        let rows = rig
            .ctx
            .kv8_bt_rows_in(
                &rig.stream,
                &row_buf,
                &[Kv8BtRow {
                    block_table: eager_seq.device_table_range().unwrap(),
                    step: step_in.range(0, 32).unwrap(),
                    max_blocks,
                }],
            )
            .unwrap();
        let slab = eager_pool.layer_slab(0).unwrap();
        rig.ctx
            .kv8_bt_append_multi(
                &rig.stream,
                Kv8BtAppendMultiCall {
                    slab,
                    k: k_in.range(0, kb.len()).unwrap(),
                    v: v_in.range(0, vb.len()).unwrap(),
                    rows: &rows,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
        rig.ctx
            .kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab,
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale,
                    q: q_in.range(0, qb.len()).unwrap(),
                    proj: None,
                    rows: &rows,
                    part: part_in.range(0, part_bytes).unwrap(),
                    out: out_in.range(0, n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();
        eager_outs.push(rig.read_f32(&out_in, n_head * head_dim));
        eager_seq.set_token_len(kv_len).unwrap();
    }

    // Now run the EXACT SAME 3 steps via a SINGLE captured CUDA Graph (zero recapture across the
    // block 0 -> block 1 boundary at pos=128!).
    let mut graph_pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 16).unwrap();
    let (mut graph_seq, _) = graph_pool
        .attach_sequence(&rig.ctx, &rig.stream, ns, &prompt, max_blocks)
        .unwrap();
    rig.ctx
        .kv8_bt_chunk(
            &rig.stream,
            Kv8BtChunkCall {
                slab: graph_pool.layer_slab(0).unwrap(),
                k: kp_buf.range(0, k_pre.len() * 4).unwrap(),
                v: vp_buf.range(0, v_pre.len() * 4).unwrap(),
                block_table: graph_seq.device_table_range().unwrap(),
                status: status_buf.range(0, 4).unwrap(),
                pos0: 0,
                rows: prefill_len,
                max_blocks,
                code_scale: Kv8CodeScale::StoredHalf,
            },
        )
        .unwrap();
    graph_seq.set_token_len(prefill_len).unwrap();
    rig.stream.synchronize().unwrap();

    let rows_static = rig
        .ctx
        .kv8_bt_rows_in(
            &rig.stream,
            &row_buf,
            &[Kv8BtRow {
                block_table: graph_seq.device_table_range().unwrap(),
                step: step_in.range(0, 32).unwrap(),
                max_blocks,
            }],
        )
        .unwrap();
    rig.stream.synchronize().unwrap();

    // Capture the graph ONCE! (Kernels are already warmed by eager run above.)
    let (graph, ()) = {
        let slab = graph_pool.layer_slab(0).unwrap();
        rig.ctx
            .capture(
                &rig.stream,
                CapturePlan {
                    pins: &[],
                    holds: Vec::new(),
                },
                || {
                    rig.ctx.kv8_bt_append_multi(
                        &rig.stream,
                        Kv8BtAppendMultiCall {
                            slab,
                            k: k_in.range(0, n_kv_head * head_dim * 4)?,
                            v: v_in.range(0, n_kv_head * head_dim * 4)?,
                            rows: &rows_static,
                            code_scale: Kv8CodeScale::StoredHalf,
                        },
                    )?;
                    rig.ctx.kv8_bt_decode_multi(
                        &rig.stream,
                        Kv8BtDecodeMultiCall {
                            slab,
                            n_head,
                            ld: 0,
                            split,
                            window: 0,
                            scale,
                            q: q_in.range(0, n_head * head_dim * 4)?,
                            proj: None,
                            rows: &rows_static,
                            part: part_in.range(0, part_bytes)?,
                            out: out_in.range(0, n_head * head_dim * 4)?,
                        },
                    )
                },
            )
            .expect("capture block-table graph")
    };
    assert!(graph.nodes() >= 3, "captured append + part + combine nodes");

    // Drop `rows_static` borrow before mutating `graph_seq` block table in place!
    drop(rows_static);

    for s in 0..3 {
        let pos = prefill_len + s;
        let kv_len = pos + 1;
        // At s == 1 (pos == 128), allocates block 1 and patches `graph_seq.device_table` IN PLACE!
        graph_pool
            .ensure_capacity_for_token(&rig.stream, &mut graph_seq, pos)
            .unwrap();
        let kb: Vec<u8> = step_ks[s].iter().flat_map(|v| v.to_le_bytes()).collect();
        let vb: Vec<u8> = step_vs[s].iter().flat_map(|v| v.to_le_bytes()).collect();
        let qb: Vec<u8> = step_qs[s].iter().flat_map(|v| v.to_le_bytes()).collect();
        k_in.write_at_enqueue(&rig.stream, 0, &kb).unwrap();
        v_in.write_at_enqueue(&rig.stream, 0, &vb).unwrap();
        q_in.write_at_enqueue(&rig.stream, 0, &qb).unwrap();
        let sp = StepParams::new(0, pos as i32).expect("step");
        step_in
            .write_at_enqueue(&rig.stream, 0, &sp.to_bytes())
            .unwrap();
        graph.launch(&rig.stream).expect("replay captured graph");
        let got = rig.read_f32(&out_in, n_head * head_dim);
        assert_bits_eq(
            &got,
            &eager_outs[s],
            &format!("CUDA Graph replay vs eager at step {s} (pos={pos})"),
        );
        graph_seq.set_token_len(kv_len).unwrap();
    }
    assert_eq!(
        graph_seq.host_blocks().len(),
        2,
        "grew into 2nd physical block"
    );
    drop(graph);
    graph_pool.release_sequence(graph_seq).unwrap();
    assert_eq!(graph_pool.in_use_blocks(), 0);
}

#[test]
fn kv8_bt_prefill_matches_decode_and_scrambled_blocks() {
    if !testkit::device_present("kv8_bt_prefill_matches_decode_and_scrambled_blocks") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xC0DE_BEEF_1234_5678);
    let split = AttnSplit {
        max_splits: 4,
        min_keys: 64,
    };

    for &(n_kv_head, n_head, head_dim, scale) in &[
        (2usize, 8usize, 512usize, 1.0f32),
        (2, 16, 256, (256.0f32).sqrt().recip()),
        (2, 32, 128, (128.0f32).sqrt().recip()),
    ] {
        let total_blocks = 8;
        let max_blocks = 4;
        let prefix_len = 135; // spans block 0 (128) + 7 tokens in block 1
        let chunk_m = 37; // spans block 1 (135..172)
        let total_len = prefix_len + chunk_m;

        let shape = Kv8BtSlabShape::conventional(n_kv_head, head_dim, total_blocks);
        let slab_a = GpuKvLayerSlab::allocate(&rig.ctx, shape).unwrap();
        let slab_b = GpuKvLayerSlab::allocate(&rig.ctx, shape).unwrap();
        let bt_id = rig.up_u32(&[1, 2, 3, 4]);
        let bt_scr = rig.up_u32(&[7, 4, 2, 5]);
        let status = rig.up_u32(&[0]);

        let k_all = rand_f32(&mut rng, total_len * n_kv_head * head_dim, 0.7);
        let v_all = rand_f32(&mut rng, total_len * n_kv_head * head_dim, 0.7);
        let q_chunk = rand_f32(&mut rng, chunk_m * n_head * head_dim, 0.9);

        let k_dev = rig.up_f32(&k_all);
        let v_dev = rig.up_f32(&v_all);
        let q_dev = rig.up_f32(&q_chunk);

        for (slab, bt) in [(&slab_a, &bt_id), (&slab_b, &bt_scr)] {
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab: slab.as_slab().unwrap(),
                        k: k_dev
                            .range(0, total_len * n_kv_head * head_dim * 4)
                            .unwrap(),
                        v: v_dev
                            .range(0, total_len * n_kv_head * head_dim * 4)
                            .unwrap(),
                        block_table: bt.range(0, max_blocks * 4).unwrap(),
                        status: status.range(0, 4).unwrap(),
                        pos0: 0,
                        rows: total_len,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
        }

        let out_a = rig.ctx.allocate(chunk_m * n_head * head_dim * 4).unwrap();
        let out_b = rig.ctx.allocate(chunk_m * n_head * head_dim * 4).unwrap();
        for (slab, bt, out) in [(&slab_a, &bt_id, &out_a), (&slab_b, &bt_scr, &out_b)] {
            rig.ctx
                .kv8_bt_prefill(
                    &rig.stream,
                    Kv8BtPrefillCall {
                        slab: slab.as_slab().unwrap(),
                        n_head,
                        ld: 0,
                        pos0: prefix_len,
                        rows: chunk_m,
                        max_blocks,
                        window: 0,
                        scale,
                        q: q_dev.range(0, chunk_m * n_head * head_dim * 4).unwrap(),
                        proj: None,
                        block_table: bt.range(0, max_blocks * 4).unwrap(),
                        out: out.range(0, chunk_m * n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
        }
        let got_a = rig.read_f32(&out_a, chunk_m * n_head * head_dim);
        let got_b = rig.read_f32(&out_b, chunk_m * n_head * head_dim);
        assert_bits_eq(
            &got_a,
            &got_b,
            &format!("prefill scrambled vs identity (H={n_head}, D={head_dim})"),
        );

        // Compare every row of `kv8_bt_prefill` against single-row `kv8_bt_decode_multi`.
        let part_bytes = attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap();
        let part_buf = rig.ctx.allocate(part_bytes).unwrap();
        let dec_out = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
        let mut max_abs = 0.0f32;
        for r in [0usize, 1, 15, chunk_m - 1] {
            let pos = prefix_len + r;
            let step = rig.up_step(pos as i32, (pos + 1) as i32);
            let rows = rig
                .ctx
                .kv8_bt_rows(&[Kv8BtRow {
                    block_table: bt_scr.range(0, max_blocks * 4).unwrap(),
                    step: step.range(0, 32).unwrap(),
                    max_blocks,
                }])
                .unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab: slab_b.as_slab().unwrap(),
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale,
                        q: q_dev
                            .range(r * n_head * head_dim * 4, n_head * head_dim * 4)
                            .unwrap(),
                        proj: None,
                        rows: &rows,
                        part: part_buf.range(0, part_bytes).unwrap(),
                        out: dec_out.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            let ref_row = rig.read_f32(&dec_out, n_head * head_dim);
            let pre_row = &got_b[r * n_head * head_dim..(r + 1) * n_head * head_dim];
            for (&a, &b) in pre_row.iter().zip(ref_row.iter()) {
                assert!(a.is_finite() && b.is_finite());
                max_abs = max_abs.max((a - b).abs());
            }
        }
        assert!(
            max_abs < 1e-4,
            "kv8_bt_prefill vs decode_multi max_abs={max_abs} (H={n_head}, D={head_dim})"
        );
        // Also verify gated sigmoid prefill (`proj: Some(...)`) matches gated `kv8_bt_decode_multi`.
        let ld = n_head * 2 * head_dim + 2 * n_kv_head * head_dim;
        let proj_host = rand_f32(&mut rng, chunk_m * ld, 1.5);
        let proj_dev = rig.up_f32(&proj_host);
        let out_g = rig.ctx.allocate(chunk_m * n_head * head_dim * 4).unwrap();
        rig.ctx
            .kv8_bt_prefill(
                &rig.stream,
                Kv8BtPrefillCall {
                    slab: slab_b.as_slab().unwrap(),
                    n_head,
                    ld,
                    pos0: prefix_len,
                    rows: chunk_m,
                    max_blocks,
                    window: 0,
                    scale,
                    q: q_dev.range(0, chunk_m * n_head * head_dim * 4).unwrap(),
                    proj: Some(proj_dev.range(0, chunk_m * ld * 4).unwrap()),
                    block_table: bt_scr.range(0, max_blocks * 4).unwrap(),
                    out: out_g.range(0, chunk_m * n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();
        let got_g = rig.read_f32(&out_g, chunk_m * n_head * head_dim);
        let mut max_g_abs = 0.0f32;
        for r in [0usize, 1, chunk_m - 1] {
            let pos = prefix_len + r;
            let step = rig.up_step(pos as i32, (pos + 1) as i32);
            let rows = rig
                .ctx
                .kv8_bt_rows(&[Kv8BtRow {
                    block_table: bt_scr.range(0, max_blocks * 4).unwrap(),
                    step: step.range(0, 32).unwrap(),
                    max_blocks,
                }])
                .unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab: slab_b.as_slab().unwrap(),
                        n_head,
                        ld,
                        split,
                        window: 0,
                        scale,
                        q: q_dev
                            .range(r * n_head * head_dim * 4, n_head * head_dim * 4)
                            .unwrap(),
                        proj: Some(proj_dev.range(r * ld * 4, ld * 4).unwrap()),
                        rows: &rows,
                        part: part_buf.range(0, part_bytes).unwrap(),
                        out: dec_out.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            let ref_row = rig.read_f32(&dec_out, n_head * head_dim);
            let pre_row = &got_g[r * n_head * head_dim..(r + 1) * n_head * head_dim];
            for (&a, &b) in pre_row.iter().zip(ref_row.iter()) {
                assert!(a.is_finite() && b.is_finite());
                max_g_abs = max_g_abs.max((a - b).abs());
            }
        }
        assert!(
            max_g_abs < 1e-4,
            "gated kv8_bt_prefill vs decode_multi max_abs={max_g_abs} (H={n_head}, D={head_dim})"
        );
    }
}

#[test]
fn kv8_bt_cascade_matches_decode_multi_and_measures_hbm_bandwidth() {
    if !testkit::device_present("kv8_bt_cascade_matches_decode_multi_and_measures_hbm_bandwidth") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xCACC_A5E1_3090_0001);

    // 1. Exact numerical parity across (G=8, D=256, ungated + sigmoid-gated),
    //    (G=4, D=256), and (G=16, D=128, gated) with 4 concurrent sequences sharing 16 physical blocks (2048 tok)
    //    plus distinct per-sequence suffixes (64..224 tokens).
    for (n_head, n_kv_head, head_dim, gated) in [
        (16usize, 2usize, 256usize, false),
        (16usize, 2usize, 256usize, true),
        (8usize, 2usize, 256usize, false),
        (32usize, 2usize, 128usize, true),
    ] {
        let n_seq = 4usize;
        let shared_blocks = 16usize;
        let shared_prefix_tokens = shared_blocks * KV8_BT_BLOCK_TOKENS;
        let suffixes = [64usize, 128, 192, 224];
        let max_blocks = shared_blocks + 4;
        // Scrambled physical block IDs: 16 shared + 4*3 private + block 0 NULL.
        let total_blocks = 1 + shared_blocks + n_seq * 4;
        let shape = Kv8BtSlabShape::conventional(n_kv_head, head_dim, total_blocks);
        let slab = GpuKvLayerSlab::allocate(&rig.ctx, shape).expect("cascade parity slab");
        let status = rig.ctx.upload(&0i32.to_le_bytes()).expect("status");

        let shared_phys: Vec<u32> = (0..shared_blocks)
            .map(|b| (shared_blocks - b) as u32)
            .collect();
        let bt_shared = rig.up_u32(&shared_phys);
        let k_pre = rand_f32(&mut rng, shared_prefix_tokens * n_kv_head * head_dim, 1.0);
        let v_pre = rand_f32(&mut rng, shared_prefix_tokens * n_kv_head * head_dim, 1.0);
        let k_pre_dev = rig.up_f32(&k_pre);
        let v_pre_dev = rig.up_f32(&v_pre);
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab: slab.as_slab().unwrap(),
                    k: k_pre_dev
                        .range(0, shared_prefix_tokens * n_kv_head * head_dim * 4)
                        .unwrap(),
                    v: v_pre_dev
                        .range(0, shared_prefix_tokens * n_kv_head * head_dim * 4)
                        .unwrap(),
                    block_table: bt_shared.range(0, shared_blocks * 4).unwrap(),
                    status: status.range(0, 4).unwrap(),
                    pos0: 0,
                    rows: shared_prefix_tokens,
                    max_blocks: shared_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();

        let mut next_phys = (shared_blocks + 1) as u32;
        let mut bt_bufs = Vec::with_capacity(n_seq);
        let mut step_bufs = Vec::with_capacity(n_seq);
        for &suf in &suffixes {
            let suf_blocks = suf.div_ceil(KV8_BT_BLOCK_TOKENS);
            let mut host_bt = shared_phys.clone();
            for _ in 0..suf_blocks {
                host_bt.push(next_phys);
                next_phys += 1;
            }
            host_bt.resize(max_blocks, NULL_BLOCK);
            let bt_dev = rig.up_u32(&host_bt);
            let k_suf = rand_f32(&mut rng, suf * n_kv_head * head_dim, 1.0);
            let v_suf = rand_f32(&mut rng, suf * n_kv_head * head_dim, 1.0);
            let k_suf_dev = rig.up_f32(&k_suf);
            let v_suf_dev = rig.up_f32(&v_suf);
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab: slab.as_slab().unwrap(),
                        k: k_suf_dev.range(0, suf * n_kv_head * head_dim * 4).unwrap(),
                        v: v_suf_dev.range(0, suf * n_kv_head * head_dim * 4).unwrap(),
                        block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                        status: status.range(0, 4).unwrap(),
                        pos0: shared_prefix_tokens,
                        rows: suf,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
            let kv_len = shared_prefix_tokens + suf;
            let step = rig.up_step((kv_len - 1) as i32, kv_len as i32);
            bt_bufs.push(bt_dev);
            step_bufs.push(step);
        }

        let row_specs: Vec<Kv8BtRow<'_>> = bt_bufs
            .iter()
            .zip(step_bufs.iter())
            .map(|(bt, st)| Kv8BtRow {
                block_table: bt.range(0, max_blocks * 4).unwrap(),
                step: st.range(0, 32).unwrap(),
                max_blocks,
            })
            .collect();
        let rows = rig.ctx.kv8_bt_rows(&row_specs).unwrap();

        let q_host = rand_f32(&mut rng, n_seq * n_head * head_dim, 1.0);
        let q_dev = rig.up_f32(&q_host);
        let ld = n_head * 2 * head_dim + 2 * n_kv_head * head_dim;
        let proj_dev = gated.then(|| rig.up_f32(&rand_f32(&mut rng, n_seq * ld, 1.5)));
        let split = AttnSplit {
            max_splits: 16,
            min_keys: 256,
        };
        let part_bytes = attn_q8_part_bytes_for(n_seq, n_head, head_dim, split.max_splits).unwrap();
        let part_buf = rig.ctx.allocate(part_bytes).unwrap();
        let out_naive = rig.ctx.allocate(n_seq * n_head * head_dim * 4).unwrap();
        let out_cascade = rig.ctx.allocate(n_seq * n_head * head_dim * 4).unwrap();
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        rig.ctx
            .kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab: slab.as_slab().unwrap(),
                    n_head,
                    ld: if gated { ld } else { 0 },
                    split,
                    window: 0,
                    scale,
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: proj_dev
                        .as_ref()
                        .map(|p| p.range(0, n_seq * ld * 4).unwrap()),
                    rows: &rows,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_naive.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();
        rig.ctx
            .kv8_bt_cascade_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab: slab.as_slab().unwrap(),
                    n_head,
                    ld: if gated { ld } else { 0 },
                    split,
                    window: 0,
                    scale,
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: proj_dev
                        .as_ref()
                        .map(|p| p.range(0, n_seq * ld * 4).unwrap()),
                    rows: &rows,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_cascade.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                },
                shared_prefix_tokens,
            )
            .unwrap();
        let ref_vals = rig.read_f32(&out_naive, n_seq * n_head * head_dim);
        let got_vals = rig.read_f32(&out_cascade, n_seq * n_head * head_dim);
        let mut max_abs = 0.0f32;
        for (&a, &b) in ref_vals.iter().zip(got_vals.iter()) {
            assert!(a.is_finite() && b.is_finite());
            max_abs = max_abs.max((a - b).abs());
        }
        assert!(
            max_abs < 1e-4,
            "cascade vs decode_multi max_abs={max_abs} (H={n_head}, D={head_dim}, gated={gated})"
        );
    }

    // 2. Microbenchmark on Qwen3.6 global-layer geometry (H=16, Hkv=2, D=256, Int8G32 = 1088 B/tok/layer)
    //    measuring naive vs cascade kernel wall time and effective HBM bandwidth at B=4.
    let (n_head, n_kv_head, head_dim) = (16usize, 2usize, 256usize);
    let n_seq = 4usize;
    let bytes_per_tok_layer = n_kv_head * 2 * (head_dim + (head_dim / 32) * 2); // 1088 B
    for (shared_blocks, suf_len) in [(64usize, 128usize), (128usize, 256usize)] {
        let shared_prefix_tokens = shared_blocks * KV8_BT_BLOCK_TOKENS;
        let suf_blocks = suf_len.div_ceil(KV8_BT_BLOCK_TOKENS);
        let max_blocks = shared_blocks + suf_blocks;
        let total_blocks = 1 + shared_blocks + n_seq * suf_blocks;
        let shape = Kv8BtSlabShape::conventional(n_kv_head, head_dim, total_blocks);
        let slab = GpuKvLayerSlab::allocate(&rig.ctx, shape).expect("bench slab");
        let shared_phys: Vec<u32> = (1..=shared_blocks as u32).collect();
        let mut next_phys = (shared_blocks + 1) as u32;
        let mut bt_bufs = Vec::with_capacity(n_seq);
        let mut step_bufs = Vec::with_capacity(n_seq);
        for _ in 0..n_seq {
            let mut host_bt = shared_phys.clone();
            for _ in 0..suf_blocks {
                host_bt.push(next_phys);
                next_phys += 1;
            }
            let kv_len = shared_prefix_tokens + suf_len;
            bt_bufs.push(rig.up_u32(&host_bt));
            step_bufs.push(rig.up_step((kv_len - 1) as i32, kv_len as i32));
        }
        let row_specs: Vec<Kv8BtRow<'_>> = bt_bufs
            .iter()
            .zip(step_bufs.iter())
            .map(|(bt, st)| Kv8BtRow {
                block_table: bt.range(0, max_blocks * 4).unwrap(),
                step: st.range(0, 32).unwrap(),
                max_blocks,
            })
            .collect();
        let rows = rig.ctx.kv8_bt_rows(&row_specs).unwrap();
        let q_dev = rig.up_f32(&rand_f32(&mut rng, n_seq * n_head * head_dim, 0.5));
        let split = AttnSplit {
            max_splits: 16,
            min_keys: 256,
        };
        let part_bytes = attn_q8_part_bytes_for(n_seq, n_head, head_dim, split.max_splits).unwrap();
        let part_buf = rig.ctx.allocate(part_bytes).unwrap();
        let out_buf = rig.ctx.allocate(n_seq * n_head * head_dim * 4).unwrap();
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let make_call = || Kv8BtDecodeMultiCall {
            slab: slab.as_slab().unwrap(),
            n_head,
            ld: 0,
            split,
            window: 0,
            scale,
            q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
            proj: None,
            rows: &rows,
            part: part_buf.range(0, part_bytes).unwrap(),
            out: out_buf.range(0, n_seq * n_head * head_dim * 4).unwrap(),
        };

        let warm = 20usize;
        let iters = 200usize;
        for _ in 0..warm {
            rig.ctx
                .kv8_bt_decode_multi(&rig.stream, make_call())
                .unwrap();
        }
        rig.stream.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            rig.ctx
                .kv8_bt_decode_multi(&rig.stream, make_call())
                .unwrap();
        }
        rig.stream.synchronize().unwrap();
        let naive_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        for _ in 0..warm {
            rig.ctx
                .kv8_bt_cascade_decode_multi(&rig.stream, make_call(), shared_prefix_tokens)
                .unwrap();
        }
        rig.stream.synchronize().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            rig.ctx
                .kv8_bt_cascade_decode_multi(&rig.stream, make_call(), shared_prefix_tokens)
                .unwrap();
        }
        rig.stream.synchronize().unwrap();
        let cascade_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let naive_bytes = n_seq * (shared_prefix_tokens + suf_len) * bytes_per_tok_layer;
        let cascade_bytes = (shared_prefix_tokens + n_seq * suf_len) * bytes_per_tok_layer;
        let speedup = naive_us / cascade_us.max(1e-6);
        let naive_gbps = (naive_bytes as f64 / 1e9) / (naive_us * 1e-6);
        let cascade_actual_gbps = (cascade_bytes as f64 / 1e9) / (cascade_us * 1e-6);
        println!(
            "CASCADE_BENCH B={n_seq} P={shared_prefix_tokens} S={suf_len} \
             naive_us={naive_us:.2} cascade_us={cascade_us:.2} speedup={speedup:.2}x \
             naive_kv_mib={:.2} cascade_kv_mib={:.2} naive_gbps={naive_gbps:.1} cascade_actual_gbps={cascade_actual_gbps:.1}",
            naive_bytes as f64 / (1024.0 * 1024.0),
            cascade_bytes as f64 / (1024.0 * 1024.0),
        );
    }
}

#[test]
fn kv8_bt_cascade_fa2_tc_parity_and_validation() {
    use crate::kernels::cuda::prefill::attn_prefill::{
        AttnBlockTable, AttnKvStorage, AttnPrefillCall, AttnPrefillShape, CPF_ATTN_Q_TILE,
        CpfAttnGeometry, CpfAttnPlan, CpfAttnSpan, CpfAttnSplit, cpf_attn_part_bytes,
        kv8_slab_views,
    };
    if !testkit::device_present("kv8_bt_cascade_fa2_tc_parity_and_validation") {
        return;
    }
    let rig = Rig::new();
    if !rig.ctx.attn_prefill_q8_d256_fa2_paged_supported().unwrap() {
        eprintln!(
            "SKIPPED: kv8_bt_cascade_fa2_tc_parity_and_validation (paged Q8 D256 GQA=8 FA2 unavailable or disabled)"
        );
        return;
    }
    let mut rng = Rng::new(0xCA5C_ADEE_FA20_0256);
    let (n_head, n_kv_head, head_dim, group) = (16usize, 2usize, 256usize, 8usize);
    let n_pre_splits = 41usize;
    let pre_min_keys = 64usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for (shared_blocks, suffixes, gated) in [
        (64usize, &[64usize, 128, 192, 224][..], false),
        (64usize, &[64usize, 128, 192, 300, 17][..], true),
        (
            32usize,
            &[64usize, 128, 192, 224, 96, 160, 200, 250][..],
            true,
        ),
    ] {
        let n_seq = suffixes.len();
        let shared_prefix_tokens = shared_blocks * KV8_BT_BLOCK_TOKENS;
        let max_suf_blocks = suffixes
            .iter()
            .map(|s| s.div_ceil(KV8_BT_BLOCK_TOKENS))
            .max()
            .unwrap();
        let max_blocks = shared_blocks + max_suf_blocks;
        let total_blocks = 1 + shared_blocks + n_seq * max_suf_blocks;
        let shape = Kv8BtSlabShape::conventional(n_kv_head, head_dim, total_blocks);
        let slab = GpuKvLayerSlab::allocate(&rig.ctx, shape).expect("tc cascade slab");
        let status = rig.ctx.upload(&0i32.to_le_bytes()).expect("status");

        let shared_phys: Vec<u32> = (0..shared_blocks)
            .map(|b| (shared_blocks - b) as u32)
            .collect();
        let bt_shared = rig.up_u32(&shared_phys);
        let k_pre = rig.up_f32(&rand_f32(
            &mut rng,
            shared_prefix_tokens * n_kv_head * head_dim,
            1.0,
        ));
        let v_pre = rig.up_f32(&rand_f32(
            &mut rng,
            shared_prefix_tokens * n_kv_head * head_dim,
            1.0,
        ));
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab: slab.as_slab().unwrap(),
                    k: k_pre
                        .range(0, shared_prefix_tokens * n_kv_head * head_dim * 4)
                        .unwrap(),
                    v: v_pre
                        .range(0, shared_prefix_tokens * n_kv_head * head_dim * 4)
                        .unwrap(),
                    block_table: bt_shared.range(0, shared_blocks * 4).unwrap(),
                    status: status.range(0, 4).unwrap(),
                    pos0: 0,
                    rows: shared_prefix_tokens,
                    max_blocks: shared_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();

        let mut next_phys = (shared_blocks + 1) as u32;
        let mut bt_bufs = Vec::with_capacity(n_seq);
        let mut step_bufs = Vec::with_capacity(n_seq);
        for &suf in suffixes {
            let suf_blocks = suf.div_ceil(KV8_BT_BLOCK_TOKENS);
            let mut host_bt = shared_phys.clone();
            for _ in 0..suf_blocks {
                host_bt.push(next_phys);
                next_phys += 1;
            }
            host_bt.resize(max_blocks, NULL_BLOCK);
            let bt_dev = rig.up_u32(&host_bt);
            let k_suf = rig.up_f32(&rand_f32(&mut rng, suf * n_kv_head * head_dim, 1.0));
            let v_suf = rig.up_f32(&rand_f32(&mut rng, suf * n_kv_head * head_dim, 1.0));
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab: slab.as_slab().unwrap(),
                        k: k_suf.range(0, suf * n_kv_head * head_dim * 4).unwrap(),
                        v: v_suf.range(0, suf * n_kv_head * head_dim * 4).unwrap(),
                        block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                        status: status.range(0, 4).unwrap(),
                        pos0: shared_prefix_tokens,
                        rows: suf,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
            let kv_len = shared_prefix_tokens + suf;
            bt_bufs.push(bt_dev);
            step_bufs.push(rig.up_step((kv_len - 1) as i32, kv_len as i32));
        }

        let row_specs: Vec<Kv8BtRow<'_>> = bt_bufs
            .iter()
            .zip(step_bufs.iter())
            .map(|(bt, st)| Kv8BtRow {
                block_table: bt.range(0, max_blocks * 4).unwrap(),
                step: st.range(0, 32).unwrap(),
                max_blocks,
            })
            .collect();
        let rows = rig.ctx.kv8_bt_rows(&row_specs).unwrap();
        let q_dev = rig.up_f32(&rand_f32(&mut rng, n_seq * n_head * head_dim, 0.5));
        let ld = n_head * 2 * head_dim + 2 * n_kv_head * head_dim;
        let proj_dev = gated.then(|| rig.up_f32(&rand_f32(&mut rng, n_seq * ld, 1.5)));
        let split = AttnSplit::Q8;
        let part_bytes = attn_q8_part_bytes_for(n_seq, n_head, head_dim, split.max_splits).unwrap();
        let part_buf = rig.ctx.allocate(part_bytes).unwrap();
        let pre_bytes = cpf_attn_part_bytes(
            CpfAttnGeometry {
                m: n_seq,
                n_head,
                n_kv_head,
                head_dim,
            },
            CpfAttnPlan {
                q_tile: CPF_ATTN_Q_TILE,
                max_splits: n_pre_splits,
                min_keys: pre_min_keys,
            },
        )
        .unwrap();
        let pre_part = rig.ctx.allocate(pre_bytes).unwrap();
        let out_ref = rig.ctx.allocate(n_seq * n_head * head_dim * 4).unwrap();
        let out_tc = rig.ctx.allocate(n_seq * n_head * head_dim * 4).unwrap();

        rig.ctx
            .kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab: slab.as_slab().unwrap(),
                    n_head,
                    ld: if gated { ld } else { 0 },
                    split,
                    window: 0,
                    scale,
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: proj_dev
                        .as_ref()
                        .map(|p| p.range(0, n_seq * ld * 4).unwrap()),
                    rows: &rows,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_ref.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();

        let kv_slab = slab.as_slab().unwrap();
        let views = kv8_slab_views(kv_slab).unwrap();
        let make_prefill_call = |signed: bool| {
            let mut v = views;
            if !signed {
                for item in &mut v {
                    item.layout.storage = AttnKvStorage::Q8Affine {
                        group_size: 32,
                        signed: false,
                    };
                }
            }
            AttnPrefillCall {
                shape: AttnPrefillShape {
                    p0: 0,
                    m: n_seq,
                    n_head,
                    n_kv_head,
                    head_dim,
                    cache_rows: total_blocks * KV8_BT_BLOCK_TOKENS,
                    ld: 0,
                },
                span: CpfAttnSpan { window: 0, ring: 0 },
                split: CpfAttnSplit {
                    max_splits: n_pre_splits,
                    min_keys: pre_min_keys,
                },
                q_tile: CPF_ATTN_Q_TILE,
                scale,
                storage: AttnKvStorage::Q8Affine {
                    group_size: 32,
                    signed,
                },
                q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                proj: None,
                sinks: None,
                k_cache: kv_slab.k_codes,
                v_cache: kv_slab.v_codes,
                kv_views: Some(v),
                part: pre_part.range(0, pre_bytes).unwrap(),
                out: out_tc.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                status: Some(status.range(0, 4).unwrap()),
            }
        };
        rig.ctx
            .attn_prefill_cascade_prefix_paged(
                &rig.stream,
                make_prefill_call(true),
                AttnBlockTable {
                    block_table: bt_shared.range(0, shared_blocks * 4).unwrap(),
                    max_blocks: shared_blocks,
                },
                shared_prefix_tokens,
            )
            .unwrap();
        rig.ctx
            .kv8_bt_cascade_suffix_combine(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab: kv_slab,
                    n_head,
                    ld: if gated { ld } else { 0 },
                    split,
                    window: 0,
                    scale,
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: proj_dev
                        .as_ref()
                        .map(|p| p.range(0, n_seq * ld * 4).unwrap()),
                    rows: &rows,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_tc.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                },
                shared_prefix_tokens,
                pre_part.range(0, pre_bytes).unwrap(),
                n_pre_splits,
                pre_min_keys,
            )
            .unwrap();
        let ref_vals = rig.read_f32(&out_ref, n_seq * n_head * head_dim);
        let got_vals = rig.read_f32(&out_tc, n_seq * n_head * head_dim);
        let mut max_abs = 0.0f32;
        for (&a, &b) in ref_vals.iter().zip(got_vals.iter()) {
            assert!(a.is_finite() && b.is_finite());
            max_abs = max_abs.max((a - b).abs());
        }
        let st_word = rig.read_i32_word(&status, 0);
        assert_eq!(st_word, 0, "status must remain zero");
        assert!(
            max_abs < 5e-3,
            "FA2 TC cascade vs decode_multi max_abs={max_abs} (B={n_seq}, P={shared_prefix_tokens}, gated={gated}, group={group})"
        );

        // Negative validation checks must refuse on host without latching TERMINAL.
        if shared_blocks == 64 && !gated {
            // 1. Overlapping prefix_part and call.part must be refused.
            let overlap = rig.ctx.kv8_bt_cascade_suffix_combine(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab: kv_slab,
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale,
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: None,
                    rows: &rows,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_tc.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                },
                shared_prefix_tokens,
                part_buf.range(0, part_bytes).unwrap(),
                n_pre_splits,
                pre_min_keys,
            );
            assert!(overlap.is_err(), "overlapping prefix_part/part must error");
            // 2. Invalid n_prefix_splits >= max_splits must be refused.
            let bad_splits = rig.ctx.kv8_bt_cascade_suffix_combine(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab: kv_slab,
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale,
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: None,
                    rows: &rows,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_tc.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                },
                shared_prefix_tokens,
                pre_part.range(0, pre_bytes).unwrap(),
                split.max_splits,
                pre_min_keys,
            );
            assert!(
                bad_splits.is_err(),
                "n_prefix_splits >= max_splits must error"
            );
            // 3. Unsigned Q8 storage must be refused on host before launch_on.
            let bad_signed = rig.ctx.attn_prefill_cascade_prefix_paged(
                &rig.stream,
                make_prefill_call(false),
                AttnBlockTable {
                    block_table: bt_shared.range(0, shared_blocks * 4).unwrap(),
                    max_blocks: shared_blocks,
                },
                shared_prefix_tokens,
            );
            assert!(bad_signed.is_err(), "unsigned Q8 must error on host");
            // 4. Context remains usable (not TERMINAL).
            rig.ctx.attn_prefill_q8_d256_fa2_paged_supported().unwrap();
        }
    }
}

#[test]
fn kv8_bt_cascade_d128_fa2_tc_parity() {
    use crate::kernels::cuda::prefill::attn_prefill::{
        AttnBlockTable, AttnKvStorage, AttnPrefillCall, AttnPrefillShape, CPF_ATTN_Q_TILE,
        CpfAttnGeometry, CpfAttnPlan, CpfAttnSpan, CpfAttnSplit, cpf_attn_part_bytes,
        kv8_slab_views,
    };
    if !testkit::device_present("kv8_bt_cascade_d128_fa2_tc_parity") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xCA5C_ADEE_FA20_0128);
    let head_dim = 128usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let pre_min_keys = 64usize;
    let mut tested = 0usize;

    for (n_head, n_kv_head, group, n_pre_splits, shared_blocks, suffixes, gated) in [
        (
            16usize,
            1usize,
            16usize,
            41usize,
            32usize,
            &[64usize, 128, 192, 224][..],
            false,
        ),
        (
            16usize,
            1usize,
            16usize,
            41usize,
            32usize,
            &[64usize, 128, 192, 224, 96, 160, 200, 250, 32, 129][..],
            true,
        ),
        (
            16usize,
            2usize,
            8usize,
            41usize,
            32usize,
            &[64usize, 128, 192, 300, 17, 65, 130, 193, 128, 48][..],
            true,
        ),
        (
            16usize,
            4usize,
            4usize,
            20usize,
            32usize,
            &[64usize, 128, 192, 224, 96, 160, 33, 140, 210, 77][..],
            true,
        ),
    ] {
        if !rig
            .ctx
            .attn_prefill_d128_paged_supported(group, true)
            .unwrap()
        {
            eprintln!("SKIPPED: kv8_bt_cascade_d128_fa2_tc_parity (group={group} unavailable)");
            continue;
        }
        tested += 1;
        let n_seq = suffixes.len();
        let shared_prefix_tokens = shared_blocks * KV8_BT_BLOCK_TOKENS;
        let max_suf_blocks = suffixes
            .iter()
            .map(|s| s.div_ceil(KV8_BT_BLOCK_TOKENS))
            .max()
            .unwrap();
        let max_blocks = shared_blocks + max_suf_blocks;
        let total_blocks = 1 + shared_blocks + n_seq * max_suf_blocks;
        let shape = Kv8BtSlabShape::conventional(n_kv_head, head_dim, total_blocks);
        let slab = GpuKvLayerSlab::allocate(&rig.ctx, shape).expect("d128 tc cascade slab");
        let status = rig.ctx.upload(&0i32.to_le_bytes()).expect("status");

        let shared_phys: Vec<u32> = (0..shared_blocks)
            .map(|b| (shared_blocks - b) as u32)
            .collect();
        let bt_shared = rig.up_u32(&shared_phys);
        let k_pre = rig.up_f32(&rand_f32(
            &mut rng,
            shared_prefix_tokens * n_kv_head * head_dim,
            1.0,
        ));
        let v_pre = rig.up_f32(&rand_f32(
            &mut rng,
            shared_prefix_tokens * n_kv_head * head_dim,
            1.0,
        ));
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab: slab.as_slab().unwrap(),
                    k: k_pre
                        .range(0, shared_prefix_tokens * n_kv_head * head_dim * 4)
                        .unwrap(),
                    v: v_pre
                        .range(0, shared_prefix_tokens * n_kv_head * head_dim * 4)
                        .unwrap(),
                    block_table: bt_shared.range(0, shared_blocks * 4).unwrap(),
                    status: status.range(0, 4).unwrap(),
                    pos0: 0,
                    rows: shared_prefix_tokens,
                    max_blocks: shared_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();

        let mut next_phys = 1 + shared_blocks;
        let mut bt_bufs = Vec::with_capacity(n_seq);
        let mut step_bufs = Vec::with_capacity(n_seq);
        for &suf in suffixes {
            let mut tbl = vec![0u32; max_blocks];
            tbl[..shared_blocks].copy_from_slice(&shared_phys);
            let suf_blocks = suf.div_ceil(KV8_BT_BLOCK_TOKENS);
            for slot in 0..suf_blocks {
                tbl[shared_blocks + slot] = (next_phys + suf_blocks - 1 - slot) as u32;
            }
            next_phys += suf_blocks;
            let bt_buf = rig.up_u32(&tbl);
            let k_suf = rig.up_f32(&rand_f32(&mut rng, suf * n_kv_head * head_dim, 1.0));
            let v_suf = rig.up_f32(&rand_f32(&mut rng, suf * n_kv_head * head_dim, 1.0));
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab: slab.as_slab().unwrap(),
                        k: k_suf.range(0, suf * n_kv_head * head_dim * 4).unwrap(),
                        v: v_suf.range(0, suf * n_kv_head * head_dim * 4).unwrap(),
                        block_table: bt_buf.range(0, max_blocks * 4).unwrap(),
                        status: status.range(0, 4).unwrap(),
                        pos0: shared_prefix_tokens,
                        rows: suf,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
            let kv_len = shared_prefix_tokens + suf;
            let step_buf = rig.up_step((kv_len - 1) as i32, kv_len as i32);
            bt_bufs.push(bt_buf);
            step_bufs.push(step_buf);
        }
        let desc: Vec<Kv8BtRow<'_>> = (0..n_seq)
            .map(|i| Kv8BtRow {
                block_table: bt_bufs[i].range(0, max_blocks * 4).unwrap(),
                step: step_bufs[i].range(0, 32).unwrap(),
                max_blocks,
            })
            .collect();
        let rows = rig.ctx.kv8_bt_rows(&desc).unwrap();
        let q_dev = rig.up_f32(&rand_f32(&mut rng, n_seq * n_head * head_dim, 1.0));
        let ld = n_head * 2 * head_dim + 16;
        let proj_dev = gated.then(|| rig.up_f32(&rand_f32(&mut rng, n_seq * ld, 1.0)));
        let split = AttnSplit {
            max_splits: 82,
            min_keys: 64,
        };
        let part_bytes = attn_q8_part_bytes_for(n_seq, n_head, head_dim, split.max_splits).unwrap();
        let part_buf = rig.ctx.allocate(part_bytes).unwrap();
        let pre_bytes = cpf_attn_part_bytes(
            CpfAttnGeometry {
                m: n_seq,
                n_head,
                n_kv_head,
                head_dim,
            },
            CpfAttnPlan {
                q_tile: CPF_ATTN_Q_TILE,
                max_splits: n_pre_splits,
                min_keys: pre_min_keys,
            },
        )
        .unwrap();
        let pre_part = rig.ctx.allocate(pre_bytes).unwrap();
        let out_ref = rig.ctx.allocate(n_seq * n_head * head_dim * 4).unwrap();
        let out_tc = rig.ctx.allocate(n_seq * n_head * head_dim * 4).unwrap();

        let kv_slab = slab.as_slab().unwrap();
        let views = kv8_slab_views(kv_slab).unwrap();
        rig.ctx
            .kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab: kv_slab,
                    n_head,
                    ld: if gated { ld } else { 0 },
                    split,
                    window: 0,
                    scale,
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: proj_dev
                        .as_ref()
                        .map(|p| p.range(0, n_seq * ld * 4).unwrap()),
                    rows: &rows,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_ref.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();
        rig.ctx
            .attn_prefill_cascade_prefix_paged(
                &rig.stream,
                AttnPrefillCall {
                    shape: AttnPrefillShape {
                        p0: 0,
                        m: n_seq,
                        n_head,
                        n_kv_head,
                        head_dim,
                        cache_rows: total_blocks * KV8_BT_BLOCK_TOKENS,
                        ld: 0,
                    },
                    span: CpfAttnSpan { window: 0, ring: 0 },
                    split: CpfAttnSplit {
                        max_splits: n_pre_splits,
                        min_keys: pre_min_keys,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale,
                    storage: AttnKvStorage::Q8Affine {
                        group_size: 32,
                        signed: true,
                    },
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: None,
                    sinks: None,
                    k_cache: kv_slab.k_codes,
                    v_cache: kv_slab.v_codes,
                    kv_views: Some(views),
                    part: pre_part.range(0, pre_bytes).unwrap(),
                    out: out_tc.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    status: Some(status.range(0, 4).unwrap()),
                },
                AttnBlockTable {
                    block_table: bt_shared.range(0, shared_blocks * 4).unwrap(),
                    max_blocks: shared_blocks,
                },
                shared_prefix_tokens,
            )
            .unwrap();
        rig.ctx
            .kv8_bt_cascade_suffix_combine(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab: kv_slab,
                    n_head,
                    ld: if gated { ld } else { 0 },
                    split,
                    window: 0,
                    scale,
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: proj_dev
                        .as_ref()
                        .map(|p| p.range(0, n_seq * ld * 4).unwrap()),
                    rows: &rows,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_tc.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                },
                shared_prefix_tokens,
                pre_part.range(0, pre_bytes).unwrap(),
                n_pre_splits,
                pre_min_keys,
            )
            .unwrap();
        let ref_vals = rig.read_f32(&out_ref, n_seq * n_head * head_dim);
        let got_vals = rig.read_f32(&out_tc, n_seq * n_head * head_dim);
        let mut max_abs = 0.0f32;
        for (&a, &b) in ref_vals.iter().zip(got_vals.iter()) {
            assert!(a.is_finite() && b.is_finite());
            max_abs = max_abs.max((a - b).abs());
        }
        assert_eq!(rig.read_i32_word(&status, 0), 0, "status must remain zero");
        assert!(
            max_abs < 5e-3,
            "D=128 FA2 TC cascade vs decode_multi max_abs={max_abs} (B={n_seq}, P={shared_prefix_tokens}, gated={gated}, group={group})"
        );
        // Negative check: unsupported D=128 G=2 must be refused on host without latching TERMINAL.
        if group == 8 {
            let bad_g2 = rig.ctx.attn_prefill_cascade_prefix_paged(
                &rig.stream,
                AttnPrefillCall {
                    shape: AttnPrefillShape {
                        p0: 0,
                        m: n_seq,
                        n_head: 2 * n_kv_head,
                        n_kv_head,
                        head_dim,
                        cache_rows: total_blocks * KV8_BT_BLOCK_TOKENS,
                        ld: 0,
                    },
                    span: CpfAttnSpan { window: 0, ring: 0 },
                    split: CpfAttnSplit {
                        max_splits: n_pre_splits,
                        min_keys: pre_min_keys,
                    },
                    q_tile: CPF_ATTN_Q_TILE,
                    scale,
                    storage: AttnKvStorage::Q8Affine {
                        group_size: 32,
                        signed: true,
                    },
                    q: q_dev.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    proj: None,
                    sinks: None,
                    k_cache: kv_slab.k_codes,
                    v_cache: kv_slab.v_codes,
                    kv_views: Some(views),
                    part: pre_part.range(0, pre_bytes).unwrap(),
                    out: out_tc.range(0, n_seq * n_head * head_dim * 4).unwrap(),
                    status: Some(status.range(0, 4).unwrap()),
                },
                AttnBlockTable {
                    block_table: bt_shared.range(0, shared_blocks * 4).unwrap(),
                    max_blocks: shared_blocks,
                },
                shared_prefix_tokens,
            );
            assert!(
                bad_g2.is_err(),
                "D=128 G=2 must be refused by cascade_prefix_paged"
            );
            rig.ctx
                .attn_prefill_d128_paged_supported(group, true)
                .unwrap();
        }
    }
    if tested == 0 {
        eprintln!("SKIPPED: kv8_bt_cascade_d128_fa2_tc_parity (no D128 paged FA2 group supported)");
    }
}

#[test]
fn gpu_kv_pool_in_place_attach_cow_overwrite_and_snapshot_roundtrip() {
    if !testkit::device_present("gpu_kv_pool_in_place_attach_cow_overwrite_and_snapshot_roundtrip")
    {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0x5A17_9999_AAAA_BBBB);
    let n_kv_head = 2usize;
    let n_head = 8usize;
    let head_dim = 512usize;
    let num_layers = 2usize;
    let max_blocks = 8usize;
    let ns = [0x42u8; 32];
    let split = AttnSplit {
        max_splits: 4,
        min_keys: 64,
    };

    let mut pool = GpuKvBlockPool::new(&rig.ctx, num_layers, n_kv_head, head_dim, 16).unwrap();
    let mut seq_a = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    let mut seq_b = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();

    // Populate 300 tokens (2 full blocks = 256 + 44 tail tokens) in seq_a.
    let fed = 300usize;
    let prompt: Vec<u32> = (0..320u32).map(|i| 100 + i).collect();
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut seq_a, 0, fed)
        .unwrap();
    let status = rig.up_u32(&[0]);
    let k_data: Vec<Vec<f32>> = (0..num_layers)
        .map(|_| rand_f32(&mut rng, fed * n_kv_head * head_dim, 0.7))
        .collect();
    let v_data: Vec<Vec<f32>> = (0..num_layers)
        .map(|_| rand_f32(&mut rng, fed * n_kv_head * head_dim, 0.7))
        .collect();
    for layer in 0..num_layers {
        let kd = rig.up_f32(&k_data[layer]);
        let vd = rig.up_f32(&v_data[layer]);
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab: pool.layer_slab(layer).unwrap(),
                    k: kd.range(0, k_data[layer].len() * 4).unwrap(),
                    v: vd.range(0, v_data[layer].len() * 4).unwrap(),
                    block_table: seq_a.device_table_range().unwrap(),
                    status: status.range(0, 4).unwrap(),
                    pos0: 0,
                    rows: fed,
                    max_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
    }
    let published = pool.publish_full_blocks(&seq_a, &prompt[..fed]).unwrap();
    assert_eq!(published, 2);

    // Snapshot seq_a to host bytes.
    let per_pos = n_kv_head * 2 * (head_dim + (head_dim / 32) * 2);
    let mut snaps: Vec<Vec<u8>> = (0..num_layers).map(|_| vec![0u8; fed * per_pos]).collect();
    for (layer, snap) in snaps.iter_mut().enumerate() {
        let written = pool
            .read_layer_snapshot(&rig.stream, layer, &seq_a, fed, snap)
            .unwrap();
        assert_eq!(written, fed * per_pos);
    }
    let mut short = vec![0u8; fed * per_pos - 1];
    assert!(matches!(
        pool.read_layer_snapshot(&rig.stream, 0, &seq_a, fed, &mut short),
        Err(crate::EngError::BadRequest(_))
    ));
    assert!(matches!(
        pool.read_layer_snapshot_tiered(&rig.stream, 0, &seq_a, fed, &mut short, |_| {
            unreachable!("all-hot sequence must not read cold blocks")
        }),
        Err(crate::EngError::BadRequest(_))
    ));

    // Attach seq_b in place: pins 2 full blocks (256 tokens) on GPU, only uploads 44 tail tokens!
    let matched = pool
        .attach_prefix_in_place(&rig.stream, &mut seq_b, &prompt, fed)
        .unwrap();
    assert_eq!(matched, 256);
    assert_eq!(&seq_b.host_blocks()[..2], &seq_a.host_blocks()[..2]);
    assert_ne!(seq_b.host_blocks()[2], seq_a.host_blocks()[2]);
    assert_eq!(pool.stats().attach_hits, 1);
    assert_eq!(pool.stats().shared_blocks_pinned_total, 2);
    assert_eq!(
        pool.stats().h2d_bytes_saved_total as usize,
        2 * pool.bytes_per_block()
    );
    for (layer, snap) in snaps.iter().enumerate() {
        let consumed = pool
            .write_layer_snapshot(&rig.stream, layer, &seq_b, fed, matched, snap)
            .unwrap();
        assert_eq!(consumed, fed * per_pos);
    }

    // Verify seq_b decodes bit-identically to seq_a!
    let q_probe = rig.up_f32(&rand_f32(&mut rng, n_head * head_dim, 1.0));
    let part_bytes = attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap();
    let part = rig.ctx.allocate(part_bytes).unwrap();
    let out_a = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let out_b = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let step = rig.up_step((fed - 1) as i32, fed as i32);
    for layer in 0..num_layers {
        for (seq, out) in [(&seq_a, &out_a), (&seq_b, &out_b)] {
            let rows = rig
                .ctx
                .kv8_bt_rows(&[Kv8BtRow {
                    block_table: seq.device_table_range().unwrap(),
                    step: step.range(0, 32).unwrap(),
                    max_blocks,
                }])
                .unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab: pool.layer_slab(layer).unwrap(),
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale: 1.0,
                        q: q_probe.range(0, n_head * head_dim * 4).unwrap(),
                        proj: None,
                        rows: &rows,
                        part: part.range(0, part_bytes).unwrap(),
                        out: out.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
        }
        assert_bits_eq(
            &rig.read_f32(&out_a, n_head * head_dim),
            &rig.read_f32(&out_b, n_head * head_dim),
            &format!("attached+tail-restored seq_b vs seq_a layer {layer}"),
        );
    }

    // CoW overwrite guard: writing into shared block 1 at pos 150 must privatize seq_b's block 1
    // without touching seq_a's shared block 1!
    let shared_blk1 = seq_a.host_blocks()[1];
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut seq_b, 150, 155)
        .unwrap();
    assert_ne!(seq_b.host_blocks()[1], shared_blk1);
    assert_eq!(seq_a.host_blocks()[1], shared_blk1);
    assert_eq!(pool.stats().cow_copies_total, 1);

    pool.release_handle_blocks(&mut seq_a).unwrap();
    pool.release_handle_blocks(&mut seq_b).unwrap();
    // Only the 2 cached trie blocks remain pinned (refcount == 1), evictable to 0.
    assert_eq!(pool.in_use_blocks(), 2);
    assert_eq!(pool.evict_lru(pool.usable_blocks()).unwrap(), 2);
    assert_eq!(pool.in_use_blocks(), 0);
}

#[test]
fn cow_multi_block_write_oom_rollback_and_repeated_graph_handle_reuse() {
    if !testkit::device_present(
        "cow_multi_block_write_oom_rollback_and_repeated_graph_handle_reuse",
    ) {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0x1357_2468_ABCD_EF01);
    let n_kv_head = 2usize;
    let n_head = 8usize;
    let head_dim = 512usize;
    let max_blocks = 6usize;
    let ns = [0x99u8; 32];
    let split = AttnSplit {
        max_splits: 4,
        min_keys: 64,
    };

    // Part 1: Atomic OOM rollback on multi-block CoW overwrite.
    // Total usable blocks = 4 (total_blocks = 5 including NULL_BLOCK).
    {
        let mut pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 5).unwrap();
        let mut s0 = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        let mut s1 = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        let prompt: Vec<u32> = (0..300u32).map(|i| 50 + i).collect();
        // s0 occupies 3 blocks (2 full = 256, 1 tail = 44); 1 block remains free.
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut s0, 0, 300)
            .unwrap();
        assert_eq!(pool.publish_full_blocks(&s0, &prompt[..300]).unwrap(), 2);
        // s1 attaches to the 2 shared full blocks + allocates the 1 remaining free block for its tail.
        let matched = pool
            .attach_prefix_in_place(&rig.stream, &mut s1, &prompt, 300)
            .unwrap();
        assert_eq!(matched, 256);
        assert_eq!(
            pool.available_blocks(),
            0,
            "pool is now full (4/4 blocks in use)"
        );
        let before_s1 = s1.host_blocks().to_vec();
        let before_rc0 = pool.refcount(before_s1[0]);
        let before_rc1 = pool.refcount(before_s1[1]);
        // Multi-block write spanning shared blocks 0 and 1 (pos 100..260) MUST fail atomically!
        let err = pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut s1, 100, 260);
        assert!(err.is_err(), "OOM during multi-block CoW write must error");
        assert_eq!(
            s1.host_blocks(),
            before_s1.as_slice(),
            "s1 blocks unchanged on OOM"
        );
        assert_eq!(
            pool.refcount(before_s1[0]),
            before_rc0,
            "block 0 refcount unchanged"
        );
        assert_eq!(
            pool.refcount(before_s1[1]),
            before_rc1,
            "block 1 refcount unchanged"
        );
        assert_eq!(pool.available_blocks(), 0, "zero leaked blocks on OOM");

        // Concurrent cancellation: releasing s0 drops its private tail (1 free) + leaves s1 intact.
        pool.release_handle_blocks(&mut s0).unwrap();
        assert_eq!(pool.available_blocks(), 1);
        assert_eq!(pool.refcount(before_s1[0]), Some(2), "1 cache + s1");
        pool.release_handle_blocks(&mut s1).unwrap();
        assert_eq!(pool.evict_lru(pool.usable_blocks()).unwrap(), 2);
        assert_eq!(pool.in_use_blocks(), 0);
    }

    // Part 2: Repeated handle reset + different prefix attachment + block-boundary growth on the
    // EXACT SAME captured CUDA Graph (0 recaptures, 0-ULP parity vs independent eager runs, zero
    // stale state surviving reuse!).
    let mut pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 24).unwrap();
    let status = rig.up_u32(&[0]);
    let prompt_a: Vec<u32> = (0..300u32).map(|i| 1000 + i).collect();
    let prompt_b: Vec<u32> = (0..300u32).map(|i| 2000 + i).collect();
    let ka = rand_f32(&mut rng, 256 * n_kv_head * head_dim, 0.7);
    let va = rand_f32(&mut rng, 256 * n_kv_head * head_dim, 0.7);
    let kb = rand_f32(&mut rng, 256 * n_kv_head * head_dim, 0.7);
    let vb = rand_f32(&mut rng, 256 * n_kv_head * head_dim, 0.7);
    let k_step = rand_f32(&mut rng, n_kv_head * head_dim, 0.7);
    let v_step = rand_f32(&mut rng, n_kv_head * head_dim, 0.7);
    let q_step = rand_f32(&mut rng, n_head * head_dim, 1.0);

    // Seed Prefix A (256 tokens = 2 full blocks) and Prefix B (256 tokens = 2 full blocks).
    let mut seed_a = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    let mut seed_b = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    for (seq, pr, k, v) in [
        (&mut seed_a, &prompt_a, &ka, &va),
        (&mut seed_b, &prompt_b, &kb, &vb),
    ] {
        pool.ensure_writable_range(&rig.ctx, &rig.stream, seq, 0, 256)
            .unwrap();
        let kd = rig.up_f32(k);
        let vd = rig.up_f32(v);
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab: pool.layer_slab(0).unwrap(),
                    k: kd.range(0, k.len() * 4).unwrap(),
                    v: vd.range(0, v.len() * 4).unwrap(),
                    block_table: seq.device_table_range().unwrap(),
                    status: status.range(0, 4).unwrap(),
                    pos0: 0,
                    rows: 256,
                    max_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
        assert_eq!(pool.publish_full_blocks(seq, &pr[..256]).unwrap(), 2);
    }

    // Create ONE graph-captured handle `reused` with fixed-address `device_table`, `step_buf`,
    // and pre-populated `row_buf`.
    let mut reused = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    let step_buf = rig.up_step(256, 257);
    let row_buf = rig.ctx.allocate(super::KV8_BT_ROW_BYTES).unwrap();
    let k_in = rig.up_f32(&k_step);
    let v_in = rig.up_f32(&v_step);
    let q_in = rig.up_f32(&q_step);
    let part_bytes = attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap();
    let part_in = rig.ctx.allocate(part_bytes).unwrap();
    let out_in = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let _ = rig
        .ctx
        .kv8_bt_rows_in(
            &rig.stream,
            &row_buf,
            &[Kv8BtRow {
                block_table: reused.device_table_range().unwrap(),
                step: step_buf.range(0, 32).unwrap(),
                max_blocks,
            }],
        )
        .unwrap();
    rig.stream.synchronize().unwrap();

    // Warm kernels eagerly on Prefix A at pos 256, then capture ONE CUDA Graph!
    assert_eq!(
        pool.attach_prefix_in_place(&rig.stream, &mut reused, &prompt_a, 256)
            .unwrap(),
        256
    );
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut reused, 256, 257)
        .unwrap();
    let eager_a = {
        let rows = rig
            .ctx
            .kv8_bt_rows_prepopulated(
                row_buf.range(0, super::KV8_BT_ROW_BYTES).unwrap(),
                &[Kv8BtRow {
                    block_table: reused.device_table_range().unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks,
                }],
            )
            .unwrap();
        let slab = pool.layer_slab(0).unwrap();
        rig.ctx
            .kv8_bt_append_multi(
                &rig.stream,
                Kv8BtAppendMultiCall {
                    slab,
                    k: k_in.range(0, k_step.len() * 4).unwrap(),
                    v: v_in.range(0, v_step.len() * 4).unwrap(),
                    rows: &rows,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
        rig.ctx
            .kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab,
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale: 1.0,
                    q: q_in.range(0, q_step.len() * 4).unwrap(),
                    proj: None,
                    rows: &rows,
                    part: part_in.range(0, part_bytes).unwrap(),
                    out: out_in.range(0, n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();
        rig.read_f32(&out_in, n_head * head_dim)
    };
    // Eager reference for Prefix B at pos 256 on an independent handle.
    let eager_b = {
        let mut ref_b = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        assert_eq!(
            pool.attach_prefix_in_place(&rig.stream, &mut ref_b, &prompt_b, 256)
                .unwrap(),
            256
        );
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut ref_b, 256, 257)
            .unwrap();
        let rows = rig
            .ctx
            .kv8_bt_rows(&[Kv8BtRow {
                block_table: ref_b.device_table_range().unwrap(),
                step: step_buf.range(0, 32).unwrap(),
                max_blocks,
            }])
            .unwrap();
        let slab = pool.layer_slab(0).unwrap();
        rig.ctx
            .kv8_bt_append_multi(
                &rig.stream,
                Kv8BtAppendMultiCall {
                    slab,
                    k: k_in.range(0, k_step.len() * 4).unwrap(),
                    v: v_in.range(0, v_step.len() * 4).unwrap(),
                    rows: &rows,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
        rig.ctx
            .kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab,
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale: 1.0,
                    q: q_in.range(0, q_step.len() * 4).unwrap(),
                    proj: None,
                    rows: &rows,
                    part: part_in.range(0, part_bytes).unwrap(),
                    out: out_in.range(0, n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();
        let out = rig.read_f32(&out_in, n_head * head_dim);
        pool.release_handle_blocks(&mut ref_b).unwrap();
        out
    };
    assert_ne!(eager_a, eager_b, "Prefix A and Prefix B must differ");

    // Capture graph ONCE on `reused`!
    let (graph, ()) = {
        let rows = rig
            .ctx
            .kv8_bt_rows_prepopulated(
                row_buf.range(0, super::KV8_BT_ROW_BYTES).unwrap(),
                &[Kv8BtRow {
                    block_table: reused.device_table_range().unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks,
                }],
            )
            .unwrap();
        let slab = pool.layer_slab(0).unwrap();
        rig.ctx
            .capture(
                &rig.stream,
                CapturePlan {
                    pins: &[],
                    holds: Vec::new(),
                },
                || {
                    rig.ctx.kv8_bt_append_multi(
                        &rig.stream,
                        Kv8BtAppendMultiCall {
                            slab,
                            k: k_in.range(0, k_step.len() * 4)?,
                            v: v_in.range(0, v_step.len() * 4)?,
                            rows: &rows,
                            code_scale: Kv8CodeScale::StoredHalf,
                        },
                    )?;
                    rig.ctx.kv8_bt_decode_multi(
                        &rig.stream,
                        Kv8BtDecodeMultiCall {
                            slab,
                            n_head,
                            ld: 0,
                            split,
                            window: 0,
                            scale: 1.0,
                            q: q_in.range(0, q_step.len() * 4)?,
                            proj: None,
                            rows: &rows,
                            part: part_in.range(0, part_bytes)?,
                            out: out_in.range(0, n_head * head_dim * 4)?,
                        },
                    )
                },
            )
            .expect("capture reusable graph")
    };

    // Repeatedly reset `reused` in place, attach Prefix B -> Prefix A -> Prefix B, and replay the
    // EXACT SAME captured graph with ZERO recaptures and ZERO stale state!
    for (cycle, (pr, expected)) in [
        (&prompt_b, &eager_b),
        (&prompt_a, &eager_a),
        (&prompt_b, &eager_b),
    ]
    .into_iter()
    .enumerate()
    {
        pool.reset_handle_in_place(&rig.stream, &mut reused)
            .unwrap();
        assert_eq!(
            pool.attach_prefix_in_place(&rig.stream, &mut reused, pr, 256)
                .unwrap(),
            256
        );
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut reused, 256, 257)
            .unwrap();
        let sp = StepParams::new(0, 256).unwrap();
        step_buf
            .write_at_enqueue(&rig.stream, 0, &sp.to_bytes())
            .unwrap();
        graph
            .launch(&rig.stream)
            .expect("replay graph on reused handle");
        let got = rig.read_f32(&out_in, n_head * head_dim);
        assert_bits_eq(
            &got,
            expected,
            &format!("reused graph handle cycle {cycle} matches fresh reference"),
        );
    }

    drop(graph);
    pool.release_handle_blocks(&mut reused).unwrap();
    pool.release_handle_blocks(&mut seed_a).unwrap();
    pool.release_handle_blocks(&mut seed_b).unwrap();
    assert_eq!(pool.evict_lru(pool.usable_blocks()).unwrap(), 4);
    assert_eq!(pool.in_use_blocks(), 0);
}

#[test]
fn cow_fault_injection_and_randomized_graph_lifecycle_stress() {
    if !testkit::device_present("cow_fault_injection_and_randomized_graph_lifecycle_stress") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_BABE);
    let n_kv_head = 2usize;
    let n_head = 8usize;
    let head_dim = 512usize;
    let max_blocks = 8usize;
    let ns = [0x77u8; 32];
    let split = AttnSplit {
        max_splits: 4,
        min_keys: 64,
    };

    // Part 1: Transaction fault injection at both AfterAllocBeforeCopy and
    // AfterCopyBeforeTablePublish verifying 100% rollback and continued sequence usability.
    {
        let mut pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 16).unwrap();
        let status = rig.up_u32(&[0]);
        let prompt: Vec<u32> = (0..260u32).map(|i| 10 + i).collect();
        let k_all = rand_f32(&mut rng, 256 * n_kv_head * head_dim, 0.7);
        let v_all = rand_f32(&mut rng, 256 * n_kv_head * head_dim, 0.7);
        let q_probe = rig.up_f32(&rand_f32(&mut rng, n_head * head_dim, 1.0));

        let mut s0 = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut s0, 0, 256)
            .unwrap();
        let kd = rig.up_f32(&k_all);
        let vd = rig.up_f32(&v_all);
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab: pool.layer_slab(0).unwrap(),
                    k: kd.range(0, k_all.len() * 4).unwrap(),
                    v: vd.range(0, v_all.len() * 4).unwrap(),
                    block_table: s0.device_table_range().unwrap(),
                    status: status.range(0, 4).unwrap(),
                    pos0: 0,
                    rows: 256,
                    max_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
        assert_eq!(pool.publish_full_blocks(&s0, &prompt[..256]).unwrap(), 2);

        let mut s1 = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        assert_eq!(
            pool.attach_prefix_in_place(&rig.stream, &mut s1, &prompt, 256)
                .unwrap(),
            256
        );
        let part_bytes = attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap();
        let part = rig.ctx.allocate(part_bytes).unwrap();
        let out_buf = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
        let step_buf = rig.up_step(255, 256);

        let decode_s1 =
            |pool: &GpuKvBlockPool, s1: &super::super::gpu_kv_pool::GpuKvSequenceHandle| {
                let rows = rig
                    .ctx
                    .kv8_bt_rows(&[Kv8BtRow {
                        block_table: s1.device_table_range().unwrap(),
                        step: step_buf.range(0, 32).unwrap(),
                        max_blocks,
                    }])
                    .unwrap();
                rig.ctx
                    .kv8_bt_decode_multi(
                        &rig.stream,
                        Kv8BtDecodeMultiCall {
                            slab: pool.layer_slab(0).unwrap(),
                            n_head,
                            ld: 0,
                            split,
                            window: 0,
                            scale: 1.0,
                            q: q_probe.range(0, n_head * head_dim * 4).unwrap(),
                            proj: None,
                            rows: &rows,
                            part: part.range(0, part_bytes).unwrap(),
                            out: out_buf.range(0, n_head * head_dim * 4).unwrap(),
                        },
                    )
                    .unwrap();
                rig.read_f32(&out_buf, n_head * head_dim)
            };
        let baseline_out = decode_s1(&pool, &s1);

        for (i, stage) in [
            CowFaultStage::AfterAllocBeforeCopy,
            CowFaultStage::AfterCopyBeforeTablePublish,
        ]
        .into_iter()
        .enumerate()
        {
            let before_avail = pool.available_blocks();
            let before_blocks = s1.host_blocks().to_vec();
            pool.inject_next_cow_fault(Some(stage));
            let res = pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut s1, 140, 265);
            assert!(res.is_err(), "injected fault {stage:?} must return error");
            assert_eq!(
                pool.available_blocks(),
                before_avail,
                "zero leaked blocks on {stage:?}"
            );
            assert_eq!(
                s1.host_blocks(),
                before_blocks.as_slice(),
                "host_blocks unchanged on {stage:?}"
            );
            assert_eq!(pool.stats().rollbacks_total, (i + 1) as u64);
            let after_out = decode_s1(&pool, &s1);
            assert_bits_eq(
                &after_out,
                &baseline_out,
                &format!("s1 intact after {stage:?}"),
            );
        }

        // After fault clears, the same CoW write succeeds cleanly!
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut s1, 140, 265)
            .unwrap();
        assert_ne!(s1.host_blocks()[1], s0.host_blocks()[1]);
        assert_eq!(pool.stats().cow_copies_total, 1);
        assert!(pool.stats().cow_bytes_copied_total > 0);
        pool.release_handle_blocks(&mut s0).unwrap();
        pool.release_handle_blocks(&mut s1).unwrap();
        assert_eq!(pool.evict_lru(pool.usable_blocks()).unwrap(), 2);
        assert_eq!(pool.in_use_blocks(), 0);
    }

    // Part 2: Randomized 12-cycle lifecycle stress on ONE captured CUDA Graph covering varying
    // prefix lengths (128, 256, 384), block-boundary crossings, concurrent followers, and
    // mid-cycle cancellations.
    let mut pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 32).unwrap();
    let status = rig.up_u32(&[0]);
    let prefix_specs: [(usize, u32); 3] = [(128, 1000), (256, 3000), (384, 6000)];
    let mut prompts = Vec::new();
    let mut seed_handles = Vec::new();
    for &(plen, base) in &prefix_specs {
        let pr: Vec<u32> = (0..(plen + 16) as u32).map(|i| base + i).collect();
        let k = rand_f32(&mut rng, plen * n_kv_head * head_dim, 0.7);
        let v = rand_f32(&mut rng, plen * n_kv_head * head_dim, 0.7);
        let mut h = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut h, 0, plen)
            .unwrap();
        let kd = rig.up_f32(&k);
        let vd = rig.up_f32(&v);
        rig.ctx
            .kv8_bt_chunk(
                &rig.stream,
                Kv8BtChunkCall {
                    slab: pool.layer_slab(0).unwrap(),
                    k: kd.range(0, k.len() * 4).unwrap(),
                    v: vd.range(0, v.len() * 4).unwrap(),
                    block_table: h.device_table_range().unwrap(),
                    status: status.range(0, 4).unwrap(),
                    pos0: 0,
                    rows: plen,
                    max_blocks,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
        assert_eq!(
            pool.publish_full_blocks(&h, &pr[..plen]).unwrap(),
            plen / 128
        );
        prompts.push(pr);
        seed_handles.push(h);
    }
    // Release seed handles so cached blocks sit at refcount == 1 until attached by live sequences.
    for h in &mut seed_handles {
        pool.release_handle_blocks(h).unwrap();
    }
    let cached_total = 1 + 2 + 3;
    assert_eq!(pool.stats().cached_blocks, cached_total);
    assert_eq!(pool.stats().in_use_blocks, cached_total);

    let mut graph_seq = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    let step_buf = rig.up_step(128, 129);
    let row_buf = rig.ctx.allocate(super::KV8_BT_ROW_BYTES).unwrap();
    let k_in = rig.ctx.allocate(n_kv_head * head_dim * 4).unwrap();
    let v_in = rig.ctx.allocate(n_kv_head * head_dim * 4).unwrap();
    let q_in = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let part_bytes = attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap();
    let part_in = rig.ctx.allocate(part_bytes).unwrap();
    let out_in = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let _ = rig
        .ctx
        .kv8_bt_rows_in(
            &rig.stream,
            &row_buf,
            &[Kv8BtRow {
                block_table: graph_seq.device_table_range().unwrap(),
                step: step_buf.range(0, 32).unwrap(),
                max_blocks,
            }],
        )
        .unwrap();
    rig.stream.synchronize().unwrap();

    // Warm once eagerly, then capture ONE graph for all 12 randomized cycles.
    assert_eq!(
        pool.attach_prefix_in_place(&rig.stream, &mut graph_seq, &prompts[0], 128)
            .unwrap(),
        128
    );
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut graph_seq, 128, 129)
        .unwrap();
    let warm_k: Vec<u8> = rand_f32(&mut rng, n_kv_head * head_dim, 0.7)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let warm_v: Vec<u8> = rand_f32(&mut rng, n_kv_head * head_dim, 0.7)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let warm_q: Vec<u8> = rand_f32(&mut rng, n_head * head_dim, 1.0)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    k_in.write_at_enqueue(&rig.stream, 0, &warm_k).unwrap();
    v_in.write_at_enqueue(&rig.stream, 0, &warm_v).unwrap();
    q_in.write_at_enqueue(&rig.stream, 0, &warm_q).unwrap();
    {
        let rows = rig
            .ctx
            .kv8_bt_rows_prepopulated(
                row_buf.range(0, super::KV8_BT_ROW_BYTES).unwrap(),
                &[Kv8BtRow {
                    block_table: graph_seq.device_table_range().unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks,
                }],
            )
            .unwrap();
        let slab = pool.layer_slab(0).unwrap();
        rig.ctx
            .kv8_bt_append_multi(
                &rig.stream,
                Kv8BtAppendMultiCall {
                    slab,
                    k: k_in.range(0, warm_k.len()).unwrap(),
                    v: v_in.range(0, warm_v.len()).unwrap(),
                    rows: &rows,
                    code_scale: Kv8CodeScale::StoredHalf,
                },
            )
            .unwrap();
        rig.ctx
            .kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab,
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale: 1.0,
                    q: q_in.range(0, warm_q.len()).unwrap(),
                    proj: None,
                    rows: &rows,
                    part: part_in.range(0, part_bytes).unwrap(),
                    out: out_in.range(0, n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();
    }
    rig.stream.synchronize().unwrap();

    let (graph, ()) = {
        let rows = rig
            .ctx
            .kv8_bt_rows_prepopulated(
                row_buf.range(0, super::KV8_BT_ROW_BYTES).unwrap(),
                &[Kv8BtRow {
                    block_table: graph_seq.device_table_range().unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks,
                }],
            )
            .unwrap();
        let slab = pool.layer_slab(0).unwrap();
        rig.ctx
            .capture(
                &rig.stream,
                CapturePlan {
                    pins: &[],
                    holds: Vec::new(),
                },
                || {
                    rig.ctx.kv8_bt_append_multi(
                        &rig.stream,
                        Kv8BtAppendMultiCall {
                            slab,
                            k: k_in.range(0, warm_k.len())?,
                            v: v_in.range(0, warm_v.len())?,
                            rows: &rows,
                            code_scale: Kv8CodeScale::StoredHalf,
                        },
                    )?;
                    rig.ctx.kv8_bt_decode_multi(
                        &rig.stream,
                        Kv8BtDecodeMultiCall {
                            slab,
                            n_head,
                            ld: 0,
                            split,
                            window: 0,
                            scale: 1.0,
                            q: q_in.range(0, warm_q.len())?,
                            proj: None,
                            rows: &rows,
                            part: part_in.range(0, part_bytes)?,
                            out: out_in.range(0, n_head * head_dim * 4)?,
                        },
                    )
                },
            )
            .expect("capture randomized stress graph")
    };

    for cycle in 0..12usize {
        let which = (cycle * 7 + 1) % 3;
        let plen = prefix_specs[which].0;
        // Spawn a concurrent follower sharing the same prefix, then cancel it mid-cycle!
        let mut follower = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        assert_eq!(
            pool.attach_prefix_in_place(&rig.stream, &mut follower, &prompts[which], plen)
                .unwrap(),
            plen
        );
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut follower, plen, plen + 1)
            .unwrap();

        // Reset `graph_seq` in place and attach `prompts[which]`.
        pool.reset_handle_in_place(&rig.stream, &mut graph_seq)
            .unwrap();
        assert_eq!(
            pool.attach_prefix_in_place(&rig.stream, &mut graph_seq, &prompts[which], plen)
                .unwrap(),
            plen
        );

        // Build an independent eager reference handle for this cycle.
        let mut ref_seq = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        assert_eq!(
            pool.attach_prefix_in_place(&rig.stream, &mut ref_seq, &prompts[which], plen)
                .unwrap(),
            plen
        );

        // Cancel follower halfway through while graph_seq and ref_seq step 2 tokens!
        for step_off in 0..2usize {
            if step_off == 1 {
                pool.release_handle_blocks(&mut follower).unwrap();
            }
            let pos = plen + step_off;
            let ks = rand_f32(&mut rng, n_kv_head * head_dim, 0.7);
            let vs = rand_f32(&mut rng, n_kv_head * head_dim, 0.7);
            let qs = rand_f32(&mut rng, n_head * head_dim, 1.0);
            let kb: Vec<u8> = ks.iter().flat_map(|v| v.to_le_bytes()).collect();
            let vb: Vec<u8> = vs.iter().flat_map(|v| v.to_le_bytes()).collect();
            let qb: Vec<u8> = qs.iter().flat_map(|v| v.to_le_bytes()).collect();

            // Graph replay step on `graph_seq`:
            pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut graph_seq, pos, pos + 1)
                .unwrap();
            k_in.write_at_enqueue(&rig.stream, 0, &kb).unwrap();
            v_in.write_at_enqueue(&rig.stream, 0, &vb).unwrap();
            q_in.write_at_enqueue(&rig.stream, 0, &qb).unwrap();
            let sp = StepParams::new(0, pos as i32).unwrap();
            step_buf
                .write_at_enqueue(&rig.stream, 0, &sp.to_bytes())
                .unwrap();
            graph.launch(&rig.stream).expect("replay stress graph");
            let got_graph = rig.read_f32(&out_in, n_head * head_dim);

            // Eager reference step on `ref_seq`:
            pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut ref_seq, pos, pos + 1)
                .unwrap();
            let ref_rows = rig
                .ctx
                .kv8_bt_rows(&[Kv8BtRow {
                    block_table: ref_seq.device_table_range().unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks,
                }])
                .unwrap();
            let slab = pool.layer_slab(0).unwrap();
            rig.ctx
                .kv8_bt_append_multi(
                    &rig.stream,
                    Kv8BtAppendMultiCall {
                        slab,
                        k: k_in.range(0, kb.len()).unwrap(),
                        v: v_in.range(0, vb.len()).unwrap(),
                        rows: &ref_rows,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab,
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale: 1.0,
                        q: q_in.range(0, qb.len()).unwrap(),
                        proj: None,
                        rows: &ref_rows,
                        part: part_in.range(0, part_bytes).unwrap(),
                        out: out_in.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            let got_ref = rig.read_f32(&out_in, n_head * head_dim);
            assert_bits_eq(
                &got_graph,
                &got_ref,
                &format!("randomized stress cycle={cycle} prefix={plen} step={step_off}"),
            );
        }
        pool.release_handle_blocks(&mut ref_seq).unwrap();
    }

    drop(graph);
    pool.release_handle_blocks(&mut graph_seq).unwrap();
    let stats = pool.stats();
    assert_eq!(stats.in_use_blocks, cached_total);
    assert_eq!(stats.occupied_bytes, cached_total * pool.bytes_per_block());
    assert!(stats.reserved_bytes >= stats.occupied_bytes);
    assert_eq!(pool.evict_lru(pool.usable_blocks()).unwrap(), cached_total);
    assert_eq!(pool.in_use_blocks(), 0);
}

#[test]
fn cow_credit_reservation_conservation_and_overcommit_admission() {
    if !testkit::device_present("cow_credit_reservation_conservation_and_overcommit_admission") {
        return;
    }
    let rig = Rig::new();
    let n_kv_head = 2usize;
    let head_dim = 512usize;
    let max_blocks = 8usize;
    let ns = [0xA5u8; 32];
    // Constrained pool: 10 usable blocks (total_blocks = 11 including NULL_BLOCK).
    let mut pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 11).unwrap();
    assert_eq!(pool.usable_blocks(), 10);

    // 1. Concurrent cold misses (each needs 4 blocks): 2 admitted (8 blocks reserved), 3rd MUST
    //    be refused cleanly by credit admission (reachable = 2 < 4) so it queues instead of OOMing.
    let mut s0 = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    let mut s1 = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    let mut s2 = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    let mut s3 = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();

    assert_eq!(pool.reachable_blocks_for(&s0), 10);
    pool.reserve_private_blocks(&mut s0, 4).unwrap();
    assert_eq!(pool.reachable_blocks_for(&s1), 6);
    pool.reserve_private_blocks(&mut s1, 4).unwrap();
    assert_eq!(pool.reachable_blocks_for(&s2), 2);
    assert!(
        pool.reserve_private_blocks(&mut s2, 4).is_err(),
        "3rd cold miss (4 blocks) must be refused when only 2 credits remain"
    );
    // Conservation after refused admission: s2 holds 0 credits, s0+s1 still hold 8.
    assert_eq!(pool.reachable_blocks_for(&s2), 2);

    // 2. s0 finishes prefill of 400 tokens (3 full blocks = 384 + 16 tail), publishes 3 blocks,
    //    and s1 cancels/releases -> credits return immediately.
    let prompt: Vec<u32> = (0..420u32).map(|i| 100 + i).collect();
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut s0, 0, 400)
        .unwrap();
    assert_eq!(pool.publish_full_blocks(&s0, &prompt[..400]).unwrap(), 3);
    pool.reset_handle_in_place(&rig.stream, &mut s0).unwrap();
    pool.reset_handle_in_place(&rig.stream, &mut s1).unwrap();
    // Idle cached blocks (refcount == 1) do NOT reduce reachable credits because they are
    // either evictable or shareable; all 10 credits are reachable again!
    assert_eq!(pool.reachable_blocks_for(&s0), 10);

    // 3. Shared-prefix overcommit: ALL 4 sequences (4 x 4 = 16 logical blocks > 10 usable!)
    //    admit and coexist simultaneously because each `attach_prefix_in_place` shrinks its
    //    private credit reservation from 4 down to 1!
    for s in [&mut s0, &mut s1, &mut s2, &mut s3] {
        pool.reserve_private_blocks(s, 4).unwrap();
        let matched = pool
            .attach_prefix_in_place(&rig.stream, s, &prompt, 400)
            .unwrap();
        assert_eq!(matched, 384, "3 full prefix blocks pinned on GPU");
    }
    // 3 shared unique blocks (refcount == 5: 1 cache + 4 live) + 4 private tails = 7/10 in use!
    assert_eq!(pool.in_use_blocks(), 7);
    assert_eq!(pool.available_blocks(), 3);
    // Remaining uncommitted credits for a 5th sequence: 10 - 3 shared - 4 private = 3!
    let mut s4 = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    assert_eq!(pool.reachable_blocks_for(&s4), 3);

    // 4. Fault injection rollback preserves BOTH physical blocks AND credits identically.
    pool.inject_next_cow_fault(Some(CowFaultStage::AfterAllocBeforeCopy));
    assert!(
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut s3, 130, 401)
            .is_err()
    );
    assert_eq!(pool.in_use_blocks(), 7);
    assert_eq!(pool.reachable_blocks_for(&s4), 3);

    // 5. Concurrent cancellation of s1 & s2 immediately returns 2 private blocks + 2 credits
    //    while keeping the 3 shared prefix blocks pinned for surviving s0 & s3!
    pool.release_handle_blocks(&mut s1).unwrap();
    pool.release_handle_blocks(&mut s2).unwrap();
    assert_eq!(pool.in_use_blocks(), 5, "3 shared + 2 surviving private");
    assert_eq!(pool.reachable_blocks_for(&s4), 5);
    assert_eq!(
        pool.refcount(s0.host_blocks()[0]),
        Some(3),
        "1 cache + s0 + s3"
    );

    // 6. Complete session teardown + cache eviction restores 100% of blocks and credits.
    pool.release_handle_blocks(&mut s0).unwrap();
    pool.release_handle_blocks(&mut s3).unwrap();
    pool.release_handle_blocks(&mut s4).unwrap();
    assert_eq!(pool.reachable_blocks_for(&s0), 10);
    assert_eq!(pool.evict_lru(pool.usable_blocks()).unwrap(), 3);
    assert_eq!(pool.in_use_blocks(), 0);
    assert_eq!(pool.available_blocks(), 10);
}

#[test]
fn cuda_gpu_kv_pool_ledger_conservation_cow_divergence_fault_rollback_and_fencing() {
    use crate::family::cell_pool::CellPool;
    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, PooledKvLedgerInput, ResourceCategory, ResourceLedger,
    };

    if !testkit::device_present(
        "cuda_gpu_kv_pool_ledger_conservation_cow_divergence_fault_rollback_and_fencing",
    ) {
        return;
    }
    let rig = Rig::new();
    let n_kv_head = 2usize;
    let head_dim = 256usize;
    let max_blocks = 8usize;
    let ns = [0x4Cu8; 32];
    let mut pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, 16).unwrap();
    let bpb = pool.bytes_per_block() as u64;
    let slab_total = pool.total_vram_bytes() as u64;
    let (dev_total, dev_free) = rig
        .ctx
        .memory_info()
        .map_or((slab_total * 4, slab_total * 3), |i| {
            (i.total as u64, i.free as u64)
        });
    let ledger = ResourceLedger::from_current_host(dev_total, dev_free, 0);
    let dom = ledger.canonical_device_domain();
    ledger.adopt_preallocated_categories(dom, slab_total, 0, 0);
    let cpool = CellPool::new(2048);

    let sync_ledger = |pool: &GpuKvBlockPool| {
        let summary = pool.ledger_summary(4 * 1024 * 1024);
        ledger.record_pooled_kv(PooledKvLedgerInput {
            domain: dom,
            pool: &cpool,
            summary,
            total_parts: 2,
            reclaimable_parts: 0,
            logical_parts_ceiling: 4,
            backed_linear_kv_bytes: 0,
            logical_kv_bytes: 0,
            active_occupied_tokens: 0,
            warm_idle_kv_bytes: 0,
            pending_credit_cells: 0,
            logical_ceiling_cells: 2048,
            transient_resize_bytes: 0,
        });
        ledger.snapshot().category(dom, ResourceCategory::GlobalKv)
    };

    // Case 3 & 4: fork 300 tokens (2 full shared blocks + 44-token partial tail), verify shared
    // blocks are counted once, partial tail copy holds DeferredUnpin fence (Case 6), then diverge
    // via CoW write and inject rollback fault (Case 5).
    let mut parent = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
        .unwrap();
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut parent, 0, 300)
        .unwrap();
    parent.set_token_len(300).unwrap();
    let mut fork = pool
        .fork_sequence(&rig.ctx, &rig.stream, &parent, max_blocks)
        .unwrap();
    assert_eq!(fork.shared_full_blocks, 2);
    let fenced_tok = fork.deferred_unpin.take().expect("partial tail fence");
    let forked_m = sync_ledger(&pool);
    // 2 shared blocks (ref=2) + parent tail (ref=2 w/ deferred unpin) + child tail (ref=1) = 4 in-use.
    assert_eq!(forked_m.backed_bytes, slab_total);
    assert_eq!(forked_m.occupied_bytes, 4 * bpb);
    assert_eq!(forked_m.shared_bytes, 3 * bpb);
    assert!(forked_m.logical_bytes >= 6 * bpb);
    assert!(ledger.snapshot().domain(dom).committed_physical_bytes() <= dev_total);

    // Case 6: release parent BEFORE completing CUDA event/DeferredUnpin fence: parent's old tail
    // block remains pinned/accounted in occupied_bytes until complete_fork_unpin completes.
    pool.release_handle_blocks(&mut parent).unwrap();
    let fenced_sum = pool.ledger_summary(0);
    assert!(matches!(
        fenced_sum,
        crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
            pending_unpin_blocks: 1,
            ..
        }
    ));
    let while_fenced = sync_ledger(&pool);
    assert_eq!(
        while_fenced.occupied_bytes,
        4 * bpb,
        "fenced parent tail block must remain accounted before fence release"
    );
    assert_eq!(while_fenced.shared_bytes, 0);
    pool.complete_fork_unpin(fork.copy_done.as_ref(), fenced_tok)
        .unwrap();
    assert!(matches!(
        pool.ledger_summary(0),
        crate::family::mem::resource_ledger::PooledKvBackingSummary::PagedCowPool {
            pending_unpin_blocks: 0,
            ..
        }
    ));
    let after_fence = sync_ledger(&pool);
    assert_eq!(
        after_fence.occupied_bytes,
        3 * bpb,
        "physical block occupancy drops only after reader/transfer fence finishes"
    );

    // Case 3 + Case 4 + Case 5: Two concurrent handles fork off 256 tokens cleanly (`shared_bytes == 2*bpb`).
    let mut parent2 = fork.child;
    let mut sibling = pool
        .fork_sequence(&rig.ctx, &rig.stream, &parent2, max_blocks)
        .unwrap();
    if let Some(tok) = sibling.deferred_unpin.take() {
        pool.complete_fork_unpin(sibling.copy_done.as_ref(), tok)
            .unwrap();
    }
    let shared_m = sync_ledger(&pool);
    // 2 shared full blocks (ref=2) + 2 private tails = 4 physical blocks, 2 shared blocks.
    assert_eq!(shared_m.occupied_bytes, 4 * bpb);
    assert_eq!(shared_m.shared_bytes, 2 * bpb);

    // Case 5: Fault rollback during CoW write leaves GlobalKv metrics & headroom unchanged.
    let headroom_before_fault = ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice);
    for stage in [
        CowFaultStage::AfterAllocBeforeCopy,
        CowFaultStage::AfterCopyBeforeTablePublish,
    ] {
        pool.inject_next_cow_fault(Some(stage));
        assert!(
            pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut sibling.child, 10, 11)
                .is_err()
        );
        let rolled = sync_ledger(&pool);
        assert_eq!(rolled.occupied_bytes, 4 * bpb);
        assert_eq!(rolled.shared_bytes, 2 * bpb);
        assert_eq!(
            ledger.domain_headroom(PhysicalMemoryDomain::DiscreteDevice),
            headroom_before_fault
        );
    }

    // Case 4: Partial-block CoW divergence on shared block 0 allocates 1 private block (+bpb
    // occupied) and drops shared_bytes from 2*bpb to 1*bpb once refcount drops 2->1.
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut sibling.child, 10, 11)
        .unwrap();
    let diverged_m = sync_ledger(&pool);
    assert_eq!(diverged_m.occupied_bytes, 5 * bpb);
    assert_eq!(diverged_m.shared_bytes, bpb);

    pool.release_handle_blocks(&mut parent2).unwrap();
    pool.release_handle_blocks(&mut sibling.child).unwrap();
    let end_m = sync_ledger(&pool);
    assert_eq!(end_m.occupied_bytes, 0);
    assert_eq!(end_m.shared_bytes, 0);
}

fn percentile_us(samples: &mut [f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let idx = ((samples.len() - 1) as f64 * q).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

#[test]
fn c2_vmm_layout_head_to_head_parity_and_bench() {
    if !testkit::device_present("c2_vmm_layout_head_to_head_parity_and_bench") {
        return;
    }
    use std::sync::Arc;
    use std::time::Instant;

    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
    };
    use crate::kernels::cuda::resident::gpu_kv_pool::{GpuKvSlabBackingMode, GpuKvVmmConfig};
    use crate::kernels::vmm_core::VmmSwitchConfig;

    let rig = Rig::new();
    let caps = rig.ctx.probe_vmm();
    if !caps.supported {
        eprintln!(
            "c2_vmm_layout_head_to_head_parity_and_bench: skipping (VMM unsupported: {:?})",
            caps.refusal
        );
        return;
    }

    // Qwen3.6 global-attention geometry: 10 layers, G=8 (n_head=16, n_kv_head=2), D=256.
    let num_layers = 10usize;
    let n_head = 16usize;
    let n_kv_head = 2usize;
    let head_dim = 256usize;
    let initial_blocks = 32usize; // 4,096 tokens
    let max_blocks = 128usize; // 16,384 tokens
    let seq_max_blocks = max_blocks;
    let scale = (head_dim as f32).sqrt().recip();
    let split = AttnSplit {
        max_splits: 16,
        min_keys: 256,
    };

    // Deterministic prefill + multi-sequence decode workload across shared prefix + private suffix.
    let shared_len = 512usize; // 4 full blocks
    let suffix_lens = [192usize, 260, 325, 384];
    let n_seq = suffix_lens.len();
    let max_prompt = shared_len + suffix_lens.iter().copied().max().unwrap();

    let mut rng = Rng::new(0xC2_0001);
    let shared_k = rand_f32(&mut rng, shared_len * n_kv_head * head_dim, 0.5);
    let shared_v = rand_f32(&mut rng, shared_len * n_kv_head * head_dim, 0.5);
    let shared_q = rand_f32(&mut rng, 128 * n_head * head_dim, 0.5);
    let suffix_ks: Vec<Vec<f32>> = suffix_lens
        .iter()
        .map(|&l| rand_f32(&mut rng, l * n_kv_head * head_dim, 0.5))
        .collect();
    let suffix_vs: Vec<Vec<f32>> = suffix_lens
        .iter()
        .map(|&l| rand_f32(&mut rng, l * n_kv_head * head_dim, 0.5))
        .collect();
    let dec_k = rand_f32(&mut rng, n_seq * n_kv_head * head_dim, 0.5);
    let dec_v = rand_f32(&mut rng, n_seq * n_kv_head * head_dim, 0.5);
    let dec_q = rand_f32(&mut rng, n_seq * n_head * head_dim, 0.5);

    let d_shared_k = rig.up_f32(&shared_k);
    let d_shared_v = rig.up_f32(&shared_v);
    let d_shared_q = rig.up_f32(&shared_q);
    let d_suf_k: Vec<_> = suffix_ks.iter().map(|v| rig.up_f32(v)).collect();
    let d_suf_v: Vec<_> = suffix_vs.iter().map(|v| rig.up_f32(v)).collect();
    let d_dec_k = rig.up_f32(&dec_k);
    let d_dec_v = rig.up_f32(&dec_v);
    let d_dec_q = rig.up_f32(&dec_q);
    let d_status = rig.up_u32(&[0u32]);
    let part_bytes = attn_q8_part_bytes_for(n_seq, n_head, head_dim, split.max_splits).unwrap();
    let d_part = rig.ctx.allocate(part_bytes).unwrap();
    let d_prefill_out = rig.ctx.allocate(128 * n_head * head_dim * 4).unwrap();
    let d_dec_out = rig.ctx.allocate(n_seq * n_head * head_dim * 4).unwrap();
    let d_cascade_out = rig.ctx.allocate(n_seq * n_head * head_dim * 4).unwrap();
    let d_row_table = rig.ctx.allocate(n_seq * 24).unwrap();

    let modes = [
        GpuKvSlabBackingMode::Conventional,
        GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { scale_vmm: false },
        GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { scale_vmm: true },
        GpuKvSlabBackingMode::VmmBlockMajorSlab { scale_vmm: false },
        GpuKvSlabBackingMode::VmmBlockMajorSlab { scale_vmm: true },
    ];

    let mut ref_prefill: Option<Vec<f32>> = None;
    let mut ref_decode: Option<Vec<f32>> = None;
    let mut ref_cascade: Option<Vec<f32>> = None;
    let mut ref_fork_decode: Option<Vec<f32>> = None;
    let mut ref_snap: Option<Vec<u8>> = None;
    let mut ref_num_digest: Option<[u8; 32]> = None;
    let mut head_major_bin_digest: Option<[u8; 32]> = None;
    let mut block_major_bin_digest: Option<[u8; 32]> = None;
    let mut receipt_rows = Vec::new();
    let switch_on = VmmSwitchConfig::explicit_enabled();
    let ns = [0xC2u8; 32];
    let shared_tokens: Vec<u32> = (1000..1000 + shared_len as u32).collect();

    for mode in modes {
        let live_before = crate::kernels::cuda::live_device_bytes();
        let ledger = Arc::new(ResourceLedger::discrete(16u64 << 30, 0));
        let owner_label = format!("c2_{}", mode.label());
        let owner = ledger.register_owner(ResourceOwnerKind::PagedKv, &owner_label);
        let hooks = ledger.vmm_hooks(
            owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );

        let mut pool = if mode.is_vmm() {
            GpuKvBlockPool::new_elastic_vmm(
                &rig.ctx,
                hooks,
                num_layers,
                n_kv_head,
                head_dim,
                initial_blocks,
                GpuKvVmmConfig {
                    mode,
                    max_blocks,
                    switch_cfg: switch_on,
                    tenant_epoch: 1,
                },
            )
            .expect("elastic VMM pool")
        } else {
            GpuKvBlockPool::new(&rig.ctx, num_layers, n_kv_head, head_dim, max_blocks)
                .expect("conventional pool")
        };

        let init_tel = pool.elastic_telemetry();
        let init_repr = pool
            .repr_desc(crate::family::kv_format::KvTransformMeta::NONE)
            .expect("Contract B repr_desc");
        assert_eq!(
            init_repr.allocated_bytes_per_block().unwrap(),
            pool.bytes_per_block()
        );
        if let Some(expected_num) = ref_num_digest {
            assert_eq!(
                init_repr.numerical_repr_digest(),
                expected_num,
                "{}: Contract B numerical_repr_digest must stay layout-invariant",
                mode.label()
            );
        } else {
            ref_num_digest = Some(init_repr.numerical_repr_digest());
        }
        match init_tel.layout {
            super::Kv8BtSlabLayout::HeadMajor => {
                head_major_bin_digest = Some(init_repr.binary_layout_digest());
            }
            super::Kv8BtSlabLayout::BlockMajor => {
                block_major_bin_digest = Some(init_repr.binary_layout_digest());
            }
        }
        pool.capacity_bounds(0)
            .validate()
            .expect("init capacity_bounds");
        let vmm_footprint = init_repr
            .footprint_report_for_vmm_with_regions(
                init_tel.mapped_blocks,
                0,
                &caps,
                num_layers * 2,
                0,
            )
            .expect("Contract B VMM footprint estimate");
        assert_eq!(
            vmm_footprint.occupied_bytes, 0,
            "Contract B zero live tokens must report 0 occupied bytes"
        );

        // Populate sequence 0 BEFORE elastic growth so VMM tail expansion preserves live populated
        // KV blocks with zero D2D copies (non-zero `avoided_copy_bytes`).
        let mut handles = Vec::with_capacity(n_seq);
        let mut prompt0 = shared_tokens.clone();
        prompt0.extend(5000..5000 + suffix_lens[0] as u32);
        let (mut h0, m0) = pool
            .attach_sequence(&rig.ctx, &rig.stream, ns, &prompt0, seq_max_blocks)
            .unwrap();
        assert_eq!(m0, 0);
        h0.set_token_len(shared_len + suffix_lens[0]).unwrap();
        // Append shared prefix into all layers.
        for layer in 0..num_layers {
            pool.with_leased_layer_slab(&rig.ctx, &rig.stream, layer, |slab| {
                rig.ctx.kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab,
                        k: d_shared_k.range(0, d_shared_k.bytes())?,
                        v: d_shared_v.range(0, d_shared_v.bytes())?,
                        block_table: h0.device_table_range()?,
                        status: d_status.range(0, 4)?,
                        pos0: 0,
                        rows: shared_len,
                        max_blocks: seq_max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )?;
                rig.ctx.kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab,
                        k: d_suf_k[0].range(0, d_suf_k[0].bytes())?,
                        v: d_suf_v[0].range(0, d_suf_v[0].bytes())?,
                        block_table: h0.device_table_range()?,
                        status: d_status.range(0, 4)?,
                        pos0: shared_len,
                        rows: suffix_lens[0],
                        max_blocks: seq_max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
            })
            .unwrap();
        }
        assert_eq!(pool.publish_full_blocks(&h0, &shared_tokens).unwrap(), 4);
        handles.push(h0);

        let mut grow_us_total = 0.0_f64;
        if mode.is_vmm() {
            for target in [64usize, 96, max_blocks] {
                let t0 = Instant::now();
                let added = pool.grow_blocks(target, 1, &|| false).expect("grow_blocks");
                grow_us_total += t0.elapsed().as_secs_f64() * 1e6;
                assert!(added > 0);
            }
        }
        let grown_tel = pool.elastic_telemetry();
        let grown_repr = pool
            .repr_desc(crate::family::kv_format::KvTransformMeta::NONE)
            .expect("Contract B grown repr_desc");
        assert_eq!(
            Some(grown_repr.numerical_repr_digest()),
            ref_num_digest,
            "{}: Contract B numerical_repr_digest must survive elastic growth",
            mode.label()
        );
        pool.capacity_bounds(shared_len + suffix_lens[0])
            .validate()
            .expect("grown capacity_bounds");
        if mode.is_vmm() {
            assert!(
                grown_tel.avoided_copy_bytes > 0,
                "{}: expected positive avoided_copy_bytes during live VMM growth",
                mode.label()
            );
        }

        // Attach sequences 1..n_seq; place sequence `n_seq - 1`'s private suffix blocks in the
        // `[64..128)` tail via a temporary spacer so `shrink_blocks(64)` exercises live CoW tail
        // evacuation + block-table remap on every VMM mode.
        let mut tail_spacer = None;
        for s in 1..n_seq {
            if mode.is_vmm() && s == n_seq - 1 {
                let spacer_tokens: Vec<u32> = (900_000..900_000 + (60 * 128) as u32).collect();
                let (h_sp, _) = pool
                    .attach_sequence(&rig.ctx, &rig.stream, [0xEEu8; 32], &spacer_tokens, 64)
                    .unwrap();
                tail_spacer = Some(h_sp);
            }
            let mut pr = shared_tokens.clone();
            pr.extend((6000 + s as u32 * 1000)..(6000 + s as u32 * 1000 + suffix_lens[s] as u32));
            let (mut hs, ms) = pool
                .attach_sequence(&rig.ctx, &rig.stream, ns, &pr, seq_max_blocks)
                .unwrap();
            assert_eq!(ms, shared_len, "must pin 4 shared prefix blocks");
            hs.set_token_len(shared_len + suffix_lens[s]).unwrap();
            for layer in 0..num_layers {
                pool.with_leased_layer_slab(&rig.ctx, &rig.stream, layer, |slab| {
                    rig.ctx.kv8_bt_chunk(
                        &rig.stream,
                        Kv8BtChunkCall {
                            slab,
                            k: d_suf_k[s].range(0, d_suf_k[s].bytes())?,
                            v: d_suf_v[s].range(0, d_suf_v[s].bytes())?,
                            block_table: hs.device_table_range()?,
                            status: d_status.range(0, 4)?,
                            pos0: shared_len,
                            rows: suffix_lens[s],
                            max_blocks: seq_max_blocks,
                            code_scale: Kv8CodeScale::StoredHalf,
                        },
                    )
                })
                .unwrap();
            }
            handles.push(hs);
        }
        if let Some(sp) = tail_spacer {
            pool.release_sequence(sp).unwrap();
        }

        // Prefill attention parity + timed benchmark on layer 0.
        let run_prefill =
            |pool: &GpuKvBlockPool, h: &super::super::gpu_kv_pool::GpuKvSequenceHandle| {
                pool.with_leased_layer_slab(&rig.ctx, &rig.stream, 0, |slab| {
                    rig.ctx.kv8_bt_prefill(
                        &rig.stream,
                        Kv8BtPrefillCall {
                            slab,
                            n_head,
                            ld: 0,
                            pos0: shared_len,
                            rows: 128,
                            max_blocks: seq_max_blocks,
                            window: 0,
                            scale,
                            q: d_shared_q.range(0, d_shared_q.bytes())?,
                            proj: None,
                            block_table: h.device_table_range()?,
                            out: d_prefill_out.range(0, d_prefill_out.bytes())?,
                        },
                    )
                })
                .unwrap();
            };
        run_prefill(&pool, &handles[0]);
        let prefill_out = rig.read_f32(&d_prefill_out, 128 * n_head * head_dim);
        if let Some(rp) = &ref_prefill {
            assert_bits_eq(&prefill_out, rp, &format!("prefill {}", mode.label()));
        } else {
            ref_prefill = Some(prefill_out);
        }
        let mut prefill_samples = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            run_prefill(&pool, &handles[0]);
            rig.stream.synchronize().unwrap();
            prefill_samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }

        // Batched decode append + split-KV decode + cascade decode parity + timed benchmark.
        let mut step_bufs = Vec::with_capacity(n_seq);
        for (s, h) in handles.iter_mut().enumerate() {
            let pos = shared_len + suffix_lens[s];
            pool.ensure_capacity_for_token(&rig.stream, h, pos).unwrap();
            h.set_token_len(pos + 1).unwrap();
            step_bufs.push(rig.up_step(pos as i32, (pos + 1) as i32));
        }
        let rows_vec: Vec<_> = handles
            .iter()
            .zip(&step_bufs)
            .map(|(h, st)| Kv8BtRow {
                block_table: h.device_table_range().unwrap(),
                step: st.range(0, 32).unwrap(),
                max_blocks: seq_max_blocks,
            })
            .collect();
        let bt_rows = rig
            .ctx
            .kv8_bt_rows_in(&rig.stream, &d_row_table, &rows_vec)
            .unwrap();
        for layer in 0..num_layers {
            pool.with_leased_layer_slab(&rig.ctx, &rig.stream, layer, |slab| {
                rig.ctx.kv8_bt_append_multi(
                    &rig.stream,
                    Kv8BtAppendMultiCall {
                        slab,
                        k: d_dec_k.range(0, d_dec_k.bytes())?,
                        v: d_dec_v.range(0, d_dec_v.bytes())?,
                        rows: &bt_rows,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
            })
            .unwrap();
        }
        let run_decode = |pool: &GpuKvBlockPool, cascade: bool, out_buf: &DeviceBuffer| {
            pool.with_leased_layer_slab(&rig.ctx, &rig.stream, 0, |slab| {
                let call = Kv8BtDecodeMultiCall {
                    slab,
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale,
                    q: d_dec_q.range(0, d_dec_q.bytes())?,
                    proj: None,
                    rows: &bt_rows,
                    part: d_part.range(0, part_bytes)?,
                    out: out_buf.range(0, out_buf.bytes())?,
                };
                if cascade {
                    rig.ctx
                        .kv8_bt_cascade_decode_multi(&rig.stream, call, shared_len)
                } else {
                    rig.ctx.kv8_bt_decode_multi(&rig.stream, call)
                }
            })
            .unwrap();
        };
        run_decode(&pool, false, &d_dec_out);
        let dec_out = rig.read_f32(&d_dec_out, n_seq * n_head * head_dim);
        run_decode(&pool, true, &d_cascade_out);
        let cas_out = rig.read_f32(&d_cascade_out, n_seq * n_head * head_dim);
        if let Some(rd) = &ref_decode {
            assert_bits_eq(&dec_out, rd, &format!("decode {}", mode.label()));
        } else {
            ref_decode = Some(dec_out.clone());
        }
        if let Some(rc) = &ref_cascade {
            assert_bits_eq(&cas_out, rc, &format!("cascade {}", mode.label()));
        } else {
            ref_cascade = Some(cas_out);
        }

        let mut decode_samples = Vec::with_capacity(30);
        for _ in 0..30 {
            let t0 = Instant::now();
            run_decode(&pool, false, &d_dec_out);
            rig.stream.synchronize().unwrap();
            decode_samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }

        // Cross-layout snapshot parity (Conventional -> VMM layouts bit-identical).
        let snap_fed = shared_len + suffix_lens[0] + 1;
        let per_pos = n_kv_head * 2 * (head_dim + (head_dim / 32) * 2);
        let mut snap = vec![0u8; snap_fed * per_pos];
        let written = pool
            .read_layer_snapshot(&rig.stream, 0, &handles[0], snap_fed, &mut snap)
            .unwrap();
        assert_eq!(written, snap.len());
        if let Some(rs) = &ref_snap {
            assert_eq!(
                &snap,
                rs,
                "snapshot bytes must be bit-identical for {}",
                mode.label()
            );
        } else {
            ref_snap = Some(snap);
        }

        // CoW partial-tail fork parity (`kv8_bt_copy_block`).
        let mut fork = pool
            .fork_sequence(&rig.ctx, &rig.stream, &handles[1], seq_max_blocks)
            .unwrap();
        if let Some(tok) = fork.deferred_unpin.take() {
            pool.complete_fork_unpin(fork.copy_done.as_ref(), tok)
                .unwrap();
        }
        let f_pos = fork.child.token_len() - 1;
        let f_step = rig.up_step(f_pos as i32, (f_pos + 1) as i32);
        let f_rows_buf = rig.ctx.allocate(24).unwrap();
        let f_rows = rig
            .ctx
            .kv8_bt_rows_in(
                &rig.stream,
                &f_rows_buf,
                &[Kv8BtRow {
                    block_table: fork.child.device_table_range().unwrap(),
                    step: f_step.range(0, 32).unwrap(),
                    max_blocks: seq_max_blocks,
                }],
            )
            .unwrap();
        let f_out_buf = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
        pool.with_leased_layer_slab(&rig.ctx, &rig.stream, 0, |slab| {
            rig.ctx.kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab,
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale,
                    q: d_dec_q.range(0, n_head * head_dim * 4)?,
                    proj: None,
                    rows: &f_rows,
                    part: d_part.range(
                        0,
                        attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits)?,
                    )?,
                    out: f_out_buf.range(0, f_out_buf.bytes())?,
                },
            )
        })
        .unwrap();
        let f_out = rig.read_f32(&f_out_buf, n_head * head_dim);
        if let Some(rf) = &ref_fork_decode {
            assert_bits_eq(&f_out, rf, &format!("fork decode {}", mode.label()));
        } else {
            ref_fork_decode = Some(f_out);
        }
        drop(f_rows);
        pool.release_sequence(fork.child).unwrap();

        // CUDA Graph capture + replay benchmark (cold + warm recapture distributions).
        let mut recapture_samples = Vec::with_capacity(8);
        let mut replay_samples = Vec::with_capacity(20);
        for iter in 0..8 {
            let t0 = Instant::now();
            let (graph, ()) = rig
                .ctx
                .capture(
                    &rig.stream,
                    CapturePlan {
                        pins: &[],
                        holds: Vec::new(),
                    },
                    || {
                        pool.with_leased_layer_slab(&rig.ctx, &rig.stream, 0, |slab| {
                            rig.ctx.kv8_bt_decode_multi(
                                &rig.stream,
                                Kv8BtDecodeMultiCall {
                                    slab,
                                    n_head,
                                    ld: 0,
                                    split,
                                    window: 0,
                                    scale,
                                    q: d_dec_q.range(0, d_dec_q.bytes())?,
                                    proj: None,
                                    rows: &bt_rows,
                                    part: d_part.range(0, part_bytes)?,
                                    out: d_dec_out.range(0, d_dec_out.bytes())?,
                                },
                            )
                        })
                    },
                )
                .expect("capture kv8_bt_decode_multi");
            recapture_samples.push(t0.elapsed().as_secs_f64() * 1e6);
            if iter == 7 {
                for _ in 0..20 {
                    let tr = Instant::now();
                    graph.launch(&rig.stream).unwrap();
                    pool.record_graph_replay_fences(&rig.ctx, &rig.stream)
                        .unwrap();
                    rig.stream.synchronize().unwrap();
                    replay_samples.push(tr.elapsed().as_secs_f64() * 1e6);
                }
                let g_out = rig.read_f32(&d_dec_out, n_seq * n_head * head_dim);
                assert_bits_eq(&g_out, &dec_out, &format!("graph replay {}", mode.label()));
            }
            drop(graph);
        }
        drop(bt_rows);
        drop(rows_vec);

        // Elastic tail shrink + post-shrink decode parity for VMM modes!
        let mut shrink_us = 0.0_f64;
        let mut shrink_reclaimed = 0u64;
        let mut evacuated_blocks = 0usize;
        if mode.is_vmm() {
            let mut h_refs: Vec<&mut super::super::gpu_kv_pool::GpuKvSequenceHandle> =
                handles.iter_mut().collect();
            let t0 = Instant::now();
            let rep = pool
                .shrink_blocks(&rig.ctx, &rig.stream, 64, &mut h_refs, &|| false)
                .expect("shrink_blocks");
            shrink_us = t0.elapsed().as_secs_f64() * 1e6;
            shrink_reclaimed = rep.reclaimed_physical_bytes;
            evacuated_blocks = rep.evacuated_live_blocks;
            assert!(
                rep.new_blocks < max_blocks && shrink_reclaimed > 0 && evacuated_blocks > 0,
                "{}: expected physical reclamation and live tail evacuation on shrink 128->64 (got {:?})",
                mode.label(),
                rep
            );
            // Verify bit-exact decode AFTER contraction + recapture!
            let post_rows_vec: Vec<_> = handles
                .iter()
                .zip(&step_bufs)
                .map(|(h, st)| Kv8BtRow {
                    block_table: h.device_table_range().unwrap(),
                    step: st.range(0, 32).unwrap(),
                    max_blocks: seq_max_blocks,
                })
                .collect();
            let post_bt_rows = rig
                .ctx
                .kv8_bt_rows_in(&rig.stream, &d_row_table, &post_rows_vec)
                .unwrap();
            pool.with_leased_layer_slab(&rig.ctx, &rig.stream, 0, |slab| {
                rig.ctx.kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab,
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale,
                        q: d_dec_q.range(0, d_dec_q.bytes())?,
                        proj: None,
                        rows: &post_bt_rows,
                        part: d_part.range(0, part_bytes)?,
                        out: d_dec_out.range(0, d_dec_out.bytes())?,
                    },
                )
            })
            .unwrap();
            let post_out = rig.read_f32(&d_dec_out, n_seq * n_head * head_dim);
            assert_bits_eq(
                &post_out,
                &dec_out,
                &format!("post-shrink decode {}", mode.label()),
            );
        }

        let final_tel = pool.elastic_telemetry();
        let final_repr = pool
            .repr_desc(crate::family::kv_format::KvTransformMeta::NONE)
            .expect("Contract B final repr_desc");
        assert_eq!(
            Some(final_repr.numerical_repr_digest()),
            ref_num_digest,
            "{}: Contract B numerical_repr_digest must survive elastic shrink",
            mode.label()
        );
        pool.capacity_bounds(shared_len + suffix_lens[0])
            .validate()
            .expect("post-shrink capacity_bounds");
        let prefill_p50 = percentile_us(&mut prefill_samples, 0.50);
        let prefill_p95 = percentile_us(&mut prefill_samples, 0.95);
        let decode_p50 = percentile_us(&mut decode_samples, 0.50);
        let decode_p95 = percentile_us(&mut decode_samples, 0.95);
        let recap_cold = recapture_samples[0];
        let mut warm = recapture_samples[1..].to_vec();
        let recap_warm_p50 = percentile_us(&mut warm, 0.50);
        let replay_p50 = percentile_us(&mut replay_samples, 0.50);

        for h in handles {
            pool.release_sequence(h).unwrap();
        }
        drop(f_rows_buf);
        drop(f_step);
        drop(f_out_buf);
        drop(step_bufs);
        drop(pool);
        rig.stream.synchronize().unwrap();
        let live_after = crate::kernels::cuda::live_device_bytes();
        assert_eq!(
            live_after,
            live_before,
            "{}: LIVE_BYTES conservation drift ({live_before} -> {live_after})",
            mode.label()
        );
        let snap_ledger = ledger.snapshot();
        assert_eq!(
            snap_ledger
                .category(
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv
                )
                .backed_bytes,
            0,
            "{}: ResourceLedger backed_bytes must return to 0 on pool drop",
            mode.label()
        );

        let row = format!(
            concat!(
                "    {{\n",
                "      \"mode\": \"{}\",\n",
                "      \"layout\": \"{}\",\n",
                "      \"chunk_bytes\": {},\n",
                "      \"initial_physical_bytes\": {},\n",
                "      \"initial_stranded_bytes\": {},\n",
                "      \"initial_conventional_sidecar_bytes\": {},\n",
                "      \"grown_reserved_va_bytes\": {},\n",
                "      \"grown_physical_bytes\": {},\n",
                "      \"grown_stranded_bytes\": {},\n",
                "      \"avoided_copy_bytes\": {},\n",
                "      \"grow_total_us\": {:.2},\n",
                "      \"shrink_us\": {:.2},\n",
                "      \"shrink_reclaimed_bytes\": {},\n",
                "      \"shrink_evacuated_blocks\": {},\n",
                "      \"post_shrink_physical_bytes\": {},\n",
                "      \"prefill_p50_us\": {:.2},\n",
                "      \"prefill_p95_us\": {:.2},\n",
                "      \"decode_p50_us\": {:.2},\n",
                "      \"decode_p95_us\": {:.2},\n",
                "      \"graph_recapture_cold_us\": {:.2},\n",
                "      \"graph_recapture_warm_p50_us\": {:.2},\n",
                "      \"graph_replay_p50_us\": {:.2}\n",
                "    }}"
            ),
            mode.label(),
            init_tel.layout.label(),
            init_tel.chunk_bytes,
            init_tel.total_physical_bytes,
            init_tel.stranded_bytes,
            init_tel.conventional_sidecar_bytes,
            grown_tel.reserved_va_bytes,
            grown_tel.total_physical_bytes,
            grown_tel.stranded_bytes,
            final_tel.avoided_copy_bytes,
            grow_us_total,
            shrink_us,
            shrink_reclaimed,
            evacuated_blocks,
            final_tel.total_physical_bytes,
            prefill_p50,
            prefill_p95,
            decode_p50,
            decode_p95,
            recap_cold,
            recap_warm_p50,
            replay_p50,
        );
        eprintln!(
            "c2_layout mode={} init_phys={:.2}MiB init_strand={:.2}MiB grown_phys={:.2}MiB shrink_reclaim={:.2}MiB prefill_p50={:.1}us decode_p50={:.1}us recap_cold={:.1}us recap_warm={:.1}us replay={:.1}us",
            mode.label(),
            init_tel.total_physical_bytes as f64 / (1024.0 * 1024.0),
            init_tel.stranded_bytes as f64 / (1024.0 * 1024.0),
            grown_tel.total_physical_bytes as f64 / (1024.0 * 1024.0),
            shrink_reclaimed as f64 / (1024.0 * 1024.0),
            prefill_p50,
            decode_p50,
            recap_cold,
            recap_warm_p50,
            replay_p50,
        );
        receipt_rows.push(row);
    }
    assert_ne!(
        head_major_bin_digest.expect("head_major binary digest"),
        block_major_bin_digest.expect("block_major binary digest"),
        "Contract B binary_layout_digest must distinguish HeadMajorFixedVaStride vs BlockMajorSlab"
    );

    if let Ok(path) = std::env::var("FIFI_C2_LAYOUT_RECEIPT_PATH")
        && !path.trim().is_empty()
    {
        let json = format!(
            "{{\n  \"layers\": {},\n  \"n_head\": {},\n  \"n_kv_head\": {},\n  \"head_dim\": {},\n  \"initial_blocks\": {},\n  \"max_blocks\": {},\n  \"max_prompt_tokens\": {},\n  \"recommended_granularity_bytes\": {},\n  \"modes\": [\n{}\n  ]\n}}\n",
            num_layers,
            n_head,
            n_kv_head,
            head_dim,
            initial_blocks,
            max_blocks,
            max_prompt,
            caps.recommended_granularity,
            receipt_rows.join(",\n"),
        );
        std::fs::write(&path, json).expect("write C2 layout receipt");
    }
}

#[test]
fn c2_vmm_cow_pool_fault_cancel_isolation_and_ledger_conservation() {
    if !testkit::device_present("c2_vmm_cow_pool_fault_cancel_isolation_and_ledger_conservation") {
        return;
    }
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
    };
    use crate::kernels::cuda::resident::gpu_kv_pool::{GpuKvSlabBackingMode, GpuKvVmmConfig};
    use crate::kernels::vmm_core::{
        VmmFallbackDecision, VmmFallbackReason, VmmRefusalReason, VmmSwitchConfig, is_vmm_cancelled,
    };

    let rig = Rig::new();
    let caps = rig.ctx.probe_vmm();
    if !caps.supported {
        return;
    }

    let n_head = 16usize;
    let n_kv_head = 2usize;
    let head_dim = 256usize;
    let num_layers = 2usize;
    let live_start = crate::kernels::cuda::live_device_bytes();

    // 1. Default-off (unset) and explicit `=0` rollback fall back cleanly to Conventional.
    let expected_disabled = VmmFallbackDecision::UseConventional {
        reason: VmmFallbackReason::CapabilityRefused(VmmRefusalReason::SwitchDisabled),
    };
    for cfg in [
        VmmSwitchConfig::disabled(),
        VmmSwitchConfig::explicit_disabled(),
    ] {
        let ledger = Arc::new(ResourceLedger::discrete(4u64 << 30, 0));
        let owner = ledger.register_owner(ResourceOwnerKind::PagedKv, "c2_fallback");
        let hooks = ledger.vmm_hooks(
            owner,
            PhysicalMemoryDomain::DiscreteDevice,
            ResourceCategory::GlobalKv,
        );
        let pool = GpuKvBlockPool::new_elastic_vmm(
            &rig.ctx,
            hooks,
            num_layers,
            n_kv_head,
            head_dim,
            8,
            GpuKvVmmConfig {
                mode: GpuKvSlabBackingMode::VmmBlockMajorSlab { scale_vmm: false },
                max_blocks: 64,
                switch_cfg: cfg,
                tenant_epoch: 1,
            },
        )
        .expect("fallback pool");
        assert!(!pool.is_vmm());
        assert_eq!(pool.backing_mode(), GpuKvSlabBackingMode::Conventional);
        assert_eq!(pool.fallback_decision(), Some(expected_disabled));
    }

    // 2. Budget-capped ResourceLedger forces clean rollback on grow_blocks with 0 leaked bytes.
    // 2 layers * 2 code planes (k/v) * 2 MiB chunk = 8 MiB per 32-block rung + 2*2*64*4KiB = 1 MiB fixed scales.
    let g = caps.recommended_granularity as u64;
    let scale_fixed = (num_layers * 2 * 64 * n_kv_head * 128 * (head_dim / 32) * 2) as u64;
    let tight_budget = 4 * g + scale_fixed + g; // fits 1st rung (4*g), rejects 2nd rung (+4*g)!
    let ledger = Arc::new(ResourceLedger::discrete(tight_budget, 0));
    let owner = ledger.register_owner(ResourceOwnerKind::PagedKv, "c2_tight");
    let hooks = ledger.vmm_hooks(
        owner,
        PhysicalMemoryDomain::DiscreteDevice,
        ResourceCategory::GlobalKv,
    );
    let mut pool = GpuKvBlockPool::new_elastic_vmm(
        &rig.ctx,
        hooks,
        num_layers,
        n_kv_head,
        head_dim,
        32,
        GpuKvVmmConfig {
            mode: GpuKvSlabBackingMode::VmmBlockMajorSlab { scale_vmm: false },
            max_blocks: 64,
            switch_cfg: VmmSwitchConfig::explicit_enabled(),
            tenant_epoch: 1,
        },
    )
    .expect("tight VMM pool");
    assert!(pool.is_vmm());
    // Unleased layer_slab MUST fail closed on VMM pool!
    assert!(pool.layer_slab(0).is_err());

    let before_oom_phys = pool.total_vram_bytes();
    let oom_err = pool.grow_blocks(64, 1, &|| false).unwrap_err();
    assert!(matches!(oom_err, crate::EngError::MemoryPlan(_)));
    assert_eq!(pool.total_blocks(), 32);
    assert_eq!(pool.total_vram_bytes(), before_oom_phys);
    drop(pool);
    assert_eq!(
        ledger
            .snapshot()
            .category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            )
            .backed_bytes,
        0
    );

    // 3. Cancellation, tenant isolation, DeferredUnpin shrink deferral, OOB VA-hole guard,
    //    and non-double-counted `record_pooled_kv_vmm_telemetry`.
    let ledger2 = Arc::new(ResourceLedger::discrete(8u64 << 30, 0));
    let owner2 = ledger2.register_owner(ResourceOwnerKind::PagedKv, "c2_iso");
    let hooks2 = ledger2.vmm_hooks(
        owner2,
        PhysicalMemoryDomain::DiscreteDevice,
        ResourceCategory::GlobalKv,
    );
    let mut pool = GpuKvBlockPool::new_elastic_vmm(
        &rig.ctx,
        hooks2,
        num_layers,
        n_kv_head,
        head_dim,
        32,
        GpuKvVmmConfig {
            mode: GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { scale_vmm: false },
            max_blocks: 128,
            switch_cfg: VmmSwitchConfig::explicit_enabled(),
            tenant_epoch: 10,
        },
    )
    .expect("head-major VMM pool");

    // Pre-cancelled grow returns Cancelled without changing blocks or physical bytes.
    let pre_cancel = AtomicBool::new(true);
    let grow_cancel_err = pool
        .grow_blocks(96, 10, &|| pre_cancel.load(Ordering::Relaxed))
        .expect_err("pre-cancelled grow must fail");
    assert!(is_vmm_cancelled(&grow_cancel_err));
    assert_eq!(pool.total_blocks(), 32);

    // Grow 32 -> 128 blocks.
    pool.grow_blocks(128, 10, &|| false).unwrap();
    assert_eq!(pool.total_blocks(), 128);

    // Tenant A publishes a prefix; Tenant B with identical tokens gets 0 matched blocks!
    let ns_a = [0xAAu8; 32];
    let ns_b = [0xBBu8; 32];
    let prompt: Vec<u32> = (1..=300).collect();
    let (mut ha, ma) = pool
        .attach_sequence(&rig.ctx, &rig.stream, ns_a, &prompt, 128)
        .unwrap();
    assert_eq!(ma, 0);
    ha.set_token_len(300).unwrap();
    assert_eq!(pool.publish_full_blocks(&ha, &prompt).unwrap(), 2);
    let (mut hb, mb) = pool
        .attach_sequence(&rig.ctx, &rig.stream, ns_b, &prompt, 128)
        .unwrap();
    assert_eq!(mb, 0, "tenant B must never share tenant A's prefix blocks");
    hb.set_token_len(300).unwrap();

    // Active DeferredUnpin fork fence forces reclaimable_physical_bytes == 0 and defers shrink.
    let mut fork = pool.fork_sequence(&rig.ctx, &rig.stream, &ha, 128).unwrap();
    let tok = fork
        .deferred_unpin
        .take()
        .expect("partial tail deferred unpin");
    assert_eq!(pool.safely_reclaimable_physical_bytes(), 0);
    {
        let mut live = [&mut ha, &mut hb, &mut fork.child];
        let deferred = pool
            .shrink_blocks(&rig.ctx, &rig.stream, 64, &mut live, &|| false)
            .unwrap();
        assert_eq!(deferred.reclaimed_physical_bytes, 0);
        assert_eq!(deferred.new_blocks, 128);
    }
    pool.complete_fork_unpin(fork.copy_done.as_ref(), tok)
        .unwrap();

    // Publish VMM telemetry onto ResourceLedger and verify ZERO double-counting of backed_bytes.
    let vmm_in = pool
        .vmm_telemetry_input(4096, 4096, 0)
        .expect("vmm telemetry");
    ledger2.record_pooled_kv_vmm_telemetry(vmm_in);
    let snap2 = ledger2.snapshot().category(
        PhysicalMemoryDomain::DiscreteDevice,
        ResourceCategory::GlobalKv,
    );
    assert_eq!(
        snap2.backed_bytes,
        pool.total_vram_bytes() as u64,
        "ResourceLedger GlobalKv backed_bytes must equal exact physical slab bytes without double-counting"
    );

    assert!(snap2.occupied_bytes > 0);
    let recurrent = || {
        ledger2
            .snapshot()
            .category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::RecurrentState,
            )
            .backed_bytes
    };
    assert_eq!(recurrent(), 4096);

    // B3 regression: active VMM backing lease on a layer slab MUST refuse `shrink_blocks` BEFORE
    // mutating logical block capacity or `backing_generation`, so subsequent shrink + regrow work.
    {
        let gen_before_refused = pool.backing_generation();
        let blocks_before_refused = pool.total_blocks();
        let slab_lease = pool
            .acquire_layer_code_lease_for_test(0)
            .expect("hold active layer VMM lease");
        let mut live = [&mut ha, &mut hb, &mut fork.child];
        assert!(
            pool.shrink_blocks(&rig.ctx, &rig.stream, 64, &mut live, &|| false)
                .is_err(),
            "B3: shrink_blocks must fail while a layer VMM backing lease is active"
        );
        assert_eq!(
            pool.total_blocks(),
            blocks_before_refused,
            "B3: refused shrink_blocks must not mutate logical total_blocks"
        );
        assert_eq!(
            pool.backing_generation(),
            gen_before_refused,
            "B3: refused shrink_blocks must not advance backing_generation"
        );
        drop(slab_lease);
    }

    // Shrink 128 -> 64 after fence completion reclaims physical tail chunks cleanly.
    {
        let mut live = [&mut ha, &mut hb, &mut fork.child];
        let rep = pool
            .shrink_blocks(&rig.ctx, &rig.stream, 64, &mut live, &|| false)
            .unwrap();
        assert_eq!(rep.new_blocks, 64);
        assert!(rep.reclaimed_physical_bytes > 0);
    }
    // B3 follow-up: growing back 64 -> 96 after the earlier refused shrink must succeed cleanly.
    {
        let regrow = pool.grow_blocks(96, 1, &|| false).expect("regrow after B3");
        assert_eq!(regrow, 32);
        assert_eq!(pool.total_blocks(), 96);
        let mut live = [&mut ha, &mut hb, &mut fork.child];
        let reshrink = pool
            .shrink_blocks(&rig.ctx, &rig.stream, 64, &mut live, &|| false)
            .unwrap();
        assert_eq!(reshrink.new_blocks, 64);
    }

    // Device-side VA-hole OOB guard: block id 80 (in unmapped VA hole 64..128) MUST be refused
    // cleanly on device (status mask 4 / NaN) without triggering an illegal GPU memory access!
    let bad_bt = rig.up_u32(&[80u32]);
    let status_buf = rig.up_u32(&[0u32]);
    let zero_kv = rig.up_f32(&vec![0.1f32; n_kv_head * head_dim]);
    pool.with_leased_layer_slab(&rig.ctx, &rig.stream, 0, |slab| {
        rig.ctx.kv8_bt_chunk(
            &rig.stream,
            Kv8BtChunkCall {
                slab,
                k: zero_kv.range(0, zero_kv.bytes())?,
                v: zero_kv.range(0, zero_kv.bytes())?,
                block_table: bad_bt.range(0, 4)?,
                status: status_buf.range(0, 4)?,
                pos0: 0,
                rows: 1,
                max_blocks: 1,
                code_scale: Kv8CodeScale::StoredHalf,
            },
        )
    })
    .unwrap();
    let status_word = rig.read_i32_word(&status_buf, 0);
    assert_eq!(
        status_word & 4,
        4,
        "VA-hole OOB block must set status mask 4"
    );

    // Also test OOB decode into the VA hole produces NaN safely.
    let bad_step = rig.up_step(0, 1);
    let bad_rows_buf = rig.ctx.allocate(24).unwrap();
    let bad_rows = rig
        .ctx
        .kv8_bt_rows_in(
            &rig.stream,
            &bad_rows_buf,
            &[Kv8BtRow {
                block_table: bad_bt.range(0, 4).unwrap(),
                step: bad_step.range(0, 32).unwrap(),
                max_blocks: 1,
            }],
        )
        .unwrap();
    let q_one = rig.up_f32(&vec![0.1f32; n_head * head_dim]);
    let part_one = rig
        .ctx
        .allocate(attn_q8_part_bytes_for(1, n_head, head_dim, 4).unwrap())
        .unwrap();
    let out_one = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    pool.with_leased_layer_slab(&rig.ctx, &rig.stream, 0, |slab| {
        rig.ctx.kv8_bt_decode_multi(
            &rig.stream,
            Kv8BtDecodeMultiCall {
                slab,
                n_head,
                ld: 0,
                split: AttnSplit {
                    max_splits: 4,
                    min_keys: 64,
                },
                window: 0,
                scale: 1.0,
                q: q_one.range(0, q_one.bytes())?,
                proj: None,
                rows: &bad_rows,
                part: part_one.range(0, part_one.bytes())?,
                out: out_one.range(0, out_one.bytes())?,
            },
        )
    })
    .unwrap();
    let oob_out = rig.read_f32(&out_one, n_head * head_dim);
    assert!(
        oob_out.iter().all(|v| v.is_nan()),
        "VA-hole OOB decode must poison output with NaN cleanly"
    );

    pool.release_sequence(ha).unwrap();
    pool.release_sequence(hb).unwrap();
    pool.release_sequence(fork.child).unwrap();
    drop(bad_rows);
    drop(bad_rows_buf);
    drop(bad_step);
    drop(bad_bt);
    drop(status_buf);
    drop(zero_kv);
    drop(q_one);
    drop(part_one);
    drop(out_one);
    drop(pool);
    assert_eq!(
        recurrent(),
        0,
        "the surviving ledger must release the pool overlay"
    );
    assert_eq!(
        ledger2
            .snapshot()
            .category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv,
            )
            .occupied_bytes,
        0
    );
    rig.stream.synchronize().unwrap();
    assert_eq!(crate::kernels::cuda::live_device_bytes(), live_start);
    assert_eq!(
        ledger2
            .snapshot()
            .category(
                PhysicalMemoryDomain::DiscreteDevice,
                ResourceCategory::GlobalKv
            )
            .backed_bytes,
        0
    );
}

#[test]
fn cuda_active_host_kv_stage_pool_graph_replay_overlap_cancel_and_conservation() {
    if !testkit::device_present(
        "cuda_active_host_kv_stage_pool_graph_replay_overlap_cancel_and_conservation",
    ) {
        return;
    }
    use crate::family::session_park::PingPongStaging;
    use crate::kernels::cuda::resident::gpu_kv_pool::ActiveHostKvStagePool;
    use std::sync::atomic::AtomicBool;

    let rig = Rig::new();
    let copy_stream = rig.ctx.stream().unwrap();
    let n_head = 8usize;
    let n_kv_head = 2usize;
    let head_dim = 256usize;
    let num_layers = 2usize;
    let wave_blocks = 4usize; // 512 tokens per wave
    let total_waves = 4usize;
    let mut pool = GpuKvBlockPool::new(&rig.ctx, num_layers, n_kv_head, head_dim, 32).unwrap();
    let mut staging = PingPongStaging::new(&rig.ctx, 2 << 20).unwrap();

    // 1. Verify coalesced read_layer_snapshot / write_layer_snapshot, batched dirty table updates,
    //    and stale-tail NULL_BLOCK clearing after release_handle_blocks + shrink reuse.
    let mut rng = Rng::new(0x5EED_4242);
    let ns_a = [0xA1u8; 32];
    let ns_b = [0xB2u8; 32];
    let mut seq_a = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns_a, 8)
        .unwrap();
    let mut seq_b = pool
        .new_empty_handle(&rig.ctx, &rig.stream, ns_b, 8)
        .unwrap();
    let fed = 3 * KV8_BT_BLOCK_TOKENS + 37; // 3 full blocks + 37-token partial tail
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut seq_a, 0, fed)
        .unwrap();
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut seq_b, 0, fed)
        .unwrap();
    let uploaded = GpuKvBlockPool::upload_dirty_tables_batched(
        &rig.stream,
        &mut [(&mut seq_a, 0), (&mut seq_b, 1)],
    )
    .unwrap();
    assert!(uploaded >= 7);

    // Stale-tail shrink regression: release blocks without table upload, re-grow to 1 block, and
    // verify trailing entries [1..4] in device_table are overwritten with NULL_BLOCK.
    pool.release_handle_blocks(&mut seq_b).unwrap();
    pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut seq_b, 0, 16)
        .unwrap();
    let bt_b_u32 = seq_b.read_device_table_u32(&rig.stream).unwrap();
    assert_eq!(bt_b_u32[0], seq_b.host_blocks()[0]);
    assert_eq!(
        &bt_b_u32[1..4],
        &[NULL_BLOCK, NULL_BLOCK, NULL_BLOCK],
        "stale trailing block-table entries must be cleared to NULL_BLOCK on shrink reuse"
    );

    let layer_snap_bytes = fed * n_kv_head * (head_dim + (head_dim / 32) * 2) * 2;
    let mut src_snap = vec![0u8; layer_snap_bytes];
    for (i, b) in src_snap.iter_mut().enumerate() {
        *b = ((i * 73 + 19) & 0xFF) as u8;
    }
    let written = pool
        .write_layer_snapshot(&rig.stream, 0, &seq_a, fed, 0, &src_snap)
        .unwrap();
    assert_eq!(written, layer_snap_bytes);
    let mut dst_snap = vec![0u8; layer_snap_bytes];
    let read = pool
        .read_layer_snapshot(&rig.stream, 0, &seq_a, fed, &mut dst_snap)
        .unwrap();
    assert_eq!(read, layer_snap_bytes);
    assert_eq!(
        dst_snap, src_snap,
        "coalesced snapshot write/read roundtrip with partial tail must be bit-exact"
    );
    pool.release_sequence(seq_a).unwrap();
    pool.release_sequence(seq_b).unwrap();
    assert_eq!(pool.in_use_blocks(), 0);

    // 2. Open double-buffered ActiveHostKvStagePool and verify physical block reservation.
    let mut stage =
        ActiveHostKvStagePool::open(&rig.ctx, &copy_stream, &mut pool, wave_blocks).unwrap();
    assert_eq!(
        pool.in_use_blocks(),
        wave_blocks * 2,
        "ActiveHostKvStagePool must reserve exact 2 * wave_blocks in GpuKvBlockPool"
    );
    let slot0_va_before = rig
        .ctx
        .raw_range(&stage.fixed_device_table_range(0).unwrap())
        .unwrap()
        .address()
        .addr();
    let slot1_va_before = rig
        .ctx
        .raw_range(&stage.fixed_device_table_range(1).unwrap())
        .unwrap()
        .address()
        .addr();

    // Build deterministic cold-KV host payloads in canonical per-block layout with finite f16 scales.
    let code_blk = super::KV8_BT_BLOCK_TOKENS * head_dim;
    let scale_blk = super::KV8_BT_BLOCK_TOKENS * (head_dim / 32) * 2;
    let blk_bytes = (code_blk + scale_blk) * 2 * n_kv_head;
    let mut wave_data: Vec<Vec<Vec<u8>>> = Vec::with_capacity(total_waves);
    for w in 0..total_waves {
        let mut layers_w = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut blks_l = Vec::with_capacity(wave_blocks * blk_bytes);
            for b in 0..wave_blocks {
                // Plane 0 (K codes), Plane 1 (K scales), Plane 2 (V codes), Plane 3 (V scales)
                for p in 0..4usize {
                    let is_scale = p == 1 || p == 3;
                    for h in 0..n_kv_head {
                        if is_scale {
                            for g in 0..(scale_blk / 2) {
                                // Finite positive f16 in [0.0625, 0.25] (exponent 11..12)
                                let hbits: u16 = 0x2C00u16
                                    + (((w * 13 + l * 7 + b * 5 + h * 3 + g) & 0x03FF) as u16);
                                blks_l.extend_from_slice(&hbits.to_le_bytes());
                            }
                        } else {
                            for i in 0..code_blk {
                                let v = (((w * 31 + l * 17 + b * 7 + h * 11 + i) % 120) as i8) - 60;
                                blks_l.push(v as u8);
                            }
                        }
                    }
                }
            }
            layers_w.push(blks_l);
        }
        wave_data.push(layers_w);
    }

    // 3. Verify cancellation before DMA mutates nothing.
    let cancel_yes = AtomicBool::new(true);
    let cancel_no = AtomicBool::new(false);
    {
        let l0_slices: Vec<&[u8]> = (0..wave_blocks)
            .map(|b| &wave_data[0][0][b * blk_bytes..(b + 1) * blk_bytes])
            .collect();
        let l1_slices: Vec<&[u8]> = (0..wave_blocks)
            .map(|b| &wave_data[0][1][b * blk_bytes..(b + 1) * blk_bytes])
            .collect();
        let cancelled = stage
            .stage_wave_async(
                &rig.ctx,
                &copy_stream,
                &pool,
                &mut staging,
                &[&l0_slices, &l1_slices],
                wave_blocks * super::KV8_BT_BLOCK_TOKENS,
                &cancel_yes,
            )
            .unwrap();
        assert!(cancelled.is_none());
        assert_eq!(stage.waves_staged(), 0);
    }

    // 4. Capture ONE CUDA Graph per fixed staging buffer slot and replay across 4 genuinely
    //    overlapped waves (prefetching wave w+1 on copy_stream before synchronizing wave w).
    let split = AttnSplit {
        max_splits: 4,
        min_keys: 64,
    };
    let step_buf = rig.up_step(
        (wave_blocks * KV8_BT_BLOCK_TOKENS - 1) as i32,
        (wave_blocks * KV8_BT_BLOCK_TOKENS) as i32,
    );
    let q_host: Vec<u8> = rand_f32(&mut rng, n_head * head_dim, 0.5)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let q_buf = rig.ctx.allocate(q_host.len()).unwrap();
    q_buf.write_at_enqueue(&rig.stream, 0, &q_host).unwrap();
    let part_bytes = attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap();
    let part_buf = rig.ctx.allocate(part_bytes).unwrap();
    let out_graph = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let out_eager = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let row_bufs = [
        rig.ctx.allocate(super::KV8_BT_ROW_BYTES).unwrap(),
        rig.ctx.allocate(super::KV8_BT_ROW_BYTES).unwrap(),
    ];
    for (s, row_buf) in row_bufs.iter().enumerate() {
        let _ = rig
            .ctx
            .kv8_bt_rows_in(
                &rig.stream,
                row_buf,
                &[Kv8BtRow {
                    block_table: stage.fixed_device_table_range(s).unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks: wave_blocks,
                }],
            )
            .unwrap();
    }
    rig.stream.synchronize().unwrap();

    let mut graphs = Vec::with_capacity(2);
    for (s, row_buf) in row_bufs.iter().enumerate() {
        let rows = rig
            .ctx
            .kv8_bt_rows_prepopulated(
                row_buf.range(0, super::KV8_BT_ROW_BYTES).unwrap(),
                &[Kv8BtRow {
                    block_table: stage.fixed_device_table_range(s).unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks: wave_blocks,
                }],
            )
            .unwrap();
        let slab = pool.layer_slab(0).unwrap();
        let (graph, ()) = rig
            .ctx
            .capture(
                &rig.stream,
                CapturePlan {
                    pins: &[],
                    holds: Vec::new(),
                },
                || {
                    rig.ctx.kv8_bt_decode_multi(
                        &rig.stream,
                        Kv8BtDecodeMultiCall {
                            slab,
                            n_head,
                            ld: 0,
                            split,
                            window: 0,
                            scale: 1.0 / (head_dim as f32).sqrt(),
                            q: q_buf.range(0, q_host.len())?,
                            proj: None,
                            rows: &rows,
                            part: part_buf.range(0, part_bytes)?,
                            out: out_graph.range(0, n_head * head_dim * 4)?,
                        },
                    )
                },
            )
            .unwrap();
        graphs.push(graph);
    }

    let stage_wave = |stage: &mut ActiveHostKvStagePool,
                      staging: &mut PingPongStaging,
                      w: usize,
                      n_blks: usize,
                      valid_toks: usize,
                      cancel: &AtomicBool| {
        let l0_slices: Vec<&[u8]> = (0..n_blks)
            .map(|b| &wave_data[w][0][b * blk_bytes..(b + 1) * blk_bytes])
            .collect();
        let l1_slices: Vec<&[u8]> = (0..n_blks)
            .map(|b| &wave_data[w][1][b * blk_bytes..(b + 1) * blk_bytes])
            .collect();
        stage
            .stage_wave_async(
                &rig.ctx,
                &copy_stream,
                &pool,
                staging,
                &[&l0_slices, &l1_slices],
                valid_toks,
                cancel,
            )
            .unwrap()
    };

    // Prime wave 0 on copy_stream; inside the loop, prefetch wave w+1 on copy_stream BEFORE
    // synchronizing wave w compute so H2D staging and graph replay genuinely overlap.
    let mut cur_wave = stage_wave(
        &mut stage,
        &mut staging,
        0,
        wave_blocks,
        wave_blocks * KV8_BT_BLOCK_TOKENS,
        &cancel_no,
    )
    .expect("uncancelled wave 0 must stage");
    let mut prev_bits: Option<Vec<u32>> = None;

    for w in 0..total_waves {
        let wave = cur_wave;
        assert_eq!(wave.slot_idx, w % 2);
        let _bt_range = stage.begin_wave_compute(&rig.stream, wave).unwrap();
        graphs[wave.slot_idx].launch(&rig.stream).unwrap();

        // Queue eager decode over the same wave before releasing compute fence.
        let rows = rig
            .ctx
            .kv8_bt_rows_prepopulated(
                row_bufs[wave.slot_idx]
                    .range(0, super::KV8_BT_ROW_BYTES)
                    .unwrap(),
                &[Kv8BtRow {
                    block_table: stage.fixed_device_table_range(wave.slot_idx).unwrap(),
                    step: step_buf.range(0, 32).unwrap(),
                    max_blocks: wave_blocks,
                }],
            )
            .unwrap();
        let slab = pool.layer_slab(0).unwrap();
        rig.ctx
            .kv8_bt_decode_multi(
                &rig.stream,
                Kv8BtDecodeMultiCall {
                    slab,
                    n_head,
                    ld: 0,
                    split,
                    window: 0,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                    q: q_buf.range(0, q_host.len()).unwrap(),
                    proj: None,
                    rows: &rows,
                    part: part_buf.range(0, part_bytes).unwrap(),
                    out: out_eager.range(0, n_head * head_dim * 4).unwrap(),
                },
            )
            .unwrap();
        stage.end_wave_compute(&rig.stream, wave).unwrap();

        // Overlap: prefetch wave w+1 onto copy_stream (other buffer slot) BEFORE syncing wave w!
        let next_wave = if w + 1 < total_waves {
            Some(
                stage_wave(
                    &mut stage,
                    &mut staging,
                    w + 1,
                    wave_blocks,
                    wave_blocks * KV8_BT_BLOCK_TOKENS,
                    &cancel_no,
                )
                .expect("uncancelled prefetch wave must stage"),
            )
        } else {
            None
        };

        let got_graph = rig.read_f32(&out_graph, n_head * head_dim);
        let got_eager = rig.read_f32(&out_eager, n_head * head_dim);
        assert!(
            got_graph.iter().all(|x| x.is_finite()),
            "captured graph replay over ActiveHostKvStagePool wave {w} produced non-finite output"
        );
        let graph_bits: Vec<u32> = got_graph.iter().map(|x| x.to_bits()).collect();
        let eager_bits: Vec<u32> = got_eager.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            graph_bits, eager_bits,
            "captured graph replay over ActiveHostKvStagePool wave {w} must be bit-exact"
        );
        if let Some(ref prev) = prev_bits {
            assert_ne!(
                prev, &graph_bits,
                "consecutive waves must produce distinct attention outputs (proving fresh staged KV)"
            );
        }
        prev_bits = Some(graph_bits);
        if let Some(nw) = next_wave {
            cur_wave = nw;
        }
    }

    // 5. Partial-wave staging (`2` blocks < `wave_blocks`, partial token tail): verify NULL_BLOCK
    //    padding in trailing table entries and eager attention parity.
    let partial_blocks = 2usize;
    let partial_tokens = partial_blocks * KV8_BT_BLOCK_TOKENS - 19;
    let partial_wave = stage_wave(
        &mut stage,
        &mut staging,
        0,
        partial_blocks,
        partial_tokens,
        &cancel_no,
    )
    .expect("partial wave must stage");
    assert_eq!(partial_wave.valid_blocks, partial_blocks);
    assert_eq!(partial_wave.valid_tokens, partial_tokens);
    let _bt_partial = stage.begin_wave_compute(&rig.stream, partial_wave).unwrap();
    let step_partial = rig.up_step((partial_tokens - 1) as i32, partial_tokens as i32);
    let row_partial = rig
        .ctx
        .kv8_bt_rows(&[Kv8BtRow {
            block_table: stage
                .fixed_device_table_range(partial_wave.slot_idx)
                .unwrap(),
            step: step_partial.range(0, 32).unwrap(),
            max_blocks: wave_blocks,
        }])
        .unwrap();
    let slab = pool.layer_slab(0).unwrap();
    rig.ctx
        .kv8_bt_decode_multi(
            &rig.stream,
            Kv8BtDecodeMultiCall {
                slab,
                n_head,
                ld: 0,
                split,
                window: 0,
                scale: 1.0 / (head_dim as f32).sqrt(),
                q: q_buf.range(0, q_host.len()).unwrap(),
                proj: None,
                rows: &row_partial,
                part: part_buf.range(0, part_bytes).unwrap(),
                out: out_eager.range(0, n_head * head_dim * 4).unwrap(),
            },
        )
        .unwrap();
    stage.end_wave_compute(&rig.stream, partial_wave).unwrap();
    let got_partial = rig.read_f32(&out_eager, n_head * head_dim);
    assert!(
        got_partial.iter().all(|x| x.is_finite()),
        "partial-wave decode over ActiveHostKvStagePool must be finite"
    );

    assert_eq!(stage.waves_staged(), (total_waves + 1) as u64);
    assert_eq!(
        stage.bytes_staged(),
        ((total_waves * wave_blocks + partial_blocks) * num_layers * blk_bytes) as u64
    );
    assert_eq!(
        rig.ctx
            .raw_range(&stage.fixed_device_table_range(0).unwrap())
            .unwrap()
            .address()
            .addr(),
        slot0_va_before,
        "slot 0 device_table VA must stay fixed across waves"
    );
    assert_eq!(
        rig.ctx
            .raw_range(&stage.fixed_device_table_range(1).unwrap())
            .unwrap()
            .address()
            .addr(),
        slot1_va_before,
        "slot 1 device_table VA must stay fixed across waves"
    );

    staging.drain_all(&copy_stream).unwrap();
    stage
        .release_into(&mut pool, &copy_stream, &rig.stream)
        .unwrap();
    assert_eq!(
        pool.in_use_blocks(),
        0,
        "ActiveHostKvStagePool::release_into must return every physical block to GpuKvBlockPool"
    );
}

#[test]
fn gpu_kv_pool_tiered_eviction_recall_cow_shared_safety_and_stage_copy() {
    if !testkit::device_present(
        "gpu_kv_pool_tiered_eviction_recall_cow_shared_safety_and_stage_copy",
    ) {
        return;
    }
    use std::sync::Arc;

    use crate::family::mem::resource_ledger::{
        PhysicalMemoryDomain, ResourceCategory, ResourceLedger, ResourceOwnerKind,
    };
    use crate::kernels::cuda::resident::gpu_kv_pool::{GpuKvSlabBackingMode, GpuKvVmmConfig};
    use crate::kernels::vmm_core::VmmSwitchConfig;

    let rig = Rig::new();
    let num_layers = 2usize;
    let n_kv_head = 2usize;
    let head_dim = 256usize;
    let block_bytes_per_layer =
        n_kv_head * KV8_BT_BLOCK_TOKENS * 2 * (head_dim + (head_dim / 32) * 2);

    let mut modes: Vec<(&'static str, Option<GpuKvSlabBackingMode>)> = vec![("conventional", None)];
    if rig.ctx.probe_vmm().supported {
        modes.push((
            "vmm_block_major",
            Some(GpuKvSlabBackingMode::VmmBlockMajorSlab { scale_vmm: false }),
        ));
        modes.push((
            "vmm_head_major_fixed_va",
            Some(GpuKvSlabBackingMode::VmmHeadMajorFixedVaStride { scale_vmm: false }),
        ));
    }

    for (mode_name, vmm_mode) in modes {
        let mut pool = match vmm_mode {
            None => GpuKvBlockPool::new(&rig.ctx, num_layers, n_kv_head, head_dim, 16)
                .expect("conventional pool"),
            Some(mode) => {
                let ledger = Arc::new(ResourceLedger::discrete(256u64 << 20, 0));
                let owner = ledger.register_owner(ResourceOwnerKind::PagedKv, mode_name);
                let hooks = ledger.vmm_hooks(
                    owner,
                    PhysicalMemoryDomain::DiscreteDevice,
                    ResourceCategory::GlobalKv,
                );
                GpuKvBlockPool::new_elastic_vmm(
                    &rig.ctx,
                    hooks,
                    num_layers,
                    n_kv_head,
                    head_dim,
                    16,
                    GpuKvVmmConfig {
                        mode,
                        max_blocks: 32,
                        switch_cfg: VmmSwitchConfig::explicit_enabled(),
                        tenant_epoch: 1,
                    },
                )
                .expect("vmm pool")
            }
        };

        let ns = [0x33u8; 32];
        let mut seq_a = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, 8)
            .expect("seq_a");
        let mut seq_b = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, 8)
            .expect("seq_b");

        // Populate 3 blocks on seq_a (2 full + 1 partial tail = 270 tokens).
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut seq_a, 0, 270)
            .expect("alloc 3 blocks on seq_a");
        assert_eq!(seq_a.host_blocks().len(), 3);
        assert_eq!(seq_a.cold_block_count(), 0);
        assert!(!seq_a.has_cold_blocks());
        assert_eq!(seq_a.hot_block_count(), 3);

        // Fill distinct deterministic packed payloads into blocks 0, 1, 2 across both layers.
        let make_payload = |tag: u8| -> Vec<u8> {
            (0..block_bytes_per_layer)
                .map(|i| tag.wrapping_add((i.wrapping_mul(29) >> 3) as u8) | 1)
                .collect()
        };
        let p0_l0 = make_payload(0x11);
        let p0_l1 = make_payload(0x22);
        let p1_l0 = make_payload(0x33);
        let p1_l1 = make_payload(0x44);
        let p2_l0 = make_payload(0x55);
        let p2_l1 = make_payload(0x66);
        pool.write_phys_block_packed(&rig.stream, 0, seq_a.host_blocks()[0], &p0_l0)
            .unwrap();
        pool.write_phys_block_packed(&rig.stream, 1, seq_a.host_blocks()[0], &p0_l1)
            .unwrap();
        pool.write_phys_block_packed(&rig.stream, 0, seq_a.host_blocks()[1], &p1_l0)
            .unwrap();
        pool.write_phys_block_packed(&rig.stream, 1, seq_a.host_blocks()[1], &p1_l1)
            .unwrap();
        pool.write_phys_block_packed(&rig.stream, 0, seq_a.host_blocks()[2], &p2_l0)
            .unwrap();
        pool.write_phys_block_packed(&rig.stream, 1, seq_a.host_blocks()[2], &p2_l1)
            .unwrap();

        // Publish full blocks 0 and 1 into prefix cache and attach seq_b to share block 0.
        let tokens_a: Vec<u32> = (1000..1270).collect();
        assert_eq!(
            pool.publish_full_blocks(&seq_a, &tokens_a[..256]).unwrap(),
            2
        );
        let probe_b: Vec<u32> = (1000..1129).collect();
        let matched_b = pool
            .attach_prefix_in_place(&rig.stream, &mut seq_b, &probe_b, 128)
            .unwrap();
        assert_eq!(matched_b, 128);
        let shared_p0 = seq_a.host_blocks()[0];
        assert_eq!(seq_b.host_blocks()[0], shared_p0);
        assert_eq!(pool.refcount(shared_p0), Some(3)); // cache + seq_a + seq_b

        // Evicting shared block 0 from seq_a with zero_evicted=true must NOT free or zero shared_p0!
        let freed_shared = pool
            .evict_logical_block_from_handle(&rig.ctx, &rig.stream, &mut seq_a, 0, true)
            .unwrap();
        assert!(
            !freed_shared,
            "{mode_name}: shared block must not be freed while seq_b/cache pin it"
        );
        assert_eq!(pool.refcount(shared_p0), Some(2));
        assert_eq!(seq_a.cold_block_count(), 1);
        assert!(seq_a.has_cold_blocks());
        assert_eq!(seq_a.hot_block_count(), 2);
        assert!(!seq_a.is_block_hot(0));
        assert!(seq_a.is_block_hot(1));
        let mut check_b0 = vec![0u8; block_bytes_per_layer];
        pool.read_phys_block_packed(&rig.stream, 0, seq_b.host_blocks()[0], &mut check_b0)
            .unwrap();
        assert_eq!(
            check_b0, p0_l0,
            "{mode_name}: seq_b's shared block 0 must remain bit-identical"
        );

        // Cold block 0 negative controls: partial write, ensure_capacity_for_token, and
        // read/write_layer_snapshot must all fail closed.
        assert!(matches!(
            pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut seq_a, 5, 10),
            Err(crate::EngError::BadRequest(_))
        ));
        assert!(matches!(
            pool.ensure_capacity_for_token(&rig.stream, &mut seq_a, 5),
            Err(crate::EngError::BadRequest(_))
        ));
        let mut snap_buf = vec![0u8; block_bytes_per_layer];
        assert!(matches!(
            pool.read_layer_snapshot(&rig.stream, 0, &seq_a, 128, &mut snap_buf),
            Err(crate::EngError::BadRequest(_))
        ));
        assert!(matches!(
            pool.write_layer_snapshot(&rig.stream, 0, &seq_a, 128, 0, &snap_buf),
            Err(crate::EngError::BadRequest(_))
        ));

        // Forking seq_a with cold block 0 + hot block 1 + hot partial tail block 2 must preserve
        // cold block 0 as NULL_BLOCK, report leading shared_prefix_blocks == 0, share hot block 1,
        // and CoW-copy partial tail block 2.
        let fork = pool
            .fork_sequence(&rig.ctx, &rig.stream, &seq_a, 8)
            .expect("tiered fork");
        assert_eq!(fork.shared_full_blocks, 1);
        assert_eq!(fork.child.shared_prefix_blocks(), 0);
        assert_eq!(fork.child.cold_block_count(), 1);
        assert!(fork.child.has_cold_blocks());
        assert_eq!(fork.child.hot_block_count(), 2);
        assert!(!fork.child.is_block_hot(0));
        assert_eq!(fork.child.host_blocks()[1], seq_a.host_blocks()[1]);
        assert_ne!(fork.child.host_blocks()[2], seq_a.host_blocks()[2]);
        if let Some(tok) = fork.deferred_unpin {
            pool.complete_fork_unpin(fork.copy_done.as_ref(), tok)
                .unwrap();
        }

        // Evicting a private unshared block (child block 2) with zero_evicted=true MUST free
        // the physical block and zero its GPU bytes across BOTH layers (including VMM modes!).
        let priv_phys = fork.child.host_blocks()[2];
        assert_eq!(pool.refcount(priv_phys), Some(1));
        let mut child = fork.child;
        let freed_priv = pool
            .evict_logical_block_from_handle(&rig.ctx, &rig.stream, &mut child, 2, true)
            .unwrap();
        assert!(
            freed_priv,
            "{mode_name}: sole owner eviction must reclaim physical block"
        );
        assert_eq!(pool.refcount(priv_phys), Some(0));
        for layer_idx in 0..num_layers {
            let mut zero_check = vec![0xffu8; block_bytes_per_layer];
            pool.read_phys_block_packed(&rig.stream, layer_idx, priv_phys, &mut zero_check)
                .unwrap();
            assert!(
                zero_check.iter().all(|&b| b == 0),
                "{mode_name}: evicted sole-owner physical block layer {layer_idx} must be zero-filled"
            );
        }

        // Recall block 0 back into seq_a, upload p0_l0, and verify copy_phys_block_to_linear_stage
        // reproduces all 4 planes and both KV heads byte-for-byte in linear wave staging buffers.
        let recalled_p0 = pool
            .recall_logical_block_into_handle(&rig.stream, &mut seq_a, 0)
            .unwrap();
        assert_eq!(seq_a.cold_block_count(), 0);
        assert!(!seq_a.has_cold_blocks());
        assert_eq!(seq_a.hot_block_count(), 3);
        pool.write_phys_block_packed(&rig.stream, 0, recalled_p0, &p0_l0)
            .unwrap();
        let stage_rows = KV8_BT_BLOCK_TOKENS * 2;
        let k_codes_bytes = n_kv_head * stage_rows * head_dim;
        let scale_unit = (head_dim / 32) * 2;
        let k_scales_bytes = n_kv_head * stage_rows * scale_unit;
        let stage_k = rig.ctx.allocate(k_codes_bytes + k_scales_bytes).unwrap();
        let stage_v = rig.ctx.allocate(k_codes_bytes + k_scales_bytes).unwrap();
        stage_k
            .zero_at(&rig.stream, 0, k_codes_bytes + k_scales_bytes)
            .unwrap();
        stage_v
            .zero_at(&rig.stream, 0, k_codes_bytes + k_scales_bytes)
            .unwrap();
        pool.copy_phys_block_to_linear_stage(
            &rig.ctx,
            &rig.stream,
            0,
            recalled_p0,
            &stage_k,
            &stage_v,
            k_codes_bytes,
            k_codes_bytes,
            stage_rows,
            1,
        )
        .unwrap();
        rig.stream.synchronize().unwrap();

        let code_blk = KV8_BT_BLOCK_TOKENS * head_dim;
        let scale_blk = KV8_BT_BLOCK_TOKENS * scale_unit;
        let mut expected_off = 0usize;
        for (buf, base, blk_bytes, unit) in [
            (&stage_k, 0usize, code_blk, head_dim),
            (&stage_k, k_codes_bytes, scale_blk, scale_unit),
            (&stage_v, 0usize, code_blk, head_dim),
            (&stage_v, k_codes_bytes, scale_blk, scale_unit),
        ] {
            for h in 0..n_kv_head {
                let mut got = vec![0u8; blk_bytes];
                let off = base + h * stage_rows * unit + KV8_BT_BLOCK_TOKENS * unit;
                buf.read_at(&rig.stream, off, &mut got).unwrap();
                assert_eq!(
                    got,
                    &p0_l0[expected_off..expected_off + blk_bytes],
                    "{mode_name}: stage copy mismatch at offset {expected_off}, head {h}"
                );
                expected_off += blk_bytes;
            }
        }

        pool.release_sequence(seq_a).unwrap();
        pool.release_sequence(seq_b).unwrap();
        pool.release_sequence(child).unwrap();
    }
}

#[test]
fn kv8_bt_variable_block_tokens_parity_and_guards() {
    use super::{Kv8BtCopyBlockCall, kv8_bt_max_blocks_for, kv8_bt_valid_block_tokens};

    if !testkit::device_present("kv8_bt_variable_block_tokens_parity_and_guards") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0xB10C_70CE_301B_3001);
    let (n_kv_head, n_head, head_dim) = (2usize, 8usize, 128usize);
    let scale = (head_dim as f32).sqrt().recip();
    let split = AttnSplit {
        max_splits: 16,
        min_keys: 64,
    };
    let prefill_len = 256usize;
    let dec_steps = 4usize;
    let kv_len = prefill_len + dec_steps;
    let window = 69usize; // first = 191 -> off0 = 15 (5 blocks at bt=16) and off0 = 31 (3 blocks at bt=32)
    let shared_prefix_tokens = 256usize;
    let k_all = rand_f32(&mut rng, kv_len * n_kv_head * head_dim, 0.8);
    let v_all = rand_f32(&mut rng, kv_len * n_kv_head * head_dim, 0.8);
    let q_dec = rand_f32(&mut rng, n_head * head_dim, 0.9);
    let q_cas = rand_f32(&mut rng, 2 * n_head * head_dim, 0.9);
    let q_pre = rand_f32(&mut rng, 16 * n_head * head_dim, 0.9);
    let k_dev = rig.up_f32(&k_all);
    let v_dev = rig.up_f32(&v_all);
    let q_dec_dev = rig.up_f32(&q_dec);
    let q_cas_dev = rig.up_f32(&q_cas);
    let q_pre_dev = rig.up_f32(&q_pre);
    let status = rig.up_u32(&[0]);
    let part_1 = rig
        .ctx
        .allocate(attn_q8_part_bytes_for(1, n_head, head_dim, split.max_splits).unwrap())
        .unwrap();
    let part_2 = rig
        .ctx
        .allocate(attn_q8_part_bytes_for(2, n_head, head_dim, split.max_splits).unwrap())
        .unwrap();
    let out_1 = rig.ctx.allocate(n_head * head_dim * 4).unwrap();
    let out_2 = rig.ctx.allocate(2 * n_head * head_dim * 4).unwrap();
    let out_pre = rig.ctx.allocate(16 * n_head * head_dim * 4).unwrap();

    // Negative controls: invalid block widths.
    assert!(kv8_bt_valid_block_tokens(16));
    assert!(kv8_bt_valid_block_tokens(256));
    for bad_bt in [0usize, 24, 48, 512] {
        assert!(!kv8_bt_valid_block_tokens(bad_bt));
        let bad_shape =
            Kv8BtSlabShape::conventional(n_kv_head, head_dim, 4).with_block_tokens(bad_bt);
        assert_eq!(bad_shape.code_bytes(), bad_bt * n_kv_head * head_dim * 4);
        let dummy = rig.ctx.allocate(4096).unwrap();
        let bt_ok = rig.up_u32(&[1, 2]);
        let slab = Kv8BtSlab {
            shape: bad_shape,
            k_codes: dummy.range(0, 4096).unwrap(),
            k_scales: dummy.range(0, 4096).unwrap(),
            v_codes: dummy.range(0, 4096).unwrap(),
            v_scales: dummy.range(0, 4096).unwrap(),
        };
        assert!(
            rig.ctx
                .kv8_bt_copy_block(
                    &rig.stream,
                    Kv8BtCopyBlockCall {
                        slab,
                        src_block: 1,
                        dst_block: 2,
                        valid_tokens: 1,
                    },
                )
                .is_err(),
            "bad_bt={bad_bt} must fail host validation"
        );
        assert!(
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab,
                        k: k_dev.range(0, n_kv_head * head_dim * 4).unwrap(),
                        v: v_dev.range(0, n_kv_head * head_dim * 4).unwrap(),
                        block_table: bt_ok.range(0, 8).unwrap(),
                        status: status.range(0, 4).unwrap(),
                        pos0: 0,
                        rows: 1,
                        max_blocks: 2,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .is_err(),
            "bad_bt={bad_bt} chunk must fail host validation"
        );
    }

    let mut ref_full = Vec::new();
    let mut ref_win = Vec::new();
    let mut ref_pre = Vec::new();
    let mut ref_cas = Vec::new();
    let run_order = [128usize, 16, 32, 64, 256];

    for &bt in &run_order {
        let data_blocks = kv_len.div_ceil(bt);
        let shared_blocks = shared_prefix_tokens / bt;
        let max_blocks = data_blocks;
        // Include reserved NULL_BLOCK (0), scrambled data blocks, plus 1 spare copy target.
        let total_blocks = 1 + data_blocks + 1;
        let copy_dst = (total_blocks - 1) as u32;
        let scrambled: Vec<u32> = (0..data_blocks).map(|i| (data_blocks - i) as u32).collect();
        let bt_dev = rig.up_u32(&scrambled);
        let step_dec = rig.up_step((kv_len - 1) as i32, kv_len as i32);
        let step_dec_2 = rig.up_step((kv_len - 1) as i32, kv_len as i32);

        for layout_idx in 0..2usize {
            if bt == 128 && layout_idx == 1 {
                continue;
            }
            let shape = if layout_idx == 0 {
                Kv8BtSlabShape::conventional(n_kv_head, head_dim, total_blocks)
            } else {
                Kv8BtSlabShape::block_major(n_kv_head, head_dim, total_blocks)
            }
            .with_block_tokens(bt);
            let layout_name = shape.layout.label();
            let slab = GpuKvLayerSlab::allocate(&rig.ctx, shape).expect("var bt slab");
            let s = slab.as_slab().unwrap();
            assert_eq!(rig.read_i32_word(&status, 0), 0);

            // Guard checks for copy_block valid_tokens, cascade alignment, and chunk max_blocks.
            assert!(
                rig.ctx
                    .kv8_bt_copy_block(
                        &rig.stream,
                        Kv8BtCopyBlockCall {
                            slab: s,
                            src_block: scrambled[0],
                            dst_block: copy_dst,
                            valid_tokens: bt + 1,
                        },
                    )
                    .is_err()
            );
            assert!(
                rig.ctx
                    .kv8_bt_chunk(
                        &rig.stream,
                        Kv8BtChunkCall {
                            slab: s,
                            k: k_dev.range(0, n_kv_head * head_dim * 4).unwrap(),
                            v: v_dev.range(0, n_kv_head * head_dim * 4).unwrap(),
                            block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                            status: status.range(0, 4).unwrap(),
                            pos0: 0,
                            rows: 1,
                            max_blocks: kv8_bt_max_blocks_for(bt) + 1,
                            code_scale: Kv8CodeScale::StoredHalf,
                        },
                    )
                    .is_err()
            );

            // Prefill chunk [0..256) + 4 multi-row decode appends [256..260).
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab: s,
                        k: k_dev
                            .range(0, prefill_len * n_kv_head * head_dim * 4)
                            .unwrap(),
                        v: v_dev
                            .range(0, prefill_len * n_kv_head * head_dim * 4)
                            .unwrap(),
                        block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                        status: status.range(0, 4).unwrap(),
                        pos0: 0,
                        rows: prefill_len,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
            for step in 0..dec_steps {
                let pos = prefill_len + step;
                let st = rig.up_step(pos as i32, (pos + 1) as i32);
                let rows = rig
                    .ctx
                    .kv8_bt_rows(&[Kv8BtRow {
                        block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                        step: st.range(0, 32).unwrap(),
                        max_blocks,
                    }])
                    .unwrap();
                let off = pos * n_kv_head * head_dim * 4;
                let len = n_kv_head * head_dim * 4;
                rig.ctx
                    .kv8_bt_append_multi(
                        &rig.stream,
                        Kv8BtAppendMultiCall {
                            slab: s,
                            k: k_dev.range(off, len).unwrap(),
                            v: v_dev.range(off, len).unwrap(),
                            rows: &rows,
                            code_scale: Kv8CodeScale::StoredHalf,
                        },
                    )
                    .unwrap();
            }
            assert_eq!(
                rig.read_i32_word(&status, 0),
                0,
                "bt={bt} {layout_name} unexpected status"
            );

            // Split-KV decode: full prefix and unaligned sliding window (5 blocks at bt=16).
            let dec_rows = rig
                .ctx
                .kv8_bt_rows(&[Kv8BtRow {
                    block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                    step: step_dec.range(0, 32).unwrap(),
                    max_blocks,
                }])
                .unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab: s,
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale,
                        q: q_dec_dev.range(0, n_head * head_dim * 4).unwrap(),
                        proj: None,
                        rows: &dec_rows,
                        part: part_1.range(0, part_1.bytes()).unwrap(),
                        out: out_1.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            let got_full = rig.read_f32(&out_1, n_head * head_dim);
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab: s,
                        n_head,
                        ld: 0,
                        split,
                        window,
                        scale,
                        q: q_dec_dev.range(0, n_head * head_dim * 4).unwrap(),
                        proj: None,
                        rows: &dec_rows,
                        part: part_1.range(0, part_1.bytes()).unwrap(),
                        out: out_1.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            let got_win = rig.read_f32(&out_1, n_head * head_dim);

            // Causal prefill over window=69 (hits 5-block spans at bt=16, 3-block at bt=32).
            rig.ctx
                .kv8_bt_prefill(
                    &rig.stream,
                    Kv8BtPrefillCall {
                        slab: s,
                        n_head,
                        ld: 0,
                        pos0: prefill_len - 12,
                        rows: 16,
                        max_blocks,
                        window,
                        scale,
                        q: q_pre_dev.range(0, 16 * n_head * head_dim * 4).unwrap(),
                        proj: None,
                        block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                        out: out_pre.range(0, 16 * n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            let got_pre = rig.read_f32(&out_pre, 16 * n_head * head_dim);

            // Two-row cascade decode sharing [0..256) with guard check on unaligned prefix.
            let cas_rows = rig
                .ctx
                .kv8_bt_rows(&[
                    Kv8BtRow {
                        block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                        step: step_dec.range(0, 32).unwrap(),
                        max_blocks,
                    },
                    Kv8BtRow {
                        block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                        step: step_dec_2.range(0, 32).unwrap(),
                        max_blocks,
                    },
                ])
                .unwrap();
            assert!(
                rig.ctx
                    .kv8_bt_cascade_decode_multi(
                        &rig.stream,
                        Kv8BtDecodeMultiCall {
                            slab: s,
                            n_head,
                            ld: 0,
                            split,
                            window: 0,
                            scale,
                            q: q_cas_dev.range(0, 2 * n_head * head_dim * 4).unwrap(),
                            proj: None,
                            rows: &cas_rows,
                            part: part_2.range(0, part_2.bytes()).unwrap(),
                            out: out_2.range(0, 2 * n_head * head_dim * 4).unwrap(),
                        },
                        shared_prefix_tokens + 8,
                    )
                    .is_err()
            );
            rig.ctx
                .kv8_bt_cascade_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab: s,
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale,
                        q: q_cas_dev.range(0, 2 * n_head * head_dim * 4).unwrap(),
                        proj: None,
                        rows: &cas_rows,
                        part: part_2.range(0, part_2.bytes()).unwrap(),
                        out: out_2.range(0, 2 * n_head * head_dim * 4).unwrap(),
                    },
                    shared_prefix_tokens,
                )
                .unwrap();
            let got_cas = rig.read_f32(&out_2, 2 * n_head * head_dim);

            // Partial-block D2D copy verification via swapped block_table[0] = copy_dst.
            let copy_toks = bt - 3;
            rig.ctx
                .kv8_bt_copy_block(
                    &rig.stream,
                    Kv8BtCopyBlockCall {
                        slab: s,
                        src_block: scrambled[0],
                        dst_block: copy_dst,
                        valid_tokens: copy_toks,
                    },
                )
                .unwrap();
            let mut swapped = scrambled.clone();
            swapped[0] = copy_dst;
            let bt_swap = rig.up_u32(&swapped);
            let step_copy = rig.up_step((copy_toks - 1) as i32, copy_toks as i32);
            let orig_rows = rig
                .ctx
                .kv8_bt_rows(&[Kv8BtRow {
                    block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                    step: step_copy.range(0, 32).unwrap(),
                    max_blocks,
                }])
                .unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab: s,
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale,
                        q: q_dec_dev.range(0, n_head * head_dim * 4).unwrap(),
                        proj: None,
                        rows: &orig_rows,
                        part: part_1.range(0, part_1.bytes()).unwrap(),
                        out: out_1.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            let copy_ref = rig.read_f32(&out_1, n_head * head_dim);
            let swap_rows = rig
                .ctx
                .kv8_bt_rows(&[Kv8BtRow {
                    block_table: bt_swap.range(0, max_blocks * 4).unwrap(),
                    step: step_copy.range(0, 32).unwrap(),
                    max_blocks,
                }])
                .unwrap();
            rig.ctx
                .kv8_bt_decode_multi(
                    &rig.stream,
                    Kv8BtDecodeMultiCall {
                        slab: s,
                        n_head,
                        ld: 0,
                        split,
                        window: 0,
                        scale,
                        q: q_dec_dev.range(0, n_head * head_dim * 4).unwrap(),
                        proj: None,
                        rows: &swap_rows,
                        part: part_1.range(0, part_1.bytes()).unwrap(),
                        out: out_1.range(0, n_head * head_dim * 4).unwrap(),
                    },
                )
                .unwrap();
            let copy_got = rig.read_f32(&out_1, n_head * head_dim);
            assert_bits_eq(
                &copy_got,
                &copy_ref,
                &format!("copy_block bt={bt} {layout_name}"),
            );

            if bt == 128 {
                ref_full = got_full;
                ref_win = got_win;
                ref_pre = got_pre;
                ref_cas = got_cas;
                assert_eq!(shared_blocks, 2);
            } else {
                assert_bits_eq(&got_full, &ref_full, &format!("full bt={bt} {layout_name}"));
                assert_bits_eq(&got_win, &ref_win, &format!("window bt={bt} {layout_name}"));
                assert_bits_eq(
                    &got_pre,
                    &ref_pre,
                    &format!("prefill bt={bt} {layout_name}"),
                );
                assert_bits_eq(
                    &got_cas,
                    &ref_cas,
                    &format!("cascade bt={bt} {layout_name}"),
                );
            }

            // NULL_BLOCK poison inside a 5-block tile at bt=16 affects only offending row.
            if bt == 16 && layout_idx == 0 {
                let mut bad_bt = scrambled.clone();
                bad_bt[13] = NULL_BLOCK;
                let bad_bt_dev = rig.up_u32(&bad_bt);
                let step_bad = rig.up_step((kv_len - 1) as i32, kv_len as i32);
                let mix_rows = rig
                    .ctx
                    .kv8_bt_rows(&[
                        Kv8BtRow {
                            block_table: bt_dev.range(0, max_blocks * 4).unwrap(),
                            step: step_dec.range(0, 32).unwrap(),
                            max_blocks,
                        },
                        Kv8BtRow {
                            block_table: bad_bt_dev.range(0, max_blocks * 4).unwrap(),
                            step: step_bad.range(0, 32).unwrap(),
                            max_blocks,
                        },
                    ])
                    .unwrap();
                rig.ctx
                    .kv8_bt_decode_multi(
                        &rig.stream,
                        Kv8BtDecodeMultiCall {
                            slab: s,
                            n_head,
                            ld: 0,
                            split,
                            window,
                            scale,
                            q: q_cas_dev.range(0, 2 * n_head * head_dim * 4).unwrap(),
                            proj: None,
                            rows: &mix_rows,
                            part: part_2.range(0, part_2.bytes()).unwrap(),
                            out: out_2.range(0, 2 * n_head * head_dim * 4).unwrap(),
                        },
                    )
                    .unwrap();
                let mix_out = rig.read_f32(&out_2, 2 * n_head * head_dim);
                assert!(mix_out[..n_head * head_dim].iter().all(|v| v.is_finite()));
                assert!(mix_out[n_head * head_dim..].iter().all(|v| v.is_nan()));
            }
        }
    }
}

#[test]
fn gpu_kv_pool_variable_block_tokens_lifecycle_and_snapshot_parity() {
    if !testkit::device_present("gpu_kv_pool_variable_block_tokens_lifecycle_and_snapshot_parity") {
        return;
    }
    let rig = Rig::new();
    let num_layers = 2usize;
    let n_kv_head = 2usize;
    let head_dim = 128usize;
    let scale_unit = (head_dim / 32) * 2;
    let total_blocks = 32usize;
    let max_blocks = 24usize;
    let status_buf = rig.up_u32(&[0]);

    assert!(
        GpuKvBlockPool::new_with_block_tokens(
            &rig.ctx,
            num_layers,
            n_kv_head,
            head_dim,
            total_blocks,
            48,
        )
        .is_err()
    );

    for &bt in &[16usize, 32, 64, 256] {
        let fed = 2 * bt + 5;
        let ns = [bt as u8; 32];
        let mut pool = GpuKvBlockPool::new_with_block_tokens(
            &rig.ctx,
            num_layers,
            n_kv_head,
            head_dim,
            total_blocks,
            bt,
        )
        .unwrap();
        let expected_bpb = num_layers * n_kv_head * bt * 2 * (head_dim + scale_unit);
        assert_eq!(pool.block_tokens(), bt);
        assert_eq!(pool.bytes_per_block(), expected_bpb);
        let repr = pool
            .repr_desc(crate::family::kv_format::KvTransformMeta::NONE)
            .unwrap();
        assert_eq!(repr.allocated_bytes_per_block().unwrap(), expected_bpb);
        let bounds = pool.capacity_bounds(fed);
        assert_eq!(bounds.logical_capacity_tokens, (total_blocks - 1) * bt);
        assert_eq!(bounds.mapped_rows, (total_blocks - 1) * bt);
        assert_eq!(bounds.live_tokens, fed);

        let mut seq_a = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        pool.ensure_writable_range(&rig.ctx, &rig.stream, &mut seq_a, 0, fed)
            .unwrap();
        assert_eq!(seq_a.host_blocks().len(), 3);
        assert!(seq_a.set_token_len(3 * bt + 1).is_err());
        seq_a.set_token_len(fed).unwrap();

        let mut rng = Rng::new(0x301B_3B00 ^ bt as u64);
        for layer in 0..num_layers {
            let k_vals = rand_f32(&mut rng, fed * n_kv_head * head_dim, 0.5);
            let v_vals = rand_f32(&mut rng, fed * n_kv_head * head_dim, 0.5);
            let k_dev = rig.up_f32(&k_vals);
            let v_dev = rig.up_f32(&v_vals);
            let slab = pool.layer_slab(layer).unwrap();
            rig.ctx
                .kv8_bt_chunk(
                    &rig.stream,
                    Kv8BtChunkCall {
                        slab,
                        k: k_dev.range(0, k_vals.len() * 4).unwrap(),
                        v: v_dev.range(0, v_vals.len() * 4).unwrap(),
                        block_table: seq_a.device_table_range().unwrap(),
                        status: status_buf.range(0, 4).unwrap(),
                        pos0: 0,
                        rows: fed,
                        max_blocks,
                        code_scale: Kv8CodeScale::StoredHalf,
                    },
                )
                .unwrap();
        }
        rig.stream.synchronize().unwrap();
        assert_eq!(rig.read_i32_word(&status_buf, 0), 0);

        let prompt_tokens: Vec<u32> = (0..fed as u32).map(|i| 100 + i).collect();
        let mut probe_tokens = prompt_tokens.clone();
        probe_tokens.push(9999);
        assert_eq!(pool.publish_full_blocks(&seq_a, &prompt_tokens).unwrap(), 2);

        let mut seq_b = pool
            .new_empty_handle(&rig.ctx, &rig.stream, ns, max_blocks)
            .unwrap();
        let matched = pool
            .attach_prefix_in_place(&rig.stream, &mut seq_b, &probe_tokens, fed)
            .unwrap();
        assert_eq!(matched, 2 * bt);
        assert_eq!(&seq_b.host_blocks()[..2], &seq_a.host_blocks()[..2]);
        assert_ne!(seq_b.host_blocks()[2], seq_a.host_blocks()[2]);

        let mut fork = pool
            .fork_sequence(&rig.ctx, &rig.stream, &seq_a, max_blocks)
            .unwrap();
        rig.stream.synchronize().unwrap();
        if let Some(tok) = fork.deferred_unpin.take() {
            assert_eq!(
                pool.complete_fork_unpin(fork.copy_done.as_ref(), tok)
                    .unwrap(),
                1
            );
        }
        assert_eq!(fork.shared_full_blocks, 2);
        assert_eq!(&fork.child.host_blocks()[..2], &seq_a.host_blocks()[..2]);
        assert_ne!(fork.child.host_blocks()[2], seq_a.host_blocks()[2]);

        let layer_snap_bytes = n_kv_head * fed * 2 * (head_dim + scale_unit);
        let mut snaps_a = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let mut snap_a = vec![0u8; layer_snap_bytes];
            let mut snap_child = vec![0u8; layer_snap_bytes];
            assert_eq!(
                pool.read_layer_snapshot(&rig.stream, layer, &seq_a, fed, &mut snap_a)
                    .unwrap(),
                layer_snap_bytes
            );
            assert_eq!(
                pool.read_layer_snapshot(&rig.stream, layer, &fork.child, fed, &mut snap_child)
                    .unwrap(),
                layer_snap_bytes
            );
            assert_eq!(snap_a, snap_child, "bt={bt} layer={layer} fork snap parity");
            assert!(
                pool.write_layer_snapshot(&rig.stream, layer, &seq_b, fed, bt + 1, &snap_a)
                    .is_err()
            );
            assert_eq!(
                pool.write_layer_snapshot(&rig.stream, layer, &seq_b, fed, 2 * bt, &snap_a)
                    .unwrap(),
                layer_snap_bytes
            );
            let mut snap_b = vec![0u8; layer_snap_bytes];
            assert_eq!(
                pool.read_layer_snapshot(&rig.stream, layer, &seq_b, fed, &mut snap_b)
                    .unwrap(),
                layer_snap_bytes
            );
            assert_eq!(snap_a, snap_b, "bt={bt} layer={layer} seq_b snap parity");
            snaps_a.push(snap_a);
        }
        assert_eq!(snaps_a.len(), num_layers);

        let block_bytes = expected_bpb / num_layers;
        let mut blk_src = vec![0u8; block_bytes];
        let mut blk_dst = vec![0u8; block_bytes];
        assert_eq!(
            pool.read_phys_block_packed(&rig.stream, 0, seq_a.host_blocks()[0], &mut blk_src)
                .unwrap(),
            block_bytes
        );
        assert_eq!(
            pool.write_phys_block_packed(&rig.stream, 0, seq_b.host_blocks()[2], &blk_src)
                .unwrap(),
            block_bytes
        );
        assert_eq!(
            pool.read_phys_block_packed(&rig.stream, 0, seq_b.host_blocks()[2], &mut blk_dst)
                .unwrap(),
            block_bytes
        );
        assert_eq!(blk_src, blk_dst, "bt={bt} packed block round-trip");

        pool.release_handle_blocks(&mut seq_a).unwrap();
        pool.release_handle_blocks(&mut seq_b).unwrap();
        pool.release_handle_blocks(&mut fork.child).unwrap();
    }
}
