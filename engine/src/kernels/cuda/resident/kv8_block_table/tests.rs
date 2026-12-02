//! Device tests for Honeycomb block-table KV8 kernels and `GpuKvBlockPool`.
//!
//! Covers:
//! - Bit-exact (`0` ULP) identity vs scrambled block-table append + decode across Qwen3.6
//!   `(G=8, D=256)`, `(G=4, D=128)`, and Gemma4 Bolt global `(G=4, D=512)` geometries, plus
//!   contiguous `attn_decode_q8_multi` and f64 reference checks (`E3 = 2^-17`).
//! - 4-way concurrent shared-prefix CoW batching (`8` physical blocks vs `20` logical = `60%`
//!   VRAM savings) with `0`-ULP parity against independent unshared sequences.
//! - Copy-on-Write partial-tail fork (`576` tokens = `4*128 + 64`) using single-launch D2D block
//!   copy + CUDA event + `DeferredUnpin`, followed by independent parent/child divergence.
//! - Multi-tenant namespace isolation preventing cross-tenant prefix sharing.
//! - Hardware `NULL_BLOCK` and OOB guards poisoning only the offending row (`mask 4` / `NaN`).
//! - CUDA Graph capture + replay across in-place `block_table` growth without recapture.

use super::{
    KV8_BT_BLOCK_TOKENS, Kv8BtAppendMultiCall, Kv8BtChunkCall, Kv8BtDecodeMultiCall, Kv8BtRow,
    Kv8BtSlab,
};
use crate::kernels::cuda::context::CapturePlan;
use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
use crate::kernels::cuda::resident::attn_decode_q8::{AttnQ8Shape, attn_q8_part_bytes_for};
use crate::kernels::cuda::resident::gpu_kv_pool::GpuKvBlockPool;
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
    if !testkit::device_present("scrambled_block_table_matches_identity_bit_exact_and_contiguous_reference")
    {
        return;
    }
    let rig = Rig::new();
    let cases = [
        ("qwen36_g8_d256_gated", 16usize, 2usize, 256usize, true, 317usize),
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
            let pool = GpuKvBlockPool::new(&rig.ctx, 1, n_kv_head, head_dim, total_blocks)
                .expect("pool");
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
            let shape_c = Kv8Shape::linear(prefill_len, n_kv_head, head_dim, cells, Kv8CodeScale::StoredHalf);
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
                        shape: Kv8Shape::linear(1, n_kv_head, head_dim, cells, Kv8CodeScale::StoredHalf),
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
                assert_bits_eq(&out_scr, &contig, &format!("{name}: bt vs contig bit-exact"));
            } else {
                let contig_f64: Vec<f64> = contig.iter().map(|&v| f64::from(v)).collect();
                assert_within_e3(&out_scr, &contig_f64, head_dim, &format!("{name}: bt vs contig"));
            }
        }
    }
}

#[test]
fn four_way_concurrent_shared_prefix_cow_saves_vram_with_bit_exact_parity() {
    if !testkit::device_present("four_way_concurrent_shared_prefix_cow_saves_vram_with_bit_exact_parity")
    {
        return;
    }
    let rig = Rig::new();
    let n_head = 16;
    let n_kv_head = 2;
    let head_dim = 256;
    let num_layers = 2;
    let prefix_len = 512; // 4 full 128-token blocks
    let suffix_len = 48;  // 1 private block per sequence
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
    assert_eq!(cow_pool.in_use_blocks(), 8, "4 shared + 4 private = 8 physical blocks");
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
    assert_eq!(ref_pool.in_use_blocks(), 20, "unshared baseline uses 20 blocks");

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
    assert_eq!(cow_pool.in_use_blocks(), 4, "only 4 cached prefix blocks remain");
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
    assert_eq!(pool.publish_full_blocks(&seq_a1, &prompt[..512]).unwrap(), 4);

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
    assert_eq!(graph_seq.host_blocks().len(), 2, "grew into 2nd physical block");
    drop(graph);
    graph_pool.release_sequence(graph_seq).unwrap();
    assert_eq!(graph_pool.in_use_blocks(), 0);
}
