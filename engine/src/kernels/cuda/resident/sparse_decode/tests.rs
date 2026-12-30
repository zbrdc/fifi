//! Device tests of the sparse-attention decode wrapper: attention over the SELECTED cells with the
//! production Q8 arithmetic. The oracle is INDEPENDENT of the CUDA logic. It runs a plain f64 loop
//! over the same dequantized values (`f32(f16 scale bits) * int8 code`, exact f16 to f32
//! conversion). It also computes softmax and weighted V sum in f64. Thus agreement (contract
//! tolerance 1e-3 absolute on outputs of magnitude O(1)) is a property of the kernel, not of a copy
//! of it. The test pins the GQA mapping structurally. The oracle writes
//! `oracle[(kvh * G + g) * D + d]`, and the comparison reads the kernel's `out` at exactly
//! that offset.
//!
//! Selection content mirrors the `sparse_topk` output format. It holds ascending top-K picks in
//! `[sink, kv_len - recent)`, then sinks `[0, sink)`, then the recent window
//! `[kv_len - recent, kv_len)`. Paging and prefix-restore identity are orchestration properties
//! (phase 4d). Here the indices ARE physical cells by construction.
//!
//! Runs on the device only: without one, each test returns early (`device_present` honors
//! INFERENCE_CUDA_REQUIRE_DEVICE, so the device window runs them strictly).

use crate::kernels::cuda::DeviceBuffer;
use crate::kernels::cuda::context::{CudaContext, DeviceStream};
use crate::kernels::cuda::resident::sparse_decode::{SparseDecodeData, SparseDecodeShape};
use crate::kernels::cuda::testkit::{self, Rng, f16_bits, f16_to_f32};

const KV_HEADS: usize = 2;
const PER_KV_HEAD: usize = 4; // G: query heads per KV head, the production GQA ratio
const N_HEAD: usize = KV_HEADS * PER_KV_HEAD;
const D: usize = 128;
const CELLS: usize = 256;
const TOP_K: usize = 56;
const SINK: usize = 4;
const RECENT: usize = 8;
const ROW: usize = TOP_K + SINK + RECENT; // 68: two 64-tiles, so boundaries are covered
const KV_LEN: usize = 200; // < CELLS: room above the visible window
const SCALE: f32 = 0.088_388_35; // 1/sqrt(128), a production-style attention scale
const TOLERANCE: f32 = 1e-3; // the prespecified subset-oracle tolerance

#[derive(Clone)]
struct Fixture {
    kv_heads: usize,
    per_kv_head: usize,
    d: usize,
    q: Vec<f32>,        // [n_head][d]
    k_codes: Vec<i8>,   // [kv_heads][CELLS][d]
    k_scales: Vec<u16>, // [kv_heads][CELLS][d / 32]
    v_codes: Vec<i8>,
    v_scales: Vec<u16>,
    indices: Vec<u32>, // [kv_heads][ROW]
    counts: Vec<u32>,  // [kv_heads]
    /// Optional gated-attention proj row [n_head][2d]: sigmoid of the d half gates out.
    proj: Option<Vec<f32>>,
}

/// Deterministic fixture with standard-normal q and int8 codes against |N(0,1)| * 4/127 fp16
/// scales. That spread matches the production decode tests, so dequantized values span ~N(0,1).
/// Each head gets a random ascending pick set disjoint from sinks and the recent window.
fn fixture(rng: &mut Rng, pick_len: usize) -> Fixture {
    fixture_with(rng, KV_HEADS, PER_KV_HEAD, D, pick_len)
}

fn fixture_with(
    rng: &mut Rng,
    kv_heads: usize,
    per_kv_head: usize,
    d: usize,
    pick_len: usize,
) -> Fixture {
    debug_assert!(pick_len <= TOP_K);
    let n_head = kv_heads * per_kv_head;
    let mut q = Vec::with_capacity(n_head * d);
    for _ in 0..n_head * d {
        q.push(rng.normal() as f32);
    }
    let codes = |rng: &mut Rng, plane: &mut Vec<i8>| {
        for _ in 0..kv_heads * CELLS * d {
            plane.push((rng.below(255) as i64 - 127) as i8);
        }
    };
    let scales = |rng: &mut Rng, plane: &mut Vec<u16>| {
        for _ in 0..kv_heads * CELLS * (d / 32) {
            plane.push(f16_bits((rng.normal().abs() * (4.0 / 127.0)) as f32));
        }
    };
    let (mut k_codes, mut v_codes, mut k_scales, mut v_scales) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    codes(rng, &mut k_codes);
    codes(rng, &mut v_codes);
    scales(rng, &mut k_scales);
    scales(rng, &mut v_scales);

    let mut indices = Vec::with_capacity(kv_heads * ROW);
    let mut counts = Vec::with_capacity(kv_heads);
    for _ in 0..kv_heads {
        // Ascending picks inside the candidate range, via a boolean occupancy mask.
        let mut occupied = vec![false; CELLS];
        let mut picked = 0usize;
        while picked < pick_len {
            let cell = rng.below((KV_LEN - RECENT - SINK) as u64) as usize + SINK;
            if !occupied[cell] {
                occupied[cell] = true;
                picked += 1;
            }
        }
        let mut row_indices: Vec<u32> = occupied[SINK..KV_LEN - RECENT]
            .iter()
            .enumerate()
            .filter(|&(_, &is_picked)| is_picked)
            .map(|(offset, _)| (SINK + offset) as u32)
            .collect();
        row_indices.extend((0..SINK).map(|cell| cell as u32));
        row_indices.extend((KV_LEN - RECENT..KV_LEN).map(|cell| cell as u32));
        // Row-strided layout, padded to ROW: readers index at kvh * ROW.
        row_indices.resize(ROW, 0);
        indices.extend_from_slice(&row_indices);
        counts.push((pick_len + SINK + RECENT) as u32);
    }
    Fixture {
        kv_heads,
        per_kv_head,
        d,
        q,
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        indices,
        counts,
        proj: None,
    }
}

impl Fixture {
    fn n_head(&self) -> usize {
        self.kv_heads * self.per_kv_head
    }

    fn dequant_k(&self, kvh: usize, cell: usize) -> Vec<f64> {
        let groups = self.d / 32;
        (0..self.d)
            .map(|d| {
                let s = f16_to_f32(self.k_scales[(kvh * CELLS + cell) * groups + d / 32]);
                s as f64 * self.k_codes[(kvh * CELLS + cell) * self.d + d] as f64
            })
            .collect()
    }

    fn dequant_v(&self, kvh: usize, cell: usize, d: usize) -> f64 {
        let groups = self.d / 32;
        let s = f16_to_f32(self.v_scales[(kvh * CELLS + cell) * groups + d / 32]);
        s as f64 * self.v_codes[(kvh * CELLS + cell) * self.d + d] as f64
    }

    /// The independent subset oracle. It computes f64 scores against the dequantized keys and a
    /// stable f64 softmax over the head's selected multiset. It then computes a weighted sum of
    /// dequantized V rows.
    fn oracle(&self) -> Vec<f32> {
        let n_head = self.n_head();
        let d_len = self.d;
        let mut out = vec![0f32; n_head * d_len];
        for kvh in 0..self.kv_heads {
            let count = self.counts[kvh] as usize;
            let sel = &self.indices[kvh * ROW..][..count];
            for g in 0..self.per_kv_head {
                let h = kvh * self.per_kv_head + g;
                let scores: Vec<f64> = sel
                    .iter()
                    .map(|&cell| {
                        let key = self.dequant_k(kvh, cell as usize);
                        let mut dot = 0f64;
                        for (qv, kv) in self.q[h * d_len..][..d_len].iter().zip(&key) {
                            dot += *qv as f64 * kv;
                        }
                        dot * ((d_len as f32).sqrt().recip()) as f64
                    })
                    .collect();
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                let l: f64 = weights.iter().sum();
                for d in 0..d_len {
                    let mut acc = 0f64;
                    for (j, &cell) in sel.iter().enumerate() {
                        acc += weights[j] * self.dequant_v(kvh, cell as usize, d);
                    }
                    // The production gated-attention output: sigmoid of the proj D half.
                    let sig = match self.proj.as_ref() {
                        None => 1.0,
                        Some(proj) => 1.0 / (1.0 + (-proj[h * 2 * d_len + d_len + d] as f64).exp()),
                    };
                    out[h * d_len + d] = ((acc / l) * sig) as f32;
                }
            }
        }
        out
    }

    fn shape(&self) -> SparseDecodeShape {
        SparseDecodeShape {
            n_kv_head: self.kv_heads,
            n_head: self.n_head(),
            head_dim: self.d,
            cells: CELLS,
            row: ROW,
            scale: (self.d as f32).sqrt().recip(),
        }
    }
}

fn shape() -> SparseDecodeShape {
    SparseDecodeShape {
        n_kv_head: KV_HEADS,
        n_head: N_HEAD,
        head_dim: D,
        cells: CELLS,
        row: ROW,
        scale: SCALE,
    }
}

fn run_with_splits(
    ctx: &CudaContext,
    stream: &DeviceStream,
    f: &Fixture,
    splits: Option<usize>,
) -> Vec<f32> {
    let (kv_heads, n_head, d) = (f.kv_heads, f.n_head(), f.d);
    let out_bytes = n_head * d * 4;
    let q = testkit::upload_f32(ctx, &f.q);
    let k_codes = testkit::upload_bytes(
        ctx,
        &f.k_codes.iter().map(|c| *c as u8).collect::<Vec<u8>>(),
    );
    let k_scales = testkit::upload_bytes(
        ctx,
        &f.k_scales
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let v_codes = testkit::upload_bytes(
        ctx,
        &f.v_codes.iter().map(|c| *c as u8).collect::<Vec<u8>>(),
    );
    let v_scales = testkit::upload_bytes(
        ctx,
        &f.v_scales
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let indices = testkit::upload_bytes(
        ctx,
        &f.indices
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let counts = testkit::upload_bytes(
        ctx,
        &f.counts
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let out = testkit::upload_filled(ctx, 0xff, out_bytes);
    let status = testkit::upload_filled(ctx, 0x00, 4);
    let proj = f.proj.as_ref().map(|rows| testkit::upload_f32(ctx, rows));
    let gate = proj
        .as_ref()
        .map(|buf| buf.range(0, n_head * 2 * d * 4).unwrap());
    let data = SparseDecodeData {
        q: q.range(0, n_head * d * 4).unwrap(),
        k_codes: k_codes.range(0, kv_heads * CELLS * d).unwrap(),
        k_scales: k_scales.range(0, kv_heads * CELLS * d / 32 * 2).unwrap(),
        v_codes: v_codes.range(0, kv_heads * CELLS * d).unwrap(),
        v_scales: v_scales.range(0, kv_heads * CELLS * d / 32 * 2).unwrap(),
        indices: indices.range(0, kv_heads * ROW * 4).unwrap(),
        counts: counts.range(0, kv_heads * 4).unwrap(),
        out: out.range(0, out_bytes).unwrap(),
        proj: gate,
        status: status.range(0, 4).unwrap(),
    };
    if let Some(s) = splits {
        let part_bytes = super::sparse_decode_part_bytes(n_head, d, s).unwrap();
        let part = testkit::upload_filled(ctx, 0xaa, part_bytes);
        ctx.sparse_decode_split(
            stream,
            f.shape(),
            s,
            part.range(0, part_bytes).unwrap(),
            data,
        )
        .expect("split decode queued");
    } else {
        ctx.sparse_decode(stream, f.shape(), data)
            .expect("decode queued");
    }
    stream.synchronize().expect("drain");
    let status_word = u32::from_ne_bytes(
        testkit::read_bytes(ctx, &status, 4)[..4]
            .try_into()
            .unwrap(),
    );
    assert_eq!(
        status_word, 0,
        "a valid selection must not raise a status mask"
    );
    testkit::floats(&testkit::read_bytes(ctx, &out, out_bytes))
}

fn run(ctx: &CudaContext, stream: &DeviceStream, f: &Fixture) -> Vec<f32> {
    run_with_splits(ctx, stream, f, None)
}

#[test]
fn decode_matches_the_independent_subset_reference() {
    if !testkit::device_present("sparse_decode subset reference") {
        return;
    }
    let mut rng = Rng::new(0x5eed_dec0de);
    let f = fixture(&mut rng, TOP_K);
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let got = run(&ctx, &stream, &f);
    let want = f.oracle();
    let mut worst = 0f32;
    for h in 0..N_HEAD {
        for d in 0..D {
            let (g, w) = (got[h * D + d], want[h * D + d]);
            let diff = (g - w).abs();
            assert!(
                diff < TOLERANCE,
                "head {h} dim {d}: kernel {g} vs oracle {w} (diff {diff})"
            );
            worst = worst.max(diff);
        }
    }
    eprintln!("subset oracle worst abs diff: {worst}");
}

#[test]
fn decode_matches_the_reference_across_tile_boundaries() {
    if !testkit::device_present("sparse_decode tile boundaries") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    // 0 and 1 (near-empty), 20 (one tile), 52 (count exactly 64), 56 (the full row, 68).
    for (pick_len, seed) in [(0usize, 11u64), (1, 12), (20, 13), (52, 14), (56, 15)] {
        let mut rng = Rng::new(seed);
        let f = fixture(&mut rng, pick_len);
        let got = run(&ctx, &stream, &f);
        let want = f.oracle();
        for h in 0..N_HEAD {
            for d in 0..D {
                let diff = (got[h * D + d] - want[h * D + d]).abs();
                assert!(
                    diff < TOLERANCE,
                    "pick_len {pick_len} head {h} dim {d}: kernel {} vs oracle {}",
                    got[h * D + d],
                    want[h * D + d]
                );
            }
        }
    }
}

#[test]
fn duplicate_indices_are_a_multiset_by_contract() {
    if !testkit::device_present("sparse_decode duplicates") {
        return;
    }
    let mut rng = Rng::new(0xd00d);
    let mut f = fixture(&mut rng, TOP_K);
    // Duplicate one picked cell over another pick (the same token twice): the kernel attends
    // to the multiset - the token's mass doubles - which the selection contract forbids but
    // the decode documents. The oracle over the same multiset must agree.
    let kvh = 0usize;
    f.indices[kvh * ROW + 1] = f.indices[kvh * ROW];
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let got = run(&ctx, &stream, &f);
    let want = f.oracle();
    for h in 0..N_HEAD {
        for d in 0..D {
            assert!(
                (got[h * D + d] - want[h * D + d]).abs() < TOLERANCE,
                "duplicate multiset head {h} dim {d}"
            );
        }
    }
}

#[test]
fn refused_selections_write_nothing_and_raise_mask_4() {
    if !testkit::device_present("sparse_decode refusals") {
        return;
    }
    let mut rng = Rng::new(0xfeed);
    let f = fixture(&mut rng, TOP_K);
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let out_bytes = N_HEAD * D * 4;
    for (label, refusing_head, mutate) in [
        (
            "count above row",
            0usize,
            Box::new(move |f: &mut Fixture| {
                f.counts[0] = ROW as u32 + 1;
            }) as Box<dyn Fn(&mut Fixture)>,
        ),
        (
            "count overflowing u32",
            0,
            Box::new(|f: &mut Fixture| {
                f.counts[0] = u32::MAX;
            }),
        ),
        (
            "index at cells",
            0,
            Box::new(|f: &mut Fixture| {
                f.indices[0] = CELLS as u32;
            }),
        ),
        (
            "index above cells",
            1,
            Box::new(|f: &mut Fixture| {
                f.indices[KV_HEADS * ROW - 1] = u32::MAX;
            }),
        ),
    ] {
        let mut f = f.clone_fixture();
        mutate(&mut f);
        let q = testkit::upload_f32(&ctx, &f.q);
        let k_codes = testkit::upload_bytes(
            &ctx,
            &f.k_codes.iter().map(|c| *c as u8).collect::<Vec<u8>>(),
        );
        let k_scales = testkit::upload_bytes(
            &ctx,
            &f.k_scales
                .iter()
                .flat_map(|b| b.to_ne_bytes().into_iter())
                .collect::<Vec<_>>(),
        );
        let v_codes = testkit::upload_bytes(
            &ctx,
            &f.v_codes.iter().map(|c| *c as u8).collect::<Vec<u8>>(),
        );
        let v_scales = testkit::upload_bytes(
            &ctx,
            &f.v_scales
                .iter()
                .flat_map(|b| b.to_ne_bytes().into_iter())
                .collect::<Vec<_>>(),
        );
        let indices = testkit::upload_bytes(
            &ctx,
            &f.indices
                .iter()
                .flat_map(|b| b.to_ne_bytes().into_iter())
                .collect::<Vec<_>>(),
        );
        let counts = testkit::upload_bytes(
            &ctx,
            &f.counts
                .iter()
                .flat_map(|b| b.to_ne_bytes().into_iter())
                .collect::<Vec<_>>(),
        );
        let out = testkit::upload_filled(&ctx, 0xff, out_bytes);
        let status = testkit::upload_filled(&ctx, 0x00, 4);
        ctx.sparse_decode(
            &stream,
            shape(),
            SparseDecodeData {
                q: q.range(0, N_HEAD * D * 4).unwrap(),
                k_codes: k_codes.range(0, KV_HEADS * CELLS * D).unwrap(),
                k_scales: k_scales.range(0, KV_HEADS * CELLS * D / 32 * 2).unwrap(),
                v_codes: v_codes.range(0, KV_HEADS * CELLS * D).unwrap(),
                v_scales: v_scales.range(0, KV_HEADS * CELLS * D / 32 * 2).unwrap(),
                indices: indices.range(0, KV_HEADS * ROW * 4).unwrap(),
                counts: counts.range(0, KV_HEADS * 4).unwrap(),
                out: out.range(0, out_bytes).unwrap(),
                proj: None,
                status: status.range(0, 4).unwrap(),
            },
        )
        .expect("queued; the device refuses it");
        stream.synchronize().expect("drain");
        // Refusal is per head: the refusing head's slice of `out` stays untouched (a valid
        // head's block may have written its slice before the mask is observed; a set mask
        // always means unusable results and the dense fallback).
        let head_bytes = PER_KV_HEAD * D * 4;
        let got = testkit::read_bytes(&ctx, &out, out_bytes);
        let from = refusing_head * head_bytes;
        assert_eq!(
            &got[from..from + head_bytes],
            &vec![0xffu8; head_bytes][..],
            "{label}: the refusing head must not write out"
        );
        let word = u32::from_ne_bytes(
            testkit::read_bytes(&ctx, &status, 4)[..4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(word & 4, 4, "{label}: mask 4");
        // The orchestration consults this helper after synchronize: an invalid
        // head is a refusal (dense fallback), never an empty selection.
        assert!(super::status_refused(word), "{label}: refusal consumed");
    }
}

#[test]
fn zero_count_writes_zeros_not_nan() {
    if !testkit::device_present("sparse_decode zero count") {
        return;
    }
    let mut rng = Rng::new(0x0c0);
    let mut f = fixture(&mut rng, TOP_K);
    f.counts[1] = 0; // head 1 attends to nothing: zeros, never NaN (l == 0)
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let got = run(&ctx, &stream, &f);
    // An all-zero-count head under a ZERO status word is the legitimate empty
    // selection; the refusal bit must never be set for it (status_refused is
    // what the orchestration consults after synchronize).
    for d in 0..D {
        let at = PER_KV_HEAD * D + d; // head 0 of kv head 1: out[(1 * G) * D + d]
        assert!(
            got[at] == 0.0,
            "zero-count head wrote {} at dim {d}",
            got[at]
        );
    }
}

#[test]
fn butterfly_lanes_reach_their_own_heads_scores() {
    if !testkit::device_present("sparse_decode reduce8 regression") {
        return;
    }
    // Regression for the wrong three-step reduce8 transcription (caught by the
    // f64 oracle on the first device run): orthogonal one-hot K rows make each
    // head's softmax exactly one-hot, so out[h] must equal head h's own V row
    // EXACTLY. A lane-reduction that mixes heads puts the argmax on another
    // head's cell and this fails while naming the head.
    let f = {
        let mut rng = Rng::new(0xb17);
        let mut f = fixture(&mut rng, TOP_K);
        // q[h] = 60 * e_h: heads 0..7 (both KV heads), distinct basis dims.
        for (h, chunk) in f.q.chunks_mut(D).enumerate() {
            chunk.fill(0.0);
            chunk[h] = 60.0;
        }
        let unit_scale = |plane: &mut Vec<u16>| {
            plane.clear();
            plane.resize(plane.capacity(), f16_bits(1.0));
        };
        // K[kvh][j] = 60 * e_{j mod 128}, unit scales: dot(q[h], k[j]) is
        // exactly 3600 for the head's own cell and exactly 0 elsewhere, so the
        // scaled gap (318) underflows fast-math expf to exactly 0.
        for kvh in 0..KV_HEADS {
            for j in 0..CELLS {
                let base = (kvh * CELLS + j) * D;
                f.k_codes[base..base + D].fill(0);
                f.k_codes[base + (j % D)] = 60;
            }
        }
        unit_scale(&mut f.k_scales);
        // V[j][d] = ((j*13 + d*3) % 41) - 20 with unit scales: dequant is exact.
        for kvh in 0..KV_HEADS {
            for j in 0..CELLS {
                let base = (kvh * CELLS + j) * D;
                for d in 0..D {
                    f.v_codes[base + d] = ((j * 13 + d * 3) % 41) as i8 - 20;
                }
            }
        }
        unit_scale(&mut f.v_scales);
        // Select cells [0, ROW) ascending on every head: no wrap aliases, every
        // head's own cell is in the selection, count = ROW.
        for kvh in 0..KV_HEADS {
            f.indices[kvh * ROW..kvh * ROW + ROW]
                .iter_mut()
                .enumerate()
                .for_each(|(j, slot)| *slot = j as u32);
            f.counts[kvh] = ROW as u32;
        }
        f
    };
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let got = run(&ctx, &stream, &f);
    for h in 0..N_HEAD {
        // Head h's own cell is h itself in its KV head's plane: q[h] = 60*e_h and
        // K[kvh][j] = 60*e_j, so the argmax is unique (cells [0, ROW) carry no
        // wrap alias, and the scaled gap underflows expf to exactly zero).
        let kvh = h / PER_KV_HEAD;
        let cell = h;
        let base = (kvh * CELLS + cell) * D;
        for d in 0..D {
            let want = f.v_codes[base + d] as f32; // unit scale: dequant is exact
            assert_eq!(
                got[h * D + d],
                want,
                "head {h} must equal V[cell {cell}] exactly at dim {d} \
                 (a lane-reduction that mixes heads puts the argmax elsewhere)"
            );
        }
    }
}

#[test]
fn nan_q_stays_isolated_to_its_head() {
    if !testkit::device_present("sparse_decode NaN q") {
        return;
    }
    // Under the production -use_fast_math, expf of a NaN score need not produce a NaN output,
    // so "NaN in, NaN out" is NOT pinned. What the contract needs instead: a NaN query head
    // must not disturb any other head's result.
    let mut rng = Rng::new(0x2ad0);
    let mut f = fixture(&mut rng, TOP_K);
    f.q[3 * D] = f32::NAN; // head 3, dim 0
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let got = run(&ctx, &stream, &f);
    let want = f.oracle();
    for h in 0..N_HEAD {
        if h == 3 {
            continue;
        }
        for d in 0..D {
            let (g, w) = (got[h * D + d], want[h * D + d]);
            // NaN on both sides is agreement (a NaN score may reach the output via the
            // softmax corrections); only a real diff fails.
            let agrees = (g.is_nan() && w.is_nan()) || (g - w).abs() < TOLERANCE;
            assert!(
                agrees,
                "head {h} disturbed by the NaN head: dim {d}, kernel {g} vs oracle {w}"
            );
        }
    }
}

impl Fixture {
    fn clone_fixture(&self) -> Fixture {
        Fixture {
            kv_heads: self.kv_heads,
            per_kv_head: self.per_kv_head,
            d: self.d,
            q: self.q.clone(),
            k_codes: self.k_codes.clone(),
            k_scales: self.k_scales.clone(),
            v_codes: self.v_codes.clone(),
            v_scales: self.v_scales.clone(),
            indices: self.indices.clone(),
            counts: self.counts.clone(),
            proj: self.proj.clone(),
        }
    }
}

#[test]
fn gated_output_matches_the_oracle_and_differs_from_ungated() {
    if !testkit::device_present("sparse_decode gated proj") {
        return;
    }
    // The production gated-attention tail: out *= sigmoid(proj[h][D..2D]). The
    // gated run must match the f64 oracle with the gate, and differ from the
    // ungated run wherever the gate is not ~1.
    let mut rng = Rng::new(0x9a7);
    let mut f = fixture(&mut rng, TOP_K);
    let mut proj = vec![0f32; N_HEAD * 2 * D];
    for v in proj.iter_mut() {
        *v = rng.normal() as f32;
    }
    f.proj = Some(proj);
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let gated = run(&ctx, &stream, &f);
    let want = f.oracle();
    for i in 0..N_HEAD * D {
        assert!(
            (gated[i] - want[i]).abs() < TOLERANCE,
            "gated out {i}: kernel {} vs oracle {}",
            gated[i],
            want[i]
        );
    }
    f.proj = None;
    let ungated = run(&ctx, &stream, &f);
    let mut distinct = 0usize;
    for i in 0..N_HEAD * D {
        if (gated[i] - ungated[i]).abs() > TOLERANCE {
            distinct += 1;
        }
    }
    assert!(
        distinct > N_HEAD * D / 4,
        "the gate must materially change the output (only {distinct} of {} dims differ)",
        N_HEAD * D
    );
}

#[test]
fn sparse_decode_split_matches_oracle_handles_zero_count_and_enforces_poison_rule() {
    if !testkit::device_present("sparse_decode split-K parity and poison") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let mut rng = Rng::new(0x5a17);
    let mut f = fixture(&mut rng, TOP_K);
    let mut proj = vec![0f32; N_HEAD * 2 * D];
    for v in proj.iter_mut() {
        *v = rng.normal() as f32;
    }
    f.proj = Some(proj);
    let want = f.oracle();

    let q = testkit::upload_f32(&ctx, &f.q);
    let k_codes = testkit::upload_bytes(
        &ctx,
        &f.k_codes.iter().map(|c| *c as u8).collect::<Vec<u8>>(),
    );
    let k_scales = testkit::upload_bytes(
        &ctx,
        &f.k_scales
            .iter()
            .flat_map(|b| b.to_ne_bytes().into_iter())
            .collect::<Vec<_>>(),
    );
    let v_codes = testkit::upload_bytes(
        &ctx,
        &f.v_codes.iter().map(|c| *c as u8).collect::<Vec<u8>>(),
    );
    let v_scales = testkit::upload_bytes(
        &ctx,
        &f.v_scales
            .iter()
            .flat_map(|b| b.to_ne_bytes().into_iter())
            .collect::<Vec<_>>(),
    );
    let indices = testkit::upload_bytes(
        &ctx,
        &f.indices
            .iter()
            .flat_map(|b| b.to_ne_bytes().into_iter())
            .collect::<Vec<_>>(),
    );
    let counts = testkit::upload_bytes(
        &ctx,
        &f.counts
            .iter()
            .flat_map(|b| b.to_ne_bytes().into_iter())
            .collect::<Vec<_>>(),
    );
    let proj_buf = testkit::upload_f32(&ctx, f.proj.as_ref().unwrap());
    let out_bytes = N_HEAD * D * 4;

    for &splits in &[1usize, 4, 16, 32] {
        let part_bytes = super::sparse_decode_part_bytes(N_HEAD, D, splits).unwrap();
        let part = testkit::upload_filled(&ctx, 0xaa, part_bytes);
        let out = testkit::upload_filled(&ctx, 0xff, out_bytes);
        let status = testkit::upload_filled(&ctx, 0x00, 4);
        ctx.sparse_decode_split(
            &stream,
            shape(),
            splits,
            part.range(0, part_bytes).unwrap(),
            SparseDecodeData {
                q: q.range(0, N_HEAD * D * 4).unwrap(),
                k_codes: k_codes.range(0, KV_HEADS * CELLS * D).unwrap(),
                k_scales: k_scales.range(0, KV_HEADS * CELLS * D / 32 * 2).unwrap(),
                v_codes: v_codes.range(0, KV_HEADS * CELLS * D).unwrap(),
                v_scales: v_scales.range(0, KV_HEADS * CELLS * D / 32 * 2).unwrap(),
                indices: indices.range(0, KV_HEADS * ROW * 4).unwrap(),
                counts: counts.range(0, KV_HEADS * 4).unwrap(),
                out: out.range(0, out_bytes).unwrap(),
                proj: Some(proj_buf.range(0, N_HEAD * 2 * D * 4).unwrap()),
                status: status.range(0, 4).unwrap(),
            },
        )
        .expect("split launch");
        stream.synchronize().expect("drain");
        let word = u32::from_ne_bytes(
            testkit::read_bytes(&ctx, &status, 4)[..4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(word, 0, "splits={splits}: unexpected refusal {word}");
        let got: Vec<f32> = testkit::read_bytes(&ctx, &out, out_bytes)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_ne_bytes(c))
            .collect();
        for i in 0..N_HEAD * D {
            assert!(
                (got[i] - want[i]).abs() < TOLERANCE,
                "splits={splits} dim {i}: got {} vs oracle {}",
                got[i],
                want[i]
            );
        }
    }

    // Zero count on head 1 under splits=8 must produce clean zeros (no NaN) and status=0.
    let mut f_zero = f.clone();
    f_zero.counts[1] = 0;
    let counts_zero = testkit::upload_bytes(
        &ctx,
        &f_zero
            .counts
            .iter()
            .flat_map(|b| b.to_ne_bytes().into_iter())
            .collect::<Vec<_>>(),
    );
    let part_bytes = super::sparse_decode_part_bytes(N_HEAD, D, 8).unwrap();
    let part = testkit::upload_filled(&ctx, 0xaa, part_bytes);
    let out = testkit::upload_filled(&ctx, 0xff, out_bytes);
    let status = testkit::upload_filled(&ctx, 0x00, 4);
    ctx.sparse_decode_split(
        &stream,
        shape(),
        8,
        part.range(0, part_bytes).unwrap(),
        SparseDecodeData {
            q: q.range(0, N_HEAD * D * 4).unwrap(),
            k_codes: k_codes.range(0, KV_HEADS * CELLS * D).unwrap(),
            k_scales: k_scales.range(0, KV_HEADS * CELLS * D / 32 * 2).unwrap(),
            v_codes: v_codes.range(0, KV_HEADS * CELLS * D).unwrap(),
            v_scales: v_scales.range(0, KV_HEADS * CELLS * D / 32 * 2).unwrap(),
            indices: indices.range(0, KV_HEADS * ROW * 4).unwrap(),
            counts: counts_zero.range(0, KV_HEADS * 4).unwrap(),
            out: out.range(0, out_bytes).unwrap(),
            proj: None,
            status: status.range(0, 4).unwrap(),
        },
    )
    .expect("zero-count split launch");
    stream.synchronize().expect("drain");
    let word = u32::from_ne_bytes(
        testkit::read_bytes(&ctx, &status, 4)[..4]
            .try_into()
            .unwrap(),
    );
    assert_eq!(word, 0, "zero-count split must not set refusal");
    let got_zero: Vec<f32> = testkit::read_bytes(&ctx, &out, out_bytes)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect();
    for d in 0..D {
        assert_eq!(got_zero[PER_KV_HEAD * D + d], 0.0);
    }

    // Out-of-range index on head 1 under splits=16 must set mask 4 and leave ALL of `out` untouched.
    let mut f_bad = f;
    let last_idx = (f_bad.counts[1] as usize) - 1;
    f_bad.indices[ROW + last_idx] = CELLS as u32;
    let bad_indices = testkit::upload_bytes(
        &ctx,
        &f_bad
            .indices
            .iter()
            .flat_map(|b| b.to_ne_bytes().into_iter())
            .collect::<Vec<_>>(),
    );
    let part_bytes = super::sparse_decode_part_bytes(N_HEAD, D, 16).unwrap();
    let part = testkit::upload_filled(&ctx, 0xaa, part_bytes);
    let out = testkit::upload_filled(&ctx, 0xff, out_bytes);
    let status = testkit::upload_filled(&ctx, 0x00, 4);
    ctx.sparse_decode_split(
        &stream,
        shape(),
        16,
        part.range(0, part_bytes).unwrap(),
        SparseDecodeData {
            q: q.range(0, N_HEAD * D * 4).unwrap(),
            k_codes: k_codes.range(0, KV_HEADS * CELLS * D).unwrap(),
            k_scales: k_scales.range(0, KV_HEADS * CELLS * D / 32 * 2).unwrap(),
            v_codes: v_codes.range(0, KV_HEADS * CELLS * D).unwrap(),
            v_scales: v_scales.range(0, KV_HEADS * CELLS * D / 32 * 2).unwrap(),
            indices: bad_indices.range(0, KV_HEADS * ROW * 4).unwrap(),
            counts: counts.range(0, KV_HEADS * 4).unwrap(),
            out: out.range(0, out_bytes).unwrap(),
            proj: None,
            status: status.range(0, 4).unwrap(),
        },
    )
    .expect("poison split launch");
    stream.synchronize().expect("drain");
    let word = u32::from_ne_bytes(
        testkit::read_bytes(&ctx, &status, 4)[..4]
            .try_into()
            .unwrap(),
    );
    assert!(super::status_refused(word), "poison split must set mask 4");
    assert_eq!(
        testkit::read_bytes(&ctx, &out, out_bytes),
        vec![0xffu8; out_bytes],
        "poison split must leave out untouched"
    );
}

#[test]
fn sparse_decode_cross_family_gqa16_d128_matches_oracle_and_rejects_d256() {
    let mut rng = Rng::new(0x16_128);
    let mut f = fixture_with(&mut rng, 2, 16, 128, TOP_K);
    let proj: Vec<f32> = (0..f.n_head() * 2 * 128)
        .map(|_| rng.normal() as f32)
        .collect();
    f.proj = Some(proj);

    // G=16 with head_dim=256 is outside the supported geometry and must fail closed on host.
    let bad = SparseDecodeShape {
        n_kv_head: 2,
        n_head: 32,
        head_dim: 256,
        cells: CELLS,
        row: ROW,
        scale: (256f32).sqrt().recip(),
    };
    assert!(super::check_shape(&bad).is_err());
    assert!(super::check_shape(&f.shape()).is_ok());

    if !testkit::device_present("sparse_decode GQA=16 D=128 parity and splits") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let want = f.oracle();
    for splits in [None, Some(8)] {
        let got = run_with_splits(&ctx, &stream, &f, splits);
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < TOLERANCE,
                "G=16 splits={splits:?} elem {i}: got {g} vs oracle {w}"
            );
        }
    }
    // Wave-2 zero count (heads 8..15 on kv_head=1) under split-K must zero-fill cleanly.
    let mut f_zero = f;
    f_zero.counts[1] = 0;
    f_zero.proj = None;
    let got_zero = run_with_splits(&ctx, &stream, &f_zero, Some(8));
    for h in 16..32 {
        for d in 0..128 {
            assert_eq!(got_zero[h * 128 + d], 0.0, "head {h} dim {d}");
        }
    }
}

fn run_with_mode(
    ctx: &CudaContext,
    stream: &DeviceStream,
    f: &Fixture,
    splits: Option<usize>,
    score_ordered: bool,
) -> Vec<f32> {
    let (kv_heads, n_head, d) = (f.kv_heads, f.n_head(), f.d);
    let out_bytes = n_head * d * 4;
    let q = testkit::upload_f32(ctx, &f.q);
    let k_codes = testkit::upload_bytes(
        ctx,
        &f.k_codes.iter().map(|c| *c as u8).collect::<Vec<u8>>(),
    );
    let k_scales = testkit::upload_bytes(
        ctx,
        &f.k_scales
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let v_codes = testkit::upload_bytes(
        ctx,
        &f.v_codes.iter().map(|c| *c as u8).collect::<Vec<u8>>(),
    );
    let v_scales = testkit::upload_bytes(
        ctx,
        &f.v_scales
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let indices = testkit::upload_bytes(
        ctx,
        &f.indices
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let counts = testkit::upload_bytes(
        ctx,
        &f.counts
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let out = testkit::upload_filled(ctx, 0xff, out_bytes);
    let status = testkit::upload_filled(ctx, 0x00, 4);
    let proj = f.proj.as_ref().map(|rows| testkit::upload_f32(ctx, rows));
    let gate = proj
        .as_ref()
        .map(|buf| buf.range(0, n_head * 2 * d * 4).unwrap());
    let data = SparseDecodeData {
        q: q.range(0, n_head * d * 4).unwrap(),
        k_codes: k_codes.range(0, kv_heads * CELLS * d).unwrap(),
        k_scales: k_scales.range(0, kv_heads * CELLS * d / 32 * 2).unwrap(),
        v_codes: v_codes.range(0, kv_heads * CELLS * d).unwrap(),
        v_scales: v_scales.range(0, kv_heads * CELLS * d / 32 * 2).unwrap(),
        indices: indices.range(0, kv_heads * ROW * 4).unwrap(),
        counts: counts.range(0, kv_heads * 4).unwrap(),
        out: out.range(0, out_bytes).unwrap(),
        proj: gate,
        status: status.range(0, 4).unwrap(),
    };
    if let Some(s) = splits {
        let part_bytes = super::sparse_decode_part_bytes(n_head, d, s).unwrap();
        let part = testkit::upload_filled(ctx, 0xaa, part_bytes);
        if score_ordered {
            ctx.sparse_decode_split_score_ordered(
                stream,
                f.shape(),
                s,
                part.range(0, part_bytes).unwrap(),
                data,
            )
            .expect("score-ordered split decode queued");
        } else {
            ctx.sparse_decode_split(
                stream,
                f.shape(),
                s,
                part.range(0, part_bytes).unwrap(),
                data,
            )
            .expect("split decode queued");
        }
    } else if score_ordered {
        ctx.sparse_decode_score_ordered(stream, f.shape(), data)
            .expect("score-ordered decode queued");
    } else {
        ctx.sparse_decode(stream, f.shape(), data)
            .expect("decode queued");
    }
    stream.synchronize().expect("drain");
    let status_word = u32::from_ne_bytes(
        testkit::read_bytes(ctx, &status, 4)[..4]
            .try_into()
            .unwrap(),
    );
    assert_eq!(status_word, 0);
    let bytes = testkit::read_bytes(ctx, &out, out_bytes);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect()
}

#[test]
fn sparse_decode_score_ordered_matches_standard_and_oracle() {
    if !testkit::device_present("sparse_decode score-ordered parity") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    for &(kv_heads, g, d) in &[(2usize, 4usize, 128usize), (2, 16, 128), (2, 8, 256)] {
        let mut rng = Rng::new(0x3020_dec0_0000_0000 ^ (g as u64) ^ ((d as u64) << 8));
        let f = fixture_with(&mut rng, kv_heads, g, d, TOP_K);
        let oracle = f.oracle();
        for splits in [None, Some(4)] {
            let std_out = run_with_mode(&ctx, &stream, &f, splits, false);
            let ord_out = run_with_mode(&ctx, &stream, &f, splits, true);
            for (i, ((&a, &b), &w)) in std_out.iter().zip(&ord_out).zip(&oracle).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-6,
                    "kv={kv_heads} g={g} d={d} splits={splits:?} elem {i}: std={a} ord={b}"
                );
                assert!(
                    (b - w).abs() < TOLERANCE,
                    "kv={kv_heads} g={g} d={d} splits={splits:?} elem {i}: ord={b} oracle={w}"
                );
            }
        }
    }

    // Large logits (near-overflow pressure) and zero-count head must stay finite and match.
    let mut rng = Rng::new(0x3020_dec0_ffff_0003);
    let mut f_hi = fixture_with(&mut rng, 2, 8, 128, TOP_K);
    for qv in &mut f_hi.q {
        *qv *= 6.0;
    }
    f_hi.counts[1] = 0;
    let std_hi = run_with_mode(&ctx, &stream, &f_hi, None, false);
    let ord_hi = run_with_mode(&ctx, &stream, &f_hi, None, true);
    for (i, (&a, &b)) in std_hi.iter().zip(&ord_hi).enumerate() {
        assert!(b.is_finite(), "elem {i} non-finite: {b}");
        assert!(
            (a - b).abs() <= 1e-5,
            "high-logit elem {i}: std={a} ord={b}"
        );
    }
    for d in 0..(8 * 128) {
        assert_eq!(ord_hi[8 * 128 + d], 0.0);
    }

    // Exercise 3+ tiles (row = 192 -> 3 tiles of 64) to verify s_any_rescale[0] double-buffer reuse.
    let (kv3, g3, d3, cells3, row3) = (2usize, 8usize, 128usize, 256usize, 192usize);
    let n_head3 = kv3 * g3;
    let mut rng3 = Rng::new(0x3020_3711_0000_0005);
    let q3_h: Vec<f32> = (0..n_head3 * d3)
        .map(|_| (rng3.unit() * 2.0 - 1.0) as f32)
        .collect();
    let k3_c: Vec<u8> = (0..kv3 * cells3 * d3)
        .map(|_| (rng3.next_u64() & 0x7f) as u8)
        .collect();
    let k3_s: Vec<u8> = (0..kv3 * cells3 * (d3 / 32))
        .flat_map(|_| f16_bits(0.05).to_ne_bytes())
        .collect();
    let idx3_h: Vec<u8> = (0..kv3)
        .flat_map(|_| (0..row3 as u32).flat_map(|j| j.to_ne_bytes()))
        .collect();
    let cnt3_h: Vec<u8> = (0..kv3).flat_map(|_| (row3 as u32).to_ne_bytes()).collect();
    let shape3 = SparseDecodeShape {
        n_kv_head: kv3,
        n_head: n_head3,
        head_dim: d3,
        cells: cells3,
        row: row3,
        scale: SCALE,
    };
    let q3 = testkit::upload_f32(&ctx, &q3_h);
    let kc3 = testkit::upload_bytes(&ctx, &k3_c);
    let ks3 = testkit::upload_bytes(&ctx, &k3_s);
    let vc3 = testkit::upload_bytes(&ctx, &k3_c);
    let vs3 = testkit::upload_bytes(&ctx, &k3_s);
    let ix3 = testkit::upload_bytes(&ctx, &idx3_h);
    let ct3 = testkit::upload_bytes(&ctx, &cnt3_h);
    let out_std3 = testkit::upload_filled(&ctx, 0xff, shape3.q_out_bytes());
    let out_ord3 = testkit::upload_filled(&ctx, 0xff, shape3.q_out_bytes());
    let st3 = ctx.upload(&0u32.to_ne_bytes()).expect("st3");
    for (score_ordered, out_buf) in [(false, &out_std3), (true, &out_ord3)] {
        let data = SparseDecodeData {
            q: q3.range(0, shape3.q_out_bytes()).unwrap(),
            k_codes: kc3.range(0, shape3.code_bytes()).unwrap(),
            k_scales: ks3.range(0, shape3.scale_bytes()).unwrap(),
            v_codes: vc3.range(0, shape3.code_bytes()).unwrap(),
            v_scales: vs3.range(0, shape3.scale_bytes()).unwrap(),
            indices: ix3.range(0, shape3.index_bytes()).unwrap(),
            counts: ct3.range(0, shape3.count_bytes()).unwrap(),
            out: out_buf.range(0, shape3.q_out_bytes()).unwrap(),
            proj: None,
            status: st3.range(0, 4).unwrap(),
        };
        if score_ordered {
            ctx.sparse_decode_score_ordered(&stream, shape3, data)
                .unwrap();
        } else {
            ctx.sparse_decode(&stream, shape3, data).unwrap();
        }
    }
    stream.synchronize().unwrap();
    let bs = testkit::read_bytes(&ctx, &out_std3, shape3.q_out_bytes());
    let bo = testkit::read_bytes(&ctx, &out_ord3, shape3.q_out_bytes());
    for (i, (&cs, &co)) in bs
        .as_chunks::<4>()
        .0
        .iter()
        .zip(bo.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let a = f32::from_ne_bytes(cs);
        let b = f32::from_ne_bytes(co);
        assert!((a - b).abs() <= 1e-6, "3-tile elem {i}: std={a} ord={b}");
    }
}

#[test]
#[ignore]
fn sparse_decode_standard_vs_score_ordered_bench() {
    if !testkit::device_present("sparse_decode score-ordered bench") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let (kv_heads, g, d, cells, row) = (2usize, 8usize, 128usize, 4_096usize, 2_048usize);
    let n_head = kv_heads * g;
    let mut rng = Rng::new(0x3020_b34c_0000_0004);
    let q_host: Vec<f32> = (0..n_head * d)
        .map(|_| (rng.unit() * 2.0 - 1.0) as f32)
        .collect();
    let k_codes_host: Vec<u8> = (0..kv_heads * cells * d)
        .map(|_| (rng.next_u64() & 0x7f) as u8)
        .collect();
    let k_scales_host: Vec<u8> = (0..kv_heads * cells * (d / 32))
        .flat_map(|_| f16_bits(0.05).to_ne_bytes())
        .collect();
    let v_codes_host = k_codes_host.clone();
    let v_scales_host = k_scales_host.clone();
    let idx_host: Vec<u8> = (0..kv_heads)
        .flat_map(|_| (0..row as u32).flat_map(|j| j.to_ne_bytes()))
        .collect();
    let cnt_host: Vec<u8> = (0..kv_heads)
        .flat_map(|_| (row as u32).to_ne_bytes())
        .collect();

    let shape = SparseDecodeShape {
        n_kv_head: kv_heads,
        n_head,
        head_dim: d,
        cells,
        row,
        scale: SCALE,
    };
    let q = testkit::upload_f32(&ctx, &q_host);
    let k_codes = testkit::upload_bytes(&ctx, &k_codes_host);
    let k_scales = testkit::upload_bytes(&ctx, &k_scales_host);
    let v_codes = testkit::upload_bytes(&ctx, &v_codes_host);
    let v_scales = testkit::upload_bytes(&ctx, &v_scales_host);
    let indices = testkit::upload_bytes(&ctx, &idx_host);
    let counts = testkit::upload_bytes(&ctx, &cnt_host);
    let out = testkit::upload_filled(&ctx, 0, shape.q_out_bytes());
    let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");
    let make_data = || SparseDecodeData {
        q: q.range(0, shape.q_out_bytes()).unwrap(),
        k_codes: k_codes.range(0, shape.code_bytes()).unwrap(),
        k_scales: k_scales.range(0, shape.scale_bytes()).unwrap(),
        v_codes: v_codes.range(0, shape.code_bytes()).unwrap(),
        v_scales: v_scales.range(0, shape.scale_bytes()).unwrap(),
        indices: indices.range(0, shape.index_bytes()).unwrap(),
        counts: counts.range(0, shape.count_bytes()).unwrap(),
        out: out.range(0, shape.q_out_bytes()).unwrap(),
        proj: None,
        status: status.range(0, 4).unwrap(),
    };
    let warmup = 20usize;
    let iters = 200usize;
    for _ in 0..warmup {
        ctx.sparse_decode(&stream, shape, make_data()).unwrap();
    }
    stream.synchronize().unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        ctx.sparse_decode(&stream, shape, make_data()).unwrap();
    }
    stream.synchronize().unwrap();
    let std_ms = t0.elapsed().as_secs_f64() * 1_000.0 / iters as f64;

    for _ in 0..warmup {
        ctx.sparse_decode_score_ordered(&stream, shape, make_data())
            .unwrap();
    }
    stream.synchronize().unwrap();
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        ctx.sparse_decode_score_ordered(&stream, shape, make_data())
            .unwrap();
    }
    stream.synchronize().unwrap();
    let ord_ms = t1.elapsed().as_secs_f64() * 1_000.0 / iters as f64;
    eprintln!(
        "sparse_decode_bench kv={kv_heads} g={g} d={d} row={row}: standard={std_ms:.4} ms score_ordered={ord_ms:.4} ms ratio={:.3}x",
        std_ms / ord_ms.max(1e-9)
    );
}

#[test]
fn sparse_decode_score_ordered_gated_and_packed_topk_chain() {
    if !testkit::device_present("sparse_decode gated score-ordered + packed topk chain") {
        return;
    }
    use crate::kernels::cuda::resident::sparse_topk::{
        SparseTopkPackedData, SparseTopkPackedShape,
    };
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");

    // Part 1: dispatch helpers with gated `proj: Some(...)` match standard decode and f64 oracle.
    let (kv_heads, g, d) = (2usize, 8usize, 128usize);
    let n_head = kv_heads * g;
    let mut rng = Rng::new(0x3020_9a7e_0000_0006);
    let mut f = fixture_with(&mut rng, kv_heads, g, d, TOP_K);
    let mut proj_host = vec![0.0f32; n_head * 2 * d];
    for v in &mut proj_host {
        *v = rng.normal() as f32;
    }
    f.proj = Some(proj_host.clone());
    let oracle = f.oracle();
    let shape = f.shape();
    let out_bytes = shape.q_out_bytes();
    let q = testkit::upload_f32(&ctx, &f.q);
    let k_codes = testkit::upload_bytes(
        &ctx,
        &f.k_codes.iter().map(|c| *c as u8).collect::<Vec<_>>(),
    );
    let k_scales = testkit::upload_bytes(
        &ctx,
        &f.k_scales
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let v_codes = testkit::upload_bytes(
        &ctx,
        &f.v_codes.iter().map(|c| *c as u8).collect::<Vec<_>>(),
    );
    let v_scales = testkit::upload_bytes(
        &ctx,
        &f.v_scales
            .iter()
            .flat_map(|b| b.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let proj = testkit::upload_f32(&ctx, &proj_host);
    let status = ctx.upload(&0u32.to_ne_bytes()).expect("status");

    let run_dispatch = |indices_buf: &DeviceBuffer,
                        counts_buf: &DeviceBuffer,
                        splits: Option<usize>,
                        score_ordered: bool| {
        let out = testkit::upload_filled(&ctx, 0xff, out_bytes);
        status.write_at(&stream, 0, &0u32.to_ne_bytes()).unwrap();
        let data = SparseDecodeData {
            q: q.range(0, shape.q_out_bytes()).unwrap(),
            k_codes: k_codes.range(0, shape.code_bytes()).unwrap(),
            k_scales: k_scales.range(0, shape.scale_bytes()).unwrap(),
            v_codes: v_codes.range(0, shape.code_bytes()).unwrap(),
            v_scales: v_scales.range(0, shape.scale_bytes()).unwrap(),
            indices: indices_buf.range(0, shape.index_bytes()).unwrap(),
            counts: counts_buf.range(0, shape.count_bytes()).unwrap(),
            out: out.range(0, out_bytes).unwrap(),
            proj: Some(proj.range(0, n_head * 2 * d * 4).unwrap()),
            status: status.range(0, 4).unwrap(),
        };
        if let Some(s) = splits {
            let part_bytes = super::sparse_decode_part_bytes(n_head, d, s).unwrap();
            let part = testkit::upload_filled(&ctx, 0xaa, part_bytes);
            ctx.sparse_decode_split_dispatch(
                &stream,
                shape,
                s,
                part.range(0, part_bytes).unwrap(),
                data,
                score_ordered,
            )
            .expect("sparse_decode_split_dispatch");
        } else {
            ctx.sparse_decode_dispatch(&stream, shape, data, score_ordered)
                .expect("sparse_decode_dispatch");
        }
        stream.synchronize().expect("drain");
        let st = u32::from_ne_bytes(testkit::read_bytes(&ctx, &status, 4).try_into().unwrap());
        assert_eq!(st, 0);
        testkit::read_bytes(&ctx, &out, out_bytes)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_ne_bytes(c))
            .collect::<Vec<_>>()
    };

    let idx_fix = testkit::upload_bytes(
        &ctx,
        &f.indices
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    let cnt_fix = testkit::upload_bytes(
        &ctx,
        &f.counts
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>(),
    );
    for splits in [None, Some(4)] {
        let std_out = run_dispatch(&idx_fix, &cnt_fix, splits, false);
        let ord_out = run_dispatch(&idx_fix, &cnt_fix, splits, true);
        for (i, ((&a, &b), &w)) in std_out.iter().zip(&ord_out).zip(&oracle).enumerate() {
            assert!(
                (a - b).abs() <= 1e-6,
                "gated splits={splits:?} elem {i}: std={a} ord={b}"
            );
            assert!(
                (b - w).abs() < TOLERANCE,
                "gated splits={splits:?} elem {i}: ord={b} oracle={w}"
            );
        }
    }

    // Part 2: full paired chain sparse_topk_packed (descending score order) -> gated decode.
    let scores_host: Vec<f32> = (0..kv_heads * CELLS).map(|_| rng.unit() as f32).collect();
    let scores = testkit::upload_f32(&ctx, &scores_host);
    let active = ctx.upload(&(CELLS as i32).to_ne_bytes()).expect("active");
    let pkg_shape = SparseTopkPackedShape {
        n_kv_head: kv_heads,
        blocks: CELLS,
        top_k: TOP_K,
        sink: SINK,
        recent: RECENT,
    };
    let pkg_indices = testkit::upload_filled(&ctx, 0, pkg_shape.index_bytes());
    let pkg_counts = testkit::upload_filled(&ctx, 0, pkg_shape.count_bytes());
    status.write_at(&stream, 0, &0u32.to_ne_bytes()).unwrap();
    ctx.sparse_topk_packed(
        &stream,
        pkg_shape,
        SparseTopkPackedData {
            scores: scores.range(0, pkg_shape.score_bytes()).unwrap(),
            indices: pkg_indices.range(0, pkg_shape.index_bytes()).unwrap(),
            packed_keys: None,
            counts: pkg_counts.range(0, pkg_shape.count_bytes()).unwrap(),
        },
        active.range(0, 4).unwrap(),
        status.range(0, 4).unwrap(),
    )
    .expect("sparse_topk_packed launch");
    stream.synchronize().expect("topk sync");
    assert_eq!(
        u32::from_ne_bytes(testkit::read_bytes(&ctx, &status, 4).try_into().unwrap()),
        0
    );
    let mut f_pkg = f.clone_fixture();
    f_pkg.indices = testkit::read_bytes(&ctx, &pkg_indices, pkg_shape.index_bytes())
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_ne_bytes(c))
        .collect();
    f_pkg.counts = testkit::read_bytes(&ctx, &pkg_counts, pkg_shape.count_bytes())
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_ne_bytes(c))
        .collect();
    let pkg_oracle = f_pkg.oracle();
    for splits in [None, Some(4)] {
        let std_out = run_dispatch(&pkg_indices, &pkg_counts, splits, false);
        let ord_out = run_dispatch(&pkg_indices, &pkg_counts, splits, true);
        for (i, ((&a, &b), &w)) in std_out.iter().zip(&ord_out).zip(&pkg_oracle).enumerate() {
            assert!(
                (a - b).abs() <= 1e-6,
                "packed chain splits={splits:?} elem {i}: std={a} ord={b}"
            );
            assert!(
                (b - w).abs() < TOLERANCE,
                "packed chain splits={splits:?} elem {i}: ord={b} oracle={w}"
            );
        }
    }
}
