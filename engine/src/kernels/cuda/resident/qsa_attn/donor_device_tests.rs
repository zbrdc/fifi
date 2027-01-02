//! Device parity of the staged two-zone CUDA path against the landed stage-2 f64 oracle
//! (`crate::kernels::donor_zone::reference::sliding_1c_f64`). Geometry and tolerance are from
//! the design record's fixture section. All values are multiples of 1/4, so the score is exact in f32.

use crate::kernels::cuda::native::resident::qsa_attn::{QsaDonorRaw, qsa_donor_launch};
use crate::kernels::cuda::resident::qsa_attn::{QSA_DONOR_MAX_RANK, QsaDonorShape};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream, device_present};
use crate::kernels::donor_zone::reference::{Geometry, sliding_1c_f64};

const ROWS: usize = 24;
const M: usize = 3;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const GQA: usize = N_HEAD / N_KV;
const D: usize = 256;
const WINDOW: usize = 4;
const SINK: usize = 2;
const RATIO: usize = 2;
const BUDGET: usize = 12;
const SPLITS: usize = 4;
const R: usize = 6;
const LD: usize = N_HEAD * 2 * D;
const SCALE: f64 = 1.0 / 16.0;
const TOL: f32 = 2e-5;

fn shape() -> QsaDonorShape {
    QsaDonorShape {
        m: M,
        n_head: N_HEAD,
        n_kv_head: N_KV,
        ratio: RATIO,
        budget_blocks: BUDGET,
        max_splits: SPLITS,
        window: WINDOW,
        sink: SINK,
        ring_capacity: R,
        donor_rows: ROWS,
        rank: QSA_DONOR_MAX_RANK,
    }
}

/// A multiple of 1/4 in [-1/4, 1/4], exact in f32 and f64.
fn q4(i: usize) -> f32 {
    (((i % 3) as f32) - 1.0) / 4.0
}

fn floats(n: usize, f: impl Fn(usize) -> f32) -> Vec<f32> {
    (0..n).map(f).collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Dense consumer row `p` copied into its ring cell. Ascending `p` leaves the last writer of a
/// cell in place, matching the end of the chunk write for a ring of `window + m - 1` cells.
fn ring(dense: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; (SINK + R) * N_KV * D];
    for p in 0..ROWS {
        let cell = if p < SINK { p } else { SINK + (p - SINK) % R };
        let src = &dense[p * N_KV * D..(p + 1) * N_KV * D];
        out[cell * N_KV * D..(cell + 1) * N_KV * D].copy_from_slice(src);
    }
    out
}

struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
    shape: QsaDonorShape,
    q: DeviceBuffer,
    proj: DeviceBuffer,
    k_own: DeviceBuffer,
    v_own: DeviceBuffer,
    k_donor: DeviceBuffer,
    v_donor: DeviceBuffer,
    chosen: DeviceBuffer,
    pos: DeviceBuffer,
    part: DeviceBuffer,
    part_donor: DeviceBuffer,
    donor_out: DeviceBuffer,
    out: DeviceBuffer,
    status: DeviceBuffer,
}

impl Rig {
    fn new() -> Self {
        let shape = shape();
        let need = shape.bytes(4).expect("shape");
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let dense = floats(ROWS * N_KV * D, |i| q4(i + 1));
        let ring = ring(&dense);
        let q = floats(M * N_HEAD * D, |i| q4(i));
        let proj = floats(M * LD, |i| q4(i + 2));
        let chosen: Vec<i32> = (0..M * BUDGET).map(|i| (i % BUDGET) as i32).collect();
        let upload = |v: Vec<u8>| ctx.upload(&v).expect("upload");
        Self {
            q: upload(bytes(&q)),
            proj: upload(bytes(&proj)),
            k_own: upload(bytes(&ring)),
            v_own: upload(bytes(&ring)),
            k_donor: upload(bytes(&dense)),
            v_donor: upload(bytes(&dense)),
            chosen: upload(chosen.iter().flat_map(|v| v.to_le_bytes()).collect()),
            pos: upload(0i32.to_le_bytes().to_vec()),
            part: upload(vec![0u8; need.part]),
            part_donor: upload(vec![0u8; need.part]),
            donor_out: upload(vec![0u8; need.donor_out]),
            out: upload(vec![0u8; need.out]),
            status: upload(vec![0u8; 4]),
            ctx,
            stream,
            shape,
        }
    }

    fn run(&mut self, pos0: i32) -> Vec<f32> {
        self.pos = self.ctx.upload(&pos0.to_le_bytes()).expect("pos");
        self.ctx
            .launch_on(&self.stream, |raw| {
                qsa_donor_launch(
                    raw,
                    QsaDonorRaw {
                        shape: self.shape,
                        ld: LD,
                        scale: SCALE as f32,
                        cache_element: 4,
                        q: self.q.range(0, self.q.bytes()).expect("q"),
                        proj: self.proj.range(0, self.proj.bytes()).expect("proj"),
                        k_own: self.k_own.range(0, self.k_own.bytes()).expect("k_own"),
                        v_own: self.v_own.range(0, self.v_own.bytes()).expect("v_own"),
                        k_donor: self
                            .k_donor
                            .range(0, self.k_donor.bytes())
                            .expect("k_donor"),
                        v_donor: self
                            .v_donor
                            .range(0, self.v_donor.bytes())
                            .expect("v_donor"),
                        chosen: self.chosen.range(0, self.chosen.bytes()).expect("chosen"),
                        pos: Some(self.pos.range(0, 4).expect("pos")),
                        part: self.part.range(0, self.part.bytes()).expect("part"),
                        part_donor: self
                            .part_donor
                            .range(0, self.part_donor.bytes())
                            .expect("part_donor"),
                        donor_out: self
                            .donor_out
                            .range(0, self.donor_out.bytes())
                            .expect("donor_out"),
                        out: self.out.range(0, self.out.bytes()).expect("out"),
                        status: Some(self.status.range(0, 4).expect("status")),
                    },
                )
            })
            .expect("launch");
        self.stream.synchronize().expect("synchronize");
        let mut status = [0u8; 4];
        self.ctx
            .download(&self.status, &mut status)
            .expect("status");
        assert_eq!(i32::from_le_bytes(status), 0, "status bits");
        let mut out = vec![0u8; self.out.bytes()];
        self.ctx.download(&self.out, &mut out).expect("download");
        let (words, _) = out.as_chunks::<4>();
        words.iter().map(|w| f32::from_le_bytes(*w)).collect()
    }
}

/// The f64 oracle for `pos0`, gated like the device combine stage.
fn expected(pos0: usize, q: &[f32], proj: &[f32], dense: &[f32]) -> Vec<f32> {
    let g = Geometry {
        rows: ROWS,
        hq: N_HEAD,
        d: D,
        gqa: GQA,
        scale: SCALE,
        window: WINDOW,
        sink: SINK,
    };
    let mut full_q = vec![0.0f64; ROWS * N_HEAD * D];
    full_q[pos0 * N_HEAD * D..(pos0 + M) * N_HEAD * D]
        .copy_from_slice(&q.iter().map(|v| *v as f64).collect::<Vec<_>>());
    let k: Vec<f64> = dense.iter().map(|v| *v as f64).collect();
    let out = sliding_1c_f64(&full_q, &k, &k, &k, &k, &g, None);
    let mut gated = vec![0.0f32; M * N_HEAD * D];
    for t in 0..M {
        for h in 0..N_HEAD {
            for d in 0..D {
                let value = out[(pos0 + t) * N_HEAD * D + h * D + d] as f32;
                let gate = proj[t * LD + h * 2 * D + D + d];
                gated[t * N_HEAD * D + h * D + d] = value / (1.0 + (-gate).exp());
            }
        }
    }
    gated
}

fn assert_parity(pos0: usize) {
    let mut rig = Rig::new();
    let device = rig.run(pos0 as i32);
    let q = floats(M * N_HEAD * D, |i| q4(i));
    let proj = floats(M * LD, |i| q4(i + 2));
    let dense = floats(ROWS * N_KV * D, |i| q4(i + 1));
    let oracle = expected(pos0, &q, &proj, &dense);
    let worst = device
        .iter()
        .zip(&oracle)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst <= TOL,
        "pos0={pos0}: worst error {worst} exceeds {TOL}"
    );
}

#[test]
fn donor_device_matches_the_f64_oracle_below_window_plus_sink() {
    if !device_present("donor_device_matches_the_f64_oracle_below_window_plus_sink") {
        return;
    }
    assert_parity(0);
}

#[test]
fn donor_device_matches_the_f64_oracle_across_a_ring_wrap() {
    if !device_present("donor_device_matches_the_f64_oracle_across_a_ring_wrap") {
        return;
    }
    assert_parity(12);
}
