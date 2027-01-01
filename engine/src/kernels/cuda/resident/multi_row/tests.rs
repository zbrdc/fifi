//! Device tests of the many-rows entries at the Qwen3.6 geometry. N rows in one launch carry the
//! bytes of N launches of one row. This covers the conv, the delta recurrence, the attention
//! preparation, the KV8 append and the KV8 decode attention. A host without a device skips them.
//! The device suite runs with `--test-threads=1`.
//!
//! Every comparison is on bytes. The single-row run is the existing entry of the same name on the
//! row's own inputs. The many-rows run is one launch over all rows. Both runs initialize from
//! copies of the same bytes. The timing test prints the kernel time at 1, 4 and 8 rows.

use super::{
    Append16MultiCall, AppendMultiCall, ConvMultiCall, DecodeGemmaMultiCall, DecodeMultiCall,
    DeltaMultiCall, KvRow, PrepMultiCall,
};
use crate::family::step::loop_step::step::short_direct_q8_split_limit;
use crate::kernels::cuda::resident::attn_decode::{AttnDecodeCall, AttnShape, AttnSpan, AttnSplit};
use crate::kernels::cuda::resident::attn_decode_gemma::{
    AttnDecodeGemmaCall, AttnDecodeGemmaSplit,
};
use crate::kernels::cuda::resident::attn_decode_q8::{
    AttnDecodeQ8Call, AttnQ8Shape, attn_q8_part_bytes,
};
use crate::kernels::cuda::resident::attn_prep::{
    AttnPrepRowsCall, AttnPrepShape, RopeParams, SlotMode,
};
use crate::kernels::cuda::resident::gdn_conv::{ConvCall, ConvShape};
use crate::kernels::cuda::resident::gdn_delta::{DeltaCall, DeltaShape, DeltaWeights, GDN_EPS};
use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;
use crate::kernels::cuda::resident::step_params::StepParams;
use crate::kernels::cuda::testkit::{self, Rng};
use crate::kernels::cuda::{CapturePlan, CudaContext, DeviceBuffer, DeviceStream};

struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
}

impl Rig {
    fn new() -> Self {
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        Self { ctx, stream }
    }

    fn up(&self, values: &[f32]) -> DeviceBuffer {
        testkit::upload_f32(&self.ctx, values)
    }

    fn up_bytes(&self, bytes: &[u8]) -> DeviceBuffer {
        self.ctx.upload(bytes).expect("upload")
    }

    fn filled(&self, byte: u8, len: usize) -> DeviceBuffer {
        testkit::upload_filled(&self.ctx, byte, len)
    }

    fn read(&self, buffer: &DeviceBuffer, len: usize) -> Vec<u8> {
        self.stream.synchronize().expect("drain");
        testkit::read_bytes(&self.ctx, buffer, len)
    }
}

fn normal(rng: &mut Rng, n: usize, sd: f64) -> Vec<f32> {
    (0..n).map(|_| (rng.normal() * sd) as f32).collect()
}

const SENTINEL: u8 = 0xa7;

// ---- conv ------------------------------------------------------------------------------------

const CH: usize = 8192;
const CONV_LD: usize = CH + 64;

fn conv_case(rig: &Rig, n: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let proj = normal(&mut rng, n * CONV_LD, 1.5);
    let w = normal(&mut rng, CH * 4, 0.7);
    let states: Vec<Vec<f32>> = (0..n).map(|_| normal(&mut rng, 3 * CH, 1.0)).collect();
    let proj_buf = rig.up(&proj);
    let w_buf = rig.up(&w);

    let many_states: Vec<DeviceBuffer> = states.iter().map(|s| rig.up(s)).collect();
    let ranges: Vec<_> = many_states
        .iter()
        .map(|b| b.range(0, 3 * CH * 4).unwrap())
        .collect();
    let table = rig.ctx.state_rows(&ranges).expect("table");
    let many_out = rig.filled(SENTINEL, n * CH * 4);
    rig.ctx
        .gdn_conv_multi(
            &rig.stream,
            ConvMultiCall {
                shape: ConvShape {
                    m: n,
                    channels: CH,
                    ld: CONV_LD,
                },
                proj: proj_buf.range(0, ((n - 1) * CONV_LD + CH) * 4).unwrap(),
                weights: w_buf.range(0, CH * 16).unwrap(),
                states: &table,
                out: many_out.range(0, n * CH * 4).unwrap(),
            },
        )
        .expect("many rows");
    let many = rig.read(&many_out, n * CH * 4);

    for r in 0..n {
        let state = rig.up(&states[r]);
        let out = rig.filled(SENTINEL, CH * 4);
        rig.ctx
            .gdn_conv(
                &rig.stream,
                ConvCall {
                    shape: ConvShape {
                        m: 1,
                        channels: CH,
                        ld: CONV_LD,
                    },
                    proj: proj_buf.range(r * CONV_LD * 4, CH * 4).unwrap(),
                    weights: w_buf.range(0, CH * 16).unwrap(),
                    state: state.range(0, 3 * CH * 4).unwrap(),
                    out: out.range(0, CH * 4).unwrap(),
                },
            )
            .expect("single row");
        assert_eq!(
            rig.read(&out, CH * 4),
            many[r * CH * 4..(r + 1) * CH * 4],
            "conv out, n={n} row {r}"
        );
        assert_eq!(
            rig.read(&state, 3 * CH * 4),
            rig.read(&many_states[r], 3 * CH * 4),
            "conv state, n={n} row {r}"
        );
    }
}

#[test]
fn conv_rows_in_one_launch_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("gdn_conv_multi against single-row calls") {
        return;
    }
    let rig = Rig::new();
    for n in [1usize, 2, 5, 8, 33] {
        conv_case(&rig, n, 0x6d52_0100 + n as u64);
    }
}

// ---- delta -----------------------------------------------------------------------------------

const NK: usize = 16;
const NV: usize = 32;
const DELTA_CONV_LD: usize = (2 * NK + NV) * 128;
const DELTA_LD: usize = 4096 + 64 + 32;
const STATE_FLOATS: usize = NV * 128 * 128;

fn delta_conv_ld(nk: usize, nv: usize) -> usize {
    (2 * nk + nv) * 128
}

fn delta_ld(nv: usize) -> usize {
    nv * 128 + 2 * nv
}

fn delta_shape(m: usize) -> DeltaShape {
    delta_shape_geom(NK, NV, m)
}

fn delta_shape_geom(nk: usize, nv: usize, m: usize) -> DeltaShape {
    DeltaShape {
        m,
        n_k_heads: nk,
        n_v_heads: nv,
        conv_ld: delta_conv_ld(nk, nv),
        ld: delta_ld(nv),
        z_off: 0,
        beta_off: nv * 128,
        alpha_off: nv * 128 + nv,
    }
}

fn delta_case_geom(rig: &Rig, nk: usize, nv: usize, n: usize, seed: u64, verify_capture: bool) {
    let mut rng = Rng::new(seed);
    let conv_ld = delta_conv_ld(nk, nv);
    let ld = delta_ld(nv);
    let state_floats = nv * 128 * 128;
    let conv = normal(&mut rng, n * conv_ld, 1.0);
    let proj = normal(&mut rng, n * ld, 1.0);
    let a: Vec<f32> = (0..nv).map(|_| -(rng.unit() as f32) - 0.1).collect();
    let dt_bias = normal(&mut rng, nv, 0.5);
    let norm_w = normal(&mut rng, 128, 0.3)
        .iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let states: Vec<Vec<f32>> = (0..n)
        .map(|_| normal(&mut rng, state_floats, 0.2))
        .collect();
    let (conv_b, proj_b) = (rig.up(&conv), rig.up(&proj));
    let (a_b, dt_b, nw_b) = (rig.up(&a), rig.up(&dt_bias), rig.up(&norm_w));
    let weights = || DeltaWeights {
        a: a_b.range(0, nv * 4).unwrap(),
        dt_bias: dt_b.range(0, nv * 4).unwrap(),
        norm_w: nw_b.range(0, 128 * 4).unwrap(),
    };
    let state_bytes = state_floats * 4;
    let out_row = nv * 128 * 4;

    let many_states: Vec<DeviceBuffer> = states.iter().map(|s| rig.up(s)).collect();
    let ranges: Vec<_> = many_states
        .iter()
        .map(|b| b.range(0, state_bytes).unwrap())
        .collect();
    let table = rig.ctx.state_rows(&ranges).expect("table");
    let many_out = rig.filled(SENTINEL, n * out_row);
    let shape = delta_shape_geom(nk, nv, n);
    let run_multi = |tbl: &super::StateRows<'_>, out_buf: &DeviceBuffer| {
        rig.ctx.gdn_delta_multi(
            &rig.stream,
            DeltaMultiCall {
                shape,
                eps: GDN_EPS,
                conv: conv_b.range(0, n * conv_ld * 4).unwrap(),
                proj: proj_b.range(0, n * ld * 4).unwrap(),
                weights: weights(),
                states: tbl,
                out: out_buf.range(0, n * out_row).unwrap(),
            },
        )
    };
    run_multi(&table, &many_out).expect("many rows");
    let many = rig.read(&many_out, n * out_row);

    if verify_capture {
        let cap_states: Vec<DeviceBuffer> = states.iter().map(|s| rig.up(s)).collect();
        let cap_ranges: Vec<_> = cap_states
            .iter()
            .map(|b| b.range(0, state_bytes).unwrap())
            .collect();
        let cap_table = rig.ctx.state_rows(&cap_ranges).expect("cap table");
        let cap_out = rig.filled(SENTINEL, n * out_row);
        let (graph, ()) = rig
            .ctx
            .capture(
                &rig.stream,
                CapturePlan {
                    pins: &[],
                    holds: Vec::new(),
                },
                || run_multi(&cap_table, &cap_out),
            )
            .expect("capture gdn_delta_multi");
        assert_eq!(graph.nodes(), 1, "one multi-row delta kernel node");
        graph.launch(&rig.stream).expect("replay gdn_delta_multi");
        assert_eq!(rig.read(&cap_out, n * out_row), many, "capture multi out");
        for r in 0..n {
            assert_eq!(
                rig.read(&cap_states[r], state_bytes),
                rig.read(&many_states[r], state_bytes),
                "capture multi state row {r}"
            );
        }
    }

    for r in 0..n {
        let state = rig.up(&states[r]);
        let out = rig.filled(SENTINEL, out_row);
        rig.ctx
            .gdn_delta(
                &rig.stream,
                DeltaCall {
                    shape: delta_shape_geom(nk, nv, 1),
                    eps: GDN_EPS,
                    conv: conv_b.range(r * conv_ld * 4, conv_ld * 4).unwrap(),
                    proj: proj_b.range(r * ld * 4, ld * 4).unwrap(),
                    weights: weights(),
                    state: state.range(0, state_bytes).unwrap(),
                    out: out.range(0, out_row).unwrap(),
                },
            )
            .expect("single row");
        assert_eq!(
            rig.read(&out, out_row),
            many[r * out_row..(r + 1) * out_row],
            "delta out, nk={nk} nv={nv} n={n} row {r}"
        );
        assert_eq!(
            rig.read(&state, state_bytes),
            rig.read(&many_states[r], state_bytes),
            "delta state, nk={nk} nv={nv} n={n} row {r}"
        );
    }
}

#[test]
fn delta_rows_in_one_launch_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("gdn_delta_multi against single-row calls") {
        return;
    }
    let rig = Rig::new();
    for n in [1usize, 2, 5, 8, 9, 16] {
        delta_case_geom(&rig, NK, NV, n, 0x6d52_0200 + n as u64, false);
    }
}

#[test]
fn delta_flash_next_48v_multi_rows_and_capture_match_single_row() {
    if !testkit::device_present("delta_flash_next_48v_multi_rows_and_capture_match_single_row") {
        return;
    }
    let rig = Rig::new();
    for n in [1usize, 4, 8, 16] {
        delta_case_geom(&rig, 16, 48, n, 0x6d52_4800 + n as u64, n == 4);
    }
}

// ---- attention: prep, append, decode ---------------------------------------------------------

const N_HEAD: usize = 16;
const N_KV: usize = 2;
const D: usize = 256;
/// Plane cells per row. The count passes the 2048 edge of the short direct rule, so one chain
/// case holds rows on both sides of every bucket edge. A multiple of the 64-key tile.
const CELLS: usize = 2112;
const ATTN_LD: usize = (N_HEAD * 2 + N_KV * 2) * D;
const CODE_BYTES: usize = N_KV * CELLS * D;
const SCALE_BYTES: usize = N_KV * CELLS * (D / 32) * 2;
const STEP_BYTES: usize = 32;
const ROPE: RopeParams = RopeParams {
    eps: 1.0e-6,
    rope_base: 1.0e7,
};

/// One row's planes and step block as bytes, shared by the two runs.
struct RowBytes {
    k_codes: Vec<u8>,
    k_scales: Vec<u8>,
    v_codes: Vec<u8>,
    v_scales: Vec<u8>,
    step: Vec<u8>,
}

fn codes(rng: &mut Rng) -> Vec<u8> {
    (0..CODE_BYTES)
        .map(|_| (rng.below(255) as i32 - 127) as i8 as u8)
        .collect()
}

fn scales(rng: &mut Rng) -> Vec<u8> {
    (0..SCALE_BYTES / 2)
        .flat_map(|_| testkit::f16_bits(0.004 + 0.03 * rng.unit() as f32).to_le_bytes())
        .collect()
}

/// A row whose planes hold random codes and scales everywhere and whose step block has `pos`
/// (and `kv_len = pos + 1`), or the words `(pos, kv_len)` given.
fn row_bytes(rng: &mut Rng, pos: i32, kv_len: i32) -> RowBytes {
    let mut step = StepParams::new(1, pos.max(0))
        .expect("step")
        .to_bytes()
        .to_vec();
    step[4..8].copy_from_slice(&pos.to_le_bytes());
    step[8..12].copy_from_slice(&kv_len.to_le_bytes());
    RowBytes {
        k_codes: codes(rng),
        k_scales: scales(rng),
        v_codes: codes(rng),
        v_scales: scales(rng),
        step,
    }
}

struct RowBuffers {
    k_codes: DeviceBuffer,
    k_scales: DeviceBuffer,
    v_codes: DeviceBuffer,
    v_scales: DeviceBuffer,
    step: DeviceBuffer,
}

fn upload_row(rig: &Rig, row: &RowBytes) -> RowBuffers {
    RowBuffers {
        k_codes: rig.up_bytes(&row.k_codes),
        k_scales: rig.up_bytes(&row.k_scales),
        v_codes: rig.up_bytes(&row.v_codes),
        v_scales: rig.up_bytes(&row.v_scales),
        step: rig.up_bytes(&row.step),
    }
}

fn kv_row(buffers: &RowBuffers) -> KvRow<'_> {
    KvRow {
        k_codes: buffers.k_codes.range(0, CODE_BYTES).unwrap(),
        k_scales: buffers.k_scales.range(0, SCALE_BYTES).unwrap(),
        v_codes: buffers.v_codes.range(0, CODE_BYTES).unwrap(),
        v_scales: buffers.v_scales.range(0, SCALE_BYTES).unwrap(),
        step: buffers.step.range(0, STEP_BYTES).unwrap(),
        cells: CELLS,
    }
}

fn kv_shape(rows: usize) -> Kv8Shape {
    Kv8Shape::linear(rows, N_KV, D, CELLS, Kv8CodeScale::StoredHalf)
}

fn decode_shape(m: usize) -> AttnQ8Shape {
    AttnQ8Shape {
        m,
        n_head: N_HEAD,
        n_kv_head: N_KV,
        head_dim: D,
        cells: CELLS,
        ld: ATTN_LD,
    }
}

fn assert_rows_equal(rig: &Rig, many: &[RowBuffers], single: &[RowBuffers], label: &str) {
    for (r, (a, b)) in many.iter().zip(single).enumerate() {
        for (name, x, y, len) in [
            ("k_codes", &a.k_codes, &b.k_codes, CODE_BYTES),
            ("k_scales", &a.k_scales, &b.k_scales, SCALE_BYTES),
            ("v_codes", &a.v_codes, &b.v_codes, CODE_BYTES),
            ("v_scales", &a.v_scales, &b.v_scales, SCALE_BYTES),
            ("step", &a.step, &b.step, STEP_BYTES),
        ] {
            assert_eq!(
                rig.read(x, len),
                rig.read(y, len),
                "{label}: {name}, row {r}"
            );
        }
    }
}

/// The carrier of one chain case: the plain Int8G32 planes, a Hadamard seed, or the plain
/// planes under the single-row decode's short rule.
#[derive(Clone, Copy)]
enum Form {
    Plain,
    Hadamard(u64),
    Short,
}

/// prep, append and decode of `positions.len()` rows, in one launch each against row by row.
fn chain_case(rig: &Rig, positions: &[i32], seed: u64) {
    chain_case_form(rig, positions, seed, Form::Plain);
}

/// `chain_case` with a Hadamard carrier. The single rows run the fused entries of the seed
/// (`kv8_append_hadamard`, `attn_decode_q8_hadamard`). The many rows run the Hadamard entries of
/// the multi launches. Every compared byte is the same.
fn chain_case_with(rig: &Rig, positions: &[i32], seed: u64, sign: Option<u64>) {
    chain_case_form(
        rig,
        positions,
        seed,
        sign.map_or(Form::Plain, Form::Hadamard),
    );
}

/// `chain_case` over one carrier. `Form::Short` is the step's short direct rule. The many rows
/// take the short entry of the multi launch. Each single row takes the launch of its own position
/// bucket: `attn_decode_q8_with_q8` with the split limit of that bucket.
fn chain_case_form(rig: &Rig, positions: &[i32], seed: u64, form: Form) {
    let sign = match form {
        Form::Hadamard(s) => Some(s),
        _ => None,
    };
    let n = positions.len();
    let mut rng = Rng::new(seed);
    let rows: Vec<RowBytes> = positions
        .iter()
        .map(|&p| row_bytes(&mut rng, p, p + 1))
        .collect();
    let proj = normal(&mut rng, n * ATTN_LD, 1.0);
    let q_norm = normal(&mut rng, D, 0.2)
        .iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let k_norm = normal(&mut rng, D, 0.2)
        .iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let (proj_b, qn_b, kn_b) = (rig.up(&proj), rig.up(&q_norm), rig.up(&k_norm));
    let proj_bytes = ((n - 1) * ATTN_LD + ATTN_LD) * 4;
    let q_row = N_HEAD * D * 4;
    let kv_row_bytes = N_KV * D * 4;
    let split = AttnSplit::Q8;
    let part_bytes = attn_q8_part_bytes(n, N_KV, D, split.max_splits).unwrap();

    // Many rows.
    let many: Vec<RowBuffers> = rows.iter().map(|r| upload_row(rig, r)).collect();
    let table = rig
        .ctx
        .kv_rows(&many.iter().map(kv_row).collect::<Vec<_>>())
        .expect("kv table");
    let (q_m, k_m, v_m) = (
        rig.filled(SENTINEL, n * q_row),
        rig.filled(SENTINEL, n * kv_row_bytes),
        rig.filled(SENTINEL, n * kv_row_bytes),
    );
    let (part_m, out_m) = (
        rig.filled(SENTINEL, part_bytes),
        rig.filled(SENTINEL, n * q_row),
    );
    rig.ctx
        .attn_prep_multi(
            &rig.stream,
            PrepMultiCall {
                n_head: N_HEAD,
                n_kv_head: N_KV,
                head_dim: D,
                n_rot: 64,
                ld: ATTN_LD,
                rope: ROPE,
                proj: proj_b.range(0, proj_bytes).unwrap(),
                norms: Some((qn_b.range(0, D * 4).unwrap(), kn_b.range(0, D * 4).unwrap())),
                k_rows: k_m.range(0, n * kv_row_bytes).unwrap(),
                v_rows: v_m.range(0, n * kv_row_bytes).unwrap(),
                q: q_m.range(0, n * q_row).unwrap(),
                ring: 0,
                rows: &table,
                inv_freq: None,
            },
        )
        .expect("prep many");
    let append_many = AppendMultiCall {
        shape: kv_shape(n),
        k: k_m.range(0, n * kv_row_bytes).unwrap(),
        v: v_m.range(0, n * kv_row_bytes).unwrap(),
        rows: &table,
    };
    match sign {
        Some(s) => rig
            .ctx
            .kv8_append_multi_hadamard(&rig.stream, append_many, s)
            .expect("append many"),
        None => rig
            .ctx
            .kv8_append_multi(&rig.stream, append_many)
            .expect("append many"),
    }
    let decode_many = DecodeMultiCall {
        shape: decode_shape(n),
        span: AttnSpan::FULL,
        split,
        scale: 1.0 / 16.0,
        q: q_m.range(0, n * q_row).unwrap(),
        proj: Some(proj_b.range(0, proj_bytes).unwrap()),
        rows: &table,
        part: part_m.range(0, part_bytes).unwrap(),
        out: out_m.range(0, n * q_row).unwrap(),
    };
    match form {
        Form::Hadamard(s) => rig
            .ctx
            .attn_decode_q8_multi_hadamard(&rig.stream, decode_many, s)
            .expect("decode many"),
        Form::Short => rig
            .ctx
            .attn_decode_q8_multi_short(&rig.stream, decode_many)
            .expect("decode many"),
        Form::Plain => rig
            .ctx
            .attn_decode_q8_multi(&rig.stream, decode_many)
            .expect("decode many"),
    }
    let (q_many, k_many, v_many, out_many) = (
        rig.read(&q_m, n * q_row),
        rig.read(&k_m, n * kv_row_bytes),
        rig.read(&v_m, n * kv_row_bytes),
        rig.read(&out_m, n * q_row),
    );
    // The step's window re-quantizes the rows' f32 output for its o-projection; the single-row
    // decode reads the packed q8 output the kernel writes. The rows' output is the bytes of the
    // single-row launches for the o-projection only if both q8 outputs agree too.
    let width = N_HEAD * D;
    let q8_row_bytes = q8_1_bytes(width, 1).unwrap();
    let q8_many = match form {
        Form::Short => {
            let buf = rig.filled(SENTINEL, q8_1_bytes(width, n).unwrap());
            for start in (0..n).step_by(64) {
                let count = (n - start).min(64);
                rig.ctx
                    .quantize_q8_1(
                        &rig.stream,
                        crate::kernels::cuda::resident::quantize_q8_1::QuantizeCall {
                            x: out_m.range(start * q_row, count * q_row).unwrap(),
                            y: buf
                                .range(start * q8_row_bytes, count * q8_row_bytes)
                                .unwrap(),
                            k: width,
                            ncols: count,
                        },
                    )
                    .expect("quantize rows");
            }
            Some(rig.read(&buf, n * q8_row_bytes))
        }
        _ => None,
    };

    // The same rows, one at a time, on copies of the same bytes.
    let single: Vec<RowBuffers> = rows.iter().map(|r| upload_row(rig, r)).collect();
    for (r, row) in single.iter().enumerate() {
        let (q, k, v) = (
            rig.filled(SENTINEL, q_row),
            rig.filled(SENTINEL, kv_row_bytes),
            rig.filled(SENTINEL, kv_row_bytes),
        );
        // The split limit of this row's own single-row launch: the base limit, or under the
        // short rule the limit of its position bucket.
        let row_split = match form {
            Form::Short => AttnSplit {
                max_splits: short_direct_q8_split_limit(positions[r] as usize, split.max_splits),
                min_keys: split.min_keys,
            },
            _ => split,
        };
        let part_bytes_1 = attn_q8_part_bytes(1, N_KV, D, row_split.max_splits).unwrap();
        let (part, out) = (
            rig.filled(SENTINEL, part_bytes_1),
            rig.filled(SENTINEL, q_row),
        );
        // The packed q8 output the single-row short kernel requires.
        let out_q8 = rig.filled(SENTINEL, q8_1_bytes(N_HEAD * D, 1).unwrap());
        let proj_row = proj_b.range(r * ATTN_LD * 4, ATTN_LD * 4).unwrap();
        rig.ctx
            .attn_prep_rows(
                &rig.stream,
                AttnPrepRowsCall {
                    shape: AttnPrepShape {
                        m: 1,
                        n_head: N_HEAD,
                        n_kv_head: N_KV,
                        head_dim: D,
                        n_rot: 64,
                        has_gate: true,
                        slot: SlotMode::Position,
                        rows: CELLS,
                        ld: ATTN_LD,
                    },
                    rope: ROPE,
                    // The host's advisory position: the refusal under test is the kernel's.
                    admit_pos: 0,
                    proj: proj_row,
                    norms: Some((qn_b.range(0, D * 4).unwrap(), kn_b.range(0, D * 4).unwrap())),
                    k_rows: k.range(0, kv_row_bytes).unwrap(),
                    v_rows: v.range(0, kv_row_bytes).unwrap(),
                    q: q.range(0, q_row).unwrap(),
                    pos: row.step.range(4, 4).unwrap(),
                    status: row.step.range(16, 4).unwrap(),
                    inv_freq: None,
                },
            )
            .expect("prep single");
        let append_single = Kv8Data {
            k: k.range(0, kv_row_bytes).unwrap(),
            v: v.range(0, kv_row_bytes).unwrap(),
            k_codes: row.k_codes.range(0, CODE_BYTES).unwrap(),
            k_scales: row.k_scales.range(0, SCALE_BYTES).unwrap(),
            v_codes: row.v_codes.range(0, CODE_BYTES).unwrap(),
            v_scales: row.v_scales.range(0, SCALE_BYTES).unwrap(),
        };
        let (pos, status) = (
            row.step.range(4, 4).unwrap(),
            row.step.range(16, 4).unwrap(),
        );
        match sign {
            Some(s) => rig
                .ctx
                .kv8_append_hadamard(&rig.stream, kv_shape(1), append_single, pos, status, s)
                .expect("append single"),
            None => rig
                .ctx
                .kv8_append(&rig.stream, kv_shape(1), append_single, pos, status)
                .expect("append single"),
        }
        let decode_single = AttnDecodeQ8Call {
            shape: decode_shape(1),
            span: AttnSpan::FULL,
            split: row_split,
            scale: 1.0 / 16.0,
            q: q.range(0, q_row).unwrap(),
            proj: Some(proj_b.range(r * ATTN_LD * 4, ATTN_LD * 4).unwrap()),
            k_codes: row.k_codes.range(0, CODE_BYTES).unwrap(),
            k_scales: row.k_scales.range(0, SCALE_BYTES).unwrap(),
            v_codes: row.v_codes.range(0, CODE_BYTES).unwrap(),
            v_scales: row.v_scales.range(0, SCALE_BYTES).unwrap(),
            kv_len: row.step.range(8, 4).unwrap(),
            part: part.range(0, part_bytes_1).unwrap(),
            out: out.range(0, q_row).unwrap(),
        };
        match form {
            Form::Hadamard(s) => rig
                .ctx
                .attn_decode_q8_hadamard(&rig.stream, decode_single, s)
                .expect("decode single"),
            // `rotary_row_q8` of a step whose o-projection reads the packed q8 output.
            Form::Short => rig
                .ctx
                .attn_decode_q8_with_q8(
                    &rig.stream,
                    decode_single,
                    Some(out_q8.range(0, q8_1_bytes(N_HEAD * D, 1).unwrap()).unwrap()),
                    None,
                    None,
                )
                .expect("decode single"),
            Form::Plain => rig
                .ctx
                .attn_decode_q8(&rig.stream, decode_single)
                .expect("decode single"),
        }
        assert_eq!(
            rig.read(&q, q_row),
            q_many[r * q_row..(r + 1) * q_row],
            "q, row {r}"
        );
        assert_eq!(
            rig.read(&k, kv_row_bytes),
            k_many[r * kv_row_bytes..(r + 1) * kv_row_bytes],
            "k rows, row {r}"
        );
        assert_eq!(
            rig.read(&v, kv_row_bytes),
            v_many[r * kv_row_bytes..(r + 1) * kv_row_bytes],
            "v rows, row {r}"
        );
        assert_eq!(
            rig.read(&out, q_row),
            out_many[r * q_row..(r + 1) * q_row],
            "attention out, row {r}"
        );
        // A refused row writes its NaN and returns before the q8 store, so it has no q8 output.
        let refused = positions[r] < 0 || positions[r] as usize + 1 > CELLS;
        if let (Some(q8_rows), false) = (&q8_many, refused) {
            assert_eq!(
                rig.read(&out_q8, q8_row_bytes),
                q8_rows[r * q8_row_bytes..(r + 1) * q8_row_bytes],
                "packed q8 output, row {r}"
            );
        }
    }
    assert_rows_equal(rig, &many, &single, "planes and step words");
}

#[test]
fn attention_rows_in_one_launch_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("attention many rows against single-row calls") {
        return;
    }
    let rig = Rig::new();
    chain_case(&rig, &[40], 0x6d52_0301);
    chain_case(&rig, &[0, 1, 63, 64], 0x6d52_0302);
    chain_case(&rig, &[5, 100, 129, 191, 0, 63, 64, 150], 0x6d52_0303);
    // Every row at a different length, so the split plan differs per row.
    chain_case(
        &rig,
        &(0..32).map(|r| r * 5 + 1).collect::<Vec<_>>(),
        0x6d52_0304,
    );
}

#[test]
fn a_refused_row_is_refused_alone() {
    if !testkit::device_present("a refused row among valid rows") {
        return;
    }
    let rig = Rig::new();
    // Row 1 is past the last cell: its q row is NaN, it writes nothing and its status word gets
    // mask 4, as a single-row launch; the rows around it carry their own bytes. The chain compares
    // every byte against the single-row runs, which refuse the same row the same way.
    chain_case(&rig, &[10, CELLS as i32, 77, -1, 191], 0x6d52_0305);
}

/// The Hadamard carrier: the multi launches with a seed carry the bytes of the fused single-row
/// entries of the same seed (#504). Seed 0 is the identity sign pattern. The other seeds vary it.
#[test]
fn hadamard_rows_in_one_launch_are_the_bytes_of_single_row_fused_launches() {
    if !testkit::device_present("Hadamard many rows against single-row fused calls") {
        return;
    }
    let rig = Rig::new();
    for (positions, seed, sign) in [
        (vec![40], 0x6d52_0311, 0u64),
        (vec![0, 1, 63, 64], 0x6d52_0312, 0x9e37_79b9_7f4a_7c15),
        (
            (0..16).map(|r| r * 11 + 1).collect::<Vec<_>>(),
            0x6d52_0313,
            0xdead_beef_c0ff_ee01,
        ),
    ] {
        chain_case_with(&rig, &positions, seed, Some(sign));
    }
}

/// The short direct rule of the step (#504). With the rule on, a row with a position word below
/// 256 is the bytes
/// of its own single-row `attn_decode_q8_with_q8` launch. That launch has one split and takes the
/// short kernel. The rows of one launch sit at different positions, as the pooled window's do.
#[test]
fn short_rows_in_one_launch_are_the_bytes_of_single_row_short_launches() {
    if !testkit::device_present("short-rule many rows against single-row short launches") {
        return;
    }
    let rig = Rig::new();
    chain_case_form(&rig, &[40], 0x6d52_0321, Form::Short);
    chain_case_form(&rig, &[0, 1, 63, 100, 191], 0x6d52_0322, Form::Short);
    chain_case_form(&rig, &[191, 0, 64, 1, 190, 65], 0x6d52_0323, Form::Short);
    // A refused row among short rows is refused the same way on its own.
    chain_case_form(
        &rig,
        &[10, CELLS as i32, 77, -1, 100],
        0x6d52_0324,
        Form::Short,
    );
    // Rows on both sides of every bucket edge in one launch: the short kernel writes the
    // rows below 256, the split kernels the others, each with its own bucket's limit.
    chain_case_form(
        &rig,
        &[100, 255, 256, 300, 511, 512, 700, 2047, 2048, 2100],
        0x6d52_0325,
        Form::Short,
    );
    chain_case_form(
        &rig,
        &[2048, 255, 2111, 256, 511, -1, 2047, 0],
        0x6d52_0326,
        Form::Short,
    );
}

/// The device rule of the rows split limit is the host rule of `decode_row_splits`: the HOST
/// twin of `row_split_limit` agrees with `short_direct_q8_split_limit` at every bucket edge.
#[test]
fn row_split_limit_pins_the_host_rule() {
    use crate::kernels::cuda::native::resident::multi_row::attn_decode_q8_row_split_limit;
    let base = AttnSplit::Q8.max_splits as i32;
    for pos in [
        0i32, 1, 100, 255, 256, 257, 300, 511, 512, 513, 2047, 2048, 2049, 4096,
    ] {
        let expect = short_direct_q8_split_limit(pos as usize, base as usize);
        assert_eq!(
            attn_decode_q8_row_split_limit(pos, base) as usize,
            expect,
            "pos {pos}, base {base}"
        );
    }
    // A base limit below a bucket keeps the base: the eligibility refuses such a step.
    for (pos, small) in [
        (255i32, 0i32),
        (300, 8),
        (300, 16),
        (1500, 24),
        (4096, 0),
        (4096, 82),
    ] {
        let expect = short_direct_q8_split_limit(pos as usize, small as usize);
        assert_eq!(
            attn_decode_q8_row_split_limit(pos, small) as usize,
            expect,
            "pos {pos}, base {small}"
        );
    }
}

/// The decode alone with a window and a ring, `kv_len` words chosen directly.
#[test]
fn decode_rows_with_a_window_and_a_ring_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("decode many rows with window and ring") {
        return;
    }
    let rig = Rig::new();
    let kv_lens = [
        1, 30, 99, 100, 101, 149, 150, 190, 2, 63, 64, 65, 129, 191, 31, 128,
    ];
    let n = kv_lens.len();
    let mut rng = Rng::new(0x6d52_0306);
    let rows: Vec<RowBytes> = kv_lens
        .iter()
        .map(|&len| row_bytes(&mut rng, len - 1, len))
        .collect();
    let q = normal(&mut rng, n * N_HEAD * D, 1.0);
    let q_b = rig.up(&q);
    let q_row = N_HEAD * D * 4;
    let split = AttnSplit::Q8;
    for span in [
        AttnSpan::FULL,
        AttnSpan {
            window: 100,
            ring: 150,
        },
        AttnSpan {
            window: 64,
            ring: 0,
        },
    ] {
        let kv_len_ok = |len: i32| span.ring == 0 || len >= 1;
        assert!(kv_lens.iter().all(|&len| kv_len_ok(len)));
        let many: Vec<RowBuffers> = rows.iter().map(|r| upload_row(&rig, r)).collect();
        let table = rig
            .ctx
            .kv_rows(&many.iter().map(kv_row).collect::<Vec<_>>())
            .expect("table");
        let part_bytes = attn_q8_part_bytes(n, N_KV, D, split.max_splits).unwrap();
        let (part, out) = (
            rig.filled(SENTINEL, part_bytes),
            rig.filled(SENTINEL, n * q_row),
        );
        rig.ctx
            .attn_decode_q8_multi(
                &rig.stream,
                DecodeMultiCall {
                    shape: decode_shape(n),
                    span,
                    split,
                    scale: 1.0 / 16.0,
                    q: q_b.range(0, n * q_row).unwrap(),
                    proj: None,
                    rows: &table,
                    part: part.range(0, part_bytes).unwrap(),
                    out: out.range(0, n * q_row).unwrap(),
                },
            )
            .expect("many rows");
        let many_out = rig.read(&out, n * q_row);
        if span.window != 0 || span.ring != 0 {
            // The short entry keeps every row on the split kernels under a window or a ring.
            let out_s = rig.filled(SENTINEL, n * q_row);
            rig.ctx
                .attn_decode_q8_multi_short(
                    &rig.stream,
                    DecodeMultiCall {
                        shape: decode_shape(n),
                        span,
                        split,
                        scale: 1.0 / 16.0,
                        q: q_b.range(0, n * q_row).unwrap(),
                        proj: None,
                        rows: &table,
                        part: part.range(0, part_bytes).unwrap(),
                        out: out_s.range(0, n * q_row).unwrap(),
                    },
                )
                .expect("many rows, short entry");
            assert_eq!(rig.read(&out_s, n * q_row), many_out);
        }
        for (r, row) in many.iter().enumerate() {
            let part_1 = attn_q8_part_bytes(1, N_KV, D, split.max_splits).unwrap();
            let (part, out) = (rig.filled(SENTINEL, part_1), rig.filled(SENTINEL, q_row));
            rig.ctx
                .attn_decode_q8(
                    &rig.stream,
                    AttnDecodeQ8Call {
                        shape: decode_shape(1),
                        span,
                        split,
                        scale: 1.0 / 16.0,
                        q: q_b.range(r * q_row, q_row).unwrap(),
                        proj: None,
                        k_codes: row.k_codes.range(0, CODE_BYTES).unwrap(),
                        k_scales: row.k_scales.range(0, SCALE_BYTES).unwrap(),
                        v_codes: row.v_codes.range(0, CODE_BYTES).unwrap(),
                        v_scales: row.v_scales.range(0, SCALE_BYTES).unwrap(),
                        kv_len: row.step.range(8, 4).unwrap(),
                        part: part.range(0, part_1).unwrap(),
                        out: out.range(0, q_row).unwrap(),
                    },
                )
                .expect("single row");
            assert_eq!(
                rig.read(&out, q_row),
                many_out[r * q_row..(r + 1) * q_row],
                "decode out, span {span:?}, row {r}"
            );
        }
    }
}

// ---- Bolt decode attention and the ring append -----------------------------------------------

/// Rows of `head_dim` planes (Bolt: 2 kv heads, `CELLS` cells), random everywhere.
fn gemma_row(rig: &Rig, rng: &mut Rng, head_dim: usize, kv_len: i32) -> RowBuffers {
    gemma_row_cells(rig, rng, head_dim, kv_len, CELLS)
}

/// A row whose planes hold `cells` cells per head.
fn gemma_row_cells(
    rig: &Rig,
    rng: &mut Rng,
    head_dim: usize,
    kv_len: i32,
    cells: usize,
) -> RowBuffers {
    let codes_bytes = N_KV * cells * head_dim;
    let scales_bytes = N_KV * cells * (head_dim / 32) * 2;
    let codes = |rng: &mut Rng| -> Vec<u8> {
        (0..codes_bytes)
            .map(|_| (rng.below(255) as i32 - 127) as i8 as u8)
            .collect()
    };
    let scales = |rng: &mut Rng| -> Vec<u8> {
        (0..scales_bytes / 2)
            .flat_map(|_| testkit::f16_bits(0.004 + 0.03 * rng.unit() as f32).to_le_bytes())
            .collect()
    };
    let mut step = StepParams::new(1, 0).expect("step").to_bytes().to_vec();
    step[8..12].copy_from_slice(&kv_len.to_le_bytes());
    RowBuffers {
        k_codes: rig.up_bytes(&codes(rng)),
        k_scales: rig.up_bytes(&scales(rng)),
        v_codes: rig.up_bytes(&codes(rng)),
        v_scales: rig.up_bytes(&scales(rng)),
        step: rig.up_bytes(&step),
    }
}

fn gemma_kv_row(buffers: &RowBuffers, head_dim: usize) -> KvRow<'_> {
    gemma_kv_row_cells(buffers, head_dim, CELLS)
}

fn gemma_kv_row_cells(buffers: &RowBuffers, head_dim: usize, cells: usize) -> KvRow<'_> {
    KvRow {
        k_codes: buffers.k_codes.range(0, N_KV * cells * head_dim).unwrap(),
        k_scales: buffers
            .k_scales
            .range(0, N_KV * cells * (head_dim / 32) * 2)
            .unwrap(),
        v_codes: buffers.v_codes.range(0, N_KV * cells * head_dim).unwrap(),
        v_scales: buffers
            .v_scales
            .range(0, N_KV * cells * (head_dim / 32) * 2)
            .unwrap(),
        step: buffers.step.range(0, STEP_BYTES).unwrap(),
        cells,
    }
}

/// (head_dim, window, ring, split as (max_splits, min_keys)).
type GemmaCase = (usize, usize, usize, Option<(usize, usize)>);

#[test]
fn gemma_rows_in_one_launch_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("attn_decode_gemma_multi against single-row calls") {
        return;
    }
    let rig = Rig::new();
    let kv_lens = [
        1, 30, 99, 100, 101, 149, 150, 190, 2, 63, 64, 65, 129, 191, 31, 128,
    ];
    let mut rng = Rng::new(0x6d52_0500);
    // (head_dim, window, ring, split): local layers (256, window, ring), a global layer (512).
    let cases: [GemmaCase; 7] = [
        (256, 0, 0, None),
        (256, 100, 0, None),
        (256, 100, 150, None),
        (256, 100, 150, Some((8, 16))),
        (256, 0, 0, Some((8, 16))),
        (512, 0, 0, None),
        (512, 0, 0, Some((16, 8))),
    ];
    for (head_dim, window, ring, split) in cases {
        gemma_compare(&rig, &mut rng, &kv_lens, head_dim, window, ring, split);
    }
}

/// One launch of `kv_lens.len()` Bolt rows against the same rows one at a time. The part buffer
/// holds exactly what the call needs, and each path has its own sentinels. Thus a slot one path
/// never wrote reads differently from the other path's.
fn gemma_compare(
    rig: &Rig,
    rng: &mut Rng,
    kv_lens: &[i32],
    head_dim: usize,
    window: usize,
    ring: usize,
    split: Option<(usize, usize)>,
) {
    const N_Q: usize = 8;
    let n = kv_lens.len();
    let rows: Vec<RowBuffers> = kv_lens
        .iter()
        .map(|&len| gemma_row(rig, rng, head_dim, len))
        .collect();
    let q_row = N_Q * head_dim * 4;
    let q = rig.up(&normal(rng, n * N_Q * head_dim, 1.0));
    let table = rig
        .ctx
        .kv_rows(
            &rows
                .iter()
                .map(|r| gemma_kv_row(r, head_dim))
                .collect::<Vec<_>>(),
        )
        .expect("table");
    let part_floats = |m: usize, max_splits: usize| m * N_Q * max_splits * (2 + head_dim);
    let max_splits_of = split.map_or(1, |(max_splits, _)| max_splits);
    let part = rig.filled(0xc3, part_floats(n, max_splits_of) * 4);
    let out = rig.filled(0xa7, n * q_row);
    rig.ctx
        .attn_decode_gemma_multi(
            &rig.stream,
            DecodeGemmaMultiCall {
                n_q_head: N_Q,
                n_kv_head: N_KV,
                head_dim,
                window,
                ring,
                scale: 1.0,
                q: q.range(0, n * q_row).unwrap(),
                rows: &table,
                split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                    part: part.range(0, part_floats(n, max_splits) * 4).unwrap(),
                    max_splits,
                    min_keys,
                }),
                out: out.range(0, n * q_row).unwrap(),
            },
        )
        .expect("many rows");
    let many = rig.read(&out, n * q_row);
    for (r, row) in rows.iter().enumerate() {
        let out1 = rig.filled(0x3d, q_row);
        let part1 = rig.filled(0x5a, part_floats(1, max_splits_of) * 4);
        let status = rig.filled(0, 4);
        rig.ctx
            .attn_decode_gemma(
                &rig.stream,
                AttnDecodeGemmaCall {
                    out: out1.range(0, q_row).unwrap(),
                    status: Some(status.range(0, 4).unwrap()),
                    q: q.range(r * q_row, q_row).unwrap(),
                    k_codes: row.k_codes.range(0, N_KV * CELLS * head_dim).unwrap(),
                    k_scales: row
                        .k_scales
                        .range(0, N_KV * CELLS * (head_dim / 32) * 2)
                        .unwrap(),
                    v_codes: row.v_codes.range(0, N_KV * CELLS * head_dim).unwrap(),
                    v_scales: row
                        .v_scales
                        .range(0, N_KV * CELLS * (head_dim / 32) * 2)
                        .unwrap(),
                    kv_len: row.step.range(8, 4).unwrap(),
                    m: 1,
                    n_q_head: N_Q,
                    n_kv_head: N_KV,
                    head_dim,
                    cells: CELLS,
                    window,
                    ring,
                    scale: 1.0,
                    split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                        part: part1.range(0, part_floats(1, max_splits) * 4).unwrap(),
                        max_splits,
                        min_keys,
                    }),
                },
            )
            .expect("single row");
        assert_eq!(
            rig.read(&out1, q_row),
            many[r * q_row..(r + 1) * q_row],
            "gemma out, head_dim {head_dim} window {window} ring {ring} split {split:?}, row {r}"
        );
    }
    let width = N_Q * head_dim;
    let q8_bytes = crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes(width, n).unwrap();
    let q8_ref = rig.filled(0x5a, q8_bytes);
    let q8_fused = rig.filled(0xc3, q8_bytes);
    let out_fused = rig.filled(0xa7, n * q_row);
    let row_q8_bytes = (width / 32) * 36;
    for start in (0..n).step_by(64) {
        let count = (n - start).min(64);
        rig.ctx
            .quantize_q8_1(
                &rig.stream,
                crate::kernels::cuda::resident::quantize_q8_1::QuantizeCall {
                    x: out.range(start * q_row, count * q_row).unwrap(),
                    y: q8_ref
                        .range(start * row_q8_bytes, count * row_q8_bytes)
                        .unwrap(),
                    k: width,
                    ncols: count,
                },
            )
            .expect("quantize ref");
    }
    rig.ctx
        .attn_decode_gemma_multi_with_q8(
            &rig.stream,
            DecodeGemmaMultiCall {
                n_q_head: N_Q,
                n_kv_head: N_KV,
                head_dim,
                window,
                ring,
                scale: 1.0,
                q: q.range(0, n * q_row).unwrap(),
                rows: &table,
                split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                    part: part.range(0, part_floats(n, max_splits) * 4).unwrap(),
                    max_splits,
                    min_keys,
                }),
                out: out_fused.range(0, n * q_row).unwrap(),
            },
            Some(q8_fused.range(0, q8_bytes).unwrap()),
        )
        .expect("many rows with q8");
    assert_eq!(
        rig.read(&out_fused, n * q_row),
        many,
        "gemma fused f32 out, head_dim {head_dim} window {window} ring {ring} split {split:?}"
    );
    assert_eq!(
        rig.read(&q8_fused, q8_bytes),
        rig.read(&q8_ref, q8_bytes),
        "gemma fused q8 out, head_dim {head_dim} window {window} ring {ring} split {split:?}"
    );
    // Refuse out_q8 overlapping the row table before launch (must not latch TERMINAL).
    let table_buf = rig.filled(0, q8_bytes + n * super::KV_ROW_BYTES);
    let bad_tables = rig
        .ctx
        .kv_rows_layers(
            &rig.stream,
            &table_buf,
            &[rows
                .iter()
                .map(|r| gemma_kv_row(r, head_dim))
                .collect::<Vec<_>>()],
        )
        .expect("bad table");
    let err = rig
        .ctx
        .attn_decode_gemma_multi_with_q8(
            &rig.stream,
            DecodeGemmaMultiCall {
                n_q_head: N_Q,
                n_kv_head: N_KV,
                head_dim,
                window,
                ring,
                scale: 1.0,
                q: q.range(0, n * q_row).unwrap(),
                rows: &bad_tables[0],
                split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                    part: part.range(0, part_floats(n, max_splits) * 4).unwrap(),
                    max_splits,
                    min_keys,
                }),
                out: out_fused.range(0, n * q_row).unwrap(),
            },
            Some(table_buf.range(0, q8_bytes).unwrap()),
        )
        .expect_err("rows-overlapping out_q8 refused");
    assert!(matches!(err, crate::EngError::BadRequest(_)), "{err:?}");
    let err_short = rig
        .ctx
        .attn_decode_gemma_multi_with_q8(
            &rig.stream,
            DecodeGemmaMultiCall {
                n_q_head: N_Q,
                n_kv_head: N_KV,
                head_dim,
                window,
                ring,
                scale: 1.0,
                q: q.range(0, n * q_row).unwrap(),
                rows: &table,
                split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                    part: part.range(0, part_floats(n, max_splits) * 4).unwrap(),
                    max_splits,
                    min_keys,
                }),
                out: out_fused.range(0, n * q_row).unwrap(),
            },
            Some(q8_fused.range(0, q8_bytes - 4).unwrap()),
        )
        .expect_err("undersized out_q8 refused");
    assert!(
        matches!(err_short, crate::EngError::BadRequest(_)),
        "{err_short:?}"
    );
    // Refuse `out` overlapping the row table before launch (must not latch TERMINAL).
    let out_tab = rig.filled(0, n * q_row + n * super::KV_ROW_BYTES);
    let bt = rig
        .ctx
        .kv_rows_layers(
            &rig.stream,
            &out_tab,
            &[rows
                .iter()
                .map(|r| gemma_kv_row(r, head_dim))
                .collect::<Vec<_>>()],
        )
        .expect("out table");
    let err_out_rows = rig
        .ctx
        .attn_decode_gemma_multi(
            &rig.stream,
            DecodeGemmaMultiCall {
                n_q_head: N_Q,
                n_kv_head: N_KV,
                head_dim,
                window,
                ring,
                scale: 1.0,
                q: q.range(0, n * q_row).unwrap(),
                rows: &bt[0],
                split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                    part: part.range(0, part_floats(n, max_splits) * 4).unwrap(),
                    max_splits,
                    min_keys,
                }),
                out: out_tab.range(0, n * q_row).unwrap(),
            },
        )
        .expect_err("out overlapping rows table refused");
    assert!(
        matches!(err_out_rows, crate::EngError::BadRequest(_)),
        "{err_out_rows:?}"
    );
    rig.ctx
        .ensure_usable()
        .expect("refused out-vs-rows call must not latch TERMINAL");
}

#[test]
fn ring_append_rows_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("kv8_append_multi with a ring") {
        return;
    }
    let rig = Rig::new();
    let ring = 150;
    let positions = [
        3, 149, 150, 151, 389, 1000, 0, 191, 2, 148, 152, 390, 999, 4, 190, 150,
    ];
    let n = positions.len();
    let mut rng = Rng::new(0x6d52_0501);
    let rows: Vec<RowBytes> = positions
        .iter()
        .map(|&p| row_bytes(&mut rng, p, p + 1))
        .collect();
    let kv_row_bytes = N_KV * D * 4;
    let k = rig.up(&normal(&mut rng, n * N_KV * D, 1.0));
    let v = rig.up(&normal(&mut rng, n * N_KV * D, 1.0));
    let many: Vec<RowBuffers> = rows.iter().map(|r| upload_row(&rig, r)).collect();
    let table = rig
        .ctx
        .kv_rows(&many.iter().map(kv_row).collect::<Vec<_>>())
        .expect("table");
    let shape = Kv8Shape {
        ring,
        ..kv_shape(n)
    };
    rig.ctx
        .kv8_append_multi(
            &rig.stream,
            AppendMultiCall {
                shape,
                k: k.range(0, n * kv_row_bytes).unwrap(),
                v: v.range(0, n * kv_row_bytes).unwrap(),
                rows: &table,
            },
        )
        .expect("many rows");
    let single: Vec<RowBuffers> = rows.iter().map(|r| upload_row(&rig, r)).collect();
    for (r, row) in single.iter().enumerate() {
        rig.ctx
            .kv8_append(
                &rig.stream,
                Kv8Shape {
                    ring,
                    ..kv_shape(1)
                },
                Kv8Data {
                    k: k.range(r * kv_row_bytes, kv_row_bytes).unwrap(),
                    v: v.range(r * kv_row_bytes, kv_row_bytes).unwrap(),
                    k_codes: row.k_codes.range(0, CODE_BYTES).unwrap(),
                    k_scales: row.k_scales.range(0, SCALE_BYTES).unwrap(),
                    v_codes: row.v_codes.range(0, CODE_BYTES).unwrap(),
                    v_scales: row.v_scales.range(0, SCALE_BYTES).unwrap(),
                },
                row.step.range(4, 4).unwrap(),
                row.step.range(16, 4).unwrap(),
            )
            .expect("single row");
    }
    assert_rows_equal(&rig, &many, &single, "ring append");
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn set_step(rig: &Rig, row: &RowBuffers, pos: i32) {
    let mut step = StepParams::new(1, pos.max(0)).expect("step").to_bytes();
    step[4..8].copy_from_slice(&pos.to_le_bytes());
    step[8..12].copy_from_slice(&(pos + 1).to_le_bytes());
    row.step
        .write_at(&rig.stream, 0, &step)
        .expect("step write");
}

fn zero_row(rig: &Rig) -> RowBuffers {
    RowBuffers {
        k_codes: rig.filled(0, CODE_BYTES),
        k_scales: rig.filled(0, SCALE_BYTES),
        v_codes: rig.filled(0, CODE_BYTES),
        v_scales: rig.filled(0, SCALE_BYTES),
        step: rig.filled(0, STEP_BYTES),
    }
}

/// Bolt window layers: rows append one token per step and attend over a ring that wraps for real.
/// Positions run past the ring and past the cells, and the position word drives append and decode.
#[test]
fn a_ring_wraps_in_the_rows_path_driven_by_append() {
    if !testkit::device_present("ring wrap through append and decode, many rows") {
        return;
    }
    let rig = Rig::new();
    // A ring shorter than the cells, a ring of exactly the cells, and a window as long as the ring.
    for (window, ring) in [(100, 150), (100, CELLS), (CELLS, CELLS)] {
        ring_wrap_case(&rig, window, ring);
    }
}

fn ring_wrap_case(rig: &Rig, window: usize, ring: usize) {
    const N_Q: usize = 8;
    let starts = [0i32, 30, 90];
    let n = starts.len();
    let mut rng = Rng::new(0x6d52_0600);
    let many: Vec<RowBuffers> = (0..n).map(|_| zero_row(rig)).collect();
    let single: Vec<RowBuffers> = (0..n).map(|_| zero_row(rig)).collect();
    let table = rig
        .ctx
        .kv_rows(&many.iter().map(kv_row).collect::<Vec<_>>())
        .expect("table");
    let kv_bytes = N_KV * D * 4;
    let q_row = N_Q * D * 4;
    let (k, v) = (rig.filled(0, n * kv_bytes), rig.filled(0, n * kv_bytes));
    let q = rig.up(&normal(&mut rng, n * N_Q * D, 1.0));
    let out = rig.filled(SENTINEL, n * q_row);
    let shape = Kv8Shape {
        ring,
        ..kv_shape(n)
    };
    let mut wrapped = false;
    for step in 0..200i32 {
        let (kk, vv) = (
            normal(&mut rng, n * N_KV * D, 1.0),
            normal(&mut rng, n * N_KV * D, 1.0),
        );
        k.write_at(&rig.stream, 0, &f32_bytes(&kk)).unwrap();
        v.write_at(&rig.stream, 0, &f32_bytes(&vv)).unwrap();
        for r in 0..n {
            set_step(rig, &many[r], starts[r] + step);
            set_step(rig, &single[r], starts[r] + step);
            wrapped |= starts[r] + step >= ring as i32 + 5;
        }
        rig.ctx
            .kv8_append_multi(
                &rig.stream,
                AppendMultiCall {
                    shape,
                    k: k.range(0, n * kv_bytes).unwrap(),
                    v: v.range(0, n * kv_bytes).unwrap(),
                    rows: &table,
                },
            )
            .expect("append many");
        rig.ctx
            .attn_decode_gemma_multi(
                &rig.stream,
                DecodeGemmaMultiCall {
                    n_q_head: N_Q,
                    n_kv_head: N_KV,
                    head_dim: D,
                    window,
                    ring,
                    scale: 1.0,
                    q: q.range(0, n * q_row).unwrap(),
                    rows: &table,
                    split: None,
                    out: out.range(0, n * q_row).unwrap(),
                },
            )
            .expect("decode many");
        let many_out = rig.read(&out, n * q_row);
        for (r, row) in single.iter().enumerate() {
            rig.ctx
                .kv8_append(
                    &rig.stream,
                    Kv8Shape {
                        ring,
                        ..kv_shape(1)
                    },
                    Kv8Data {
                        k: k.range(r * kv_bytes, kv_bytes).unwrap(),
                        v: v.range(r * kv_bytes, kv_bytes).unwrap(),
                        k_codes: row.k_codes.range(0, CODE_BYTES).unwrap(),
                        k_scales: row.k_scales.range(0, SCALE_BYTES).unwrap(),
                        v_codes: row.v_codes.range(0, CODE_BYTES).unwrap(),
                        v_scales: row.v_scales.range(0, SCALE_BYTES).unwrap(),
                    },
                    row.step.range(4, 4).unwrap(),
                    row.step.range(16, 4).unwrap(),
                )
                .expect("append single");
            let out1 = rig.filled(SENTINEL, q_row);
            rig.ctx
                .attn_decode_gemma(
                    &rig.stream,
                    AttnDecodeGemmaCall {
                        out: out1.range(0, q_row).unwrap(),
                        status: None,
                        q: q.range(r * q_row, q_row).unwrap(),
                        k_codes: row.k_codes.range(0, CODE_BYTES).unwrap(),
                        k_scales: row.k_scales.range(0, SCALE_BYTES).unwrap(),
                        v_codes: row.v_codes.range(0, CODE_BYTES).unwrap(),
                        v_scales: row.v_scales.range(0, SCALE_BYTES).unwrap(),
                        kv_len: row.step.range(8, 4).unwrap(),
                        m: 1,
                        n_q_head: N_Q,
                        n_kv_head: N_KV,
                        head_dim: D,
                        cells: CELLS,
                        window,
                        ring,
                        scale: 1.0,
                        split: None,
                    },
                )
                .expect("decode single");
            assert_eq!(
                rig.read(&out1, q_row),
                many_out[r * q_row..(r + 1) * q_row],
                "ring decode, step {step}, row {r}"
            );
        }
    }
    assert!(wrapped, "the positions passed the ring");
    assert_rows_equal(rig, &many, &single, "ring planes after the wrap");
}

/// Sessions of different sizes in one window: each row's planes hold its own cells. The append
/// and the Gemma decode of one launch read the row's own cell count.
#[test]
fn rows_of_different_cells_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("many rows of different cells") {
        return;
    }
    let rig = Rig::new();
    const N_Q: usize = 8;
    let head_dim = 256;
    let cells = [192usize, 128, 160, 192];
    let positions = [150i32, 100, 140, 40];
    let n = cells.len();
    let mut rng = Rng::new(0x6d52_0c00);
    let q_row = N_Q * head_dim * 4;
    let kv_bytes = N_KV * head_dim * 4;
    let make = |rng: &mut Rng| -> Vec<RowBuffers> {
        (0..n)
            .map(|r| {
                let buffers = gemma_row_cells(&rig, rng, head_dim, positions[r] + 1, cells[r]);
                let mut step = StepParams::new(1, 0).expect("step").to_bytes();
                step[4..8].copy_from_slice(&positions[r].to_le_bytes());
                step[8..12].copy_from_slice(&(positions[r] + 1).to_le_bytes());
                buffers.step.write_at(&rig.stream, 0, &step).unwrap();
                buffers
            })
            .collect()
    };
    let q = rig.up(&normal(&mut rng, n * N_Q * head_dim, 1.0));
    let (k, v) = (
        rig.up(&normal(&mut rng, n * N_KV * head_dim, 1.0)),
        rig.up(&normal(&mut rng, n * N_KV * head_dim, 1.0)),
    );
    // The same random planes twice: one set for the many-rows launches, one for the single ones.
    let mut seed_rng = Rng::new(0x6d52_0c01);
    let many = make(&mut seed_rng);
    let mut seed_rng = Rng::new(0x6d52_0c01);
    let single = make(&mut seed_rng);
    let table = rig
        .ctx
        .kv_rows(
            &many
                .iter()
                .enumerate()
                .map(|(r, b)| gemma_kv_row_cells(b, head_dim, cells[r]))
                .collect::<Vec<_>>(),
        )
        .expect("table");
    for (window, split) in [(0usize, None), (100, Some((8usize, 16usize)))] {
        // Append, then decode, for the many rows.
        rig.ctx
            .kv8_append_multi(
                &rig.stream,
                AppendMultiCall {
                    shape: Kv8Shape {
                        rows: n,
                        n_kv_head: N_KV,
                        head_dim,
                        cells: CELLS,
                        code_scale: Kv8CodeScale::StoredHalf,
                        ring: 0,
                        window: 0,
                    },
                    k: k.range(0, n * kv_bytes).unwrap(),
                    v: v.range(0, n * kv_bytes).unwrap(),
                    rows: &table,
                },
            )
            .expect("append many");
        let part_bytes = n * N_Q * 8 * (2 + head_dim) * 4;
        let part = rig.filled(0xc3, part_bytes);
        let out = rig.filled(0xa7, n * q_row);
        rig.ctx
            .attn_decode_gemma_multi(
                &rig.stream,
                DecodeGemmaMultiCall {
                    n_q_head: N_Q,
                    n_kv_head: N_KV,
                    head_dim,
                    window,
                    ring: 0,
                    scale: 1.0,
                    q: q.range(0, n * q_row).unwrap(),
                    rows: &table,
                    split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                        part: part.range(0, part_bytes).unwrap(),
                        max_splits,
                        min_keys,
                    }),
                    out: out.range(0, n * q_row).unwrap(),
                },
            )
            .expect("decode many");
        let many_out = rig.read(&out, n * q_row);
        for (r, row) in single.iter().enumerate() {
            let shape = Kv8Shape {
                rows: 1,
                n_kv_head: N_KV,
                head_dim,
                cells: cells[r],
                code_scale: Kv8CodeScale::StoredHalf,
                ring: 0,
                window: 0,
            };
            let (codes, scales) = (
                N_KV * cells[r] * head_dim,
                N_KV * cells[r] * (head_dim / 32) * 2,
            );
            rig.ctx
                .kv8_append(
                    &rig.stream,
                    shape,
                    Kv8Data {
                        k: k.range(r * kv_bytes, kv_bytes).unwrap(),
                        v: v.range(r * kv_bytes, kv_bytes).unwrap(),
                        k_codes: row.k_codes.range(0, codes).unwrap(),
                        k_scales: row.k_scales.range(0, scales).unwrap(),
                        v_codes: row.v_codes.range(0, codes).unwrap(),
                        v_scales: row.v_scales.range(0, scales).unwrap(),
                    },
                    row.step.range(4, 4).unwrap(),
                    row.step.range(16, 4).unwrap(),
                )
                .expect("append single");
            let out1 = rig.filled(0x3d, q_row);
            let part1 = rig.filled(0x5a, part1_bytes(8, head_dim));
            rig.ctx
                .attn_decode_gemma(
                    &rig.stream,
                    AttnDecodeGemmaCall {
                        out: out1.range(0, q_row).unwrap(),
                        status: None,
                        q: q.range(r * q_row, q_row).unwrap(),
                        k_codes: row.k_codes.range(0, codes).unwrap(),
                        k_scales: row.k_scales.range(0, scales).unwrap(),
                        v_codes: row.v_codes.range(0, codes).unwrap(),
                        v_scales: row.v_scales.range(0, scales).unwrap(),
                        kv_len: row.step.range(8, 4).unwrap(),
                        m: 1,
                        n_q_head: N_Q,
                        n_kv_head: N_KV,
                        head_dim,
                        cells: cells[r],
                        window,
                        ring: 0,
                        scale: 1.0,
                        split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                            part: part1.range(0, part1_bytes(max_splits, head_dim)).unwrap(),
                            max_splits,
                            min_keys,
                        }),
                    },
                )
                .expect("decode single");
            assert_eq!(
                rig.read(&out1, q_row),
                many_out[r * q_row..(r + 1) * q_row],
                "window {window} split {split:?}: row {r} of {} cells",
                cells[r]
            );
        }
        // The appended planes are the same bytes (the second pass appends the same row again).
        for (r, (a, b)) in many.iter().zip(&single).enumerate() {
            let (codes, scales) = (
                N_KV * cells[r] * head_dim,
                N_KV * cells[r] * (head_dim / 32) * 2,
            );
            for (name, x, y, len) in [
                ("k_codes", &a.k_codes, &b.k_codes, codes),
                ("v_codes", &a.v_codes, &b.v_codes, codes),
                ("k_scales", &a.k_scales, &b.k_scales, scales),
                ("v_scales", &a.v_scales, &b.v_scales, scales),
            ] {
                assert_eq!(rig.read(x, len), rig.read(y, len), "{name}, row {r}");
            }
        }
    }
}

fn set_step_words(rig: &Rig, step: &DeviceBuffer, pos: i32, kv_len: i32) {
    let mut bytes = StepParams::new(1, 0).expect("step").to_bytes();
    bytes[4..8].copy_from_slice(&pos.to_le_bytes());
    bytes[8..12].copy_from_slice(&kv_len.to_le_bytes());
    step.write_at(&rig.stream, 0, &bytes).expect("step words");
}

/// Sessions of different sizes in one window of the Qwen3.6 entries. Attention preparation, q8
/// decode, and fp16 append and decode read each row's own cells. A row whose position or length is
/// past ITS cells is refused alone. A larger row at the same position is not refused.
#[test]
fn rows_of_different_cells_on_the_qwen_entries_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("many rows of different cells on the qwen entries") {
        return;
    }
    let rig = Rig::new();
    let cells = [192usize, 128, 160, 96];
    // Row 1 is past its 128 cells at 130 where row 0 is not; row 3 is past its 96.
    let positions = [130i32, 130, 100, 100];
    let n = cells.len();
    let mut rng = Rng::new(0x6d52_0d00);
    let q_row = N_HEAD * D * 4;

    // --- the attention preparation and the q8 decode, over q8 planes -------------------------
    let make = |seed: u64| -> Vec<RowBuffers> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|r| {
                let buffers = gemma_row_cells(&rig, &mut rng, D, positions[r] + 1, cells[r]);
                set_step_words(&rig, &buffers.step, positions[r], positions[r] + 1);
                buffers
            })
            .collect()
    };
    let many = make(0x6d52_0d01);
    let single = make(0x6d52_0d01);
    let table = rig
        .ctx
        .kv_rows(
            &many
                .iter()
                .enumerate()
                .map(|(r, b)| gemma_kv_row_cells(b, D, cells[r]))
                .collect::<Vec<_>>(),
        )
        .expect("table");
    let proj = rig.up(&normal(&mut rng, n * ATTN_LD, 1.0));
    let q_norm = rig.up(&normal(&mut rng, D, 0.2)
        .iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>());
    let k_norm = rig.up(&normal(&mut rng, D, 0.2)
        .iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>());
    let kv_row_bytes = N_KV * D * 4;
    let (q_m, k_m, v_m) = (
        rig.filled(SENTINEL, n * q_row),
        rig.filled(SENTINEL, n * kv_row_bytes),
        rig.filled(SENTINEL, n * kv_row_bytes),
    );
    rig.ctx
        .attn_prep_multi(
            &rig.stream,
            PrepMultiCall {
                n_head: N_HEAD,
                n_kv_head: N_KV,
                head_dim: D,
                n_rot: 64,
                ld: ATTN_LD,
                rope: ROPE,
                proj: proj.range(0, ((n - 1) * ATTN_LD + ATTN_LD) * 4).unwrap(),
                norms: Some((
                    q_norm.range(0, D * 4).unwrap(),
                    k_norm.range(0, D * 4).unwrap(),
                )),
                k_rows: k_m.range(0, n * kv_row_bytes).unwrap(),
                v_rows: v_m.range(0, n * kv_row_bytes).unwrap(),
                q: q_m.range(0, n * q_row).unwrap(),
                ring: 0,
                rows: &table,
                inv_freq: None,
            },
        )
        .expect("prep many");
    let split = AttnSplit::Q8;
    let part_bytes = attn_q8_part_bytes(n, N_KV, D, split.max_splits).unwrap();
    let (part_m, out_m) = (rig.filled(0xc3, part_bytes), rig.filled(0xa7, n * q_row));
    rig.ctx
        .attn_decode_q8_multi(
            &rig.stream,
            DecodeMultiCall {
                shape: decode_shape(n),
                span: AttnSpan::FULL,
                split,
                scale: 1.0 / 16.0,
                q: q_m.range(0, n * q_row).unwrap(),
                proj: None,
                rows: &table,
                part: part_m.range(0, part_bytes).unwrap(),
                out: out_m.range(0, n * q_row).unwrap(),
            },
        )
        .expect("decode many");
    let (q_many, out_many) = (rig.read(&q_m, n * q_row), rig.read(&out_m, n * q_row));
    for (r, row) in single.iter().enumerate() {
        let (q, k, v) = (
            rig.filled(0x3d, q_row),
            rig.filled(0x3d, kv_row_bytes),
            rig.filled(0x3d, kv_row_bytes),
        );
        rig.ctx
            .attn_prep_rows(
                &rig.stream,
                AttnPrepRowsCall {
                    shape: AttnPrepShape {
                        m: 1,
                        n_head: N_HEAD,
                        n_kv_head: N_KV,
                        head_dim: D,
                        n_rot: 64,
                        has_gate: true,
                        slot: SlotMode::Position,
                        rows: cells[r],
                        ld: ATTN_LD,
                    },
                    rope: ROPE,
                    admit_pos: 0,
                    proj: proj.range(r * ATTN_LD * 4, ATTN_LD * 4).unwrap(),
                    norms: Some((
                        q_norm.range(0, D * 4).unwrap(),
                        k_norm.range(0, D * 4).unwrap(),
                    )),
                    k_rows: k.range(0, kv_row_bytes).unwrap(),
                    v_rows: v.range(0, kv_row_bytes).unwrap(),
                    q: q.range(0, q_row).unwrap(),
                    pos: row.step.range(4, 4).unwrap(),
                    status: row.step.range(16, 4).unwrap(),
                    inv_freq: None,
                },
            )
            .expect("prep single");
        assert_eq!(
            rig.read(&q, q_row),
            q_many[r * q_row..(r + 1) * q_row],
            "q, row {r}"
        );
        let (codes, scales) = (N_KV * cells[r] * D, N_KV * cells[r] * 8 * 2);
        let part_1 = attn_q8_part_bytes(1, N_KV, D, split.max_splits).unwrap();
        let (part, out) = (rig.filled(0x5a, part_1), rig.filled(0x3d, q_row));
        rig.ctx
            .attn_decode_q8(
                &rig.stream,
                AttnDecodeQ8Call {
                    shape: AttnQ8Shape {
                        cells: cells[r],
                        ..decode_shape(1)
                    },
                    span: AttnSpan::FULL,
                    split,
                    scale: 1.0 / 16.0,
                    q: q.range(0, q_row).unwrap(),
                    proj: None,
                    k_codes: row.k_codes.range(0, codes).unwrap(),
                    k_scales: row.k_scales.range(0, scales).unwrap(),
                    v_codes: row.v_codes.range(0, codes).unwrap(),
                    v_scales: row.v_scales.range(0, scales).unwrap(),
                    kv_len: row.step.range(8, 4).unwrap(),
                    part: part.range(0, part_1).unwrap(),
                    out: out.range(0, q_row).unwrap(),
                },
            )
            .expect("decode single");
        assert_eq!(
            rig.read(&out, q_row),
            out_many[r * q_row..(r + 1) * q_row],
            "q8 decode out, row {r} of {} cells",
            cells[r]
        );
    }
    // The statuses: the rows past their own cells carry mask 4, the others none.
    for (r, (a, b)) in many.iter().zip(&single).enumerate() {
        assert_eq!(
            rig.read(&a.step, STEP_BYTES),
            rig.read(&b.step, STEP_BYTES),
            "step block, row {r}"
        );
    }

    // --- the fp16 append and decode ----------------------------------------------------------
    let plane = |cells: usize| N_KV * cells * D * 2;
    let make16 = |seed: u64| -> Vec<Row16Buffers> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|r| {
                let half_plane = |rng: &mut Rng| -> Vec<u8> {
                    (0..plane(cells[r]) / 2)
                        .flat_map(|_| testkit::f16_bits((rng.normal() * 0.7) as f32).to_le_bytes())
                        .collect()
                };
                let buffers = Row16Buffers {
                    k: rig.up_bytes(&half_plane(&mut rng)),
                    v: rig.up_bytes(&half_plane(&mut rng)),
                    step: rig.filled(0, STEP_BYTES),
                };
                set_step_words(&rig, &buffers.step, positions[r], positions[r] + 1);
                buffers
            })
            .collect()
    };
    fn rec16(b: &Row16Buffers, cells: usize) -> KvRow<'_> {
        let bytes = N_KV * cells * D * 2;
        KvRow {
            k_codes: b.k.range(0, bytes).unwrap(),
            k_scales: b.k.range(0, 4).unwrap(),
            v_codes: b.v.range(0, bytes).unwrap(),
            v_scales: b.v.range(0, 4).unwrap(),
            step: b.step.range(0, STEP_BYTES).unwrap(),
            cells,
        }
    }
    let many16 = make16(0x6d52_0d02);
    let table16 = rig
        .ctx
        .kv_rows(
            &many16
                .iter()
                .enumerate()
                .map(|(r, b)| rec16(b, cells[r]))
                .collect::<Vec<_>>(),
        )
        .expect("table16");
    let (k16, v16) = (
        rig.up(&normal(&mut rng, n * N_KV * D, 1.0)),
        rig.up(&normal(&mut rng, n * N_KV * D, 1.0)),
    );
    rig.ctx
        .kv16_append_multi(
            &rig.stream,
            Append16MultiCall {
                n_kv_head: N_KV,
                head_dim: D,
                k: k16.range(0, n * kv_row_bytes).unwrap(),
                v: v16.range(0, n * kv_row_bytes).unwrap(),
                rows: &table16,
                ring: 0,
            },
        )
        .expect("append16 many");
    // The expected planes: the rounded cell written at the position of a row that is inside ITS
    // cells, nothing for a row that is not; a refused row carries mask 4.
    let reference = make16(0x6d52_0d02);
    for (r, row) in reference.iter().enumerate() {
        let (mut k_want, mut v_want) = (
            rig.read(&row.k, plane(cells[r])),
            rig.read(&row.v, plane(cells[r])),
        );
        let inside = (0..cells[r] as i32).contains(&positions[r]);
        if inside {
            let at = positions[r] as usize * N_KV * D * 2;
            let floats = |buf: &DeviceBuffer| -> Vec<f32> {
                testkit::floats(&rig.read(buf, n * kv_row_bytes))[r * N_KV * D..(r + 1) * N_KV * D]
                    .to_vec()
            };
            k_want[at..at + N_KV * D * 2].copy_from_slice(&halves(&floats(&k16)));
            v_want[at..at + N_KV * D * 2].copy_from_slice(&halves(&floats(&v16)));
        }
        assert_eq!(
            rig.read(&many16[r].k, plane(cells[r])),
            k_want,
            "fp16 k plane, row {r}"
        );
        assert_eq!(
            rig.read(&many16[r].v, plane(cells[r])),
            v_want,
            "fp16 v plane, row {r}"
        );
        let step = rig.read(&many16[r].step, STEP_BYTES);
        assert_eq!(
            i32::from_le_bytes(step[16..20].try_into().unwrap()),
            if inside { 0 } else { 4 },
            "fp16 status, row {r}"
        );
    }
    // The decode: kv_len = pos + 1, past the cells of the rows that are refused.
    let split16 = AttnSplit::STAGE1;
    let part16 = attn_q8_part_bytes(n, N_KV, D, split16.max_splits).unwrap();
    let (part16_m, out16_m) = (rig.filled(0xc3, part16), rig.filled(0xa7, n * q_row));
    let q16 = rig.up(&normal(&mut rng, n * N_HEAD * D, 1.0));
    rig.ctx
        .attn_decode_multi(
            &rig.stream,
            DecodeMultiCall {
                shape: decode_shape(n),
                span: AttnSpan::FULL,
                split: split16,
                scale: 1.0 / 16.0,
                q: q16.range(0, n * q_row).unwrap(),
                proj: None,
                rows: &table16,
                part: part16_m.range(0, part16).unwrap(),
                out: out16_m.range(0, n * q_row).unwrap(),
            },
        )
        .expect("decode16 many");
    let out16_many = rig.read(&out16_m, n * q_row);
    for (r, row) in many16.iter().enumerate() {
        let part_1 = attn_q8_part_bytes(1, N_KV, D, split16.max_splits).unwrap();
        let (part, out) = (rig.filled(0x5a, part_1), rig.filled(0x3d, q_row));
        rig.ctx
            .attn_decode(
                &rig.stream,
                AttnDecodeCall {
                    shape: AttnShape {
                        cache_rows: cells[r],
                        ..attn16_shape(1)
                    },
                    span: AttnSpan::FULL,
                    split: split16,
                    scale: 1.0 / 16.0,
                    q: q16.range(r * q_row, q_row).unwrap(),
                    proj: None,
                    k_cache: row.k.range(0, plane(cells[r])).unwrap(),
                    v_cache: row.v.range(0, plane(cells[r])).unwrap(),
                    kv_len: row.step.range(8, 4).unwrap(),
                    part: part.range(0, part_1).unwrap(),
                    out: out.range(0, q_row).unwrap(),
                },
            )
            .expect("decode16 single");
        assert_eq!(
            rig.read(&out, q_row),
            out16_many[r * q_row..(r + 1) * q_row],
            "fp16 decode out, row {r} of {} cells",
            cells[r]
        );
    }
}

/// A row whose length is out of range is refused alone. Its output is NaN and mask 4 reaches its
/// own step block. The rows around it carry the bytes of their own single-row launches.
#[test]
fn an_out_of_range_gemma_row_is_refused_alone() {
    if !testkit::device_present("an out of range gemma row among valid rows") {
        return;
    }
    let rig = Rig::new();
    const N_Q: usize = 8;
    // 193 is past the cells of a linear plane, 0 is below the first key.
    let kv_lens = [10, 193, 50, 0, 190];
    let n = kv_lens.len();
    let head_dim = 256;
    let q_row = N_Q * head_dim * 4;
    let mut rng = Rng::new(0x6d52_0a00);
    for split in [None, Some((8usize, 16usize))] {
        let rows: Vec<RowBuffers> = kv_lens
            .iter()
            .map(|&len| gemma_row(&rig, &mut rng, head_dim, len))
            .collect();
        let q = rig.up(&normal(&mut rng, n * N_Q * head_dim, 1.0));
        let table = rig
            .ctx
            .kv_rows(
                &rows
                    .iter()
                    .map(|r| gemma_kv_row(r, head_dim))
                    .collect::<Vec<_>>(),
            )
            .expect("table");
        let part_bytes = n * N_Q * 8 * (2 + head_dim) * 4;
        let part = rig.filled(0xc3, part_bytes);
        let out = rig.filled(0xa7, n * q_row);
        rig.ctx
            .attn_decode_gemma_multi(
                &rig.stream,
                DecodeGemmaMultiCall {
                    n_q_head: N_Q,
                    n_kv_head: N_KV,
                    head_dim,
                    window: 0,
                    ring: 0,
                    scale: 1.0,
                    q: q.range(0, n * q_row).unwrap(),
                    rows: &table,
                    split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                        part: part.range(0, part_bytes).unwrap(),
                        max_splits,
                        min_keys,
                    }),
                    out: out.range(0, n * q_row).unwrap(),
                },
            )
            .expect("many rows");
        let many = rig.read(&out, n * q_row);
        for (r, row) in rows.iter().enumerate() {
            let step = rig.read(&row.step, STEP_BYTES);
            let status = i32::from_le_bytes(step[16..20].try_into().unwrap());
            let mine = &many[r * q_row..(r + 1) * q_row];
            if (1..=CELLS as i32).contains(&kv_lens[r]) {
                assert_eq!(
                    status, 0,
                    "split {split:?}: a valid row keeps a clean status, row {r}"
                );
                let out1 = rig.filled(0x3d, q_row);
                let part1 = rig.filled(0x5a, N_Q * 8 * (2 + head_dim) * 4);
                rig.ctx
                    .attn_decode_gemma(
                        &rig.stream,
                        AttnDecodeGemmaCall {
                            out: out1.range(0, q_row).unwrap(),
                            status: None,
                            q: q.range(r * q_row, q_row).unwrap(),
                            k_codes: row.k_codes.range(0, N_KV * CELLS * head_dim).unwrap(),
                            k_scales: row.k_scales.range(0, N_KV * CELLS * 8 * 2).unwrap(),
                            v_codes: row.v_codes.range(0, N_KV * CELLS * head_dim).unwrap(),
                            v_scales: row.v_scales.range(0, N_KV * CELLS * 8 * 2).unwrap(),
                            kv_len: row.step.range(8, 4).unwrap(),
                            m: 1,
                            n_q_head: N_Q,
                            n_kv_head: N_KV,
                            head_dim,
                            cells: CELLS,
                            window: 0,
                            ring: 0,
                            scale: 1.0,
                            split: split.map(|(max_splits, min_keys)| AttnDecodeGemmaSplit {
                                part: part1.range(0, part1_bytes(max_splits, head_dim)).unwrap(),
                                max_splits,
                                min_keys,
                            }),
                        },
                    )
                    .expect("single row");
                assert_eq!(rig.read(&out1, q_row), mine, "split {split:?}: row {r}");
            } else {
                assert_eq!(status, 4, "split {split:?}: mask 4 on the refused row {r}");
                assert!(
                    mine.as_chunks::<4>()
                        .0
                        .iter()
                        .all(|word| *word == [0x00, 0x00, 0xc0, 0x7f]),
                    "split {split:?}: the refused row {r} is all NaN"
                );
            }
        }
    }
}

/// Bytes of the part scratch of one Bolt row at `max_splits`.
fn part1_bytes(max_splits: usize, head_dim: usize) -> usize {
    8 * max_splits * (2 + head_dim) * 4
}

/// The Bolt entry at the row limit, in the single-pass and the split-K paths. The split-K scratch
/// is the largest buffer of any entry: 64 splits for 256 rows.
#[test]
fn the_gemma_entry_runs_at_256_rows() {
    if !testkit::device_present("gemma many rows at the row limit") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0x6d52_0b00);
    let kv_lens: Vec<i32> = (0..256).map(|r| (r * 7 + 1) % 191 + 1).collect();
    for (head_dim, window, ring, split) in [
        (256, 0, 0, None),
        (256, 100, 150, Some((16, 16))),
        (256, 0, 0, Some((64, 8))),
    ] {
        gemma_compare(&rig, &mut rng, &kv_lens, head_dim, window, ring, split);
    }
}

/// The attention entries at the row limit (256), and the table refusal one row past it.
#[test]
fn the_row_limit_is_256_and_257_is_refused() {
    if !testkit::device_present("many rows at the row limit") {
        return;
    }
    let rig = Rig::new();
    let positions: Vec<i32> = (0..256).map(|r| (r * 7 + 3) % 190).collect();
    chain_case(&rig, &positions, 0x6d52_0700);
    conv_case(&rig, 256, 0x6d52_0701);
    let mut rng = Rng::new(0x6d52_0702);
    let rows: Vec<RowBuffers> = (0..257)
        .map(|_| gemma_row(&rig, &mut rng, 256, 5))
        .collect();
    let records: Vec<KvRow<'_>> = rows.iter().map(|r| gemma_kv_row(r, 256)).collect();
    assert!(rig.ctx.kv_rows(&records[..256]).is_ok());
    let error = rig.ctx.kv_rows(&records).err().expect("257 rows");
    assert!(format!("{error:?}").contains("rows"), "{error:?}");
    let states: Vec<DeviceBuffer> = (0..257).map(|_| rig.filled(0, 64)).collect();
    let ranges: Vec<_> = states.iter().map(|b| b.range(0, 64).unwrap()).collect();
    assert!(rig.ctx.state_rows(&ranges).is_err());
}

/// The decode at head_dim 128 (the other instantiation of the q8 kernels).
#[test]
fn decode_rows_at_head_dim_128_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("decode many rows at head_dim 128") {
        return;
    }
    let rig = Rig::new();
    let kv_lens = [
        1, 63, 64, 65, 130, 191, 192, 100, 2, 31, 32, 33, 129, 190, 32, 128,
    ];
    let n = kv_lens.len();
    let head_dim = 128;
    let mut rng = Rng::new(0x6d52_0800);
    let rows: Vec<RowBuffers> = kv_lens
        .iter()
        .map(|&len| gemma_row(&rig, &mut rng, head_dim, len))
        .collect();
    let q_row = N_HEAD * head_dim * 4;
    let q = rig.up(&normal(&mut rng, n * N_HEAD * head_dim, 1.0));
    let table = rig
        .ctx
        .kv_rows(
            &rows
                .iter()
                .map(|r| gemma_kv_row(r, head_dim))
                .collect::<Vec<_>>(),
        )
        .expect("table");
    let split = AttnSplit::Q8;
    let shape = |m| AttnQ8Shape {
        m,
        n_head: N_HEAD,
        n_kv_head: N_KV,
        head_dim,
        cells: CELLS,
        ld: 0,
    };
    let part_bytes = attn_q8_part_bytes(n, N_KV, head_dim, split.max_splits).unwrap();
    let (part, out) = (
        rig.filled(SENTINEL, part_bytes),
        rig.filled(SENTINEL, n * q_row),
    );
    rig.ctx
        .attn_decode_q8_multi(
            &rig.stream,
            DecodeMultiCall {
                shape: shape(n),
                span: AttnSpan::FULL,
                split,
                scale: 1.0 / 16.0,
                q: q.range(0, n * q_row).unwrap(),
                proj: None,
                rows: &table,
                part: part.range(0, part_bytes).unwrap(),
                out: out.range(0, n * q_row).unwrap(),
            },
        )
        .expect("many rows");
    let many = rig.read(&out, n * q_row);
    for (r, row) in rows.iter().enumerate() {
        let part_1 = attn_q8_part_bytes(1, N_KV, head_dim, split.max_splits).unwrap();
        let (part, out) = (rig.filled(SENTINEL, part_1), rig.filled(SENTINEL, q_row));
        let (codes, scales) = (N_KV * CELLS * head_dim, N_KV * CELLS * (head_dim / 32) * 2);
        rig.ctx
            .attn_decode_q8(
                &rig.stream,
                AttnDecodeQ8Call {
                    shape: shape(1),
                    span: AttnSpan::FULL,
                    split,
                    scale: 1.0 / 16.0,
                    q: q.range(r * q_row, q_row).unwrap(),
                    proj: None,
                    k_codes: row.k_codes.range(0, codes).unwrap(),
                    k_scales: row.k_scales.range(0, scales).unwrap(),
                    v_codes: row.v_codes.range(0, codes).unwrap(),
                    v_scales: row.v_scales.range(0, scales).unwrap(),
                    kv_len: row.step.range(8, 4).unwrap(),
                    part: part.range(0, part_1).unwrap(),
                    out: out.range(0, q_row).unwrap(),
                },
            )
            .expect("single row");
        assert_eq!(
            rig.read(&out, q_row),
            many[r * q_row..(r + 1) * q_row],
            "head_dim 128 decode, row {r}"
        );
    }
}

/// A malformed table is refused at build time. A call whose planes do not hold the geometry is
/// refused before any launch. A call whose outputs overlap a plane or a step block is refused
/// before any launch.
#[test]
fn a_malformed_kv_table_or_overlapping_output_is_refused() {
    if !testkit::device_present("malformed kv rows") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0x6d52_0900);
    let text = |error: crate::EngError| format!("{error:?}");
    let a = gemma_row(&rig, &mut rng, 256, 5);
    let b = gemma_row(&rig, &mut rng, 256, 5);
    // A step block of 16 bytes.
    let mut short = gemma_kv_row(&a, 256);
    short.step = a.step.range(0, 16).unwrap();
    assert!(rig.ctx.kv_rows(&[short]).is_err(), "a short step block");
    // A misaligned plane.
    let mut skew = gemma_kv_row(&a, 256);
    skew.k_codes = a.k_codes.range(1, 1024).unwrap();
    assert!(rig.ctx.kv_rows(&[skew]).is_err(), "a misaligned plane");
    // Two rows on one step block.
    let mut shared = gemma_kv_row(&b, 256);
    shared.step = a.step.range(0, STEP_BYTES).unwrap();
    let error = rig
        .ctx
        .kv_rows(&[gemma_kv_row(&a, 256), shared])
        .err()
        .expect("shared step");
    assert!(text(error).contains("overlap"));
    // A step block inside a plane.
    let mut inside = gemma_kv_row(&a, 256);
    inside.step = a.k_codes.range(64, STEP_BYTES).unwrap();
    assert!(
        rig.ctx.kv_rows(&[inside]).is_err(),
        "a step block in a plane"
    );
    // Planes too short for the geometry of the append.
    let scales = N_KV * CELLS * 8 * 2;
    let mut tight = gemma_kv_row(&a, 256);
    tight.v_scales = a.v_scales.range(0, scales - 2).unwrap();
    let table = rig.ctx.kv_rows(&[tight]).expect("the table itself is fine");
    let (k, v) = (rig.filled(0, N_KV * 256 * 4), rig.filled(0, N_KV * 256 * 4));
    let refused = rig.ctx.kv8_append_multi(
        &rig.stream,
        AppendMultiCall {
            shape: kv_shape(1),
            k: k.range(0, N_KV * 256 * 4).unwrap(),
            v: v.range(0, N_KV * 256 * 4).unwrap(),
            rows: &table,
        },
    );
    assert!(text(refused.expect_err("short plane")).contains("v_scales"));
    // An append input that is a plane of its row.
    let table = rig.ctx.kv_rows(&[gemma_kv_row(&a, 256)]).expect("table");
    let refused = rig.ctx.kv8_append_multi(
        &rig.stream,
        AppendMultiCall {
            shape: kv_shape(1),
            k: a.k_codes.range(0, N_KV * 256 * 4).unwrap(),
            v: v.range(0, N_KV * 256 * 4).unwrap(),
            rows: &table,
        },
    );
    assert!(refused.is_err(), "k inside a plane");
}

// ---- refusals --------------------------------------------------------------------------------

#[test]
fn a_malformed_table_or_call_is_refused_before_any_launch() {
    if !testkit::device_present("many rows refusals") {
        return;
    }
    let rig = Rig::new();
    let a = rig.filled(0, 4096);
    let whole = a.range(0, 4096).unwrap();
    let half = a.range(0, 2048).unwrap();
    let text = |error: crate::EngError| format!("{error:?}");
    assert!(text(rig.ctx.state_rows(&[]).err().expect("empty")).contains("rows"));
    assert!(
        text(rig.ctx.state_rows(&[whole, half]).err().expect("overlap")).contains("overlap"),
        "two rows that share a byte"
    );
    let misaligned = a.range(2, 64).unwrap();
    assert!(rig.ctx.state_rows(&[misaligned]).is_err());
    // A table of the wrong row count for the shape.
    let table = rig
        .ctx
        .state_rows(&[a.range(0, 1024).unwrap()])
        .expect("one row");
    let proj = rig.filled(0, CONV_LD * 8 * 4);
    let w = rig.filled(0, CH * 16);
    let out = rig.filled(0, CH * 8 * 4);
    let refused = rig.ctx.gdn_conv_multi(
        &rig.stream,
        ConvMultiCall {
            shape: ConvShape {
                m: 2,
                channels: CH,
                ld: CONV_LD,
            },
            proj: proj.range(0, CONV_LD * 8 * 4).unwrap(),
            weights: w.range(0, CH * 16).unwrap(),
            states: &table,
            out: out.range(0, CH * 8 * 4).unwrap(),
        },
    );
    assert!(text(refused.expect_err("row count")).contains("rows"));
    // A state range too short for the conv window.
    let refused = rig.ctx.gdn_conv_multi(
        &rig.stream,
        ConvMultiCall {
            shape: ConvShape {
                m: 1,
                channels: CH,
                ld: CONV_LD,
            },
            proj: proj.range(0, CONV_LD * 4).unwrap(),
            weights: w.range(0, CH * 16).unwrap(),
            states: &table,
            out: out.range(0, CH * 4).unwrap(),
        },
    );
    assert!(text(refused.expect_err("short state")).contains("state"));
}

// ---- timing ----------------------------------------------------------------------------------

/// Kernel time of one launch of `n` rows against `n` launches of one row, per layer step, at 1,
/// 4 and 8 rows. Prints the numbers. Asserts nothing about speed.
#[test]
fn kernel_time_at_one_four_and_eight_rows() {
    if !testkit::device_present("many rows kernel time") {
        return;
    }
    let rig = Rig::new();
    let repeats = 200;
    let time = |launch: &dyn Fn()| -> f32 {
        let (start, end) = (
            rig.ctx.event_timing().unwrap(),
            rig.ctx.event_timing().unwrap(),
        );
        for _ in 0..10 {
            launch();
        }
        rig.stream.record_timing(&start).unwrap();
        for _ in 0..repeats {
            launch();
        }
        rig.stream.record_timing(&end).unwrap();
        rig.stream.synchronize().unwrap();
        start.elapsed_ms_since(&end).unwrap() * 1000.0 / repeats as f32
    };
    let mut rng = Rng::new(0x6d52_0400);
    for n in [1usize, 4, 8] {
        // conv
        let proj = rig.up(&normal(&mut rng, n * CONV_LD, 1.0));
        let w = rig.up(&normal(&mut rng, CH * 4, 0.7));
        let states: Vec<DeviceBuffer> = (0..n)
            .map(|_| rig.up(&normal(&mut rng, 3 * CH, 1.0)))
            .collect();
        let ranges: Vec<_> = states
            .iter()
            .map(|b| b.range(0, 3 * CH * 4).unwrap())
            .collect();
        let table = rig.ctx.state_rows(&ranges).unwrap();
        let out = rig.filled(0, n * CH * 4);
        let conv_many = time(&|| {
            rig.ctx
                .gdn_conv_multi(
                    &rig.stream,
                    ConvMultiCall {
                        shape: ConvShape {
                            m: n,
                            channels: CH,
                            ld: CONV_LD,
                        },
                        proj: proj.range(0, ((n - 1) * CONV_LD + CH) * 4).unwrap(),
                        weights: w.range(0, CH * 16).unwrap(),
                        states: &table,
                        out: out.range(0, n * CH * 4).unwrap(),
                    },
                )
                .unwrap();
        });
        let conv_single = time(&|| {
            for (r, state) in states.iter().enumerate() {
                rig.ctx
                    .gdn_conv(
                        &rig.stream,
                        ConvCall {
                            shape: ConvShape {
                                m: 1,
                                channels: CH,
                                ld: CONV_LD,
                            },
                            proj: proj.range(r * CONV_LD * 4, CH * 4).unwrap(),
                            weights: w.range(0, CH * 16).unwrap(),
                            state: state.range(0, 3 * CH * 4).unwrap(),
                            out: out.range(r * CH * 4, CH * 4).unwrap(),
                        },
                    )
                    .unwrap();
            }
        });
        // delta
        let conv = rig.up(&normal(&mut rng, n * DELTA_CONV_LD, 1.0));
        let dproj = rig.up(&normal(&mut rng, n * DELTA_LD, 1.0));
        let a = rig.up(&[-0.5f32; NV]);
        let dt = rig.up(&[0.1f32; NV]);
        let nw = rig.up(&vec![1.0f32; 128]);
        let dstates: Vec<DeviceBuffer> = (0..n)
            .map(|_| rig.up(&normal(&mut rng, STATE_FLOATS, 0.2)))
            .collect();
        let dranges: Vec<_> = dstates
            .iter()
            .map(|b| b.range(0, STATE_FLOATS * 4).unwrap())
            .collect();
        let dtable = rig.ctx.state_rows(&dranges).unwrap();
        let dout = rig.filled(0, n * NV * 128 * 4);
        let weights = || DeltaWeights {
            a: a.range(0, NV * 4).unwrap(),
            dt_bias: dt.range(0, NV * 4).unwrap(),
            norm_w: nw.range(0, 512).unwrap(),
        };
        let delta_many = time(&|| {
            rig.ctx
                .gdn_delta_multi(
                    &rig.stream,
                    DeltaMultiCall {
                        shape: delta_shape(n),
                        eps: GDN_EPS,
                        conv: conv.range(0, n * DELTA_CONV_LD * 4).unwrap(),
                        proj: dproj.range(0, ((n - 1) * DELTA_LD + DELTA_LD) * 4).unwrap(),
                        weights: weights(),
                        states: &dtable,
                        out: dout.range(0, n * NV * 128 * 4).unwrap(),
                    },
                )
                .unwrap();
        });
        let delta_single = time(&|| {
            for (r, state) in dstates.iter().enumerate() {
                rig.ctx
                    .gdn_delta(
                        &rig.stream,
                        DeltaCall {
                            shape: delta_shape(1),
                            eps: GDN_EPS,
                            conv: conv
                                .range(r * DELTA_CONV_LD * 4, DELTA_CONV_LD * 4)
                                .unwrap(),
                            proj: dproj.range(r * DELTA_LD * 4, DELTA_LD * 4).unwrap(),
                            weights: weights(),
                            state: state.range(0, STATE_FLOATS * 4).unwrap(),
                            out: dout.range(r * NV * 128 * 4, NV * 128 * 4).unwrap(),
                        },
                    )
                    .unwrap();
            }
        });
        // decode at 4K keys per row would need more cells; time the geometry of the tests.
        let row_data: Vec<RowBytes> = (0..n)
            .map(|r| row_bytes(&mut rng, 150 + r as i32, 151 + r as i32))
            .collect();
        let bufs: Vec<RowBuffers> = row_data.iter().map(|r| upload_row(&rig, r)).collect();
        let ktable = rig
            .ctx
            .kv_rows(&bufs.iter().map(kv_row).collect::<Vec<_>>())
            .unwrap();
        let q = rig.up(&normal(&mut rng, n * N_HEAD * D, 1.0));
        let split = AttnSplit::Q8;
        let part_bytes = attn_q8_part_bytes(n, N_KV, D, split.max_splits).unwrap();
        let (part, dec_out) = (rig.filled(0, part_bytes), rig.filled(0, n * N_HEAD * D * 4));
        let q_row = N_HEAD * D * 4;
        let decode_many = time(&|| {
            rig.ctx
                .attn_decode_q8_multi(
                    &rig.stream,
                    DecodeMultiCall {
                        shape: decode_shape(n),
                        span: AttnSpan::FULL,
                        split,
                        scale: 1.0 / 16.0,
                        q: q.range(0, n * q_row).unwrap(),
                        proj: None,
                        rows: &ktable,
                        part: part.range(0, part_bytes).unwrap(),
                        out: dec_out.range(0, n * q_row).unwrap(),
                    },
                )
                .unwrap();
        });
        let part_1 = attn_q8_part_bytes(1, N_KV, D, split.max_splits).unwrap();
        let decode_single = time(&|| {
            for (r, row) in bufs.iter().enumerate() {
                rig.ctx
                    .attn_decode_q8(
                        &rig.stream,
                        AttnDecodeQ8Call {
                            shape: decode_shape(1),
                            span: AttnSpan::FULL,
                            split,
                            scale: 1.0 / 16.0,
                            q: q.range(r * q_row, q_row).unwrap(),
                            proj: None,
                            k_codes: row.k_codes.range(0, CODE_BYTES).unwrap(),
                            k_scales: row.k_scales.range(0, SCALE_BYTES).unwrap(),
                            v_codes: row.v_codes.range(0, CODE_BYTES).unwrap(),
                            v_scales: row.v_scales.range(0, SCALE_BYTES).unwrap(),
                            kv_len: row.step.range(8, 4).unwrap(),
                            part: part.range(0, part_1).unwrap(),
                            out: dec_out.range(r * q_row, q_row).unwrap(),
                        },
                    )
                    .unwrap();
            }
        });
        eprintln!(
            "rows={n}: us per layer step, one launch vs {n} launches: conv {conv_many:.1} vs {conv_single:.1}, delta {delta_many:.1} vs {delta_single:.1}, decode {decode_many:.1} vs {decode_single:.1}"
        );
    }
}

// ---- the fp16 cache ----------------------------------------------------------------------------

/// Bytes of one fp16 plane: `[CELLS][N_KV][D]` halves.
const PLANE16: usize = CELLS * N_KV * D * 2;

/// A row of the fp16 cache: the K and V planes (random halves) and the step block.
struct Row16Bytes {
    k: Vec<u8>,
    v: Vec<u8>,
    step: Vec<u8>,
}

fn plane16(rng: &mut Rng) -> Vec<u8> {
    (0..PLANE16 / 2)
        .flat_map(|_| testkit::f16_bits((rng.normal() * 0.7) as f32).to_le_bytes())
        .collect()
}

fn row16(rng: &mut Rng, pos: i32, kv_len: i32) -> Row16Bytes {
    let mut step = StepParams::new(
        1,
        pos.clamp(0, crate::kernels::cuda::resident::step_params::POS_MAX),
    )
    .expect("step")
    .to_bytes()
    .to_vec();
    step[4..8].copy_from_slice(&pos.to_le_bytes());
    step[8..12].copy_from_slice(&kv_len.to_le_bytes());
    Row16Bytes {
        k: plane16(rng),
        v: plane16(rng),
        step,
    }
}

struct Row16Buffers {
    k: DeviceBuffer,
    v: DeviceBuffer,
    step: DeviceBuffer,
}

fn upload_row16(rig: &Rig, row: &Row16Bytes) -> Row16Buffers {
    Row16Buffers {
        k: rig.up_bytes(&row.k),
        v: rig.up_bytes(&row.v),
        step: rig.up_bytes(&row.step),
    }
}

/// The table record of an fp16 row. The scale fields are not read and name the first words of
/// the planes.
fn kv_row16(buffers: &Row16Buffers) -> KvRow<'_> {
    KvRow {
        k_codes: buffers.k.range(0, PLANE16).unwrap(),
        k_scales: buffers.k.range(0, 4).unwrap(),
        v_codes: buffers.v.range(0, PLANE16).unwrap(),
        v_scales: buffers.v.range(0, 4).unwrap(),
        step: buffers.step.range(0, STEP_BYTES).unwrap(),
        cells: CELLS,
    }
}

fn halves(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| testkit::f16_bits(value).to_le_bytes())
        .collect()
}

#[test]
fn the_fp16_append_writes_each_rows_rounded_cell_and_refuses_a_bad_row_alone() {
    if !testkit::device_present("kv16_append_multi against the rounded rows") {
        return;
    }
    let rig = Rig::new();
    let positions = [0, 7, 191, CELLS as i32, -1, 100];
    let n = positions.len();
    let mut rng = Rng::new(0x6d52_0401);
    let rows: Vec<Row16Bytes> = positions
        .iter()
        .map(|&p| row16(&mut rng, p, p + 1))
        .collect();
    let row_floats = N_KV * D;
    let k = normal(&mut rng, n * row_floats, 1.0);
    let v = normal(&mut rng, n * row_floats, 1.0);
    let (k_b, v_b) = (rig.up(&k), rig.up(&v));
    let bufs: Vec<Row16Buffers> = rows.iter().map(|r| upload_row16(&rig, r)).collect();
    let table = rig
        .ctx
        .kv_rows(&bufs.iter().map(kv_row16).collect::<Vec<_>>())
        .expect("table");
    rig.ctx
        .kv16_append_multi(
            &rig.stream,
            Append16MultiCall {
                n_kv_head: N_KV,
                head_dim: D,
                k: k_b.range(0, n * row_floats * 4).unwrap(),
                v: v_b.range(0, n * row_floats * 4).unwrap(),
                rows: &table,
                ring: 0,
            },
        )
        .expect("append");
    for (r, (&pos, row)) in positions.iter().zip(&rows).enumerate() {
        let (mut k_want, mut v_want) = (row.k.clone(), row.v.clone());
        let mut status = 0i32;
        if (0..CELLS as i32).contains(&pos) {
            let at = pos as usize * row_floats * 2;
            let src = r * row_floats..(r + 1) * row_floats;
            k_want[at..at + row_floats * 2].copy_from_slice(&halves(&k[src.clone()]));
            v_want[at..at + row_floats * 2].copy_from_slice(&halves(&v[src]));
        } else {
            status = 4;
        }
        assert_eq!(rig.read(&bufs[r].k, PLANE16), k_want, "k plane, row {r}");
        assert_eq!(rig.read(&bufs[r].v, PLANE16), v_want, "v plane, row {r}");
        let step = rig.read(&bufs[r].step, STEP_BYTES);
        assert_eq!(
            i32::from_le_bytes(step[16..20].try_into().unwrap()),
            status,
            "status word, row {r}"
        );
    }
}

#[test]
fn the_fp16_append_ring_enforces_kmaxcells_cap_and_refuses_bad_rows_alone() {
    if !testkit::device_present("kv16_append_multi ring kMaxCells cap") {
        return;
    }
    const RING: usize = 64;
    // Mirrors native kMaxCells ((1 << 30) - 1).
    const K_MAX_CELLS: i32 = crate::kernels::cuda::resident::step_params::WORD_MAX;
    let rig = Rig::new();
    let positions = [
        0,
        RING as i32,
        K_MAX_CELLS - 1,
        -1,
        K_MAX_CELLS,
        K_MAX_CELLS + 7,
    ];
    let n = positions.len();
    let mut rng = Rng::new(0x6d52_0402);
    let rows: Vec<Row16Bytes> = positions
        .iter()
        .map(|&p| row16(&mut rng, p, p.saturating_add(1)))
        .collect();
    let row_floats = N_KV * D;
    let k = normal(&mut rng, n * row_floats, 1.0);
    let v = normal(&mut rng, n * row_floats, 1.0);
    let (k_b, v_b) = (rig.up(&k), rig.up(&v));
    let bufs: Vec<Row16Buffers> = rows.iter().map(|r| upload_row16(&rig, r)).collect();
    let table = rig
        .ctx
        .kv_rows(&bufs.iter().map(kv_row16).collect::<Vec<_>>())
        .expect("table");
    rig.ctx
        .kv16_append_multi(
            &rig.stream,
            Append16MultiCall {
                n_kv_head: N_KV,
                head_dim: D,
                k: k_b.range(0, n * row_floats * 4).unwrap(),
                v: v_b.range(0, n * row_floats * 4).unwrap(),
                rows: &table,
                ring: RING,
            },
        )
        .expect("append");
    for (r, (&pos, row)) in positions.iter().zip(&rows).enumerate() {
        let (mut k_want, mut v_want) = (row.k.clone(), row.v.clone());
        let mut status = 0i32;
        if (0..K_MAX_CELLS).contains(&pos) {
            let cell = (pos as usize) % RING;
            let at = cell * row_floats * 2;
            let src = r * row_floats..(r + 1) * row_floats;
            k_want[at..at + row_floats * 2].copy_from_slice(&halves(&k[src.clone()]));
            v_want[at..at + row_floats * 2].copy_from_slice(&halves(&v[src]));
        } else {
            status = 4;
        }
        assert_eq!(rig.read(&bufs[r].k, PLANE16), k_want, "k plane, row {r}");
        assert_eq!(rig.read(&bufs[r].v, PLANE16), v_want, "v plane, row {r}");
        let step = rig.read(&bufs[r].step, STEP_BYTES);
        assert_eq!(
            i32::from_le_bytes(step[16..20].try_into().unwrap()),
            status,
            "status word, row {r}"
        );
    }
    rig.ctx.ensure_usable().expect("context stays usable");
}

fn attn16_shape(m: usize) -> AttnShape {
    AttnShape {
        m,
        n_head: N_HEAD,
        n_kv_head: N_KV,
        head_dim: D,
        cache_rows: CELLS,
        ld: ATTN_LD,
    }
}

/// The fp16 decode of `kv_lens.len()` rows in one launch against the single-sequence entry row by row,
/// for each span.
#[test]
fn fp16_decode_rows_are_the_bytes_of_single_row_launches() {
    if !testkit::device_present("attn_decode_multi against single-row calls") {
        return;
    }
    let rig = Rig::new();
    // Every row at a different length, so the split plan differs per row; one is past the cache.
    let kv_lens = [1, 2, 31, 32, 33, 63, 64, 65, 129, 190, 192, 0, 400];
    let n = kv_lens.len();
    let mut rng = Rng::new(0x6d52_0402);
    let rows: Vec<Row16Bytes> = kv_lens
        .iter()
        .map(|&len| row16(&mut rng, (len - 1).max(0), len))
        .collect();
    let q = normal(&mut rng, n * N_HEAD * D, 1.0);
    let proj = normal(&mut rng, n * ATTN_LD, 1.0);
    let (q_b, proj_b) = (rig.up(&q), rig.up(&proj));
    let q_row = N_HEAD * D * 4;
    let split = AttnSplit::STAGE1;
    let proj_bytes = ((n - 1) * ATTN_LD + N_HEAD * 2 * D) * 4;
    for (gated, span) in [
        (true, AttnSpan::FULL),
        (false, AttnSpan::FULL),
        (
            false,
            AttnSpan {
                window: 100,
                ring: 150,
            },
        ),
        (
            true,
            AttnSpan {
                window: 64,
                ring: 0,
            },
        ),
    ] {
        let many: Vec<Row16Buffers> = rows.iter().map(|r| upload_row16(&rig, r)).collect();
        let table = rig
            .ctx
            .kv_rows(&many.iter().map(kv_row16).collect::<Vec<_>>())
            .expect("table");
        let part_bytes = attn_q8_part_bytes(n, N_KV, D, split.max_splits).unwrap();
        let (part, out) = (
            rig.filled(SENTINEL, part_bytes),
            rig.filled(SENTINEL, n * q_row),
        );
        let proj_range = || gated.then(|| proj_b.range(0, proj_bytes).unwrap());
        rig.ctx
            .attn_decode_multi(
                &rig.stream,
                DecodeMultiCall {
                    shape: decode_shape(n),
                    span,
                    split,
                    scale: 1.0 / 16.0,
                    q: q_b.range(0, n * q_row).unwrap(),
                    proj: proj_range(),
                    rows: &table,
                    part: part.range(0, part_bytes).unwrap(),
                    out: out.range(0, n * q_row).unwrap(),
                },
            )
            .expect("many rows");
        let many_out = rig.read(&out, n * q_row);
        for (r, row) in many.iter().enumerate() {
            let part_1 = attn_q8_part_bytes(1, N_KV, D, split.max_splits).unwrap();
            let (part, out) = (rig.filled(SENTINEL, part_1), rig.filled(SENTINEL, q_row));
            rig.ctx
                .attn_decode(
                    &rig.stream,
                    AttnDecodeCall {
                        shape: attn16_shape(1),
                        span,
                        split,
                        scale: 1.0 / 16.0,
                        q: q_b.range(r * q_row, q_row).unwrap(),
                        proj: gated.then(|| proj_b.range(r * ATTN_LD * 4, ATTN_LD * 4).unwrap()),
                        k_cache: row.k.range(0, PLANE16).unwrap(),
                        v_cache: row.v.range(0, PLANE16).unwrap(),
                        kv_len: row.step.range(8, 4).unwrap(),
                        part: part.range(0, part_1).unwrap(),
                        out: out.range(0, q_row).unwrap(),
                    },
                )
                .expect("single row");
            assert_eq!(
                rig.read(&out, q_row),
                many_out[r * q_row..(r + 1) * q_row],
                "fp16 decode out, gate {gated}, span {span:?}, row {r} (kv_len {})",
                kv_lens[r]
            );
        }
    }
}

#[test]
fn the_fp16_decode_refuses_a_plane_that_is_not_16_byte_aligned() {
    if !testkit::device_present("attn_decode_multi with a misaligned plane") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0x6d52_0403);
    let row = row16(&mut rng, 10, 11);
    let good = upload_row16(&rig, &row);
    // The K plane starts 4 bytes into its allocation: the table accepts it, the decode must not.
    let wide = rig.up_bytes(&[row.k.clone(), vec![0; 16]].concat());
    let rows = [KvRow {
        k_codes: wide.range(4, PLANE16).unwrap(),
        ..kv_row16(&good)
    }];
    let table = rig
        .ctx
        .kv_rows(&rows)
        .expect("the table takes 4-byte planes");
    let q = rig.up(&normal(&mut rng, N_HEAD * D, 1.0));
    let q_row = N_HEAD * D * 4;
    let split = AttnSplit::STAGE1;
    let part_bytes = attn_q8_part_bytes(1, N_KV, D, split.max_splits).unwrap();
    let (part, out) = (
        rig.filled(SENTINEL, part_bytes),
        rig.filled(SENTINEL, q_row),
    );
    let call = |table: &super::KvRows<'_>| {
        rig.ctx.attn_decode_multi(
            &rig.stream,
            DecodeMultiCall {
                shape: decode_shape(1),
                span: AttnSpan::FULL,
                split,
                scale: 1.0 / 16.0,
                q: q.range(0, q_row).unwrap(),
                proj: None,
                rows: table,
                part: part.range(0, part_bytes).unwrap(),
                out: out.range(0, q_row).unwrap(),
            },
        )
    };
    assert!(call(&table).is_err(), "a plane at offset 4 is refused");
    let aligned = rig.ctx.kv_rows(&[kv_row16(&good)]).expect("table");
    call(&aligned).expect("a 16-byte aligned plane decodes");
    // The append stores halves and accepts a 4-byte plane.
    let k = rig.up(&normal(&mut rng, N_KV * D, 1.0));
    let v = rig.up(&normal(&mut rng, N_KV * D, 1.0));
    rig.ctx
        .kv16_append_multi(
            &rig.stream,
            Append16MultiCall {
                n_kv_head: N_KV,
                head_dim: D,
                k: k.range(0, N_KV * D * 4).unwrap(),
                v: v.range(0, N_KV * D * 4).unwrap(),
                rows: &table,
                ring: 0,
            },
        )
        .expect("the append takes a 4-byte plane");
}

#[test]
fn attn_prep_multi_with_yarn_inv_freq_matches_single_row_at_300k() {
    if !testkit::device_present("attn_prep_multi_with_yarn_inv_freq_matches_single_row_at_300k") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0x512c_3000);
    let positions = [300_000_i32, 524_287_i32];
    let n = positions.len();
    const CELLS_512K: usize = 524_288;
    let proj = normal(&mut rng, n * ATTN_LD, 1.0);
    let q_norm: Vec<f32> = normal(&mut rng, D, 0.2).iter().map(|v| v + 1.0).collect();
    let k_norm: Vec<f32> = normal(&mut rng, D, 0.2).iter().map(|v| v + 1.0).collect();
    let (proj_b, qn_b, kn_b) = (rig.up(&proj), rig.up(&q_norm), rig.up(&k_norm));
    let policy = crate::family::yarn_policy::YarnPolicy::yarn(
        "qwen35moe",
        64,
        f64::from(ROPE.rope_base),
        2.0,
        262_144,
        32.0,
        1.0,
        1.0,
    )
    .expect("yarn policy");
    let inv_buf = crate::family::yarn_policy::upload_opt_inv_freq(&rig.ctx, Some(&policy))
        .expect("upload inv_freq")
        .expect("some inv_freq");
    let inv_range = inv_buf.range(0, inv_buf.bytes()).unwrap();

    // Build KvRows with CELLS_512K logical capacity and positions 300_000 / 524_287.
    let mut bufs = Vec::with_capacity(n);
    for &p in &positions {
        let mut step_bytes = [0u8; STEP_BYTES];
        step_bytes[4..8].copy_from_slice(&p.to_le_bytes());
        step_bytes[8..12].copy_from_slice(&(p + 1).to_le_bytes());
        bufs.push((
            rig.ctx.allocate(64).unwrap(),
            rig.ctx.allocate(64).unwrap(),
            rig.ctx.allocate(64).unwrap(),
            rig.ctx.allocate(64).unwrap(),
            rig.up_bytes(&step_bytes),
        ));
    }
    let kv_rows: Vec<KvRow<'_>> = bufs
        .iter()
        .map(|(kc, ks, vc, vs, st)| KvRow {
            k_codes: kc.range(0, 64).unwrap(),
            k_scales: ks.range(0, 64).unwrap(),
            v_codes: vc.range(0, 64).unwrap(),
            v_scales: vs.range(0, 64).unwrap(),
            step: st.range(0, STEP_BYTES).unwrap(),
            cells: CELLS_512K,
        })
        .collect();
    let table = rig.ctx.kv_rows(&kv_rows).expect("kv table");

    let q_row = N_HEAD * D * 4;
    let kv_row_bytes = N_KV * D * 4;
    let proj_bytes = ((n - 1) * ATTN_LD + ATTN_LD) * 4;
    let (q_m, k_m, v_m) = (
        rig.filled(SENTINEL, n * q_row),
        rig.filled(SENTINEL, n * kv_row_bytes),
        rig.filled(SENTINEL, n * kv_row_bytes),
    );
    let (q_base, k_base, v_base) = (
        rig.filled(SENTINEL, n * q_row),
        rig.filled(SENTINEL, n * kv_row_bytes),
        rig.filled(SENTINEL, n * kv_row_bytes),
    );

    // Short inv_freq must be refused.
    assert!(
        rig.ctx
            .attn_prep_multi(
                &rig.stream,
                PrepMultiCall {
                    n_head: N_HEAD,
                    n_kv_head: N_KV,
                    head_dim: D,
                    n_rot: 64,
                    ld: ATTN_LD,
                    rope: ROPE,
                    proj: proj_b.range(0, proj_bytes).unwrap(),
                    norms: Some((qn_b.range(0, D * 4).unwrap(), kn_b.range(0, D * 4).unwrap())),
                    k_rows: k_m.range(0, n * kv_row_bytes).unwrap(),
                    v_rows: v_m.range(0, n * kv_row_bytes).unwrap(),
                    q: q_m.range(0, n * q_row).unwrap(),
                    ring: 0,
                    rows: &table,
                    inv_freq: Some(inv_buf.range(0, 31 * 4).unwrap()),
                },
            )
            .is_err()
    );

    rig.ctx
        .attn_prep_multi(
            &rig.stream,
            PrepMultiCall {
                n_head: N_HEAD,
                n_kv_head: N_KV,
                head_dim: D,
                n_rot: 64,
                ld: ATTN_LD,
                rope: ROPE,
                proj: proj_b.range(0, proj_bytes).unwrap(),
                norms: Some((qn_b.range(0, D * 4).unwrap(), kn_b.range(0, D * 4).unwrap())),
                k_rows: k_m.range(0, n * kv_row_bytes).unwrap(),
                v_rows: v_m.range(0, n * kv_row_bytes).unwrap(),
                q: q_m.range(0, n * q_row).unwrap(),
                ring: 0,
                rows: &table,
                inv_freq: Some(inv_range),
            },
        )
        .expect("prep multi yarn");
    rig.ctx
        .attn_prep_multi(
            &rig.stream,
            PrepMultiCall {
                n_head: N_HEAD,
                n_kv_head: N_KV,
                head_dim: D,
                n_rot: 64,
                ld: ATTN_LD,
                rope: ROPE,
                proj: proj_b.range(0, proj_bytes).unwrap(),
                norms: Some((qn_b.range(0, D * 4).unwrap(), kn_b.range(0, D * 4).unwrap())),
                k_rows: k_base.range(0, n * kv_row_bytes).unwrap(),
                v_rows: v_base.range(0, n * kv_row_bytes).unwrap(),
                q: q_base.range(0, n * q_row).unwrap(),
                ring: 0,
                rows: &table,
                inv_freq: None,
            },
        )
        .expect("prep multi unscaled");

    // Compare each row against single-row attn_prep_rows with the same YaRN inv_freq.
    let (q_s, k_s, v_s) = (
        rig.filled(SENTINEL, n * q_row),
        rig.filled(SENTINEL, n * kv_row_bytes),
        rig.filled(SENTINEL, n * kv_row_bytes),
    );
    for (r, &p) in positions.iter().enumerate() {
        let st = &bufs[r].4;
        rig.ctx
            .attn_prep_rows(
                &rig.stream,
                AttnPrepRowsCall {
                    shape: AttnPrepShape {
                        m: 1,
                        n_head: N_HEAD,
                        n_kv_head: N_KV,
                        head_dim: D,
                        n_rot: 64,
                        has_gate: true,
                        slot: SlotMode::Position,
                        rows: CELLS_512K,
                        ld: ATTN_LD,
                    },
                    rope: ROPE,
                    admit_pos: p as usize,
                    proj: proj_b.range(r * ATTN_LD * 4, ATTN_LD * 4).unwrap(),
                    norms: Some((qn_b.range(0, D * 4).unwrap(), kn_b.range(0, D * 4).unwrap())),
                    k_rows: k_s.range(r * kv_row_bytes, kv_row_bytes).unwrap(),
                    v_rows: v_s.range(r * kv_row_bytes, kv_row_bytes).unwrap(),
                    q: q_s.range(r * q_row, q_row).unwrap(),
                    pos: st.range(4, 4).unwrap(),
                    status: st.range(16, 4).unwrap(),
                    inv_freq: Some(inv_range),
                },
            )
            .expect("single-row attn_prep_rows yarn");
    }
    rig.stream.synchronize().unwrap();
    let (got_q, ref_q) = (rig.read(&q_m, n * q_row), rig.read(&q_s, n * q_row));
    let (got_k, ref_k) = (
        rig.read(&k_m, n * kv_row_bytes),
        rig.read(&k_s, n * kv_row_bytes),
    );
    let (got_v, ref_v) = (
        rig.read(&v_m, n * kv_row_bytes),
        rig.read(&v_s, n * kv_row_bytes),
    );
    assert_eq!(
        got_q, ref_q,
        "attn_prep_multi YaRN q differs from single-row"
    );
    assert_eq!(
        got_k, ref_k,
        "attn_prep_multi YaRN k differs from single-row"
    );
    assert_eq!(
        got_v, ref_v,
        "attn_prep_multi YaRN v differs from single-row"
    );
    assert_ne!(
        got_q,
        rig.read(&q_base, n * q_row),
        "YaRN q must differ from unscaled q at 300K/512K"
    );
}

/// The layer kind without per-head query and key norms: the rope turns the projection as is. The
/// single-row entry is the reference of the many-rows one. The first query head of the first row is
/// the host rotation of the same projection floats.
#[test]
fn attn_prep_without_norms_matches_single_row_and_the_host_rotation() {
    if !testkit::device_present("attn_prep_without_norms_matches_single_row_and_the_host_rotation")
    {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0x0e0e_0a0a);
    let positions = [5_i32, 70_i32];
    let n = positions.len();
    let rows: Vec<RowBytes> = positions
        .iter()
        .map(|&p| row_bytes(&mut rng, p, p + 1))
        .collect();
    let proj = normal(&mut rng, n * ATTN_LD, 1.0);
    let proj_b = rig.up(&proj);
    let q_row = N_HEAD * D * 4;
    let kv_row_bytes = N_KV * D * 4;
    let many: Vec<RowBuffers> = rows.iter().map(|r| upload_row(&rig, r)).collect();
    let table = rig
        .ctx
        .kv_rows(&many.iter().map(kv_row).collect::<Vec<_>>())
        .expect("kv table");
    let (q_m, k_m, v_m) = (
        rig.filled(SENTINEL, n * q_row),
        rig.filled(SENTINEL, n * kv_row_bytes),
        rig.filled(SENTINEL, n * kv_row_bytes),
    );
    rig.ctx
        .attn_prep_multi(
            &rig.stream,
            PrepMultiCall {
                n_head: N_HEAD,
                n_kv_head: N_KV,
                head_dim: D,
                n_rot: 64,
                ld: ATTN_LD,
                rope: ROPE,
                proj: proj_b.range(0, n * ATTN_LD * 4).unwrap(),
                norms: None,
                k_rows: k_m.range(0, n * kv_row_bytes).unwrap(),
                v_rows: v_m.range(0, n * kv_row_bytes).unwrap(),
                q: q_m.range(0, n * q_row).unwrap(),
                ring: 0,
                rows: &table,
                inv_freq: None,
            },
        )
        .expect("prep many without norms");
    let (q_s, k_s, v_s) = (
        rig.filled(SENTINEL, n * q_row),
        rig.filled(SENTINEL, n * kv_row_bytes),
        rig.filled(SENTINEL, n * kv_row_bytes),
    );
    for (r, &p) in positions.iter().enumerate() {
        rig.ctx
            .attn_prep_rows(
                &rig.stream,
                AttnPrepRowsCall {
                    shape: AttnPrepShape {
                        m: 1,
                        n_head: N_HEAD,
                        n_kv_head: N_KV,
                        head_dim: D,
                        n_rot: 64,
                        has_gate: true,
                        slot: SlotMode::Position,
                        rows: CELLS,
                        ld: ATTN_LD,
                    },
                    rope: ROPE,
                    admit_pos: p as usize,
                    proj: proj_b.range(r * ATTN_LD * 4, ATTN_LD * 4).unwrap(),
                    norms: None,
                    k_rows: k_s.range(r * kv_row_bytes, kv_row_bytes).unwrap(),
                    v_rows: v_s.range(r * kv_row_bytes, kv_row_bytes).unwrap(),
                    q: q_s.range(r * q_row, q_row).unwrap(),
                    pos: many[r].step.range(4, 4).unwrap(),
                    status: many[r].step.range(16, 4).unwrap(),
                    inv_freq: None,
                },
            )
            .expect("single row without norms");
    }
    for (name, got, want, len) in [
        ("q", &q_m, &q_s, n * q_row),
        ("k", &k_m, &k_s, n * kv_row_bytes),
        ("v", &v_m, &v_s, n * kv_row_bytes),
    ] {
        assert_eq!(
            rig.read(got, len),
            rig.read(want, len),
            "{name} without norms: many rows differ from single rows"
        );
    }
    let got = rig.read(&q_m, q_row);
    for d in 0..D {
        let want = if d < 64 {
            let half = 32;
            let i = d % half;
            let theta =
                f64::from(positions[0]) * f64::from(ROPE.rope_base).powf(-2.0 * i as f64 / 64.0);
            let (sn, cs) = theta.sin_cos();
            let (x0, x1) = (f64::from(proj[i]), f64::from(proj[i + half]));
            if d < half {
                x0 * cs - x1 * sn
            } else {
                x0 * sn + x1 * cs
            }
        } else {
            f64::from(proj[d])
        };
        let got = f32::from_le_bytes(got[d * 4..d * 4 + 4].try_into().unwrap());
        assert!(
            (f64::from(got) - want).abs() <= 1e-5,
            "q[{d}] is {got}, the rotation of the projection is {want}"
        );
    }
}

#[test]
fn attn_prep_multi_ring_mode_allows_wrap_and_refuses_max_cells() {
    if !testkit::device_present("attn_prep_multi_ring_mode_allows_wrap_and_refuses_max_cells") {
        return;
    }
    const RING: usize = 64;
    const RING_CELLS: usize = 128;
    const MAX_CELLS: i32 = (1 << 30) - 1;
    let rig = Rig::new();
    let mut rng = Rng::new(0x6d52_0e01);
    let positions = [150_i32, MAX_CELLS];
    let n = positions.len();
    let proj = normal(&mut rng, n * ATTN_LD, 1.0);
    let q_norm: Vec<f32> = normal(&mut rng, D, 0.2).iter().map(|v| v + 1.0).collect();
    let k_norm: Vec<f32> = normal(&mut rng, D, 0.2).iter().map(|v| v + 1.0).collect();
    let (proj_b, qn_b, kn_b) = (rig.up(&proj), rig.up(&q_norm), rig.up(&k_norm));
    let make_bufs = || -> Vec<_> {
        positions
            .iter()
            .map(|&p| {
                let mut step_bytes = [0u8; STEP_BYTES];
                step_bytes[4..8].copy_from_slice(&p.to_le_bytes());
                (
                    rig.ctx.allocate(64).unwrap(),
                    rig.ctx.allocate(64).unwrap(),
                    rig.ctx.allocate(64).unwrap(),
                    rig.ctx.allocate(64).unwrap(),
                    rig.up_bytes(&step_bytes),
                )
            })
            .collect()
    };
    let many_bufs = make_bufs();
    let kv_rows: Vec<KvRow<'_>> = many_bufs
        .iter()
        .map(|(kc, ks, vc, vs, st)| KvRow {
            k_codes: kc.range(0, 64).unwrap(),
            k_scales: ks.range(0, 64).unwrap(),
            v_codes: vc.range(0, 64).unwrap(),
            v_scales: vs.range(0, 64).unwrap(),
            step: st.range(0, STEP_BYTES).unwrap(),
            cells: RING_CELLS,
        })
        .collect();
    let table = rig.ctx.kv_rows(&kv_rows).expect("kv table");
    let q_row = N_HEAD * D * 4;
    let kv_row_bytes = N_KV * D * 4;
    let (q_m, k_m, v_m) = (
        rig.filled(SENTINEL, n * q_row),
        rig.filled(SENTINEL, n * kv_row_bytes),
        rig.filled(SENTINEL, n * kv_row_bytes),
    );
    let err = rig
        .ctx
        .attn_prep_multi(
            &rig.stream,
            PrepMultiCall {
                n_head: N_HEAD,
                n_kv_head: N_KV,
                head_dim: D,
                n_rot: 64,
                ld: ATTN_LD,
                rope: ROPE,
                proj: proj_b.range(0, n * ATTN_LD * 4).unwrap(),
                norms: Some((qn_b.range(0, D * 4).unwrap(), kn_b.range(0, D * 4).unwrap())),
                k_rows: k_m.range(0, n * kv_row_bytes).unwrap(),
                v_rows: v_m.range(0, n * kv_row_bytes).unwrap(),
                q: q_m.range(0, n * q_row).unwrap(),
                ring: RING_CELLS + 1,
                rows: &table,
                inv_freq: None,
            },
        )
        .expect_err("ring > cells must refuse on the host");
    assert!(
        matches!(err, crate::EngError::BadRequest(_)),
        "expected BadRequest, got {err:?}"
    );
    rig.ctx
        .ensure_usable()
        .expect("host refusal must not latch TERMINAL");
    let st1_pre = rig.read(&many_bufs[1].4, STEP_BYTES);
    assert_eq!(
        u32::from_le_bytes(st1_pre[16..20].try_into().unwrap()),
        0,
        "host refusal must not mutate row status"
    );
    assert!(
        rig.read(&q_m, n * q_row).iter().all(|&b| b == SENTINEL),
        "host refusal must not write q"
    );

    rig.ctx
        .attn_prep_multi(
            &rig.stream,
            PrepMultiCall {
                n_head: N_HEAD,
                n_kv_head: N_KV,
                head_dim: D,
                n_rot: 64,
                ld: ATTN_LD,
                rope: ROPE,
                proj: proj_b.range(0, n * ATTN_LD * 4).unwrap(),
                norms: Some((qn_b.range(0, D * 4).unwrap(), kn_b.range(0, D * 4).unwrap())),
                k_rows: k_m.range(0, n * kv_row_bytes).unwrap(),
                v_rows: v_m.range(0, n * kv_row_bytes).unwrap(),
                q: q_m.range(0, n * q_row).unwrap(),
                ring: RING,
                rows: &table,
                inv_freq: None,
            },
        )
        .expect("prep many with ring");

    let single_bufs = make_bufs();
    let (q_s, k_s, v_s) = (
        rig.filled(SENTINEL, n * q_row),
        rig.filled(SENTINEL, n * kv_row_bytes),
        rig.filled(SENTINEL, n * kv_row_bytes),
    );
    for (r, (_, _, _, _, step)) in single_bufs.iter().enumerate() {
        rig.ctx
            .attn_prep_rows(
                &rig.stream,
                AttnPrepRowsCall {
                    shape: AttnPrepShape {
                        m: 1,
                        n_head: N_HEAD,
                        n_kv_head: N_KV,
                        head_dim: D,
                        n_rot: 64,
                        has_gate: true,
                        // `attn_prep_rows` only accepts `SlotMode::Position`; `rows: 256` (> 150)
                        // computes the bitwise f32 reference for row 0 (`pos = 150`) and still
                        // refuses row 1 (`pos = MAX_CELLS`).
                        slot: SlotMode::Position,
                        rows: 256,
                        ld: ATTN_LD,
                    },
                    rope: ROPE,
                    admit_pos: 0,
                    proj: proj_b.range(r * ATTN_LD * 4, ATTN_LD * 4).unwrap(),
                    norms: Some((qn_b.range(0, D * 4).unwrap(), kn_b.range(0, D * 4).unwrap())),
                    k_rows: k_s.range(r * kv_row_bytes, kv_row_bytes).unwrap(),
                    v_rows: v_s.range(r * kv_row_bytes, kv_row_bytes).unwrap(),
                    q: q_s.range(r * q_row, q_row).unwrap(),
                    pos: step.range(4, 4).unwrap(),
                    status: step.range(16, 4).unwrap(),
                    inv_freq: None,
                },
            )
            .expect("single ring row");
    }
    for (name, got, want, len) in [
        ("q", &q_m, &q_s, n * q_row),
        ("k", &k_m, &k_s, n * kv_row_bytes),
        ("v", &v_m, &v_s, n * kv_row_bytes),
    ] {
        assert_eq!(
            rig.read(got, len),
            rig.read(want, len),
            "{name} ring parity"
        );
    }
    let st0 = rig.read(&many_bufs[0].4, STEP_BYTES);
    let st1 = rig.read(&many_bufs[1].4, STEP_BYTES);
    assert_eq!(
        u32::from_le_bytes(st0[16..20].try_into().unwrap()),
        0,
        "wrapped ring row must keep status 0"
    );
    assert_eq!(
        u32::from_le_bytes(st1[16..20].try_into().unwrap()),
        4,
        "kMaxCells ring row must set status mask 4"
    );
    let q_bytes = rig.read(&q_m, n * q_row);
    let (q_words, q_rem) = q_bytes[q_row..].as_chunks::<4>();
    assert!(q_rem.is_empty());
    assert!(
        q_words.iter().all(|w| *w == [0, 0, 192, 127]),
        "kMaxCells ring row must write quiet NaN q"
    );
}

struct G16NopeFixture<'a> {
    rig: &'a Rig,
    proj_b: DeviceBuffer,
    qn_b: DeviceBuffer,
    kn_b: DeviceBuffer,
    split: AttnSplit,
    scale: f32,
    q8_row_bytes: usize,
}

const G16_HEAD: usize = 32;
const G16_KV: usize = 2;
const G16_D: usize = 128;
const G16_CELLS: usize = 2112;
const G16_LD: usize = (G16_HEAD * 2 + G16_KV * 2) * G16_D;
const G16_CODE_BYTES: usize = G16_KV * G16_CELLS * G16_D;
const G16_SCALE_BYTES: usize = G16_KV * G16_CELLS * (G16_D / 32) * 2;
const G16_Q_ROW: usize = G16_HEAD * G16_D * 4;
const G16_KV_ROW: usize = G16_KV * G16_D * 4;

fn g16_nope_row_bytes(rng: &mut Rng, pos: i32) -> RowBytes {
    let mut step = StepParams::new(1, pos).expect("step").to_bytes().to_vec();
    step[4..8].copy_from_slice(&pos.to_le_bytes());
    step[8..12].copy_from_slice(&(pos + 1).to_le_bytes());
    let k_codes = (0..G16_CODE_BYTES)
        .map(|_| (rng.below(255) as i32 - 127) as i8 as u8)
        .collect();
    let k_scales = (0..G16_SCALE_BYTES / 2)
        .flat_map(|_| testkit::f16_bits(0.004 + 0.03 * rng.unit() as f32).to_le_bytes())
        .collect();
    let v_codes = (0..G16_CODE_BYTES)
        .map(|_| (rng.below(255) as i32 - 127) as i8 as u8)
        .collect();
    let v_scales = (0..G16_SCALE_BYTES / 2)
        .flat_map(|_| testkit::f16_bits(0.004 + 0.03 * rng.unit() as f32).to_le_bytes())
        .collect();
    RowBytes {
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        step,
    }
}

struct G16NopeMultiOut<'a> {
    q: &'a [u8],
    k: &'a [u8],
    v: &'a [u8],
    out: &'a [u8],
    q8: &'a [u8],
}

fn check_g16_nope_single_row(
    fx: &G16NopeFixture<'_>,
    r: usize,
    many_row: &RowBuffers,
    row: &RowBuffers,
    multi_out: G16NopeMultiOut<'_>,
) -> (f32, i32) {
    use crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for;

    let G16NopeMultiOut {
        q: q_many,
        k: k_many,
        v: v_many,
        out: out_many,
        q8: q8_many,
    } = multi_out;
    let rig = fx.rig;
    let short_split = AttnSplit {
        max_splits: 1,
        min_keys: AttnSplit::Q8.min_keys,
    };
    let part_bytes_1 = attn_q8_part_bytes_for(1, G16_HEAD, G16_D, fx.split.max_splits).unwrap();
    let part_bytes_short = attn_q8_part_bytes_for(1, G16_HEAD, G16_D, 1).unwrap();
    let (q, k, v) = (
        rig.filled(SENTINEL, G16_Q_ROW),
        rig.filled(SENTINEL, G16_KV_ROW),
        rig.filled(SENTINEL, G16_KV_ROW),
    );
    let (part, out) = (
        rig.filled(SENTINEL, part_bytes_1),
        rig.filled(SENTINEL, G16_Q_ROW),
    );
    let (part_s, out_s, q8_s) = (
        rig.filled(SENTINEL, part_bytes_short),
        rig.filled(SENTINEL, G16_Q_ROW),
        rig.filled(SENTINEL, fx.q8_row_bytes),
    );
    let proj_row = fx.proj_b.range(r * G16_LD * 4, G16_LD * 4).unwrap();
    rig.ctx
        .attn_prep_rows(
            &rig.stream,
            AttnPrepRowsCall {
                shape: AttnPrepShape {
                    m: 1,
                    n_head: G16_HEAD,
                    n_kv_head: G16_KV,
                    head_dim: G16_D,
                    n_rot: 0,
                    has_gate: true,
                    slot: SlotMode::Position,
                    rows: G16_CELLS,
                    ld: G16_LD,
                },
                rope: ROPE,
                admit_pos: 0,
                proj: proj_row,
                norms: Some((
                    fx.qn_b.range(0, G16_D * 4).unwrap(),
                    fx.kn_b.range(0, G16_D * 4).unwrap(),
                )),
                k_rows: k.range(0, G16_KV_ROW).unwrap(),
                v_rows: v.range(0, G16_KV_ROW).unwrap(),
                q: q.range(0, G16_Q_ROW).unwrap(),
                pos: row.step.range(4, 4).unwrap(),
                status: row.step.range(16, 4).unwrap(),
                inv_freq: None,
            },
        )
        .expect("prep single g16 nope");
    rig.ctx
        .kv8_append(
            &rig.stream,
            Kv8Shape::linear(1, G16_KV, G16_D, G16_CELLS, Kv8CodeScale::StoredHalf),
            Kv8Data {
                k: k.range(0, G16_KV_ROW).unwrap(),
                v: v.range(0, G16_KV_ROW).unwrap(),
                k_codes: row.k_codes.range(0, G16_CODE_BYTES).unwrap(),
                k_scales: row.k_scales.range(0, G16_SCALE_BYTES).unwrap(),
                v_codes: row.v_codes.range(0, G16_CODE_BYTES).unwrap(),
                v_scales: row.v_scales.range(0, G16_SCALE_BYTES).unwrap(),
            },
            row.step.range(4, 4).unwrap(),
            row.step.range(16, 4).unwrap(),
        )
        .expect("append single g16 nope");
    let call_base = AttnQ8Shape {
        m: 1,
        n_head: G16_HEAD,
        n_kv_head: G16_KV,
        head_dim: G16_D,
        cells: G16_CELLS,
        ld: G16_LD,
    };
    rig.ctx
        .attn_decode_q8(
            &rig.stream,
            AttnDecodeQ8Call {
                shape: call_base,
                span: AttnSpan::FULL,
                split: fx.split,
                scale: fx.scale,
                q: q.range(0, G16_Q_ROW).unwrap(),
                proj: Some(proj_row),
                k_codes: row.k_codes.range(0, G16_CODE_BYTES).unwrap(),
                k_scales: row.k_scales.range(0, G16_SCALE_BYTES).unwrap(),
                v_codes: row.v_codes.range(0, G16_CODE_BYTES).unwrap(),
                v_scales: row.v_scales.range(0, G16_SCALE_BYTES).unwrap(),
                kv_len: row.step.range(8, 4).unwrap(),
                part: part.range(0, part_bytes_1).unwrap(),
                out: out.range(0, G16_Q_ROW).unwrap(),
            },
        )
        .expect("decode single g16 nope");
    rig.ctx
        .attn_decode_q8_with_q8(
            &rig.stream,
            AttnDecodeQ8Call {
                shape: call_base,
                span: AttnSpan::FULL,
                split: short_split,
                scale: fx.scale,
                q: q.range(0, G16_Q_ROW).unwrap(),
                proj: Some(proj_row),
                k_codes: row.k_codes.range(0, G16_CODE_BYTES).unwrap(),
                k_scales: row.k_scales.range(0, G16_SCALE_BYTES).unwrap(),
                v_codes: row.v_codes.range(0, G16_CODE_BYTES).unwrap(),
                v_scales: row.v_scales.range(0, G16_SCALE_BYTES).unwrap(),
                kv_len: row.step.range(8, 4).unwrap(),
                part: part_s.range(0, part_bytes_short).unwrap(),
                out: out_s.range(0, G16_Q_ROW).unwrap(),
            },
            Some(q8_s.range(0, fx.q8_row_bytes).unwrap()),
            None,
            None,
        )
        .expect("decode short_k g16 nope");
    assert_eq!(
        rig.read(&q, G16_Q_ROW),
        q_many[r * G16_Q_ROW..(r + 1) * G16_Q_ROW],
        "g16 nope q row {r}"
    );
    assert_eq!(
        rig.read(&k, G16_KV_ROW),
        k_many[r * G16_KV_ROW..(r + 1) * G16_KV_ROW],
        "g16 nope k_rows row {r}"
    );
    assert_eq!(
        rig.read(&v, G16_KV_ROW),
        v_many[r * G16_KV_ROW..(r + 1) * G16_KV_ROW],
        "g16 nope v_rows row {r}"
    );
    assert_eq!(
        rig.read(&out, G16_Q_ROW),
        out_many[r * G16_Q_ROW..(r + 1) * G16_Q_ROW],
        "g16 nope multi vs single split out row {r}"
    );
    for (name, x, y, len) in [
        ("k_codes", &many_row.k_codes, &row.k_codes, G16_CODE_BYTES),
        (
            "k_scales",
            &many_row.k_scales,
            &row.k_scales,
            G16_SCALE_BYTES,
        ),
        ("v_codes", &many_row.v_codes, &row.v_codes, G16_CODE_BYTES),
        (
            "v_scales",
            &many_row.v_scales,
            &row.v_scales,
            G16_SCALE_BYTES,
        ),
        ("step", &many_row.step, &row.step, STEP_BYTES),
    ] {
        assert_eq!(
            rig.read(x, len),
            rig.read(y, len),
            "g16 nope {name} row {r}"
        );
    }
    let multi_f32 = testkit::floats(&out_many[r * G16_Q_ROW..(r + 1) * G16_Q_ROW]);
    let short_f32 = testkit::floats(&rig.read(&out_s, G16_Q_ROW));
    let max_err = multi_f32
        .iter()
        .zip(&short_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let q8_ref = &q8_many[r * fx.q8_row_bytes..(r + 1) * fx.q8_row_bytes];
    let q8_dir = rig.read(&q8_s, fx.q8_row_bytes);
    let max_q_diff = q8_ref
        .as_chunks::<36>()
        .0
        .iter()
        .zip(q8_dir.as_chunks::<36>().0)
        .flat_map(|(a, b)| {
            a[4..]
                .iter()
                .zip(&b[4..])
                .map(|(&x, &y)| (i32::from(x as i8) - i32::from(y as i8)).abs())
        })
        .max()
        .unwrap_or(0);
    (max_err, max_q_diff)
}

#[test]
fn g16_d128_nope_multi_rows_match_single_row_and_measure_short_k_drift() {
    use crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for;
    use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};

    if !testkit::device_present("g16 d128 nope multi-row q8 parity") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0x5040_1612_8000_0001);
    let positions = [48i32, 49, 55, 130];
    let n = positions.len();
    let rows: Vec<RowBytes> = positions
        .iter()
        .map(|&p| g16_nope_row_bytes(&mut rng, p))
        .collect();
    let proj = normal(&mut rng, n * G16_LD, 1.0);
    let q_norm: Vec<f32> = normal(&mut rng, G16_D, 0.2)
        .iter()
        .map(|v| v + 1.0)
        .collect();
    let k_norm: Vec<f32> = normal(&mut rng, G16_D, 0.2)
        .iter()
        .map(|v| v + 1.0)
        .collect();
    let fx = G16NopeFixture {
        rig: &rig,
        proj_b: rig.up(&proj),
        qn_b: rig.up(&q_norm),
        kn_b: rig.up(&k_norm),
        split: AttnSplit::Q8,
        scale: (G16_D as f32).sqrt().recip(),
        q8_row_bytes: q8_1_bytes(G16_HEAD * G16_D, 1).unwrap(),
    };
    let proj_bytes = n * G16_LD * 4;
    let part_bytes = attn_q8_part_bytes_for(n, G16_HEAD, G16_D, fx.split.max_splits).unwrap();
    let many: Vec<RowBuffers> = rows.iter().map(|r| upload_row(&rig, r)).collect();
    let kv_rows_many: Vec<KvRow<'_>> = many
        .iter()
        .map(|b| KvRow {
            k_codes: b.k_codes.range(0, G16_CODE_BYTES).unwrap(),
            k_scales: b.k_scales.range(0, G16_SCALE_BYTES).unwrap(),
            v_codes: b.v_codes.range(0, G16_CODE_BYTES).unwrap(),
            v_scales: b.v_scales.range(0, G16_SCALE_BYTES).unwrap(),
            step: b.step.range(0, STEP_BYTES).unwrap(),
            cells: G16_CELLS,
        })
        .collect();
    let table = rig.ctx.kv_rows(&kv_rows_many).expect("kv table");
    let (q_m, k_m, v_m) = (
        rig.filled(SENTINEL, n * G16_Q_ROW),
        rig.filled(SENTINEL, n * G16_KV_ROW),
        rig.filled(SENTINEL, n * G16_KV_ROW),
    );
    let (part_m, out_m) = (
        rig.filled(SENTINEL, part_bytes),
        rig.filled(SENTINEL, n * G16_Q_ROW),
    );
    let q8_m = rig.filled(SENTINEL, n * fx.q8_row_bytes);

    rig.ctx
        .attn_prep_multi(
            &rig.stream,
            PrepMultiCall {
                n_head: G16_HEAD,
                n_kv_head: G16_KV,
                head_dim: G16_D,
                n_rot: 0,
                ld: G16_LD,
                rope: ROPE,
                proj: fx.proj_b.range(0, proj_bytes).unwrap(),
                norms: Some((
                    fx.qn_b.range(0, G16_D * 4).unwrap(),
                    fx.kn_b.range(0, G16_D * 4).unwrap(),
                )),
                k_rows: k_m.range(0, n * G16_KV_ROW).unwrap(),
                v_rows: v_m.range(0, n * G16_KV_ROW).unwrap(),
                q: q_m.range(0, n * G16_Q_ROW).unwrap(),
                ring: 0,
                rows: &table,
                inv_freq: None,
            },
        )
        .expect("prep many g16 nope");
    rig.ctx
        .kv8_append_multi(
            &rig.stream,
            AppendMultiCall {
                shape: Kv8Shape::linear(n, G16_KV, G16_D, G16_CELLS, Kv8CodeScale::StoredHalf),
                k: k_m.range(0, n * G16_KV_ROW).unwrap(),
                v: v_m.range(0, n * G16_KV_ROW).unwrap(),
                rows: &table,
            },
        )
        .expect("append many g16 nope");
    rig.ctx
        .attn_decode_q8_multi(
            &rig.stream,
            DecodeMultiCall {
                shape: AttnQ8Shape {
                    m: n,
                    n_head: G16_HEAD,
                    n_kv_head: G16_KV,
                    head_dim: G16_D,
                    cells: G16_CELLS,
                    ld: G16_LD,
                },
                span: AttnSpan::FULL,
                split: fx.split,
                scale: fx.scale,
                q: q_m.range(0, n * G16_Q_ROW).unwrap(),
                proj: Some(fx.proj_b.range(0, proj_bytes).unwrap()),
                rows: &table,
                part: part_m.range(0, part_bytes).unwrap(),
                out: out_m.range(0, n * G16_Q_ROW).unwrap(),
            },
        )
        .expect("decode many g16 nope");
    rig.ctx
        .quantize_q8_1(
            &rig.stream,
            QuantizeCall {
                x: out_m.range(0, n * G16_Q_ROW).unwrap(),
                y: q8_m.range(0, n * fx.q8_row_bytes).unwrap(),
                k: G16_HEAD * G16_D,
                ncols: n,
            },
        )
        .expect("quantize multi out");
    let (q_many, k_many, v_many, out_many, q8_many) = (
        rig.read(&q_m, n * G16_Q_ROW),
        rig.read(&k_m, n * G16_KV_ROW),
        rig.read(&v_m, n * G16_KV_ROW),
        rig.read(&out_m, n * G16_Q_ROW),
        rig.read(&q8_m, n * fx.q8_row_bytes),
    );
    let single: Vec<RowBuffers> = rows.iter().map(|r| upload_row(&rig, r)).collect();
    let (mut worst_short_f32, mut worst_short_q8_diff) = (0.0f32, 0i32);
    for (r, row) in single.iter().enumerate() {
        let (err, qdiff) = check_g16_nope_single_row(
            &fx,
            r,
            &many[r],
            row,
            G16NopeMultiOut {
                q: &q_many,
                k: &k_many,
                v: &v_many,
                out: &out_many,
                q8: &q8_many,
            },
        );
        worst_short_f32 = worst_short_f32.max(err);
        worst_short_q8_diff = worst_short_q8_diff.max(qdiff);
    }
    eprintln!(
        "g16_d128_nope_multi_rows: bit-exact vs single-row split; vs short_k worst_f32={worst_short_f32:e} worst_q8_diff={worst_short_q8_diff}"
    );
    assert!(
        worst_short_f32 < 1e-5,
        "g16 nope short_k f32 drift {worst_short_f32:e}"
    );
    assert!(
        worst_short_q8_diff <= 1,
        "g16 nope short_k q8_1 diff {worst_short_q8_diff}"
    );
}

/// The single-row launch of one G16 NoPE row under the step's short rule. It calls
/// `attn_decode_q8_with_q8` with the split limit of the position bucket and the packed q8_1
/// output. This is `rotary_row_q8` of a step whose o-projection reads the packed rows. Returns
/// the f32 and q8_1 bytes of the row.
fn g16_single_rule_row(
    fx: &G16NopeFixture<'_>,
    r: usize,
    row: &RowBuffers,
    pos: i32,
) -> (Vec<u8>, Vec<u8>) {
    use crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for;

    let rig = fx.rig;
    let max_splits = short_direct_q8_split_limit(pos as usize, fx.split.max_splits);
    let part_bytes = attn_q8_part_bytes_for(1, G16_HEAD, G16_D, max_splits).unwrap();
    let (q, k, v) = (
        rig.filled(SENTINEL, G16_Q_ROW),
        rig.filled(SENTINEL, G16_KV_ROW),
        rig.filled(SENTINEL, G16_KV_ROW),
    );
    let (part, out, q8) = (
        rig.filled(SENTINEL, part_bytes),
        rig.filled(SENTINEL, G16_Q_ROW),
        rig.filled(SENTINEL, fx.q8_row_bytes),
    );
    let proj_row = fx.proj_b.range(r * G16_LD * 4, G16_LD * 4).unwrap();
    let (k, v) = (
        k.range(0, G16_KV_ROW).unwrap(),
        v.range(0, G16_KV_ROW).unwrap(),
    );
    let (pos_w, status) = (
        row.step.range(4, 4).unwrap(),
        row.step.range(16, 4).unwrap(),
    );
    rig.ctx
        .attn_prep_rows(
            &rig.stream,
            AttnPrepRowsCall {
                shape: AttnPrepShape {
                    m: 1,
                    n_head: G16_HEAD,
                    n_kv_head: G16_KV,
                    head_dim: G16_D,
                    n_rot: 0,
                    has_gate: true,
                    slot: SlotMode::Position,
                    rows: G16_CELLS,
                    ld: G16_LD,
                },
                rope: ROPE,
                admit_pos: 0,
                proj: proj_row,
                norms: Some((
                    fx.qn_b.range(0, G16_D * 4).unwrap(),
                    fx.kn_b.range(0, G16_D * 4).unwrap(),
                )),
                k_rows: k,
                v_rows: v,
                q: q.range(0, G16_Q_ROW).unwrap(),
                pos: pos_w,
                status,
                inv_freq: None,
            },
        )
        .expect("prep single g16 nope rule row");
    rig.ctx
        .kv8_append(
            &rig.stream,
            Kv8Shape::linear(1, G16_KV, G16_D, G16_CELLS, Kv8CodeScale::StoredHalf),
            Kv8Data {
                k,
                v,
                k_codes: row.k_codes.range(0, G16_CODE_BYTES).unwrap(),
                k_scales: row.k_scales.range(0, G16_SCALE_BYTES).unwrap(),
                v_codes: row.v_codes.range(0, G16_CODE_BYTES).unwrap(),
                v_scales: row.v_scales.range(0, G16_SCALE_BYTES).unwrap(),
            },
            pos_w,
            status,
        )
        .expect("append single g16 nope rule row");
    rig.ctx
        .attn_decode_q8_with_q8(
            &rig.stream,
            AttnDecodeQ8Call {
                shape: AttnQ8Shape {
                    m: 1,
                    n_head: G16_HEAD,
                    n_kv_head: G16_KV,
                    head_dim: G16_D,
                    cells: G16_CELLS,
                    ld: G16_LD,
                },
                span: AttnSpan::FULL,
                split: AttnSplit {
                    max_splits,
                    min_keys: AttnSplit::Q8.min_keys,
                },
                scale: fx.scale,
                q: q.range(0, G16_Q_ROW).unwrap(),
                proj: Some(proj_row),
                k_codes: row.k_codes.range(0, G16_CODE_BYTES).unwrap(),
                k_scales: row.k_scales.range(0, G16_SCALE_BYTES).unwrap(),
                v_codes: row.v_codes.range(0, G16_CODE_BYTES).unwrap(),
                v_scales: row.v_scales.range(0, G16_SCALE_BYTES).unwrap(),
                kv_len: row.step.range(8, 4).unwrap(),
                part: part.range(0, part_bytes).unwrap(),
                out: out.range(0, G16_Q_ROW).unwrap(),
            },
            Some(q8.range(0, fx.q8_row_bytes).unwrap()),
            None,
            None,
        )
        .expect("decode single g16 nope rule row");
    (rig.read(&out, G16_Q_ROW), rig.read(&q8, fx.q8_row_bytes))
}

/// Muse Glimmer's full-layer geometry through the short entry of the many-rows launch: 32 heads
/// over 2, head_dim 128, NoPE, gate. The call is the one the step builds (`cells` one). Four
/// rows sit below 256 keys on the short kernel. Three sit above it on the split kernels, which
/// skip the short rows in the same launch. The f32 output and the packed q8_1 must be the bytes
/// of each row's own single-row launch under the same rule. A short row writes its q8 in the
/// kernel. The comparison covers the in-kernel q8 against the row quantizer's.
#[test]
fn g16_d128_nope_short_rows_in_one_launch_are_the_bytes_of_single_row_launches() {
    use crate::kernels::cuda::resident::attn_decode_q8::attn_q8_part_bytes_for;
    use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};

    if !testkit::device_present("g16 d128 nope multi-row short q8 parity") {
        return;
    }
    let rig = Rig::new();
    let mut rng = Rng::new(0x5040_1612_8000_0002);
    let positions = [1i32, 48, 55, 255, 300, 600, 2100];
    let n = positions.len();
    let rows: Vec<RowBytes> = positions
        .iter()
        .map(|&p| g16_nope_row_bytes(&mut rng, p))
        .collect();
    let proj = normal(&mut rng, n * G16_LD, 1.0);
    let q_norm: Vec<f32> = normal(&mut rng, G16_D, 0.2)
        .iter()
        .map(|v| v + 1.0)
        .collect();
    let k_norm: Vec<f32> = normal(&mut rng, G16_D, 0.2)
        .iter()
        .map(|v| v + 1.0)
        .collect();
    let fx = G16NopeFixture {
        rig: &rig,
        proj_b: rig.up(&proj),
        qn_b: rig.up(&q_norm),
        kn_b: rig.up(&k_norm),
        split: AttnSplit::Q8,
        scale: (G16_D as f32).sqrt().recip(),
        q8_row_bytes: q8_1_bytes(G16_HEAD * G16_D, 1).unwrap(),
    };
    let proj_bytes = n * G16_LD * 4;
    let part_bytes = attn_q8_part_bytes_for(n, G16_HEAD, G16_D, fx.split.max_splits).unwrap();
    let many: Vec<RowBuffers> = rows.iter().map(|r| upload_row(&rig, r)).collect();
    let kv_rows_many: Vec<KvRow<'_>> = many
        .iter()
        .map(|b| KvRow {
            k_codes: b.k_codes.range(0, G16_CODE_BYTES).unwrap(),
            k_scales: b.k_scales.range(0, G16_SCALE_BYTES).unwrap(),
            v_codes: b.v_codes.range(0, G16_CODE_BYTES).unwrap(),
            v_scales: b.v_scales.range(0, G16_SCALE_BYTES).unwrap(),
            step: b.step.range(0, STEP_BYTES).unwrap(),
            cells: G16_CELLS,
        })
        .collect();
    let table = rig
        .ctx
        .kv_rows(&kv_rows_many)
        .expect("kv table g16 nope short");
    let (q_m, k_m, v_m) = (
        rig.filled(SENTINEL, n * G16_Q_ROW),
        rig.filled(SENTINEL, n * G16_KV_ROW),
        rig.filled(SENTINEL, n * G16_KV_ROW),
    );
    let (part_m, out_m) = (
        rig.filled(SENTINEL, part_bytes),
        rig.filled(SENTINEL, n * G16_Q_ROW),
    );
    let q8_m = rig.filled(SENTINEL, n * fx.q8_row_bytes);
    rig.ctx
        .attn_prep_multi(
            &rig.stream,
            PrepMultiCall {
                n_head: G16_HEAD,
                n_kv_head: G16_KV,
                head_dim: G16_D,
                n_rot: 0,
                ld: G16_LD,
                rope: ROPE,
                proj: fx.proj_b.range(0, proj_bytes).unwrap(),
                norms: Some((
                    fx.qn_b.range(0, G16_D * 4).unwrap(),
                    fx.kn_b.range(0, G16_D * 4).unwrap(),
                )),
                k_rows: k_m.range(0, n * G16_KV_ROW).unwrap(),
                v_rows: v_m.range(0, n * G16_KV_ROW).unwrap(),
                q: q_m.range(0, n * G16_Q_ROW).unwrap(),
                ring: 0,
                rows: &table,
                inv_freq: None,
            },
        )
        .expect("prep many g16 nope short");
    rig.ctx
        .kv8_append_multi(
            &rig.stream,
            AppendMultiCall {
                shape: Kv8Shape::linear(n, G16_KV, G16_D, G16_CELLS, Kv8CodeScale::StoredHalf),
                k: k_m.range(0, n * G16_KV_ROW).unwrap(),
                v: v_m.range(0, n * G16_KV_ROW).unwrap(),
                rows: &table,
            },
        )
        .expect("append many g16 nope short");
    rig.ctx
        .attn_decode_q8_multi_short(
            &rig.stream,
            DecodeMultiCall {
                shape: AttnQ8Shape {
                    m: n,
                    n_head: G16_HEAD,
                    n_kv_head: G16_KV,
                    head_dim: G16_D,
                    cells: 1,
                    ld: G16_LD,
                },
                span: AttnSpan::FULL,
                split: fx.split,
                scale: fx.scale,
                q: q_m.range(0, n * G16_Q_ROW).unwrap(),
                proj: Some(fx.proj_b.range(0, proj_bytes).unwrap()),
                rows: &table,
                part: part_m.range(0, part_bytes).unwrap(),
                out: out_m.range(0, n * G16_Q_ROW).unwrap(),
            },
        )
        .expect("decode many g16 nope short");
    rig.ctx
        .quantize_q8_1(
            &rig.stream,
            QuantizeCall {
                x: out_m.range(0, n * G16_Q_ROW).unwrap(),
                y: q8_m.range(0, n * fx.q8_row_bytes).unwrap(),
                k: G16_HEAD * G16_D,
                ncols: n,
            },
        )
        .expect("quantize multi out g16 nope short");
    let (out_many, q8_many) = (
        rig.read(&out_m, n * G16_Q_ROW),
        rig.read(&q8_m, n * fx.q8_row_bytes),
    );
    let single: Vec<RowBuffers> = rows.iter().map(|r| upload_row(&rig, r)).collect();
    for (r, row) in single.iter().enumerate() {
        let (out_s, q8_s) = g16_single_rule_row(&fx, r, row, positions[r]);
        assert_eq!(
            out_s,
            out_many[r * G16_Q_ROW..(r + 1) * G16_Q_ROW],
            "g16 nope short multi vs single out row {r} (pos {})",
            positions[r]
        );
        assert_eq!(
            q8_s,
            q8_many[r * fx.q8_row_bytes..(r + 1) * fx.q8_row_bytes],
            "g16 nope short multi vs single q8_1 row {r} (pos {})",
            positions[r]
        );
    }
}
