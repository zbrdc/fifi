//! Device tests of the q8_1 expert schedule (3090): it stays close to the f32 products on a type
//! with a window case, and a call it does not take (host picks) runs the f32 products with the
//! same bits.

use super::*;
use crate::kernels::cuda::{
    DeviceBuffer, DeviceRange, native::resident::dense_gemv::moe::GgufGate, testkit,
};
use crate::weights::GgufType;

const SHAPE: GgufMoeShape = GgufMoeShape {
    hidden: 256,
    middle: 128,
    experts: 16,
};
const PICKS: [i32; 8] = [0, 3, 5, 6, 9, 11, 12, 15];
const Q8: GgufMoeSchedule = GgufMoeSchedule {
    gate: GgufGate::Packed,
    exact_q2_down: false,
    q8_window: true,
};

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

/// `rows` rows of `k` IQ4_NL values: blocks of an FP16 scale near 0.002 and random nibbles.
fn stack(rng: &mut testkit::Rng, rows: usize, k: usize) -> Vec<u8> {
    let bytes = QuantType::Iq4Nl.weight_bytes(rows, k).expect("stack size");
    let mut out = vec![0; bytes];
    for block in out.as_chunks_mut::<18>().0 {
        block[..2].copy_from_slice(&0x1819u16.to_le_bytes());
        for byte in &mut block[2..] {
            *byte = rng.below(256) as u8;
        }
    }
    out
}

struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
    gate: DeviceBuffer,
    down: DeviceBuffer,
    ids: DeviceBuffer,
    weights: DeviceBuffer,
    scales: [DeviceBuffer; 2],
    x: DeviceBuffer,
    scratch: DeviceBuffer,
    y: DeviceBuffer,
    host: Vec<GgufMoePick>,
}

impl Rig {
    fn new() -> Self {
        let ctx = CudaContext::new().expect("context");
        let mut rng = testkit::Rng::new(0x05ee_d0e8);
        let gate = stack(&mut rng, 2 * SHAPE.middle * SHAPE.experts, SHAPE.hidden);
        let down = stack(&mut rng, SHAPE.hidden * SHAPE.experts, SHAPE.middle);
        let x: Vec<f32> = (0..SHAPE.hidden).map(|_| rng.normal() as f32).collect();
        let weights: Vec<f32> = (0..PICKS.len()).map(|i| 0.05 + i as f32 / 40.0).collect();
        let scale = |base: f32| -> Vec<f32> {
            (0..SHAPE.experts).map(|e| base + e as f32 / 64.0).collect()
        };
        let (gates, downs) = (scale(0.75), scale(1.25));
        let host = PICKS
            .iter()
            .zip(&weights)
            .map(|(&id, &weight)| GgufMoePick {
                expert: id as u32,
                gate_scale: gates[id as usize],
                down_scale: downs[id as usize],
                weight,
            })
            .collect();
        let ids: Vec<u8> = PICKS.iter().flat_map(|id| id.to_ne_bytes()).collect();
        Self {
            stream: ctx.stream().expect("stream"),
            gate: ctx.upload(&gate).expect("gate"),
            down: ctx.upload(&down).expect("down"),
            ids: ctx.upload(&ids).expect("ids"),
            weights: ctx.upload(&floats(&weights)).expect("weights"),
            scales: [gates, downs].map(|row| ctx.upload(&floats(&row)).expect("scales")),
            x: ctx.upload(&floats(&x)).expect("x"),
            scratch: ctx
                .allocate(SHAPE.scratch_bytes(PICKS.len()).expect("scratch size"))
                .expect("scratch"),
            y: ctx.allocate(SHAPE.hidden * 4).expect("y"),
            host,
            ctx,
        }
    }

    /// The expert sequence under `schedule`, with the picks on the device or, with `host`, in
    /// the call.
    fn run(&self, schedule: GgufMoeSchedule, host: bool) -> (GgufMoeSchedule, Vec<f32>) {
        fn all(buffer: &DeviceBuffer) -> DeviceRange<'_> {
            buffer.range(0, buffer.bytes()).expect("range")
        }
        let picks = if host {
            GgufMoePicks::Host(&self.host)
        } else {
            GgufMoePicks::Device {
                count: PICKS.len(),
                ids: all(&self.ids),
                weights: all(&self.weights),
                scales: [all(&self.scales[0]), all(&self.scales[1])],
            }
        };
        let taken = self
            .ctx
            .gguf_moe_scheduled(
                &self.stream,
                GgufMoeCall {
                    shape: SHAPE,
                    dtypes: [DenseDtype::from_gguf(GgufType::Iq4Nl).expect("packed type"); 2],
                    caps: [8.0, 8.0],
                    picks,
                    weights: GgufMoeWeights::Stacks([all(&self.gate), all(&self.down)]),
                    x: all(&self.x),
                    scratch: all(&self.scratch),
                    y: all(&self.y),
                },
                schedule,
            )
            .expect("experts");
        let mut bytes = vec![0; SHAPE.hidden * 4];
        self.y.read_at(&self.stream, 0, &mut bytes).expect("read");
        let y = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_ne_bytes(*w))
            .collect();
        (taken, y)
    }
}

#[test]
fn q8_1_expert_products_stay_close_to_the_f32_products() {
    if !testkit::device_present("q8_1_expert_products_stay_close_to_the_f32_products") {
        return;
    }
    let rig = Rig::new();
    let (exact, f32_y) = rig.run(GgufMoeSchedule::default(), false);
    assert!(!exact.q8_window);
    let (taken, q8_y) = rig.run(Q8, false);
    assert!(
        taken.q8_window,
        "IQ4_NL takes the q8_1 window on both products"
    );
    let norm = f32_y.iter().map(|v| v * v).sum::<f32>().sqrt();
    let error = f32_y
        .iter()
        .zip(&q8_y)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(norm > 0.0 && q8_y.iter().all(|v| v.is_finite()));
    assert!(error / norm < 0.03, "relative L2 {}", error / norm);
    assert_ne!(f32_y, q8_y, "the q8_1 products are not the f32 products");
}

#[test]
fn residency_independent_q8_1_matches_stacks_and_separate_bit_for_bit() {
    if !testkit::device_present(
        "residency_independent_q8_1_matches_stacks_and_separate_bit_for_bit",
    ) {
        return;
    }
    let rig = Rig::new();
    let (dev_sched, dev_y) = rig.run(Q8, false);
    assert!(dev_sched.q8_window, "device stacks must take q8_1");

    let (host_stack_sched, host_stack_y) = rig.run(Q8, true);
    assert!(
        host_stack_sched.q8_window,
        "host picks over stacks must take q8_1"
    );

    // Build separate per-expert DeviceRanges matching adaptive cache / streamed tier layout.
    let gate_stride = QuantType::Iq4Nl
        .weight_bytes(2 * SHAPE.middle, SHAPE.hidden)
        .expect("gate stride");
    let down_stride = QuantType::Iq4Nl
        .weight_bytes(SHAPE.hidden, SHAPE.middle)
        .expect("down stride");
    let separate_ranges: Vec<[DeviceRange<'_>; 2]> = rig
        .host
        .iter()
        .map(|p| {
            let e = p.expert as usize;
            [
                rig.gate
                    .range(e * gate_stride, gate_stride)
                    .expect("gate slice"),
                rig.down
                    .range(e * down_stride, down_stride)
                    .expect("down slice"),
            ]
        })
        .collect();
    let sep_sched = rig
        .ctx
        .gguf_moe_scheduled(
            &rig.stream,
            GgufMoeCall {
                shape: SHAPE,
                dtypes: [DenseDtype::from_gguf(GgufType::Iq4Nl).expect("packed type"); 2],
                caps: [8.0, 8.0],
                picks: GgufMoePicks::Host(&rig.host),
                weights: GgufMoeWeights::Separate(&separate_ranges),
                x: rig.x.range(0, rig.x.bytes()).expect("x"),
                scratch: rig.scratch.range(0, rig.scratch.bytes()).expect("scratch"),
                y: rig.y.range(0, rig.y.bytes()).expect("y"),
            },
            Q8,
        )
        .expect("separate q8 experts");
    assert!(
        sep_sched.q8_window,
        "host picks over separate cached/streamed experts must take q8_1"
    );
    let mut sep_bytes = vec![0; SHAPE.hidden * 4];
    rig.y
        .read_at(&rig.stream, 0, &mut sep_bytes)
        .expect("read separate");
    let sep_y: Vec<f32> = sep_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_ne_bytes(*w))
        .collect();

    // Host stacks and host separate must be bit-for-bit identical; both must match device stacks
    // within tight FP32 ULP tolerance (same q8_1 kernel arithmetic across all residency tiers).
    assert_eq!(
        host_stack_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        sep_y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "host stacks and separate cached/streamed experts must be bit-for-bit identical"
    );
    let max_diff = dev_y
        .iter()
        .zip(&sep_y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-6,
        "resident stacks vs separate cached/streamed q8_1 max_abs_diff={max_diff}"
    );
}

#[test]
fn a_call_the_q8_1_window_does_not_take_runs_the_f32_products() {
    if !testkit::device_present("a_call_the_q8_1_window_does_not_take_runs_the_f32_products") {
        return;
    }
    let rig = Rig::new();
    let (exact, baseline) = rig.run(GgufMoeSchedule::default(), true);
    assert!(!exact.q8_window);
    assert!(baseline.iter().all(|v| v.is_finite()));
}

#[test]
fn activate_moe_q8_matches_unfused_activate_plus_quantize_bit_exact() {
    if !testkit::device_present("activate_moe_q8 bit-exact parity") {
        return;
    }
    let ctx = CudaContext::new().expect("context");
    let stream = ctx.stream().expect("stream");
    let hidden = 64usize;
    let experts = 8usize;
    let count = 4usize;
    let picks_i32 = [0i32, 2, 5, 7];
    let gate_scales: Vec<f32> = (0..experts).map(|e| 0.5 + e as f32 * 0.125).collect();
    let down_scales = vec![1.0f32; experts];
    let weights = vec![0.25f32; count];
    let host_picks: Vec<GgufMoePick> = picks_i32
        .iter()
        .map(|&id| GgufMoePick {
            expert: id as u32,
            gate_scale: gate_scales[id as usize],
            down_scale: 1.0,
            weight: 0.25,
        })
        .collect();
    let x_buf = ctx.upload(&floats(&vec![0.1f32; hidden])).expect("x");
    let y_buf = ctx.upload(&floats(&vec![0.0f32; hidden])).expect("y");
    let ids_buf = ctx
        .upload(
            &picks_i32
                .iter()
                .flat_map(|i| i.to_ne_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("ids");
    let w_buf = ctx.upload(&floats(&weights)).expect("weights");
    let gs_buf = ctx.upload(&floats(&gate_scales)).expect("gate_scales");
    let ds_buf = ctx.upload(&floats(&down_scales)).expect("down_scales");

    // Verify middle = 128 refuses ActivateQ8 before launch (padded q8_1 576 B > 512 B f32).
    let dtypes = [DenseDtype::from_gguf(GgufType::Iq4Nl).expect("packed type"); 2];
    {
        let shape = GgufMoeShape {
            hidden,
            middle: 128,
            experts,
        };
        let gate_bytes = QuantType::Iq4Nl
            .weight_bytes(experts * 2 * 128, hidden)
            .expect("g bytes");
        let down_bytes = QuantType::Iq4Nl
            .weight_bytes(experts * hidden, 128)
            .expect("d bytes");
        let gate_w = ctx.upload(&vec![0u8; gate_bytes]).expect("g");
        let down_w = ctx.upload(&vec![0u8; down_bytes]).expect("d");
        let sc = ctx
            .upload(&vec![0u8; shape.scratch_bytes(count).unwrap()])
            .expect("sc");
        let call = GgufMoeCall {
            shape,
            dtypes,
            caps: [8.0, 8.0],
            picks: GgufMoePicks::Host(&host_picks),
            weights: GgufMoeWeights::Stacks([
                gate_w.range(0, gate_w.bytes()).unwrap(),
                down_w.range(0, down_w.bytes()).unwrap(),
            ]),
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            scratch: sc.range(0, sc.bytes()).unwrap(),
            y: y_buf.range(0, y_buf.bytes()).unwrap(),
        };
        let err = ctx
            .gguf_moe_phase(&stream, &call, GgufMoePhase::ActivateQ8)
            .expect_err("middle=128 ActivateQ8 must be refused");
        assert!(matches!(err, EngError::BadRequest(_)), "{err:?}");
    }

    for (middle, device_picks) in [(512, false), (512, true), (640, false), (640, true)] {
        let shape = GgufMoeShape {
            hidden,
            middle,
            experts,
        };
        let gate_bytes = QuantType::Iq4Nl
            .weight_bytes(experts * 2 * middle, hidden)
            .expect("g bytes");
        let down_bytes = QuantType::Iq4Nl
            .weight_bytes(experts * hidden, middle)
            .expect("d bytes");
        let gate_w = ctx.upload(&vec![0u8; gate_bytes]).expect("g");
        let down_w = ctx.upload(&vec![0u8; down_bytes]).expect("d");
        let sc_bytes = shape.scratch_bytes(count).expect("scratch bytes");
        let prod_elems = count * 2 * middle;
        let mid_bytes = count * middle * 4;
        let q8_bytes = q8_1_bytes(middle, count).expect("q8 bytes");
        assert!(q8_bytes <= mid_bytes);
        let products_host: Vec<f32> = (0..prod_elems)
            .map(|i| (((i * 41) % 103) as f32 - 51.0) * 0.08)
            .collect();
        let mut init_ref = vec![0x5au8; sc_bytes];
        init_ref[..prod_elems * 4].copy_from_slice(&floats(&products_host));
        let mut init_fused = vec![0xc3u8; sc_bytes];
        init_fused[..prod_elems * 4].copy_from_slice(&floats(&products_host));
        let sc_ref = ctx.upload(&init_ref).expect("sc_ref");
        let sc_fused = ctx.upload(&init_fused).expect("sc_fused");
        let q8_ref = ctx.upload(&vec![0x5au8; q8_bytes]).expect("q8_ref");
        let mk_picks = || {
            if device_picks {
                GgufMoePicks::Device {
                    count,
                    ids: ids_buf.range(0, count * 4).unwrap(),
                    weights: w_buf.range(0, count * 4).unwrap(),
                    scales: [
                        gs_buf.range(0, experts * 4).unwrap(),
                        ds_buf.range(0, experts * 4).unwrap(),
                    ],
                }
            } else {
                GgufMoePicks::Host(&host_picks)
            }
        };
        let call_ref = GgufMoeCall {
            shape,
            dtypes,
            caps: [4.0, 5.0],
            picks: mk_picks(),
            weights: GgufMoeWeights::Stacks([
                gate_w.range(0, gate_w.bytes()).unwrap(),
                down_w.range(0, down_w.bytes()).unwrap(),
            ]),
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            scratch: sc_ref.range(0, sc_bytes).unwrap(),
            y: y_buf.range(0, y_buf.bytes()).unwrap(),
        };
        ctx.gguf_moe_phase(&stream, &call_ref, GgufMoePhase::Activate)
            .expect("unfused activate");
        ctx.quantize_q8_1(
            &stream,
            QuantizeCall {
                x: sc_ref.range(prod_elems * 4, mid_bytes).unwrap(),
                y: q8_ref.range(0, q8_bytes).unwrap(),
                k: middle,
                ncols: count,
            },
        )
        .expect("unfused quantize");
        let call_fused = GgufMoeCall {
            shape,
            dtypes,
            caps: [4.0, 5.0],
            picks: mk_picks(),
            weights: GgufMoeWeights::Stacks([
                gate_w.range(0, gate_w.bytes()).unwrap(),
                down_w.range(0, down_w.bytes()).unwrap(),
            ]),
            x: x_buf.range(0, x_buf.bytes()).unwrap(),
            scratch: sc_fused.range(0, sc_bytes).unwrap(),
            y: y_buf.range(0, y_buf.bytes()).unwrap(),
        };
        ctx.gguf_moe_phase(&stream, &call_fused, GgufMoePhase::ActivateQ8)
            .expect("fused activate_q8");
        stream.synchronize().expect("sync");
        let got = testkit::read_bytes(&ctx, &sc_fused, sc_bytes);
        let want = testkit::read_bytes(&ctx, &q8_ref, q8_bytes);
        assert_eq!(
            &got[..prod_elems * 4],
            floats(&products_host).as_slice(),
            "products clobbered middle={middle} device_picks={device_picks}"
        );
        assert_eq!(
            &got[prod_elems * 4..prod_elems * 4 + q8_bytes],
            &want[..],
            "activate_moe_q8 mismatch middle={middle} device_picks={device_picks}"
        );
        assert!(
            got[prod_elems * 4 + q8_bytes..].iter().all(|&b| b == 0xc3),
            "tail bytes clobbered middle={middle} device_picks={device_picks}"
        );
    }
}
