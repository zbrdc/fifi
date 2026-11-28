use super::super::super::{DeviceBuffer, MetalContext};
use super::{GdnConvCall, GdnConvShape};

fn upload_f32s(ctx: &MetalContext, values: &[f32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.upload(&bytes).expect("upload f32s")
}

fn read_f32s(buf: &DeviceBuffer, count: usize) -> Vec<f32> {
    let raw = buf.read(0, count * 4).expect("read f32s");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

#[test]
fn gdn_conv_chunk_matches_step_by_step_and_cpu_reference() {
    let ctx = MetalContext::new().expect("Metal context");
    let m = 5usize;
    let channels = 300usize;
    let ld = channels + 37;

    let proj: Vec<f32> = (0..m * ld)
        .map(|i| (((i * 29 + 7) % 31) as f32 - 15.0) * 0.08)
        .collect();
    let weights: Vec<f32> = (0..channels * 4)
        .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.05)
        .collect();
    let init_state: Vec<f32> = (0..3 * channels)
        .map(|i| (((i * 13 + 5) % 19) as f32 - 9.0) * 0.06)
        .collect();

    let proj_buf = upload_f32s(&ctx, &proj);
    let w_buf = upload_f32s(&ctx, &weights);

    // Chunk call (m = 5 in one launch).
    let chunk_state = upload_f32s(&ctx, &init_state);
    let chunk_out = ctx.allocate(m * channels * 4).unwrap();
    ctx.gdn_conv(GdnConvCall {
        shape: GdnConvShape { m, channels, ld },
        proj: proj_buf.range(0, proj_buf.bytes()).unwrap(),
        weights: w_buf.range(0, w_buf.bytes()).unwrap(),
        state: chunk_state.range(0, chunk_state.bytes()).unwrap(),
        out: chunk_out.range(0, chunk_out.bytes()).unwrap(),
    })
    .expect("gdn_conv chunk");

    // Step-by-step call (5 launches of m = 1).
    let step_state = upload_f32s(&ctx, &init_state);
    let step_out = ctx.allocate(m * channels * 4).unwrap();
    for t in 0..m {
        ctx.gdn_conv(GdnConvCall {
            shape: GdnConvShape { m: 1, channels, ld },
            proj: proj_buf.range(t * ld * 4, channels * 4).unwrap(),
            weights: w_buf.range(0, w_buf.bytes()).unwrap(),
            state: step_state.range(0, step_state.bytes()).unwrap(),
            out: step_out.range(t * channels * 4, channels * 4).unwrap(),
        })
        .expect("gdn_conv step");
    }

    // Bit-identical chunk vs step-by-step parity.
    assert_eq!(
        chunk_out.read(0, m * channels * 4).unwrap(),
        step_out.read(0, m * channels * 4).unwrap()
    );
    assert_eq!(
        chunk_state.read(0, 3 * channels * 4).unwrap(),
        step_state.read(0, 3 * channels * 4).unwrap()
    );

    // CPU reference check.
    let got_out = read_f32s(&chunk_out, m * channels);
    let mut cpu_state = init_state;
    for t in 0..m {
        for c in 0..channels {
            let s0 = cpu_state[c] as f64;
            let s1 = cpu_state[channels + c] as f64;
            let s2 = cpu_state[2 * channels + c] as f64;
            let x = proj[t * ld + c] as f64;
            let sum = weights[c * 4] as f64 * s0
                + weights[c * 4 + 1] as f64 * s1
                + weights[c * 4 + 2] as f64 * s2
                + weights[c * 4 + 3] as f64 * x;
            let want = (sum / (1.0 + (-sum).exp())) as f32;
            let got = got_out[t * channels + c];
            assert!((got - want).abs() <= 1e-5, "t={t} c={c}: {got} vs {want}");
            cpu_state[c] = s1 as f32;
            cpu_state[channels + c] = s2 as f32;
            cpu_state[2 * channels + c] = x as f32;
        }
    }
}
