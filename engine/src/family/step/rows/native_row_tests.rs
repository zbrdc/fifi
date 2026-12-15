use super::*;

#[test]
#[ignore = "requires an admitted CUDA device"]
fn exact_native_row_uses_f32_and_preserves_arena_boundaries() {
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let (k, rows) = (32, 2);
    let ty = QuantType::Q80;
    let mut blocks = vec![0; ty.weight_bytes(rows, k).unwrap()];
    for (index, row) in blocks
        .chunks_exact_mut(ty.weight_bytes(1, k).unwrap())
        .enumerate()
    {
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // f16 scale 1
        row[2] = (index + 1) as u8;
    }
    let matrix =
        NativeWeight::from_buffer(ctx.upload(&blocks).unwrap(), ty, k, rows, None).unwrap();
    let stack =
        NativeWeight::from_buffer(ctx.upload(&blocks).unwrap(), ty, k, rows, Some(2)).unwrap();
    let mut values = vec![0.0f32; k + 4];
    values[4] = 0.125;
    values[5] = 2.0; // Zero weight, but this would set the activation scale of a q8_1 row.
    let bytes: Vec<_> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let input = ctx.upload(&bytes).unwrap();
    let output = ctx.upload(&[0xa5; 16]).unwrap();
    let call = NativeRow {
        weight: &matrix,
        input: input.range(16, k * 4).unwrap(),
        output: output.range(4, rows * 4).unwrap(),
    };
    let read = || {
        let mut buf = [0; 16];
        output.read_at(&stream, 0, &mut buf).unwrap();
        buf
    };
    assert!(matches!(
        NativeRow {
            weight: &stack,
            ..call
        }
        .exact(&ctx, &stream),
        Err(EngError::BadRequest(_))
    ));
    assert_eq!(read(), [0xa5; 16]);
    call.exact(&ctx, &stream).unwrap();
    let got = read();
    assert_eq!(&got[..4], &[0xa5; 4]);
    assert_eq!(&got[4..8], &0.125f32.to_ne_bytes());
    assert_eq!(&got[8..12], &0.25f32.to_ne_bytes());
    assert_eq!(&got[12..], &[0xa5; 4]);
}

#[test]
#[ignore = "requires an admitted CUDA device"]
fn projection_reads_the_planned_activation_at_the_matvec_boundary() {
    let ctx = CudaContext::new().unwrap();
    let stream = ctx.stream().unwrap();
    let (k, rows, max) = (256, 2, 9);
    let ty = QuantType::Q80;
    let mut blocks = vec![0; ty.weight_bytes(rows, k).unwrap()];
    for row in blocks.chunks_exact_mut(ty.weight_bytes(1, k).unwrap()) {
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        row[2] = 1;
    }
    let weight =
        NativeWeight::from_buffer(ctx.upload(&blocks).unwrap(), ty, k, rows, None).unwrap();
    // Deliberately disagree: the matvec pack yields zero; either f32-consuming path yields one.
    let packed = ctx.upload(&vec![0; q8(k, max)]).unwrap();
    let float = ctx.upload(&1.0f32.to_ne_bytes().repeat(k * max)).unwrap();
    let output = ctx.allocate(rows * max * 4).unwrap();
    let io = StepIo::<Cuda> {
        family: "projection test",
        ctx: &ctx,
        stream: &stream,
        weights: &CudaWeights::from_weights(Vec::new()).unwrap(),
        derived: None,
        product_q8: &ctx.allocate(gemm_q_act_bytes(k, max).unwrap()).unwrap(),
        fixup: &ctx.allocate(ctx.gemm_q_fixup_bytes().unwrap()).unwrap(),
        exact: false,
    };
    let both = Rows::both(&packed, &float);
    let only = Rows::q8(&packed);
    let exact = StepIo { exact: true, ..io };
    assert!(io.reads_q8(&weight, both, 8));
    assert!(!io.reads_q8(&weight, both, 9));
    assert!(io.reads_q8(&weight, only, 9));
    let check = |step: StepIo<'_, Cuda>, role, input, n, expect_pack| {
        let out = Out::packed(&output, n, rows).unwrap();
        output
            .write_at(&stream, 0, &vec![0xff; n * rows * 4])
            .unwrap();
        step.project_role_into(role, &weight, input, n, out)
            .unwrap();
        let mut bytes = vec![0; n * rows * 4];
        output.read_at(&stream, 0, &mut bytes).unwrap();
        for word in bytes.as_chunks::<4>().0 {
            let v = f32::from_ne_bytes(*word);
            assert!((v - if expect_pack { 0.0 } else { 1.0 }).abs() < 0.001);
        }
    };
    check(io, "", both, 8, true);
    let rollback = match std::env::var("FIFI_CUDA_DECODE_DQ_ROLES").as_deref() {
        Err(std::env::VarError::NotPresent) => false,
        Ok("0") => true,
        _ => panic!("run with FIFI_CUDA_DECODE_DQ_ROLES unset or 0"),
    };
    assert_eq!(io.role_reads_q8("attn_q", &weight, 8), rollback);
    check(io, "attn_q", both, 8, rollback);
    check(io, "", both, 9, false);
    check(io, "", only, 9, true);
    check(exact, "", both, 8, false);
    let out = Out::packed(&output, 8, rows).unwrap();
    assert!(matches!(
        exact.project_into(&weight, only, 8, out),
        Err(EngError::BadRequest(_))
    ));
}
