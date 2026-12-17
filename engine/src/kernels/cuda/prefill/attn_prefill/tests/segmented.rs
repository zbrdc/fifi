use super::*;
use crate::kernels::cuda::prefill::kv8_dequant::{Kv8DequantCall, Kv8DequantShape};

const ROWS: usize = 50;
const M: usize = 16;
const STAGE_ROWS: usize = 8;
const SLOTS: usize = ROWS.div_ceil(STAGE_ROWS);
const STAGE_FILL: u8 = 0x6b;

struct SegmentResult {
    actual: Vec<f32>,
    reference: Vec<f32>,
    part_only: bool,
    neutral: bool,
    canaries: bool,
}

// Keep every owner inside the Result phase; host assertions run only after it returns.
fn segmented_phase(gated: bool, stage_rows: usize) -> Result<Vec<SegmentResult>, EngError> {
    let slots = ROWS.div_ceil(stage_rows);
    let mut input = data(M, ROWS, 913, 0.0, 0.0);
    input.q.fill(0.0);
    input.k.fill(0);
    input.proj.fill(0.0);
    let mut v_codes = vec![0u8; 2 * ROWS * D];
    for row in 0..ROWS {
        for head in 0..2 {
            for d in 0..D {
                let code = (row % 23) as i8 - 11 + (head * 3 + d % 5) as i8;
                v_codes[(head * ROWS + row) * D + d] = code as u8;
                input.v[(row * 2 + head) * D + d] = f16_bits(f32::from(code) * 0.25);
            }
        }
    }
    let fx = Fx::with_data(
        qwen(M, ROWS, 34),
        CpfAttnSplit {
            max_splits: slots,
            min_keys: CPF_ATTN_MIN_KEYS,
        },
        gated,
        true,
        &input,
    )?;
    fx.run()?;
    let reference = fx.out_values();
    let k_codes = fx.ctx.upload(&vec![0u8; 2 * ROWS * D])?;
    let v_codes = fx.ctx.upload(&v_codes)?;
    let scales = fx
        .ctx
        .upload(&le16(&vec![f16_bits(0.25); 2 * ROWS * (D / 32)]))?;
    let stage_bytes = stage_rows * 2 * D * 2;
    let stage = [
        fx.ctx.upload(&vec![STAGE_FILL; stage_bytes + 16])?,
        fx.ctx.upload(&vec![STAGE_FILL; stage_bytes + 16])?,
    ];
    let call = || -> Result<AttnPrefillCall<'_>, EngError> {
        let mut call = fx.call()?;
        call.shape.cache_rows = stage_rows;
        call.k_cache = stage[0].range(0, stage_bytes)?;
        call.v_cache = stage[1].range(0, stage_bytes)?;
        Ok(call)
    };
    let mut results = Vec::new();
    for pass in 0..2 {
        fx.reset_outputs()?;
        for order in 0..slots {
            let index = if pass == 0 { order } else { slots - 1 - order };
            let origin = index * stage_rows;
            let rows = stage_rows.min(ROWS - origin);
            for (codes, output) in [(&k_codes, &stage[0]), (&v_codes, &stage[1])] {
                fx.ctx.kv8_dequant_segment(
                    &fx.stream,
                    Kv8DequantCall {
                        shape: Kv8DequantShape {
                            capacity: ROWS,
                            rows,
                            n_kv_head: 2,
                            head_dim: D,
                        },
                        codes: codes.range(0, codes.bytes())?,
                        scales: scales.range(0, scales.bytes())?,
                        out: output.range(0, stage_bytes)?,
                    },
                    origin,
                )?;
            }
            fx.ctx.attn_prefill_part(
                &fx.stream,
                call()?,
                AttnPrefillSegment {
                    key_origin: origin,
                    key_rows: rows,
                    part_index: index,
                },
            )?;
        }
        let out_bytes = M * 16 * D * 4;
        let part_only = fx.bytes(OUT)[..out_bytes].iter().all(|&b| b == OUT_FILL);
        fx.ctx.attn_prefill_combine(&fx.stream, call()?)?;
        fx.stream.synchronize()?;
        let part_bytes = fx.base[PART].2;
        let part = fx.bytes(PART);
        let floats = testkit::floats(&part[..part_bytes]);
        let cells = M.div_ceil(CPF_ATTN_Q_TILE) * 2 * slots;
        let mut neutral = true;
        if (slots - 1) * stage_rows >= fx.shape.p0 as usize + CPF_ATTN_Q_TILE {
            for head in 0..2 {
                let cell = head * slots + slots - 1;
                for row in 0..64 {
                    neutral &= floats[cell * 128 + row * 2] == f32::NEG_INFINITY;
                    neutral &= floats[cell * 128 + row * 2 + 1] == 0.0;
                }
                let start = cells * 128 + cell * 64 * D;
                neutral &= floats[start..start + 64 * D].iter().all(|&v| v == 0.0);
            }
        }
        let mut canaries = part[part_bytes..].iter().all(|&b| b == PART_FILL)
            && fx.bytes(OUT)[out_bytes..].iter().all(|&b| b == OUT_FILL)
            && fx.status_word() == 0;
        for buffer in &stage {
            let mut bytes = vec![0; buffer.bytes()];
            buffer.read_at(&fx.stream, 0, &mut bytes)?;
            canaries &= bytes[stage_bytes..].iter().all(|&b| b == STAGE_FILL);
        }
        results.push(SegmentResult {
            actual: fx.out_values(),
            reference: reference.clone(),
            part_only,
            neutral,
            canaries,
        });
    }
    Ok(results)
}

#[test]
#[ignore = "native GPU correctness; precompiled binary and GPU lock required"]
fn attn_prefill_segmented_stage_matches_full_prefix_and_gates_once() {
    if !testkit::device_present("attn_prefill_segmented_stage_matches_full_prefix_and_gates_once") {
        return;
    }
    for (gated, stage_rows) in [(false, 8), (true, 8), (false, 40), (true, 40)] {
        let results = segmented_phase(gated, stage_rows).expect("same-stream staged attention");
        for result in results {
            let expected_first = if gated {
                -8.25_f32 / 35.0
            } else {
                -16.5 / 35.0
            };
            assert!((result.reference[0] - expected_first).abs() <= 2e-6);
            assert!(result.part_only, "part-only entry wrote output");
            assert!(
                result.neutral,
                "future segment did not initialize every neutral row"
            );
            assert!(result.canaries, "stage/part/output/status boundary changed");
            assert_eq!(result.actual.len(), result.reference.len());
            for (actual, reference) in result.actual.iter().zip(&result.reference) {
                assert!(actual.is_finite() && reference.is_finite());
                assert!(
                    (actual - reference).abs() <= 2e-6,
                    "{actual} != {reference}"
                );
            }
        }
    }
}

fn refusal_phase() -> Result<Vec<bool>, EngError> {
    let mut fx = Fx::new(
        qwen(M, ROWS, 34),
        CpfAttnSplit {
            max_splits: SLOTS,
            min_keys: CPF_ATTN_MIN_KEYS,
        },
        17,
        true,
        true,
    )?;
    fx.shape.cache_rows = STAGE_ROWS;
    let segment = AttnPrefillSegment {
        key_origin: 0,
        key_rows: STAGE_ROWS,
        part_index: 0,
    };
    let mut refused = Vec::new();
    for span in [
        CpfAttnSpan { window: 1, ring: 0 },
        CpfAttnSpan {
            window: 16,
            ring: 32,
        },
    ] {
        fx.span = span;
        refused.push(matches!(
            fx.ctx.attn_prefill_part(&fx.stream, fx.call()?, segment),
            Err(EngError::BadRequest(_))
        ));
        refused.push(matches!(
            fx.ctx.attn_prefill_combine(&fx.stream, fx.call()?),
            Err(EngError::BadRequest(_))
        ));
    }
    fx.span = CpfAttnSpan::FULL;
    fx.ctx.attn_prefill_part(&fx.stream, fx.call()?, segment)?;
    fx.stream.synchronize()?;
    fx.ctx.ensure_usable()?;
    Ok(refused)
}

#[test]
#[ignore = "native GPU correctness; precompiled binary and GPU lock required"]
fn attn_prefill_segmented_rejects_window_and_ring_without_poisoning() {
    if !testkit::device_present("attn_prefill_segmented_rejects_window_and_ring_without_poisoning")
    {
        return;
    }
    assert_eq!(
        refusal_phase().expect("checked refusal then valid part"),
        vec![true; 4]
    );
}

struct MergeCaseOutcome {
    actual: Vec<f32>,
    combine_ref: Vec<f32>,
    full_ref: Vec<f32>,
    middle_reset_ok: bool,
    canaries: bool,
}

fn merge_case_phase(
    shape: AttnPrefillShape,
    stage_rows: usize,
    gated: bool,
    reverse: bool,
) -> Result<MergeCaseOutcome, EngError> {
    let input = data_for(shape.n_kv_head, shape.m, shape.cache_rows, 709, 0.25, 0.35);
    let slots = shape.cache_rows.div_ceil(stage_rows);
    let full_fx = Fx::with_data(
        shape,
        CpfAttnSplit {
            max_splits: 2,
            min_keys: CPF_ATTN_MIN_KEYS,
        },
        gated,
        true,
        &input,
    )?;
    full_fx.run()?;
    let reference = full_fx.out_values();
    drop(full_fx);

    let row_stride_elems = shape.n_kv_head * shape.head_dim;
    let plane_elems = stage_rows * shape.n_kv_head * shape.head_dim;
    let stage_bytes = plane_elems * 2;
    let combine_ref = {
        let mut comb_fx = Fx::with_data(
            shape,
            CpfAttnSplit {
                max_splits: slots,
                min_keys: CPF_ATTN_MIN_KEYS,
            },
            gated,
            true,
            &input,
        )?;
        comb_fx.shape.cache_rows = stage_rows;
        let comb_k = comb_fx.ctx.upload(&vec![STAGE_FILL; stage_bytes + 16])?;
        let comb_v = comb_fx.ctx.upload(&vec![STAGE_FILL; stage_bytes + 16])?;
        let make_comb_call = || -> Result<AttnPrefillCall<'_>, EngError> {
            let mut call = comb_fx.call()?;
            call.k_cache = comb_k.range(0, stage_bytes)?;
            call.v_cache = comb_v.range(0, stage_bytes)?;
            Ok(call)
        };
        comb_fx.reset_outputs()?;
        for step in 0..slots {
            let index = if reverse { slots - 1 - step } else { step };
            let origin = index * stage_rows;
            let rows = stage_rows.min(shape.cache_rows - origin);
            let elems = rows * row_stride_elems;
            let k_slice =
                le16(&input.k[origin * row_stride_elems..origin * row_stride_elems + elems]);
            let v_slice =
                le16(&input.v[origin * row_stride_elems..origin * row_stride_elems + elems]);
            comb_k.write_at_enqueue(&comb_fx.stream, 0, &k_slice)?;
            comb_v.write_at_enqueue(&comb_fx.stream, 0, &v_slice)?;
            comb_fx.ctx.attn_prefill_part(
                &comb_fx.stream,
                make_comb_call()?,
                AttnPrefillSegment {
                    key_origin: origin,
                    key_rows: rows,
                    part_index: index,
                },
            )?;
        }
        comb_fx
            .ctx
            .attn_prefill_combine(&comb_fx.stream, make_comb_call()?)?;
        comb_fx.stream.synchronize()?;
        comb_fx.out_values()
    };

    let mut fx = Fx::with_data(
        shape,
        CpfAttnSplit {
            max_splits: 2,
            min_keys: CPF_ATTN_MIN_KEYS,
        },
        gated,
        true,
        &input,
    )?;
    fx.shape.cache_rows = stage_rows;
    let stage_k = fx.ctx.upload(&vec![STAGE_FILL; stage_bytes + 16])?;
    let stage_v = fx.ctx.upload(&vec![STAGE_FILL; stage_bytes + 16])?;
    let make_call = || -> Result<AttnPrefillCall<'_>, EngError> {
        let mut call = fx.call()?;
        call.k_cache = stage_k.range(0, stage_bytes)?;
        call.v_cache = stage_v.range(0, stage_bytes)?;
        Ok(call)
    };
    fx.reset_outputs()?;
    let mut middle_reset_ok = true;
    for step in 0..slots {
        let index = if reverse { slots - 1 - step } else { step };
        let origin = index * stage_rows;
        let rows = stage_rows.min(shape.cache_rows - origin);
        let elems = rows * row_stride_elems;
        let k_slice = le16(&input.k[origin * row_stride_elems..origin * row_stride_elems + elems]);
        let v_slice = le16(&input.v[origin * row_stride_elems..origin * row_stride_elems + elems]);
        stage_k.write_at_enqueue(&fx.stream, 0, &k_slice)?;
        stage_v.write_at_enqueue(&fx.stream, 0, &v_slice)?;

        let slot = usize::from(step > 0);
        fx.ctx.attn_prefill_part(
            &fx.stream,
            make_call()?,
            AttnPrefillSegment {
                key_origin: origin,
                key_rows: rows,
                part_index: slot,
            },
        )?;
        if step > 0 && step + 1 < slots {
            fx.ctx.attn_prefill_merge(&fx.stream, make_call()?, 0, 1)?;
            fx.stream.synchronize()?;
            let part = fx.bytes(PART);
            let floats = testkit::floats(&part[..fx.base[PART].2]);
            let group = shape.n_head / shape.n_kv_head;
            let k_rows = CPF_ATTN_Q_TILE * group;
            let n_cells = shape.m.div_ceil(CPF_ATTN_Q_TILE) * shape.n_kv_head * 2;
            for tile in 0..shape.m.div_ceil(CPF_ATTN_Q_TILE) {
                for kvh in 0..shape.n_kv_head {
                    let slot1_cell = (tile * shape.n_kv_head + kvh) * 2 + 1;
                    for rr in 0..k_rows {
                        middle_reset_ok &= floats[slot1_cell * k_rows * 2 + rr * 2]
                            == f32::NEG_INFINITY
                            && floats[slot1_cell * k_rows * 2 + rr * 2 + 1] == 0.0;
                    }
                    let acc_off = n_cells * k_rows * 2 + slot1_cell * k_rows * shape.head_dim;
                    middle_reset_ok &= floats[acc_off..acc_off + k_rows * shape.head_dim]
                        .iter()
                        .all(|&v| v == 0.0);
                }
            }
        }
    }
    fx.ctx.attn_prefill_combine(&fx.stream, make_call()?)?;
    fx.stream.synchronize()?;
    let canaries = fx.bytes(PART)[fx.base[PART].2..]
        .iter()
        .all(|&b| b == PART_FILL)
        && fx.bytes(OUT)[fx.base[OUT].2..]
            .iter()
            .all(|&b| b == OUT_FILL)
        && testkit::read_bytes(&fx.ctx, &stage_k, stage_bytes + 16)[stage_bytes..]
            .iter()
            .all(|&b| b == STAGE_FILL)
        && testkit::read_bytes(&fx.ctx, &stage_v, stage_bytes + 16)[stage_bytes..]
            .iter()
            .all(|&b| b == STAGE_FILL)
        && fx.status_word() == 0;
    Ok(MergeCaseOutcome {
        actual: fx.out_values(),
        combine_ref,
        full_ref: reference,
        middle_reset_ok,
        canaries,
    })
}

fn merge_q8_d64_phase(
    stage_rows: usize,
    gated: bool,
    reverse: bool,
) -> Result<(Vec<f32>, Vec<f32>, bool, bool), EngError> {
    use super::super::{AttnKvLayout, AttnKvView, AttnScalarLayout, AttnStrides};
    use crate::tensor::Dtype;

    const Q8_HEADS: usize = 8;
    const Q8_KV_HEADS: usize = 2;
    const Q8_DIM: usize = 64;
    const Q8_GROUPS: usize = Q8_DIM / 32;
    let shape = AttnPrefillShape {
        m: 16,
        n_head: Q8_HEADS,
        n_kv_head: Q8_KV_HEADS,
        head_dim: Q8_DIM,
        cache_rows: 50,
        ld: Q8_HEADS * 2 * Q8_DIM,
        p0: 34,
    };
    let storage = AttnKvStorage::Q8Affine {
        group_size: 32,
        signed: true,
    };
    let mut rng = Rng::new(0xD64_709);
    let q = (0..shape.m * Q8_HEADS * Q8_DIM)
        .map(|_| (rng.normal() * 0.25) as f32)
        .collect();
    let proj = (0..shape.m * shape.ld)
        .map(|_| (rng.normal() * 0.4) as f32)
        .collect();
    let plane_cells = shape.cache_rows * Q8_KV_HEADS;
    let full_codes: Vec<Vec<u8>> = (0..2)
        .map(|_| {
            (0..plane_cells * Q8_DIM)
                .map(|_| ((rng.normal() * 40.0).round().clamp(-127.0, 127.0) as i8) as u8)
                .collect()
        })
        .collect();
    let full_scales: Vec<Vec<u16>> = (0..2)
        .map(|_| {
            (0..plane_cells * Q8_GROUPS)
                .map(|i| f16_bits(1.0 / 64.0 + ((i % 5) as f32) / 128.0))
                .collect()
        })
        .collect();
    let input = Data {
        q,
        k: vec![0u16; plane_cells * Q8_DIM],
        v: vec![0u16; plane_cells * Q8_DIM],
        proj,
    };

    let make_layout = || AttnKvLayout {
        storage,
        payload_strides: AttnStrides {
            time_stride_bytes: Q8_KV_HEADS * Q8_DIM,
            head_stride_bytes: Q8_DIM,
        },
        scales: Some(AttnScalarLayout {
            dtype: Dtype::F16,
            strides: AttnStrides {
                time_stride_bytes: Q8_KV_HEADS * Q8_GROUPS * 2,
                head_stride_bytes: Q8_GROUPS * 2,
            },
            group_stride_bytes: 2,
        }),
        bias: None,
    };
    let full_fx = Fx::with_data(
        shape,
        CpfAttnSplit {
            max_splits: 2,
            min_keys: CPF_ATTN_MIN_KEYS,
        },
        gated,
        true,
        &input,
    )?;
    let full_k_codes = full_fx.ctx.upload(&full_codes[0])?;
    let full_v_codes = full_fx.ctx.upload(&full_codes[1])?;
    let full_k_scales = full_fx.ctx.upload(&le16(&full_scales[0]))?;
    let full_v_scales = full_fx.ctx.upload(&le16(&full_scales[1]))?;
    let full_layout = make_layout();
    let mut full_call = full_fx.call()?;
    full_call.storage = storage;
    full_call.k_cache = full_k_codes.range(0, full_k_codes.bytes())?;
    full_call.v_cache = full_v_codes.range(0, full_v_codes.bytes())?;
    full_call.kv_views = Some([
        AttnKvView {
            layout: full_layout,
            payload: full_call.k_cache,
            scales: Some(full_k_scales.range(0, full_k_scales.bytes())?),
            bias: None,
        },
        AttnKvView {
            layout: full_layout,
            payload: full_call.v_cache,
            scales: Some(full_v_scales.range(0, full_v_scales.bytes())?),
            bias: None,
        },
    ]);
    full_fx.ctx.attn_prefill(&full_fx.stream, full_call)?;
    full_fx.stream.synchronize()?;
    let reference = full_fx.out_values();
    drop((
        full_k_codes,
        full_v_codes,
        full_k_scales,
        full_v_scales,
        full_fx,
    ));

    let slots = shape.cache_rows.div_ceil(stage_rows);
    let mut fx = Fx::with_data(
        shape,
        CpfAttnSplit {
            max_splits: 2,
            min_keys: CPF_ATTN_MIN_KEYS,
        },
        gated,
        true,
        &input,
    )?;
    fx.shape.cache_rows = stage_rows;
    let st_code_bytes = stage_rows * Q8_KV_HEADS * Q8_DIM;
    let st_scale_bytes = stage_rows * Q8_KV_HEADS * Q8_GROUPS * 2;
    let stage_kc = fx.ctx.upload(&vec![STAGE_FILL; st_code_bytes + 16])?;
    let stage_vc = fx.ctx.upload(&vec![STAGE_FILL; st_code_bytes + 16])?;
    let stage_ks = fx.ctx.upload(&vec![STAGE_FILL; st_scale_bytes + 16])?;
    let stage_vs = fx.ctx.upload(&vec![STAGE_FILL; st_scale_bytes + 16])?;
    let make_q8_call = || -> Result<AttnPrefillCall<'_>, EngError> {
        let mut call = fx.call()?;
        call.storage = storage;
        call.k_cache = stage_kc.range(0, st_code_bytes)?;
        call.v_cache = stage_vc.range(0, st_code_bytes)?;
        call.kv_views = Some([
            AttnKvView {
                layout: full_layout,
                payload: call.k_cache,
                scales: Some(stage_ks.range(0, st_scale_bytes)?),
                bias: None,
            },
            AttnKvView {
                layout: full_layout,
                payload: call.v_cache,
                scales: Some(stage_vs.range(0, st_scale_bytes)?),
                bias: None,
            },
        ]);
        Ok(call)
    };
    fx.reset_outputs()?;

    let mut middle_reset_ok = true;
    for step in 0..slots {
        let index = if reverse { slots - 1 - step } else { step };
        let origin = index * stage_rows;
        let rows = stage_rows.min(shape.cache_rows - origin);
        let c0 = origin * Q8_KV_HEADS * Q8_DIM;
        let c_len = rows * Q8_KV_HEADS * Q8_DIM;
        let s0 = origin * Q8_KV_HEADS * Q8_GROUPS;
        let s_len = rows * Q8_KV_HEADS * Q8_GROUPS;
        stage_kc.write_at_enqueue(&fx.stream, 0, &full_codes[0][c0..c0 + c_len])?;
        stage_vc.write_at_enqueue(&fx.stream, 0, &full_codes[1][c0..c0 + c_len])?;
        stage_ks.write_at_enqueue(&fx.stream, 0, &le16(&full_scales[0][s0..s0 + s_len]))?;
        stage_vs.write_at_enqueue(&fx.stream, 0, &le16(&full_scales[1][s0..s0 + s_len]))?;
        fx.ctx.attn_prefill_part(
            &fx.stream,
            make_q8_call()?,
            AttnPrefillSegment {
                key_origin: origin,
                key_rows: rows,
                part_index: usize::from(step > 0),
            },
        )?;
        if step > 0 {
            fx.ctx
                .attn_prefill_merge(&fx.stream, make_q8_call()?, 0, 1)?;
        }
    }
    fx.ctx.attn_prefill_combine(&fx.stream, make_q8_call()?)?;
    fx.stream.synchronize()?;
    let part = fx.bytes(PART);
    let floats = testkit::floats(&part[..fx.base[PART].2]);
    let group = Q8_HEADS / Q8_KV_HEADS;
    let k_rows = CPF_ATTN_Q_TILE * group;
    let n_cells = shape.m.div_ceil(CPF_ATTN_Q_TILE) * Q8_KV_HEADS * 2;
    for tile in 0..shape.m.div_ceil(CPF_ATTN_Q_TILE) {
        for kvh in 0..Q8_KV_HEADS {
            let slot1_cell = (tile * Q8_KV_HEADS + kvh) * 2 + 1;
            for rr in 0..k_rows {
                middle_reset_ok &= floats[slot1_cell * k_rows * 2 + rr * 2] == f32::NEG_INFINITY
                    && floats[slot1_cell * k_rows * 2 + rr * 2 + 1] == 0.0;
            }
            let acc_off = n_cells * k_rows * 2 + slot1_cell * k_rows * Q8_DIM;
            middle_reset_ok &= floats[acc_off..acc_off + k_rows * Q8_DIM]
                .iter()
                .all(|&v| v == 0.0);
        }
    }
    let canaries = fx.bytes(PART)[fx.base[PART].2..]
        .iter()
        .all(|&b| b == PART_FILL)
        && fx.bytes(OUT)[fx.base[OUT].2..]
            .iter()
            .all(|&b| b == OUT_FILL)
        && testkit::read_bytes(&fx.ctx, &stage_kc, st_code_bytes + 16)[st_code_bytes..]
            .iter()
            .all(|&b| b == STAGE_FILL)
        && testkit::read_bytes(&fx.ctx, &stage_vc, st_code_bytes + 16)[st_code_bytes..]
            .iter()
            .all(|&b| b == STAGE_FILL)
        && testkit::read_bytes(&fx.ctx, &stage_ks, st_scale_bytes + 16)[st_scale_bytes..]
            .iter()
            .all(|&b| b == STAGE_FILL)
        && testkit::read_bytes(&fx.ctx, &stage_vs, st_scale_bytes + 16)[st_scale_bytes..]
            .iter()
            .all(|&b| b == STAGE_FILL)
        && fx.status_word() == 0;
    Ok((fx.out_values(), reference, middle_reset_ok, canaries))
}

#[test]
#[ignore = "native GPU correctness; precompiled binary and GPU lock required"]
fn attn_prefill_merge_folds_waves_into_two_slots_across_geometries() {
    if !testkit::device_present("attn_prefill_merge_folds_waves_into_two_slots_across_geometries") {
        return;
    }
    for (n_head, n_kv_head, head_dim, stage_rows, gated, reverse) in [
        (16, 2, 256, 8, false, false),
        (16, 2, 256, 8, false, true),
        (16, 2, 256, 17, true, true),
        (16, 4, 256, 16, true, false),
        (32, 2, 128, 16, false, false),
        (32, 2, 128, 17, true, true),
    ] {
        let shape = AttnPrefillShape {
            m: 16,
            n_head,
            n_kv_head,
            head_dim,
            cache_rows: 50,
            ld: n_head * 2 * head_dim,
            p0: 34,
        };
        let MergeCaseOutcome {
            actual,
            combine_ref,
            full_ref: reference,
            middle_reset_ok,
            canaries,
        } = merge_case_phase(shape, stage_rows, gated, reverse).expect("wave merge parity");
        assert!(
            middle_reset_ok,
            "src_slot must reset to neutral on D={head_dim}"
        );
        assert!(canaries, "canaries violated on D={head_dim}");
        assert_eq!(actual.len(), reference.len());
        assert_eq!(actual.len(), combine_ref.len());
        let max_vs_comb = actual
            .iter()
            .zip(&combine_ref)
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        let max_vs_full = actual
            .iter()
            .zip(&reference)
            .map(|(a, r)| (a - r).abs())
            .fold(0.0f32, f32::max);
        for (a, c) in actual.iter().zip(&combine_ref) {
            assert!(a.is_finite() && c.is_finite());
            assert!(
                (a - c).abs() <= 2e-6,
                "merge vs all-slot combine D={head_dim} stage={stage_rows} gate={gated} rev={reverse}: {a} != {c} (max={max_vs_comb:.6e})"
            );
        }
        // Per-wave stage_rows=8 uses narrower local-max __float2half(p) MMA
        // quantization than full-prefix chunk=32 (~5.16e-5 measured at D=256);
        // exact merge equivalence is gated above against all-slot combine (<= 2e-6).
        for (a, r) in actual.iter().zip(&reference) {
            assert!(a.is_finite() && r.is_finite());
            assert!(
                (a - r).abs() <= 1e-4,
                "D={head_dim} stage={stage_rows} gate={gated} rev={reverse}: {a} != {r} (max_diff={max_vs_full:.6e})"
            );
        }
    }
    for (stage_rows, gated, reverse) in [(8, false, true), (17, true, false)] {
        let (actual, reference, middle_reset_ok, canaries) =
            merge_q8_d64_phase(stage_rows, gated, reverse).expect("Q8 D=64 wave merge parity");
        assert!(middle_reset_ok, "src_slot must reset to neutral on D=64");
        assert!(canaries, "canaries violated on D=64");
        assert_eq!(actual.len(), reference.len());
        for (a, r) in actual.iter().zip(&reference) {
            assert!(a.is_finite() && r.is_finite());
            assert!((a - r).abs() <= 2e-5, "D=64: {a} != {r}");
        }
    }
}

struct MergeNanOutcome {
    refused: Vec<bool>,
    canaries_ok: bool,
    outs_q_nan: [Vec<f32>; 2],
    outs_kv_nan: [Vec<f32>; 2],
}

fn merge_refusal_and_nan_phase() -> Result<MergeNanOutcome, EngError> {
    let base_input = data(M, ROWS, 313, 0.25, 0.35);
    let mut q_nan_input = Data {
        q: base_input.q.clone(),
        k: base_input.k.clone(),
        v: base_input.v.clone(),
        proj: base_input.proj.clone(),
    };
    // Inject NaN only into head 0 across all m query rows so non-NaN heads stay finite.
    for t in 0..M {
        q_nan_input.q[t * 16 * D] = f32::NAN;
    }
    let shape = qwen(M, ROWS, 34);
    type MergeNanRun = (Vec<bool>, bool, [Vec<f32>; 2]);
    let run_waves = |input: &Data, check_refusals: bool| -> Result<MergeNanRun, EngError> {
        let fx = Fx::with_data(
            shape,
            CpfAttnSplit {
                max_splits: 2,
                min_keys: CPF_ATTN_MIN_KEYS,
            },
            false,
            true,
            input,
        )?;
        let refused = if check_refusals {
            vec![
                matches!(
                    fx.ctx.attn_prefill_merge(&fx.stream, fx.call()?, 0, 0),
                    Err(EngError::BadRequest(_))
                ),
                matches!(
                    fx.ctx.attn_prefill_merge(&fx.stream, fx.call()?, 2, 0),
                    Err(EngError::BadRequest(_))
                ),
                matches!(
                    fx.ctx.attn_prefill_merge(&fx.stream, fx.call()?, 0, 2),
                    Err(EngError::BadRequest(_))
                ),
            ]
        } else {
            Vec::new()
        };
        let stage_bytes = 20 * 2 * D * 2;
        let stage_k = fx.ctx.upload(&vec![STAGE_FILL; stage_bytes + 16])?;
        let stage_v = fx.ctx.upload(&vec![STAGE_FILL; stage_bytes + 16])?;
        let make_stage_call = || -> Result<AttnPrefillCall<'_>, EngError> {
            let mut call = fx.call()?;
            call.shape.cache_rows = 20;
            call.k_cache = stage_k.range(0, stage_bytes)?;
            call.v_cache = stage_v.range(0, stage_bytes)?;
            Ok(call)
        };

        let mut outs = Vec::new();
        let mut canaries_ok = true;
        for swap_slots in [false, true] {
            fx.reset_outputs()?;
            for (idx, (origin, rows)) in [(0, 20), (20, 20), (40, 10)].iter().enumerate() {
                let elems = rows * 2 * D;
                stage_k.write_at_enqueue(
                    &fx.stream,
                    0,
                    &le16(&input.k[origin * 2 * D..origin * 2 * D + elems]),
                )?;
                stage_v.write_at_enqueue(
                    &fx.stream,
                    0,
                    &le16(&input.v[origin * 2 * D..origin * 2 * D + elems]),
                )?;
                let part_index = if idx == 0 {
                    usize::from(swap_slots)
                } else {
                    usize::from(!swap_slots)
                };
                fx.ctx.attn_prefill_part(
                    &fx.stream,
                    make_stage_call()?,
                    AttnPrefillSegment {
                        key_origin: *origin,
                        key_rows: *rows,
                        part_index,
                    },
                )?;
                if idx > 0 {
                    fx.ctx.attn_prefill_merge(
                        &fx.stream,
                        make_stage_call()?,
                        usize::from(swap_slots),
                        usize::from(!swap_slots),
                    )?;
                }
            }
            fx.ctx
                .attn_prefill_combine(&fx.stream, make_stage_call()?)?;
            fx.stream.synchronize()?;
            fx.ctx.ensure_usable()?;
            canaries_ok &= fx.status_word() == 0
                && fx.bytes(PART)[fx.base[PART].2..]
                    .iter()
                    .all(|&b| b == PART_FILL)
                && fx.bytes(OUT)[fx.base[OUT].2..]
                    .iter()
                    .all(|&b| b == OUT_FILL)
                && testkit::read_bytes(&fx.ctx, &stage_k, stage_bytes + 16)[stage_bytes..]
                    .iter()
                    .all(|&b| b == STAGE_FILL)
                && testkit::read_bytes(&fx.ctx, &stage_v, stage_bytes + 16)[stage_bytes..]
                    .iter()
                    .all(|&b| b == STAGE_FILL);
            outs.push(fx.out_values());
        }
        Ok((refused, canaries_ok, [outs.remove(0), outs.remove(0)]))
    };

    let (refused, ok_q, outs_q_nan) = run_waves(&q_nan_input, true)?;
    let mut kv_nan_input = base_input;
    // Inject an F16 NaN (0x7e00) only in wave 1 (row 20, kv_head 0 -> query heads 0..8) while
    // waves 0 and 2 remain finite.
    kv_nan_input.k[20 * 2 * D] = 0x7e00;
    let (_, ok_kv, outs_kv_nan) = run_waves(&kv_nan_input, false)?;
    Ok(MergeNanOutcome {
        refused,
        canaries_ok: ok_q && ok_kv,
        outs_q_nan,
        outs_kv_nan,
    })
}

#[test]
#[ignore = "native GPU correctness; precompiled binary and GPU lock required"]
fn attn_prefill_merge_refuses_bad_slots_and_preserves_nan() {
    if !testkit::device_present("attn_prefill_merge_refuses_bad_slots_and_preserves_nan") {
        return;
    }
    let out = merge_refusal_and_nan_phase().expect("refusal and NaN propagation");
    assert_eq!(out.refused, vec![true; 3]);
    assert!(
        out.canaries_ok,
        "status word and trailing canaries must stay clean"
    );
    for buf in &out.outs_q_nan {
        // Head 0 had NaN query across all M rows -> all M*D values stay NaN; kv_head 1 heads stay finite.
        for t in 0..M {
            let row = &buf[t * 16 * D..];
            assert!(
                row[..D].iter().all(|v| v.is_nan()),
                "row {t} head 0 must remain NaN"
            );
            assert!(
                row[8 * D..9 * D].iter().all(|v| v.is_finite()),
                "row {t} head 8 must remain finite"
            );
        }
    }
    for buf in &out.outs_kv_nan {
        // Wave 1 kv_head 0 NaN must survive finite-wave merges across all M rows while kv_head 1 stays finite.
        for t in 0..M {
            let row = &buf[t * 16 * D..];
            assert!(
                row[..D].iter().all(|v| v.is_nan()),
                "row {t} kv_head 0 must remain NaN after single-wave KV NaN"
            );
            assert!(
                row[8 * D..9 * D].iter().all(|v| v.is_finite()),
                "row {t} kv_head 1 head 8 must stay finite"
            );
        }
    }
}
