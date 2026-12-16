//! Normal-API page partial/combine against independent dense input and f64 closed form.
use super::paged::{PagedQ8Input, PagedQ8Page, PagedQ8Range};
use super::{
    AttnDecodeQ8Call, AttnQ8CombineCall, AttnQ8PartialCall, AttnQ8Shape, AttnSpan, AttnSplit,
    attn_q8_part_bytes,
};
use crate::EngError;
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream, device_present};

const D: usize = 256;
const KV: usize = 2;
const G: usize = 8;
const C: usize = 256;
const N: usize = 257;
const P: usize = super::PAGED_SPLITS;
const ONE: u16 = 0x3c00;
const POISON: u16 = 0x7e00;
const ABS: f64 = 1e-5;
const E3: f64 = 1.0 / 131_072.0;

struct Rows {
    cells: usize,
    k: Vec<i8>,
    v: Vec<i8>,
    ks: Vec<u16>,
    vs: Vec<u16>,
}

fn base(head: usize, dim: usize) -> i8 {
    if head == 0 {
        1 + (dim % 7) as i8
    } else {
        2 - (dim % 5) as i8
    }
}

fn tail(head: usize, dim: usize) -> i8 {
    if head == 0 {
        3 - (dim % 3) as i8
    } else {
        -4 + (dim % 9) as i8
    }
}

fn tail_key(head: usize) -> i8 {
    if head == 0 { 1 } else { -2 }
}

fn dense() -> Rows {
    let mut rows = Rows {
        cells: N,
        k: vec![0; KV * N * D],
        v: vec![0; KV * N * D],
        ks: vec![ONE; KV * N * (D / 32)],
        vs: vec![ONE; KV * N * (D / 32)],
    };
    for head in 0..KV {
        for token in 0..N {
            for dim in 0..D {
                let offset = (head * N + token) * D + dim;
                if token == N - 1 && dim == 0 {
                    rows.k[offset] = tail_key(head);
                }
                rows.v[offset] = if token == N - 1 {
                    tail(head, dim)
                } else {
                    base(head, dim)
                };
            }
        }
    }
    rows
}

// Built in group/head/local-row order, not gathered from dense().
fn page(group: usize) -> Rows {
    let visible = if group == 0 { C } else { 1 };
    let mut rows = Rows {
        cells: C,
        k: vec![127; KV * C * D],
        v: vec![-127; KV * C * D],
        ks: vec![POISON; KV * C * (D / 32)],
        vs: vec![POISON; KV * C * (D / 32)],
    };
    for head in 0..KV {
        for local in 0..visible {
            for dim in 0..D {
                let offset = head * C * D + local * D + dim;
                rows.k[offset] = if group == 1 && dim == 0 {
                    tail_key(head)
                } else {
                    0
                };
                rows.v[offset] = if group == 1 {
                    tail(head, dim)
                } else {
                    base(head, dim)
                };
            }
            for quant_group in 0..D / 32 {
                let offset = (head * C + local) * (D / 32) + quant_group;
                rows.ks[offset] = ONE;
                rows.vs[offset] = ONE;
            }
        }
    }
    rows
}

fn shape(cells: usize) -> AttnQ8Shape {
    AttnQ8Shape {
        m: 1,
        n_head: KV * G,
        n_kv_head: KV,
        head_dim: D,
        cells,
        ld: 0,
    }
}

fn closed_form(head: usize, dim: usize) -> f64 {
    let kvh = head / G;
    let score = (head + 1) as f64 / 8.0 * f64::from(tail_key(kvh));
    (256.0 * f64::from(base(kvh, dim)) + score.exp() * f64::from(tail(kvh, dim)))
        / (256.0 + score.exp())
}

fn fixture_error(message: &str) -> EngError {
    EngError::BadRequest(format!("paged attention fixture: {message}"))
}

struct ErrorStats {
    max: f64,
    rms: f64,
}

// Apply the pre-frozen absolute bound AND the unchanged per-head E3 bound.
fn metrics(actual: &[f32], expected: &[f64]) -> Result<ErrorStats, EngError> {
    if actual.len() != KV * G * D || expected.len() != actual.len() {
        return Err(fixture_error("output length"));
    }
    let mut max = 0.0_f64;
    let mut squared = 0.0;
    for head in 0..KV * G {
        let start = head * D;
        let reference = &expected[start..start + D];
        let bound = E3 * reference.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        for dim in 0..D {
            let got = f64::from(actual[start + dim]);
            let error = (got - reference[dim]).abs();
            if !got.is_finite() || error > ABS || error > bound {
                return Err(fixture_error("nonfinite output or frozen absolute/E3 gate"));
            }
            max = max.max(error);
            squared += error * error;
        }
    }
    Ok(ErrorStats {
        max,
        rms: (squared / actual.len() as f64).sqrt(),
    })
}

struct GpuRows {
    k: DeviceBuffer,
    v: DeviceBuffer,
    ks: DeviceBuffer,
    vs: DeviceBuffer,
}

impl GpuRows {
    fn upload(ctx: &CudaContext, rows: &Rows) -> Result<Self, EngError> {
        Ok(Self {
            k: ctx.upload(&rows.k.iter().map(|v| *v as u8).collect::<Vec<_>>())?,
            v: ctx.upload(&rows.v.iter().map(|v| *v as u8).collect::<Vec<_>>())?,
            ks: ctx.upload(
                &rows
                    .ks
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            vs: ctx.upload(
                &rows
                    .vs
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
        })
    }
}

fn upload_f32(ctx: &CudaContext, values: &[f32]) -> Result<DeviceBuffer, EngError> {
    ctx.upload(
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn download(ctx: &CudaContext, buffer: &DeviceBuffer) -> Result<Vec<f32>, EngError> {
    let mut bytes = vec![0; KV * G * D * 4];
    ctx.download(buffer, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn run_dense(
    ctx: &CudaContext,
    stream: &DeviceStream,
    q: &DeviceBuffer,
    rows: &Rows,
) -> Result<Vec<f32>, EngError> {
    let gpu = GpuRows::upload(ctx, rows)?;
    let part = ctx.upload(&vec![0xff; attn_q8_part_bytes(1, KV, D, P)?])?;
    let out = ctx.upload(&vec![0xff; KV * G * D * 4])?;
    let len = ctx.upload(&(N as i32).to_le_bytes())?;
    ctx.attn_decode_q8(
        stream,
        AttnDecodeQ8Call {
            shape: shape(rows.cells),
            span: AttnSpan::FULL,
            split: AttnSplit {
                max_splits: P,
                min_keys: C,
            },
            scale: 1.0,
            q: q.range(0, q.bytes())?,
            proj: None,
            k_codes: gpu.k.range(0, gpu.k.bytes())?,
            k_scales: gpu.ks.range(0, gpu.ks.bytes())?,
            v_codes: gpu.v.range(0, gpu.v.bytes())?,
            v_scales: gpu.vs.range(0, gpu.vs.bytes())?,
            kv_len: len.range(0, 4)?,
            part: part.range(0, part.bytes())?,
            out: out.range(0, out.bytes())?,
        },
    )?;
    stream.synchronize()?;
    download(ctx, &out)
}

fn run_pages(
    ctx: &CudaContext,
    stream: &DeviceStream,
    q: &DeviceBuffer,
    pages: &[Rows; 2],
) -> Result<Vec<f32>, EngError> {
    let part = ctx.upload(&vec![0xff; attn_q8_part_bytes(1, KV, D, P)?])?;
    let out = ctx.upload(&vec![0xff; KV * G * D * 4])?;
    for (group, rows) in pages.iter().enumerate() {
        let gpu = GpuRows::upload(ctx, rows)?;
        ctx.attn_decode_q8_partial(
            stream,
            AttnQ8PartialCall {
                shape: shape(rows.cells),
                visible_keys: if group == 0 { C } else { 1 },
                group,
                scale: 1.0,
                q: q.range(0, q.bytes())?,
                k_codes: gpu.k.range(0, gpu.k.bytes())?,
                k_scales: gpu.ks.range(0, gpu.ks.bytes())?,
                v_codes: gpu.v.range(0, gpu.v.bytes())?,
                v_scales: gpu.vs.range(0, gpu.vs.bytes())?,
                part: part.range(0, part.bytes())?,
            },
        )?;
        // Local owners must outlive their queued read before the next page replaces them.
        stream.synchronize()?;
    }
    ctx.attn_decode_q8_combine(
        stream,
        AttnQ8CombineCall {
            shape: shape(C * 2),
            page_cells: C,
            visible_keys: N,
            part: part.range(0, part.bytes())?,
            proj: None,
            out: out.range(0, out.bytes())?,
        },
    )?;
    stream.synchronize()?;
    download(ctx, &out)
}

fn observations() -> Result<(ErrorStats, ErrorStats), EngError> {
    let dense_rows = dense();
    let pages = [page(0), page(1)];
    let expected: Vec<f64> = (0..KV * G)
        .flat_map(|head| (0..D).map(move |dim| closed_form(head, dim)))
        .collect();
    let mut queries = vec![0.0; KV * G * D];
    for head in 0..KV * G {
        queries[head * D] = (head + 1) as f32 / 8.0;
    }
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let q = upload_f32(&ctx, &queries)?;
    let reference = run_dense(&ctx, &stream, &q, &dense_rows)?;
    let dense_stats = metrics(&reference, &expected)?;
    eprintln!(
        "PAGED_DENSE_CONTROL_PASS max={} rms={}",
        dense_stats.max, dense_stats.rms
    );
    eprintln!("PAGED_PARTIAL_REAL_DEVICE_READY");
    let paged = run_pages(&ctx, &stream, &q, &pages)?;
    let paged_stats = metrics(&paged, &expected)?;
    let resident_reference: Vec<f64> = reference.iter().map(|v| f64::from(*v)).collect();
    let pair_stats = metrics(&paged, &resident_reference)?;
    eprintln!(
        "PAGED_ATTENTION_ERRORS paged_max={} paged_rms={} pair_max={} pair_rms={}",
        paged_stats.max, paged_stats.rms, pair_stats.max, pair_stats.rms
    );
    Ok((dense_stats, paged_stats))
}

#[test]
fn paged_partials_and_combine_match_independent_dense_and_f64() {
    if !device_present("paged_partials_and_combine_match_independent_dense_and_f64") {
        return;
    }
    let _stats = observations().expect("native paged attention partial/combine");
}

#[test]
fn paged_fixture_committed_rows_match_independent_dense() {
    let full = dense();
    for group in 0..2 {
        let p = page(group);
        let visible = if group == 0 { C } else { 1 };
        for head in 0..KV {
            for local in 0..visible {
                let f = (head * N + group * C + local) * D;
                let g = (head * C + local) * D;
                assert_eq!(&full.k[f..f + D], &p.k[g..g + D]);
                assert_eq!(&full.v[f..f + D], &p.v[g..g + D]);
                let fs = (head * N + group * C + local) * (D / 32);
                let gs = (head * C + local) * (D / 32);
                assert_eq!(&full.ks[fs..fs + D / 32], &p.ks[gs..gs + D / 32]);
                assert_eq!(&full.vs[fs..fs + D / 32], &p.vs[gs..gs + D / 32]);
            }
        }
        if group == 1 {
            assert_eq!(p.ks[D / 32], POISON);
        }
    }
}

// Identical split boundaries isolate the paged TU from resident split-plan differences.
fn identity_rows_for(kv: usize, d: usize, cells: usize, first: usize) -> Rows {
    let mut rows = Rows {
        cells,
        k: Vec::new(),
        v: Vec::new(),
        ks: Vec::new(),
        vs: Vec::new(),
    };
    for head in 0..kv {
        for local in 0..cells {
            let token = first + local;
            for dim in 0..d {
                rows.k
                    .push(((token * 7 + head * 11 + dim * 3) % 17) as i8 - 8);
                rows.v
                    .push(((token * 13 + head * 3 + dim * 5) % 23) as i8 - 11);
            }
            for quant in 0..d / 32 {
                rows.ks
                    .push([0x3400, 0x3800, ONE][(token + head + quant) % 3]);
                rows.vs
                    .push([0x3800, ONE, 0x4000][(token + head + quant) % 3]);
            }
        }
    }
    rows
}

fn identity_rows(d: usize, cells: usize, first: usize) -> Rows {
    identity_rows_for(KV, d, cells, first)
}

fn identity_case(d: usize, keys: usize, gated: bool) -> Result<(), EngError> {
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let heads = KV * G;
    let shape = AttnQ8Shape {
        m: 1,
        n_head: heads,
        n_kv_head: KV,
        head_dim: d,
        cells: keys,
        ld: heads * 2 * d,
    };
    let query: Vec<f32> = (0..heads * d)
        .map(|i| (i % 19) as f32 / 64.0 - 0.125)
        .collect();
    let q = upload_f32(&ctx, &query)?;
    let mut gate = vec![f32::NAN; heads * 2 * d];
    for head in 0..heads {
        for dim in 0..d {
            gate[head * 2 * d + d + dim] = ((head + dim) % 13) as f32 / 8.0 - 0.75;
        }
    }
    let projection = upload_f32(&ctx, &gate)?;
    let proj = if gated {
        Some(projection.range(0, projection.bytes())?)
    } else {
        None
    };
    let dense = GpuRows::upload(&ctx, &identity_rows(d, keys, 0))?;
    let scratch_bytes = attn_q8_part_bytes(1, KV, d, P)?;
    let resident_part = ctx.upload(&vec![0xff; scratch_bytes])?;
    let paged_part = ctx.upload(&vec![0xff; scratch_bytes])?;
    let resident_out = ctx.allocate(heads * d * 4)?;
    let paged_out = ctx.allocate(heads * d * 4)?;
    let len = ctx.upload(&(keys as i32).to_le_bytes())?;
    ctx.attn_decode_q8(
        &stream,
        AttnDecodeQ8Call {
            shape,
            span: AttnSpan::FULL,
            split: AttnSplit {
                max_splits: P,
                min_keys: C,
            },
            scale: 0.25,
            q: q.range(0, q.bytes())?,
            proj,
            k_codes: dense.k.range(0, dense.k.bytes())?,
            k_scales: dense.ks.range(0, dense.ks.bytes())?,
            v_codes: dense.v.range(0, dense.v.bytes())?,
            v_scales: dense.vs.range(0, dense.vs.bytes())?,
            kv_len: len.range(0, 4)?,
            part: resident_part.range(0, scratch_bytes)?,
            out: resident_out.range(0, resident_out.bytes())?,
        },
    )?;
    let groups = keys.div_ceil(C);
    for group in 0..groups {
        let page = GpuRows::upload(&ctx, &identity_rows(d, C, group * C))?;
        ctx.attn_decode_q8_partial(
            &stream,
            AttnQ8PartialCall {
                shape: AttnQ8Shape { cells: C, ..shape },
                visible_keys: (keys - group * C).min(C),
                group,
                scale: 0.25,
                q: q.range(0, q.bytes())?,
                k_codes: page.k.range(0, page.k.bytes())?,
                k_scales: page.ks.range(0, page.ks.bytes())?,
                v_codes: page.v.range(0, page.v.bytes())?,
                v_scales: page.vs.range(0, page.vs.bytes())?,
                part: paged_part.range(0, scratch_bytes)?,
            },
        )?;
        stream.synchronize()?;
    }
    ctx.attn_decode_q8_combine(
        &stream,
        AttnQ8CombineCall {
            shape: AttnQ8Shape {
                cells: C * P,
                ..shape
            },
            page_cells: C,
            visible_keys: keys,
            part: paged_part.range(0, scratch_bytes)?,
            proj,
            out: paged_out.range(0, paged_out.bytes())?,
        },
    )?;
    stream.synchronize()?;
    let mut resident = vec![0; scratch_bytes];
    let mut paged = vec![0; scratch_bytes];
    ctx.download(&resident_part, &mut resident)?;
    ctx.download(&paged_part, &mut paged)?;
    for head in 0..KV {
        for group in 0..groups {
            let cell = head * P + group;
            // The native partial buffer stores every statistic before any accumulator.
            for (start, bytes) in [
                (cell * G * 2 * 4, G * 2 * 4),
                ((KV * P * G * 2 + cell * G * d) * 4, G * d * 4),
            ] {
                assert_eq!(
                    &paged[start..start + bytes],
                    &resident[start..start + bytes],
                    "partial D{d} keys{keys} gate{gated} head{head} group{group} offset{start}"
                );
            }
        }
    }
    resident.resize(resident_out.bytes(), 0);
    paged.resize(paged_out.bytes(), 0);
    ctx.download(&resident_out, &mut resident)?;
    ctx.download(&paged_out, &mut paged)?;
    assert!(
        resident
            .as_chunks::<4>()
            .0
            .iter()
            .all(|b| f32::from_le_bytes(*b).is_finite())
    );
    assert!(
        resident
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| f32::from_le_bytes(*b) != 0.0)
    );
    assert_eq!(paged, resident, "output D{d} keys{keys} gate{gated}");
    eprintln!(
        "PAGED_IDENTITY D={d} keys={keys} gated={gated} groups={groups} partials_equal=true output_equal=true"
    );
    Ok(())
}

#[test]
fn identity_pages_are_bit_exact_for_d128_and_d256() {
    if !device_present("identity_pages_are_bit_exact_for_d128_and_d256") {
        return;
    }
    for d in [128, 256] {
        for keys in [1023, 1024, 16383, 16384] {
            for gated in [false, true] {
                identity_case(d, keys, gated).expect("paged/resident identity boundaries");
            }
        }
    }
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    match exp {
        0 => sign * f64::from(frac) * 2.0_f64.powi(-24),
        31 => {
            if frac == 0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => sign * (1.0 + f64::from(frac) / 1024.0) * 2.0_f64.powi(exp - 15),
    }
}

fn paged_q8_f64_reference(
    shape: &AttnQ8Shape,
    scale: f32,
    query: &[f32],
    gate: Option<&[f32]>,
    rows: &Rows,
    visible_keys: usize,
) -> Vec<f64> {
    let (heads, kv, d) = (shape.n_head, shape.n_kv_head, shape.head_dim);
    let g = heads / kv;
    let quant_groups = d / 32;
    let mut out = vec![0.0_f64; heads * d];
    for head in 0..heads {
        let kvh = head / g;
        let mut scores = vec![0.0_f64; visible_keys];
        let mut m = f64::NEG_INFINITY;
        for (token, score_slot) in scores.iter_mut().enumerate().take(visible_keys) {
            let cell = kvh * rows.cells + token;
            let mut dot = 0.0_f64;
            for dim in 0..d {
                let qv = f64::from(query[head * d + dim]) * f64::from(scale);
                let ks = f16_bits_to_f64(rows.ks[cell * quant_groups + (dim / 32)]);
                let kv_val = f64::from(rows.k[cell * d + dim]) * ks;
                dot += qv * kv_val;
            }
            *score_slot = dot;
            m = m.max(dot);
        }
        let mut weights = Vec::with_capacity(visible_keys);
        let mut denom = 0.0_f64;
        for &sc in &scores {
            let w = (sc - m).exp();
            denom += w;
            weights.push(w);
        }
        for dim in 0..d {
            let mut acc = 0.0_f64;
            for (token, &w) in weights.iter().enumerate() {
                let cell = kvh * rows.cells + token;
                let vs = f16_bits_to_f64(rows.vs[cell * quant_groups + (dim / 32)]);
                acc += w * f64::from(rows.v[cell * d + dim]) * vs;
            }
            let sig = match gate {
                Some(gbuf) => 1.0 / (1.0 + (-f64::from(gbuf[head * 2 * d + d + dim])).exp()),
                None => 1.0,
            };
            out[head * d + dim] = (acc / denom) * sig;
        }
    }
    out
}

fn check_f64_reference(
    actual_bytes: &[u8],
    expected: &[f64],
    heads: usize,
    d: usize,
    label: &str,
) -> Result<(), EngError> {
    if actual_bytes.len() != expected.len() * 4 {
        return Err(fixture_error("output length"));
    }
    let actual: Vec<f32> = actual_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if !actual.iter().all(|v| v.is_finite()) || !actual.iter().any(|&v| v != 0.0) {
        return Err(fixture_error("non-finite or zero output"));
    }
    for head in 0..heads {
        let start = head * d;
        let reference = &expected[start..start + d];
        let bound = E3 * reference.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        for dim in 0..d {
            let got = f64::from(actual[start + dim]);
            let error = (got - reference[dim]).abs();
            if error > ABS || error > bound {
                return Err(fixture_error(&format!(
                    "{label} head{head} dim{dim}: got={got} ref={} err={error} bound={bound}",
                    reference[dim]
                )));
            }
        }
    }
    Ok(())
}

fn verify_gqa_paged_case(
    d: usize,
    kv: usize,
    g: usize,
    keys: usize,
    gated: bool,
) -> Result<(), EngError> {
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let heads = kv * g;
    let page_cells = C;
    let shape = AttnQ8Shape {
        m: 1,
        n_head: heads,
        n_kv_head: kv,
        head_dim: d,
        cells: keys.max(page_cells),
        ld: heads * 2 * d,
    };
    let query: Vec<f32> = (0..heads * d)
        .map(|i| (i % 19) as f32 / 64.0 - 0.125)
        .collect();
    let q = upload_f32(&ctx, &query)?;
    let mut gate = vec![f32::NAN; heads * 2 * d];
    for head in 0..heads {
        for dim in 0..d {
            gate[head * 2 * d + d + dim] = ((head + dim) % 13) as f32 / 8.0 - 0.75;
        }
    }
    let projection = upload_f32(&ctx, &gate)?;
    let proj = if gated {
        Some(projection.range(0, projection.bytes())?)
    } else {
        None
    };
    let dense_rows = identity_rows_for(kv, d, keys, 0);
    let expected = paged_q8_f64_reference(
        &shape,
        0.25,
        &query,
        if gated { Some(&gate) } else { None },
        &dense_rows,
        keys,
    );

    let mut push_scratch = ctx.paged_q8_scratch(shape, page_cells)?;
    let page_out = ctx.upload(&vec![0xffu8; heads * d * 4])?;
    let mut pass = push_scratch.begin(
        &ctx,
        &stream,
        PagedQ8Input {
            visible_keys: keys,
            scale: 0.25,
            q: q.range(0, q.bytes())?,
        },
    )?;
    let groups = keys.div_ceil(page_cells);
    let mut owned_pages = Vec::with_capacity(groups);
    for group in 0..groups {
        let mut rows = identity_rows_for(kv, d, page_cells, group * page_cells);
        let visible = (keys - group * page_cells).min(page_cells);
        for head in 0..kv {
            for local in visible..page_cells {
                let s0 = (head * page_cells + local) * (d / 32);
                for quant in 0..d / 32 {
                    rows.ks[s0 + quant] = POISON;
                    rows.vs[s0 + quant] = POISON;
                }
            }
        }
        let gpu_page = GpuRows::upload(&ctx, &rows)?;
        pass.push(PagedQ8Page {
            group,
            k_codes: gpu_page.k.range(0, gpu_page.k.bytes())?,
            k_scales: gpu_page.ks.range(0, gpu_page.ks.bytes())?,
            v_codes: gpu_page.v.range(0, gpu_page.v.bytes())?,
            v_scales: gpu_page.vs.range(0, gpu_page.vs.bytes())?,
        })?;
        owned_pages.push(gpu_page);
    }
    pass.finish(proj, page_out.range(0, page_out.bytes())?)?;
    stream.synchronize()?;
    let mut page_bytes = vec![0u8; page_out.bytes()];
    ctx.download(&page_out, &mut page_bytes)?;
    check_f64_reference(
        &page_bytes,
        &expected,
        heads,
        d,
        &format!("paged-push G={g} KV={kv} D={d} keys={keys} gated={gated}"),
    )?;

    // Also exercise multi-split push_range + finish_ranges on a fresh poisoned scratch.
    let mut range_scratch = ctx.paged_q8_scratch(shape, page_cells)?;
    let gpu_full = GpuRows::upload(&ctx, &dense_rows)?;
    let range_out = ctx.upload(&vec![0xffu8; heads * d * 4])?;
    let split_at = keys / 2;
    let mut range_pass = range_scratch.begin(
        &ctx,
        &stream,
        PagedQ8Input {
            visible_keys: keys,
            scale: 0.25,
            q: q.range(0, q.bytes())?,
        },
    )?;
    let s1 = range_pass.push_range(PagedQ8Range {
        cells: dense_rows.cells,
        first_key: 0,
        key_count: split_at,
        num_splits: 2,
        min_keys: 64,
        k_codes: gpu_full.k.range(0, gpu_full.k.bytes())?,
        k_scales: gpu_full.ks.range(0, gpu_full.ks.bytes())?,
        v_codes: gpu_full.v.range(0, gpu_full.v.bytes())?,
        v_scales: gpu_full.vs.range(0, gpu_full.vs.bytes())?,
    })?;
    let s2 = range_pass.push_range(PagedQ8Range {
        cells: dense_rows.cells,
        first_key: split_at,
        key_count: keys - split_at,
        num_splits: 3,
        min_keys: 64,
        k_codes: gpu_full.k.range(0, gpu_full.k.bytes())?,
        k_scales: gpu_full.ks.range(0, gpu_full.ks.bytes())?,
        v_codes: gpu_full.v.range(0, gpu_full.v.bytes())?,
        v_scales: gpu_full.vs.range(0, gpu_full.vs.bytes())?,
    })?;
    if s1 == 0 || s2 == 0 {
        return Err(fixture_error("range split produced zero active splits"));
    }
    range_pass.finish_ranges(proj, range_out.range(0, range_out.bytes())?)?;
    stream.synchronize()?;
    let mut range_bytes = vec![0u8; range_out.bytes()];
    ctx.download(&range_out, &mut range_bytes)?;
    check_f64_reference(
        &range_bytes,
        &expected,
        heads,
        d,
        &format!("paged-range G={g} KV={kv} D={d} keys={keys} gated={gated}"),
    )?;
    eprintln!(
        "PAGED_CROSS_FAMILY G={g} KV={kv} D={d} keys={keys} gated={gated} push_vs_f64=PASS range_vs_f64=PASS"
    );
    Ok(())
}

#[test]
fn paged_cross_family_gqa_geometries_match_f64_reference() {
    if !device_present("paged_cross_family_gqa_geometries_match_f64_reference") {
        return;
    }
    // Negative controls: unsupported (G=16, D=256) and G=6 must fail closed as BadRequest
    // before touching CUDA and keep the backend usable for subsequent geometries.
    let ctx = CudaContext::new().expect("cuda context");
    for bad in [
        AttnQ8Shape {
            m: 1,
            n_head: 32,
            n_kv_head: 2,
            head_dim: 256,
            cells: 256,
            ld: 0,
        },
        AttnQ8Shape {
            m: 1,
            n_head: 12,
            n_kv_head: 2,
            head_dim: 128,
            cells: 256,
            ld: 0,
        },
    ] {
        assert!(
            matches!(ctx.paged_q8_scratch(bad, C), Err(EngError::BadRequest(_))),
            "expected BadRequest for unsupported paged GQA shape {bad:?}"
        );
    }
    drop(ctx);

    // Covers all 5 specializations: (4, 256) SenseNova/Qwen3.5, (8, 256) Qwen3.6,
    // (4, 128), (8, 128) Flint, and (16, 128) MiniCPM5.
    for (g, kv, d) in [
        (4, 2, 256),
        (8, 2, 256),
        (4, 2, 128),
        (8, 2, 128),
        (16, 2, 128),
    ] {
        for keys in [320, 1025] {
            for gated in [false, true] {
                verify_gqa_paged_case(d, kv, g, keys, gated)
                    .expect("cross-family paged GQA geometry parity");
            }
        }
    }
}
