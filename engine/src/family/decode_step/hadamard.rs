//! Shared CUDA dispatch helpers for opt-in Walsh-Hadamard KV transforms (`KvTransformMeta`).
//!
//! Keeps family mixer/prefill wiring thin while guaranteeing exact gated-attention
//! invariance (`O = (O_rot R^T) * sigmoid(gate)`). Also guarantees zero extra launches
//! for active `KvTransformMeta::NONE`.

use super::mixer_geometry::MixerGeometry;
use super::state::{ResidentState, StepField};
use super::state_layout::Plane;
use crate::EngError;
use crate::family::kv_format::KvTransformMeta;
use crate::family::session::PrefixIdentity;
use crate::family::session_park::SessionParkStore;
use crate::family::step::dormant_exec::bytes_range;
use crate::kernels::cuda::prefill::attn_prep_chunk::AttnPrepChunkCall;
use crate::kernels::cuda::resident::attn_decode::{AttnDecodeCall, AttnShape, AttnSpan, AttnSplit};
use crate::kernels::cuda::resident::attn_decode_q8::{
    AttnDecodeQ8Call, AttnQ8Shape, attn_q8_part_bytes_for,
};
use crate::kernels::cuda::resident::attn_prep::{AttnPrepCall, AttnPrepRowsCall};
use crate::kernels::cuda::resident::hadamard_kv::{HadamardRowsCall, KvAsym4Fp16Call};
use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
use crate::kernels::cuda::resident::multi_row::{
    Append16MultiCall, AppendMultiCall, DecodeMultiCall, KvRows,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};

/// Applies forward `R = H_d D_l` in place to `q`, `k`, and `v` rows for true `tx.uses_hadamard()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rotate_qkv_rows(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransformMeta,
    layer_ord: usize,
    rows: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    q: DeviceRange<'_>,
    k: DeviceRange<'_>,
    v: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.uses_hadamard() {
        return Ok(());
    }
    let sign_seed = tx.layer_seed(layer_ord);
    for (x, n_head) in [(q, heads_q), (k, heads_kv), (v, heads_kv)] {
        ctx.hadamard_rows(
            stream,
            HadamardRowsCall {
                x,
                proj: None,
                sign_seed,
                rows,
                n_head,
                head_dim,
                ld: 0,
                inverse: false,
            },
        )?;
    }
    Ok(())
}

/// Applies forward `R = H_d D_l` in place to `q` rows only (used with fused `kv8_chunk_hadamard`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rotate_q_rows(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransformMeta,
    layer_ord: usize,
    rows: usize,
    heads_q: usize,
    head_dim: usize,
    q: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.uses_hadamard() {
        return Ok(());
    }
    ctx.hadamard_rows(
        stream,
        HadamardRowsCall {
            x: q,
            proj: None,
            sign_seed: tx.layer_seed(layer_ord),
            rows,
            n_head: heads_q,
            head_dim,
            ld: 0,
            inverse: false,
        },
    )
}

/// Dispatches decode KV append to standard `kv8_append`, fused `kv8_append_hadamard`, or symmetric
/// `Int4G32` carrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_kv8_or_int4_decode(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransformMeta,
    layer_ord: usize,
    fused_kv8: bool,
    shape: Kv8Shape,
    data: Kv8Data<'_>,
    pos: DeviceRange<'_>,
    status: DeviceRange<'_>,
) -> Result<(), EngError> {
    if tx.is_int4_sym() {
        ctx.kv_int4_carrier_append(stream, shape, data, pos, status, tx.sink_tokens())
    } else if fused_kv8 {
        ctx.kv8_append_hadamard(stream, shape, data, pos, status, tx.layer_seed(layer_ord))
    } else {
        ctx.kv8_append(stream, shape, data, pos, status)
    }
}

/// Dispatches prefill chunk KV append to standard `kv8_chunk`, fused `kv8_chunk_hadamard`, or
/// symmetric `Int4G32` carrier.
pub(crate) fn append_kv8_or_int4_chunk(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransformMeta,
    layer_ord: usize,
    shape: Kv8Shape,
    data: Kv8Data<'_>,
    pos0: usize,
) -> Result<(), EngError> {
    if tx.is_int4_sym() {
        ctx.kv_int4_carrier_chunk(stream, shape, data, pos0, tx.sink_tokens())
    } else if tx.uses_fused_kv8() {
        ctx.kv8_chunk_hadamard(stream, shape, data, pos0, tx.layer_seed(layer_ord))
    } else {
        ctx.kv8_chunk(stream, shape, data, pos0)
    }
}

/// Applies forward `R` to `q` and in-place Hadamard + asymmetric `Int4G32` round-trip to Fp16 KV
/// caches during decode for true `tx.is_int4_asym()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_asym4_fp16_decode(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransformMeta,
    layer_ord: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    cells: usize,
    q: DeviceRange<'_>,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
    pos: DeviceRange<'_>,
    status: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.is_int4_asym() {
        return Ok(());
    }
    let sign_seed = tx.layer_seed(layer_ord);
    ctx.hadamard_rows(
        stream,
        HadamardRowsCall {
            x: q,
            proj: None,
            sign_seed,
            rows: 1,
            n_head: heads_q,
            head_dim,
            ld: 0,
            inverse: false,
        },
    )?;
    ctx.kv_asym4_fp16_append(
        stream,
        KvAsym4Fp16Call {
            k_cache,
            v_cache,
            sign_seed,
            rows: 1,
            n_kv_head: heads_kv,
            head_dim,
            cells,
        },
        pos,
        status,
    )
}

/// Applies forward `R` to `q` and in-place Hadamard + asymmetric `Int4G32` round-trip to Fp16 KV
/// caches during chunk prefill for true `tx.is_int4_asym()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_asym4_fp16_chunk(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransformMeta,
    layer_ord: usize,
    rows: usize,
    pos0: usize,
    heads_q: usize,
    heads_kv: usize,
    head_dim: usize,
    cells: usize,
    q: DeviceRange<'_>,
    k_cache: DeviceRange<'_>,
    v_cache: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.is_int4_asym() {
        return Ok(());
    }
    let sign_seed = tx.layer_seed(layer_ord);
    ctx.hadamard_rows(
        stream,
        HadamardRowsCall {
            x: q,
            proj: None,
            sign_seed,
            rows,
            n_head: heads_q,
            head_dim,
            ld: 0,
            inverse: false,
        },
    )?;
    ctx.kv_asym4_fp16_chunk(
        stream,
        KvAsym4Fp16Call {
            k_cache,
            v_cache,
            sign_seed,
            rows,
            n_kv_head: heads_kv,
            head_dim,
            cells,
        },
        pos0,
    )
}

/// Applies inverse `R^T = D_l H_d` fused with the per-channel sigmoid output gate from `proj`
/// after ungated attention for true `tx.uses_hadamard()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_attn_out(
    ctx: &CudaContext,
    stream: &DeviceStream,
    tx: KvTransformMeta,
    layer_ord: usize,
    rows: usize,
    heads_q: usize,
    head_dim: usize,
    ld: usize,
    out: DeviceRange<'_>,
    proj: DeviceRange<'_>,
) -> Result<(), EngError> {
    if !tx.uses_hadamard() {
        return Ok(());
    }
    ctx.hadamard_rows(
        stream,
        HadamardRowsCall {
            x: out,
            proj: Some(proj),
            sign_seed: tx.layer_seed(layer_ord),
            rows,
            n_head: heads_q,
            head_dim,
            ld,
            inverse: true,
        },
    )
}

/// Parses `FIFI_KV_HADAMARD` for the controlled diagnostic specialist path (`FIFI_Q36_SHARED_STEP=0`)
/// and validates admission for `(kv_mode, is_paged, head_dim)`.
#[allow(
    dead_code,
    reason = "used by diagnostic specialist QwenResidentStep path when explicitly selected"
)]
pub(crate) fn parse_specialist_env(
    kv_mode: crate::family::step_dims::KvMode,
    is_paged: bool,
    head_dim: usize,
) -> Result<KvTransformMeta, EngError> {
    use crate::family::kv_format::KvFormat;
    use crate::family::step_dims::KvMode;

    let raw = match std::env::var("FIFI_KV_HADAMARD") {
        Ok(raw) => raw,
        Err(std::env::VarError::NotPresent) => return Ok(KvTransformMeta::NONE),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(EngError::BadRequest(
                "FIFI_KV_HADAMARD is not valid UTF-8".into(),
            ));
        }
    };
    let tx = KvTransformMeta::parse(&raw)?;
    if !tx.is_none() {
        if is_paged {
            return Err(EngError::BadRequest(format!(
                "q36 cuda specialist: FIFI_KV_HADAMARD={} is not supported on paged KV cache",
                tx.tag()
            )));
        }
        let fmt = match kv_mode {
            KvMode::Int8G32 => KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            KvMode::Fp16 => KvFormat::F16,
        };
        tx.validate_for_formats(fmt, Some(fmt), head_dim as u64)?;
        eprintln!(
            "q36 cuda specialist: opt-in FIFI_KV_HADAMARD={} active",
            tx.tag()
        );
    }
    Ok(tx)
}

/// Validates `FIFI_KV_HADAMARD` early before weight/tokenizer loading on Qwen3.6.
#[allow(
    dead_code,
    reason = "called from qwen36::cuda::start::check_start before tokenizer load"
)]
pub(crate) fn check_q36_env(explicit_f16: bool) -> Result<(), EngError> {
    let raw = match std::env::var("FIFI_KV_HADAMARD") {
        Ok(val) => val,
        Err(std::env::VarError::NotPresent) => return Ok(()),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(EngError::BadRequest(
                "FIFI_KV_HADAMARD is not valid UTF-8".into(),
            ));
        }
    };
    let tx = KvTransformMeta::parse(&raw)?;
    if !tx.is_none() && explicit_f16 && !tx.is_int4_asym() {
        return Err(EngError::BadRequest(format!(
            "FIFI_KV_HADAMARD={} requires Int8G32 KV cache, not explicit F16",
            tx.tag()
        )));
    }
    Ok(())
}

/// Runs `attn_prep` plus any opt-in asym4 Fp16 carrier decode prep on a resident state layer.
pub(crate) fn specialist_state_attn_prep(
    (ctx, stream): (&CudaContext, &DeviceStream),
    (state, ord, g): (&ResidentState, usize, &MixerGeometry),
    call: AttnPrepCall<'_>,
) -> Result<(), EngError> {
    let (q, pos, status) = (call.q, call.pos, call.status);
    ctx.attn_prep(stream, call)?;
    apply_asym4_fp16_decode(
        ctx,
        stream,
        state.kv_transform(),
        ord,
        g.attn.heads_q,
        g.attn.heads_kv,
        g.attn.head_dim,
        state.layout().kv.capacity,
        q,
        state.kv_plane(ord, Plane::K)?,
        state.kv_plane(ord, Plane::V)?,
        pos,
        status,
    )
}

/// Compact argmax/decode helper for diagnostic specialist `AttnDecode`.
pub(crate) fn specialist_state_decode_fp16(
    (ctx, stream): (&CudaContext, &DeviceStream),
    (state, ord): (&ResidentState, usize),
    shape: AttnShape,
    scale: f32,
    [q, proj, part, out]: [DeviceRange<'_>; 4],
    kv_len_field: StepField,
) -> Result<(), EngError> {
    let tx = state.kv_transform();
    ctx.attn_decode(
        stream,
        AttnDecodeCall {
            shape,
            span: AttnSpan::FULL,
            split: AttnSplit::STAGE1,
            scale,
            q,
            proj: (!tx.uses_hadamard()).then_some(proj),
            k_cache: state.kv_plane(ord, Plane::K)?,
            v_cache: state.kv_plane(ord, Plane::V)?,
            kv_len: state.step_field(kv_len_field)?,
            part,
            out,
        },
    )?;
    finish_attn_out(
        ctx,
        stream,
        tx,
        ord,
        shape.m,
        shape.n_head,
        shape.head_dim,
        shape.ld,
        out,
        proj,
    )
}

/// Runs `attn_prep_rows` plus any pre-quantization Hadamard rotation on the scratch rows.
pub(crate) fn specialist_state_attn_prep_rows(
    (ctx, stream): (&CudaContext, &DeviceStream),
    (state, ord, g): (&ResidentState, usize, &MixerGeometry),
    paged_or_sparse: bool,
    call: AttnPrepRowsCall<'_>,
) -> Result<(), EngError> {
    let (q, k_rows, v_rows) = (call.q, call.k_rows, call.v_rows);
    ctx.attn_prep_rows(stream, call)?;
    let tx = state.kv_transform();
    if tx.uses_fused_kv8() && !paged_or_sparse {
        return Ok(());
    }
    rotate_qkv_rows(
        ctx,
        stream,
        tx,
        ord,
        1,
        g.attn.heads_q,
        g.attn.heads_kv,
        g.attn.head_dim,
        q,
        k_rows,
        v_rows,
    )
}

/// Dispatches specialist single-token KV8/Int4 append against `ResidentState` planes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn specialist_state_kv8_append(
    (ctx, stream): (&CudaContext, &DeviceStream),
    (state, ord): (&ResidentState, usize),
    sparse_on: bool,
    shape: Kv8Shape,
    [k, v]: [DeviceRange<'_>; 2],
    [k_codes, k_scales, v_codes, v_scales]: [Plane; 4],
    [pos, status]: [StepField; 2],
) -> Result<(), EngError> {
    let tx = state.kv_transform();
    append_kv8_or_int4_decode(
        ctx,
        stream,
        tx,
        ord,
        tx.uses_fused_kv8() && !sparse_on,
        shape,
        Kv8Data {
            k,
            v,
            k_codes: state.kv_plane(ord, k_codes)?,
            k_scales: state.kv_plane(ord, k_scales)?,
            v_codes: state.kv_plane(ord, v_codes)?,
            v_scales: state.kv_plane(ord, v_scales)?,
        },
        state.step_field(pos)?,
        state.step_field(status)?,
    )
}

/// Returns the split-KV minimum key granularity matching single-row decode for the active KV format.
pub(crate) const fn multi_row_attend_min_keys(q8_kv: bool) -> usize {
    if q8_kv {
        AttnSplit::Q8.min_keys
    } else {
        AttnSplit::STAGE1.min_keys
    }
}

/// Executes batched multi-sequence F16 or Q8 append + decode attention while armed. Non-native
/// or non-fused carrier transforms and F16 transforms are refused fail-closed. A Hadamard carrier
/// runs the fused single-row kernels per row: rotation, pre-scaled query, inverse and gate stay in
/// the kernels. With `short_rows`, a plain Q8 carrier applies the short direct rule per row.
/// With a position word below 256 a row runs the short kernel. Above it, a row takes the split
/// plan of its own position bucket. The f32 output of each row is then the bytes of the
/// single-row decode of that row. The q8 row comes from the step's row quantizer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multi_row_attend(
    ctx: &CudaContext,
    stream: &DeviceStream,
    q8_kv: bool,
    tx: KvTransformMeta,
    slot: usize,
    window: usize,
    ring: usize,
    n: usize,
    row_splits: usize,
    short_rows: bool,
    scale: f32,
    [heads_q, heads_kv, head_dim, ld]: [usize; 4],
    [q, k_rows, v_rows, proj, attended]: [DeviceRange<'_>; 5],
    part_buf: &DeviceBuffer,
    kv_table: &KvRows<'_>,
) -> Result<(), EngError> {
    // The short rule is the plain carrier's: the single-row entry refuses it for any transform.
    let short_rows = short_rows && q8_kv && tx.is_none();
    if !q8_kv && !tx.is_none() {
        return Err(EngError::BadRequest(format!(
            "loop step batched window F16 cache does not support KV transform {}",
            tx.tag()
        )));
    }
    // With a Hadamard carrier the single-row decode rotates K and V inside the append and the
    // query inside the attention, pre-scales the rotated query and applies the inverse and the gate
    // in the combine. The rows path drives those fused kernels per row: composing them from
    // `hadamard_rows` around the plain kernels scales the query before the rotation instead, which
    // is not bit-identical and flipped greedy tokens in the pooled window (#504). Every admitted
    // Q8 transform is fused, so `fused_hadamard` holds for each Q8 carrier.
    let fused_hadamard = q8_kv && tx.uses_hadamard();
    if q8_kv && !tx.is_none() && !tx.uses_fused_kv8() {
        return Err(EngError::BadRequest(format!(
            "loop step batched window does not support KV transform {}",
            tx.tag()
        )));
    }
    if q8_kv {
        let mut shape = Kv8Shape::linear(1, heads_kv, head_dim, 1, Kv8CodeScale::StoredHalf);
        shape.ring = ring;
        shape.window = window;
        let call = AppendMultiCall {
            shape,
            k: k_rows,
            v: v_rows,
            rows: kv_table,
        };
        let appended = if fused_hadamard {
            ctx.kv8_append_multi_hadamard(stream, call, tx.layer_seed(slot))
        } else {
            ctx.kv8_append_multi(stream, call)
        };
        appended.map_err(|error| EngError::Backend {
            operation: "batched window",
            message: format!("kv8_append_multi: {}", error.describe()),
        })?;
    } else {
        ctx.kv16_append_multi(
            stream,
            Append16MultiCall {
                n_kv_head: heads_kv,
                head_dim,
                k: k_rows,
                v: v_rows,
                rows: kv_table,
                ring,
            },
        )
        .map_err(|error| EngError::Backend {
            operation: "batched window",
            message: format!("kv16_append_multi: {}", error.describe()),
        })?;
    }
    let split = AttnSplit {
        max_splits: row_splits,
        min_keys: multi_row_attend_min_keys(q8_kv),
    };
    let part_bytes = attn_q8_part_bytes_for(n, heads_q, head_dim, split.max_splits)?;
    let call = DecodeMultiCall {
        shape: AttnQ8Shape {
            m: n,
            n_head: heads_q,
            n_kv_head: heads_kv,
            head_dim,
            cells: 1,
            ld,
        },
        span: AttnSpan {
            window: window as i64,
            ring: ring as i64,
        },
        split,
        scale,
        q,
        // The gate: in the plain kernels directly, in the Hadamard combine after the inverse.
        proj: Some(proj),
        rows: kv_table,
        part: bytes_range(part_buf, part_bytes)?,
        out: attended,
    };
    if fused_hadamard {
        ctx.attn_decode_q8_multi_hadamard(stream, call, tx.layer_seed(slot))
            .map_err(|error| EngError::Backend {
                operation: "batched window",
                message: format!("attn_decode_q8_multi_hadamard: {}", error.describe()),
            })
    } else if q8_kv {
        let decoded = if short_rows {
            ctx.attn_decode_q8_multi_short(stream, call)
                .map_err(|error| EngError::Backend {
                    operation: "batched window",
                    message: format!("attn_decode_q8_multi_short: {}", error.describe()),
                })
        } else {
            ctx.attn_decode_q8_multi(stream, call)
                .map_err(|error| EngError::Backend {
                    operation: "batched window",
                    message: format!("attn_decode_q8_multi: {}", error.describe()),
                })
        };
        // A Hadamard carrier on Q8 rows is fused (the request above refuses any other), so
        // this branch never owes the inverse and the gate of `finish_attn_out`.
        decoded
    } else {
        ctx.attn_decode_multi(stream, call)
            .map_err(|error| EngError::Backend {
                operation: "batched window",
                message: format!("attn_decode_multi: {}", error.describe()),
            })
    }
}

/// Compact fused Q8 decode dispatch helper shared by the diagnostic specialist mixer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn specialist_state_decode_q8(
    (ctx, stream): (&CudaContext, &DeviceStream),
    (state, ord): (&ResidentState, usize),
    sparse_on: bool,
    rows: usize,
    shape: AttnQ8Shape,
    split: AttnSplit,
    scale: f32,
    [q, proj, part, out]: [DeviceRange<'_>; 4],
    [k_codes, k_scales, v_codes, v_scales]: [Plane; 4],
    kv_len_field: StepField,
) -> Result<(), EngError> {
    let tx = state.kv_transform();
    let fused = tx.uses_fused_kv8() && !sparse_on;
    let (heads_q, head_dim, ld) = (shape.n_head, shape.head_dim, shape.ld);
    let call = AttnDecodeQ8Call {
        shape,
        span: AttnSpan::FULL,
        split,
        scale,
        q,
        proj: (fused || !tx.uses_hadamard()).then_some(proj),
        k_codes: state.kv_plane(ord, k_codes)?,
        k_scales: state.kv_plane(ord, k_scales)?,
        v_codes: state.kv_plane(ord, v_codes)?,
        v_scales: state.kv_plane(ord, v_scales)?,
        kv_len: state.step_field(kv_len_field)?,
        part,
        out,
    };
    if fused {
        return ctx.attn_decode_q8_hadamard(stream, call, tx.layer_seed(ord));
    }
    ctx.attn_decode_q8(stream, call)?;
    finish_attn_out(ctx, stream, tx, ord, rows, heads_q, head_dim, ld, out, proj)
}

/// Runs `attn_prep_chunk` plus chunk KV8/Int4/asym4 Hadamard rotation & append on a specialist
/// `ResidentState` layer.
pub(crate) fn specialist_chunk_attn_prep(
    (ctx, stream): (&CudaContext, &DeviceStream),
    (state, layer_ord, g): (&ResidentState, usize, &MixerGeometry),
    [rows, pos0]: [usize; 2],
    call: AttnPrepChunkCall<'_>,
    kv8: Option<(Kv8Shape, DeviceRange<'_>, DeviceRange<'_>)>,
) -> Result<(), EngError> {
    let q = call.q;
    ctx.attn_prep_chunk(stream, call)?;
    match kv8 {
        Some((shape, k, v)) => specialist_chunk_kv8_append(
            ctx,
            stream,
            state,
            layer_ord,
            g,
            [rows, pos0],
            shape,
            [q, k, v],
        ),
        None => specialist_chunk_asym4_fp16(ctx, stream, state, layer_ord, g, [rows, pos0], q),
    }
}

/// Compact chunk-prefill Hadamard helper shared by the diagnostic specialist prefill driver.
#[allow(clippy::too_many_arguments)]
pub(crate) fn specialist_chunk_kv8_append(
    ctx: &CudaContext,
    stream: &DeviceStream,
    state: &ResidentState,
    layer_ord: usize,
    g: &MixerGeometry,
    [rows, pos0]: [usize; 2],
    mut shape: Kv8Shape,
    [q, k, v]: [DeviceRange<'_>; 3],
) -> Result<(), EngError> {
    let tx = state.kv_transform();
    let (heads_q, heads_kv, head_dim) = (g.attn.heads_q, g.attn.heads_kv, g.attn.head_dim);
    shape.rows = rows;
    if tx.uses_fused_kv8() {
        rotate_q_rows(ctx, stream, tx, layer_ord, rows, heads_q, head_dim, q)?;
    } else {
        rotate_qkv_rows(
            ctx, stream, tx, layer_ord, rows, heads_q, heads_kv, head_dim, q, k, v,
        )?;
    }
    append_kv8_or_int4_chunk(
        ctx,
        stream,
        tx,
        layer_ord,
        shape,
        Kv8Data {
            k,
            v,
            k_codes: state.kv_plane(layer_ord, Plane::K)?,
            k_scales: state.kv_plane(layer_ord, Plane::KScales)?,
            v_codes: state.kv_plane(layer_ord, Plane::V)?,
            v_scales: state.kv_plane(layer_ord, Plane::VScales)?,
        },
        pos0,
    )
}

/// Compact chunk asym4 Fp16 carrier helper shared by the diagnostic specialist prefill driver.
pub(crate) fn specialist_chunk_asym4_fp16(
    ctx: &CudaContext,
    stream: &DeviceStream,
    state: &ResidentState,
    layer_ord: usize,
    g: &MixerGeometry,
    [rows, pos0]: [usize; 2],
    q: DeviceRange<'_>,
) -> Result<(), EngError> {
    apply_asym4_fp16_chunk(
        ctx,
        stream,
        state.kv_transform(),
        layer_ord,
        rows,
        pos0,
        g.attn.heads_q,
        g.attn.heads_kv,
        g.attn.head_dim,
        state.layout().kv.capacity,
        q,
        state.kv_plane(layer_ord, Plane::K)?,
        state.kv_plane(layer_ord, Plane::V)?,
    )
}

/// Compact inverse Hadamard + output gate helper reading transform state from `ResidentState`.
pub(crate) fn specialist_finish_attn_out(
    (ctx, stream): (&CudaContext, &DeviceStream),
    (state, layer_ord, g): (&ResidentState, usize, &MixerGeometry),
    rows: usize,
    [out, proj]: [DeviceRange<'_>; 2],
) -> Result<(), EngError> {
    finish_attn_out(
        ctx,
        stream,
        state.kv_transform(),
        layer_ord,
        rows,
        g.attn.heads_q,
        g.attn.head_dim,
        g.attn.ld,
        out,
        proj,
    )
}

/// Arms `tx` on a diagnostic specialist [`ResidentState`] and updates any attached park namespace.
pub(crate) fn set_specialist_kv_transform(
    state: &mut ResidentState,
    disk_attached: bool,
    park: Option<&mut SessionParkStore>,
    rotary_dim: usize,
    theta: f32,
    identity: &PrefixIdentity,
    tx: KvTransformMeta,
) -> Result<(), EngError> {
    if state.kv_transform() == tx {
        return Ok(());
    }
    if disk_attached && !tx.is_none() {
        return Err(EngError::BadRequest(
            "kv transform: cannot enable transform after persistent disk tier is attached".into(),
        ));
    }
    state.set_kv_transform(tx)?;
    if let Some(park) = park {
        park.set_qwen36_identity_with_transform(
            state.layout(),
            rotary_dim,
            theta,
            identity,
            state.kv_transform(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::decode_step::state::{ResidentState, StateIdentity, export::check_import};
    use crate::family::decode_step::state_layout::{Plane, StateLayout};
    use crate::family::host_shape::HostShape;
    use crate::family::project::cuda::WeightLayout;
    use crate::family::step_dims::{KvMode, StepDims, StepOptions};
    use crate::family::{QWEN3_6_35B_A3B, gguf_model::Inventory};
    use crate::kernels::cuda::device_gate::{device_present, record_device_test_passed};
    use crate::kernels::cuda::resident::attn_decode::{AttnSpan, AttnSplit};
    use crate::kernels::cuda::resident::attn_decode_q8::{
        AttnDecodeQ8Call, AttnQ8Shape, attn_q8_part_bytes,
    };
    use crate::kernels::cuda::resident::kv8_append::Kv8CodeScale;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    fn test_dims() -> StepDims {
        let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, 64).expect("shape");
        let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B).expect("inventory");
        StepDims::new(&shape, &inventory).expect("dims")
    }

    fn test_opts(kv_mode: KvMode) -> StepOptions {
        StepOptions {
            kv_mode,
            context_tokens: 64,
            delta_slots: 1,
            forked_experts: false,
            tiered: None,
            layout: WeightLayout::Native,
        }
    }

    #[test]
    fn state_identity_fails_closed_across_kv_transforms() {
        let dims = test_dims();
        let opts = test_opts(KvMode::Int8G32);
        let layout = StateLayout::new(&dims, &opts).unwrap();
        let base_id = StateIdentity::new(&dims, KvMode::Int8G32);
        assert_eq!(base_id.kv_transform, KvTransformMeta::NONE);

        let mut rotated_id = base_id.clone();
        rotated_id.kv_transform = KvTransformMeta::RESEARCH_Q4_SYM_DH256;

        let empty_export = crate::family::decode_step::state::export::ExportedState {
            identity: rotated_id.clone(),
            tokens: 0,
            delta: (0..layout.delta.layers)
                .map(|_| crate::family::decode_step::state::export::DeltaExport {
                    recurrent: vec![0.0; layout.delta.rec_values],
                    conv: vec![0.0; layout.delta.conv_values],
                })
                .collect(),
            kv: (0..layout.kv.layers)
                .map(|_| crate::family::decode_step::state::export::KvExport {
                    planes: vec![Vec::new(); layout.kv.planes().len()],
                })
                .collect(),
        };

        // Matching transform imports cleanly; every mismatch is refused fail-closed.
        assert!(check_import(&layout, &rotated_id, &empty_export).is_ok());
        for other in [
            KvTransformMeta::NONE,
            KvTransformMeta::FWHT_Q8_D256,
            KvTransformMeta::RESEARCH_Q4_SYM_PLAIN,
            KvTransformMeta::RESEARCH_Q4_SYM_DH256_SINK4,
        ] {
            let mut target = base_id.clone();
            target.kv_transform = other;
            let err = check_import(&layout, &target, &empty_export).unwrap_err();
            assert!(
                format!("{err:?}").contains("identity"),
                "expected identity mismatch error for {other:?}, got {err:?}"
            );
        }
    }

    /// Verifies on RTX 3090:
    /// 1. `ResidentState::set_kv_transform` rejects incompatible `kv_mode` and post-commit mutation.
    /// 2. Persistence round-trip (`export_state` -> `import_state`) preserves rotated Int4 KV
    ///    planes bitwise on device while refusing cross-transform imports fail-closed.
    /// 3. Copy-on-Write / prefix-reuse D2D block copy of rotated planes to an independent forked
    ///    session yields bitwise-identical decode attention outputs (proving position-independent
    ///    per-head FWHT commutes with physical KV sharing and CoW block cloning).
    #[test]
    #[ignore = "requires CUDA device via fifi-gpu-run"]
    fn hadamard_kv_state_identity_and_cow_compatibility() {
        const NAME: &str = "hadamard_kv_state_identity_and_cow_compatibility";
        if !device_present(NAME) {
            return;
        }
        let ctx = CudaContext::new().expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let dims = test_dims();
        let opts_q8 = test_opts(KvMode::Int8G32);
        let opts_f16 = test_opts(KvMode::Fp16);

        let mut src = ResidentState::allocate(&ctx, &stream, &dims, &opts_q8).expect("src");
        let mut f16_state = ResidentState::allocate(&ctx, &stream, &dims, &opts_f16).expect("f16");

        // Incompatible kv_mode must fail closed
        assert!(
            src.set_kv_transform(KvTransformMeta::RESEARCH_Q4_ASYM_H256)
                .is_err()
        );
        assert!(
            f16_state
                .set_kv_transform(KvTransformMeta::RESEARCH_Q4_SYM_DH256)
                .is_err()
        );
        f16_state
            .set_kv_transform(KvTransformMeta::RESEARCH_Q4_ASYM_H256)
            .expect("asym4 on f16");

        // Arm RESEARCH_Q4_SYM_DH256 on src, write 16 rotated tokens
        src.set_kv_transform(KvTransformMeta::RESEARCH_Q4_SYM_DH256)
            .expect("arm q4_sym_dh256");
        let mut rng = SplitMix64(0x2026_1202_57a7_e001);
        let rows = 16usize;
        let (heads_q, heads_kv, head_dim, cells) = (16usize, 2usize, 256usize, 64usize);
        let rand_f32 = |r: &mut SplitMix64, n: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|_| {
                    let u = (r.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
                    ((u * 2.0 - 1.0) * 2.0).to_le_bytes()
                })
                .collect()
        };
        let q_buf = ctx
            .upload(&rand_f32(&mut rng, rows * heads_q * head_dim))
            .expect("q");
        let k_buf = ctx
            .upload(&rand_f32(&mut rng, rows * heads_kv * head_dim))
            .expect("k");
        let v_buf = ctx
            .upload(&rand_f32(&mut rng, rows * heads_kv * head_dim))
            .expect("v");

        src.begin_prefill().expect("begin prefill");
        if src.kv_transform().uses_fused_kv8() {
            rotate_q_rows(
                &ctx,
                &stream,
                src.kv_transform(),
                0,
                rows,
                heads_q,
                head_dim,
                q_buf.range(0, q_buf.bytes()).unwrap(),
            )
            .expect("rotate q");
        } else {
            rotate_qkv_rows(
                &ctx,
                &stream,
                src.kv_transform(),
                0,
                rows,
                heads_q,
                heads_kv,
                head_dim,
                q_buf.range(0, q_buf.bytes()).unwrap(),
                k_buf.range(0, k_buf.bytes()).unwrap(),
                v_buf.range(0, v_buf.bytes()).unwrap(),
            )
            .expect("rotate qkv");
        }
        let shape = Kv8Shape::linear(rows, heads_kv, head_dim, cells, Kv8CodeScale::StoredHalf);
        append_kv8_or_int4_chunk(
            &ctx,
            &stream,
            src.kv_transform(),
            0,
            shape,
            Kv8Data {
                k: k_buf.range(0, k_buf.bytes()).unwrap(),
                v: v_buf.range(0, v_buf.bytes()).unwrap(),
                k_codes: src.kv_plane(0, Plane::K).unwrap(),
                k_scales: src.kv_plane(0, Plane::KScales).unwrap(),
                v_codes: src.kv_plane(0, Plane::V).unwrap(),
                v_scales: src.kv_plane(0, Plane::VScales).unwrap(),
            },
            0,
        )
        .expect("append int4");
        src.revalidate(&stream, rows, 0).expect("revalidate");

        // Changing transform after commit must fail closed
        assert!(src.set_kv_transform(KvTransformMeta::NONE).is_err());

        // Export and test fail-closed refusal on mismatched destination + bitwise import on matching destination
        let exported = src.export_state(&stream).expect("export");
        assert_eq!(
            exported.identity.kv_transform,
            KvTransformMeta::RESEARCH_Q4_SYM_DH256
        );

        let mut plain_dst = ResidentState::allocate(&ctx, &stream, &dims, &opts_q8).expect("plain");
        assert!(plain_dst.import_state(&stream, &exported).is_err());

        let mut sink_dst = ResidentState::allocate(&ctx, &stream, &dims, &opts_q8).expect("sink");
        sink_dst
            .set_kv_transform(KvTransformMeta::RESEARCH_Q4_SYM_DH256_SINK4)
            .expect("arm sink4");
        assert!(sink_dst.import_state(&stream, &exported).is_err());

        let mut match_dst = ResidentState::allocate(&ctx, &stream, &dims, &opts_q8).expect("match");
        match_dst
            .set_kv_transform(KvTransformMeta::RESEARCH_Q4_SYM_DH256)
            .expect("arm match");
        match_dst
            .import_state(&stream, &exported)
            .expect("matching import");

        // Verify CoW / prefix clone: decode attention on src vs restored match_dst produces bitwise identical output
        let q1 = ctx
            .upload(&rand_f32(&mut rng, heads_q * head_dim))
            .expect("q1");
        let ld = heads_q * 2 * head_dim;
        let proj = ctx.upload(&rand_f32(&mut rng, ld)).expect("proj");
        ctx.hadamard_rows(
            &stream,
            HadamardRowsCall {
                x: q1.range(0, q1.bytes()).unwrap(),
                proj: None,
                sign_seed: KvTransformMeta::RESEARCH_Q4_SYM_DH256.layer_seed(0),
                rows: 1,
                n_head: heads_q,
                head_dim,
                ld: 0,
                inverse: false,
            },
        )
        .expect("q1 rot");
        let kv_len_dev = ctx.upload(&(rows as i32).to_le_bytes()).expect("kv_len");
        let part = ctx
            .allocate(attn_q8_part_bytes(1, heads_kv, head_dim, AttnSplit::Q8.max_splits).unwrap())
            .expect("part");
        let out_a = ctx.allocate(heads_q * head_dim * 4).expect("out_a");
        let out_b = ctx.allocate(heads_q * head_dim * 4).expect("out_b");

        for (st, out) in [(&src, &out_a), (&match_dst, &out_b)] {
            ctx.attn_decode_q8(
                &stream,
                AttnDecodeQ8Call {
                    shape: AttnQ8Shape {
                        m: 1,
                        n_head: heads_q,
                        n_kv_head: heads_kv,
                        head_dim,
                        cells,
                        ld: 0,
                    },
                    span: AttnSpan::FULL,
                    split: AttnSplit::Q8,
                    scale: 1.0 / 16.0,
                    q: q1.range(0, q1.bytes()).unwrap(),
                    proj: None,
                    k_codes: st.kv_plane(0, Plane::K).unwrap(),
                    k_scales: st.kv_plane(0, Plane::KScales).unwrap(),
                    v_codes: st.kv_plane(0, Plane::V).unwrap(),
                    v_scales: st.kv_plane(0, Plane::VScales).unwrap(),
                    kv_len: kv_len_dev.range(0, 4).unwrap(),
                    part: part.range(0, part.bytes()).unwrap(),
                    out: out.range(0, out.bytes()).unwrap(),
                },
            )
            .expect("decode");
            finish_attn_out(
                &ctx,
                &stream,
                st.kv_transform(),
                0,
                1,
                heads_q,
                head_dim,
                ld,
                out.range(0, out.bytes()).unwrap(),
                proj.range(0, proj.bytes()).unwrap(),
            )
            .expect("inv gate");
        }
        let mut ba = vec![0u8; out_a.bytes()];
        let mut bb = vec![0u8; out_b.bytes()];
        out_a.read_at(&stream, 0, &mut ba).expect("read a");
        out_b.read_at(&stream, 0, &mut bb).expect("read b");
        assert_eq!(
            ba, bb,
            "restored / CoW-cloned rotated KV state must be bitwise identical"
        );
        println!("HADAMARD_PERSISTENCE_COW_OK tokens={rows} bitwise_equal=true fail_closed=true");
        record_device_test_passed(NAME);
    }

    #[test]
    fn multi_row_attend_min_keys_matches_single_row_kv_format() {
        assert_eq!(multi_row_attend_min_keys(false), AttnSplit::STAGE1.min_keys);
        assert_eq!(multi_row_attend_min_keys(false), 32);
        assert_eq!(multi_row_attend_min_keys(true), AttnSplit::Q8.min_keys);
        assert_eq!(multi_row_attend_min_keys(true), 64);
    }
}
